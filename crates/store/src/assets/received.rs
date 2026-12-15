//! The receiving observation supplies the identity. A whole frame can
//! substantiate that result only at the exact accepted revision.
use super::*;
use crate::OptionExt as _;
use crate::source_read::{RawRange, ReadRoute, SourceRead};
use polylogue_model::BlobHash;

pub(super) struct ReceivedRevision<'a> {
    pub input: &'a str,
    pub chain: i64,
    pub length: u64,
    pub format: &'a str,
    pub machine: &'a str,
    pub path: &'a [u8],
}

impl ReceivedRevision<'_> {
    pub(super) fn body(
        &self,
        conn: &Connection,
        record: Option<&serde_json::Value>,
    ) -> Result<Option<BlobHash>> {
        let Self {
            input,
            chain,
            length,
            format,
            machine,
            path,
        } = *self;
        let Ok(hash) = BlobHash::parse(input) else {
            return Ok(None);
        };
        if chain <= 0 || format.is_empty() || machine.is_empty() || path.is_empty() {
            return Ok(None);
        }
        // A first nonempty capture records its read in the extents.
        // A sighting without extents keeps SourceRead in the observation.
        if let Some(record) = record {
            let read: SourceRead = serde_json::from_value(record.clone())?;
            if read.route != ReadRoute::ExplicitImport
                || read.source.origin != format
                || read.source.machine != machine
                || read.source.path_bytes != path
                || read.range
                    != (RawRange {
                        start: 0,
                        end: length,
                    })
                || read.hash != hash
            {
                return Ok(None);
            }
            read.validate_for(&crate::InputKey {
                id: input.into(),
                format: format.into(),
                route: polylogue_model::Route::Export,
            })?;
        } else if length == 0 {
            return Ok(None);
        }
        if length == 0 {
            if hash != BlobHash::of(b"") {
                return Ok(None);
            }
        } else {
            let Some(source) =
                asset_on_chain(conn, input, chain, crate::to_i64(length, "asset length")?)?
            else {
                return Ok(None);
            };
            // Split originals retain the chain as the handle. Its full
            // digest is checked when the member is opened or transferred.
            let Some(blob) = source.blob else {
                return Ok(Some(hash));
            };
            if blob != hash {
                return Ok(None);
            }
        }
        let Some(frame) = frame(conn, hash, length)? else {
            return Ok(None);
        };
        Ok(Some(BlobHash(frame.hash.0)))
    }
}

fn frame(conn: &Connection, hash: BlobHash, length: u64) -> Result<Option<hashed_blobs::Extent>> {
    let location: Option<Vec<u8>> = conn.scalar_optional(
        "SELECT location FROM inputs.blob WHERE hash=?1 AND length=?2",
        params![hash.0.as_slice(), length],
    )?;
    let Some(location) = location else {
        return Ok(None);
    };
    let extent = hashed_blobs::Extent::decode(&location)?;
    if extent.hash.0 != hash.0
        || extent.decoded_len != length
        || extent.len == 0
        || extent.kind != hashed_blobs::Kind::Plain
    {
        return Err(StoreError::BlobCorrupt(hash));
    }
    Ok(Some(extent))
}

/// A ranged capture records its location on the first chunk. The
/// revision can finish in place, and a subsequent append at that location
/// need not create another observation. Never follow it through a move.
pub(crate) fn observed_length(conn: &Connection, observation: &str, length: i64) -> Result<bool> {
    conn.exists(
        "SELECT EXISTS(SELECT 1 FROM inputs.observation o
         JOIN inputs.revision first ON first.input=o.input AND first.number=o.revision
         JOIN inputs.revision target ON target.input=o.input AND target.chain=first.chain
             AND target.number>=first.number AND target.length=?2
         WHERE o.id=?1 AND o.kind NOT IN ('deleted','imported')
           AND coalesce(o.chain,first.chain)=first.chain
           AND (coalesce(o.length,first.length)=first.length OR o.file_length=first.length)
           AND NOT EXISTS(SELECT 1 FROM inputs.observation n WHERE n.input=o.input
               AND n.id>o.id AND n.commit_number<=target.commit_number
               AND (n.machine!=o.machine OR n.path_bytes!=o.path_bytes OR n.kind='deleted')))",
        params![observation, length],
    )
}

/// Revalidate one observation. An import is immutable and must still be
/// current. A Drive capture instead identifies a historical body by its
/// recorded path and revision, including a prefix before a later append.
pub(crate) fn received_source(
    conn: &Connection,
    input: &str,
    observation: &str,
) -> Result<Option<AssetSource>> {
    let mut statement = conn.prepare_cached(
        "SELECT r.chain,r.length,m.body_hash,CASE WHEN i.origin IN (SELECT value FROM json_each(?3)) THEN i.origin END,o.path_bytes
         FROM inputs.observation o JOIN inputs.revision r ON r.input=o.input AND r.number=o.revision
         JOIN inputs.input i ON i.id=o.input
         LEFT JOIN import_member m ON m.observation=o.id AND m.input=o.input AND m.revision=r.number
         WHERE o.id=?1 AND o.input=?2 AND o.commit_number>0 AND r.commit_number>0
           AND coalesce(o.chain,r.chain)=r.chain
           AND ((m.body_hash IS NOT NULL AND m.chain=r.chain AND m.length=r.length AND
                 r.number=(SELECT max(number) FROM inputs.revision WHERE input=o.input))
             OR (o.kind NOT IN ('imported','deleted') AND r.length>0
                 AND (i.origin IN (SELECT value FROM json_each(?3)) OR
                   (i.origin='browser-file' AND coalesce(o.length,r.length)=r.length))))"
    )?;
    let bodies = serde_json::to_string(&polylogue_sources::origin::attachment_body_origins())?;
    let Some((chain, mut length, body, body_origin, path)) = statement
        .query_row(params![observation, input, bodies], |row| {
            <(i64, i64, Option<Vec<u8>>, Option<String>, Option<Vec<u8>>)>::try_from(row)
        })
        .optional()?
    else {
        return Ok(None);
    };
    if let Some(rule) = body_origin
        .as_deref()
        .and_then(polylogue_sources::origin::prompt_attachments_with_bodies)
    {
        use std::os::unix::ffi::OsStrExt as _;
        let Some(asset) = path
            .as_deref()
            .and_then(|path| (rule.body)(std::path::Path::new(std::ffi::OsStr::from_bytes(path))))
        else {
            return Ok(None);
        };
        length = crate::to_i64(asset.size, "captured attachment length")?;
        if !observed_length(conn, observation, length)? {
            return Ok(None);
        }
    }
    let mut source = if length == 0 {
        let hash = BlobHash::of(b"");
        if body.as_deref() != Some(hash.0.as_slice()) || frame(conn, hash, 0)?.is_none() {
            return Ok(None);
        }
        AssetSource {
            chain,
            length: 0,
            blob: Some(hash),
            version: hash.to_string(),
        }
    } else {
        let Some(source) = asset_on_chain(conn, input, chain, length)? else {
            return Ok(None);
        };
        if let (Some(hash), Some(blob)) = (&body, source.blob)
            && hash.as_slice() != blob.0.as_slice()
        {
            return Ok(None);
        }
        source
    };
    let mut digest = blake3::Hasher::new();
    digest.update(b"polylogue.received-member.v1\0");
    digest.update(&serde_json::to_vec(&(
        input,
        chain,
        length,
        observation,
        &source.version,
    ))?);
    source.version = digest.finalize().to_hex().to_string();
    Ok(Some(source))
}

/// A zero decoded length still opens and checks every committed frame. A
/// zero-sized range on StoredChain cannot provide that frame check.
pub(crate) fn read(reader: &Reader<'_>, source: &AssetSource) -> Result<Vec<u8>> {
    let hash = source
        .blob
        .filter(|hash| source.length == 0 && *hash == BlobHash::of(b""))
        .or_internal("empty attachment has no bound body")?;
    let extent = frame(reader.conn()?, hash, source.length)?
        .ok_or_else(|| StoreError::NotFound("empty attachment body".into()))?;
    let store = reader.blob_reader()?;
    check_frame(&store, extent, || reader.check())?;
    Ok(Vec::new())
}

/// A zero-width range never visits its frame through the chain cursor.
pub(super) fn check_frame(
    store: &crate::blobs::Blobs,
    extent: hashed_blobs::Extent,
    mut check: impl FnMut() -> Result<()>,
) -> Result<()> {
    let hash = BlobHash::of(b"");
    if extent.hash.0 != hash.0
        || extent.decoded_len != 0
        || extent.len == 0
        || extent.kind != hashed_blobs::Kind::Plain
    {
        return Err(StoreError::BlobCorrupt(hash));
    }
    let codec = hashed_blobs::Reader::new(store.root());
    let mismatches = codec.scan_checked(std::slice::from_ref(&extent), || {
        check().map_err(|error| hashed_blobs::Error::Io(std::io::Error::other(error)))
    })?;
    if !mismatches.is_empty() {
        return Err(StoreError::BlobCorrupt(hash));
    }
    let bytes = codec.read(&[extent], None)?;
    check()?;
    if !bytes.is_empty() || BlobHash::of(&bytes) != hash {
        return Err(StoreError::BlobCorrupt(hash));
    }
    Ok(())
}
