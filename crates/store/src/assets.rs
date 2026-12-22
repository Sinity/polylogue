//! Receiving observations establish membership. The parser pool reads sidecar
//! roles from bytes and publishes each through a whole-parse replacement.
use crate::ConnExt as _;
use crate::row::{Rows as _, row};
use crate::{ImportMember, Reader, Result, StoreError};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use std::ops::ControlFlow;

pub(crate) mod browser_file;
pub(crate) mod received;
use polylogue_sources::origin::export_assets;
pub(crate) use received::received_source;
mod read;
pub use read::{AssetMatch, AttachmentExport, AttachmentResolution, AttachmentState};

pub const RULES: u32 = 1;

#[derive(Debug, Clone)]
pub(crate) struct AssetSource {
    pub chain: i64,
    pub length: u64,
    pub version: String,
    pub blob: Option<polylogue_model::BlobHash>,
}

row! {
    struct AssetExtent {
        offset: i64,
        length: i64,
        blob: Vec<u8>,
        blob_offset: i64,
        size: Option<i64>,
    }
    statements {
        const OF_CHAIN = "SELECT e.chain_offset AS offset,e.length,e.blob,e.blob_offset,b.length AS size
            FROM inputs.extent e LEFT JOIN inputs.blob b ON b.hash=e.blob
            WHERE e.input=?1 AND e.chain=?2 AND e.chain_offset<?3 ORDER BY e.chain_offset";
    }
}

row! {
    struct ImportChange {
        import_id: String,
        commit_number: i64,
    }
    statements {
        const OF_SESSION = concat!("WITH ", crate::session_sql::session_names!(), ",
             stated(pk, id, origin) AS (SELECT DISTINCT i.pk, i.id, i.origin
                 FROM names JOIN session_parse r ON r.session_id=names.stated_id
                 JOIN input_key i ON i.pk=r.input_pk)
             SELECT DISTINCT im.import_id, coalesce(c.commit_number,0) AS commit_number
             FROM stated CROSS JOIN import_member im ON im.input=stated.id
             LEFT JOIN import_change c ON c.import_id=im.import_id
             UNION
             SELECT change.import_id,change.commit_number
             FROM stated CROSS JOIN inputs.container_member member ON member.input=stated.id
             JOIN import_change change ON change.import_id='container:'||lower(hex(member.container))
             WHERE stated.origin IN (SELECT value FROM json_each(?2))
             UNION
             SELECT 'drive-attachment:'||side.input,max(observed.commit_number)
             FROM side_file side JOIN inputs.observation observed ON observed.input=side.input
             JOIN inputs.input body ON body.id=side.input AND body.origin IN (SELECT value FROM json_each(?3))
             WHERE side.session_id=?1 GROUP BY side.input
             ORDER BY import_id");
    }
}

impl ImportChange {
    /// The parameters of [`ImportChange::OF_SESSION`]: the session and the
    /// declared origins whose attachments follow the prompt revision, with
    /// their captured bodies' origins.
    pub(crate) fn of_session(session: &str) -> Result<[String; 3]> {
        use polylogue_sources::origin::{attachment_body_origins, prompt_revision_origins};
        Ok([
            session.to_owned(),
            serde_json::to_string(&prompt_revision_origins())?,
            serde_json::to_string(&attachment_body_origins())?,
        ])
    }
}

fn asset_on_chain(
    conn: &Connection,
    input: &str,
    chain: i64,
    length: i64,
) -> Result<Option<AssetSource>> {
    let extents = &AssetExtent::OF_CHAIN;
    let length = u64::try_from(length)
        .map_err(|error| crate::StoreError::stored(0, format!("negative asset length: {error}")))?;
    if length == 0 {
        return Ok(None);
    }
    let mut hash = blake3::Hasher::new();
    hash.update(&chain.to_le_bytes());
    hash.update(&length.to_le_bytes());
    let mut end = 0u64;
    let mut count = 0;
    let mut blob = None;
    let _flow = conn.each(extents, params![input, chain, length], |row| {
        let AssetExtent {
            offset,
            length: size,
            blob: bytes,
            blob_offset,
            size: blob_size,
        } = row;
        if offset < 0
            || size < 0
            || blob_offset < 0
            || offset as u64 != end
            || blob_size.is_none_or(|blob_size| {
                blob_size < 0
                    || blob_offset
                        .checked_add(size)
                        .is_none_or(|end| end > blob_size)
            })
        {
            return Err(StoreError::stored_data(
                "the asset's stored extents are incomplete",
            ));
        }
        let current = polylogue_model::BlobHash(bytes.try_into().map_err(|bytes: Vec<u8>| {
            crate::StoreError::stored(
                2,
                format!("invalid asset extent hash: {} bytes", bytes.len()),
            )
        })?);
        count += 1;
        end = end
            .checked_add(size as u64)
            .ok_or_else(|| crate::StoreError::stored(1, "asset extent overflow"))?;
        hash.update(&offset.to_le_bytes());
        hash.update(&size.to_le_bytes());
        hash.update(&current.0);
        hash.update(&blob_offset.to_le_bytes());
        blob = if count == 1
            && offset == 0
            && blob_offset == 0
            && size as u64 == length
            && blob_size == Some(size)
        {
            Some(current)
        } else {
            None
        };
        Ok(ControlFlow::Continue(()))
    })?;
    if end != length || count == 0 {
        return Err(StoreError::stored_data(
            "the asset's stored extents are incomplete",
        ));
    }
    Ok(Some(AssetSource {
        chain,
        length,
        version: hash.finalize().to_hex().to_string(),
        blob,
    }))
}

/// Which import observations need an asset row, and the identities it holds.
pub fn member_projection(
    origin: &str,
    membership: &ImportMember,
) -> Option<(Option<String>, Option<String>)> {
    let member = &membership.member;
    let source_id = export_assets()
        .find_map(|rules| (rules.member_id)(member))
        .map(str::to_owned);
    let sidecar = export_assets()
        .filter(|rules| {
            rules
                .sidecar_origin
                .is_none_or(|origin| membership.format.as_deref() == Some(origin))
        })
        .find_map(|rules| (rules.sidecar_kind)(member))
        .map(str::to_owned);
    // Attachments resolve through their import's rows: a
    // transcript's row names its import, and a kept file's row holds
    // its path there. A transcript of an origin without attachments,
    // other than a bundle, that names no attachment and no sidecar,
    // has nothing to resolve: a folder of one-event files records no
    // row per file.
    let parsed_without_attachments = origin != polylogue_model::bundle::FORMAT
        && polylogue_sources::origin::by_name(origin).is_some_and(|origin| {
            origin.support == polylogue_sources::Support::Parsed && origin.assets.is_none()
        });
    (!parsed_without_attachments || source_id.is_some() || sidecar.is_some())
        .then_some((source_id, sidecar))
}

/// The attachment projection of one accepted import member.
pub enum ImportAssetState {
    Pending,
    Ready,
    Failed(String),
}

impl Reader<'_> {
    /// Observe the exact received revision and role. An ordinary parse of
    /// the same bytes says nothing about this sidecar.
    pub fn import_asset_state(
        &self,
        stored: &crate::staging::StoredInput,
        import_id: &str,
        member: &str,
        sidecar: Option<&str>,
    ) -> Result<ImportAssetState> {
        let outcome: Option<(bool, Option<String>)> = self
            .conn()?
            .query_row(
                "SELECT m.sidecar IS NULL OR s.version IS NOT NULL,s.error
             FROM import_member m LEFT JOIN import_asset_sidecar s
               ON s.input=m.input AND s.revision=m.revision AND s.sidecar=m.sidecar AND s.version=?7
             WHERE m.input=?1 AND m.revision=?2 AND m.import_id=?3 AND m.member=?4
               AND m.sidecar IS ?5 AND m.chain=?6 AND m.length=?8 AND m.body_hash IS NOT NULL LIMIT 1",
                params![
                    stored.input,
                    stored.revision,
                    import_id,
                    member,
                    sidecar,
                    stored.chain,
                    RULES,
                    stored.length
                ],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        Ok(match outcome {
            None | Some((false, _)) => ImportAssetState::Pending,
            Some((true, None)) => ImportAssetState::Ready,
            Some((true, Some(error))) => ImportAssetState::Failed(error),
        })
    }

    /// The attachment projection of an imported input in every import that
    /// received it: pending while one of them is not in the index yet or a
    /// role it gives the input is unread, else the first role's failure.
    pub fn imported_input_assets(&self, input: &str) -> Result<ImportAssetState> {
        let indexed = crate::to_i64(
            self.projected_archive_position()?.inputs,
            "inputs commit exceeds SQLite's integer range",
        )?;
        let conn = self.conn()?;
        let waits: bool = conn
            .prepare_cached(
                "SELECT EXISTS(SELECT 1 FROM inputs.observation
                    WHERE input = ?1 AND commit_number > ?2)
                 OR EXISTS(SELECT 1 FROM import_member m
                    WHERE m.input = ?1 AND m.sidecar IS NOT NULL AND m.body_hash IS NOT NULL
                      AND NOT EXISTS(SELECT 1 FROM import_asset_sidecar s
                        WHERE s.input = m.input AND s.revision = m.revision
                          AND s.sidecar = m.sidecar AND s.version = ?3))",
            )?
            .query_row(params![input, indexed, RULES], |row| row.get(0))?;
        if waits {
            return Ok(ImportAssetState::Pending);
        }
        let failed: Option<String> = conn
            .prepare_cached(
                "SELECT error FROM import_asset_sidecar
                 WHERE input = ?1 AND error IS NOT NULL ORDER BY revision, sidecar LIMIT 1",
            )?
            .query_row([input], |row| row.get(0))
            .optional()?;
        Ok(failed.map_or(ImportAssetState::Ready, ImportAssetState::Failed))
    }

    /// Attachment presentation depends on every receiving namespace of the
    /// session's inputs (those whose parses state it, as its summary reads
    /// them), including newly ambiguous membership. It is read from those
    /// inputs, never from the session's messages, whose number it would grow
    /// with.
    pub fn session_attachment_version(
        &self,
        session: &polylogue_model::SessionId,
    ) -> Result<Option<polylogue_model::BlobHash>> {
        let conn = self.conn()?;
        let mut digest = blake3::Hasher::new();
        let mut any = false;
        let _flow = conn.each(
            &ImportChange::OF_SESSION,
            ImportChange::of_session(&session.to_string())?,
            |row| {
                any = true;
                digest.update(&(row.import_id.len() as u64).to_le_bytes());
                digest.update(row.import_id.as_bytes());
                digest.update(&row.commit_number.to_le_bytes());
                Ok(ControlFlow::Continue(()))
            },
        )?;
        let browser = browser_file::session_version(conn, &session.to_string())?;
        if browser != 0 {
            any = true;
            digest.update(b"browser-file");
            digest.update(&browser.to_le_bytes());
        }
        self.check()?;
        Ok(any.then(|| polylogue_model::BlobHash(*digest.finalize().as_bytes())))
    }
}

/// Apply the same commit interval as catch-up ordering. Membership belongs
/// to the receiving observation, even when no new revision was accepted.
pub(crate) fn take_in_members(tx: &Connection, after: u64, through: u64) -> Result<()> {
    let mut query = tx.prepare_cached(
        "SELECT o.id,o.input,i.origin,o.details_json,o.machine,o.path_bytes,r.number,r.chain,r.length
         FROM inputs.observation o JOIN inputs.input i ON i.id=o.input
         LEFT JOIN inputs.revision r ON r.input=o.input AND r.number=o.revision
           AND coalesce(o.chain,r.chain)=r.chain AND coalesce(o.length,r.length)=r.length
           AND r.commit_number>0 AND r.commit_number<=o.commit_number
         WHERE o.commit_number>?1 AND o.commit_number<=?2
           AND o.details_json IS NOT NULL AND json_type(o.details_json,'$.import') IS NOT NULL"
    )?;
    let mut rows = query.query(params![after, through])?;
    while let Some(row) = rows.next()? {
        let id: String = row.get(0)?;
        let input: String = row.get(1)?;
        let origin: String = row.get(2)?;
        let details: serde_json::Value = serde_json::from_str(&row.get::<_, String>(3)?)?;
        let mut membership: ImportMember = serde_json::from_value(details["import"].clone())?;
        if !membership.is_valid() {
            return Err(StoreError::internal(
                "unsupported or invalid import membership",
            ));
        }
        membership.format = details["import_format"].as_str().map(str::to_owned);
        let format = membership.format.as_deref().unwrap_or(&origin);
        let Some((source_id, sidecar)) = member_projection(format, &membership) else {
            continue;
        };
        let revision: Option<i64> = row.get(6)?;
        let chain: Option<i64> = row.get(7)?;
        let length: Option<u64> = row.get(8)?;
        let body = if let (Some(chain), Some(length)) = (chain, length) {
            received::ReceivedRevision {
                input: &input,
                chain,
                length,
                format,
                machine: &row.get::<_, String>(4)?,
                path: &row.get::<_, Vec<u8>>(5)?,
            }
            .body(tx, details.get("capture_read"))?
        } else {
            None
        };
        let inserted = tx.prepare_cached(
            "INSERT INTO import_member(observation,import_id,input,member,source_id,sidecar,revision,chain,length,body_hash)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10) ON CONFLICT(observation) DO NOTHING"
        )?
        .execute(params![
            id, membership.import_id, input, membership.member, source_id, sidecar,
            revision, chain, length, body.as_ref().map(|hash|hash.0.as_slice())
        ])?;
        if inserted != 0 {
            count_import_change(tx, &membership.import_id)?;
        }
    }
    Ok(())
}

fn count_import_change(conn: &Connection, import_id: &str) -> Result<()> {
    conn.prepare_cached(
        "INSERT INTO import_change(import_id,commit_number) VALUES (?1,1)
         ON CONFLICT(import_id) DO UPDATE SET commit_number=commit_number+1",
    )?
    .execute([import_id])?;
    Ok(())
}

/// A sidecar is one interpretation of an immutable receiving revision.
/// Its name is the role selected by the observation, not a current path.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Sidecar {
    pub(crate) revision: i64,
    pub(crate) kind: String,
}

pub(crate) struct ParsedSidecar {
    role: Sidecar,
    pub(crate) rows: usize,
    pub(crate) error: Option<String>,
}

/// A provider decoder may surface an I/O error as malformed JSON. Only
/// diagnose content after reading and authenticating the entire original.
struct SidecarReader<'a> {
    source: crate::blobs::ChainReader,
    archive: &'a crate::Archive,
    hash: blake3::Hasher,
    failed: bool,
}

impl std::io::Read for SidecarReader<'_> {
    fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
        self.archive.stop().check().map_err(std::io::Error::other)?;
        let n = std::io::Read::read(&mut self.source, bytes).inspect_err(|_| self.failed = true)?;
        self.hash.update(&bytes[..n]);
        Ok(n)
    }
}

impl Sidecar {
    pub(crate) fn parse(
        self,
        input: &str,
        length: u64,
        stored: &crate::blobs::StoredChain,
        blobs: std::sync::Arc<crate::blobs::Blobs>,
        archive: &crate::Archive,
        file: impl std::io::Write,
    ) -> Result<ParsedSidecar> {
        let rules = export_assets()
            .find(|rules| (rules.sidecar_kind)(&self.kind).is_some())
            .ok_or_else(|| StoreError::internal("unknown asset sidecar role"))?;
        let hash = crate::ResultExt::or_stored(
            polylogue_model::BlobHash::parse(input),
            "invalid sidecar input hash",
        )?;
        if length == 0 {
            received::check_frame(&blobs, blobs.extent(&hashed_blobs::Hash(hash.0))?, || {
                archive.stop().check()
            })?;
        }
        let mut reader = SidecarReader {
            source: stored.reader(blobs),
            archive,
            hash: blake3::Hasher::new(),
            failed: false,
        };
        let mut output = zstd::stream::write::Encoder::new(file, 1)?;
        output.include_checksum(true)?;
        let mut rows = 0;
        let mut write_error = None;
        let result = (rules.metadata)(&self.kind, &mut reader, &mut |metadata| {
            if let Err(error) = serde_json::to_writer(&mut output, &metadata) {
                write_error = Some(error);
                return Err("cannot stage sidecar metadata".into());
            }
            rows += 1;
            Ok(())
        });
        if let Some(error) = write_error {
            return Err(error.into());
        }
        archive.stop().check()?;
        std::io::copy(&mut reader, &mut std::io::sink())?;
        if reader.failed || reader.hash.finalize().as_bytes() != &hash.0 {
            return Err(StoreError::BlobCorrupt(hash));
        }
        output.finish()?;
        let error = result
            .err()
            .map(|error| format!("asset sidecar {}: {error}", self.kind));
        Ok(ParsedSidecar {
            role: self,
            rows,
            error,
        })
    }
}

impl ParsedSidecar {
    pub(crate) fn apply(
        &self,
        tx: &Connection,
        input: &str,
        chain: i64,
        length: u64,
        path: &std::path::Path,
    ) -> Result<()> {
        let role = &self.role.kind;
        let revision = self.role.revision;
        let accepted: bool = tx.scalar(
            "SELECT EXISTS(SELECT 1 FROM import_member WHERE input=?1 AND revision=?2 AND sidecar=?3
              AND chain=?4 AND length=?5 AND body_hash IS NOT NULL)",
            params![input,revision,role,chain,length],
        )?;
        if !accepted {
            return Err(StoreError::SourceChanged("sidecar receipt changed"));
        }
        // Immutable bytes and version give one outcome even if discovery
        // raced another result in the same import.
        let current: bool = tx.scalar(
            "SELECT EXISTS(SELECT 1 FROM import_asset_sidecar
            WHERE input=?1 AND revision=?2 AND sidecar=?3 AND version=?4)",
            params![input, revision, role, RULES],
        )?;
        if current {
            return Ok(());
        }
        let mut containers = std::collections::BTreeSet::<Vec<u8>>::new();
        let mut previous = tx.prepare_cached(
            "SELECT DISTINCT container FROM import_asset_metadata
             WHERE input=?1 AND revision=?2 AND sidecar=?3 AND container IS NOT NULL",
        )?;
        for container in previous.query_map(params![input, revision, role], |row| {
            row.get::<_, Vec<u8>>(0)
        })? {
            containers.insert(container?);
        }
        let removed = tx.execute(
            "DELETE FROM import_asset_metadata WHERE input=?1 AND revision=?2 AND sidecar=?3",
            params![input, revision, role],
        )? > 0;
        if self.error.is_none() {
            let source = zstd::stream::read::Decoder::new(std::fs::File::open(path)?)?;
            let mut records =
                serde_json::Deserializer::from_reader(std::io::BufReader::new(source))
                    .into_iter::<polylogue_sources::origin::AssetMetadata>();
            let mut insert = tx.prepare_cached(
                "INSERT INTO import_asset_metadata
                (input,revision,sidecar,position,source_id,name,media_type,size,container,blob)
                VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)",
            )?;
            for position in 0..self.rows {
                let item = records
                    .next()
                    .ok_or_else(|| StoreError::stored_data("short sidecar parse"))??;
                if let Some(target) = item.target {
                    containers.insert(target.container.0.to_vec());
                }
                insert.execute(params![
                    input,
                    revision,
                    role,
                    position,
                    item.source_id,
                    item.name,
                    item.media_type,
                    item.size.map(|n| n.to_string()),
                    item.target.as_ref().map(|t| t.container.0.as_slice()),
                    item.target.as_ref().map(|t| t.blob.0.as_slice())
                ])?;
            }
            if records.next().transpose()?.is_some() {
                return Err(StoreError::stored_data("extra sidecar metadata"));
            }
        }
        crate::fault::check("assets.install", "")?;
        tx.execute(
            "INSERT INTO import_asset_sidecar(input,revision,sidecar,version,error)
            VALUES (?1,?2,?3,?4,?5) ON CONFLICT(input,revision,sidecar) DO UPDATE SET
            version=excluded.version,error=excluded.error",
            params![input, revision, role, RULES, self.error],
        )?;
        if removed || (self.error.is_none() && self.rows != 0) {
            tx.execute(
                "INSERT INTO import_change(import_id,commit_number)
                SELECT DISTINCT import_id,1 FROM import_member WHERE input=?1 AND revision=?2 AND sidecar=?3 AND body_hash IS NOT NULL
                ON CONFLICT(import_id) DO UPDATE SET commit_number=commit_number+1",
                params![input,revision,role],
            )?;
            for container in containers {
                count_import_change(tx, &format!("container:{}", hex::encode(container)))?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<AssetExtent>();
    check.row::<ImportChange>();
}

#[cfg(test)]
mod tests;
