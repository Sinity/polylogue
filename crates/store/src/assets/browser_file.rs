//! Browser outcomes are evidence beside a particular received log frame.
//! Find them through the same observation index as other native assets. A
//! file may precede its log, and a later file never restates a message.
use super::{AssetMatch, AssetRead, AssetSource, received_source};
use crate::{Reader, Result, StoreError, content};
use polylogue_model::{
    Attachment, BlobHash, Json,
    capture_log::{HEADER_LEN, Header, MAGIC, Receipt, Slot},
};
use polylogue_sources::{browser_capture, browser_file};
use rusqlite::{Connection, OptionalExtension, params};
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    ffi::OsStr,
    io::{self, Read},
    ops::Range,
    os::unix::ffi::OsStrExt,
    path::{Path, PathBuf},
    sync::Arc,
};

#[derive(Deserialize)]
struct Entry {
    message: String,
    block: u64,
    attachment: u64,
    slot: Option<Slot>,
    size: Option<u64>,
}

struct Capture {
    receipt: Receipt,
    scope: Option<String>,
    entries: Vec<Entry>,
    locations: Vec<(String, PathBuf)>,
}

impl Capture {
    fn load(conn: &Connection, event: i64, data: &Json) -> Result<Option<Self>> {
        let (Some(provider), Some(conversation), Some(id), Some(digest)) = (
            data["provider"].as_str(),
            data["conversation"].as_str(),
            data["observation_id"].as_str(),
            data["digest"].as_str(),
        ) else {
            return Ok(None);
        };
        let Some((log, chain, session, start, end)) = conn
            .query_row(
                "SELECT i.id,p.chain,p.session_id,p.source_start,p.source_start+p.source_length
             FROM event_parse p JOIN input_key i ON i.pk=p.input_pk
             WHERE p.pk=?1 AND p.kind='browser_capture' AND i.origin=?2",
                params![event, browser_capture::ORIGIN],
                |r| <(String, i64, String, u64, u64)>::try_from(r),
            )
            .optional()?
        else {
            return Ok(None);
        };
        // An append at an unchanged location writes a revision only. The
        // original observation identifies the stream, not its present end.
        if start < (MAGIC.len() + HEADER_LEN) as u64
            || end <= start
            || crate::source::committed_through(conn, &log, chain, end)?.is_none()
            || id.is_empty()
            || BlobHash::parse(digest).is_err()
            || browser_capture::session_for(provider, conversation)
                .is_none_or(|s| s.to_string() != session)
        {
            return Ok(None);
        }
        let input = browser_capture::capture_log_path(provider, conversation);
        let suffix = Path::new("polylogue/browser-capture").join(&input);
        let mut observations = conn.prepare_cached(
            "SELECT DISTINCT o.machine,o.path_bytes FROM inputs.observation o
             JOIN inputs.revision r ON r.input=o.input AND r.number=o.revision
             WHERE o.input=?1 AND r.chain=?2 AND o.kind NOT IN ('imported','deleted')",
        )?;
        let mut locations = Vec::new();
        for row in observations.query_map(params![log, chain], |row| {
            <(String, Vec<u8>)>::try_from(row)
        })? {
            let (machine, path) = row?;
            let path = Path::new(OsStr::from_bytes(&path));
            if !machine.is_empty()
                && path.ends_with(&suffix)
                && let Some(dir) = path.parent()
            {
                locations.push((machine, dir.to_owned()));
            }
        }
        Ok(Some(Self {
            receipt: Receipt {
                provider: provider.into(),
                conversation: conversation.into(),
                input,
                start,
                end,
                digest: digest.into(),
                observation_id: id.into(),
            },
            scope: data
                .pointer("/provenance/scope")
                .and_then(Json::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(str::to_owned),
            entries: Vec::<Entry>::deserialize(&data["slots"])?,
            locations,
        }))
    }

    fn observations(
        &self,
        conn: &Connection,
        prefix: &str,
        mut visit: impl FnMut(String, String) -> Result<()>,
    ) -> Result<()> {
        let mut query = conn.prepare_cached(
            "SELECT o.input,o.id FROM inputs.observation o
             JOIN inputs.input i ON i.id=o.input AND i.origin=?4
             WHERE o.machine=?1 AND o.path_bytes>=?2 AND o.path_bytes<?3
               AND o.kind NOT IN ('imported','deleted') ORDER BY o.input,o.id",
        )?;
        for (machine, directory) in &self.locations {
            let (start, end) = bounds(directory, prefix);
            let mut rows = query.query(params![machine, start, end, browser_file::ORIGIN])?;
            while let Some(row) = rows.next()? {
                visit(row.get(0)?, row.get(1)?)?;
            }
        }
        Ok(())
    }

    fn outcomes(&self, reader: &AssetRead<'_>, entry: &Entry) -> Result<Outcomes> {
        let Some(slot) = &entry.slot else {
            return Ok(unavailable("unsupported browser attachment location"));
        };
        if slot.field.is_empty()
            || self
                .entries
                .iter()
                .filter_map(|e| e.slot.as_ref())
                .filter(|s| s.field == slot.field && s.occurrence == slot.occurrence)
                .count()
                != 1
        {
            return Ok(unavailable("ambiguous browser attachment location"));
        }
        if self.locations.is_empty() {
            return Ok(unavailable("browser capture stream is unverified"));
        }
        let mut matches = BTreeMap::new();
        let mut reasons = Vec::new();
        let prefix = browser_file::prefix(&self.receipt, slot);
        self.observations(reader.conn, &prefix, |input, observation| {
            let Some(source) = received_source(reader.conn, &input, &observation)? else {
                reasons.push("browser file observation is unavailable".into());
                return Ok(());
            };
            let Some(file) = verified(reader, &input, &source)? else {
                reasons.push("invalid browser file frame".into());
                return Ok(());
            };
            if file.result.receipt != self.receipt || file.result.slot != *slot {
                reasons.push("browser file receipt or slot mismatch".into());
            } else if let Some(reason) = file.result.refusal {
                reasons.push(reason);
            } else if self.scope.is_none() || file.result.scope != self.scope {
                reasons.push("browser file scope is unverified".into());
            } else if entry.size.is_some_and(|size| size != file.body.length) {
                reasons.push("browser file length mismatch".into());
            } else {
                let hash = crate::ResultExt::or_stored(
                    BlobHash::parse(&file.body.digest),
                    "invalid browser file digest",
                )?;
                matches.entry(hash).or_insert(AssetMatch {
                    input,
                    chain: source.chain,
                    observation,
                    body_offset: Some(file.body_offset),
                    blob: Some(hash),
                    size: file.body.length,
                    source_version: source.version,
                    members: Vec::new(),
                    names: Vec::new(),
                    media_types: Vec::new(),
                    declared_sizes: entry.size.into_iter().collect(),
                });
            }
            Ok(())
        })?;
        Ok((matches.into_values().collect(), reasons))
    }
}

type Outcomes = (Vec<AssetMatch>, Vec<String>);

fn requires_receipt(data: &Json) -> bool {
    data["schema_version"] == 2 || data.get("observation_id").is_some()
}

fn unavailable(reason: &str) -> Outcomes {
    (Vec::new(), vec![reason.into()])
}

/// Only historical captures allow the legacy association rules.
pub(super) fn resolve(
    reader: &AssetRead<'_>,
    statement_pk: i64,
    block: u64,
    attachment: u64,
    descriptor: &Attachment,
) -> Result<Option<Outcomes>> {
    let conn = reader.conn;
    let mut query = conn.prepare_cached(&format!(
        "SELECT m.message_id,p.pk,{} FROM message_parse m
         JOIN event_parse p ON p.input_pk=m.input_pk AND p.chain=m.chain AND p.session_id=m.session_id
           AND p.source_start=m.source_start AND p.source_length=m.source_length
         WHERE m.pk=?1 AND p.kind='browser_capture'",
        content::sql_for(content::DATA_BYTES_SQL, "p")
    ))?;
    let mut rows = query.query([statement_pk])?;
    let Some(row) = rows.next()? else {
        return Ok(Some(unavailable("missing capture observation")));
    };
    let message: String = row.get(0)?;
    let event: i64 = row.get(1)?;
    let data: Json = crate::encoding::read_json(&row.get::<_, Vec<u8>>(2)?)?;
    if rows.next()?.is_some() {
        return Ok(Some(unavailable("ambiguous capture observation")));
    }
    if !requires_receipt(&data) {
        return Ok(None);
    }
    let Some(capture) = Capture::load(conn, event, &data)? else {
        return Ok(Some(unavailable("unverified browser capture")));
    };
    let mut found = capture
        .entries
        .iter()
        .filter(|e| e.message == message && e.block == block && e.attachment == attachment);
    let Some(entry) = found.next() else {
        return Ok(Some(unavailable("missing browser attachment location")));
    };
    if found.next().is_some()
        || entry
            .slot
            .as_ref()
            .is_some_and(|s| s.descriptor != Slot::descriptor(descriptor))
        || entry.size != descriptor.size
    {
        return Ok(Some(unavailable("browser attachment descriptor mismatch")));
    }
    capture.outcomes(reader, entry).map(Some)
}

/// The same slot decision supplies the extension's pending and missing flags.
pub(crate) fn status(reader: &Reader<'_>, event_pk: i64, data: &Json) -> Result<(bool, bool)> {
    let mut pending = false;
    let mut missing = data
        .pointer("/provenance/files_unlisted")
        .and_then(Json::as_bool)
        == Some(true);
    if !requires_receipt(data) {
        for reason in data["attachments"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|file| file["not_fetched"].as_str())
        {
            missing = true;
            pending |= reason == "downloading";
        }
        return Ok((pending, missing));
    }
    let Some(capture) = Capture::load(reader.conn()?, event_pk, data)? else {
        return Ok((false, true));
    };
    for entry in &capture.entries {
        let (matches, reasons) = capture.outcomes(&reader.asset_read()?, entry)?;
        pending |= matches.is_empty() && reasons.is_empty();
        missing |= matches.len() != 1;
    }
    Ok((pending, missing))
}

fn bounds(directory: &Path, prefix: &str) -> (Vec<u8>, Vec<u8>) {
    let start = directory.join(prefix).as_os_str().as_bytes().to_vec();
    // Both indexed prefixes end with an ASCII dash.
    let mut end = start.clone();
    *end.last_mut().expect("nonempty prefix") = b'.';
    (start, end)
}

/// A late outcome changes availability without restating any message.
/// Seek once per supplying stream, independently of its number of captures.
pub(super) fn session_version(conn: &Connection, session: &str) -> Result<u64> {
    let mut streams = conn.prepare_cached(concat!(
        "WITH ",
        crate::session_sql::session_names!(),
        " SELECT DISTINCT o.machine,o.path_bytes FROM names
          JOIN session_parse p ON p.session_id=names.stated_id
          JOIN input_key i ON i.pk=p.input_pk AND i.origin=?2
          JOIN inputs.observation o ON o.input=i.id
          JOIN inputs.revision r ON r.input=o.input AND r.number=o.revision AND r.chain=p.chain
          WHERE o.kind NOT IN ('imported','deleted')"
    ))?;
    let mut changes = conn.prepare_cached(
        "SELECT coalesce(max(o.commit_number),0) FROM inputs.observation o
         JOIN inputs.input i ON i.id=o.input AND i.origin=?4
         WHERE o.machine=?1 AND o.path_bytes>=?2 AND o.path_bytes<?3
           AND o.kind NOT IN ('imported','deleted')",
    )?;
    let mut latest = 0;
    let mut rows = streams.query(params![session, browser_capture::ORIGIN])?;
    while let Some(row) = rows.next()? {
        let machine: String = row.get(0)?;
        let path: Vec<u8> = row.get(1)?;
        let log = Path::new(OsStr::from_bytes(&path));
        let Some(dir) = log.parent() else { continue };
        let Some(root) = dir
            .parent()
            .filter(|p| p.ends_with("polylogue/browser-capture"))
        else {
            continue;
        };
        let Some(input) = log.strip_prefix(root).ok().and_then(Path::to_str) else {
            continue;
        };
        let (start, end) = bounds(dir, &browser_file::stream_prefix(input));
        let commit: u64 = changes
            .query_row(params![machine, start, end, browser_file::ORIGIN], |r| {
                r.get(0)
            })?;
        latest = latest.max(commit);
    }
    Ok(latest)
}

struct Checked<'a, 'b> {
    reader: &'a AssetRead<'b>,
    bytes: crate::blobs::ChainReader,
}

impl Read for Checked<'_, '_> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        self.reader.check().map_err(io::Error::other)?;
        self.bytes.read(buffer)
    }
}

fn verified(
    reader: &AssetRead<'_>,
    input: &str,
    source: &AssetSource,
) -> Result<Option<browser_file::Verified>> {
    let bytes = reader
        .chain(input, source.chain, 0..source.length)?
        .reader(Arc::new(reader.archive.blobs()?));
    let file = browser_file::verify(Checked { reader, bytes });
    reader.check()?;
    match file {
        Ok(file) => Ok(Some(file)),
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof
            ) =>
        {
            Ok(None)
        }
        Err(error) => Err(error.into()),
    }
}

/// Only a received revision can reopen the selected suffix. In particular,
/// zero body bytes still require reading and checking the enclosing file.
fn current(reader: &Reader<'_>, asset: &AssetMatch) -> Result<(crate::blobs::StoredChain, u64)> {
    let changed = || {
        StoreError::from(polylogue_model::Reason::AttachmentChanged {
            input: asset.input.clone(),
        })
    };
    let offset = asset.body_offset.ok_or_else(changed)?;
    let hash = asset.blob.ok_or_else(changed)?;
    let source =
        received_source(reader.conn()?, &asset.input, &asset.observation)?.ok_or_else(changed)?;
    if source.chain != asset.chain
        || source.version != asset.source_version
        || offset.checked_add(asset.size) != Some(source.length)
    {
        return Err(changed());
    }
    let chain = reader.stored_chain(&asset.input, asset.chain, source.length)?;
    let bytes = chain.reader(Arc::new(reader.blob_reader()?));
    let body = Header {
        length: asset.size,
        digest: hash.to_string(),
    };
    if !browser_file::has_body(
        Checked {
            reader: &reader.asset_read()?,
            bytes,
        },
        offset,
        &body,
    )? || (asset.size == 0 && hash != BlobHash::of(b""))
    {
        return Err(changed());
    }
    Ok((chain, offset))
}

pub(crate) fn range(reader: &Reader<'_>, asset: &AssetMatch, range: Range<u64>) -> Result<Vec<u8>> {
    let (chain, offset) = current(reader, asset)?;
    chain.read_range(
        &reader.blob_reader()?,
        offset + range.start,
        offset + range.end,
    )
}

pub(crate) fn open(reader: &Reader<'_>, asset: &AssetMatch) -> Result<crate::blobs::ChainReader> {
    let (chain, offset) = current(reader, asset)?;
    chain.reader_from(Arc::new(reader.blob_reader()?), offset)
}
