//! What is stored of the records another program retrieved of a cloud
//! session (docs/cloud-sessions.md).
//!
//! Each record is a file with a description beside it, and each of the two
//! states one event of the session: what the description says, and what the
//! file turned out to be. The statements of its items are its own input's.

use crate::content::{ContentRange, Reader as Content};
use crate::{ConnExt as _, Result};
use polylogue_model::Json;
use polylogue_model::cloud::{CLOUD_RECORD_EVENT, CLOUD_SNAPSHOT_EVENT, RecordFile, Snapshot};
use polylogue_sources::cloud_snapshot::ORIGIN;
use rusqlite::{Connection, params};
use std::collections::BTreeMap;

/// One parse of a record's file: its input and chain.
pub(crate) type Parse = (i64, i64);

/// One record retrieved of a session.
#[derive(Debug, Clone, Default)]
pub struct RetrievedRecord {
    /// The file's name, which its description shares.
    pub name: String,
    /// The file and its description are read apart, so either can be there
    /// before the other.
    pub description: Option<Snapshot>,
    pub file: Option<RecordFile>,
    /// The parses that state what the file holds.
    pub(crate) parses: Vec<Parse>,
}

impl RetrievedRecord {
    /// The format of a record that is read.
    pub fn schema(&self) -> Option<&str> {
        let file = self.file.as_ref()?;
        file.schema.as_deref().filter(|_| file.unread.is_none())
    }
}

/// Whether anything was retrieved of the session.
pub(crate) fn retrieved_any(conn: &Connection, session_pk: i64) -> Result<bool> {
    conn.exists(
        "SELECT EXISTS (SELECT 1 FROM session_name n
             CROSS JOIN session_parse p ON p.session_id = n.stated_id
             CROSS JOIN input_key i ON i.pk = p.input_pk
             WHERE n.session_pk = ?1 AND i.origin = ?2)",
        params![session_pk, ORIGIN],
    )
}

/// The records retrieved of the session: the earliest first, and those of
/// one moment by their names.
pub(crate) fn retrieved(conn: &Connection, session_pk: i64) -> Result<Vec<RetrievedRecord>> {
    let mut statement = conn.prepare_cached(
        "SELECT p.kind, p.input_pk, p.chain, p.content_group,
                p.content_start + p.content_length, p.data_length
         FROM session_name n
         CROSS JOIN event_parse p INDEXED BY event_parse_session ON p.session_id = n.stated_id
         WHERE n.session_pk = ?1 AND p.kind IN (?2, ?3)
         ORDER BY p.input_pk, p.chain",
    )?;
    let mut rows = statement.query(params![
        session_pk,
        CLOUD_RECORD_EVENT,
        CLOUD_SNAPSHOT_EVENT
    ])?;
    let mut content = Content::with_group_cache();
    let mut records = BTreeMap::<String, RetrievedRecord>::new();
    while let Some(row) = rows.next()? {
        let kind: String = row.get(0)?;
        let parse = (row.get(1)?, row.get(2)?);
        let data: Json = content.json(
            conn,
            ContentRange {
                group: row.get(3)?,
                start: row.get(4)?,
                length: row.get(5)?,
            },
        )?;
        if kind == CLOUD_RECORD_EVENT {
            let Some(file) = RecordFile::of_event(&data) else {
                continue;
            };
            let record = records.entry(file.name.clone()).or_default();
            record.file = Some(file);
            record.parses.push(parse);
        } else if let Some((name, description)) = Snapshot::of_event(&data) {
            let record = records.entry(name.to_owned()).or_default();
            if record
                .description
                .as_ref()
                .is_none_or(|known| known.retrieved_at < description.retrieved_at)
            {
                record.description = Some(description);
            }
        }
    }
    let mut records: Vec<_> = records
        .into_iter()
        .map(|(name, record)| RetrievedRecord { name, ..record })
        .collect();
    // Names order those retrieved at one moment, which the map did.
    records.sort_by_key(|record| record.description.as_ref().map(|it| it.retrieved_at));
    Ok(records)
}
