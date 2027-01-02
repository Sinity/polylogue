//! What is stored of the records another program retrieved of a cloud
//! session (docs/cloud-sessions.md).
//!
//! Each record is a file with a description beside it, and each of the two
//! states one event of the session: what the description says, and what the
//! file turned out to be. The statements of its items are its own input's.

use crate::chain_names::known_record_sql;
use crate::content::{ContentRange, Reader as Content};
use crate::summary::assembly::submissions::HELD_WITHIN;
use crate::{ConnExt as _, Reader, Result, StoreError};
use polylogue_model::cloud::{
    CLOUD_RECORD_EVENT, CLOUD_SESSION_EVENT, CLOUD_SNAPSHOT_EVENT, CloudSession, Line, Provider,
    ProviderRef, RecordFile, Retrieval, SUBMISSION_SCHEMA, Snapshot, thread,
};
use polylogue_model::{Json, MessageId, SessionId};
use polylogue_sources::{claude_code, cloud_snapshot::ORIGIN};
use rusqlite::{Connection, OptionalExtension as _, params};
use std::collections::{BTreeMap, HashSet};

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
    /// The event that keeps the description.
    pub(crate) event: Option<String>,
    /// The parses that state what the file holds.
    pub(crate) parses: Vec<Parse>,
}

impl RetrievedRecord {
    /// The format of a record that is read.
    pub fn schema(&self) -> Option<&str> {
        let file = self.file.as_ref()?;
        file.schema.as_deref().filter(|_| file.unread.is_none())
    }

    /// Whether the record holds the session's history, as far as it goes,
    /// and that is read.
    pub fn is_history(&self) -> bool {
        self.schema() == Some(thread::HISTORY_SCHEMA)
            || self.file.as_ref().is_some_and(RecordFile::is_transcript)
    }

    /// Whether it is no record of the session, but of a message sent to it.
    pub fn is_submission(&self) -> bool {
        let schema = self.file.as_ref().and_then(|file| file.schema.as_deref());
        schema == Some(SUBMISSION_SCHEMA)
    }

    /// Whether the session was still at work when the record was retrieved.
    pub fn is_running(&self) -> bool {
        let described = self.description.as_ref().and_then(|it| it.running);
        described == Some(true) || self.file.as_ref().is_some_and(RecordFile::is_running)
    }
}

/// What the records of a session say of it together.
fn retrieval(records: &[RetrievedRecord], copies: u64) -> Retrieval {
    let (submissions, records): (Vec<_>, Vec<_>) =
        records.iter().partition(|record| record.is_submission());
    let described: Vec<_> = records
        .iter()
        .filter_map(|record| Some((*record, record.description.as_ref()?)))
        .collect();
    let history = described
        .iter()
        .rev()
        .find(|(record, _)| record.is_history());
    let files = records.iter().filter_map(|record| record.file.as_ref());
    let mut not_read: Vec<String> = files
        .filter_map(|file| {
            let why = file.unread.as_ref()?;
            Some(file.schema.clone().unwrap_or_else(|| why.clone()))
        })
        .collect();
    not_read.sort_unstable();
    not_read.dedup();
    Retrieval {
        records: records.len() as u64,
        first_at: described.first().map(|(_, it)| it.retrieved_at),
        last_at: described.last().map(|(_, it)| it.retrieved_at),
        copies,
        submissions: submissions.len() as u64,
        last_history_at: history.map(|(_, description)| description.retrieved_at),
        running: history.is_some_and(|(record, _)| record.is_running()),
        disconnected: history.is_some_and(|(_, it)| it.disconnected == Some(true)),
        completeness: history
            .map(|(_, description)| description.completeness)
            .unwrap_or_default(),
        not_read,
    }
}

/// Where the records of a cloud session show by themselves that something is
/// missing between them. That they show nothing proves nothing.
#[derive(Debug, Default)]
pub struct Gaps {
    /// The compaction before which nothing is here, by its event.
    pub begins_at: Option<String>,
    /// The IDs of the compactions and messages that follow a record no file
    /// has.
    pub after_missing: HashSet<String>,
}

/// Where a call stands that was decoded from an entry of a history.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodedCall {
    /// In the place of the entry.
    InPlace,
    /// At its own time: the history it was decoded from is not here.
    WithoutHistory,
    /// At its own time: that history has no such entry there.
    WithoutEntry,
}

impl Reader<'_> {
    /// The records retrieved of a cloud session, the earliest first; none
    /// of any other session.
    pub fn retrieved_records(&self, session: &SessionId) -> Result<Vec<RetrievedRecord>> {
        let conn = self.conn()?;
        self.session_pk(session)?
            .map_or_else(|| Ok(Vec::new()), |pk| retrieved(conn, pk.0))
    }

    /// What is known of a cloud session's history from the records of it;
    /// `None` when there is none.
    pub fn retrieval(&self, session: &SessionId) -> Result<Option<Retrieval>> {
        let conn = self.conn()?;
        let Some(pk) = self.session_pk(session)? else {
            return Ok(None);
        };
        let known = retrieval(&retrieved(conn, pk.0)?, copies(conn, session, pk.0)?);
        let any = known.records + known.copies + known.submissions > 0;
        Ok(any.then_some(known))
    }

    /// Reconcile the original exchange lines on the same snapshot as the
    /// transcript. Check the few inputs declaring this session first, so a
    /// local session never pays for a walk over its events.
    pub fn hosted_usage(
        &self,
        session: &SessionId,
    ) -> Result<Option<polylogue_model::cloud::HostedUsage>> {
        if Provider::of(session).is_none() {
            return Ok(None);
        }
        let Some(pk) = self.session_pk(session)? else {
            return Ok(None);
        };
        let conn = self.conn()?;
        if !conn.exists(
            "SELECT EXISTS(SELECT 1 FROM session_name n
             CROSS JOIN session_parse p ON p.session_id = n.stated_id
             CROSS JOIN input_key i ON i.pk = p.input_pk
             WHERE n.session_pk = ?1 AND i.origin = ?2)",
            params![pk.0, polylogue_sources::cloud_session::ORIGIN],
        )? {
            return Ok(None);
        }
        Ok(receipts(conn, pk.0)?
            .map(|session| session.hosted_usage(self.archive().price_catalog())))
    }

    /// Where a Claude session's copies lack something. No other session's
    /// records name the ones before them.
    pub fn cloud_gaps(&self, session: &SessionId) -> Result<Gaps> {
        let conn = self.conn()?;
        let pk = match Provider::of(session) {
            Some((Provider::Claude, _)) => self.session_pk(session)?,
            _ => None,
        };
        let Some(pk) = pk else {
            return Ok(Gaps::default());
        };
        // A summary is no message from before its compaction, and nothing
        // shows that the session got what was sent to it.
        let begins_at = conn
            .prepare_cached(
                "SELECT e.id FROM event e
                 WHERE e.session_pk = ?1 AND e.kind = 'compaction' AND NOT EXISTS (
                   SELECT 1 FROM message m
                   WHERE m.session_pk = ?1 AND m.session_order < e.session_order
                     AND coalesce(m.prompt_kind, '') <> 'compaction_summary'
                     AND json_extract(m.attrs_json, '$.attrs.submission') IS NULL)
                 ORDER BY e.session_order, e.id LIMIT 1",
            )?
            .query_row([pk.0], |row| row.get(0))
            .optional()?;
        // A summary follows what its compaction does, and a reader looks for
        // the gap at the compaction.
        let after_missing = conn
            .prepare_cached(&format!(
                "SELECT coalesce((
                   SELECT e.id FROM event e
                   WHERE m.prompt_kind = 'compaction_summary' AND e.session_pk = ?1
                     AND e.kind = 'compaction' AND e.session_order < m.session_order
                     AND NOT EXISTS (
                       SELECT 1 FROM message b WHERE b.session_pk = ?1
                         AND b.session_order > e.session_order
                         AND b.session_order < m.session_order)
                   ORDER BY e.session_order DESC LIMIT 1), m.id)
                 FROM message m
                 WHERE m.session_pk = ?1 AND m.duplicate_of IS NULL
                   AND m.parent_id IS NOT NULL AND NOT {}",
                known_record_sql("m.parent_id"),
            ))?
            .query_map([pk.0], |row| row.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        Ok(Gaps {
            begins_at,
            after_missing,
        })
    }

    /// The prompts of the session that hold a message sent to it within a
    /// longer text.
    pub fn prompts_with_submissions(&self, session: &SessionId) -> Result<HashSet<MessageId>> {
        let conn = self.conn()?;
        let Some(pk) = self.session_pk(session)? else {
            return Ok(HashSet::new());
        };
        conn.prepare_cached(
            "SELECT DISTINCT duplicate_of FROM message INDEXED BY message_marked
             WHERE session_pk = ?1 AND duplicate_of IS NOT NULL AND duplicate_reason = ?2",
        )?
        .query_map(params![pk.0, HELD_WITHIN], |row| row.get::<_, String>(0))?
        .map(|id| MessageId::parse(&id?).map_err(|e| StoreError::stored(0, e.to_string())))
        .collect()
    }

    /// Where a decoded call stands; `None` for any other message.
    pub fn decoded_call(
        &self,
        session: &SessionId,
        call: &MessageId,
    ) -> Result<Option<DecodedCall>> {
        let call = call.to_string();
        if thread::stamp_of_call(&call).is_none() {
            return Ok(None);
        }
        let conn = self.conn()?;
        // A provider-named entry keeps its ID even as its clocks change.
        if let Some(pk) = self.session_pk(session)?
            && conn.exists(
                "SELECT EXISTS (SELECT 1 FROM message INDEXED BY message_duplicate
                 WHERE session_pk = ?1 AND duplicate_of = ?2)",
                params![pk.0, call],
            )?
        {
            return Ok(Some(DecodedCall::InPlace));
        }
        let parses = conn
            .prepare_cached(
                "SELECT input_pk, chain FROM message_parse
                 WHERE message_pk = (SELECT pk FROM message WHERE id = ?1)",
            )?
            .query_map([&call], |row| Parse::try_from(row))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let records = self.retrieved_records(session)?;
        let base = |record: &RetrievedRecord| record.description.as_ref()?.base_digest;
        let digest = |record: &RetrievedRecord| Some(record.description.as_ref()?.digest);
        let here = records
            .iter()
            .filter(|record| record.parses.iter().any(|parse| parses.contains(parse)))
            .filter_map(base)
            .any(|base| records.iter().any(|record| digest(record) == Some(base)));
        Ok(Some(match here {
            true => DecodedCall::WithoutEntry,
            false => DecodedCall::WithoutHistory,
        }))
    }
}

/// What the receipts of the session say together ([`CloudSession`]).
pub(crate) fn receipts(conn: &Connection, session_pk: i64) -> Result<Option<CloudSession>> {
    let mut statement = conn.prepare_cached(
        "SELECT s.content_group, s.content_start + s.content_length, s.data_length
         FROM event e JOIN event_parse s ON s.pk = e.statement_pk
         WHERE e.session_pk = ?1 AND e.kind = ?2 ORDER BY e.id",
    )?;
    let mut rows = statement.query(params![session_pk, CLOUD_SESSION_EVENT])?;
    let mut content = Content::with_group_cache();
    let mut lines = Vec::new();
    while let Some(row) = rows.next()? {
        let line: Json = content.json(
            conn,
            ContentRange {
                group: row.get(0)?,
                start: row.get(1)?,
                length: row.get(2)?,
            },
        )?;
        lines.extend(Line::read(&line).ok());
    }
    Ok(CloudSession::of(lines))
}

/// The messages of the session that a name of the provider stands for: all
/// of a turn, the record or response of that name, or the response to a
/// request.
pub(crate) fn named(
    conn: &Connection,
    session_pk: i64,
    name: &ProviderRef,
) -> Result<HashSet<i64>> {
    let sql = match name.kind.as_str() {
        "turn" => {
            "SELECT pk FROM message
             WHERE session_pk = ?1 AND json_extract(attrs_json, '$.attrs.turn_id') = ?2"
        }
        "message" => {
            "SELECT m.pk FROM message m
             JOIN session s ON s.pk = m.session_pk JOIN message_parse p ON p.pk = m.statement_pk
             WHERE m.session_pk = ?1 AND (m.id = s.origin || ':' || ?2 OR p.response_key = ?2)"
        }
        "request" => {
            "SELECT pk FROM message
             WHERE session_pk = ?1 AND json_extract(attrs_json, '$.production.request_id') = ?2"
        }
        _ => return Ok(HashSet::new()),
    };
    Ok(conn
        .prepare_cached(sql)?
        .query_map(params![session_pk, name.id], |row| row.get(0))?
        .collect::<rusqlite::Result<_>>()?)
}

/// How many of the client's own transcripts on this machine hold a part of
/// the session.
fn copies(conn: &Connection, session: &SessionId, session_pk: i64) -> Result<u64> {
    if !matches!(Provider::of(session), Some((Provider::Claude, _))) {
        return Ok(0);
    }
    let copies: i64 = conn
        .prepare_cached(
            "SELECT count(DISTINCT p.input_pk) FROM session_name n
             CROSS JOIN session_parse p ON p.session_id = n.stated_id
             CROSS JOIN input_key i ON i.pk = p.input_pk
             WHERE n.session_pk = ?1 AND i.origin = ?2",
        )?
        .query_row(params![session_pk, claude_code::ORIGIN], |row| row.get(0))?;
    Ok(copies as u64)
}

/// The records retrieved of the session: the earliest first, and those of
/// one moment by their names. Any other session costs the reading of the
/// inputs that state it.
pub(crate) fn retrieved(conn: &Connection, session_pk: i64) -> Result<Vec<RetrievedRecord>> {
    // Both events are about a whole file, so they begin where it does.
    let mut statement = conn.prepare_cached(
        "SELECT e.kind, e.input_pk, e.chain, e.content_group,
                e.content_start + e.content_length, e.data_length,
                coalesce(e.shown_as, e.event_id)
         FROM session_name n
         CROSS JOIN session_parse p ON p.session_id = n.stated_id
         CROSS JOIN input_key i ON i.pk = p.input_pk
         CROSS JOIN event_parse e INDEXED BY event_parse_source
           ON e.input_pk = p.input_pk AND e.chain = p.chain AND e.source_start = 0
         WHERE n.session_pk = ?1 AND i.origin = ?2 AND e.kind IN (?3, ?4)
           AND e.session_id = n.stated_id
         ORDER BY e.input_pk, e.chain",
    )?;
    let mut rows = statement.query(params![
        session_pk,
        ORIGIN,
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
                record.event = Some(row.get(6)?);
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
