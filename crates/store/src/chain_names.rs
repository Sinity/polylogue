//! A chain's committed rows, read to settle the names that belong to the
//! chain when its parse is extended (`polylogue_sources::chain_names`),
//! and the alias rows readers resolve a record's name through.
//!
//! Three things a parse's rows keep for this, each as the source wrote
//! it: the response key of a message (`message_parse.response_key`), the
//! content name of a content-named message (`message_parse.content_name`)
//! and the alias rows (`message_alias`).
mod staged;
pub use staged::StagedNames;

use crate::ConnExt as _;
use crate::archive::index_build::IndexFiles;
use crate::{Archive, Result, StoreError};
use polylogue_model::{IdKind, MessageId, MessageRow, SessionId};
use polylogue_sources::chain_names::EarlierRows;
use rusqlite::{Connection, OptionalExtension, params};
use std::sync::Arc;

/// The committed rows of one chain whose reading stands at a cursor.
pub struct ChainRows {
    conn: Connection,
    input_pk: i64,
    chain: i64,
    /// Where the parse stood when these were opened. The run reading on
    /// from there commits its own rows meanwhile, and keeps them itself:
    /// counts here are of the rows before it.
    cursor: i64,
    has_aliases: Option<bool>,
    _files: Arc<IndexFiles>,
}

impl ChainRows {
    /// The rows of `chain` of `input`, when its committed parse is under
    /// `parse_version` and stands exactly at `cursor`. `None` otherwise:
    /// the step does not continue that parse and is read from the start.
    pub(crate) fn open(
        archive: &Archive,
        files: Arc<IndexFiles>,
        input: &str,
        chain: i64,
        parse_version: &str,
        cursor: u64,
    ) -> Result<Option<Self>> {
        let conn = archive.open_index_connection(&files.path)?;
        conn.pragma_update(None, "query_only", true)?;
        let cursor = crate::to_i64(cursor, "a cursor exceeds SQLite's integer range")?;
        let input_pk = conn
            .query_row(
                concat!(
                    "SELECT i.pk FROM input_key i JOIN parse_state p ON p.input_pk=i.pk
                     WHERE i.id=?1 AND p.chain=?2 AND ",
                    crate::parse_state::checkpoint_version!(),
                    "=?3 AND p.parsed_length=?4"
                ),
                params![input, chain, parse_version, cursor],
                |row| row.get::<_, i64>(0),
            )
            .optional()?;
        Ok(input_pk.map(|input_pk| Self {
            conn,
            input_pk,
            chain,
            cursor,
            has_aliases: None,
            _files: files,
        }))
    }

    fn count(&self, name: &str, before: i64) -> Result<u64> {
        let count: i64 = self
            .conn
            .prepare_cached(
                "SELECT count(*) FROM message_parse
                 WHERE input_pk=?1 AND chain=?2 AND content_name=?3 AND source_start<?4",
            )?
            .query_row(
                params![self.input_pk, self.chain, name, before.min(self.cursor)],
                |row| row.get(0),
            )?;
        Ok(count as u64)
    }
}

// A fresh index has no statistics. ORDER BY ... LIMIT 1 can otherwise
// walk the whole committed chain in source order for each new response.
// Seek the key first, then order just the matching statements.
const RESPONSE: &str = "SELECT pk,source_start,source_start+source_length,id_kind
     FROM message_parse INDEXED BY message_parse_response
     WHERE input_pk=?1 AND chain=?2 AND response_key=?3 AND session_id=?4
     ORDER BY source_start,message_id LIMIT 1";

impl EarlierRows for ChainRows {
    type Error = StoreError;

    /// The message the chain's rows of `session` with this response key form.
    fn response(&mut self, session: &SessionId, key: &str) -> Result<Option<MessageRow>> {
        let row = self
            .conn
            .prepare_cached(RESPONSE)?
            .query_row(
                params![self.input_pk, self.chain, key, session.to_string()],
                |row| <(i64, i64, i64, String)>::try_from(row),
            )
            .optional()?;
        let Some((statement_pk, offset, end, id_kind)) = row else {
            return Ok(None);
        };
        let stored = crate::read::read_statement(
            &self.conn,
            &mut crate::content::Reader::default(),
            statement_pk,
        )?;
        let position = |value: i64| {
            u64::try_from(value).map_err(|error| {
                StoreError::stored(0, format!("negative source position: {error}"))
            })
        };
        Ok(Some(MessageRow {
            offset: position(offset)?,
            end: position(end)?,
            id_kind: IdKind::from_name(&id_kind)
                .ok_or_else(|| StoreError::stored(3, "unknown message ID kind"))?,
            page_text: false,
            response: Some(key.to_owned()),
            message: stored.message,
            attributes: Default::default(),
        }))
    }

    /// What an alias row of the chain says `name` stands for.
    fn alias(&mut self, name: &MessageId) -> Result<Option<Option<MessageId>>> {
        let has_aliases = match self.has_aliases {
            Some(has) => has,
            None => {
                let has = self.conn.exists(
                    "SELECT EXISTS(SELECT 1 FROM message_alias WHERE input_pk=?1 AND chain=?2)",
                    params![self.input_pk, self.chain],
                )?;
                *self.has_aliases.insert(has)
            }
        };
        if !has_aliases {
            return Ok(None);
        }
        let target = self
            .conn
            .prepare_cached(
                "SELECT target FROM message_alias WHERE input_pk=?1 AND chain=?2 AND name=?3",
            )?
            .query_row(
                params![self.input_pk, self.chain, name.to_string()],
                |row| row.get::<_, Option<String>>(0),
            )
            .optional()?;
        target
            .map(|target| {
                target
                    .map(|target| MessageId::parse(&target).map_err(StoreError::stored_data))
                    .transpose()
            })
            .transpose()
    }

    /// How many messages of the chain have this content name.
    fn content_count(&mut self, name: &str) -> Result<u64> {
        self.count(name, i64::MAX)
    }

    /// How many messages of the chain have this content name and start
    /// before `position`.
    fn content_before(&mut self, name: &str, position: u64) -> Result<u64> {
        self.count(name, i64::try_from(position).unwrap_or(i64::MAX))
    }

    /// The message of `session` whose first record is the chain's latest.
    fn latest_opened(&mut self, session: &SessionId) -> Result<Option<MessageId>> {
        let id = self
            .conn
            .prepare_cached(
                "SELECT message_id FROM message_parse
                 WHERE input_pk=?1 AND chain=?2 AND session_id=?3
                 ORDER BY source_start DESC,message_id LIMIT 1",
            )?
            .query_row(
                params![self.input_pk, self.chain, session.to_string()],
                |row| row.get::<_, String>(0),
            )
            .optional()?;
        id.map(|id| MessageId::parse(&id).map_err(StoreError::stored_data))
            .transpose()
    }

    /// The last session stated for this message in the chain's own order.
    fn session_of(&mut self, message: &MessageId) -> Result<Option<SessionId>> {
        let id = self
            .conn
            .prepare_cached(
                "SELECT session_id FROM message_parse
                 WHERE message_id=?1 AND input_pk=?2 AND chain=?3
                 ORDER BY source_start DESC,session_id LIMIT 1",
            )?
            .query_row(
                params![message.to_string(), self.input_pk, self.chain],
                |row| row.get::<_, String>(0),
            )
            .optional()?;
        id.map(|id| SessionId::parse(&id).map_err(StoreError::stored_data))
            .transpose()
    }
}

/// The content name of a settled content ID (`<name>-<number>`), which the
/// chain's rows keep to number the next message with that name.
pub(crate) fn unnumbered_message_id(row: &MessageRow) -> Option<&str> {
    (row.id_kind == IdKind::Content)
        .then(|| row.message.id.native().as_str().rsplit_once('-'))
        .flatten()
        .map(|(name, _)| name)
}

/// The table `led(name)` of the names an alias row leads to from `name`, up
/// to the first message on each way. A file knows its own records only, so
/// one that begins in the middle of a session names a record that another
/// copy of the session may explain.
fn led_from(name: &str) -> String {
    format!(
        "WITH RECURSIVE led(name) AS (SELECT {name} UNION
           SELECT a.target FROM led JOIN message_alias a ON a.name=led.name
             JOIN parse_state ps ON ps.input_pk=a.input_pk AND ps.chain=a.chain
           WHERE a.target IS NOT NULL AND NOT EXISTS(SELECT 1 FROM message WHERE id=led.name))"
    )
}

/// Whether the record `name` is one some file has: it is a message, stands
/// for one, or is the first of its session.
pub(crate) fn known_record_sql(name: &str) -> String {
    format!(
        "EXISTS({} SELECT 1 FROM led WHERE EXISTS(SELECT 1 FROM message WHERE id=led.name)
           OR EXISTS(SELECT 1 FROM message_alias WHERE name=led.name AND target IS NULL))",
        led_from(name)
    )
}

/// A reference to a record by its own name, resolved through the alias rows
/// to the message it stands for. A name that is a message's own ID, or that
/// leads to no message, stays as it is. Authored targets keep the name they
/// were written with; only lookup follows the alias.
pub(crate) fn resolved_message_sql(
    id: &MessageId,
    bind: &mut dyn FnMut(String) -> String,
) -> String {
    let original = bind(id.to_string());
    format!(
        "CASE WHEN EXISTS(SELECT 1 FROM message direct WHERE direct.id={original}) THEN {original} ELSE pl_source_alias(({} SELECT json_group_array(led.name) FROM led JOIN message m ON m.id=led.name),{original}) END",
        led_from(&original)
    )
}

pub(crate) fn resolved_message(conn: &Connection, id: &MessageId) -> Result<MessageId> {
    let mut params = Vec::new();
    let expression = resolved_message_sql(id, &mut |value| {
        params.push(value);
        format!("?{}", params.len())
    });
    let value: String = conn.scalar(
        &format!("SELECT {expression}"),
        rusqlite::params_from_iter(params),
    )?;
    MessageId::parse(&value).map_err(StoreError::stored_data)
}

#[test]
fn response_lookup_orders_only_the_matching_statements() {
    use crate::fixture::writer::{WriterArchive, message, sid};
    use polylogue_model::{Block, Output, Role, Session, SessionKind};

    let mut archive = WriterArchive::new();
    let mut output = Output::default();
    for session in ["s", "other"] {
        output
            .sessions
            .push(Session::new(sid(session), SessionKind::Main));
    }
    for n in 0..256_u64 {
        // Another session uses the same key earlier. In our session the
        // earlier part has the lexicographically later message ID.
        let (session, id, key) = match n {
            0 => ("other", "first".to_owned(), "split".to_owned()),
            254 => ("s", "z".to_owned(), "split".to_owned()),
            255 => ("s", "a".to_owned(), "split".to_owned()),
            _ => ("s", n.to_string(), n.to_string()),
        };
        let msg = message(
            &id,
            session,
            Role::Assistant,
            1,
            vec![Block::Text { text: id.clone() }],
        );
        let mut row = MessageRow::new((n, n + 1), IdKind::Native, msg);
        row.response = Some(key);
        output.messages.push(row);
    }
    archive.write_output("input-s", "claude-code", "/p/s", output, 256);
    let conn = crate::archive::open_read(&archive.archive.index_db()).unwrap();
    let (input, chain): (i64, i64) = conn
        .query_row(
            "SELECT input_pk,chain FROM message_parse LIMIT 1",
            [],
            |row| row.try_into(),
        )
        .unwrap();
    for (key, expected) in [("new", None), ("split", Some(254_i64))] {
        let mut query = conn.prepare(RESPONSE).unwrap();
        let start = query
            .query_row(params![input, chain, key, sid("s").to_string()], |row| {
                row.get::<_, i64>(1)
            })
            .optional()
            .unwrap();
        assert_eq!(start, expected);
        let steps = query.get_status(rusqlite::StatementStatus::VmStep);
        eprintln!("response {key}: {steps} steps over 256 committed messages");
        assert!(steps < 256, "{steps} steps for {key}");
    }
}
