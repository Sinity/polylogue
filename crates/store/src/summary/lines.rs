//! Transcript lines (`transcript_line`): per session,
//! the ordered lines a transcript can show, with token estimates and
//! running counts, written by the session summary from the session's
//! assembled rows. The writer only marks the session pending with the earliest
//! row key its changes reached; nothing here runs in its transaction.
//!
//! The lines are kept from a stored state: the lines themselves, each
//! unit's first line holding its row's key (`row_key`) and the counts
//! before it, and the session's [`LineState`]. A run finds the earliest
//! line a change at or after the due key can reach, and rebuilds the
//! session's units (message versions and events, in reading order) from the
//! last message at or before it; lines before that message are not
//! read. Of the rebuilt units, those equal to the ones already written keep
//! their lines; a message whose content is unchanged takes its lines from
//! the stored ones, so only new or changed messages are read from their
//! blocks. When the difference is only new units at the end, `append_seq`
//! moves; when a written unit changed, moved or disappeared, or the links
//! that compose the session changed, `rewrite_version` moves and
//! outstanding cursors go stale.
//!
//! Without a displayed anchor, a timed event goes before the first message
//! with a later clock, or at the end. Each message's first line keeps the
//! greatest clock up to that message (`time_bound`), so a run can find the
//! same boundary in already written lines.

use super::ordered::{Key, MessageRow};
#[cfg(test)]
mod tests;
use crate::content::{ContentPiece, ContentRange};
use crate::items::entry_bytes::{EntryOf, decode, encode};
use crate::items::{decode_counts, encode_counts, read_entries};
use crate::row::{Row as _, row};
use crate::writer::parses::{ROWS_PER_INSERT, insert_rows};
use crate::{Result, StoreError};
use polylogue_model::read::{
    IndexEntry, ItemCounts, MessagePlace, entry_classes, event_entry, message_entries,
};
use polylogue_model::{Message, MessageId, PromptKind, Role, SessionId, Timestamp, Usage};
use rusqlite::types::{Null, ToSqlOutput};
use rusqlite::{Connection, OptionalExtension, params};
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::fmt::Write as _;
#[cfg(test)]
pub(crate) use tests::{compute, computed_entries};

/// Its key in `summary_state`.
pub(crate) const NAME: &str = "transcript_lines";
/// Bumped when the rules change; every session's lines are written again.
pub(crate) const VERSION: i64 = 2;

row! {
    /// A session's line counters and totals, stored as the `state` of its
    /// `transcript_lines` row in `summary_state`: what cursors bind and
    /// parses page with.
    pub(crate) struct LineState {
        /// Moves when lines are added at the end.
        pub append_seq: i64,
        /// Moves when anything already written changes; stales cursors.
        pub rewrite_version: i64,
        /// Identity of the links that compose this session as a child.
        pub links: Vec<u8>,
        /// How many lines the session has.
        pub entries: i64,
        /// `transcript_line.counts` over every line.
        pub counts: Vec<u8>,
    }
}

#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<LineState>();
}

/// The session's line state, when its lines were written.
pub(crate) fn state(conn: &Connection, session_pk: i64) -> Result<Option<LineState>> {
    let bytes: Option<Option<Vec<u8>>> = conn
        .prepare_cached("SELECT state FROM summary_state WHERE name = ?1 AND session_pk = ?2")?
        .query_row(params![NAME, session_pk], |r| r.get(0))
        .optional()?;
    bytes
        .flatten()
        .map(|bytes| LineState::from_bytes(&mut bytes.as_slice()))
        .transpose()
}

/// What a run computed, for the writer to apply ([`apply`]): the lines
/// from `from` on, which replace those stored there, and the new state.
pub(crate) struct Lines {
    /// The first line replaced; `None` when no line changes.
    from: Option<i64>,
    lines: Vec<Line>,
    /// Kept units' first lines with a changed row key or time bound.
    updated_heads: Vec<UpdatedHead>,
    state: LineState,
    /// The units the run read from the session's rows.
    pub read: u64,
    /// The line the run started from, and the session's lines before it.
    pub start: i64,
    pub before: i64,
}

impl Lines {
    /// How many lines the run writes.
    #[cfg(test)]
    pub(crate) fn written(&self) -> usize {
        self.lines.len()
    }
}

struct Line {
    seq: i64,
    /// On a unit's first line: its identity, message or event, time bound,
    /// row key and the counts before it.
    head: Option<Head>,
    entry: Vec<u8>,
    class: i64,
    call_id: Option<String>,
}

struct Head {
    unit: Vec<u8>,
    message_pk: Option<i64>,
    event_pk: Option<i64>,
    time_bound: Option<i64>,
    row_key: Vec<u8>,
    counts: Vec<u8>,
}

/// The head of a written unit whose lines stay, with what the next run
/// finds it by.
struct UpdatedHead {
    seq: i64,
    row_key: Vec<u8>,
    time_bound: Option<i64>,
    message_pk: Option<i64>,
    event_pk: Option<i64>,
}

/// Writes a run's lines and state; the summary's token check has passed.
pub(crate) fn apply(tx: &Connection, session_pk: i64, lines: &Lines) -> Result<()> {
    let mut update_head = tx.prepare_cached(
        "UPDATE transcript_line SET row_key = ?3, time_bound = ?4, message_pk = ?5, event_pk = ?6
         WHERE session_pk = ?1 AND position = ?2",
    )?;
    for head in &lines.updated_heads {
        update_head.execute(params![
            session_pk,
            head.seq,
            head.row_key,
            head.time_bound,
            head.message_pk,
            head.event_pk
        ])?;
    }
    drop(update_head);
    if let Some(from) = lines.from {
        tx.prepare_cached("DELETE FROM transcript_line WHERE session_pk = ?1 AND position >= ?2")?
            .execute(params![session_pk, from])?;
        let mut rows = Vec::with_capacity(lines.lines.len().min(ROWS_PER_INSERT));
        for chunk in lines.lines.chunks(ROWS_PER_INSERT) {
            rows.extend(chunk.iter().map(|line| {
                let head = line.head.as_ref();
                [
                    ToSqlOutput::from(session_pk),
                    ToSqlOutput::from(line.seq),
                    head.map_or(Null.into(), |head| head.unit.as_slice().into()),
                    head.and_then(|head| head.message_pk)
                        .map_or(Null.into(), Into::into),
                    head.and_then(|head| head.event_pk)
                        .map_or(Null.into(), Into::into),
                    head.and_then(|head| head.time_bound)
                        .map_or(Null.into(), Into::into),
                    head.map_or(Null.into(), |head| head.row_key.as_slice().into()),
                    line.entry.as_slice().into(),
                    line.class.into(),
                    line.call_id.as_deref().map_or(Null.into(), Into::into),
                    head.map_or(Null.into(), |head| head.counts.as_slice().into()),
                ]
            }));
            insert_rows(
                tx,
                "INSERT INTO transcript_line(session_pk, position, source_key, message_pk, event_pk, time_bound,
                                             row_key, body, class, call_id, counts)",
                11,
                &rows,
            )?;
            rows.clear();
        }
    }
    // A session without lines keeps no line state, however it came to have
    // none (never had a line, or its last line moved to another session):
    // its next run starts whole and a read finds it empty.
    let state = (lines.state.entries > 0).then(|| {
        let mut state = Vec::new();
        lines.state.to_bytes(&mut state);
        state
    });
    tx.prepare_cached(
        "INSERT INTO summary_state(name, session_pk, version, state) VALUES (?1, ?2, ?3, ?4)
         ON CONFLICT(name, session_pk) DO UPDATE SET version = excluded.version, state = excluded.state",
    )?
    .execute(params![NAME, session_pk, VERSION.to_string(), state])?;
    Ok(())
}

/// Layout shares the fold's message order. Its start depends on written
/// positions as well as row keys because an event can reach back.
pub(super) struct Layout<'c> {
    conn: &'c Connection,
    session_pk: i64,
    session: String,
    state: Option<LineState>,
    links: Vec<u8>,
    changed: i64,
    build: Option<Build>,
    // Rules can change the lines while leaving their source identities intact.
    rules_changed: bool,
}

impl<'c> Layout<'c> {
    pub(super) fn new(
        conn: &'c Connection,
        session_pk: i64,
        from: &Key,
        rules_changed: bool,
    ) -> Result<Self> {
        let state = state(conn, session_pk)?;
        let start = match &state {
            None => Start::Whole,
            Some(_) if rules_changed || from.is_start() => Start::Whole,
            Some(state) => start(conn, session_pk, from, state.entries)?,
        };
        let build = match start {
            Start::Links => None,
            Start::Whole => Some(Build::new(conn, session_pk, None, from, rules_changed)?),
            Start::From(point) => Some(Build::new(conn, session_pk, Some(point), from, false)?),
        };
        let (session, changed) = conn
            .prepare_cached("SELECT id, commit_number FROM session WHERE pk = ?1")?
            .query_row([session_pk], |r| Ok((r.get(0)?, r.get(1)?)))?;
        let links = links_identity(conn, session_pk)?;
        Ok(Self {
            conn,
            session_pk,
            session,
            state,
            links,
            changed,
            build,
            rules_changed,
        })
    }

    /// First canonical message row to read, inclusive.
    pub(super) fn first(&self) -> Option<&Key> {
        self.build.as_ref().map(|build| &build.first)
    }

    pub(super) fn message(&mut self, message: &MessageRow, fields: MessageFields) -> Result<()> {
        let build = self.build.as_mut().expect("layout is reading messages");
        build.message(
            self.conn,
            self.session_pk,
            self.state.as_ref().filter(|_| !self.rules_changed),
            &self.session,
            message,
            fields,
        )
    }

    pub(super) fn finish(self) -> Result<Lines> {
        if let Some(build) = self.build {
            return build.finish(
                self.conn,
                self.session_pk,
                self.state,
                self.links,
                self.changed,
                self.rules_changed,
            );
        }
        let mut state = self
            .state
            .ok_or_else(|| StoreError::internal("a session without lines has a start"))?;
        if state.links != self.links {
            state.rewrite_version = (state.rewrite_version + 1).max(self.changed);
            state.links = self.links;
        }
        Ok(Lines {
            start: state.entries,
            before: state.entries,
            from: None,
            lines: Vec::new(),
            updated_heads: Vec::new(),
            state,
            read: 0,
        })
    }
}

/// Where a session's run starts.
enum Start {
    /// No unit was reached: only the composing links are compared.
    Links,
    Whole,
    From(StartPoint),
}

/// A written message line the run starts from: lines before it stay.
struct StartPoint {
    seq: i64,
    key: Key,
    time_bound: Option<i64>,
}

/// The last message line a change at or after `from` cannot reach,
/// which the run starts from; `end` is the session's line count.
fn start(conn: &Connection, session_pk: i64, from: &Key, end: i64) -> Result<Start> {
    // A cause outside the session's rows reached none of them.
    if *from >= Key::past_every_row() {
        return Ok(Start::Links);
    }
    // The latest line the run may start from.
    let mut limit: Option<i64> = None;
    let keep = |limit: &mut Option<i64>, seq: i64| {
        *limit = Some(limit.map_or(seq, |old: i64| old.min(seq)));
    };
    // A change at `seq` (a unit there changes, or a unit goes before it).
    let lower = |limit: &mut Option<i64>, seq: i64| keep(limit, seq - 1);
    // Units written from rows at or after `from`: those rows changed,
    // moved or went.
    let reached: Option<i64> = conn
        .prepare_cached(
            "SELECT min(position) FROM transcript_line INDEXED BY transcript_line_row
             WHERE session_pk = ?1 AND row_key >= ?2",
        )?
        .query_row(params![session_pk, from.0], |r| r.get(0))?;
    if let Some(seq) = reached {
        lower(&mut limit, seq);
    }
    // A message at or after `from` not yet written goes before the first
    // unit reached, or at the end.
    let order = from.order();
    let messages: bool = conn
        .prepare_cached(
            "SELECT EXISTS(SELECT 1 FROM message INDEXED BY message_session
                           WHERE session_pk = ?1 AND session_order >= ?2 AND duplicate_of IS NULL)",
        )?
        .query_row(params![session_pk, order], |r| r.get(0))?;
    if messages {
        lower(&mut limit, end);
    }
    // Events at or after `from`, placed where they go now.
    let mut events = conn.prepare_cached(&format!(
        "SELECT e.id, e.session_order, {EVENT_ANCHOR}, e.at
         FROM event e INDEXED BY event_session_order
         WHERE e.session_pk = ?1 AND e.session_order >= ?2"
    ))?;
    let mut rows = events.query(params![session_pk, order])?;
    // A later time places an event at the same line or a later one, so the
    // earliest time among events placed by time gives the earliest place.
    let mut earliest_timed: Option<i64> = None;
    while let Some(row) = rows.next()? {
        let id: String = row.get(0)?;
        let event_order: Vec<u8> = row.get(1)?;
        if Key::event(&event_order, &id) < *from {
            continue;
        }
        let message: Option<i64> = row.get(2)?;
        let at: Option<i64> = row.get(3)?;
        match (message, at) {
            // After the message it follows, which stays as it was unless it
            // changed itself.
            (Some(message), _) => {
                if let Some(seq) = header(conn, session_pk, message)? {
                    keep(&mut limit, seq);
                }
            }
            (None, Some(at)) => {
                earliest_timed = Some(earliest_timed.map_or(at, |old| old.min(at)));
            }
            // At the end.
            (None, None) => lower(&mut limit, end),
        }
    }
    drop(rows);
    if let Some(at) = earliest_timed {
        keep(&mut limit, timed_place(conn, session_pk, at)?);
    }
    let Some(limit) = limit else {
        return Ok(Start::Links);
    };
    let point = conn
        .prepare_cached(
            "SELECT i.position, i.time_bound, m.session_order, m.id FROM transcript_line i
             JOIN message m ON m.pk = i.message_pk AND m.session_pk = i.session_pk
             WHERE i.session_pk = ?1 AND i.position <= ?2 AND i.message_pk IS NOT NULL
               AND m.duplicate_of IS NULL
             ORDER BY i.position DESC LIMIT 1",
        )?
        .query_row(params![session_pk, limit], |r| {
            Ok(StartPoint {
                seq: r.get(0)?,
                time_bound: r.get(1)?,
                key: Key::message(&r.get::<_, Vec<u8>>(2)?, &r.get::<_, String>(3)?),
            })
        })
        .optional()?;
    Ok(point.map_or(Start::Whole, Start::From))
}

/// The first line of a message in this session.
fn header(conn: &Connection, session_pk: i64, message_pk: i64) -> Result<Option<i64>> {
    Ok(conn
        .prepare_cached(
            "SELECT position FROM transcript_line WHERE message_pk = ?1 AND session_pk = ?2",
        )?
        .query_row(params![message_pk, session_pk], |r| r.get(0))
        .optional()?)
}

/// The last message header before this event, or -1 when the event goes
/// before the first message.
fn timed_place(conn: &Connection, session_pk: i64, at: i64) -> Result<i64> {
    Ok(conn
        .prepare_cached(
            "SELECT position FROM transcript_line
             WHERE session_pk = ?1 AND message_pk IS NOT NULL
               AND (time_bound IS NULL OR time_bound <= ?2)
             ORDER BY position DESC LIMIT 1",
        )?
        .query_row(params![session_pk, at], |r| r.get(0))
        .optional()?
        .unwrap_or(-1))
}

/// A unit: a message version or an event, in reading order.
enum Unit {
    Message {
        pk: i64,
        id: String,
        key: Key,
        at: Option<i64>,
        /// Names the message's content and the row fields its lines read.
        content: [u8; 32],
        place: MessagePlace,
        time_bound: Option<i64>,
    },
    Event {
        pk: i64,
        id: String,
        key: Key,
        kind: String,
        at: Option<i64>,
        data_bytes: u64,
        data: Option<Vec<u8>>,
    },
    /// An unchanged event the run takes from its line as stored.
    Kept {
        pk: i64,
        id: String,
        key: Key,
        identity: Vec<u8>,
        entry: Vec<u8>,
        call_id: Option<String>,
    },
}

impl Unit {
    /// The identity of the lines this unit stores. It names the message or
    /// event by its natural key, not its row key, so an index holds the same
    /// identities whatever order its rows were written in. A message's is
    /// its content's identity followed by its place and time, which its
    /// lines take from its row.
    fn identity(&self) -> Result<Vec<u8>> {
        match self {
            Self::Message {
                content, place, at, ..
            } => {
                let mut out = content.to_vec();
                out.extend([
                    match place.active_path {
                        None => 2,
                        Some(true) => 1,
                        Some(false) => 0,
                    },
                    u8::from(place.branch_point),
                ]);
                if let Some(at) = at {
                    out.extend(at.to_be_bytes());
                }
                Ok(out)
            }
            Self::Event {
                id,
                kind,
                at,
                data_bytes,
                data,
                ..
            } => event_identity(
                id,
                &event_item(id, kind, *at, *data_bytes, data.as_deref())?,
            ),
            Self::Kept { identity, .. } => Ok(identity.clone()),
        }
    }

    /// The columns of the unit's first line that locate it.
    fn columns(&self) -> (Option<i64>, Option<i64>, Option<i64>) {
        match self {
            Self::Message { pk, time_bound, .. } => (Some(*pk), None, *time_bound),
            Self::Event { pk, .. } | Self::Kept { pk, .. } => (None, Some(*pk), None),
        }
    }

    fn key(&self) -> &Key {
        match self {
            Self::Message { key, .. } | Self::Event { key, .. } | Self::Kept { key, .. } => key,
        }
    }
}

/// Message fields only layout reads. The driver borrows the rest of the
/// header and the spans of its blocks from the same row as the folds.
pub(super) struct MessageFields {
    role: String,
    version: Option<Vec<u8>>,
    tokens: [Option<i64>; 3],
    place: MessagePlace,
}

impl MessageFields {
    pub(super) const COLUMNS: &str = "m.role, m.version_hash,
        m.input_tokens, m.cache_read_tokens, m.cache_write_tokens, m.on_active_path,
        CASE WHEN m.duplicate_of IS NULL THEN EXISTS(
            SELECT 1 FROM message c INDEXED BY message_parent
            WHERE c.session_pk = m.session_pk AND c.parent_id = m.id
              AND c.duplicate_of IS NULL LIMIT 1 OFFSET 1
        ) ELSE 0 END";

    pub(super) fn read(row: &rusqlite::Row<'_>, at: usize) -> rusqlite::Result<Self> {
        Ok(Self {
            role: row.get(at)?,
            version: row.get(at + 1)?,
            tokens: [row.get(at + 2)?, row.get(at + 3)?, row.get(at + 4)?],
            place: MessagePlace {
                active_path: (row.get::<_, Option<i64>>(at + 5)? == Some(0)).then_some(false),
                branch_point: row.get(at + 6)?,
            },
        })
    }

    fn content(&self, message: &MessageRow) -> [u8; 32] {
        let mut digest = blake3::Hasher::new();
        digest.update(b"message\0");
        digest.update(message.id.as_bytes());
        digest.update(b"\0");
        match &self.version {
            Some(version) => {
                digest.update(version);
            }
            None => {
                let last = message
                    .blocks
                    .iter()
                    .map(|block| block.pk)
                    .max()
                    .unwrap_or(0);
                digest.update(format!("{}:{last}", message.blocks.len()).as_bytes());
            }
        }
        for value in [
            Some(self.role.as_str()),
            message.prompt_kind.as_deref(),
            message.model.as_deref(),
        ] {
            digest.update(b"\0");
            digest.update(value.unwrap_or("").as_bytes());
        }
        digest.update(b"\0");
        // Keep the identity's original ordinal encoding, including holes in
        // partial occurrences and the empty list for a message without blocks.
        let ordinal =
            |block: &super::ordered::BlockRow| block.layout.as_ref().expect("layout block").ordinal;
        match message.blocks.as_slice() {
            [] => {}
            [block] if ordinal(block) == 0 => {
                digest.update(b"0");
            }
            blocks => {
                let mut shown = String::new();
                for (n, block) in blocks.iter().enumerate() {
                    if n > 0 {
                        shown.push(',');
                    }
                    write!(&mut shown, "{}", ordinal(block)).expect("write to string");
                }
                digest.update(shown.as_bytes());
            }
        }
        for value in self.tokens {
            digest.update(&value.map_or([0xFF; 9], |n| {
                let mut bytes = [0; 9];
                bytes[1..].copy_from_slice(&n.to_be_bytes());
                bytes
            }));
        }
        *digest.finalize().as_bytes()
    }
}

pub(super) struct BlockFields {
    ordinal: u64,
    piece: ContentPiece,
    text: Option<ContentRange>,
}

impl BlockFields {
    pub(super) fn read(row: &rusqlite::Row<'_>, at: usize) -> rusqlite::Result<Self> {
        let ordinal = match row.get::<_, Option<String>>(at + 1)? {
            Some(source) => crate::encoding::source_ordinal(&source).map_err(|error| {
                rusqlite::Error::FromSqlConversionFailure(
                    at + 1,
                    rusqlite::types::Type::Text,
                    Box::new(error),
                )
            })?,
            None => row.get(at)?,
        };
        Ok(Self {
            ordinal,
            piece: ContentPiece::of(row, at + 2)?,
            text: match row.get(at + 6)? {
                Some(group) => Some(ContentRange {
                    group,
                    start: row.get(at + 7)?,
                    length: row.get(at + 8)?,
                }),
                None => None,
            },
        })
    }
}

/// An event as the units place it: where it goes, and what it stores.
struct EventRow {
    pk: i64,
    id: String,
    order: Vec<u8>,
    at: Option<i64>,
    anchor: Option<i64>,
    seq: i64,
    body: EventBody,
}

enum EventBody {
    /// Read from the event row.
    Read {
        kind: String,
        data_bytes: u64,
        data: Option<Vec<u8>>,
        /// Where `data` is stored, until it is read.
        data_at: Option<crate::content::ContentRange>,
    },
    /// An unchanged event: its stored identity and entry stand for its row.
    Kept {
        identity: Vec<u8>,
        entry: Vec<u8>,
        call_id: Option<String>,
    },
}

impl EventRow {
    fn unit(self) -> Unit {
        let key = Key::event(&self.order, &self.id);
        match self.body {
            EventBody::Read {
                kind,
                data_bytes,
                data,
                ..
            } => Unit::Event {
                pk: self.pk,
                id: self.id,
                key,
                kind,
                at: self.at,
                data_bytes,
                data,
            },
            EventBody::Kept {
                identity,
                entry,
                call_id,
            } => Unit::Kept {
                pk: self.pk,
                id: self.id,
                key,
                identity,
                entry,
                call_id,
            },
        }
    }
}

/// An anchor has a place only among the messages this transcript shows.
const EVENT_ANCHOR: &str = "(SELECT m.pk FROM message m WHERE m.id = e.after_message_id
    AND m.session_pk = e.session_pk AND m.duplicate_of IS NULL)";

/// What the line runs of this process read and wrote: what a test counts
/// to show a run's cost follows what its change reached.
#[cfg(any(test, feature = "fixture"))]
pub(crate) mod counted {
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Event rows read from the event table.
    pub(super) static EVENT_ROWS: AtomicU64 = AtomicU64::new(0);
    /// Units (messages and events) a run placed.
    pub(super) static UNITS: AtomicU64 = AtomicU64::new(0);
    /// Messages whose lines were made from their blocks, not taken from
    /// their stored lines.
    pub(super) static BODIES: AtomicU64 = AtomicU64::new(0);
    /// Lines written.
    pub(super) static LINES: AtomicU64 = AtomicU64::new(0);

    /// The counts so far: event rows, units, message bodies, lines written.
    #[cfg(test)]
    pub(crate) fn now() -> [u64; 4] {
        [&EVENT_ROWS, &UNITS, &BODIES, &LINES].map(|n| n.load(Ordering::Relaxed))
    }

    pub(super) fn add(counter: &AtomicU64, n: u64) {
        counter.fetch_add(n, Ordering::Relaxed);
    }
}

fn event_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<EventRow> {
    #[cfg(any(test, feature = "fixture"))]
    counted::add(&counted::EVENT_ROWS, 1);
    Ok(EventRow {
        pk: row.get(0)?,
        id: row.get(1)?,
        at: row.get(3)?,
        anchor: row.get(5)?,
        seq: row.get(6)?,
        order: row.get(10)?,
        body: EventBody::Read {
            kind: row.get(2)?,
            data_bytes: row.get::<_, i64>(4)?.max(0) as u64,
            data: None,
            data_at: match row.get::<_, Option<i64>>(7)? {
                Some(group) => Some(crate::content::ContentRange {
                    group,
                    start: row.get(8)?,
                    length: row.get(9)?,
                }),
                None => None,
            },
        },
    })
}

/// Reads the data of the events whose line holds it.
fn read_data<'e>(
    conn: &Connection,
    events: impl IntoIterator<Item = &'e mut EventRow>,
) -> Result<()> {
    let mut reader = crate::content::Reader::default();
    for event in events {
        if let EventBody::Read { data, data_at, .. } = &mut event.body
            && let Some(at) = data_at.take()
        {
            *data = Some(reader.bytes(conn, at)?.to_vec());
        }
    }
    Ok(())
}

/// The events that can be placed from `point` on, in stored order: those
/// following a loaded message, the changed ones, and the rest of those
/// written from the start point on. The rest are unchanged, so they are
/// placed after the start point again (nothing before it changed); their
/// place comes from the event's primary-key row and what the lines store
/// about it. Only changed events read their content.
fn events_from(
    conn: &Connection,
    session_pk: i64,
    point: Option<&StartPoint>,
    extra: &BTreeSet<i64>,
) -> Result<Vec<EventRow>> {
    // Read the data only for the event kinds whose line holds it.
    let columns = format!(
        "e.pk, e.id, e.kind, e.at, e.data_length, {EVENT_ANCHOR}, e.position,
         CASE WHEN e.kind IN ('compaction','microcompaction') THEN e.content_group END,
         e.content_start + e.content_length, e.data_length, e.session_order"
    );
    let Some(point) = point else {
        let mut events: Vec<EventRow> = conn
            .prepare_cached(&format!(
                "SELECT {columns} FROM event e INDEXED BY event_session
                 WHERE e.session_pk = ?1 ORDER BY e.position, e.id"
            ))?
            .query_map([session_pk], event_row)?
            .collect::<rusqlite::Result<_>>()?;
        read_data(conn, &mut events)?;
        return Ok(events);
    };
    let mut found: HashMap<i64, EventRow> = HashMap::new();
    // Walk the anchor range on the message index. Only events need to
    // be loaded here: the message body and its layout fields follow in the
    // shared ordered stream.
    let mut following = conn.prepare_cached(&format!(
        "SELECT {columns}
         FROM message m INDEXED BY message_session
         CROSS JOIN event e INDEXED BY event_after_id ON e.after_message_id = m.id
         WHERE m.session_pk = ?1 AND m.duplicate_of IS NULL AND e.session_pk = ?1
           AND (m.session_order, m.id) >= (?2, ?3)"
    ))?;
    for event in following.query_map(
        params![session_pk, point.key.order(), point.key.message_id()],
        event_row,
    )? {
        let event = event?;
        found.insert(event.pk, event);
    }
    let mut by_pk = conn.prepare_cached(&format!(
        "SELECT {columns} FROM event e WHERE e.pk = ?1 AND e.session_pk = ?2"
    ))?;
    for &pk in extra {
        if found.contains_key(&pk) {
            continue;
        }
        if let Some(event) = by_pk
            .query_row(params![pk, session_pk], event_row)
            .optional()?
        {
            found.insert(pk, event);
        }
    }
    // Each written event's key, with its stored identity, entry and call ID.
    let written: Vec<(i64, EventBody)> = conn
        .prepare_cached(
            "SELECT event_pk, source_key, body, call_id FROM transcript_line
             WHERE session_pk = ?1 AND position >= ?2 AND event_pk IS NOT NULL",
        )?
        .query_map(params![session_pk, point.seq], |row| {
            Ok((
                row.get(0)?,
                EventBody::Kept {
                    identity: row.get(1)?,
                    entry: row.get(2)?,
                    call_id: row.get(3)?,
                },
            ))
        })?
        .collect::<rusqlite::Result<_>>()?;
    let mut placed = conn.prepare_cached(&format!(
        "SELECT e.id, e.at, {EVENT_ANCHOR}, e.position, e.session_order
         FROM event e WHERE e.session_pk = ?1 AND e.pk = ?2"
    ))?;
    for (pk, body) in written {
        if found.contains_key(&pk) || extra.contains(&pk) {
            continue;
        }
        // An unchanged written event is still in the session; one that is
        // not was changed, and its row key reached the due mark.
        let event = placed
            .query_row(params![session_pk, pk], |row| {
                Ok(EventRow {
                    pk,
                    id: row.get(0)?,
                    at: row.get(1)?,
                    anchor: row.get(2)?,
                    seq: row.get(3)?,
                    order: row.get(4)?,
                    body,
                })
            })
            .optional()?
            .ok_or_else(|| {
                StoreError::internal(format!(
                    "written event {pk} left session {session_pk} unmarked"
                ))
            })?;
        found.insert(pk, event);
    }
    let mut events: Vec<EventRow> = found.into_values().collect();
    events.sort_by(|a, b| (a.seq, &a.id).cmp(&(b.seq, &b.id)));
    read_data(conn, &mut events)?;
    Ok(events)
}

/// The events a change at or after `from` reached: those whose row key is
/// at or after it now, and those written from a row key at or after it.
fn reached_events(conn: &Connection, session_pk: i64, from: &Key) -> Result<BTreeSet<i64>> {
    let mut out = BTreeSet::new();
    let mut now = conn.prepare_cached(
        "SELECT pk, id, session_order FROM event INDEXED BY event_session_order
         WHERE session_pk = ?1 AND session_order >= ?2",
    )?;
    let mut rows = now.query(params![session_pk, from.order()])?;
    while let Some(row) = rows.next()? {
        let order: Vec<u8> = row.get(2)?;
        if Key::event(&order, &row.get::<_, String>(1)?) >= *from {
            out.insert(row.get(0)?);
        }
    }
    drop(rows);
    let written = conn
        .prepare_cached(
            "SELECT event_pk FROM transcript_line INDEXED BY transcript_line_row
             WHERE session_pk = ?1 AND row_key >= ?2 AND event_pk IS NOT NULL",
        )?
        .query_map(params![session_pk, from.0], |r| r.get::<_, i64>(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    out.extend(written);
    Ok(out)
}

/// A unit already written from the run's start on: where it is and its
/// identity.
struct WrittenLine {
    seq: i64,
    unit: Vec<u8>,
    message_pk: Option<i64>,
    event_pk: Option<i64>,
    row_key: Option<Vec<u8>>,
    time_bound: Option<i64>,
}

/// The written suffix and the events to place around its ordered messages.
struct Build {
    first: Key,
    first_seq: i64,
    time_bound: Option<i64>,
    after: HashMap<i64, Vec<Unit>>,
    timed: VecDeque<(i64, Unit)>,
    trailing: Vec<Unit>,
    written: Vec<WrittenLine>,
    stored: HashMap<i64, usize>,
    same: usize,
    read: u64,
    next: i64,
    running: Option<ItemCounts>,
    updated_heads: Vec<UpdatedHead>,
    lines: Vec<Line>,
    content: crate::content::Reader,
    grew: bool,
    header_moved: bool,
    extended: bool,
}

impl Build {
    fn new(
        conn: &Connection,
        session_pk: i64,
        point: Option<StartPoint>,
        from: &Key,
        rules_changed: bool,
    ) -> Result<Self> {
        let first_seq = point.as_ref().map_or(0, |point| point.seq);
        let extra = if point.is_some() {
            reached_events(conn, session_pk, from)?
        } else {
            BTreeSet::new()
        };
        let events = events_from(conn, session_pk, point.as_ref(), &extra)?;
        let mut after: HashMap<i64, Vec<Unit>> = HashMap::new();
        let mut timed = Vec::new();
        let mut trailing = Vec::new();
        for event in events {
            match (event.anchor, event.at) {
                (Some(pk), _) => after.entry(pk).or_default().push(event.unit()),
                (None, Some(at)) => timed.push((at, event.unit())),
                (None, None) => trailing.push(event.unit()),
            }
        }
        timed.sort_by_key(|(at, _)| *at);
        let written: Vec<WrittenLine> = if rules_changed {
            Vec::new()
        } else {
            conn
            .prepare_cached(
                "SELECT position, source_key, message_pk, event_pk, row_key, time_bound FROM transcript_line
                 WHERE session_pk = ?1 AND position >= ?2 AND source_key IS NOT NULL ORDER BY position",
            )?
            .query_map(params![session_pk, first_seq], |row| {
                Ok(WrittenLine {
                    seq: row.get(0)?,
                    unit: row.get(1)?,
                    message_pk: row.get(2)?,
                    event_pk: row.get(3)?,
                    row_key: row.get(4)?,
                    time_bound: row.get(5)?,
                })
            })?
            .collect::<rusqlite::Result<_>>()?
        };
        let stored = written
            .iter()
            .enumerate()
            .filter_map(|(n, unit)| unit.message_pk.map(|pk| (pk, n)))
            .collect();
        let time_bound = point.as_ref().and_then(|point| point.time_bound);
        Ok(Self {
            first: point.map_or_else(Key::start, |point| point.key),
            time_bound,
            first_seq,
            after,
            timed: timed.into(),
            trailing,
            written,
            stored,
            same: 0,
            read: 0,
            next: first_seq,
            running: None,
            updated_heads: Vec::new(),
            lines: Vec::new(),
            content: Default::default(),
            grew: false,
            header_moved: false,
            extended: false,
        })
    }

    fn message(
        &mut self,
        conn: &Connection,
        session_pk: i64,
        state: Option<&LineState>,
        session: &str,
        message: &MessageRow,
        fields: MessageFields,
    ) -> Result<()> {
        if let Some(at) = message.at {
            while self.timed.front().is_some_and(|(time, _)| *time < at) {
                let (_, event) = self.timed.pop_front().expect("peeked");
                self.emit(conn, session_pk, state, event, None)?;
            }
        }
        self.time_bound = self.time_bound.max(message.at);
        let unit = Unit::Message {
            pk: message.pk,
            key: message.key.clone(),
            id: message.id.clone(),
            at: message.at,
            content: fields.content(message),
            place: fields.place,
            time_bound: self.time_bound,
        };
        self.emit(
            conn,
            session_pk,
            state,
            unit,
            Some((session, message, fields)),
        )?;
        if let Some(events) = self.after.remove(&message.pk) {
            for event in events {
                self.emit(conn, session_pk, state, event, None)?;
            }
        }
        Ok(())
    }

    fn emit(
        &mut self,
        conn: &Connection,
        session_pk: i64,
        state: Option<&LineState>,
        unit: Unit,
        message: Option<(&str, &MessageRow, MessageFields)>,
    ) -> Result<()> {
        self.read += 1;
        let identity = unit.identity()?;
        let (message_pk, event_pk, time_bound) = unit.columns();
        let key = &unit.key().0;
        let end = state.map_or(0, |state| state.entries);
        let previous = self.written.get(self.same);
        if self.running.is_none() {
            if let Some(written) = previous.filter(|written| written.unit == identity) {
                self.same += 1;
                if written.row_key.as_deref() != Some(key.as_slice())
                    || written.time_bound != time_bound
                    || (written.message_pk, written.event_pk) != (message_pk, event_pk)
                {
                    self.updated_heads.push(UpdatedHead {
                        seq: written.seq,
                        row_key: key.clone(),
                        time_bound,
                        message_pk,
                        event_pk,
                    });
                }
                return Ok(());
            }
            let (next, running) = match previous {
                Some(written) => (written.seq, unit_counts(conn, session_pk, written.seq)?),
                None => (
                    end,
                    state
                        .map(|state| decode_counts(&state.counts))
                        .transpose()?
                        .unwrap_or_default(),
                ),
            };
            self.next = next;
            self.running = Some(running);
        }
        let stored = message_pk.and_then(|pk| self.stored.get(&pk)).map(|&n| {
            let unit = &self.written[n];
            (
                unit.seq,
                self.written.get(n + 1).map_or(end, |next| next.seq),
                unit.unit.as_slice(),
            )
        });
        let entries = unit_entries(conn, session_pk, &unit, stored, message, &mut self.content)?;
        if self.lines.is_empty()
            && let Some(previous) = previous.filter(|_| self.same + 1 == self.written.len())
            && (previous.message_pk, previous.event_pk) == (message_pk, event_pk)
        {
            let stored = crate::items::stored_entries(conn, session_pk, previous.seq)?;
            if extends(&stored, &entries) {
                self.grew = entries.len() > stored.len();
                self.header_moved = entries[0] != stored[0];
                self.extended = true;
            }
        }
        let running = self.running.as_mut().expect("started writing");
        let mut head = Some(Head {
            unit: identity,
            message_pk,
            event_pk,
            time_bound,
            row_key: key.clone(),
            counts: encode_counts(running),
        });
        for (entry, class) in entries.iter().zip(entry_classes(&entries)) {
            let bytes = encode(entry, head.is_none().then(|| &entries[0]))?;
            self.lines.push(Line {
                seq: self.next,
                head: head.take(),
                entry: bytes,
                class: i64::from(class.bits()),
                call_id: entry.call_id.clone(),
            });
            running.add(entry, class);
            self.next += 1;
        }
        Ok(())
    }

    fn finish(
        mut self,
        conn: &Connection,
        session_pk: i64,
        state: Option<LineState>,
        links: Vec<u8>,
        changed: i64,
        rules_changed: bool,
    ) -> Result<Lines> {
        let prior = state.as_ref().filter(|_| !rules_changed);
        while let Some((_, event)) = self.timed.pop_front() {
            self.emit(conn, session_pk, prior, event, None)?;
        }
        for event in std::mem::take(&mut self.trailing) {
            self.emit(conn, session_pk, prior, event, None)?;
        }
        let end = prior.map_or(0, |state| state.entries);
        let replaced = if rules_changed {
            Some(0)
        } else {
            self.written.get(self.same).map(|unit| unit.seq)
        };
        let (next, counts) = match self.running {
            Some(running) => (self.next, encode_counts(&running)),
            None if rules_changed => (0, encode_counts(&ItemCounts::default())),
            None => match replaced {
                // The current units end before the written ones.
                Some(seq) => (seq, encode_counts(&unit_counts(conn, session_pk, seq)?)),
                None => (
                    end,
                    encode_counts(
                        &prior
                            .map(|state| decode_counts(&state.counts))
                            .transpose()?
                            .unwrap_or_default(),
                    ),
                ),
            },
        };
        let after = self.same + usize::from(self.extended);
        let links_moved = state.as_ref().is_some_and(|state| state.links != links);
        let rewritten =
            after < self.written.len() || links_moved || rules_changed && state.is_some();
        let appended = self.grew || self.header_moved || (after as u64) < self.read;
        // A session removed and stored again never repeats an earlier
        // cursor's rewrite version.
        let (append_seq, rewrite_version) = match &state {
            None => (i64::from(appended), changed.max(1)),
            Some(state) => (
                state.append_seq + i64::from(appended && !rewritten),
                if rewritten {
                    (state.rewrite_version + 1).max(changed)
                } else {
                    state.rewrite_version
                },
            ),
        };
        #[cfg(any(test, feature = "fixture"))]
        {
            counted::add(&counted::UNITS, self.read);
            counted::add(&counted::LINES, self.lines.len() as u64);
        }
        Ok(Lines {
            from: (!self.lines.is_empty() || replaced.is_some()).then(|| replaced.unwrap_or(end)),
            lines: self.lines,
            updated_heads: self.updated_heads,
            state: LineState {
                append_seq,
                rewrite_version,
                links,
                entries: next,
                counts,
            },
            read: self.read,
            start: self.first_seq,
            before: end,
        })
    }
}

/// The counts stored on the unit whose first line is at `seq`.
fn unit_counts(conn: &Connection, session_pk: i64, seq: i64) -> Result<ItemCounts> {
    let counts: Option<Vec<u8>> = conn
        .prepare_cached(
            "SELECT counts FROM transcript_line WHERE session_pk = ?1 AND position = ?2",
        )?
        .query_row(params![session_pk, seq], |row| row.get(0))
        .optional()?
        .flatten();
    match counts {
        Some(counts) => decode_counts(&counts),
        None => Err(StoreError::stored_data(format!(
            "transcript line {seq} is not the first line of a unit"
        ))),
    }
}

/// A unit's entries: a message's from its stored lines when its content
/// is the one they were written from, otherwise from its block rows; an
/// event's from its row or its stored line.
fn unit_entries(
    conn: &Connection,
    session_pk: i64,
    unit: &Unit,
    stored: Option<(i64, i64, &[u8])>,
    message: Option<(&str, &MessageRow, MessageFields)>,
    reader: &mut crate::content::Reader,
) -> Result<Vec<IndexEntry>> {
    match unit {
        Unit::Message {
            id,
            at,
            content,
            place,
            ..
        } => {
            if let Some((seq, until, identity)) = stored
                && identity.get(..32) == Some(&content[..])
            {
                let id = MessageId::parse(id).map_err(StoreError::stored_data)?;
                let stored =
                    read_entries(conn, session_pk, seq..until, true, usize::MAX, |_| true)?;
                let mut entries: Vec<_> = stored.into_iter().map(|stored| stored.entry).collect();
                if entries.is_empty() {
                    return Err(StoreError::stored_data(format!(
                        "message {id} has no transcript lines"
                    )));
                }
                for entry in &mut entries {
                    if let polylogue_model::read::EntryKey::Message { message, .. } = &mut entry.key
                    {
                        *message = id.clone();
                    }
                    entry.at = *at;
                    entry.active_path = place.active_path;
                    entry.branch_point = place.branch_point;
                }
                return Ok(entries);
            }
            #[cfg(any(test, feature = "fixture"))]
            counted::add(&counted::BODIES, 1);
            let (session, row, fields) = message.expect("layout message");
            let (message, ordinals) = message_body(conn, reader, session, row, fields)?;
            Ok(message_entries(&message, &ordinals, *place))
        }
        Unit::Event {
            id,
            kind,
            at,
            data_bytes,
            data,
            ..
        } => Ok(vec![event_item(
            id,
            kind,
            *at,
            *data_bytes,
            data.as_deref(),
        )?]),
        Unit::Kept {
            id, entry, call_id, ..
        } => Ok(vec![decode(
            entry,
            EntryOf::Event(id.clone()),
            call_id.clone(),
        )?]),
    }
}

/// The event entry decides both the stored line and its identity.
fn event_item(
    id: &str,
    kind: &str,
    at: Option<i64>,
    data_bytes: u64,
    data: Option<&[u8]>,
) -> Result<IndexEntry> {
    let cleared = if kind == "microcompaction" {
        data.map(crate::encoding::read_json::<polylogue_model::MicrocompactionBoundary>)
            .transpose()?
            .map(|boundary| boundary.removed_calls)
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let mut entry = event_entry(id, kind, at, data_bytes, cleared);
    if kind == "compaction" {
        entry.compaction = data
            .map(crate::encoding::read_json::<polylogue_model::CompactionBoundary>)
            .transpose()?;
    }
    Ok(entry)
}

fn event_identity(id: &str, entry: &IndexEntry) -> Result<Vec<u8>> {
    let mut digest = blake3::Hasher::new();
    digest.update(b"event\0");
    digest.update(id.as_bytes());
    digest.update(b"\0");
    digest.update(&encode(entry, None)?);
    Ok(digest.finalize().as_bytes().to_vec())
}

/// A message's row and its blocks with their original ordinals: the fields
/// its lines are estimated from. Structured tool data is not read.
fn message_body(
    conn: &Connection,
    reader: &mut crate::content::Reader,
    session: &str,
    row: &MessageRow,
    fields: MessageFields,
) -> Result<(Message, Vec<u64>)> {
    let mut blocks = Vec::with_capacity(row.blocks.len());
    let mut ordinals = Vec::with_capacity(row.blocks.len());
    for block in &row.blocks {
        let block = block.layout.as_ref().expect("layout block");
        let mut body = crate::ordered_blocks::body(conn, reader, block.piece, false)?;
        if let Some(text) = block.text {
            crate::encoding::restore_text(&mut body, reader.text(conn, text)?);
        }
        blocks.push(body);
        ordinals.push(block.ordinal);
    }
    reader.release_large_group();
    let token = |n: Option<i64>| {
        n.map(u64::try_from)
            .transpose()
            .map_err(StoreError::stored_data)
    };
    let [input, cached_input, cache_write] = fields.tokens;
    let (input, cached_input, cache_write) =
        (token(input)?, token(cached_input)?, token(cache_write)?);
    let message = Message {
        id: MessageId::parse(&row.id).map_err(StoreError::stored_data)?,
        session: SessionId::parse(session).map_err(StoreError::stored_data)?,
        parent: None,
        role: crate::row::decode_name::<Role>(0, fields.role)?,
        at: row
            .at
            .map(|ms| {
                Timestamp::from_unix_ms(ms).ok_or_else(|| {
                    StoreError::stored_data(format!("stored time {ms} ms is out of range"))
                })
            })
            .transpose()?,
        at_quality: polylogue_model::TimeQuality::Unknown,
        at_precision: None,
        at_until: None,
        model: row.model.clone(),
        prompt_kind: row
            .prompt_kind
            .clone()
            .map(|kind| crate::row::decode_name::<PromptKind>(0, kind))
            .transpose()?,
        blocks,
        usage: Usage {
            input,
            cached_input,
            cache_write,
            ..Usage::default()
        },
        stop_reason: None,
        reported_cost_usd: None,
        duration_ms: None,
        production: Default::default(),
        attrs: Default::default(),
    };
    Ok((message, ordinals))
}

/// The links that compose a session as a child: a change to them changes
/// what a composed read of the session shows.
fn links_identity(conn: &Connection, session_pk: i64) -> Result<Vec<u8>> {
    let mut digest = blake3::Hasher::new();
    let mut statement = conn.prepare_cached(
        "SELECT l.parent_id, l.kind, l.reason, coalesce(l.branch_point, ''), coalesce(l.spawning_call, ''), CAST(l.copies_prefix AS TEXT)
         FROM session_link l JOIN session s ON s.id = l.child_id
         WHERE s.pk = ?1 ORDER BY l.parent_id,l.kind,l.reason,l.branch_point,l.spawning_call",
    )?;
    let mut rows = statement.query([session_pk])?;
    while let Some(row) = rows.next()? {
        for column in 0..6 {
            let value = row.get::<_, Option<String>>(column)?;
            digest.update(&[u8::from(value.is_some())]);
            if let Some(value) = value {
                digest.update(value.as_bytes());
            }
            digest.update(b"\0");
        }
    }
    let mut copies = conn.prepare_cached("SELECT DISTINCT p.parent_id FROM shared_prefix p JOIN session s ON s.id=p.child_id WHERE s.pk=?1 ORDER BY p.parent_id")?;
    let parents = copies.query_map([session_pk], |row| row.get::<_, String>(0))?;
    for parent in parents {
        digest.update(b"copied-prefix\0");
        digest.update(parent?.as_bytes());
        digest.update(b"\0");
    }
    Ok(digest.finalize().as_bytes().to_vec())
}

/// Whether `current` is `stored` with entries added at the end. The header's
/// reported context size is a figure shown on it, not a position, so a
/// usage record arriving later does not count as a rewrite.
fn extends(stored: &[IndexEntry], current: &[IndexEntry]) -> bool {
    if stored.is_empty() || current.len() < stored.len() {
        return false;
    }
    let mut header = current[0].clone();
    header.context_tokens = stored[0].context_tokens;
    header == stored[0] && current[1..stored.len()] == stored[1..]
}

/// What is stored beside each line: its class, call ID and, on a unit's
/// first line, the counts before it; then the line count and the counts
/// over every line.
#[cfg(test)]
pub(crate) type StoredColumns = (
    Vec<(
        polylogue_model::read::EntryClass,
        Option<String>,
        Option<ItemCounts>,
    )>,
    u64,
    ItemCounts,
);

#[cfg(test)]
pub(crate) fn stored_columns(conn: &Connection, session_pk: i64) -> Result<StoredColumns> {
    let mut statement = conn.prepare(
        "SELECT class, call_id, counts FROM transcript_line WHERE session_pk = ?1 ORDER BY position",
    )?;
    let mut rows = statement.query([session_pk])?;
    let mut out = Vec::new();
    while let Some(row) = rows.next()? {
        let bits: i64 = row.get(0)?;
        out.push((
            u16::try_from(bits)
                .ok()
                .and_then(polylogue_model::read::EntryClass::from_bits)
                .ok_or_else(|| StoreError::stored_data("unknown transcript line class"))?,
            row.get(1)?,
            row.get::<_, Option<Vec<u8>>>(2)?
                .map(|counts| decode_counts(&counts))
                .transpose()?,
        ));
    }
    let state = state(conn, session_pk)?
        .ok_or_else(|| StoreError::stored_data("a session has no transcript lines"))?;
    Ok((
        out,
        u64::try_from(state.entries).unwrap_or(0),
        decode_counts(&state.counts)?,
    ))
}
