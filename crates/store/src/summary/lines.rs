//! Transcript lines (`transcript_line`): per session,
//! the ordered lines a transcript can show, with token estimates and
//! running counts. Composition publishes them with the rows and message
//! marks they describe. Rule changes invalidate the parse generation.
//!
//! The lines are kept from a stored state: the lines themselves, each
//! unit's first line naming its row and holding the counts before it, and
//! the session's [`LineState`]. A run finds the earliest line a change at
//! or after the due key can reach, from the lines of the rows there now and
//! of the rows the transaction took away ([`Left`]), and rebuilds the
//! session's units (message versions and events, in reading order) from the
//! last message at or before it; lines before that message are not
//! read. Of the rebuilt units, those equal to the ones already written keep
//! their lines. Composition supplies the entries of each message it bound.
//! Other messages reuse their published lines or, when newly visible, are
//! read from their stored blocks. Appending units moves `append_seq`. When
//! a written unit changed, moved or disappeared, or the composing links
//! changed, `rewrite_version` moves and outstanding cursors go stale.
//!
//! Without a displayed anchor, a timed event goes before the first message
//! with a later clock, or at the end. Each message's first line keeps the
//! greatest clock up to that message (`time_bound`), so a run can find the
//! same boundary in already written lines.

use super::ordered::Key;
#[cfg(test)]
mod tests;
use crate::items::entry_bytes::{EntryOf, decode, encode};
use crate::items::{decode_counts, encode_counts, read_entries};
use crate::row::{Row as _, row};
use crate::writer::parses::{ROWS_PER_INSERT, insert_rows};
use crate::{Result, StoreError};
use polylogue_model::read::{
    EntryKey, IndexEntry, ItemCounts, MessagePlace, entry_classes, event_entry, message_entries,
};
use polylogue_model::{Message, MessageId, PromptKind, Role, SessionId, Timestamp, Usage};
use rusqlite::types::{Null, ToSqlOutput};
use rusqlite::{Connection, OptionalExtension, params};
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::io::Write as _;
#[cfg(test)]
pub(crate) use tests::computed_entries;

row! {
    /// Cursor versions and running totals of a nonempty transcript.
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
    let bytes: Option<Vec<u8>> = conn
        .prepare_cached("SELECT state FROM transcript_state WHERE session_pk = ?1")?
        .query_row([session_pk], |r| r.get(0))
        .optional()?;
    bytes
        .map(|bytes| LineState::from_bytes(&mut bytes.as_slice()))
        .transpose()
}

/// What a run computed, for the writer to apply ([`apply`]): the lines
/// from `from` on, which replace those stored there, and the new state.
pub(super) struct Lines {
    /// The first line replaced; `None` when no line changes.
    from: Option<i64>,
    lines: Vec<Line>,
    /// Kept units' first lines with a changed row or time bound.
    updated_heads: Vec<UpdatedHead>,
    state: LineState,
}

struct Line {
    seq: i64,
    /// On a unit's first line: its identity, message or event, time bound
    /// and the counts before it.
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
    counts: Vec<u8>,
}

/// The messages and events a transaction took out of a session (removed or
/// moved to another), by row: their lines are still written there.
#[derive(Debug, Default)]
pub(crate) struct Left {
    pub messages: Vec<i64>,
    pub events: Vec<i64>,
}

/// The head of a written unit whose lines stay, with what the next run
/// finds it by.
struct UpdatedHead {
    seq: i64,
    time_bound: Option<i64>,
    message_pk: Option<i64>,
    event_pk: Option<i64>,
}

/// Replace only the changed suffix and publish its counters.
pub(super) fn apply(tx: &Connection, session_pk: i64, lines: &Lines) -> Result<()> {
    let mut update_head = tx.prepare_cached(
        "UPDATE transcript_line SET time_bound = ?3, message_pk = ?4, event_pk = ?5
         WHERE session_pk = ?1 AND position = ?2",
    )?;
    for head in &lines.updated_heads {
        update_head.execute(params![
            session_pk,
            head.seq,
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
                    line.entry.as_slice().into(),
                    line.class.into(),
                    line.call_id.as_deref().map_or(Null.into(), Into::into),
                    head.map_or(Null.into(), |head| head.counts.as_slice().into()),
                ]
            }));
            insert_rows(
                tx,
                "INSERT INTO transcript_line(session_pk, position, source_key, message_pk, event_pk, time_bound,
                                             body, class, call_id, counts)",
                10,
                &rows,
            )?;
            rows.clear();
        }
    }
    // A session without lines keeps no line state, however it came to have
    // none (never had a line, or its last line moved to another session):
    // its next run starts whole and a read finds it empty.
    if lines.state.entries == 0 {
        tx.prepare_cached("DELETE FROM transcript_state WHERE session_pk = ?1")?
            .execute([session_pk])?;
    } else {
        let mut state = Vec::new();
        lines.state.to_bytes(&mut state);
        tx.prepare_cached(
            "INSERT INTO transcript_state(session_pk, state) VALUES (?1, ?2)
             ON CONFLICT(session_pk) DO UPDATE SET state = excluded.state
             WHERE state <> excluded.state",
        )?
        .execute(params![session_pk, state])?;
    }
    Ok(())
}

pub(crate) type ProjectedEntries = HashMap<String, Box<[IndexEntry]>>;

pub(super) fn publish(
    tx: &Connection,
    session_pk: i64,
    from: &Key,
    left: &Left,
    projected: &mut ProjectedEntries,
) -> Result<()> {
    let lines = compute(
        tx,
        session_pk,
        from,
        left,
        state(tx, session_pk)?,
        projected,
    )?;
    apply(tx, session_pk, &lines)
}

/// The whole transcript of a session that has none published. Every
/// composing transaction publishes one, except in a fill nobody reads
/// ([`super::unread_fill`]): until that fill ends its marks are not set.
pub(super) fn unpublished(conn: &Connection, session_pk: i64) -> Result<Option<Lines>> {
    if state(conn, session_pk)?.is_some() || super::unread_fill::running(conn)? {
        return Ok(None);
    }
    let lines = compute(
        conn,
        session_pk,
        &Key::start(),
        &Left::default(),
        None,
        &mut ProjectedEntries::default(),
    )?;
    Ok((lines.state.entries != 0).then_some(lines))
}

/// Start before the first affected message or event. Without a previous
/// publication the entire session comes from its composed rows.
fn compute(
    conn: &Connection,
    session_pk: i64,
    from: &Key,
    left: &Left,
    state: Option<LineState>,
    projected: &mut ProjectedEntries,
) -> Result<Lines> {
    let (session, changed): (String, i64) = conn
        .prepare_cached("SELECT id, commit_number FROM session WHERE pk = ?1")?
        .query_row([session_pk], |r| <(_, _)>::try_from(r))?;
    let links = links_identity(conn, session_pk)?;
    let mut layout = match &state {
        None => Layout::new(conn, session_pk, None, from, left, false)?,
        Some(_) if from.is_start() => Layout::new(conn, session_pk, None, from, left, true)?,
        Some(state) => match start(conn, session_pk, from, left, state.entries)? {
            Start::Links => {
                let mut state = state.clone();
                if state.links != links {
                    state.rewrite_version = (state.rewrite_version + 1).max(changed);
                    state.links = links;
                }
                return Ok(Lines {
                    from: None,
                    lines: Vec::new(),
                    updated_heads: Vec::new(),
                    state,
                });
            }
            Start::Whole => Layout::new(conn, session_pk, None, from, left, true)?,
            Start::From(point) => Layout::new(conn, session_pk, Some(point), from, left, true)?,
        },
    };
    layout.messages(conn, session_pk, state.as_ref(), &session, projected)?;
    layout.finish(conn, session_pk, state, links, changed)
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
fn start(conn: &Connection, session_pk: i64, from: &Key, left: &Left, end: i64) -> Result<Start> {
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
    // Units written from rows at or after `from`: those there now, and
    // those that left. A row that changed or moved within the session was
    // at or after `from` before and is now, since both its places lower
    // the due key.
    for seq in reached_lines(conn, session_pk, from, left)? {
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

/// The earliest line of the written messages and events at or after `from`,
/// and the lines of those that left. A message that moved still has the
/// line of its earlier place, so the first by order need not be the first
/// written.
fn reached_lines(conn: &Connection, session_pk: i64, from: &Key, left: &Left) -> Result<Vec<i64>> {
    let message: Option<i64> = conn
        .prepare_cached(
            "SELECT min(i.position) FROM message m INDEXED BY message_session
             CROSS JOIN transcript_line i INDEXED BY transcript_line_message
               ON i.message_pk = m.pk AND i.session_pk = m.session_pk
             WHERE m.session_pk = ?1 AND m.session_order >= ?2",
        )?
        .query_row(params![session_pk, from.order()], |r| r.get(0))?;
    let event: Option<i64> = conn
        .prepare_cached(
            "SELECT min(i.position) FROM event e INDEXED BY event_session_order
             CROSS JOIN transcript_line i INDEXED BY transcript_line_event
               ON i.event_pk = e.pk AND i.session_pk = e.session_pk
             WHERE e.session_pk = ?1 AND e.session_order >= ?2",
        )?
        .query_row(params![session_pk, from.order()], |r| r.get(0))?;
    let mut out: Vec<i64> = message.into_iter().chain(event).collect();
    for &pk in &left.messages {
        out.extend(header(conn, session_pk, pk)?);
    }
    let mut written = conn.prepare_cached(
        "SELECT position FROM transcript_line WHERE event_pk = ?1 AND session_pk = ?2",
    )?;
    for &pk in &left.events {
        out.extend(
            written
                .query_row(params![pk, session_pk], |r| r.get::<_, i64>(0))
                .optional()?,
        );
    }
    Ok(out)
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
        at: Option<i64>,
        /// Names the message's content and the row fields its lines read.
        content: [u8; 32],
        place: MessagePlace,
        time_bound: Option<i64>,
    },
    Event {
        pk: i64,
        id: String,
        kind: String,
        at: Option<i64>,
        data_bytes: u64,
        data: Option<Vec<u8>>,
    },
    /// An unchanged event the run takes from its line as stored.
    Kept {
        pk: i64,
        id: String,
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
}

/// Projected entries already name their original ordinals. For retained
/// messages only the ordinals are needed to check for reusable lines.
enum MessageSource {
    Projected(Box<[IndexEntry]>),
    Stored(Vec<u64>),
}

struct MessageRow {
    pk: i64,
    id: String,
    at: Option<i64>,
    prompt_kind: Option<String>,
    model: Option<String>,
    role: String,
    version: Vec<u8>,
    tokens: [Option<i64>; 3],
    place: MessagePlace,
    source: MessageSource,
}

impl MessageRow {
    fn content(&self) -> [u8; 32] {
        let mut digest = blake3::Hasher::new();
        digest.update(b"message\0");
        digest.update(self.id.as_bytes());
        digest.update(b"\0");
        digest.update(&self.version);
        for value in [
            Some(self.role.as_str()),
            self.prompt_kind.as_deref(),
            self.model.as_deref(),
        ] {
            digest.update(b"\0");
            digest.update(value.unwrap_or("").as_bytes());
        }
        digest.update(b"\0");
        // Keep the identity's original ordinal encoding, including holes in
        // partial occurrences and the empty list for a message without blocks.
        let mut first = true;
        let mut add = |ordinal: u64| {
            if !first {
                digest.update(b",");
            }
            first = false;
            if ordinal == 0 {
                digest.update(b"0");
            } else {
                write!(&mut digest, "{ordinal}").expect("write to hasher");
            }
        };
        match &self.source {
            MessageSource::Projected(entries) => {
                for entry in entries {
                    if let EntryKey::Message {
                        block: Some(ordinal),
                        ..
                    } = entry.key
                    {
                        add(ordinal);
                    }
                }
            }
            MessageSource::Stored(ordinals) => ordinals.iter().copied().for_each(add),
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

/// An event as the units place it: where it goes, and what it stores.
struct EventRow {
    pk: i64,
    id: String,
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
        match self.body {
            EventBody::Read {
                kind,
                data_bytes,
                data,
                ..
            } => Unit::Event {
                pk: self.pk,
                id: self.id,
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
    /// Message bodies reconstructed from stored blocks during layout.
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
    let data_length: i64 = row.get(6)?;
    Ok(EventRow {
        pk: row.get(0)?,
        id: row.get(1)?,
        at: row.get(3)?,
        anchor: row.get(4)?,
        seq: row.get(5)?,
        body: EventBody::Read {
            kind: row.get(2)?,
            data_bytes: data_length.max(0) as u64,
            data: None,
            data_at: match row.get::<_, Option<i64>>(7)? {
                Some(group) => Some(crate::content::ContentRange {
                    group,
                    start: row.get(8)?,
                    length: data_length,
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
    // Compaction texts of one session share content groups: keep them
    // decoded across the session's events.
    let mut reader = crate::content::Reader::with_group_cache();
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
    let columns = |anchor: &str| {
        format!(
            "e.pk, e.id, e.kind, e.at, {anchor}, e.position, s.data_length,
             CASE WHEN e.kind IN ('compaction','microcompaction') THEN s.content_group END,
             s.content_start + s.content_length"
        )
    };
    const SOURCE: &str = "JOIN event_parse s ON s.pk = e.statement_pk";
    let Some(point) = point else {
        let mut events: Vec<EventRow> = conn
            .prepare_cached(&format!(
                "SELECT {} FROM event e INDEXED BY event_session {SOURCE}
                 WHERE e.session_pk = ?1 ORDER BY e.position, e.id",
                columns(EVENT_ANCHOR),
            ))?
            .query_map([session_pk], event_row)?
            .collect::<rusqlite::Result<_>>()?;
        read_data(conn, &mut events)?;
        return Ok(events);
    };
    let mut found: HashMap<i64, EventRow> = HashMap::new();
    // Walk the anchor range on the message index. Only events need to
    // be loaded here: the message body and its layout fields follow in the
    // message scan.
    let mut following = conn.prepare_cached(&format!(
        "SELECT {}
         FROM message m INDEXED BY message_session
         CROSS JOIN event e INDEXED BY event_after_id ON e.after_message_id = m.id
         {SOURCE}
         WHERE m.session_pk = ?1 AND m.duplicate_of IS NULL AND e.session_pk = ?1
           AND (m.session_order, m.id) >= (?2, ?3)",
        columns("m.pk"),
    ))?;
    for event in following.query_map(
        params![session_pk, point.key.order(), point.key.message_id()],
        event_row,
    )? {
        let event = event?;
        found.insert(event.pk, event);
    }
    let mut by_pk = conn.prepare_cached(&format!(
        "SELECT {} FROM event e {SOURCE} WHERE e.pk = ?1 AND e.session_pk = ?2",
        columns(EVENT_ANCHOR),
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
        "SELECT e.id, e.at, {EVENT_ANCHOR}, e.position
         FROM event e WHERE e.session_pk = ?1 AND e.pk = ?2"
    ))?;
    for (pk, body) in written {
        if found.contains_key(&pk) || extra.contains(&pk) {
            continue;
        }
        // An unchanged written event is still in the session; one that is
        // not has left it.
        let event = placed
            .query_row(params![session_pk, pk], |row| {
                Ok(EventRow {
                    pk,
                    id: row.get(0)?,
                    at: row.get(1)?,
                    anchor: row.get(2)?,
                    seq: row.get(3)?,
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
/// at or after it, and those that left the session.
fn reached_events(
    conn: &Connection,
    session_pk: i64,
    from: &Key,
    left: &Left,
) -> Result<BTreeSet<i64>> {
    let mut out: BTreeSet<i64> = left.events.iter().copied().collect();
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
    Ok(out)
}

/// A unit already written from the run's start on: where it is and its
/// identity.
struct WrittenLine {
    seq: i64,
    unit: Vec<u8>,
    message_pk: Option<i64>,
    event_pk: Option<i64>,
    time_bound: Option<i64>,
}

/// The written suffix and the events to place around its ordered messages.
struct Layout {
    first: Key,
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

impl Layout {
    fn new(
        conn: &Connection,
        session_pk: i64,
        point: Option<StartPoint>,
        from: &Key,
        left: &Left,
        reuse: bool,
    ) -> Result<Self> {
        let first_seq = point.as_ref().map_or(0, |point| point.seq);
        let extra = if point.is_some() {
            reached_events(conn, session_pk, from, left)?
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
        let written: Vec<WrittenLine> = if !reuse {
            Vec::new()
        } else {
            conn
            .prepare_cached(
                "SELECT position, source_key, message_pk, event_pk, time_bound FROM transcript_line
                 WHERE session_pk = ?1 AND position >= ?2 AND source_key IS NOT NULL ORDER BY position",
            )?
            .query_map(params![session_pk, first_seq], |row| {
                Ok(WrittenLine {
                    seq: row.get(0)?,
                    unit: row.get(1)?,
                    message_pk: row.get(2)?,
                    event_pk: row.get(3)?,
                    time_bound: row.get(4)?,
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

    /// Stream the affected messages in canonical order. An event may pull
    /// the start earlier than the changed row. Do not read any fold state.
    fn messages(
        &mut self,
        conn: &Connection,
        session_pk: i64,
        state: Option<&LineState>,
        session: &str,
        projected: &mut ProjectedEntries,
    ) -> Result<()> {
        let mut messages = conn.prepare_cached(
            "SELECT m.pk, m.id, m.at, m.prompt_kind, m.model, m.role, s.hash,
                    m.input_tokens, m.cache_read_tokens, m.cache_write_tokens, m.on_active_path,
                    EXISTS(SELECT 1 FROM message c INDEXED BY message_parent
                           WHERE c.session_pk=m.session_pk AND c.parent_id=m.id
                             AND c.duplicate_of IS NULL LIMIT 1 OFFSET 1)
             FROM message m INDEXED BY message_session
             JOIN message_parse s ON s.pk=m.statement_pk
             WHERE m.session_pk=?1 AND (m.session_order,m.id) >= (?2,?3)
               AND m.duplicate_of IS NULL
             ORDER BY m.session_order,m.id",
        )?;
        let mut blocks = conn.prepare_cached(
            "SELECT position, source_position FROM block WHERE message_pk=?1 ORDER BY position",
        )?;
        let mut rows = messages.query(params![
            session_pk,
            self.first.order(),
            self.first.message_id().unwrap_or("")
        ])?;
        while let Some(row) = rows.next()? {
            let pk: i64 = row.get(0)?;
            let id: String = row.get(1)?;
            let source = match projected.remove(&id) {
                Some(entries) => MessageSource::Projected(entries),
                None => {
                    let mut ordinals = Vec::new();
                    let mut rows = blocks.query([pk])?;
                    while let Some(block) = rows.next()? {
                        ordinals.push(match block.get::<_, Option<String>>(1)? {
                            Some(source) => crate::encoding::source_ordinal(&source)?,
                            None => block.get(0)?,
                        });
                    }
                    MessageSource::Stored(ordinals)
                }
            };
            let message = MessageRow {
                pk,
                id,
                at: row.get(2)?,
                prompt_kind: row.get(3)?,
                model: row.get(4)?,
                role: row.get(5)?,
                version: row.get(6)?,
                tokens: [row.get(7)?, row.get(8)?, row.get(9)?],
                place: MessagePlace {
                    active_path: (row.get::<_, Option<i64>>(10)? == Some(0)).then_some(false),
                    branch_point: row.get(11)?,
                },
                source,
            };
            self.message(conn, session_pk, state, session, message)?;
        }
        Ok(())
    }

    fn message(
        &mut self,
        conn: &Connection,
        session_pk: i64,
        state: Option<&LineState>,
        session: &str,
        message: MessageRow,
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
            at: message.at,
            content: message.content(),
            place: message.place,
            time_bound: self.time_bound,
        };
        let pk = message.pk;
        self.emit(conn, session_pk, state, unit, Some((session, message)))?;
        if let Some(events) = self.after.remove(&pk) {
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
        message: Option<(&str, MessageRow)>,
    ) -> Result<()> {
        self.read += 1;
        let identity = unit.identity()?;
        let (message_pk, event_pk, time_bound) = unit.columns();
        let end = state.map_or(0, |state| state.entries);
        let previous = self.written.get(self.same);
        if self.running.is_none() {
            if let Some(written) = previous.filter(|written| written.unit == identity) {
                self.same += 1;
                if written.time_bound != time_bound
                    || (written.message_pk, written.event_pk) != (message_pk, event_pk)
                {
                    self.updated_heads.push(UpdatedHead {
                        seq: written.seq,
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
    ) -> Result<Lines> {
        let prior = state.as_ref();
        while let Some((_, event)) = self.timed.pop_front() {
            self.emit(conn, session_pk, prior, event, None)?;
        }
        for event in std::mem::take(&mut self.trailing) {
            self.emit(conn, session_pk, prior, event, None)?;
        }
        let end = prior.map_or(0, |state| state.entries);
        let replaced = self.written.get(self.same).map(|unit| unit.seq);
        let (next, counts) = match self.running {
            Some(running) => (self.next, encode_counts(&running)),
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
        let rewritten = after < self.written.len() || links_moved;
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

/// Place the projected or reusable entries. A previously hidden message
/// may have neither, in which case its stored rows supply the body.
fn unit_entries(
    conn: &Connection,
    session_pk: i64,
    unit: &Unit,
    stored: Option<(i64, i64, &[u8])>,
    message: Option<(&str, MessageRow)>,
    reader: &mut crate::content::Reader,
) -> Result<Vec<IndexEntry>> {
    match unit {
        Unit::Message {
            at, content, place, ..
        } => {
            let (session, row) = message.expect("layout message");
            let mut entries = match row.source {
                MessageSource::Projected(entries) => entries.into_vec(),
                MessageSource::Stored(ref ordinals) => {
                    let Some((seq, until, _)) =
                        stored.filter(|(_, _, identity)| identity.get(..32) == Some(&content[..]))
                    else {
                        let message = message_body(conn, reader, session, &row)?;
                        return Ok(message_entries(&message, ordinals, *place));
                    };
                    // The stored run was selected by this row's pk and
                    // read_entries joins that same row for the shown ID.
                    let stored =
                        read_entries(conn, session_pk, seq..until, true, usize::MAX, |_| true)?;
                    if stored.is_empty() {
                        return Err(StoreError::stored_data(format!(
                            "message {} has no transcript lines",
                            row.id
                        )));
                    }
                    stored.into_iter().map(|stored| stored.entry).collect()
                }
            };
            for entry in &mut entries {
                entry.at = *at;
                entry.active_path = place.active_path;
                entry.branch_point = place.branch_point;
            }
            Ok(entries)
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

/// Reconstruct a message without structured tool result data.
fn message_body(
    conn: &Connection,
    reader: &mut crate::content::Reader,
    session: &str,
    row: &MessageRow,
) -> Result<Message> {
    #[cfg(any(test, feature = "fixture"))]
    counted::add(&counted::BODIES, 1);
    let blocks = crate::ordered_blocks::message(conn, row.pk, false, reader)?;
    reader.release_large_group();
    let token = |n: Option<i64>| {
        n.map(u64::try_from)
            .transpose()
            .map_err(StoreError::stored_data)
    };
    let [input, cached_input, cache_write] = row.tokens;
    let (input, cached_input, cache_write) =
        (token(input)?, token(cached_input)?, token(cache_write)?);
    let message = Message {
        id: MessageId::parse(&row.id).map_err(StoreError::stored_data)?,
        session: SessionId::parse(session).map_err(StoreError::stored_data)?,
        parent: None,
        role: crate::row::decode_name::<Role>(0, row.role.clone())?,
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
    Ok(message)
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
    let mut copies = conn.prepare_cached("SELECT DISTINCT p.parent_id FROM shared_prefix p JOIN session s ON s.id=p.child_id WHERE s.pk=?1 AND p.mode <> 'restated' ORDER BY p.parent_id")?;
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
