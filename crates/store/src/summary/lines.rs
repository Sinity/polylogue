//! Transcript lines (`transcript_line`): per session,
//! the ordered lines a transcript can show, with token estimates and
//! running counts. Composition publishes them with the rows and message
//! marks they describe. Rule changes invalidate the parse generation.
//!
//! The lines are kept from a stored state: the lines themselves, each
//! unit's first line naming its row and holding the counts before it, and
//! the session's [`LineState`]. A unit is a message or an event the session
//! shows, and units stand in the order of their [`Key`]s, so a change at or
//! after the due key leaves the units before it and their lines as they
//! are: a run places again only the units from that key on. Of these, those
//! equal to the ones already written keep their lines. Composition supplies
//! the entries of each message it bound. Other messages reuse their
//! published lines or, when newly visible, are read from their stored
//! blocks. Appending units moves `append_seq`. When a written unit changed,
//! moved or disappeared, or the composing links changed, `rewrite_version`
//! moves and outstanding cursors go stale.

use super::ordered::{EventRow, Key};
use super::suffix::Suffix;
#[cfg(test)]
mod tests;
use crate::items::entry_bytes::encode;
use crate::items::{decode_counts, encode_counts, read_entries};
use crate::row::{Row as _, row};
use crate::writer::parses::{ROWS_PER_INSERT, insert_rows};
use crate::{Result, StoreError};
use polylogue_model::read::{
    EntryKey, IndexEntry, ItemCounts, MessagePlace, entry_classes, event_entry, message_entries,
};
use polylogue_model::{Message, MessageId, PromptKind, Role, SessionId, Timestamp, Usage};
use rusqlite::ToSql;
use rusqlite::{Connection, OptionalExtension, params};
use std::collections::{HashMap, VecDeque};
use std::io::Write as _;
use std::io::{Read as _, Seek as _};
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
    check.row::<Line>();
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

/// Lines and state to publish together ([`apply`]).
pub(super) struct Lines {
    /// The new lines overlap previously published positions.
    replacing: bool,
    lines: Output,
    state: LineState,
}

row! {
    struct Line {
        seq: i64,
        unit: Option<Vec<u8>>,
        message_pk: Option<i64>,
        event_pk: Option<i64>,
        counts: Option<Vec<u8>>,
        entry: Vec<u8>,
        class: i64,
        call_id: Option<String>,
    }
}

/// A worker cannot publish until its token is checked. A rewrite needs
/// the old lines until it has resolved the last unit. Keep a small tail
/// in either case and stage complete pages on the index disk.
#[derive(Default)]
struct Output {
    staged: Option<std::fs::File>,
    pages: usize,
    tail: Vec<Line>,
    bytes: usize,
}

impl Output {
    fn push(&mut self, conn: &Connection, session_pk: i64, direct: bool, line: Line) -> Result<()> {
        self.bytes += line.entry.len()
            + line.unit.as_ref().map_or(0, Vec::len)
            + line.counts.as_ref().map_or(0, Vec::len)
            + line.call_id.as_ref().map_or(0, String::len);
        self.tail.push(line);
        if direct {
            if self.tail.len() < ROWS_PER_INSERT {
                return Ok(());
            }
            insert_lines(conn, session_pk, &self.tail)?;
        } else {
            if self.bytes < 1 << 20 && self.tail.len() < 2048 {
                return Ok(());
            }
            if self.staged.is_none() {
                self.staged = Some(
                    match conn
                        .path()
                        .and_then(|path| std::path::Path::new(path).parent())
                    {
                        Some(dir) => tempfile::tempfile_in(dir)?,
                        None => tempfile::tempfile()?,
                    },
                );
            }
            let file = self.staged.as_mut().expect("opened above");
            let mut page = Vec::with_capacity(self.bytes);
            for row in &self.tail {
                row.to_bytes(&mut page);
            }
            file.write_all(&page.len().to_le_bytes())?;
            file.write_all(&page)?;
            self.pages += 1;
        }
        self.tail.clear();
        self.bytes = 0;
        Ok(())
    }

    fn visit(&self, mut write: impl FnMut(&[Line]) -> Result<()>) -> Result<()> {
        if let Some(mut file) = self.staged.as_ref() {
            file.rewind()?;
            let mut page = Vec::new();
            let mut rows = Vec::new();
            for _ in 0..self.pages {
                let mut size = [0; size_of::<usize>()];
                file.read_exact(&mut size)?;
                page.resize(usize::from_le_bytes(size), 0);
                file.read_exact(&mut page)?;
                let mut bytes = page.as_slice();
                while !bytes.is_empty() {
                    rows.push(Line::from_bytes(&mut bytes)?);
                }
                write(&rows)?;
                rows.clear();
            }
        }
        write(&self.tail)
    }
}

/// Replace only the changed suffix and publish its counters.
pub(super) fn apply(tx: &Connection, session_pk: i64, lines: &Lines) -> Result<()> {
    if lines.replacing {
        tx.prepare_cached("DELETE FROM transcript_line WHERE session_pk = ?1 AND position >= ?2")?
            .execute(params![session_pk, lines.state.entries])?;
        lines
            .lines
            .visit(|page| replace_lines(tx, session_pk, page))?;
    } else {
        lines
            .lines
            .visit(|page| insert_lines(tx, session_pk, page))?;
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

/// Compare one contiguous page at a time. A changed call must still
/// pass through DELETE and INSERT so the spawn-card triggers see it move.
fn replace_lines(tx: &Connection, session_pk: i64, lines: &[Line]) -> Result<()> {
    let (Some(first), Some(last)) = (lines.first(), lines.last()) else {
        return Ok(());
    };
    let mut changed = Vec::new();
    let mut start = 0;
    let mut select = tx.prepare_cached(
        "SELECT position AS seq, source_key AS unit, message_pk, event_pk,
                counts, body AS entry, class, call_id
         FROM transcript_line WHERE session_pk=?1 AND position BETWEEN ?2 AND ?3
         ORDER BY position",
    )?;
    for old in select.query_map(params![session_pk, first.seq, last.seq], Line::from_row)? {
        let old = old?;
        let i = (old.seq - first.seq) as usize;
        if lines[i] == old {
            if start < i {
                changed.push(&lines[start..i]);
            }
            start = i + 1;
        }
    }
    if start < lines.len() {
        changed.push(&lines[start..]);
    }
    for run in changed {
        tx.prepare_cached(
            "DELETE FROM transcript_line WHERE session_pk=?1 AND position BETWEEN ?2 AND ?3",
        )?
        .execute(params![session_pk, run[0].seq, run[run.len() - 1].seq])?;
        insert_lines(tx, session_pk, run)?;
    }
    Ok(())
}

fn insert_lines(tx: &Connection, session_pk: i64, lines: &[Line]) -> Result<()> {
    let mut rows = Vec::with_capacity(lines.len().min(ROWS_PER_INSERT));
    for chunk in lines.chunks(ROWS_PER_INSERT) {
        rows.extend(chunk.iter().map(|line| {
            [
                &session_pk as &dyn ToSql,
                &line.seq,
                &line.unit,
                &line.message_pk,
                &line.event_pk,
                &line.entry,
                &line.class,
                &line.call_id,
                &line.counts,
            ]
        }));
        insert_rows(
            tx,
            "INSERT INTO transcript_line(session_pk, position, source_key, message_pk, event_pk,
                                             body, class, call_id, counts)",
            9,
            &rows,
        )?;
        #[cfg(any(test, feature = "fixture"))]
        counted::add(&counted::LINES, rows.len() as u64);
        rows.clear();
    }
    Ok(())
}

pub(crate) type ProjectedEntries = HashMap<String, Box<[IndexEntry]>>;

pub(super) fn publish(
    tx: &Connection,
    session_pk: i64,
    from: &Key,
    projected: &mut ProjectedEntries,
) -> Result<()> {
    let lines = compute(
        tx,
        session_pk,
        from,
        state(tx, session_pk)?,
        projected,
        true,
    )?;
    apply(tx, session_pk, &lines)
}

/// The first publication after an unread fill shares the ordered fold's
/// snapshot and row stream. Its output stays private until token validation.
pub(super) struct First {
    layout: Layout,
    session_pk: i64,
    session: String,
    texts: crate::content::Reader,
}

impl First {
    pub(super) fn new(conn: &Connection, session_pk: i64, session: &str) -> Result<Self> {
        Ok(Self {
            layout: Layout::new(conn, session_pk, &Key::start(), None, false)?,
            session_pk,
            session: session.to_owned(),
            texts: crate::content::Reader::with_group_cache(),
        })
    }

    pub(super) fn event(&mut self, conn: &Connection, row: &EventRow) -> Result<()> {
        let unit = event_unit(conn, &mut self.texts, row)?;
        self.layout.emit(conn, self.session_pk, None, unit, None)
    }

    pub(super) fn message(
        &mut self,
        conn: &Connection,
        row: &mut super::ordered::MessageRow,
        header: Header,
    ) -> Result<()> {
        let mut blocks = Vec::new();
        let mut ordinals = Vec::new();
        crate::ordered_blocks::for_transcript(
            conn,
            row.pk,
            &mut self.layout.content,
            |pk, kind, ordinal, block| {
                row.blocks.push(super::ordered::BlockRow { pk, kind });
                ordinals.push(ordinal);
                blocks.push(block);
            },
        )?;
        let mut message = MessageRow {
            pk: row.pk,
            id: row.id.clone(),
            at: row.at,
            prompt_kind: row.prompt_kind.clone(),
            model: row.model.clone(),
            header,
            source: MessageSource::Stored(Vec::new()),
        };
        let body = message_body(&self.session, &message, blocks)?;
        message.source = MessageSource::Projected(
            message_entries(&body, &ordinals, message.header.place).into_boxed_slice(),
        );
        self.layout
            .emit_message(conn, self.session_pk, None, &self.session, message)
    }

    pub(super) fn finish(self, conn: &Connection) -> Result<Option<Lines>> {
        let pk = self.session_pk;
        let changed = conn
            .prepare_cached("SELECT commit_number FROM session WHERE pk=?1")?
            .query_row([pk], |r| r.get(0))?;
        let lines = self
            .layout
            .finish(conn, pk, None, links_identity(conn, pk)?, changed)?;
        Ok((lines.state.entries != 0).then_some(lines))
    }
}

/// The lines of the units at or after `from`. Without a previous
/// publication the entire session comes from its composed rows.
fn compute(
    conn: &Connection,
    session_pk: i64,
    from: &Key,
    state: Option<LineState>,
    projected: &mut ProjectedEntries,
    publishing: bool,
) -> Result<Lines> {
    let (session, changed): (String, i64) = conn
        .prepare_cached("SELECT id, commit_number FROM session WHERE pk = ?1")?
        .query_row([session_pk], |r| <(_, _)>::try_from(r))?;
    let links = links_identity(conn, session_pk)?;
    let start = Key::start();
    // Without written lines every unit is placed.
    let from = if state.is_some() { from } else { &start };
    let mut layout = Layout::new(conn, session_pk, from, state.as_ref(), publishing)?;
    layout.units(conn, session_pk, from, state.as_ref(), &session, projected)?;
    layout.finish(conn, session_pk, state, links, changed)
}

/// The first line of the units at or after `from`: the one after the
/// lines of the last unit before it.
fn first_line(conn: &Connection, session_pk: i64, from: &Key, end: i64) -> Result<i64> {
    let before = params![session_pk, from.order(), from.id()];
    let message = conn
        .prepare_cached(
            "SELECT pk, session_order, id FROM message INDEXED BY message_session
             WHERE session_pk = ?1 AND (session_order, id) < (?2, ?3) AND duplicate_of IS NULL
             ORDER BY session_order DESC, id DESC LIMIT 1",
        )?
        .query_row(before, |r| {
            Ok((
                Key::message(&r.get::<_, Vec<u8>>(1)?, &r.get::<_, String>(2)?),
                r.get::<_, i64>(0)?,
            ))
        })
        .optional()?;
    let event = conn
        .prepare_cached(
            "SELECT pk, session_order, id FROM event INDEXED BY event_session_order
             WHERE session_pk = ?1 AND (session_order, id) < (?2, ?3)
             ORDER BY session_order DESC, id DESC LIMIT 1",
        )?
        .query_row(before, |r| {
            Ok((
                Key::event(&r.get::<_, Vec<u8>>(1)?, &r.get::<_, String>(2)?),
                r.get::<_, i64>(0)?,
            ))
        })
        .optional()?;
    let (row, column) = match (message, event) {
        (None, None) => return Ok(0),
        (Some((key, pk)), event) if event.as_ref().is_none_or(|(other, _)| *other < key) => {
            (pk, "message_pk")
        }
        (_, Some((_, pk))) => (pk, "event_pk"),
        (Some(_), None) => unreachable!("a message without a later event is taken above"),
    };
    let seq: i64 = conn
        .prepare_cached(&format!(
            "SELECT position FROM transcript_line WHERE {column} = ?1 AND session_pk = ?2"
        ))?
        .query_row(params![row, session_pk], |r| r.get(0))
        .optional()?
        .ok_or_else(|| {
            StoreError::internal(format!(
                "a row of session {session_pk} came to be shown before {} unmarked",
                from.row()
            ))
        })?;
    next_head(conn, session_pk, seq, end)
}

fn next_head(conn: &Connection, session_pk: i64, seq: i64, end: i64) -> Result<i64> {
    Ok(conn
        .prepare_cached(
            "SELECT position FROM transcript_line
             WHERE session_pk = ?1 AND position > ?2 AND source_key IS NOT NULL
             ORDER BY position LIMIT 1",
        )?
        .query_row(params![session_pk, seq], |r| r.get(0))
        .optional()?
        .unwrap_or(end))
}

/// A unit: a message version or an event, in reading order.
enum Unit {
    Message {
        pk: i64,
        at: Option<i64>,
        /// Names the message's content and the row fields its lines read.
        content: [u8; 32],
        place: MessagePlace,
    },
    Event {
        pk: i64,
        identity: [u8; 32],
        entries: Vec<IndexEntry>,
        encoded: Vec<u8>,
    },
}

impl Unit {
    /// The identity of the lines this unit stores. It names the message or
    /// event by its natural key, not its row key, so an index holds the same
    /// identities whatever order its rows were written in. A message's is
    /// its content's identity followed by its place and time, which its
    /// lines take from its row.
    fn identity(&self) -> Vec<u8> {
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
                out
            }
            Self::Event { identity, .. } => identity.to_vec(),
        }
    }

    /// The columns of the unit's first line that locate it.
    fn columns(&self) -> (Option<i64>, Option<i64>) {
        match self {
            Self::Message { pk, .. } => (Some(*pk), None),
            Self::Event { pk, .. } => (None, Some(*pk)),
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
    header: Header,
    source: MessageSource,
}

/// Additional fields of a message needed only when laying out lines.
pub(super) struct Header {
    role: String,
    version: Vec<u8>,
    tokens: [Option<i64>; 3],
    place: MessagePlace,
}

impl Header {
    pub(super) const COLUMNS: &'static str = "m.role, s.hash,
        m.input_tokens, m.cache_read_tokens, m.cache_write_tokens, m.on_active_path,
        EXISTS(SELECT 1 FROM message c INDEXED BY message_parent
               WHERE c.session_pk=m.session_pk AND c.parent_id=m.id
                 AND c.duplicate_of IS NULL LIMIT 1 OFFSET 1)";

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
}

impl MessageRow {
    fn content(&self) -> [u8; 32] {
        let mut digest = blake3::Hasher::new();
        digest.update(b"message\0");
        digest.update(self.id.as_bytes());
        digest.update(b"\0");
        digest.update(&self.header.version);
        for value in [
            Some(self.header.role.as_str()),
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
        for value in self.header.tokens {
            digest.update(&value.map_or([0xFF; 9], |n| {
                let mut bytes = [0; 9];
                bytes[1..].copy_from_slice(&n.to_be_bytes());
                bytes
            }));
        }
        *digest.finalize().as_bytes()
    }
}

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

fn next_event(
    conn: &Connection,
    rows: &mut Suffix<EventRow>,
    reader: &mut crate::content::Reader,
) -> Result<Option<(Key, Unit)>> {
    rows.fill_events(conn)?;
    let Some(event) = rows.rows.next() else {
        return Ok(None);
    };
    #[cfg(any(test, feature = "fixture"))]
    counted::add(&counted::EVENT_ROWS, 1);
    let unit = event_unit(conn, reader, &event)?;
    Ok(Some((event.key, unit)))
}

fn event_unit(
    conn: &Connection,
    reader: &mut crate::content::Reader,
    event: &EventRow,
) -> Result<Unit> {
    let id = event.key.id();
    let data = match event.kind.as_str() {
        "compaction" | "microcompaction" => Some(reader.bytes(conn, event.data)?),
        _ => None,
    };
    let entry = event_item(
        id,
        &event.kind,
        event.at,
        event.data.length.max(0) as u64,
        event.hash,
        data,
    )?;
    let encoded = encode(&entry, None)?;
    Ok(Unit::Event {
        pk: event.pk,
        identity: event_identity(id, &encoded),
        entries: vec![entry],
        encoded,
    })
}

/// A unit already written from the run's start on: where it is and its
/// identity.
struct WrittenLine {
    seq: i64,
    unit: Vec<u8>,
    message_pk: Option<i64>,
    event_pk: Option<i64>,
}

/// The units a run places against those written from its first line on.
struct Layout {
    publishing: bool,
    written: VecDeque<WrittenLine>,
    more: Option<i64>,
    same: usize,
    read: u64,
    next: i64,
    running: Option<ItemCounts>,
    lines: Output,
    content: crate::content::Reader,
    grew: bool,
    header_moved: bool,
    extended: bool,
}

impl Layout {
    fn new(
        conn: &Connection,
        session_pk: i64,
        from: &Key,
        state: Option<&LineState>,
        publishing: bool,
    ) -> Result<Self> {
        let more = match state {
            Some(state) => Some(first_line(conn, session_pk, from, state.entries)?),
            None => None,
        };
        let mut layout = Self {
            publishing,
            written: VecDeque::new(),
            more,
            same: 0,
            read: 0,
            next: 0,
            running: None,
            lines: Output::default(),
            content: Default::default(),
            grew: false,
            header_moved: false,
            extended: false,
        };
        layout.read_heads(conn, session_pk)?;
        Ok(layout)
    }

    // Keep a successor for the last-unit extension decision, even at a
    // page boundary. Once a mismatch is found the prefix cannot grow.
    fn read_heads(&mut self, conn: &Connection, session_pk: i64) -> Result<()> {
        let Some(start) = self.more else {
            return Ok(());
        };
        if self.written.len() > 1 {
            return Ok(());
        }
        let mut query = conn.prepare_cached(
            "SELECT position, source_key, message_pk, event_pk FROM transcript_line
             WHERE session_pk = ?1 AND position >= ?2 AND source_key IS NOT NULL
             ORDER BY position LIMIT 256",
        )?;
        let mut rows = query.query(params![session_pk, start])?;
        self.more = None;
        for _ in 0..256 {
            let Some(row) = rows.next()? else {
                return Ok(());
            };
            self.written.push_back(WrittenLine {
                seq: row.get(0)?,
                unit: row.get(1)?,
                message_pk: row.get(2)?,
                event_pk: row.get(3)?,
            });
        }
        self.more = self.written.back().map(|last| last.seq + 1);
        Ok(())
    }

    /// Streams the units at or after `from`, messages and events merged by
    /// their keys. Does not read any fold state.
    fn units(
        &mut self,
        conn: &Connection,
        session_pk: i64,
        from: &Key,
        state: Option<&LineState>,
        session: &str,
        projected: &mut ProjectedEntries,
    ) -> Result<()> {
        let mut events = Suffix::new(session_pk, from, true);
        // Compaction texts of one session share content groups: keep them
        // decoded across the session's events.
        let mut texts = crate::content::Reader::with_group_cache();
        let mut event = next_event(conn, &mut events, &mut texts)?;
        let mut messages = Suffix::new(session_pk, from, true);
        let mut blocks = conn.prepare_cached(
            "SELECT position, source_position FROM block WHERE message_pk=?1 ORDER BY position",
        )?;
        let sql = format!(
            "SELECT m.pk, m.id, m.at, m.prompt_kind, m.model, {}, m.session_order
             FROM message m INDEXED BY message_session
             JOIN message_parse s ON s.pk=m.statement_pk
             WHERE m.session_pk=?1 AND m.duplicate_of IS NULL",
            Header::COLUMNS
        );
        while let Some((key, mut message)) = messages.next(conn, &sql, "m", |row| {
            let pk: i64 = row.get(0)?;
            let id: String = row.get(1)?;
            let key = Key::message(&row.get::<_, Vec<u8>>(12)?, &id);
            let message = MessageRow {
                pk,
                id,
                at: row.get(2)?,
                prompt_kind: row.get(3)?,
                model: row.get(4)?,
                header: Header::read(row, 5)?,
                source: MessageSource::Stored(Vec::new()),
            };
            Ok((key, message))
        })? {
            let pk = message.pk;
            while let Some((_, unit)) = event.take_if(|(at, _)| *at < key) {
                self.emit(conn, session_pk, state, unit, None)?;
                event = next_event(conn, &mut events, &mut texts)?;
            }
            message.source = match projected.remove(&message.id) {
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
            self.emit_message(conn, session_pk, state, session, message)?;
        }
        while let Some((_, unit)) = event {
            self.emit(conn, session_pk, state, unit, None)?;
            event = next_event(conn, &mut events, &mut texts)?;
        }
        Ok(())
    }

    fn emit_message(
        &mut self,
        conn: &Connection,
        session_pk: i64,
        state: Option<&LineState>,
        session: &str,
        message: MessageRow,
    ) -> Result<()> {
        let unit = Unit::Message {
            pk: message.pk,
            at: message.at,
            content: message.content(),
            place: message.header.place,
        };
        self.emit(conn, session_pk, state, unit, Some((session, message)))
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
        let identity = unit.identity();
        let (message_pk, event_pk) = unit.columns();
        let end = state.map_or(0, |state| state.entries);
        let previous = self.written.front();
        if self.running.is_none() {
            if let Some(written) = previous.filter(|written| written.unit == identity) {
                self.same += 1;
                if (written.message_pk, written.event_pk) != (message_pk, event_pk) {
                    conn.prepare_cached(
                        "UPDATE transcript_line SET message_pk = ?3, event_pk = ?4
                         WHERE session_pk = ?1 AND position = ?2",
                    )?
                    .execute(params![
                        session_pk,
                        written.seq,
                        message_pk,
                        event_pk
                    ])?;
                }
                self.written.pop_front();
                self.read_heads(conn, session_pk)?;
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
        let (entries, mut encoded) = unit_entries(
            conn,
            session_pk,
            unit,
            previous.map(|p| p.seq),
            message,
            &mut self.content,
        )?;
        if self.read == self.same as u64 + 1
            && let Some(previous) = previous.filter(|_| self.written.len() == 1)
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
        let mut head = Some(identity);
        for (entry, class) in entries.iter().zip(entry_classes(&entries)) {
            let bytes = match encoded.take() {
                Some(bytes) => bytes,
                None => encode(entry, head.is_none().then(|| &entries[0]))?,
            };
            let first = head.is_some();
            self.lines.push(
                conn,
                session_pk,
                self.publishing && previous.is_none(),
                Line {
                    seq: self.next,
                    unit: head.take(),
                    message_pk: if first { message_pk } else { None },
                    event_pk: if first { event_pk } else { None },
                    counts: first.then(|| encode_counts(running)),
                    entry: bytes,
                    class: i64::from(class.bits()),
                    call_id: entry.call_id.clone(),
                },
            )?;
            running.add(entry, class);
            self.next += 1;
        }
        Ok(())
    }

    fn finish(
        self,
        conn: &Connection,
        session_pk: i64,
        state: Option<LineState>,
        links: Vec<u8>,
        changed: i64,
    ) -> Result<Lines> {
        let prior = state.as_ref();
        let end = prior.map_or(0, |state| state.entries);
        let replaced = self.written.front().map(|unit| unit.seq);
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
        let rewritten = (replaced.is_some() && !self.extended) || links_moved;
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
        counted::add(&counted::UNITS, self.read);
        Ok(Lines {
            replacing: replaced.is_some(),
            lines: self.lines,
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
    unit: Unit,
    replaced: Option<i64>,
    message: Option<(&str, MessageRow)>,
    reader: &mut crate::content::Reader,
) -> Result<(Vec<IndexEntry>, Option<Vec<u8>>)> {
    match unit {
        Unit::Message {
            at, content, place, ..
        } => {
            let (session, row) = message.expect("layout message");
            let mut entries = match row.source {
                MessageSource::Projected(entries) => entries.into_vec(),
                MessageSource::Stored(ref ordinals) => {
                    let stored = match replaced {
                        None => None,
                        Some(from) => conn
                            .prepare_cached(
                                "SELECT position, source_key FROM transcript_line
                                 INDEXED BY transcript_line_message
                                 WHERE message_pk=?1 AND session_pk=?2 AND position>=?3",
                            )?
                            .query_row(params![row.pk, session_pk, from], |r| {
                                <(i64, Vec<u8>)>::try_from(r)
                            })
                            .optional()?,
                    };
                    let Some((seq, _)) =
                        stored.filter(|(_, identity)| identity.get(..32) == Some(&content[..]))
                    else {
                        let blocks = crate::ordered_blocks::message(conn, row.pk, false, reader)?;
                        reader.release_large_group();
                        let message = message_body(session, &row, blocks)?;
                        return Ok((message_entries(&message, ordinals, place), None));
                    };
                    let until = next_head(conn, session_pk, seq, i64::MAX)?;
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
                entry.at = at;
                entry.active_path = place.active_path;
                entry.branch_point = place.branch_point;
            }
            Ok((entries, None))
        }
        Unit::Event {
            entries, encoded, ..
        } => Ok((entries, Some(encoded))),
    }
}

/// The event entry decides both the stored line and its identity.
fn event_item(
    id: &str,
    kind: &str,
    at: Option<i64>,
    data_bytes: u64,
    hash: polylogue_model::BlobHash,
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
    let mut entry = event_entry(id, kind, at, data_bytes, hash, cleared);
    if kind == "compaction" {
        entry.compaction = data
            .map(crate::encoding::read_json::<polylogue_model::CompactionBoundary>)
            .transpose()?;
    }
    Ok(entry)
}

fn event_identity(id: &str, encoded: &[u8]) -> [u8; 32] {
    let mut digest = blake3::Hasher::new();
    digest.update(b"event\0");
    digest.update(id.as_bytes());
    digest.update(b"\0");
    digest.update(encoded);
    *digest.finalize().as_bytes()
}

/// Reconstruct a message without structured tool result data.
fn message_body(
    session: &str,
    row: &MessageRow,
    blocks: Vec<polylogue_model::Block>,
) -> Result<Message> {
    #[cfg(any(test, feature = "fixture"))]
    counted::add(&counted::BODIES, 1);
    let token = |n: Option<i64>| {
        n.map(u64::try_from)
            .transpose()
            .map_err(StoreError::stored_data)
    };
    let [input, cached_input, cache_write] = row.header.tokens;
    let (input, cached_input, cache_write) =
        (token(input)?, token(cached_input)?, token(cache_write)?);
    let message = Message {
        id: MessageId::parse(&row.id).map_err(StoreError::stored_data)?,
        session: SessionId::parse(session).map_err(StoreError::stored_data)?,
        parent: None,
        role: crate::row::decode_name::<Role>(0, row.header.role.clone())?,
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
