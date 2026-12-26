//! Read transcript lines and counters in the same snapshot as their source
//! rows. Composition publishes them together, independently of pending
//! session figures.
use crate::ConnExt as _;
use crate::read::SessionMessageSource;
use crate::row::{Rows as _, row};
use crate::summary::lines::LineState;
use crate::{Reader, Result, StoreError};
use entry_bytes::{EntryOf, decode};
use polylogue_model::{
    MessageId, SessionId,
    read::{EntryClass, IndexEntry, ItemCounts},
};
use rusqlite::{Connection, OptionalExtension, params};
use std::collections::{BTreeMap, HashMap};
use std::ops::ControlFlow;

pub(crate) mod entry_bytes;

/// A session's lines and the two counters cursors bind.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredItems {
    pub session_pk: i64,
    pub append_seq: u64,
    pub rewrite_version: u64,
    pub entries: Vec<IndexEntry>,
}

/// What a session parse needs of a session before reading its lines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ItemState {
    pub session_pk: i64,
    pub versions: ItemVersions,
    /// How many lines the session has.
    pub entries: u64,
    /// The counts over every line.
    pub counts: ItemCounts,
}

/// One stored line, with its place and class.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredEntry {
    pub seq: u64,
    pub class: EntryClass,
    pub entry: IndexEntry,
}

/// The kinds of line a parse finds through their own index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ItemLookup {
    Prompt,
    Compaction,
    Microcompaction,
}

/// Lines decoded by transcript reads in this process: what a test counts
/// to show a parse reads only near its page.
#[cfg(any(test, feature = "fixture"))]
static ENTRIES_DECODED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(any(test, feature = "fixture"))]
pub fn entries_decoded() -> u64 {
    ENTRIES_DECODED.load(std::sync::atomic::Ordering::Relaxed)
}

/// The counters alone, read in O(1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ItemVersions {
    pub append_seq: u64,
    pub rewrite_version: u64,
}

impl ItemVersions {
    fn of(state: &LineState) -> Result<Self> {
        Ok(Self {
            append_seq: counter(state.append_seq)?,
            rewrite_version: counter(state.rewrite_version)?,
        })
    }
}

/// What a session's lines are at: the counters cursors bind and the line
/// count. Equal values mean equal lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LineVersion {
    pub(crate) versions: ItemVersions,
    pub(crate) entries: u64,
}

/// The session's line state, or `None` before its lines are written.
pub(crate) fn line_version(conn: &Connection, session_pk: i64) -> Result<Option<LineVersion>> {
    crate::summary::lines::state(conn, session_pk)?
        .map(|state| {
            Ok(LineVersion {
                versions: ItemVersions::of(&state)?,
                entries: counter(state.entries)?,
            })
        })
        .transpose()
}

/// The stored entries of a session from `from` on.
pub(crate) fn stored_entries(
    conn: &Connection,
    session_pk: i64,
    from: i64,
) -> Result<Vec<IndexEntry>> {
    Ok(
        read_entries(conn, session_pk, from..i64::MAX, true, usize::MAX, |_| true)?
            .into_iter()
            .map(|stored| stored.entry)
            .collect(),
    )
}

macro_rules! transcript_lines {
    ($filter:literal) => {
        concat!(
            "SELECT i.position, i.class, i.body, i.call_id, m.id AS message,
            e.id AS event, i.source_key IS NOT NULL AS starts_unit FROM transcript_line i
            LEFT JOIN message m ON m.pk=i.message_pk LEFT JOIN event e ON e.pk=i.event_pk
            WHERE i.session_pk=?1 AND ",
            $filter
        )
    };
}

row! {
    struct TranscriptLine {
        position: i64,
        class: i64,
        body: Vec<u8>,
        call_id: Option<String>,
        message: Option<String>,
        event: Option<String>,
        starts_unit: bool,
    }
    statements {
        const FORWARD = transcript_lines!("i.position >= ?2 AND i.position < ?3 ORDER BY i.position");
        const BACKWARD = transcript_lines!("i.position >= ?2 AND i.position < ?3 ORDER BY i.position DESC");
        const CALL = transcript_lines!("i.call_id = ?2 ORDER BY i.position");
    }
}

row! {
    struct CallPlace {
        call_id: String,
        position: i64,
        class: i64,
    }
    statements {
        const BY_IDS = "SELECT c.call_id, c.position, c.class
             FROM json_each(?2) j CROSS JOIN transcript_line c
             WHERE c.session_pk = ?1 AND c.call_id = j.value";
    }
}

row! {
    struct UnitStart {
        position: i64,
        body: Vec<u8>,
        call_id: Option<String>,
        message: Option<String>,
    }
    statements {
        const BEFORE = "SELECT i.position, i.body, i.call_id, m.id AS message
                 FROM transcript_line i LEFT JOIN message m ON m.pk = i.message_pk
                 WHERE i.session_pk = ?1 AND i.position <= ?2 AND i.source_key IS NOT NULL
                 ORDER BY i.position DESC LIMIT 1";
    }
}

row! {
    struct CountCheckpoint {
        position: i64,
        counts: Vec<u8>,
    }
    statements {
        const BEFORE = "SELECT position, counts FROM transcript_line
                 WHERE session_pk = ?1 AND position <= ?2 AND counts IS NOT NULL
                 ORDER BY position DESC LIMIT 1";
    }
}

row! {
    struct RecordLocation {
        input_pk: i64,
        input: String,
        chain: Option<i64>,
        start: Option<i64>,
        end: Option<i64>,
    }
    statements {
        const EVENT = "SELECT p.input_pk, i.id AS input, p.chain, p.source_start AS start,
                            p.source_start+p.source_length AS end
                     FROM event e JOIN event_parse p ON p.pk=e.statement_pk JOIN input_key i ON i.pk=p.input_pk
                     WHERE e.pk IN (SELECT value FROM json_each(?1))";
    }
}

#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<TranscriptLine>();
    check.row::<CallPlace>();
    check.row::<UnitStart>();
    check.row::<CountCheckpoint>();
    check.row::<RecordLocation>();
}

/// The entries in `range` of one session, forward from its start or
/// backward from its end, at most `limit` of those whose class `wanted`
/// accepts. Rows it does not accept are passed over without being decoded.
pub(crate) fn read_entries(
    conn: &Connection,
    session_pk: i64,
    range: std::ops::Range<i64>,
    forward: bool,
    limit: usize,
    wanted: impl Fn(EntryClass) -> bool,
) -> Result<Vec<StoredEntry>> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let statement = if forward {
        TranscriptLine::FORWARD
    } else {
        TranscriptLine::BACKWARD
    };
    let mut run = ItemRun::new(conn, session_pk);
    // Stopping at `limit` is read from `run.rows`, not from the walk.
    let _flow = conn.each(
        &statement,
        params![session_pk, range.start, range.end],
        |row| {
            run.visit(row, &wanted)?;
            Ok(if run.rows.len() == limit {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            })
        },
    )?;
    run.finish()
}

/// The first row of a message unit: what the message's later entries take
/// from it.
struct MessageStart {
    /// Parsed only when a later entry or the row itself is decoded.
    id: String,
    entry: Vec<u8>,
    call_id: Option<String>,
}

/// Where a kept row's entry comes from.
enum RowPlace {
    /// A message's first row, kept among the unit starts.
    MessageStart,
    Event(String, Vec<u8>),
    /// A later entry of a message.
    Block(Vec<u8>),
}

struct KeptRow {
    seq: i64,
    class: EntryClass,
    call_id: Option<String>,
    place: RowPlace,
}

/// The rows of one contiguous run of a session's index, read in either
/// direction. A later entry of a message is decoded with the message's
/// first row: the nearest unit start at or before it in the run, or, for
/// the entries before the run's first unit start, the one the index holds
/// before the run.
struct ItemRun<'c> {
    conn: &'c Connection,
    session_pk: i64,
    /// Every unit start the run passed, by place: a message's first row,
    /// or `None` for an event.
    starts: BTreeMap<i64, Option<MessageStart>>,
    rows: Vec<KeptRow>,
}

impl<'c> ItemRun<'c> {
    fn new(conn: &'c Connection, session_pk: i64) -> Self {
        Self {
            conn,
            session_pk,
            starts: BTreeMap::new(),
            rows: Vec::new(),
        }
    }

    /// Reads one row of [`TranscriptLine`], keeping it when `wanted` accepts
    /// its class.
    fn visit(&mut self, row: TranscriptLine, wanted: &impl Fn(EntryClass) -> bool) -> Result<()> {
        let TranscriptLine {
            position: seq,
            class,
            body,
            call_id,
            message,
            event,
            starts_unit,
        } = row;
        let class = class_of(class)?;
        let keep = wanted(class);
        let place = match (message, event) {
            (Some(id), _) => {
                self.starts.insert(
                    seq,
                    Some(MessageStart {
                        id,
                        entry: body,
                        call_id: call_id.clone(),
                    }),
                );
                RowPlace::MessageStart
            }
            (None, Some(id)) => {
                self.starts.insert(seq, None);
                if !keep {
                    return Ok(());
                }
                RowPlace::Event(id, body)
            }
            (None, None) if starts_unit => {
                return Err(StoreError::stored_data(format!(
                    "transcript line {seq} names no stored message or event"
                )));
            }
            (None, None) => {
                if !keep {
                    return Ok(());
                }
                RowPlace::Block(body)
            }
        };
        if keep {
            self.rows.push(KeptRow {
                seq,
                class,
                call_id,
                place,
            });
        }
        Ok(())
    }

    /// The kept rows' entries, in the order they were read.
    fn finish(mut self) -> Result<Vec<StoredEntry>> {
        let mut headers: HashMap<i64, IndexEntry> = HashMap::new();
        let mut out = Vec::with_capacity(self.rows.len());
        for row in std::mem::take(&mut self.rows) {
            let entry = match row.place {
                RowPlace::MessageStart => self.header(&mut headers, row.seq)?.clone(),
                RowPlace::Event(id, entry) => decode(&entry, EntryOf::Event(id), row.call_id)?,
                RowPlace::Block(entry) => {
                    let start = match self.starts.range(..=row.seq).next_back() {
                        Some((start, _)) => *start,
                        None => self.start_before(row.seq)?,
                    };
                    let header = self.header(&mut headers, start)?;
                    decode(&entry, EntryOf::Header(header), row.call_id)?
                }
            };
            out.push(StoredEntry {
                seq: counter(row.seq)?,
                class: row.class,
                entry,
            });
        }
        Ok(out)
    }

    /// The decoded header of the message whose first row is at `start`.
    fn header<'h>(
        &self,
        headers: &'h mut HashMap<i64, IndexEntry>,
        start: i64,
    ) -> Result<&'h IndexEntry> {
        if let std::collections::hash_map::Entry::Vacant(vacant) = headers.entry(start) {
            let Some(Some(message)) = self.starts.get(&start) else {
                return Err(StoreError::stored_data(format!(
                    "transcript line {start} is not the first line of a message"
                )));
            };
            vacant.insert(decode(
                &message.entry,
                EntryOf::Message(message_id(&message.id)?),
                message.call_id.clone(),
            )?);
        }
        Ok(&headers[&start])
    }

    /// Finds the unit start at or before `seq` in the index, records it and
    /// returns its place.
    fn start_before(&mut self, seq: i64) -> Result<i64> {
        let found = self
            .conn
            .maybe(&UnitStart::BEFORE, params![self.session_pk, seq])?;
        let Some(UnitStart {
            position: start,
            body: entry,
            call_id,
            message: Some(id),
        }) = found
        else {
            return Err(StoreError::stored_data(format!(
                "transcript line {seq} follows no message header"
            )));
        };
        self.starts
            .insert(start, Some(MessageStart { id, entry, call_id }));
        Ok(start)
    }
}

fn message_id(id: &str) -> Result<MessageId> {
    MessageId::parse(id).map_err(crate::StoreError::stored_data)
}

/// Counts as stored: unsigned LEB128 numbers, the running full-form tokens
/// first, then each class with a count above zero and its count, by class.
pub(crate) fn encode_counts(counts: &ItemCounts) -> Vec<u8> {
    use entry_bytes::number;
    let mut out = Vec::with_capacity(4 + counts.classes.len() * 4);
    number(&mut out, counts.tokens_full);
    for (class, count) in &counts.classes {
        number(&mut out, u64::from(class.bits()));
        number(&mut out, *count);
    }
    out
}

pub(crate) fn decode_counts(bytes: &[u8]) -> Result<ItemCounts> {
    let malformed = || StoreError::stored_data("malformed transcript line counts");
    let mut input = entry_bytes::Input { bytes, at: 0 };
    let mut counts = ItemCounts {
        tokens_full: input.leb128().ok_or_else(malformed)?,
        ..ItemCounts::default()
    };
    while !input.done() {
        let class = input
            .leb128()
            .and_then(|bits| u16::try_from(bits).ok())
            .and_then(EntryClass::from_bits)
            .ok_or_else(malformed)?;
        let count = input.leb128().ok_or_else(malformed)?;
        if counts.classes.insert(class, count).is_some() {
            return Err(malformed());
        }
    }
    Ok(counts)
}

/// The partial index and condition that find one kind of entry.
fn lookup_filter(kind: ItemLookup) -> &'static str {
    match kind {
        ItemLookup::Prompt => "INDEXED BY transcript_line_prompt WHERE class & 63 = 32",
        ItemLookup::Compaction => "INDEXED BY transcript_line_compaction WHERE class & 15 = 9",
        ItemLookup::Microcompaction => {
            "INDEXED BY transcript_line_microcompaction WHERE class & 15 = 10"
        }
    }
}

fn class_of(bits: i64) -> Result<EntryClass> {
    u16::try_from(bits)
        .ok()
        .and_then(EntryClass::from_bits)
        .ok_or_else(|| StoreError::stored_data(format!("unknown transcript line class {bits}")))
}

fn position(seq: u64) -> Result<i64> {
    crate::to_i64(seq, "transcript line position out of range")
}

fn counter(value: i64) -> Result<u64> {
    u64::try_from(value).map_err(|error| {
        crate::StoreError::stored(0, format!("negative transcript line counter: {error}"))
    })
}

/// The rows whose source record a raw reading shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordTable {
    Message,
    Event,
}

/// A record's stored bytes, as the source wrote them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredRecord {
    pub input: String,
    pub bytes: Vec<u8>,
}

impl Reader<'_> {
    /// A session's own message count, as derived, when it is stored and
    /// counted.
    pub fn own_message_count(&self, id: &SessionId) -> Result<Option<u64>> {
        let conn = self.conn()?;
        Ok(conn
            .prepare_cached("SELECT message_count FROM session WHERE id = ?1")?
            .query_row([id.to_string()], |row| row.get::<_, Option<i64>>(0))
            .optional()?
            .flatten()
            .and_then(|count| u64::try_from(count).ok()))
    }

    /// The stored bytes of one message's or event's source record. When a
    /// parser recorded no end, the record runs to the next record of the
    /// same input chain, or to how far that chain was parsed.
    pub fn stored_record(&self, table: RecordTable, id: &str) -> Result<Option<StoredRecord>> {
        let conn = self.conn()?;
        let found = match table {
            RecordTable::Message => {
                conn.maybe(&SessionMessageSource::OF_MESSAGE, [id])?
                    .map(|row| RecordLocation {
                        input_pk: row.input_pk,
                        input: row.input,
                        chain: Some(row.source_chain),
                        start: Some(row.source_start),
                        end: Some(row.source_end),
                    })
            }
            RecordTable::Event => {
                let key = crate::row_keys::read_rows(conn, crate::row_keys::Keyed::Event, id)?;
                conn.maybe(&RecordLocation::EVENT, [key])?
            }
        };
        let Some(RecordLocation {
            input_pk,
            input,
            chain: Some(chain),
            start: Some(start),
            end,
        }) = found
        else {
            return Ok(None);
        };
        let end = match end.filter(|end| *end > start) {
            Some(end) => end,
            None => conn.scalar("SELECT coalesce(
                    (SELECT min(s) FROM (
                        SELECT min(source_start) AS s FROM message_parse WHERE input_pk = ?1 AND chain = ?2 AND source_start > ?3
                        UNION ALL
                        SELECT min(source_start) FROM event_parse WHERE input_pk = ?1 AND chain = ?2 AND source_start > ?3)),
                    (SELECT parsed_length FROM parse_state WHERE input_pk = ?1 AND chain = ?2),
                    ?3)", params![input_pk, chain, start])?,
        };
        let (Ok(start), Ok(end)) = (u64::try_from(start), u64::try_from(end)) else {
            return Err(StoreError::stored_data(format!(
                "{id} has a negative source range"
            )));
        };
        let bytes = self.stored_range(&input, chain, start, end, &self.blob_reader()?)?;
        Ok(Some(StoredRecord { input, bytes }))
    }

    /// A stored session with no lines reads as empty. Only a missing
    /// session returns `None`.
    pub fn item_index(&self, id: &SessionId) -> Result<Option<StoredItems>> {
        let Some(crate::row::SessionPk(pk)) = self.session_pk(id)? else {
            return Ok(None);
        };
        let Some(state) = crate::summary::lines::state(self.conn()?, pk)? else {
            return Ok(Some(StoredItems {
                session_pk: pk,
                append_seq: 0,
                rewrite_version: 0,
                entries: Vec::new(),
            }));
        };
        let versions = ItemVersions::of(&state)?;
        Ok(Some(StoredItems {
            session_pk: pk,
            append_seq: versions.append_seq,
            rewrite_version: versions.rewrite_version,
            entries: stored_entries(self.conn()?, pk, 0)?,
        }))
    }

    /// What a session parse needs of a session before reading any of its
    /// lines, or `None` when the session is not stored.
    pub fn item_state(&self, id: &SessionId) -> Result<Option<ItemState>> {
        let Some(crate::row::SessionPk(pk)) = self.session_pk(id)? else {
            return Ok(None);
        };
        let Some(state) = crate::summary::lines::state(self.conn()?, pk)? else {
            return Ok(Some(ItemState {
                session_pk: pk,
                versions: ItemVersions {
                    append_seq: 0,
                    rewrite_version: 0,
                },
                entries: 0,
                counts: ItemCounts::default(),
            }));
        };
        Ok(Some(ItemState {
            session_pk: pk,
            versions: ItemVersions::of(&state)?,
            entries: counter(state.entries)?,
            counts: decode_counts(&state.counts)?,
        }))
    }

    /// Entries in `from..until`, forward from `from` or backward from
    /// `until`, at most `limit` of those whose class `wanted` accepts. Rows
    /// it does not accept are passed over without being decoded. Lines the
    /// daemon holds at this read's line state are taken from memory.
    pub fn item_window(
        &self,
        session_pk: i64,
        range: std::ops::Range<u64>,
        forward: bool,
        limit: usize,
        wanted: impl Fn(EntryClass) -> bool,
    ) -> Result<Vec<StoredEntry>> {
        let out = match self.resident_session(session_pk)? {
            Some(held) => held.window(range, forward, limit, wanted),
            None => read_entries(
                self.conn()?,
                session_pk,
                position(range.start)?..position(range.end)?,
                forward,
                limit,
                wanted,
            )?,
        };
        #[cfg(any(test, feature = "fixture"))]
        ENTRIES_DECODED.fetch_add(out.len() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(out)
    }

    /// Walk a range in transcript order, dropping each decoded window before
    /// fetching the next. Resident reads also check cancellation between windows.
    pub fn visit_items<B>(
        &self,
        session_pk: i64,
        mut range: std::ops::Range<u64>,
        mut visit: impl FnMut(StoredEntry) -> ControlFlow<B>,
    ) -> Result<Option<B>> {
        while !range.is_empty() {
            self.check()?;
            let rows = self.item_window(session_pk, range.clone(), true, 256, |_| true)?;
            let Some(last) = rows.last() else { break };
            range.start = last.seq + 1;
            for row in rows {
                if let ControlFlow::Break(value) = visit(row) {
                    return Ok(Some(value));
                }
            }
        }
        Ok(None)
    }

    /// The counts of the entries before `seq`: those stored on its unit's
    /// first entry and the unit's entries before it.
    pub fn item_counts_before(&self, session_pk: i64, seq: u64) -> Result<ItemCounts> {
        let conn = self.conn()?;
        let unit = conn.maybe(
            &CountCheckpoint::BEFORE,
            params![session_pk, position(seq)?],
        )?;
        let Some(CountCheckpoint {
            position: first,
            counts,
        }) = unit
        else {
            return Ok(ItemCounts::default());
        };
        let mut counts = decode_counts(&counts)?;
        let first = counter(first)?;
        self.visit_items(session_pk, first..seq, |stored| {
            counts.add(&stored.entry, stored.class);
            ControlFlow::<()>::Continue(())
        })?;
        Ok(counts)
    }

    /// Where an entry sits in a session's index.
    pub fn item_place(
        &self,
        session_pk: i64,
        key: &polylogue_model::read::EntryKey,
    ) -> Result<Option<u64>> {
        use polylogue_model::read::EntryKey;
        let conn = self.conn()?;
        match key {
            EntryKey::Event { event } => Ok(conn
                .prepare_cached(
                    "SELECT i.position FROM event e JOIN transcript_line i
                       ON i.event_pk = e.pk AND i.session_pk = e.session_pk
                     WHERE e.pk IN (SELECT value FROM json_each(?1)) AND e.session_pk = ?2",
                )?
                .query_row(
                    params![
                        crate::row_keys::read_rows(conn, crate::row_keys::Keyed::Event, event)?,
                        session_pk
                    ],
                    |row| row.get::<_, i64>(0),
                )
                .optional()?
                .map(counter)
                .transpose()?),
            EntryKey::Message {
                message,
                block: None,
            } => self.item_header(session_pk, message),
            EntryKey::Message {
                message,
                block: Some(wanted),
            } => self.visit_message_blocks(session_pk, message, |seq, block| {
                if block == *wanted {
                    ControlFlow::Break(seq)
                } else {
                    ControlFlow::Continue(())
                }
            }),
        }
    }

    /// Visit (transcript position, original block ordinal). Events after a
    /// message share its span but do not belong to it.
    pub fn visit_message_blocks<B>(
        &self,
        session_pk: i64,
        message: &MessageId,
        mut visit: impl FnMut(u64, u64) -> ControlFlow<B>,
    ) -> Result<Option<B>> {
        let Some((header, end)) = self.item_message_span(session_pk, message)? else {
            return Ok(None);
        };
        self.visit_items(session_pk, header + 1..end, |row| {
            if let polylogue_model::read::EntryKey::Message {
                message: owner,
                block: Some(block),
            } = row.entry.key
                && owner == *message
            {
                return visit(row.seq, block);
            }
            ControlFlow::Continue(())
        })
    }

    /// The header entry of a message in a session's index.
    fn item_header(&self, session_pk: i64, message: &MessageId) -> Result<Option<u64>> {
        self.conn()?
            .prepare_cached(
                "SELECT i.position FROM message m JOIN transcript_line i
                   ON i.message_pk = m.pk AND i.session_pk = m.session_pk
                 WHERE m.id = ?1 AND m.session_pk = ?2",
            )?
            .query_row(params![message.to_string(), session_pk], |row| {
                row.get::<_, i64>(0)
            })
            .optional()?
            .map(counter)
            .transpose()
    }

    /// The end of the message whose header is at `header`: the next header,
    /// or the end of the session. Events after the message come before it.
    pub fn item_unit_end(&self, session_pk: i64, header: u64) -> Result<u64> {
        let conn = self.conn()?;
        let next: Option<i64> = conn
            .prepare_cached(
                "SELECT position FROM transcript_line
                 WHERE session_pk = ?1 AND position > ?2 AND message_pk IS NOT NULL
                 ORDER BY position LIMIT 1",
            )?
            .query_row(params![session_pk, position(header)?], |row| row.get(0))
            .optional()?;
        match next {
            Some(next) => counter(next),
            None => Ok(self.item_entry_count(session_pk)?),
        }
    }

    fn item_entry_count(&self, session_pk: i64) -> Result<u64> {
        crate::summary::lines::state(self.conn()?, session_pk)?
            .map_or(Ok(0), |state| counter(state.entries))
    }

    /// A message's header entry and the end of the message: after its last
    /// entry and the events that follow it, before the next message.
    pub fn item_message_span(
        &self,
        session_pk: i64,
        message: &MessageId,
    ) -> Result<Option<(u64, u64)>> {
        match self.item_header(session_pk, message)? {
            Some(header) => Ok(Some((header, self.item_unit_end(session_pk, header)?))),
            None => Ok(None),
        }
    }

    /// The first (or with `forward` false, the last) entry in `range` of
    /// one kind a parse looks up: a person's prompt, a compaction or a
    /// microcompaction.
    pub fn item_find(
        &self,
        session_pk: i64,
        kind: ItemLookup,
        range: std::ops::Range<u64>,
        forward: bool,
    ) -> Result<Option<u64>> {
        let filter = lookup_filter(kind);
        let order = if forward { "" } else { " DESC" };
        let found: Option<i64> = self
            .conn()?
            .prepare_cached(&format!(
                "SELECT position FROM transcript_line {filter}
                   AND session_pk = ?1 AND position >= ?2 AND position < ?3 ORDER BY position{order} LIMIT 1"
            ))?
            .query_row(
                params![session_pk, position(range.start)?, position(range.end)?],
                |row| row.get(0),
            )
            .optional()?;
        found.map(counter).transpose()
    }

    /// Every entry in `range` of one kind a parse looks up, in order.
    pub fn item_find_all(
        &self,
        session_pk: i64,
        kind: ItemLookup,
        range: std::ops::Range<u64>,
    ) -> Result<Vec<u64>> {
        let filter = lookup_filter(kind);
        self.conn()?
            .prepare_cached(&format!(
                "SELECT position FROM transcript_line {filter}
                   AND session_pk = ?1 AND position >= ?2 AND position < ?3 ORDER BY position"
            ))?
            .query_map(
                params![session_pk, position(range.start)?, position(range.end)?],
                |row| row.get::<_, i64>(0),
            )?
            .map(|seq| counter(seq?))
            .collect()
    }

    /// The lines of a session with a provider call ID, read in transcript order.
    pub fn item_calls(&self, session_pk: i64, call_id: &str) -> Result<Vec<StoredEntry>> {
        let conn = self.conn()?;
        let mut out = Vec::new();
        // Gaps between call lines can contain other messages.
        // The visit reads every call line; it never stops early.
        let _flow = conn.each(&TranscriptLine::CALL, params![session_pk, call_id], |row| {
            #[cfg(any(test, feature = "fixture"))]
            ENTRIES_DECODED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut run = ItemRun::new(conn, session_pk);
            run.visit(row, &|_| true)?;
            out.extend(run.finish()?);
            Ok(ControlFlow::Continue(()))
        })?;
        Ok(out)
    }

    /// Where each of `call_ids` sits, from the call index alone.
    pub fn item_call_places(
        &self,
        session_pk: i64,
        call_ids: &[&str],
    ) -> Result<HashMap<String, u64>> {
        let mut places = HashMap::new();
        if call_ids.is_empty() {
            return Ok(places);
        }
        let conn = self.conn()?;
        // The visit reads every call place; it never stops early.
        let _flow = conn.each(
            &CallPlace::BY_IDS,
            params![session_pk, serde_json::to_string(call_ids)?],
            |row| {
                if class_of(row.class)?.is_call() {
                    let seq = counter(row.position)?;
                    places
                        .entry(row.call_id)
                        .and_modify(|held: &mut u64| *held = (*held).min(seq))
                        .or_insert(seq);
                }
                Ok(ControlFlow::Continue(()))
            },
        )?;
        Ok(places)
    }
}

#[cfg(test)]
mod tests;
