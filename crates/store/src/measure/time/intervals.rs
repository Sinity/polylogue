//! One row per call or adjacent message gap, before wall-time allocation.
use super::*;
use crate::content::ContentRange;
use serde_json::Value;

use crate::summary::span::{ClockCall, ClockMessages};

use crate::summary::Key;

/// The ordered reader already resolved each item to an immutable piece.
/// Task completions need a fresh join: a later message may now supply
/// a turn, even though the completion itself precedes the change.
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct Clock {
    #[serde(with = "ClockKey")]
    key: Key,
    source: Source,
}
#[derive(serde::Serialize, serde::Deserialize)]
enum Source {
    Item(ContentRange),
    Completion(i64),
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(remote = "Key")]
struct ClockKey(#[serde(with = "crate::encoding::bytes_as_text")] Vec<u8>);

impl Clock {
    pub(super) fn from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<Self> {
        Ok(Self::new(
            Key::event(&row.get::<_, Vec<u8>>(0)?, &row.get::<_, String>(1)?),
            &row.get::<_, String>(2)?,
            ContentRange {
                group: row.get(3)?,
                start: row.get(4)?,
                length: row.get(5)?,
            },
            row.get(6)?,
        ))
    }

    pub(crate) fn new(key: Key, kind: &str, range: ContentRange, pk: i64) -> Self {
        let source = if kind == "item_time" {
            Source::Item(range)
        } else {
            Source::Completion(pk)
        };
        Self { key, source }
    }
}

/// A published prefix proves clock membership. Even without that proof,
/// a content range identifies immutable bytes in this index.
#[derive(Default, serde::Serialize, serde::Deserialize)]
pub(crate) struct ReplayData {
    pieces: ClockPieces,
    members: Option<Vec<Clock>>,
    #[serde(skip)]
    key_bytes: usize,
    #[serde(skip)]
    reuse: Reuse,
    pub(crate) messages: ClockMessages,
    /// Only a published end can offer these as previous output.
    #[serde(skip)]
    span: Option<std::sync::Arc<Timing>>,
    #[serde(skip)]
    span_bytes: usize,
    // Final rows from a publication or compared with that publication.
    intervals: Vec<[u8; 32]>,
}

#[derive(Default)]
enum Reuse {
    #[default]
    Neither,
    Messages,
    MessagesAndClocks,
}

impl ReplayData {
    /// Save inputs and proofs of published interval pages. Incomplete message
    /// pages and every publication are recomputed by the ordered fold.
    pub(crate) fn restart_bytes(&self) -> usize {
        if self.pieces.pages.is_empty() && self.messages.page_bytes() == 0 {
            return 0;
        }
        self.events_size() + self.messages.page_bytes() + self.interval_bytes()
    }

    pub(crate) fn restored(&mut self) {
        self.pieces.packed = self.pieces.pages.iter().map(|p| p.0.len()).sum();
        self.key_bytes = self
            .members
            .iter()
            .flatten()
            .map(|c| c.key.0.capacity())
            .sum();
        self.messages.before(&Key::past_every_row());
    }

    pub(crate) fn size(&self) -> usize {
        self.events_size() + self.span_bytes + self.messages.size() + self.interval_bytes()
    }

    fn interval_bytes(&self) -> usize {
        self.intervals.capacity() * size_of::<[u8; 32]>()
    }

    pub(crate) fn span(&self) -> Option<std::sync::Arc<Timing>> {
        self.span.clone()
    }

    /// Count owned strings once on the worker, outside the end-state lock.
    pub(crate) fn set_span(&mut self, span: Option<std::sync::Arc<Timing>>) {
        self.span_bytes = span.as_deref().map_or(0, |(span, parties)| {
            size_of::<Timing>()
                + span.active.capacity() * size_of::<(i64, i64)>()
                + parties.capacity() * size_of::<PartyTime>()
                + parties.iter().map(|row| row.key.capacity()).sum::<usize>()
                + span.time_source.capacity()
                + span.ends_with.capacity()
                + span.ends_with_message.as_ref().map_or(0, String::capacity)
                + span.last_stop_reason.as_ref().map_or(0, String::capacity)
        });
        self.span = span;
    }

    const PAGE: usize = 256;

    pub(crate) fn keep_verified(&mut self, rows: usize) {
        self.intervals.truncate(rows / Self::PAGE);
        self.set_span(None);
    }

    fn events_size(&self) -> usize {
        self.pieces.size()
            + self.key_bytes
            + self
                .members
                .as_ref()
                .map_or(0, |ids| ids.capacity() * size_of::<Clock>())
    }

    /// Only a complete membership list can rule out a withdrawn clock.
    pub(crate) fn clocks_before(&self, from: &Key) -> bool {
        self.members
            .as_ref()
            .is_some_and(|clocks| clocks.last().is_none_or(|last| last.key < *from))
    }

    /// Keep exactly the clocks through the chosen state. The ordered
    /// fold has seen every current row after it, including replacements.
    pub(crate) fn resume(&mut self, after: &Key, tail: Vec<Clock>) {
        self.reuse = Reuse::Messages;
        // A complete walk proves the empty prefix, even on first use.
        if after.is_start() && self.members.is_none() {
            self.members = Some(Vec::new());
        }
        if let Some(clocks) = &mut self.members {
            let at = clocks.partition_point(|c| c.key <= *after);
            self.key_bytes -= clocks
                .drain(at..)
                .map(|c| c.key.0.capacity())
                .sum::<usize>();
            self.key_bytes += tail.iter().map(|c| c.key.0.capacity()).sum::<usize>();
            if at + tail.len() <= Self::MAX_MEMBERS && self.key_bytes <= Self::MAX_KEYS {
                clocks.extend(tail);
                self.reuse = Reuse::MessagesAndClocks;
            } else {
                self.members = None;
                self.key_bytes = 0;
            }
        }
    }

    const MAX_KEYS: usize = 8 << 20;
    pub(crate) const MAX_MEMBERS: usize = 1 << 17;

    pub(crate) fn take_messages(&mut self) -> Option<ClockMessages> {
        self.members.as_ref()?;
        Some(std::mem::take(&mut self.messages))
    }
}

/// Immutable clock payloads in event order. A long session can have a
/// separate content group for every clock. Pack consecutive bytes together
/// without changing how a clock is interpreted, including unknown fields.
#[derive(Default, serde::Serialize, serde::Deserialize)]
struct ClockPieces {
    ranges: Vec<ContentRange>,
    pages: Vec<PackedClocks>,
    #[serde(skip)]
    packed: usize,
    #[serde(with = "crate::encoding::bytes_as_text")]
    tail: Vec<u8>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct PackedClocks(#[serde(with = "crate::encoding::bytes_as_text")] Box<[u8]>);

/// A replay visits each page once. Leave no decoded pages in the end state.
#[derive(Default)]
struct PageRead {
    decoded: Vec<u8>,
    offset: usize,
}

impl ClockPieces {
    const PAGE: usize = 256;
    const LIMIT: usize = 8 << 20;

    fn size(&self) -> usize {
        self.packed
            + self.tail.capacity()
            + self.pages.capacity() * size_of::<PackedClocks>()
            + self.ranges.capacity() * size_of::<ContentRange>()
    }

    // Only the bytes already consumed belong to the unchanged prefix.
    fn truncate(&mut self, count: usize, page: &mut PageRead) {
        if count >= self.ranges.len() {
            return;
        }
        let full = count / Self::PAGE;
        if count.is_multiple_of(Self::PAGE) {
            self.tail.clear();
        } else {
            if full < self.pages.len() {
                self.tail = std::mem::take(&mut page.decoded);
            }
            self.tail.truncate(page.offset);
        }
        for old in self.pages.drain(full..) {
            self.packed -= old.0.len();
        }
        self.ranges.truncate(count);
    }

    fn read(
        &mut self,
        i: usize,
        range: ContentRange,
        page: &mut PageRead,
        content: &mut crate::content::Reader,
        conn: &Connection,
    ) -> Result<Value> {
        let start = i.is_multiple_of(Self::PAGE);
        if start {
            page.offset = 0;
        }
        if self.ranges.get(i) == Some(&range) {
            let bytes = if let Some(packed) = self.pages.get(i / Self::PAGE) {
                if start {
                    page.decoded = crate::encoding::unpack_bytes(&packed.0)?;
                }
                &page.decoded
            } else {
                &self.tail
            };
            let at = page.offset;
            // Each length was checked against its group on the first read.
            page.offset += range.length as usize;
            return crate::encoding::read_json(&bytes[at..page.offset]);
        }
        let bytes = content.bytes(conn, range)?;
        let value = crate::encoding::read_json(bytes)?;
        self.truncate(i, page);
        if self.ranges.len() == i && self.size() + bytes.len() <= Self::LIMIT {
            self.ranges.push(range);
            self.tail.extend_from_slice(bytes);
            if self.ranges.len().is_multiple_of(Self::PAGE) {
                let packed = crate::encoding::pack_bytes(&self.tail)?.into_boxed_slice();
                self.packed += packed.len();
                self.pages.push(PackedClocks(packed));
                self.tail = Vec::new();
            }
        }
        Ok(value)
    }
}

#[test]
fn only_a_complete_walk_proves_the_clock_prefix() {
    let clock = |n| {
        Clock::new(
            Key(vec![n]),
            "task_complete",
            ContentRange {
                group: 1,
                start: 0,
                length: 1,
            },
            i64::from(n),
        )
    };
    let mut data = ReplayData::default();
    data.resume(&Key(vec![1]), vec![clock(2)]);
    assert!(!data.clocks_before(&Key(vec![3])));
    data.resume(&Key::start(), vec![clock(1), clock(2)]);
    assert!(data.clocks_before(&Key(vec![3])));
    assert!(!data.clocks_before(&Key(vec![2])));
    data.resume(&Key(vec![1]), Vec::new());
    assert!(data.clocks_before(&Key(vec![2])));
    data.resume(
        &Key::start(),
        (0..=ReplayData::MAX_MEMBERS).map(|_| clock(1)).collect(),
    );
    assert!(!data.clocks_before(&Key::past_every_row()));
}

#[test]
fn clock_pages_keep_the_exact_prefix_after_edits_and_withdrawals() {
    let conn = Connection::open_in_memory().unwrap();
    crate::content::register_group_body(&conn).unwrap();
    conn.execute_batch(
        "CREATE TABLE content_group(id INTEGER PRIMARY KEY,body BLOB,at INTEGER,length INTEGER)",
    )
    .unwrap();
    let mut pieces = ClockPieces::default();
    let mut ranges: Vec<_> = (0..ClockPieces::PAGE * 3 + 12)
        .map(|i| {
            let group = i as i64 + 1;
            let body = format!(r#"{{"item_id":"clock-{group}","other":[null,{group}]}}"#);
            conn.execute(
                "INSERT INTO content_group(id,body) VALUES(?1,?2)",
                rusqlite::params![group, crate::encoding::pack_bytes(body.as_bytes()).unwrap()],
            )
            .unwrap();
            ContentRange {
                group,
                start: 0,
                length: body.len() as i64,
            }
        })
        .collect();
    let mut check = |ranges: &[ContentRange]| {
        let mut reader = crate::content::Reader::default();
        let mut page = PageRead::default();
        for (i, &range) in ranges.iter().enumerate() {
            let item = pieces
                .read(i, range, &mut page, &mut reader, &conn)
                .unwrap();
            assert_eq!(item["other"][1], range.group);
        }
        pieces.truncate(ranges.len(), &mut page);
    };
    check(&ranges);
    let (_, hot) = crate::fixture::steps(&conn, |_| check(&ranges));
    assert_eq!(hot, 0);
    ranges.swap(ClockPieces::PAGE + 3, ClockPieces::PAGE * 2);
    check(&ranges);
    for end in [
        ClockPieces::PAGE * 2 + 1,
        ClockPieces::PAGE * 2,
        ClockPieces::PAGE - 1,
        0,
    ] {
        check(&ranges[..end]);
        check(&ranges);
    }
}

#[derive(Default)]
pub(crate) struct Events {
    items: BTreeMap<(Option<String>, String), Vec<Value>>,
    pub(crate) completed: BTreeMap<String, i64>,
}
impl Events {
    pub(crate) fn read(
        conn: &Connection,
        pk: i64,
        mut saved: Option<&mut ReplayData>,
    ) -> Result<Self> {
        let mut events = Self::default();
        let mut content = crate::content::Reader::with_group_cache();
        let prior = saved
            .as_deref_mut()
            .and_then(|cache| match std::mem::take(&mut cache.reuse) {
                Reuse::MessagesAndClocks => cache.members.take(),
                Reuse::Messages => None,
                Reuse::Neither => {
                    cache.messages = ClockMessages::default();
                    None
                }
            });
        let mut completion = conn.prepare_cached(
            "SELECT e.after_message_id,e.at,p.content_group,p.content_start+p.content_length,p.data_length,
                    (SELECT json_extract(m.attrs_json,'$.attrs.turn_id') FROM message m
                     WHERE m.id=e.after_message_id AND m.session_pk=e.session_pk)
             FROM event e JOIN event_parse p ON p.pk=e.statement_pk WHERE e.pk=? AND e.session_pk=?",
        )?;
        let keep = saved.is_some();
        let mut count = 0;
        let mut page = PageRead::default();
        let mut apply = |clock: &Clock| -> Result<()> {
            let mut read = |range| match &mut saved {
                Some(cache) => cache
                    .pieces
                    .read(count, range, &mut page, &mut content, conn),
                None => content.json(conn, range),
            };
            match clock.source {
                Source::Completion(id) => {
                    let (message, at, range, turn): (
                        Option<String>,
                        Option<i64>,
                        _,
                        Option<String>,
                    ) = completion.query_row([id, pk], |r| {
                        Ok((
                            r.get(0)?,
                            r.get(1)?,
                            ContentRange {
                                group: r.get(2)?,
                                start: r.get(3)?,
                                length: r.get(4)?,
                            },
                            r.get(5)?,
                        ))
                    })?;
                    let data = read(range)?;
                    let matches = !matches!((data["turn_id"].as_str(),turn.as_deref()), (Some(a),Some(b)) if a!=b);
                    let completed = match data.get("completed_at") {
                        Some(raw) if !raw.is_null() => query_language::time::epoch_seconds(raw)
                            .map(|time| time.at.as_millisecond()),
                        _ => at,
                    };
                    if matches && let (Some(message), Some(at)) = (message, completed) {
                        events.completed.insert(message, at);
                    }
                }
                Source::Item(range) => {
                    let data = read(range)?;
                    if let Some(id) = data["item_id"].as_str() {
                        let turn = data["turn_id"].as_str().map(str::to_owned);
                        events
                            .items
                            .entry((turn, id.into()))
                            .or_default()
                            .push(data);
                    }
                }
            }
            count += 1;
            Ok(())
        };
        let mut key_bytes = 0;
        let members = if let Some(clocks) = prior {
            for clock in &clocks {
                apply(clock)?;
                key_bytes += clock.key.0.capacity();
            }
            Some(clocks)
        } else {
            let mut statement = conn.prepare_cached(
                "SELECT e.session_order,e.id,e.kind,p.content_group,p.content_start+p.content_length,p.data_length,e.pk
                 FROM event e JOIN event_parse p ON p.pk=e.statement_pk
                 WHERE e.session_pk=? AND e.kind IN ('item_time','task_complete')
                 ORDER BY e.session_order,e.id"
            )?;
            let mut rows = statement.query([pk])?;
            let mut found = Vec::new();
            while let Some(row) = rows.next()? {
                let clock = Clock::from_row(row)?;
                apply(&clock)?;
                key_bytes += clock.key.0.capacity();
                if keep
                    && found.len() < ReplayData::MAX_MEMBERS
                    && key_bytes <= ReplayData::MAX_KEYS
                {
                    found.push(clock);
                }
            }
            (found.len() == count).then_some(found)
        };
        if let Some(cache) = saved {
            cache.pieces.truncate(count, &mut page);
            cache.key_bytes = if members.is_some() { key_bytes } else { 0 };
            cache.members = members;
        }
        Ok(events)
    }

    pub(crate) fn has_items(&self) -> bool {
        !self.items.is_empty()
    }

    pub(crate) fn item(
        &self,
        turn: Option<String>,
        call: &ClockCall,
        message: &str,
    ) -> Option<&Value> {
        let items = self.items.get(&(turn, call.call_id.clone()?))?;
        let mut matching = items
            .iter()
            .filter(|v| v["message_id"].as_str().is_none_or(|id| id == message));
        let item = matching.next()?;
        matching.all(|v| v == item).then_some(item)
    }
}

pub(crate) struct Rows {
    pub(crate) messages: Vec<Message>,
    pub(crate) tools: Vec<Tool>,
    pub(crate) facts: Vec<Interval>,
    pub(crate) completed: bool,
}

pub(crate) fn check(stages: &[polylogue_model::command::PipelineCommand]) -> bool {
    stages.iter().any(|stage| match stage.program.as_str() {
        "cargo" | "go" | "npm" | "pnpm" | "yarn" | "nix" => matches!(
            stage.subcommand(),
            Some("test" | "check" | "clippy" | "nextest" | "lint")
        ),
        "pytest" | "ruff" | "mypy" | "shellcheck" => true,
        _ => false,
    })
}

pub(crate) fn gap(
    previous: &Message,
    next: &Message,
    tokens: Option<i64>,
    completed: Option<i64>,
) -> Interval {
    let explicit = completed.filter(|at| {
        next.human_prompt()
            && previous.at.is_some_and(|start| start <= *at)
            && next.at.is_some_and(|end| *at <= end)
    });
    let party = if explicit.is_some() {
        Party::Human
    } else {
        previous.waiting_party()
    };
    Interval {
        message: previous.id.clone(),
        mode: None,
        position: None,
        call: None,
        party,
        activity: match party {
            Party::Human => "awaiting_input",
            Party::Model => "awaiting_model",
            _ => "unobserved",
        }
        .into(),
        start: explicit.or(previous.at),
        end: next.at,
        evidence: if explicit.is_some() {
            "task_complete"
        } else {
            "message_gap"
        }
        .into(),
        cause: Some(next.id.clone()),
        tokens: if party == Party::Model { tokens } else { None },
        censored: false,
        next_check: None,
    }
}

pub(crate) fn call_fact(
    message: &Message,
    tool: &mut Tool,
    call: &ClockCall,
    item: Option<&Value>,
) -> Interval {
    let evidence = if call.background {
        if let Some(start) = item.and_then(|v| v["started_at_ms"].as_i64()) {
            tool.start = Some(start);
        }
        "background_outcome"
    } else if let Some(item) = item {
        tool.start = item["started_at_ms"].as_i64();
        tool.end = item["completed_at_ms"].as_i64();
        tool.paired |= tool.end.is_some();
        "item_time"
    } else if call.result_at && tool.end.is_some() {
        "result_at"
    } else {
        "message_pair"
    };
    Interval {
        message: message.id.clone(),
        position: Some(call.position),
        call: call.call_id.clone(),
        party: Party::Tool,
        activity: tool.key.clone(),
        mode: Some(
            if call.background {
                "background"
            } else if call.poll {
                "poll"
            } else {
                "foreground"
            }
            .into(),
        ),
        start: tool.start,
        end: tool.end,
        evidence: evidence.into(),
        cause: call.result.clone(),
        tokens: None,
        censored: !tool.paired,
        next_check: None,
    }
}
impl Rows {
    pub(super) fn timeline(&self) -> Timeline {
        let mut timeline = Timeline {
            tools: vec![],
            waiting: vec![],
            stop_reported: self.completed
                || self
                    .messages
                    .iter()
                    .any(|m| m.author == "model" && m.stop.is_some()),
        };
        for fact in &self.facts {
            if let (Some(a), Some(b)) = (fact.start, fact.end)
                && fact.duration_ms().is_some()
            {
                if fact.party == Party::Tool {
                    timeline.tools.push((a, b, fact.activity.clone()));
                } else {
                    timeline.waiting.push((a, b, fact.party));
                }
            }
        }
        timeline
    }
}

pub(crate) type Derived = (Timing, Vec<Interval>);
pub(crate) fn derive(
    conn: &Connection,
    pk: i64,
    gap_ms: i64,
    saved: Option<&mut ReplayData>,
) -> Result<Derived> {
    let rows = crate::summary::span::replay_rows(conn, pk, saved)?;
    derive_rows(conn, pk, gap_ms, rows)
}

pub(crate) fn derive_rows(conn: &Connection, pk: i64, gap_ms: i64, rows: Rows) -> Result<Derived> {
    let (span, parties) = if rows.messages.is_empty() {
        from_events(conn, pk)?.finish()
    } else {
        calculate_with(&rows.messages, &rows.tools, gap_ms, Some(&rows.facts))
    };
    Ok(((span, parties), rows.facts))
}

const COLUMNS: &str = "message,position,call,party,activity,started_at,ended_at,evidence,cause,tokens,coverage='censored',next_check,mode";

fn stored_interval(r: &rusqlite::Row<'_>) -> rusqlite::Result<Interval> {
    Ok(Interval {
        message: r.get(0)?,
        position: r.get(1)?,
        call: r.get(2)?,
        party: r.name(3)?,
        activity: r.get(4)?,
        start: r.get(5)?,
        end: r.get(6)?,
        evidence: r.get(7)?,
        cause: r.get(8)?,
        tokens: r.get(9)?,
        censored: r.get(10)?,
        next_check: r.get(11)?,
        mode: r.get(12)?,
    })
}

/// A resumed fold starts at a checkpoint that can precede the change by
/// hundreds of intervals. Walk the matching prefix once instead of running
/// a conflicting insert for every row. Ordinals can have gaps during a fill.
fn unchanged(conn: &Connection, pk: i64, first: usize, facts: &[Interval]) -> Result<usize> {
    if facts.len() < 2 {
        return Ok(0);
    }
    let mut statement = conn.prepare_cached(&format!(
        "SELECT {COLUMNS},ordinal,coverage FROM session_interval
         WHERE session_pk=? AND ordinal>=? ORDER BY ordinal"
    ))?;
    let mut rows = statement.query(params![pk, first])?;
    let mut same = 0;
    for fact in facts {
        let Some(row) = rows.next()? else { break };
        if row.get::<_, usize>(13)? != first + same
            || stored_interval(row)? != *fact
            || row.get_ref(14)? != rusqlite::types::ValueRef::from(fact.coverage())
        {
            break;
        }
        same += 1;
    }
    Ok(same)
}

/// Exact page input for the disposable comparison hint. Lengths delimit
/// arbitrary text, including zero bytes. Missing and empty differ. Match
/// every field so adding a fact requires deciding how to compare it.
/// Older JSON page hints miss and fall back to the stored rows.
fn page_digest(bytes: &mut Vec<u8>, page: &[Interval]) -> [u8; 32] {
    bytes.clear();
    bytes.extend_from_slice(b"intervals-v1\0");
    for Interval {
        message,
        position,
        call,
        party,
        activity,
        mode,
        start,
        end,
        evidence,
        cause,
        tokens,
        censored,
        next_check,
    } in page
    {
        for text in [
            Some(message.as_str()),
            call.as_deref(),
            Some(party.as_str()),
            Some(activity.as_str()),
            mode.as_deref(),
            Some(evidence.as_str()),
            cause.as_deref(),
            next_check.as_deref(),
        ] {
            let len = text.map_or(u64::MAX, |s| s.len() as u64);
            bytes.extend_from_slice(&len.to_le_bytes());
            if let Some(s) = text {
                bytes.extend_from_slice(s.as_bytes());
            }
        }
        for number in [position, start, end, tokens] {
            bytes.push(u8::from(number.is_some()));
            if let Some(n) = number {
                bytes.extend_from_slice(&n.to_le_bytes());
            }
        }
        bytes.push(u8::from(*censored));
    }
    *blake3::hash(bytes).as_bytes()
}

/// Compare a full replay while the worker still holds the session and its
/// read snapshot. Only the changed suffix needs to cross to the writer.
pub(crate) fn changed_suffix(
    conn: &Connection,
    pk: i64,
    mut facts: Vec<Interval>,
    saved: Option<&mut ReplayData>,
) -> Result<(usize, Vec<Interval>)> {
    // All endpoints and links have been resolved. Compare complete pages
    // of these final rows, never just their message IDs or input clocks.
    // After the first difference, fall back to the exact stored comparison.
    const PAGE: usize = ReplayData::PAGE;
    let mut matched = 0;
    if let Some(data) = saved {
        let mut bytes = Vec::new();
        let mut pages = Vec::new();
        for (i, page) in facts
            .as_chunks::<PAGE>()
            .0
            .iter()
            .take(ReplayData::MAX_MEMBERS / PAGE)
            .enumerate()
        {
            let digest = page_digest(&mut bytes, page);
            if matched == i * PAGE && data.intervals.get(i) == Some(&digest) {
                matched += PAGE;
            }
            pages.push(digest);
        }
        data.intervals = pages;
    }
    let first = matched + unchanged(conn, pk, matched, &facts[matched..])?;
    if first == 0 {
        return Ok((0, facts));
    }
    Ok((first, facts.split_off(first)))
}

/// Replaces the session's intervals from ordinal `first` on.
pub(crate) fn write_intervals(
    conn: &Connection,
    pk: i64,
    first: usize,
    facts: &[Interval],
    links: &[(usize, Option<String>)],
) -> Result<()> {
    conn.prepare_cached("DELETE FROM session_interval WHERE session_pk=?1 AND ordinal>=?2")?
        .execute(params![pk, first + facts.len()])?;
    let same = unchanged(conn, pk, first, facts)?;
    // A check can still resolve an earlier edit in the matching prefix.
    put_intervals(conn, pk, first + same, &facts[same..], links)
}

/// Writes these intervals and leaves the session's others as they are.
pub(crate) fn put_intervals(
    conn: &Connection,
    pk: i64,
    first: usize,
    facts: &[Interval],
    links: &[(usize, Option<String>)],
) -> Result<()> {
    let mut statement=conn.prepare_cached("INSERT INTO session_interval(session_pk,ordinal,message,position,call,party,activity,started_at,ended_at,evidence,cause,tokens,coverage,next_check,mode)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(session_pk,ordinal) DO UPDATE SET
        (message,position,call,party,activity,started_at,ended_at,evidence,cause,tokens,coverage,next_check,mode)=
        (excluded.message,excluded.position,excluded.call,excluded.party,excluded.activity,excluded.started_at,excluded.ended_at,excluded.evidence,excluded.cause,excluded.tokens,excluded.coverage,excluded.next_check,excluded.mode)
        WHERE (message,position,call,party,activity,started_at,ended_at,evidence,cause,tokens,coverage,next_check,mode) IS NOT
        (excluded.message,excluded.position,excluded.call,excluded.party,excluded.activity,excluded.started_at,excluded.ended_at,excluded.evidence,excluded.cause,excluded.tokens,excluded.coverage,excluded.next_check,excluded.mode)")?;
    for (i, v) in facts.iter().enumerate() {
        statement.execute(params![
            pk,
            first + i,
            v.message,
            v.position,
            v.call,
            v.party.as_str(),
            v.activity,
            v.start,
            v.end,
            v.evidence,
            v.cause,
            v.tokens,
            v.coverage(),
            v.next_check,
            v.mode
        ])?;
    }
    let mut link=conn.prepare_cached("UPDATE session_interval SET next_check=?3 WHERE session_pk=?1 AND ordinal=?2 AND next_check IS NOT ?3")?;
    for (ordinal, target) in links {
        link.execute(params![pk, ordinal, target])?;
    }
    Ok(())
}

pub fn session_intervals(reader: &Reader<'_>, session: &str) -> Result<Vec<Interval>> {
    load(reader, session, None)
}
pub(super) fn load(
    reader: &Reader<'_>,
    session: &str,
    latest: Option<usize>,
) -> Result<Vec<Interval>> {
    let conn = reader.conn()?;
    let Some(pk) = conn
        .prepare_cached("SELECT pk FROM session WHERE id=?")?
        .query_row([session], |r| r.get::<_, i64>(0))
        .optional()?
    else {
        return Ok(vec![]);
    };
    if !crate::summary::is_current(conn, "session_span", pk)? {
        let facts = read_rows(conn, pk)?.facts;
        return Ok(match latest {
            None => facts,
            Some(n) => facts
                .into_iter()
                .rev()
                .filter(|v| v.party == Party::Tool)
                .take(n)
                .collect(),
        });
    }
    let order = if latest.is_some() {
        "AND party='tool' ORDER BY ordinal DESC"
    } else {
        "ORDER BY ordinal"
    };
    let mut query = conn.prepare_cached(&format!(
        "SELECT {COLUMNS} FROM session_interval WHERE session_pk=? {order} LIMIT ?"
    ))?;
    Ok(query
        .query_map(
            [pk, latest.and_then(|n| i64::try_from(n).ok()).unwrap_or(-1)],
            stored_interval,
        )?
        .collect::<rusqlite::Result<_>>()?)
}
