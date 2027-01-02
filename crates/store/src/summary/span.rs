//! A session's clocks, tool unions and time per party
//! ([`crate::measure::time`]), folded over its own messages.
//!
//! At a settled message only unfinished tool coverage crosses the cut.
//! The fold holds the clocks after its last settled message and settles
//! them when its state is kept, leaving the latest [`UNSETTLED_TAIL`] rows
//! unsettled. Consecutive rows with no start clock contribute counts and
//! ordering constraints. If a message or call starts before the settled
//! message, the run needs an earlier prefix.
//! Which code cells count depends on the calls a script ran between a cell
//! and its result (`session_sql::counts_as_action`), which later rows
//! decide. In a session no script ran a call in, every cell counts and the
//! fold is the answer; otherwise the end reads the session whole by that
//! rule and supplies the same calls to the counts summary.
use super::Output;
use super::ordered::{CallRow, Context, Key, MessageRow, OrderedSummary, ResumeCheck, SessionRow};
use crate::Result;
use crate::measure::time::{
    Message, OrderKey, Prefix, TimeRow, Tool, ToolSpan, UntimedRows, tool_time_key,
};
use polylogue_model::derived::CLUSTER_GAP_MS;
use serde::{Deserialize, Serialize};

pub(crate) struct SessionSpan;

/// How many of the latest rows a kept state leaves unsettled. A message
/// that starts before the settled message requires an earlier checkpoint.
/// Harness lines, prompts and parallel calls
/// are often stamped a little before the message stored before them (by
/// one or two rows, a few dozen at most); a message reaching back no
/// further than these rows joins them instead. The state grows by these
/// rows' clocks, call keys and IDs, about 450 bytes each in each of its two
/// calculations: 32 keeps all but a few sessions' kept states under
/// `ordered::END_STATE_LIMIT`, which a state must fit to be stored, where
/// 64 rows would not.
const UNSETTLED_TAIL: usize = 32;

#[derive(Default, Serialize, Deserialize)]
pub(crate) struct State {
    /// Every call counted, until a whole replay takes over. From then on
    /// only the presence of an own message matters to this calculation.
    with_code: SpanCalculation,
    /// The first row after which the intervals are read whole: it has a call
    /// a script ran, shown or not, or a recorded or coarse clock, and those
    /// can change the intervals of earlier rows.
    whole_from: Option<Key>,
    stream: Stream,
    /// The earliest and latest event time, the clocks of a session
    /// without messages of its own.
    events: Option<(i64, i64)>,
}

use crate::measure::time::intervals::{Events, ReplayData, Rows, call_fact, check, gap};

/// The only boundary information needed to emit a suffix. An edit that
/// outlives a check stays pending for the first check after its end.
#[derive(Default, Serialize, Deserialize)]
struct Stream {
    previous: Option<Message>,
    coarse: bool,
    ordinal: usize,
    edits: Vec<(usize, i64)>,
}

/// The inputs to a timing replay, before any late event is applied.
/// Keep the derived command key and classifications, never the command
/// body or the message's blocks.
#[derive(Clone, Serialize, Deserialize)]
struct ClockMessage {
    message: Message,
    coarse: bool,
    tokens: Option<i64>,
    calls: Vec<(Tool, ClockCall)>,
    turn: Option<String>,
}

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct ClockCall {
    // A timing key can combine or rename tools, and failed is not the raw
    // outcome. Keep the original grouping keys in disposable replay pages.
    tool: Option<String>,
    outcome: String,
    pub position: i64,
    pub call_id: Option<String>,
    pub result: Option<String>,
    pub background: bool,
    pub poll: bool,
    pub result_at: bool,
    edit: bool,
    check: bool,
}

impl ClockMessage {
    fn new(m: &MessageRow, turn: Option<String>, replay: bool) -> Self {
        Self {
            message: timed_message(m),
            coarse: coarse_clock(m),
            tokens: m.output_tokens,
            calls: m
                .calls
                .iter()
                .filter(|c| !replay || c.counted)
                .map(|c| {
                    (
                        timed_call(c, 0),
                        ClockCall {
                            tool: if replay { c.tool.clone() } else { None },
                            outcome: if replay {
                                c.outcome.clone()
                            } else {
                                String::new()
                            },
                            position: c.position,
                            call_id: c.call_id.clone(),
                            result: c.result.as_ref().map(|r| r.id.clone()),
                            background: c.background,
                            poll: c.poll,
                            result_at: c.result_at.is_some(),
                            edit: matches!(c.action.as_deref(), Some("file_edit" | "file_write")),
                            check: c.command.as_ref().is_some_and(|c| check(c.effective())),
                        },
                    )
                })
                .collect(),
            turn,
        }
    }

    fn heap(&self) -> usize {
        let bytes = |s: &Option<String>| s.as_ref().map_or(0, String::capacity);
        let m = &self.message;
        m.id.capacity()
            + m.author.capacity()
            + bytes(&m.prompt)
            + bytes(&m.stop)
            + bytes(&m.last_block)
            + bytes(&self.turn)
            + self.calls.capacity() * size_of::<(Tool, ClockCall)>()
            + self
                .calls
                .iter()
                .map(|(tool, c)| {
                    tool.key.capacity()
                        + bytes(&c.tool)
                        + c.outcome.capacity()
                        + bytes(&c.call_id)
                        + bytes(&c.result)
                })
                .sum::<usize>()
    }
}

#[derive(Default, Serialize, Deserialize)]
pub(crate) struct ClockMessages {
    pages: Vec<ClockPage>,
    #[serde(skip)]
    packed_bytes: usize,
    #[serde(skip)]
    through: Vec<u8>,
    #[serde(skip)]
    rows: Vec<ClockMessage>,
    #[serde(skip)]
    after: Option<Key>,
    has_items: bool,
    #[serde(skip)]
    heap: usize,
}

// Keep old rows in bounded groups. A script's membership depends on
// every message through its result, including ones outside this group.
#[derive(Serialize, Deserialize)]
struct ClockPage {
    after: Key,
    through: Vec<u8>,
    #[serde(with = "crate::encoding::bytes_as_text")]
    data: Box<[u8]>,
}

impl ClockPage {
    fn bytes(&self) -> usize {
        self.data.len() + self.after.0.capacity() + self.through.capacity()
    }
}

impl ClockMessages {
    pub(crate) fn page_bytes(&self) -> usize {
        self.packed_bytes
    }

    pub(crate) fn size(&self) -> usize {
        self.pages.capacity() * size_of::<ClockPage>()
            + self.packed_bytes
            + self.through.capacity()
            + self.heap
            + self.rows.capacity() * size_of::<ClockMessage>()
            + self.after.as_ref().map_or(0, |key| key.0.capacity())
    }

    pub(crate) fn before(&mut self, from: &Key) {
        let n = self
            .pages
            .iter()
            .take_while(|p| p.after.order() < from.order() && p.through.as_slice() < from.order())
            .count();
        self.pages.truncate(n);
        self.packed_bytes = self.pages.iter().map(ClockPage::bytes).sum();
        self.rows.clear();
        self.heap = 0;
        self.through.clear();
        self.after = self.pages.last().map(|p| p.after.clone());
    }

    fn keep_message(&mut self, row: &ClockMessage, m: &MessageRow) -> Result<bool> {
        const LIMIT: usize = 16 << 20;
        if !self.keep(row, m.key.clone(), LIMIT) {
            return Ok(false);
        }
        for result in m.calls.iter().filter_map(|c| c.result.as_ref()) {
            if result.order > self.through {
                self.through.clone_from(&result.order);
            }
        }
        if self.rows.len() == 1024 {
            let data = crate::encoding::pack_json(&self.rows)?;
            let page = ClockPage {
                after: m.key.clone(),
                through: std::mem::take(&mut self.through),
                data: data.into_boxed_slice(),
            };
            self.packed_bytes += page.bytes();
            self.pages.push(page);
            self.rows.clear();
            self.heap = 0;
            if self.size() > LIMIT {
                self.packed_bytes -= self.pages.pop().expect("just pushed").bytes();
                self.after = self.pages.last().map(|p| p.after.clone());
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Keep a contiguous prefix. The next replay can still start at its
    /// last row if the rest of a long session would exceed the budget.
    fn keep(&mut self, row: &ClockMessage, key: Key, limit: usize) -> bool {
        let extra = if self.rows.len() == self.rows.capacity() {
            self.rows.len().clamp(4, 4096)
        } else {
            0
        };
        let bytes = row.heap();
        if self.size() + bytes + extra * size_of::<ClockMessage>() + key.0.capacity() > limit {
            return false;
        }
        self.rows.reserve_exact(extra);
        self.rows.push(row.clone());
        self.heap += bytes;
        self.after = Some(key);
        true
    }
}

struct Replay<'a> {
    events: &'a Events,
    messages: &'a mut Vec<Message>,
    tools: &'a mut Vec<Tool>,
}

fn coarse_clock(m: &MessageRow) -> bool {
    matches!(
        m.at_precision.as_deref(),
        Some("day" | "month" | "bounded" | "minute" | "year")
    )
}

impl Stream {
    fn push(&mut self, m: ClockMessage, mut replay: Option<Replay<'_>>, out: &mut Output) {
        let message = &m.message;
        let coarse = m.coarse;
        if let Some(previous) = &self.previous {
            let completion = replay
                .as_ref()
                .and_then(|r| r.events.completed.get(&previous.id).copied());
            let mut fact = gap(previous, message, m.tokens, completion);
            if self.coarse || coarse {
                fact.party = crate::measure::time::Party::Unattributed;
                fact.activity = "unobserved".into();
                fact.evidence = "coarse_clock".into();
                fact.tokens = None;
            }
            out.intervals.push(fact);
            self.ordinal += 1;
        }
        for (mut tool, call) in m.calls {
            tool.message_index = replay.as_ref().map_or(0, |r| r.messages.len());
            let item = replay
                .as_ref()
                .and_then(|r| r.events.item(m.turn.clone(), &call, &message.id));
            let mut fact = call_fact(message, &mut tool, &call, item);
            if coarse && item.is_none() {
                fact.evidence = "coarse_clock".into();
                tool.start = None;
            }
            if call.check
                && let Some(start) = fact.start
            {
                self.edits.retain(|&(ordinal, end)| {
                    if end > start {
                        return true;
                    }
                    out.check_links
                        .push((ordinal, Some(format!("{}#{}", message.id, call.position))));
                    false
                });
            }
            if call.edit
                && fact.duration_ms().is_some()
                && let Some(end) = fact.end
            {
                self.edits.push((self.ordinal, end));
            }
            out.intervals.push(fact);
            self.ordinal += 1;
            if let Some(r) = &mut replay {
                r.tools.push(tool);
            }
        }
        if let Some(r) = replay {
            r.messages.push(message.clone());
        }
        self.previous = Some(m.message);
        self.coarse = coarse;
    }
}

pub(crate) fn read_rows(conn: &rusqlite::Connection, pk: i64) -> Result<Rows> {
    replay_rows(conn, pk, None)
}

pub(crate) fn replay_rows(
    conn: &rusqlite::Connection,
    pk: i64,
    saved: Option<&mut ReplayData>,
) -> Result<Rows> {
    replay_with_calls(conn, pk, saved, None)
}

fn replay_with_calls(
    conn: &rusqlite::Connection,
    pk: i64,
    saved: Option<&mut ReplayData>,
    mut groups: Option<&mut super::counts::CallGroups>,
) -> Result<Rows> {
    let mut saved = saved;
    let events = Events::read(conn, pk, saved.as_deref_mut())?;
    let mut prefix = saved.as_deref_mut().and_then(ReplayData::take_messages);
    let mut stream = Stream::default();
    let mut out = Output::default();
    let (mut messages, mut tools) = (Vec::new(), Vec::new());
    let mut push = |mut m: ClockMessage| {
        if let Some(groups) = &mut groups {
            for (_, call) in &mut m.calls {
                *groups
                    .entry((call.tool.take(), std::mem::take(&mut call.outcome)))
                    .or_default() += 1;
            }
        }
        stream.push(
            m,
            Some(Replay {
                events: &events,
                messages: &mut messages,
                tools: &mut tools,
            }),
            &mut out,
        )
    };
    let mut source = super::ordered::Rows::for_timing(pk);
    if let Some(prior) = &mut prefix {
        // A first item clock makes the original turn IDs relevant.
        if events.has_items() && !prior.has_items {
            *prior = ClockMessages::default();
        }
        prior.has_items = events.has_items();
        if let Some(after) = &prior.after {
            source = super::ordered::Rows::for_timing_after(pk, after);
        }
        for page in &prior.pages {
            for m in crate::encoding::unpack_json::<Vec<ClockMessage>>(&page.data)? {
                push(m);
            }
        }
        for m in &prior.rows {
            push(m.clone());
        }
    }
    let mut turn = conn.prepare_cached(
        "SELECT json_extract(attrs_json,'$.attrs.turn_id') FROM message WHERE pk=?",
    )?;
    let mut filling = prefix.as_mut();
    while let Some(m) = source.next_message(conn)? {
        let turn = if m.calls.is_empty() || !events.has_items() {
            None
        } else {
            turn.query_row([m.pk], |row| row.get(0))?
        };
        let row = ClockMessage::new(&m, turn, true);

        if let Some(prior) = &mut filling
            && !prior.keep_message(&row, &m)?
        {
            filling = None;
        }
        push(row);
    }
    if let Some(data) = saved {
        data.messages = prefix.unwrap_or_default();
    }
    for (ordinal, target) in out.check_links {
        out.intervals[ordinal].next_check = target;
    }
    Ok(Rows {
        messages,
        tools,
        facts: out.intervals,
        completed: !events.completed.is_empty(),
    })
}

/// The calculation up to its last settled message, and the rows after it.
#[derive(Default, Serialize, Deserialize)]
struct SpanCalculation {
    prefix: Prefix,
    pending: Vec<UnsettledRow>,
}

#[derive(Serialize, Deserialize)]
enum UnsettledRow {
    /// Always first, so remainder milliseconds still go to the earlier calls.
    Running(Vec<ToolSpan>),
    Clocked {
        key: OrderKey,
        earliest_start: i64,
        message: Message,
        tools: Vec<Tool>,
        placement: CallPlacement,
    },
    Untimed {
        rows: UntimedRows,
        placement: CallPlacement,
    },
}

/// Calls constrain the settlement boundary even without start clocks.
#[derive(Default, Serialize, Deserialize)]
struct CallPlacement {
    furthest_result: Option<OrderKey>,
    /// If no call crosses a clock we can settle even without a wait there.
    latest_end: Option<i64>,
    /// An unpaired call in or after the latest model message of these rows.
    waiting: bool,
}

impl CallPlacement {
    fn add(&mut self, call: &CallRow) {
        self.waiting |= !call.paired;
        if let Some(end) = call
            .result
            .as_ref()
            .and_then(|r| r.own_at)
            .or(call.result_at)
        {
            self.latest_end = self.latest_end.max(Some(end));
        }
        if let Some(result) = &call.result
            && self
                .furthest_result
                .as_ref()
                .is_none_or(|(order, id)| (&result.order, &result.id) > (order, id))
        {
            self.furthest_result = Some((result.order.clone(), result.id.clone()));
        }
    }
}

impl UnsettledRow {
    fn calculation(&self) -> TimeRow<'_> {
        match self {
            Self::Running(rest) => TimeRow::Running(rest),
            Self::Clocked { message, tools, .. } => TimeRow::Message(message, tools),
            Self::Untimed { rows, .. } => TimeRow::Untimed(rows),
        }
    }

    fn model(&self) -> bool {
        match self {
            Self::Running(_) => false,
            Self::Clocked { message, .. } => message.author == "model",
            Self::Untimed { rows, .. } => rows.model,
        }
    }

    fn earliest_start(&self) -> Option<i64> {
        match self {
            Self::Clocked { earliest_start, .. } => Some(*earliest_start),
            Self::Running(_) | Self::Untimed { .. } => None,
        }
    }
}

/// A message as the time calculation reads it.
pub(super) fn timed_message(m: &MessageRow) -> Message {
    let last = m.blocks.last();
    Message {
        id: m.id.clone(),
        at: m.at,
        author: m.written_by.clone(),
        prompt: m.prompt_kind.clone(),
        stop: m.stop_reason.clone(),
        last_block: last.map(|b| b.kind.clone()),
        open_call: last.is_some_and(|b| m.calls.iter().any(|c| c.block_pk == b.pk && !c.paired)),
    }
}

/// A call of the message at `message_index` as the time calculation reads it.
pub(super) fn timed_call(call: &CallRow, message_index: usize) -> Tool {
    Tool {
        message_index,
        key: tool_time_key(
            call.action.as_deref(),
            call.tool.as_deref(),
            call.command.as_ref(),
            call.command_norm.as_deref(),
        ),
        start: call.at,
        end: if call.background && !call.paired {
            None
        } else if call.background && call.result.is_none() {
            call.result_at
        } else {
            call.result.as_ref().and_then(|r| r.own_at)
        },
        paired: call.paired,
        failed: call.outcome == "error",
    }
}

/// The intervals emitted up to a state.
pub(super) struct Emitted {
    pub count: usize,
    /// Edits still waiting for a check, which a later row decides.
    pub open: Vec<usize>,
}

impl State {
    pub(super) fn emitted(&self) -> Emitted {
        Emitted {
            count: self.stream.ordinal,
            open: self
                .stream
                .edits
                .iter()
                .map(|&(ordinal, _)| ordinal)
                .collect(),
        }
    }

    pub(super) fn whole_from(&self) -> Option<&Key> {
        self.whole_from.as_ref()
    }

    pub(super) fn can_resume(&self, at: i64) -> bool {
        self.whole_from.is_some() || self.with_code.can_resume(at)
    }
}

impl SpanCalculation {
    fn has_messages(&self) -> bool {
        !self.prefix.is_empty() || !self.pending.is_empty()
    }

    fn can_resume(&self, start: i64) -> bool {
        self.prefix.end.as_ref().is_none_or(|(_, at)| start >= *at)
    }

    /// Adds a message, with the calls `counted` keeps; whether its rows
    /// start before what is settled.
    fn add(&mut self, m: &MessageRow, counted: impl Fn(&CallRow) -> bool) -> ResumeCheck {
        let earliest_start =
            m.at.into_iter()
                .chain(m.calls.iter().filter(|c| counted(c)).filter_map(|c| c.at))
                .min();
        let Some(earliest_start) = earliest_start else {
            if !matches!(self.pending.last(), Some(UnsettledRow::Untimed { .. })) {
                self.pending.push(UnsettledRow::Untimed {
                    rows: UntimedRows::default(),
                    placement: CallPlacement::default(),
                });
            }
            let Some(UnsettledRow::Untimed { rows, placement }) = self.pending.last_mut() else {
                unreachable!("an untimed row is last");
            };
            if m.written_by == "model" {
                placement.waiting = false;
            }
            rows.add_message(
                &m.written_by,
                m.prompt_kind.as_deref(),
                m.stop_reason.as_deref(),
            );
            for call in m.calls.iter().filter(|c| counted(c)) {
                rows.add_call(call.paired);
                placement.add(call);
            }
            return ResumeCheck::Continue;
        };
        if !self.can_resume(earliest_start) {
            return ResumeCheck::Restart(earliest_start);
        }
        let mut placement = CallPlacement::default();
        let tools = m
            .calls
            .iter()
            .filter(|c| counted(c))
            .map(|call| {
                placement.add(call);
                timed_call(call, 0)
            })
            .collect();
        self.pending.push(UnsettledRow::Clocked {
            key: (m.order.clone(), m.id.clone()),
            earliest_start,
            message: timed_message(m),
            tools,
            placement,
        });
        ResumeCheck::Continue
    }

    /// The last message before row `before` that can be settled.
    /// No later row reaches back before its clock. Calls up
    /// to it have their results up to it, or a later model message has
    /// passed them.
    fn settled(&self, before: usize) -> Option<usize> {
        let last_model = self
            .pending
            .iter()
            .rposition(UnsettledRow::model)
            .unwrap_or(0);
        let mut earliest = None;
        let later: Vec<_> = self
            .pending
            .iter()
            .rev()
            .map(|row| {
                let after = earliest;
                earliest = earliest.into_iter().chain(row.earliest_start()).min();
                after
            })
            .collect();
        let mut found = None;
        let mut latest = self.prefix.last();
        let mut furthest = None;
        let mut ends = None;
        for (i, (row, later)) in self
            .pending
            .iter()
            .zip(later.into_iter().rev())
            .enumerate()
            .take(before)
        {
            let placement = match row {
                UnsettledRow::Running(rest) => {
                    ends = rest.iter().map(|(_, b, _)| *b).max();
                    continue;
                }
                UnsettledRow::Clocked { placement, .. }
                | UnsettledRow::Untimed { placement, .. } => placement,
            };
            if i >= last_model && placement.waiting {
                break;
            }
            furthest = furthest.max(placement.furthest_result.as_ref());
            ends = ends.max(placement.latest_end);
            if let UnsettledRow::Clocked { key, message, .. } = row
                && let Some(at) = message.at
            {
                latest = latest.max(Some(at));
                // Splitting an uninterrupted interval changes which tool
                // gets a remainder millisecond. A positive wait already
                // ends a segment in the attribution sweep.
                let wait_ends = matches!(self.pending[..i].last(),
                    Some(UnsettledRow::Clocked { message: prev, .. })
                        if prev.at.is_some_and(|p| p < at));
                if latest == Some(at)
                    && later.is_none_or(|start| start >= at)
                    && furthest.is_none_or(|result| result <= key)
                    && (wait_ends || ends.is_none_or(|end| end <= at))
                {
                    found = Some(i);
                }
            }
        }
        found
    }

    /// Adds the pending messages up to the last settled one before the
    /// unsettled tail to the prefix.
    fn settle(&mut self) {
        let Some(c) = self.settled(self.pending.len().saturating_sub(UNSETTLED_TAIL)) else {
            return;
        };
        let UnsettledRow::Clocked { key, message, .. } = &self.pending[c] else {
            unreachable!("a settled message has a clock");
        };
        let at = message.at.expect("a settled message is timed");
        self.prefix.end = Some((key.clone(), at));
        let running = self.prefix.extend(
            self.pending[..=c].iter().map(UnsettledRow::calculation),
            CLUSTER_GAP_MS,
            None,
            Some(at),
        );
        self.pending.splice(
            ..=c,
            (!running.is_empty()).then_some(UnsettledRow::Running(running)),
        );
    }

    fn whole(&self) -> Prefix {
        let mut whole = self.prefix.clone();
        whole.extend(
            self.pending.iter().map(UnsettledRow::calculation),
            CLUSTER_GAP_MS,
            None,
            None,
        );
        whole
    }
}

impl OrderedSummary for SessionSpan {
    type State = State;
    const NAME: &'static str = "session_span";
    const VERSION: i64 = 7;

    fn step(
        state: &mut State,
        row: &SessionRow,
        _: &Context<'_>,
        out: &mut Output,
    ) -> Result<ResumeCheck> {
        match row {
            SessionRow::Event(e) => {
                if e.times_messages() {
                    state.whole_from.get_or_insert_with(|| e.key.clone());
                }
                if let Some(at) = e.at {
                    state.events = Some(match state.events {
                        Some((a, b)) => (a.min(at), b.max(at)),
                        None => (at, at),
                    });
                }
            }
            SessionRow::Message(m) => {
                if m.calls.iter().any(|c| c.run_by_script) || (m.own && coarse_clock(m)) {
                    state.whole_from.get_or_insert_with(|| m.key.clone());
                }
                if m.own {
                    if state.whole_from.is_none() {
                        state
                            .stream
                            .push(ClockMessage::new(m, None, false), None, out);
                    } else if state.with_code.has_messages() {
                        // An early start cannot invalidate a settlement
                        // that the answer will never use.
                        return Ok(ResumeCheck::Continue);
                    }
                    return Ok(state.with_code.add(m, |_| true));
                }
            }
        }
        Ok(ResumeCheck::Continue)
    }

    fn rest(state: &mut State) {
        if state.whole_from.is_none() {
            state.with_code.settle();
        } else if !state.with_code.pending.is_empty() {
            // Keep evidence of an own message for has_messages(). If all
            // rows were settled, the prefix already provides that evidence.
            // A change removing the replay trigger resumes before this state.
            state.with_code.pending.truncate(1);
            state.with_code.prefix = Prefix::default();
        }
    }

    fn end(state: &State, cx: &Context<'_>, out: &mut Output) -> Result<()> {
        out.interval_first = state.stream.ordinal - out.intervals.len();
        if let Some(from) = &state.whole_from {
            // With no own messages, even ordinary events can move the
            // endpoints. Otherwise only messages and their clocks matter.
            if cx.timing_unchanged && state.with_code.has_messages() {
                return Ok(());
            }
            let mut calls = super::counts::CallGroups::new();
            let rows = replay_with_calls(
                cx.conn,
                cx.session_pk,
                cx.timing.borrow_mut().as_mut(),
                Some(&mut calls),
            )?;
            if let Some(counts) = &mut out.counts {
                super::counts::replayed_calls(counts, calls)?;
            }
            let (span, facts) = crate::measure::time::intervals::derive_rows(
                cx.conn,
                cx.session_pk,
                CLUSTER_GAP_MS,
                rows,
            )?;
            let (first, changed) = crate::measure::time::intervals::changed_suffix(
                cx.conn,
                cx.session_pk,
                facts,
                cx.timing.borrow_mut().as_mut(),
            )?;
            out.whole_intervals = Some((from.clone(), first, changed));
            out.span = Some(std::sync::Arc::new(span));
            return Ok(());
        }
        out.check_links.extend(
            state
                .stream
                .edits
                .iter()
                .map(|(ordinal, _)| (*ordinal, None)),
        );
        let part = &state.with_code;
        let whole = part.whole();
        let whole = match state.events {
            Some((first, last)) if whole.is_empty() => Prefix::of_events(first, last),
            _ => whole,
        };
        out.span = Some(std::sync::Arc::new(whole.finish()));
        Ok(())
    }
}

#[cfg(test)]
mod tests;
