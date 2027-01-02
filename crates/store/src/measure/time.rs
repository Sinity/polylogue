//! Recorded clocks and interval calculations. No notes, settings or clock reads.
use super::Selection;
use crate::cell::Cell;
use crate::row::Columns as _;
use crate::session_sql;
use crate::{Reader, Result};
use polylogue_model::derived::CLUSTER_GAP_MS;
use rusqlite::{Connection, OptionalExtension, params, params_from_iter};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// A message's place in session order (`message_session`): its
/// `session_order` and ID.
pub(crate) type OrderKey = (Vec<u8>, String);

#[derive(schemars::JsonSchema, Debug, Clone, PartialEq, Serialize)]
pub struct Span {
    pub first_at: Option<i64>,
    pub last_at: Option<i64>,
    pub time_source: String,
    pub wall_ms: Option<i64>,
    pub clustered_ms: Option<i64>,
    pub tool_sum_ms: Option<i64>,
    pub tool_union_ms: Option<i64>,
    pub tool_overlap_ms: Option<i64>,
    pub tool_untimed: i64,
    pub tool_no_result: i64,
    pub tool_same_timestamp: i64,
    pub tool_reversed: i64,
    pub timed_messages: i64,
    pub untimed_messages: i64,
    pub unordered_gaps: i64,
    pub first_failure_at: Option<i64>,
    pub prompts_to_failure: i64,
    pub prompted: bool,
    pub ends_with: String,
    pub ends_with_message: Option<String>,
    pub last_stop_reason: Option<String>,
    /// The clustered intervals as one sorted, disjoint list: the moments
    /// the session was active, which selections union across sessions.
    #[serde(skip)]
    pub active: Vec<(i64, i64)>,
}

pub use polylogue_model::read::{Interval, Party};
pub(crate) mod intervals;
mod window;
pub use intervals::session_intervals;
pub(crate) use intervals::{derive, put_intervals, write_intervals};
pub use window::{Window, window};

#[derive(schemars::JsonSchema, Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PartyTime {
    pub party: Party,
    pub key: String,
    pub ms: i64,
}

#[derive(schemars::JsonSchema, Debug, Serialize)]
pub struct SessionTime {
    pub session: String,
    pub span: Option<Span>,
    pub parties: Vec<PartyTime>,
    pub computed_at_read: bool,
    pub parameters: &'static [polylogue_model::derived::Parameter],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct Message {
    pub id: String,
    pub at: Option<i64>,
    pub author: String,
    pub prompt: Option<String>,
    pub stop: Option<String>,
    pub last_block: Option<String>,
    pub open_call: bool,
}

impl Message {
    fn human_prompt(&self) -> bool {
        human_prompt(&self.author, self.prompt.as_deref())
    }

    fn ends_with(&self) -> &'static str {
        if self.last_block.as_deref() == Some("tool_result") {
            "tool_result"
        } else if self.last_block.as_deref() == Some("tool_call") && self.open_call {
            "tool_call_open"
        } else if self.human_prompt() {
            "human_prompt"
        } else if self.author == "human" && self.prompt.as_deref() == Some("command") {
            "human_command"
        } else if self.author == "model" {
            "model_text"
        } else if self.author == "harness" {
            "harness"
        } else {
            "unknown"
        }
    }

    fn waiting_party(&self) -> Party {
        if self.human_prompt() || self.last_block.as_deref() == Some("tool_result") {
            Party::Model
        } else if self.author == "model" && self.stop.as_deref() == Some("end_turn") {
            Party::Human
        } else {
            Party::Unattributed
        }
    }
}

fn human_prompt(author: &str, prompt: Option<&str>) -> bool {
    author == "human" && prompt == Some("prose")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct Tool {
    /// Only used to group calls in the read-time calculation.
    #[serde(skip)]
    pub message_index: usize,
    pub key: String,
    pub start: Option<i64>,
    pub end: Option<i64>,
    pub paired: bool,
    pub failed: bool,
}

/// What a call's recorded clocks say about how long it ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CallTime {
    /// Its result is recorded strictly after its start.
    Ran(i64, i64),
    /// No result is recorded: unfinished as last observed, never ended.
    NoResult,
    SameTimestamp,
    Reversed,
    /// A clock is missing at either end.
    Untimed,
}

impl Tool {
    pub(crate) fn time(&self) -> CallTime {
        if !self.paired {
            return CallTime::NoResult;
        }
        match self.start.zip(self.end) {
            Some((a, b)) if b > a => CallTime::Ran(a, b),
            Some((a, b)) if a == b => CallTime::SameTimestamp,
            Some(_) => CallTime::Reversed,
            None => CallTime::Untimed,
        }
    }
}

/// Consecutive messages where neither a message nor any of its counted
/// calls has a start clock. They contribute counts and break the gap between
/// their timed neighbors, but contribute no intervals or timed failures.
#[derive(Default, Serialize, Deserialize)]
pub(crate) struct UntimedRows {
    messages: i64,
    prompts: i64,
    tools: i64,
    tool_no_result: i64,
    stop_reported: bool,
    pub(crate) model: bool,
    last_model_stop: Option<String>,
}

impl UntimedRows {
    pub(crate) fn add_message(&mut self, author: &str, prompt: Option<&str>, stop: Option<&str>) {
        self.messages += 1;
        self.prompts += i64::from(human_prompt(author, prompt));
        if author == "model" {
            self.model = true;
            self.stop_reported |= stop.is_some();
            self.last_model_stop = stop.map(str::to_owned);
        }
    }

    pub(crate) fn add_call(&mut self, paired: bool) {
        self.tools += 1;
        self.tool_no_result += i64::from(!paired);
    }
}

pub(crate) type ToolSpan = (i64, i64, String);

pub(crate) enum TimeRow<'a> {
    /// Remaining coverage of calls already counted, in original call order.
    Running(&'a [ToolSpan]),
    Message(&'a Message, &'a [Tool]),
    Untimed(&'a UntimedRows),
}

/// The key a tool call's time is attributed under. A shell call of one
/// stage is keyed by its normalized command; a compound one, attributed as
/// one interval, by its stages' command names (program, and the subcommand
/// of a multi-command program) in order, so calls that differ only in their
/// arguments share a key (docs/measures.md, where the time went).
pub(crate) fn tool_time_key(
    action: Option<&str>,
    tool: Option<&str>,
    command: Option<&polylogue_model::command::Invocation>,
    normalized: Option<&str>,
) -> String {
    // A call with neither an action nor a tool name is of no known kind.
    let named = action
        .or(tool)
        .unwrap_or(polylogue_model::ToolAction::Other.as_str());
    if action == Some("shell") {
        if let Some(key) = command.and_then(|c| c.compound_key()) {
            return key.to_owned();
        }
        return normalized.unwrap_or(named).to_owned();
    }
    named.to_owned()
}

use crate::summary::span::read_rows;

/// A single session's recorded intervals, clipped at each requested pair
/// of call clocks by the same overlap rule as the session report.
pub(super) struct Timeline {
    tools: Vec<(i64, i64, String)>,
    waiting: Vec<(i64, i64, Party)>,
    stop_reported: bool,
}

impl Timeline {
    pub(super) fn read(conn: &Connection, pk: i64) -> Result<Self> {
        Ok(read_rows(conn, pk)?.timeline())
    }

    pub(super) fn between(&self, first: i64, last: i64) -> Vec<PartyTime> {
        let mut parties = split(first, last, &self.tools, &self.waiting);
        if !self.stop_reported {
            parties.retain(|p| p.party != Party::Human);
        }
        parties
    }
}

/// The same calculation serves the derivation and a read of a behind session.
pub(crate) fn compute(conn: &Connection, pk: i64, gap_ms: i64) -> Result<(Span, Vec<PartyTime>)> {
    Ok(derive(conn, pk, gap_ms, None)?.0)
}

/// A session without messages takes its clocks from its events.
pub(crate) fn from_events(conn: &Connection, pk: i64) -> Result<Prefix> {
    let (first, last): (Option<i64>, Option<i64>) = conn.query_row(
        "SELECT min(at),max(at) FROM event WHERE session_pk=?1",
        [pk],
        |r| <(_, _)>::try_from(r),
    )?;
    Ok(match first.zip(last) {
        Some((first, last)) => Prefix::of_events(first, last),
        None => Prefix::default(),
    })
}

#[cfg(test)]
fn calculate(messages: &[Message], tools: &[Tool], gap_ms: i64) -> (Span, Vec<PartyTime>) {
    calculate_with(messages, tools, gap_ms, None)
}
fn calculate_with(
    messages: &[Message],
    mut tools: &[Tool],
    gap_ms: i64,
    facts: Option<&[Interval]>,
) -> (Span, Vec<PartyTime>) {
    let mut prefix = Prefix::default();
    let rows = messages.iter().enumerate().map(|(index, message)| {
        let count = tools
            .iter()
            .take_while(|tool| tool.message_index == index)
            .count();
        let (calls, rest) = tools.split_at(count);
        tools = rest;
        TimeRow::Message(message, calls)
    });
    prefix.extend(rows, gap_ms, facts, None);
    prefix.finish()
}

/// The calculation's state after a run of a session's messages in order.
/// The next run includes only unfinished tool coverage and later rows.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Prefix {
    /// The settled message the prefix ends at, and its time.
    pub end: Option<(OrderKey, i64)>,
    first: Option<i64>,
    last: Option<i64>,
    timed: i64,
    untimed: i64,
    unordered_gaps: i64,
    /// The last message's time and the party the gap after it waits in.
    previous: Option<(Option<i64>, Party)>,
    tools: i64,
    intervals: i64,
    tool_untimed: i64,
    tool_no_result: i64,
    tool_same_timestamp: i64,
    tool_reversed: i64,
    tool_sum_ms: i64,
    tool_union_ms: i64,
    clustered_ms: i64,
    prompts: i64,
    /// The earliest failed call's start, and the prompts up to its message.
    failure: Option<(i64, i64)>,
    stop_reported: bool,
    /// The last model message's stop reason, once a model message exists.
    last_model_stop: Option<Option<String>>,
    /// What the last message ends with, and its ID, when it is timed.
    ends: Option<(String, String)>,
    parties: Vec<PartyTime>,
    /// The clustered intervals so far, sorted and disjoint.
    active: Vec<(i64, i64)>,
}

impl Prefix {
    /// Add each call once. At an existing sweep boundary, return only the
    /// part whose coverage and attribution belong to a later run.
    pub(crate) fn extend<'a>(
        &mut self,
        rows: impl IntoIterator<Item = TimeRow<'a>>,
        gap_ms: i64,
        facts: Option<&[Interval]>,
        through: Option<i64>,
    ) -> Vec<ToolSpan> {
        let last_before = self.last;
        let mut clustered = Vec::new();
        let mut waiting = Vec::new();
        let mut intervals = Vec::new();
        let mut last_message = None;
        for row in rows {
            let (m, tools) = match row {
                TimeRow::Running(rest) => {
                    intervals.extend_from_slice(rest);
                    continue;
                }
                TimeRow::Message(message, tools) => (message, tools),
                TimeRow::Untimed(rows) => {
                    self.untimed += rows.messages;
                    self.prompts += rows.prompts;
                    self.tools += rows.tools;
                    self.tool_untimed += rows.tools;
                    self.tool_no_result += rows.tool_no_result;
                    self.stop_reported |= rows.stop_reported;
                    if rows.model {
                        self.last_model_stop = Some(rows.last_model_stop.clone());
                    }
                    self.previous = None;
                    self.ends = None;
                    last_message = None;
                    continue;
                }
            };
            match m.at {
                Some(at) => {
                    self.timed += 1;
                    self.first = Some(self.first.map_or(at, |f| f.min(at)));
                    self.last = Some(self.last.map_or(at, |l| l.max(at)));
                }
                None => self.untimed += 1,
            }
            if m.human_prompt() {
                self.prompts += 1;
            }
            if m.author == "model" {
                self.stop_reported |= m.stop.is_some();
                self.last_model_stop = Some(m.stop.clone());
            }
            if let (Some((Some(a), party)), Some(b)) = (&self.previous, m.at) {
                if b < *a {
                    self.unordered_gaps += 1;
                } else {
                    if b - a <= gap_ms {
                        clustered.push((*a, b));
                    }
                    if facts.is_none() {
                        waiting.push((*a, b, *party));
                    }
                }
            }
            self.previous = Some((m.at, m.waiting_party()));
            last_message = Some(m);
            for tool in tools {
                self.tools += 1;
                if tool.failed
                    && let Some(start) = tool.start
                    && self.failure.is_none_or(|(at, _)| start < at)
                {
                    self.failure = Some((start, self.prompts));
                }
                match tool.time() {
                    CallTime::Ran(a, b) => {
                        self.intervals += 1;
                        self.tool_sum_ms += b - a;
                        intervals.push((a, b, tool.key.clone()));
                    }
                    untimed => {
                        self.tool_untimed += 1;
                        match untimed {
                            CallTime::NoResult => self.tool_no_result += 1,
                            CallTime::SameTimestamp => self.tool_same_timestamp += 1,
                            CallTime::Reversed => self.tool_reversed += 1,
                            _ => {}
                        }
                    }
                }
            }
        }
        if let Some(facts) = facts {
            for gap in facts.iter().filter(|v| v.party != Party::Tool) {
                self.stop_reported |= gap.evidence == "task_complete";
                if let Some((a, b)) = gap.start.zip(gap.end)
                    && gap.duration_ms().is_some()
                {
                    waiting.push((a, b, gap.party));
                }
            }
        }
        if let Some(m) = last_message {
            self.ends = m.at.map(|_| (m.ends_with().to_owned(), m.id.clone()));
        }
        let mut running = Vec::new();
        if let Some(at) = through {
            intervals.retain_mut(|(start, end, tool)| {
                if *end > at {
                    running.push((at.max(*start), *end, tool.clone()));
                    *end = at;
                }
                *start < *end
            });
        }
        let spans: Vec<_> = intervals.iter().map(|(a, b, _)| (*a, *b)).collect();
        clustered.extend(spans.iter().copied());
        self.tool_union_ms += union_ms(spans);
        // A replay starts empty. Use the same disjoint runs for its
        // duration and its stored activity. A resumed prefix still adds
        // only the duration of this batch.
        coalesce(&mut clustered);
        self.clustered_ms += clustered.iter().map(|(a, b)| b - a).sum::<i64>();
        if let Some(&(first, _)) = clustered.first() {
            let overlaps = self.active.last().is_some_and(|&(_, end)| end >= first);
            self.active.extend(clustered);
            if overlaps {
                coalesce(&mut self.active);
            }
        }
        if let Some((a, b)) = last_before.or(self.first).zip(self.last) {
            self.add_parties(split(a, b, &intervals, &waiting));
        }
        running
    }

    /// No message was added.
    pub(crate) fn is_empty(&self) -> bool {
        self.timed == 0 && self.untimed == 0
    }

    /// The clocks of a session without messages, from its events' times.
    pub(crate) fn of_events(first: i64, last: i64) -> Self {
        let mut prefix = Prefix {
            first: Some(first),
            last: Some(last),
            ..Prefix::default()
        };
        prefix.add_parties(split(first, last, &[], &[]));
        prefix
    }

    /// The latest message time added.
    pub(crate) fn last(&self) -> Option<i64> {
        self.last
    }

    fn add_parties(&mut self, parties: Vec<PartyTime>) {
        // split returns distinct keys in order. A whole replay can use
        // them directly. A short tail usually updates existing totals.
        if self.parties.is_empty() {
            self.parties = parties;
            return;
        }
        let sorted = self.parties.len();
        for row in parties {
            match self.parties[..sorted].binary_search_by(|prior| prior.key_cmp(&row)) {
                Ok(i) => self.parties[i].ms += row.ms,
                Err(_) => self.parties.push(row),
            }
        }
        if self.parties.len() != sorted {
            self.parties.sort_unstable_by(PartyTime::key_cmp);
        }
    }

    pub(crate) fn finish(self) -> Timing {
        let time_source = if self.timed > 0 {
            "messages"
        } else if self.untimed == 0 && self.first.is_some() {
            "events"
        } else {
            "absent"
        };
        let any_tool_time_known = self.tools == 0 || self.intervals > 0;
        let span = Span {
            first_at: self.first,
            last_at: self.last,
            time_source: time_source.into(),
            wall_ms: self.first.zip(self.last).map(|(a, b)| b - a),
            clustered_ms: (self.timed >= 2).then_some(self.clustered_ms),
            tool_sum_ms: any_tool_time_known.then_some(self.tool_sum_ms),
            tool_union_ms: any_tool_time_known.then_some(self.tool_union_ms),
            tool_overlap_ms: any_tool_time_known.then_some(self.tool_sum_ms - self.tool_union_ms),
            tool_untimed: self.tool_untimed,
            tool_no_result: self.tool_no_result,
            tool_same_timestamp: self.tool_same_timestamp,
            tool_reversed: self.tool_reversed,
            timed_messages: self.timed,
            untimed_messages: self.untimed,
            unordered_gaps: self.unordered_gaps,
            first_failure_at: self.failure.map(|(at, _)| at),
            prompts_to_failure: self.failure.map_or(self.prompts, |(_, n)| n),
            prompted: self.prompts > 0,
            ends_with: self
                .ends
                .as_ref()
                .map_or("unknown", |(ends, _)| ends.as_str())
                .into(),
            ends_with_message: self.ends.as_ref().map(|(_, id)| id.clone()),
            last_stop_reason: self.last_model_stop.flatten(),
            active: if self.timed >= 2 {
                self.active
            } else {
                Vec::new()
            },
        };
        let mut parties = if self.first.is_some() && self.last.is_some() {
            self.parties
        } else {
            Vec::new()
        };
        // Waiting for the human starts where a model message ends its turn. A
        // session none of whose model messages states a stop reason comes from
        // a provider that reports no turn end: its human party is unknown, not 0,
        // and that time stays unattributed.
        if !self.stop_reported {
            parties.retain(|l| l.party != Party::Human);
        }
        (span, parties)
    }
}

/// Retain sorted, disjoint runs covering every positive interval.
fn coalesce(intervals: &mut Vec<(i64, i64)>) {
    intervals.retain(|(a, b)| b > a);
    intervals.sort_unstable();
    intervals.dedup_by(|next, previous| {
        if next.0 > previous.1 {
            return false;
        }
        previous.1 = previous.1.max(next.1);
        true
    });
}

fn union_ms(mut intervals: Vec<(i64, i64)>) -> i64 {
    coalesce(&mut intervals);
    intervals.iter().map(|(a, b)| b - a).sum()
}

enum Boundary {
    ToolStart(usize),
    ToolEnd(usize),
    WaitStart(Party),
    WaitEnd(Party),
    Limit,
}

/// Sweep interval boundaries once; tools take priority over waiting intervals.
fn split(
    first: i64,
    last: i64,
    tools: &[(i64, i64, String)],
    waiting: &[(i64, i64, Party)],
) -> Vec<PartyTime> {
    let mut points = Vec::new();
    points.push((last.max(first), Boundary::Limit));
    for (i, (a, b, _)) in tools.iter().enumerate() {
        let (a, b) = ((*a).max(first), (*b).min(last));
        if b > a {
            points.push((a, Boundary::ToolStart(i)));
            points.push((b, Boundary::ToolEnd(i)));
        }
    }
    for (a, b, party) in waiting {
        let (a, b) = ((*a).max(first), (*b).min(last));
        if b > a {
            points.push((a, Boundary::WaitStart(*party)));
            points.push((b, Boundary::WaitEnd(*party)));
        }
    }
    points.sort_unstable_by_key(|point| point.0);
    let mut totals = BTreeMap::<(Party, &str), i64>::new();
    for party in [Party::Model, Party::Human, Party::Unattributed] {
        totals.insert((party, ""), 0);
    }
    let mut active_tools = BTreeSet::<usize>::new();
    let mut active_wait = BTreeMap::<Party, usize>::new();
    let mut previous = first;
    for (at, change) in points {
        // A tie changes the active set without dividing time again.
        if at != previous {
            let ms = at - previous;
            if !active_tools.is_empty() {
                let n = active_tools.len() as i64;
                for (rank, &i) in active_tools.iter().enumerate() {
                    *totals
                        .entry((Party::Tool, tools[i].2.as_str()))
                        .or_default() += ms / n + i64::from((rank as i64) < ms % n);
                }
            } else {
                let party = if active_wait.values().sum::<usize>() == 1 {
                    *active_wait.keys().next().unwrap()
                } else {
                    Party::Unattributed
                };
                *totals.entry((party, "")).or_default() += ms;
            }
            previous = at;
        }
        match change {
            Boundary::ToolStart(i) => {
                active_tools.insert(i);
            }
            Boundary::ToolEnd(i) => {
                active_tools.remove(&i);
            }
            Boundary::WaitStart(party) => *active_wait.entry(party).or_default() += 1,
            Boundary::WaitEnd(party) => {
                let n = active_wait
                    .get_mut(&party)
                    .expect("positive waiting interval");
                *n -= 1;
                if *n == 0 {
                    active_wait.remove(&party);
                }
            }
            Boundary::Limit => {}
        }
    }
    totals
        .into_iter()
        .map(|((party, key), ms)| PartyTime {
            party,
            key: key.to_owned(),
            ms,
        })
        .collect()
}

pub(crate) type Timing = (Span, Vec<PartyTime>);

impl PartyTime {
    fn key_cmp(&self, other: &Self) -> std::cmp::Ordering {
        (self.party, &self.key).cmp(&(other.party, &other.key))
    }
}

/// Both folds emit unique keys in order. Only removals need an old row.
/// A changed value is one upsert, not a delete followed by an insert.
fn reconcile<T: PartialEq>(
    old: &[T],
    new: &[T],
    compare: impl Fn(&T, &T) -> std::cmp::Ordering,
    mut remove: impl FnMut(&T) -> rusqlite::Result<usize>,
    mut put: impl FnMut(&T) -> rusqlite::Result<usize>,
) -> Result<()> {
    let mut prior = old.iter().peekable();
    for row in new {
        while let Some(gone) = prior.next_if(|item| compare(item, row).is_lt()) {
            remove(gone)?;
        }
        if prior.next_if(|item| compare(item, row).is_eq()) != Some(row) {
            put(row)?;
        }
    }
    for gone in prior {
        remove(gone)?;
    }
    Ok(())
}

pub(crate) fn write(
    conn: &Connection,
    pk: i64,
    current: &Timing,
    previous: Option<&Timing>,
) -> Result<()> {
    let (span, parties) = current;
    // Without a matching publication the new fold is authoritative.
    // Replace directly, without retrieving the old collection from disk.
    if previous.is_none() {
        for sql in [
            "DELETE FROM session_active WHERE session_pk=?1",
            "DELETE FROM session_party_time WHERE session_pk=?1",
        ] {
            conn.prepare_cached(sql)?.execute([pk])?;
        }
    }
    let mut remove =
        conn.prepare_cached("DELETE FROM session_active WHERE session_pk=?1 AND start_at=?2")?;
    let mut active = conn.prepare_cached(
        "INSERT INTO session_active(session_pk,start_at,end_at) VALUES(?1,?2,?3)
         ON CONFLICT(session_pk,start_at) DO UPDATE SET end_at=excluded.end_at",
    )?;
    reconcile(
        previous.map_or(&[][..], |v| &v.0.active),
        &span.active,
        |a, b| a.0.cmp(&b.0),
        |(a, _)| remove.execute(params![pk, a]),
        |(a, b)| active.execute(params![pk, a, b]),
    )?;
    if previous.is_none_or(|v| v.0.cells() != span.cells()) {
        conn.prepare_cached(&format!(
            "INSERT OR REPLACE INTO session_timing(session_pk,{}) VALUES(?{})",
            SPAN_COLUMNS.join(","),
            ",?".repeat(SPAN_COLUMNS.len())
        ))?
        .execute(params_from_iter(
            [pk.into()].into_iter().chain(span.cells()),
        ))?;
    }
    let mut remove = conn.prepare_cached(
        "DELETE FROM session_party_time WHERE session_pk=?1 AND party=?2 AND key=?3",
    )?;
    let mut put = conn.prepare_cached(
        "INSERT INTO session_party_time(session_pk,party,key,ms) VALUES(?1,?2,?3,?4)
         ON CONFLICT(session_pk,party,key) DO UPDATE SET ms=excluded.ms",
    )?;
    reconcile(
        previous.map_or(&[][..], |v| &v.1),
        parties,
        PartyTime::key_cmp,
        |l| remove.execute(params![pk, l.party.as_str(), l.key]),
        |l| put.execute(params![pk, l.party.as_str(), l.key, l.ms]),
    )
}

/// The columns of `session_timing` after its key, in the order of
/// [`Span::cells`].
pub(crate) const SPAN_COLUMNS: [&str; 21] = [
    "first_at",
    "last_at",
    "time_source",
    "wall_ms",
    "clustered_ms",
    "tool_sum_ms",
    "tool_union_ms",
    "tool_overlap_ms",
    "tool_untimed",
    "tool_no_result",
    "tool_same_timestamp",
    "tool_reversed",
    "timed_messages",
    "untimed_messages",
    "unordered_gaps",
    "first_failure_at",
    "prompts_to_failure",
    "prompted",
    "ends_with",
    "ends_with_message",
    "last_stop_reason",
];

impl Span {
    pub(crate) fn cells(&self) -> [Cell; SPAN_COLUMNS.len()] {
        [
            self.first_at.into(),
            self.last_at.into(),
            self.time_source.as_str().into(),
            self.wall_ms.into(),
            self.clustered_ms.into(),
            self.tool_sum_ms.into(),
            self.tool_union_ms.into(),
            self.tool_overlap_ms.into(),
            self.tool_untimed.into(),
            self.tool_no_result.into(),
            self.tool_same_timestamp.into(),
            self.tool_reversed.into(),
            self.timed_messages.into(),
            self.untimed_messages.into(),
            self.unordered_gaps.into(),
            self.first_failure_at.into(),
            self.prompts_to_failure.into(),
            self.prompted.into(),
            self.ends_with.as_str().into(),
            self.ends_with_message.clone().into(),
            self.last_stop_reason.clone().into(),
        ]
    }
}

fn span_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<Span> {
    Ok(Span {
        first_at: r.get(0)?,
        last_at: r.get(1)?,
        time_source: r.get(2)?,
        wall_ms: r.get(3)?,
        clustered_ms: r.get(4)?,
        tool_sum_ms: r.get(5)?,
        tool_union_ms: r.get(6)?,
        tool_overlap_ms: r.get(7)?,
        tool_untimed: r.get(8)?,
        tool_no_result: r.get(9)?,
        tool_same_timestamp: r.get(10)?,
        tool_reversed: r.get(11)?,
        timed_messages: r.get(12)?,
        untimed_messages: r.get(13)?,
        unordered_gaps: r.get(14)?,
        first_failure_at: r.get(15)?,
        prompts_to_failure: r.get(16)?,
        prompted: r.get(17)?,
        ends_with: r.get(18)?,
        ends_with_message: r.get(19)?,
        last_stop_reason: r.get(20)?,
        // A single session's read adds its `session_active` rows.
        active: Vec::new(),
    })
}
fn stored(conn: &Connection, pk: i64) -> Result<Option<Span>> {
    conn.prepare_cached(&format!(
        "SELECT {} FROM session_timing WHERE session_pk=?1",
        SPAN_COLUMNS.join(",")
    ))?
    .query_row([pk], span_row)
    .optional()?
    .map(|mut span| -> Result<Span> {
        span.active = active(conn, pk)?;
        Ok(span)
    })
    .transpose()
}

/// One session's stored active intervals, in order.
fn active(conn: &Connection, pk: i64) -> Result<Vec<(i64, i64)>> {
    Ok(conn
        .prepare_cached(
            "SELECT start_at,end_at FROM session_active WHERE session_pk=?1 ORDER BY start_at",
        )?
        .query_map([pk], |r| <(i64, i64)>::try_from(r))?
        .collect::<rusqlite::Result<_>>()?)
}

/// Survival reads all current spans in one statement, without loading party rows.
pub(crate) fn selected_spans(
    reader: &Reader<'_>,
    selection: &Selection,
) -> Result<(Vec<(i64, Span)>, u64)> {
    let (condition, params) = selection.member_condition("s.pk")?;
    let conn = reader.conn()?;
    let (count, pk): (i64, Option<i64>) = conn.query_row(
        &format!("SELECT count(*),min(s.pk) FROM session s WHERE {condition}"),
        rusqlite::params_from_iter(params.iter()),
        |r| <(_, _)>::try_from(r),
    )?;
    if count == 1
        && let Some(pk) = pk
    {
        let span = if crate::summary::is_current(conn, "session_span", pk)? {
            stored(conn, pk)?
        } else {
            Some(compute(conn, pk, CLUSTER_GAP_MS)?.0)
        };
        return Ok((span.into_iter().map(|s| (pk, s)).collect(), 0));
    }
    let columns = SPAN_COLUMNS.map(|c| format!("f.{c}")).join(",");
    let spans=conn.prepare(&format!("SELECT {columns},s.pk FROM session s JOIN session_timing f ON f.session_pk=s.pk WHERE {condition} AND {}",session_sql::current("s","session_span")))?.query_map(rusqlite::params_from_iter(params.iter()),|r| Ok((r.get(SPAN_COLUMNS.len())?,span_row(r)?)))?.collect::<rusqlite::Result<Vec<_>>>()?;
    let pending = count as u64 - spans.len() as u64;
    Ok((spans, pending))
}

pub(crate) fn read(
    conn: &Connection,
    pk: i64,
    compute_behind: bool,
) -> Result<(Option<Span>, Vec<PartyTime>, bool)> {
    if !crate::summary::is_current(conn, "session_span", pk)? {
        return if compute_behind {
            let (s, l) = compute(conn, pk, CLUSTER_GAP_MS)?;
            Ok((Some(s), l, true))
        } else {
            Ok((None, vec![], false))
        };
    }
    let span = stored(conn, pk)?;
    let parties = conn
        .prepare_cached(
            "SELECT party,key,ms FROM session_party_time WHERE session_pk=?1 ORDER BY party,key",
        )?
        .query_map([pk], |r| {
            Ok(PartyTime {
                party: r.name(0)?,
                key: r.get(1)?,
                ms: r.get(2)?,
            })
        })?
        .collect::<rusqlite::Result<_>>()?;
    Ok((span, parties, false))
}

/// Each selected session's time span and parties. A session whose stored
/// span is behind is computed here only when the selection is a single
/// session; in a larger selection its span is `None` and `computed_at_read`
/// is false.
pub fn times(reader: &Reader<'_>, selection: &Selection) -> Result<Vec<SessionTime>> {
    let (page, params) = selection.session_page()?;
    let single = selection.single(reader)?.is_some();
    let conn = reader.conn()?;
    let mut statement = conn.prepare(&format!("SELECT s.pk,s.id {page}"))?;
    let rows = statement.query_map(rusqlite::params_from_iter(params.iter()), |r| {
        <(i64, String)>::try_from(r)
    })?;
    rows.map(|row| {
        let (pk, session) = row?;
        let (span, parties, computed_at_read) = read(conn, pk, single)?;
        Ok(SessionTime {
            session,
            span,
            parties,
            computed_at_read,
            parameters: polylogue_model::derived::TIME_PARAMETERS,
        })
    })
    .collect()
}

/// One session's stored time as `| measure time` reports it, for a header
/// that must cost the same at any session length: None when the session is
/// unknown or its span is behind, never a figure computed for the occasion.
pub fn stored_time(
    reader: &Reader<'_>,
    session: &polylogue_model::SessionId,
) -> Result<Option<SessionTime>> {
    let conn = reader.conn()?;
    let Some(pk) = conn
        .prepare_cached("SELECT pk FROM session WHERE id=?1")?
        .query_row([session.to_string()], |r| r.get::<_, i64>(0))
        .optional()?
    else {
        return Ok(None);
    };
    let (span, parties, _) = read(conn, pk, false)?;
    Ok(span.map(|span| SessionTime {
        session: session.to_string(),
        span: Some(span),
        parties,
        computed_at_read: false,
        parameters: polylogue_model::derived::TIME_PARAMETERS,
    }))
}

/// The recorded run time of the calls under one time key across some
/// sessions: what each call took from its start to its recorded result,
/// the same interval a session's time attributes. A compound shell call is
/// one interval under its stages' names, never split among them; a call
/// with no result is unfinished, not a duration.
#[derive(schemars::JsonSchema, Debug, Clone, PartialEq, Serialize)]
pub struct CommandTime {
    pub command_class: Option<String>,
    pub key: String,
    pub timed: u64,
    pub total_ms: i64,
    pub longest_ms: i64,
    pub no_result: u64,
    /// Ended, but with clocks that give no positive duration.
    pub untimed: u64,
}

/// Labels apply to the entire normalized call. Never give one stage the
/// elapsed time of its pipeline, even when it is a recognized check.
fn command_class(key: &str, overrides: &BTreeMap<String, String>) -> Option<String> {
    if let Some(class) = overrides.get(key) {
        return Some(class.clone());
    }
    if key.contains(" && ") {
        return None;
    }
    if intervals::check(&polylogue_model::command::effective_commands(key)) {
        return Some("check".into());
    }
    match key {
        "cargo build" | "nix build" | "go build" | "make" => Some("build".into()),
        "file_edit" | "file_write" => Some("edit".into()),
        _ => None,
    }
}

/// [`CommandTime`] per key over the given sessions' own calls, longest
/// total first: every call, or the `latest` ones, taken session by session
/// in the order given and from each session's end. Sessions not in the
/// archive add nothing.
pub fn command_times(
    reader: &Reader<'_>,
    sessions: &[String],
    latest: Option<usize>,
) -> Result<Vec<CommandTime>> {
    let classes = reader.setting_current("command.classes", "")?;
    let overrides = match classes.value {
        Some(polylogue_model::settings::Value::Text(raw)) => {
            serde_json::from_str::<BTreeMap<String, String>>(&raw)?
        }
        _ => BTreeMap::new(),
    };
    let mut keys = BTreeMap::<String, CommandTime>::new();
    let mut left = latest.unwrap_or(usize::MAX);
    for session in sessions {
        if left == 0 {
            break;
        }
        for fact in intervals::load(reader, session, Some(left))? {
            left -= 1;
            let entry = keys
                .entry(fact.activity.clone())
                .or_insert_with(|| CommandTime {
                    command_class: command_class(&fact.activity, &overrides),
                    key: fact.activity.clone(),
                    timed: 0,
                    total_ms: 0,
                    longest_ms: 0,
                    no_result: 0,
                    untimed: 0,
                });
            if let Some(ms) = fact.duration_ms() {
                entry.timed += 1;
                entry.total_ms += ms;
                entry.longest_ms = entry.longest_ms.max(ms);
            } else if fact.censored {
                entry.no_result += 1;
            } else {
                entry.untimed += 1;
            }
        }
    }
    let mut keys: Vec<_> = keys.into_values().collect();
    keys.sort_by(|a, b| b.total_ms.cmp(&a.total_ms).then_with(|| a.key.cmp(&b.key)));
    Ok(keys)
}

/// One logical session's time taken together: each moment any of its
/// sessions was active counted once, beside the per-session sum it differs
/// from by their overlap. Members whose span is behind or has no clustered
/// time are counted, never taken as zero.
#[derive(schemars::JsonSchema, Debug, Clone, PartialEq, Serialize)]
pub struct Together {
    pub session: String,
    pub active_ms: i64,
    pub summed_ms: i64,
    pub overlap_ms: i64,
    pub members_timed: u64,
    pub members_untimed: u64,
    pub members_pending: u64,
}

/// [`Together`] for each logical session of the page, over its members by
/// stored root: the membership listings and `Reader::logical_sessions` use.
pub fn together(reader: &Reader<'_>, selection: &Selection) -> Result<Vec<Together>> {
    let (page, params) = selection.session_page()?;
    let conn = reader.conn()?;
    let roots = conn
        .prepare(&format!("SELECT s.pk,s.id {page}"))?
        .query_map(rusqlite::params_from_iter(params.iter()), |r| {
            <(i64, String)>::try_from(r)
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let current = session_sql::current("s", "session_span");
    let mut members = conn.prepare_cached(&format!(
        "SELECT s.pk, {current}, f.clustered_ms IS NOT NULL FROM session s
         LEFT JOIN session_timing f ON f.session_pk=s.pk
         WHERE s.pk=?1 OR s.pk IN (SELECT session_pk FROM session_lineage WHERE root=?2)"
    ))?;
    roots
        .into_iter()
        .map(|(pk, session)| {
            let mut together = Together {
                session: session.clone(),
                active_ms: 0,
                summed_ms: 0,
                overlap_ms: 0,
                members_timed: 0,
                members_untimed: 0,
                members_pending: 0,
            };
            let mut intervals = Vec::new();
            for member in
                members.query_map(params![pk, session], |r| <(i64, bool, bool)>::try_from(r))?
            {
                let (member, current, timed) = member?;
                match (current, timed) {
                    (false, _) => together.members_pending += 1,
                    (true, false) => together.members_untimed += 1,
                    (true, true) => {
                        together.members_timed += 1;
                        intervals.extend(active(conn, member)?);
                    }
                }
            }
            together.summed_ms = intervals.iter().map(|(a, b)| b - a).sum();
            together.active_ms = union_ms(intervals);
            together.overlap_ms = together.summed_ms - together.active_ms;
            Ok(together)
        })
        .collect()
}

pub fn pending(reader: &Reader<'_>, selection: &Selection) -> Result<u64> {
    if selection.single(reader)?.is_some() {
        return Ok(0);
    }
    let (condition, params) = selection.member_condition("s.pk")?;
    Ok(reader.conn()?.query_row(
        &format!(
            "SELECT count(*) FROM session s WHERE {condition} AND NOT ({})",
            session_sql::current("s", "session_span")
        ),
        rusqlite::params_from_iter(params.iter()),
        |r| Ok(r.get::<_, i64>(0)? as u64),
    )?)
}

#[cfg(test)]
mod tests;
