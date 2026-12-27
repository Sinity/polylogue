//! A session's clocks, tool unions and time per party
//! ([`crate::measure::time`]), folded over its own messages.
//!
//! The calculation adds across a settled message, one no interval crosses,
//! so the fold holds the clocks after its last settled message and settles
//! them when its state is kept, leaving the latest [`UNSETTLED_TAIL`] rows
//! unsettled. Consecutive rows with no start clock contribute counts and
//! ordering constraints. If a message or call starts before the settled
//! message, the run needs an earlier prefix.
//! Which code cells count depends on the calls a script ran between a cell
//! and its result (`session_sql::counts_as_action`), which later rows
//! decide. In a session no script ran a call in, every cell counts and the
//! fold is the answer; otherwise the end reads the session whole by that
//! rule, as the counts summary does.
use super::Output;
use super::ordered::{CallRow, Context, MessageRow, OrderedSummary, ResumeCheck, SessionRow};
use crate::Result;
use crate::measure::time::{Message, OrderKey, Prefix, TimeRow, Tool, UntimedRows, tool_time_key};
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
    /// Every call counted: the answer while no script ran a call.
    with_code: SpanCalculation,
    /// A call of the session, shown or not, was run by a script.
    script: bool,
    /// The earliest and latest event time, the clocks of a session
    /// without messages of its own.
    events: Option<(i64, i64)>,
}

/// The calculation up to its last settled message, and the rows after it.
#[derive(Default, Serialize, Deserialize)]
struct SpanCalculation {
    prefix: Prefix,
    pending: Vec<UnsettledRow>,
}

#[derive(Serialize, Deserialize)]
enum UnsettledRow {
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
    /// The latest end time of these calls: a background call can end after
    /// later messages, so no message before that time is settled.
    #[serde(default)]
    latest_end: Option<i64>,
    /// An unpaired call in or after the latest model message of these rows.
    waiting: bool,
}

impl CallPlacement {
    fn add(&mut self, call: &CallRow) {
        self.waiting |= !call.paired;
        if let Some(end) = call.result.as_ref().and_then(|r| r.own_at) {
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
            Self::Clocked { message, tools, .. } => TimeRow::Message(message, tools),
            Self::Untimed { rows, .. } => TimeRow::Untimed(rows),
        }
    }

    fn model(&self) -> bool {
        match self {
            Self::Clocked { message, .. } => message.author == "model",
            Self::Untimed { rows, .. } => rows.model,
        }
    }

    fn placement(&self) -> &CallPlacement {
        match self {
            Self::Clocked { placement, .. } | Self::Untimed { placement, .. } => placement,
        }
    }

    fn earliest_start(&self) -> Option<i64> {
        match self {
            Self::Clocked { earliest_start, .. } => Some(*earliest_start),
            Self::Untimed { .. } => None,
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
            call.command.as_deref(),
            call.command_norm.as_deref(),
        ),
        start: call.at,
        end: call.result.as_ref().and_then(|r| r.own_at),
        paired: call.paired,
        failed: call.outcome == "error",
    }
}

impl State {
    pub(super) fn can_resume(&self, at: i64) -> bool {
        self.with_code.can_resume(at)
    }
}

impl SpanCalculation {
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

    /// The last message before row `before` whose intervals can be summed
    /// independently. No later row reaches back before its clock. Calls up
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
            let placement = row.placement();
            if i >= last_model && placement.waiting {
                break;
            }
            furthest = furthest.max(placement.furthest_result.as_ref());
            ends = ends.max(placement.latest_end);
            if let UnsettledRow::Clocked { key, message, .. } = row
                && let Some(at) = message.at
            {
                latest = latest.max(Some(at));
                if latest == Some(at)
                    && later.is_none_or(|start| start >= at)
                    && furthest.is_none_or(|result| result <= key)
                    && ends.is_none_or(|end| end <= at)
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
        self.prefix.end = Some((key.clone(), message.at.expect("a settled message is timed")));
        self.prefix.extend(
            self.pending[..=c].iter().map(UnsettledRow::calculation),
            CLUSTER_GAP_MS,
        );
        drop(self.pending.drain(..=c));
    }

    fn whole(&self) -> Prefix {
        let mut whole = self.prefix.clone();
        whole.extend(
            self.pending.iter().map(UnsettledRow::calculation),
            CLUSTER_GAP_MS,
        );
        whole
    }
}

impl OrderedSummary for SessionSpan {
    type State = State;
    const NAME: &'static str = "session_span";
    const VERSION: i64 = 5;

    fn step(
        state: &mut State,
        row: &SessionRow,
        _: &Context<'_>,
        _: &mut Output,
    ) -> Result<ResumeCheck> {
        match row {
            SessionRow::Event(e) => {
                if let Some(at) = e.at {
                    state.events = Some(match state.events {
                        Some((a, b)) => (a.min(at), b.max(at)),
                        None => (at, at),
                    });
                }
            }
            SessionRow::Message(m) => {
                state.script |= m.calls.iter().any(|c| c.run_by_script);
                if m.own {
                    return Ok(state.with_code.add(m, |_| true));
                }
            }
        }
        Ok(ResumeCheck::Continue)
    }

    fn rest(state: &mut State) {
        state.with_code.settle();
    }

    fn end(state: &State, cx: &Context<'_>, out: &mut Output) -> Result<()> {
        if state.script {
            let span = crate::measure::time::compute(cx.conn, cx.session_pk, CLUSTER_GAP_MS)?;
            out.span = Some(Box::new(span));
            return Ok(());
        }
        let part = &state.with_code;
        let whole = part.whole();
        let whole = match state.events {
            Some((first, last)) if whole.is_empty() => Prefix::of_events(first, last),
            _ => whole,
        };
        out.span = Some(Box::new(whole.finish()));
        Ok(())
    }
}

#[cfg(test)]
mod tests;
