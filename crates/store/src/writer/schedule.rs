//! What the index writer does next: a function of what it holds and the time
//! it is told. It has no queue, clock or connection, so the order of the
//! sources and the bound of every wait are checked over schedules of times
//! alone. The writer's loop ([`super::turn`]) carries the choice out.
//!
//! While the index log is copied, only what somebody waits for is taken from
//! the queue; the rest is held back in its order. A copy that makes good one
//! a commit overtook holds back everything for a moment. Otherwise what was held
//! back goes first, then the queue. An open batch, the archive's commits and
//! the idle work each have a time at which they no longer yield to it.

use super::{BATCH_AGE, IDLE_AFTER};
use std::time::Instant;

/// The writer between two turns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct State {
    /// The index log's copy holds work back until its end, or until here.
    pub copy_until: Option<Instant>,
    /// Until here a copy holds back also what somebody waits for. It stays
    /// set until what was held so has gone on.
    pub all_held_until: Option<Instant>,
    /// Messages wait that a copy held back.
    pub held_back: bool,
    /// The open batch commits here if nothing more arrives.
    pub batch_until: Option<Instant>,
    /// Since when the archive has commits the index has not taken in.
    pub behind_since: Option<Instant>,
    /// Since when nothing was left to do; `None` once the idle work is done.
    pub idle_since: Option<Instant>,
}

/// Work of the writer's own, which no message brings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Own {
    /// Stop waiting for the log's copy.
    EndCopy,
    /// Take what somebody waits for and a copy held back.
    Release,
    CommitBatch,
    /// Take in one interval of the archive's commits.
    Follow,
    Idle,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Choice {
    /// The message held back longest.
    HeldBack,
    /// The queue's next message; if none has come by then, this work.
    Queue(Option<(Instant, Own)>),
    /// This work, whatever the queue holds.
    Now(Own),
}

pub(super) fn choose(state: &State, now: Instant) -> Choice {
    let batch = state.batch_until.map(|at| (at, Own::CommitBatch));
    if let Some(at) = state.copy_until {
        if at > now
            && let Some(until) = state.all_held_until
        {
            return if until <= now {
                Choice::Now(Own::Release)
            } else {
                Choice::Queue(Some((until.min(at), Own::Release)))
            };
        }
        let copy = (at, Own::EndCopy);
        let first = batch.filter(|batch| batch.0 < at).unwrap_or(copy);
        return if copy.0 <= now {
            Choice::Now(Own::EndCopy)
        } else {
            Choice::Queue(Some(first))
        };
    }
    if state.held_back {
        return Choice::HeldBack;
    }
    if batch.is_some() {
        return Choice::Queue(batch);
    }
    if let Some(since) = state.behind_since {
        // Messages that never stop coming hold the archive's commits back
        // no longer than they can hold a batch open.
        return if now >= since + BATCH_AGE {
            Choice::Now(Own::Follow)
        } else {
            Choice::Queue(Some((now, Own::Follow)))
        };
    }
    Choice::Queue(
        state
            .idle_since
            .map(|since| (since + IDLE_AFTER, Own::Idle)),
    )
}

#[cfg(test)]
mod tests;
