//! A background worker's wait between turns: for a stop, for a commit of
//! the kinds it follows, or for a longest time.
//!
//! A commit subscription wakes its subscriber once and then stays quiet
//! until what changed has been taken from it
//! ([`polylogue_store::completion::CommitEvents::subscribe_with_wake`]).
//! The wait takes it each time it is woken, so every later commit wakes
//! again.
use super::service::Daemon;
use polylogue_store::completion::{CommitSubscription, CommittedParts};
use std::time::{Duration, Instant};

/// What ended a wait.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Woken {
    /// The daemon is stopping.
    Stopped,
    /// Commits changed these parts since the last wait.
    Committed(CommittedParts),
    TimedOut,
}

pub(crate) struct IdleWait {
    stopped: crossbeam_channel::Receiver<()>,
    committed: crossbeam_channel::Receiver<()>,
    commits: CommitSubscription,
    _stop_wake: polylogue_store::cancellation::CancellationWake,
}

impl IdleWait {
    /// Follows the daemon's stop request and its writer's commits of `parts`.
    pub(crate) fn new(daemon: &Daemon, parts: CommittedParts) -> Self {
        let (stopping, stopped) = crossbeam_channel::bounded(1);
        let _stop_wake: polylogue_store::cancellation::CancellationWake =
            daemon.archive.stop().on_cancel(move || {
                // A full channel already signals stop. A dropped waiter needs no wake.
                stopping.try_send(()).ok();
            });
        let (commit, committed) = crossbeam_channel::bounded(1);
        let commits = daemon
            .writer()
            .completion_commits_with_wake(parts, move || {
                // The subscription retains the changed parts across coalesced wakes.
                commit.try_send(()).ok();
            });
        Self {
            stopped,
            committed,
            commits,
            _stop_wake,
        }
    }

    /// Waits at most `longest`.
    pub(crate) fn wait(&self, longest: Duration) -> Woken {
        let until = Instant::now() + longest;
        loop {
            crossbeam_channel::select! {
                recv(self.stopped) -> _ => return Woken::Stopped,
                recv(self.committed) -> _ => {
                    // Taking what changed lets the next commit wake again.
                    let parts = self.commits.try_recv().unwrap_or_default();
                    if parts != CommittedParts::default() {
                        return Woken::Committed(parts);
                    }
                }
                default(until.saturating_duration_since(Instant::now())) => return Woken::TimedOut,
            }
        }
    }

    /// Whether the daemon stops within `wait`; commits do not end it.
    pub(crate) fn stopped_within(&self, wait: Duration) -> bool {
        self.stopped.recv_timeout(wait).is_ok()
    }
}

#[cfg(test)]
mod tests;
