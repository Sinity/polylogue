//! Waiting inside a request for the archive to change: `read --follow`, a
//! listing's `--wait`, an import job's `--wait` and `status --wait`.
use super::{Daemon, Failure, accepting};
use polylogue_store::cancellation::CancellationWake;
use polylogue_store::completion::CommitSubscription;
use polylogue_store::read::limit::ReadLimit;
use std::time::{Duration, Instant};

/// Time kept before the deadline to send a waiting request's reply.
pub(super) const REPLY_MARGIN: Duration = Duration::from_millis(500);

/// When a wait of `wait` ends: that long from now, and early enough before
/// the request's deadline to send the reply.
pub(super) fn until(wait: Duration, limit: Option<&ReadLimit>) -> Instant {
    let wait = match limit.and_then(ReadLimit::remaining) {
        Some(left) => wait.min(left.saturating_sub(REPLY_MARGIN)),
        None => wait,
    };
    Instant::now() + wait
}

/// The commits a waiting request wakes on. The subscription is made before
/// the request's first read, so no commit after that read is missed. A
/// cancelled request (its client gone, or the daemon stopping) stops
/// waiting at once.
pub(super) struct Commits {
    subscription: Option<CommitSubscription>,
    limit: Option<ReadLimit>,
    _wake: Option<CancellationWake>,
}

impl Commits {
    /// Every commit of the daemon's writer, or none without a writer.
    pub(super) fn every(d: &Daemon) -> Self {
        Self::of(d.writes.as_ref().map(|writer| writer.completion_commits()))
    }

    pub(super) fn of(subscription: Option<CommitSubscription>) -> Self {
        let limit = ReadLimit::current();
        let _wake = match (&subscription, &limit) {
            (Some(subscription), Some(limit)) => {
                let wake = subscription.wake_handle();
                Some(limit.cancellation.on_cancel(move || {
                    let _ = wake.try_send(());
                }))
            }
            _ => None,
        };
        Self {
            subscription,
            limit,
            _wake,
        }
    }

    /// The request's own limit, under which the waiting runs.
    pub(super) fn limit(&self) -> Option<&ReadLimit> {
        self.limit.as_ref()
    }

    /// Refuses to go on once the daemon stops or the request's deadline or
    /// cancellation comes.
    pub(super) fn check(&self, d: &Daemon) -> Result<(), Failure> {
        accepting(d)?;
        if let Some(limit) = &self.limit {
            limit.check()?;
        }
        Ok(())
    }

    /// Whether anything can end a wait for the next commit: a writer that
    /// commits, or a deadline.
    pub(super) fn can_wait(&self) -> bool {
        self.subscription.is_some() || self.remaining().is_some()
    }

    /// What is left of the request's deadline, if it has one.
    pub(super) fn remaining(&self) -> Option<Duration> {
        self.limit.as_ref().and_then(ReadLimit::remaining)
    }

    /// Waits for the next commit, until `until` at the latest (and never
    /// past the request's deadline), naming `stage` as what the request is
    /// doing. A daemon without a writer commits nothing: only the time can
    /// end its wait.
    pub(super) fn next(&self, until: Option<Instant>, stage: &'static str) {
        let left = until.map(|until| until.saturating_duration_since(Instant::now()));
        let left = match (left, self.remaining()) {
            (Some(left), Some(remaining)) => Some(left.min(remaining)),
            (left, remaining) => left.or(remaining),
        };
        ReadLimit::set_stage(stage);
        match (&self.subscription, left) {
            (Some(subscription), Some(left)) => {
                let _ = subscription.recv_timeout(left);
            }
            (Some(subscription), None) => {
                let _ = subscription.recv();
            }
            (None, Some(left)) => std::thread::sleep(left),
            (None, None) => {}
        }
    }
}
