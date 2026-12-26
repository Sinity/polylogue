//! Coalesced cues from committed index changes, and what completion reads
//! from the archive.
use crate::cancellation::{Cancellation, CancellationWake};
use polylogue_model::LockExt;
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

/// What the commits since a subscriber last looked changed, by the kinds of
/// record its readers tell apart. It says which parts to read again, never
/// which rows changed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CommittedParts {
    /// Inputs (inputs.db) and what is parsed or derived from them: sessions,
    /// messages, events, documents, coverage, vectors.
    pub content: bool,
    /// Authored records (authored.db): annotations (notes, tags, rules, saved
    /// queries, settings) and the other user writes.
    pub authored: bool,
    /// Queries, their runs and run outcomes (queries.db), which reads record.
    pub query_records: bool,
}
impl CommittedParts {
    pub const CONTENT: Self = Self {
        content: true,
        authored: false,
        query_records: false,
    };
    pub const AUTHORED: Self = Self {
        content: false,
        authored: true,
        query_records: false,
    };
    pub const QUERY_RECORDS: Self = Self {
        content: false,
        authored: false,
        query_records: true,
    };
    /// A change that may concern any record.
    pub const EVERY: Self = Self {
        content: true,
        authored: true,
        query_records: true,
    };
    pub fn merge(&mut self, other: Self) {
        self.content |= other.content;
        self.authored |= other.authored;
        self.query_records |= other.query_records;
    }
}

struct Subscriber {
    interests: Option<CommittedParts>,
    pending: Arc<Mutex<CommittedParts>>,
    wake: mpsc::SyncSender<()>,
    notify: Option<Arc<dyn Fn() + Send + Sync>>,
}

/// Coalesced cues to read the index, with the record kinds changed and a
/// count of commits that change content or authored state.
#[derive(Clone, Default)]
pub struct CommitEvents {
    subscribers: Arc<Mutex<Vec<Subscriber>>>,
    made: Arc<std::sync::atomic::AtomicU64>,
}

pub struct CommitSubscription {
    pending: Arc<Mutex<CommittedParts>>,
    receiver: mpsc::Receiver<()>,
    wake: mpsc::SyncSender<()>,
}
impl CommitEvents {
    /// Subscribe before taking the startup snapshot so commits cannot fall
    /// between the snapshot and the next incremental read.
    pub fn subscribe(&self) -> CommitSubscription {
        self.subscribe_to(None, None)
    }

    pub(crate) fn subscribe_to_changes(&self, interests: CommittedParts) -> CommitSubscription {
        self.subscribe_to(Some(interests), None)
    }

    /// Wake the caller's inbox when selected commits first become pending.
    /// The callback must only queue a wake, never block or call the writer.
    /// Drain the returned subscription to allow another coalesced wake.
    pub fn subscribe_with_wake(
        &self,
        interests: CommittedParts,
        notify: impl Fn() + Send + Sync + 'static,
    ) -> CommitSubscription {
        self.subscribe_to(Some(interests), Some(Arc::new(notify)))
    }

    fn subscribe_to(
        &self,
        interests: Option<CommittedParts>,
        notify: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> CommitSubscription {
        let (wake, receiver) = mpsc::sync_channel(1);
        let pending = Arc::default();
        self.subscribers.locked().push(Subscriber {
            interests,
            pending: Arc::clone(&pending),
            wake: wake.clone(),
            notify,
        });
        CommitSubscription {
            pending,
            receiver,
            wake,
        }
    }

    /// Called after a successful logical index commit, including derivations,
    /// with what it changed.
    pub(crate) fn committed(&self, changed: CommittedParts) {
        // Counted before any subscriber wakes, so a reader opened after
        // loading the count sees every commit it counts.
        if changed.content || changed.authored {
            self.made.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        }
        self.subscribers.locked().retain(|subscriber| {
            let changed = if let Some(interests) = subscriber.interests {
                let selected = CommittedParts {
                    content: changed.content && interests.content,
                    authored: changed.authored && interests.authored,
                    query_records: changed.query_records && interests.query_records,
                };
                if selected == CommittedParts::default() {
                    return true;
                }
                selected
            } else {
                changed
            };
            subscriber.pending.locked().merge(changed);
            match subscriber.wake.try_send(()) {
                Ok(()) => {
                    if let Some(notify) = &subscriber.notify {
                        notify();
                    }
                    true
                }
                Err(mpsc::TrySendError::Full(())) => true,
                Err(mpsc::TrySendError::Disconnected(())) => false,
            }
        });
    }
}

impl CommitEvents {
    /// Commits that change content or authored state since the writer started.
    /// A reader opened after loading this count sees at least those commits.
    pub fn made(&self) -> u64 {
        self.made.load(std::sync::atomic::Ordering::Acquire)
    }
}

impl CommitSubscription {
    /// Waits for a cue and returns what the commits since the last one
    /// changed; a wake from [`Self::wake_handle`] alone changed nothing.
    pub fn recv(&self) -> Result<CommittedParts, mpsc::RecvError> {
        self.receiver.recv()?;
        Ok(self.take())
    }
    pub fn try_recv(&self) -> Result<CommittedParts, mpsc::TryRecvError> {
        self.receiver.try_recv()?;
        Ok(self.take())
    }
    pub fn recv_timeout(
        &self,
        timeout: std::time::Duration,
    ) -> Result<CommittedParts, mpsc::RecvTimeoutError> {
        self.receiver.recv_timeout(timeout)?;
        Ok(self.take())
    }
    fn take(&self) -> CommittedParts {
        std::mem::take(&mut *self.pending.locked())
    }
    /// The caller sets its stop flag before waking a sleeping publisher.
    pub fn wake_handle(&self) -> mpsc::SyncSender<()> {
        self.wake.clone()
    }
}

/// What ended a [`CommitWait`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Woken {
    /// The wait's cancellation came.
    Stopped,
    /// Commits changed these parts since the last wait.
    Committed(CommittedParts),
    TimedOut,
}

/// Waits for commits, for a cancellation or for a time, whichever is first.
pub struct CommitWait {
    commits: CommitSubscription,
    stop: Cancellation,
    /// Commits that came while only the cancellation was waited for.
    kept: std::cell::Cell<Option<CommittedParts>>,
    _wake: CancellationWake,
}

impl CommitWait {
    pub fn new(commits: CommitSubscription, stop: &Cancellation) -> Self {
        let wake = commits.wake_handle();
        let _wake: CancellationWake = stop.on_cancel(move || {
            // A full queue already wakes the waiter; a closed one has none.
            wake.try_send(()).ok();
        });
        Self {
            commits,
            stop: stop.clone(),
            kept: std::cell::Cell::new(None),
            _wake,
        }
    }

    pub fn stopped(&self) -> bool {
        self.stop.is_cancelled()
    }

    /// Waits, at most until `until` when it is given.
    pub fn wait(&self, until: Option<Instant>) -> Woken {
        if self.stopped() {
            return Woken::Stopped;
        }
        if let Some(parts) = self.kept.take() {
            return Woken::Committed(parts);
        }
        let woken = match until {
            Some(until) => self
                .commits
                .recv_timeout(until.saturating_duration_since(Instant::now()))
                .ok(),
            None => self.commits.recv().ok(),
        };
        match woken {
            _ if self.stopped() => Woken::Stopped,
            Some(parts) => Woken::Committed(parts),
            None => Woken::TimedOut,
        }
    }

    /// Whether the cancellation comes within `wait`. A commit does not end
    /// this wait; the next [`Self::wait`] reports it.
    pub fn stopped_within(&self, wait: Duration) -> bool {
        let until = Instant::now() + wait;
        let mut kept = self.kept.take();
        let stopped = loop {
            match self.wait(Some(until)) {
                Woken::Stopped => break true,
                Woken::TimedOut => break false,
                Woken::Committed(parts) => kept.get_or_insert_default().merge(parts),
            }
        };
        self.kept.set(kept);
        stopped
    }
}

mod values;
pub use values::{SavedResultName, Session, ValueCount};

#[cfg(test)]
mod tests;
