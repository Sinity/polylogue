//! The worker pool: a fixed set of threads that run capture and catch-up
//! tasks part by part, bounded by the bytes the running parts hold.
//!
//! A task is work done in parts ([`Work`]): a parse reads a chain one part
//! at a time, an export delivers conversation by conversation, a long file
//! is stored range by range. A task whose parts are handed over as they
//! are made may be set aside between two of them: it goes back among the
//! waiting tasks and a worker takes it again when its turn comes. A task
//! that keeps what its parts made (a re-parse, an export's parse) and a
//! task of one part run to their end.
//!
//! The pool is in three pieces:
//!
//! - `policy.rs`, the queue discipline, with no threads, locks, clocks or
//!   channels: who runs next, who is let in, what a kind of task may
//!   occupy, what bytes are counted, when a waiting task must be taken.
//!   Its rules are stated there and checked over schedules
//!   (`policy_tests.rs`).
//! - `shell.rs`, the threads: it feeds the policy events under one lock
//!   and carries its decisions out. Its start, stop, lending and end are
//!   checked over thread interleavings (`tests/engine/pool_shell.rs`).
//! - this module, which gives the shell what the engine's tasks read from
//!   and names what a worker is doing.
//!
//! One thread waits for the writer's answer to each task's last
//! hand-over, in the order the tasks ended, and gives the result to the
//! task's owner: neither a worker nor the loop waits on a commit. Workers
//! with no task they could be given compute session summaries for the
//! index writers.

mod policy;
#[cfg(test)]
mod policy_tests;
mod shell;
mod sys;

use crate::EngineError;
pub(crate) use policy::{Kind, Rank};
use polylogue_store::writer::WriterSender;
use polylogue_store::{Archive, InFlight};
pub(crate) use shell::{Cut, Reply, Work};
use std::sync::{Arc, RwLock};

/// What every task of one engine reads from.
pub(crate) struct Context {
    pub archive: Archive,
    pub blobs: Arc<polylogue_store::blobs::Blobs>,
    /// The range one part reads at most; a record longer than it doubles
    /// the range until it fits.
    pub chunk: u64,
    pub read_memory: u64,
    /// The writer of the index that serves now. A capture takes it at
    /// each part and holds none between parts, so one under way when a
    /// new index comes to serve goes on through that index.
    pub serving: RwLock<WriterSender>,
}

impl Context {
    /// The writer of the index that serves now.
    pub(crate) fn writer(&self) -> WriterSender {
        self.serving
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

/// The pool's threads and queue, as tasks see it.
pub(crate) type Shared = shell::Shell<Context>;

/// What a running part hands its parts to a writer through.
pub(crate) type Hand<'a> = shell::Hand<'a, Context>;

/// Counts `bytes` of a part handed to a writer, until the writer is done
/// with it. The bytes the running part was counted for are the writer's
/// from here, not counted twice.
pub(crate) fn hold(hand: &Hand<'_>, bytes: u64) -> InFlight {
    let counted = hand.hold(bytes);
    InFlight::new(move || drop(counted))
}

/// One unit of work for the workers.
pub(crate) struct Task {
    pub kind: Kind,
    pub rank: Rank,
    /// Its parts cannot be interrupted: it is one long part, or begins
    /// with one.
    pub long: bool,
    /// It keeps what its parts made until its end (a re-parse's staged
    /// parts, an export's scan): it is not set aside once begun, and the
    /// bytes it states are the whole task's, counted until it is answered.
    pub keeps: bool,
    /// What `status` shows the worker doing, and on what.
    pub doing: (&'static str, String),
    pub work: Box<dyn Work<Context>>,
    /// Tells the task's owner, with the panic's message, that the task
    /// ended without its result because ending it panicked.
    pub lost: Box<dyn FnOnce(String) + Send>,
}

/// A task's work, with what `status` shows of it while a part runs.
struct Named {
    doing: (&'static str, String),
    work: Box<dyn Work<Context>>,
}

impl Work<Context> for Named {
    fn bytes(&self) -> u64 {
        self.work.bytes()
    }

    fn part(&mut self, context: &Context, hand: &Hand<'_>) -> bool {
        let _doing = polylogue_store::activity::doing_on(self.doing.0, self.doing.1.clone());
        self.work.part(context, hand)
    }

    fn kept_aside(&self) -> u64 {
        self.work.kept_aside()
    }

    fn set_aside(&mut self, keep: bool) {
        // A test records that a task made room.
        let _ = polylogue_store::fault::check("pool.give_way", "");
        self.work.set_aside(keep);
    }

    fn end(self: Box<Self>, cut: Option<Cut>) -> Reply {
        self.work.end(cut)
    }
}

pub(crate) struct Pool {
    shared: Arc<Shared>,
    workers: usize,
    /// Tells the pool of the stop request.
    _stop_wake: polylogue_store::cancellation::CancellationWake,
}

impl Pool {
    /// Workers that signal `answered` each time a task's result has been
    /// given to its owner. Threads start with the first task: a caught-up
    /// archive needs none.
    pub(crate) fn new(
        workers: usize,
        bytes_in_flight: u64,
        context: Context,
        answered: crossbeam_channel::Sender<()>,
    ) -> Self {
        let workers = workers.max(1);
        let stop = context.archive.stop().clone();
        let under = stop.clone();
        let shared = Shared::new(
            workers,
            bytes_in_flight,
            context,
            move |work| polylogue_store::cancellation::under(&under, work),
            move || {
                let _ = answered.try_send(());
            },
        );
        let stop_wake = {
            let shared = Arc::downgrade(&shared);
            stop.on_cancel(move || {
                if let Some(shared) = shared.upgrade() {
                    shared.halt();
                }
            })
        };
        Self {
            shared,
            workers,
            _stop_wake: stop_wake,
        }
    }

    pub(crate) fn workers(&self) -> usize {
        self.workers
    }

    /// What every task reads from.
    pub(crate) fn context(&self) -> &Context {
        self.shared.context()
    }

    /// The pool as tasks see it, for a test that runs a task itself.
    #[cfg(test)]
    pub(crate) fn shared(&self) -> &Arc<Shared> {
        &self.shared
    }

    /// What a test checks the pool's rules by: the bytes counted, the
    /// reserved places taken, the tasks waiting, and the threads made.
    #[cfg(test)]
    pub(crate) fn figures(&self) -> (u64, [usize; 3], usize, usize) {
        let (policy, _, threads) = self.shared.figures();
        (
            policy.in_flight + policy.kept,
            policy.places,
            policy.waiting,
            threads,
        )
    }

    /// Lends idle workers to `writer` for its session summaries.
    pub(crate) fn lend_to(&self, writer: &WriterSender) {
        let available = Arc::downgrade(&self.shared);
        writer.lend_summary_workers(self.workers.saturating_sub(1), move |summary| {
            available.upgrade().is_some_and(|pool| {
                pool.lend(Box::new(move || {
                    if let Err(panic) =
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(summary))
                    {
                        let text = panic
                            .downcast_ref::<&str>()
                            .map(|text| (*text).to_owned())
                            .or_else(|| panic.downcast_ref::<String>().cloned())
                            .unwrap_or_default();
                        polylogue_store::log!(warning, "a session summary panicked: {text}");
                    }
                }))
            })
        });
    }

    /// Whether a task of `kind` and `rank` would be let in now: a worker
    /// will reach it soon. Its bytes are counted when a worker takes it,
    /// not here, so what waits or is set aside never keeps a task out.
    /// The caller takes the task out of its own queue only after this
    /// said yes. After a stop, and while the pool's threads cannot be
    /// made, it is an error.
    pub(crate) fn has_room(&self, kind: Kind, rank: Rank) -> Result<bool, EngineError> {
        self.shared
            .admit(kind, rank)
            .map_err(|refused| match refused {
                shell::Refused::Stopped => EngineError::Stopped,
                shell::Refused::Threads(error) => error.into(),
            })
    }

    /// Hands in `task`, which [`Self::has_room`] admitted: from here it is
    /// answered exactly once. When a stop came in between, it is ended as
    /// stopped at once.
    pub(crate) fn submit(&self, task: Task) {
        let Task {
            kind,
            rank,
            long,
            keeps,
            doing,
            work,
            lost,
        } = task;
        let lost = move |panic: String| {
            polylogue_store::log!(warning, "a task ended in a panic: {panic}");
            lost(panic);
        };
        self.shared.submit(shell::Task {
            kind,
            rank,
            long,
            keeps,
            work: Box::new(Named { doing, work }),
            lost: Box::new(lost),
        });
    }

    /// Whether nothing runs, waits or is held: no part is coming to the
    /// writers, and the loop tells them so once, as the pool becomes idle.
    /// A task that waits for room is not such a case: the writers make
    /// room as they write what they hold, which ends no batch.
    pub(crate) fn idle(&self) -> bool {
        self.shared.idle()
    }

    /// At a stop: ends the tasks that wait, each answered as stopped, and
    /// waits until the running ones have ended after their part and every
    /// result is with its owner.
    pub(crate) fn end_tasks(&self) {
        self.shared.end_tasks();
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.close();
    }
}
