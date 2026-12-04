//! The derive thread: it runs derive passes beside the writer, reading each
//! session's rows on its own read connection and computing its derived
//! values there, and sends each wave's values to the writer, which only
//! applies them ([`crate::summary::apply`]). Parse batches and user writes
//! are served while a derivation computes. A reader waiting for one due
//! session's summary asks this thread directly
//! ([`crate::summary::ask`]); it is answered before the next session of the
//! pass in progress, or at once when none runs.

use super::*;
use polylogue_model::LockExt as _;
use std::sync::mpsc::{Sender, channel};

/// The summary thread's name.
pub(super) const THREAD: &str = "polylogue-derive";

/// A pending fold borrowed by an idle archive worker.
pub type SummaryJob = Box<dyn FnOnce() + Send>;

#[derive(Clone)]
pub(super) struct SummaryWorkers {
    pub slots: usize,
    pub submit: Arc<dyn Fn(SummaryJob) -> bool + Send + Sync>,
}

impl WriterSender {
    /// Lends parse workers that would otherwise be idle to independent folds.
    /// Submission returns false when a fold should run on the summary thread.
    pub fn lend_summary_workers(
        &self,
        slots: usize,
        submit: impl Fn(SummaryJob) -> bool + Send + Sync + 'static,
    ) {
        *self.0.summary_workers.locked() = (slots > 0).then(|| SummaryWorkers {
            slots,
            submit: Arc::new(submit),
        });
    }
}

/// Who waits for a derive pass.
pub(super) enum DeriveWaiter {
    /// [`WriterSender::derive`]: the sessions summarized.
    Derive(SyncSender<Result<u64>>),
    /// A flush that also derives: its report, sent once the pass is done.
    Flush(SyncSender<Result<WriteReport>>, Box<WriteReport>),
    /// A background pass, requested without waiting for its derived values.
    Nobody,
    /// One session a reader waits for.
    Session(crate::summary::ask::SummaryRequest),
}

/// The derive thread's handle. Dropping it stops the thread: a computation
/// in progress is interrupted.
pub(super) struct DeriveThread {
    requests: Option<Sender<DeriveWaiter>>,
    /// A child of the archive's stop request, also cancelled when the writer ends.
    stopping: crate::cancellation::Cancellation,
    interrupt: Arc<Mutex<Option<rusqlite::InterruptHandle>>>,
    handle: Option<JoinHandle<()>>,
    /// Where readers of this archive ask for sessions, and this thread's
    /// registration there.
    asking: (Arc<crate::summary::ask::SummaryWorkerHandle>, u64),
}

impl DeriveThread {
    pub(super) fn start(
        index_db: std::path::PathBuf,
        queue: WriterQueue,
        stopping: crate::cancellation::Cancellation,
        cache_mib: i64,
    ) -> Result<Self> {
        let (requests, rx) = channel::<DeriveWaiter>();
        let asking = Arc::clone(&queue.location.summaries);
        let asked = Mutex::new(requests.clone());
        let registration = asking.serve(move |request| {
            if let Ok(asked) = asked.lock()
                && let Err(refused) = asked.send(DeriveWaiter::Session(request))
                && let DeriveWaiter::Session(request) = refused.0
            {
                request.answer(Ok(false));
            }
        });
        let interrupt = Arc::new(Mutex::new(None));
        let thread = Worker {
            index_db,
            cache_mib,
            queue,
            stopping: stopping.clone(),
            interrupt: Arc::clone(&interrupt),
            conn: None,
            unreported: BackgroundFailures::default(),
            end_states: Arc::default(),
        };
        let handle = polylogue_model::spawn_named(THREAD, move || thread.run(&rx))?;
        Ok(Self {
            requests: Some(requests),
            stopping,
            interrupt,
            handle: Some(handle),
            asking: (asking, registration),
        })
    }

    /// Queues a pass; `waiting` is answered when it is done. The writer
    /// has marked what moved and committed everything the pass must see.
    pub(super) fn request(&self, waiting: DeriveWaiter) {
        let refused = match &self.requests {
            Some(requests) => requests.send(waiting).err().map(|e| e.0),
            None => Some(waiting),
        };
        match refused {
            Some(DeriveWaiter::Derive(reply)) => {
                let _ = reply.send(Err(StoreError::WriterGone));
            }
            Some(DeriveWaiter::Flush(reply, mut report)) => {
                report.errors.push(polylogue_model::Failure::new(
                    "derive",
                    &StoreError::WriterGone,
                ));
                let _ = reply.send(Ok(*report));
            }
            Some(DeriveWaiter::Session(request)) => request.answer(Err(StoreError::WriterGone)),
            Some(DeriveWaiter::Nobody) | None => {}
        }
    }

    pub(super) fn stop(&mut self) {
        // Readers stop asking first: the registration holds a sender.
        self.asking.0.end(self.asking.1);
        self.requests.take();
        self.stopping.cancel();
        if let Ok(interrupt) = self.interrupt.lock()
            && let Some(interrupt) = interrupt.as_ref()
        {
            interrupt.interrupt();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for DeriveThread {
    fn drop(&mut self) {
        self.stop();
    }
}

struct Worker {
    index_db: std::path::PathBuf,
    cache_mib: i64,
    queue: WriterQueue,
    stopping: crate::cancellation::Cancellation,
    interrupt: Arc<Mutex<Option<rusqlite::InterruptHandle>>>,
    /// The read connection the calculations read on.
    conn: Option<Connection>,
    /// Failures of passes nobody waited for, reported with the next flush.
    unreported: BackgroundFailures,
    /// Each session's latest fold end state, which the next fold resumes
    /// from (`summary::ordered::EndStates`).
    end_states: Arc<Mutex<crate::summary::ordered::EndStates>>,
}

/// Failures of background passes, kept as the latest message and a count so
/// a failure that repeats for the life of the process does not grow memory.
#[derive(Default)]
pub(super) struct BackgroundFailures {
    latest: Option<polylogue_model::Failure>,
    count: u64,
}

impl BackgroundFailures {
    pub(super) fn push(&mut self, error: polylogue_model::Failure) {
        self.latest = Some(error);
        self.count += 1;
    }

    /// Moves what was kept into `errors`, leaving nothing kept.
    pub(super) fn drain_into(&mut self, errors: &mut Vec<polylogue_model::Failure>) {
        let count = std::mem::take(&mut self.count);
        if let Some(mut latest) = self.latest.take() {
            if count > 1 {
                latest.message = format!("{} (and {} earlier failures)", latest.message, count - 1);
            }
            errors.push(latest);
        }
    }
}

impl Worker {
    fn run(mut self, requests: &Receiver<DeriveWaiter>) {
        let mut queued = Vec::new();
        // Sessions left waiting for changes to settle: a pass nobody
        // asked for runs once they have waited long enough.
        let mut waiting_left = false;
        loop {
            if queued.is_empty() {
                let next = if waiting_left {
                    match requests.recv_timeout(crate::summary::SETTLE_AFTER) {
                        Ok(first) => Ok(first),
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => Ok(DeriveWaiter::Nobody),
                        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => Err(()),
                    }
                } else {
                    requests.recv().map_err(|_| ())
                };
                match next {
                    Ok(first) => queued.push(first),
                    Err(()) => break,
                }
            }
            queued.extend(requests.try_iter());
            // Readers' sessions first; every other request waiting now is
            // answered by one pass, which starts after all of them were made.
            let (asked, waiting): (Vec<_>, Vec<_>) = std::mem::take(&mut queued)
                .into_iter()
                .partition(|w| matches!(w, DeriveWaiter::Session(_)));
            self.answer(
                asked
                    .into_iter()
                    .filter_map(|w| match w {
                        DeriveWaiter::Session(request) => Some(request),
                        _ => None,
                    })
                    .collect(),
            );
            if waiting.is_empty() {
                continue;
            }
            // Requests that arrive during the pass: readers' sessions are
            // answered between its sessions, the rest after it.
            let later = std::cell::RefCell::new(Vec::new());
            let asked = || {
                let mut asked = Vec::new();
                for w in requests.try_iter() {
                    match w {
                        DeriveWaiter::Session(request) => asked.push(request),
                        other => later.borrow_mut().push(other),
                    }
                }
                asked
            };
            // A caller that waits takes every due session; a pass after a
            // commit leaves sessions whose changes are still settling.
            let every = waiting
                .iter()
                .any(|w| matches!(w, DeriveWaiter::Derive(_) | DeriveWaiter::Flush(..)));
            let result = crate::timing::time(crate::timing::PassStage::Derive, || {
                self.pass(&asked, every)
            });
            waiting_left = self
                .conn
                .as_ref()
                .is_some_and(|conn| crate::summary::any_waiting(conn).unwrap_or(false));
            queued.extend(later.into_inner());
            for waiting in waiting {
                match waiting {
                    DeriveWaiter::Derive(reply) => {
                        let _ = reply.send(match &result {
                            Ok(n) => Ok(*n),
                            Err(StoreError::WriterGone) => Err(StoreError::WriterGone),
                            Err(e) => Err(StoreError::Failed(polylogue_model::Failure::new(
                                "derive", e,
                            ))),
                        });
                    }
                    DeriveWaiter::Flush(reply, mut report) => {
                        self.unreported.drain_into(&mut report.errors);
                        if let Err(e) = &result {
                            report
                                .errors
                                .push(polylogue_model::Failure::new("derive", e));
                        }
                        let _ = reply.send(Ok(*report));
                    }
                    DeriveWaiter::Nobody => {
                        if let Err(e) = &result {
                            self.unreported
                                .push(polylogue_model::Failure::new("derive", e));
                        }
                    }
                    DeriveWaiter::Session(_) => unreachable!("answered before the pass"),
                }
            }
        }
    }

    /// Computes the sessions readers wait for.
    fn answer(&mut self, asked: Vec<crate::summary::ask::SummaryRequest>) {
        if asked.is_empty() {
            return;
        }
        let end_states = Arc::clone(&self.end_states);
        let pass = match self.open().and_then(|_| {
            crate::summary::Pass::active()?
                .keeping_end_states(self.conn.as_ref().expect("opened"), end_states)
        }) {
            Ok(pass) => pass,
            Err(e) => {
                let failure = polylogue_model::Failure::new("derive", &e);
                for request in asked {
                    request.answer(Err(StoreError::Failed(failure.clone())));
                }
                return;
            }
        };
        let conn = self.conn.as_ref().expect("opened above");
        let queue = &self.queue;
        let stopping = &self.stopping;
        let result = pass.answer(
            conn,
            &mut |write| {
                #[cfg(any(test, feature = "fixture"))]
                queue
                    .archive
                    .dispatch()
                    .reach(REQUESTED_SUMMARY_COMPUTED, DispatchStage::Owned)?;
                // A reader waits to read these.
                queue.ask(|reply| IndexWriterMessage::DeriveWrite(Box::new(write), true, reply))
            },
            &|| stopping.is_cancelled(),
            asked,
        );
        if let Err(e) = result {
            self.unreported
                .push(polylogue_model::Failure::new("derive", &e));
        }
    }

    fn open(&mut self) -> Result<()> {
        if self.conn.is_none() {
            let conn = self.queue.location.open_index_connection(&self.index_db)?;
            conn.pragma_update(None, "cache_size", -(self.cache_mib * 1024))?;
            let stopping = self.stopping.clone();
            conn.progress_handler(10_000, Some(move || stopping.is_cancelled()))?;
            *self.interrupt.lock().map_err(|_| StoreError::WriterGone)? =
                Some(conn.get_interrupt_handle());
            self.conn = Some(conn);
        }
        Ok(())
    }

    fn pass(
        &mut self,
        asked: &dyn Fn() -> Vec<crate::summary::ask::SummaryRequest>,
        every: bool,
    ) -> Result<u64> {
        self.open()?;
        let conn = self.conn.as_ref().expect("opened above");
        let workers = self
            .queue
            .summary_workers
            .locked()
            .clone()
            .and_then(|workers| {
                let remote_cache = self.cache_mib / 2;
                let slots = workers.slots.min(remote_cache as usize);
                (slots > 0).then(|| crate::summary::parallel::FoldWorkers {
                    slots,
                    submit: workers.submit,
                    archive: self.queue.location.clone(),
                    path: self.index_db.clone(),
                    cache_mib: remote_cache / slots as i64,
                    row_budget: self.queue.location.memory_budget().summary_work_rows(),
                    stop: self.stopping.clone(),
                })
            });
        let local_cache = if workers.is_some() {
            (self.cache_mib + 1) / 2
        } else {
            self.cache_mib
        };
        conn.pragma_update(None, "cache_size", -(local_cache * 1024))?;
        let pass = crate::summary::Pass::active()?
            .keeping_end_states(conn, Arc::clone(&self.end_states))?
            .with_fold_workers(workers);
        let queue = &self.queue;
        let stopping = &self.stopping;
        let result = pass.run(
            conn,
            &mut |write| {
                #[cfg(any(test, feature = "fixture"))]
                queue
                    .archive
                    .dispatch()
                    .reach(DERIVE_COMPUTED, DispatchStage::Owned)?;
                // Background folds can share the open batch. Any earlier
                // wave that the folds read is answered after it commits.
                let waited_for = every || write.reader_waits;
                queue.ask(|reply| {
                    IndexWriterMessage::DeriveWrite(Box::new(write), waited_for, reply)
                })
            },
            &|| stopping.is_cancelled(),
            asked,
            every,
        );
        match result {
            Err(StoreError::Sqlite(error))
                if stopping.is_cancelled()
                    && error.sqlite_error_code()
                        == Some(rusqlite::ErrorCode::OperationInterrupted) =>
            {
                Err(StoreError::WriterGone)
            }
            result => result,
        }
    }
}

/// The pause point between a wave's computation and its write, for tests
/// that hold a derivation as if it computed slowly.
#[cfg(any(test, feature = "fixture"))]
pub(super) const DERIVE_COMPUTED: &str = "derive: computed";

#[cfg(any(test, feature = "fixture"))]
const REQUESTED_SUMMARY_COMPUTED: &str = "requested summary: computed";

#[cfg(any(test, feature = "fixture"))]
impl WriterSender {
    /// Holds the derive thread once it computed its next wave, before the
    /// writer is sent anything, until the pause is released.
    #[cfg(any(test, feature = "fixture"))]
    pub fn pause_derive_for_test(&self) -> DispatchPause {
        self.0
            .archive
            .pause_user_dispatch_for_test(DERIVE_COMPUTED, DispatchStage::Owned)
    }

    /// Holds the wave computed for a summary request before it is applied.
    pub fn pause_requested_summary_for_test(&self) -> DispatchPause {
        self.0
            .archive
            .pause_user_dispatch_for_test(REQUESTED_SUMMARY_COMPUTED, DispatchStage::Owned)
    }

    /// Holds the archive writer at `phase` of the user write `id`.
    pub fn pause_user_dispatch_for_test(&self, id: &str, phase: DispatchStage) -> DispatchPause {
        self.0.archive.pause_user_dispatch_for_test(id, phase)
    }
}
