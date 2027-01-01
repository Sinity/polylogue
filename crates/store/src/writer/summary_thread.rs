//! The summary thread: it runs summary passes beside the writer, reading each
//! session's rows on its own read connection and computing its derived
//! values there, and sends each step's values to the writer, which only
//! applies them ([`crate::summary::apply`]). Parse batches and user writes
//! are served while a derivation computes. An import result can request a
//! session's summary from a separate worker ([`crate::summary::ask`]).
//! Both use the same commit and fold and publish through the index writer.

use super::*;
use crate::activity::follow;
use crate::summary::{ask::SummaryRequest, owners::SessionOwners};
use std::sync::mpsc::{Sender, channel};

/// The summary thread's name.
pub(super) const THREAD: &str = "polylogue-summary";

/// A pending fold borrowed by an idle archive worker.
pub type SummaryJob = Box<dyn FnOnce() + Send>;

#[derive(Clone)]
pub(super) struct SummaryWorkers {
    pub slots: usize,
    pub submit: Arc<dyn Fn(SummaryJob) -> bool + Send + Sync>,
}

impl WriterQueue {
    /// The parse workers lent to this index, `slots` of them at most, each
    /// reading it with a page cache of `cache_mib`.
    pub(super) fn fold_workers(
        &self,
        files: &IndexFiles,
        stop: &crate::cancellation::Cancellation,
        cache_mib: impl FnOnce(usize) -> (usize, i64),
    ) -> Option<crate::summary::parallel::FoldWorkers> {
        let workers = self.summary_workers.locked().clone()?;
        let (slots, cache_mib) = cache_mib(workers.slots);
        (slots > 0).then(|| crate::summary::parallel::FoldWorkers {
            slots,
            submit: workers.submit,
            archive: self.location.clone(),
            path: files.path.clone(),
            cache_mib,
            stop: stop.clone(),
        })
    }
}

/// Every lent worker, sharing the caches of the end of a fill.
pub(super) fn after_fill_slots(slots: usize) -> (usize, i64) {
    let mib = crate::memory::mib(crate::memory::AFTER_FILL_CACHES);
    (slots, (mib / slots.max(1) as i64).max(1))
}

impl WriterSender {
    /// Lends parse workers that would otherwise be idle to independent folds.
    /// Submission returns false when a fold should run on the summary thread.
    pub fn lend_summary_workers(
        &self,
        slots: usize,
        submit: impl Fn(SummaryJob) -> bool + Send + Sync + 'static,
    ) {
        *self.index.summary_workers.locked() = (slots > 0).then(|| SummaryWorkers {
            slots,
            submit: Arc::new(submit),
        });
    }
}

/// Who waits for a summary pass.
pub(super) enum SummaryWaiter {
    /// [`WriterSender::summarize`]: the sessions summarized.
    Summarize(SyncSender<Result<u64>>),
    /// A flush that also summarizes: its report, sent once the pass is done.
    Flush(SyncSender<Result<WriteReport>>, Box<WriteReport>),
    /// A background pass, requested without waiting for its values.
    Nobody,
    /// The first pass after a fill nobody read ([`crate::summary::unread_fill`]).
    AfterFill,
    /// A requested session too large for the foreground allowance.
    Requested,
}

/// The summary thread's handle. Dropping it stops the thread: a computation
/// in progress is interrupted.
pub(super) struct SummaryThread {
    requests: Option<Sender<SummaryWaiter>>,
    /// A child of the archive's stop request, also cancelled when the writer ends.
    stopping: crate::cancellation::Cancellation,
    interrupt: Arc<Mutex<Vec<rusqlite::InterruptHandle>>>,
    handles: Vec<JoinHandle<()>>,
    pub(super) end_states: Arc<Mutex<crate::summary::ordered::EndStates>>,
    files: Arc<IndexFiles>,
    registration: Option<u64>,
}

impl SummaryThread {
    pub(super) fn start(
        ends: crate::summary::ordered::EndStates,
        files: Arc<IndexFiles>,
        queue: Arc<WriterQueue>,
        stopping: crate::cancellation::Cancellation,
        cache_mib: i64,
    ) -> Result<Self> {
        let (requests, rx) = channel::<SummaryWaiter>();
        let (requested, asks) = channel::<SummaryRequest>();
        let (oversized, large_requests) = channel::<Vec<SummaryRequest>>();
        let wake_background = requests.clone();
        let owners = Arc::new(SessionOwners::default());
        let work_kib = queue.location.summary_work_kib();
        let foreground_kib = (work_kib / 8).max(1);
        let interrupt = Arc::new(Mutex::new(Vec::new()));
        let end_states = Arc::new(Mutex::new(ends));
        let worker = |cache_mib, work_kib| Worker {
            cache_mib,
            work_kib,
            after_fill: false,
            owners: Arc::clone(&owners),
            files: Arc::clone(&files),
            queue: Arc::clone(&queue),
            stopping: stopping.clone(),
            interrupt: Arc::clone(&interrupt),
            conn: None,
            unreported: BackgroundFailures::default(),
            end_states: Arc::clone(&end_states),
        };
        // Both lanes share the previous cache allowance, apart from the
        // minimum page cache when the allowance is already at its floor.
        let mut foreground = worker((cache_mib / 4).max(1), foreground_kib);
        let mut background = worker(
            (cache_mib - foreground.cache_mib).max(1),
            work_kib.saturating_sub(foreground_kib).max(1),
        );
        let mut thread = Self {
            requests: Some(requests),
            stopping,
            interrupt,
            handles: Vec::new(),
            files,
            registration: None,
            end_states,
        };
        thread
            .handles
            .push(polylogue_model::spawn_named(THREAD, move || {
                crate::activity::keep_statements();
                background.run(&rx, &large_requests)
            })?);
        thread.handles.push(polylogue_model::spawn_named(
            "polylogue-summary-read",
            move || {
                crate::activity::keep_statements();
                while let Ok(first) = asks.recv() {
                    let requests = std::iter::once(first).chain(asks.try_iter()).collect();
                    foreground.answer(
                        requests,
                        Some(&mut |requests| {
                            if oversized.send(requests).is_ok() {
                                // If the worker stopped, dropping the deferred requests wakes their readers.
                                wake_background.send(SummaryWaiter::Requested).ok();
                            }
                        }),
                    );
                }
            },
        )?);
        thread.registration = Some(thread.files.summaries.serve(move |request| {
            if let Err(refused) = requested.send(request) {
                refused.0.answer(Err(StoreError::WriterGone));
            }
        }));
        Ok(thread)
    }

    /// Queues a pass; `waiting` is answered when it is done. The writer
    /// has marked what moved and committed everything the pass must see.
    pub(super) fn request(&self, waiting: SummaryWaiter) {
        let refused = match &self.requests {
            Some(requests) => requests.send(waiting).err().map(|e| e.0),
            None => Some(waiting),
        };
        match refused {
            Some(SummaryWaiter::Summarize(reply)) => {
                // The requester can exit along with the summary thread.
                reply.send(Err(StoreError::WriterGone)).ok();
            }
            Some(SummaryWaiter::Flush(reply, mut report)) => {
                report.errors.push(polylogue_model::Failure::new(
                    "summary",
                    &StoreError::WriterGone,
                ));
                // A caller that abandoned its flush no longer needs the report.
                reply.send(Ok(*report)).ok();
            }
            Some(SummaryWaiter::Nobody | SummaryWaiter::AfterFill | SummaryWaiter::Requested)
            | None => {}
        }
    }

    pub(super) fn stop(&mut self) {
        // Readers stop asking first: the registration holds a sender.
        if let Some(registration) = self.registration.take() {
            self.files.summaries.end(registration);
        }
        self.requests.take();
        self.stopping.cancel();
        for interrupt in self.interrupt.locked().iter() {
            interrupt.interrupt();
        }
        for handle in self.handles.drain(..) {
            if handle.join().is_err() {
                crate::log!(error, "summary worker panicked during execution");
            }
        }
    }
}

impl Drop for SummaryThread {
    fn drop(&mut self) {
        self.stop();
    }
}

struct Worker {
    cache_mib: i64,
    work_kib: u64,
    /// A fill nobody read has ended and no pass has since.
    after_fill: bool,
    owners: Arc<SessionOwners>,
    files: Arc<IndexFiles>,
    queue: Arc<WriterQueue>,
    stopping: crate::cancellation::Cancellation,
    interrupt: Arc<Mutex<Vec<rusqlite::InterruptHandle>>>,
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

/// Whether a later pass has sessions to take that no commit will ask for:
/// those whose changes are still settling. During a fill only until the first
/// summaries are visible, since its end asks for the rest.
fn waits_to_settle(conn: &Connection) -> Result<bool> {
    if !crate::summary::any_waiting(conn)? {
        return Ok(false);
    }
    let filling = crate::index::file::IndexStart::recorded(conn)?.is_some();
    Ok(!filling || !conn.exists("SELECT EXISTS(SELECT 1 FROM summary_state)", [])?)
}

/// Has status name the failure of the latest pass until one succeeds. The
/// sessions it left stay due for the next commit's pass or the next start.
fn show(state: &mut follow::Worker, error: Option<&StoreError>) {
    let next = match (error.map(polylogue_model::Failure::of), &*state) {
        (None, _) => follow::Worker::Running,
        (Some(error), follow::Worker::Failing { error: shown, .. }) if *shown == error => return,
        (Some(error), _) => {
            crate::log!(error, "summaries: a pass failed: {error}");
            follow::Worker::Failing {
                error,
                since: jiff::Timestamp::now().into(),
            }
        }
    };
    if next != *state {
        *state = next;
        crate::activity::worker(state.clone());
    }
}

impl Worker {
    fn run(
        &mut self,
        requests: &Receiver<SummaryWaiter>,
        large_requests: &Receiver<Vec<SummaryRequest>>,
    ) {
        let mut waiting_left = false;
        let mut state = follow::Worker::Running;
        let mut cache_warm = false;
        loop {
            let next = if waiting_left {
                match requests.recv_timeout(crate::summary::QUIET_FOR) {
                    Ok(first) => Ok(first),
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => Ok(SummaryWaiter::Nobody),
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => Err(()),
                }
            } else if cache_warm {
                match requests.recv_timeout(super::IDLE_AFTER) {
                    Ok(first) => Ok(first),
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                        if let Some(conn) = self.conn.as_ref() {
                            crate::archive::shrink_memory(conn);
                        }
                        cache_warm = false;
                        continue;
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => Err(()),
                }
            } else {
                requests.recv().map_err(|std::sync::mpsc::RecvError| ())
            };
            let Ok(first) = next else { break };
            let waiting: Vec<_> = std::iter::once(first).chain(requests.try_iter()).collect();
            if waiting
                .iter()
                .all(|w| matches!(w, SummaryWaiter::Requested))
            {
                self.answer(large_requests.try_iter().flatten().collect(), None);
                continue;
            }
            self.after_fill |= waiting
                .iter()
                .any(|w| matches!(w, SummaryWaiter::AfterFill));
            // A caller that waits takes every due session; a pass after a
            // commit leaves sessions whose changes are still settling.
            let every = waiting
                .iter()
                .any(|w| matches!(w, SummaryWaiter::Summarize(_) | SummaryWaiter::Flush(..)));
            let result = crate::timing::time(crate::timing::TimedStage::Summarize, || {
                self.pass(every, large_requests)
            });
            let waits = self.conn.as_ref().map_or(Ok(false), waits_to_settle);
            // Unknown is not none: nobody else may ask again.
            waiting_left = *waits.as_ref().unwrap_or(&true);
            if !self.stopping.is_cancelled() {
                show(&mut state, result.as_ref().err().or(waits.as_ref().err()));
            }
            cache_warm = self.conn.is_some();
            for waiting in waiting {
                match waiting {
                    SummaryWaiter::Summarize(reply) => {
                        // A single cancelled caller must not interrupt the remaining replies.
                        reply
                            .send(match &result {
                                Ok(n) => Ok(*n),
                                Err(StoreError::WriterGone) => Err(StoreError::WriterGone),
                                Err(e) => Err(StoreError::Failed(polylogue_model::Failure::new(
                                    "summary", e,
                                ))),
                            })
                            .ok();
                    }
                    SummaryWaiter::Flush(reply, mut report) => {
                        self.unreported.drain_into(&mut report.errors);
                        if let Err(e) = &result {
                            report
                                .errors
                                .push(polylogue_model::Failure::new("summary", e));
                        }
                        // This report is private to its flush waiter.
                        reply.send(Ok(*report)).ok();
                    }
                    SummaryWaiter::Requested => {}
                    SummaryWaiter::Nobody | SummaryWaiter::AfterFill => {
                        if let Err(e) = &result {
                            self.unreported
                                .push(polylogue_model::Failure::new("summary", e));
                        }
                    }
                }
            }
        }
    }

    /// The writer owns a submitted write. Stop before handing it work
    /// computed during cancellation, even when this is the only step.
    fn publish(
        &self,
        write: crate::summary::Write,
        waiting: bool,
    ) -> Result<crate::summary::Applied> {
        if self.stopping.is_cancelled() {
            return Err(StoreError::WriterGone);
        }
        self.queue
            .ask(|reply| IndexWriterMessage::SummaryWrite(Box::new(write), waiting, reply))
    }

    /// Computes the summaries import results wait for.
    fn answer(
        &mut self,
        asked: Vec<SummaryRequest>,
        defer: Option<&mut dyn FnMut(Vec<SummaryRequest>)>,
    ) {
        if asked.is_empty() {
            return;
        }
        if let Err(error) = self.open() {
            let failure = polylogue_model::Failure::new("summary", &error);
            for request in asked {
                request.answer(Err(StoreError::Failed(failure.clone())));
            }
            return;
        }
        self.answer_opened(asked, defer);
    }

    fn answer_opened(
        &self,
        asked: Vec<SummaryRequest>,
        defer: Option<&mut dyn FnMut(Vec<SummaryRequest>)>,
    ) {
        if asked.is_empty() {
            return;
        }
        let pass = self.new_pass();
        let conn = self.conn.as_ref().expect("opened above");
        if let Err(error) = pass.answer(
            conn,
            &mut |write| {
                crate::fault::check(
                    "summary.requested_computed",
                    &self.queue.location.root.to_string_lossy(),
                )?;
                self.publish(write, true)
            },
            &|| self.stopping.is_cancelled(),
            asked,
            defer,
        ) {
            crate::log!(warning, "answering requested summaries: {error}");
        }
    }

    fn new_pass(&self) -> crate::summary::Pass<'_> {
        crate::summary::Pass::for_archive(&self.queue.location)
            .with_work_kib(self.work_kib)
            .with_owners(Arc::clone(&self.owners))
            .with_end_states(Arc::clone(&self.end_states))
    }

    fn open(&mut self) -> Result<()> {
        if self.conn.is_none() {
            let mut conn = self
                .queue
                .location
                .open_index_connection(&self.files.path)?;
            conn.pragma_update(None, "cache_size", -(self.cache_mib * 1024))?;
            let stopping = self.stopping.clone();
            conn.progress_handler(10_000, Some(move || stopping.is_cancelled()))?;
            self.interrupt.locked().push(conn.get_interrupt_handle());
            self.conn = Some(conn);
        }
        Ok(())
    }

    fn pass(&mut self, every: bool, large_requests: &Receiver<Vec<SummaryRequest>>) -> Result<u64> {
        self.open()?;
        let conn = self.conn.as_ref().expect("opened above");
        if crate::summary::unread_fill::running(conn)? {
            return Ok(0); // Its end marks every session and asks again.
        }
        let remote_cache = self.cache_mib / 2;
        let after_fill = self.after_fill;
        let workers = self
            .queue
            .fold_workers(&self.files, &self.stopping, |slots| {
                if after_fill {
                    return after_fill_slots(slots);
                }
                let slots = slots.min(remote_cache as usize);
                (slots, remote_cache / slots.max(1) as i64)
            });
        let local_cache = if workers.is_some() {
            (self.cache_mib + 1) / 2
        } else {
            self.cache_mib
        };
        conn.pragma_update(None, "cache_size", -(local_cache * 1024))?;
        let mut pass = self.new_pass().with_fold_workers(workers);
        if self.after_fill {
            pass = pass.with_work_kib(self.work_kib + (crate::memory::AFTER_FILL_WORK >> 10));
        }
        let result = pass.run(
            conn,
            &mut |write| {
                crate::fault::check(
                    "summary.computed",
                    &self.queue.location.root.to_string_lossy(),
                )?;
                // Background folds can share the open batch. Any earlier
                // step that the folds read is answered after it commits.
                self.publish(write, every)
            },
            &|| self.stopping.is_cancelled(),
            every,
            &mut || {
                self.answer_opened(large_requests.try_iter().flatten().collect(), None);
                Ok(())
            },
        );
        self.after_fill &= result.is_err();
        match result {
            Err(StoreError::Sqlite(error))
                if self.stopping.is_cancelled()
                    && error.sqlite_error_code()
                        == Some(rusqlite::ErrorCode::OperationInterrupted) =>
            {
                Err(StoreError::WriterGone)
            }
            result => result,
        }
    }
}

#[cfg(any(test, feature = "fixture"))]
impl WriterSender {
    /// Holds the summary thread once it computed its next step, before the
    /// writer is sent anything, until the pause is released.
    pub fn pause_summary_for_test(&self) -> crate::fault::Pause {
        let archive = self.index.location.root.to_string_lossy();
        crate::fault::pause("summary.computed", archive)
    }

    /// Holds the step computed for a summary request before it is applied.
    pub fn pause_requested_summary_for_test(&self) -> crate::fault::Pause {
        let archive = self.index.location.root.to_string_lossy();
        crate::fault::pause("summary.requested_computed", archive)
    }
}
