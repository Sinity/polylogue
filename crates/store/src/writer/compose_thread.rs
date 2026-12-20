//! The composition thread (docs/architecture.md, composition): it composes
//! the components of marked sessions beside the writer, each on a read
//! snapshot, in parse workers the writer was lent when it has them, and
//! sends each [`RowSet`] to the writer, which only applies it
//! ([`super::session_rows::component::apply`]). The writer wakes it after
//! every commit that leaves a session marked. A component whose marks moved
//! since its snapshot is discarded by the writer and composed again on a
//! later wake; one whose composition fails stays marked and is tried again
//! only once its marks move.

use super::session_rows::component::{ComposeInput, Mark, RowSet, compose_component};

/// Composes `input`, recording its time.
fn composed(input: &ComposeInput<'_>) -> Result<RowSet> {
    let started = std::time::Instant::now();
    let rows = compose_component(input);
    super::record::component_composed(started.elapsed());
    rows
}
use super::summary_thread::SummaryWorkers;
use super::*;
use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::sync::mpsc::{Sender, channel};

/// How long no commit marks anything before the components the latest
/// marking commit reached are composed: while catch-up still streams a
/// session's statements, composing its component after every batch would
/// compose it again and again only to discard it.
const SETTLE: std::time::Duration = std::time::Duration::from_secs(2);

/// The composition thread's name.
const THREAD: &str = "polylogue-compose";

thread_local! {
    // A lent worker keeps its read connection between components, with
    // the index file it reads (summary folds keep theirs the same way).
    static READ: RefCell<Option<(std::path::PathBuf, Connection)>> = const { RefCell::new(None) };
}

/// The composition thread's handle. Dropping it stops the thread.
pub(super) struct ComposeThread {
    wake: Option<Sender<Option<SyncSender<Result<Round>>>>>,
    stopping: crate::cancellation::Cancellation,
    interrupt: Arc<Mutex<Vec<rusqlite::InterruptHandle>>>,
    handle: Option<JoinHandle<()>>,
}

impl ComposeThread {
    pub(super) fn start(
        files: Arc<IndexFiles>,
        queue: Arc<WriterQueue>,
        stopping: crate::cancellation::Cancellation,
        cache_mib: i64,
    ) -> Result<Self> {
        let (wake, woken) = channel::<Option<SyncSender<Result<Round>>>>();
        let interrupt = Arc::new(Mutex::new(Vec::new()));
        let mut worker = Worker {
            cache_mib,
            files,
            queue,
            stopping: stopping.clone(),
            interrupt: Arc::clone(&interrupt),
            conn: None,
            failed: BTreeMap::new(),
        };
        let handle = polylogue_model::spawn_named(THREAD, move || {
            let mut settling = false;
            let mut cache_warm = false;
            loop {
                // A round that left a component still receiving its
                // statements composes it once no commit has marked
                // anything for SETTLE.
                let (first, quiet) = if settling {
                    match woken.recv_timeout(SETTLE) {
                        Ok(first) => (first, false),
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => (None, true),
                        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                } else if cache_warm {
                    match woken.recv_timeout(super::IDLE_AFTER) {
                        Ok(first) => (first, false),
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                            if let Some(conn) = worker.conn.as_ref() {
                                crate::archive::shrink_memory(conn);
                            }
                            cache_warm = false;
                            continue;
                        }
                        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                } else {
                    match woken.recv() {
                        Ok(first) => (first, false),
                        Err(_) => break,
                    }
                };
                let waiting: Vec<_> = std::iter::once(first)
                    .chain(woken.try_iter())
                    .flatten()
                    .collect();
                if worker.stopping.is_cancelled() {
                    break;
                }
                let result = worker.round(quiet || !waiting.is_empty());
                settling = result.as_ref().is_ok_and(|round| round.settling > 0);
                let gone =
                    matches!(result, Err(StoreError::WriterGone)) || worker.stopping.is_cancelled();
                if let Err(error) = &result
                    && !gone
                {
                    crate::log!(warning, "composition: {error}");
                }
                for reply in waiting {
                    // One cancelled waiter must not prevent answers to the others.
                    reply
                        .send(match &result {
                            Ok(round) => Ok(*round),
                            Err(StoreError::WriterGone) => Err(StoreError::WriterGone),
                            Err(error) => Err(StoreError::Failed(polylogue_model::Failure::new(
                                "composition",
                                error,
                            ))),
                        })
                        .ok();
                }
                if gone {
                    break;
                }
                cache_warm = worker.conn.is_some();
            }
        })?;
        Ok(Self {
            wake: Some(wake),
            stopping,
            interrupt,
            handle: Some(handle),
        })
    }

    /// Asks for a round: a commit left a session marked.
    pub(super) fn wake(&self) {
        if let Some(wake) = &self.wake {
            // The mark is durable and remains pending if the worker has stopped.
            wake.send(None).ok();
        }
    }

    /// Asks for a round that starts after this call, answered when done.
    pub(super) fn round(&self, reply: SyncSender<Result<Round>>) {
        match &self.wake {
            Some(wake) => {
                if let Err(refused) = wake.send(Some(reply))
                    && let Some(reply) = refused.0
                {
                    // Only this requester could consume the refusal after shutdown.
                    reply.send(Err(StoreError::WriterGone)).ok();
                }
            }
            None => {
                // The requester may have exited as part of the same shutdown.
                reply.send(Err(StoreError::WriterGone)).ok();
            }
        }
    }

    pub(super) fn stop(&mut self) {
        self.wake.take();
        self.stopping.cancel();
        for interrupt in self.interrupt.locked().iter() {
            interrupt.interrupt();
        }
        if let Some(handle) = self.handle.take()
            && handle.join().is_err()
        {
            crate::log!(error, "composition worker panicked during execution");
        }
    }
}

impl Drop for ComposeThread {
    fn drop(&mut self) {
        self.stop();
    }
}

/// What one round did: the components it composed, and those it left
/// alone because their composition failed and their marks have not moved.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Round {
    pub composed: usize,
    pub failed: usize,
    /// Components left for a later round because the latest commit that
    /// marked anything marked them.
    pub settling: usize,
}

struct Worker {
    cache_mib: i64,
    files: Arc<IndexFiles>,
    queue: Arc<WriterQueue>,
    stopping: crate::cancellation::Cancellation,
    interrupt: Arc<Mutex<Vec<rusqlite::InterruptHandle>>>,
    conn: Option<Connection>,
    /// Components whose composition failed, with their marks then: tried
    /// again once a mark moves.
    failed: BTreeMap<BTreeSet<String>, BTreeMap<String, Mark>>,
}

/// A component composed on a lent worker, joined before the round ends.
struct Running {
    result: Receiver<Result<RowSet>>,
}

impl Drop for Running {
    fn drop(&mut self) {
        // After a round consumes the result, disconnection signals completion.
        self.result.recv().ok();
    }
}

impl Worker {
    fn open(&mut self) -> Result<()> {
        if self.conn.is_none() {
            let conn = self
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

    /// Composes every marked component and sends each to the writer,
    /// composing in lent workers while it waits for them.
    /// `every`: compose every component, also those still settling.
    fn round(&mut self, every: bool) -> Result<Round> {
        self.open()?;
        let conn = self.conn.take().expect("opened above");
        let result = self.round_on(&conn, every);
        self.conn = Some(conn);
        result
    }

    /// Each component is composed on a snapshot of its own, taken when its
    /// composition starts and released when it ends: the writer's copy of
    /// the index log waits for readers that hold a snapshot for seconds,
    /// and a round over every component of a filling index takes minutes.
    fn round_on(&mut self, conn: &Connection, every: bool) -> Result<Round> {
        let lent = self.queue.summary_workers.locked().clone();
        let mut due = Vec::new();
        let mut still_failed = BTreeSet::new();
        let mut settling = 0;
        {
            let snapshot = conn.unchecked_transaction()?;
            let components = super::session_rows::component::marked_components(&snapshot)?;
            let latest: Option<i64> =
                snapshot.query_row("SELECT max(marked_at) FROM compose_pending", [], |r| {
                    r.get(0)
                })?;
            for names in components {
                let input = ComposeInput::of_names(&snapshot, names)?;
                if !every
                    && input
                        .marks()
                        .values()
                        .any(|mark| Some(mark.marked_at()) == latest)
                {
                    settling += 1;
                    continue;
                }
                if self
                    .failed
                    .get(input.names())
                    .is_some_and(|marks| marks == input.marks())
                {
                    still_failed.insert(input.names().clone());
                    continue;
                }
                due.push((input.names().clone(), input.marks().clone()));
            }
        }
        self.failed.retain(|names, _| still_failed.contains(names));
        let mut round = Round {
            composed: due.len(),
            failed: 0,
            settling,
        };
        let slots = lent.as_ref().map_or(0, |lent| lent.slots);
        let mut in_flight: VecDeque<(BTreeSet<String>, BTreeMap<String, Mark>, Running)> =
            VecDeque::new();
        let mut replies: VecDeque<Receiver<Result<bool>>> = VecDeque::new();
        let mut failed = Vec::new();
        for (names, marks) in due {
            // A pending reply can still own the entire component in the
            // writer queue. Keep only a worker round ahead of the writer.
            while replies.len() >= slots.max(1) {
                if let Some(reply) = replies.pop_front() {
                    reply
                        .recv()
                        .map_err(|std::sync::mpsc::RecvError| StoreError::WriterGone)??;
                }
            }
            self.stopping.check()?;
            if in_flight.len() < slots
                && let Some(lent) = &lent
                && let Some(running) = self.lend(lent, names.clone())
            {
                in_flight.push_back((names, marks, running));
                continue;
            }
            let rows = conn
                .unchecked_transaction()
                .map_err(StoreError::from)
                .and_then(|snapshot| composed(&ComposeInput::of_names(&snapshot, names.clone())?));
            match rows {
                Ok(rows) => replies.push_back(self.send(rows)?),
                Err(error) => failed.push((names, marks, error)),
            }
            if in_flight.len() >= slots
                && let Some((names, marks, running)) = in_flight.pop_front()
            {
                match running.result.recv().unwrap_or_else(|_| {
                    Err(StoreError::internal(
                        "a composition worker ended without a result",
                    ))
                }) {
                    Ok(rows) => replies.push_back(self.send(rows)?),
                    Err(error) => failed.push((names, marks, error)),
                }
            }
        }
        for (names, marks, running) in in_flight.drain(..) {
            match running.result.recv().unwrap_or_else(|_| {
                Err(StoreError::internal(
                    "a composition worker ended without a result",
                ))
            }) {
                Ok(rows) => replies.push_back(self.send(rows)?),
                Err(error) => failed.push((names, marks, error)),
            }
        }
        for (names, marks, error) in failed {
            if self.stopping.is_cancelled() {
                return Err(StoreError::WriterGone);
            }
            crate::log!(
                warning,
                "composition of {} sessions failed; they stay pending: {error}",
                names.len()
            );
            self.failed.insert(names, marks);
        }
        round.failed = self.failed.len();
        for reply in replies {
            reply
                .recv()
                .map_err(|std::sync::mpsc::RecvError| StoreError::WriterGone)??;
        }
        Ok(round)
    }

    /// Hands a composed component to the writer; the reply comes once it
    /// was applied or discarded.
    fn send(&self, rows: RowSet) -> Result<Receiver<Result<bool>>> {
        if self.stopping.is_cancelled() {
            return Err(StoreError::WriterGone);
        }
        let (reply, wait) = sync_channel(1);
        self.queue
            .send(IndexWriterMessage::ComposeWrite(Box::new(rows), reply))?;
        Ok(wait)
    }

    /// Composes the component `names` on a lent worker's own snapshot.
    fn lend(&self, lent: &SummaryWorkers, names: BTreeSet<String>) -> Option<Running> {
        let (done, result) = channel();
        let archive = self.queue.location.clone();
        let path = self.files.path.clone();
        let stop = self.stopping.clone();
        let cache_mib = (self.cache_mib / 2 / lent.slots.max(1) as i64).max(1);
        let job = Box::new(move || {
            let outcome = READ.with(|slot| {
                let mut slot = slot.borrow_mut();
                if slot.as_ref().is_none_or(|(open, _)| *open != path) {
                    let conn = archive.open_index_connection(&path)?;
                    conn.pragma_update(None, "cache_size", -(cache_mib * 1024))?;
                    let stop = stop.clone();
                    conn.progress_handler(10_000, Some(move || stop.is_cancelled()))?;
                    *slot = Some((path, conn));
                }
                stop.check()?;
                let (_, read) = slot.as_ref().expect("opened");
                let snapshot = read.unchecked_transaction()?;
                composed(&ComposeInput::of_names(&snapshot, names)?)
            });
            // The round may have ended early and released its receiver.
            done.send(outcome).ok();
        });
        (lent.submit)(job).then_some(Running { result })
    }
}

#[cfg(any(test, feature = "fixture"))]
impl WriterSender {
    /// Commits this writer's later batches with their composition pending,
    /// as a writer lent workers does, but leaves the marks for a test to
    /// read until [`Self::wait_for_composition`] or the next start.
    pub fn defer_composition_for_test(&self, deferred: bool) {
        self.index
            .composition_deferred
            .store(deferred, std::sync::atomic::Ordering::Relaxed);
    }
}
