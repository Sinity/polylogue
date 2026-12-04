//! The parse pool: N worker threads, limited by bytes in flight, feeding
//! the one writer. A worker reads a job's byte range, hashes and stores or
//! compresses the new bytes, parses, and adds one batch to its group; it
//! hands the writer the group once the group is large enough or a live job
//! is in it. A whole-chain replacement task is different: the worker parses
//! the stored chain end to end into a reading the writer commits as one
//! unit, after the worker's earlier groups. A rollout capture prepares one
//! rollout's bytes and hands them to the writer as a group; its answer is
//! awaited with the groups', off the thread that hands out work, which then
//! plans the rollout's reading. Live appends and
//! captures go before bulk work. One input has at most one job in flight, so
//! its parser state passes from job to job.

use crate::{EngineError, FileCaptureWork, plan::Plan, read};
use polylogue_model::{HasCause as _, Json, LockExt, spawn_named};
use polylogue_sources::OriginSpec;
use polylogue_sources::chain_names::SettleError;
use polylogue_store::parse::ParseSink as _;
use polylogue_store::staging::PreparedBatch;
use polylogue_store::writer::Replacement;
use polylogue_store::writer::WriterSender;
use polylogue_store::{Archive, ReadPool};
use polylogue_store::{Batch, Change, InFlight, InputKey, Observation, ParsePart};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Priority {
    Live,
    Bulk,
}

/// One range of one input to store and parse.
pub struct Job {
    pub path: PathBuf,
    pub origin: &'static OriginSpec,
    pub input: InputKey,
    pub change: Change,
    pub observation: Option<Observation>,
    pub(crate) source_read: Option<crate::source_read::SourceReadContext>,
    pub(crate) capture_followup: bool,
    pub(crate) frozen_file: Option<read::FrozenFile>,
    pub continues: bool,
    /// Where parsing starts: after the last complete record parsed, or 0
    /// when parser state is rebuilt by parsing the input again.
    pub start: u64,
    /// Where new bytes start; `None` when the range is only parsed again.
    pub store_from: Option<u64>,
    pub end: u64,
    /// This range reaches the observed source end, not merely a chunk boundary.
    pub at_end: bool,
    /// This range reaches the end of an input that will not grow (an import,
    /// an export member), so its last line is a record without a newline.
    pub finished: bool,
    /// The input's stored length once this job is written.
    pub length: u64,
    pub parser_state: Option<Json>,
    /// The names of the input's earlier ranges of this pass.
    pub(crate) names: Option<crate::chain_names::CarriedNames>,
    pub parser_chain: Option<i64>,
    /// The bytes are stored and not parsed: parsing waits ([`Plan`]'s
    /// `storing_only`).
    pub(crate) store_only: bool,
    pub priority: Priority,
    /// Where the bytes come from.
    pub source: Bytes,
}

/// Where a job's bytes come from.
#[derive(Clone, Debug, Default)]
pub enum Bytes {
    /// The file at the job's path.
    #[default]
    File,
    /// One complete import, stored before parsing begins.
    Import(Arc<Mutex<read::ImportedBlobReader>>),
    /// What the archive stored for the input: its file changed, moved or
    /// went, or the index is being built again.
    Stored(Arc<polylogue_store::blobs::StoredChain>),
    /// A stored chain not loaded yet: a pass plans every stored input before
    /// it runs any, and a loaded chain holds its extent list in a database
    /// of its own. The worker that runs the chain task loads it, as `Import`
    /// when `decoded` (read forward from the start), else as `Stored`.
    Unloaded {
        chain: i64,
        length: u64,
        decoded: bool,
    },
}

impl Job {
    fn bytes(&self) -> u64 {
        self.end - self.start
    }
}

/// The terminal outcome of one range job.
#[derive(Debug)]
pub enum JobOutcome {
    /// Range completed normally (parsed or stored-only).
    Ok,
    /// Stopped before completing.
    Cancelled(Option<EngineError>),
    /// The chain's committed parse does not stand at this job's start,
    /// or its carried parser state is gone: read from its first byte.
    Restart,
    /// Reading or parsing failed; `recorded` is true when the batch carries
    /// a step that records the parser's failure as the chain's parse state.
    Failed { error: EngineError, recorded: bool },
    /// The writer refused the batch for its bytes' content under this
    /// parser version, so the chain fails until either changes.
    Refused(Option<EngineError>),
    /// The writer failed for a non-content reason (retryable / transient / stale).
    WriteFailed(Option<EngineError>),
}

impl JobOutcome {
    pub fn is_cancelled(&self) -> bool {
        matches!(self, Self::Cancelled(_))
    }

    pub fn is_ok(&self) -> bool {
        matches!(self, Self::Ok)
    }

    pub fn is_restart(&self) -> bool {
        matches!(self, Self::Restart)
    }
}

/// What a finished job tells the loop.
#[derive(Debug)]
pub struct JobResult {
    /// The committed chain the writer returned, never a guess.
    pub chain: Option<i64>,
    pub path: PathBuf,
    pub start: u64,
    pub end: u64,
    /// Offset after the last complete record parsed; the next job of this
    /// input starts here.
    pub parsed_upto: u64,
    pub parser_state: Option<Json>,
    /// The names of the input's ranges through this one, for its next range.
    pub(crate) names: Option<crate::chain_names::CarriedNames>,
    pub(crate) frozen_file: Option<read::FrozenFile>,
    pub(crate) extra_source_read: u64,
    pub(crate) capture: FileCaptureWork,
    native_file: bool,
    /// Bytes the job added to the archive, as the writer reports them.
    pub stored: u64,
    pub outcome: JobOutcome,
}

pub(crate) enum Task {
    Range(Box<Job>, Instant),
    Chain {
        id: u64,
        plan: Box<Plan>,
    },
    /// A rollout's bytes to store; its parse is planned once they are.
    Capture(Box<crate::compressed::RolloutCapture>, Instant),
    /// An export: its file's new bytes stored, then its items parsed and
    /// delivered batch by batch ([`crate::import::exports::run_export`]).
    Export(Box<Plan>),
}

pub(crate) enum FinishedJob {
    Range(Box<JobResult>),
    Chain(Box<ChainDone>),
    Captured(Box<crate::compressed::CapturedRollout>),
    Export(Box<ExportDone>),
}

/// What an export task did: its plan, advanced as far as it got, and the
/// outcome of its parse.
pub(crate) struct ExportDone {
    pub plan: Plan,
    pub outcome: Result<crate::import::exports::ExportRead, EngineError>,
}

pub(crate) struct ChainDone {
    pub id: u64,
    pub plan: Plan,
    pub written: Result<Option<u64>, crate::EngineError>,
    pub bytes_read: u64,
}

pub(crate) struct ChainSettings {
    pub read_memory: u64,
    pub yielding: Arc<std::sync::atomic::AtomicBool>,
}

pub(crate) struct CancelledJobs {
    pub ranges: usize,
    pub chains: Vec<(u64, Plan)>,
    pub captures: Vec<crate::compressed::RolloutCapture>,
    pub exports: Vec<Plan>,
}

impl Task {
    fn bytes(&self) -> u64 {
        match self {
            Self::Range(job, _) => job.bytes(),
            Self::Chain { plan, .. } => plan.size - plan.parse_pos,
            // Stored bytes stream to their staging file; no parsed batch
            // waits on the writer. An export waits for each of its batches
            // to commit, so it holds at most one batch of its own.
            Self::Capture(..) | Self::Export(..) => 0,
        }
    }

    fn priority(&self) -> Priority {
        match self {
            Self::Range(job, _) => job.priority,
            Self::Chain { plan, .. } => plan.priority,
            Self::Capture(capture, _) => capture.priority,
            Self::Export(plan) => plan.priority,
        }
    }
}

struct Queue {
    live: VecDeque<Task>,
    bulk: VecDeque<Task>,
    summaries: VecDeque<polylogue_store::writer::SummaryJob>,
    summaries_running: usize,
    live_streak: usize,
    chains_running: usize,
    in_flight: u64,
    closed: bool,
    /// Workers waiting for a job or handing their last group to the
    /// writer, the most recently idle last.
    idle: Vec<usize>,
}

/// A new job wakes the worker that went idle last. A worker's allocator
/// keeps what its last job freed for its next one; handing consecutive jobs
/// to one worker reuses that memory, where waking the longest-idle worker
/// would leave a job's worth of freed memory with every worker in turn.
pub(crate) struct PoolShared {
    threads: Mutex<WorkerThreads>,
    queue: Mutex<Queue>,
    /// One per worker, so a job wakes the chosen one.
    wake: Vec<Condvar>,
    room: Condvar,
    limit: u64,
    chains_running_limit: usize,
    /// The archive's stop request: once made, workers start no further job.
    stop: polylogue_store::cancellation::Cancellation,
    /// Told when nothing is in flight any more, so the index writer does
    /// not hold its batch open for work that is not coming.
    writer: WriterSender,
}

/// The engine's parse workers and the channel their results arrive on,
/// kept for the engine's lifetime.
pub(crate) struct Workers {
    pub pool: Pool,
    pub done: Receiver<FinishedJob>,
    /// The flag a request sets to make the workers yield.
    pub yielding: Arc<std::sync::atomic::AtomicBool>,
}

pub struct Pool {
    shared: Arc<PoolShared>,
    /// Wakes submitters waiting for room when the stop request is made.
    _stop_wake: polylogue_store::cancellation::CancellationWake,
}

impl Pool {
    pub(crate) fn new(
        workers: usize,
        bytes_in_flight: u64,
        writer: WriterSender,
        blobs: Arc<polylogue_store::blobs::Blobs>,
        archive: polylogue_store::Archive,
        done: Sender<FinishedJob>,
        chains: ChainSettings,
    ) -> Self {
        let workers = workers.max(1);
        let shared = Arc::new(PoolShared {
            threads: Mutex::new(WorkerThreads {
                unstarted: Some(WorkerInputs {
                    archive: archive.clone(),
                    blobs,
                    done,
                    chains,
                }),
                running: None,
            }),
            queue: Mutex::new(Queue {
                live: VecDeque::new(),
                bulk: VecDeque::new(),
                summaries: VecDeque::new(),
                summaries_running: 0,
                live_streak: 0,
                in_flight: 0,
                chains_running: 0,
                closed: false,
                idle: Vec::with_capacity(workers),
            }),
            wake: (0..workers).map(|_| Condvar::new()).collect(),
            room: Condvar::new(),
            limit: bytes_in_flight.max(1),
            chains_running_limit: workers.saturating_sub(1).max(1),
            stop: archive.stop().clone(),
            writer: writer.clone(),
        });
        let available = Arc::downgrade(&shared);
        writer.lend_summary_workers(workers.saturating_sub(1), move |job| {
            available.upgrade().is_some_and(|pool| pool.lend(job))
        });
        let stop_wake = {
            let shared = Arc::downgrade(&shared);
            archive.stop().on_cancel(move || {
                if let Some(shared) = shared.upgrade() {
                    shared.wake_for_stop();
                }
            })
        };
        Self {
            shared,
            _stop_wake: stop_wake,
        }
    }

    /// Whether submitting a job of `bytes` would return without waiting for
    /// bytes in flight to commit. A requested stop also makes submit return
    /// at once, not queued; this does not report that.
    pub fn has_room(&self, bytes: u64) -> bool {
        let q = self.shared.queue.locked();
        q.has_room(bytes, self.shared.limit)
    }

    /// Queues a job. Blocks while the bytes already in flight are at the
    /// limit; a job larger than the limit runs alone. Once a stop is
    /// requested the job is not queued and this returns false: queued bytes
    /// come back only through [`Self::cancel_queued`], so waiting for them
    /// would never end.
    #[must_use]
    pub fn submit(&self, job: Job) -> bool {
        self.submit_task(Task::Range(Box::new(job), Instant::now()))
    }

    #[must_use]
    pub(crate) fn submit_chain(&self, id: u64, plan: Plan) -> bool {
        self.submit_task(Task::Chain {
            id,
            plan: Box::new(plan),
        })
    }

    #[must_use]
    pub(crate) fn submit_export(&self, plan: Plan) -> bool {
        self.submit_task(Task::Export(Box::new(plan)))
    }

    #[must_use]
    pub(crate) fn submit_capture(&self, capture: crate::compressed::RolloutCapture) -> bool {
        self.submit_task(Task::Capture(Box::new(capture), Instant::now()))
    }

    fn submit_task(&self, task: Task) -> bool {
        self.shared.start_workers();
        let bytes = task.bytes();
        let mut q = self.shared.queue.locked();
        loop {
            if self.shared.stop.is_cancelled() {
                return false;
            }
            if q.has_room(bytes, self.shared.limit) {
                break;
            }
            q = self.shared.room.wait(q).expect("pool lock");
        }
        q.in_flight += bytes;
        // The parse of a rollout just captured takes the capture's turn:
        // ranges submitted after the capture began would otherwise go first.
        let followup = matches!(&task, Task::Range(job, _) if job.capture_followup);
        let queue = match task.priority() {
            Priority::Live => &mut q.live,
            Priority::Bulk => &mut q.bulk,
        };
        if followup {
            queue.push_front(task);
        } else {
            queue.push_back(task);
        }
        if let Some(worker) = q.idle.pop() {
            self.shared.wake[worker].notify_one();
        }
        true
    }

    /// Takes back tasks no worker has started. Started tasks finish normally.
    pub(crate) fn cancel_queued(&self) -> CancelledJobs {
        let mut guard = self.shared.queue.locked();
        let q = &mut *guard;
        let tasks: Vec<Task> = q.live.drain(..).chain(q.bulk.drain(..)).collect();
        q.in_flight -= tasks.iter().map(Task::bytes).sum::<u64>();
        drop(guard);
        self.shared.room.notify_all();
        let mut cancelled = CancelledJobs {
            ranges: 0,
            chains: Vec::new(),
            captures: Vec::new(),
            exports: Vec::new(),
        };
        for task in tasks {
            match task {
                Task::Range(..) => cancelled.ranges += 1,
                Task::Chain { id, plan } => cancelled.chains.push((id, *plan)),
                Task::Capture(capture, _) => cancelled.captures.push(*capture),
                Task::Export(plan) => cancelled.exports.push(*plan),
            }
        }
        cancelled
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        let running = {
            let mut threads = self.shared.threads.locked();
            let mut queue = self.shared.queue.locked();
            queue.closed = true;
            queue.summaries.clear();
            threads.unstarted = None;
            threads.running.take()
        };
        for wake in &self.shared.wake {
            wake.notify_all();
        }
        if let Some(running) = running {
            for worker in running.parse {
                let _ = worker.join();
            }
            let _ = running.acknowledgments.join();
        }
    }
}

struct WorkerThreads {
    unstarted: Option<WorkerInputs>,
    running: Option<RunningWorkers>,
}

struct WorkerInputs {
    archive: polylogue_store::Archive,
    blobs: Arc<polylogue_store::blobs::Blobs>,
    done: Sender<FinishedJob>,
    chains: ChainSettings,
}

struct RunningWorkers {
    parse: Vec<JoinHandle<()>>,
    acknowledgments: JoinHandle<()>,
}

impl WorkerInputs {
    fn start(self, shared: &Arc<PoolShared>) -> RunningWorkers {
        let Self {
            archive,
            blobs,
            done,
            chains,
        } = self;
        let (acknowledge, pending) = channel();
        let acknowledged = done;
        let acknowledgments = spawn_named("polylogue-acknowledgments", move || {
            acknowledge_groups(pending, acknowledged)
        })
        .expect("spawn acknowledgment reader");
        let chains = Arc::new(chains);
        let parse = (0..shared.wake.len())
            .map(|i| {
                let shared = Arc::clone(shared);
                let writer = shared.writer.clone();
                let blobs = Arc::clone(&blobs);
                let archive = archive.clone();
                let acknowledge = acknowledge.clone();
                let chains = Arc::clone(&chains);
                spawn_named(format!("polylogue-parse-{i}"), move || {
                    polylogue_store::cancellation::under(archive.stop(), || {
                        work(i, &shared, &writer, &blobs, &archive, &acknowledge, &chains);
                    });
                })
                .expect("spawn a parse worker")
            })
            .collect();
        drop(acknowledge);
        RunningWorkers {
            parse,
            acknowledgments,
        }
    }
}

/// What a worker has finished and not yet handed to the writer: at most the
/// file it just parsed, handed over before its next task.
struct Group {
    waiting: Vec<(Option<PreparedBatch>, JobResult, u64)>,
    /// What is waiting is a live input's.
    live: bool,
}

impl PoolShared {
    /// The pool registers once the daemon is ready, but a settled archive
    /// does not need worker threads or fold connections until actual work.
    fn start_workers(self: &Arc<Self>) {
        let mut threads = self.threads.locked();
        if !self.stop.is_cancelled()
            && let Some(inputs) = threads.unstarted.take()
        {
            threads.running = Some(inputs.start(self));
        }
    }

    fn lend(self: &Arc<Self>, job: polylogue_store::writer::SummaryJob) -> bool {
        self.start_workers();
        let mut q = self.queue.locked();
        if q.closed
            || self.stop.is_cancelled()
            || !q.live.is_empty()
            || !q.bulk.is_empty()
            || q.idle.len() <= 1
            || q.summaries_running + q.summaries.len() >= self.wake.len() - 1
        {
            return false;
        }
        let worker = q.idle.pop().expect("an idle worker to lend");
        q.summaries.push_back(job);
        self.wake[worker].notify_one();
        true
    }

    /// Wakes submitters waiting for room so they see a stop request. Taking
    /// the queue lock first means a submitter that checked the request
    /// before it was made is already waiting.
    fn wake_for_stop(&self) {
        self.queue.locked().summaries.clear();
        self.room.notify_all();
    }
}

/// Gives `bytes` back to the in-flight budget and wakes waiting submitters.
fn release(shared: &PoolShared, bytes: u64) {
    if bytes == 0 {
        return;
    }
    let none_left = {
        let mut queue = shared.queue.locked();
        queue.in_flight -= bytes;
        queue.in_flight == 0
    };
    shared.room.notify_all();
    if none_left {
        shared.writer.nothing_coming();
    }
}

#[allow(clippy::too_many_arguments)]
fn work(
    me: usize,
    shared: &Arc<PoolShared>,
    writer: &WriterSender,
    store: &Arc<polylogue_store::blobs::Blobs>,
    archive: &polylogue_store::Archive,
    acknowledge: &Sender<PendingJob>,
    chains: &ChainSettings,
) {
    let mut group = Group {
        waiting: Vec::new(),
        live: false,
    };
    loop {
        let task = {
            let mut q = shared.queue.locked();
            let mut woken = false;
            loop {
                // After a stop request the queue is left for `cancel_queued`.
                if !shared.stop.is_cancelled()
                    && let Some(task) = q.take(shared.chains_running_limit)
                {
                    q.idle.retain(|&worker| worker != me);
                    break Some(task);
                }
                if !group.waiting.is_empty() {
                    // Nothing waiting: commit the group and hand it on
                    // now rather than hold it. The next job, which may well
                    // be this input's next range once the group commits, is
                    // this worker's; it looks at the queue again after the
                    // hand-over, so a wake sent meanwhile is not needed.
                    q.idle.retain(|&worker| worker != me);
                    q.idle.push(me);
                    break None;
                }
                if q.closed {
                    return;
                }
                if !shared.stop.is_cancelled()
                    && let Some(fold) = q.summaries.pop_front()
                {
                    q.idle.retain(|&worker| worker != me);
                    q.summaries_running += 1;
                    drop(q);
                    fold();
                    q = shared.queue.locked();
                    q.summaries_running -= 1;
                    continue;
                }
                // A worker woken for a job another worker took first goes
                // back as the least recently idle, so the one that ran the
                // last job stays first; a spurious wake leaves it listed.
                q.idle.retain(|&worker| worker != me);
                if woken {
                    q.idle.insert(0, me);
                } else {
                    q.idle.push(me);
                }
                q = shared.wake[me].wait(q).expect("pool lock");
                woken = true;
            }
        };
        let Some(task) = task else {
            if !flush(&mut group, shared, writer, acknowledge) {
                return;
            }
            continue;
        };
        let _doing = match &task {
            Task::Range(job, _) => polylogue_store::activity::doing_on(
                "parsing a file",
                job.path.display().to_string(),
            ),
            Task::Chain { plan, .. } => {
                polylogue_store::activity::doing_on("parsing a chain again", plan.input.id.clone())
            }
            Task::Capture(capture, _) => polylogue_store::activity::doing_on(
                "storing a captured rollout",
                capture.path.display().to_string(),
            ),
            Task::Export(plan) => polylogue_store::activity::doing_on(
                "parsing an export",
                plan.path.display().to_string(),
            ),
        };
        match task {
            Task::Range(job, queued) => {
                let size = job.bytes();
                let live = job.priority == Priority::Live;
                let started = Instant::now();
                let (batch, mut result) = run(*job, archive, store, true, None);
                if result.native_file {
                    result.capture.worker_queue_seconds =
                        started.duration_since(queued).as_secs_f64();
                    result.capture.worker_seconds = started.elapsed().as_secs_f64();
                }
                group.waiting.push((batch, result, size));
                // Each finished file goes to the writer before the next task,
                // so a long parse after it never keeps it unreadable; the
                // store's capture thread merges what waits into one commit,
                // and a live file closes that commit.
                group.live = live;
                if !flush(&mut group, shared, writer, acknowledge) {
                    return;
                }
            }
            Task::Capture(capture, queued) => {
                // Earlier ranges go to the writer before this worker waits on it.
                if !flush(&mut group, shared, writer, acknowledge) {
                    return;
                }
                let started = Instant::now();
                let mut captured = capture.run(archive, store, writer, chains.read_memory);
                captured.capture.worker_queue_seconds =
                    started.duration_since(queued).as_secs_f64();
                if acknowledge
                    .send(PendingJob::Captured(Box::new(captured)))
                    .is_err()
                {
                    return;
                }
            }
            Task::Export(plan) => {
                // Earlier ranges go to the writer before the export's batches.
                if !flush(&mut group, shared, writer, acknowledge) {
                    return;
                }
                let mut plan = *plan;
                let outcome = polylogue_model::caught(|| {
                    crate::import::exports::run_export(&mut plan, archive, store, writer, chains)
                })
                .unwrap_or_else(|panic| Err(polylogue_model::ChainFailure::from(panic).into()));
                if acknowledge
                    .send(PendingJob::Export(Box::new(ExportDone { plan, outcome })))
                    .is_err()
                {
                    return;
                }
            }
            Task::Chain { id, mut plan } => {
                let bytes = plan.size - plan.parse_pos;
                let charge = {
                    let shared = Arc::clone(shared);
                    InFlight::new(move || release(&shared, bytes))
                };
                // Earlier ranges leave this worker before its whole-chain write.
                if !flush(&mut group, shared, writer, acknowledge) {
                    return;
                }
                let mut bytes_read = 0;
                let parsed = polylogue_model::caught(|| {
                    run_chain(
                        &mut plan,
                        archive,
                        store,
                        chains,
                        shared,
                        writer,
                        &mut bytes_read,
                    )
                })
                .unwrap_or_else(|panic| Err(polylogue_model::ChainFailure::from(panic).into()));
                plan.source = Bytes::File;
                if !plan.tracked {
                    plan.parser_state = None;
                }
                // A replacement that is not ended is dropped: nothing of it
                // reaches the index.
                let reply = parsed.and_then(|parsed| {
                    if chains.yielding.load(std::sync::atomic::Ordering::Acquire) {
                        return Ok(None);
                    }
                    let Some((parsed, committed)) = parsed else {
                        return Ok(None);
                    };
                    polylogue_store::timing::time(
                        polylogue_store::timing::PassStage::Store,
                        || Box::new(parsed).end(),
                    )?;
                    Ok(Some(committed))
                });
                drop(charge);
                let sent = acknowledge
                    .send(PendingJob::Chain {
                        id,
                        plan,
                        reply,
                        bytes_read,
                    })
                    .is_ok();
                shared.queue.locked().chains_running -= 1;
                for wake in &shared.wake {
                    wake.notify_one();
                }
                if !sent {
                    return;
                }
            }
        }
    }
}

impl Queue {
    fn has_room(&self, bytes: u64, limit: u64) -> bool {
        // A rollout capture streams to staging and has no in-flight charge.
        // An oversized parse must not block those tasks or the loop submitting them.
        bytes == 0 || self.in_flight == 0 || self.in_flight.saturating_add(bytes) <= limit
    }

    fn take(&mut self, chain_limit: usize) -> Option<Task> {
        let chains_allowed = self.chains_running < chain_limit;
        let eligible = |task: &Task| matches!(task, Task::Range(..)) || chains_allowed;
        let bulk = self.bulk.iter().position(eligible);
        let live = self.live.iter().position(eligible);
        let task = match (bulk, live) {
            (Some(index), _) if self.live_streak >= super::pass::LIVE_BURST => {
                self.live_streak = 0;
                self.bulk.remove(index)
            }
            (bulk, Some(index)) => {
                self.live_streak = if bulk.is_some() {
                    self.live_streak + 1
                } else {
                    0
                };
                self.live.remove(index)
            }
            (Some(index), None) => {
                self.live_streak = 0;
                self.bulk.remove(index)
            }
            (None, None) => None,
        }?;
        if matches!(task, Task::Chain { .. }) {
            self.chains_running += 1;
        }
        Some(task)
    }
}

enum PendingJob {
    Group(PendingGroup),
    Captured(Box<crate::compressed::CapturedRollout>),
    Export(Box<ExportDone>),
    Chain {
        id: u64,
        plan: Box<Plan>,
        reply: Result<Option<Receiver<polylogue_store::Result<u64>>>, EngineError>,
        bytes_read: u64,
    },
}

struct PendingGroup {
    queued_at: Instant,
    results: polylogue_store::Result<
        Receiver<Vec<polylogue_store::Result<polylogue_store::writer::Committed>>>,
    >,
    waiting: Vec<JobResult>,
    queued: Vec<bool>,
}

fn acknowledge_groups(pending: Receiver<PendingJob>, done: Sender<FinishedJob>) {
    for pending in pending {
        let mut group = match pending {
            PendingJob::Group(group) => group,
            PendingJob::Captured(mut captured) => {
                captured.answered();
                if done.send(FinishedJob::Captured(captured)).is_err() {
                    return;
                }
                continue;
            }
            PendingJob::Export(exported) => {
                if done.send(FinishedJob::Export(exported)).is_err() {
                    return;
                }
                continue;
            }
            PendingJob::Chain {
                id,
                plan,
                reply,
                bytes_read,
            } => {
                let written = polylogue_store::fault::check("pool.chain_reply", &plan.input.id)
                    .map_err(EngineError::from)
                    .and(reply)
                    .and_then(|reply| {
                        reply
                            .map(|reply| {
                                reply
                                    .recv()
                                    .map_err(|_| polylogue_store::StoreError::WriterGone)?
                                    .map_err(EngineError::from)
                            })
                            .transpose()
                    });
                if done
                    .send(FinishedJob::Chain(Box::new(ChainDone {
                        id,
                        plan: *plan,
                        written,
                        bytes_read,
                    })))
                    .is_err()
                {
                    return;
                }
                continue;
            }
        };
        let results = group.results.and_then(|rx| {
            rx.recv()
                .map_err(|_| polylogue_store::StoreError::WriterGone)
        });
        match results {
            Ok(results) => {
                let mut results = results.into_iter();
                for (result, queued) in group.waiting.iter_mut().zip(&group.queued) {
                    if *queued {
                        match results.next() {
                            Some(Err(polylogue_store::StoreError::Stopped)) => {
                                if !result.outcome.is_cancelled() {
                                    result.outcome = JobOutcome::WriteFailed(None);
                                }
                                result.stored = 0;
                            }
                            Some(Err(error)) => {
                                let content_refused =
                                    error.cause() == polylogue_model::Cause::Content;
                                result.stored = 0;
                                if let polylogue_store::StoreError::RowsRefused { stored, .. } =
                                    &error
                                {
                                    result.chain = Some(stored.chain);
                                    result.stored = stored.bytes_written;
                                }
                                let err: EngineError = error.into();
                                if result.outcome.is_cancelled() {
                                    result.outcome = JobOutcome::Cancelled(Some(err));
                                } else if content_refused {
                                    result.outcome = JobOutcome::Refused(Some(err));
                                } else {
                                    result.outcome = JobOutcome::WriteFailed(Some(err));
                                }
                            }
                            Some(Ok(committed)) => {
                                result.chain = Some(committed.stored.chain);
                                result.stored = committed.stored.bytes_written;
                            }
                            None => {
                                let err = EngineError::internal("the writer returned no result");
                                if result.outcome.is_cancelled() {
                                    result.outcome = JobOutcome::Cancelled(Some(err));
                                } else {
                                    result.outcome = JobOutcome::WriteFailed(Some(err));
                                }
                                result.stored = 0;
                            }
                        }
                    }
                }
            }
            Err(error) => {
                for result in &mut group.waiting {
                    let err: EngineError =
                        polylogue_store::StoreError::Failed(polylogue_model::Failure::of(&error))
                            .into();
                    if result.outcome.is_cancelled() {
                        if matches!(result.outcome, JobOutcome::Cancelled(None)) {
                            result.outcome = JobOutcome::Cancelled(Some(err));
                        }
                    } else {
                        result.outcome = JobOutcome::WriteFailed(Some(err));
                    }
                    result.stored = 0;
                }
            }
        }
        let write_ack_seconds = group.queued_at.elapsed().as_secs_f64();
        for (mut result, queued) in group.waiting.into_iter().zip(group.queued) {
            if result.native_file && queued {
                result.capture.write_ack_seconds = write_ack_seconds;
            }
            if done.send(FinishedJob::Range(Box::new(result))).is_err() {
                return;
            }
        }
    }
}

/// The writer's answer to parts handed over: one outcome per part, in order.
pub(crate) type Answer = Receiver<Vec<polylogue_store::Result<polylogue_store::writer::Committed>>>;

/// Hands prepared parts to the index writer: the one place parsed parts
/// leave the engine, for range jobs and export deliveries alike. Each call is
/// one capture group today; the batched write path (layout/WRITE-PATH.md)
/// makes the writer form its batches from what arrives here, so callers
/// keep only their own ordering: a range group is answered asynchronously,
/// an export waits for each delivery batch before the next.
pub(crate) fn hand_over(
    writer: &WriterSender,
    parts: Vec<PreparedBatch>,
    waits: polylogue_store::writer::Waits,
) -> polylogue_store::Result<Answer> {
    writer.enqueue_group(parts, waits)
}

/// Hands a live input's parts over: the writer stores them next rather than
/// in the commit it is forming.
fn hand_over_live(
    writer: &WriterSender,
    parts: Vec<PreparedBatch>,
) -> polylogue_store::Result<Answer> {
    writer.enqueue_live_group(parts)
}

/// A job's bytes count against the pool until the writer has stored them.
fn flush(
    group: &mut Group,
    shared: &Arc<PoolShared>,
    writer: &WriterSender,
    acknowledge: &Sender<PendingJob>,
) -> bool {
    if group.waiting.is_empty() {
        return true;
    }
    let mut waiting = std::mem::take(&mut group.waiting);
    let queued: Vec<bool> = waiting
        .iter()
        .map(|(batch, _, _)| batch.is_some())
        .collect();
    let mut batches = Vec::new();
    for (batch, _, size) in &mut waiting {
        if let Some(mut batch) = batch.take() {
            let shared = Arc::clone(shared);
            let bytes = *size;
            batch.batch.release = InFlight::new(move || release(&shared, bytes));
            batches.push(batch);
        } else {
            release(shared, *size);
        }
    }
    let queued_at = Instant::now();
    let results = if std::mem::take(&mut group.live) {
        hand_over_live(writer, batches)
    } else {
        hand_over(writer, batches, polylogue_store::writer::Waits::Nobody)
    };
    let waiting = waiting.into_iter().map(|(_, result, _)| result).collect();
    acknowledge
        .send(PendingJob::Group(PendingGroup {
            queued_at,
            results,
            waiting,
            queued,
        }))
        .is_ok()
}

/// Answers once a replacement's transaction committed, with the messages
/// it wrote.
type ReplacementCommitted = Receiver<polylogue_store::Result<u64>>;

/// Parses a stored chain end to end into a parse staged for one
/// replacement transaction. Decoded bytes stay with the parse, counted
/// against the pool's bytes in flight.
fn run_chain(
    plan: &mut Plan,
    archive: &Archive,
    blobs: &Arc<polylogue_store::blobs::Blobs>,
    settings: &ChainSettings,
    shared: &Arc<PoolShared>,
    writer: &WriterSender,
    bytes_read: &mut u64,
) -> Result<Option<(Replacement, ReplacementCommitted)>, EngineError> {
    let polylogue_store::Change::Reparse { chain } = plan.change else {
        return Err(EngineError::internal("a replacement needs a stored chain"));
    };
    let (mut parsed, committed) = Replacement::of(writer, plan.input.clone(), chain, plan.size)?;
    let read = read_chain(
        plan,
        archive,
        blobs,
        settings,
        bytes_read,
        &mut parsed,
        |parsed, batch, _parts| {
            keep_decoded(parsed, shared, batch);
            Ok(())
        },
    )?;
    Ok(read.then_some((parsed, committed)))
}

/// Parses a stored chain end to end into `sink`, step by step; decoded
/// bytes go to `keep` before the steps that name them. False when the read
/// yields to a request before the chain's end.
pub(crate) fn read_chain<S: polylogue_store::parse::ParseSink>(
    plan: &mut Plan,
    archive: &Archive,
    blobs: &Arc<polylogue_store::blobs::Blobs>,
    settings: &ChainSettings,
    bytes_read: &mut u64,
    sink: &mut S,
    mut keep: impl FnMut(&mut S, PreparedBatch, &[ParsePart]) -> polylogue_store::Result<()>,
) -> Result<bool, EngineError> {
    if let Some(reason) = crate::compressed::rollout_refusal(&plan.input) {
        return Err(polylogue_model::ChainFailure::refused(reason).into());
    }
    let stop = archive.stop();
    let yielding = &settings.yielding;
    if yielding.load(std::sync::atomic::Ordering::Acquire) {
        return Ok(false);
    }
    if let Bytes::Unloaded {
        chain,
        length,
        decoded,
    } = plan.source
    {
        let reads = ReadPool::with_budget(archive, 1, settings.read_memory)?;
        let stored = reads
            .reader()?
            .stored_chain(&plan.input.id, chain, length)?;
        plan.source = if decoded {
            Bytes::Import(Arc::new(Mutex::new(read::ImportedBlobReader::from_chain(
                stored,
                Arc::clone(blobs),
            ))))
        } else {
            Bytes::Stored(Arc::new(stored))
        };
    }
    polylogue_store::fault::check("reparse.prepare", &plan.input.id)?;
    if let Some(polylogue_sources::Parse::Export(mut parser)) = (plan.origin.open)(&plan.path) {
        let read = crate::import::exports::parse_export(plan, &mut *parser, blobs, |mut item| {
            // A parse commits whole, so a yield drops what was
            // prepared; the export's own loop observes the stop.
            if yielding.load(std::sync::atomic::Ordering::Acquire) {
                return Err(EngineError::Stopped);
            }
            let mut decoded = Vec::new();
            let mut files = Vec::new();
            for blob in std::mem::take(&mut item.output.blobs) {
                let (new, file) = archive.prepare_blob(&blob.bytes)?;
                if new.hash != blob.hash || new.size != blob.size {
                    return Err(polylogue_model::ChainFailure::bytes_differ().into());
                }
                decoded.push(new);
                files.extend(file);
            }
            let (step, cursor) = item.into_parse(plan, blobs)?;
            let mut batch = crate::plan::batch(plan.input.clone(), plan.change.clone(), plan.size);
            batch.blobs = decoded;
            keep(
                sink,
                PreparedBatch { batch, files },
                std::slice::from_ref(&step),
            )?;
            polylogue_store::timing::time(polylogue_store::timing::PassStage::Store, || {
                sink.part(step)
            })?;
            Ok(cursor)
        });
        let read = match read {
            Err(EngineError::Stopped)
                if !stop.is_cancelled() && yielding.load(std::sync::atomic::Ordering::Acquire) =>
            {
                return Ok(false);
            }
            result => result?,
        };
        *bytes_read += read.bytes_read;
        if read.complete {
            plan.parse_pos = plan.size;
        } else {
            plan.failed = true;
            plan.failure_recorded = true;
        }
    } else {
        let mut names = None;
        while !plan.finished() {
            if yielding.load(std::sync::atomic::Ordering::Acquire) {
                return Ok(false);
            }
            stop.check()?;
            let job = plan.next_job();
            if names.is_none() {
                names = crate::chain_names::open(
                    archive,
                    &plan.input.id,
                    plan.parser_chain,
                    &plan.origin.parse_version(),
                    job.start,
                )?;
            }
            let bytes = job.end - job.start;
            *bytes_read += bytes;
            let (batch, done) = run(job, archive, blobs, false, names.as_mut());
            match done.outcome {
                JobOutcome::Cancelled(_) => return Err(EngineError::Stopped),
                JobOutcome::Restart => {
                    // Nothing was staged yet: the parse starts again at byte 0.
                    names = None;
                    plan.apply(done, true);
                    continue;
                }
                JobOutcome::Failed { error, .. } => return Err(error),
                JobOutcome::Refused(Some(error)) | JobOutcome::WriteFailed(Some(error)) => {
                    return Err(error);
                }
                JobOutcome::Refused(None) | JobOutcome::WriteFailed(None) => {
                    return Err(EngineError::Stopped);
                }
                JobOutcome::Ok => {}
            }
            let Some(mut batch) = batch else {
                return Err(EngineError::internal("a replacement returned no rows"));
            };
            let steps = std::mem::take(&mut batch.batch.parse);
            keep(sink, batch, &steps)?;
            for step in steps {
                polylogue_store::timing::time(polylogue_store::timing::PassStage::Store, || {
                    sink.part(step)
                })?;
            }
            plan.apply(done, true);
        }
    }
    Ok(true)
}

fn keep_decoded(parsed: &mut Replacement, shared: &Arc<PoolShared>, mut batch: PreparedBatch) {
    if !batch.batch.blobs.is_empty() {
        // Decoded payloads are files; only their batch and chunk descriptors stay in memory.
        let bytes = (std::mem::size_of::<PreparedBatch>()
            + batch.batch.input.id.capacity()
            + batch.batch.input.format.capacity()
            + batch.batch.blobs.capacity() * std::mem::size_of::<polylogue_store::NewBlob>()
            + batch
                .batch
                .blobs
                .iter()
                .map(|blob| blob.chunks.capacity() * std::mem::size_of::<polylogue_store::Chunk>())
                .sum::<usize>()
            + batch.files.capacity()
                * std::mem::size_of::<polylogue_store::staging::PreparedBytes>())
            as u64;
        shared.queue.locked().in_flight += bytes;
        let shared = Arc::clone(shared);
        batch.batch.release = InFlight::new(move || release(&shared, bytes));
        parsed.decoded(batch);
    }
}

/// A job whose chain's bytes cannot be read: the failure is its error, and
/// its one step records it as the chain's parse state.
fn failed(
    out: &mut JobResult,
    job: &Job,
    prepare: bool,
    failure: polylogue_model::ChainFailure,
) -> Vec<ParsePart> {
    let step = failed_step(job, failure.clone(), prepare);
    out.outcome = JobOutcome::Failed {
        error: failure.into(),
        recorded: true,
    };
    vec![step]
}

/// The record of a parse that failed: no rows, and the chain's cursor stays
/// where this parse began.
fn failed_step(job: &Job, failure: polylogue_model::ChainFailure, prepare: bool) -> ParsePart {
    let mut failed = ParsePart::failed(job.start..job.start, failure);
    failed.reset = false;
    failed.parse_version = job.origin.parse_version();
    if prepare {
        failed.prepare();
    }
    failed
}

fn native_range(
    job: &Job,
    expected: Option<polylogue_store::FileFacts>,
    archive: &Archive,
    store: &Arc<polylogue_store::blobs::Blobs>,
    done: &mut JobResult,
) -> Result<(Vec<u8>, polylogue_store::source_read::FileSnapshot), EngineError> {
    if let Some(file) = &job.frozen_file {
        return Ok((file.read(job.start, job.end)?, file.observed.clone()));
    }
    let first =
        read::read_source_range(&job.path, job.start, job.end, expected).map_err(EngineError::from);
    match (first, expected) {
        (Err(error), Some(facts)) if error.source_changed() => {
            let committed = job.store_from.unwrap_or(job.length);
            let loaded = || {
                let chain = job.parser_chain.ok_or_else(|| {
                    std::io::Error::other(polylogue_store::StoreError::invalid(
                        "a continued range has no committed chain",
                    ))
                })?;
                let reads =
                    ReadPool::with_budget(archive, 1, 4 << 20).map_err(std::io::Error::other)?;
                let reader = reads.reader().map_err(std::io::Error::other)?;
                let chain = reader
                    .stored_chain(&job.input.id, chain, committed)
                    .map_err(std::io::Error::other)?;
                Ok(chain.reader(Arc::clone(store)))
            };
            if committed > 0 && job.parser_chain.is_none() {
                return Err(error);
            }
            match read::read_after_growth(
                &job.path,
                facts,
                job.start..job.end,
                committed,
                loaded,
                &archive.staging_dir(),
                &mut done.capture,
            )? {
                Some(range) => {
                    done.extra_source_read += range.data.len() as u64;
                    done.frozen_file = range.snapshot;
                    Ok((range.data, range.observed))
                }
                None => Err(error),
            }
        }
        (first, _) => first,
    }
}

/// Reads, stores and parses one job. The archive's stop request ends it
/// between steps and inside each read; a stopped job keeps only the original
/// bytes it already prepared and makes no parser progress.
/// `names` settles the chain-local names of a run of jobs over one chain;
/// a job on its own (`None`) settles against the chain's committed rows.
pub(crate) fn run(
    mut job: Job,
    archive: &polylogue_store::Archive,
    store: &Arc<polylogue_store::blobs::Blobs>,
    prepare: bool,
    names: Option<&mut crate::chain_names::Names>,
) -> (Option<PreparedBatch>, JobResult) {
    let stop = archive.stop();
    use polylogue_store::timing::{PassStage, add, time};
    let mut out = JobResult {
        chain: None,
        path: job.path.clone(),
        start: job.start,
        end: job.end,
        parsed_upto: job.start,
        parser_state: job.parser_state.take(),
        names: None,
        frozen_file: None,
        extra_source_read: 0,
        capture: FileCaptureWork::default(),
        native_file: job.source_read.is_some() || job.capture_followup,
        stored: 0,
        outcome: JobOutcome::Ok,
    };
    if stop.is_cancelled() {
        out.outcome = JobOutcome::Cancelled(None);
        return (None, out);
    }
    let started = std::time::Instant::now();
    let mut file_snapshot = None;
    let read: Result<_, EngineError> = match &job.source {
        Bytes::Import(source) => source
            .locked()
            .read_range(job.start, job.end)
            .map_err(EngineError::from),
        Bytes::Stored(chain) => chain
            .read_range(store.as_ref(), job.start, job.end)
            .map_err(EngineError::from),
        Bytes::File => match &job.source_read {
            Some(context) => native_range(&job, context.facts, archive, store, &mut out).map(
                |(bytes, observed)| {
                    file_snapshot = Some(observed);
                    bytes
                },
            ),
            None => read::read_range(&job.path, job.start, job.end).map_err(EngineError::from),
        },
        Bytes::Unloaded { .. } => Err(EngineError::internal(
            "stored bytes were not loaded before their job",
        )),
    };
    let elapsed = started.elapsed();
    add(PassStage::Read, elapsed);
    if out.native_file {
        out.capture.range_read_seconds =
            (elapsed.as_secs_f64() - out.capture.prefix_seconds).max(0.0);
    }
    let bytes = match read {
        Ok(b) => b,
        Err(e) => {
            if e.cause() == polylogue_model::Cause::Stopping {
                out.outcome = JobOutcome::Cancelled(None);
                return (None, out);
            }
            out.outcome = JobOutcome::Failed {
                error: e,
                recorded: false,
            };
            return (None, out);
        }
    };
    let mut files = Vec::new();
    // A document its source saves whole is stored as content-defined chunks,
    // so a revision that changes one place stores only the chunks around it.
    let rewritten_whole = job.store_from == Some(0)
        && !job.continues
        && matches!(job.change, Change::First | Change::Rewritten)
        && !job.input.route.is_imported()
        && crate::plan::whole(job.origin, &job.path);
    let new_blob = match job.store_from {
        Some(from) => match time(PassStage::Store, || {
            let new = &bytes[(from - job.start) as usize..];
            if rewritten_whole {
                archive.prepare_chunked(new)
            } else {
                archive
                    .prepare_blob(new)
                    .map(|(blob, file)| (blob, file.into_iter().collect()))
            }
        }) {
            Ok((p, prepared)) => {
                files.extend(prepared);
                out.stored = p.size;
                Some(p)
            }
            Err(e) => {
                out.outcome = JobOutcome::Failed {
                    error: e.into(),
                    recorded: false,
                };
                return (None, out);
            }
        },
        None => None,
    };
    let source_read = new_blob
        .as_ref()
        .zip(job.source_read.as_ref())
        .map(|(blob, context)| {
            let range = polylogue_store::source_read::RawRange {
                start: job.store_from.expect("new body has a source interval"),
                end: job.store_from.expect("new body has a source interval") + blob.size,
            };
            let mut record = match &file_snapshot {
                Some(observed) => context.finish_file(
                    range,
                    blob.hash,
                    job.input.clone(),
                    observed.clone(),
                    polylogue_store::source_read::RawStreamRole::ProviderBytes,
                    polylogue_store::source_read::RawRange {
                        // The earlier prefix belongs to its confirmed input;
                        // this file snapshot holds the newly read tail.
                        start: match job.change {
                            Change::Appended { from } => from,
                            _ => 0,
                        },
                        end: context.facts.map_or(observed.size, |facts| facts.size),
                    },
                ),
                None => context.finish(range, blob.hash),
            };
            record.chunks = blob.chunks.clone();
            record
        });
    if stop.is_cancelled() {
        out.outcome = JobOutcome::Cancelled(None);
    }
    let parsed = job.origin.support == polylogue_sources::Support::Parsed;
    let mut own_names = job.names.take().map(|carried| carried.0);
    let names = match names {
        Some(names) => Some(names),
        None if out.outcome.is_cancelled() || job.store_only || !parsed => None,
        None if own_names.is_some() => own_names.as_mut(),
        None => match crate::chain_names::open(
            archive,
            &job.input.id,
            job.parser_chain.or(match job.change {
                Change::Reparse { chain } => Some(chain),
                _ => None,
            }),
            &job.origin.parse_version(),
            job.start,
        ) {
            Ok(names) => {
                own_names = names;
                own_names.as_mut()
            }
            Err(polylogue_store::StoreError::Stopped) => {
                out.outcome = JobOutcome::Cancelled(None);
                None
            }
            Err(error) => {
                out.outcome = JobOutcome::Failed {
                    error: error.into(),
                    recorded: false,
                };
                return (None, out);
            }
        },
    };
    if parsed
        && !out.outcome.is_cancelled()
        && !job.store_only
        && (names.is_none() || job.start > 0 && out.parser_state.is_none())
    {
        out.outcome = JobOutcome::Restart;
    }
    let mut names = names;
    let mut extra = Vec::new();
    let parser = (job.origin.open)(&job.path).or_else(|| {
        job.origin
            .is_row_dump(&job.path)
            .then(polylogue_sources::row_dump::open)
    });
    let mut parse = parser
        .map(|parser| {
            if out.outcome.is_cancelled() || stop.is_cancelled() && out.outcome.is_ok() {
                out.outcome = JobOutcome::Cancelled(None);
                return Vec::new();
            }
            if parsed && (job.store_only || out.outcome.is_restart()) {
                return Vec::new();
            }
            // A parser that panics loses only its own input: the panic
            // becomes this input's failure, and every other input is parsed.
            let step = polylogue_model::caught(|| {
                polylogue_store::fault::check("parse", &job.path.to_string_lossy())?;
                let started = Instant::now();
                let steps =
                    parser.steps(out.parser_state.as_ref(), &bytes, job.start, job.finished);
                let elapsed = started.elapsed();
                add(PassStage::Parse, elapsed);
                if out.native_file {
                    out.capture.parse_seconds += elapsed.as_secs_f64();
                }
                Ok(steps.map_err(polylogue_model::ChainFailure::from))
            });
            let step = match step {
                Ok(Ok(step)) => step,
                // An injected failure stands for a step that could not
                // complete, never for the bytes: the position stays behind
                // and the chain is read again.
                Ok(Err(error)) => {
                    let error: polylogue_store::StoreError = error;
                    out.outcome = JobOutcome::Failed {
                        error: error.into(),
                        recorded: false,
                    };
                    out.parser_state = None;
                    return Vec::new();
                }
                Err(panic) => Err(panic.into()),
            };
            match step {
                Ok((steps, parser_state)) => {
                    out.parser_state = Some(parser_state);
                    let mut parsed = Vec::new();
                    for mut step in steps {
                        if stop.is_cancelled() && out.outcome.is_ok() {
                            out.outcome = JobOutcome::Cancelled(None);
                            return Vec::new();
                        }
                        if step.consumed == step.start && !job.at_end {
                            continue;
                        }
                        for blob in std::mem::take(&mut step.output.blobs) {
                            match time(PassStage::Store, || archive.prepare_blob(&blob.bytes)) {
                                Ok((p, file)) => {
                                    if p.hash != blob.hash || p.size != blob.size {
                                        return failed(
                                            &mut out,
                                            &job,
                                            prepare,
                                            polylogue_model::ChainFailure::bytes_differ(),
                                        );
                                    }
                                    files.extend(file);
                                    extra.push(p);
                                }
                                Err(e) => {
                                    // The step would cite a blob the batch does
                                    // not carry; the bytes stay unparsed, the
                                    // position stays behind, and the parser state
                                    // that read past it is dropped.
                                    out.outcome = JobOutcome::Failed {
                                        error: e.into(),
                                        recorded: false,
                                    };
                                    out.parser_state = None;
                                    return Vec::new();
                                }
                            }
                        }
                        out.parsed_upto = job.start + step.consumed;
                        // Names that belong to the chain are settled from its
                        // rows; a frame restating whole conversations starts
                        // from none.
                        let settled = match (&mut names, step.repeats_whole_conversations) {
                            (Some(names), false) => names.settle(&mut step.output),
                            _ => polylogue_sources::chain_names::settle(
                                &mut step.output,
                                &mut polylogue_sources::chain_names::NoEarlierRows,
                            )
                            .map(|_| ())
                            .map_err(|error| SettleError::Content(error.problem())),
                        };
                        match settled {
                            Ok(()) => {}
                            Err(SettleError::Content(problem)) => {
                                return failed(
                                    &mut out,
                                    &job,
                                    prepare,
                                    polylogue_model::ChainFailure::malformed(problem),
                                );
                            }
                            // The chain's earlier rows could not be read: the
                            // bytes stay unparsed and are read again.
                            Err(SettleError::Lookup(error)) => {
                                out.outcome = JobOutcome::Failed {
                                    error: error.into(),
                                    recorded: false,
                                };
                                out.parser_state = None;
                                return Vec::new();
                            }
                        }
                        let mut p = ParsePart::new(
                            step.output,
                            step.counts,
                            job.start + step.start..job.start + step.consumed,
                            job.at_end,
                        );
                        p.order_from = parser.is_document().then_some(0);
                        p.repeats_whole_conversations = step.repeats_whole_conversations;
                        if job.origin.is_row_dump(&job.path) {
                            let start = step.start as usize;
                            let end = step.consumed as usize;
                            if let Err(error) = p.compare_records(&bytes[start..end]) {
                                return failed(
                                    &mut out,
                                    &job,
                                    prepare,
                                    polylogue_model::ChainFailure::malformed(error.to_string()),
                                );
                            }
                        }
                        // Packing for the writer is store work, not parsing.
                        let packed = std::time::Instant::now();
                        p.parse_version = job.origin.parse_version();
                        if prepare {
                            p.prepare();
                        }
                        add(PassStage::Store, packed.elapsed());
                        parsed.push(p);
                    }
                    if let Some(last) = parsed.last_mut() {
                        // A finished input never grows, so nothing continues it.
                        if !job.finished {
                            last.resume = Some(polylogue_model::chain::ParserState(
                                out.parser_state.clone().filter(|state| !state.is_null()),
                            ));
                        }
                    }
                    parsed
                }
                Err(failure) => failed(&mut out, &job, prepare, failure),
            }
        })
        .unwrap_or_else(|| {
            out.parsed_upto = job.end;
            out.parser_state = None;
            if !crate::has_parse(job.origin)
                || job.origin.support != polylogue_sources::Support::NoParser
            {
                return Vec::new();
            }
            // A row-dump origin's file that is not a row dump: its bytes
            // are kept, and its parse holds no records.
            let mut step = ParsePart::new(
                Default::default(),
                Default::default(),
                job.start..job.end,
                job.at_end,
            );
            step.parse_version = job.origin.parse_version();
            if prepare {
                step.prepare();
            }
            vec![step]
        });
    if !out.outcome.is_cancelled()
        && let Bytes::Import(source) = &job.source
    {
        let upto = if job.origin.support != polylogue_sources::Support::Kept {
            out.parsed_upto
        } else {
            job.end
        };
        source.locked().consume(upto);
    }
    if out.outcome.is_cancelled() {
        parse.clear();
        out.parsed_upto = job.start;
        out.parser_state = None;
        if new_blob.is_none() && extra.is_empty() {
            return (None, out);
        }
    }
    // The input's next range of this pass settles its names against these.
    if out.outcome.is_ok() && !job.store_only {
        out.names = own_names.map(crate::chain_names::CarriedNames);
    }
    let batch = Batch {
        input: job.input,
        change: job.change,
        observation: job.observation,
        continues: job.continues,
        new_blob,
        blobs: extra,
        length: job.length,
        parse,
        capture_read: source_read,
        release: InFlight::default(),
    };
    (Some(PreparedBatch { batch, files }), out)
}
