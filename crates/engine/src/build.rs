//! An index rebuild (docs/architecture.md, one path): every stored chain is
//! read at the length the archive holds when it is planned, by as many
//! workers as the engine parses with. Each worker writes
//! whole chains' parses into sorted files of its own
//! ([`polylogue_store::index::rebuild::RebuildWorker`]); the rebuild then
//! runs its remaining stages on a thread of its own and installs the file
//! ([`polylogue_store::index::rebuild::Rebuild::finish`]). Requests are
//! answered while it runs: the loop thread takes them between handing
//! chains to the workers and while it waits on the rebuild. The index writer
//! never writes the rebuild's file: it writes the installed index, when there
//! is a current one, and refuses index writes otherwise. Incremental updates
//! bring the installed rebuild forward from the archive position it covers.
use crate::plan::Plan;
use crate::{Engine, EngineError, LoopMsg, Pass, has_reading, pool};
use crossbeam_channel::{Receiver, Select, Sender, TryRecvError, TrySendError};
use polylogue_model::{Cause, Caused as _, LockExt as _};
use polylogue_store::archive::build_progress::{CountUnit, RebuildMeasurements, StepCount};
use polylogue_store::cancellation::{Cancellation, CancellationWake};
use polylogue_store::index::rebuild::{
    LocalFileScan, ParseCheckpoints, ParseGroup, Rebuild, RebuildStage, StageRecord,
};
use polylogue_store::parse::{ParsePart, ParseSink as _};
use polylogue_store::{Change, InputKey};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// Inputs whose chains are planned per page.
pub(crate) const PLANNED_INPUTS: usize = 256;

/// The memory one input byte takes while its range is parsed: a parsed
/// range holds about ten times its bytes.
const PREPARED_PER_INPUT_BYTE: u64 = 10;

/// A chain's rows in its worker's scratch index, held in memory until the
/// chain ends, take about a sixth of its bytes: the reading tables of an
/// index built from the reproduction archive hold 1.7 GB of rows and keys
/// for 11.5 GB of chains.
const SCRATCH_DIVISOR: u64 = 6;

/// Seal a group between chains once either bound is reached. One chain may
/// be larger than the group target and still has one whole outcome.
const GROUP_BYTES: u64 = 256 << 20;
const GROUP_CHAINS: usize = 512;

/// The memory the prepared readings in flight may take at once. A
/// worker reads a chain one range at a time, so a chain holds at most a
/// range's share; a worker waits before it starts a chain until that share
/// fits, and a chain whose share is the whole allowance runs alone.
pub(crate) struct Admission {
    held: Mutex<u64>,
    room: Condvar,
    limit: u64,
}

pub(crate) struct Admitted<'a> {
    admission: &'a Admission,
    bytes: u64,
}

impl Admission {
    fn new(limit: u64) -> Arc<Self> {
        Arc::new(Self {
            held: Mutex::new(0),
            room: Condvar::new(),
            limit: limit.max(1),
        })
    }

    fn wake_on_stop(self: &Arc<Self>, stop: &Cancellation) -> CancellationWake {
        let admission = Arc::clone(self);
        stop.on_cancel(move || {
            let _held = admission.held.locked();
            admission.room.notify_all();
        })
    }

    /// Waits until `bytes` fit beside what is held, or until `stop`.
    fn admit(&self, bytes: u64, stop: &Cancellation) -> Result<Admitted<'_>, EngineError> {
        let bytes = bytes.clamp(1, self.limit);
        let mut held = self.held.locked();
        while bytes > self.limit - *held {
            if stop.is_cancelled() {
                return Err(EngineError::Stopped);
            }
            held = polylogue_model::unpoisoned(self.room.wait(held));
        }
        if stop.is_cancelled() {
            return Err(EngineError::Stopped);
        }
        *held += bytes;
        Ok(Admitted {
            admission: self,
            bytes,
        })
    }

    #[cfg(test)]
    pub(crate) fn held(&self) -> u64 {
        *self.held.lock().unwrap()
    }
}

impl Drop for Admitted<'_> {
    fn drop(&mut self) {
        *self.admission.held.locked() -= self.bytes;
        self.admission.room.notify_all();
    }
}

type ReadingPlan = (Plan, Option<LocalFileScan>);

/// Plans that can use one complete parse. A single plan reads independently.
type ReadingPlans = Vec<ReadingPlan>;

/// What the workers share while they prepare runs.
struct Prepare {
    measurements: Arc<RebuildMeasurements>,
    archive: polylogue_store::Archive,
    blobs: Arc<polylogue_store::blobs::Blobs>,
    writer: polylogue_store::WriterSender,
    /// Its flag ends the build's reads when the build is abandoned.
    settings: pool::ChainSettings,
    admission: Arc<Admission>,
    stop: Cancellation,
    /// The most input bytes one range of a chain reads.
    chunk: u64,
    plans: Receiver<ReadingPlans>,
    checkpoints: ParseCheckpoints,
    /// Each worker's own memory: its sort buffer and scratch cache.
    worker_memory: usize,
    chains: AtomicU64,
    chains_read: AtomicU64,
    bytes: AtomicU64,
    bytes_read: AtomicU64,
    /// Bytes the parser read, summed over every chain.
    parsed: AtomicU64,
    reused_chains: AtomicU64,
    reused_bytes: AtomicU64,
    equivalent_bytes: AtomicU64,
    /// Chains whose bytes cannot be read under their reading version:
    /// recorded as their failed parse state once the index is installed.
    failed: Mutex<Vec<(Plan, polylogue_model::ChainFailure)>>,
    /// Chains left out for a failure that is not their bytes' (a busy
    /// database, a bug): reported, and read again after the install.
    left_out: Mutex<Vec<polylogue_model::Failure>>,
}

impl Prepare {
    fn abandoned(&self) -> bool {
        self.settings.yielding.load(Ordering::Acquire) || self.archive.stop().is_cancelled()
    }

    fn progress(&self) {
        self.archive.record_build_progress(
            self.chains.load(Ordering::Relaxed),
            self.chains_read.load(Ordering::Relaxed),
        );
        let (bytes, bytes_read) = (
            self.bytes.load(Ordering::Relaxed),
            self.bytes_read.load(Ordering::Relaxed),
        );
        self.archive.record_build_bytes(bytes, bytes_read);
        self.archive.record_build_count(
            RebuildStage::Parsing.name(),
            StepCount {
                done: bytes_read,
                total: Some(bytes),
                unit: CountUnit::Bytes,
            },
        );
    }

    /// One worker. A worker that fails, or a build abandoned, takes the
    /// remaining chains off the queue unread, so the planner never waits.
    fn work(&self) -> Result<(), EngineError> {
        let worked = polylogue_model::caught(|| self.work_until_done())
            .unwrap_or_else(|panic| Err(EngineError::internal(panic)));
        while self.plans.recv().is_ok() {}
        worked
    }

    /// Keeps a chain's failure: its bytes' own is recorded on the chain, a
    /// failure the machine or a stop causes ends the build, and any other
    /// leaves the chain out to be read again after the install.
    fn chain_failed(&self, plan: Plan, error: EngineError) -> Result<(), EngineError> {
        let subject = plan.path.display().to_string();
        match error {
            EngineError::Chain(failure) => self.failed.locked().push((plan, failure)),
            error => match error.cause() {
                Cause::Stopping | Cause::Environment => return Err(error),
                Cause::Transient
                | Cause::Bug
                | Cause::StoredData
                | Cause::Request
                | Cause::Content => self
                    .left_out
                    .locked()
                    .push(polylogue_model::Failure::new(subject, &error).doing("build")),
            },
        }
        Ok(())
    }

    /// Takes chains until none is left, reading each into the worker's
    /// stream.
    fn work_until_done(&self) -> Result<(), EngineError> {
        let mut group: Option<ParseGroup> = None;
        let (mut group_bytes, mut group_chains) = (0_u64, 0_usize);
        while let Ok(plans) = self.plans.recv() {
            let length = plans[0].0.size;
            let retain_parts = plans.len() > 1;
            let part_memory = length.min(self.chunk) * PREPARED_PER_INPUT_BYTE;
            let _admitted = self.admission.admit(
                part_memory + length / SCRATCH_DIVISOR + if retain_parts { part_memory } else { 0 },
                &self.stop,
            )?;
            let mut equivalent = None;
            for (mut plan, local_files) in plans {
                if self.abandoned() {
                    return Err(EngineError::Stopped);
                }
                let Change::Reparse { chain } = plan.change else {
                    continue;
                };
                let input = plan.input.clone();
                let _doing =
                    polylogue_store::activity::doing_on("reading a stored file", input.id.clone());
                if group.is_none() {
                    group = Some(
                        self.checkpoints
                            .begin_group(&self.archive, self.worker_memory)?,
                    );
                }
                let mut read = 0;
                let mut decoded = Vec::new();
                let current_group = group.as_mut().expect("a parse group was opened");
                let outcome = {
                    let reading = current_group
                        .worker()
                        .begin(&self.writer, &input, chain, length)
                        .map_err(EngineError::from)
                        .and_then(|mut open| {
                            self.read_parts(
                                &mut plan,
                                &mut open,
                                &mut read,
                                &mut decoded,
                                retain_parts,
                                &mut equivalent,
                            )?;
                            Ok(open)
                        });
                    self.parsed.fetch_add(read, Ordering::Relaxed);
                    match reading {
                        Ok(open) => {
                            // A sorter write can only be recovered by abandoning
                            // the current group.
                            Box::new(open).end()?;
                            Some(None)
                        }
                        Err(EngineError::Chain(failure)) => {
                            self.chain_failed(plan, EngineError::Chain(failure.clone()))?;
                            Some(Some(failure))
                        }
                        Err(error) => {
                            self.chain_failed(plan, error)?;
                            None
                        }
                    }
                };
                if let Some(failure) = outcome {
                    current_group.record(input.id, chain, length, failure, decoded, local_files);
                    group_bytes = group_bytes.saturating_add(length);
                    group_chains += 1;
                    if group_bytes >= GROUP_BYTES || group_chains >= GROUP_CHAINS {
                        group.take().expect("a parse group was opened").seal()?;
                        (group_bytes, group_chains) = (0, 0);
                    }
                }
                self.chains_read.fetch_add(1, Ordering::Relaxed);
                self.bytes_read.fetch_add(length, Ordering::Relaxed);
                self.progress();
            }
        }
        if let Some(group) = group {
            group.seal()?;
        }
        Ok(())
    }

    fn read_parts(
        &self,
        plan: &mut Plan,
        open: &mut polylogue_store::index::rebuild::OpenChain<'_>,
        read: &mut u64,
        decoded: &mut Vec<polylogue_store::Chunk>,
        retain_parts: bool,
        equivalent: &mut Option<Vec<ParsePart>>,
    ) -> Result<(), EngineError> {
        if let Some(parts) = equivalent {
            polylogue_store::fault::check("reparse.prepare", &plan.input.id)?;
            for part in parts {
                self.stop.check()?;
                open.part(part.clone())?;
            }
            self.equivalent_bytes
                .fetch_add(plan.size, Ordering::Relaxed);
            return Ok(());
        }
        let mut parts = retain_parts.then(Vec::new);
        let complete = polylogue_model::caught(|| {
            pool::read_chain(
                plan,
                &self.archive,
                &self.blobs,
                &self.settings,
                read,
                open,
                |open, batch, parsed| {
                    if !batch.batch.blobs.is_empty() {
                        parts = None;
                    }
                    if let Some(parts) = parts.as_mut() {
                        parts.extend_from_slice(parsed);
                    }
                    decoded.extend(batch.batch.blobs.iter().flat_map(|blob| blob.parts()));
                    open.decoded(batch)
                },
            )
        })
        .unwrap_or_else(|panic| Err(polylogue_model::ChainFailure::from(panic).into()))?;
        if !complete {
            return Err(EngineError::Stopped);
        }
        if plan.parse_pos == plan.size {
            *equivalent = parts;
        }
        Ok(())
    }
}

impl Engine {
    /// Rebuilds the index from the archive and installs it. Returns the
    /// pass the rebuild made, imports answered meanwhile included, and its
    /// stages' records.
    pub(crate) fn build_index(&mut self) -> Result<(Pass, Vec<StageRecord>), EngineError> {
        let mut pass = Pass::default();
        let versions = crate::reading_contracts()
            .into_iter()
            .filter_map(|contract| match contract {
                polylogue_store::ReadingContract::Expected { origin, version } => {
                    Some((origin, version))
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        let writer = self.writer.sender();
        let checkpoints = ParseCheckpoints::open(
            &self.archive,
            writer.archive().committed_position(),
            &versions,
        )?;
        let mut rebuild =
            Rebuild::start_checkpoint(&self.archive, self.config.clock.clone(), &checkpoints)?;
        // Messages that name an asset find it when they are assembled: the
        // asset lookup comes from stored observations and sidecars.
        self.refresh_import_assets(&mut pass, Some(&mut rebuild))?;
        self.log_build_step(
            RebuildStage::Parsing.name(),
            format_args!("counting stored chains due at the rebuild cut"),
        );
        self.answer_waiting(&mut pass)?;
        let counting = std::time::Instant::now();
        let (chains, bytes) = match checkpoints.last_input() {
            Some(through) => self.reads.reader()?.count_chains_behind_index_at(
                &versions,
                through,
                Some(checkpoints.position()),
            )?,
            None => (0, 0),
        };
        polylogue_store::log!(
            info,
            "index: {chains} chains and {:.0} MB to read, counted in {} ms",
            bytes as f64 / 1e6,
            counting.elapsed().as_millis()
        );
        // The seal matches every saved parse group, but a pre-parse failure
        // can leave no group, and a group's permanent failure has no loaded
        // parse state. The same due check used by planning must also be empty
        // before skipping the walk that recovers those receipts.
        let resume_loaded = rebuild.has_retained_load() && chains == 0;
        let (reused_chains, reused_bytes) = if resume_loaded {
            checkpoints.reading_totals()
        } else {
            (0, 0)
        };
        let workers = self.config.workers.max(1);
        if !resume_loaded {
            polylogue_store::log!(info, "index: starting {workers} parse workers");
        }
        let (plans_tx, plans_rx) = crossbeam_channel::bounded(workers * 2);
        let stop = self.archive.stop().child();
        let prepare = Prepare {
            measurements: rebuild.measurements(),
            archive: self.archive.clone(),
            blobs: Arc::clone(&self.blobs),
            writer,
            settings: pool::ChainSettings {
                read_memory: self.config.reader_memory_per_connection()?,
                yielding: Arc::new(AtomicBool::new(false)),
            },
            admission: Admission::new(self.archive.memory_budget().prepared_in_flight()),
            stop,
            chunk: self.config.chunk.max(1),
            plans: plans_rx,
            checkpoints,
            worker_memory: self.archive.memory_budget().build_worker_memory(workers),
            chains: AtomicU64::new(chains + reused_chains),
            chains_read: AtomicU64::new(reused_chains),
            bytes: AtomicU64::new(bytes + reused_bytes),
            bytes_read: AtomicU64::new(reused_bytes),
            parsed: AtomicU64::new(0),
            reused_chains: AtomicU64::new(reused_chains),
            reused_bytes: AtomicU64::new(reused_bytes),
            equivalent_bytes: AtomicU64::new(0),
            failed: Mutex::new(Vec::new()),
            left_out: Mutex::new(Vec::new()),
        };
        prepare.progress();
        if !resume_loaded {
            self.prepare_build(&prepare, plans_tx, &versions, workers, &mut pass)?;
        }
        let failed = polylogue_model::unpoisoned(prepare.failed.into_inner());
        let left_out = polylogue_model::unpoisoned(prepare.left_out.into_inner());
        let runs =
            if !resume_loaded && rebuild.prepared(&prepare.checkpoints, left_out.is_empty())? {
                prepare.checkpoints.working_runs(&self.archive)?
            } else {
                Vec::new()
            };
        pass.errors.extend(left_out);
        let parsed = prepare.parsed.load(Ordering::Relaxed);
        pass.bytes_read += parsed;
        let retained_chains = prepare.reused_chains.load(Ordering::Relaxed);
        let retained_bytes = prepare.reused_bytes.load(Ordering::Relaxed);
        let identical_bytes = prepare.equivalent_bytes.load(Ordering::Relaxed);
        prepare
            .measurements
            .parsed(parsed, retained_chains, retained_bytes, identical_bytes);
        polylogue_store::log!(
            info,
            "index: parsed {parsed} bytes this attempt; reused {retained_chains} checkpoints covering {retained_bytes} stored bytes; read {identical_bytes} identical bytes only once"
        );
        // The rebuild's later stages run on a thread of their own; requests
        // are answered while they run.
        let (done, finished) = crossbeam_channel::bounded(1);
        let writer = self.writer.sender();
        let stop = self.archive.stop().clone();
        let built = std::thread::scope(|scope| {
            // The worker must end before the engine can release the archive.
            std::thread::Builder::new()
                .name("polylogue-rebuild".into())
                .spawn_scoped(scope, move || {
                    let built = polylogue_model::caught(|| {
                        polylogue_store::cancellation::under(&stop, || {
                            rebuild.finish(runs, parsed, workers, &writer)
                        })
                    })
                    .unwrap_or_else(|panic| Err(polylogue_store::StoreError::internal(panic)));
                    let _ = done.send(built);
                })?;
            let answer = self.receive_while_answering(&finished, &mut pass)?;
            let answer = answer.ok_or_else(|| {
                polylogue_store::StoreError::internal("the rebuild ended without an answer")
            })?;
            Ok::<_, EngineError>(answer?)
        });
        // Positions read before the rebuild named the build file's empty
        // index; the next pass reads them from the installed one, or, when
        // the rebuild failed, from the build file made again.
        self.discard_confirmed_state();
        let records = built?;
        for (mut plan, failure) in failed {
            // The worker dropped its whole scratch transaction. None of
            // the ranges this plan read advance the installed checkpoint.
            plan.parse_pos = 0;
            self.record_failure(&mut plan, failure, &mut pass);
        }
        pass.messages_written = self.reads.reader()?.status(&[])?.messages;
        Ok((pass, records))
    }

    fn prepare_build(
        &mut self,
        prepare: &Prepare,
        plans: Sender<ReadingPlans>,
        versions: &[(String, String)],
        workers: usize,
        pass: &mut Pass,
    ) -> Result<(), EngineError> {
        let _wake_admission = prepare.admission.wake_on_stop(&prepare.stop);
        std::thread::scope(|scope| {
            // Each worker holds a sender it never sends on: the channel
            // disconnects when the last worker ends.
            let (running, finished) = crossbeam_channel::bounded::<std::convert::Infallible>(0);
            let handles: Vec<_> = (0..workers)
                .map(|n| {
                    let running = running.clone();
                    std::thread::Builder::new()
                        .name(format!("polylogue-build-{n}"))
                        .spawn_scoped(scope, move || {
                            let _running = running;
                            prepare.work()
                        })
                })
                .collect::<std::io::Result<_>>()?;
            drop(running);
            let mut result = self
                .plan_build(prepare, plans, versions, pass)
                .and_then(|()| self.receive_while_answering(&finished, pass).map(|_| ()));
            if result.is_err() {
                prepare.settings.yielding.store(true, Ordering::Release);
                prepare.stop.cancel();
            }
            for handle in handles {
                // A worker catches its own panics; a join failure is one
                // raised while it was unwinding.
                let worked = handle.join().unwrap_or_else(|panic| {
                    Err(EngineError::internal(
                        polylogue_model::cause::panic_message(panic.as_ref()),
                    ))
                });
                if result.is_ok()
                    && let Err(error) = worked
                {
                    result = Err(error);
                }
            }
            result
        })
    }

    /// Receives a message from `work`, answering each request that arrives
    /// meanwhile. An empty answer means the sender has disconnected.
    fn receive_while_answering<T>(
        &mut self,
        work: &Receiver<T>,
        pass: &mut Pass,
    ) -> Result<Option<T>, EngineError> {
        loop {
            let requests = self.waiting_requests();
            let mut select = Select::new();
            let ready = select.recv(work);
            if let Some(requests) = &requests {
                select.recv(requests);
            }
            if select.ready() == ready {
                match work.try_recv() {
                    Ok(answer) => return Ok(Some(answer)),
                    Err(TryRecvError::Disconnected) => return Ok(None),
                    Err(TryRecvError::Empty) => continue,
                }
            }
            self.answer_waiting(pass)?;
        }
    }

    /// The channel requests arrive on while none is being answered.
    fn waiting_requests(&self) -> Option<Receiver<LoopMsg>> {
        self.requests
            .as_ref()
            .filter(|requests| !requests.serving)
            .map(|requests| requests.receiver().clone())
    }

    /// Answers the requests waiting; true when one was answered. A stop
    /// request ends the build, and stays queued for the loop.
    pub(crate) fn answer_waiting(&mut self, pass: &mut Pass) -> Result<bool, EngineError> {
        let mut answered = false;
        while self.poll_request() {
            let Some(message) = self
                .requests
                .as_mut()
                .and_then(|requests| requests.pending.take())
            else {
                break;
            };
            if matches!(message, LoopMsg::Stop) {
                if !self.archive.stop().is_cancelled() {
                    self.archive.stop().cancel();
                }
                if let Some(requests) = &mut self.requests {
                    requests.pending = Some(message);
                }
                return Err(EngineError::Stopped);
            }
            let mut summary = crate::RunSummary::default();
            self.answer(message, &|_| {}, true, &mut summary);
            if let Some(requests) = &mut self.requests {
                requests
                    .yielding
                    .store(false, std::sync::atomic::Ordering::Release);
            }
            pass.add(summary.work);
            self.imports_during_build += summary.imports;
            answered = true;
        }
        Ok(answered)
    }

    /// Sends every stored chain due a reading to the workers, a page of
    /// inputs at a time, answering requests whenever the workers are busy.
    /// No read is held while a plan waits for a worker: a worker's decoded
    /// bytes are stored through the writer meanwhile.
    fn plan_build(
        &mut self,
        prepare: &Prepare,
        plans: Sender<ReadingPlans>,
        versions: &[(String, String)],
        pass: &mut Pass,
    ) -> Result<(), EngineError> {
        let cut = prepare.checkpoints.position();
        if prepare.checkpoints.last_input().is_none() {
            return Ok(());
        }
        // What planning finds is the exact total: the count includes chains
        // whose recorded refusal planning leaves out. Later commits
        // are left for the pass after installation.
        let (mut planned_chains, mut planned_bytes) = (0, 0);
        let mut after = None::<String>;
        loop {
            self.answer_waiting(pass)?;
            self.archive.stop().check()?;
            let reader = self.reads.reader()?;
            let ids = reader.input_ids_after_at(after.as_deref(), PLANNED_INPUTS, cut)?;
            let Some(last) = ids.last().cloned() else {
                prepare.chains.store(planned_chains, Ordering::Relaxed);
                prepare.bytes.store(planned_bytes, Ordering::Relaxed);
                prepare.progress();
                return Ok(());
            };
            let behind = reader.chains_behind_index_at(
                versions,
                polylogue_store::read::RevisionChains::All,
                Some(&ids),
                Some(cut),
            )?;
            drop(reader);
            let mut page = Vec::new();
            for c in behind {
                // The count holds the chains of formats with a reading; one
                // the build plans is read whatever its format says.
                let expected = versions
                    .iter()
                    .any(|(origin, _)| *origin == c.source.format);
                let length = c.stored;
                let chain = c.chain;
                let plan = self.build_plan(c)?;
                if expected || plan.is_some() {
                    planned_chains += 1;
                    planned_bytes += length;
                    prepare.chains.fetch_max(planned_chains, Ordering::Relaxed);
                    prepare.bytes.fetch_max(planned_bytes, Ordering::Relaxed);
                }
                // A counted chain no parser reads, or one that cannot be
                // read, is done once planning finds it.
                let done = || {
                    prepare.chains_read.fetch_add(1, Ordering::Relaxed);
                    prepare.bytes_read.fetch_add(length, Ordering::Relaxed);
                };
                let Some(plan) = plan else {
                    if expected {
                        done();
                    }
                    continue;
                };
                let checkpoint = prepare.checkpoints.reading(&plan.input.id, chain, length)?;
                // What upkeep does before it reads a stored chain: a bundle's
                // authored records and a transcript's local files an
                // interrupted capture left unstored are stored first.
                let saved = prepare.checkpoints.local_files(&plan.input.id, chain);
                let local_files = match self
                    .restore_captured_authored(&plan, pass)
                    .and_then(|()| self.observe_local_references(&plan, pass, saved))
                {
                    Ok(observed) => observed,
                    Err(error) => {
                        prepare.chain_failed(plan, error)?;
                        done();
                        continue;
                    }
                };
                if let Some(outcome) = checkpoint {
                    prepare.reused_chains.fetch_add(1, Ordering::Relaxed);
                    prepare.reused_bytes.fetch_add(length, Ordering::Relaxed);
                    if let Some(failure) = outcome {
                        prepare.chain_failed(plan, EngineError::Chain(failure.clone()))?;
                    }
                    done();
                    continue;
                }
                page.push((plan, local_files));
            }
            prepare.progress();
            for mut plan in self.group_equal_readings(prepare, page)? {
                // A plan waits for room with the workers; requests are
                // answered meanwhile.
                loop {
                    let requests = self.waiting_requests();
                    let mut select = Select::new();
                    let room = select.send(&plans);
                    if let Some(requests) = &requests {
                        select.recv(requests);
                    }
                    let waiting = plans.is_full().then(std::time::Instant::now);
                    let ready = select.ready();
                    if let Some(waiting) = waiting {
                        prepare.measurements.parse_queue_wait(waiting.elapsed());
                    }
                    if ready != room {
                        self.answer_waiting(pass)?;
                        continue;
                    }
                    match plans.try_send(plan) {
                        Ok(()) => break,
                        Err(TrySendError::Full(back)) => plan = back,
                        Err(TrySendError::Disconnected(_)) => return Ok(()),
                    }
                }
            }
            after = Some(last);
        }
    }

    /// Group complete, single-range line inputs with the same parser context
    /// and the same physical blob ranges. Each group is local to one worker.
    fn group_equal_readings(
        &self,
        prepare: &Prepare,
        page: Vec<ReadingPlan>,
    ) -> Result<Vec<ReadingPlans>, EngineError> {
        let eligible = |plan: &Plan| {
            let memory = plan.size.saturating_mul(PREPARED_PER_INPUT_BYTE * 2);
            plan.size > 0
                && plan.size <= prepare.chunk
                && memory.saturating_add(plan.size / SCRATCH_DIVISOR) <= prepare.admission.limit
                && matches!(
                    (plan.origin.open)(&plan.path),
                    Some(polylogue_sources::Parse::Lines(_))
                )
        };
        let mut counts = BTreeMap::new();
        for (plan, _) in &page {
            if eligible(plan) {
                *counts.entry(plan.input.id.clone()).or_insert(0usize) += 1;
            }
        }
        let mut indexed = BTreeMap::new();
        let mut groups = Vec::<ReadingPlans>::new();
        let reader = self.reads.reader()?;
        for reading in page {
            let plan = &reading.0;
            let Change::Reparse { chain } = plan.change else {
                groups.push(vec![reading]);
                continue;
            };
            if counts.get(&plan.input.id).copied().unwrap_or(0) < 2 || !eligible(plan) {
                groups.push(vec![reading]);
                continue;
            }
            let fingerprint = match reader.stored_chain(&plan.input.id, chain, plan.size) {
                Ok(stored) => stored.extent_fingerprint(),
                // The ordinary read owns the diagnosis if metadata cannot
                // establish the match.
                Err(_) => None,
            };
            if let Some(fingerprint) = fingerprint {
                let key = (
                    plan.input.id.clone(),
                    plan.path.clone(),
                    plan.origin.name,
                    plan.input_finished,
                    plan.size,
                    fingerprint,
                );
                if let Some(&at) = indexed.get(&key) {
                    let group: &mut ReadingPlans = &mut groups[at];
                    group.push(reading);
                    continue;
                }
                indexed.insert(key, groups.len());
            }
            groups.push(vec![reading]);
        }
        Ok(groups)
    }

    /// The plan reading a stored chain from its first byte, or `None` for a
    /// chain no parser reads: upkeep records why it is refused.
    fn build_plan(
        &self,
        c: polylogue_store::read::BehindChain,
    ) -> Result<Option<Plan>, EngineError> {
        let Some(origin) = polylogue_sources::origin::by_name(&c.source.format)
            .filter(|origin| has_reading(origin))
        else {
            return Ok(None);
        };
        let path = {
            use std::os::unix::ffi::OsStringExt;
            c.source
                .path_bytes
                .map(|bytes| PathBuf::from(std::ffi::OsString::from_vec(bytes)))
                .or_else(|| c.source.path.map(PathBuf::from))
        };
        let Some(path) = path.filter(|path| crate::pass::unread_path(origin, path).is_none())
        else {
            return Ok(None);
        };
        let input = InputKey {
            id: c.input,
            format: origin.name.into(),
            route: if c.imported {
                origin.route.imported()
            } else {
                origin.route
            },
        };
        let mut plan = self.reparse_plan(
            path,
            origin,
            input,
            c.chain,
            c.stored,
            &polylogue_model::chain::ChainState::Unparsed,
            0,
            None,
            false,
        )?;
        plan.input_finished = c.imported;
        Ok(Some(plan))
    }
}

#[cfg(test)]
mod tests;
