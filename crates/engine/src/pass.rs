//! One pass of the loop: collect, store, parse, derive; and the loop that
//! runs passes.

use crate::capture_read::PlannedFile;
use crate::plan::{InputState, Plan, span, whole};
use crate::*;
use crossbeam_channel::RecvTimeoutError;
use polylogue_sources::export::ExportParser;
use polylogue_store::RevisionChains;
use polylogue_store::activity::{self, Doing};

fn replay_versions() -> Vec<(String, String)> {
    crate::reading_contracts()
        .into_iter()
        .filter_map(|contract| match contract {
            polylogue_store::ReadingContract::Expected { origin, version } => {
                Some((origin, version))
            }
            polylogue_store::ReadingContract::Kept { .. }
            | polylogue_store::ReadingContract::RawOnly { .. } => None,
        })
        .collect()
}

/// The loop has one current phase. Worker and per-root work can report
/// nested activity without counting the same time twice.
struct PassProgress {
    phase: &'static str,
    began: Instant,
    doing: Doing,
    phases: Vec<(&'static str, Duration)>,
}

impl PassProgress {
    fn new() -> Self {
        let phase = "preparing the pass";
        Self {
            phase,
            began: Instant::now(),
            doing: activity::doing(phase),
            phases: Vec::new(),
        }
    }

    fn enter(&mut self, phase: &'static str) {
        if self.phase != phase {
            self.record(Instant::now());
            self.phase = phase;
            self.doing = activity::doing(phase);
        }
    }

    fn record(&mut self, now: Instant) {
        let elapsed = now.duration_since(self.began);
        if let Some((_, total)) = self
            .phases
            .iter_mut()
            .find(|(phase, _)| *phase == self.phase)
        {
            *total += elapsed;
        } else {
            self.phases.push((self.phase, elapsed));
        }
        self.began = now;
    }

    fn finish(mut self, pass: &mut Pass) {
        self.record(Instant::now());
        pass.phases = self
            .phases
            .into_iter()
            .map(|(phase, elapsed)| (phase.into(), elapsed.as_millis() as f64 / 1000.0))
            .collect();
        pass.seconds = pass.phases.iter().map(|(_, seconds)| seconds).sum();
    }
}

/// Match the existing one-second scale for slow SQLite operations.
const SLOW_ARCHIVE_WRITE_SECONDS: f64 = 1.0;

fn slow_archive_write(work: &polylogue_store::ArchiveWriteWork) -> bool {
    let blob_writer_seconds = work.blob_dedup_seconds
        + work.blob_append_seconds
        + work.blob_sync_wait_seconds
        + work.blob_catalog_commit_seconds;
    blob_writer_seconds
        .max(work.capture_commit_seconds)
        .max(work.longest_blob_preparation_seconds)
        >= SLOW_ARCHIVE_WRITE_SECONDS
}

/// The longest a burst of file events delays the next pass.
const COALESCE: Duration = Duration::from_secs(2);
/// Jobs queued in the parse pool per worker; the rest of a pass's plans
/// wait outside it. A job's memory is bounded by the pool's bytes in
/// flight; this bounds how many small inputs are between planning and
/// commit, and so how many the writer can commit in one transaction.
const IN_POOL_PER_WORKER: usize = 64;
/// Live work gets the first turn. Give eligible older work one turn per burst.
pub(super) const LIVE_BURST: usize = 8;
/// Reconcile sources at a lower rate in case the watcher silently missed an event.
const SOURCE_RECONCILE_EVERY: Duration = Duration::from_secs(5 * 60);

/// Only the next planning page, never parser progress. Committed checkpoints
/// decide which chains in a repeated page still need work.
pub(super) struct StoredPlanning {
    phase: Option<RevisionChains>,
    after: Option<String>,
    through: Option<String>,
    archive_counter: i64,
    retry: bool,
}

/// The export parser that reads `plan`'s input item by item, when its
/// origin opens the path as an export. Every plan is routed by it before
/// it joins the pool, whose ranges read every other parser.
fn export_parser(plan: &Plan) -> Option<Box<dyn ExportParser>> {
    match (plan.origin.open)(&plan.path) {
        Some(polylogue_sources::Parse::Export(parser)) => Some(parser),
        _ => None,
    }
}

/// The paths of `current` and of the plans after it, which `execute` plans
/// itself, so a pool run meanwhile leaves them to it.
fn later_paths<'a>(current: &'a Plan, rest: &'a std::collections::VecDeque<Plan>) -> Vec<&'a Path> {
    std::iter::once(current)
        .chain(rest)
        .map(|plan| plan.path.as_path())
        .collect()
}

/// Why `origin`'s parser does not read the bytes recorded at `path`, when
/// it does not.
pub(crate) fn unread_path(origin: &OriginSpec, path: &Path) -> Option<String> {
    (origin.support == Support::Parsed && (origin.open)(path).is_none()).then(|| {
        format!(
            "no {} parser reads the recorded path {}",
            origin.name,
            path.display()
        )
    })
}

impl Requests {
    fn new(receiver: crossbeam_channel::Receiver<LoopMsg>) -> Self {
        Self {
            receiver,
            pending: None,
            yielding: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            serving: false,
        }
    }

    pub(crate) fn poll(&mut self) -> bool {
        if self.serving {
            return false;
        }
        if self.pending.is_none() {
            loop {
                match self.receiver.try_recv() {
                    // The watcher owns the paths; this is only its wake-up.
                    Ok(LoopMsg::Changed) => continue,
                    Ok(message) => {
                        self.pending = Some(message);
                        self.yielding
                            .store(true, std::sync::atomic::Ordering::Release);
                        break;
                    }
                    Err(_) => break,
                }
            }
        }
        self.pending.is_some()
    }

    fn recv_timeout(&mut self, timeout: Duration) -> Result<LoopMsg, RecvTimeoutError> {
        self.queued()
            .map_or_else(|| self.receiver.recv_timeout(timeout), Ok)
    }

    fn recv(&mut self) -> Result<LoopMsg, RecvTimeoutError> {
        self.queued().map_or_else(
            || {
                self.receiver
                    .recv()
                    .map_err(|_| RecvTimeoutError::Disconnected)
            },
            Ok,
        )
    }

    fn try_recv(&mut self) -> Result<LoopMsg, crossbeam_channel::TryRecvError> {
        self.queued().map_or_else(|| self.receiver.try_recv(), Ok)
    }

    /// The channel requests arrive on, to wait on beside other work.
    pub(crate) fn receiver(&self) -> &crossbeam_channel::Receiver<LoopMsg> {
        &self.receiver
    }

    fn queued(&mut self) -> Option<LoopMsg> {
        self.pending.take()
    }
}

impl Engine {
    fn finish_writer_work(&mut self, pass: &mut Pass, outcome: &str) {
        pass.archive_write = std::mem::take(&mut self.archive_write);
        let work = &pass.archive_write;
        if polylogue_store::log::performance_enabled()
            && (pass.seconds >= 1.0
                || pass.inputs_changed != 0
                || !work.is_empty()
                || outcome != "completed")
        {
            polylogue_store::log::write_performance(format_args!(
                "source pass: outcome={outcome} elapsed_s={:.3} inputs_seen={} inputs_changed={} bytes_read={} bytes_stored={} messages_written={} sessions_derived={} capture_pending={} errors={} phases_s={:?} archive_write={work:?}",
                pass.seconds,
                pass.inputs_seen,
                pass.inputs_changed,
                pass.bytes_read,
                pass.bytes_stored,
                pass.messages_written,
                pass.sessions_derived,
                pass.capture_pending,
                pass.errors.len(),
                pass.phases,
            ));
        }
        if slow_archive_write(work) {
            polylogue_store::log!(
                progress,
                concat!(
                    "archive writes ({outcome} pass, {:.3} s elapsed)",
                    " · {} encodings, {} decoded bytes, {:.3} worker s preparing, longest {:.3} s",
                    " · {} catalog lookups, {:.3} s deduplicating",
                    " · {:.3} s appending, {:.3} s waiting for blob sync",
                    " · {} blob catalog commits in {:.3} s, {} input commits in {:.3} s"
                ),
                pass.seconds,
                work.blobs_prepared,
                work.decoded_bytes_prepared,
                work.blob_preparation_seconds,
                work.longest_blob_preparation_seconds,
                work.blob_catalog_lookups,
                work.blob_dedup_seconds,
                work.blob_append_seconds,
                work.blob_sync_wait_seconds,
                work.blob_catalog_commits,
                work.blob_catalog_commit_seconds,
                work.capture_commits,
                work.capture_commit_seconds,
                outcome = outcome,
            );
        }
    }

    /// Taking a request pauses background parsing, never capture into the spool or
    /// the request currently being answered. Workers and writes drain before
    /// the loop takes the request; the next turn reads committed positions.
    pub(super) fn poll_request(&mut self) -> bool {
        let Some(requests) = &mut self.requests else {
            return false;
        };
        requests.poll()
    }

    pub(super) fn yielding(&self) -> bool {
        self.requests.as_ref().is_some_and(|requests| {
            !requests.serving && requests.yielding.load(std::sync::atomic::Ordering::Acquire)
        })
    }

    /// Fails `plan` with the parser's `failure` of its bytes and records it
    /// as its chain's state, at the position the chain was parsed to.
    /// Recording needs stored bytes; when it cannot be made, the failure
    /// stays the loop's own.
    pub(crate) fn record_failure(
        &mut self,
        plan: &mut Plan,
        failure: polylogue_model::ChainFailure,
        pass: &mut Pass,
    ) {
        pass.errors
            .push(polylogue_model::Failure::new(plan.path.display(), &failure));
        plan.failed = true;
        self.record_stop(plan, failure, pass);
    }

    /// Fails `plan` with `error`. Only a failure of the chain's own bytes is
    /// recorded as its parse state, standing until they change; any other
    /// leaves the chain due, to be read again.
    pub(crate) fn chain_failed(
        &mut self,
        plan: &mut Plan,
        doing: &str,
        error: EngineError,
        pass: &mut Pass,
    ) {
        match error {
            EngineError::Chain(failure) => self.record_failure(plan, failure, pass),
            error => {
                pass.errors
                    .push(polylogue_model::Failure::new(plan.path.display(), &error).doing(doing));
                plan.failed = true;
            }
        }
    }

    /// Records the chain failed at the plan's existing source cursor.
    pub(crate) fn record_stop(
        &mut self,
        plan: &mut Plan,
        failure: polylogue_model::ChainFailure,
        pass: &mut Pass,
    ) {
        if plan.failure_recorded || plan.stored_upto == 0 {
            return;
        }
        match self.send_failure(plan, failure, pass) {
            Ok(()) => plan.failure_recorded = true,
            Err(error) => pass.errors.push(
                polylogue_model::Failure::new(plan.path.display(), &error)
                    .doing("record the failure"),
            ),
        }
    }

    /// Writes the chain's failure at the plan's cursor, at the length the
    /// plan has stored.
    fn send_failure(
        &mut self,
        plan: &Plan,
        failure: polylogue_model::ChainFailure,
        pass: &mut Pass,
    ) -> Result<(), EngineError> {
        let mut step = polylogue_store::ParsePart::failed(plan.parse_pos..plan.parse_pos, failure);
        step.reset = false;
        step.parse_version = plan.origin.parse_version();
        step.prepare();
        let batch = polylogue_store::Batch {
            input: plan.input.clone(),
            // The bytes are stored: the record names the chain they are in.
            change: match plan.change {
                Change::Reparse { chain } => Change::Reparse { chain },
                _ => Change::Unchanged,
            },
            observation: None,
            continues: false,
            new_blob: None,
            blobs: Vec::new(),
            length: plan.stored_upto,
            parse: vec![step],
            capture_read: None,
            release: Default::default(),
        };
        self.writer.send(batch)?;
        let mut report = self.flush_writes()?;
        let failure = report.failed();
        // The caller adds the joined failure with its chain context.
        report.errors.clear();
        pass.record_writes(report);
        match failure {
            None => Ok(()),
            Some(error) => Err(error.into()),
        }
    }

    /// Starts writing the repository lookups for the working directories
    /// the index holds, at most once a minute, on their own thread
    /// ([`repo_lookup::Background`]); a later pass collects what it writes.
    fn refresh_lookups(&mut self) -> Result<(), polylogue_model::Failure> {
        if self
            .lookups_at
            .is_some_and(|at| at.elapsed() < std::time::Duration::from_secs(60))
        {
            return Ok(());
        }
        if self.lookups.running() {
            return Ok(());
        }
        let rows = self
            .reads
            .reader()
            .and_then(|r| {
                r.query(
                    "SELECT DISTINCT cwd, cwd_json FROM session WHERE cwd IS NOT NULL",
                    &[],
                )
            })
            .map_err(|e| polylogue_model::Failure::new("repository lookups", &e))?;
        let dir = self
            .config
            .spool_dir(polylogue_sources::repo_lookup::ORIGIN);
        let read_at =
            polylogue_model::Timestamp::from_unix_ms(self.config.clock.now().as_millisecond())
                .map(|t| t.to_string())
                .unwrap_or_default();
        let started = self.lookups.start(rows, dir.clone(), read_at);
        if !matches!(started, Ok(false)) {
            self.lookups_at = Some(Instant::now());
        }
        started.map(|_| ()).map_err(|e| {
            polylogue_model::Failure::new(
                format_args!("repository lookups in {}", dir.display()),
                &EngineError::from(e),
            )
        })
    }

    /// Runs each origin's collector, honoring its declared setting.
    fn run_collectors(&mut self) -> Vec<polylogue_model::Failure> {
        let mut errors = Vec::new();
        for origin in ORIGINS {
            let Some(collector) = &origin.collector else {
                continue;
            };
            if let Some(setting) = collector.setting {
                let on = self
                    .reads
                    .reader()
                    .and_then(|r| r.setting_value(setting, &self.config.machine));
                match on {
                    Ok(Some(polylogue_model::settings::Value::Boolean(true))) => {}
                    Ok(Some(polylogue_model::settings::Value::Boolean(false))) => continue,
                    Ok(_) => {
                        errors.push(polylogue_model::Failure::stated(
                            format_args!("{} collector", origin.name),
                            polylogue_model::Cause::StoredData,
                            polylogue_model::Code::Store,
                            format!("{setting} has no typed boolean value"),
                        ));
                        continue;
                    }
                    Err(e) => {
                        errors.push(polylogue_model::Failure::new(
                            format_args!("{} collector", origin.name),
                            &e,
                        ));
                        continue;
                    }
                }
            }
            let _doing = activity::doing_on("running a collector", origin.name);
            let spool = self.config.root(origin.root).join(
                origin
                    .spool_dir()
                    .expect("an origin with a collector has a spool"),
            );
            let paths = polylogue_sources::origin::CollectorPaths {
                home: &self.config.home,
                archive: &self.archive.root,
                spool: &spool,
            };
            if let Err(error) = self.advance_collector(origin.name, collector, &paths) {
                errors.push(polylogue_model::Failure::new(
                    format_args!("{} collector", origin.name),
                    &error,
                ));
                continue;
            }
            errors.extend(self.collectors.run(origin.name, collector, &paths));
        }
        errors
    }

    /// Waits for database reads as well as the current file pass.
    pub fn run_pass(&mut self) -> Result<Pass, EngineError> {
        if !self.config.reads_sources || self.watcher.is_some() {
            return self.run_one_pass();
        }
        let (wake, _) = crossbeam_channel::unbounded();
        self.watcher = Some(watch::Roots::new(&self.config, wake)?);
        let result = self.run_one_pass();
        self.watcher = None;
        result
    }

    fn run_one_pass(&mut self) -> Result<Pass, EngineError> {
        let _doing = activity::doing("running a pass");
        let mut progress = PassProgress::new();
        self.planned.clear();
        let result = (|| {
            let (mut total, seen) =
                self.one_pass_with_progress(true, &Default::default(), &mut progress)?;
            let mut paths: std::collections::BTreeSet<_> = seen.into_iter().collect();
            // A database capture can still be running after all other work ends:
            // pass again with what it wrote.
            while total.capture_pending && self.captures.pending() {
                progress.enter("waiting for database capture");
                let completed = self.captures.completed(true);
                total.inputs_seen += completed.inputs_seen;
                total.bytes_stored += completed.bytes_stored;
                total.errors.extend(completed.errors);
                self.refresh_database_progress()
                    .map_err(|error| self.failed_read_turn(error))?;
                if completed.finished && self.capture_checked.is_some() {
                    self.capture_checked = Some(Instant::now());
                }
                let (next, seen) = self.one_pass_with_progress(false, &paths, &mut progress)?;
                paths.extend(seen);
                total.add(next);
            }
            if !total.capture_pending {
                progress.enter("finishing search");
                self.writer.finish_search()?;
            }
            Ok(total)
        })();
        let mut total = match result {
            Ok(pass) => pass,
            Err(error) => {
                progress.enter("committing changes");
                let _ = self.flush_writes();
                let mut pass = Pass::default();
                progress.finish(&mut pass);
                if matches!(error, EngineError::Stopped) {
                    self.finish_writer_work(&mut pass, "stopped");
                } else {
                    self.finish_writer_work(&mut pass, "failed");
                    self.failure_log.pass_ended(
                        &[polylogue_model::Failure::of(&error)],
                        crate::failure_log::Looked {
                            files: &HashSet::new(),
                            walked: false,
                            completed: false,
                        },
                    );
                }
                return Err(error);
            }
        };
        progress.finish(&mut total);
        self.finish_writer_work(&mut total, "completed");
        let planned = std::mem::take(&mut self.planned);
        self.failure_log.pass_ended(
            &total.errors,
            crate::failure_log::Looked {
                files: &planned,
                walked: total.full_scans > 0,
                completed: true,
            },
        );
        Ok(total)
    }

    pub(super) fn discard_confirmed_state(&mut self) {
        self.discard_confirmed_progress();
        self.read_scope = None;
        self.stored_planning = None;
    }

    fn discard_confirmed_progress(&mut self) {
        for state in self.inputs.values_mut() {
            state.discard_confirmed();
        }
        self.watched_loaded = false;
        self.readings_pending = true;
        self.pass_open = true;
        self.capture_checked = None;
        self.collectors_at = None;
        self.lookups.forget();
        self.lookups_at = None;
    }

    #[cfg(test)]
    fn one_pass(
        &mut self,
        discover: bool,
        paths: &std::collections::BTreeSet<PathBuf>,
    ) -> Result<(Pass, HashSet<PathBuf>), EngineError> {
        let mut progress = PassProgress::new();
        let (mut pass, seen) = self.one_pass_with_progress(discover, paths, &mut progress)?;
        progress.finish(&mut pass);
        self.finish_writer_work(&mut pass, "completed");
        Ok((pass, seen))
    }

    /// One pass. An archive without a current index, a new one included, stores the files no earlier pass stored, builds the index
    /// from the record as it then stands, and reads what arrived since.
    fn one_pass_with_progress(
        &mut self,
        discover: bool,
        paths: &std::collections::BTreeSet<PathBuf>,
        progress: &mut PassProgress,
    ) -> Result<(Pass, HashSet<PathBuf>), EngineError> {
        self.found_before_build = None;
        if self.archive.index_build().is_none() {
            return self.read_pass(discover, paths, progress);
        }
        self.plan_build_steps();
        let (mut built, mut seen) = self.read_pass(discover, paths, progress)?;
        // Requests are answered as they come and storing goes on, as the
        // build answers them while it reads: a stream of requests never
        // keeps the build from starting.
        while self.answer_waiting(&mut built)? {
            let first = self.found_before_build.take();
            let looked_at: std::collections::BTreeSet<_> = first
                .iter()
                .flat_map(|(_, found)| found.iter().map(|f| f.path.clone()))
                .chain(paths.iter().cloned())
                .collect();
            let (more, again) = self.read_pass(false, &looked_at, progress)?;
            built.add(more);
            seen.extend(again);
            if let Some((true, found)) = first {
                // The walk stays the record of what the sources hold.
                self.found_before_build = Some((true, found));
            }
        }
        if self.archive.stop().is_cancelled() {
            self.found_before_build = None;
            return Ok((built, seen));
        }
        if self.recent_replay_pending && self.archive.rebuild_needs_recent_seed() {
            progress.enter("reading newest stored files");
            let through = self.import_reads.reader()?.last_input_id()?;
            self.reparse_recent(through.as_deref(), &replay_versions(), &mut built)?;
        }
        built.capture_pending = false;
        progress.enter("building the index");
        built.add(self.build_index()?.0);
        progress.enter("preparing the pass");
        // The turn after the build looks again at what the storing turn
        // found ([`Engine::read_turn`]). After a walk it is a discovery turn,
        // so a known file the walk did not find is observed gone; otherwise
        // the state of known files is loaded first, so that only the paths
        // looked at count.
        let walked = matches!(self.found_before_build, Some((true, _)));
        if !walked {
            self.load()?;
        }
        let (mut pass, more) = self.read_pass(walked, paths, progress)?;
        // The storing turn counted the files this turn looks at again.
        pass.inputs_seen = 0;
        built.add(pass);
        seen.extend(more);
        Ok((built, seen))
    }

    /// A build's storing turn: the files no earlier pass stored are stored,
    /// the newest first ([`Engine::execute`]), and not read; the build reads
    /// them with every other stored chain. Files already known (`seen`
    /// holds them too) and stored chains wait for the turn after the build.
    fn store_for_build(
        &mut self,
        mut fresh: Vec<Plan>,
        mut pass: Pass,
        seen: HashSet<PathBuf>,
        progress: &mut PassProgress,
    ) -> Result<(Pass, HashSet<PathBuf>), EngineError> {
        progress.enter("storing new files");
        let mut bytes = 0;
        for plan in &mut fresh {
            if matches!(plan.source, pool::Bytes::File) {
                plan.storing_only = true;
                if has_reading(plan.origin) {
                    bytes += plan.size;
                }
            }
        }
        // A rollout's capture reads its first record for the session ID that
        // names its input, and compares its bytes with what is stored; its
        // reading is the build's, like every other stored chain's. Each
        // capture adds what it stored to the build's bytes as it is recorded.
        for capture in &mut self.rollout_captures {
            capture.storing_only = true;
        }
        // The build counts what it reads once it starts; until then its
        // progress names the bytes to be stored for it.
        self.archive.record_build_bytes(bytes, 0);
        pass.inputs_changed = (fresh.len() + self.rollout_captures.len()) as u64;
        if !fresh.is_empty() || !self.rollout_captures.is_empty() {
            self.log_build_step(
                crate::build_log::STORING_FILES,
                format_args!(
                    "{} files to store, {} rollouts to capture",
                    fresh.len(),
                    self.rollout_captures.len()
                ),
            );
            self.execute(fresh, &mut pass)?;
        }
        pass.capture_pending |= self.yielding() || self.poll_request();
        self.pass_open = pass.capture_pending;
        Ok((pass, seen))
    }

    fn read_pass(
        &mut self,
        discover: bool,
        paths: &std::collections::BTreeSet<PathBuf>,
        progress: &mut PassProgress,
    ) -> Result<(Pass, HashSet<PathBuf>), EngineError> {
        if self
            .read_scope
            .as_ref()
            .is_some_and(|scope| scope.check().is_err())
        {
            self.discard_confirmed_state();
        }
        if self.poll_request() {
            return Ok((
                Pass {
                    capture_pending: true,
                    ..Pass::default()
                },
                HashSet::new(),
            ));
        }
        let retries = std::mem::take(&mut self.source_retries);
        let with_retries = (!retries.is_empty()).then(|| paths.union(&retries).cloned().collect());
        let result = (|| {
            let scope = self.cached_scope()?;
            let result = self.read_turn(
                discover || (self.config.reads_sources && !self.watched_loaded),
                with_retries.as_ref().unwrap_or(paths),
                progress,
            )?;
            // A completed reset can race the last SQL read. Its cached progress
            // cannot establish completion in the new scope.
            if let Err(error) = scope.check() {
                if let Some(failure) = polylogue_model::Failure::joined(&result.0.errors) {
                    return Err(polylogue_store::StoreError::Failed(failure).into());
                }
                return Err(error.into());
            }
            Ok(result)
        })();
        result.map_err(|error| match error {
            EngineError::Stopped => EngineError::Stopped,
            error => {
                self.source_retries.extend(retries);
                self.failed_read_turn(error)
            }
        })
    }

    fn failed_read_turn(&mut self, error: EngineError) -> EngineError {
        let scope_changed = matches!(
            &error,
            EngineError::Store(polylogue_store::StoreError::ScopeChanged)
        );
        if scope_changed
            || self
                .read_scope
                .as_ref()
                .is_some_and(|scope| scope.check().is_err())
        {
            self.discard_confirmed_state();
        }
        if scope_changed {
            // A failed reset may leave reads blocked. Its original queued
            // writer error must remain observable instead of an endless wait.
            match self.flush_writes() {
                Ok(report) if let Some(error) = report.failed() => return error.into(),
                Err(error) => return error,
                _ => {}
            }
        }
        error
    }

    fn read_turn(
        &mut self,
        discover: bool,
        paths: &std::collections::BTreeSet<PathBuf>,
        progress: &mut PassProgress,
    ) -> Result<(Pass, HashSet<PathBuf>), EngineError> {
        progress.enter("loading source state");
        let started = Instant::now();
        let continuing = self.pass_open;
        self.load()?;
        if discover && !self.readings_pending {
            self.readings_pending = self.stored_readings_are_behind()?;
        }
        let collectors_due = self
            .collectors_at
            .is_none_or(|at| at.elapsed() >= Duration::from_secs(60));
        let mut errors = Vec::new();
        let sources = self.config.reads_sources;
        // The turn after a build looks again at the files its storing turn
        // found, those the build stored, for what they gained meanwhile; a
        // file that failed is found again by the next walk or change.
        let found_before_build = self.found_before_build.take();
        let walked = sources && discover && found_before_build.is_none();
        if sources && (walked || collectors_due) {
            progress.enter("collecting source data");
            self.collectors_at = Some(Instant::now());
            errors.extend(self.run_collectors());
            errors.extend(self.refresh_lookups().err());
        }
        if sources {
            progress.enter("finding source files");
        }
        let (found, unreadable) = if let Some((_, found)) = found_before_build {
            let found = found
                .into_iter()
                .filter(|f| self.inputs.contains_key(&f.path))
                .collect();
            (found, Vec::new())
        } else if !sources {
            (Vec::new(), Vec::new())
        } else if discover {
            let scan = collect::scan_with_coverage(&self.config);
            self.last_source_walk = Some(Instant::now());
            // Coverage reports the walk; a refused report is this pass's
            // error and the walk's files are still read.
            let observed_at =
                polylogue_model::Timestamp::from_unix_ms(self.config.clock.now().as_millisecond())
                    .ok_or_else(|| {
                        EngineError::internal("capture observation time is out of range")
                    })?;
            // With no installed index the walk after the rebuild's install
            // reports it.
            let coverage = if self.archive.index_files()?.serves() {
                self.writer.coverage(polylogue_model::capture::Coverage {
                    version: 1,
                    machine: self.config.machine.clone(),
                    observed_at,
                    roots: scan.roots,
                })
            } else {
                Ok(())
            };
            if let Err(error) = coverage {
                errors.push(polylogue_model::Failure::new("capture coverage", &error));
            }
            errors.extend(scan.errors);
            (scan.found, scan.unreadable)
        } else {
            collect::scan_paths(&self.config, paths)
        };
        let mut pass = Pass {
            full_scans: u64::from(walked),
            unreadable_roots: unreadable,
            errors,
            ..Pass::default()
        };
        if walked {
            self.log_build_step(
                crate::build_log::FINDING_FILES,
                format_args!(
                    "found {} files in {:.0} s",
                    found.len(),
                    started.elapsed().as_secs_f64()
                ),
            );
        }
        let (deferred_database, database_changed) = if sources {
            progress.enter("checking database captures");
            self.capture_databases(&found, discover, &mut pass)?
        } else {
            (false, false)
        };
        progress.enter("planning file reads");
        let mut found: Vec<_> = found
            .into_iter()
            .filter(|f| !f.origin.is_row_dump(&f.path))
            .collect();
        found.sort_by(|a, b| a.path.cmp(&b.path));
        found.dedup_by(|a, b| a.path == b.path);
        let building = self.archive.index_build().is_some();
        if building {
            self.found_before_build = Some((discover, found.clone()));
        }
        if !discover
            && !self.readings_pending
            && !continuing
            && paths.is_empty()
            && !pass.capture_pending
            && !database_changed
            && !deferred_database
            && !self.captures.pending()
            && !found.iter().any(|f| {
                self.inputs.get(&f.path).is_none_or(|st| {
                    std::fs::metadata(&f.path).ok().map(|m| FileFacts::of(&m)) != st.facts
                })
            })
        {
            return Ok((pass, HashSet::new()));
        }
        // The asset lookup comes from stored observations and sidecars, so
        // after an index rebuild it is in place before any message that
        // names an asset is parsed. The import operation refreshes its new members.
        if !continuing {
            self.refresh_import_assets(&mut pass, None)?;
        }

        let mut seen = HashSet::new();
        let (fresh, found): (Vec<_>, Vec<_>) = found
            .into_iter()
            .partition(|f| !self.inputs.contains_key(&f.path));
        if building {
            let fresh = self.plan_found(fresh, Priority::Bulk, &mut pass, &mut seen)?;
            seen.extend(found.into_iter().map(|f| f.path));
            return self.store_for_build(fresh, pass, seen, progress);
        }
        // Give already watched files that changed a turn before a discovery
        // backlog. Unchanged paths are planned after stored catch-up, from
        // the checkpoints it leaves.
        let (changed_known, found): (Vec<_>, Vec<_>) = found.into_iter().partition(|f| {
            self.inputs
                .get(&f.path)
                .is_some_and(|st| changed_since_read(&f.path, st))
        });
        let mut changed_plans =
            self.plan_found(changed_known, Priority::Live, &mut pass, &mut seen)?;
        let mut planned = HashSet::new();
        changed_plans.retain(|plan| planned.insert(plan.input.id.clone()));
        let mut changed_inputs = (changed_plans.len() + self.rollout_captures.len()) as u64;
        if !changed_plans.is_empty() || !self.rollout_captures.is_empty() {
            self.log_build_step(
                "storing and reading changed files",
                format_args!(
                    "{} files to store, {} rollouts to capture",
                    changed_plans.len(),
                    self.rollout_captures.len()
                ),
            );
            progress.enter("storing and reading changed files");
            self.execute(changed_plans, &mut pass)?;
        }
        if self.yielding() {
            seen.extend(fresh.into_iter().chain(found).map(|file| file.path));
            pass.inputs_changed = changed_inputs;
            pass.capture_pending = true;
            return Ok((pass, seen));
        }
        progress.enter("planning file reads");
        let mut fresh = self.plan_found(fresh, Priority::Bulk, &mut pass, &mut seen)?;
        // These paths have no captured observation yet. Their modification
        // times order discovery work, not the sessions inside the files.
        if walked {
            fresh.sort_by(|a, b| {
                b.facts
                    .map(|facts| facts.mtime_ns)
                    .cmp(&a.facts.map(|facts| facts.mtime_ns))
                    .then_with(|| a.path.cmp(&b.path))
            });
            fresh = collect::interleave_origins(fresh, |plan| plan.origin.name);
        }
        changed_inputs += (fresh.len() + self.rollout_captures.len()) as u64;
        if !fresh.is_empty() || !self.rollout_captures.is_empty() {
            self.log_build_step(
                "storing and reading new files",
                format_args!(
                    "{} files to store, {} rollouts to capture",
                    fresh.len(),
                    self.rollout_captures.len()
                ),
            );
            progress.enter("storing and reading new files");
            self.execute_plans(fresh, &mut pass, walked)?;
        }
        let mut live_waiting = false;
        if self.readings_pending && !self.yielding() && !self.archive.stop().is_cancelled() {
            self.log_build_step(
                "reading the newest stored files",
                format_args!(
                    "{:.0} MB stored, {:.0} MB read so far",
                    pass.bytes_stored as f64 / 1e6,
                    pass.bytes_read as f64 / 1e6
                ),
            );
            progress.enter("reading newest stored files");
            live_waiting = self.reparse_behind(RevisionChains::Newest, &mut pass)?;
        }
        if self.yielding() || live_waiting {
            // The files found and not yet planned go to the next pass.
            seen.extend(found.into_iter().map(|f| f.path));
            pass.inputs_changed = changed_inputs;
            pass.capture_pending = true;
            return Ok((pass, seen));
        }
        progress.enter("planning file reads");
        let mut plans = self.plan_found(found, Priority::Bulk, &mut pass, &mut seen)?;
        // Keep stored parsing reachable when a provider disappears.
        let unseen: std::collections::BTreeSet<PathBuf> = if !sources {
            Default::default()
        } else if discover {
            self.inputs
                .keys()
                .filter(|path| !seen.contains(*path))
                .cloned()
                .collect()
        } else {
            use std::ops::Bound::{Included, Unbounded};
            paths
                .iter()
                .flat_map(|changed| {
                    self.inputs
                        .range::<Path, _>((Included(changed.as_path()), Unbounded))
                        .map(|(path, _)| path)
                        .take_while(move |path| path.starts_with(changed))
                })
                .chain(
                    self.databases
                        .keys()
                        .filter(|path| self.inputs.contains_key(*path)),
                )
                .filter(|path| !seen.contains(*path))
                .cloned()
                .collect()
        };
        for path in unseen {
            activity::progressed();
            let state = &self.inputs[&path];
            if sources && state.facts.is_some() && path.try_exists().is_ok_and(|exists| !exists) {
                let batch = polylogue_store::Batch {
                    input: InputKey {
                        id: state.input_id.clone(),
                        format: state.origin.name.into(),
                        route: state.origin.route,
                    },
                    change: Change::Disappeared,
                    observation: Some(self.observation(&path, None)),
                    continues: false,
                    new_blob: None,
                    blobs: vec![],
                    length: state.stored,
                    parse: Vec::new(),
                    capture_read: None,
                    release: Default::default(),
                };
                self.inputs.get_mut(&path).expect("known input").facts = None;
                self.writer.send(batch)?;
            }
            if let Some(plan) = self.stored_plan(&path)? {
                seen.insert(path.clone());
                plans.push(plan);
            }
        }
        // One input is read by one plan at a time. A provider-named input
        // found at one path and remembered at another keeps the plan of the
        // path found.
        let mut planned = HashSet::new();
        plans.retain(|plan| planned.insert(plan.input.id.clone()));
        changed_inputs += (plans.len() + self.rollout_captures.len()) as u64;
        pass.inputs_changed = changed_inputs;
        if plans.is_empty() && self.rollout_captures.is_empty() {
            progress.enter("committing changes");
            pass.record_writes(self.flush_writes()?);
        }
        if sources && self.archive.index_build().is_some() {
            let versions = crate::reading_contracts()
                .into_iter()
                .filter_map(|contract| match contract {
                    polylogue_store::ReadingContract::Expected { origin, version } => {
                        Some((origin, version))
                    }
                    _ => None,
                })
                .collect::<Vec<_>>();
            let (mut bytes, mut read) = self.reads.reader()?.newest_parse_bytes(&versions)?;
            for plan in &plans {
                if matches!(plan.source, pool::Bytes::File) && has_reading(plan.origin) {
                    let old = self.inputs.get(&plan.path);
                    bytes = bytes
                        .saturating_sub(old.map_or(0, |old| old.stored))
                        .saturating_add(plan.size);
                    if plan.parse_pos == 0 {
                        read = read.saturating_sub(old.map_or(0, |old| old.parsed_upto));
                    }
                }
            }
            self.archive.record_build_bytes(bytes, read);
        }
        if !plans.is_empty() || !self.rollout_captures.is_empty() {
            self.log_build_step(
                "storing and reading changed files",
                format_args!(
                    "{} files to store, {} rollouts to capture",
                    plans.len(),
                    self.rollout_captures.len()
                ),
            );
        }
        if !plans.is_empty() || !self.rollout_captures.is_empty() {
            progress.enter("storing and reading changed files");
        }
        self.execute(plans, &mut pass)?;
        if self.yielding() {
            pass.capture_pending = true;
            return Ok((pass, seen));
        }
        if self.archive.stop().is_cancelled() {
            return Ok((pass, seen));
        }
        if self.readings_pending {
            // Every input's newest chain is read: a first build ends here, so
            // its read indexes exist while the older chains are read.
            if !pass.capture_pending && !self.captures.pending() {
                self.log_build_step(
                    "finishing the index",
                    format_args!(
                        "{:.0} MB stored, {:.0} MB read",
                        pass.bytes_stored as f64 / 1e6,
                        pass.bytes_read as f64 / 1e6
                    ),
                );
                progress.enter("computing session figures");
                pass.sessions_derived += self.derive()?;
            }
            if !self.poll_request() {
                self.log_build_step(
                    "reading older stored files",
                    format_args!("{} sessions derived", pass.sessions_derived),
                );
                progress.enter("reading older stored files");
                live_waiting = self.reparse_behind(RevisionChains::Older, &mut pass)?;
            }
        }
        if self.yielding() || live_waiting {
            pass.capture_pending = true;
            return Ok((pass, seen));
        }
        if self.poll_request() {
            pass.capture_pending = true;
            return Ok((pass, seen));
        }
        if deferred_database && pass.errors.is_empty() && !self.captures.pending() {
            // Local parsing may have made a deferred database runnable. Start
            // that real work in this batch; a still-pending reading just yields.
            progress.enter("checking database captures");
            self.capture_databases(&[], false, &mut pass)?;
        }
        pass.capture_pending |= self.captures.pending();
        if !pass.capture_pending {
            self.log_build_step(
                "finishing the index",
                format_args!(
                    "{:.0} MB stored, {:.0} MB read",
                    pass.bytes_stored as f64 / 1e6,
                    pass.bytes_read as f64 / 1e6
                ),
            );
            progress.enter("computing session figures");
            pass.sessions_derived += self.derive()?;
        }
        if pass.errors.is_empty() {
            // A source admitted or a reading that failed behind the bookmark
            // gets another scan. A moving file does not restart completed pages.
            let again = if let Some(planning) = &self.stored_planning {
                (planning.retry
                    || self.reads.reader()?.change_position()?.archive != planning.archive_counter)
                    && self.stored_readings_are_behind()?
            } else {
                false
            };
            self.readings_pending = again;
            pass.capture_pending |= again;
            self.stored_planning = None;
        }
        if self.archive.index_build().is_none()
            && let Some((step, began)) = self.build_step.take()
        {
            polylogue_store::log!(
                info,
                "index: installed; {step} took {:.0} s",
                began.elapsed().as_secs_f64()
            );
        }
        self.pass_open = pass.capture_pending;
        Ok((pass, seen))
    }

    /// Plans for found files; `seen` collects their paths.
    fn plan_found(
        &mut self,
        found: Vec<collect::Found>,
        priority: Priority,
        pass: &mut Pass,
        seen: &mut HashSet<PathBuf>,
    ) -> Result<Vec<Plan>, EngineError> {
        let mut plans = Vec::new();
        let mut rollouts = HashMap::new();
        for f in found {
            seen.insert(f.path.clone());
            let metadata = std::fs::metadata(&f.path);
            activity::progressed();
            let Ok(meta) = metadata else {
                continue;
            };
            pass.inputs_seen += 1;
            let now = FileFacts::of(&meta);
            if compressed::is_rollout(&f) {
                match self.rollout_step(&f, now, priority) {
                    Ok(compressed::RolloutStep::Planned(Some(plan))) => {
                        let mut plan = *plan;
                        if priority == Priority::Live {
                            plan.priority = Priority::Live;
                        }
                        if let Some(&previous) = rollouts.get(&plan.input.id) {
                            plans[previous] = plan;
                        } else {
                            rollouts.insert(plan.input.id.clone(), plans.len());
                            plans.push(plan);
                        }
                    }
                    Ok(compressed::RolloutStep::Planned(None)) => {}
                    Ok(compressed::RolloutStep::Capture(capture)) => {
                        self.rollout_captures.push_back(*capture);
                    }
                    Err(error) => pass.errors.push(
                        polylogue_model::Failure::new(f.path.display(), &error).doing("capture"),
                    ),
                }
                continue;
            }
            if !self.track(&f) {
                continue;
            }
            if let Some(mut plan) = self.plan_observed_file(&f.path, now, pass)? {
                if priority == Priority::Live {
                    plan.priority = Priority::Live;
                }
                self.planned.insert(f.path.clone());
                plans.push(plan);
            }
        }
        // The newest sessions are stored, and so readable, first.
        self.rollout_captures
            .make_contiguous()
            .sort_by_key(|capture| std::cmp::Reverse(capture.facts.mtime_ns));
        Ok(plans)
    }

    /// Reads the path's committed progress again, after a write of it failed.
    pub(crate) fn refresh_confirmed_input(&mut self, path: &Path) -> Result<(), EngineError> {
        let known = self
            .reads
            .reader()?
            .known_watched_input_at(&self.config.machine, path.as_os_str().as_encoded_bytes())?;
        if let Some(known) = known {
            self.adopt_watched_input(path, known);
        } else if let Some(state) = self.inputs.get_mut(path) {
            state.adopt_confirmed(&state.input_id.clone(), state.origin, None, None);
        }
        Ok(())
    }

    /// Starts tracking a found path its origin recognizes; false when it
    /// does not.
    fn track(&mut self, f: &collect::Found) -> bool {
        if self.inputs.contains_key(&f.path) {
            return true;
        }
        if !collect::recognize(f) {
            return false;
        }
        let id = self.location_id(&f.path);
        self.inputs
            .insert(f.path.clone(), InputState::new(id, f.origin));
        true
    }

    /// Admits inputs the watcher observed while the pool was working.
    /// Queued and running paths are reconciled in the following pass.
    pub(crate) fn live_plans(
        &mut self,
        busy: &HashSet<&Path>,
        pass: &mut Pass,
    ) -> Result<Vec<Plan>, EngineError> {
        if !self.config.reads_sources {
            return Ok(Vec::new());
        }
        let paths = self
            .watcher
            .as_mut()
            .map(|watcher| watcher.take_live(&self.config))
            .unwrap_or_default()
            .into_iter()
            .map(|path| collect::database_path(&self.config, &path).unwrap_or(path))
            .collect();
        self.plan_live_paths(&paths, busy, pass)
    }

    fn plan_live_paths(
        &mut self,
        paths: &std::collections::BTreeSet<PathBuf>,
        busy: &HashSet<&Path>,
        pass: &mut Pass,
    ) -> Result<Vec<Plan>, EngineError> {
        let (mut found, unreadable) = collect::scan_paths(&self.config, paths);
        pass.unreadable_roots.extend(unreadable);
        self.capture_databases(&found, false, pass)?;
        found.retain(|file| !file.origin.is_row_dump(&file.path));
        let mut plans = Vec::new();
        let mut rollouts = HashMap::new();
        for f in &found {
            if busy.contains(f.path.as_path())
                || self.reparsing.contains_key(&f.path)
                || self.source_retries.contains(&f.path)
            {
                continue;
            }
            let Ok(meta) = std::fs::metadata(&f.path) else {
                continue;
            };
            let now = FileFacts::of(&meta);
            if compressed::is_rollout(f) {
                match self.rollout_step(f, now, Priority::Live) {
                    // Paths already queued or being captured are busy.
                    Ok(compressed::RolloutStep::Capture(capture)) => {
                        self.rollout_captures.push_front(*capture);
                    }
                    Ok(compressed::RolloutStep::Planned(Some(plan))) => {
                        let mut plan = *plan;
                        plan.priority = Priority::Live;
                        if let Some(&previous) = rollouts.get(&plan.input.id) {
                            plans[previous] = plan;
                        } else {
                            rollouts.insert(plan.input.id.clone(), plans.len());
                            plans.push(plan);
                        }
                    }
                    Ok(compressed::RolloutStep::Planned(None)) => {}
                    Err(error) => pass.errors.push(
                        polylogue_model::Failure::new(f.path.display(), &error).doing("capture"),
                    ),
                }
                continue;
            }
            if !self.track(f) {
                continue;
            }
            if let Some(mut plan) = self.plan_observed_file(&f.path, now, pass)? {
                plan.priority = Priority::Live;
                plans.push(plan);
            }
        }
        let databases: Vec<_> = self
            .databases
            .keys()
            .filter(|path| !busy.contains(path.as_path()))
            .cloned()
            .collect();
        for path in databases {
            if let Some(mut plan) = self.stored_plan(&path)? {
                plan.priority = Priority::Live;
                plans.push(plan);
            }
        }
        if self.archive.index_build().is_some() && !self.archive.index_files()?.serves() {
            self.store_without_parsing(&mut plans);
        }
        Ok(plans)
    }

    /// Keeps source capture runnable before there is an installed index.
    fn store_without_parsing(&mut self, plans: &mut Vec<Plan>) {
        plans.retain_mut(|plan| {
            let local = matches!(plan.source, pool::Bytes::File);
            plan.storing_only |= local;
            local
        });
        for capture in &mut self.rollout_captures {
            capture.storing_only = true;
        }
    }

    /// The chain a file holds fewer bytes of, each equal to the stored byte
    /// at its place: its input's current chain when it is longer than the
    /// file and begins with the file's bytes (an empty file included).
    fn shorter_prefix(
        &mut self,
        path: &Path,
        now: FileFacts,
        work: &mut FileCaptureWork,
    ) -> Result<Option<i64>, EngineError> {
        let st = &self.inputs[path];
        let reader = self.reads.reader()?;
        let Some(progress) = reader.latest_chain(&st.input_id)? else {
            return Ok(None);
        };
        if progress.stored <= now.size || progress.stored < st.stored {
            return Ok(None);
        }
        let prefix = reader
            .stored_chain(&st.input_id, progress.chain, now.size)
            .ok();
        drop(reader);
        let intact = match prefix {
            Some(prefix) => {
                read::stored_prefix_intact(
                    path,
                    now,
                    prefix,
                    &self.blobs,
                    &self.archive.staging_dir(),
                    work,
                )?
                .0
            }
            None => false,
        };
        Ok(intact.then_some(progress.chain))
    }

    /// Records that a file came back holding a prefix of its stored chain:
    /// an observation with the length it holds, no revision and no chain.
    fn observe_shorter(
        &mut self,
        path: &Path,
        now: FileFacts,
        chain: i64,
    ) -> Result<Option<Plan>, EngineError> {
        let state = &self.inputs[path];
        let batch = polylogue_store::Batch {
            input: InputKey {
                id: state.input_id.clone(),
                format: state.origin.name.into(),
                route: state.origin.route,
            },
            change: Change::Shorter { chain },
            observation: Some(self.observation(path, Some(now))),
            continues: false,
            new_blob: None,
            blobs: vec![],
            length: now.size,
            parse: Vec::new(),
            capture_read: None,
            release: Default::default(),
        };
        self.writer.send(batch)?;
        let st = self.inputs.get_mut(path).expect("tracked input");
        st.facts = Some(now);
        st.unread = None;
        Ok(None)
    }

    /// Records that a file came back holding exactly its stored chain (after
    /// it was gone, or under another inode): an observation, no revision.
    fn observe_back(&mut self, path: &Path, now: FileFacts) -> Result<Option<Plan>, EngineError> {
        let state = &self.inputs[path];
        let batch = polylogue_store::Batch {
            input: InputKey {
                id: state.input_id.clone(),
                format: state.origin.name.into(),
                route: state.origin.route,
            },
            change: Change::Unchanged,
            observation: Some(self.observation(path, Some(now))),
            continues: false,
            new_blob: None,
            blobs: vec![],
            length: state.stored,
            parse: Vec::new(),
            capture_read: None,
            release: Default::default(),
        };
        self.writer.send(batch)?;
        let st = self.inputs.get_mut(path).expect("tracked input");
        st.facts = Some(now);
        st.unread = None;
        self.stored_plan(path)
    }

    fn plan_observed_file(
        &mut self,
        path: &Path,
        now: FileFacts,
        pass: &mut Pass,
    ) -> Result<Option<Plan>, EngineError> {
        let state = &self.inputs[path];
        if state.facts == Some(now) && state.stored >= now.size {
            self.stored_plan(path)
        } else {
            self.plan_file(path, now, pass)
        }
    }

    /// Plans one tracked path. A file that cannot be read while it is
    /// compared with what is stored (gone, or replaced meanwhile) is that
    /// file's error and is looked at again next pass; a store failure stays
    /// the pass's.
    fn plan_file(
        &mut self,
        path: &Path,
        now: FileFacts,
        pass: &mut Pass,
    ) -> Result<Option<Plan>, EngineError> {
        let mut capture = FileCaptureWork::default();
        let plan = self.plan(path, now, &mut capture);
        pass.bytes_read += capture.prefix_bytes;
        pass.file_capture.add(capture);
        match plan {
            Err(error) if error.source_changed() => {
                self.retry_source(path.to_path_buf(), pass);
                Ok(None)
            }
            Err(error @ EngineError::Io(_)) => {
                pass.errors
                    .push(polylogue_model::Failure::new(path.display(), &error).doing("plan"));
                Ok(None)
            }
            planned => planned,
        }
    }

    pub(crate) fn retry_source(&mut self, path: PathBuf, pass: &mut Pass) {
        self.source_retries.insert(path);
        pass.capture_pending = true;
    }

    /// Decides what to read for one tracked path.
    pub(crate) fn plan(
        &mut self,
        path: &Path,
        now: FileFacts,
        work: &mut FileCaptureWork,
    ) -> Result<Option<Plan>, EngineError> {
        let origin = self.inputs[path].origin;
        let source = self
            .source_read_context(
                path,
                origin.name,
                polylogue_store::capture_read::ReadRoute::NativeCapture,
            )
            .source;
        let snapshot = self.source_snapshot(source)?;
        let source_uncertain =
            snapshot.status != polylogue_store::capture_read::SourceStatus::Ready;
        let obs = self.observation(path, Some(now));
        let st = self.inputs.get_mut(path).expect("tracked input");
        if st.unread == Some(now) {
            return Ok(None);
        }
        let parsed = has_reading(st.origin);
        let mut change = polylogue_store::blobs::classify(st.facts, Some(now));
        if change == Change::Unchanged && st.stored < now.size {
            // A previous pass stored only part of the file.
            change = Change::Appended { from: st.stored };
        }
        let was_grown = matches!(change, Change::Appended { .. });
        let may_rejoin = matches!(change, Change::First | Change::Rewritten) && !source_uncertain;
        if may_rejoin && let Some(chain) = self.shorter_prefix(path, now, work)? {
            return self.observe_shorter(path, now, chain);
        }
        let st = self.inputs.get_mut(path).expect("tracked input");
        let mut frozen_file = None;
        if may_rejoin || was_grown {
            let reader = self.reads.reader()?;
            let progress = reader.latest_chain(&st.input_id)?.filter(|progress| {
                progress.stored > 0
                    && progress.stored <= now.size
                    // A snapshot behind this engine's stored cursor cannot
                    // prove the bytes the engine would reuse.
                    && progress.stored >= st.stored
            });
            let prefix = progress.as_ref().and_then(|progress| {
                reader
                    .stored_chain(&st.input_id, progress.chain, progress.stored)
                    .ok()
            });
            drop(reader);
            let matches = if let Some(prefix) = prefix {
                let (equal, frozen) = read::stored_prefix_intact(
                    path,
                    now,
                    prefix,
                    &self.blobs,
                    &self.archive.staging_dir(),
                    work,
                )?;
                frozen_file = frozen;
                equal
            } else {
                false
            };
            if let Some(progress) = progress
                && matches
            {
                if st.chain != Some(progress.chain) {
                    // Another path can have read a later chain of this input.
                    (st.parsed_upto, st.parsed, st.waiting) =
                        crate::plan::cursor(&progress.state, progress.stored);
                }
                st.stored = progress.stored;
                st.chain = Some(progress.chain);
                if progress.stored == now.size {
                    return self.observe_back(path, now);
                }
                change = Change::Appended {
                    from: progress.stored,
                };
            } else if was_grown {
                // An empty chain has no prefix to compare; its first bytes
                // can extend it as long as the empty chain is already recorded.
                change = if st.stored == 0 && st.chain.is_some() {
                    Change::Appended { from: 0 }
                } else {
                    Change::Rewritten
                };
            }
        }
        if change == Change::Unchanged && st.facts != Some(now) {
            st.facts = Some(now);
        }
        let never_parsed = parsed && !st.parsed;
        let (stored_upto, parse_pos, parser_state, priority) = match &change {
            Change::First | Change::Rewritten => (0, 0, None, Priority::Bulk),
            Change::Appended { .. } => (
                st.stored,
                if !parsed {
                    st.stored
                } else if never_parsed {
                    0
                } else {
                    st.parsed_upto
                },
                None,
                Priority::Live,
            ),
            Change::Unchanged | Change::Disappeared => return self.stored_plan(path),
            Change::Reparse { .. } | Change::Observed { .. } | Change::Shorter { .. } => {
                unreachable!()
            }
        };
        // A document is parsed whole: any change parses it from its start.
        let (parse_pos, parser_state) = if whole(st.origin, path) {
            (0, None)
        } else {
            (parse_pos, parser_state)
        };
        let parser_chain = match change {
            Change::Appended { .. } => st.chain,
            _ => None,
        };
        if parsed && let Some(build) = self.archive.index_build() {
            let bytes = build
                .bytes
                .saturating_sub(st.stored)
                .saturating_add(now.size);
            let read = if parse_pos == 0 {
                build.bytes_read.saturating_sub(st.parsed_upto)
            } else {
                build.bytes_read
            };
            self.archive.record_build_bytes(bytes, read);
        }
        Ok(Some(Plan {
            path: path.to_path_buf(),
            origin: st.origin,
            input: InputKey {
                id: st.input_id.clone(),
                format: st.origin.name.into(),
                route: st.origin.route,
            },
            change,
            observation: Some(obs),
            facts: Some(now),
            size: now.size,
            stored_upto,
            parse_pos,
            storing_started: false,
            storing_only: source_uncertain || never_parsed && st.stored > 0,
            parser_state,
            parser_chain,
            span: span(st.origin, path, self.config.chunk),
            chunk: self.config.chunk,
            priority,
            tracked: true,
            capture_followup: false,
            failed: false,
            failure_recorded: false,
            failed_at: None,
            replace: false,
            waiting: false,
            input_finished: false,
            source: pool::Bytes::File,
            frozen_file,
            read_to: parse_pos,
        }))
    }

    /// Parses again, from what the archive stored, every revision chain of
    /// `chains` the index is behind, except the current chain of a watched
    /// location, which follows its file ([`Engine::stored_plan`]). The same
    /// loop builds the index from stored bytes as from files, so a rebuild
    /// needs no command of its own; older chains go through the same
    /// parser and writer, where a newer chain wins. A pass reads every
    /// input's newest chain before any older chain, so a first build ends
    /// once the newest chains are read.
    ///
    /// Replacements commit each chain once. Continuing readings run in
    /// rounds with one range plan per path, preserving each path's order.
    ///
    /// True when it stopped after a page because a live input changed: the
    /// pass ends so the next one reads that input first, and this catch-up
    /// resumes after the last page it finished.
    pub(crate) fn reparse_behind(
        &mut self,
        chains: RevisionChains,
        pass: &mut Pass,
    ) -> Result<bool, EngineError> {
        let versions = replay_versions();
        if chains == RevisionChains::Newest
            && self
                .stored_planning
                .as_ref()
                .is_some_and(|planning| planning.phase == Some(RevisionChains::Older))
        {
            return Ok(false);
        }
        if self
            .stored_planning
            .as_ref()
            .is_none_or(|planning| planning.phase != Some(chains))
        {
            let reader = self.reads.reader()?;
            let (archive_counter, retry) = match &self.stored_planning {
                Some(planning) => (planning.archive_counter, planning.retry),
                None => (reader.change_position()?.archive, false),
            };
            let through = reader.last_input_id()?;
            if self.archive.index_build().is_some() && chains == RevisionChains::Newest {
                let (bytes, read) = reader.newest_parse_bytes(&versions)?;
                self.archive.record_build_bytes(bytes, read);
            }
            self.stored_planning = Some(StoredPlanning {
                phase: Some(chains),
                after: None,
                through,
                archive_counter,
                retry,
            });
        }
        if chains == RevisionChains::Newest
            && self.recent_replay_pending
            && self.archive.index_files()?.serves()
            && !self.archive.stop().is_cancelled()
            && !self.poll_request()
        {
            let through = self
                .stored_planning
                .as_ref()
                .expect("planning started")
                .through
                .clone();
            self.reparse_recent(through.as_deref(), &versions, pass)?;
            // Unfinished plans remain due. Catch-up visits them through its
            // ordinary finite scan even if a new request interrupted the seed.
            if self.source_changes_waiting() {
                return Ok(true);
            }
        }
        loop {
            if self.archive.stop().is_cancelled() || self.poll_request() {
                return Ok(false);
            }
            let planning = self.stored_planning.as_ref().expect("planning started");
            let ids = if let Some(through) = &planning.through {
                self.reads
                    .reader()?
                    .input_ids_after(
                        planning.after.as_deref(),
                        self.config.workers.max(1) * IN_POOL_PER_WORKER,
                    )?
                    .into_iter()
                    .filter(|input| input <= through)
                    .collect::<Vec<_>>()
            } else {
                Vec::new()
            };
            let Some(last) = ids.last().cloned() else {
                let planning = self.stored_planning.as_mut().expect("planning started");
                planning.phase = if chains == RevisionChains::Newest {
                    Some(RevisionChains::Older)
                } else {
                    None
                };
                planning.after = None;
                return Ok(false);
            };
            let behind = self
                .reads
                .reader()?
                .chains_behind_index(&versions, chains, Some(&ids))?;
            let errors_before = pass.errors.len();
            self.reparse_chains(behind, pass, false)?;
            self.stored_planning
                .as_mut()
                .expect("planning started")
                .retry |= pass.errors.len() != errors_before;
            if self.yielding() || self.archive.stop().is_cancelled() {
                return Ok(false);
            }
            self.stored_planning
                .as_mut()
                .expect("planning started")
                .after = Some(last);
            if self.source_changes_waiting() {
                return Ok(true);
            }
        }
    }

    /// Gives the newest due chains a bounded head start on the serving
    /// index. A private build's planning pool reads a separate database.
    fn reparse_recent(
        &mut self,
        through: Option<&str>,
        versions: &[(String, String)],
        pass: &mut Pass,
    ) -> Result<(), EngineError> {
        if let Some(through) = through {
            let recent = self.import_reads.reader()?.recent_unread_chains(
                versions,
                through,
                self.config.workers.max(1),
            )?;
            if !recent.is_empty() {
                self.reparse_chains(recent, pass, true)?;
                // Date-filtered listings need the committed activity time.
                if !self.archive.stop().is_cancelled() {
                    self.writer.derive_committed_summaries()?;
                }
            }
        }
        self.recent_replay_pending = false;
        Ok(())
    }

    /// Catches up a checked index reused from `after` on a sealed copy.
    /// Call with the earlier cut supplied by the reuse operation and the
    /// same reading contracts that built the checked index.
    pub fn catch_up_archive_suffix(
        &mut self,
        after: polylogue_store::archive::writer::Position,
        through: polylogue_store::archive::writer::Position,
    ) -> Result<Pass, EngineError> {
        if self.config.reads_sources
            || self.requests.is_some()
            || !self.archive.index_files()?.serves()
        {
            return Err(EngineError::internal(
                "suffix catch-up needs an offline archive copy with its reused index",
            ));
        }
        let index = polylogue_store::archive::open_read(&self.archive.index_db())?;
        let from = polylogue_store::meta_get(&index, polylogue_store::index::file::REUSED_FROM)?
            .and_then(|value| value.parse::<u64>().ok());
        if from != Some(after.0) {
            return Err(EngineError::internal(
                "the index does not carry the requested checked archive cut",
            ));
        }
        drop(index);
        let position = self.reads.reader()?.change_position()?.archive;
        if after > through || u64::try_from(position) != Ok(through.0) {
            return Err(EngineError::internal(
                "the archive does not end at the requested suffix position",
            ));
        }

        let started = Instant::now();
        let versions = crate::reading_contracts()
            .into_iter()
            .filter_map(|contract| match contract {
                polylogue_store::ReadingContract::Expected { origin, version } => {
                    Some((origin, version))
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        let mut pass = Pass::default();
        self.refresh_import_assets(&mut pass, None)?;
        let mut last = None::<String>;
        loop {
            self.archive.stop().check()?;
            let reader = self.reads.reader()?;
            let ids = reader.changed_input_ids(
                after,
                through,
                last.as_deref(),
                self.config.workers.max(1) * IN_POOL_PER_WORKER,
            )?;
            let Some(end) = ids.last().cloned() else {
                break;
            };
            let behind = reader.chains_behind_index_at(
                &versions,
                RevisionChains::All,
                Some(&ids),
                Some(through),
            )?;
            drop(reader);
            self.reparse_chains(behind, &mut pass, false)?;
            last = Some(end);
        }
        pass.sessions_derived += self.writer.derive()?;
        pass.seconds = started.elapsed().as_secs_f64();
        self.finish_writer_work(&mut pass, "completed");
        Ok(pass)
    }

    /// Reconcile notifications or a missed-event backstop between stored pages.
    fn source_changes_waiting(&self) -> bool {
        self.watcher.as_ref().is_some_and(watch::Roots::has_changes)
            || self.source_reconciliation_due()
    }

    fn source_reconciliation_due(&self) -> bool {
        self.config.reads_sources
            && self
                .last_source_walk
                .is_some_and(|walk| walk.elapsed() >= SOURCE_RECONCILE_EVERY)
    }

    fn stored_readings_are_behind(&self) -> Result<bool, EngineError> {
        use polylogue_model::freshness::{CompletenessDimension, CompletenessReason};
        Ok(
            match self
                .reads
                .reader()?
                .completeness(&crate::reading_contracts())?
                .parsing
            {
                CompletenessDimension::Incomplete(reasons)
                | CompletenessDimension::Unknown(reasons) => reasons.into_iter().any(|reason| {
                    matches!(
                        reason.reason,
                        CompletenessReason::MissingCheckpoint
                            | CompletenessReason::ParseVersionChanged
                            | CompletenessReason::ParserBehind
                    )
                }),
                CompletenessDimension::Complete | CompletenessDimension::NotApplicable => false,
            },
        )
    }

    fn reparse_chains(
        &mut self,
        behind: Vec<polylogue_store::read::BehindChain>,
        pass: &mut Pass,
        recent_first: bool,
    ) -> Result<(), EngineError> {
        let mut replacements = Vec::new();
        let mut parse = Vec::new();
        let watched: HashMap<String, PathBuf> = self
            .inputs
            .iter()
            .map(|(path, st)| (st.input_id.clone(), path.clone()))
            .collect();
        for c in behind {
            if self.poll_request() {
                break;
            }
            activity::progressed();
            let stored_source =
                c.imported || !self.config.reads_sources || !watched.contains_key(&c.input);
            let route = |origin: &'static OriginSpec| {
                if c.imported {
                    origin.route.imported()
                } else {
                    origin.route
                }
            };
            // Where the parse starts: on from the stored state, or from the
            // first byte replacing the parse whole.
            let from = match c.due {
                polylogue_model::chain::Due::Extend { from } => Some(from),
                _ => None,
            };
            let (path, origin) = if stored_source {
                let source = &c.source;
                let Some(origin) = polylogue_sources::origin::by_name(&source.format)
                    .filter(|origin| has_reading(origin))
                else {
                    continue;
                };
                // The recorded path chooses the parser. Without one, this
                // input is refused with its reason and the pass goes on.
                let recorded_path = if !c.imported {
                    use std::os::unix::ffi::OsStringExt;
                    source
                        .path_bytes
                        .clone()
                        .map(|bytes| PathBuf::from(std::ffi::OsString::from_vec(bytes)))
                        .or_else(|| source.path.clone().map(PathBuf::from))
                } else {
                    source.path.clone().map(PathBuf::from)
                };
                let path = match recorded_path {
                    None => Err((
                        PathBuf::new(),
                        "the stored input has no recorded path".to_owned(),
                    )),
                    Some(path) => match unread_path(origin, &path) {
                        Some(reason) => Err((path, reason)),
                        None => Ok(path),
                    },
                };
                match path {
                    Ok(path) => (path, origin),
                    Err((path, reason)) => {
                        let mut plan = self.reparse_plan(
                            path,
                            origin,
                            InputKey {
                                id: c.input.clone(),
                                format: origin.name.into(),
                                route: route(origin),
                            },
                            c.chain,
                            c.stored,
                            &c.state,
                            c.state.parsed_to(),
                            None,
                            false,
                        )?;
                        pass.errors.push(refused_input(&c.input, &reason));
                        self.record_stop(
                            &mut plan,
                            polylogue_model::ChainFailure::refused(reason),
                            pass,
                        );
                        continue;
                    }
                }
            } else {
                let Some(path) = watched.get(&c.input) else {
                    continue;
                };
                let st = &self.inputs[path];
                if c.current && st.unread.is_some() {
                    continue;
                }
                (path.clone(), st.origin)
            };
            if !has_reading(origin) {
                continue;
            }
            let tracked = self.config.reads_sources
                && c.current
                && !c.imported
                && watched.get(&c.input) == Some(&path);
            let facts = tracked
                .then(|| self.inputs.get(&path).and_then(|st| st.facts))
                .flatten();
            let mut plan = self.reparse_plan(
                path,
                origin,
                InputKey {
                    id: c.input.clone(),
                    format: origin.name.into(),
                    route: route(origin),
                },
                c.chain,
                c.stored,
                &c.state,
                from.unwrap_or(0),
                facts,
                tracked,
            )?;
            plan.input_finished = c.imported;
            if !recent_first && c.current && origin.arrival == polylogue_sources::Arrival::Live {
                plan.priority = Priority::Live;
            }
            if from.is_none() && replaces(&c.state, origin) {
                plan.replace = true;
                replacements.push(plan);
                continue;
            }
            parse.push(plan);
        }
        self.execute_pool(Vec::new(), replacements, &[], pass)?;
        if self.yielding() {
            return Ok(());
        }
        self.execute_by_path(parse, pass, recent_first)
    }

    /// Runs plans of stored chains on the parse pool together, in rounds that
    /// hold one chain per path, since the pool runs one plan per path at a
    /// time; within a path, plans keep their order.
    fn execute_by_path(
        &mut self,
        plans: Vec<Plan>,
        pass: &mut Pass,
        recent_first: bool,
    ) -> Result<(), EngineError> {
        let mut rounds: Vec<Vec<Plan>> = Vec::new();
        let mut chains_per_path: HashMap<PathBuf, usize> = HashMap::new();
        for plan in plans {
            let round = chains_per_path.entry(plan.path.clone()).or_default();
            if *round == rounds.len() {
                rounds.push(Vec::new());
            }
            rounds[*round].push(plan);
            *round += 1;
        }
        for round in rounds {
            if self.poll_request() {
                break;
            }
            self.execute_plans(round, pass, recent_first)?;
            if self.yielding() {
                break;
            }
        }
        Ok(())
    }

    /// The plan for a watched location whose current chain the index is
    /// behind while its file is gone, moved or unchanged.
    pub(crate) fn stored_plan(&mut self, path: &Path) -> Result<Option<Plan>, EngineError> {
        let Some(st) = self.inputs.get(path) else {
            return Ok(None);
        };
        let behind = st.needs_reading();
        let Some(chain) = st.chain else {
            return Ok(None);
        };
        if !has_reading(st.origin) || st.stored == 0 || !behind || st.unread.is_some() {
            return Ok(None);
        }
        let (input_id, origin, facts) = (st.input_id.clone(), st.origin, st.facts);
        let stored = st.stored;
        let latest = self
            .reads
            .reader()?
            .latest_chain(&input_id)?
            .ok_or_else(|| {
                polylogue_store::StoreError::invalid("the stored revision disappeared")
            })?;
        let imported = latest.imported || origin.route.is_imported();
        // Parse on from the stored state where it can go on from there.
        let from = match polylogue_model::chain::due(
            &latest.state,
            &polylogue_model::chain::ChainFacts {
                stored,
                repeated_by: None,
                own_from: 0,
                parser: Some(origin.parse_version()),
                finished: imported,
            },
        ) {
            polylogue_model::chain::Due::Extend { from } => from,
            _ => 0,
        };
        Ok(Some(self.reparse_plan(
            path.to_path_buf(),
            origin,
            InputKey {
                id: input_id,
                format: origin.name.into(),
                route: if imported {
                    origin.route.imported()
                } else {
                    origin.route
                },
            },
            chain,
            stored,
            &latest.state,
            from,
            facts,
            true,
        )?))
    }

    /// A parse-only plan over a chain's stored bytes, from `from`: where
    /// [`polylogue_model::chain::due`] says its parse goes on, or 0 to parse
    /// it from the start, as a replacement of a parse it has. A parser that
    /// reads whole documents always starts at 0. The parser state itself is
    /// restored as the plan starts ([`Engine::load_stored`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn reparse_plan(
        &self,
        path: PathBuf,
        origin: &'static OriginSpec,
        input: InputKey,
        chain: i64,
        stored: u64,
        state: &polylogue_model::chain::ChainState,
        from: u64,
        facts: Option<FileFacts>,
        tracked: bool,
    ) -> Result<Plan, EngineError> {
        let parser = (origin.open)(&path);
        let resumes = matches!(parser, Some(polylogue_sources::Parse::Lines(_)))
            || parser.as_ref().is_some_and(|p| p.is_capture_log());
        let parse_pos = if resumes { from } else { 0 };
        let export = matches!(parser, Some(polylogue_sources::Parse::Export(_)));
        let mut plan = Plan::stored(
            path,
            origin,
            input,
            Change::Reparse { chain },
            facts,
            stored,
            parse_pos,
            pool::Bytes::Unloaded {
                chain,
                length: stored,
                decoded: parse_pos == 0 && !export,
            },
            self.config.chunk,
            tracked,
        );
        plan.replace = replaces(state, origin) && parse_pos == 0;
        Ok(plan)
    }

    /// Loads a plan's stored bytes as it starts ([`pool::Bytes::Unloaded`]).
    /// False while they are still being written: the plan waits for a later
    /// pass.
    pub(crate) fn load_stored(&self, plan: &mut Plan) -> Result<bool, EngineError> {
        if matches!(plan.source, pool::Bytes::File) {
            if plan.parser_state.is_none()
                && plan.parse_pos > 0
                && !plan.storing_only
                && has_reading(plan.origin)
                && let Some(chain) = plan.parser_chain
            {
                let reader = self.reads.reader()?;
                plan.parser_state = self.restored_parser_state(
                    &reader,
                    &plan.input.id,
                    chain,
                    plan.parse_pos,
                    &plan.origin.parse_version(),
                )?;
            }
            return Ok(true);
        }
        let pool::Bytes::Unloaded {
            chain,
            length,
            mut decoded,
        } = plan.source
        else {
            return Ok(true);
        };
        if plan.parse_pos > 0 && !whole(plan.origin, &plan.path) {
            // Planned to go on from the stored state: the parser's carried
            // state there is restored, or the chain is parsed from its start.
            let reader = self.reads.reader()?;
            plan.parser_state = self.restored_parser_state(
                &reader,
                &plan.input.id,
                chain,
                plan.parse_pos,
                &plan.origin.parse_version(),
            )?;
            if plan.parser_state.is_none() {
                plan.parse_pos = 0;
                plan.replace = true;
            } else {
                plan.read_to = plan.parse_pos;
                decoded = false;
            }
        }
        let stored = self
            .reads
            .reader()?
            .stored_chain(&plan.input.id, chain, length)?;
        plan.source = if decoded {
            pool::Bytes::Import(Arc::new(Mutex::new(read::Imported::from_chain(
                stored,
                Arc::clone(&self.blobs),
            ))))
        } else {
            pool::Bytes::Stored(Arc::new(stored))
        };
        Ok(true)
    }

    /// Readies a plan for reading: the captured authored records and local
    /// references are recorded first.
    /// None when nothing is left to read, or the plan is refused or failed.
    fn admit(&mut self, plan: Plan, pass: &mut Pass) -> Result<Option<Plan>, EngineError> {
        polylogue_store::fault::check("pass.admit", &plan.path.to_string_lossy())?;
        let Some(mut plan) = self.current_plan(plan, pass)? else {
            return Ok(None);
        };
        if matches!(plan.change, Change::Reparse { .. })
            && let Some(reason) = compressed::rollout_refusal(&plan.input)
                .map(str::to_owned)
                .or_else(|| unread_path(plan.origin, &plan.path))
        {
            // Stored bytes at a path this build's parser does not read
            // (an earlier build captured it): refused with the reason,
            // never read range by range with nothing to record.
            pass.errors.push(refused_input(&plan.input.id, &reason));
            plan.failed = true;
            self.record_stop(
                &mut plan,
                polylogue_model::ChainFailure::refused(reason),
                pass,
            );
            self.finish_plan(plan, pass);
            return Ok(None);
        }
        if let Err(error) = self.restore_captured_authored(&plan, pass) {
            self.chain_failed(&mut plan, "authored restoration", error, pass);
            self.finish_plan(plan, pass);
            return Ok(None);
        }
        if let Err(error) = self.observe_local_references(&plan, pass, None) {
            self.chain_failed(&mut plan, "local references", error, pass);
            self.finish_plan(plan, pass);
            return Ok(None);
        }
        Ok(Some(plan))
    }

    /// The plan of a file as it is now. A file that changed after it was
    /// planned (a session being written) is planned again from its current
    /// state; one that changes again before it is read waits for the next
    /// pass, and one that cannot be read fails alone. The pass goes on with
    /// every other file either way.
    fn current_plan(
        &mut self,
        mut plan: Plan,
        pass: &mut Pass,
    ) -> Result<Option<Plan>, EngineError> {
        let mut planned_again = false;
        loop {
            match self.check_planned_file(&plan) {
                PlannedFile::Ready => return Ok(Some(plan)),
                PlannedFile::Unreadable(error) => {
                    pass.errors.push(
                        polylogue_model::Failure::new(plan.path.display(), &EngineError::Io(error))
                            .doing("read"),
                    );
                    plan.failed = true;
                    self.finish_plan(plan, pass);
                    return Ok(None);
                }
                PlannedFile::Changed => {}
            }
            let now = match std::fs::metadata(&plan.path) {
                Ok(metadata) if !planned_again && self.inputs.contains_key(&plan.path) => {
                    FileFacts::of(&metadata)
                }
                // Changing still, or gone: the next pass finds it as it is then.
                _ => {
                    self.retry_source(plan.path.clone(), pass);
                    return Ok(None);
                }
            };
            planned_again = true;
            // Planning counts the file's bytes into the build's total again.
            if has_reading(plan.origin)
                && let Some(build) = self.archive.index_build()
            {
                self.archive.record_build_bytes(
                    build
                        .bytes
                        .saturating_sub(plan.size.saturating_sub(plan.stored_upto)),
                    build.bytes_read,
                );
            }
            let Some(mut again) = self.plan_file(&plan.path, now, pass)? else {
                return Ok(None);
            };
            again.priority = plan.priority;
            again.storing_only |= plan.storing_only;
            plan = again;
        }
    }

    /// Runs plans on the parse pool, one job per input at a time, until
    /// every input is stored and parsed up to its size; then waits for the
    /// writer to commit.
    pub(crate) fn execute(&mut self, plans: Vec<Plan>, pass: &mut Pass) -> Result<(), EngineError> {
        self.execute_plans(plans, pass, false)
    }

    fn execute_plans(
        &mut self,
        plans: Vec<Plan>,
        pass: &mut Pass,
        recent_first: bool,
    ) -> Result<(), EngineError> {
        if plans.is_empty() && self.rollout_captures.is_empty() {
            return Ok(());
        }
        // A build keeps each input's work together. Plans that store new
        // bytes go first, the newest first, so capture does not wait for
        // stored chains to be read. Arrays run serially only after preceding
        // pool work has committed.
        let mut plans = plans;
        // With no installed index there is nothing to parse into, so no
        // parse is planned: files are stored, chains already stored stay
        // due, and the rebuild (which covers the archive up to the position
        // it starts at) or the incremental update after its install parses
        // them.
        if !self.archive.index_files()?.serves() {
            self.store_without_parsing(&mut plans);
        }
        // Recent discovery and replay already interleave origins by age.
        if !recent_first && self.archive.index_build().is_some() {
            let key = |plan: &Plan| {
                let stores =
                    matches!(plan.source, pool::Bytes::File) && plan.stored_upto < plan.size;
                (
                    plan.priority == Priority::Bulk,
                    !stores,
                    std::cmp::Reverse(
                        plan.facts
                            .filter(|_| stores)
                            .map_or(0, |facts| facts.mtime_ns),
                    ),
                )
            };
            plans.sort_by(|a, b| {
                key(a)
                    .cmp(&key(b))
                    .then_with(|| (&a.input.id, &a.path).cmp(&(&b.input.id, &b.path)))
            });
        } else if !recent_first {
            plans.sort_by_key(|plan| {
                let source_mtime = plan
                    .facts
                    .filter(|_| {
                        plan.priority == Priority::Live && matches!(plan.source, pool::Bytes::File)
                    })
                    .map(|facts| facts.mtime_ns);
                (
                    plan.priority == Priority::Bulk,
                    std::cmp::Reverse(source_mtime),
                    std::cmp::Reverse(plan.size),
                )
            });
        }
        let mut pooled = Vec::new();
        let mut replacements = Vec::new();
        let mut summarized_origins =
            (recent_first && self.recent_replay_pending).then(HashSet::new);
        let mut plans: std::collections::VecDeque<Plan> = plans.into();
        while let Some(plan) = plans.pop_front() {
            if self.archive.stop().is_cancelled() || self.poll_request() {
                break;
            }
            let admitted = self.admit(plan, pass)?;
            activity::progressed();
            let Some(mut plan) = admitted else {
                continue;
            };
            if plan.storing_only {
                pooled.push(plan);
                continue;
            }
            // A file read from its first byte over a chain whose parse holds
            // records stores its new bytes first and parses the chain again
            // as a replacement. One whose parse holds none (a first line
            // still being written) has nothing to replace: it is read on
            // from the first byte like any append.
            let store_first = matches!(plan.source, pool::Bytes::File)
                && plan.parse_pos == 0
                && plan.stored_upto > 0
                && !matches!(plan.change, Change::First | Change::Rewritten)
                && self
                    .inputs
                    .get(&plan.path)
                    .is_some_and(|st| st.parsed_upto > 0);
            if store_first {
                let later = later_paths(&plan, &plans);
                self.execute_pool(std::mem::take(&mut pooled), Vec::new(), &later, pass)?;
                if self.yielding() {
                    return Ok(());
                }
                if let Err(error) = self.store_plan(&mut plan, pass) {
                    if error.source_changed() {
                        self.retry_source(plan.path.clone(), pass);
                        continue;
                    }
                    pass.errors.push(
                        polylogue_model::Failure::new(plan.path.display(), &error)
                            .doing("store before re-parse"),
                    );
                    plan.failed = true;
                    self.finish_plan(plan, pass);
                    continue;
                }
            }
            if plan.replace || store_first {
                replacements.push(plan);
                continue;
            }
            if let Some(parser) = export_parser(&plan) {
                let later = later_paths(&plan, &plans);
                self.execute_pool_with_captures(
                    std::mem::take(&mut pooled),
                    Vec::new(),
                    &later,
                    pass,
                    recent_first,
                    &mut summarized_origins,
                )?;
                if self.yielding() {
                    return Ok(());
                }
                self.read_export(plan, parser, pass, &mut summarized_origins)?;
            } else {
                pooled.push(plan);
            }
        }
        self.execute_pool_with_captures(
            pooled,
            replacements,
            &[],
            pass,
            false,
            &mut summarized_origins,
        )?;
        if self.archive.stop().is_cancelled() {
            return Err(EngineError::Stopped);
        }
        Ok(())
    }

    /// Reads an export's items on this thread and records a failure on its
    /// chain. Pool work queued before it has committed.
    fn read_export(
        &mut self,
        mut plan: Plan,
        mut parser: Box<dyn ExportParser>,
        pass: &mut Pass,
        summarized_origins: &mut Option<HashSet<&'static str>>,
    ) -> Result<(), EngineError> {
        let _doing = activity::doing_on("reading an export", plan.path.display().to_string());
        if !self.load_stored(&mut plan)? {
            return Ok(());
        }
        let result = polylogue_model::caught(|| self.execute_export(&mut plan, &mut *parser, pass))
            .unwrap_or_else(|panic| Err(polylogue_model::ChainFailure::from(panic).into()));
        match result {
            Ok(()) => self.summarize_first_capture(summarized_origins, plan.origin.name)?,
            // A stop is no failure of the export: its committed
            // deliveries stay and the next parse continues after them.
            Err(EngineError::Stopped) => return Err(EngineError::Stopped),
            Err(error) if error.source_changed() => {
                self.retry_source(plan.path.clone(), pass);
                return Ok(());
            }
            Err(error) => self.chain_failed(&mut plan, "parse", error, pass),
        }
        self.finish_plan(plan, pass);
        Ok(())
    }

    /// Let the first committed reading of each discovered origin advance
    /// listings and directory context while the remaining files are read.
    fn summarize_first_capture(
        &self,
        summarized_origins: &mut Option<HashSet<&'static str>>,
        origin: &'static str,
    ) -> Result<(), EngineError> {
        if summarized_origins
            .as_mut()
            .is_some_and(|origins| origins.insert(origin))
        {
            self.writer.derive_committed_summaries()?;
        }
        Ok(())
    }

    /// Runs `plans` range by range and `chains` whole on the parse pool.
    /// Live inputs found meanwhile join it, except paths in `later`, which
    /// the caller plans itself afterwards; a live export is read after the
    /// pool's work has committed.
    pub(crate) fn execute_pool(
        &mut self,
        plans: Vec<Plan>,
        chains: Vec<Plan>,
        later: &[&Path],
        pass: &mut Pass,
    ) -> Result<(), EngineError> {
        self.execute_pool_with_captures(plans, chains, later, pass, false, &mut None)
    }

    fn execute_pool_with_captures(
        &mut self,
        plans: Vec<Plan>,
        chains: Vec<Plan>,
        later: &[&Path],
        pass: &mut Pass,
        early_export: bool,
        summarized_origins: &mut Option<HashSet<&'static str>>,
    ) -> Result<(), EngineError> {
        if plans.is_empty() && chains.is_empty() && self.rollout_captures.is_empty() {
            return Ok(());
        }
        if chains
            .iter()
            .any(|plan| !matches!(plan.change, Change::Reparse { .. }))
        {
            return Err(EngineError::internal("a replacement needs a stored chain"));
        }
        let mut active_chains = HashMap::<u64, PathBuf>::new();
        let result = (|| {
            let (done_tx, done_rx) = channel();
            let pool = Pool::start(
                self.config.workers,
                self.config.bytes_in_flight,
                self.writer.sender(),
                Arc::clone(&self.blobs),
                self.archive.clone(),
                done_tx,
                pool::ChainSettings {
                    read_memory: self.config.reader_memory_per_connection()?,
                    yielding: self.requests.as_ref().map_or_else(
                        || Arc::new(std::sync::atomic::AtomicBool::new(false)),
                        |requests| Arc::clone(&requests.yielding),
                    ),
                },
            );
            // Plans wait here and enter the pool a few at a time, so live inputs
            // that arrive meanwhile can go ahead of what is still waiting.
            let mut waiting: std::collections::VecDeque<Plan> = plans.into();
            let mut chains = chains;
            chains.sort_by_key(|plan| plan.priority == Priority::Bulk);
            let mut chains: std::collections::VecDeque<Plan> = chains.into();
            let mut initial_paths: HashSet<_> = waiting
                .iter()
                .chain(&chains)
                .map(|plan| plan.path.clone())
                .chain(
                    self.rollout_captures
                        .iter()
                        .map(|capture| capture.path.clone()),
                )
                .collect();
            let mut next_chain_id = 0u64;
            let mut live_captures = 0;
            let mut live_ranges = 0;
            let mut live_chains = 0;
            let mut ranges_since_chain = 0;
            let mut running: HashMap<PathBuf, Plan> = HashMap::new();
            // Plans whose range the writer refused for its content; their
            // failures are recorded once the pool's writes are flushed.
            let mut refused: Vec<(Plan, polylogue_model::ChainFailure)> = Vec::new();
            let mut outstanding = 0usize;
            let mut checked = Instant::now();
            let room = self.config.workers.max(1) * IN_POOL_PER_WORKER;
            let every = self.config.live_every;
            let mut stopping = false;
            let mut yielding = false;
            // Storing runs beside parsing: up to half the workers store
            // rollouts while the rest parse, so stored bytes do not wait for
            // the parse backlog and parsing does not wait for every input to
            // be stored.
            let capture_room = (self.config.workers / 2).max(1);
            // Let the newest rollouts start before a serial export without
            // delaying that export for the entire compressed backlog.
            let mut bulk_captures = if early_export {
                capture_room
            } else {
                usize::MAX
            };
            let mut progress = build_log::Progress::start(pass, pool.worker_cpu_seconds());
            // Rollout captures on workers, by path, with the input each names.
            let mut capturing: HashMap<PathBuf, String> = HashMap::new();
            // Live exports, read once the pool's work has committed.
            let mut exports: std::collections::VecDeque<(Plan, Box<dyn ExportParser>)> =
                std::collections::VecDeque::new();
            'work: loop {
                if !yielding && self.poll_request() {
                    yielding = true;
                    waiting.clear();
                    chains.clear();
                    exports.clear();
                    self.rollout_captures.clear();
                    // No worker read these jobs. The next turn revalidates them;
                    // chunks already in hand keep their normal commit and ACK.
                    outstanding -= self.cancel_pool(&pool, &mut active_chains, &mut capturing);
                }
                if !stopping && self.archive.stop().is_cancelled() {
                    // What workers are parsing commits; nothing else starts.
                    stopping = true;
                    waiting.clear();
                    chains.clear();
                    exports.clear();
                    self.rollout_captures.clear();
                    outstanding -= self.cancel_pool(&pool, &mut active_chains, &mut capturing);
                }
                if !stopping && !yielding && !initial_paths.is_empty() && checked.elapsed() >= every
                {
                    checked = Instant::now();
                    // Drain the work this run was started to do, even when
                    // there is a steady supply of new live input.
                    let queued: Vec<_> = self
                        .rollout_captures
                        .iter()
                        .map(|capture| (capture.path.clone(), capture.priority))
                        .collect();
                    let mut busy: HashSet<_> = running
                        .keys()
                        .map(PathBuf::as_path)
                        .chain(waiting.iter().map(|plan| plan.path.as_path()))
                        .chain(chains.iter().map(|plan| plan.path.as_path()))
                        .chain(active_chains.values().map(PathBuf::as_path))
                        .chain(capturing.keys().map(PathBuf::as_path))
                        .chain(exports.iter().map(|(plan, _)| plan.path.as_path()))
                        .chain(queued.iter().filter_map(|(path, priority)| {
                            (bulk_captures > 0 || *priority == Priority::Live)
                                .then_some(path.as_path())
                        }))
                        .collect();
                    initial_paths.retain(|path| busy.contains(path.as_path()));
                    let live = if initial_paths.is_empty() {
                        Ok(Vec::new())
                    } else {
                        busy.extend(queued.iter().map(|(path, _)| path.as_path()));
                        busy.extend(later.iter().copied());
                        self.live_plans(&busy, pass)
                    };
                    match live {
                        Ok(live) => {
                            for plan in live.into_iter().rev() {
                                if plan.storing_only {
                                    waiting.push_front(plan);
                                } else if plan.replace {
                                    chains.push_front(plan);
                                } else if let Some(parser) = export_parser(&plan) {
                                    exports.push_front((plan, parser));
                                } else {
                                    waiting.push_front(plan);
                                }
                            }
                        }
                        Err(e) => pass
                            .errors
                            .push(polylogue_model::Failure::new("live inputs", &e)),
                    }
                }
                while !stopping && !yielding && outstanding < room && capturing.len() < capture_room
                {
                    // One input is captured or read by one worker at a time.
                    let eligible = |capture: &compressed::RolloutCapture| {
                        (bulk_captures > 0 || capture.priority == Priority::Live)
                            && !capturing.contains_key(&capture.path)
                            && !capturing.values().any(|input| *input == capture.input)
                            && !self.reparsing.contains_key(&capture.path)
                            && !running.contains_key(&capture.path)
                            && !running.values().any(|plan| plan.input.id == capture.input)
                    };
                    let initial = || {
                        self.rollout_captures.iter().position(|capture| {
                            initial_paths.contains(&capture.path) && eligible(capture)
                        })
                    };
                    let index = if live_captures >= LIVE_BURST && !initial_paths.is_empty() {
                        initial().or_else(|| self.rollout_captures.iter().position(eligible))
                    } else {
                        self.rollout_captures.iter().position(eligible)
                    };
                    let Some(index) = index else {
                        break;
                    };
                    let capture = self
                        .rollout_captures
                        .remove(index)
                        .expect("a queued capture");
                    let (path, input) = (capture.path.clone(), capture.input.clone());
                    if capture.priority == Priority::Bulk {
                        bulk_captures -= 1;
                    }
                    live_captures = if initial_paths.contains(&path) {
                        0
                    } else {
                        (live_captures + 1).min(LIVE_BURST)
                    };
                    if !pool.submit_capture(capture) {
                        break;
                    }
                    capturing.insert(path, input);
                    outstanding += 1;
                }
                // Plans of an input being captured wait for its new bytes.
                while !stopping && !yielding && outstanding < room {
                    let range_eligible =
                        |plan: &Plan| !capturing.values().any(|input| *input == plan.input.id);
                    let initial = || {
                        waiting.iter().position(|plan| {
                            initial_paths.contains(&plan.path) && range_eligible(plan)
                        })
                    };
                    let range = if live_ranges >= LIVE_BURST && !initial_paths.is_empty() {
                        initial().or_else(|| waiting.iter().position(range_eligible))
                    } else {
                        waiting.iter().position(range_eligible)
                    };
                    let chain = if range.is_none() || ranges_since_chain >= LIVE_BURST {
                        let eligible = |chain: &Plan| {
                            !self.reparsing.contains_key(&chain.path)
                                && !running.contains_key(&chain.path)
                                && !waiting.iter().any(|range| range.path == chain.path)
                                && !capturing.values().any(|input| *input == chain.input.id)
                        };
                        let initial = || {
                            chains.iter().position(|chain| {
                                initial_paths.contains(&chain.path) && eligible(chain)
                            })
                        };
                        if live_chains >= LIVE_BURST && !initial_paths.is_empty() {
                            initial().or_else(|| chains.iter().position(eligible))
                        } else {
                            chains.iter().position(eligible)
                        }
                    } else {
                        None
                    };
                    if let Some(index) = chain {
                        let plan = &chains[index];
                        // As older work waits for space, let submitted jobs drain.
                        if outstanding > 0 && !pool.has_room(plan.size - plan.parse_pos) {
                            break;
                        }
                        let plan = chains.remove(index).expect("waiting chain");
                        let path = plan.path.clone();
                        let id = next_chain_id;
                        next_chain_id += 1;
                        if !pool.submit_chain(id, plan) {
                            break;
                        }
                        *self.reparsing.entry(path.clone()).or_default() += 1;
                        live_chains = if initial_paths.contains(&path) {
                            0
                        } else {
                            (live_chains + 1).min(LIVE_BURST)
                        };
                        active_chains.insert(id, path);
                        outstanding += 1;
                        ranges_since_chain = 0;
                        continue;
                    }
                    let Some(index) = range else {
                        break;
                    };
                    let mut plan = waiting.remove(index).expect("a waiting plan");
                    if self.poll_request() {
                        waiting.push_front(plan);
                        continue 'work;
                    }
                    if plan.finished() {
                        self.finish_plan(plan, pass);
                        continue;
                    }
                    // Leave the loop free to take a writer reply or notice a
                    // changed path whenever another range occupies the memory.
                    // This also applies to later ranges of an already started
                    // file, whose next record may be larger than the last.
                    let (start, end) = plan.next_range();
                    if outstanding > 0 && !pool.has_room(end - start) {
                        waiting.insert(index, plan);
                        break;
                    }
                    if !self.load_stored(&mut plan)? {
                        continue;
                    }
                    if plan.finished() {
                        self.finish_plan(plan, pass);
                        continue;
                    }
                    let (start, end) = plan.next_range();
                    if outstanding > 0 && !pool.has_room(end - start) {
                        waiting.insert(index, plan);
                        break;
                    }
                    let mut job = plan.next_job();
                    if matches!(job.source, pool::Bytes::File) {
                        let mut context = self.source_read_context(
                            &job.path,
                            &job.input.format,
                            polylogue_store::capture_read::ReadRoute::NativeCapture,
                        );
                        context.facts = plan.facts;
                        job.source_read = Some(context);
                    }
                    let bytes = job.end - job.start;
                    if !pool.submit(job) {
                        // Stopped while waiting for room; the loop's next turn
                        // takes back what is queued.
                        break;
                    }
                    pass.bytes_read += bytes;
                    outstanding += 1;
                    ranges_since_chain = (ranges_since_chain + 1).min(LIVE_BURST);
                    live_ranges = if initial_paths.contains(&plan.path) {
                        0
                    } else {
                        (live_ranges + 1).min(LIVE_BURST)
                    };
                    running.insert(plan.path.clone(), plan);
                }
                if outstanding == 0 {
                    break;
                }
                progress.record(self, pass, || pool.worker_cpu_seconds());
                let d = match done_rx.recv_timeout(every.max(Duration::from_millis(10))) {
                    Ok(d) => d,
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                };
                outstanding -= 1;
                activity::progressed();
                progress.file_done(self, pass);
                let d = match d {
                    pool::Finished::Range(done) => *done,
                    pool::Finished::Chain(done) => {
                        active_chains.remove(&done.id);
                        pass.bytes_read += done.bytes_read;
                        let committed = matches!(&done.written, Ok(Some(_)));
                        let origin = done.plan.origin.name;
                        self.finish_chain(done.plan, done.written, pass);
                        if committed {
                            self.summarize_first_capture(summarized_origins, origin)?;
                        }
                        continue;
                    }
                    pool::Finished::Captured(captured) => {
                        capturing.remove(&captured.path);
                        let path = captured.path.clone();
                        let plan = match self.captured_rollout(*captured, pass) {
                            Ok(Some(plan)) if !stopping && !yielding => plan,
                            Ok(_) => continue,
                            Err(error) => {
                                pass.errors.push(
                                    polylogue_model::Failure::new(path.display(), &error)
                                        .doing("capture"),
                                );
                                continue;
                            }
                        };
                        // Its bytes are durable: its reading goes next, in
                        // place of any older plan of the same input.
                        waiting.retain(|queued| queued.input.id != plan.input.id);
                        chains.retain(|queued| queued.input.id != plan.input.id);
                        if let Some(plan) = self.admit(plan, pass)? {
                            if plan.replace {
                                chains.push_front(plan);
                            } else {
                                waiting.push_front(plan);
                            }
                        }
                        continue;
                    }
                };
                let Some(mut plan) = running.remove(&d.path) else {
                    continue;
                };
                pass.bytes_read += d.capture.prefix_bytes;
                pass.file_capture.add(d.capture);
                if d.cancelled {
                    pass.bytes_stored += d.stored;
                    if let Some(error) = &d.error {
                        pass.errors
                            .push(polylogue_model::Failure::new(d.path.display(), error));
                    }
                    continue;
                }
                if d.write_failed && d.content_refused {
                    // Reading this range again is refused again: the chain stops
                    // at its cursor, failed with the writer's reason, until the
                    // bytes or the reading change.
                    if let Some(chain) = d.chain {
                        plan.parser_chain = Some(chain);
                        if d.end > plan.stored_upto {
                            plan.stored_upto = d.end;
                            plan.storing_started = true;
                        }
                    }
                    let failure = polylogue_model::ChainFailure::malformed(match &d.error {
                        Some(error) => format!("the writer refused its rows: {error}"),
                        None => "the writer refused its rows".to_owned(),
                    });
                    refused.push((plan, failure));
                    continue;
                }
                if d.write_failed {
                    if let Some(error) = &d.error {
                        pass.errors
                            .push(polylogue_model::Failure::new(d.path.display(), error));
                    }
                    if plan.tracked {
                        self.refresh_confirmed_input(&plan.path)?;
                    }
                    continue;
                }
                pass.bytes_stored += d.stored;
                pass.bytes_read += d.extra_source_read;
                match &d.error {
                    // Replaced or rewritten since it was planned: the file is
                    // planned again, from what it then holds, by the next
                    // pass, which starts at once.
                    Some(e) if e.source_changed() => self.retry_source(d.path.clone(), pass),
                    Some(e) => pass
                        .errors
                        .push(polylogue_model::Failure::new(d.path.display(), e)),
                    None => {}
                }
                let parsed = has_reading(plan.origin);
                let committed = parsed && d.error.is_none() && d.parsed_upto > plan.parse_pos;
                let origin = plan.origin.name;
                if parsed {
                    self.archive
                        .advance_build_bytes(d.parsed_upto.saturating_sub(plan.parse_pos));
                }
                plan.apply(d, parsed);
                if plan.finished() {
                    self.finish_plan(plan, pass);
                } else {
                    // The next part of the same input keeps its place.
                    waiting.push_front(plan);
                }
                if committed {
                    self.summarize_first_capture(summarized_origins, origin)?;
                }
            }
            drop(pool);
            pass.record_writes(self.flush_writes()?);
            for (mut plan, failure) in refused {
                self.record_failure(&mut plan, failure, pass);
                self.finish_plan(plan, pass);
            }
            for (plan, parser) in exports {
                if self.archive.stop().is_cancelled() || self.yielding() {
                    break;
                }
                self.read_export(plan, parser, pass, summarized_origins)?;
            }
            Ok(())
        })();
        for path in active_chains.into_values() {
            self.finish_chain_path(&path);
        }
        result
    }

    fn cancel_pool(
        &mut self,
        pool: &Pool,
        active_chains: &mut HashMap<u64, PathBuf>,
        capturing: &mut HashMap<PathBuf, String>,
    ) -> usize {
        let cancelled = pool.cancel_queued();
        let count = cancelled.ranges + cancelled.chains.len() + cancelled.captures.len();
        for (id, plan) in cancelled.chains {
            active_chains.remove(&id);
            self.finish_chain_path(&plan.path);
        }
        // Not yet read: the next pass finds these files again.
        for capture in cancelled.captures {
            capturing.remove(&capture.path);
        }
        count
    }

    fn finish_chain(
        &mut self,
        plan: Plan,
        written: Result<Option<u64>, EngineError>,
        pass: &mut Pass,
    ) {
        self.finish_chain_path(&plan.path);
        match written {
            Ok(Some(written)) => {
                pass.messages_written += written;
                self.finish_plan(plan, pass);
            }
            Ok(None) | Err(EngineError::Stopped) => {}
            Err(error) => {
                pass.errors.push(
                    polylogue_model::Failure::new(plan.path.display(), &error).doing("re-parse"),
                );
            }
        }
    }

    fn finish_chain_path(&mut self, path: &Path) {
        let count = self.reparsing.get_mut(path).expect("running chain path");
        *count -= 1;
        if *count == 0 {
            self.reparsing.remove(path);
        }
    }

    /// Finished inputs keep their cursors; an append restores the committed checkpoint.
    pub(crate) fn finish_plan(&mut self, plan: Plan, pass: &mut Pass) {
        // A parse that failed before the plan stored the rest of the file
        // fails at the length the plan left stored: reading those bytes
        // again would meet the same failure.
        if let Some((failure, at)) = plan.failed_at.clone()
            && plan.stored_upto > at
            && let Err(error) = self.send_failure(&plan, failure, pass)
        {
            polylogue_store::log!(
                warning,
                "{}: recording the failure at the stored length: {error}",
                plan.path.display()
            );
        }
        if !plan.tracked {
            return;
        }
        if let Some(st) = self.inputs.get_mut(&plan.path) {
            let new_chain = matches!(plan.change, Change::First | Change::Rewritten);
            if new_chain && plan.failed && !plan.storing_started {
                // Planning a rewrite does not replace the committed checkpoint.
                // A failed first read leaves its facts and parser intact.
                st.unread = plan.facts;
                return;
            }
            if new_chain {
                st.stored = plan.stored_upto;
                st.parsed_upto = 0;
                st.parsed = false;
                st.chain = plan.parser_chain;
            } else {
                st.stored = plan.stored_upto.max(st.stored);
                if let Some(chain) = plan.parser_chain {
                    st.chain = Some(chain);
                }
            }
            if plan.failure_recorded {
                // The parse state holds the failure at the stored length, so
                // the chain waits for changed bytes or a new reading like a
                // chain that waits for a record to finish.
                st.unread = None;
                st.facts = plan.facts;
                st.parsed = true;
                st.parsed_upto = plan.parse_pos;
                st.waiting = true;
                return;
            }
            if plan.failed {
                // Tried again when the bytes change; the facts stay old, so
                // a change is still seen as one.
                st.waiting = false;
                st.unread = plan.facts;
                return;
            }
            st.unread = None;
            st.facts = plan.facts;
            st.parsed_upto = if has_reading(plan.origin) {
                plan.parse_pos.min(plan.size)
            } else {
                0
            };
            st.parsed = has_reading(plan.origin) && (!plan.storing_only || st.parsed);
            st.waiting = plan.waiting;
        }
    }

    /// Runs passes after changes under watched locations, until stopped or,
    /// for [`Lifetime::UntilIdle`],
    /// until a pass ends with no work pending and nothing queued. Without
    /// sources (`reads_sources` off) nothing is watched: the first pass
    /// parses and derives what the archive stores, and later passes run only
    /// for imports.
    pub fn run(
        &mut self,
        tx: crossbeam_channel::Sender<LoopMsg>,
        rx: crossbeam_channel::Receiver<LoopMsg>,
        status: &Arc<SharedLoopStatus>,
        lifetime: Lifetime,
        ready: impl FnOnce(),
    ) -> Result<RunSummary, EngineError> {
        self.watcher = if self.config.reads_sources {
            Some(watch::Roots::new(&self.config, tx.clone())?)
        } else {
            None
        };
        self.wake = Some(tx.clone());
        self.requests = Some(Requests::new(rx));
        // The stop request wakes a loop waiting between passes.
        let stop = self.archive.stop().clone();
        let _stop_wake = stop.on_cancel(move || {
            let _ = tx.send(LoopMsg::Stop);
        });
        ready();
        polylogue_store::cancellation::under(&stop, || self.run_passes(status, lifetime))
    }

    fn run_passes(
        &mut self,
        status: &Arc<SharedLoopStatus>,
        lifetime: Lifetime,
    ) -> Result<RunSummary, EngineError> {
        let busy = |busy: bool| {
            status.update(|status| status.busy = busy);
        };
        let mut summary = RunSummary::default();
        let mut discover = true;
        // What the last failed turn failed with, by subject, cause and code
        // (not by sentence). A turn failing again with the same failures is
        // a repeat: an idle run ends on it, and the daemon waits for a
        // change unless every failure passes by itself, which is tried again
        // after `live_every`.
        let mut failed_with: Option<Vec<(String, polylogue_model::Cause, polylogue_model::Code)>> =
            None;
        let mut repeated;
        let mut waits_for_change;
        let mut changed = std::collections::BTreeSet::new();
        let mut watch_errors = Vec::new();
        loop {
            if self.archive.stop().is_cancelled() {
                return Ok(self.stopped(summary));
            }
            discover |= self.take_watched(&mut changed, &mut watch_errors);
            discover |= self.source_reconciliation_due();
            busy(true);
            let pending;
            self.planned.clear();
            let mut completed = false;
            let doing = activity::doing("running a pass");
            let mut progress = PassProgress::new();
            let mut finished = match self.one_pass_with_progress(discover, &changed, &mut progress)
            {
                Err(EngineError::Stopped) => {
                    // Writes the pass queued before stopping are committed.
                    progress.enter("committing changes");
                    match self.flush_writes() {
                        Ok(report) => summary.work.record_writes(report),
                        Err(error) => summary
                            .work
                            .errors
                            .push(polylogue_model::Failure::of(&error)),
                    }
                    let mut stopped = Pass::default();
                    progress.finish(&mut stopped);
                    self.finish_writer_work(&mut stopped, "stopped");
                    summary.work.archive_write.add(stopped.archive_write);
                    return Ok(self.stopped(summary));
                }
                Ok((pass, seen)) => {
                    // Imports a build answered while it ran.
                    summary.imports += std::mem::take(&mut self.imports_during_build);
                    let yielded = self.yielding();
                    pending = pass.capture_pending
                        || yielded
                        || self
                            .watcher
                            .as_ref()
                            .is_some_and(watch::Roots::has_deferred);
                    if yielded {
                        // Reload committed cursors after answering the request,
                        // retaining this scope's unfinished planning page.
                        self.discard_confirmed_progress();
                    }
                    completed = true;
                    if pass.capture_pending || yielded {
                        changed.extend(seen);
                    } else {
                        changed.clear();
                    }
                    discover = false;
                    failed_with = None;
                    repeated = false;
                    waits_for_change = false;
                    pass
                }
                Err(e) => {
                    // A failed turn cannot show that bytes previously held in the
                    // spool were confirmed. Only a completed pass updates it.
                    pending = self.pass_open
                        || self.captures.pending()
                        || !self.source_retries.is_empty()
                        || discover
                        || !changed.is_empty();
                    let errors = if matches!(
                        &e,
                        EngineError::Store(polylogue_store::StoreError::ScopeChanged)
                    ) {
                        Vec::new()
                    } else {
                        vec![polylogue_model::Failure::of(&e)]
                    };
                    let mut failed = Pass {
                        full_scans: u64::from(discover && self.config.reads_sources),
                        errors,
                        capture_pending: pending,
                        ..Pass::default()
                    };
                    progress.enter("committing changes");
                    match self.flush_writes() {
                        Ok(report) => failed.record_writes(report),
                        Err(error) => failed.errors.push(polylogue_model::Failure::of(&error)),
                    }
                    let keys: Vec<_> = failed
                        .errors
                        .iter()
                        .map(|failure| {
                            let (subject, cause, code) = failure.key();
                            (subject.to_owned(), cause, code)
                        })
                        .collect();
                    repeated = failed_with.as_ref() == Some(&keys);
                    waits_for_change = repeated
                        && keys
                            .iter()
                            .any(|(_, cause, _)| *cause != polylogue_model::Cause::Transient);
                    failed_with = Some(keys);
                    failed
                }
            };
            progress.finish(&mut finished);
            self.finish_writer_work(
                &mut finished,
                if completed { "completed" } else { "failed" },
            );
            drop(doing);
            finished.errors.append(&mut watch_errors);
            let planned = std::mem::take(&mut self.planned);
            self.failure_log.pass_ended(
                &finished.errors,
                crate::failure_log::Looked {
                    files: &planned,
                    walked: completed && finished.full_scans > 0,
                    completed,
                },
            );
            summary.passes += 1;
            summary.work.add(finished.clone());
            finished.errors = self.failure_log.errors();
            status.update(|s| {
                s.full_scans += finished.full_scans;
                if finished.full_scans > 0
                    || finished.inputs_seen > 0
                    || finished.inputs_changed > 0
                    || s.last_pass.capture_pending
                    || finished.capture_pending
                    || !finished.errors.is_empty()
                    || !s.last_pass.errors.is_empty()
                    || !finished.archive_write.is_empty()
                    || s.passes == 0
                {
                    s.last_pass = finished;
                    s.last_pass_at =
                        polylogue_model::Timestamp::from_unix_ms(self.config.clock.now_ms());
                }
                s.passes += 1;
                s.busy = pending;
            });
            if lifetime == Lifetime::UntilIdle {
                // A repeated failure has already been reported. The full
                // discovery request may still be set because neither turn
                // finished it.
                if repeated {
                    return Ok(self.stopped(summary));
                }
                // Work queued while the pass ran (imports, changes the
                // watcher saw) is taken now; with none, the loop is idle. A
                // capture that continues gets `live_every` before the next pass.
                let mut more = pending;
                if more {
                    match self
                        .requests
                        .as_mut()
                        .expect("running inbox")
                        .recv_timeout(self.config.live_every)
                    {
                        Ok(LoopMsg::Stop) | Err(RecvTimeoutError::Disconnected) => {
                            return Ok(self.stopped(summary));
                        }
                        Ok(message) => {
                            self.answer(message, &busy, pending, &mut summary);
                        }
                        Err(RecvTimeoutError::Timeout) => {}
                    }
                }
                let mut searched = false;
                loop {
                    loop {
                        match self.requests.as_mut().expect("running inbox").try_recv() {
                            Ok(LoopMsg::Stop)
                            | Err(crossbeam_channel::TryRecvError::Disconnected) => {
                                return Ok(self.stopped(summary));
                            }
                            Ok(message) => {
                                more = true;
                                self.answer(message, &busy, pending, &mut summary);
                            }
                            Err(crossbeam_channel::TryRecvError::Empty) => break,
                        }
                    }
                    let watch_requested_discovery =
                        self.take_watched(&mut changed, &mut watch_errors);
                    discover |= watch_requested_discovery;
                    more |= watch_requested_discovery || !changed.is_empty();
                    if more {
                        break;
                    }
                    if searched {
                        return Ok(self.stopped(summary));
                    }

                    // Search may finish after another input reached the
                    // watcher. Check for it before declaring the run idle.
                    let _doing = activity::doing("finishing search");
                    let began = Instant::now();
                    let search = self.writer.finish_search();
                    summary.work.seconds += began.elapsed().as_secs_f64();
                    if let Err(error) = search {
                        if !self.archive.stop().is_cancelled() {
                            summary
                                .work
                                .errors
                                .push(polylogue_model::Failure::new("finishing search", &error));
                        }
                        return Ok(self.stopped(summary));
                    }
                    searched = true;
                }
                continue;
            }
            let requests = self.requests.as_mut().expect("running inbox");
            let mut msg = if !self.config.reads_sources && (!pending || waits_for_change) {
                requests.recv()
            } else if waits_for_change {
                let remaining = self
                    .last_source_walk
                    .map_or(SOURCE_RECONCILE_EVERY, |walk| {
                        SOURCE_RECONCILE_EVERY.saturating_sub(walk.elapsed())
                    });
                requests.recv_timeout(remaining)
            } else {
                requests.recv_timeout(self.config.live_every)
            };
            let burst = Instant::now();
            loop {
                match msg {
                    Ok(LoopMsg::Stop) | Err(RecvTimeoutError::Disconnected) => {
                        return Ok(self.stopped(summary));
                    }
                    Ok(message) => {
                        self.answer(message, &busy, pending, &mut summary);
                    }
                    Err(RecvTimeoutError::Timeout) => {}
                }
                if !self.config.reads_sources || burst.elapsed() > COALESCE {
                    break;
                }
                // Pending captures continue after queued requests, without
                // waiting for a watcher event or a coalescing delay.
                if pending {
                    msg = self
                        .requests
                        .as_mut()
                        .expect("running inbox")
                        .try_recv()
                        .map_err(|e| match e {
                            crossbeam_channel::TryRecvError::Empty => RecvTimeoutError::Timeout,
                            crossbeam_channel::TryRecvError::Disconnected => {
                                RecvTimeoutError::Disconnected
                            }
                        });
                    if matches!(msg, Err(RecvTimeoutError::Timeout)) {
                        break;
                    }
                    continue;
                }
                // Coalesce a burst of file events into one pass.
                msg = self
                    .requests
                    .as_mut()
                    .expect("running inbox")
                    .recv_timeout(Duration::from_millis(200));
                if matches!(msg, Err(RecvTimeoutError::Timeout)) {
                    break;
                }
            }
        }
    }

    /// Moves what the watcher saw into `changed`; true when it asks for a
    /// full scan. Without sources there is no watcher and nothing changes.
    fn take_watched(
        &mut self,
        changed: &mut std::collections::BTreeSet<PathBuf>,
        errors: &mut Vec<polylogue_model::Failure>,
    ) -> bool {
        let reconcile = self.source_reconciliation_due();
        let Some(watcher) = self.watcher.as_mut() else {
            return false;
        };
        let changes = watcher.take();
        let mut full = changes.full;
        if (reconcile || changes.full || !changes.paths.is_empty())
            && let Err(error) = watcher.refresh(&self.config)
        {
            errors.push(polylogue_model::Failure::new(
                "source watch",
                &EngineError::from(error),
            ));
            full = true;
        }
        errors.extend(changes.errors);
        changed.extend(
            changes
                .paths
                .into_iter()
                .map(|path| collect::database_path(&self.config, &path).unwrap_or(path)),
        );
        full
    }

    /// Answers one message other than `Stop`, adding an import's work to
    /// `summary`.
    pub(crate) fn answer(
        &mut self,
        message: LoopMsg,
        busy: &impl Fn(bool),
        pending: bool,
        summary: &mut RunSummary,
    ) {
        let LoopMsg::Import {
            paths,
            format,
            dry_run,
            authorship,
            parent,
            reply,
        } = message
        else {
            return;
        };
        if let Some(requests) = &mut self.requests {
            requests.serving = true;
            requests
                .yielding
                .store(false, std::sync::atomic::Ordering::Release);
        }
        // Queue waits belong to the producing transport. Once the import
        // is taken, the engine owns completion and its ACK.
        let report = parent
            .as_ref()
            .map_or(Ok(()), |parent| parent.check())
            .map_err(ImportFailure::Parent)
            .and_then(|()| {
                busy(true);
                let options = ImportOptions {
                    authorship: Some(authorship),
                    origin: format,
                    dry_run,
                };
                let report = self
                    .import_with_options(&paths, &options)
                    .map_err(ImportFailure::Import);
                busy(pending);
                report
            });
        if let Some(requests) = &mut self.requests {
            requests.serving = false;
        }
        summary.imports += 1;
        match &report {
            Ok(report) => summary.work.add(report.pass.clone()),
            Err(ImportFailure::Import(error)) => summary
                .work
                .errors
                .push(polylogue_model::Failure::new("import", error)),
            Err(ImportFailure::Parent(_)) => {}
        }
        let _ = reply.send(report);
    }

    fn stopped(&mut self, mut summary: RunSummary) -> RunSummary {
        summary.imports += std::mem::take(&mut self.imports_during_build);
        self.captures = Databases::default();
        self.wake = None;
        self.requests = None;
        self.watcher = None;
        self.pass_open = false;
        self.stored_planning = None;
        summary
    }
}

/// Whether the file at `path` differs from the facts its input was last
/// read or refused at. A file that is gone is left to discovery.
fn changed_since_read(path: &Path, st: &InputState) -> bool {
    std::fs::metadata(path).is_ok_and(|meta| st.unread.or(st.facts) != Some(FileFacts::of(&meta)))
}

/// Whether parsing a chain from its first byte replaces the parse it has.
/// A parse at the current version that holds no complete record yet (a
/// first line still being written) has nothing to replace: reading from the
/// first byte continues it, where its state already stands.
fn replaces(state: &polylogue_model::chain::ChainState, origin: &OriginSpec) -> bool {
    match state {
        polylogue_model::chain::ChainState::Unparsed => false,
        polylogue_model::chain::ChainState::Parsed {
            version,
            parsed_to: 0,
            ..
        } => *version != origin.parse_version(),
        _ => true,
    }
}

/// A stored input at a path this build's parser does not read: refused for
/// its bytes, with the reason.
fn refused_input(input: &str, reason: &str) -> polylogue_model::Failure {
    polylogue_model::Failure::stated(
        format_args!("refuse stored input {input}"),
        polylogue_model::Cause::Content,
        polylogue_model::Code::Import,
        reason,
    )
}

#[cfg(test)]
mod tests;
