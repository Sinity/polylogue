//! One pass of the loop: capture what changed, then parse stored chains
//! pending a parse, newest first ([`crate::catch_up`]); and the loop that
//! runs passes.

use crate::plan::{InputState, Plan, batch, input_key, span, whole};
use crate::source_read::PlannedFile;
use crate::*;
use crossbeam_channel::RecvTimeoutError;
use polylogue_sources::export::ExportParser;
use polylogue_store::{
    Batch,
    activity::{self, ActivityGuard},
};
use std::collections::BTreeSet;

/// Result of one watched-source and catch-up turn.
struct TurnOutcome {
    pass: Pass,
    /// Watched paths still needing a turn (populated only when the watched-file
    /// phase yielded before finishing). Empty once all watched files and
    /// unlinks have been handled, even if catch-up or group recomputation still
    /// has pending work.
    remaining: HashSet<PathBuf>,
    /// True once all watched files and unlinks for this turn were processed.
    watched_finished: bool,
}

impl TurnOutcome {
    fn watched_done(pass: Pass) -> Self {
        Self {
            pass,
            remaining: HashSet::new(),
            watched_finished: true,
        }
    }

    fn yielded(pass: Pass, remaining: HashSet<PathBuf>) -> Self {
        Self {
            pass,
            remaining,
            watched_finished: false,
        }
    }
}

/// The loop has one current phase. Worker and per-root work can report
/// nested activity without counting the same time twice.
struct PassProgress {
    phase: &'static str,
    began: Instant,
    doing: ActivityGuard,
    /// The pass's record in `status.work` and its running part.
    pass_stage: activity::StageHandle,
    stage: activity::StageHandle,
    stages: Vec<(&'static str, Duration)>,
}

impl PassProgress {
    fn new() -> Self {
        let phase = "preparing the pass";
        let pass_stage =
            activity::StageHandle::start_recurring(polylogue_model::missing::stages::CHECKING);
        Self {
            phase,
            began: Instant::now(),
            doing: activity::doing(phase),
            stage: pass_stage.child(phase),
            pass_stage,
            stages: Vec::new(),
        }
    }

    fn enter(&mut self, phase: &'static str) {
        if self.phase != phase {
            self.record(Instant::now());
            self.phase = phase;
            self.doing = activity::doing(phase);
            self.stage = self.pass_stage.child(phase);
        }
    }

    fn record(&mut self, now: Instant) {
        let elapsed = now.duration_since(self.began);
        if let Some((_, total)) = self
            .stages
            .iter_mut()
            .find(|(phase, _)| *phase == self.phase)
        {
            *total += elapsed;
        } else {
            self.stages.push((self.phase, elapsed));
        }
        self.began = now;
    }

    fn finish(mut self, pass: &mut Pass) {
        self.record(Instant::now());
        pass.stages = self
            .stages
            .into_iter()
            .map(|(phase, elapsed)| (phase.into(), elapsed.as_millis() as f64 / 1000.0))
            .collect();
        pass.seconds = pass.stages.iter().map(|(_, seconds)| seconds).sum();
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
pub(crate) const SOURCE_RECONCILE_EVERY: Duration = Duration::from_secs(5 * 60);

#[derive(Default)]
struct FileNotices {
    paths: BTreeSet<PathBuf>,
    last: Option<PathBuf>,
}

impl FileNotices {
    fn take_turn(&mut self) -> BTreeSet<PathBuf> {
        use std::collections::btree_set::Range;
        use std::io::ErrorKind::{NotADirectory, NotFound};
        use std::ops::Bound::{Excluded, Included, Unbounded};
        // An unfinished file can return to the set. Advance past it so
        // the next turn also reaches later paths.
        let mut skipped = Vec::new();
        let mut take_files = |paths: Range<'_, PathBuf>| {
            paths
                .filter(|path| match path.symlink_metadata() {
                    Ok(metadata) if metadata.is_file() => true,
                    // Nonfiles and gone paths still belong to the ordinary
                    // pass. Other stat failures can be retried in this queue.
                    Ok(_) => {
                        skipped.push((*path).clone());
                        false
                    }
                    Err(error) if matches!(error.kind(), NotFound | NotADirectory) => {
                        skipped.push((*path).clone());
                        false
                    }
                    Err(_) => false,
                })
                .take(LIVE_BURST)
                .cloned()
                .collect::<BTreeSet<_>>()
        };
        let after = self.last.as_ref().map_or(Unbounded, Excluded);
        let mut selected = take_files(self.paths.range::<PathBuf, _>((after, Unbounded)));
        if selected.is_empty()
            && let Some(last) = &self.last
        {
            selected = take_files(self.paths.range::<PathBuf, _>((Unbounded, Included(last))));
        }
        for path in selected.iter().chain(&skipped) {
            self.paths.remove(path);
        }
        self.last = selected.last().cloned();
        selected
    }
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

/// The path a stored chain's parser is chosen by: the recorded path bytes,
/// or the recorded text when no bytes were recorded. Upkeep and the rebuild
/// both choose by it, so both read a chain with the same parser.
pub(crate) fn recorded_path(source: &polylogue_store::read::StoredSource) -> Option<PathBuf> {
    use std::os::unix::ffi::OsStringExt;
    source
        .path_bytes
        .clone()
        .map(|bytes| PathBuf::from(std::ffi::OsString::from_vec(bytes)))
        .or_else(|| source.path.clone().map(PathBuf::from))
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
            live_until: None,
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

    fn queued(&mut self) -> Option<LoopMsg> {
        let pending = self.pending.take();
        if pending.is_some() {
            self.yielding
                .store(false, std::sync::atomic::Ordering::Release);
        }
        pending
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
                "source pass: outcome={outcome} elapsed_s={:.3} inputs_seen={} inputs_changed={} bytes_read={} bytes_stored={} messages_written={} sessions_derived={} more_work={} errors={} phases_s={:?} archive_write={work:?}",
                pass.seconds,
                pass.inputs_seen,
                pass.inputs_changed,
                pass.bytes_read,
                pass.bytes_stored,
                pass.messages_written,
                pass.sessions_derived,
                pass.more_work,
                pass.errors.len(),
                pass.stages,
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

    fn work_deadline(&self) -> Option<Instant> {
        self.import_deadline.or_else(|| {
            self.requests
                .as_ref()
                .and_then(|requests| requests.live_until)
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
    /// leaves the chain pending, to be read again.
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
        // The bytes are stored: the record names the chain they are in.
        let change = match plan.change {
            Change::Reparse { chain } => Change::Reparse { chain },
            _ => Change::Unchanged,
        };
        let mut batch = batch(plan.input.clone(), change, plan.stored_upto);
        batch.parse = vec![step];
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

    /// Runs each origin's collector.
    fn run_collectors(&mut self) -> Vec<polylogue_model::Failure> {
        let mut errors = Vec::new();
        for origin in ORIGINS {
            let Some(collector) = &origin.collector else {
                continue;
            };
            let _doing = activity::doing_on("running a collector", origin.name);
            let spool = self.config.root(origin.root).join(
                origin
                    .spool_dir()
                    .expect("an origin with a collector has a spool"),
            );
            let state = self.config.state_dir();
            let paths = polylogue_sources::origin::CollectorPaths {
                home: &self.config.home,
                state: &state,
                spool: &spool,
            };
            let archive = self.collector_archive();
            errors.extend(self.collectors.run(origin.name, collector, &paths, archive));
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
            let outcome = self.read_pass(true, false, &Default::default(), &mut progress)?;
            let mut total = outcome.pass;
            let mut paths: std::collections::BTreeSet<_> = outcome.remaining.into_iter().collect();
            // A database capture can still be running after all other work ends:
            // pass again with what it wrote.
            while total.more_work && self.captures.pending() {
                progress.enter("waiting for database capture");
                let completed = self.captures.completed(true);
                // What the capture stored is parsed by catch-up.
                if completed.changed || completed.bytes_stored > 0 {
                    self.catch_up.sweep_again();
                }
                total.inputs_seen += completed.inputs_seen;
                total.bytes_stored += completed.bytes_stored;
                total.errors.extend(completed.errors);
                self.refresh_database_progress()
                    .map_err(|error| self.failed_read_turn(error))?;
                if completed.finished && self.capture_checked.is_some() {
                    self.capture_checked = Some(Instant::now());
                }
                let next = self.read_pass(false, true, &paths, &mut progress)?;
                if next.watched_finished {
                    paths.clear();
                } else {
                    paths.extend(next.remaining);
                }
                total.add(next.pass);
            }
            if !self.captures.pending() {
                // A caller of one pass sees its result: the sessions it
                // marked are summarized and its texts searchable.
                progress.enter("finishing summaries and search");
                total.sessions_derived += self.writer.derive()?;
                total.more_work = self.catch_up.running();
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
                        crate::failure_log::PassScope {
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
            crate::failure_log::PassScope {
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
        self.catch_up.restart();
        self.capture_checked = None;
        self.collectors_at = None;
        self.lookups.forget();
        self.lookups_at = None;
    }

    pub(super) fn discard_confirmed_progress(&mut self) {
        for state in self.inputs.values_mut() {
            state.discard_confirmed();
        }
        self.watched_loaded = false;
    }

    fn read_pass(
        &mut self,
        discover: bool,
        continuing: bool,
        paths: &std::collections::BTreeSet<PathBuf>,
        progress: &mut PassProgress,
    ) -> Result<TurnOutcome, EngineError> {
        if self
            .read_scope
            .as_ref()
            .is_some_and(|scope| scope.check().is_err())
        {
            self.discard_confirmed_state();
        }
        if self.poll_request() {
            return Ok(TurnOutcome::yielded(
                Pass {
                    more_work: true,
                    ..Pass::default()
                },
                paths.iter().cloned().collect(),
            ));
        }
        let retries = std::mem::take(&mut self.source_retries);
        let with_retries = (!retries.is_empty()).then(|| paths.union(&retries).cloned().collect());
        let result = (|| {
            let scope = self.cached_scope()?;
            let mut outcome = self.read_turn(
                discover || (self.config.reads_sources && !self.watched_loaded),
                continuing,
                with_retries.as_ref().unwrap_or(paths),
                progress,
            )?;
            if self.yielding() {
                // A plan can also queue an observation without any byte
                // jobs. Confirm it before retaining the watched state.
                outcome.pass.record_writes(self.flush_writes()?);
                if !retries.is_empty() {
                    outcome.remaining.extend(retries.iter().cloned());
                    outcome.watched_finished = false;
                }
            }
            // A completed reset can race the last SQL read. Its cached progress
            // cannot establish completion in the new scope.
            if let Err(error) = scope.check() {
                if let Some(failure) = polylogue_model::Failure::joined(&outcome.pass.errors) {
                    return Err(polylogue_store::StoreError::Failed(failure).into());
                }
                return Err(error.into());
            }
            Ok(outcome)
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
        continuing: bool,
        paths: &std::collections::BTreeSet<PathBuf>,
        progress: &mut PassProgress,
    ) -> Result<TurnOutcome, EngineError> {
        progress.enter("loading source state");
        self.load()?;
        // A walk of every source (at the start, after a missed event, every
        // few minutes) also checks every stored chain once.
        if discover {
            self.catch_up.sweep_again();
        }
        let collectors_due = self
            .collectors_at
            .is_none_or(|at| at.elapsed() >= Duration::from_secs(60));
        let mut errors = Vec::new();
        let sources = self.config.reads_sources;
        let walked = sources && discover;
        if sources && (walked || collectors_due) {
            progress.enter("collecting source data");
            self.collectors_at = Some(Instant::now());
            errors.extend(self.run_collectors());
            errors.extend(self.refresh_lookups().err());
        }
        if sources {
            progress.enter("finding source files");
        }
        let (found, unreadable) = if !sources {
            (Vec::new(), Vec::new())
        } else if discover {
            let scan = collect::scan_with_known(&self.config, &self.inputs);
            self.last_source_walk = Some(Instant::now());
            // Coverage reports the walk; a refused report is this pass's
            // error and the walk's files are still read.
            let observed_at =
                polylogue_model::Timestamp::from_unix_ms(self.config.clock.now().as_millisecond())
                    .ok_or_else(|| {
                        EngineError::internal("capture observation time is out of range")
                    })?;
            let coverage = self.writer.coverage(polylogue_model::capture::FileWalk {
                version: 1,
                machine: self.config.machine.clone(),
                observed_at,
                roots: scan.roots,
            });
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
        if !discover
            && !self.catch_up_pending()?
            && !continuing
            && paths.is_empty()
            && !pass.more_work
            && !database_changed
            && !deferred_database
            && !self.captures.pending()
            && !found.iter().any(|f| {
                self.inputs.get(&f.path).is_none_or(|st| {
                    std::fs::metadata(&f.path).ok().map(|m| FileFacts::of(&m)) != st.facts
                })
            })
        {
            return Ok(TurnOutcome::watched_done(pass));
        }
        // The asset lookup comes from stored observations and sidecars, so
        // after an index rebuild it is in place before any message that
        // names an asset is parsed. The import operation refreshes its new members.
        if !continuing {
            self.refresh_import_assets(&mut pass)?;
        }

        let mut seen = HashSet::new();
        // A path planned before and never read (a turn that yielded first)
        // is new work, read in its turn with the other new files, not a
        // changed file read ahead of them.
        let (fresh, found): (Vec<_>, Vec<_>) = found
            .into_iter()
            .partition(|f| self.inputs.get(&f.path).is_none_or(InputState::never_read));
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
        let mut changed_paths_for_yield = Vec::new();
        if !changed_plans.is_empty() || !self.rollout_captures.is_empty() {
            progress.enter("storing and reading changed files");
            changed_paths_for_yield = changed_plans.iter().map(|plan| plan.path.clone()).collect();
            self.capture_and_parse_watched(changed_plans, &mut pass)?;
        }
        if self.poll_request() {
            let mut remaining: HashSet<PathBuf> = fresh
                .into_iter()
                .chain(found)
                .map(|file| file.path)
                .collect();
            seen.extend(remaining.iter().cloned());
            remaining.extend(changed_paths_for_yield);
            if pass.full_scans > 0 {
                remaining.extend(
                    self.inputs
                        .iter()
                        .filter(|(path, state)| state.facts.is_some() && !seen.contains(*path))
                        .map(|(path, _)| path.clone()),
                );
            }
            pass.inputs_changed = changed_inputs;
            pass.more_work = true;
            return Ok(TurnOutcome::yielded(pass, remaining));
        }
        progress.enter("planning file reads");
        let mut fresh = self.plan_found(fresh, Priority::Bulk, &mut pass, &mut seen)?;
        // These paths have no captured observation yet: their modification
        // times order them, newest first.
        fresh.sort_by(|a, b| {
            b.facts
                .map(|facts| facts.mtime_ns)
                .cmp(&a.facts.map(|facts| facts.mtime_ns))
                .then_with(|| a.path.cmp(&b.path))
        });
        fresh = collect::interleave_origins(fresh, |plan| plan.origin.name);
        self.order_new_work(&mut fresh);
        changed_inputs += (fresh.len() + self.rollout_captures.len()) as u64;
        let fresh_paths_for_yield: Vec<PathBuf> =
            fresh.iter().map(|plan| plan.path.clone()).collect();
        if !fresh.is_empty() || !self.rollout_captures.is_empty() {
            progress.enter("storing and reading new files");
            self.capture_and_parse_watched(fresh, &mut pass)?;
        }
        if self.poll_request() {
            // The files found and not yet planned go to the next pass.
            let mut remaining: HashSet<PathBuf> = found.into_iter().map(|f| f.path).collect();
            seen.extend(remaining.iter().cloned());
            remaining.extend(fresh_paths_for_yield);
            if pass.full_scans > 0 {
                remaining.extend(
                    self.inputs
                        .iter()
                        .filter(|(path, state)| state.facts.is_some() && !seen.contains(*path))
                        .map(|(path, _)| path.clone()),
                );
            }
            pass.inputs_changed = changed_inputs;
            pass.more_work = true;
            return Ok(TurnOutcome::yielded(pass, remaining));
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
                let mut batch = batch(
                    input_key(state.input_id.clone(), state.origin, false),
                    Change::Disappeared,
                    state.stored,
                );
                batch.observation = Some(self.observation(&path, None));
                self.send_observation(&path, batch)?;
                self.inputs.get_mut(&path).expect("known input").facts = None;
            }
            // Its stored chain, if not yet parsed, is catch-up's.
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
        if !plans.is_empty() || !self.rollout_captures.is_empty() {
            progress.enter("storing and reading changed files");
        }
        let errors_before = pass.errors.len();
        let plan_paths: HashSet<PathBuf> = plans.iter().map(|plan| plan.path.clone()).collect();
        self.capture_and_parse_watched(plans, &mut pass)?;
        // Chains this turn's file work failed on for something other than
        // their bytes are tried again in a later turn, not by this turn's
        // sweep.
        let plans_failed = pass.errors[errors_before..]
            .iter()
            .any(|failure| failure.cause != polylogue_model::Cause::Content);
        if plans_failed {
            self.catch_up.sweep_again();
        }
        if self.yielding() {
            pass.more_work = true;
            return Ok(TurnOutcome::yielded(pass, plan_paths));
        }
        if self.archive.stop().is_cancelled() {
            return Ok(TurnOutcome::watched_done(pass));
        }
        // Stored chains pending a parse, newest first, until a watched
        // source changes or a request needs the loop.
        let live_waiting = if plans_failed || self.poll_request() {
            false
        } else {
            progress.enter("parsing stored files");
            self.catch_up(&mut pass)?
        };
        // Queued table-group recomputes come after live and stored input.
        let live_waiting = live_waiting || {
            progress.enter("recomputing index tables");
            self.recompute_groups(&mut pass)?
        };
        if self.yielding() || live_waiting {
            pass.more_work = true;
            return Ok(TurnOutcome::watched_done(pass));
        }
        if self.poll_request() {
            pass.more_work = true;
            return Ok(TurnOutcome::watched_done(pass));
        }
        if deferred_database && pass.errors.is_empty() && !self.captures.pending() {
            // Local parsing may have made a deferred database runnable. Start
            // that real work in this batch; a still-pending reading just yields.
            progress.enter("checking database captures");
            self.capture_databases(&[], false, &mut pass)?;
        }
        // Session summaries are drained by the writer's summary worker
        // beside the parses; the loop waits for them without running turns.
        pass.more_work |= self.captures.pending() || self.catch_up.running();
        Ok(TurnOutcome::watched_done(pass))
    }

    /// Numbers the bulk work of a turn's new files in the order it is read:
    /// newest first, the origins taking turns, plain files, captured
    /// rollouts and exports alike (`Plan::turn`).
    fn order_new_work(&mut self, fresh: &mut [Plan]) {
        enum Work {
            Plan(usize),
            Capture(usize),
        }
        let base = self
            .rollout_captures
            .iter()
            .filter_map(|capture| capture.turn)
            .max()
            .map_or(0, |turn| turn + 1);
        let mut work: Vec<(i128, &'static str, Work)> = Vec::new();
        for (index, plan) in fresh.iter().enumerate() {
            if plan.priority == Priority::Bulk {
                let time = plan.facts.map_or(i128::MIN, |facts| facts.mtime_ns);
                work.push((time, plan.origin.name, Work::Plan(index)));
            }
        }
        for (index, capture) in self.rollout_captures.iter().enumerate() {
            if capture.priority == Priority::Bulk && capture.turn.is_none() {
                work.push((
                    capture.facts.mtime_ns,
                    capture.found_origin.name,
                    Work::Capture(index),
                ));
            }
        }
        work.sort_by_key(|(time, _, _)| std::cmp::Reverse(*time));
        let ordered = collect::interleave_origins(work, |(_, origin, _)| origin);
        for (turn, (_, _, work)) in ordered.into_iter().enumerate() {
            match work {
                Work::Plan(index) => fresh[index].turn = Some(base + turn),
                Work::Capture(index) => self.rollout_captures[index].turn = Some(base + turn),
            }
        }
    }

    /// Plans for found files; `seen` collects their paths.
    fn plan_found(
        &mut self,
        found: Vec<collect::FoundFile>,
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
                plans.push(plan);
            }
        }
        // The newest sessions are stored, and so readable, first.
        self.rollout_captures
            .make_contiguous()
            .sort_by_key(|capture| std::cmp::Reverse(capture.facts.mtime_ns));
        Ok(plans)
    }

    /// Reads the path's committed progress again after a write failed or
    /// an unfinished plan dropped its checkpoint.
    pub(crate) fn refresh_confirmed_input(&mut self, path: &Path) -> Result<(), EngineError> {
        let known = self
            .reads
            .reader()?
            .known_watched_input_at(&self.config.machine, path.as_os_str().as_encoded_bytes())?;
        if let Some(known) = known {
            self.adopt_watched_input(path, known);
        } else if let Some(state) = self.inputs.get_mut(path) {
            state.adopt_confirmed(&state.input_id.clone(), state.origin, None, None, 0);
        }
        Ok(())
    }

    /// Starts tracking a found path its origin recognizes; false when it
    /// does not.
    fn track(&mut self, f: &collect::FoundFile) -> bool {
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
                if matches!(plan.source, pool::Bytes::File) && export_parser(&plan).is_none() {
                    plan.storing_only = true;
                }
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
        Ok(plans)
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
        let mut batch = batch(
            input_key(state.input_id.clone(), state.origin, false),
            Change::Shorter { chain },
            now.size,
        );
        batch.observation = Some(self.observation(path, Some(now)));
        self.send_observation(path, batch)?;
        let st = self.inputs.get_mut(path).expect("tracked input");
        st.facts = Some(now);
        st.unread = None;
        Ok(None)
    }

    /// Records the path and facts of a file found holding a stored revision.
    fn observe_back(
        &mut self,
        path: &Path,
        now: FileFacts,
        change: Change,
    ) -> Result<Option<Plan>, EngineError> {
        let state = &self.inputs[path];
        let mut batch = batch(
            input_key(state.input_id.clone(), state.origin, false),
            change,
            state.stored,
        );
        batch.observation = Some(self.observation(path, Some(now)));
        self.send_observation(path, batch)?;
        let st = self.inputs.get_mut(path).expect("tracked input");
        st.facts = Some(now);
        st.unread = None;
        // Its stored chain, if not yet parsed, is catch-up's.
        Ok(None)
    }

    /// Queues an observation whose facts the loop uses before the writer's flush.
    fn send_observation(&mut self, path: &Path, batch: Batch) -> Result<(), EngineError> {
        self.writer.send(batch)?;
        self.unconfirmed_observations.insert(path.to_owned());
        Ok(())
    }

    /// Plans a found file, live or found by a walk; the pass counts it as
    /// looked at when it plans to read it ([`crate::failure_log::Looked`]).
    fn plan_observed_file(
        &mut self,
        path: &Path,
        now: FileFacts,
        pass: &mut Pass,
    ) -> Result<Option<Plan>, EngineError> {
        let state = &self.inputs[path];
        // Unchanged bytes are parsed by catch-up, in its order.
        let plan = if state.facts == Some(now) && state.stored >= now.size {
            None
        } else {
            self.plan_file(path, now, pass)?
        };
        if plan.is_some() {
            self.planned.insert(path.to_path_buf());
        }
        Ok(plan)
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
        pass.more_work = true;
    }

    /// Decides what to read for one tracked path.
    pub(crate) fn plan(
        &mut self,
        path: &Path,
        now: FileFacts,
        work: &mut FileCaptureWork,
    ) -> Result<Option<Plan>, EngineError> {
        let st = self.inputs.get_mut(path).expect("tracked input");
        if st.unread == Some(now) {
            return Ok(None);
        }
        let mut change = polylogue_store::blobs::classify(st.facts, Some(now));
        if change == Change::Unchanged && st.stored < now.size {
            // A previous pass stored only part of the file.
            change = Change::Appended { from: st.stored };
        }
        // Unchanged bytes are parsed by catch-up, in its order.
        if matches!(change, Change::Unchanged | Change::Disappeared) {
            if change == Change::Unchanged && st.facts != Some(now) {
                st.facts = Some(now);
            }
            return Ok(None);
        }
        let st = &self.inputs[path];
        let origin = st.origin;
        let source = self
            .source_read_context(
                path,
                origin.name,
                polylogue_store::source_read::ReadRoute::NativeCapture,
            )
            .source;
        let alias = if matches!(change, Change::First | Change::Rewritten)
            && matches!(
                origin.input_identity,
                polylogue_sources::InputIdentity::Location
            ) {
            self.reads
                .reader()?
                .unchanged_watched_alias(&st.input_id, &source, now)?
        } else {
            None
        };
        if let Some(point) = alias
            && self.location_id(path) == st.input_id
        {
            let st = self.inputs.get_mut(path).expect("tracked input");
            st.stored = point.length;
            st.chain = Some(point.chain);
            return self.observe_back(
                path,
                now,
                Change::Observed {
                    revision: point.number,
                    chain: point.chain,
                },
            );
        }
        let snapshot = self.source_snapshot(source)?;
        let source_uncertain = snapshot.status != polylogue_store::source_read::SourceStatus::Ready;
        let obs = self.observation(path, Some(now));
        let st = self.inputs.get_mut(path).expect("tracked input");
        let parsed = has_parse(st.origin);
        let was_grown = matches!(change, Change::Appended { .. });
        let may_rejoin = matches!(change, Change::First | Change::Rewritten) && !source_uncertain;
        if may_rejoin && let Some(chain) = self.shorter_prefix(path, now, work)? {
            return self.observe_shorter(path, now, chain);
        }
        let st = self.inputs.get_mut(path).expect("tracked input");
        let mut frozen_file = None;
        if may_rejoin || was_grown {
            let owned_append = was_grown
                && st.origin.owned_append_only
                && path.starts_with(self.config.spool_dir(st.origin.name));
            let reader = self.reads.reader()?;
            let progress = reader.latest_chain(&st.input_id)?.filter(|progress| {
                progress.stored > 0
                    && progress.stored <= now.size
                    // A snapshot behind this engine's stored cursor cannot
                    // prove the bytes the engine would reuse.
                    && progress.stored >= st.stored
            });
            let owned_tail = if owned_append {
                progress.as_ref().and_then(|progress| {
                    let tail_len = progress.stored.min(read::OWNED_APPEND_TAIL_BYTES);
                    let start = progress.stored - tail_len;
                    reader
                        .stored_range(
                            &st.input_id,
                            progress.chain,
                            start,
                            progress.stored,
                            &self.blobs,
                        )
                        .ok()
                })
            } else {
                None
            };
            let prefix = if owned_tail.is_none() {
                progress.as_ref().and_then(|progress| {
                    reader
                        .stored_chain(&st.input_id, progress.chain, progress.stored)
                        .ok()
                })
            } else {
                None
            };
            drop(reader);
            let matches = if let (Some(progress), Some(tail)) = (progress.as_ref(), owned_tail) {
                let (equal, frozen) = read::stored_tail_intact(
                    path,
                    now,
                    progress.stored,
                    &tail,
                    &self.archive.staging_dir(),
                    work,
                )?;
                frozen_file = frozen;
                equal
            } else if let Some(prefix) = prefix {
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
                st.stored = progress.stored;
                st.chain = Some(progress.chain);
                if progress.stored == now.size {
                    return self.observe_back(path, now, Change::Unchanged);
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
        // How far the input's stored chain is parsed, from its stored parse
        // state: where an append goes on, and whether stored bytes were
        // ever parsed.
        let state = match (parsed, st.chain) {
            (true, Some(chain)) => self.reads.reader()?.chain_state(&st.input_id, chain)?,
            _ => polylogue_model::chain::ChainState::Unparsed,
        };
        let never_parsed = parsed && state == polylogue_model::chain::ChainState::Unparsed;
        let (stored_upto, parse_pos, parser_state, priority) = match &change {
            Change::First | Change::Rewritten => (0, 0, None, Priority::Bulk),
            Change::Appended { .. } => (
                st.stored,
                if !parsed {
                    st.stored
                } else if never_parsed {
                    0
                } else {
                    state.parsed_to()
                },
                None,
                Priority::Live,
            ),
            // Unchanged bytes are parsed by catch-up, in its order.
            Change::Unchanged | Change::Disappeared => return Ok(None),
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
        Ok(Some(Plan {
            path: path.to_path_buf(),
            origin: st.origin,
            input: input_key(st.input_id.clone(), st.origin, false),
            change,
            observation: Some(obs),
            facts: Some(now),
            size: now.size,
            stored_upto,
            parse_pos,
            storing_started: false,
            storing_only: source_uncertain || never_parsed && st.stored > 0,
            parser_state,
            names: None,
            parser_chain,
            span: span(st.origin, path, self.config.chunk),
            chunk: self.config.chunk,
            priority,
            tracked: true,
            capture_followup: false,
            turn: None,
            failed: false,
            failure_recorded: false,
            failed_at: None,
            replace: false,
            waiting: false,
            input_finished: false,
            source: pool::Bytes::File,
            frozen_file,
            read_to: parse_pos,
            source_read: None,
        }))
    }

    /// Runs steps of the index's queued table-group recomputes until none
    /// is left, a request comes or a watched source changes; true when it
    /// stopped for a changed source. Each step is newest first and commits
    /// on its own, so a stop loses at most one step.
    fn recompute_groups(&mut self, pass: &mut Pass) -> Result<bool, EngineError> {
        const STEP_ROWS: usize = 2_000;
        let mut stage: Option<polylogue_store::activity::StageHandle> = None;
        loop {
            if self.archive.stop().is_cancelled() || self.poll_request() {
                pass.more_work = true;
                return Ok(false);
            }
            let Some(step) = self.writer.recompute_step(STEP_ROWS)? else {
                return Ok(false);
            };
            let stage = stage.get_or_insert_with(|| {
                use polylogue_model::missing::stages;
                let name = match step.group.as_str() {
                    "session" => stages::SESSIONS_AGAIN.to_owned(),
                    "live" => stages::LIVE_STATES.to_owned(),
                    "capture_facts" => stages::CAPTURE_FACTS.to_owned(),
                    group => format!("recomputing the {group} tables"),
                };
                let stage = polylogue_store::activity::StageHandle::start(name).newest_first();
                stage.reason("the rules for these tables changed in this version");
                stage
            });
            stage.set_done(step.done);
            if let Some(total) = step.total {
                stage.total(total);
            }
            if self.source_changes_waiting() {
                pass.more_work = true;
                return Ok(true);
            }
        }
    }

    /// Reconcile notifications or a missed-event backstop between stored pages.
    pub(crate) fn source_changes_waiting(&self) -> bool {
        self.watcher.as_ref().is_some_and(watch::Roots::has_changes) || self.source_walk_pending()
    }

    fn source_walk_pending(&self) -> bool {
        self.config.reads_sources
            && self
                .last_source_walk
                .is_some_and(|walk| walk.elapsed() >= SOURCE_RECONCILE_EVERY)
    }

    pub(crate) fn reparse_chains(
        &mut self,
        pending: Vec<polylogue_store::read::PendingChain>,
        pass: &mut Pass,
    ) -> Result<(), EngineError> {
        let mut replacements = Vec::new();
        let mut parse = Vec::new();
        let watched: HashMap<String, PathBuf> =
            if self.config.reads_sources && pending.iter().any(|chain| !chain.imported) {
                self.inputs
                    .iter()
                    .map(|(path, st)| (st.input_id.clone(), path.clone()))
                    .collect()
            } else {
                HashMap::new()
            };
        for c in pending {
            if self.poll_request() {
                break;
            }
            activity::progressed();
            let stored_source =
                c.imported || !self.config.reads_sources || !watched.contains_key(&c.input);
            // Where the parse starts: on from the stored state, or from the
            // first byte replacing the parse whole.
            let from = match c.pending {
                polylogue_model::chain::ParseNeed::Extend { from } => Some(from),
                _ => None,
            };
            let (path, origin) = if stored_source {
                let source = &c.source;
                let Some(origin) = polylogue_sources::origin::by_name(&source.format)
                    .filter(|origin| has_parse(origin))
                else {
                    continue;
                };
                // The recorded path chooses the parser. Without one, this
                // input is refused with its reason and the pass goes on.
                let path = match recorded_path(source) {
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
                            input_key(c.input.clone(), origin, c.imported),
                            c.chain,
                            c.stored,
                            &c.state,
                            c.state.parsed_to(),
                            None,
                            false,
                        );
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
            if !has_parse(origin) {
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
                input_key(c.input.clone(), origin, c.imported),
                c.chain,
                c.stored,
                &c.state,
                from.unwrap_or(0),
                facts,
                tracked,
            );
            plan.input_finished = c.imported;
            // Replaying an unwatched chain is catch-up, even for a live source.
            if tracked && origin.arrival == polylogue_sources::Arrival::Live {
                plan.priority = Priority::Live;
            }
            if from.is_none() && replaces(&c.state, origin) {
                plan.replace = true;
                replacements.push(plan);
                continue;
            }
            parse.push(plan);
        }
        self.execute_pool(Vec::new(), replacements, Vec::new(), &[], pass)?;
        if self.yielding() {
            return Ok(());
        }
        // Group stored chains into rounds with at most one chain per path,
        // preserving order within each path for the parse pool.
        let mut rounds: Vec<Vec<Plan>> = Vec::new();
        let mut chains_per_path: HashMap<PathBuf, usize> = HashMap::new();
        for plan in parse {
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
            self.execute_plans(round, pass)?;
            if self.yielding() {
                break;
            }
        }
        Ok(())
    }

    /// Captures watched-file bytes to `inputs.db` first; as each file's capture
    /// completes in [`Self::execute_pool`], its committed chain is handed off to
    /// the single stored-bytes parse driver with the same priority and turn.
    /// A notification that a chain changed is disposable once its bytes and
    /// observation are durable in `inputs.db`: if stopped before parsing,
    /// catch-up finds and parses the chain on restart.
    fn capture_and_parse_watched(
        &mut self,
        mut plans: Vec<Plan>,
        pass: &mut Pass,
    ) -> Result<(), EngineError> {
        for plan in &mut plans {
            if matches!(plan.source, pool::Bytes::File) && export_parser(plan).is_none() {
                plan.storing_only = true;
            }
        }
        self.execute_plans(plans, pass)
    }

    /// The plan for a watched location whose current chain the index is
    /// behind while its file is gone, moved or unchanged.
    pub(crate) fn stored_plan(&mut self, path: &Path) -> Result<Option<Plan>, EngineError> {
        let Some(st) = self.inputs.get(path) else {
            return Ok(None);
        };
        if st.chain.is_none() || !has_parse(st.origin) || st.stored == 0 || st.unread.is_some() {
            return Ok(None);
        }
        let (input_id, origin, facts) = (st.input_id.clone(), st.origin, st.facts);
        let latest = self
            .reads
            .reader()?
            .latest_chain(&input_id)?
            .ok_or_else(|| {
                polylogue_store::StoreError::invalid("the stored revision disappeared")
            })?;
        // The input's latest chain as the archive holds it: another path of
        // the same input (a rollout compressed in place) can have stored
        // and parsed more than this path's last read.
        let (chain, stored) = (latest.chain, latest.stored);
        if let Some(st) = self.inputs.get_mut(path) {
            st.take_progress(&latest);
        }
        let imported = latest.imported || origin.route.is_imported();
        // Parse on from the stored state where it can go on from there.
        let from = match crate::plan::chain_parse_need(origin, stored, &latest) {
            polylogue_model::chain::ParseNeed::Extend { from } => from,
            polylogue_model::chain::ParseNeed::Whole => 0,
            polylogue_model::chain::ParseNeed::No | polylogue_model::chain::ParseNeed::Remove => {
                return Ok(None);
            }
        };
        let plan = self.reparse_plan(
            path.to_path_buf(),
            origin,
            input_key(input_id, origin, imported),
            chain,
            stored,
            &latest.state,
            from,
            facts,
            true,
        );
        // A watched path planned to be read counts as looked at.
        self.planned.insert(path.to_path_buf());
        Ok(Some(plan))
    }

    /// A parse-only plan over a chain's stored bytes, from `from`: where
    /// [`polylogue_model::chain::due`] says its parse goes on, or 0 to parse
    /// it from the start, as a replacement of a parse it has. A parser that
    /// reads whole documents always starts at 0. The parser state itself is
    /// restored as the plan starts ([`Engine::load_stored`]).
    #[allow(clippy::too_many_arguments)]
    fn reparse_plan(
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
    ) -> Plan {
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
        plan
    }

    /// Opens stored bytes and restores the parser's state, when resuming.
    fn load_stored(&self, plan: &mut Plan) -> Result<(), EngineError> {
        if matches!(plan.source, pool::Bytes::File) {
            if plan.parser_state.is_none()
                && plan.parse_pos > 0
                && !plan.storing_only
                && has_parse(plan.origin)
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
            return Ok(());
        }
        let pool::Bytes::Unloaded {
            chain,
            length,
            mut decoded,
        } = plan.source
        else {
            return Ok(());
        };
        let reader = self.reads.reader()?;
        if plan.parse_pos > 0 && !whole(plan.origin, &plan.path) {
            // Planned to go on from the stored state: the parser's carried
            // state there is restored, or the chain is parsed from its start.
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
        let stored = reader.stored_chain(&plan.input.id, chain, length)?;
        plan.source = if decoded {
            pool::Bytes::Import(Arc::new(Mutex::new(read::ImportedBlobReader::from_chain(
                stored,
                Arc::clone(&self.blobs),
            ))))
        } else {
            pool::Bytes::Stored(Arc::new(stored))
        };
        Ok(())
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
        // A transcript's local files are looked at for the bytes a plan
        // reads first; a replacement of a parse that read them before does
        // not read the whole chain for them again.
        if !plan.replace
            && let Err(error) = self.observe_local_references(&plan, pass)
        {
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
    /// writer to commit. Live work goes first, the newest file first.
    pub(crate) fn execute_plans(
        &mut self,
        plans: Vec<Plan>,
        pass: &mut Pass,
    ) -> Result<(), EngineError> {
        if plans.is_empty() && self.rollout_captures.is_empty() {
            return Ok(());
        }
        // Live files first, the newest first; every other plan keeps the
        // order its caller gave it (catch-up order, newest first).
        let mut plans = plans;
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
            )
        });
        let mut pooled = Vec::new();
        let mut replacements = Vec::new();
        let mut exports = Vec::new();
        let mut plans: std::collections::VecDeque<Plan> = plans.into();
        while let Some(plan) = plans.pop_front() {
            if self.archive.stop().is_cancelled()
                || self.poll_request()
                || self.work_deadline().is_some_and(|at| Instant::now() >= at)
            {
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
            // An export is a task of its own on a worker: its file's new
            // bytes are stored and its items delivered there.
            if !plan.replace && export_parser(&plan).is_some() {
                exports.push(plan);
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
                && self.watched_parsed_to(&plan.path)? > 0;
            if store_first {
                let later = later_paths(&plan, &plans);
                self.execute_pool(
                    std::mem::take(&mut pooled),
                    Vec::new(),
                    Vec::new(),
                    &later,
                    pass,
                )?;
                if self.yielding() || self.work_deadline().is_some_and(|at| Instant::now() >= at) {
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
            pooled.push(plan);
        }
        self.execute_pool(pooled, replacements, exports, &[], pass)?;
        if self.archive.stop().is_cancelled() {
            return Err(EngineError::Stopped);
        }
        Ok(())
    }

    /// Runs `plans` range by range and `chains` whole on the parse pool.
    /// Live inputs found meanwhile join it, except paths in `later`, which
    /// the caller plans itself afterwards. `exports` run as export tasks, a
    /// few at once ([`pool::Task::Export`]).
    pub(crate) fn execute_pool(
        &mut self,
        plans: Vec<Plan>,
        chains: Vec<Plan>,
        exports: Vec<Plan>,
        later: &[&Path],
        pass: &mut Pass,
    ) -> Result<(), EngineError> {
        if plans.is_empty()
            && chains.is_empty()
            && exports.is_empty()
            && self.rollout_captures.is_empty()
        {
            return Ok(());
        }
        if chains
            .iter()
            .any(|plan| !matches!(plan.change, Change::Reparse { .. }))
        {
            return Err(EngineError::internal("a replacement needs a stored chain"));
        }
        let mut active_chains = HashMap::<u64, PathBuf>::new();
        let deadline = self.work_deadline();
        let workers = self.parse_workers()?;
        let result = (|| {
            let pool = &workers.pool;
            let done_rx = &workers.done;
            // Plans wait here and enter the pool a few at a time, so live inputs
            // that arrive meanwhile can go ahead of what is still waiting.
            let mut waiting: std::collections::VecDeque<Plan> = plans.into();
            let mut chains = chains;
            chains.sort_by_key(|plan| plan.priority == Priority::Bulk);
            let mut chains: std::collections::VecDeque<Plan> = chains.into();
            let mut exports: std::collections::VecDeque<Plan> = exports.into();
            let mut initial_paths: HashSet<_> = waiting
                .iter()
                .chain(&chains)
                .chain(&exports)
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
            let mut bulk_captures = usize::MAX;
            // Exports on workers, by path; at most a quarter of the workers.
            let export_room = (self.config.workers / 4).max(1);
            let mut exporting: HashSet<PathBuf> = HashSet::new();
            // Rollout captures on workers, by path, with the input each names.
            let mut capturing: HashMap<PathBuf, String> = HashMap::new();
            // The parse-order turn of each capture on a worker: its
            // reading takes that turn once the capture is stored, so later
            // turns wait for it (`Plan::turn`).
            let mut capture_turns: HashMap<PathBuf, usize> = HashMap::new();
            'work: loop {
                let expired = deadline.is_some_and(|at| Instant::now() >= at);
                if !yielding && (expired || self.poll_request()) {
                    yielding = true;
                    if expired {
                        workers
                            .yielding
                            .store(true, std::sync::atomic::Ordering::Release);
                    }
                    // Retain the paths whose earlier ranges were stored.
                    // Reload only their acknowledged state after draining.
                    waiting.retain(|plan| plan.tracked && plan.storing_started);
                    chains.clear();
                    exports.clear();
                    self.rollout_captures.clear();
                    // No worker read these jobs. The next turn revalidates them;
                    // chunks already in hand keep their normal commit and ACK.
                    outstanding -=
                        self.cancel_pool(pool, &mut active_chains, &mut capturing, &mut exporting);
                }
                if !stopping && self.archive.stop().is_cancelled() {
                    // What workers are parsing commits; nothing else starts.
                    stopping = true;
                    waiting.clear();
                    chains.clear();
                    exports.clear();
                    self.rollout_captures.clear();
                    outstanding -=
                        self.cancel_pool(pool, &mut active_chains, &mut capturing, &mut exporting);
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
                        .chain(exports.iter().map(|plan| plan.path.as_path()))
                        .chain(exporting.iter().map(PathBuf::as_path))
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
                                } else if export_parser(&plan).is_some() {
                                    exports.push_front(plan);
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
                // A bulk export waits while live work is waiting or running:
                // live inputs go before bulk work.
                let live_pending = waiting
                    .iter()
                    .chain(running.values())
                    .chain(chains.iter())
                    .any(|plan| plan.priority == Priority::Live);
                while !stopping && !yielding && outstanding < room && exporting.len() < export_room
                {
                    let first =
                        first_turn(&waiting, &exports, &self.rollout_captures, &capture_turns);
                    let Some(index) = exports.iter().position(|plan| {
                        (plan.priority == Priority::Live || !live_pending)
                            && in_turn(plan.turn, first)
                            && !running.contains_key(&plan.path)
                            && !exporting.contains(&plan.path)
                            && !capturing.values().any(|input| *input == plan.input.id)
                    }) else {
                        break;
                    };
                    let mut plan = exports.remove(index).expect("a waiting export");
                    if matches!(plan.source, pool::Bytes::File) {
                        let mut context = self.source_read_context(
                            &plan.path,
                            plan.origin.name,
                            polylogue_store::source_read::ReadRoute::NativeCapture,
                        );
                        context.facts = plan.facts;
                        plan.source_read = Some(context);
                    }
                    let path = plan.path.clone();
                    if !pool.submit_export(plan) {
                        break;
                    }
                    exporting.insert(path);
                    outstanding += 1;
                }
                while !stopping && !yielding && outstanding < room && capturing.len() < capture_room
                {
                    // One input is captured or read by one worker at a time.
                    let first =
                        first_turn(&waiting, &exports, &self.rollout_captures, &capture_turns);
                    let eligible = |capture: &compressed::RolloutCapture| {
                        (bulk_captures > 0 || capture.priority == Priority::Live)
                            && in_turn(capture.turn, first)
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
                    let turn = capture.turn;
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
                    if let Some(turn) = turn {
                        capture_turns.insert(path.clone(), turn);
                    }
                    capturing.insert(path, input);
                    outstanding += 1;
                }
                // Plans of an input being captured wait for its new bytes.
                while !stopping && !yielding && outstanding < room {
                    let first =
                        first_turn(&waiting, &exports, &self.rollout_captures, &capture_turns);
                    let range_eligible = |plan: &Plan| {
                        !capturing.values().any(|input| *input == plan.input.id)
                            && in_turn(plan.turn, first)
                    };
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
                    self.load_stored(&mut plan)?;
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
                            polylogue_store::source_read::ReadRoute::NativeCapture,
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
                let d = match done_rx.recv_timeout(every.max(Duration::from_millis(10))) {
                    Ok(d) => d,
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                };
                outstanding -= 1;
                activity::progressed();
                let d = match d {
                    pool::FinishedJob::Range(done) => *done,
                    pool::FinishedJob::Chain(done) => {
                        active_chains.remove(&done.id);
                        pass.bytes_read += done.bytes_read;
                        self.finish_chain(done.plan, done.written, pass);
                        continue;
                    }
                    pool::FinishedJob::Export(done) => {
                        let pool::ExportDone { mut plan, outcome } = *done;
                        exporting.remove(&plan.path);
                        match outcome {
                            Ok(read) => {
                                pass.bytes_read += read.bytes_read;
                                pass.bytes_stored += read.bytes_stored;
                                self.finish_plan(plan, pass);
                            }
                            // Its committed deliveries stay; the next parse
                            // continues after them.
                            Err(EngineError::Stopped) => {}
                            Err(error) if error.source_changed() => {
                                self.retry_source(plan.path.clone(), pass);
                            }
                            Err(error) => {
                                self.chain_failed(&mut plan, "parse", error, pass);
                                self.finish_plan(plan, pass);
                            }
                        }
                        continue;
                    }
                    pool::FinishedJob::Captured(captured) => {
                        capturing.remove(&captured.path);
                        let turn = capture_turns.remove(&captured.path);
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
                        // Its bytes are durable: its parse goes next, in
                        // place of any older plan of the same input, and
                        // takes the capture's turn.
                        let mut plan = plan;
                        plan.turn = turn;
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
                match &d.outcome {
                    pool::JobOutcome::Cancelled(error) => {
                        pass.bytes_stored += d.stored;
                        if let Some(error) = error {
                            pass.errors
                                .push(polylogue_model::Failure::new(d.path.display(), error));
                        }
                        continue;
                    }
                    pool::JobOutcome::Refused(error) => {
                        // Reading this range again is refused again: the chain stops
                        // at its cursor, failed with the writer's reason, until the
                        // bytes or the parse change.
                        if let Some(chain) = d.chain {
                            plan.parser_chain = Some(chain);
                            if d.end > plan.stored_upto {
                                plan.stored_upto = d.end;
                                plan.storing_started = true;
                            }
                        }
                        let failure = polylogue_model::ChainFailure::malformed(match error {
                            Some(error) => format!("the writer refused its rows: {error}"),
                            None => "the writer refused its rows".to_owned(),
                        });
                        refused.push((plan, failure));
                        continue;
                    }
                    pool::JobOutcome::WriteFailed(error) => {
                        if let Some(error) = error {
                            pass.errors
                                .push(polylogue_model::Failure::new(d.path.display(), error));
                        }
                        if plan.tracked {
                            self.refresh_confirmed_input(&plan.path)?;
                        }
                        continue;
                    }
                    pool::JobOutcome::Failed { error, .. } => {
                        pass.bytes_stored += d.stored;
                        pass.bytes_read += d.extra_source_read;
                        // Replaced or rewritten since it was planned: the file is
                        // planned again, from what it then holds, by the next
                        // pass, which starts at once.
                        if error.source_changed() {
                            self.retry_source(d.path.clone(), pass);
                        } else {
                            pass.errors
                                .push(polylogue_model::Failure::new(d.path.display(), error));
                        }
                    }
                    pool::JobOutcome::Ok | pool::JobOutcome::Restart => {
                        pass.bytes_stored += d.stored;
                        pass.bytes_read += d.extra_source_read;
                    }
                }
                let parsed = has_parse(plan.origin);
                plan.apply(d, parsed);
                if plan.finished() {
                    let handoff = plan.storing_only
                        && plan.tracked
                        && !plan.failed
                        && matches!(plan.source, pool::Bytes::File)
                        && parsed;
                    let handoff_path = handoff.then(|| plan.path.clone());
                    let handoff_priority = plan.priority;
                    let handoff_turn = plan.turn;
                    self.finish_plan(plan, pass);
                    if let Some(path) = handoff_path
                        && !stopping
                        && !yielding
                        && let Some(mut stored) = self.stored_plan(&path)?
                    {
                        stored.priority = handoff_priority;
                        stored.turn = handoff_turn;
                        if stored.replace {
                            chains.push_front(stored);
                        } else {
                            let order = |plan: &Plan| {
                                let mtime = plan.facts.map(|facts| facts.mtime_ns);
                                (
                                    plan.priority == Priority::Bulk,
                                    plan.turn.unwrap_or(usize::MAX),
                                    std::cmp::Reverse(mtime),
                                )
                            };
                            let stored_order = order(&stored);
                            let pos = waiting
                                .iter()
                                .position(|other| {
                                    matches!(other.source, pool::Bytes::File)
                                        || order(other) > stored_order
                                })
                                .unwrap_or(waiting.len());
                            waiting.insert(pos, stored);
                        }
                    }
                } else {
                    // The next part of the same input keeps its place.
                    waiting.push_front(plan);
                }
            }
            if deadline.is_some() {
                workers
                    .yielding
                    .store(false, std::sync::atomic::Ordering::Release);
            }
            pass.record_writes(self.flush_writes()?);
            if yielding && !stopping {
                for plan in waiting.into_iter().chain(running.into_values()) {
                    if plan.tracked && plan.storing_started {
                        self.refresh_confirmed_input(&plan.path)?;
                    }
                }
            }
            for (mut plan, failure) in refused {
                self.record_failure(&mut plan, failure, pass);
                self.finish_plan(plan, pass);
            }
            Ok(())
        })();
        // Workers kept after a run that drained them; a run that failed with
        // tasks still out drops its workers, which finish them unread.
        if result.is_ok() {
            self.parse_workers = Some(workers);
        }
        for path in active_chains.into_values() {
            self.finish_chain_path(&path);
        }
        result
    }

    /// The engine's parse pool, kept between runs. A loop answering
    /// requests shares its yield flag with the workers, so a pool made
    /// before that loop is replaced.
    fn parse_workers(&mut self) -> Result<pool::Workers, EngineError> {
        let yielding = self.requests.as_ref().map(|requests| &requests.yielding);
        if let Some(workers) = self.parse_workers.take()
            && yielding.is_none_or(|flag| Arc::ptr_eq(flag, &workers.yielding))
        {
            return Ok(workers);
        }
        let yielding = yielding.map_or_else(
            || Arc::new(std::sync::atomic::AtomicBool::new(false)),
            Arc::clone,
        );
        let (done_tx, done) = channel();
        let pool = Pool::new(
            self.config.workers,
            self.config.bytes_in_flight,
            self.writer.sender(),
            Arc::clone(&self.blobs),
            self.archive.clone(),
            done_tx,
            pool::ChainSettings {
                read_memory: self.config.reader_memory_per_connection()?,
                yielding: Arc::clone(&yielding),
            },
        );
        Ok(pool::Workers {
            pool,
            done,
            yielding,
        })
    }

    fn cancel_pool(
        &mut self,
        pool: &Pool,
        active_chains: &mut HashMap<u64, PathBuf>,
        capturing: &mut HashMap<PathBuf, String>,
        exporting: &mut HashSet<PathBuf>,
    ) -> usize {
        let cancelled = pool.cancel_queued();
        let count = cancelled.ranges
            + cancelled.chains.len()
            + cancelled.captures.len()
            + cancelled.exports.len();
        for (id, plan) in cancelled.chains {
            active_chains.remove(&id);
            self.finish_chain_path(&plan.path);
        }
        // Not yet read: the next pass finds these files again.
        for capture in cancelled.captures {
            capturing.remove(&capture.path);
        }
        for plan in cancelled.exports {
            exporting.remove(&plan.path);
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

    /// How far the stored chain of the watched input at `path` is parsed,
    /// from its committed parse state; 0 when it has none.
    fn watched_parsed_to(&self, path: &Path) -> Result<u64, EngineError> {
        let Some((input, chain)) = self
            .inputs
            .get(path)
            .and_then(|st| st.chain.map(|chain| (st.input_id.clone(), chain)))
        else {
            return Ok(0);
        };
        Ok(self.reads.reader()?.chain_state(&input, chain)?.parsed_to())
    }

    /// Whether the stored chain of the watched input at `path` is pending a
    /// parse, from its committed parse state.
    pub(crate) fn watched_pending(&self, path: &Path) -> Result<bool, EngineError> {
        let Some(st) = self.inputs.get(path) else {
            return Ok(false);
        };
        if !has_parse(st.origin) || st.stored == 0 {
            return Ok(false);
        }
        let Some(latest) = self.reads.reader()?.latest_chain(&st.input_id)? else {
            return Ok(false);
        };
        Ok(matches!(
            crate::plan::chain_parse_need(st.origin, latest.stored, &latest),
            polylogue_model::chain::ParseNeed::Extend { .. }
                | polylogue_model::chain::ParseNeed::Whole
        ))
    }

    /// Records what a finished plan stored for its watched input.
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
                st.chain = plan.parser_chain;
            } else {
                st.stored = plan.stored_upto.max(st.stored);
                if let Some(chain) = plan.parser_chain {
                    st.chain = Some(chain);
                }
            }
            if plan.failed && !plan.failure_recorded {
                // Tried again when the bytes change; the facts stay old, so
                // a change is still seen as one.
                st.unread = plan.facts;
                return;
            }
            // A failure the parse state records waits, like a record still
            // being written, for changed bytes or a new parser version.
            st.unread = None;
            st.facts = plan.facts;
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
        // Summary recomputation can be the first work on a settled archive.
        // Register the pool now; its threads start on their first job.
        if self.config.workers > 1 {
            self.parse_workers = Some(self.parse_workers()?);
        }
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
        let mut notices = FileNotices::default();
        let mut watch_errors = Vec::new();
        let mut pending = false;
        loop {
            if self.archive.stop().is_cancelled() {
                return Ok(self.stopped(summary));
            }
            if self.collect_indexes && self.replacement.is_none() {
                self.collect_indexes = match self.writer.collect_indexes() {
                    Ok(all_released) => !all_released,
                    Err(error) => {
                        polylogue_store::log!(warning, "collecting unused index files: {error}");
                        false
                    }
                };
            }
            discover |= self.take_watched(&mut notices.paths, &mut watch_errors);
            changed.extend(notices.paths.iter().cloned());
            discover |= self.source_walk_pending();
            busy(true);
            self.planned.clear();
            let mut completed = false;
            let doing = activity::doing("running a pass");
            let mut progress = PassProgress::new();
            let mut finished = match self.read_pass(discover, pending, &changed, &mut progress) {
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
                Ok(outcome) => {
                    // Imports a build answered while it ran.
                    let yielded = self.yielding();
                    let pass = outcome.pass;
                    pending = pass.more_work
                        || yielded
                        || self
                            .watcher
                            .as_ref()
                            .is_some_and(watch::Roots::has_deferred);
                    completed = true;
                    if outcome.watched_finished {
                        changed.clear();
                        notices = FileNotices::default();
                    } else {
                        changed.extend(outcome.remaining);
                    }
                    // A request can arrive before a requested walk starts.
                    discover &= yielded && pass.full_scans == 0;
                    failed_with = None;
                    repeated = false;
                    waits_for_change = false;
                    pass
                }
                Err(e) => {
                    // A failed turn cannot show that bytes previously held in the
                    // spool were confirmed. Only a completed pass updates it.
                    pending = pending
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
                        more_work: pending,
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
                crate::failure_log::PassScope {
                    files: &planned,
                    walked: completed && finished.full_scans > 0,
                    completed,
                },
            );
            summary.passes += 1;
            summary.work.add(finished.clone());
            finished.errors = self.failure_log.errors();
            // The counts since the start, without the failures each pass
            // reports, which `last_pass` carries while they last.
            let summarizing = self.writer.summaries_pending().unwrap_or(0) > 0;
            let mut counted = finished.clone();
            counted.errors.clear();
            counted.unreadable_roots.clear();
            status.update(|s| {
                s.since_start.add(counted);
                s.full_scans += finished.full_scans;
                if finished.full_scans > 0
                    || finished.inputs_seen > 0
                    || finished.inputs_changed > 0
                    || s.last_pass.more_work
                    || finished.more_work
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
                s.busy = pending || summarizing;
            });
            if self.replacement_ready() {
                self.finish_replacement();
            }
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
                            self.answer(message, &busy, pending, &mut summary, &mut notices);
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
                                self.answer(message, &busy, pending, &mut summary, &mut notices);
                            }
                            Err(crossbeam_channel::TryRecvError::Empty) => break,
                        }
                    }
                    let watch_requested_discovery =
                        self.take_watched(&mut notices.paths, &mut watch_errors);
                    changed.extend(notices.paths.iter().cloned());
                    discover |= watch_requested_discovery;
                    more |= watch_requested_discovery || !changed.is_empty();
                    if more {
                        break;
                    }
                    if searched {
                        return Ok(self.stopped(summary));
                    }

                    // Summaries and search may finish after another input
                    // reached the watcher. Check for it before declaring the
                    // run idle.
                    let _doing = activity::doing("finishing summaries and search");
                    let began = Instant::now();
                    let search = self.writer.derive().map(|_| ());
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
            // Work in the pass may have consumed the wake without taking the
            // paths it announced. Check the watcher before going to sleep.
            let watched = self.watcher.as_ref().is_some_and(watch::Roots::has_changes);
            // While only the summary worker is busy, the loop serves requests
            // and turns idle as soon as the summaries are done, without
            // running turns or waiting a whole `live_every`. Each summary
            // wave the worker writes is an index commit; the subscription
            // turns it into a wake-up in this inbox, after which the loop
            // asks the writer what is still pending.
            let mut early = None;
            if !watched && !pending && summarizing {
                let wake = self.wake.clone().expect("the running loop's inbox");
                let commits = self.writer.completion_commits_with_wake(
                    polylogue_store::completion::CommittedParts::CONTENT,
                    move || {
                        let _ = wake.try_send(LoopMsg::Changed);
                    },
                );
                let mut summarizing = self.writer.summaries_pending().unwrap_or(0) > 0;
                while summarizing {
                    match self.requests.as_mut().expect("running inbox").recv() {
                        // A commit, or the watcher: a watched change ends
                        // the wait and the next turn takes it.
                        Ok(LoopMsg::Changed) => {
                            // Taking the subscription's cue re-arms it: a
                            // subscriber whose cue is still pending is not
                            // woken again.
                            let _ = commits.try_recv();
                            if self.watcher.as_ref().is_some_and(watch::Roots::has_changes) {
                                early = Some(Err(RecvTimeoutError::Timeout));
                                break;
                            }
                            summarizing = self.writer.summaries_pending().unwrap_or(0) > 0;
                        }
                        other => {
                            early = Some(other);
                            break;
                        }
                    }
                }
                if !summarizing {
                    busy(false);
                }
            }
            let requests = self.requests.as_mut().expect("running inbox");
            let mut msg = if let Some(msg) = early {
                msg
            } else if watched {
                match requests.recv_timeout(Duration::ZERO) {
                    Err(RecvTimeoutError::Timeout) => continue,
                    msg => msg,
                }
            } else if !self.config.reads_sources
                && !self.collect_indexes
                && (!pending || waits_for_change)
            {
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
                        self.answer(message, &busy, pending, &mut summary, &mut notices);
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
        let reconcile = self.source_walk_pending();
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
    fn answer(
        &mut self,
        message: LoopMsg,
        busy: &impl Fn(bool),
        pending: bool,
        summary: &mut RunSummary,
        notices: &mut FileNotices,
    ) {
        match message {
            LoopMsg::ReplaceIndex { serving, reply } => {
                self.replace_index(serving, reply);
                return;
            }
            LoopMsg::ReplacementReady => {
                self.finish_replacement();
                return;
            }
            _ => {}
        }
        if let LoopMsg::Sweep = message {
            self.catch_up.restart();
            return;
        }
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
                self.import_with_options(&paths, &options)
                    .map_err(ImportFailure::Import)
            });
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
        self.capture_notified_files(notices, summary);
        if let Some(requests) = &mut self.requests {
            requests.serving = false;
        }
        busy(pending);
    }

    /// Gives directly notified files a turn before another import can take
    /// the loop. Directory events still belong to ordinary reconciliation.
    fn capture_notified_files(&mut self, notices: &mut FileNotices, summary: &mut RunSummary) {
        if let Some(watcher) = &mut self.watcher {
            notices.paths.extend(
                watcher
                    .take_notices()
                    .into_iter()
                    .map(|path| collect::database_path(&self.config, &path).unwrap_or(path)),
            );
        }
        let paths = notices.take_turn();
        if paths.is_empty() || self.archive.stop().is_cancelled() {
            return;
        }
        let _doing = activity::doing("storing notified source files");
        let started = Instant::now();
        let mut pass = Pass::default();
        let result = (|| {
            self.load()?;
            let scope = self.cached_scope()?;
            let until = Instant::now() + self.config.live_every;
            self.requests.as_mut().expect("running inbox").live_until = Some(until);
            for path in &paths {
                self.source_retries.remove(path);
            }
            let result = self
                .plan_live_paths(&paths, &HashSet::new(), &mut pass)
                .and_then(|plans| self.capture_and_parse_watched(plans, &mut pass));
            self.requests.as_mut().expect("running inbox").live_until = None;
            pass.record_writes(self.flush_writes()?);
            scope.check()?;
            result?;
            if Instant::now() >= until {
                notices.paths.extend(paths.iter().cloned());
            } else {
                notices
                    .paths
                    .extend(paths.intersection(&self.source_retries).cloned());
            }
            Ok(())
        })();
        if let Err(error) = result {
            pass.errors
                .push(polylogue_model::Failure::of(&self.failed_read_turn(error)));
            notices.paths.extend(paths);
        }
        pass.seconds = started.elapsed().as_secs_f64();
        pass.more_work = summary.work.more_work || !notices.paths.is_empty();
        summary.work.add(pass);
    }

    fn stopped(&mut self, summary: RunSummary) -> RunSummary {
        if let Some(replacement) = self.replacement.take() {
            replacement.join();
        }
        self.captures = Databases::default();
        self.wake = None;
        self.requests = None;
        self.watcher = None;
        summary
    }
}

#[cfg(all(test, feature = "faults"))]
#[path = "pass/yield_tests.rs"]
mod yield_tests;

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

/// The earliest reading-order turn of bulk work not yet handed to the pool,
/// counting a capture on a worker as its parse still to come.
fn first_turn(
    waiting: &std::collections::VecDeque<Plan>,
    exports: &std::collections::VecDeque<Plan>,
    captures: &std::collections::VecDeque<compressed::RolloutCapture>,
    running: &HashMap<PathBuf, usize>,
) -> Option<usize> {
    waiting
        .iter()
        .chain(exports)
        .filter_map(|plan| plan.turn)
        .chain(captures.iter().filter_map(|capture| capture.turn))
        .chain(running.values().copied())
        .min()
}

/// Work outside the reading order goes when it can; ordered work goes in its
/// turn.
fn in_turn(turn: Option<usize>, first: Option<usize>) -> bool {
    turn.is_none_or(|turn| first.is_none_or(|first| turn <= first))
}
