//! One pass of the loop: capture what changed, then parse stored chains
//! pending a parse, newest first ([`crate::catch_up`]); and the loop that
//! runs passes.

use crate::file_capture::{CapturedFile, FileCapture, Framing};
use crate::plan::{InputState, ParseWork, Work, batch, input_key};
use crate::*;
use crossbeam_channel::RecvTimeoutError;
use polylogue_store::{
    Batch,
    activity::{self, ActivityGuard},
};
use std::collections::{BTreeSet, HashMap, VecDeque};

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

/// A pool submission holds its archived input until cancellation or completion.
enum ActiveJob {
    Range(Box<ParseWork>),
    Replace,
    Export,
    File { holds_worker: bool },
    Rollout(Priority, Option<usize>),
}

enum Ready {
    Parse(Box<ParseWork>),
    File(Box<FileCapture>),
    Rollout(Box<compressed::RolloutCapture>),
}

impl Ready {
    fn input(&self) -> &str {
        match self {
            Self::Parse(work) => &work.input.id,
            Self::File(work) => &work.input.id,
            Self::Rollout(work) => &work.input,
        }
    }

    fn path(&self) -> &Path {
        match self {
            Self::Parse(work) => &work.path,
            Self::File(work) => &work.path,
            Self::Rollout(work) => &work.path,
        }
    }

    fn priority(&self) -> Priority {
        match self {
            Self::Parse(work) => work.priority,
            Self::File(work) => work.priority,
            Self::Rollout(work) => work.priority,
        }
    }

    fn turn(&self) -> Option<usize> {
        match self {
            Self::Parse(work) => work.turn,
            Self::File(work) => work.turn,
            Self::Rollout(work) => work.turn,
        }
    }

    fn capture(&self) -> bool {
        matches!(self, Self::File(_) | Self::Rollout(_))
    }

    fn capture_holds_worker(&self) -> bool {
        match self {
            Self::File(file) => file.holds_worker(),
            Self::Rollout(_) => true,
            Self::Parse(_) => false,
        }
    }
}

// Capture can have an entire discovery walk waiting. Parse work is a
// page of stored chains or a recent capture. Keep it accessible without
// scanning the outstanding observations to dispatch or supersede it.
#[derive(Default)]
struct ReadyLane {
    parse: VecDeque<Ready>,
    capture: VecDeque<Ready>,
}

impl ReadyLane {
    fn eligible(&mut self, fits: impl Fn(&Ready) -> bool) -> Option<(&mut VecDeque<Ready>, usize)> {
        if let Some(at) = self.parse.iter().position(&fits) {
            Some((&mut self.parse, at))
        } else {
            // Discovery orders the first file of each origin ahead of older
            // rounds. If a stream needs a slot, let an active job finish
            // before admitting later captures in this lane.
            self.capture.front().filter(|work| fits(work))?;
            Some((&mut self.capture, 0))
        }
    }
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

    /// Fails `plan` with the parser's `failure` of its bytes and records it
    /// as its chain's state, at the position the chain was parsed to.
    /// Recording needs stored bytes; when it cannot be made, the failure
    /// stays the loop's own.
    pub(crate) fn record_failure(
        &mut self,
        plan: &mut ParseWork,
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
        plan: &mut ParseWork,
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
        plan: &mut ParseWork,
        failure: polylogue_model::ChainFailure,
        pass: &mut Pass,
    ) {
        if plan.failure_recorded || plan.size == 0 {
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
        plan: &ParseWork,
        failure: polylogue_model::ChainFailure,
        pass: &mut Pass,
    ) -> Result<(), EngineError> {
        let mut step = polylogue_store::ParsePart::failed(plan.parse_pos..plan.parse_pos, failure);
        step.reset = false;
        step.parse_version = plan.origin.parse_version();
        step.prepare();
        // The bytes are stored: the record names the chain they are in.
        let change = Change::Reparse { chain: plan.chain };
        let mut batch = batch(plan.input.clone(), change, plan.size);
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
                self.take_database_capture(completed, &mut total);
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
        let resume_capture = self.config.reads_sources && !self.watched_loaded;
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
        if resume_capture {
            self.resume_local_file_capture(&mut pass)?;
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
        if !discover
            && !self.catch_up_pending()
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
            self.execute_captures(changed_plans, &mut pass)?;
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
                .mtime_ns
                .cmp(&a.facts.mtime_ns)
                .then_with(|| a.path.cmp(&b.path))
        });
        fresh = collect::interleave_origins(fresh, |plan| plan.origin.name);
        self.order_new_work(&mut fresh);
        changed_inputs += (fresh.len() + self.rollout_captures.len()) as u64;
        let fresh_paths_for_yield: Vec<PathBuf> =
            fresh.iter().map(|plan| plan.path.clone()).collect();
        if !fresh.is_empty() || !self.rollout_captures.is_empty() {
            progress.enter("storing and reading new files");
            self.execute_captures(fresh, &mut pass)?;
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
        self.execute_captures(plans, &mut pass)?;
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
            self.resume_bundle_imports(&mut pass)?;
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
    /// rollouts and exports alike (`ParseWork::turn`).
    fn order_new_work(&mut self, fresh: &mut [FileCapture]) {
        enum Work {
            ParseWork(usize),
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
                let time = plan.facts.mtime_ns;
                work.push((time, plan.origin.name, Work::ParseWork(index)));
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
                Work::ParseWork(index) => fresh[index].turn = Some(base + turn),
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
    ) -> Result<Vec<FileCapture>, EngineError> {
        let mut plans = Vec::new();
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
                    Ok(compressed::RolloutStep::Unchanged) => {}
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
    fn live_captures(
        &mut self,
        busy: &HashSet<&Path>,
        pass: &mut Pass,
    ) -> Result<Vec<FileCapture>, EngineError> {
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
        self.capture_live_paths(&paths, busy, pass)
    }

    fn capture_live_paths(
        &mut self,
        paths: &BTreeSet<PathBuf>,
        busy: &HashSet<&Path>,
        pass: &mut Pass,
    ) -> Result<Vec<FileCapture>, EngineError> {
        let (mut found, unreadable) = collect::scan_paths(&self.config, paths);
        pass.unreadable_roots.extend(unreadable);
        self.capture_databases(&found, false, pass)?;
        found.retain(|file| {
            !file.origin.is_row_dump(&file.path)
                && !busy.contains(file.path.as_path())
                && !self.source_retries.contains(&file.path)
        });
        self.plan_found(found, Priority::Live, pass, &mut HashSet::new())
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
        let Some(progress) = reader.latest_stored_chain(&st.input_id)? else {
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
    ) -> Result<Option<FileCapture>, EngineError> {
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
    ) -> Result<Option<FileCapture>, EngineError> {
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
    ) -> Result<Option<FileCapture>, EngineError> {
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
    ) -> Result<Option<FileCapture>, EngineError> {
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

    /// Compares an observed file with its last committed archive revision.
    pub(crate) fn plan(
        &mut self,
        path: &Path,
        now: FileFacts,
        work: &mut FileCaptureWork,
    ) -> Result<Option<FileCapture>, EngineError> {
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
            let progress = reader
                .latest_stored_chain(&st.input_id)?
                .filter(|progress| {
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
        let (stored_upto, priority) = match &change {
            Change::First | Change::Rewritten => (0, Priority::Bulk),
            Change::Appended { .. } => (st.stored, Priority::Live),
            // Unchanged bytes are parsed by catch-up, in its order.
            Change::Unchanged | Change::Disappeared => return Ok(None),
            Change::Reparse { .. } | Change::Observed { .. } | Change::Shorter { .. } => {
                unreachable!()
            }
        };
        let chain = match change {
            Change::Appended { .. } => st.chain,
            _ => None,
        };
        Ok(Some(FileCapture {
            path: path.to_path_buf(),
            origin: st.origin,
            input: input_key(st.input_id.clone(), st.origin, false),
            change,
            observation: obs,
            facts: now,
            stored: stored_upto,
            chain,
            priority,
            turn: None,
            chunk: self.config.chunk,
            frozen: frozen_file,
            framing: Framing::of(st.origin, path),
        }))
    }

    /// Runs steps of the index's queued table-group recomputes until none
    /// is left, a request comes or a watched source changes; true when it
    /// stopped for a changed source. Each step is newest first and commits
    /// on its own, so a stop loses at most one step.
    pub(crate) fn recompute_groups(&mut self, pass: &mut Pass) -> Result<bool, EngineError> {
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
        let mut parse = Vec::new();
        for c in pending {
            if self.poll_request() {
                break;
            }
            activity::progressed();
            let Some(origin) =
                polylogue_sources::origin::by_name(&c.format).filter(|origin| has_parse(origin))
            else {
                continue;
            };
            let input = input_key(c.input, origin, c.imported);
            let Some(path) = c.path else {
                let reason = "the stored input has no recorded path";
                let mut plan = self.reparse_plan(
                    PathBuf::new(),
                    origin,
                    input,
                    c.chain,
                    c.stored,
                    &c.state,
                    c.state.parsed_to(),
                    None,
                );
                pass.errors.push(refused_input(&plan.input.id, reason));
                self.record_stop(
                    &mut plan,
                    polylogue_model::ChainFailure::refused(reason),
                    pass,
                );
                continue;
            };
            // Live scheduling and watched-file bookkeeping are optional.
            // They cannot change how the archive's bytes are parsed.
            let watched = self.inputs.get(&path).filter(|st| {
                self.config.reads_sources
                    && c.current
                    && !c.imported
                    && st.input_id == input.id
                    && st.origin.name == origin.name
                    && st.unread.is_none()
            });
            let tracked = watched.is_some();
            let parser = (origin.open)(&path);
            let mut plan = self.reparse_plan(
                path,
                origin,
                input,
                c.chain,
                c.stored,
                &c.state,
                c.parse_from,
                parser.as_ref(),
            );
            plan.input_finished = c.imported;
            if tracked && origin.arrival == polylogue_sources::Arrival::Live {
                plan.priority = Priority::Live;
            }
            parse.push(plan);
        }
        self.execute_plans(parse, pass)
    }

    /// The plan for a watched location whose current chain the index is
    /// behind while its file is gone, moved or unchanged.
    pub(crate) fn stored_plan(&mut self, path: &Path) -> Result<Option<ParseWork>, EngineError> {
        let Some(st) = self.inputs.get(path) else {
            return Ok(None);
        };
        if st.chain.is_none() || !has_parse(st.origin) || st.stored == 0 || st.unread.is_some() {
            return Ok(None);
        }
        let latest = self
            .reads
            .reader()?
            .latest_chain(&st.input_id)?
            .ok_or_else(|| {
                polylogue_store::StoreError::invalid("the stored revision disappeared")
            })?;
        Ok(self.plan_current_chain(path, &latest))
    }

    /// The committed chain determines both the watched progress and its
    /// parse work. A producer that already has this read can hand it over.
    pub(crate) fn plan_current_chain(
        &mut self,
        path: &Path,
        latest: &polylogue_store::LatestChain,
    ) -> Option<ParseWork> {
        let st = self.inputs.get_mut(path)?;
        st.take_progress(latest);
        if st.stored == 0 || !has_parse(st.origin) || st.unread.is_some() {
            return None;
        }
        let (input_id, origin) = (st.input_id.clone(), st.origin);
        let from = match crate::plan::chain_parse_need(origin, latest) {
            polylogue_model::chain::ParseNeed::Extend { from } => from,
            polylogue_model::chain::ParseNeed::Whole => 0,
            polylogue_model::chain::ParseNeed::No | polylogue_model::chain::ParseNeed::Remove => {
                return None;
            }
        };
        let mut plan = self.reparse_plan(
            path.to_path_buf(),
            origin,
            input_key(
                input_id,
                origin,
                latest.imported || origin.route.is_imported(),
            ),
            latest.chain,
            latest.stored,
            &latest.state,
            from,
            (origin.open)(path).as_ref(),
        );
        plan.input_finished = latest.imported;
        self.planned.insert(path.to_path_buf());
        Some(plan)
    }

    /// A parse-only plan over a chain's stored bytes, from `from`: where
    /// [`polylogue_model::chain::due`] says its parse goes on, or 0 to parse
    /// it from the start, as a replacement of a parse it has. A parser that
    /// reads whole documents always starts at 0. The parser state itself is
    /// restored as the plan starts ([`Engine::load_stored`]).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn reparse_plan<Continuation>(
        &self,
        path: PathBuf,
        origin: &'static OriginSpec,
        input: InputKey,
        chain: i64,
        stored: u64,
        state: &polylogue_model::chain::ChainState<Continuation>,
        from: u64,
        parser: Option<&polylogue_sources::Parse>,
    ) -> ParseWork {
        let resumes = parser.is_some_and(polylogue_sources::Parse::reads_in_order);
        let parse_pos = if resumes { from } else { 0 };
        let export = matches!(parser, Some(polylogue_sources::Parse::Export(_)));
        let mut plan = ParseWork::stored(
            path,
            origin,
            input,
            chain,
            stored,
            parse_pos,
            pool::Bytes::Unloaded {
                chain,
                length: stored,
                decoded: parse_pos == 0 && !export,
            },
            self.config.chunk,
        );
        plan.work = if replaces(state, origin) && parse_pos == 0 {
            Work::Replace
        } else {
            Work::parse(parser)
        };
        plan
    }

    /// Opens stored bytes and restores the parser's state, when resuming.
    pub(super) fn load_stored(&self, plan: &mut ParseWork) -> Result<(), EngineError> {
        let pool::Bytes::Unloaded {
            chain,
            length,
            mut decoded,
        } = plan.source
        else {
            return Ok(());
        };
        let reader = self.reads.reader()?;
        // This snapshot validates the whole range, including any prefix a
        // saved parser state has already read.
        let stored = reader.stored_chain(&plan.input.id, chain, length)?;
        if plan.parse_pos > 0 {
            let state = reader.chain_state(&plan.input.id, chain)?;
            if state.version() == Some(plan.origin.parse_version().as_str())
                && state.parsed_to() == plan.parse_pos
                && plan.parse_pos <= stored.length
                && let Some(resume) = state.resume()
            {
                plan.parser_state = Some(resume.0.clone().unwrap_or(polylogue_model::Json::Null));
                decoded = false;
            } else {
                plan.parse_pos = 0;
                plan.work = Work::Replace;
            }
        }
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

    /// Records a refused stored input before submitting readable chains.
    fn admit(
        &mut self,
        plan: ParseWork,
        pass: &mut Pass,
    ) -> Result<Option<ParseWork>, EngineError> {
        polylogue_store::fault::check("pass.admit", &plan.path.to_string_lossy())?;
        let mut plan = plan;
        if let Some(reason) = compressed::rollout_refusal(&plan.input)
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
            return Ok(None);
        }
        Ok(Some(plan))
    }

    pub(crate) fn execute_captures(
        &mut self,
        files: Vec<FileCapture>,
        pass: &mut Pass,
    ) -> Result<(), EngineError> {
        self.run_ready(
            files
                .into_iter()
                .map(|file| Ready::File(Box::new(file)))
                .collect(),
            pass,
            None,
        )
    }

    pub(crate) fn execute_plans(
        &mut self,
        plans: Vec<ParseWork>,
        pass: &mut Pass,
    ) -> Result<(), EngineError> {
        self.execute_plans_until(plans, pass, None)
    }

    pub(crate) fn execute_plans_until(
        &mut self,
        plans: Vec<ParseWork>,
        pass: &mut Pass,
        deadline: Option<Instant>,
    ) -> Result<(), EngineError> {
        let mut ready = Vec::with_capacity(plans.len());
        for plan in plans {
            if self.poll_request() || deadline.is_some_and(|at| Instant::now() >= at) {
                break;
            }
            if let Some(plan) = self.admit(plan, pass)? {
                ready.push(Ready::Parse(Box::new(plan)));
            }
        }
        self.run_ready(ready, pass, deadline)
    }

    fn run_ready(
        &mut self,
        mut ready: Vec<Ready>,
        pass: &mut Pass,
        deadline: Option<Instant>,
    ) -> Result<(), EngineError> {
        self.take_rollouts(&mut ready);
        if ready.is_empty() {
            return Ok(());
        }
        ready.sort_by_key(Ready::turn);
        let mut live = ReadyLane::default();
        let mut bulk = ReadyLane::default();
        for work in ready {
            let lane = if work.priority() == Priority::Live {
                &mut live
            } else {
                &mut bulk
            };
            if work.capture() {
                lane.capture.push_back(work);
            } else {
                lane.parse.push_back(work);
            }
        }
        let mut active: HashMap<String, (PathBuf, ActiveJob)> = HashMap::new();
        let deadline = deadline.or_else(|| {
            self.requests
                .as_ref()
                .and_then(|requests| requests.live_until)
        });
        let workers = self.parse_workers()?;
        let pool = &workers.pool;
        let room = self.config.workers.max(1) * IN_POOL_PER_WORKER;
        let capture_room = (self.config.workers / 2).max(1);
        let export_room = (self.config.workers / 4).max(1);
        let every = self.config.live_every;
        let mut last_live = Instant::now();
        let mut live_streak = 0;
        let mut draining = false;
        let mut refused = Vec::new();
        loop {
            let stopped = self.archive.stop().is_cancelled();
            let expired = deadline.is_some_and(|at| Instant::now() >= at);
            if !draining && (stopped || expired || self.poll_request()) {
                draining = true;
                if expired {
                    workers
                        .yielding
                        .store(true, std::sync::atomic::Ordering::Release);
                }
                live = ReadyLane::default();
                bulk = ReadyLane::default();
                for input in pool.cancel_queued() {
                    active.remove(&input);
                }
            }
            if !draining && last_live.elapsed() >= every {
                last_live = Instant::now();
                let busy = active
                    .values()
                    .map(|(path, _)| path.as_path())
                    .chain(live.capture.iter().chain(&bulk.capture).map(Ready::path))
                    .collect();
                let mut fresh: Vec<_> = self
                    .live_captures(&busy, pass)?
                    .into_iter()
                    .map(|file| Ready::File(Box::new(file)))
                    .collect();
                self.take_rollouts(&mut fresh);
                for work in fresh.into_iter().rev() {
                    let queue = if work.priority() == Priority::Live {
                        &mut live
                    } else {
                        &mut bulk
                    };
                    queue.capture.push_front(work);
                }
            }
            while !draining && active.len() < room {
                let captures = active
                    .values()
                    .filter(|(_, job)| {
                        matches!(
                            job,
                            ActiveJob::File { holds_worker: true } | ActiveJob::Rollout(..)
                        )
                    })
                    .count();
                let exports = active
                    .values()
                    .filter(|(_, job)| matches!(job, ActiveJob::Export))
                    .count();
                let live_range = active.values().any(|(_, job)| matches!(job, ActiveJob::Range(parse) if parse.priority == Priority::Live));
                let eligible = |work: &Ready| {
                    !active.contains_key(work.input())
                        && (!work.capture_holds_worker() || captures < capture_room)
                        && (!matches!(work, Ready::Parse(plan) if plan.work == Work::Export)
                            || exports < export_room
                                && (work.priority() == Priority::Live
                                    || !live_range
                                    || live_streak >= LIVE_BURST))
                };
                let (first, second) = if live_streak >= LIVE_BURST {
                    (&mut bulk, &mut live)
                } else {
                    (&mut live, &mut bulk)
                };
                let Some((queue, at)) = first
                    .eligible(eligible)
                    .or_else(|| second.eligible(eligible))
                else {
                    break;
                };
                let mut work = queue.remove(at).expect("a ready input");
                let priority = work.priority();
                let input = work.input().to_owned();
                let path = work.path().to_path_buf();
                let bytes = match &mut work {
                    Ready::File(file) => file.memory(),
                    Ready::Rollout(_) => 0,
                    Ready::Parse(plan) => {
                        if plan.work == Work::Range {
                            self.load_stored(plan)?;
                        }
                        if plan.finished() {
                            continue;
                        }
                        match plan.work {
                            Work::Range => {
                                let (from, to) = plan.next_range();
                                to - from
                            }
                            Work::Replace => plan.size,
                            Work::Export => 0,
                        }
                    }
                };
                if !pool.has_room(bytes) {
                    queue.insert(at, work);
                    break;
                }
                let (submitted, job) = match work {
                    Ready::File(file) => {
                        let mut context = self.source_read_context(
                            &path,
                            file.origin.name,
                            polylogue_store::source_read::ReadRoute::NativeCapture,
                        );
                        context.facts = Some(file.facts);
                        let holds_worker = file.holds_worker();
                        (
                            pool.submit_file(*file, context),
                            ActiveJob::File { holds_worker },
                        )
                    }
                    Ready::Rollout(capture) => {
                        let turn = capture.turn;
                        (
                            pool.submit_capture(*capture),
                            ActiveJob::Rollout(priority, turn),
                        )
                    }
                    Ready::Parse(mut plan) => match plan.work {
                        Work::Export => (pool.submit_export(*plan), ActiveJob::Export),
                        Work::Replace => (pool.submit_chain(*plan), ActiveJob::Replace),
                        Work::Range => {
                            let submitted = pool.submit(plan.next_job());
                            if submitted {
                                pass.bytes_read += bytes;
                            }
                            (submitted, ActiveJob::Range(plan))
                        }
                    },
                };
                if !submitted {
                    break;
                }
                active.insert(input, (path, job));
                live_streak = if priority == Priority::Live {
                    (live_streak + 1).min(LIVE_BURST)
                } else {
                    0
                };
            }
            if active.is_empty() {
                break;
            }
            let done = match workers
                .done
                .recv_timeout(every.max(Duration::from_millis(10)))
            {
                Ok(done) => done,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(EngineError::internal("the worker reply channel closed"));
                }
            };
            activity::progressed();
            let captured = matches!(
                done,
                pool::FinishedJob::File(_) | pool::FinishedJob::Captured(_)
            );
            let completion = match done {
                pool::FinishedJob::File(file) => {
                    active.remove(&file.work.input.id);
                    self.finish_capture(*file, pass, draining)?
                }
                pool::FinishedJob::Captured(capture) => {
                    let Some((path, ActiveJob::Rollout(priority, turn))) =
                        active.remove(&capture.input)
                    else {
                        return Err(EngineError::internal(
                            "rollout capture answered without active work",
                        ));
                    };
                    match self.captured_rollout(*capture, pass) {
                        Ok(true) if !draining => {
                            let ready = self.stored_plan(&path)?;
                            if let Some(mut plan) = ready {
                                plan.priority = priority;
                                plan.turn = turn;
                                self.admit(plan, pass)?.map(Box::new)
                            } else {
                                None
                            }
                        }
                        Ok(_) => None,
                        Err(error) => {
                            pass.errors.push(
                                polylogue_model::Failure::new(path.display(), &error)
                                    .doing("capture"),
                            );
                            None
                        }
                    }
                }
                pool::FinishedJob::Chain(done) => {
                    active.remove(&done.plan.input.id);
                    pass.bytes_read += done.bytes_read;
                    self.finish_chain(done.plan, done.written, pass);
                    None
                }
                pool::FinishedJob::Export(done) => {
                    let pool::ExportDone { mut plan, outcome } = *done;
                    active.remove(&plan.input.id);
                    match outcome {
                        Ok(read) => pass.bytes_read += read.bytes_read,
                        Err(EngineError::Stopped) => {}
                        Err(error) => self.chain_failed(&mut plan, "parse", error, pass),
                    }
                    None
                }
                pool::FinishedJob::Range(done) => {
                    let Some((_, ActiveJob::Range(mut plan))) = active.remove(&done.input) else {
                        return Err(EngineError::internal("range answered without active work"));
                    };
                    match &done.outcome {
                        pool::JobOutcome::Cancelled(error)
                        | pool::JobOutcome::WriteFailed(error) => {
                            if let Some(error) = error {
                                pass.errors.push(polylogue_model::Failure::new(
                                    done.path.display(),
                                    error,
                                ));
                            }
                            None
                        }
                        pool::JobOutcome::Refused(error) => {
                            let reason = error.as_ref().map_or_else(
                                || "the writer refused its rows".to_owned(),
                                |error| format!("the writer refused its rows: {error}"),
                            );
                            refused.push((plan, polylogue_model::ChainFailure::malformed(reason)));
                            None
                        }
                        _ => {
                            if let pool::JobOutcome::Failed { error, .. } = &done.outcome {
                                pass.errors.push(polylogue_model::Failure::new(
                                    done.path.display(),
                                    error,
                                ));
                            }
                            plan.apply(*done);
                            (!plan.finished() && !draining).then_some(plan)
                        }
                    }
                }
            };
            if let Some(plan) = completion {
                // A fresh receipt may supersede a queued view of the same
                // chain. Different chains of one input still keep their work.
                if captured {
                    let still_due = |work: &Ready| {
                        !matches!(work, Ready::Parse(other)
                        if other.input.id == plan.input.id && other.chain == plan.chain
                            && other.size <= plan.size)
                    };
                    live.parse.retain(still_due);
                    bulk.parse.retain(still_due);
                }
                let queue = if plan.priority == Priority::Live {
                    &mut live
                } else {
                    &mut bulk
                };
                queue.parse.push_front(Ready::Parse(plan));
            }
        }
        if deadline.is_some() {
            workers
                .yielding
                .store(false, std::sync::atomic::Ordering::Release);
        }
        pass.record_writes(self.flush_writes()?);
        for (mut plan, failure) in refused {
            self.record_failure(&mut plan, failure, pass);
        }
        self.parse_workers = Some(workers);
        if self.archive.stop().is_cancelled() {
            return Err(EngineError::Stopped);
        }
        Ok(())
    }

    fn take_rollouts(&mut self, ready: &mut Vec<Ready>) {
        ready.extend(
            self.rollout_captures
                .drain(..)
                .map(|rollout| Ready::Rollout(Box::new(rollout))),
        );
    }

    fn finish_capture(
        &mut self,
        captured: CapturedFile,
        pass: &mut Pass,
        draining: bool,
    ) -> Result<Option<Box<ParseWork>>, EngineError> {
        let CapturedFile {
            work,
            read,
            stored,
            metrics,
            result,
            from,
            ..
        } = captured;
        pass.bytes_read += read + metrics.prefix_bytes;
        pass.bytes_stored += stored;
        pass.file_capture.add(metrics);
        let state = self
            .inputs
            .get_mut(&work.path)
            .expect("a captured file is tracked");
        if let Some(chain) = work.chain {
            state.stored = work.stored;
            state.chain = Some(chain);
        }
        match result {
            Ok(()) => {
                state.unread = None;
                state.facts = Some(work.facts);
                if let Some(chain) = work.chain {
                    self.capture_referenced_files(
                        work.origin,
                        &work.input.id,
                        chain,
                        from..work.stored,
                        pass,
                    );
                }
                if !draining && let Some(mut plan) = self.stored_plan(&work.path)? {
                    plan.priority = work.priority;
                    plan.turn = work.turn;
                    return Ok(self.admit(plan, pass)?.map(Box::new));
                }
            }
            Err(EngineError::Stopped) => self.retry_source(work.path, pass),
            Err(error) if error.source_changed() => self.retry_source(work.path, pass),
            Err(error) => {
                // Archive rejection can pass even if the source has not
                // changed. A failed source read waits for a new observation.
                if matches!(error, EngineError::Store(_)) {
                    self.retry_source(work.path.clone(), pass);
                } else {
                    state.unread = Some(work.facts);
                }
                pass.errors.push(
                    polylogue_model::Failure::new(work.path.display(), &error).doing("capture"),
                );
            }
        }
        Ok(None)
    }

    /// The engine's parse pool, kept between runs. A loop answering
    /// requests shares its yield flag with the workers, so a pool made
    /// before that loop is replaced.
    pub(crate) fn parse_workers(&mut self) -> Result<pool::Workers, EngineError> {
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

    fn finish_chain(
        &mut self,
        plan: ParseWork,
        written: Result<Option<u64>, EngineError>,
        pass: &mut Pass,
    ) {
        match written {
            Ok(Some(written)) => {
                pass.messages_written += written;
            }
            Ok(None) | Err(EngineError::Stopped) => {}
            Err(error) => {
                pass.errors.push(
                    polylogue_model::Failure::new(plan.path.display(), &error).doing("re-parse"),
                );
            }
        }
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
            crate::plan::chain_parse_need(st.origin, &latest),
            polylogue_model::chain::ParseNeed::Extend { .. }
                | polylogue_model::chain::ParseNeed::Whole
        ))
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
                .capture_live_paths(&paths, &HashSet::new(), &mut pass)
                .and_then(|files| self.execute_captures(files, &mut pass));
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
fn replaces<Continuation>(
    state: &polylogue_model::chain::ChainState<Continuation>,
    origin: &OriginSpec,
) -> bool {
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
