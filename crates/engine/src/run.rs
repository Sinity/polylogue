//! The loop. It owns no work of its own: each step lets capture look at
//! what changed and each catch-up read what is pending, and then waits for
//! the next event (a task's result, a watch event, a request, a time).
//! Nothing in a step waits for a worker, so a file being written, an import
//! and catch-up proceed beside one another.

use crate::*;
use crossbeam_channel::{Receiver, never, select};
use polylogue_model::{Cause, Failure};
use polylogue_store::activity::{self, ActivityGuard};

/// Sessions, texts or events one step of a table-group recompute covers.
pub(crate) const RECOMPUTE_STEP_ROWS: usize = 2_000;
/// How often `status` is told of work still going on.
const PUBLISH_EVERY: Duration = Duration::from_secs(1);
/// How often the loop looks again while something is in hand that sends
/// no event, such as request expiry or a tool-database read with no
/// loop to wake. Workers also signal the bounded results inbox.
const POLL: Duration = Duration::from_millis(20);

/// What the loop thread is doing between two idle points: one phase at a
/// time, shown by `status` and timed for the report. Workers show their
/// own activity without counting the same time twice.
#[derive(Default)]
pub(crate) struct Phases(Option<Timed>, bool);

struct Timed {
    phase: &'static str,
    began: Instant,
    _working: ActivityGuard,
    doing: ActivityGuard,
    /// The record in `status.work` and its running part.
    whole: activity::StageHandle,
    part: activity::StageHandle,
    seconds: Vec<(&'static str, Duration)>,
}

impl Phases {
    /// Phases that are neither shown nor timed: the loop thread's steps
    /// for an index that does not serve yet, which shows its own stage.
    pub(crate) fn unseen() -> Self {
        Self(None, true)
    }

    /// The loop thread starts `phase`.
    pub(crate) fn enter(&mut self, phase: &'static str) {
        if self.1 {
            return;
        }
        let now = Instant::now();
        match &mut self.0 {
            Some(timed) if timed.phase == phase => {}
            Some(timed) => {
                timed.record(now);
                timed.phase = phase;
                timed.doing = activity::doing(phase);
                timed.part = timed.whole.child(phase);
            }
            None => {
                let working = activity::doing(polylogue_model::missing::stages::WORKING);
                let whole = activity::StageHandle::start_recurring(
                    polylogue_model::missing::stages::WORKING,
                );
                self.0 = Some(Timed {
                    phase,
                    began: now,
                    _working: working,
                    doing: activity::doing(phase),
                    part: whole.child(phase),
                    whole,
                    seconds: Vec::new(),
                });
            }
        }
    }

    /// Whether the loop thread has done anything since it was last idle.
    fn open(&self) -> bool {
        self.0.is_some()
    }

    /// The loop is idle: the phases' times go into `report`.
    fn end(&mut self, report: &mut Report) {
        let Some(mut timed) = self.0.take() else {
            return;
        };
        timed.record(Instant::now());
        report.stages = timed
            .seconds
            .into_iter()
            .map(|(phase, elapsed)| (phase.into(), elapsed.as_millis() as f64 / 1000.0))
            .collect();
        report.seconds = report.stages.iter().map(|(_, seconds)| seconds).sum();
    }
}

impl Timed {
    fn record(&mut self, now: Instant) {
        let elapsed = now.duration_since(self.began);
        match self
            .seconds
            .iter_mut()
            .find(|(phase, _)| *phase == self.phase)
        {
            Some((_, total)) => *total += elapsed,
            None => self.seconds.push((self.phase, elapsed)),
        }
        self.began = now;
    }
}

enum Woke {
    /// A task's result is with its owner.
    Answered,
    Message(LoopMsg),
    Timeout,
    Closed,
}

impl Engine {
    /// Whether neither half has anything found, pending or in flight, the
    /// serving index has parsed every input that lagged, and no table
    /// group waits to be recomputed.
    pub(crate) fn quiet(&self) -> bool {
        (!self.config.captures || self.capture.quiet())
            && self.catch_up.quiet()
            && self.catch_up.walked()
            && !self.recomputing
    }

    /// Removes the files of indexes nothing reads any more; those still
    /// read are looked at again on a later turn.
    pub(crate) fn collect_unused_indexes(&mut self) {
        if self.collect_indexes {
            self.collect_indexes = match self.writer.collect_indexes() {
                Ok(all_released) => !all_released,
                Err(error) => {
                    polylogue_store::log!(warning, "collecting unused index files: {error}");
                    false
                }
            };
        }
    }

    /// What is failing now, for `status`: the sources and steps capture
    /// retries, the chains catch-up retries in the serving index and in
    /// one being built, and the loop's own last step.
    fn failing(&self) -> Vec<Failure> {
        let waiting = self.capture.references.lock().expect("waiting references");
        self.capture
            .retries
            .failures()
            .chain(self.catch_up.retries.failures())
            .chain(&self.loop_failure)
            .cloned()
            .chain(waiting.failures().cloned())
            .chain(
                self.new_index
                    .iter()
                    .flat_map(|new_index| new_index.failing()),
            )
            .collect()
    }

    /// One step: capture and each catch-up take their tasks' results and
    /// step. True when the next step is wanted at once: capture has files
    /// left to compare, or a recompute has steps left.
    fn step(&mut self, report: &mut Report, captures: bool) -> Result<bool, EngineError> {
        let stopping = self.archive.stop().is_cancelled();
        self.step_as(report, captures, stopping)
    }

    /// One step; when `stopping`, results are taken and nothing is begun
    /// or published.
    fn step_as(
        &mut self,
        report: &mut Report,
        captures: bool,
        stopping: bool,
    ) -> Result<bool, EngineError> {
        let mut again = false;
        if stopping {
            self.capture.take_results(report);
        } else if captures {
            again = self.capture.step(&self.pool, report, &mut self.phases)?;
        }
        if !stopping
            && self
                .new_index
                .as_ref()
                .is_some_and(new_index::NewIndex::prepared)
        {
            self.step_new_index()?;
            return Ok(false);
        }
        self.catch_up
            .step(&self.pool, stopping, report, &mut self.phases)?;
        if !stopping {
            self.replace_large_backlog()?;
            self.step_new_index()?;
        }
        let waiting = !stopping
            && (!captures || self.capture.quiet())
            && self.catch_up.quiet()
            && self.catch_up.walked();
        if waiting && self.new_index.is_none() {
            self.apply_markers(report)?;
        }
        if self.recomputing && !stopping && (waiting || self.catch_up.waits_for_tables()) {
            self.recompute()?;
            // The next step follows at once.
            again |= self.recomputing;
        }
        Ok(again)
    }

    /// One step of the index's queued table-group recomputes, which run
    /// when no input waits, or when the list of lagging inputs waits for
    /// them. Each step is newest first and commits on its
    /// own, so a stop loses at most one step.
    fn recompute(&mut self) -> Result<(), EngineError> {
        self.phases.enter("recomputing index tables");
        let Some(step) = self.writer.recompute_step(RECOMPUTE_STEP_ROWS)? else {
            self.recomputing = false;
            self.recompute_stage = None;
            return Ok(());
        };
        let stage = self.recompute_stage.get_or_insert_with(|| {
            use polylogue_model::missing::stages;
            let name = match step.group.as_str() {
                "live" => stages::LIVE_STATES.to_owned(),
                "places" => stages::PLACES.to_owned(),
                "capture_facts" => stages::CAPTURE_FACTS.to_owned(),
                group => format!("recomputing the {group} tables"),
            };
            let stage = activity::StageHandle::start(name).newest_first();
            stage.reason("the rules for these tables changed in this version");
            stage
        });
        stage.set_done(step.done);
        if let Some(total) = step.total {
            stage.total(total);
        }
        Ok(())
    }

    fn wait(&self, inbox: &Receiver<LoopMsg>, until: Option<Instant>) -> Woke {
        let timeout = until.map_or(Duration::from_secs(3600), |at| {
            at.saturating_duration_since(Instant::now())
        });
        select! {
            recv(self.answered) -> answered => answered.map_or(Woke::Closed, |()| Woke::Answered),
            recv(inbox) -> message => message.map_or(Woke::Closed, Woke::Message),
            default(timeout) => Woke::Timeout,
        }
    }

    /// When the loop next looks with no event: at once while capture
    /// compares files, soon while something is in hand, else at the halves'
    /// own times.
    fn next_look(&self, again: bool) -> Option<Instant> {
        if again {
            return Some(Instant::now());
        }
        let in_hand = !self.quiet() || self.new_index.is_some();
        let times = [
            in_hand.then(|| Instant::now() + POLL),
            self.config
                .captures
                .then(|| self.capture.wakes_at())
                .flatten(),
            self.catch_up.wakes_at(),
        ];
        times.into_iter().flatten().min()
    }

    /// Steps until `ended` holds or `deadline` comes, with no inbox.
    #[cfg(any(test, feature = "fixture"))]
    pub(crate) fn drive(
        &mut self,
        report: &mut Report,
        deadline: Option<Instant>,
        ended: impl Fn(&Self) -> bool,
    ) -> Result<(), EngineError> {
        self.drive_halves(report, deadline, self.config.captures, |engine| {
            Ok(ended(engine))
        })
    }

    /// As [`Self::drive`], with capture left where it stands: an import
    /// waits for its parse without a walk of every source in between.
    pub(crate) fn drive_catch_up(
        &mut self,
        report: &mut Report,
        deadline: Option<Instant>,
        ended: impl FnMut(&Self) -> Result<bool, EngineError>,
    ) -> Result<(), EngineError> {
        self.drive_halves(report, deadline, false, ended)
    }

    fn drive_halves(
        &mut self,
        report: &mut Report,
        deadline: Option<Instant>,
        captures: bool,
        mut ended: impl FnMut(&Self) -> Result<bool, EngineError>,
    ) -> Result<(), EngineError> {
        loop {
            if self.archive.stop().is_cancelled() {
                self.end_tasks(report);
                return Err(EngineError::Stopped);
            }
            let again = match self.step(report, captures) {
                Ok(again) => again,
                Err(error) => {
                    self.step_failed();
                    return Err(error);
                }
            };
            if ended(self)? || deadline.is_some_and(|at| Instant::now() >= at) {
                return Ok(());
            }
            let until = [self.next_look(again), deadline]
                .into_iter()
                .flatten()
                .min();
            self.wait(&never(), until);
        }
    }

    /// A step failed part way: capture compares the sources again with what
    /// the archive holds. Catch-up keeps its place: each of its parts leaves
    /// what it did not finish to the next step.
    fn step_failed(&mut self) {
        self.capture.reload();
        self.capture.walk();
    }

    /// At a stop, however it was asked for: tasks no worker started are
    /// ended as stopped, started ones end after their part, and what they
    /// handed over commits. Nothing is begun or published afterwards.
    fn end_tasks(&mut self, report: &mut Report) {
        self.pool.end_tasks();
        // Their results are taken so that what they stored is counted.
        if let Err(error) = self.step_as(report, false, true) {
            report.errors.push(Failure::of(&error));
        }
        self.commit(report);
    }

    /// Commits what the serving index's writer holds and counts it.
    #[cfg(any(test, feature = "fixture"))]
    pub(crate) fn flush(&mut self, report: &mut Report) -> Result<(), EngineError> {
        self.catch_up.commit(report)?;
        if self.new_index.is_none() && self.catch_up.quiet() && self.catch_up.walked() {
            self.apply_markers(report)?;
        }
        Ok(())
    }

    fn apply_markers(&mut self, report: &mut Report) -> Result<(), EngineError> {
        // They are applied from the index once authored writes are accepted.
        if self.archive.write_hold().held() {
            return Ok(());
        }
        let reader = self.reads.reader()?;
        let at = reader.read_position()?;
        let position = (at.index_instance, at.index);
        if self.catch_up.markers_through.as_ref() != Some(&position) {
            let failures = reader.apply_markers(
                self.catch_up.writer.archive(),
                &self.config.machine,
                self.config.clock.now().into(),
            )?;
            report.errors.extend(failures);
            self.catch_up.markers_through = Some(position);
        }
        Ok(())
    }

    /// Commits what the writers hold, counts it, and has capture read the
    /// archive's facts again when a write it relied on was not confirmed.
    fn commit(&mut self, report: &mut Report) {
        self.phases.enter("committing changes");
        let before = report.errors.len();
        if let Err(error) = self.catch_up.commit(report) {
            report.errors.push(Failure::of(&error));
        }
        if report.errors.len() > before {
            self.capture.reload();
        }
    }

    /// Captures what changed at the sources, parses every pending chain,
    /// and waits for summaries and search: the loop run until it is idle,
    /// for a caller with no loop running (tests, tools). Returns what was
    /// done.
    #[cfg(any(test, feature = "fixture"))]
    pub fn run_until_idle(&mut self) -> Result<Report, EngineError> {
        let watching = self.config.captures && self.capture.watcher.is_none();
        if watching {
            let (wake, _) = crossbeam_channel::unbounded();
            self.capture.watcher =
                Some(watch::Roots::new(&self.config, wake, self.archive.stop())?);
        }
        let mut report = Report::default();
        if self.config.captures {
            self.capture.walk();
            self.capture.again_now();
        }
        // The caller may have changed chain states itself: every input is
        // judged again.
        self.catch_up.retry_now();
        self.catch_up.walk_again();
        let stop = self.archive.stop().clone();
        let result = polylogue_store::cancellation::under(&stop, || {
            self.drive(&mut report, None, Self::quiet)?;
            self.commit(&mut report);
            if self.new_index.is_none() && self.catch_up.quiet() && self.catch_up.walked() {
                self.apply_markers(&mut report)?;
            }
            self.phases.enter("finishing summaries and search");
            report.sessions_summarized += self.writer.summarize()?;
            Ok(())
        });
        if watching {
            self.capture.watcher = None;
        }
        if result.is_err() {
            self.commit(&mut report);
        }
        report.more_work = self.capture.waits() || self.catch_up.wakes_at().is_some();
        self.end_report(
            &mut report,
            if result.is_ok() {
                "completed"
            } else {
                "failed"
            },
        );
        result.map(|()| report)
    }

    /// Ends a report: its phases' times, and a line in the performance log
    /// when anything was done.
    fn end_report(&mut self, report: &mut Report, outcome: &str) {
        if outcome == "failed"
            && let Some(timed) = &self.phases.0
        {
            let reason = report
                .errors
                .last()
                .map_or_else(|| timed.phase.to_owned(), ToString::to_string);
            timed.part.fail(&reason);
            timed.whole.fail(&reason);
        }
        self.phases.end(report);
        let work = &report.archive_write;
        if polylogue_store::log::performance_enabled()
            && (report.seconds >= 1.0
                || report.inputs_changed != 0
                || !work.is_empty()
                || outcome != "completed")
        {
            polylogue_store::log::write_performance(format_args!(
                "loop: outcome={outcome} elapsed_s={:.3} inputs_seen={} inputs_changed={} bytes_read={} bytes_stored={} messages_written={} sessions_summarized={} more_work={} errors={} phases_s={:?} archive_write={work:?}",
                report.seconds,
                report.inputs_seen,
                report.inputs_changed,
                report.bytes_read,
                report.bytes_stored,
                report.messages_written,
                report.sessions_summarized,
                report.more_work,
                report.errors.len(),
                report.stages,
            ));
        }
    }

    /// Reconstruct derived state on a copy. No command producers, capture
    /// or interrupted authored imports may advance its recorded histories.
    pub fn prepare_index(mut self) -> Result<RunSummary, EngineError> {
        self.config.captures = false;
        let (tx, rx) = crossbeam_channel::unbounded();
        let status = Arc::new(SharedLoopStatus::new(LoopStatus::default()));
        self.run(tx, rx, &status, Lifetime::UntilIdle, || {})
    }

    /// Runs the loop until stopped or, for [`Lifetime::UntilIdle`], until
    /// it is idle with nothing queued. Without capture nothing is watched:
    /// the loop parses what the archive stores and takes imports.
    pub fn run(
        &mut self,
        tx: crossbeam_channel::Sender<LoopMsg>,
        rx: crossbeam_channel::Receiver<LoopMsg>,
        status: &Arc<SharedLoopStatus>,
        lifetime: Lifetime,
        ready: impl FnOnce(),
    ) -> Result<RunSummary, EngineError> {
        self.capture.wake = Some(tx.clone());
        self.capture.walk();
        // The stop request wakes a waiting loop.
        let stop = self.archive.stop().clone();
        let wake = tx.clone();
        let _stop_wake: polylogue_store::cancellation::CancellationWake =
            stop.on_cancel(move || {
                // A dropped inbox means the loop already stopped.
                wake.send(LoopMsg::Stop).ok();
            });
        // Watching a large tree of sources takes seconds, and requests need
        // none of it: the daemon serves first. The first walk runs after the
        // watches exist, so nothing written meanwhile is missed.
        ready();
        self.capture.watcher = if self.config.captures {
            Some(watch::Roots::new(
                &self.config,
                tx.clone(),
                self.archive.stop(),
            )?)
        } else {
            None
        };
        let _comparing: Option<crate::growth::Comparing> = self
            .capture
            .watcher
            .as_ref()
            .map(|roots| {
                crate::growth::Comparing::start(
                    Arc::clone(&roots.growth),
                    self.config.clone(),
                    Arc::clone(&self.reads),
                    Arc::clone(status),
                    &stop,
                )
            })
            .transpose()?;
        let summary =
            polylogue_store::cancellation::under(&stop, || self.serve(&tx, &rx, status, lifetime));
        self.new_index = None;
        self.capture.stopped();
        summary
    }

    fn serve(
        &mut self,
        tx: &crossbeam_channel::Sender<LoopMsg>,
        inbox: &Receiver<LoopMsg>,
        status: &Arc<SharedLoopStatus>,
        lifetime: Lifetime,
    ) -> Result<RunSummary, EngineError> {
        let mut summary = RunSummary::default();
        let mut report = Report::default();
        let mut published = Instant::now();
        let mut working = true;
        let mut was_building = false;
        let mut summaries = None;
        status.update(|status| status.busy = true);
        loop {
            if self.archive.stop().is_cancelled() {
                self.end_tasks(&mut report);
                self.publish(status, &mut summary, &mut report, "stopped");
                return Ok(summary);
            }
            if self.new_index.is_none() {
                self.collect_unused_indexes();
            }
            // A step that fails is tried again: after `live_every` when
            // the failure passes by itself, else when something changes.
            // A run until idle ends on the same failure twice.
            let mut wait_for_change = false;
            let again = match self.step(&mut report, self.config.captures) {
                Ok(again) => {
                    if self.loop_failure.take().is_some() {
                        polylogue_store::log!(info, "the loop works again");
                    }
                    again
                }
                Err(EngineError::Stopped) => continue,
                Err(error) => {
                    self.step_failed();
                    let failure = Failure::of(&error);
                    let repeated = self.loop_failure.as_ref().is_some_and(|last| {
                        (last.cause, last.code) == (failure.cause, failure.code)
                    });
                    if !repeated {
                        polylogue_store::log!(
                            error,
                            "the loop failed: {failure} ({}, {})",
                            failure.cause,
                            failure.code.as_str()
                        );
                    }
                    report.errors.push(failure.clone());
                    wait_for_change = repeated && failure.cause != Cause::Transient;
                    self.loop_failure = Some(failure);
                    self.commit(&mut report);
                    self.publish(status, &mut summary, &mut report, "failed");
                    if repeated && lifetime == Lifetime::UntilIdle {
                        return Ok(summary);
                    }
                    working = false;
                    false
                }
            };
            let mut failed = self.loop_failure.is_some();
            let quiet = !failed && self.quiet();
            if !failed && !quiet {
                working = true;
                if published.elapsed() >= PUBLISH_EVERY {
                    published = Instant::now();
                    self.publish_working(status, &summary, &report);
                }
            } else if quiet && (working || self.phases.open() || !report.errors.is_empty()) {
                // Idle: what the writers hold commits, and `status` is told.
                working = false;
                self.commit(&mut report);
                report.more_work = self.capture.waits() || self.catch_up.wakes_at().is_some();
                self.publish(status, &mut summary, &mut report, "completed");
                published = Instant::now();
            }
            // An index being built has no report of its own: what fails
            // in it is told while the serving index is idle, and once
            // more when the build has ended.
            let building = self.new_index.is_some();
            if quiet
                && (building && published.elapsed() >= PUBLISH_EVERY || was_building && !building)
            {
                published = Instant::now();
                let failing = self.failing();
                status.update(|status| status.last_report.errors = failing);
            }
            was_building = building;
            // Session summaries and search follow the rows on their own
            // threads: the loop stays busy for `status` until they are done,
            // and while it cannot tell whether they are.
            let summaries_pending = |engine: &Self| {
                polylogue_store::fault::check("loop.summaries_pending", "")
                    .and_then(|()| engine.writer.summaries_pending())
                    .map(|sessions| sessions > 0)
                    .map_err(|error| Failure::new("counting the sessions to summarize", &error))
            };
            let mut pending = if quiet {
                summaries_pending(self)
            } else {
                Ok(false)
            };
            let settled = quiet && pending == Ok(false);
            if quiet {
                // A run until idle finishes them itself, below.
                if pending != Ok(false) && summaries.is_none() && lifetime == Lifetime::UntilStopped
                {
                    let wake = tx.clone();
                    summaries = Some(self.writer.completion_commits_with_wake(
                        polylogue_store::completion::CommittedParts::CONTENT,
                        move || {
                            // A queued wake already covers newly committed summaries.
                            wake.try_send(LoopMsg::Changed).ok();
                        },
                    ));
                    // The last summary may have committed before the
                    // subscription began.
                    pending = summaries_pending(self);
                }
                if pending == Ok(false) {
                    summaries = None;
                }
                status.update(|status| status.busy = pending != Ok(false));
                if let Err(failure) = pending
                    && !self.archive.stop().is_cancelled()
                {
                    // Counted again soon; the report after that is without it.
                    failed = true;
                    working = true;
                    let mut errors = self.failing();
                    errors.push(failure);
                    status.update(|status| status.last_report.errors = errors);
                }
                if lifetime == Lifetime::UntilIdle
                    && inbox.is_empty()
                    && !self.capture.waits()
                    && self.new_index.is_none()
                {
                    // Summaries and search may finish after another input
                    // reached the watcher: the loop looks once more.
                    let _doing: ActivityGuard = activity::doing("finishing summaries and search");
                    let began = Instant::now();
                    let derived = self.writer.summarize();
                    summary.work.seconds += began.elapsed().as_secs_f64();
                    match derived {
                        Ok(sessions) => summary.work.sessions_summarized += sessions,
                        Err(error) => {
                            if !self.archive.stop().is_cancelled() {
                                summary
                                    .work
                                    .errors
                                    .push(Failure::new("finishing search", &error));
                            }
                            return Ok(summary);
                        }
                    }
                    if inbox.is_empty() && self.quiet() {
                        self.time_fill(status, true);
                        return Ok(summary);
                    }
                    continue;
                }
            }
            self.time_fill(status, settled);
            let until = if wait_for_change {
                self.config
                    .captures
                    .then(|| self.capture.wakes_at())
                    .flatten()
            } else if failed {
                Some(Instant::now() + self.config.live_every)
            } else {
                self.next_look(again)
            };
            match self.wait(inbox, until) {
                Woke::Message(LoopMsg::Stop) | Woke::Closed => {
                    self.end_tasks(&mut report);
                    self.publish(status, &mut summary, &mut report, "stopped");
                    return Ok(summary);
                }
                Woke::Message(message) => {
                    if let Some(subscription) = &summaries {
                        // Taking the subscription's cue arms it again.
                        // An empty or closed subscription has nothing to rearm.
                        subscription.try_recv().ok();
                    }
                    working |= self.answer(message, status, &mut summary, &mut report);
                }
                Woke::Answered | Woke::Timeout => {}
            }
        }
    }

    /// Tells `status` of work still going on: the counts so far and what
    /// is failing.
    fn publish_working(&self, status: &SharedLoopStatus, summary: &RunSummary, report: &Report) {
        let mut so_far = summary.work.clone();
        let mut counted = report.clone();
        counted.errors.clear();
        counted.unreadable_roots.clear();
        so_far.errors.clear();
        so_far.unreadable_roots.clear();
        so_far.add(counted);
        let failing = self.failing();
        let waits = self.catch_up.waits(self.config.clock.now_ms());
        status.update(|s| {
            s.parse_waits = waits;
            s.full_scans = so_far.full_scans;
            s.since_start = so_far;
            s.last_report.errors = failing;
            s.busy = true;
        });
    }

    /// Ends the report at an idle point (or a stop, or a failed step) and
    /// tells `status`: what was done since the last one with what is
    /// failing now, and everything done since the loop started.
    fn publish(
        &mut self,
        status: &SharedLoopStatus,
        summary: &mut RunSummary,
        report: &mut Report,
        outcome: &str,
    ) {
        let mut ended = std::mem::take(report);
        self.end_report(&mut ended, outcome);
        summary.times_idle += 1;
        summary.work.add(ended.clone());
        ended.errors = self.failing();
        ended.unreadable_roots = self.capture.unreadable.iter().cloned().collect();
        let mut so_far = summary.work.clone();
        so_far.errors.clear();
        so_far.unreadable_roots.clear();
        let now_ms = self.config.clock.now_ms();
        let at = polylogue_model::Timestamp::from_unix_ms(now_ms);
        let waits = self.catch_up.waits(now_ms);
        status.update(|s| {
            s.parse_waits = waits;
            s.full_scans = so_far.full_scans;
            s.since_start = so_far;
            if ended.full_scans > 0
                || ended.inputs_seen > 0
                || ended.inputs_changed > 0
                || ended.more_work
                || s.last_report.more_work
                || !ended.errors.is_empty()
                || !s.last_report.errors.is_empty()
                || ended.unreadable_roots != s.last_report.unreadable_roots
                || !ended.archive_write.is_empty()
                || s.times_idle == 0
            {
                s.last_report = ended;
                s.last_report_at = at;
            }
            s.times_idle += 1;
        });
    }

    /// Answers one message other than `Stop`; true when it gave the loop
    /// something to do.
    fn answer(
        &mut self,
        message: LoopMsg,
        status: &SharedLoopStatus,
        summary: &mut RunSummary,
        report: &mut Report,
    ) -> bool {
        match message {
            LoopMsg::Changed | LoopMsg::Stop => false,
            LoopMsg::Instructions(paths) => {
                self.capture.instructions(paths);
                true
            }
            LoopMsg::WalkAgain => {
                self.catch_up.walk_again();
                self.backlog_judged = false;
                self.recomputing = true;
                true
            }
            LoopMsg::Wanted { want, inputs } => {
                self.catch_up.want(want, inputs);
                true
            }
            LoopMsg::NewIndex { parent, reply } => {
                self.build_new_index(parent, reply);
                true
            }
            LoopMsg::AssistantEvent {
                frame,
                author,
                parent,
                reply,
            } => {
                let outcome = parent
                    .as_ref()
                    .map_or(Ok(()), |parent| parent.check())
                    .and_then(|()| self.store_assistant(*frame, author));
                // A disconnected submitter cannot receive the stored frame outcome.
                reply.send(outcome).ok();
                true
            }
            LoopMsg::Received(group) => {
                status.update(|status| status.busy = true);
                self.received_files(group);
                true
            }
            LoopMsg::ImportWork(mut work) => {
                summary.imports += 1;
                summary.work.errors.append(&mut work.errors);
                report.add(*work);
                true
            }
        }
    }
}

#[cfg(all(test, feature = "faults"))]
mod tests;
