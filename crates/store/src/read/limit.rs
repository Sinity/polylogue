//! One request's clock and cancellation, shared by every reader it opens.
use crate::cancellation::Cancellation;
use crate::{Result, StoreError};
use polylogue_model::LockExt;
use rusqlite::Connection;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

thread_local! {
    static CURRENT: RefCell<Option<ReadLimit>> = const { RefCell::new(None) };
    /// Counters of this thread's running statements when each began, by
    /// statement, while tracing is enabled.
    static STARTED: RefCell<Vec<(usize, StatementCounters)>> = const { RefCell::new(Vec::new()) };
    /// Whether the limits this thread makes trace their statements.
    static TRACING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// SQLite's counters for one statement: virtual machine steps, steps of full
/// table scans, and sorts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StatementCounters {
    pub steps: u64,
    pub scan_steps: u64,
    pub sorts: u64,
}

impl StatementCounters {
    fn of(statement: &rusqlite::trace::StmtRef<'_>) -> Self {
        use rusqlite::StatementStatus;
        let count = |status| u64::try_from(statement.get_status(status)).unwrap_or(0);
        Self {
            steps: count(StatementStatus::VmStep),
            scan_steps: count(StatementStatus::FullscanStep),
            sorts: count(StatementStatus::Sort),
        }
    }

    fn since(self, start: Self) -> Self {
        Self {
            steps: self.steps.saturating_sub(start.steps),
            scan_steps: self.scan_steps.saturating_sub(start.scan_steps),
            sorts: self.sorts.saturating_sub(start.sorts),
        }
    }
}

/// What one statement text cost a request in total, over its runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StatementCost {
    pub sql: String,
    pub runs: u64,
    pub counters: StatementCounters,
    pub elapsed: Duration,
}

// Limit the working set during a triggered request, before ranking the
// statements for display. One SQL generator can produce many texts or a
// single very long one. Fixture measurements still count every statement.
const CAPTURE_TEXTS: usize = 256;
const CAPTURE_BYTES: usize = 256 * 1024;

#[derive(Debug, Default)]
struct Statements {
    costs: Vec<StatementCost>,
    bounded: bool,
    bytes: usize,
    omitted_runs: u64,
}

/// Records each finished statement's counters on the request it ran for.
/// SQLite's counters accumulate over a prepared statement's life, so a run's
/// share is the difference from when it began.
fn trace_statement(event: rusqlite::trace::TraceEvent<'_>) {
    use rusqlite::trace::TraceEvent;
    match event {
        TraceEvent::Stmt(statement, _) => {
            // A statement run inside another one (a virtual table's) reports
            // its start too, and a trigger program again under its running
            // statement, which keeps its first count.
            let Some(key) = statement_key(&statement) else {
                return;
            };
            let counters = StatementCounters::of(&statement);
            STARTED.with(|started| {
                let mut started = started.borrow_mut();
                if !started.iter().any(|(running, _)| *running == key) {
                    started.push((key, counters));
                }
            });
        }
        TraceEvent::Profile(statement, elapsed) => {
            let Some(key) = statement_key(&statement) else {
                return;
            };
            let start = STARTED.with(|started| {
                let mut started = started.borrow_mut();
                let position = started.iter().position(|(running, _)| *running == key)?;
                Some(started.swap_remove(position).1)
            });
            let counters = StatementCounters::of(&statement).since(start.unwrap_or_default());
            if let Some(limit) = ReadLimit::current() {
                limit.add_statement(&statement.sql(), counters, elapsed);
            }
        }
        _ => {}
    }
}

/// A running statement's identity: its SQL text's address, which SQLite
/// keeps for the statement's life.
fn statement_key(statement: &rusqlite::trace::StmtRef<'_>) -> Option<usize> {
    match statement.sql() {
        std::borrow::Cow::Borrowed(text) => Some(text.as_ptr() as usize),
        std::borrow::Cow::Owned(_) => None,
    }
}

#[derive(Clone, Debug, Default)]
struct ReadStages {
    timeline: Option<std::collections::VecDeque<(&'static str, Instant, Instant)>>,
    current: Option<(&'static str, Instant)>,
    totals: Vec<(&'static str, Duration)>,
    /// What [`ReadLimit::timed`] measured, whatever stages the work entered.
    parts: Vec<(&'static str, Duration)>,
}

impl ReadStages {
    fn close(&mut self, now: Instant) {
        if let Some((name, began)) = self.current.take() {
            if let Some(timeline) = &mut self.timeline {
                if timeline.len() == 32 {
                    timeline.pop_front();
                }
                timeline.push_back((name, began, now));
            }
            let spent = now.saturating_duration_since(began);
            match self.totals.iter_mut().find(|(total, _)| *total == name) {
                Some((_, total)) => *total += spent,
                None => self.totals.push((name, spent)),
            }
        }
    }
}

/// [`ReadLimit::runs_program`] states, in increasing order.
const UNRANKED: u8 = 1;
const RANKS: u8 = 2;

#[derive(Clone, Debug)]
pub struct ReadLimit {
    deadline: Option<Instant>,
    /// An earlier stop set after the limit was made, shared by its clones.
    earlier: Arc<Mutex<Option<Instant>>>,
    /// When the work run by [`Self::until`] stops; `None` while none runs.
    part_until: Arc<Mutex<Option<Instant>>>,
    /// When work the answer can go without must end: see [`Self::optional_until`].
    optional_until: Option<Instant>,
    steps: Arc<AtomicU64>,
    busy_ns: Arc<AtomicU64>,
    /// The step count at which work run by [`Self::within_steps`] stops;
    /// `u64::MAX` while none runs.
    step_stop: Arc<AtomicU64>,
    stages: Arc<Mutex<ReadStages>>,
    /// Notified on every stage change, so a test can wait for a stage.
    stage_changed: Arc<Condvar>,
    statements: Option<Arc<Mutex<Statements>>>,
    scopes: Arc<Mutex<Vec<super::scope::ReadScopeToken>>>,
    /// The programs the request ran: none yet, none that ranks its rows,
    /// or one that does.
    programs: Arc<AtomicU8>,
    pub cancellation: Cancellation,
}

impl ReadLimit {
    pub fn new(duration: Duration, cancellation: Cancellation) -> Self {
        Self::with_deadline(Instant::now().checked_add(duration), cancellation)
    }

    /// Bind an already accepted absolute deadline without renewing its budget.
    pub fn at(deadline: Instant, cancellation: Cancellation) -> Self {
        Self::with_deadline(Some(deadline), cancellation)
    }

    /// A separately cancellable part of this request, possibly on a different
    /// index snapshot. Its work belongs to the same diagnostic record, but
    /// neither its deadline nor its snapshot pins may escape into the reply.
    pub fn child_until(&self, until: Instant) -> Self {
        Self {
            deadline: Some(self.deadline().map_or(until, |at| at.min(until))),
            steps: self.steps.clone(),
            busy_ns: self.busy_ns.clone(),
            stages: self.stages.clone(),
            stage_changed: self.stage_changed.clone(),
            statements: self.statements.clone(),
            ..Self::without_deadline(self.cancellation.child())
        }
    }

    /// Export has cancellation even when its caller has asked for no deadline.
    pub fn without_deadline(cancellation: Cancellation) -> Self {
        Self::with_deadline(None, cancellation)
    }

    fn with_deadline(deadline: Option<Instant>, cancellation: Cancellation) -> Self {
        Self {
            deadline,
            earlier: Default::default(),
            part_until: Default::default(),
            optional_until: None,
            cancellation,
            steps: Arc::new(AtomicU64::new(0)),
            busy_ns: Default::default(),
            step_stop: Arc::new(AtomicU64::new(u64::MAX)),
            stages: Default::default(),
            stage_changed: Default::default(),
            statements: (TRACING.get() || crate::log::performance_enabled()).then(|| {
                Arc::new(Mutex::new(Statements {
                    bounded: TRACING.get(),
                    ..Default::default()
                }))
            }),
            scopes: Default::default(),
            programs: Default::default(),
        }
    }

    /// The same limit whose optional work ends at `at`.
    pub fn with_optional_until(mut self, at: Instant) -> Self {
        self.optional_until = Some(at);
        self
    }

    /// When work the answer can go without (a listing's exact count) must
    /// end so that the answer stays inside its latency class; `None` when
    /// the caller chose the deadline, and the deadline alone bounds it.
    pub fn optional_until(&self) -> Option<Instant> {
        self.optional_until
    }

    /// When this request's reads stop, when they have a deadline.
    pub fn deadline(&self) -> Option<Instant> {
        [
            self.deadline,
            *self.earlier.locked(),
            *self.part_until.locked(),
        ]
        .into_iter()
        .flatten()
        .min()
    }

    /// Brings the deadline forward to `at` for this limit and every clone
    /// of it, including the readers it is installed on: work that must leave
    /// time for its reply, such as a listing's optional count.
    pub fn stop_by(&self, at: Instant) {
        let mut earlier = self.earlier.locked();
        *earlier = Some(earlier.map_or(at, |earlier| earlier.min(at)));
    }

    /// Records a program this thread's request runs, and whether it ranks
    /// its rows (by text relevance or `similar:`).
    pub fn runs_program(ranks: bool) {
        if let Some(limit) = Self::current() {
            limit
                .programs
                .fetch_max(if ranks { RANKS } else { UNRANKED }, Ordering::Relaxed);
        }
    }

    /// Whether every program the request ran keeps its rows unranked;
    /// `None` before it ran one. Without its deadline a ranking can score
    /// or read its whole selection, so a request that ran one is not offered
    /// again without a deadline.
    pub fn unranked(&self) -> Option<bool> {
        match self.programs.load(Ordering::Relaxed) {
            UNRANKED => Some(true),
            RANKS => Some(false),
            _ => None,
        }
    }

    pub fn stage(&self) -> Option<&'static str> {
        self.stages.locked().current.map(|(name, _)| name)
    }

    /// Enters a named stage; the time since the previous stage began is added
    /// to that stage's total. Re-entering the current stage changes nothing.
    pub fn set_stage(stage: &'static str) {
        if let Some(limit) = Self::current() {
            limit.change_stage(Some(stage));
        }
    }

    /// Measure a phase and resume its enclosing phase after success. On a
    /// stopped read, keep the active phase available to the refusal.
    pub fn during_stage<T, E>(
        stage: &'static str,
        work: impl FnOnce() -> std::result::Result<T, E>,
    ) -> std::result::Result<T, E> {
        let Some(limit) = Self::current().filter(Self::still_reading) else {
            return work();
        };
        let previous = limit.change_stage(Some(stage));
        let result = work();
        if result.is_ok() && limit.still_reading() {
            limit.change_stage(previous);
        }
        result
    }

    /// Runs one named part of an answer and adds its wall time to that
    /// part, also when it fails. Stages the work enters do not end it.
    pub fn timed<T>(part: &'static str, work: impl FnOnce() -> T) -> T {
        let began = Instant::now();
        let result = work();
        if let Some(limit) = Self::current() {
            let spent = began.elapsed();
            let parts = &mut limit.stages.locked().parts;
            match parts.iter_mut().find(|(name, _)| *name == part) {
                Some((_, total)) => *total += spent,
                None => parts.push((part, spent)),
            }
        }
        result
    }

    /// The time of each part [`Self::timed`] ran, in first-run order.
    pub fn part_timings(&self) -> Vec<(&'static str, Duration)> {
        self.stages.locked().parts.clone()
    }

    fn still_reading(&self) -> bool {
        !self.cancellation.is_cancelled() && self.remaining() != Some(Duration::ZERO)
    }

    fn change_stage(&self, stage: Option<&'static str>) -> Option<&'static str> {
        let mut stages = self.stages.locked();
        let previous = stages.current.map(|(name, _)| name);
        if previous != stage {
            let now = Instant::now();
            stages.close(now);
            stages.current = stage.map(|name| (name, now));
            self.stage_changed.notify_all();
        }
        previous
    }

    /// Waits until the current stage satisfies `reached`, or `within`
    /// passes; returns the stage at that moment. Each look follows a stage
    /// change, so nothing is polled.
    #[cfg(any(test, feature = "fixture"))]
    pub fn wait_for_stage(
        &self,
        within: Duration,
        reached: impl Fn(Option<&'static str>) -> bool,
    ) -> Option<&'static str> {
        let current = |stages: &ReadStages| stages.current.map(|(name, _)| name);
        let stages = self.stages.locked();
        let (stages, _) = polylogue_model::unpoisoned(self.stage_changed.wait_timeout_while(
            stages,
            within,
            |stages| !reached(current(stages)),
        ));
        current(&stages)
    }

    /// Elapsed time per stage in first-entered order, the current stage
    /// counted up to now.
    pub fn stage_timings(&self) -> Vec<(&'static str, Duration)> {
        let mut stages = self.stages.locked().clone();
        stages.close(Instant::now());
        stages.totals
    }

    /// Retain the last 32 stage intervals, including work under a child deadline.
    pub fn record_timeline(&self) {
        self.stages
            .locked()
            .timeline
            .get_or_insert_with(Default::default);
    }

    /// Intervals clipped to this dispatch. An enclosing read can predate it.
    pub fn stage_intervals(
        &self,
        start: Instant,
        end: Instant,
    ) -> Vec<(&'static str, Duration, Duration)> {
        let mut stages = self.stages.locked().clone();
        stages.close(end);
        stages
            .timeline
            .into_iter()
            .flatten()
            .filter_map(|(name, from, to)| {
                let from = from.max(start);
                let to = to.min(end);
                (from < to).then(|| (name, from.duration_since(start), to.duration_since(start)))
            })
            .collect()
    }

    /// Progress callbacks in thousand-step units, for interrupting running
    /// work. Each prepared statement carries its own remainder between runs,
    /// so this is not a measure of a short request's execution cost.
    pub fn sqlite_steps(&self) -> u64 {
        self.steps.load(Ordering::Relaxed)
    }

    /// Trace just this request without changing process-wide logging.
    #[cfg(any(test, feature = "fixture"))]
    pub fn with_statement_costs(mut self) -> Self {
        self.statements.get_or_insert_with(Default::default);
        self
    }

    /// Runs `work` with every limit this thread makes in it keeping its
    /// statements' costs when `traced`, without changing process-wide logging.
    pub fn tracing<T>(traced: bool, work: impl FnOnce() -> T) -> T {
        struct Restore(bool);
        impl Drop for Restore {
            fn drop(&mut self) {
                TRACING.set(self.0);
            }
        }
        let _restore: Restore = Restore(TRACING.replace(traced || TRACING.get()));
        work()
    }

    /// VM steps of completed statements, including short and cached runs.
    #[cfg(any(test, feature = "fixture"))]
    pub fn statement_steps(&self) -> u64 {
        self.statements
            .as_ref()
            .expect("enable statement costs before reading")
            .locked()
            .costs
            .iter()
            .map(|cost| cost.counters.steps)
            .sum()
    }

    /// Recorded statements, most steps first, each statement text once.
    pub fn statement_costs(&self) -> Vec<StatementCost> {
        self.statement_profile().0
    }

    /// Recorded costs and how many executions the capture could not retain.
    pub fn statement_profile(&self) -> (Vec<StatementCost>, u64) {
        let Some(statements) = &self.statements else {
            return (Vec::new(), 0);
        };
        let (mut costs, omitted) = {
            let statements = statements.locked();
            (statements.costs.clone(), statements.omitted_runs)
        };
        costs.sort_by_key(|cost| std::cmp::Reverse(cost.counters.steps));
        (costs, omitted)
    }

    fn add_statement(&self, sql: &str, counters: StatementCounters, elapsed: Duration) {
        let Some(statements) = &self.statements else {
            return;
        };
        let mut statements = statements.locked();
        match statements.costs.iter_mut().find(|cost| cost.sql == sql) {
            Some(cost) => {
                cost.runs += 1;
                cost.counters.steps += counters.steps;
                cost.counters.scan_steps += counters.scan_steps;
                cost.counters.sorts += counters.sorts;
                cost.elapsed += elapsed;
            }
            None => {
                if statements.bounded
                    && (statements.costs.len() >= CAPTURE_TEXTS
                        || sql.len() > CAPTURE_BYTES - statements.bytes)
                {
                    statements.omitted_runs += 1;
                    return;
                }
                statements.bytes += sql.len();
                statements.costs.push(StatementCost {
                    sql: sql.to_owned(),
                    runs: 1,
                    counters,
                    elapsed,
                });
            }
        }
    }

    pub(crate) fn bind_scope(&self, scope: super::scope::ReadScopeToken) -> Result<()> {
        scope.check()?;
        let mut scopes = self.scopes.locked();
        if !scopes.iter().any(|existing| existing.same(&scope)) {
            scopes.push(scope);
        }
        Ok(())
    }

    /// The time left before the deadline; `None` with no deadline.
    pub fn remaining(&self) -> Option<Duration> {
        self.deadline()
            .map(|deadline| deadline.saturating_duration_since(Instant::now()))
    }

    pub fn check(&self) -> Result<()> {
        for scope in self.scopes.locked().iter() {
            scope.check()?;
        }
        self.cancellation.check()?;
        if self
            .deadline()
            .is_some_and(|deadline| Instant::now() >= deadline)
        {
            Err(StoreError::ReadDeadlineExceeded)
        } else {
            Ok(())
        }
    }

    /// [`Self::check`] from a progress handler, which runs every thousand
    /// SQLite steps.
    pub(crate) fn count_and_check(&self) -> Result<()> {
        let steps = self.steps.fetch_add(1000, Ordering::Relaxed) + 1000;
        if steps > self.step_stop.load(Ordering::Relaxed) {
            return Err(StoreError::ReadDeadlineExceeded);
        }
        self.check()
    }

    /// Runs work the answer can go without within `steps` more SQLite
    /// steps of this request: `None` when it needed more, so that the
    /// answer says it was deferred. With no deadline (the caller lifted
    /// it) the work runs to its end. A deadline or cancellation reached
    /// meanwhile is still the request's error.
    pub fn within_steps<T, E>(
        &self,
        steps: u64,
        work: impl FnOnce() -> std::result::Result<T, E>,
    ) -> std::result::Result<Option<T>, E>
    where
        E: From<StoreError>,
    {
        if self.deadline().is_none() {
            return work().map(Some);
        }
        self.with_step_budget(steps, work)
    }

    /// Bounds an embedded preview even when its enclosing read has no deadline.
    pub fn with_step_budget<T, E>(
        &self,
        steps: u64,
        work: impl FnOnce() -> std::result::Result<T, E>,
    ) -> std::result::Result<Option<T>, E>
    where
        E: From<StoreError>,
    {
        let stop = self.steps.load(Ordering::Relaxed).saturating_add(steps);
        let outer = self.step_stop.fetch_min(stop, Ordering::Relaxed);
        let result = work();
        self.step_stop.store(outer, Ordering::Relaxed);
        match result {
            Ok(value) => Ok(Some(value)),
            // This allowance, not an enclosing one, stopped the work.
            Err(_) if stop < outer && self.steps.load(Ordering::Relaxed) > stop => {
                self.check()?;
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    /// Runs work the answer can go without until `at`, on the readers this
    /// request already holds: `None` when it needed longer, so that the
    /// answer says what is missing. An earlier bound, deadline or
    /// cancellation reached meanwhile is still the request's error.
    pub fn until<T, E>(
        &self,
        at: Instant,
        work: impl FnOnce() -> std::result::Result<T, E>,
    ) -> std::result::Result<Option<T>, E>
    where
        E: From<StoreError>,
    {
        let outer = {
            let mut part = self.part_until.locked();
            let outer = *part;
            *part = Some(outer.map_or(at, |outer| outer.min(at)));
            outer
        };
        let result = work();
        let stopped = Instant::now() >= at;
        *self.part_until.locked() = outer;
        match result {
            Ok(value) => Ok(Some(value)),
            Err(_) if stopped => {
                self.check()?;
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    /// Synchronous application work may open several readers sequentially.
    /// They share the request's original deadline, including time waiting for a slot.
    pub fn scope<T>(&self, work: impl FnOnce() -> T) -> T {
        struct Restore(Option<ReadLimit>);
        impl Drop for Restore {
            fn drop(&mut self) {
                CURRENT.with(|current| current.replace(self.0.take()));
            }
        }
        let _restore: Restore =
            Restore(CURRENT.with(|current| current.replace(Some(self.clone()))));
        work()
    }

    /// Validate the completed read preparation before handing work to a writer.
    /// The enclosing scope restores its previous state when that work returns.
    pub fn finish_scope(stage: &'static str) -> Result<()> {
        if let Some(limit) = Self::current() {
            limit.check()?;
        }
        Self::set_stage(stage);
        CURRENT.with(|current| current.replace(None));
        Ok(())
    }

    pub fn current() -> Option<Self> {
        CURRENT.with(|current| current.borrow().clone())
    }

    /// Makes a connection the store opens observe what this thread's work
    /// runs under: its stop request and its request's limit, if any.
    pub(crate) fn observe_current(conn: &mut Connection) -> Result<()> {
        let limit = Self::current();
        match crate::cancellation::thread_stop() {
            None => {
                if let Some(limit) = &limit {
                    limit.install(conn)?;
                }
            }
            Some(stop) => {
                if let Some(limit) = &limit {
                    limit.wait_while_within(conn)?;
                    limit.trace_statements(conn)?;
                }
                stop.check()?;
                crate::cancellation::interrupt_on(conn, move || {
                    stop.check()?;
                    limit.as_ref().map_or(Ok(()), Self::count_and_check)
                })?;
            }
        }
        Ok(())
    }

    pub(crate) fn install(&self, conn: &mut Connection) -> Result<()> {
        self.wait_while_within(conn)?;
        self.trace_statements(conn)?;
        let limit = self.clone();
        crate::cancellation::interrupt_on(conn, move || limit.count_and_check())
    }

    /// Wall time sleeping in SQLite's busy handler, including wakeup delay.
    pub fn busy_time(&self) -> Duration {
        Duration::from_nanos(self.busy_ns.load(Ordering::Relaxed))
    }

    /// Fails when the limit is already exceeded, and makes a busy database
    /// wait only while it stays within the limit.
    fn wait_while_within(&self, conn: &mut Connection) -> Result<()> {
        self.check()?;
        conn.busy_handler(Some(|attempt| {
            let start = Instant::now();
            std::thread::sleep(Duration::from_millis(5));
            Self::current().map_or(attempt < 6000, |limit| {
                limit
                    .busy_ns
                    .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
                limit.check().is_ok()
            })
        }))?;
        Ok(())
    }

    fn trace_statements(&self, conn: &mut Connection) -> Result<()> {
        use rusqlite::trace::TraceEventCodes;
        if self.statements.is_some() {
            conn.trace_v2(
                TraceEventCodes::SQLITE_TRACE_STMT | TraceEventCodes::SQLITE_TRACE_PROFILE,
                Some(trace_statement),
            )?;
        } else if crate::activity::keeps_statements() {
            crate::activity::trace_statements(conn, crate::activity::Connection::Reader);
        } else {
            conn.trace_v2(
                TraceEventCodes::empty(),
                None::<fn(rusqlite::trace::TraceEvent<'_>)>,
            )?;
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests;
