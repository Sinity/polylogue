//! One record per piece of long work: a stage with a name, a unit, work
//! done of a total, when it started, its rate and its time left, and the
//! stages inside it. The same record gives `status.work`, the log lines and
//! the rates kept in the index table `stage_run` for later estimates.
//!
//! A stage is shared by the threads that advance it ([`StageHandle`] is
//! cheap to clone). It ends when [`StageHandle::finish`] is called or the
//! last clone is dropped. Its time, count and rate go to the log for long
//! work, and remain available through status for routine checks.
//! Samples of `done` are taken as work is added, at most one per
//! [`SAMPLE_EVERY`] and kept for [`KEPT_FOR`]; the rate is measured over
//! [`RATE_OVER`]. A time left is given from at least [`ESTIMATE_AFTER`] of
//! samples: one figure when the two halves of the span agree within a
//! fifth, the times at the faster and the slower half when both are
//! positive but differ more, and otherwise from earlier runs of the stage.
use polylogue_model::{LockExt as _, Timestamp};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub use polylogue_model::missing::stages as names;

pub const SAMPLE_EVERY: Duration = Duration::from_secs(10);
pub const KEPT_FOR: Duration = Duration::from_secs(15 * 60);
/// The span the rate is measured over.
pub const RATE_OVER: Duration = Duration::from_secs(5 * 60);
/// Less measured time than this gives a rate but no estimate from it.
pub const ESTIMATE_AFTER: Duration = Duration::from_secs(60);
/// How far the two halves' rates may differ, as a share of the whole
/// span's rate, for one figure rather than a range.
const STEADY_WITHIN: f64 = 0.2;
/// Seconds without progress after which a running stage is a problem
/// (docs/operations.md, the halt state).
pub const STALLED_AFTER: f64 = 600.;
/// How long a finished top-level stage stays in `status.work`.
const SHOWN_AFTER_END: Duration = Duration::from_secs(60);
/// How often a running top-level stage logs its progress to the journal.
const LOG_EVERY: Duration = Duration::from_secs(60);
/// Earlier runs an estimate is taken from.
const EARLIER_RUNS: usize = 5;

polylogue_model::stored_names! {
    word, from_name;
    /// What a stage counts, as a plural word in status text and JSON.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Unit {
        Files => "files",
        Bytes => "bytes",
        Sessions => "sessions",
        Texts => "texts",
        Records => "records",
        Indexes => "indexes",
    }
}

polylogue_model::stored_names! {
    /// Where a time left comes from.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum EstimateFrom {
        /// The stage's own rate over the last five minutes.
        Recent => "recent",
        /// The rates of earlier finished runs of the same stage.
        EarlierRuns => "earlier_runs",
    }
}

/// A stage as status reports it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Stage {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<Unit>,
    pub done: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total: Option<u64>,
    /// None for a stage still to come.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started: Option<Timestamp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ended: Option<Timestamp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_progress: Option<Timestamp>,
    /// The file, session or import being worked on now.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject: Option<String>,
    /// Newest-first work is complete back to this activity time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reached: Option<Timestamp>,
    /// Units done per second over the last five minutes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_second: Option<f64>,
    /// The seconds the rate covers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate_seconds: Option<f64>,
    /// Seconds left, soonest and latest; equal for a steady rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left_seconds: Option<[u64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimate_from: Option<EstimateFrom>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub children: Vec<Stage>,
}

impl Stage {
    /// Seconds since a running stage that measures work last advanced.
    pub fn seconds_without_progress(&self, now_ms: i64) -> Option<f64> {
        self.unit?;
        (self.ended.is_none())
            .then_some(self.last_progress?)
            .map(|at| now_ms.saturating_sub(at.unix_ms()) as f64 / 1000.)
    }
}

/// One finished stage's rate, kept in the index table `stage_run`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StageRun {
    pub name: String,
    pub unit: Unit,
    pub done: u64,
    pub seconds: f64,
    pub ended_at: i64,
}

static TOP: Mutex<Vec<Arc<Cell>>> = Mutex::new(Vec::new());
static FINISHED: Mutex<Vec<StageRun>> = Mutex::new(Vec::new());
static EARLIER: Mutex<Vec<StageRun>> = Mutex::new(Vec::new());

/// The running top-level stages and those that ended in the last minute.
pub fn stages() -> Vec<Stage> {
    let now = Instant::now();
    let cells: Vec<Arc<Cell>> = {
        let mut top = TOP.locked();
        top.retain(|cell| {
            cell.state
                .locked()
                .ended
                .is_none_or(|(_, at)| now.saturating_duration_since(at) <= SHOWN_AFTER_END)
        });
        top.clone()
    };
    let earlier = EARLIER.locked().clone();
    cells
        .iter()
        .map(|cell| cell.report(now, &earlier))
        .collect()
}

/// Finished stages with a unit and some work done that are not stored yet;
/// the caller sends them to the index writer for `stage_run`.
pub fn take_finished_runs() -> Vec<StageRun> {
    std::mem::take(&mut *FINISHED.locked())
}

/// Earlier runs read from the index at open, for estimates of stages
/// without a recent rate.
pub fn set_earlier_runs(runs: Vec<StageRun>) {
    *EARLIER.locked() = runs;
}

struct Cell {
    /// The names of the stages it is inside, for the log: `opening: `.
    path: String,
    top: bool,
    recurring: bool,
    state: Mutex<State>,
}

struct State {
    name: Cow<'static, str>,
    reason: Option<String>,
    unit: Option<Unit>,
    newest_first: bool,
    done: u64,
    total: Option<u64>,
    started: Timestamp,
    started_at: Instant,
    ended: Option<(Timestamp, Instant)>,
    last_progress: (Timestamp, Instant),
    subject: Option<String>,
    reached: Option<Timestamp>,
    samples: VecDeque<(Instant, u64)>,
    children: Vec<Arc<Cell>>,
    plan: Vec<String>,
    logged_at: Instant,
}

impl State {
    fn new(name: Cow<'static, str>) -> Self {
        let now = Instant::now();
        let at = now_timestamp();
        Self {
            name,
            reason: None,
            unit: None,
            newest_first: false,
            done: 0,
            total: None,
            started: at,
            started_at: now,
            ended: None,
            last_progress: (at, now),
            subject: None,
            reached: None,
            samples: VecDeque::new(),
            children: Vec::new(),
            plan: Vec::new(),
            logged_at: now,
        }
    }
}

/// A piece of long work, shared by the threads that advance it.
#[derive(Clone)]
pub struct StageHandle(Arc<Owner>);

struct Owner(Arc<Cell>);

impl Drop for Owner {
    fn drop(&mut self) {
        self.0.end();
    }
}

fn now_timestamp() -> Timestamp {
    Timestamp::from(jiff::Timestamp::now())
}

impl StageHandle {
    /// A top-level stage, listed in `status.work` and logged when it starts
    /// and ends.
    pub fn start(name: impl Into<Cow<'static, str>>) -> Self {
        Self::start_stage(name.into(), false)
    }

    /// A recurring check keeps its timings in status. It logs progress and
    /// completion if it runs for a minute, or detailed timings on request.
    pub fn start_recurring(name: impl Into<Cow<'static, str>>) -> Self {
        Self::start_stage(name.into(), true)
    }

    fn start_stage(name: Cow<'static, str>, recurring: bool) -> Self {
        let cell = Cell::new(String::new(), name, true, recurring);
        if !recurring {
            crate::log!(info, "{}: started", cell.state.locked().name);
        }
        TOP.locked().push(Arc::clone(&cell));
        Self(Arc::new(Owner(cell)))
    }

    /// A stage inside this one.
    pub fn child(&self, name: impl Into<Cow<'static, str>>) -> Self {
        let parent = &self.0.0;
        let path = {
            let state = parent.state.locked();
            format!("{}{}: ", parent.path, state.name)
        };
        let name = name.into();
        let cell = Cell::new(path, name.clone(), false, parent.recurring);
        let mut state = parent.state.locked();
        state.plan.retain(|planned| *planned != name);
        state.children.push(Arc::clone(&cell));
        drop(state);
        Self(Arc::new(Owner(cell)))
    }

    /// The stages expected after the running child, in order.
    pub fn plan(&self, children: &[&str]) {
        self.0.0.state.locked().plan = children.iter().map(|name| (*name).to_owned()).collect();
    }

    pub fn unit(self, unit: Unit) -> Self {
        self.0.0.state.locked().unit = Some(unit);
        self
    }

    /// Work done newest first: status says how far back it has reached.
    pub fn newest_first(self) -> Self {
        self.0.0.state.locked().newest_first = true;
        self
    }

    pub fn reason(&self, reason: impl Into<String>) {
        self.0.0.state.locked().reason = Some(reason.into());
    }

    pub fn total(&self, total: u64) {
        self.0.0.state.locked().total = Some(total);
    }

    /// Adds to `done`; any call counts as progress.
    pub fn add(&self, done: u64) {
        let mut state = self.0.0.state.locked();
        let value = state.done.saturating_add(done);
        self.0.0.advance(&mut state, value);
    }

    pub fn set_done(&self, done: u64) {
        let mut state = self.0.0.state.locked();
        self.0.0.advance(&mut state, done);
    }

    /// The file, session or import being worked on now.
    pub fn subject(&self, subject: impl Into<String>) {
        self.0.0.state.locked().subject = Some(subject.into());
    }

    /// Newest-first work is complete back to this activity time.
    pub fn reached(&self, at: Timestamp) {
        self.0.0.state.locked().reached = Some(at);
    }

    pub fn finish(self) {
        self.0.0.end();
    }
}

impl Cell {
    fn new(path: String, name: Cow<'static, str>, top: bool, recurring: bool) -> Arc<Self> {
        Arc::new(Self {
            path,
            top,
            recurring,
            state: Mutex::new(State::new(name)),
        })
    }

    fn advance(&self, state: &mut State, done: u64) {
        let now = Instant::now();
        state.done = done;
        state.last_progress = (now_timestamp(), now);
        super::progressed();
        if state
            .samples
            .back()
            .is_none_or(|(at, _)| now.saturating_duration_since(*at) >= SAMPLE_EVERY)
        {
            while state
                .samples
                .front()
                .is_some_and(|(at, _)| now.saturating_duration_since(*at) > KEPT_FOR)
            {
                state.samples.pop_front();
            }
            state.samples.push_back((now, done));
        }
        if self.top && now.saturating_duration_since(state.logged_at) >= LOG_EVERY {
            state.logged_at = now;
            let rate = rate(state, now).map(|(rate, _)| rate);
            crate::log!(progress, "{}", progress_words(state, rate));
        }
    }

    fn end(&self) {
        let mut state = self.state.locked();
        if state.ended.is_some() {
            return;
        }
        let now = Instant::now();
        let at = now_timestamp();
        state.ended = Some((at, now));
        let elapsed = now.saturating_duration_since(state.started_at);
        let seconds = elapsed.as_secs_f64();
        let counted = state.unit.filter(|_| state.done > 0);
        if let Some(unit) = counted {
            FINISHED.locked().push(StageRun {
                name: state.name.to_string(),
                unit,
                done: state.done,
                seconds,
                ended_at: at.unix_ms(),
            });
        }
        let log_completion = !self.recurring || (self.top && elapsed >= LOG_EVERY);
        if !log_completion && !crate::log::performance_enabled() {
            return;
        }
        let mut line = format!(
            "{}{} took {}",
            self.path,
            state.name,
            seconds_words(seconds)
        );
        if let Some(unit) = counted {
            line.push_str(&format!(": {} {}", state.done, unit.word()));
            if seconds > 0. {
                line.push_str(&format!(", {:.1}/s", state.done as f64 / seconds));
            }
        }
        drop(state);
        if log_completion {
            crate::log!(info, "{line}");
        } else {
            crate::log::write_performance(format_args!("{line}"));
        }
    }

    fn report(&self, now: Instant, earlier: &[StageRun]) -> Stage {
        let state = self.state.locked();
        let until = state.ended.map_or(now, |(_, at)| at);
        let mut stage = Stage {
            name: state.name.to_string(),
            reason: state.reason.clone(),
            unit: state.unit,
            done: state.done,
            total: state.total.map(|total| total.max(state.done)),
            started: Some(state.started),
            ended: state.ended.map(|(at, _)| at),
            last_progress: Some(state.last_progress.0),
            subject: state.subject.clone(),
            reached: state.reached.filter(|_| state.newest_first),
            per_second: None,
            rate_seconds: None,
            left_seconds: None,
            estimate_from: None,
            children: Vec::new(),
        };
        if state.ended.is_none() {
            if let Some((per_second, seconds)) = rate(&state, until) {
                stage.per_second = Some(per_second);
                stage.rate_seconds = Some(seconds);
            }
            let left = stage.total.map(|total| total.saturating_sub(state.done));
            if let Some(left) = left.filter(|left| *left > 0) {
                if let Some(range) = recent_estimate(&state, until, left) {
                    stage.left_seconds = Some(range);
                    stage.estimate_from = Some(EstimateFrom::Recent);
                } else if let Some(range) = earlier_estimate(&stage.name, earlier, Some(left)) {
                    stage.left_seconds = Some(range);
                    stage.estimate_from = Some(EstimateFrom::EarlierRuns);
                }
            }
        }
        let children: Vec<Arc<Cell>> = state.children.clone();
        let plan = state.plan.clone();
        drop(state);
        stage.children = children
            .iter()
            .map(|child| child.report(now, earlier))
            .collect();
        stage.children.extend(plan.into_iter().map(|name| {
            let left_seconds = earlier_estimate(&name, earlier, None);
            Stage {
                estimate_from: left_seconds.map(|_| EstimateFrom::EarlierRuns),
                left_seconds,
                ..Stage::to_come(name)
            }
        }));
        stage
    }
}

impl Stage {
    fn to_come(name: String) -> Self {
        Self {
            name,
            reason: None,
            unit: None,
            done: 0,
            total: None,
            started: None,
            ended: None,
            last_progress: None,
            subject: None,
            reached: None,
            per_second: None,
            rate_seconds: None,
            left_seconds: None,
            estimate_from: None,
            children: Vec::new(),
        }
    }
}

/// The oldest sample within [`RATE_OVER`] of `now`, or the newest before
/// it when none is that recent: a stage that stalled still has a rate,
/// measured over a longer span.
fn baseline(state: &State, now: Instant) -> Option<(Instant, u64)> {
    state
        .samples
        .iter()
        .find(|(at, _)| now.saturating_duration_since(*at) <= RATE_OVER)
        .or_else(|| state.samples.back())
        .copied()
}

/// Units per second from the baseline to `now`, and the seconds measured.
fn rate(state: &State, now: Instant) -> Option<(f64, f64)> {
    let (from, done) = baseline(state, now)?;
    let seconds = now.saturating_duration_since(from).as_secs_f64();
    (seconds > 0.).then(|| (state.done.saturating_sub(done) as f64 / seconds, seconds))
}

/// Seconds left at the recent rate: one figure for a steady rate, the times
/// at the faster and the slower half when both halves are positive but
/// differ by more than a fifth (and the newest sample is recent), none for
/// a stall or too short a span.
fn recent_estimate(state: &State, now: Instant, left: u64) -> Option<[u64; 2]> {
    let (per_second, seconds) = rate(state, now)?;
    if seconds < ESTIMATE_AFTER.as_secs_f64() || per_second <= 0. {
        return None;
    }
    let (from, _) = baseline(state, now)?;
    // Samples are taken as work is added, so the halves are measured
    // between samples; a rate up to now would count the time since the last
    // addition as slower work.
    let newest = *state.samples.back()?;
    let middle = from + newest.0.saturating_duration_since(from) / 2;
    let between = |a: (Instant, u64), b: (Instant, u64)| {
        let seconds = b.0.saturating_duration_since(a.0).as_secs_f64();
        (seconds > 0.).then(|| b.1.saturating_sub(a.1) as f64 / seconds)
    };
    let first = state.samples.iter().find(|(at, _)| *at == from).copied()?;
    let halves = state
        .samples
        .iter()
        .filter(|(at, _)| *at > from && *at < newest.0)
        .min_by_key(|(at, _)| {
            if *at > middle {
                *at - middle
            } else {
                middle - *at
            }
        })
        .and_then(|split| between(first, *split).zip(between(*split, newest)));
    let at = |rate: f64| (left as f64 / rate).ceil() as u64;
    match halves {
        Some((a, b)) if (a - b).abs() <= STEADY_WITHIN * per_second => {
            let t = at(per_second);
            Some([t, t])
        }
        Some((a, b))
            if a > 0. && b > 0. && now.saturating_duration_since(newest.0) <= ESTIMATE_AFTER =>
        {
            Some([at(a.max(b).max(per_second)), at(a.min(b).min(per_second))])
        }
        _ => None,
    }
}

/// Seconds left judging by the last earlier runs of `name`: from their
/// rates when `left` is known, from their durations for a stage to come.
/// One figure when they agree within a fifth.
fn earlier_estimate(name: &str, earlier: &[StageRun], left: Option<u64>) -> Option<[u64; 2]> {
    let mut runs: Vec<&StageRun> = earlier
        .iter()
        .filter(|run| run.name == name && run.seconds > 0. && run.done > 0)
        .collect();
    runs.sort_by_key(|run| std::cmp::Reverse(run.ended_at));
    runs.truncate(EARLIER_RUNS);
    let mut seconds: Vec<f64> = runs
        .iter()
        .map(|run| match left {
            Some(left) => left as f64 * run.seconds / run.done as f64,
            None => run.seconds,
        })
        .collect();
    seconds.sort_by(f64::total_cmp);
    let (soonest, latest) = (*seconds.first()?, *seconds.last()?);
    let median = seconds[seconds.len() / 2];
    Some(if latest <= soonest * (1. + STEADY_WITHIN) {
        [median.ceil() as u64; 2]
    } else {
        [soonest.ceil() as u64, latest.ceil() as u64]
    })
}

fn progress_words(state: &State, rate: Option<f64>) -> String {
    let unit = state.unit.map_or("", Unit::word);
    let mut words = match state.total {
        Some(total) => format!("{}: {} of {total} {unit}", state.name, state.done),
        None => format!("{}: {} {unit}", state.name, state.done),
    };
    if let Some(rate) = rate {
        words.push_str(&format!(
            ", {rate:.1}/s over the last {} s",
            RATE_OVER.as_secs()
        ));
    }
    words
}

/// A duration as the log writes it: `0.412 s` under a minute, `31 min`.
fn seconds_words(seconds: f64) -> String {
    if seconds < 60. {
        format!("{seconds:.3} s")
    } else {
        format!("{:.0} min", seconds / 60.)
    }
}

#[cfg(test)]
mod tests;
