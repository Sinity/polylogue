//! One record per piece of long work: a stage with a name, a unit, work
//! done of a total, when it started, its rate and its time left, and the
//! stages inside it. The same record gives `status.work` and the log lines.
//!
//! A stage is shared by the threads that advance it ([`StageHandle`] is
//! cheap to clone). It ends when [`StageHandle::finish`] is called or the
//! last clone is dropped. Its time, count and rate go to the log for long
//! work, and remain available through status for routine checks.
//! Its rate and time left are measured by [`Pace`] from samples taken as
//! work is added; without enough of them there is a count and no time.
use super::pace::{Count, Pace, RATE_OVER, Rate};
use polylogue_model::{LockExt as _, Timestamp};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub use polylogue_model::missing::stages as names;

/// Seconds without progress after which a running stage is a problem
/// (docs/operations.md, the halt state).
pub const STALLED_AFTER: f64 = 600.;
/// How long a finished top-level stage stays in `status.work`.
const SHOWN_AFTER_END: Duration = Duration::from_secs(60);
/// How often a running top-level stage logs its progress to the journal. One
/// that runs this long is long work, whose start and end `status` keeps.
const LOG_EVERY: Duration = Duration::from_secs(60);

polylogue_model::stored_names! {
    word, from_name;
    /// What a stage counts, as a plural word in status text and JSON.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Unit {
        Files => "files",
        Bytes => "bytes",
        Sessions => "sessions",
        Texts => "texts",
        Messages => "messages",
        Records => "records",
        Indexes => "indexes",
    }
}

/// A stage as status reports it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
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
    /// `total` is computed from stored bytes and the messages per byte of
    /// the files already read.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub estimated: bool,
    /// The count left stopped at its bound: `total` is at least this much.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub at_least: bool,
    /// None for a stage still to come, and for work left with no stage
    /// running.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started: Option<Timestamp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ended: Option<Timestamp>,
    /// The owner reported a failure when ending this stage.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub failed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_progress: Option<Timestamp>,
    /// The file, session or import being worked on now.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject: Option<String>,
    /// Activity time reached by the latest batch of newest-first work.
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
    /// What replies lack until it ends.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing: Vec<polylogue_model::missing::Missing>,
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

static TOP: Mutex<Vec<Arc<Cell>>> = Mutex::new(Vec::new());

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
    cells.iter().map(|cell| cell.report(now)).collect()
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
    failed: bool,
    last_progress: (Timestamp, Instant),
    subject: Option<String>,
    reached: Option<Timestamp>,
    pace: Pace,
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
            failed: false,
            last_progress: (at, now),
            subject: None,
            reached: None,
            pace: Pace::default(),
            children: Vec::new(),
            plan: Vec::new(),
            logged_at: now,
        }
    }

    fn rate(&self, now: Instant) -> Option<Rate> {
        self.pace.rate(now, Count::done(self.done as f64))
    }
}

/// A piece of long work, shared by the threads that advance it.
#[derive(Clone)]
pub struct StageHandle(Arc<Owner>);

struct Owner(Arc<Cell>);

impl Drop for Owner {
    fn drop(&mut self) {
        self.0.end(None);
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

    /// Activity time reached by the latest batch of newest-first work.
    pub fn reached(&self, at: Timestamp) {
        self.0.0.state.locked().reached = Some(at);
    }

    /// End once, retaining the failure alongside the timing even if other
    /// threads still hold handles.
    pub fn fail(&self, reason: &str) {
        self.0.0.end(Some(reason));
    }

    pub fn finish(self) {
        self.0.0.end(None);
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
        state.pace.record(now, Count::done(done as f64));
        if self.top && now.saturating_duration_since(state.logged_at) >= LOG_EVERY {
            if state.logged_at == state.started_at {
                let ago = seconds_words(now.duration_since(state.started_at).as_secs_f64());
                crate::log!(notice, "{}: started {ago} ago", state.name);
            }
            state.logged_at = now;
            let rate = state.rate(now).map(|rate| rate.per_second);
            crate::log!(progress, "{}", progress_words(state, rate));
        }
    }

    fn end(&self, failure: Option<&str>) {
        let mut state = self.state.locked();
        if state.ended.is_some() {
            return;
        }
        let now = Instant::now();
        let at = now_timestamp();
        state.ended = Some((at, now));
        state.failed = failure.is_some();
        let elapsed = now.saturating_duration_since(state.started_at);
        let seconds = elapsed.as_secs_f64();
        let counted = state.unit.filter(|_| state.done > 0);
        let long = self.top && elapsed >= LOG_EVERY;
        let log_completion = long || !self.recurring;
        if !log_completion && !crate::log::performance_enabled() {
            return;
        }
        if let Some(reason) = failure {
            let name = format!("{}{}", self.path, state.name);
            let start = state.started;
            drop(state);
            crate::log!(
                error,
                "{name} failed after {} (started {start}): {reason}",
                seconds_words(seconds)
            );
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
        if long {
            crate::log!(notice, "{line}");
        } else if log_completion {
            crate::log!(info, "{line}");
        } else {
            crate::log::write_performance(format_args!("{line}"));
        }
    }

    fn report(&self, now: Instant) -> Stage {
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
            failed: state.failed,
            last_progress: Some(state.last_progress.0),
            subject: state.subject.clone(),
            reached: state.reached.filter(|_| state.newest_first),
            ..Stage::default()
        };
        if state.ended.is_none() {
            let rate = state.rate(until);
            stage.per_second = rate.map(|rate| rate.per_second);
            stage.rate_seconds = rate.map(|rate| rate.seconds);
            let left = stage.total.map(|total| total.saturating_sub(state.done));
            stage.left_seconds = left
                .filter(|left| *left > 0)
                .and_then(|left| rate?.time_left(left as f64, None));
        }
        let children: Vec<Arc<Cell>> = state.children.clone();
        let plan = state.plan.clone();
        drop(state);
        stage.children = children.iter().map(|child| child.report(now)).collect();
        stage.children.extend(plan.into_iter().map(|name| Stage {
            name,
            ..Stage::default()
        }));
        stage
    }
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
