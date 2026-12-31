//! What the daemon records of the requests it answers, in memory and of a
//! fixed size. Diagnostics use declaration names, never request arguments,
//! values or caller IDs.
//!
//! How much is recorded is one of four levels ([`Collection`]). A detailed
//! capture is made only when a request missed its budget or deadline: the
//! next request of the same operation from the same kind of client then
//! keeps its statements' costs. The request that was slow has none, since
//! keeping them for every request would cost every request.
use crate::protocol::status::{Capture, CapturedStatement, Collection, Flight, Latency, Sample};
use polylogue_model::LockExt;
use polylogue_model::authorship::Channel;
use polylogue_store::read::limit::{ReadLimit, StatementCost};
use std::{
    collections::HashMap,
    sync::{LazyLock, Mutex},
    time::{Duration, Instant},
};

const KEEP: usize = 64;
const KEEP_CAPTURES: usize = 16;
/// Statements of a capture, and characters of each.
const KEEP_STATEMENTS: usize = 32;
const KEEP_TEXT: usize = 2_000;
/// The least time between two captures.
const CAPTURE_GAP: Duration = Duration::from_secs(10);

static RECORDER: LazyLock<Mutex<Recorder>> = LazyLock::new(Default::default);
static EPOCH: LazyLock<Instant> = LazyLock::new(Instant::now);

#[derive(Default)]
struct Recorder {
    flight: Flight,
    /// The kinds of request whose next one is captured, with the sample
    /// that asked for it.
    due: HashMap<(&'static str, &'static str), u64>,
    captured: Option<Instant>,
}

pub(crate) fn snapshot() -> Flight {
    let mut flight = RECORDER.locked().flight.clone();
    flight.background = polylogue_store::activity::kept_statements();
    flight
}

/// Sets how much is recorded from here on; the binary decides at its start.
pub(crate) fn collect(collection: Collection) {
    RECORDER.locked().flight.collection = collection;
}

pub(crate) struct Request {
    start: Instant,
    cpu: Option<u64>,
    /// None while nothing is recorded.
    collection: Option<Collection>,
    channel: &'static str,
    /// The sample that asked for this request's capture.
    captures: Option<u64>,
}

fn thread_us() -> Option<u64> {
    let mut time = std::mem::MaybeUninit::uninit();
    // SAFETY: clock_gettime initializes the supplied timespec on success.
    #[allow(unsafe_code)]
    let time = unsafe {
        if libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, time.as_mut_ptr()) != 0 {
            return None;
        }
        time.assume_init()
    };
    Some(time.tv_sec as u64 * 1_000_000 + time.tv_nsec as u64 / 1000)
}

impl Request {
    pub(crate) fn start(channel: Channel) -> Self {
        LazyLock::force(&EPOCH);
        let collection = Some(RECORDER.locked().flight.collection)
            .filter(|collection| *collection != Collection::Off);
        Self {
            start: Instant::now(),
            cpu: collection
                .filter(|collection| *collection >= Collection::Samples)
                .and_then(|_| thread_us()),
            collection,
            channel: channel.as_str(),
            captures: None,
        }
    }

    /// Runs the operation, with its statements' costs when a capture is due.
    pub(crate) fn run<T>(&mut self, operation: &'static str, work: impl FnOnce() -> T) -> T {
        if self.collection == Some(Collection::Triggered) {
            let kind = (operation, self.channel);
            self.captures = RECORDER.locked().due_now(kind, self.start);
        }
        ReadLimit::tracing(self.captures.is_some(), work)
    }

    pub(crate) fn finish(
        self,
        operation: &'static str,
        outcome: &'static str,
        timed: Option<&(ReadLimit, Duration)>,
    ) {
        let Some(collection) = self.collection else {
            return;
        };
        let wall = self.start.elapsed();
        let cpu_us = self.cpu.and_then(|start| thread_us()?.checked_sub(start));
        let slow = timed.is_some_and(|(_, budget)| wall >= *budget);
        let parts_us: Vec<_> = timed
            .map(|(limit, _)| limit.part_timings())
            .unwrap_or_default()
            .into_iter()
            .map(|(part, time)| (part.to_owned(), time.as_micros() as u64))
            .collect();
        let kind = (operation, self.channel);
        let sampled = {
            let mut recorder = RECORDER.locked();
            let wall_us = wall.as_micros() as u64;
            let sampled = observe(
                &mut recorder.flight,
                kind,
                outcome,
                wall_us,
                // An answer read in parts is always kept: it is rare, and
                // only its own record says which part took the time.
                slow || !parts_us.is_empty(),
            );
            if collection == Collection::Triggered
                && (slow || outcome == "deadline")
                && let Some(id) = sampled.or(self.captures)
            {
                recorder.due.entry(kind).or_insert(id);
            }
            // A capture always has its sample.
            sampled.or_else(|| self.captures.map(|_| recorder.flight.completed))
        };
        let Some(id) = sampled.filter(|_| collection >= Collection::Samples) else {
            return;
        };
        let sample = Sample {
            id,
            operation: operation.into(),
            channel: self.channel.into(),
            outcome: outcome.into(),
            start_us: self.start.duration_since(*EPOCH).as_micros() as u64,
            wall_us: wall.as_micros() as u64,
            cpu_us,
            parts_us,
            sqlite_steps: timed.map(|(limit, _)| limit.statement_steps()),
            busy_us: timed.map(|(limit, _)| limit.busy_time().as_micros() as u64),
            intervals_us: timed
                .map(|(limit, _)| {
                    limit
                        .stage_intervals(self.start, self.start + wall)
                        .into_iter()
                        .map(|(name, from, to)| {
                            (
                                name.to_owned(),
                                from.as_micros() as u64,
                                to.as_micros() as u64,
                            )
                        })
                        .collect()
                })
                .unwrap_or_default(),
            stages_us: timed
                .map(|(limit, _)| {
                    limit
                        .stage_timings()
                        .into_iter()
                        .map(|(stage, time)| (stage.to_owned(), time.as_micros() as u64))
                        .collect()
                })
                .unwrap_or_default(),
        };
        let captured = self
            .captures
            .zip(timed)
            .map(|(trigger, (limit, _))| capture(&sample, trigger, limit.statement_profile()));
        let mut recorder = RECORDER.locked();
        retain(&mut recorder.flight.samples, sample, KEEP);
        if let Some(captured) = captured {
            retain(&mut recorder.flight.captures, captured, KEEP_CAPTURES);
        }
    }
}

impl Recorder {
    /// The sample that asked for a capture of this kind of request, when one
    /// is due and the last capture is long enough ago.
    fn due_now(&mut self, kind: (&'static str, &'static str), now: Instant) -> Option<u64> {
        let trigger = *self.due.get(&kind)?;
        if self
            .captured
            .is_some_and(|last| now.saturating_duration_since(last) < CAPTURE_GAP)
        {
            self.flight.captures_refused += 1;
            return None;
        }
        self.due.remove(&kind);
        self.captured = Some(now);
        Some(trigger)
    }
}

/// A sample with its costliest statements, which hold no literal.
fn capture(
    sample: &Sample,
    trigger: u64,
    (costs, omitted_runs): (Vec<StatementCost>, u64),
) -> Capture {
    Capture {
        sample: sample.clone(),
        trigger,
        omitted_runs,
        statements_left_out: costs.len().saturating_sub(KEEP_STATEMENTS) as u64,
        statements: costs
            .into_iter()
            .take(KEEP_STATEMENTS)
            .map(|cost| CapturedStatement {
                sql: polylogue_model::sql_text::normalized(&cost.sql)
                    .chars()
                    .take(KEEP_TEXT)
                    .collect::<String>()
                    .trim_end()
                    .to_owned(),
                runs: cost.runs,
                steps: cost.counters.steps,
                scan_steps: cost.counters.scan_steps,
                sorts: cost.counters.sorts,
                elapsed_us: cost.elapsed.as_micros() as u64,
            })
            .collect(),
    }
}

fn observe(
    flight: &mut Flight,
    (operation, channel): (&str, &str),
    outcome: &str,
    wall_us: u64,
    slow: bool,
) -> Option<u64> {
    flight.completed += 1;
    let pos = flight
        .latency
        .iter()
        .position(|row| {
            row.operation == operation && row.channel == channel && row.outcome == outcome
        })
        .unwrap_or_else(|| {
            flight.latency.push(Latency {
                operation: operation.into(),
                channel: channel.into(),
                outcome: outcome.into(),
                buckets: [0; 32],
            });
            flight.latency.len() - 1
        });
    flight.latency[pos].buckets[wall_us.max(1).ilog2().min(31) as usize] += 1;
    (slow || outcome != "ok" || flight.completed % 16 == 1).then_some(flight.completed)
}

fn retain<T>(kept: &mut std::collections::VecDeque<T>, new: T, most: usize) {
    if kept.len() == most {
        kept.pop_front();
    }
    kept.push_back(new);
}

#[cfg(test)]
mod tests;
