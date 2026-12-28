//! Diagnostics use declaration names, never request arguments, SQL or caller IDs.
use crate::protocol::status::{Flight, Latency, Sample};
use polylogue_model::LockExt;
use polylogue_store::read::limit::ReadLimit;
use std::{
    sync::{LazyLock, Mutex},
    time::{Duration, Instant},
};

const KEEP: usize = 64;
static FLIGHT: LazyLock<Mutex<Flight>> = LazyLock::new(Default::default);
static EPOCH: LazyLock<Instant> = LazyLock::new(Instant::now);

pub(crate) fn snapshot() -> Flight {
    FLIGHT.locked().clone()
}

pub(crate) struct Request {
    start: Instant,
    cpu: Option<u64>,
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
    pub(crate) fn start() -> Self {
        LazyLock::force(&EPOCH);
        Self {
            start: Instant::now(),
            cpu: thread_us(),
        }
    }

    pub(crate) fn finish(
        self,
        operation: &'static str,
        outcome: &'static str,
        timed: Option<&(ReadLimit, Duration)>,
    ) {
        let wall = self.start.elapsed();
        let cpu_us = self.cpu.and_then(|start| thread_us()?.checked_sub(start));
        let slow = timed.is_some_and(|(_, budget)| wall >= *budget);
        let parts_us: Vec<_> = timed
            .map(|(limit, _)| limit.part_timings())
            .unwrap_or_default()
            .into_iter()
            .map(|(part, time)| (part.to_owned(), time.as_micros() as u64))
            .collect();
        let Some(id) = observe(
            &mut FLIGHT.locked(),
            operation,
            outcome,
            wall.as_micros() as u64,
            // An answer read in parts is always kept: it is rare, and only
            // its own record says which part took the time.
            slow || !parts_us.is_empty(),
        ) else {
            return;
        };
        let sample = Sample {
            id,
            operation: operation.into(),
            outcome: outcome.into(),
            start_us: self.start.duration_since(*EPOCH).as_micros() as u64,
            wall_us: wall.as_micros() as u64,
            cpu_us,
            parts_us,
            sqlite_steps: timed.map(|(limit, _)| limit.sqlite_steps()),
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
        retain(&mut FLIGHT.locked(), sample);
    }
}

fn observe(
    flight: &mut Flight,
    operation: &str,
    outcome: &str,
    wall_us: u64,
    slow: bool,
) -> Option<u64> {
    flight.completed += 1;
    let pos = flight
        .latency
        .iter()
        .position(|row| row.operation == operation && row.outcome == outcome)
        .unwrap_or_else(|| {
            flight.latency.push(Latency {
                operation: operation.into(),
                outcome: outcome.into(),
                buckets: [0; 32],
            });
            flight.latency.len() - 1
        });
    flight.latency[pos].buckets[wall_us.max(1).ilog2().min(31) as usize] += 1;
    (slow || outcome != "ok" || flight.completed % 16 == 1).then_some(flight.completed)
}

fn retain(flight: &mut Flight, sample: Sample) {
    if flight.samples.len() == KEEP {
        flight.samples.pop_front();
    }
    flight.samples.push_back(sample);
}

#[cfg(test)]
mod tests;
