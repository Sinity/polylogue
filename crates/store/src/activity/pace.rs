//! How fast a count advances and how long the rest will take. Running
//! stages and the queues status counts are both judged here, so they give
//! the same kind of figure from the same span of history.
//!
//! The rate is measured over the last [`RATE_OVER`]. A time left needs
//! [`ESTIMATE_AFTER`] of history and progress in each third of it, so that
//! neither a burst nor a stall is extrapolated: it runs from the rest at the
//! fastest third's rate to the rest at the slowest, is one figure when those
//! rates are within a fifth of each other, and is not given when the fastest
//! is more than twice the slowest.
use std::collections::VecDeque;
use std::time::{Duration, Instant};

pub const SAMPLE_EVERY: Duration = Duration::from_secs(5);
/// The span the rate is measured over.
pub const RATE_OVER: Duration = Duration::from_secs(5 * 60);
/// Less measured time than this gives a rate but no estimate from it.
pub const ESTIMATE_AFTER: Duration = Duration::from_secs(60);
/// How far apart rates may be, as a share of the slower, for one figure
/// rather than a range.
const STEADY_WITHIN: f64 = 0.2;
/// The fastest rate over the slowest above which a range says too little.
const TOLD_WITHIN: f64 = 2.;

/// Work done at an instant and, for work drained from a queue counted in
/// another unit, how long that queue was.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Count {
    pub done: f64,
    pub queue: Option<u64>,
}

impl Count {
    pub fn done(done: f64) -> Self {
        Self { done, queue: None }
    }

    /// Whether work was done since `earlier` and its queue got shorter.
    fn advanced(&self, earlier: &Self) -> bool {
        self.done > earlier.done
            && match (earlier.queue, self.queue) {
                (Some(before), Some(after)) => after < before,
                _ => true,
            }
    }
}

/// The samples of one count.
#[derive(Debug, Clone, Default)]
pub struct Pace(VecDeque<(Instant, Count)>);

/// The rate over the measured span.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rate {
    /// Zero when the count did not rise.
    pub per_second: f64,
    /// The seconds measured.
    pub seconds: f64,
    /// Whether work was done over the span and its queue got shorter.
    pub draining: bool,
    /// The fastest and the slowest third's rates, when each third advanced.
    pub spread: Option<[f64; 2]>,
}

impl Pace {
    /// Keeps `count`, unless the newest sample is under [`SAMPLE_EVERY`] old.
    pub fn record(&mut self, at: Instant, count: Count) {
        let age = |sample: &(Instant, Count)| at.saturating_duration_since(sample.0);
        if self
            .0
            .back()
            .is_some_and(|newest| age(newest) < SAMPLE_EVERY)
        {
            return;
        }
        while self.0.front().is_some_and(|oldest| age(oldest) > RATE_OVER) {
            self.0.pop_front();
        }
        self.0.push_back((at, count));
    }

    /// The rate up to `now`, when the count stands at `current`. A count
    /// last sampled before the window is measured from that sample, so one
    /// that stopped has a rate of zero over the whole time it has stood.
    pub fn rate(&self, now: Instant, current: Count) -> Option<Rate> {
        let ago = |at: Instant| -now.saturating_duration_since(at).as_secs_f64();
        let from = self
            .0
            .iter()
            .position(|(at, _)| now.saturating_duration_since(*at) <= RATE_OVER)
            .or_else(|| self.0.len().checked_sub(1))?;
        let points: Vec<(f64, Count)> = self
            .0
            .iter()
            .skip(from)
            .map(|(at, count)| (ago(*at), *count))
            .chain([(0., current)])
            .collect();
        let (first, oldest) = points[0];
        let seconds = -first;
        if seconds <= 0. {
            return None;
        }
        Some(Rate {
            per_second: ((current.done - oldest.done) / seconds).max(0.),
            seconds,
            draining: current.advanced(&oldest),
            spread: (seconds >= ESTIMATE_AFTER.as_secs_f64() && current.advanced(&oldest))
                .then(|| spread(&points, seconds))
                .flatten(),
        })
    }
}

/// The rates of the thirds of `points`, whose times run up to zero. Whether
/// a third advanced is read from the samples taken by its ends; its rate
/// from straight lines between samples.
fn spread(points: &[(f64, Count)], seconds: f64) -> Option<[f64; 2]> {
    let third = seconds / 3.;
    let by = |t: f64| points[points.partition_point(|(at, _)| *at <= t).max(1) - 1].1;
    let at = |t: f64| {
        let next = points
            .partition_point(|(at, _)| *at <= t)
            .clamp(1, points.len() - 1);
        let ((t0, before), (t1, after)) = (points[next - 1], points[next]);
        let share = if t1 > t0 { (t - t0) / (t1 - t0) } else { 1. };
        before.done + share.clamp(0., 1.) * (after.done - before.done)
    };
    let ends = [-seconds, -2. * third, -third, 0.];
    ends.windows(2)
        .try_fold([0_f64, f64::INFINITY], |[fastest, slowest], end| {
            let rate = (at(end[1]) - at(end[0])) / third;
            (by(end[1]).advanced(&by(end[0])) && rate > 0.)
                .then(|| [fastest.max(rate), slowest.min(rate)])
        })
}

impl Rate {
    /// Seconds until `left` more is done, soonest and latest. `long_run` is
    /// the rate over more than the window, where it is known: it widens the
    /// range for work that gets slower as it goes, and stands alone when
    /// the window has no steady progress.
    pub fn time_left(&self, left: f64, long_run: Option<f64>) -> Option<[u64; 2]> {
        let long_run = long_run.filter(|rate| self.draining && *rate > 0.);
        let [fastest, slowest] = match (self.spread, long_run) {
            (Some([fastest, slowest]), Some(rate)) => [fastest.max(rate), slowest.min(rate)],
            (Some(spread), None) => spread,
            (None, Some(rate)) => [rate, rate],
            (None, None) => return None,
        };
        if fastest > slowest * TOLD_WITHIN {
            return None;
        }
        let at = |rate: f64| (left / rate).ceil() as u64;
        Some(if fastest <= slowest * (1. + STEADY_WITHIN) {
            let rate = long_run.map_or(self.per_second, |_| (fastest + slowest) / 2.);
            [at(rate); 2]
        } else {
            [at(fastest), at(slowest)]
        })
    }
}

#[cfg(test)]
mod tests;
