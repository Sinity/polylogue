//! How long the running fill of an index will take, against the target and
//! the last whole fill on this machine, and what holds it back.
//!
//! Work is measured in the stored bytes the index has parsed. A fill reads
//! them in the same order each time but not at an even speed, so a whole
//! fill leaves the seconds it took to reach each hundredth of them, and a
//! later one is compared at the share it has reached. Without an earlier
//! fill the rest is taken at the speed so far.

use crate::{Engine, SharedLoopStatus};
use polylogue_store::read::ReadPool;
use polylogue_store::run_state::Fill;
use polylogue_store::timing::{TimedStage, stage_seconds};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The longest a fill should take (docs/architecture.md, Targets).
const TARGET: f64 = 3600.;
/// How far past the target, and past the last fill, is a clear miss.
const PAST_TARGET: f64 = 1.25;
const PAST_LAST: f64 = 1.5;
/// Less than this past the last fill is not worth a notice.
const WORTH_TELLING: f64 = 300.;
/// The time an index is measured before anything is said of it.
const MEASURED_FOR: f64 = 120.;
const LOOK_EVERY: Duration = Duration::from_secs(5);

polylogue_model::stored_names! {
    word, from_name;
    /// What a fill spends its time on, as status and the notice word it.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum FillStage {
        Reading => "reading stored bytes",
        Parsing => "parsing",
        Writing => "writing to the database",
    }
}

/// A fill that will clearly take longer than it should.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SlowFill {
    /// When the fill, or the daemon that goes on with it, started.
    pub since: polylogue_model::Timestamp,
    /// Seconds from `since` to its end at this pace.
    pub projected_seconds: u64,
    pub target_seconds: u64,
    /// What the last whole fill took, scaled to the bytes stored now.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_seconds: Option<u64>,
    /// The busiest stage, and the share of the time it was busy.
    pub limited_by: FillStage,
    pub busy_percent: u8,
}

impl SlowFill {
    /// `about 4 h 10 min, against a target of 1 h 0 min and 1 h 17 min last
    /// time; limited by parsing, busy 93% of the time`.
    pub fn words(&self) -> String {
        use polylogue_model::missing::minutes;
        let last = self.last_seconds.map_or_else(String::new, |last| {
            format!(" and {} last time", minutes(last))
        });
        format!(
            "about {}, against a target of {}{last}; limited by {}, busy {}% of the time",
            minutes(self.projected_seconds),
            minutes(self.target_seconds),
            self.limited_by.word(),
            self.busy_percent
        )
    }
}

/// How far the full index built beside the serving one is.
#[derive(
    Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize, schemars::JsonSchema,
)]
#[serde(deny_unknown_fields)]
pub struct SecondIndex {
    /// The stored bytes it has parsed, of those it will.
    pub parsed_bytes: u64,
    pub stored_bytes: u64,
    /// Seconds to its end at this pace, once that was measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left_seconds: Option<u64>,
}

/// Busy seconds of the stages since the process started, the pool's divided
/// among its workers.
#[derive(Debug, Clone, Copy, Default)]
struct Busy {
    reading: f64,
    parsing: f64,
    writing: f64,
}

impl Busy {
    fn now(workers: usize) -> Self {
        let mut busy = Self::default();
        for (stage, seconds) in stage_seconds() {
            match stage {
                TimedStage::Read => busy.reading = seconds / workers as f64,
                TimedStage::Parse => busy.parsing = seconds / workers as f64,
                TimedStage::Writer => busy.writing = seconds,
                _ => {}
            }
        }
        busy
    }

    /// The stage that was busy for the largest share of `seconds` since
    /// `before`. Reading and parsing share the pool, so it is full when
    /// their sum is.
    fn limit(&self, before: &Self, seconds: f64) -> (FillStage, u8) {
        let reading = self.reading - before.reading;
        let parsing = self.parsing - before.parsing;
        let writing = self.writing - before.writing;
        let (stage, busy) = if writing >= reading + parsing {
            (FillStage::Writing, writing)
        } else if reading > parsing {
            (FillStage::Reading, reading + parsing)
        } else {
            (FillStage::Parsing, reading + parsing)
        };
        (stage, (100. * busy / seconds).clamp(0., 100.) as u8)
    }
}

/// The measurements of one fill, in seconds since it started.
struct Measured {
    /// Where the index being filled stood when it was first measured.
    from: f64,
    from_parsed: u64,
    busy: Busy,
    now: f64,
    parsed: u64,
    stored: u64,
    /// The seconds at which each hundredth of the stored bytes was parsed.
    reached: Vec<f64>,
    /// Every index of it was measured from empty.
    whole: bool,
    /// The last look found a clear miss.
    slow: bool,
}

/// The hundredths of `stored` that `parsed` completes.
fn hundredths(parsed: u64, stored: u64) -> usize {
    (u128::from(parsed) * 100 / u128::from(stored.max(1))).min(100) as usize
}

impl Measured {
    fn new(parsed: u64, stored: u64, busy: Busy) -> Self {
        let mut measured = Self {
            from: 0.,
            from_parsed: 0,
            busy,
            now: 0.,
            parsed: 0,
            stored,
            reached: Vec::new(),
            whole: true,
            slow: false,
        };
        measured.begin_index(0., parsed, stored, busy);
        measured
    }

    /// The bytes are now counted in another index, as when one is begun
    /// beside the serving one.
    fn begin_index(&mut self, now: f64, parsed: u64, stored: u64, busy: Busy) {
        self.from = now;
        self.from_parsed = parsed;
        self.busy = busy;
        self.reached.clear();
        self.whole &= hundredths(parsed, stored) < 5;
        self.look(now, parsed, stored);
    }

    fn look(&mut self, now: f64, parsed: u64, stored: u64) {
        (self.now, self.parsed, self.stored) = (now, parsed, stored);
        self.reached
            .resize(hundredths(parsed, stored).max(self.reached.len()), now);
    }

    /// The seconds the whole fill takes, if it goes on as it has.
    fn projected(&self, last: Option<&Fill>) -> Option<f64> {
        let ran = self.now - self.from;
        let done = self.parsed.saturating_sub(self.from_parsed);
        if ran < MEASURED_FOR || done == 0 {
            return None;
        }
        let compared = last.and_then(|last| {
            let at = |parsed| last.seconds_at(parsed as f64 / self.stored.max(1) as f64);
            let (began, stands) = (at(self.from_parsed)?, at(self.parsed)?);
            (stands - began > 1.).then(|| (last.seconds - stands) * ran / (stands - began))
        });
        let left = compared
            .unwrap_or_else(|| self.stored.saturating_sub(self.parsed) as f64 * ran / done as f64);
        Some(self.now + left)
    }

    /// The miss at this look. One told stays until the projection is back
    /// within what was missed.
    fn judge(
        &mut self,
        since: polylogue_model::Timestamp,
        last: Option<&Fill>,
        busy: Busy,
    ) -> Option<SlowFill> {
        let projected = self.projected(last)?;
        let last = last.map(|last| last.seconds * self.stored as f64 / last.bytes.max(1) as f64);
        let (past_target, past_last, worth) = if self.slow {
            (1., 1., 0.)
        } else {
            (PAST_TARGET, PAST_LAST, WORTH_TELLING)
        };
        self.slow = projected > TARGET * past_target
            || last.is_some_and(|last| projected > last * past_last && projected - last > worth);
        let (limited_by, busy_percent) = busy.limit(&self.busy, self.now - self.from);
        self.slow.then(|| SlowFill {
            since,
            projected_seconds: projected as u64,
            target_seconds: TARGET as u64,
            last_seconds: last.map(|last| last as u64),
            limited_by,
            busy_percent,
        })
    }

    /// What this fill leaves for the next to be compared with.
    fn finished(mut self, now: f64) -> Option<Fill> {
        self.reached.resize(100, now);
        self.whole.then_some(Fill {
            seconds: now,
            bytes: self.stored,
            reached: self.reached,
        })
    }
}

struct Running {
    since: polylogue_model::Timestamp,
    started: Instant,
    index: Arc<ReadPool>,
    measured: Measured,
    last: Option<Fill>,
    /// The miss is in the log.
    told: bool,
}

/// A moment at which the serving index held no parse.
#[derive(Clone, Copy)]
struct Empty {
    since: polylogue_model::Timestamp,
    at: Instant,
    busy: Busy,
}

pub(crate) struct FillTime {
    pub(crate) every: Duration,
    looked: Option<Instant>,
    /// Kept while there is work, so that a fill counts from here though
    /// its size is known only once it is under way.
    empty: Option<Empty>,
    running: Option<Running>,
}

impl Default for FillTime {
    fn default() -> Self {
        Self {
            every: LOOK_EVERY,
            looked: None,
            empty: None,
            running: None,
        }
    }
}

impl Engine {
    /// Measures the fill under way and tells `status` of a clear miss.
    /// `settled` says that nothing is left to do in the serving index. A
    /// failed look is logged and holds nothing up.
    pub(crate) fn time_fill(&mut self, status: &SharedLoopStatus, settled: bool) {
        let ended = settled && self.new_index.is_none();
        let due = self
            .fill_time
            .looked
            .is_none_or(|at| at.elapsed() >= self.fill_time.every);
        // An index just begun is seen while it is empty.
        let turned = self
            .fill_time
            .running
            .as_ref()
            .is_some_and(|running| ended || !Arc::ptr_eq(&running.index, &self.filled_reads()));
        if !due && !turned {
            return;
        }
        self.fill_time.looked = Some(Instant::now());
        match self.look_at_fill(ended) {
            Ok(slow) => {
                let second = self.second_index();
                let told = status.get();
                if (&told.slow_fill, &told.second_index) != (&slow, &second) {
                    status.update(|status| {
                        status.slow_fill = slow;
                        status.second_index = second;
                    });
                }
            }
            Err(error) => {
                if !self.archive.stop().is_cancelled() {
                    polylogue_store::log!(warning, "measuring the index fill: {error}");
                }
            }
        }
    }

    fn second_index(&self) -> Option<SecondIndex> {
        let running = self.fill_time.running.as_ref()?;
        if Arc::ptr_eq(&running.index, &self.reads) {
            return None;
        }
        let measured = &running.measured;
        Some(SecondIndex {
            parsed_bytes: measured.parsed,
            stored_bytes: measured.stored,
            left_seconds: measured
                .projected(running.last.as_ref())
                .map(|projected| (projected - measured.now) as u64),
        })
    }

    fn look_at_fill(&mut self, ended: bool) -> Result<Option<SlowFill>, crate::EngineError> {
        let index = self.filled_reads();
        let (stored, unparsed) = index.reader()?.unparsed_bytes()?;
        let parsed = stored.saturating_sub(unparsed);
        let busy = Busy::now(self.config.workers);
        let Some(running) = &mut self.fill_time.running else {
            let here = Empty {
                since: self.config.clock.now().into(),
                at: Instant::now(),
                busy,
            };
            if ended {
                self.fill_time.empty = None;
            } else if parsed == 0 {
                self.fill_time.empty.get_or_insert(here);
            }
            if !ended && unparsed >= self.config.replace_above && unparsed >= stored / 2 {
                let empty = self.fill_time.empty.take();
                let began = empty.unwrap_or(here);
                let from = if empty.is_some() { 0 } else { parsed };
                let mut measured = Measured::new(from, stored, began.busy);
                measured.look(began.at.elapsed().as_secs_f64(), parsed, stored);
                self.fill_time.running = Some(Running {
                    since: began.since,
                    started: began.at,
                    index,
                    measured,
                    last: self.archive.last_fill()?,
                    told: false,
                });
            }
            return Ok(None);
        };
        let now = running.started.elapsed().as_secs_f64();
        if Arc::ptr_eq(&running.index, &index) {
            running.measured.look(now, parsed, stored);
        } else {
            running.index = index;
            running.measured.begin_index(now, parsed, stored, busy);
        }
        if !ended {
            let slow = running
                .measured
                .judge(running.since, running.last.as_ref(), busy);
            if let Some(slow) = &slow
                && !std::mem::replace(&mut running.told, true)
            {
                polylogue_store::log!(warning, "filling the index will take {}", slow.words());
            }
            return Ok(slow);
        }
        if let Some(running) = self.fill_time.running.take()
            && let Some(fill) = running.measured.finished(now)
        {
            polylogue_store::log!(
                info,
                "filling the index took {:.0} s for {} stored bytes{}",
                fill.seconds,
                fill.bytes,
                running.last.map_or_else(String::new, |last| format!(
                    "; the last one took {:.0} s for {}",
                    last.seconds, last.bytes
                ))
            );
            self.archive.record_fill(&fill)?;
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests;
