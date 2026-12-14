//! How long the remaining work will take, computed by status itself.
//!
//! Each kind of pending work status counts is measured in the unit it is
//! paid in: parsing conversation files by messages written, parsing hook
//! events by files read, session details by sessions, search by texts, a table group's
//! recompute by its own stage's rows. A sample of each kind's work done and
//! work pending is kept at every status snapshot (after commits) for
//! [`KEPT_FOR`]. The rate is measured over the last [`WINDOW`], in three
//! equal parts: the time left runs from the remaining work at the fastest
//! part's rate to the remaining work at the slowest, so the range is as
//! wide as the rate's recent spread. A range requires observed progress
//! in each part and shrinking file queues for parsing. Hook estimates use
//! net file drain. Less than [`ENOUGH`] of samples, or fewer than
//! [`ENOUGH_SAMPLES`], gives no number ("not enough yet").
//!
//! For conversation files not read yet only their stored bytes are known. Their messages
//! are estimated from this run's messages per stored byte read (or from the
//! archive's ratio before this run has read any).
//!
//! The kinds run at once (reading files makes more session details and
//! search texts), so the estimate for queued work is the
//! longest of them, soonest bound against soonest and latest against
//! latest; when any kind still pending has no number, neither does the
//! whole.
use polylogue_model::missing::{minutes, stages, thousands};
use polylogue_sources::hook_spool;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::time::{Duration, Instant};

/// Samples older than this are dropped.
pub(crate) const KEPT_FOR: Duration = Duration::from_secs(15 * 60);
/// The span the rate is measured over.
pub(crate) const WINDOW: Duration = Duration::from_secs(5 * 60);
/// Less measured time than this gives no number.
pub(crate) const ENOUGH: Duration = Duration::from_secs(60);
/// Fewer samples in the window than this give no number.
pub(crate) const ENOUGH_SAMPLES: usize = 3;
/// Minimum interval between rate samples.
const SAMPLE_EVERY: Duration = Duration::from_secs(5);

polylogue_model::stored_names! {
    /// A kind of pending work status estimates.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum WorkKind {
        Parsing => "parsing",
        ParsingHooks => "parsing_hooks",
        SessionDetails => "session_details",
        Search => "search",
        Recompute => "recompute",
    }
}

impl WorkKind {
    /// The work in words, after "left for".
    fn words(self) -> &'static str {
        match self {
            Self::Parsing => "parsing conversation files",
            Self::ParsingHooks => "parsing hook event files",
            Self::SessionDetails => "titles and counts",
            Self::Search => "search",
            Self::Recompute => "recomputing tables",
        }
    }

    /// The unit it is paid in.
    fn unit(self) -> &'static str {
        match self {
            Self::Parsing => "messages",
            Self::ParsingHooks => "files",
            Self::SessionDetails => "sessions",
            Self::Search => "texts",
            Self::Recompute => "rows",
        }
    }
}

/// One kind's work done so far, in the kind's unit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Sample {
    pub at: Instant,
    pub done: f64,
    pub pending_files: Option<u64>,
}

/// What a snapshot measured of one kind: the pending work, whether it is
/// an estimate or a lower bound, and the work done so far.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Measured {
    pub kind: WorkKind,
    pub done: f64,
    /// NaN when it cannot be computed yet (no file of any origin read to
    /// judge messages per byte by).
    pub pending: f64,
    /// The pending count is computed from stored bytes, not counted.
    pub estimated: bool,
    /// The pending count stopped at its bound: there is at least this much.
    pub at_least: bool,
    /// Reading only: the counted file queue, independent of estimated messages.
    pub pending_files: Option<u64>,
    /// Reading only: the stored bytes of files read so far.
    pub read_bytes: u64,
}

/// The samples of every kind, kept in daemon memory.
#[derive(Default)]
pub(crate) struct Samples {
    kinds: BTreeMap<WorkKind, VecDeque<Sample>>,
    /// The latest measurement of each kind, for the words.
    latest: BTreeMap<WorkKind, Measured>,
    /// Messages written and bytes read when reading was first measured in
    /// this run: the start of the run's own messages-per-byte ratio.
    parsing_start: Option<(u64, u64)>,
}

impl Samples {
    /// Records what one snapshot measured; a kind with nothing pending and
    /// not measured again is dropped.
    pub(crate) fn record(&mut self, at: Instant, measured: Vec<Measured>) {
        let present: Vec<WorkKind> = measured.iter().map(|m| m.kind).collect();
        self.kinds.retain(|kind, _| present.contains(kind));
        self.latest.retain(|kind, _| present.contains(kind));
        for m in measured {
            if m.at_least {
                // A capped queue cannot tell us how quickly it drained.
                self.kinds.remove(&m.kind);
            } else {
                let samples = self.kinds.entry(m.kind).or_default();
                if samples
                    .back()
                    .is_none_or(|newest| at.saturating_duration_since(newest.at) >= SAMPLE_EVERY)
                {
                    samples.push_back(Sample {
                        at,
                        done: m.done,
                        pending_files: m.pending_files,
                    });
                    while samples
                        .front()
                        .is_some_and(|oldest| at.saturating_duration_since(oldest.at) > KEPT_FOR)
                    {
                        samples.pop_front();
                    }
                }
            }
            if m.kind == WorkKind::Parsing && self.parsing_start.is_none() {
                self.parsing_start = Some((m.done as u64, m.read_bytes));
            }
            self.latest.insert(m.kind, m);
        }
    }

    /// The time left of each kind with work pending, and overall, at `now`.
    pub(crate) fn time_left(&self, now: Instant) -> TimeLeft {
        let kinds: Vec<KindLeft> = self
            .latest
            .values()
            // A NaN count is pending work whose size is not known yet.
            .filter(|m| m.pending > 0. || m.pending.is_nan())
            .map(|m| {
                let samples: Vec<Sample> = self
                    .kinds
                    .get(&m.kind)
                    .into_iter()
                    .flatten()
                    .copied()
                    .collect();
                kind_left(m, &samples, now)
            })
            .collect();
        TimeLeft::of(kinds)
    }
}

/// One kind's estimate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct KindLeft {
    pub kind: WorkKind,
    /// Work pending in `unit`.
    pub pending: u64,
    pub unit: String,
    /// `pending` is computed from stored bytes and the messages per byte
    /// of files already read.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub estimated: bool,
    /// `pending` stopped at its bound, so the drain rate is unknown.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub at_least: bool,
    /// Units per second over the window.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_second: Option<f64>,
    /// The seconds the rate was measured over.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate_seconds: Option<f64>,
    /// Seconds left, soonest and latest; absent without sustained drain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left_seconds: Option<[u64; 2]>,
    /// The estimate in words, as the view prints it.
    pub words: String,
}

/// The time left of every kind, and overall.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TimeLeft {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kinds: Vec<KindLeft>,
    /// Soonest and latest for all of it: the longest kind, since they run
    /// at once; absent when a kind still pending has no number.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left_seconds: Option<[u64; 2]>,
    /// The estimate for the measured backlog in words.
    pub words: String,
}

impl TimeLeft {
    fn of(kinds: Vec<KindLeft>) -> Self {
        let left_seconds = if kinds.is_empty() {
            None
        } else {
            kinds
                .iter()
                .try_fold([0_u64, 0], |[soonest, latest], kind| {
                    kind.left_seconds
                        .map(|[s, l]| [soonest.max(s), latest.max(l)])
                })
        };
        let words = match (&left_seconds, kinds.is_empty()) {
            (_, true) => "nothing left to do".to_owned(),
            (Some(left), false) => format!("{} for queued work", range_words(*left)),
            (None, false) => "not enough yet to estimate the queued work".to_owned(),
        };
        Self {
            kinds,
            left_seconds,
            words,
        }
    }

    /// The overall time left, as the headline and missing items carry it.
    pub fn of_kind(&self, kind: WorkKind) -> Option<[u64; 2]> {
        self.kinds
            .iter()
            .find(|k| k.kind == kind)
            .and_then(|k| k.left_seconds)
    }
}

/// The estimate of one kind from its samples.
fn kind_left(m: &Measured, samples: &[Sample], now: Instant) -> KindLeft {
    let unknown = m.pending.is_nan();
    let pending = if unknown { 0. } else { m.pending.max(0.) };
    let mut left = KindLeft {
        kind: m.kind,
        pending: pending.round() as u64,
        unit: m.kind.unit().to_owned(),
        estimated: m.estimated,
        at_least: m.at_least,
        per_second: None,
        rate_seconds: None,
        left_seconds: None,
        words: String::new(),
    };
    let what = m.kind.words();
    let more = if m.at_least { "more than " } else { "" };
    let amount = if m.estimated {
        format!("an estimated {} {}", thousands(left.pending), left.unit)
    } else {
        format!("{more}{} {}", thousands(left.pending), left.unit)
    };
    let counted = if let (WorkKind::Parsing, Some(files)) = (m.kind, m.pending_files) {
        let unit = if files == 1 { "file" } else { "files" };
        let files = format!("{} {unit}", thousands(files));
        if unknown {
            files
        } else {
            format!("{amount} in {files}")
        }
    } else {
        amount
    };
    if unknown {
        left.words = format!(
            "not enough parsed yet to say how many {} are left for {what} ({counted})",
            left.unit
        );
        return left;
    }
    if m.at_least {
        left.words = format!("no rate measured for {what} ({counted})");
        return left;
    }
    left.words = match rates(samples, now, m.kind == WorkKind::ParsingHooks) {
        Rates::NotEnough => format!("not enough yet to say how long {what} will take ({counted})"),
        Rates::Stalled(seconds) => {
            let span = minutes(seconds.max(60.) as u64);
            match m.kind {
                WorkKind::SessionDetails => {
                    format!("no {what} computed for {span} ({counted})")
                }
                WorkKind::Search => {
                    format!("the queue for {what} has not shrunk for {span} ({counted})")
                }
                WorkKind::Parsing => format!("no messages written for {span} ({counted})"),
                WorkKind::ParsingHooks => {
                    format!(
                        "the count of read hook event files has not risen for {span} ({counted})"
                    )
                }
                _ => format!("no progress on {what} for {span} ({counted})"),
            }
        }
        Rates::Measured {
            overall,
            bounds,
            seconds,
        } => {
            left.per_second = Some(overall);
            left.rate_seconds = Some(seconds);
            let rate = rate_number(overall);
            if let Some([fastest, slowest]) = bounds {
                let range = [
                    (pending / fastest).ceil() as u64,
                    (pending / slowest).ceil() as u64,
                ];
                left.left_seconds = Some(range);
                let words = range_words(range);
                format!("{words} for {what} ({counted}, {rate}/s)")
            } else {
                format!(
                    "waiting for sustained drain to estimate {what} ({counted}, {rate}/s observed)"
                )
            }
        }
    };
    left
}

/// The rates over the window.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Rates {
    NotEnough,
    /// No net progress over the window, for this many seconds.
    Stalled(f64),
    Measured {
        overall: f64,
        bounds: Option<[f64; 2]>,
        seconds: f64,
    },
}

/// Work done per second and, when each third supports it, drain-rate bounds.
/// Carry the last sample to `now` for the rate calculation. Only actual
/// samples can establish progress in a third.
fn rates(samples: &[Sample], now: Instant, hook_files: bool) -> Rates {
    let points: Vec<_> = samples
        .iter()
        .filter(|s| now.saturating_duration_since(s.at) <= WINDOW)
        .map(|s| (-now.saturating_duration_since(s.at).as_secs_f64(), s))
        .collect();
    let (Some(&(first, oldest)), Some(&(_, newest))) = (points.first(), points.last()) else {
        return Rates::NotEnough;
    };
    let seconds = -first;
    if seconds < ENOUGH.as_secs_f64() || points.len() < ENOUGH_SAMPLES {
        return Rates::NotEnough;
    }
    let overall = (newest.done - oldest.done) / seconds;
    if overall <= 0. {
        return Rates::Stalled(seconds);
    }
    let drained = |start: &Sample, end: &Sample| match (start.pending_files, end.pending_files) {
        (Some(start), Some(end)) => end < start,
        _ => true,
    };
    let work = |s: &Sample| {
        if hook_files {
            -(s.pending_files
                .expect("hook measurements count pending files") as f64)
        } else {
            s.done
        }
    };
    // Work at a third boundary, by straight lines between samples.
    let at = |t: f64| -> f64 {
        let mut before = points[0];
        for &point in &points {
            if point.0 >= t {
                if point.0 == before.0 {
                    return work(point.1);
                }
                let share = (t - before.0) / (point.0 - before.0);
                return work(before.1) + share * (work(point.1) - work(before.1));
            }
            before = point;
        }
        work(before.1)
    };
    let third = seconds / 3.;
    let bounds = drained(oldest, newest)
        .then(|| {
            (0..3).try_fold([0_f64, f64::INFINITY], |[fastest, slowest], n| {
                let from = first + third * f64::from(n);
                let through = if n == 2 {
                    0.
                } else {
                    first + third * f64::from(n + 1)
                };
                let mut within = points.iter().filter(|(t, _)| (from..=through).contains(t));
                let ((_, start), (_, end)) = within.next().zip(within.next_back())?;
                let rate = (at(through) - at(from)) / third;
                (end.done > start.done && drained(start, end) && rate > 0.)
                    .then_some([fastest.max(rate), slowest.min(rate)])
            })
        })
        .flatten();
    Rates::Measured {
        overall,
        bounds,
        seconds,
    }
}

/// `about 12 min`, `12 to 18 min`, followed by `left`.
fn range_words([soonest, latest]: [u64; 2]) -> String {
    let (s, l) = (minutes(soonest), minutes(latest));
    if s == l {
        format!("about {s} left")
    } else {
        format!("about {} to {l} left", s.trim_end_matches(" min"))
    }
}

fn rate_number(rate: f64) -> String {
    if rate >= 1000. {
        thousands(rate.round() as u64)
    } else if rate >= 10. {
        format!("{rate:.0}")
    } else {
        format!("{rate:.1}")
    }
}

/// What a snapshot measures of each kind. Reading's pending messages are
/// estimated from the stored bytes not read yet and the messages written
/// per byte read in this run (from the first sample on); before any file is
/// read in this run, from the archive's messages per byte read. `summaries`
/// is the sessions waiting for their summaries and those this process has
/// applied.
pub(crate) fn measure(
    files: Option<&polylogue_store::read::FileCounts>,
    archive_messages: Option<u64>,
    messages_written: u64,
    summaries: Option<(u64, u64)>,
    search_pending: Option<(u64, bool)>,
    work: &[polylogue_store::activity::Stage],
    previous: Option<&Samples>,
) -> Vec<Measured> {
    use polylogue_store::read::FileState;
    let mut measured = Vec::new();
    if let Some(files) = files.filter(|files| !files.from_previous_run) {
        let (mut read_bytes, mut files_pending, mut bytes_pending) = (0_u64, 0_u64, 0_u64);
        let (mut hooks_read, mut hooks_pending) = (0_u64, 0_u64);
        for count in &files.counts {
            let hook = count.origin == hook_spool::ORIGIN;
            match count.state {
                FileState::Read if hook => hooks_read += count.count,
                FileState::Read => read_bytes += count.bytes,
                FileState::NotRead | FileState::ReadAgain | FileState::NewLines if hook => {
                    hooks_pending += count.count;
                }
                FileState::NotRead | FileState::ReadAgain | FileState::NewLines => {
                    files_pending += count.count;
                    bytes_pending += count.bytes;
                }
                _ => {}
            }
        }
        if files_pending > 0 {
            let run =
                previous
                    .and_then(|samples| samples.parsing_start)
                    .and_then(|(messages, read)| {
                        let (messages, read) = (
                            messages_written.saturating_sub(messages),
                            read_bytes.saturating_sub(read),
                        );
                        (messages > 0 && read > 0).then(|| messages as f64 / read as f64)
                    });
            let archive = archive_messages
                .filter(|n| *n > 0 && read_bytes > 0)
                .map(|n| n as f64 / read_bytes as f64);
            let ratio = run.or(archive);
            measured.push(Measured {
                kind: WorkKind::Parsing,
                done: messages_written as f64,
                // With no file read to judge their messages by, the count
                // is unknown, and so is the time.
                pending: ratio
                    .filter(|_| bytes_pending > 0)
                    .map_or(f64::NAN, |ratio| ratio * bytes_pending as f64),
                estimated: true,
                at_least: false,
                pending_files: Some(files_pending),
                read_bytes,
            });
        }
        if hooks_pending > 0 {
            measured.push(Measured {
                kind: WorkKind::ParsingHooks,
                done: hooks_read as f64,
                pending: hooks_pending as f64,
                estimated: false,
                at_least: false,
                pending_files: Some(hooks_pending),
                read_bytes: 0,
            });
        }
    }
    // Summaries applied, not the net change of the queue: a session still
    // being written is marked again as soon as it is summarized, so a queue
    // refilled as fast as it drains still shows the work done.
    if let Some((sessions, finished)) = summaries.filter(|(n, _)| *n > 0) {
        measured.push(Measured {
            kind: WorkKind::SessionDetails,
            done: finished as f64,
            pending: sessions as f64,
            estimated: false,
            at_least: false,
            pending_files: None,
            read_bytes: 0,
        });
    }
    // The difference between two samples is net drain, including arrivals.
    if let Some((texts, at_least)) = search_pending.filter(|(n, _)| *n > 0) {
        measured.push(Measured {
            kind: WorkKind::Search,
            done: -(texts as f64),
            pending: texts as f64,
            estimated: false,
            at_least,
            pending_files: None,
            read_bytes: 0,
        });
    }
    let recompute = [
        stages::SESSIONS_AGAIN,
        stages::LIVE_STATES,
        stages::CAPTURE_FACTS,
    ];
    if let Some(stage) = work.iter().find(|stage| {
        stage.ended.is_none()
            && (recompute.contains(&stage.name.as_str())
                || stage.name.starts_with("recomputing the "))
    }) && let Some(total) = stage.total
        && total > stage.done
    {
        measured.push(Measured {
            kind: WorkKind::Recompute,
            done: stage.done as f64,
            pending: (total - stage.done) as f64,
            estimated: false,
            at_least: false,
            pending_files: None,
            read_bytes: 0,
        });
    }
    measured
}

#[cfg(test)]
#[path = "time_left/tests.rs"]
mod tests;
