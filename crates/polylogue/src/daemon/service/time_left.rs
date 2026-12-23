//! How long the work status counts as pending will take.
//!
//! Each kind of pending work is measured in the unit it is paid in: parsing
//! conversation files by messages written, parsing hook events by files,
//! session details by sessions, search by texts, a table group's recompute
//! by its own stage's rows. What each status snapshot (read after commits)
//! counted is a sample, and [`Pace`] judges the rate and the time left.
//! The count of hook event files and of search texts is the queue itself,
//! so its rate is the net drain, arrivals included.
//!
//! For conversation files not read yet only their stored bytes are known.
//! Their messages are estimated from this run's messages per stored byte
//! read (or from the archive's ratio before this run has read any). Parsing
//! slows as it reaches older files, so once it has run longer than the
//! measured window its rate over the whole run bounds the time left too.
//!
//! The kinds run at once (reading files makes more session details and
//! search texts), so the estimate for queued work is the longest of them,
//! soonest bound against soonest and latest against latest; when any kind
//! still pending has no number, neither does the whole.
use polylogue_model::missing::{minutes, stages, thousands, time_left};
use polylogue_sources::hook_spool;
use polylogue_store::activity::pace::{Count, ESTIMATE_AFTER, Pace, RATE_OVER};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::Instant;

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

impl Measured {
    /// `pending` counted units left, with `done` done.
    fn counted(kind: WorkKind, done: f64, pending: u64) -> Self {
        Self {
            kind,
            done,
            pending: pending as f64,
            estimated: false,
            at_least: false,
            pending_files: None,
            read_bytes: 0,
        }
    }

    fn count(&self) -> Count {
        Count {
            done: self.done,
            queue: self.pending_files,
        }
    }
}

/// The samples of every kind, kept in daemon memory.
#[derive(Default)]
pub(crate) struct Samples {
    /// Each kind's latest measurement, and its samples.
    kinds: BTreeMap<WorkKind, (Measured, Pace)>,
    /// When the parsing under way was first measured, and the messages
    /// written and bytes read by then.
    parsing_start: Option<(Instant, u64, u64)>,
}

impl Samples {
    /// Records what one snapshot measured; a kind with nothing pending and
    /// not measured again is dropped.
    pub(crate) fn record(&mut self, at: Instant, measured: Vec<Measured>) {
        let mut before = std::mem::take(&mut self.kinds);
        for m in measured {
            // A capped queue cannot tell how quickly it drained.
            let mut pace = before
                .remove(&m.kind)
                .filter(|_| !m.at_least)
                .map_or_else(Pace::default, |(_, pace)| pace);
            if !m.at_least {
                pace.record(at, m.count());
            }
            if m.kind == WorkKind::Parsing {
                self.parsing_start
                    .get_or_insert((at, m.done as u64, m.read_bytes));
            }
            self.kinds.insert(m.kind, (m, pace));
        }
        if !self.kinds.contains_key(&WorkKind::Parsing) {
            self.parsing_start = None;
        }
    }

    /// The time left of each kind with work pending, and overall, at `now`.
    pub(crate) fn time_left(&self, now: Instant) -> TimeLeft {
        let kinds = self
            .kinds
            .values()
            // A NaN count is pending work whose size is not known yet.
            .filter(|(m, _)| m.pending > 0. || m.pending.is_nan())
            .map(|(m, pace)| {
                let whole_run = self
                    .parsing_start
                    .filter(|_| m.kind == WorkKind::Parsing)
                    .map(|(at, messages, _)| {
                        (now.saturating_duration_since(at), m.done - messages as f64)
                    })
                    .filter(|(run, _)| *run > RATE_OVER)
                    .map(|(run, messages)| messages / run.as_secs_f64());
                kind_left(m, pace, whole_run, now)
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
            (Some(left), false) => format!("{} for queued work", time_left(*left)),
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

/// The estimate of one kind from its samples and, where it is known, its
/// rate over more than their window.
fn kind_left(m: &Measured, pace: &Pace, whole_run: Option<f64>, now: Instant) -> KindLeft {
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
    let rate = pace
        .rate(now, m.count())
        .filter(|rate| rate.seconds >= ESTIMATE_AFTER.as_secs_f64());
    let Some(rate) = rate else {
        left.words = format!("not enough yet to say how long {what} will take ({counted})");
        return left;
    };
    if rate.per_second <= 0. {
        let span = minutes(rate.seconds as u64);
        left.words = match m.kind {
            WorkKind::SessionDetails => format!("no {what} computed for {span} ({counted})"),
            WorkKind::Search | WorkKind::ParsingHooks => {
                format!("the queue for {what} has not shrunk for {span} ({counted})")
            }
            WorkKind::Parsing => format!("no messages written for {span} ({counted})"),
            WorkKind::Recompute => format!("no progress on {what} for {span} ({counted})"),
        };
        return left;
    }
    left.per_second = Some(rate.per_second);
    left.rate_seconds = Some(rate.seconds);
    left.left_seconds = rate.time_left(pending, whole_run);
    let per_second = rate_number(rate.per_second);
    left.words = match left.left_seconds {
        Some(range) => format!(
            "{} for {what} ({counted}, {per_second}/s)",
            time_left(range)
        ),
        None => format!(
            "waiting for sustained drain to estimate {what} ({counted}, {per_second}/s observed)"
        ),
    };
    left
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
        let mut hooks_pending = 0_u64;
        for count in &files.counts {
            let hook = count.origin == hook_spool::ORIGIN;
            match count.state {
                FileState::Read if hook => {}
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
            let run = previous.and_then(|samples| samples.parsing_start).and_then(
                |(_, messages, read)| {
                    let (messages, read) = (
                        messages_written.saturating_sub(messages),
                        read_bytes.saturating_sub(read),
                    );
                    (messages > 0 && read > 0).then(|| messages as f64 / read as f64)
                },
            );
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
            let drained = -(hooks_pending as f64);
            measured.push(Measured::counted(
                WorkKind::ParsingHooks,
                drained,
                hooks_pending,
            ));
        }
    }
    // Summaries applied, not the net change of the queue: a session still
    // being written is marked again as soon as it is summarized, so a queue
    // refilled as fast as it drains still shows the work done.
    if let Some((sessions, finished)) = summaries.filter(|(n, _)| *n > 0) {
        measured.push(Measured::counted(
            WorkKind::SessionDetails,
            finished as f64,
            sessions,
        ));
    }
    if let Some((texts, at_least)) = search_pending.filter(|(n, _)| *n > 0) {
        measured.push(Measured {
            at_least,
            ..Measured::counted(WorkKind::Search, -(texts as f64), texts)
        });
    }
    let recompute = [stages::LIVE_STATES, stages::CAPTURE_FACTS];
    if let Some(stage) = work.iter().find(|stage| {
        stage.ended.is_none()
            && (recompute.contains(&stage.name.as_str())
                || stage.name.starts_with("recomputing the "))
    }) && let Some(total) = stage.total
        && total > stage.done
    {
        measured.push(Measured::counted(
            WorkKind::Recompute,
            stage.done as f64,
            total - stage.done,
        ));
    }
    measured
}

#[cfg(test)]
#[path = "time_left/tests.rs"]
mod tests;
