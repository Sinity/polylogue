//! How long the work status counts as pending will take.
//!
//! Each kind of pending work is measured in the unit it is paid in: parsing
//! conversation files by messages written, parsing hook events by files,
//! session details by sessions, search by texts. What each status snapshot
//! (read after commits) counted is a sample, and [`Pace`] judges the rate and
//! the time left, as it does for a running stage.
//! The count of hook event files and of search texts is the queue itself,
//! so its rate is the net drain, arrivals included.
//!
//! For conversation files not read yet only their stored bytes are known.
//! Their messages are estimated from this run's messages per stored byte
//! read (or from the archive's ratio before this run has read any). Parsing
//! slows as it reaches older files, so once it has run longer than the
//! measured window its rate over the whole run bounds the time left too.
use polylogue_model::Timestamp;
use polylogue_model::missing::stages;
use polylogue_sources::hook_spool;
use polylogue_store::activity::pace::{Count, ESTIMATE_AFTER, Pace, RATE_OVER};
use polylogue_store::activity::{Stage, Unit};
use std::time::Instant;

/// What a snapshot measured of one kind: the pending work, whether it is
/// an estimate or a lower bound, and the work done so far.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Measured {
    /// The stage that does it.
    pub name: &'static str,
    pub unit: Unit,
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
    fn counted(name: &'static str, unit: Unit, done: f64, pending: u64) -> Self {
        Self {
            name,
            unit,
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
pub(crate) struct Samples(Vec<Kind>);

struct Kind {
    latest: Measured,
    pace: Pace,
    /// When it was first measured since it last had nothing pending, and the
    /// work done and bytes read by then.
    since: (Instant, f64, u64),
}

impl Samples {
    /// Records what one snapshot measured; a kind with nothing pending and
    /// not measured again is dropped.
    pub(crate) fn record(&mut self, at: Instant, measured: Vec<Measured>) {
        let mut before = std::mem::take(&mut self.0);
        self.0 = measured
            .into_iter()
            .map(|latest| {
                let known = before
                    .iter()
                    .position(|kind| kind.latest.name == latest.name)
                    .map(|at| before.swap_remove(at));
                let (since, mut pace) = known.map_or_else(
                    || ((at, latest.done, latest.read_bytes), Pace::default()),
                    |kind| (kind.since, kind.pace),
                );
                // A capped queue cannot tell how quickly it drained.
                if latest.at_least {
                    pace = Pace::default();
                } else {
                    pace.record(at, latest.count());
                }
                Kind {
                    latest,
                    pace,
                    since,
                }
            })
            .collect();
    }

    /// Each kind with work pending as a row of status: what was done of it
    /// since it was first measured, its rate and its time left at `now`.
    pub(crate) fn rows(&self, now: Instant, now_ms: i64) -> Vec<Stage> {
        self.0
            .iter()
            // A NaN count is pending work whose size is not known yet.
            .filter(|kind| kind.latest.pending > 0. || kind.latest.pending.is_nan())
            .map(
                |Kind {
                     latest,
                     pace,
                     since,
                 }| {
                    let done = (latest.done - since.1).max(0.);
                    let run = now.saturating_duration_since(since.0);
                    let whole_run = (latest.name == stages::PARSING && run > RATE_OVER)
                        .then(|| done / run.as_secs_f64());
                    let left = Some(latest.pending).filter(|left| !left.is_nan());
                    let rate = pace
                        .rate(now, latest.count())
                        .filter(|rate| rate.seconds >= ESTIMATE_AFTER.as_secs_f64())
                        .filter(|_| !latest.at_least && left.is_some());
                    let stood = rate.filter(|rate| rate.per_second <= 0.);
                    Stage {
                        name: latest.name.to_owned(),
                        unit: Some(latest.unit),
                        done: done as u64,
                        total: left.map(|left| (done + left).round() as u64),
                        estimated: latest.estimated,
                        at_least: latest.at_least,
                        per_second: rate.map(|rate| rate.per_second),
                        rate_seconds: rate.map(|rate| rate.seconds),
                        left_seconds: left
                            .zip(rate)
                            .and_then(|(left, rate)| rate.time_left(left, whole_run)),
                        last_progress: stood.and_then(|rate| {
                            Timestamp::from_unix_ms(now_ms - (rate.seconds * 1000.) as i64)
                        }),
                        ..Stage::default()
                    }
                },
            )
            .collect()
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
    previous: Option<&Samples>,
) -> Vec<Measured> {
    use polylogue_store::read::FileState;
    let mut measured = Vec::new();
    if let Some(files) = files.filter(|files| !files.counting) {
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
            let run = previous
                .and_then(|samples| samples.0.iter().find(|k| k.latest.name == stages::PARSING))
                .and_then(|kind| {
                    let (_, messages, read) = kind.since;
                    let messages = messages_written as f64 - messages;
                    let read = read_bytes.saturating_sub(read);
                    (messages > 0. && read > 0).then(|| messages / read as f64)
                });
            let archive = archive_messages
                .filter(|n| *n > 0 && read_bytes > 0)
                .map(|n| n as f64 / read_bytes as f64);
            let ratio = run.or(archive);
            measured.push(Measured {
                name: stages::PARSING,
                unit: Unit::Messages,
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
                stages::PARSING_HOOKS,
                Unit::Files,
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
            stages::SESSION_DETAILS,
            Unit::Sessions,
            finished as f64,
            sessions,
        ));
    }
    if let Some((texts, at_least)) = search_pending.filter(|(n, _)| *n > 0) {
        measured.push(Measured {
            at_least,
            ..Measured::counted(stages::SEARCH, Unit::Texts, -(texts as f64), texts)
        });
    }
    measured
}

#[cfg(test)]
#[path = "time_left/tests.rs"]
mod tests;
