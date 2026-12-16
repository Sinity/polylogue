//! Where things stand, in words: what the daemon is doing or what most
//! needs attention. Composed here from the finished status reply, so the
//! start screen, `status --line`, the web's Home and the service manager's
//! status line say the same thing and none composes its own.
use crate::protocol::status::{Answer, Headline, HeadlineState};
use command_surface::Outcome;
use polylogue_model::missing::{Missing, MissingKind, stages, time_left};

/// `status`'s missing work as a reply says it: folded across origins, and
/// into the fill's one item while the index is filled from empty. The
/// reply's typed `missing` keeps the items by origin.
pub(super) fn said_missing(status: &Answer) -> Vec<Missing> {
    let filling =
        filling(status).then(|| crate::daemon::service::state::walk_reached(&status.work));
    polylogue_model::missing::folded(status.missing.clone(), filling)
}

/// Whether the headline says the daemon is up to date: caught up, or
/// caught up but for commits made since a snapshot read moments ago, as
/// live sessions keep making.
fn up_to_date(status: &Answer) -> bool {
    status.caught_up || status.caught_up_recently
}

/// Whether the index is being filled from empty, as `status` shows it:
/// the index records why it started empty until the fill ends. The record
/// is removed without a commit status follows, so a snapshot read before
/// can still hold it; a status up to date has no fill running.
fn filling(status: &Answer) -> bool {
    !up_to_date(status)
        && status
            .store
            .as_ref()
            .is_some_and(|store| store.index_start.is_some())
}

/// The headline of a reply before its reasons are known; [`set`] replaces
/// it before the reply leaves.
pub(super) fn unset() -> Headline {
    Headline {
        state: HeadlineState::NotReadYet,
        words: String::new(),
        problems: Vec::new(),
        line: String::new(),
    }
}

/// Gives the finished reply its headline: from its degraded reasons and
/// its notes, so that whatever was added to either is counted.
pub(super) fn set(answer: &mut command_surface::Answer<Answer>, now_ms: i64) {
    let notes = answer.envelope.notes.clone();
    let (status, reasons) = match &mut answer.outcome {
        Outcome::Ok(status) | Outcome::Empty(status) => (status, Vec::new()),
        Outcome::Degraded { value, missing } => (value, missing.clone()),
        Outcome::Error(_) | Outcome::ErrorAfter { .. } => return,
    };
    status.headline = of(status, reasons.into_iter().chain(notes), now_ms);
}

/// The headline of `status`, whose degraded reasons and notes are
/// `reasons`. The unfinished work among them is said by `missing` with its
/// progress, and a reply without figures says so itself; what is left is
/// what needs attention.
pub(crate) fn of(
    status: &Answer,
    reasons: impl IntoIterator<Item = String>,
    now_ms: i64,
) -> Headline {
    let said: Vec<String> = status
        .missing
        .iter()
        .chain(&said_missing(status))
        .map(Missing::sentence)
        .collect();
    let figures = status.figures_from.words();
    let problems: Vec<String> = reasons
        .into_iter()
        .filter(|problem| !said.contains(problem) && Some(problem.as_str()) != figures)
        .collect();
    let (state, words) = state(status, &problems, now_ms);
    let mut headline = Headline {
        state,
        words,
        problems,
        line: String::new(),
    };
    headline.line = line(status, headline.in_a_line(), now_ms);
    headline
}

fn state(status: &Answer, problems: &[String], now_ms: i64) -> (HeadlineState, String) {
    if let Some(words) = status.figures_from.words() {
        return (HeadlineState::NotReadYet, words.to_owned());
    }
    // A rebuild leads, then the first problem; a problem that stands
    // until someone changes the machine or the stored data leads both.
    if let Some(rebuilding) = rebuilding_words(status, now_ms) {
        let hands = needs_hands(status);
        return match (
            problems.iter().find(|problem| hands.contains(problem)),
            problems.first(),
        ) {
            (Some(first), _) => (HeadlineState::Problem, format!("{first} · {rebuilding}")),
            (None, Some(first)) => (HeadlineState::Problem, format!("{rebuilding} · {first}")),
            (None, None) => (HeadlineState::Working, rebuilding),
        };
    }
    if let Some(first) = problems.first() {
        return (HeadlineState::Problem, first.clone());
    }
    let gaps: Vec<&Missing> = status.missing.iter().filter(|m| !m.is_note()).collect();
    if !gaps.is_empty() {
        let mut words = working_words(status, &gaps);
        // Status's own estimate, the longest kind since they run at
        // once; without one, the longest stage.
        match &status.time_left {
            Some(left) => words.push_str(&format!(
                " · {}",
                if left.left_seconds.is_some() {
                    left.words.as_str()
                } else {
                    "not enough yet to say how long"
                }
            )),
            None => {
                if let Some(latest) = gaps.iter().try_fold([0, 0], |[soonest, latest], gap| {
                    gap.left_seconds
                        .map(|[s, l]| [soonest.max(s), latest.max(l)])
                }) {
                    words.push_str(&format!(" · {}", time_left(latest)));
                }
            }
        }
        return (HeadlineState::Working, words);
    }
    if !up_to_date(status) {
        return (
            HeadlineState::Working,
            if status
                .work
                .iter()
                .any(|stage| stage.name == stages::IMPORT && stage.ended.is_none())
            {
                "importing files"
            } else {
                "checking for new files"
            }
            .into(),
        );
    }
    (HeadlineState::UpToDate, "up to date".into())
}

/// The problems, as `status` words them, that stand until someone changes
/// the machine (permissions, a full disk, an unreadable folder) or the
/// stored data: these lead even a rebuild.
fn needs_hands(status: &Answer) -> Vec<String> {
    use polylogue_model::Cause;
    let report = &status.loop_status.last_report;
    report
        .errors
        .iter()
        .filter(|failure| matches!(failure.cause, Cause::Environment | Cause::StoredData))
        .map(ToString::to_string)
        .chain(
            report
                .unreadable_roots
                .iter()
                .map(|path| format!("{}: cannot be read", path.display())),
        )
        .collect()
}

/// While the index is being filled from empty (a new archive, or one this
/// version rebuilds): how far it is and the time parsing has left
/// (docs/operations.md, What it shows). How far is counted in messages
/// once parsing has an estimate of those pending, the total being those
/// indexed plus that estimate, so it never falls below what is indexed;
/// before that in files, once this run has counted them; before that in
/// messages indexed so far.
///
/// The time left spans two rates: status's own estimate per kind of
/// parsing, from the last five minutes ([`super::super::time_left`]), and
/// the messages indexed over the time the walk has run, which follows a
/// rate that falls as the walk reaches older, slower files. The soonest
/// bound is the sooner of the two and the latest the later.
fn rebuilding_words(status: &Answer, now_ms: i64) -> Option<String> {
    use crate::daemon::service::time_left::WorkKind;
    use polylogue_model::missing::thousands;
    use polylogue_store::index::file::IndexStart;
    if !filling(status) {
        return None;
    }
    let store = status.store.as_ref()?;
    let doing = match store.index_start.as_ref()? {
        IndexStart::NoIndex => "building the index",
        _ => "rebuilding the index",
    };
    let kinds = status
        .time_left
        .as_ref()
        .map_or(&[][..], |left| left.kinds.as_slice());
    let files_left: u64 = status
        .missing
        .iter()
        .filter(|m| {
            matches!(
                m.kind,
                MissingKind::FilesNotRead | MissingKind::NewLinesNotRead
            )
        })
        .filter_map(|m| m.count)
        .sum();
    let progress = match (
        kinds
            .iter()
            .find(|kind| kind.kind == WorkKind::Parsing && kind.pending > 0 && !kind.at_least),
        status
            .files
            .as_ref()
            .filter(|files| !files.from_previous_run),
    ) {
        (Some(parsing), _) => {
            let total = store.messages + parsing.pending;
            format!(
                "{} of about {} messages ({})",
                thousands(store.messages),
                about(total),
                share(store.messages, total)
            )
        }
        (None, Some(files)) if files_left > 0 => {
            let parsed = files.total(polylogue_store::read::FileState::Read);
            format!(
                "{} of {} files parsed",
                thousands(parsed),
                thousands(parsed + files_left)
            )
        }
        _ => format!("{} messages so far", thousands(store.messages)),
    };
    let recent = kinds
        .iter()
        .filter(|kind| matches!(kind.kind, WorkKind::Parsing | WorkKind::ParsingHooks))
        .try_fold(None, |longest: Option<[u64; 2]>, kind| {
            let [soonest, latest] = kind.left_seconds?;
            Some(Some(longest.map_or([soonest, latest], |[s, l]| {
                [s.max(soonest), l.max(latest)]
            })))
        })
        .flatten();
    let whole = kinds
        .iter()
        .find(|kind| kind.kind == WorkKind::Parsing && !kind.at_least)
        .zip(walk_started(&status.work))
        .and_then(|(parsing, started)| {
            let seconds = (now_ms - started.unix_ms()) as f64 / 1000.0;
            (seconds >= WHOLE_RATE_AFTER && store.messages > 0)
                .then(|| (parsing.pending as f64 / (store.messages as f64 / seconds)).ceil() as u64)
        });
    let left = match (recent, whole) {
        (Some([soonest, latest]), Some(whole)) => Some([soonest.min(whole), latest.max(whole)]),
        (Some(recent), None) => Some(recent),
        (None, Some(whole)) => Some([whole, whole]),
        (None, None) => None,
    };
    Some(format!(
        "{doing}: {progress} · {}",
        left.map_or_else(|| "not enough yet to say how long".to_owned(), time_left)
    ))
}

/// Less time than this since the walk began gives no rate over it.
const WHOLE_RATE_AFTER: f64 = 60.0;

/// When the running newest-first parse walk began.
fn walk_started(stages: &[polylogue_store::activity::Stage]) -> Option<polylogue_model::Timestamp> {
    stages.iter().find_map(|stage| {
        if stage.name == stages::PARSING && stage.ended.is_none() && stage.unit.is_some() {
            stage.started
        } else {
            walk_started(&stage.children)
        }
    })
}

/// A large count rounded up for "about", so it is never below the count
/// it stands for: `16.5 million`, `841,000`.
fn about(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1} million", n.div_ceil(100_000) as f64 / 10.0)
    } else if n >= 10_000 {
        polylogue_model::missing::thousands(n.div_ceil(1_000) * 1_000)
    } else {
        polylogue_model::missing::thousands(n)
    }
}

/// `done` of `total` as a share rounded down, below 100% while anything
/// is left: `0.5%`, `37%`, `99%`.
fn share(done: u64, total: u64) -> String {
    let permille = (done.saturating_mul(1000) / total.max(1)).min(999);
    if permille < 100 {
        format!("{}.{}%", permille / 10, permille % 10)
    } else {
        format!("{}%", permille / 10)
    }
}

/// What the missing work is, as the headline says it.
fn working_words(status: &Answer, gaps: &[&Missing]) -> String {
    let only = |kind| gaps.iter().all(|m| m.kind == kind);
    if only(MissingKind::SearchText) {
        let count = gaps.iter().filter_map(|m| m.count).sum::<u64>();
        let more = if gaps.iter().any(|m| m.at_least) {
            "more than "
        } else {
            ""
        };
        return format!(
            "search is filling: {more}{} texts not searchable yet",
            polylogue_render::count_words(count)
        );
    }
    // A recompute after an upgrade carries its reason on its stage.
    if let Some(stage) = status
        .work
        .iter()
        .find(|stage| stage.reason.is_some() && stage.ended.is_none())
    {
        return format!("{} after the upgrade", stage.name);
    }
    "catching up".into()
}

/// The one-line form: `first`, the running and waiting counts, and each
/// measured subscription window, grouped by tool. A window not measured is
/// left out; the reply's `quota` says why.
fn line(status: &Answer, first: String, now_ms: i64) -> String {
    use polylogue_store::measure::quota::CurrentUse;
    let mut parts = vec![first];
    if let Some(running) = &status.running {
        parts.push(running.line(now_ms));
    }
    let mut tools: Vec<(&str, Vec<String>)> = Vec::new();
    for window in &status.quota {
        let CurrentUse::Measured { used_percent, .. } = window.state else {
            continue;
        };
        let used = format!("{} {used_percent:.0}%", window_name(window.window_minutes));
        match tools.iter_mut().find(|(tool, _)| *tool == window.tool) {
            Some((_, windows)) => windows.push(used),
            None => tools.push((&window.tool, vec![used])),
        }
    }
    parts.extend(
        tools
            .into_iter()
            .map(|(tool, windows)| format!("{tool} {}", windows.join(" "))),
    );
    parts.retain(|part| !part.is_empty());
    parts.join(" · ")
}

/// A window's length as a status bar names it: `5h`, `7d`, `90m`.
fn window_name(minutes: i64) -> String {
    if minutes > 0 && minutes % (24 * 60) == 0 {
        format!("{}d", minutes / (24 * 60))
    } else if minutes > 0 && minutes % 60 == 0 {
        format!("{}h", minutes / 60)
    } else {
        format!("{minutes}m")
    }
}

#[cfg(test)]
mod tests;
