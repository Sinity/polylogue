//! Where things stand, in words: what the daemon is doing or what most
//! needs attention. Composed here from the finished status reply, so the
//! start screen, `status --line`, the web's Home and the service manager's
//! status line say the same thing and none composes its own.
use crate::protocol::status::{Answer, Headline, HeadlineState};
#[cfg(test)]
use command_surface::Outcome;
use polylogue_model::missing::{Missing, MissingKind, stages, time_left};
use polylogue_model::{Cause, Failure};
use polylogue_store::activity::Stage;
use std::path::Path;

const NO_TIME: &str = "not enough yet to say how long";

/// The time left of all of `rows`, which run at once: the longest, soonest
/// bound against soonest and latest against latest. None when one of them has
/// none.
fn longest<'a>(mut rows: impl Iterator<Item = &'a Stage>) -> Option<[u64; 2]> {
    rows.try_fold([0, 0], |[soonest, latest], row| {
        row.left_seconds
            .map(|[s, l]| [soonest.max(s), latest.max(l)])
    })
}

/// The headline of a reply before its reasons are known; [`resolve`] replaces
/// it before the reply leaves.
pub(super) fn unset() -> Headline {
    Headline {
        state: HeadlineState::NotReadYet,
        words: String::new(),
        problems: Vec::new(),
        line: String::new(),
    }
}

/// Keep the observation until its place in the verdict is known. A report
/// already owns the failure's subject, cause, code and diagnostic.
enum Problem<'a> {
    Diagnostic(String),
    Reported(&'a Failure),
    Unreadable(&'a Path),
}

impl Problem<'_> {
    fn blocks_rebuild(&self) -> bool {
        match self {
            Self::Reported(failure) => {
                matches!(failure.cause, Cause::Environment | Cause::StoredData)
            }
            Self::Unreadable(_) => true,
            Self::Diagnostic(_) => false,
        }
    }

    fn words(self) -> String {
        match self {
            Self::Diagnostic(words) => words,
            Self::Reported(failure) => failure.to_string(),
            Self::Unreadable(path) => format!("{}: cannot be read", path.display()),
        }
    }
}

/// File counts normally lead the runtime faults, followed by diagnostics
/// from the rest of the snapshot. Only actionable failures lead a rebuild.
pub(super) fn resolve(
    status: &Answer,
    first: Vec<String>,
    other: Vec<String>,
    now_ms: i64,
) -> Headline {
    let report = &status.loop_status.last_report;
    let mut keys = std::collections::BTreeSet::new();
    let mut blocked = std::collections::BTreeSet::new();
    let mut issues = first
        .into_iter()
        .map(Problem::Diagnostic)
        .collect::<Vec<_>>();
    for failure in &report.errors {
        if keys.insert(failure.key()) {
            let issue = Problem::Reported(failure);
            if issue.blocks_rebuild() {
                blocked.insert(failure.subject.as_str());
            }
            issues.push(issue);
        }
    }
    for path in &report.unreadable_roots {
        // A named fault already explains this root. Never infer that a
        // different descendant or an undecodable path is the same subject.
        if let Some(name) = path.to_str()
            && (blocked.contains(name)
                || blocked.contains(polylogue_engine::source_root_subject(path).as_str()))
        {
            continue;
        }
        issues.push(Problem::Unreadable(path));
    }
    issues.extend(other.into_iter().map(Problem::Diagnostic));
    let rebuilding = match (&status.figures_from, &status.loop_status.capture_stalled) {
        (crate::protocol::status::FiguresFrom::Snapshot { .. }, None) => rebuilding_words(status),
        _ => None,
    };
    let blocker = rebuilding
        .as_ref()
        .and_then(|_| issues.iter().position(Problem::blocks_rebuild));
    if let Some(at) = blocker {
        issues[..=at].rotate_right(1);
    }
    let problems = status
        .loop_status
        .capture_stalled
        .as_ref()
        .map(|stall| capture_stalled(stall, now_ms))
        .into_iter()
        .chain(issues.into_iter().map(Problem::words))
        .collect::<Vec<_>>();
    project(status, problems, rebuilding, blocker.is_some(), now_ms)
}

fn project(
    status: &Answer,
    problems: Vec<String>,
    rebuilding: Option<String>,
    blocker: bool,
    now_ms: i64,
) -> Headline {
    let (state, mut words) = state(status, &problems, rebuilding, blocker);
    // Beside whatever else is said, on every client.
    if status.writes_held.is_some() {
        words.push_str(" · authored writes held");
    }
    let mut headline = Headline {
        state,
        words,
        problems,
        line: String::new(),
    };
    headline.line = line(status, headline.in_a_line(), now_ms);
    headline
}

/// Verification runs after status. Its findings follow the existing
/// verdict, without reconstructing the earlier observations from prose.
pub(super) fn verified(status: &mut Answer, additional: &[String], now_ms: i64) {
    if additional.is_empty() {
        return;
    }
    if status.headline.state == HeadlineState::Problem
        || status.headline.state == HeadlineState::NotReadYet
    {
        status.headline.problems.extend_from_slice(additional);
        status.headline.line = line(status, status.headline.in_a_line(), now_ms);
    } else {
        status.headline = project(
            status,
            additional.to_vec(),
            rebuilding_words(status),
            false,
            now_ms,
        );
    }
}

#[cfg(test)]
pub(crate) fn of(
    status: &Answer,
    first: impl IntoIterator<Item = String>,
    now_ms: i64,
) -> Headline {
    resolve(status, first.into_iter().collect(), Vec::new(), now_ms)
}

/// Capture that stands still, with how long it has.
fn capture_stalled(stall: &polylogue_engine::CaptureStall, now_ms: i64) -> String {
    use polylogue_model::missing::{minutes, thousands};
    let waited = now_ms.saturating_sub(stall.since.unix_ms()).max(0) as u64 / 1000;
    let files = if stall.files == 1 {
        "1 file has".to_owned()
    } else {
        format!("{} files have", thousands(stall.files))
    };
    format!(
        "capture stalled since {} ({}): {files} grown and nothing of it is stored; the longest is {}",
        stall.since,
        minutes(waited),
        stall.path.display()
    )
}

fn state(
    status: &Answer,
    problems: &[String],
    rebuilding: Option<String>,
    blocker: bool,
) -> (HeadlineState, String) {
    // Every other figure is older than the stall: it is said before them.
    if status.loop_status.capture_stalled.is_some()
        && let Some(first) = problems.first()
    {
        return (HeadlineState::Problem, first.clone());
    }
    if let Some(words) = status.figures_from.words() {
        return (HeadlineState::NotReadYet, words.to_owned());
    }
    // A rebuild leads, then the first problem; a problem that stands
    // until someone changes the machine or the stored data leads both.
    if let Some(rebuilding) = rebuilding {
        return match problems.first() {
            Some(first) if blocker => (HeadlineState::Problem, format!("{first} · {rebuilding}")),
            Some(first) => (HeadlineState::Problem, format!("{rebuilding} · {first}")),
            None => (HeadlineState::Working, rebuilding),
        };
    }
    if let Some(first) = problems.first() {
        return (HeadlineState::Problem, first.clone());
    }
    let gaps: Vec<&Missing> = status.missing().collect();
    if !gaps.is_empty() {
        let lacking = status.work.iter().filter(|row| !row.missing.is_empty());
        let left = longest(lacking).map_or_else(|| NO_TIME.to_owned(), time_left);
        return (
            HeadlineState::Working,
            format!("{} · {left}", working_words(status, &gaps)),
        );
    }
    if !status.caught_up {
        return (
            HeadlineState::Working,
            if super::at_rest(&status.loop_status) {
                "refreshing archive counts"
            } else if status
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

/// While the index is being filled from empty (a new archive, or one this
/// version rebuilds): how far it is and the time parsing has left
/// (docs/operations.md, What it shows). Use the same observation window
/// as the parsing row. Writer work includes repeated and rolled-back work.
fn rebuilding_words(status: &Answer) -> Option<String> {
    use polylogue_model::missing::thousands;
    use polylogue_store::index::file::IndexStart;
    // The serving index stands at the recent sessions meanwhile.
    if let Some(second) = &status.loop_status.second_index {
        let left = second.left_seconds.map_or_else(
            || NO_TIME.to_owned(),
            |left| format!("about {} left", polylogue_model::missing::minutes(left)),
        );
        return Some(format!(
            "building the full index beside the serving one: {} of the stored bytes parsed · {left}",
            share(second.parsed_bytes, second.stored_bytes)
        ));
    }
    // The record of why the index started empty is removed without a commit
    // status follows: with nothing left to do no fill is running.
    let store = status
        .store
        .as_ref()
        .filter(|_| !super::at_rest(&status.loop_status) || status.missing().next().is_some())?;
    let doing = match store.index_start.as_ref()? {
        IndexStart::NoIndex => "building the index",
        _ => "rebuilding the index",
    };
    let row = |name: &str| {
        let mut rows = status.work.iter();
        rows.find(|row| row.name == name && row.ended.is_none())
    };
    // Counted in messages, not in the files of its stage.
    let parsing = row(stages::PARSING).filter(|row| row.estimated);
    let files_left: u64 = status
        .missing()
        .filter(|m| {
            matches!(
                m.kind,
                MissingKind::IndexBuilding
                    | MissingKind::FilesNotRead
                    | MissingKind::FilesReadAgain
                    | MissingKind::NewLinesNotRead
            )
        })
        .filter_map(|m| m.count)
        .sum();
    let progress = match (
        parsing.and_then(|row| Some((row.done, row.total?))),
        status.files.as_ref().filter(|files| !files.counting),
    ) {
        (Some((done, total)), _) if total > done => {
            format!(
                "{} of about {} messages processed this run ({})",
                thousands(done),
                about(total),
                share(done, total)
            )
        }
        (_, Some(files)) if files_left > 0 => {
            let parsed = files.total(polylogue_store::read::FileState::Read);
            format!(
                "{} of {} files parsed",
                thousands(parsed),
                thousands(parsed + files_left)
            )
        }
        _ => store.totals.map_or_else(
            || "message counts pending".into(),
            |totals| format!("{} messages so far", thousands(totals.messages)),
        ),
    };
    // A hook queue without an estimate does not hide the conversations'.
    let hooks = row(stages::PARSING_HOOKS).filter(|row| row.left_seconds.is_some());
    let left = parsing
        .or(hooks)
        .and_then(|_| longest(parsing.into_iter().chain(hooks)));
    Some(format!(
        "{doing}: {progress} · {}",
        left.map_or_else(|| NO_TIME.to_owned(), time_left)
    ))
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

/// From this age on a quota reading says when it was taken. A tool at work
/// reports its use with every response, so an older one is of a time
/// before a pause, and the use may have been reset since.
const QUOTA_IS_OLD_MS: u64 = 3_600_000;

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
        let CurrentUse::Measured {
            used_percent,
            measured_at,
            ..
        } = window.state
        else {
            continue;
        };
        let mut used = format!("{} {used_percent:.0}%", window_name(window.window_minutes));
        let age = u64::try_from(now_ms.saturating_sub(measured_at.unix_ms())).unwrap_or(0);
        if age >= QUOTA_IS_OLD_MS {
            let age = polylogue_render::duration(age, polylogue_render::DurationUnit::Minute);
            used.push_str(&format!(" ({age} ago)"));
        }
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
