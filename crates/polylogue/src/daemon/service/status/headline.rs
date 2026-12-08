//! Where things stand, in words: what the daemon is doing or what most
//! needs attention. Composed here from the finished status reply, so the
//! start screen, `status --line`, the web's Home and the service manager's
//! status line say the same thing and none composes its own.
use crate::protocol::status::{Answer, Headline, HeadlineState};
use command_surface::Outcome;
use polylogue_model::missing::{Missing, MissingKind, stages, time_left};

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
    let said: Vec<String> = status.missing.iter().map(Missing::sentence).collect();
    let figures = status.figures_from.words();
    let problems: Vec<String> = reasons
        .into_iter()
        .filter(|problem| !said.contains(problem) && Some(problem.as_str()) != figures)
        .collect();
    let (state, words) = state(status, &problems);
    let mut headline = Headline {
        state,
        words,
        problems,
        line: String::new(),
    };
    headline.line = line(status, headline.in_a_line(), now_ms);
    headline
}

fn state(status: &Answer, problems: &[String]) -> (HeadlineState, String) {
    if let Some(words) = status.figures_from.words() {
        return (HeadlineState::NotReadYet, words.to_owned());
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
    if !status.caught_up {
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

/// What the missing work is, as the headline says it.
fn working_words(status: &Answer, gaps: &[&Missing]) -> String {
    let only = |kind| gaps.iter().all(|m| m.kind == kind);
    if gaps.iter().any(|m| m.kind == MissingKind::IndexBuilding) {
        return "filling a new index from the stored files".into();
    }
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
