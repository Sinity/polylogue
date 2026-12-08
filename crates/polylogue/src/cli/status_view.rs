//! `polylogue status` as text: a headline saying what the daemon is doing
//! or what most needs attention, a line of daemon facts, then sections with
//! their labels in a left column, each left out when it has nothing to say.
//! The order is what to act on first: the work running now, the problems,
//! what can be read, what happened to every stored file, the sources.
//! Color marks the state (green current, yellow working or worth a look, red
//! failed), puts the stage running in bold and dims what is context. The
//! plain style has the same layout without color, with ASCII bars.
use crate::protocol::status::{Answer, Notices, RunningSessions};
use command_surface::TextStyle;
use polylogue_model::missing::{Missing, MissingKind, stages, time_left};
use polylogue_render::short_duration;
use polylogue_render::terminal::escape as clean;
use polylogue_store::activity::{EstimateFrom, Stage, Unit};
use polylogue_store::log::Priority;
use polylogue_store::read::FileState;

/// The label column's width.
const LABEL: usize = 11;
/// The widest a progress bar gets.
const BAR: usize = 30;
/// Log records the view shows; `--log` prints every kept one.
const RECENT: usize = 5;
use crate::protocol::status::PROGRESS_SHOWN_AFTER;
/// Seconds without progress after which a stage's estimate gives way to
/// "no progress for": ten samples' worth.
const ESTIMATE_DROPPED_AFTER: f64 = 100.;
/// Seconds without progress after which a busy thread is stalled
/// (docs/operations.md, the halt state).
const STALLED_AFTER: f64 = polylogue_store::activity::STALLED_AFTER;

/// How the view is drawn.
pub(crate) struct View<'a> {
    pub style: TextStyle,
    /// Columns available; lines longer than this are cut.
    pub width: usize,
    pub now_ms: i64,
    pub zone: &'a jiff::tz::TimeZone,
    /// Print every log record whole instead of cutting them to the width.
    pub whole_log: bool,
    /// `--details`: parser versions, every thread, the loop's phase times.
    pub details: bool,
}

/// The view of `status` with `problems`, the answer's degraded reasons.
pub(crate) fn render(status: &Answer, problems: &[String], view: &View<'_>) -> String {
    let problems = problems_only(status, problems);
    let mut out = String::new();
    for (n, line) in header(status, &problems, view).iter().enumerate() {
        let label = if n == 0 {
            view.label(&format!("{:<LABEL$}", "polylogue"))
        } else {
            " ".repeat(LABEL)
        };
        out.push_str(&label);
        out.push_str(&view.cut_to(line, view.width.saturating_sub(LABEL)));
        out.push('\n');
    }
    let sections = [
        ("NOW", now(status, view)),
        (
            "PROBLEMS",
            problems
                .iter()
                .map(|problem| view.warning(problem))
                .collect(),
        ),
        ("ARCHIVE", archive(status, view)),
        ("FILES", files(status, view)),
        ("SOURCES", sources(status, view)),
        ("RUNNING", running(status, view)),
        ("NOTICES", notices(status, view)),
        ("RULES", rules(status, view)),
        ("PENDING", pending(status, view)),
        (
            "CONTEXT",
            status
                .session_starts_without_context
                .as_ref()
                .map(|missing| {
                    missing
                        .causes
                        .iter()
                        .map(|(cause, total)| {
                            format!(
                                "{total} session starts without a brief: {}; since {}",
                                cause.replace('_', " "),
                                missing.since.map_or("unknown".into(), |at| at.to_string())
                            )
                        })
                        .collect()
                })
                .unwrap_or_default(),
        ),
        ("FAULTS", capture_faults(status)),
        (
            "READERS",
            if view.details {
                readers(status)
            } else {
                Vec::new()
            },
        ),
        (
            "UNREAD",
            if view.details {
                unused(status)
            } else {
                Vec::new()
            },
        ),
        ("THREADS", threads(status, view)),
        ("RECENT", recent(status, view)),
        (
            "SLOW SQL",
            status
                .slow_statements
                .iter()
                .map(|statement| {
                    format!(
                        "{} · {} times · {:.1}s latest · {:.1}s longest · {} · {} · {}",
                        view.time(statement.at.unix_ms()),
                        statement.count,
                        statement.seconds,
                        statement.longest_seconds,
                        statement.connection,
                        statement.operation.as_deref().unwrap_or(&statement.thread),
                        clean(&statement.sql)
                    )
                })
                .collect(),
        ),
    ];
    for (label, lines) in sections {
        if lines.is_empty() {
            continue;
        }
        out.push('\n');
        for (n, line) in lines.iter().enumerate() {
            if line.is_empty() {
                out.push('\n');
                continue;
            }
            let padded = format!("{:<LABEL$}", if n == 0 { label } else { "" });
            let value = if (label == "RECENT" || label == "SLOW SQL") && view.whole_log {
                line.clone()
            } else {
                view.cut_to(line, view.width.saturating_sub(LABEL))
            };
            out.push_str(&view.label(&padded));
            out.push_str(&value);
            out.push('\n');
        }
    }
    out
}

/// The degraded reasons less the missing work, which `NOW` says with its
/// progress, and less the words of a reply without figures, which the
/// headline says.
fn problems_only<'a>(status: &Answer, problems: &'a [String]) -> Vec<&'a String> {
    let said: Vec<String> = status.missing.iter().map(Missing::sentence).collect();
    let figures = status.figures_from.words();
    problems
        .iter()
        .filter(|problem| !said.contains(problem) && Some(problem.as_str()) != figures)
        .collect()
}

/// What the daemon is doing or what most needs attention, in the words the
/// view's headline and `--line` share.
enum Headline {
    /// No figures yet ([`crate::protocol::status::AnswersFrom::words`]).
    NotReadYet(&'static str),
    /// The first problem, and how many more follow.
    Problem(String, usize),
    /// Work that ends by itself: what, and the time left.
    Working(String),
    UpToDate(String),
}

impl Headline {
    fn of(status: &Answer, problems: &[&String], view: &View<'_>) -> Self {
        if let Some(words) = status.figures_from.words() {
            return Self::NotReadYet(words);
        }
        if let Some(first) = problems.first() {
            return Self::Problem(clean(first), problems.len() - 1);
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
            return Self::Working(words);
        }
        if !status.caught_up {
            return Self::Working(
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
        let looped = &status.loop_status;
        let checked = looped.last_report_at.map(|at| {
            let nothing = if looped.last_report.inputs_changed == 0 {
                ", nothing new"
            } else {
                ""
            };
            format!(" · checked {}{nothing}", view.minute(at.unix_ms()))
        });
        Self::UpToDate(format!("up to date{}", checked.unwrap_or_default()))
    }

    /// The headline as `--line` prints it; `up to date` without the time of
    /// the last check when `checked` is false.
    fn words(&self, checked: bool) -> String {
        match self {
            Self::UpToDate(_) if !checked => "up to date".into(),
            Self::Problem(words, 0) | Self::Working(words) | Self::UpToDate(words) => words.clone(),
            Self::NotReadYet(words) => (*words).to_owned(),
            Self::Problem(words, more) => format!("{words} (+{more} more)"),
        }
    }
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
            count_words(count)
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

/// The headline, then the daemon's facts dimmed: its pid, uptime, version,
/// the web reader's address (`https://` when it serves TLS) and archive.
fn header(status: &Answer, problems: &[&String], view: &View<'_>) -> Vec<String> {
    let headline = match Headline::of(status, problems, view) {
        Headline::NotReadYet(words) => view.paint("1;33", &format!("◐ {words}")),
        Headline::Working(words) => view.paint("1;33", &format!("◐ {words}")),
        Headline::Problem(first, more) => {
            let more = match more {
                0 => String::new(),
                n => format!("  (+{n} more under PROBLEMS)"),
            };
            view.paint("1;33", &format!("⚠ {first}{more}"))
        }
        Headline::UpToDate(words) => view.paint("1;32", &format!("✓ {words}")),
    };
    let mut version = format!("polylogue {}", status.version.polylogue);
    if let Some(revision) = &status.version.revision {
        version.push_str(&format!(" ({})", clean(revision)));
    }
    let mut parts = vec![
        format!("daemon {}", status.pid),
        format!(
            "up {}",
            short_duration(i64::try_from(status.uptime_seconds).unwrap_or(i64::MAX) * 1000)
        ),
        version,
        format!(
            "prices {}",
            &status.prices.hash[..12.min(status.prices.hash.len())]
        ),
    ];
    if let Some(web) = &status.web {
        parts.push(format!("web {}", clean(&web.origin)));
    }
    if let Some(archive) = &status.archive {
        parts.push(clean(&archive.display().to_string()));
    }
    vec![headline, view.dim(&parts.join(" · "))]
}

/// Each running stage, and those that ended in the last minute: its name and
/// why it runs, a bar with its count, rate and time left, how far back
/// newest-first work has reached, and the stages inside it.
fn now(status: &Answer, view: &View<'_>) -> Vec<String> {
    let mut lines = Vec::new();
    // Status's estimate first: the whole, then each kind of work pending.
    if let Some(left) = &status.time_left {
        lines.push(view.bold(&clean(&left.words)));
        lines.extend(left.kinds.iter().map(|kind| clean(&kind.words)));
    }
    for stage in &status.work {
        if !lines.is_empty() {
            lines.push(String::new());
        }
        if stage.ended.is_some() {
            lines.push(view.dim(&format!("✓ {} {}", clean(&stage.name), finished(stage))));
            continue;
        }
        let mut title = clean(&stage.name);
        if stage.reached.is_some() {
            title.push_str(", newest first");
        }
        if let Some(reason) = &stage.reason {
            title.push_str(&format!(": {}", clean(reason)));
        }
        lines.push(view.bold(&title));
        if let Some(line) = progress_line(stage, view, true) {
            lines.push(line);
        }
        if let Some(reached) = stage.reached {
            let date = view.date(reached.unix_ms());
            lines.push(view.dim(&match stage.name.as_str() {
                stages::PARSING => format!("latest batch reached files observed on {date}"),
                stages::SEARCH => format!(
                    "searchable back to {date}; a search says when it may miss older matches"
                ),
                _ => format!("done back to {date}"),
            }));
        }
        if let Some(seconds) = stage.seconds_without_progress(view.now_ms)
            && seconds >= ESTIMATE_DROPPED_AFTER
            && let Some(subject) = &stage.subject
        {
            lines.push(view.dim(&format!("last: {}", clean(subject))));
        }
        lines.extend(children(stage, view));
    }
    if status.work.is_empty() {
        // Missing work with no stage record yet still says what is missing.
        lines.extend(
            status
                .missing
                .iter()
                .filter(|m| !m.is_note())
                .map(|m| view.dim(&clean(&m.sentence()))),
        );
    }
    lines.extend(
        status
            .missing
            .iter()
            .filter(|m| m.is_note())
            .map(|m| view.dim(&clean(&m.sentence()))),
    );
    lines
}

/// A finished stage's time and count: `in 31 min: 18,204 sessions`.
fn finished(stage: &Stage) -> String {
    let seconds = match (stage.started, stage.ended) {
        (Some(started), Some(ended)) => ended.unix_ms().saturating_sub(started.unix_ms()),
        _ => 0,
    };
    let mut words = format!("in {}", short_duration(seconds));
    if let Some(unit) = stage.unit
        && stage.done > 0
    {
        words.push_str(&format!(": {}", amount(stage.done, unit)));
    }
    words
}

/// The count of a stage with its rate and time left, as a bar when its
/// total is known: `███░░ 76%  112,592 of 147,392 files · 61 files/s ·
/// about 10 min left`. None for a stage that counts nothing.
fn progress_line(stage: &Stage, view: &View<'_>, bar: bool) -> Option<String> {
    let unit = stage.unit?;
    let mut parts = vec![match stage.total {
        Some(total) => format!(
            "{} of {}",
            amount_number(stage.done, unit),
            amount(total, unit)
        ),
        None => format!("{} so far", amount(stage.done, unit)),
    }];
    let stalled = stage
        .seconds_without_progress(view.now_ms)
        .filter(|seconds| *seconds >= ESTIMATE_DROPPED_AFTER);
    if let Some(seconds) = stalled {
        parts.push(view.warning_text(&format!(
            "no progress for {}",
            short_duration((seconds * 1000.) as i64)
        )));
    } else {
        if let Some(rate) = stage.per_second.filter(|rate| *rate > 0.) {
            parts.push(rate_words(rate, unit));
        }
        parts.push(match (stage.left_seconds, stage.estimate_from) {
            (Some(left), Some(EstimateFrom::EarlierRuns)) => {
                format!("{}, judging by earlier runs", time_left(left))
            }
            (Some(left), _) => view.bold(&time_left(left)),
            (None, _) if stage.total.is_none() => "total not known yet".into(),
            (None, _) if stage.rate_seconds.is_none_or(|seconds| seconds < 60.) => {
                let started = stage
                    .started
                    .map_or(0, |at| view.now_ms.saturating_sub(at.unix_ms()));
                format!("no estimate yet (started {} ago)", short_duration(started))
            }
            (None, _) => "rate varying, no estimate".into(),
        });
    }
    let counts = parts.join(" · ");
    Some(match stage.total.filter(|total| bar && *total > 0) {
        Some(total) => format!(
            "{}  {}  {counts}",
            view.bar(stage.done, total),
            view.bold(&percent(stage.done, total))
        ),
        None => counts,
    })
}

/// The stages inside one: finished with their time and count, the running
/// one with its count and time left, those to come with an estimate from
/// earlier runs; then the whole when every part has an estimate.
fn children(stage: &Stage, view: &View<'_>) -> Vec<String> {
    if stage.children.is_empty() {
        return Vec::new();
    }
    let width = stage
        .children
        .iter()
        .map(|child| child.name.chars().count())
        .max()
        .unwrap_or(0);
    let mut lines = Vec::new();
    let mut whole = Some([0_u64, 0]);
    for child in &stage.children {
        let name = format!("{:<width$}", clean(&child.name));
        if child.ended.is_some() {
            lines.push(format!(
                "{} {}",
                view.paint("32", "✓"),
                view.dim(&format!("{name}  {}", finished(child)))
            ));
            continue;
        }
        match (whole, child.left_seconds) {
            (Some([soonest, latest]), Some([s, l])) => whole = Some([soonest + s, latest + l]),
            _ => whole = None,
        }
        if child.started.is_none() {
            let estimate = child
                .left_seconds
                .map(|left| format!("  {}, judging by earlier runs", about(left)))
                .unwrap_or_default();
            lines.push(view.dim(&format!("· {name}{estimate}")));
        } else {
            let since = child
                .started
                .map_or(0, |at| view.now_ms.saturating_sub(at.unix_ms()));
            let progress = progress_line(child, view, false).unwrap_or_default();
            lines.push(format!(
                "{} {}",
                view.paint("1;36", "▸"),
                view.bold(format!("{name}  {:>6}  {progress}", short_duration(since)).trim_end())
            ));
        }
    }
    if let Some(left) = whole.filter(|[_, latest]| *latest > 0) {
        lines.push(format!("whole: {}", time_left(left)));
    }
    lines
}

/// A duration as an estimate without "left": `about 6 min`, `5 to 9 min`.
fn about(left: [u64; 2]) -> String {
    time_left(left).trim_end_matches(" left").to_owned()
}

fn rate_words(rate: f64, unit: Unit) -> String {
    match unit {
        Unit::Bytes => format!("{:.1} MB/s", rate / 1e6),
        unit if rate >= 1000. => format!("{} {}/s", count_words(rate as u64), unit.word()),
        unit if rate >= 10. => format!("{rate:.0} {}/s", unit.word()),
        unit => format!("{} {}/s", decimal(rate), unit.word()),
    }
}

fn archive(status: &Answer, view: &View<'_>) -> Vec<String> {
    let mut lines = Vec::new();
    if let Some(store) = &status.store {
        // Logical sessions lead; the physical sessions (subagents, forks,
        // continuations and resumes on their own, as `physical:true` lists
        // them) are named beside them when they add some.
        let sessions = if store.sessions_physical > store.sessions {
            format!(
                "{} sessions ({} counting subagents and resumes on their own)",
                count_words(store.sessions),
                count_words(store.sessions_physical)
            )
        } else {
            format!("{} sessions", count_words(store.sessions))
        };
        let so_far = if status.missing.iter().any(|m| !m.is_note()) {
            " so far"
        } else {
            ""
        };
        lines.push(format!(
            "{sessions}{so_far} · {} messages · {} tool calls · {} documents",
            count_words(store.messages),
            count_words(store.tool_calls),
            count_words(store.documents)
        ));
        if let Some(latest) = status
            .origins
            .iter()
            .filter_map(|origin| origin.newest_active)
            .max()
        {
            lines.push(format!(
                "latest activity in readable sessions: {}",
                view.time(latest.unix_ms())
            ));
        }
        if store.summaries_pending > 0 {
            lines.push(format!(
                "titles, counts and transcript lines pending for {} sessions",
                count_words(store.summaries_pending)
            ));
        }
        if store.search_pending > 0 {
            let bound = if store.search_pending_is_minimum {
                "more than "
            } else {
                ""
            };
            lines.push(format!(
                "search filling · {bound}{} entries pending",
                count_words(store.search_pending)
            ));
        } else if status.caught_up {
            lines.push("search ready".into());
        } else {
            lines.push("search has caught up with text available so far".into());
        }
    } else if let Some(error) = &status.totals_error {
        lines.push(view.error(&format!("totals unavailable: {error}")));
    }
    let unpriced = &status.prices.unpriced_models;
    if !unpriced.is_empty() {
        let models = unpriced
            .iter()
            .map(|m| {
                format!(
                    "{} ({}, {} responses{})",
                    clean(&m.model),
                    m.reason.words(),
                    count_words(m.count),
                    m.newest_at
                        .map(|at| format!(", newest {}", view.time(at)))
                        .unwrap_or_default()
                )
            })
            .collect::<Vec<_>>();
        lines.push(format!(
            "responses of the last 7 days with unknown cost: {}",
            models.join(", ")
        ));
    }
    if let Some(vectors) = &status.vectors {
        for key in &vectors.keys {
            let mut line = match key.dims {
                Some(dims) => format!(
                    "vectors {}: {} for {} texts, {dims} dimensions",
                    clean(&key.key),
                    count_words(key.vectors),
                    count_words(key.texts),
                ),
                None => format!("vectors {}: none stored", clean(&key.key)),
            };
            if key.failures > 0 {
                line.push_str(&format!(" · {} failed", count_words(key.failures)));
            }
            lines.push(line);
        }
    }
    if let Some(error) = &status.vectors_error {
        lines.push(view.error(&format!("vector counts unavailable: {error}")));
    }
    if let Some(embedding) = &status.embedding {
        let mut line = format!(
            "embedding with {} {}: {}",
            clean(&embedding.provider),
            clean(&embedding.model),
            clean(&embedding.state),
        );
        if embedding.vectors_stored > 0 {
            line.push_str(&format!(
                " · {} vectors stored since the start",
                count_words(embedding.vectors_stored)
            ));
        }
        lines.push(line);
        if let Some(reason) = &embedding.reason {
            lines.push(format!(
                "embedding {}: {}",
                clean(&embedding.state),
                clean(reason)
            ));
        }
        if let Some(spending) = &embedding.spending {
            lines.push(format!(
                "embedding spending in {}: {} of the {} limit, beyond the free tokens",
                clean(&spending.month),
                polylogue_model::money::usd_display(spending.spent.nusd()),
                polylogue_model::money::usd_display(spending.limit.nusd()),
            ));
            // The allowance is account state the daemon cannot see: each
            // line says whether it is stated or only assumed.
            for model in &spending.models {
                lines.push(format!(
                    "embedding free tokens, {}: {} left of {} {} ({} sent)",
                    clean(&model.model),
                    count_words(model.free_tokens_left),
                    count_words(model.free_tokens),
                    if model.free_tokens_stated {
                        "stated"
                    } else {
                        "assumed, not stated"
                    },
                    count_words(model.tokens_sent),
                ));
            }
            if spending
                .models
                .iter()
                .any(|model| !model.free_tokens_stated)
            {
                lines.push(
                    "state an account's free tokens: `polylogue set embed.free_tokens.MODEL N`"
                        .into(),
                );
            }
        }
    }
    lines
}

/// What happened to every stored file: parsed into sessions, being read, the
/// side files tools write beside their sessions by origin and kind, files
/// of tools with no reader yet, and those that could not be read.
fn files(status: &Answer, view: &View<'_>) -> Vec<String> {
    let Some(files) = &status.files else {
        return Vec::new();
    };
    let total = |state| files.total(state);
    let stored: u64 = files.counts.iter().map(|count| count.count).sum();
    if stored == 0 {
        return Vec::new();
    }
    let mut lines = Vec::new();
    let mut first = format!("{} stored", count_words(stored));
    if let Some(store) = &status.store {
        first.push_str(&format!(" ({})", bytes(store.stored_bytes)));
    }
    if files.from_previous_run {
        first.push_str(&view.dim(" · counted before the restart"));
    }
    lines.push(first);
    let read = total(FileState::Read);
    let parsing =
        total(FileState::NotRead) + total(FileState::ReadAgain) + total(FileState::NewLines);
    if read + parsing > 0 {
        let mut progress = format!(
            "{} of {} files parsed",
            count_words(read),
            count_words(read + parsing)
        );
        if parsing > 0 {
            progress.push_str(&format!(" · {} pending", count_words(parsing)));
        }
        lines.push(progress);
    }
    let growing = total(FileState::Growing);
    if growing > 0 {
        lines.push(format!(
            "{} partly read, waiting for a trailing record",
            count_words(growing)
        ));
    }
    let repeated = total(FileState::Repeated);
    if repeated > 0 {
        lines.push(format!("{} covered by a newer copy", count_words(repeated)));
    }
    // Side files by origin and kind, from the links made when they were
    // stored; without links yet, by origin from the counts.
    let side = total(FileState::Side);
    if side > 0 {
        let linked: u64 = status.side_files.iter().map(|side| side.in_sessions).sum();
        lines.push(if linked > 0 {
            format!(
                "{} side files, kept beside their sessions ({} linked to one):",
                count_words(side),
                count_words(linked)
            )
        } else {
            format!(
                "{} side files, kept beside their sessions:",
                count_words(side)
            )
        });
        let mut origins: Vec<(&str, u64, Vec<String>)> = Vec::new();
        for kind in &status.side_files {
            let part = format!("{} {}", clean(&kind.kind), count_words(kind.count));
            match origins
                .iter_mut()
                .find(|(origin, _, _)| *origin == kind.origin)
            {
                Some((_, n, parts)) => {
                    *n += kind.count;
                    parts.push(part);
                }
                None => origins.push((&kind.origin, kind.count, vec![part])),
            }
        }
        if origins.is_empty() {
            for count in files
                .counts
                .iter()
                .filter(|c| c.state == FileState::Side && c.count > 0)
            {
                origins.push((&count.origin, count.count, Vec::new()));
            }
        }
        for (origin, n, kinds) in origins {
            let first = format!("  {} {}", clean(origin), count_words(n));
            if kinds.is_empty() {
                lines.push(first);
            } else {
                lines.extend(wrap(
                    &format!("{first}: "),
                    "    · ",
                    &kinds,
                    view.columns(),
                ));
            }
        }
    }
    let no_reader: Vec<String> = files
        .counts
        .iter()
        .filter(|count| count.state == FileState::NoReader && count.count > 0)
        .map(|count| format!("{} {}", clean(&count.origin), count_words(count.count)))
        .collect();
    if !no_reader.is_empty() {
        lines.push(format!(
            "{} stored, no reader yet: {}; kept until a reader exists",
            count_words(total(FileState::NoReader)),
            no_reader.join(" · ")
        ));
    }
    let failed =
        total(FileState::Failed) + total(FileState::Refused) + total(FileState::UnknownOrigin);
    if failed > 0 {
        lines.push(view.warning_text(&format!(
            "{} could not be parsed (PROBLEMS says which)",
            count_words(failed)
        )));
    }
    lines
}

/// `parts` joined by ` · ` after `first`, starting a line with `more`
/// before a part would pass `columns`.
fn wrap(first: &str, more: &str, parts: &[String], columns: usize) -> Vec<String> {
    let mut lines = Vec::new();
    let mut line = first.to_owned();
    let mut empty = true;
    for part in parts {
        let joined = if empty {
            part.clone()
        } else {
            format!(" · {part}")
        };
        if !empty && line.chars().count() + joined.chars().count() > columns {
            lines.push(line);
            line = format!("{more}{part}");
        } else {
            line.push_str(&joined);
        }
        empty = false;
    }
    lines.push(line);
    lines
}

/// The parser version of each origin with a reader.
fn readers(status: &Answer) -> Vec<String> {
    status
        .version
        .parsers
        .iter()
        .map(|(origin, version)| format!("{} {}", clean(origin), clean(version)))
        .collect()
}

fn running(status: &Answer, view: &View<'_>) -> Vec<String> {
    let Some(running) = &status.running else {
        return Vec::new();
    };
    match running {
        RunningSessions::Measured { sessions, .. } if !sessions.is_empty() => {
            let mut lines = vec![running.line(view.now_ms)];
            for session in sessions {
                use polylogue_model::live::LiveState;
                let mark = match session.state {
                    LiveState::Waiting => "◆",
                    LiveState::Working => "●",
                    _ => "○",
                };
                let age = session
                    .since
                    .map(|since| short_duration(view.now_ms.saturating_sub(since)))
                    .unwrap_or_default();
                let mut detail = Vec::new();
                if let Some(on) = session.waiting_on {
                    detail.push(format!("on {}", on.as_str()));
                }
                if let Some(stall) = session.stall {
                    detail.push(format!("stalled: {}", stall.as_str().replace('_', " ")));
                }
                if let Some(tool) = &session.open_tool {
                    detail.push(clean(tool));
                }
                if let Some(task) = &session.task {
                    detail.push(clean(task));
                }
                if session.edited_files > 0 {
                    detail.push(format!(
                        "{} {} edited",
                        session.edited_files,
                        if session.edited_files == 1 {
                            "file"
                        } else {
                            "files"
                        }
                    ));
                }
                let line = format!(
                    "{mark} {:<8} {age:>5}  {}  {}",
                    session.state.as_str(),
                    clean(&session.session),
                    detail.join(" · ")
                );
                lines.push(line.trim_end().to_owned());
            }
            lines
        }
        RunningSessions::Unavailable { error } => {
            vec![view.error(&format!("unavailable: {error}"))]
        }
        RunningSessions::Measured { .. } => Vec::new(),
    }
}

fn notices(status: &Answer, view: &View<'_>) -> Vec<String> {
    let Some(notices) = &status.notices else {
        return Vec::new();
    };
    match notices {
        Notices::Measured { last_day, latest } if *last_day > 0 => {
            let mut line = format!("{last_day} in the last day");
            if let Some(newest) = latest.first() {
                line.push_str(&format!(
                    " · {} {}",
                    view.time(newest.at.unix_ms()),
                    clean(&newest.text)
                ));
            }
            vec![line]
        }
        Notices::Unavailable { error } => vec![view.error(&format!("unavailable: {error}"))],
        Notices::Measured { .. } => Vec::new(),
    }
}

/// The notice rules in force, the ones refused and the notices held.
fn rules(status: &Answer, view: &View<'_>) -> Vec<String> {
    use crate::protocol::status::NoticeRules;
    let (rules, unusable, held) = match &status.notice_rules {
        Some(NoticeRules::Observed {
            rules,
            unusable,
            held,
        }) => (rules.as_slice(), unusable.as_slice(), held.as_slice()),
        Some(NoticeRules::Held { held }) => (&[][..], &[][..], held.as_slice()),
        None => return Vec::new(),
    };
    let mut lines: Vec<String> = rules
        .iter()
        .map(|rule| {
            let fired = rule.last_fired.map_or_else(
                || "never fired".to_owned(),
                |at| {
                    format!(
                        "last fired {} ago",
                        short_duration(view.now_ms.saturating_sub(at.unix_ms()))
                    )
                },
            );
            format!(
                "{} · by {} · {fired}",
                clean(&rule.name),
                clean(&rule.author)
            )
        })
        .collect();
    lines.extend(
        unusable
            .iter()
            .map(|rule| view.warning(&format!("rule {} not used: {}", rule.id, rule.reason))),
    );
    lines.extend(
        held.iter()
            .map(|signal| view.warning(&format!("notices held: {}", signal.reason))),
    );
    lines
}

fn pending(status: &Answer, view: &View<'_>) -> Vec<String> {
    let pending = &status.pending_writes;
    let mut parts = Vec::new();
    if pending.delivery_outcomes > 0 {
        parts.push(format!(
            "{} delivery outcomes",
            count_words(pending.delivery_outcomes)
        ));
    }
    if pending.live_event_lines > 0 {
        parts.push(format!(
            "{} live event lines",
            count_words(pending.live_event_lines)
        ));
    }
    let mut lines = Vec::new();
    if !parts.is_empty() {
        lines.push(format!("{} awaiting a write", parts.join(" · ")));
    }
    for (failures, scope) in [
        (pending.delivery_write_failures, "delivery writes"),
        (pending.mailbox_failures, "mailbox operations"),
        (pending.host_reattachment_failures, "host reattachments"),
    ] {
        if failures > 0 {
            lines.push(view.error(&format!(
                "{} failed {scope} since daemon start",
                count_words(failures)
            )));
        }
    }
    if let Some(reason) = &pending.codex_unreachable {
        lines.push(view.error(&format!("Codex's app-server does not answer: {reason}")));
    }
    if let Some(error) = &pending.last_error {
        lines.push(view.error(error));
    }
    lines
}

/// The sources the daemon watches, from each machine's last full walk: a
/// line naming the walk, then one per root with the origins whose files it
/// collected, its state, and its files collected, ignored by reason and
/// unrecognized.
fn sources(status: &Answer, view: &View<'_>) -> Vec<String> {
    use polylogue_model::capture::{Accessibility, Classification};
    let Some(store) = &status.store else {
        return Vec::new();
    };
    let mut lines = Vec::new();
    let looped = &status.loop_status;
    if looped.times_idle > 0 {
        let pass = &looped.last_report;
        let mut parts = Vec::new();
        if let Some(at) = looped.last_report_at {
            parts.push(format!("checked {}", view.time(at.unix_ms())));
        }
        parts.push(format!(
            "{} of {} files changed",
            count_words(pass.inputs_changed),
            count_words(pass.inputs_seen)
        ));
        lines.push(parts.join(" · "));
        if view.details {
            lines.extend(
                pass.stages.iter().map(|(stage, seconds)| {
                    view.dim(&format!("  {} s {stage}", decimal(*seconds)))
                }),
            );
        }
    }
    for coverage in &store.file_walks {
        // The machine is named only where the archive holds several walks.
        let walked = format!("walked {}", view.time(coverage.observed_at.unix_ms()));
        lines.push(view.dim(&if store.file_walks.len() > 1 {
            format!("{walked} on {}", clean(&coverage.machine))
        } else {
            walked
        }));
        for root in &coverage.roots {
            let path = std::path::Path::new(&root.path);
            let mut names: Vec<&str> = Vec::new();
            let collected = root.collected;
            let unrecognized = root.unrecognized;
            let mut ignored = std::collections::BTreeMap::<&str, u64>::new();
            for entry in &root.entries {
                match entry.class {
                    Classification::Collected => {
                        if let Some(name) = collected_by(path, &entry.pattern)
                            && !names.contains(&name)
                        {
                            names.push(name);
                        }
                    }
                    Classification::Ignored => {
                        *ignored
                            .entry(entry.reason.as_deref().unwrap_or("ignored"))
                            .or_default() += entry.files;
                    }
                    Classification::Declined | Classification::Unrecognized => {}
                }
            }
            let shown = clean(&root.path);
            let mut parts = vec![if names.is_empty() {
                shown
            } else {
                format!("{} {shown}", names.join(", "))
            }];
            parts.push(match root.status {
                Accessibility::Accessible => "present".to_owned(),
                Accessibility::Absent => "absent".to_owned(),
                Accessibility::Unavailable => view.warning_text("unavailable"),
                Accessibility::Incomplete => view.warning_text(&format!(
                    "incomplete, {} {} unreadable",
                    count_words(root.unreadable as u64),
                    if root.unreadable == 1 {
                        "path"
                    } else {
                        "paths"
                    }
                )),
            });
            if let Some(error) = &root.error {
                parts.push(view.error(error));
            }
            if collected > 0 {
                parts.push(format!("{} discovered", count_words(collected)));
            }
            let mut reasons: Vec<(&str, u64)> = ignored.into_iter().collect();
            reasons.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
            if root.ignored > 0 {
                parts.push(format!("{} ignored", count_words(root.ignored)));
            }
            if root.declined > 0 {
                parts.push(view.warning_text(&format!(
                    "{} declined by their origin",
                    count_words(root.declined)
                )));
            }
            if unrecognized > 0 {
                parts.push(
                    view.warning_text(&format!("{} unrecognized", count_words(unrecognized))),
                );
            }
            lines.push(parts.join(" · "));
            // The reasons on a line of their own, so a narrow terminal does
            // not cut the counts.
            if !reasons.is_empty() {
                let each: Vec<String> = reasons
                    .iter()
                    .map(|(reason, files)| format!("{} {}", count_words(*files), clean(reason)))
                    .collect();
                lines.push(view.dim(&format!("  ignored: {}", each.join(", "))));
            }
            // Each declined location and unrecognized pattern, largest
            // first, so a changed layout or file name is visible.
            for (class, label) in [
                (Classification::Declined, "declined"),
                (Classification::Unrecognized, "unrecognized"),
            ] {
                let mut rows: Vec<_> = root.entries.iter().filter(|e| e.class == class).collect();
                rows.sort_by(|a, b| b.files.cmp(&a.files).then(a.pattern.cmp(&b.pattern)));
                let each: Vec<String> = rows
                    .iter()
                    .map(|entry| match (class, &entry.reason) {
                        (Classification::Declined, Some(reason)) => format!(
                            "{} {} ({})",
                            count_words(entry.files),
                            clean(&entry.pattern),
                            clean(reason)
                        ),
                        _ => format!("{} {}", count_words(entry.files), clean(&entry.pattern)),
                    })
                    .collect();
                if !each.is_empty() {
                    lines.push(view.dim(&format!("  {label}: {}", each.join(", "))));
                }
            }
        }
    }
    lines
}

/// The origin or tool whose declared location under `root` is `pattern`,
/// which names what the root's collected files are. A pattern several
/// origins declare names the one whose default root `root` is, and nothing
/// when that does not settle it (the walk records no origin per root).
fn collected_by(root: &std::path::Path, pattern: &str) -> Option<&'static str> {
    let mut found: Vec<(&'static str, &'static str)> = polylogue_sources::ORIGINS
        .iter()
        .filter(|origin| origin.locations.contains(&pattern))
        .map(|origin| (origin.name, origin.root.default))
        .chain(
            polylogue_sources::locations::TOOLS
                .iter()
                .filter(|tool| tool.locations.iter().any(|l| l.pattern == pattern))
                .map(|tool| (tool.name, tool.root.default)),
        )
        .collect();
    found.sort_unstable();
    found.dedup_by_key(|(name, _)| *name);
    if found.len() > 1 {
        found.retain(|(_, default)| !default.is_empty() && root.ends_with(default));
    }
    match found.as_slice() {
        [(name, _)] => Some(name),
        _ => None,
    }
}

fn capture_faults(status: &Answer) -> Vec<String> {
    use polylogue_store::CaptureFaultCategory;
    let Some(store) = &status.store else {
        return Vec::new();
    };
    store
        .capture_faults
        .iter()
        .map(|fault| {
            let category = match fault.category {
                CaptureFaultCategory::UnreadableRecord => "unreadable records",
                CaptureFaultCategory::FieldFault => "field faults",
            };
            format!(
                "{} · {} {} · most often: {}",
                clean(&fault.kind),
                count_words(fault.count),
                category,
                clean(&fault.most_common_reason),
            )
        })
        .collect()
}

fn unused(status: &Answer) -> Vec<String> {
    let Some(store) = &status.store else {
        return Vec::new();
    };
    let Some((field, n)) = store.unused.first() else {
        return if store.unused_fields == 0 {
            Vec::new()
        } else {
            vec![format!(
                "{} unread source fields · `polylogue status --details --json` lists the most frequent",
                count_words(store.unused_fields)
            )]
        };
    };
    let mut line = format!("{} ×{} not yet read", clean(field), count_words(*n));
    // `unused` is cut; `unused_fields` counts them all.
    let more = store.unused_fields.saturating_sub(1);
    let listed = store.unused.len() as u64 - 1;
    if more > listed {
        line.push_str(&format!(
            " · {} more, {listed} of them in --json",
            count_words(more)
        ));
    } else if more > 0 {
        line.push_str(&format!(" · {more} more in --json"));
    }
    vec![line]
}

/// Each busy daemon thread, named without the program's prefix: what it is doing, outermost first, for how
/// long, and how long since it last made progress when that is a while
/// (stalled, marked, after [`STALLED_AFTER`]); under it the statements it
/// has run for a few seconds, running time first since the SQL is cut.
fn threads(status: &Answer, view: &View<'_>) -> Vec<String> {
    let seconds = |seconds: f64| short_duration((seconds * 1000.) as i64);
    let mut lines = Vec::new();
    // By default only the threads worth a look: no progress for a while, or
    // a long statement; `--details` lists every busy thread.
    let shown = status.threads.iter().filter(|thread| {
        view.details
            || !thread.statements.is_empty()
            || thread
                .seconds_since_progress
                .is_some_and(|since| since >= PROGRESS_SHOWN_AFTER)
    });
    for thread in shown {
        // Every daemon thread's name starts with the program's.
        let name = clean(
            thread
                .name
                .strip_prefix("polylogue-")
                .unwrap_or(&thread.name),
        );
        let doing: Vec<String> = thread
            .doing
            .iter()
            .map(|work| match &work.subject {
                Some(subject) => format!("{} ({})", work.what, clean(subject)),
                None => work.what.clone(),
            })
            .collect();
        let mut line = match thread.doing.last() {
            Some(innermost) => format!(
                "{name}  {}  {}",
                view.bold(&doing.join(" › ")),
                seconds(innermost.seconds)
            ),
            None => format!("{name}  {}", view.dim("no work recorded")),
        };
        match thread.seconds_since_progress {
            Some(since) if since >= STALLED_AFTER => line.push_str(&format!(
                " · {}",
                view.warning_text(&format!("stalled, no progress for {}", seconds(since)))
            )),
            Some(since) if since >= PROGRESS_SHOWN_AFTER => {
                line.push_str(&format!(" · no progress for {}", seconds(since)));
            }
            _ => {}
        }
        lines.push(line);
        for statement in &thread.statements {
            lines.push(format!(
                "  {} on the {} connection: {}",
                view.warning_text(&format!("running {}", seconds(statement.seconds))),
                statement.connection,
                clean(&statement.sql)
            ));
        }
    }
    lines
}

/// The newest warnings and errors from the log; every record with `--log`
/// or `--details`. The stages' own lines are in `NOW`. Without `--log` the
/// newest [`RECENT`] are shown, with a pointer to the rest.
fn recent(status: &Answer, view: &View<'_>) -> Vec<String> {
    let shown: Vec<_> = status
        .recent_log
        .iter()
        .filter(|record| view.whole_log || view.details || record.priority != Priority::Info)
        .collect();
    let skipped = if view.whole_log {
        0
    } else {
        shown.len().saturating_sub(RECENT)
    };
    let mut lines: Vec<String> = shown[skipped..]
        .iter()
        .map(|record| {
            let text = match record.priority {
                Priority::Error => view.error(&record.text),
                Priority::Warning => view.warning(&record.text),
                Priority::Info => clean(&record.text),
            };
            format!("{}  {text}", view.dim(&view.time(record.at.unix_ms())))
        })
        .collect();
    if skipped > 0 {
        lines.insert(
            0,
            view.dim(&format!("{skipped} earlier in `polylogue status --log`")),
        );
    }
    lines
}

/// `status --line`: the headline's words, the running and waiting counts,
/// and each measured subscription window, grouped by tool
/// (`up to date · 2 running · 1 waiting 7m · claude-code 5h 61% 7d 20%`).
/// A window not measured is left out; `--json` says why.
pub(crate) fn line(status: &Answer, problems: &[String], now_ms: i64) -> String {
    use polylogue_store::measure::quota::CurrentUse;
    let problems = problems_only(status, problems);
    let view = View {
        style: TextStyle::Plain,
        width: usize::MAX,
        now_ms,
        zone: &jiff::tz::TimeZone::UTC,
        whole_log: false,
        details: false,
    };
    let mut parts = vec![Headline::of(status, &problems, &view).words(false)];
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
            .map(|(tool, windows)| format!("{} {}", clean(tool), windows.join(" "))),
    );
    parts.retain(|part| !part.is_empty());
    parts.join(" · ")
}

/// The headline's words while work runs or a problem stands, `None` when
/// up to date: what the daemon's service status line carries.
pub(crate) fn headline(status: &Answer, problems: &[String], now_ms: i64) -> Option<String> {
    let problems = problems_only(status, problems);
    let view = View {
        style: TextStyle::Plain,
        width: usize::MAX,
        now_ms,
        zone: &jiff::tz::TimeZone::UTC,
        whole_log: false,
        details: false,
    };
    match Headline::of(status, &problems, &view) {
        Headline::UpToDate(_) => None,
        headline => Some(headline.words(false)),
    }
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

impl View<'_> {
    fn paint(&self, code: &str, text: &str) -> String {
        match self.style {
            TextStyle::Ansi => format!("\x1b[{code}m{text}\x1b[0m"),
            _ => text.to_owned(),
        }
    }

    fn label(&self, text: &str) -> String {
        if text.trim().is_empty() {
            text.to_owned()
        } else {
            self.paint("1", text)
        }
    }

    /// Context: what a reader can skip.
    fn dim(&self, text: &str) -> String {
        self.paint("2", text)
    }

    fn bold(&self, text: &str) -> String {
        self.paint("1", text)
    }

    fn warning(&self, text: &str) -> String {
        self.paint("33", &format!("⚠ {}", clean(text)))
    }

    /// Text in the warning color, without the mark.
    fn warning_text(&self, text: &str) -> String {
        self.paint("33", text)
    }

    fn error(&self, text: &str) -> String {
        self.paint("31", &format!("✖ {}", clean(text)))
    }

    /// A bar `done` of `total` long, in eighths with color, `#` without.
    fn bar(&self, done: u64, total: u64) -> String {
        let width = BAR.min(self.width.saturating_sub(LABEL + 50)).max(10);
        let share = if total == 0 {
            0.
        } else {
            (done.min(total) as f64 / total as f64).clamp(0., 1.)
        };
        let eighths = (share * (width * 8) as f64).floor() as usize;
        match self.style {
            TextStyle::Ansi => {
                let mut bar = "█".repeat(eighths / 8);
                if !eighths.is_multiple_of(8) {
                    bar.push(['▏', '▎', '▍', '▌', '▋', '▊', '▉'][eighths % 8 - 1]);
                }
                let empty = width - bar.chars().count();
                format!("{}{}", self.paint("36", &bar), self.dim(&"░".repeat(empty)))
            }
            _ => {
                let full = eighths / 8;
                format!("{}{}", "#".repeat(full), ".".repeat(width - full))
            }
        }
    }

    /// The time of day for today, the date and time before.
    fn time(&self, ms: i64) -> String {
        let (Ok(at), Ok(now)) = (
            jiff::Timestamp::from_millisecond(ms),
            jiff::Timestamp::from_millisecond(self.now_ms),
        ) else {
            return "unknown time".into();
        };
        let at = at.to_zoned(self.zone.clone());
        if at.date() == now.to_zoned(self.zone.clone()).date() {
            at.strftime("%H:%M:%S").to_string()
        } else {
            at.strftime("%Y-%m-%d %H:%M").to_string()
        }
    }

    /// The columns a section's value has beside the label.
    fn columns(&self) -> usize {
        self.width.saturating_sub(LABEL)
    }

    /// The time of day to the minute for today, the date and time before.
    fn minute(&self, ms: i64) -> String {
        let time = self.time(ms);
        match time.len() {
            8 => time[..5].to_owned(),
            _ => time,
        }
    }

    /// A day as `3 Oct`, with the year when it is not this year's.
    fn date(&self, ms: i64) -> String {
        let (Ok(at), Ok(now)) = (
            jiff::Timestamp::from_millisecond(ms),
            jiff::Timestamp::from_millisecond(self.now_ms),
        ) else {
            return "an unknown day".into();
        };
        let at = at.to_zoned(self.zone.clone());
        if at.year() == now.to_zoned(self.zone.clone()).year() {
            at.strftime("%-d %b").to_string()
        } else {
            at.strftime("%-d %b %Y").to_string()
        }
    }

    /// `line` cut to `columns` visible characters, color sequences kept;
    /// the last column of a cut line holds `…`.
    fn cut_to(&self, line: &str, columns: usize) -> String {
        if strip(line).chars().count() <= columns {
            return line.to_owned();
        }
        let mut visible = 0;
        let mut out = String::new();
        let mut chars = line.chars();
        while let Some(c) = chars.next() {
            if c == '\x1b' {
                out.push(c);
                for c in chars.by_ref() {
                    out.push(c);
                    if c == 'm' {
                        break;
                    }
                }
            } else if visible + 1 < columns {
                out.push(c);
                visible += 1;
            } else {
                break;
            }
        }
        out.push('…');
        if self.style == TextStyle::Ansi {
            out.push_str("\x1b[0m");
        }
        out
    }
}

/// `text` without color sequences.
fn strip(text: &str) -> String {
    let mut out = String::new();
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            for c in chars.by_ref() {
                if c == 'm' {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Counts with thousands separators below a million, then in millions
/// and billions with two decimals.
fn count_words(n: u64) -> String {
    match n {
        0..1_000_000 => {
            let digits = n.to_string();
            let mut out = String::new();
            for (i, c) in digits.chars().enumerate() {
                if i > 0 && (digits.len() - i).is_multiple_of(3) {
                    out.push(',');
                }
                out.push(c);
            }
            out
        }
        1_000_000..1_000_000_000 => format!("{:.2}M", n as f64 / 1e6),
        _ => format!("{:.2}B", n as f64 / 1e9),
    }
}

/// Bytes in binary units.
fn bytes(n: u64) -> String {
    const UNITS: [&str; 5] = ["KiB", "MiB", "GiB", "TiB", "PiB"];
    if n < 1024 {
        return format!("{n} B");
    }
    let mut value = n as f64 / 1024.;
    let mut unit = 0;
    while value >= 1024. && unit + 1 < UNITS.len() {
        value /= 1024.;
        unit += 1;
    }
    format!("{value:.1} {}", UNITS[unit])
}

/// One decimal below ten, none above.
fn decimal(value: f64) -> String {
    if value < 10. {
        format!("{value:.1}")
    } else {
        format!("{value:.0}")
    }
}

/// A share as a whole percentage, with a decimal between 99 and 100 so an
/// unfinished share never reads as 100%.
fn percent(done: u64, total: u64) -> String {
    if total == 0 {
        return "0%".into();
    }
    let share = done.min(total) as f64 * 100. / total as f64;
    if done < total && share >= 99. {
        format!("{:.1}%", (share * 10.).floor() / 10.)
    } else {
        format!("{:.0}%", share.floor())
    }
}

/// An amount of `unit`: a size for bytes, a count and the unit's word
/// otherwise.
fn amount(n: u64, unit: Unit) -> String {
    match unit {
        Unit::Bytes => bytes(n),
        unit => format!("{} {}", count_words(n), unit.word()),
    }
}

/// [`amount`] without the unit's word, which the total after it carries.
fn amount_number(n: u64, unit: Unit) -> String {
    match unit {
        Unit::Bytes => bytes(n),
        _ => count_words(n),
    }
}

#[cfg(test)]
mod tests;
