//! `polylogue status` as text: a headline saying what the daemon is doing
//! and what most needs attention, a line of daemon facts, then sections with
//! their labels in a left column, each left out when it has nothing to say.
//! Color marks the state (green current, yellow working or worth a look, red
//! failed), puts the step running in bold and dims what is context. The
//! plain style has the same layout without color, with ASCII bars.
use crate::protocol::status::{Answer, Mode, Notices, Running};
use command_surface::TextStyle;
use polylogue_model::chain::ChainStatusName;
use polylogue_model::freshness::{
    CompletenessDimension, CompletenessReason, CountedReason, IndexFreshness,
};
use polylogue_render::short_duration;
use polylogue_render::terminal::escape as clean;
use polylogue_store::archive::build_progress::CountUnit;
use polylogue_store::log::Priority;

/// The label column's width.
const LABEL: usize = 11;
/// The widest a progress bar gets.
const BAR: usize = 30;
/// Log records the view shows; `--log` prints every kept one.
const RECENT: usize = 5;
/// Seconds without progress after which a busy thread says so.
const PROGRESS_SHOWN_AFTER: f64 = 10.;
/// Seconds without progress after which a busy thread is stalled
/// (docs/operations.md, the halt state).
const STALLED_AFTER: f64 = 600.;

/// How the view is drawn.
pub(crate) struct View<'a> {
    pub style: TextStyle,
    /// Columns available; lines longer than this are cut.
    pub width: usize,
    pub now_ms: i64,
    pub zone: &'a jiff::tz::TimeZone,
    /// Print every log record whole instead of cutting them to the width.
    pub whole_log: bool,
}

/// The view of `status` with `problems`, the answer's degraded reasons and
/// notes.
pub(crate) fn render(status: &Answer, problems: &[String], view: &View<'_>) -> String {
    let building = status.index_build.is_some();
    // While an index is built, its section says what that means for reads,
    // and the last check of the sources is from before it.
    let notes = notes(status, problems);
    let mut out = String::new();
    for (n, line) in header(status, &notes, view).iter().enumerate() {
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
        ("ARCHIVE", archive(status, view)),
        (
            "READING",
            if building {
                Vec::new()
            } else {
                reading(status)
            },
        ),
        ("INDEX", index(status, view)),
        ("PRIMARY", primary(status, view)),
        (
            "LAST CHECK",
            if building {
                Vec::new()
            } else {
                last_check(status, view)
            },
        ),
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
        ("SOURCES", sources(status, view)),
        ("FAULTS", capture_faults(status)),
        ("UNUSED", unused(status)),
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
        (
            "NOTES",
            notes.iter().map(|note| view.warning(note)).collect(),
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

/// The reasons a reply is degraded and its notes, less the one the
/// `INDEX` section says in full while an index is built.
fn notes<'a>(status: &Answer, problems: &'a [String]) -> Vec<&'a String> {
    let index_building = CountedReason::new(CompletenessReason::IndexBuilding).text();
    problems
        .iter()
        .filter(|note| !(status.index_build.is_some() && **note == index_building))
        .collect()
}

/// What the daemon is doing or what most needs attention, in the words the
/// view's headline and `--line` share.
enum Headline {
    Blocked(String),
    /// An index is being built; the words name its step.
    Building(String),
    /// No figures yet ([`crate::protocol::status::AnswersFrom::words`]).
    NotReadYet(&'static str),
    /// The first note, and how many more follow.
    Note(String, usize),
    UpToDate,
}

impl Headline {
    fn of(status: &Answer, notes: &[&String]) -> Self {
        if let Mode::Blocked { path, error, .. } = &status.mode {
            return Self::Blocked(format!(
                "blocked: {}: {}",
                clean(&path.display().to_string()),
                clean(error)
            ));
        }
        if status.index_build.is_some() {
            let progress = status.build_progress.as_ref();
            let mut words = "building the index".to_owned();
            if let Some(progress) = progress
                && progress.current.is_some()
            {
                words.push_str(&format!(
                    ", step {} of {}",
                    progress.finished.len() + 1,
                    progress.finished.len() + 1 + progress.to_come.len()
                ));
            }
            if progress.is_some_and(|progress| progress.failed_attempt.is_some()) {
                words.push_str(", again after a failed attempt");
            }
            return Self::Building(words);
        }
        if let Some(words) = status.answers_from.words() {
            return Self::NotReadYet(words);
        }
        match notes.first() {
            Some(first) => Self::Note(clean(first), notes.len() - 1),
            None => Self::UpToDate,
        }
    }

    /// The headline as `--line` prints it.
    fn words(&self) -> String {
        match self {
            Self::Blocked(words) | Self::Building(words) | Self::Note(words, 0) => words.clone(),
            Self::NotReadYet(words) => (*words).to_owned(),
            Self::Note(words, more) => format!("{words} (+{more} more)"),
            Self::UpToDate => "up to date".into(),
        }
    }
}

/// The headline, then the daemon's facts dimmed: what it is doing (blocked,
/// building the index, without figures yet) or whether the reply is current,
/// and otherwise the first note.
fn header(status: &Answer, notes: &[&String], view: &View<'_>) -> Vec<String> {
    let headline = match Headline::of(status, notes) {
        Headline::Blocked(words) => view.paint("1;31", &format!("✖ {words}")),
        Headline::Building(words) => view.paint("1;33", &format!("◐ {words}")),
        Headline::NotReadYet(words) => view.paint("1;33", &format!("◐ {words}")),
        Headline::Note(first, more) => {
            let more = match more {
                0 => String::new(),
                n => format!("  (+{n} more under NOTES)"),
            };
            view.paint("1;33", &format!("⚠ {first}{more}"))
        }
        Headline::UpToDate => view.paint("1;32", "✓ up to date"),
    };
    let mode = match &status.mode {
        Mode::Standalone => "standalone",
        Mode::Blocked { .. } => "blocked",
    };
    let mut parts = vec![
        mode.to_owned(),
        format!("daemon {}", status.pid),
        format!(
            "up {}",
            short_duration(i64::try_from(status.uptime_seconds).unwrap_or(i64::MAX) * 1000)
        ),
        if status.loop_status.busy {
            "busy"
        } else {
            "idle"
        }
        .to_owned(),
    ];
    if let Some(archive) = &status.archive {
        parts.push(clean(&archive.display().to_string()));
    }
    vec![headline, view.dim(&parts.join(" · "))]
}

fn archive(status: &Answer, view: &View<'_>) -> Vec<String> {
    let mut lines = Vec::new();
    if let Some(store) = &status.store {
        // Logical sessions lead; the physical sessions (subagents, forks,
        // continuations and resumes on their own, as `physical:true` lists
        // them) are named beside them when they add some.
        let sessions = if store.sessions_physical > store.sessions {
            format!(
                "{} sessions ({} physical)",
                count(store.sessions),
                count(store.sessions_physical)
            )
        } else {
            format!("{} sessions", count(store.sessions))
        };
        lines.push(format!(
            "{sessions}   {} messages   {} tool calls   {} documents",
            count(store.messages),
            count(store.tool_calls),
            count(store.documents)
        ));
        lines.push(format!(
            "{} inputs ({} decoded) · {} revisions",
            count(store.inputs),
            bytes(store.stored_bytes),
            count(store.revisions)
        ));
        // A build beside a readable index: these are the installed index's.
        if status.index_build.is_some() {
            lines.push(view.dim("from the installed index, until the build replaces it"));
        }
    } else if let Some(error) = &status.totals_error {
        lines.push(view.error(&format!("totals unavailable: {error}")));
    }
    if let Some(vectors) = &status.vectors {
        for key in &vectors.keys {
            let mut line = match key.dims {
                Some(dims) => format!(
                    "vectors {}: {} for {} texts, {dims} dimensions",
                    clean(&key.key),
                    count(key.vectors),
                    count(key.texts),
                ),
                None => format!("vectors {}: none stored", clean(&key.key)),
            };
            if key.failures > 0 {
                line.push_str(&format!(" · {} failed", count(key.failures)));
            }
            lines.push(line);
        }
    }
    if status.index_build.is_none()
        && let Some(error) = &status.vectors_error
    {
        lines.push(view.error(&format!("vector counts unavailable: {error}")));
    }
    lines
}

/// The chain states other than `done`, in the order the view lists them.
const PARSE_STATES: [ChainStatusName; 5] = [
    ChainStatusName::Parsing,
    ChainStatusName::Waiting,
    ChainStatusName::Refused,
    ChainStatusName::Failed,
    ChainStatusName::Repeated,
];

/// How the view words a count of chains in `state`.
fn parse_state_words(state: ChainStatusName) -> &'static str {
    match state {
        ChainStatusName::Parsing => "parsing",
        ChainStatusName::Waiting => "waiting to grow",
        ChainStatusName::Refused => "refused",
        ChainStatusName::Failed => "failed",
        ChainStatusName::NoParser => "stored without a parser",
        ChainStatusName::Repeated => "repeated",
        ChainStatusName::Done => "read",
    }
}

fn reading(status: &Answer) -> Vec<String> {
    let Some(store) = &status.store else {
        return Vec::new();
    };
    let mut lines = Vec::new();
    let local = &status.freshness.local;
    let parsed = store.parse_states.get("done").copied().unwrap_or(0);
    if parsed > 0 {
        lines.push(format!(
            "{} saved file {} parsed",
            count(parsed),
            if parsed == 1 { "copy" } else { "copies" },
        ));
    }
    let mut others: Vec<String> = PARSE_STATES
        .iter()
        .filter_map(|state| {
            store
                .parse_states
                .get(state.as_str())
                .filter(|n| **n > 0)
                .map(|n| format!("{} {}", count(*n), parse_state_words(*state)))
        })
        .collect();
    others.extend(
        store
            .parse_states
            .iter()
            .filter(|(state, n)| {
                **n > 0
                    && *state != "done"
                    && *state != "no_parser"
                    && !PARSE_STATES.iter().any(|known| known.as_str() == *state)
            })
            .map(|(state, n)| format!("{} {}", count(*n), clean(state))),
    );
    if !others.is_empty() {
        lines.push(others.join(" · "));
    }
    let unparsed = store.parse_states.get("no_parser").copied().unwrap_or(0);
    match (local.kept_chains, local.raw_only_chains) {
        (Some(kept), Some(raw)) if kept.saturating_add(raw) == unparsed => {
            let mut stored = Vec::new();
            if kept > 0 {
                stored.push(format!("{} kept as supporting data", count(kept)));
            }
            if raw > 0 {
                stored.push(format!("{} stored as bytes only", count(raw)));
            }
            if !stored.is_empty() {
                lines.push(stored.join(" · "));
            }
        }
        _ if unparsed > 0 => lines.push(format!(
            "{} {}",
            count(unparsed),
            parse_state_words(ChainStatusName::NoParser)
        )),
        _ => {}
    }
    let mut words = Vec::new();
    for (name, dimension) in [
        ("parsing", &local.parsing),
        ("session figures", &local.derivation),
        ("search", &local.search),
        ("Sinex stream", &local.confirmed_stream),
    ] {
        let reasons = |reasons: &[CountedReason]| {
            reasons
                .iter()
                .map(CountedReason::text)
                .collect::<Vec<_>>()
                .join(", ")
        };
        match dimension {
            CompletenessDimension::Complete => words.push(format!("{name} current")),
            CompletenessDimension::Incomplete(found) => {
                // The reasons say what is behind.
                words.push(reasons(found));
            }
            CompletenessDimension::Unknown(found) => {
                words.push(format!("{name} unknown: {}", reasons(found)));
            }
            CompletenessDimension::NotApplicable => {}
        }
    }
    if store.search_pending > 0 {
        words.push(format!(
            "{} texts awaiting search",
            count(store.search_pending)
        ));
    }
    lines.push(words.join(" · "));
    // A failed or refused parse is a standing problem, never lag.
    if !local.failed_parses.is_empty() {
        let failed: Vec<String> = local
            .failed_parses
            .iter()
            .map(CountedReason::text)
            .collect();
        lines.push(failed.join(" · "));
    }
    lines
}

/// An index build: what it does and why, what it means for reads, the
/// running step's bar, then the steps (finished with their time and count,
/// the running one in bold with its count, rate and estimate, those to come)
/// and the time left.
fn index(status: &Answer, view: &View<'_>) -> Vec<String> {
    let failed = status
        .index
        .as_ref()
        .and_then(|index| index.install_failure.as_ref())
        .map(|failure| {
            format!(
                "the rebuilt index could not be installed: {}; it is tried again at the next commit",
                failure.message
            )
        });
    let Some(build) = &status.index_build else {
        return failed.into_iter().collect();
    };
    let progress = status.build_progress.as_ref();
    let why = &build.reason;
    let mut lines = vec![if build.bytes > 0 {
        format!(
            "building the index from {} of stored files: {why}",
            bytes(build.bytes)
        )
    } else {
        format!("building the index: {why}")
    }];
    let serving = matches!(
        status.answers_from,
        crate::protocol::status::AnswersFrom::Snapshot { .. }
    );
    lines.push(view.dim(if serving {
        "reads and searches use the installed index until the rebuilt one replaces it"
    } else {
        "reads and searches answer \"index building\" until it is installed"
    }));
    lines.extend(failed);
    let Some(progress) = progress else {
        return lines;
    };
    if let Some(failed) = &progress.failed_attempt {
        let during = failed
            .step
            .as_ref()
            .map(|step| format!(" while {}", clean(step)))
            .unwrap_or_default();
        lines.push(view.error(&format!(
            "an earlier attempt failed{during}: {}; started over",
            failed.error
        )));
    }
    if let Some(current) = &progress.current
        && let Some(count) = &current.count
        && let Some(total) = count.total.filter(|total| *total > 0)
    {
        let mut line = format!(
            "{}  {} of {}",
            view.bar(count.done, total),
            view.bold(&percent(count.done, total)),
            clean(&current.name)
        );
        if let Some(eta) = current.eta_seconds {
            line.push_str(&format!(" · {}", view.bold(&left(eta))));
        }
        lines.push(line);
    }
    lines.extend(build_steps(build, progress, view));
    while lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }
    lines
}

/// The build's steps (finished, current with its rate, to come), then the
/// whole build's estimate and the writer's and workers' load.
fn build_steps(
    build: &polylogue_store::archive::index_build::IndexBuild,
    progress: &polylogue_store::archive::build_progress::BuildProgress,
    view: &View<'_>,
) -> Vec<String> {
    let mut lines = vec![String::new()];
    let width = progress
        .finished
        .iter()
        .map(|step| step.name.chars().count())
        .chain(
            progress
                .current
                .iter()
                .map(|step| step.name.chars().count()),
        )
        .chain(progress.to_come.iter().map(|step| step.chars().count()))
        .max()
        .unwrap_or(0);
    for step in &progress.finished {
        let mut line = format!(
            "{:<width$} {:>6}",
            clean(&step.name),
            short_duration((step.seconds * 1000.) as i64)
        );
        if let Some(count) = &step.count {
            line.push_str(&format!("  {}", amount(count.done, count.unit)));
        }
        lines.push(format!("{} {}", view.paint("32", "✓"), view.dim(&line)));
    }
    if let Some(current) = &progress.current {
        let mut parts = Vec::new();
        if let Some(count) = &current.count {
            parts.push(match count.total {
                Some(total) => format!(
                    "{} of {}",
                    amount_number(count.done, count.unit),
                    amount(total, count.unit)
                ),
                None => format!("{} so far", amount(count.done, count.unit)),
            });
        }
        // Reading counts bytes; the files read go beside them.
        if current
            .count
            .as_ref()
            .is_some_and(|count| count.unit == CountUnit::Bytes)
            && build.chains > 0
        {
            parts.push(format!(
                "{} of {} files",
                count(build.chains_read),
                count(build.chains)
            ));
        }
        let line = format!(
            "{:<width$} {:>6}  {}",
            clean(&current.name),
            short_duration(view.now_ms.saturating_sub(current.since.unix_ms())),
            parts.join(" · ")
        );
        lines.push(format!(
            "{} {}",
            view.paint("1;36", "▸"),
            view.bold(line.trim_end())
        ));
        // The rate and estimate on a line of their own, so a narrow
        // terminal does not cut them.
        let mut parts = Vec::new();
        if let (Some(rate), Some(counted)) = (current.per_second, &current.count) {
            parts.push(if rate > 0. {
                match counted.unit {
                    CountUnit::Bytes => format!("{:.1} MB/s", rate / 1e6),
                    unit if rate >= 1000. => format!("{} {}/s", count(rate as u64), unit.word()),
                    unit => format!("{} {}/s", decimal(rate), unit.word()),
                }
            } else {
                let over = short_duration((current.rate_seconds.unwrap_or(0.) * 1000.) as i64);
                view.warning_text(&match counted.unit {
                    CountUnit::Bytes => format!("nothing read in the last {over}"),
                    unit => format!("no {} done in the last {over}", unit.word()),
                })
            });
        }
        // An estimate is on the bar's line; without one, this says why.
        if current.eta_seconds.is_none() {
            if current.rate_varying {
                parts.push("rate varying, no estimate".into());
            } else if let Some(count) = &current.count {
                if count.total.is_none() {
                    parts.push("total known when the step ends".into());
                } else if current.rate_seconds.is_none_or(|seconds| seconds < 60.) {
                    parts.push("estimate after a minute of progress".into());
                }
            }
        }
        if !parts.is_empty() {
            lines.push(format!("  {:<width$} {:>6}  {}", "", "", parts.join(" · ")));
        }
    }
    for step in &progress.to_come {
        lines.push(view.dim(&format!("· {}", clean(step))));
    }
    lines.push(String::new());
    if let Some(eta) = progress.eta_seconds {
        lines.push(format!("whole build: {}", view.bold(&left(eta))));
    } else if !progress.to_come.is_empty() {
        let n = progress.to_come.len();
        lines.push(format!(
            "whole build: no estimate yet ({n} {} to come)",
            if n == 1 { "step" } else { "steps" },
        ));
    }
    let mut parts = Vec::new();
    if let Some(busy) = progress.writer_busy {
        parts.push(format!(
            "database writer busy {:.0}% of the last minute",
            busy * 100.
        ));
    }
    if !progress.worker_cpu_seconds.is_empty() {
        let workers = progress.worker_cpu_seconds.len();
        let each = progress.worker_cpu_seconds.iter().sum::<f64>() / workers as f64;
        parts.push(format!(
            "{workers} parse {}, {each:.1} s CPU/min each",
            if workers == 1 { "worker" } else { "workers" }
        ));
    }
    if !parts.is_empty() {
        lines.push(view.dim(&parts.join(" · ")));
    }
    while lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }
    lines
}

/// An amount of `unit`: a size for bytes, a count and the unit's word
/// otherwise.
fn amount(n: u64, unit: CountUnit) -> String {
    match unit {
        CountUnit::Bytes => bytes(n),
        unit => format!("{} {}", count(n), unit.word()),
    }
}

/// [`amount`] without the unit's word, which the total after it carries.
fn amount_number(n: u64, unit: CountUnit) -> String {
    match unit {
        CountUnit::Bytes => bytes(n),
        _ => count(n),
    }
}

fn primary(status: &Answer, view: &View<'_>) -> Vec<String> {
    let mut lines = Vec::new();
    if let IndexFreshness::Primary {
        applied_position,
        lag_positions,
        state,
        error,
        ..
    } = &status.freshness.sinex
    {
        let mut parts = vec![format!("Sinex {}", state.as_str())];
        if let Some(applied) = applied_position {
            parts.push(format!("applied position {applied}"));
        }
        if let Some(lag) = lag_positions {
            parts.push(format!(
                "{} positions behind",
                count(u64::try_from(*lag).unwrap_or(0))
            ));
        }
        lines.push(parts.join(" · "));
        if let Some(error) = error {
            lines.push(view.error(error));
        }
    }
    lines
}

/// The daemon's last check of its sources for new and changed files.
fn last_check(status: &Answer, view: &View<'_>) -> Vec<String> {
    let looped = &status.loop_status;
    if looped.passes == 0 {
        return Vec::new();
    }
    let pass = &looped.last_pass;
    let mut parts = Vec::new();
    if let Some(at) = looped.last_pass_at {
        parts.push(view.time(at.unix_ms()));
    }
    parts.push(format!("{} s", decimal(pass.seconds)));
    parts.push(format!(
        "{} of {} files changed",
        count(pass.inputs_changed),
        count(pass.inputs_seen)
    ));
    let mut work = vec![
        format!("{} read", bytes(pass.bytes_read)),
        format!("{} messages written", count(pass.messages_written)),
    ];
    if pass.sessions_derived > 0 {
        work.push(format!(
            "figures computed for {} sessions",
            count(pass.sessions_derived)
        ));
    }
    let mut lines = vec![parts.join(" · "), work.join(" · ")];
    lines.extend(
        pass.phases
            .iter()
            .map(|(phase, seconds)| format!("{} s {}", decimal(*seconds), phase)),
    );
    if let Some(first) = pass.errors.first() {
        let more = match pass.errors.len() {
            1 => String::new(),
            n => format!(" (and {} more)", n - 1),
        };
        lines.push(view.error(&format!("{first}{more}")));
    }
    if !pass.unreadable_roots.is_empty() {
        let roots: Vec<String> = pass
            .unreadable_roots
            .iter()
            .map(|root| root.display().to_string())
            .collect();
        lines.push(view.warning(&format!("unreadable: {}", roots.join(", "))));
    }
    lines
}

fn running(status: &Answer, view: &View<'_>) -> Vec<String> {
    let Some(running) = &status.running else {
        return Vec::new();
    };
    match running {
        Running::Measured { sessions, .. } if !sessions.is_empty() => {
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
        Running::Unavailable { error } => vec![view.error(&format!("unavailable: {error}"))],
        Running::Measured { .. } => Vec::new(),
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

/// The signal rules in force, the ones refused and the signals held.
fn rules(status: &Answer, view: &View<'_>) -> Vec<String> {
    use crate::protocol::status::Signals;
    let (rules, unusable, held) = match &status.signals {
        Some(Signals::Observed {
            rules,
            unusable,
            held,
        }) => (rules.as_slice(), unusable.as_slice(), held.as_slice()),
        Some(Signals::Held { held }) => (&[][..], &[][..], held.as_slice()),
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
            .map(|signal| view.warning(&format!("signals held: {}", signal.reason))),
    );
    lines
}

fn pending(status: &Answer, view: &View<'_>) -> Vec<String> {
    let pending = &status.pending_writes;
    let mut parts = Vec::new();
    if pending.delivery_outcomes > 0 {
        parts.push(format!(
            "{} delivery outcomes",
            count(pending.delivery_outcomes)
        ));
    }
    if pending.live_event_lines > 0 {
        parts.push(format!(
            "{} live event lines",
            count(pending.live_event_lines)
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
                count(failures)
            )));
        }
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
    for coverage in &store.capture_coverage {
        // The machine is named only where the archive holds several walks.
        let walked = format!("walked {}", view.time(coverage.observed_at.unix_ms()));
        lines.push(view.dim(&if store.capture_coverage.len() > 1 {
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
                    Classification::Unrecognized => {}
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
                    count(root.unreadable as u64),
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
                parts.push(format!("{} collected", count(collected)));
            }
            let mut reasons: Vec<(&str, u64)> = ignored.into_iter().collect();
            reasons.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
            if root.ignored > 0 {
                parts.push(format!("{} ignored", count(root.ignored)));
            }
            if unrecognized > 0 {
                parts.push(view.warning_text(&format!("{} unrecognized", count(unrecognized))));
            }
            lines.push(parts.join(" · "));
            // The reasons on a line of their own, so a narrow terminal does
            // not cut the counts.
            if !reasons.is_empty() {
                let each: Vec<String> = reasons
                    .iter()
                    .map(|(reason, files)| format!("{} {}", count(*files), clean(reason)))
                    .collect();
                lines.push(view.dim(&format!("  ignored: {}", each.join(", "))));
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
                .filter(|tool| tool.locations.contains(&pattern))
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
                count(fault.count),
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
                count(store.unused_fields)
            )]
        };
    };
    let mut line = format!("{} ×{} not yet read", clean(field), count(*n));
    // `unused` is cut; `unused_fields` counts them all.
    let more = store.unused_fields.saturating_sub(1);
    let listed = store.unused.len() as u64 - 1;
    if more > listed {
        line.push_str(&format!(
            " · {} more, {listed} of them in --json",
            count(more)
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
    for thread in &status.threads {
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

/// The newest log records, warnings and errors marked. While an index is
/// built only warnings and errors are shown: its steps, their times and what
/// waits for it are in `INDEX`. Without `--log` the newest [`RECENT`] are
/// shown, with a pointer to the rest.
fn recent(status: &Answer, view: &View<'_>) -> Vec<String> {
    let building = status.index_build.is_some();
    let shown: Vec<_> = status
        .recent_log
        .iter()
        .filter(|record| view.whole_log || !building || record.priority != Priority::Info)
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
    let notes = notes(status, problems);
    let mut parts = vec![Headline::of(status, &notes).words()];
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
fn count(n: u64) -> String {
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

/// The estimate in words: `about 26 min left`.
fn left(seconds: u64) -> String {
    let minutes = seconds.div_ceil(60);
    if minutes < 60 {
        format!("about {minutes} min left")
    } else {
        format!("about {} h {} min left", minutes / 60, minutes % 60)
    }
}

#[cfg(test)]
mod tests;
