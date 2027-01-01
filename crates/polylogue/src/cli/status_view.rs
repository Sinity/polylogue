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
use polylogue_model::missing::{stages, time_left};
use polylogue_render::terminal::escape as clean;
use polylogue_render::{count_words, duration};
use polylogue_store::activity::{Stage, Unit};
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

/// The view of `status`: its headline as the daemon composed it, then the
/// sections.
pub(crate) fn render(status: &Answer, view: &View<'_>) -> String {
    let lead =
        usize::from(status.headline.state == crate::protocol::status::HeadlineState::Problem);
    let problems = status.headline.problems.iter().skip(lead);
    let room = view.columns();
    let mut out = String::new();
    for (n, line) in header(status, view).iter().enumerate() {
        let label = if n == 0 {
            view.label(&format!("{:<LABEL$}", "polylogue"))
        } else {
            " ".repeat(LABEL)
        };
        out.push_str(&label);
        out.push_str(
            &polylogue_render::results::wrap_text(line, room).join(&format!("\n{:LABEL$}", "")),
        );
        out.push('\n');
    }
    let mut more = false;
    let sections = [
        ("NOW", now(status, view)),
        (
            "PROBLEMS",
            problems.map(|problem| view.warning(problem)).collect(),
        ),
        ("ARCHIVE", archive(status, view, &mut more)),
        ("FILES", files(status, view, &mut more)),
        ("SOURCES", sources(status, view, &mut more)),
        ("RUNNING", running(status, view)),
        ("NOTICES", notices(status, view)),
        ("RULES", rules(status, view)),
        ("PENDING", pending(status)),
        (
            "WRITES",
            status
                .writes_held
                .iter()
                .map(|held| view.warning(held))
                .collect(),
        ),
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
        ("FAULTS", capture_faults(status, view, &mut more)),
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
        ("MEMORY", memory(status)),
        ("COUNTERS", counters(status, view.now_ms)),
        ("THREADS", threads(status, view)),
        ("RECENT", recent(status, view)),
        (
            "SLOW READS",
            if view.details || view.whole_log {
                status
                    .slow_reads
                    .iter()
                    .rev()
                    .map(|read| {
                        let at = read
                            .at
                            .map_or_else(String::new, |at| view.time(at.unix_ms()) + " · ");
                        format!("{at}{}", read.summary())
                    })
                    .collect()
            } else {
                Vec::new()
            },
        ),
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
            "MORE",
            if more {
                vec!["polylogue status --details".into()]
            } else {
                Vec::new()
            },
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
            let value = if (label == "RECENT" || label == "SLOW SQL" || label == "SLOW READS")
                && view.whole_log
            {
                line.clone()
            } else if matches!(label, "PROBLEMS" | "WRITES" | "FAULTS" | "SOURCES") {
                polylogue_render::results::wrap_text(line, room).join(&format!("\n{:LABEL$}", ""))
            } else {
                polylogue_render::cut(line, room, true)
            };
            out.push_str(&view.label(&padded));
            out.push_str(&value);
            out.push('\n');
        }
    }
    out
}

/// The headline, then the daemon's facts dimmed: its pid, uptime, version,
/// the web reader's address (`https://` when it serves TLS) and archive.
fn header(status: &Answer, view: &View<'_>) -> Vec<String> {
    use crate::protocol::status::HeadlineState;
    let words = clean(&status.headline.words);
    let headline = match status.headline.state {
        HeadlineState::NotReadYet | HeadlineState::Working => {
            view.paint("1;33", &format!("◐ {words}"))
        }
        HeadlineState::Problem => {
            let more = match status.headline.problems.len().saturating_sub(1) {
                0 => String::new(),
                n => format!("  (+{n} more under PROBLEMS)"),
            };
            view.paint("1;33", &format!("⚠ {words}{more}"))
        }
        HeadlineState::UpToDate => {
            // When the folders were last checked, in the reader's zone.
            let looped = &status.loop_status;
            let checked = looped.last_report_at.map(|at| {
                let nothing = if looped.last_report.inputs_changed == 0 {
                    ", nothing new"
                } else {
                    ""
                };
                format!(" · checked {}{nothing}", view.minute(at.unix_ms()))
            });
            view.paint("1;32", &format!("✓ {words}{}", checked.unwrap_or_default()))
        }
    };
    let mut version = format!("polylogue {}", status.version.polylogue);
    if let Some(revision) = &status.version.revision {
        version.push_str(&format!(" ({})", clean(revision)));
    }
    let mut parts = vec![
        format!("daemon {}", status.pid),
        format!(
            "up {}",
            duration(
                status.uptime_seconds.saturating_mul(1000),
                polylogue_render::DurationUnit::Minute
            )
        ),
        version,
    ];
    if let Some(previous) = &status.previous_run {
        parts.push(format!("previous run {}", clean(&previous.to_string())));
    }
    // The catalog's hash is in the JSON reply; its label says which it is.
    parts.push(format!("prices {}", clean(&status.prices.label)));
    if let Some(web) = &status.web {
        parts.push(format!("web {}", clean(&web.origin)));
    }
    if let Some(archive) = &status.archive {
        parts.push(clean(&archive.display().to_string()));
    }
    vec![headline, view.dim(&parts.join(" · "))]
}

/// Each piece of work in hand, and those that ended in the last minute: its
/// name and why it runs, a bar with its count, rate and time left, how far
/// back newest-first work has reached, what replies lack until it ends, and
/// the stages inside it.
fn now(status: &Answer, view: &View<'_>) -> Vec<String> {
    let mut lines = Vec::new();
    for stage in &status.work {
        if !lines.is_empty() {
            lines.push(String::new());
        }
        if stage.ended.is_some() {
            let mark = if stage.failed { "✖" } else { "✓" };
            lines.push(view.dim(&format!(
                "{mark} {} {}",
                clean(&stage.name),
                finished(stage)
            )));
            continue;
        }
        let mut title = clean(&stage.name);
        if stage.reached.is_some() {
            title.push_str(", newest first");
        }
        if stage.name == stages::PARSING && stage.estimated && stage.unit == Some(Unit::Messages) {
            title.push_str(" · work this run");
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
                stages::PARSING => format!("latest batch reached files dated {date}"),
                stages::SEARCH => format!("latest batch reached texts dated {date}"),
                _ => format!("latest batch reached {date}"),
            }));
        }
        if let Some(seconds) = stage.seconds_without_progress(view.now_ms)
            && seconds >= ESTIMATE_DROPPED_AFTER
            && let Some(subject) = &stage.subject
        {
            lines.push(view.dim(&format!("last: {}", clean(subject))));
        }
        lines.extend(
            stage
                .missing
                .iter()
                .map(|m| view.dim(&clean(&m.sentence()))),
        );
        lines.extend(children(stage, view));
    }
    lines
}

/// A finished stage's time and count: `in 31 min: 18,204 sessions`.
fn finished(stage: &Stage) -> String {
    let seconds = match (stage.started, stage.ended) {
        (Some(started), Some(ended)) => ended.unix_ms().saturating_sub(started.unix_ms()),
        _ => 0,
    };
    let mut words = format!(
        "in {}",
        duration(
            u64::try_from(seconds).unwrap_or_default(),
            polylogue_render::DurationUnit::Minute
        )
    );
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
            "{} of {}{}",
            amount_number(stage.done, unit),
            match (stage.estimated, stage.at_least) {
                (true, _) => "about ",
                (_, true) => "more than ",
                _ => "",
            },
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
            duration(
                (seconds * 1000.) as u64,
                polylogue_render::DurationUnit::Minute
            )
        )));
    } else {
        if let Some(rate) = stage.per_second.filter(|rate| *rate > 0.) {
            parts.push(rate_words(rate, unit));
        }
        parts.push(match stage.left_seconds {
            Some(left) => view.bold(&time_left(left)),
            None if stage.total.is_none() => "total not known yet".into(),
            None if stage.rate_seconds.is_none_or(|seconds| seconds < 60.) => {
                "no estimate yet".into()
            }
            None => "rate varying, no estimate".into(),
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
/// one with its count and time left, those to come by name.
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
    for child in &stage.children {
        let name = format!("{:<width$}", clean(&child.name));
        if child.ended.is_some() {
            lines.push(format!(
                "{} {}",
                if child.failed {
                    view.paint("31", "✖")
                } else {
                    view.paint("32", "✓")
                },
                view.dim(&format!("{name}  {}", finished(child)))
            ));
            continue;
        }
        if child.started.is_none() {
            lines.push(view.dim(&format!("· {name}")));
        } else {
            let since = child
                .started
                .map_or(0, |at| view.now_ms.saturating_sub(at.unix_ms()));
            let progress = progress_line(child, view, false).unwrap_or_default();
            lines.push(format!(
                "{} {}",
                view.paint("1;36", "▸"),
                view.bold(
                    format!(
                        "{name}  {:>6}  {progress}",
                        duration(
                            u64::try_from(since).unwrap_or_default(),
                            polylogue_render::DurationUnit::Minute
                        )
                    )
                    .trim_end()
                )
            ));
        }
    }
    lines
}

fn rate_words(rate: f64, unit: Unit) -> String {
    match unit {
        Unit::Bytes => format!("{:.1} MB/s", rate / 1e6),
        unit if rate >= 1000. => format!("{} {}/s", count_words(rate as u64), unit.word()),
        unit if rate >= 10. => format!("{rate:.0} {}/s", unit.word()),
        unit => format!("{} {}/s", decimal(rate), unit.word()),
    }
}

fn archive(status: &Answer, view: &View<'_>, more: &mut bool) -> Vec<String> {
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
        let activity = store.totals.map_or_else(
            || "message and tool counts pending".to_owned(),
            |t| {
                format!(
                    "{} messages · {} tool calls",
                    count_words(t.messages),
                    count_words(t.tool_calls)
                )
            },
        );
        lines.push(format!(
            "{sessions} · {activity} · {} documents",
            count_words(store.documents)
        ));
        if let Some(last) = store.last_summaries {
            lines.push(format!(
                "last published summaries · {} messages · {} tool calls",
                count_words(last.messages),
                count_words(last.tool_calls)
            ));
        }
        if store.sessions_missing_ancestors > 0 {
            lines.push(format!(
                "sessions with a missing parent in their history: {}",
                count_words(store.sessions_missing_ancestors)
            ));
        }
        if store.unapplied_markers > 0 {
            lines.push(format!(
                "{} markers not applied · messages where unapplied_marker:true",
                count_words(store.unapplied_markers)
            ));
        }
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
        if status.caught_up {
            lines.push("search ready".into());
        }
        let log = &store.index_log;
        if log.largest_log_bytes > 0 {
            lines.push(format!(
                "index log: largest {} after a commit",
                polylogue_render::size(log.largest_log_bytes)
            ));
        }
        if log.copies_stopped_short > 0 {
            lines.push(format!(
                "index log: incomplete checkpoints {}",
                count_words(log.copies_stopped_short)
            ));
        }
        if log.truncations_refused > 0 {
            lines.push(format!(
                "index log: busy truncation attempts {}",
                count_words(log.truncations_refused)
            ));
        }
        if log.units_refused > 0 || log.batches_lost > 0 {
            lines.push(format!(
                "index writer: {} units refused, {} batches rolled back with a refused unit and read again",
                count_words(log.units_refused),
                count_words(log.batches_lost)
            ));
        }
        if log.held_seconds > 0.0 {
            lines.push(format!(
                "index log: background writes held for {:.1} s in total",
                log.held_seconds
            ));
        }
    } else if let Some(error) = &status.totals_error {
        lines.push(view.error(&format!("totals unavailable: {error}")));
    }
    let unpriced = &status.prices.unpriced_models;
    if !unpriced.is_empty() {
        let mut models: Vec<_> = unpriced.iter().collect();
        models.sort_by_key(|m| std::cmp::Reverse(m.count));
        let total = models.iter().map(|m| m.count).sum();
        lines.push(format!(
            "Unknown cost in the last 7 days: {} responses",
            count_words(total)
        ));
        for m in models
            .iter()
            .take(if view.details { models.len() } else { 3 })
        {
            lines.push(format!(
                "  {} · {} responses · {}{}",
                clean(&m.model),
                count_words(m.count),
                m.reason.words(),
                m.newest_at
                    .map(|at| format!(" · newest {}", view.time(at)))
                    .unwrap_or_default()
            ));
        }
        if !view.details && models.len() > 3 {
            *more = true;
            lines.push(format!("  {} more price gaps", models.len() - 3));
        }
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
        if !embedding.stopped()
            && let Some(reason) = &embedding.reason
        {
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
                    polylogue_render::exact_count(model.free_tokens_left),
                    polylogue_render::exact_count(model.free_tokens),
                    if model.free_tokens_stated {
                        "stated"
                    } else {
                        "assumed, not stated"
                    },
                    polylogue_render::exact_count(model.tokens_sent),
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
fn files(status: &Answer, view: &View<'_>, more: &mut bool) -> Vec<String> {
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
        first.push_str(&format!(
            " ({}, {} on disk)",
            polylogue_render::size(store.stored_bytes),
            polylogue_render::size(store.disk_bytes)
        ));
    }
    if files.counting {
        first.push_str(&view.dim(" · still being counted"));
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
        origins.sort_by_key(|(_, n, _)| std::cmp::Reverse(*n));
        if !view.details && origins.len() > 3 {
            *more = true;
            lines.push(format!("  {} origins · largest three below", origins.len()));
            origins.truncate(3);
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
        lines.push(view.warning_text(&format!("{} could not be parsed", count_words(failed))));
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

/// With `--details`: each origin's parser by the number of its last part,
/// the origin's own reader; the JSON reply has every part.
fn readers(status: &Answer) -> Vec<String> {
    status
        .version
        .parsers
        .iter()
        .map(|(origin, version)| {
            let own = version.rsplit(['=', ',']).next().unwrap_or_default();
            format!("{} {}", clean(origin), clean(own))
        })
        .collect()
}

/// With `--details`: each budgeted component's use of its fixed size, then
/// the process's memory and its cgroup's events and pressure. An unknown
/// figure is said to be unknown.
fn memory(status: &Answer) -> Vec<String> {
    let Some(memory) = &status.memory else {
        return Vec::new();
    };
    let known =
        |figure: Option<u64>| figure.map_or_else(|| "unknown".to_owned(), polylogue_render::size);
    let mut lines: Vec<String> = memory
        .components
        .iter()
        .map(|part| {
            let size = match (part.used_bytes, part.limit_bytes) {
                (Some(used), Some(limit)) => format!(
                    "{} of {}",
                    polylogue_render::size(used),
                    polylogue_render::size(limit)
                ),
                (used, limit) => known(used.or(limit)),
            };
            format!("{} · {size}", clean(&part.name))
        })
        .collect();
    let process = &memory.process;
    lines.push(format!(
        "process · {} anonymous · {} file · {} swap · {} peak resident",
        known(process.anonymous_bytes),
        known(process.file_bytes),
        known(process.swap_bytes),
        known(process.peak_resident_bytes)
    ));
    if let Some(group) = &process.cgroup {
        let count =
            |figure: Option<u64>| figure.map_or_else(|| "unknown".to_owned(), |n| n.to_string());
        let percent = |figure: Option<f64>| {
            figure.map_or_else(|| "unknown".to_owned(), |p| format!("{p:.2}%"))
        };
        lines.push(format!(
            "cgroup · {} high · {} max · {} oom · {} oom kills · pressure {} some, {} full (10 s)",
            count(group.high_events),
            count(group.max_events),
            count(group.oom_events),
            count(group.oom_kill_events),
            percent(group.pressure_some_avg10),
            percent(group.pressure_full_avg10)
        ));
    }
    lines
}

fn running(status: &Answer, view: &View<'_>) -> Vec<String> {
    let Some(running) = &status.running else {
        return Vec::new();
    };
    match running {
        RunningSessions::Measured { sessions, .. } if !sessions.is_empty() => {
            let mut lines = vec![running.line(view.now_ms)];
            if !view.details {
                return lines;
            }
            for session in sessions {
                use polylogue_model::live::LiveState;
                let mark = match session.state {
                    LiveState::Waiting => "◆",
                    LiveState::Working => "●",
                    _ => "○",
                };
                let age = session
                    .since
                    .map(|since| {
                        duration(
                            u64::try_from(view.now_ms.saturating_sub(since)).unwrap_or_default(),
                            polylogue_render::DurationUnit::Minute,
                        )
                    })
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
                if let Some(count) = session.edited_files.filter(|count| *count > 0) {
                    detail.push(format!(
                        "{} {} edited",
                        count,
                        if count == 1 { "file" } else { "files" }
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
        .filter(|rule| view.details || rule.held.is_some())
        .map(|rule| {
            if let Some(hold) = &rule.held {
                return view.warning(&format!(
                    "{} · by {} · held: {}",
                    clean(&rule.name),
                    clean(&rule.author),
                    clean(&hold.reason)
                ));
            }
            let fired = rule.last_fired.map_or_else(
                || "never fired".to_owned(),
                |at| {
                    format!(
                        "last fired {} ago",
                        duration(
                            u64::try_from(view.now_ms.saturating_sub(at.unix_ms()))
                                .unwrap_or_default(),
                            polylogue_render::DurationUnit::Minute
                        )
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
    lines.extend(held.iter().map(|signal| {
        view.warning(&format!(
            "{} held: {}",
            clean(signal.id.as_deref().unwrap_or("notices")),
            clean(&signal.reason)
        ))
    }));
    lines
}

/// The writes waiting to be made; those that failed are problems.
fn pending(status: &Answer) -> Vec<String> {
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
    if parts.is_empty() {
        Vec::new()
    } else {
        vec![format!("{} awaiting a write", parts.join(" · "))]
    }
}

/// Observation time is on the capture clock. Indexed activity is a
/// transcript time, not the commit time or a measure of processing delay.
fn origin_activity(status: &Answer, view: &View<'_>, more: &mut bool) -> Vec<String> {
    let mut counts = std::collections::BTreeMap::<&str, Vec<String>>::new();
    if let Some(files) = &status.files {
        for row in &files.counts {
            let label = match row.state {
                FileState::Read => "parsed",
                FileState::Side => "side",
                FileState::Growing => "partial",
                FileState::NoReader => "no reader",
                FileState::Failed => "failed",
                FileState::Refused => "refused",
                FileState::UnknownOrigin => "unknown origin",
                FileState::NotRead => "pending",
                FileState::ReadAgain => "pending reparse",
                FileState::NewLines => "pending new lines",
            };
            counts
                .entry(&row.origin)
                .or_default()
                .push(format!("{} {label}", count_words(row.count)));
        }
    }
    if status.origins.is_empty() {
        return Vec::new();
    }
    let mut lines = vec!["Source coverage · provider history may be incomplete".into()];
    let mut origins: Vec<_> = status.origins.iter().collect();
    if !view.details && origins.len() > 3 {
        let total = origins.len();
        origins.sort_by_key(|row| {
            (
                row.failed == 0 && row.reason.is_none(),
                std::cmp::Reverse(row.unrecognized),
                std::cmp::Reverse(row.newest),
            )
        });
        let affected = origins
            .iter()
            .take_while(|row| row.failed > 0 || row.reason.is_some())
            .count();
        origins.truncate(affected.max(3));
        if origins.len() < total {
            *more = true;
            lines.push(format!(
                "{} of {total} origins shown · failures first",
                origins.len()
            ));
        }
    }
    for row in origins {
        let name = row.origin.as_str();
        let time = |at: Option<polylogue_model::Timestamp>| {
            at.map(|t| view.time(t.unix_ms()))
                .unwrap_or_else(|| "unknown".into())
        };
        let reason = row
            .reason
            .as_deref()
            .map(|r| format!(" ({})", clean(r)))
            .unwrap_or_default();
        lines.push(format!(
            "  {} · {}{reason} · observed {} · indexed activity {} · {} files · {} sessions · {} unrecognized",
            clean(name), row.state, time(row.newest), time(row.newest_active), count_words(row.files), count_words(row.sessions), count_words(row.unrecognized)
        ));
        if let Some(parts) = counts.get(name) {
            lines.push(view.dim(&format!("    {}", parts.join(" · "))));
        }
    }
    lines
}

/// The sources the daemon watches, from each machine's last full walk: a
/// line naming the walk, then one per root with the origins whose files it
/// collected, its state, and its files collected, ignored by reason and
/// unrecognized.
fn sources(status: &Answer, view: &View<'_>, more: &mut bool) -> Vec<String> {
    use crate::protocol::status::{SourceCoverage, SourceWalks};
    use polylogue_model::capture::{Accessibility, Classification};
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
    for (instance, contact) in &status.extensions {
        let mut line = format!(
            "{} · checked for imports {}",
            clean(instance),
            view.time(contact.at_ms)
        );
        if let Some(revision) = &contact.revision {
            line.push_str(&format!(" · build {}", clean(revision)));
            if status
                .version
                .revision
                .as_ref()
                .is_some_and(|ours| ours != revision)
            {
                line.push_str(" (differs from daemon)");
            }
        }
        lines.push(line);
        if let Some(installed) = &contact.installed_version {
            let comparison = format!(
                "installed {} · latest capture {}",
                clean(installed),
                contact
                    .capture_version
                    .as_deref()
                    .map(clean)
                    .unwrap_or_else(|| "unknown".into())
            );
            lines.push(if contact.version_mismatch == Some(true) {
                view.warning(&format!("  Extension version mismatch · {comparison}"))
            } else {
                format!("  {comparison}")
            });
        }
        if !view.details && contact.problems.len() > 1 {
            *more = true;
            lines.push(format!(
                "  {} recent extension problems, latest below",
                contact.problems.len()
            ));
        }
        let problems = if view.details {
            contact.problems.as_slice()
        } else {
            contact
                .problems
                .iter()
                .max_by_key(|problem| problem.at)
                .map_or(&[][..], std::slice::from_ref)
        };
        for problem in problems {
            lines.push(format!(
                "  {} · {}",
                view.time(problem.at.unix_ms()),
                clean(&problem.text)
            ));
        }
    }
    if let Some(source) = &status.sources {
        if !source.watching {
            lines.push("Live source capture disabled".into());
        }
        lines.extend(origin_activity(status, view, more));
        if matches!(source.walks, SourceWalks::NotObserved) {
            lines.push("No source walk recorded".into());
        }
    }
    if let Some(note) = status
        .sources
        .as_ref()
        .and_then(|source| source.drive_revisions.note())
    {
        lines.push(note);
    }
    let Some(SourceCoverage {
        walks: SourceWalks::Observed { machines },
        ..
    }) = &status.sources
    else {
        return lines;
    };
    for coverage in machines {
        // The machine is named only where the archive holds several walks.
        let walked = format!("walked {}", view.time(coverage.observed_at.unix_ms()));
        lines.push(view.dim(&if machines.len() > 1 {
            format!("{walked} on {}", clean(&coverage.machine))
        } else {
            walked
        }));
        if !view.details {
            *more = true;
            lines.push(format!("{} watched roots", coverage.roots.len()));
        }
        for root in &coverage.roots {
            if !view.details
                && root.error.is_none()
                && matches!(
                    root.status,
                    Accessibility::Accessible | Accessibility::Absent
                )
            {
                continue;
            }
            let shown = clean(&root.path);
            let mut parts = vec![if root.origins.is_empty() {
                shown
            } else {
                let names: Vec<_> = root.origins.iter().map(|name| clean(name)).collect();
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
            if !view.details {
                lines.push(parts.join(" · "));
                continue;
            }
            let collected = root.collected;
            let unrecognized = root.unrecognized;
            let mut ignored = std::collections::BTreeMap::<&str, u64>::new();
            for entry in &root.entries {
                if entry.class == Classification::Ignored {
                    *ignored
                        .entry(entry.reason.as_deref().unwrap_or("ignored"))
                        .or_default() += entry.files;
                }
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
                        _ => {
                            let example = entry.example.as_deref().filter(|e| *e != entry.pattern);
                            format!(
                                "{} {}{}",
                                count_words(entry.files),
                                clean(&entry.pattern),
                                example.map_or(String::new(), |e| format!(" ({})", clean(e)))
                            )
                        }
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

fn capture_faults(status: &Answer, view: &View<'_>, more: &mut bool) -> Vec<String> {
    use polylogue_store::CaptureFaultCategory;
    let Some(store) = &status.store else {
        return Vec::new();
    };
    let mut faults: Vec<_> = store.capture_faults.iter().collect();
    let mut lines = Vec::new();
    if !view.details && faults.len() > 3 {
        faults.sort_by_key(|fault| std::cmp::Reverse(fault.count));
        *more = true;
        lines.push(format!(
            "{} recorded faults · largest three groups",
            count_words(faults.iter().map(|fault| fault.count).sum())
        ));
        faults.truncate(3);
    }
    lines.extend(faults.into_iter().map(|fault| {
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
    }));
    lines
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
    let seconds = |seconds: f64| {
        duration(
            (seconds * 1000.) as u64,
            polylogue_render::DurationUnit::Minute,
        )
    };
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

/// Kinds of thread `COUNTERS` names, most CPU first.
const THREAD_KINDS_SHOWN: usize = 8;

/// With `--details`, the daemon process since it started: its CPU,
/// seconds per pipeline stage, CPU per kind of thread, the index
/// writer's work and the oldest current parse wait.
fn counters(status: &Answer, now_ms: i64) -> Vec<String> {
    let Some(counters) = &status.counters else {
        return Vec::new();
    };
    let process = &counters.process;
    let mut lines = Vec::new();
    let mut parts = Vec::new();
    if let Some(cpu) = process.cpu_seconds {
        parts.push(format!("CPU {} s", decimal(cpu)));
    }
    if !parts.is_empty() {
        lines.push(format!("process {}", parts.join(" · ")));
    }
    let mut reads = Vec::new();
    if let Some(log) = process.index_log_bytes {
        reads.push(format!("index log {}", polylogue_render::size(log)));
    }
    reads.push(match &process.oldest_read {
        Some(read) => format!(
            "oldest read open {} s on {}",
            decimal(read.seconds),
            clean(&read.thread)
        ),
        None => "no read open".to_owned(),
    });
    lines.push(reads.join(" · "));
    let stages: Vec<String> = process
        .stage_seconds
        .iter()
        .filter(|(_, seconds)| **seconds > 0.)
        .map(|(stage, seconds)| format!("{} {} s", clean(stage), decimal(*seconds)))
        .collect();
    if !stages.is_empty() {
        lines.push(format!("stages {}", stages.join(" · ")));
    }
    let mut kinds: Vec<_> = process.threads.iter().collect();
    kinds.sort_by(|a, b| {
        b.cpu_seconds
            .unwrap_or(0.)
            .total_cmp(&a.cpu_seconds.unwrap_or(0.))
    });
    let shown: Vec<String> = kinds
        .iter()
        .take(THREAD_KINDS_SHOWN)
        .filter_map(|kind| {
            let cpu = kind.cpu_seconds?;
            let name = clean(kind.kind.strip_prefix("polylogue-").unwrap_or(&kind.kind));
            let count = if kind.started > 1 {
                format!(" ×{}", kind.started)
            } else {
                String::new()
            };
            Some(format!("{name}{count} {} s", decimal(cpu)))
        })
        .collect();
    if !shown.is_empty() {
        let more = kinds.len().saturating_sub(THREAD_KINDS_SHOWN);
        let more = if more > 0 {
            format!(" · {more} more kinds")
        } else {
            String::new()
        };
        lines.push(format!("thread CPU {}{more}", shown.join(" · ")));
    }
    if counters.writer.messages > 0 || counters.writer.statements > 0 {
        lines.push(format!("index writer {}", counters.writer));
    }
    let report = &status.loop_status.since_start;
    if let Some(ms) = report.max_parse_wait_ms {
        let reason = report
            .max_parse_wait_reason
            .as_deref()
            .map(|reason| format!(" ({reason})"))
            .unwrap_or_default();
        lines.push(format!(
            "longest completed parse wait {}{reason}",
            duration(ms, polylogue_render::DurationUnit::Second)
        ));
    }
    if let Some(wait) = &status.loop_status.parse_wait {
        let ms = u64::try_from(now_ms.saturating_sub(wait.since.unix_ms())).unwrap_or_default();
        lines.push(format!(
            "longest wait to be parsed {} so far ({})",
            duration(ms, polylogue_render::DurationUnit::Second),
            wait.reason
        ));
    }
    lines
}

/// Keep historical warnings separate from the current verdict. Repeated
/// retries of a single failure can occupy the entire log window.
fn recent(status: &Answer, view: &View<'_>) -> Vec<String> {
    let shown = &status.recent_log;
    if !view.whole_log && !view.details {
        let warnings = shown
            .iter()
            .filter(|record| matches!(record.priority, Priority::Warning | Priority::Error))
            .count();
        return if warnings == 0 {
            Vec::new()
        } else {
            vec![format!(
                "{warnings} warning or error records · `polylogue status --log`"
            )]
        };
    }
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
                Priority::Notice | Priority::Info => clean(&record.text),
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
        let width = if self.width == usize::MAX && !self.details {
            120
        } else {
            self.width
        };
        width.saturating_sub(LABEL)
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
        Unit::Bytes => polylogue_render::size(n),
        unit => format!("{} {}", count_words(n), unit.word()),
    }
}

/// [`amount`] without the unit's word, which the total after it carries.
fn amount_number(n: u64, unit: Unit) -> String {
    match unit {
        Unit::Bytes => polylogue_render::size(n),
        _ => count_words(n),
    }
}

#[cfg(test)]
mod tests;
