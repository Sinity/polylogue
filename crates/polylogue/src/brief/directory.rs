//! The brief for a directory: what an agent starting, resuming or
//! compacting a session there needs.

use super::fit::{Fitter, Item, Quote};
use super::notes::{
    day, note_item, operator_note_ids, operator_notes, selected_note, unjudged_other_annotations,
};
use super::{BriefContext, PreparedBrief, StartSource, delivered, first_line, pages};
use crate::daemon::query::annotations;
use polylogue_model::user::LeftOut;
use polylogue_model::{DeliveryEvent, Reference, SessionId, Timestamp};
use polylogue_store::{Reader, ScopeSession, StoreError};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// The directories a working directory belongs to: itself and, when it is
/// inside a Git checkout, the checkout's root.
pub(super) fn scope_dirs(cwd: &Path) -> Vec<String> {
    let mut dirs = vec![cwd.to_string_lossy().into_owned()];
    if let Some(root) = git_identity::repository_of(cwd) {
        let root = root.to_string_lossy().into_owned();
        if !dirs.contains(&root) {
            dirs.push(root);
        }
    }
    dirs
}

/// "Here" for a directory brief: [`scope_dirs`], then every other worktree
/// sharing the checkout's Git directory, found by reading Git's own files
/// (no Git process), in path order.
pub(super) fn repository_dirs(cwd: &Path) -> Vec<String> {
    let mut dirs = scope_dirs(cwd);
    if let Some(root) = git_identity::repository_of(cwd) {
        for tree in worktrees_of(&root) {
            let tree = tree.to_string_lossy().into_owned();
            if !dirs.contains(&tree) {
                dirs.push(tree);
            }
        }
    }
    dirs
}

/// The working trees of the repository whose checkout is `root`: the main
/// one and each linked worktree Git lists under `<common>/worktrees/*/gitdir`.
/// An unreadable or missing file leaves that tree out, never the brief.
fn worktrees_of(root: &Path) -> Vec<PathBuf> {
    let dot_git = root.join(".git");
    let common = if dot_git.is_dir() {
        dot_git
    } else {
        let Some(own) = std::fs::read_to_string(&dot_git)
            .ok()
            .and_then(|text| Some(root.join(text.trim().strip_prefix("gitdir:")?.trim())))
        else {
            return Vec::new();
        };
        match std::fs::read_to_string(own.join("commondir")) {
            Ok(common) => own.join(common.trim()),
            Err(_) => return Vec::new(),
        }
    };
    let common = common.canonicalize().unwrap_or(common);
    let mut trees = Vec::new();
    // A bare repository has no main working tree.
    if common.file_name().is_some_and(|name| name == ".git")
        && let Some(main) = common.parent()
    {
        trees.push(main.to_path_buf());
    }
    for entry in std::fs::read_dir(common.join("worktrees"))
        .into_iter()
        .flatten()
        .flatten()
    {
        if let Ok(gitdir) = std::fs::read_to_string(entry.path().join("gitdir"))
            && let Some(tree) = Path::new(gitdir.trim()).parent()
            && tree.is_dir()
        {
            trees.push(tree.to_path_buf());
        }
    }
    trees.sort();
    trees
}

/// Names the sibling worktree each session worked in: the deepest of
/// `dirs` beyond the caller's own `scope` that holds its directory.
fn label_worktrees(sessions: &mut [ScopeSession], scope: &[String], dirs: &[String]) {
    let under = |dir: &str, root: &str| Path::new(dir).starts_with(Path::new(root));
    let own = scope.last();
    for s in sessions {
        let Some(cwd) = s.session.cwd.as_deref() else {
            continue;
        };
        if own.is_some_and(|root| under(cwd, root)) {
            continue;
        }
        s.worktree = dirs
            .iter()
            .filter(|tree| !scope.contains(tree) && under(cwd, tree))
            .max_by_key(|tree| tree.len())
            .and_then(|tree| Path::new(tree).file_name())
            .map(|name| name.to_string_lossy().into_owned());
    }
}

/// A last answer that is one JSON object, or ends in a fenced JSON block
/// holding one: its top-level scalar fields as `key: value`, in order.
fn structured_answer(text: &str) -> Option<Vec<String>> {
    let trimmed = text.trim();
    let json = if trimmed.starts_with('{') {
        trimmed
    } else {
        let body = trimmed.strip_suffix("```")?;
        let start = body.rfind("```json")?;
        body[start + "```json".len()..].trim()
    };
    let serde_json::Value::Object(fields) = serde_json::from_str(json).ok()? else {
        return None;
    };
    let lines: Vec<String> = fields
        .iter()
        .filter_map(|(key, value)| {
            let value = match value {
                serde_json::Value::String(text) => text.clone(),
                serde_json::Value::Number(n) => n.to_string(),
                serde_json::Value::Bool(b) => b.to_string(),
                serde_json::Value::Null => "null".into(),
                _ => return None,
            };
            Some(format!("{key}: {value}"))
        })
        .collect();
    Some(lines)
}

/// Repository names known without looking up recorded sessions.
pub(super) fn repo_names(dirs: &[String]) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    // Inside a checkout, only its root names a repository; elsewhere the
    // directory itself does.
    let named = if dirs.len() > 1 { &dirs[1..] } else { dirs };
    for d in named {
        if let Some(name) = Path::new(d).file_name().and_then(|n| n.to_str()) {
            names.push(name.to_owned());
        }
        // A checkout in `<project>/repo` is named after the project.
        if Path::new(d).file_name().is_some_and(|n| n == "repo")
            && let Some(project) = Path::new(d)
                .parent()
                .and_then(Path::file_name)
                .and_then(|n| n.to_str())
        {
            names.push(project.to_owned());
        }
    }
    names.retain(|n| n != "repo");
    names
}

/// The deliveries that set the point a resume or compaction brief reports
/// changes since, once delivered: session briefs, messages and other hand-overs to
/// the session do not.
const BRIEF_EVENTS: [polylogue_model::DeliveryEvent; 3] = [
    polylogue_model::DeliveryEvent::SessionStart,
    polylogue_model::DeliveryEvent::Resume,
    polylogue_model::DeliveryEvent::Compaction,
];

/// The latest brief a session received: when, and the archive's write
/// counter then. Annotations written after it are the next brief's delta.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LastBrief {
    at: Timestamp,
    seq: i64,
}

/// The latest brief `recipient` was delivered: committed, or a hook's
/// receipt still queued for the writer. A brief exists as a delivery only
/// once its hook has handed it over, so every brief found was delivered.
fn last_brief(
    reader: &Reader<'_>,
    pending: &[polylogue_model::user::UserRequest],
    recipient: &str,
) -> Result<Option<LastBrief>, StoreError> {
    use polylogue_model::user::UserWrite;
    let committed = reader
        .last_handover(recipient, &BRIEF_EVENTS)?
        .map(|delivery| LastBrief {
            at: delivery.at,
            // Notes are counted by authored.db's commits. A delivery whose
            // read position was not recorded counts from its own commit.
            seq: delivery
                .read_position
                .as_ref()
                .map_or(delivery.seq, |position| position.authored),
        });
    let mut queued = None;
    for request in pending.iter().rev() {
        if let UserWrite::Delivered(delivery) = &request.write
            && delivery.recipient_id.as_deref() == Some(recipient)
            && BRIEF_EVENTS.contains(&delivery.event)
            && let Some(position) = &delivery.read_position
            && !reader.delivery_recorded_for(&request.id, recipient)?
        {
            queued = Some(LastBrief {
                at: request.at,
                seq: position.authored,
            });
            break;
        }
    }
    Ok(LastBrief::newest(committed, queued))
}

/// One key's recorded runs: count, total and longest; calls with no
/// result or no usable clocks are counted beside them, never as durations.
fn command_time_line(c: &polylogue_store::measure::time::CommandTime) -> String {
    let ms =
        |ms: i64| polylogue_render::duration(ms as u64, polylogue_render::DurationUnit::Second);
    let mut line = if c.timed == 0 {
        format!("{}: no timed run", c.key)
    } else {
        format!(
            "{}: {} timed, {} total, longest {}",
            c.key,
            c.timed,
            ms(c.total_ms),
            ms(c.longest_ms)
        )
    };
    if c.no_result > 0 {
        write!(line, "; {} without a result", c.no_result).expect("writing to a String");
    }
    if c.untimed > 0 {
        write!(line, "; {} untimed", c.untimed).expect("writing to a String");
    }
    line
}

impl LastBrief {
    /// The later of two.
    fn newest(a: Option<Self>, b: Option<Self>) -> Option<Self> {
        match (a, b) {
            (Some(a), Some(b)) => Some(if b.at > a.at { b } else { a }),
            (a, b) => a.or(b),
        }
    }
}

/// Up to eight recent sessions here, as references alone.
pub(super) fn compact(
    brief: &BriefContext<'_, '_>,
    cwd: &Path,
    budget: u64,
) -> Result<PreparedBrief, StoreError> {
    const RECENT: usize = 8;
    let dirs = repository_dirs(cwd);
    let reader = brief.reader;
    let mut fit = Fitter::new(
        budget,
        "Recent archive references for this directory.\n".into(),
    );
    let ids = reader.recent_ids(&dirs, RECENT + 1)?;
    let more = ids.len() > RECENT;
    fit.section(
        "Recent sessions:",
        ids.into_iter().take(RECENT).map(|session| {
            let reference = Reference::Session(session).to_string();
            Item::new(reference.clone(), vec![reference])
        }),
        "recent sessions",
        "polylogue here",
    );
    if more {
        fit.left_out.push(match reader.count_under(&dirs) {
            Ok(total) => LeftOut {
                item: format!("{} older sessions", total - RECENT),
                reason: "outside the compact recent selection".into(),
            },
            Err(StoreError::ReadDeadlineExceeded) => {
                fit.pointers.push("More sessions, count unavailable before the deadline. Expand with `polylogue here`.".into());
                LeftOut {
                    item: "older sessions (count unavailable)".into(),
                    reason: "deadline".into(),
                }
            }
            Err(error) => return Err(error),
        });
    }
    let mut prepared = fit.finish(DeliveryEvent::SessionBrief, "")?;
    prepared.empty = prepared.refs.is_empty() && prepared.left_out.is_empty();
    Ok(prepared)
}

/// The methods whose conditions all hold here, and how many could not be
/// assessed.
fn methods(
    brief: &BriefContext<'_, '_>,
    cwd: &Path,
) -> Result<(Vec<Item<'static>>, usize), StoreError> {
    use crate::daemon::query::{self, QueryRequest};
    use polylogue_model::read::Applicability;
    let reader = brief.reader;
    let candidates = annotations::list(reader, REVIEWED_METHODS, brief.context)?;
    if candidates.is_empty() {
        return Ok((Vec::new(), 0));
    }
    let store_error = |failure| annotations::store_error(&failure, REVIEWED_METHODS);
    let request = QueryRequest::new("", std::sync::Arc::clone(brief.context));
    let mut options = query::execution_options(reader, &request, 0).map_err(store_error)?;
    options.here = Some(crate::daemon::here::scope(cwd, reader).map_err(store_error)?);
    let mut items = Vec::new();
    let mut unknown = 0;
    for note in candidates {
        if note
            .fact
            .valid_until
            .is_some_and(|until| until <= Timestamp::from(brief.context.clock.now))
        {
            continue;
        }
        let reference = note.fact.reference().to_string();
        let method = serde_json::from_value(note.fact.value.unwrap_or_default())
            .map_err(StoreError::stored_data)?;
        match reader.assess_method(&method, "here", &options)?.state {
            Applicability::Applicable => items.push(Item::new(
                format!(
                    "{}  by {} via {}  {reference}",
                    note.fact.key.unwrap_or_default(),
                    note.fact.author,
                    note.fact.via.as_str(),
                ),
                vec![reference],
            )),
            Applicability::Unassessed => unknown += 1,
            Applicability::NotApplicable => {}
        }
    }
    Ok((items, unknown))
}

const REVIEWED_METHODS: &str =
    "kind:method current:true (author:operator OR (agent:true judged:accepted))";

/// What the latest compaction dropped, as far as its boundary says.
fn compaction_boundary(
    reader: &Reader<'_>,
    session: &SessionId,
) -> Result<Item<'static>, StoreError> {
    use polylogue_store::items::ItemLookup;
    let mut refs = vec![Reference::Session(session.clone()).to_string()];
    let none = |refs| Item::new("no recorded compaction boundary".into(), refs);
    let Some(state) = reader.item_state(session)? else {
        return Ok(none(refs));
    };
    let Some(i) = reader.item_find(
        state.session_pk,
        ItemLookup::Compaction,
        0..state.entries,
        false,
    )?
    else {
        return Ok(none(refs));
    };
    let rows = reader.item_window(state.session_pk, i..i + 1, true, 1, |_| true)?;
    let ids = rows
        .first()
        .and_then(|row| row.entry.compaction.as_ref())
        .map(|boundary| boundary.evicted.as_slice())
        .unwrap_or_default();
    // A boundary alone does not say which earlier messages were kept.
    let Some((first, rest)) = ids.split_first() else {
        return Ok(Item::new(
            "not available (the boundary names no dropped messages)".into(),
            refs,
        ));
    };
    let first = Reference::Message(first.clone()).to_string();
    let mut line = format!("{} recorded messages, first {first}", ids.len());
    refs.push(first);
    if let Some(last) = rest.last() {
        let last = Reference::Message(last.clone()).to_string();
        write!(line, ", last {last}").expect("writing to a String");
        refs.push(last);
    }
    Ok(Item::new(line, refs))
}

/// The session's own plan, failed calls and dropped messages, for the brief
/// after its compaction.
fn after_compaction<'a>(fit: &mut Fitter<'a>, brief: &BriefContext<'a, '_>, id: &SessionId) {
    let reader = brief.reader;
    let pull = format!("polylogue session:{id} read");
    if let Some(Some((reference, plan))) =
        fit.read(reader, "latest plan", || reader.latest_plan(id))
    {
        let reference = reference.to_string();
        fit.section(
            "Latest recorded plan, as the tool call gave it:",
            [
                Item::new(reference.clone(), vec![reference.clone()]).quoting(Quote {
                    text: polylogue_render::terminal::json(&plan, false),
                    pull: format!("polylogue {reference} read"),
                    ..Quote::default()
                }),
            ],
            "latest plan",
            &pull,
        );
    }
    if let Some(Some(summary)) = fit.read(reader, "recent failures", || reader.session_summary(id))
    {
        fit.section(
            FAILED_CALLS,
            failed_calls(summary.failed_calls),
            "failed tool calls",
            &pull,
        );
    }
    if let Some(item) = fit.read(reader, "compaction boundary", || {
        compaction_boundary(reader, id)
    }) {
        fit.section(
            "Messages dropped by compaction:",
            [item],
            "compaction boundary",
            &pull,
        );
    }
}

pub(super) const FAILED_CALLS: &str =
    "Failed calls in the latest exchange, with the outcome recorded for each:";

pub(super) fn failed_calls(calls: Vec<(Reference, String)>) -> Vec<Item<'static>> {
    calls
        .into_iter()
        .map(|(reference, text)| {
            Item::new(format!("{text}  {reference}"), vec![reference.to_string()])
        })
        .collect()
}

/// How many of the latest calls the command durations are read from. A
/// repository's sessions can hold hundreds of thousands, and reading them
/// all left no time for the sections after this one.
const TIMED_CALLS: usize = 2_000;

/// What an agent starting work in `cwd` needs.
pub(super) fn session_start<'a>(
    brief: &BriefContext<'a, '_>,
    cwd: &Path,
    session: Option<&SessionId>,
    source: StartSource,
    budget: u64,
) -> Result<PreparedBrief, StoreError> {
    let BriefContext {
        reader,
        delivery_id,
        context,
        ..
    } = *brief;
    let zone = context.clock.day.zone();
    let now: Timestamp = context.clock.now.into();
    let dirs = repository_dirs(cwd);
    let here = cwd.display().to_string();
    let me = session.map(ToString::to_string);

    // On resume and after compaction, only what changed since this
    // session's last delivered brief, committed or still queued.
    let previous = match (source, &me) {
        (StartSource::Resume | StartSource::Compact, Some(recipient)) => {
            last_brief(reader, brief.pending_deliveries, recipient)?
        }
        _ => None,
    };
    let since = previous.map(|p| p.seq);
    let mut header = format!(
        "{}Polylogue brief for {here}{}\n",
        first_line("brief", delivery_id),
        delivered(delivery_id)
    );
    let gap = brief.coverage.and_then(|coverage| {
        coverage
            .missing
            .iter()
            .find(|item| !item.is_note())
            .map(polylogue_model::missing::Missing::sentence)
    });
    header.push_str(&match (brief.coverage, gap) {
        (_, Some(reason)) => format!(
            "The archive has not caught up yet: {reason}. `polylogue status` shows the rest.\n"
        ),
        (Some(_), None) => {
            "The archive had caught up with its inputs when this brief was made.\n".into()
        }
        (None, None) => "Whether the archive is behind was not read for this brief; `polylogue status` shows it.\n".into(),
    });
    if let Some(p) = &previous {
        writeln!(
            header,
            "Changes since your last brief at {}.",
            day(Some(p.at), zone)
        )
        .expect("writing to a String");
    }
    let mut fit = Fitter::new(budget, header);
    fit.without_deadline = Some(format!(
        "polylogue brief --cwd {} --deadline none",
        polylogue_render::shell_quote(&here)
    ));
    let prompts = match &me {
        Some(s) if source == StartSource::Compact => fit
            .read(reader, "operator prompts", || reader.prompts(s))
            .unwrap_or_default(),
        _ => Vec::new(),
    };
    // Resolve directory, checkout and recipient notes before exhaustive
    // reads. A slow repository lookup cannot erase the known scope.
    let mut targets: Vec<Reference> = dirs.iter().cloned().map(Reference::Cwd).collect();
    targets.extend(
        repo_names(&scope_dirs(cwd))
            .into_iter()
            .map(Reference::Repo),
    );
    if let Some(s) = session {
        targets.push(Reference::Session(s.clone()));
    }
    let mut notes = fit
        .read(reader, "operator notes", || {
            operator_note_ids(reader, targets.clone(), since, context)
        })
        .unwrap_or_default();
    let live = fit.read(reader, "live sessions", || {
        reader.live_under(&dirs, me.as_deref(), now.unix_ms())
    });
    let recent = fit.read(reader, "recent sessions", || {
        reader.sessions_under(&dirs, me.as_deref(), previous.map(|p| p.at))
    });
    // Empty after excluding the receiver or applying the delivery delta
    // says nothing about the original directory population.
    let no_sessions = recent.as_ref().is_some_and(|rows| rows.is_empty())
        && ((me.is_none() && previous.is_none())
            || fit
                .read(reader, "directory membership", || {
                    reader.recent_ids(&dirs, 1)
                })
                .is_some_and(|ids| ids.is_empty()));
    let mut recent = recent.unwrap_or_default();
    label_worktrees(&mut recent, &scope_dirs(cwd), &dirs);
    if let Some(repos) = fit.read(reader, "repository scope", || reader.repos_under(&dirs)) {
        let extra: Vec<_> = repos
            .into_iter()
            .map(Reference::Repo)
            .filter(|r| !targets.contains(r))
            .collect();
        if !extra.is_empty() {
            targets.extend(extra.iter().cloned());
            if let Some(additional) = fit.read(reader, "repository notes", || {
                operator_note_ids(reader, extra, since, context)
            }) {
                let mut known: std::collections::HashSet<_> = notes.iter().cloned().collect();
                notes.extend(additional.into_iter().filter(|r| known.insert(r.clone())));
            }
        }
    }
    let scope = targets
        .iter()
        .map(|reference| {
            format!(
                "about:{}",
                serde_json::to_string(&reference.to_string()).expect("reference serializes")
            )
        })
        .collect::<Vec<_>>()
        .join(" OR ");
    let annotations_line = |which: &str| {
        format!(
            "polylogue {}",
            polylogue_render::shell_quote(&format!("annotations where {which} ({scope})"))
        )
    };
    let here_line = |rest: &str| {
        format!(
            "polylogue {}",
            polylogue_render::shell_quote(&format!("cwd:{}{rest}", annotations::quoted(&here)))
        )
    };

    // A harness session a hook starts may hold no Polylogue instructions;
    // a caller that asks for a brief already reads the tool's.
    let with_manual = delivery_id.is_some() && source != StartSource::Resume;
    if with_manual {
        write!(fit.header, "\nAgent manual:\n{}\n", crate::explain::text())
            .expect("writing to a String");
    }
    if no_sessions {
        writeln!(
            fit.header,
            "No session is recorded for this directory: {here}."
        )
        .expect("writing to a String");
    }
    if let Some(id) = session
        && source == StartSource::Compact
    {
        fit.newest_whole(
            "The prompts the operator typed in this session, oldest first:",
            prompts.into_iter().map(|p| prompt_item(p, zone)).collect(),
            "operator prompts",
            &format!(
                "polylogue {}",
                polylogue_render::shell_quote(&format!("messages where role:user session:{id}"))
            ),
        );
        after_compaction(&mut fit, brief, id);
    }

    fit.section(
        "Notes the operator wrote or accepted (recheck what they say of the code):",
        notes.into_iter().map(|reference| {
            let line = Reference::Annotation(reference.clone()).to_string();
            Item::new(line.clone(), vec![line]).reading(move || {
                note_item(reader, &selected_note(reader, &reference)?, true, context)
            })
        }),
        "operator notes",
        &annotations_line("author:operator"),
    );
    if let Some(pages) = fit.read(reader, "pages", || pages::scoped(brief, &targets)) {
        fit.section("Pages here:", pages, "pages", "polylogue pages");
    }
    if let Some((methods, unknown)) = fit.read(reader, "method checks", || methods(brief, cwd)) {
        fit.section(
            "Methods that apply here:",
            methods,
            "methods",
            "polylogue 'annotations where kind:method applies:here' read",
        );
        if unknown > 0 {
            fit.pointers.push(format!(
                "{unknown} methods whose conditions could not be checked here: `polylogue 'annotations where {REVIEWED_METHODS}' read`"
            ));
        }
    }
    if let Some(live) = live {
        fit.section(
            "Other agents working here now, each with its last event:",
            live.iter().map(|peer| live_item(peer, now.unix_ms(), zone)),
            "live sessions",
            "polylogue running",
        );
    }
    let beads = fit
        .read(reader, "open Beads", || reader.open_beads(&dirs))
        .unwrap_or_default();
    fit.section(
        "Tasks sessions here last claimed, with no close or release seen; their tracker was not checked. When the session was last active:",
        beads.into_iter().map(|b| {
            let session = format!("session:{}", b.session);
            Item::new(
                format!("{}  {}  {session}", day(b.last_active, zone), b.id),
                vec![session],
            )
        }),
        "claimed tasks",
        "polylogue 'task:*'",
    );
    // What recorded commands took in these sessions: the same call
    // intervals a session's time attributes, never an estimate per stage.
    let ids: Vec<String> = recent.iter().map(|s| s.session.id.to_string()).collect();
    fit.section(
        "Recent sessions here, latest first, as the archive recorded them; nothing outside it was checked:",
        recent.into_iter().map(|s| {
            let (line, refs) = session_line(&s, zone);
            Item::new(line, refs).reading(move || session_item(reader, &s, since, context))
        }),
        "recent sessions",
        &here_line(""),
    );
    if let Some(commands) = fit.read(reader, "command durations", || {
        polylogue_store::measure::time::command_times(reader, &ids, Some(TIMED_CALLS))
    }) {
        fit.section(
            &format!(
                "Recorded command durations in those sessions' latest calls, {TIMED_CALLS} at most (call to its result):"
            ),
            commands
                .iter()
                .map(|c| Item::new(command_time_line(c), Vec::new())),
            "command durations",
            &format!("{} --json", here_line(" | measure time")),
        );
    }
    // Checks that failed in a checkout here with no later pass there.
    if let Some(history) = brief.checks
        && let Some(failing) = fit.read(reader, "failing checks", || {
            polylogue_store::devkit_checks::failing(history, &dirs).map_err(StoreError::from)
        })
    {
        fit.section(
            "Checks that failed here with no later pass, from devkit's run history; none was run again:",
            failing.into_iter().map(|c| {
                let place = Path::new(&c.checkout)
                    .file_name()
                    .map_or(c.checkout.clone(), |n| n.to_string_lossy().into_owned());
                let mut line = format!(
                    "{}  {} {} in {place}  run {}: {} failed run{} since its last pass",
                    day(Timestamp::from_unix_ms(c.latest_at_ms), zone),
                    c.command,
                    c.args,
                    c.latest_run,
                    c.failures,
                    if c.failures == 1 { "" } else { "s" },
                );
                if let Some(failure) = &c.failure {
                    write!(line, ": {failure}").expect("writing to a String");
                }
                Item::new(line, Vec::new())
            }),
            "failing checks",
            "cargo xtask history",
        );
    }
    let (notices, inspect_count) = fit
        .read(reader, "notices", || {
            reader.pending_notice_candidates(&dirs, me.as_deref())
        })
        .unwrap_or_default();
    if inspect_count > 0 {
        fit.left_out.push(LeftOut {
            item: format!("{inspect_count} signal records"),
            reason: "recipient/directory scope or historical effect state requires inspection"
                .into(),
        });
        fit.pointers.push(format!("{inspect_count} signal records require recipient/directory scope or effect-state inspection; inspect: `polylogue notices`"));
    }
    fit.section(
        "Signal notices with no outcome recorded:",
        notices.into_iter().map(|row| {
            let reference = format!("delivery:{}", row.id);
            let line = format!("{}  {reference}", day(Some(row.at), zone));
            let refs = vec![reference.clone()];
            Item::new(line.clone(), refs.clone()).reading(move || {
                let Some((_, text)) = reader.delivery(&row.id)? else {
                    return Err(StoreError::NotFound(reference));
                };
                Ok(Item::new(line, refs).quoting(Quote {
                    text,
                    pull: format!("polylogue {reference} read"),
                    ..Quote::default()
                }))
            })
        }),
        "notices",
        "polylogue notices",
    );
    if let Some(others @ 1..) = fit.read(reader, "annotations by other authors", || {
        unjudged_other_annotations(reader, &targets, context)
    }) {
        fit.unjudged(
            others,
            &annotations_line("NOT author:operator judged:unknown"),
        );
    }
    let closing = if fit.is_empty() && previous.is_some() {
        "Nothing changed."
    } else {
        "Earlier work on a topic: `polylogue 'WORDS' brief`."
    };
    let mut prepared = fit.finish(
        match source {
            StartSource::Startup | StartSource::Clear => DeliveryEvent::SessionStart,
            StartSource::Resume => DeliveryEvent::Resume,
            StartSource::Compact => DeliveryEvent::Compaction,
        },
        closing,
    )?;
    prepared.empty = prepared.refs.is_empty() && prepared.left_out.is_empty() && !with_manual;
    Ok(prepared)
}

/// A prompt as briefs list it: when, who is recorded as its writer, where.
pub(super) fn prompt_item(
    prompt: polylogue_store::Prompt,
    zone: &jiff::tz::TimeZone,
) -> Item<'static> {
    let reference = polylogue_model::message_reference(&prompt.message_id);
    let writer = if prompt.written_by == "human" {
        ""
    } else {
        "  (writer not recorded)"
    };
    Item::new(
        format!("{}  {reference}{writer}", day(prompt.at, zone)),
        vec![reference.clone()],
    )
    .quoting(Quote {
        text: prompt.text,
        pull: format!("polylogue {reference} read"),
        ..Quote::default()
    })
}

/// A peer that already passed the live and visibility predicates.
fn live_item(
    peer: &polylogue_store::ScopedLiveSession,
    now: i64,
    zone: &jiff::tz::TimeZone,
) -> Item<'static> {
    let s = &peer.session;
    let reference = format!("session:{}", s.session.id);
    let mut line = format!(
        "{}  {}  {reference}  {}",
        day(s.last_event_at().and_then(Timestamp::from_unix_ms), zone),
        s.session.title.as_deref().unwrap_or("untitled"),
        peer.state.as_str()
    );
    if let Some(on) = s.waiting_on_at(now) {
        write!(line, " ({on})").expect("writing to a String");
    }
    if let Some(cwd) = s.session.cwd.as_deref() {
        write!(line, ", in {cwd}").expect("writing to a String");
    }
    if let Some(task) = s.task() {
        write!(line, ", task {task}").expect("writing to a String");
    }
    let files = s.edited_files();
    if files > 0 {
        let noun = if files == 1 { "file" } else { "files" };
        write!(line, ", uncommitted edits to {files} {noun}").expect("writing to a String");
    }
    if let Some(todo) = s.todo() {
        write!(line, ", doing \"{todo}\"").expect("writing to a String");
    }
    Item::new(line, vec![reference])
}

/// A recent session's line: when it was last active, its title, where to
/// read it.
fn session_line(s: &ScopeSession, zone: &jiff::tz::TimeZone) -> (String, Vec<String>) {
    let reference = format!("session:{}", s.session.id);
    let mut line = format!(
        "{}  {}  {reference}",
        day(s.session.last_activity, zone),
        s.session.title.as_deref().unwrap_or("untitled")
    );
    if let Some(tree) = &s.worktree {
        write!(line, "  [worktree {tree}]").expect("writing to a String");
    }
    (line, vec![reference])
}

/// A recent session in full: its line, what it did and left open, the notes
/// on it, its latest prompt and its last answer.
fn session_item(
    reader: &Reader<'_>,
    s: &ScopeSession,
    since: Option<i64>,
    context: &std::sync::Arc<polylogue_reading::operation::Context>,
) -> Result<Item<'static>, StoreError> {
    reader.check()?;
    let zone = context.clock.day.zone();
    let now = context.clock.now.as_millisecond();
    let id = &s.session.id;
    let summary = reader.session_summary(id)?;
    let (line, refs) = session_line(s, zone);
    let mut item = Item::new(line, refs);
    let mut size = s.session.messages.map_or_else(
        || "messages not counted yet".to_owned(),
        |n| format!("{n} message{}", if n == 1 { "" } else { "s" }),
    );
    if !s.members.is_empty() {
        let members: Vec<String> = s
            .members
            .iter()
            .map(|(kind, n)| match kind.as_str() {
                "main" => format!("{n} continued, forked or resumed"),
                kind => format!("{n} {kind}{}", if *n == 1 { "" } else { "s" }),
            })
            .collect();
        write!(size, "; with: {}", members.join(", ")).expect("writing to a String");
    }
    item.facts.push(size);
    let mut did = Vec::new();
    let mut open = Vec::new();
    if let Some(work) = &summary {
        if !work.commits.is_empty() {
            did.push(format!(
                "{} commit{} ({})",
                work.commits.len(),
                if work.commits.len() == 1 { "" } else { "s" },
                work.commits.join(", ")
            ));
        }
        if !work.pull_requests.is_empty() {
            did.push(format!("pull requests {}", work.pull_requests.join(", ")));
        }
        if !work.issues.is_empty() {
            did.push(format!("issues mentioned {}", work.issues.join(", ")));
        }
        if work.files_changed > 0 {
            let shown: Vec<&str> = work
                .recent_files
                .iter()
                .map(|p| p.rsplit('/').next().unwrap_or(p))
                .collect();
            let more = work.files_changed.saturating_sub(shown.len() as u64);
            did.push(format!(
                "changed {} file{}: {}{}",
                work.files_changed,
                if work.files_changed == 1 { "" } else { "s" },
                shown.join(", "),
                if more > 0 {
                    format!(" and {more} more")
                } else {
                    String::new()
                }
            ));
        }
        if work.unanswered_prompt {
            open.push("the last prompt has no answer".to_owned());
        }
        item.refs
            .extend(work.unfinished_calls.iter().map(ToString::to_string));
    }
    if let Some(task) = s.task() {
        did.push(format!("claimed {task}; no close or release observed"));
    }
    if s.open_tool_call()
        || summary
            .as_ref()
            .is_some_and(|w| !w.unfinished_calls.is_empty())
    {
        open.push("a tool call never finished".to_owned());
    }
    if let Some(w) = s.waiting_on_at(now) {
        open.push(format!("waiting on {w}"));
    }
    for (what, parts) in [("did", did), ("open", open)] {
        if !parts.is_empty() {
            item.facts.push(format!("{what}: {}", parts.join("; ")));
        }
    }
    for note in operator_notes(reader, vec![Reference::Session(id.clone())], since, context)? {
        let note = note_item(reader, &note, true, context)?;
        let mut quotes = note.quotes;
        // The note's own text comes last, after what contradicts it.
        if let Some(own) = quotes.last_mut() {
            own.label = Some(format!("note  {}", note.line));
        }
        item.facts.extend(note.facts);
        item.quotes.extend(quotes);
        item.refs.extend(note.refs);
    }
    if let Some(prompt) = reader.latest_prompt(&id.to_string())? {
        let prompt = prompt_item(prompt, zone);
        item.refs.extend(prompt.refs);
        item.quotes
            .extend(prompt.quotes.into_iter().map(|quote| Quote {
                label: Some(format!("latest prompt  {}", prompt.line)),
                ..quote
            }));
    }
    if let Some(answer) = summary.and_then(|work| work.last_answer) {
        let reference = Reference::Message(answer.message).to_string();
        let pull = format!("polylogue {reference} read");
        let (label, text) = match structured_answer(&answer.text) {
            Some(fields) if !fields.is_empty() => (
                format!("last answer's fields  {reference}  (all of it: `{pull}`)"),
                fields.join("\n"),
            ),
            _ => (format!("last answer  {reference}"), answer.text),
        };
        item.quotes.push(Quote {
            label: Some(label),
            text,
            pull,
            ..Quote::default()
        });
        item.refs.push(reference);
    }
    Ok(item)
}
