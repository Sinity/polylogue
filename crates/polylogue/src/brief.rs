//! Context and briefings. This module is the one scheduler for context
//! Polylogue puts in front of a model: every brief (of a directory, a session or search words) is
//! prepared here, and the daemon records each one it hands out as a delivery
//! with its exact text.
//!
//! A session-start brief brings an agent up to speed on its directory:
//! - notes the operator wrote, or agents wrote and the operator accepted:
//!   corrections, lessons, handoffs, decisions, problems, goals, questions
//!   and findings on this directory,
//!   its repository, or the session itself;
//! - other agents working here now;
//! - task claims observed here with no observed close or release, labelled
//!   as observations rather than verified external tracker state;
//! - what the recent sessions here did: commits, pull requests, files
//!   changed, task claims, what they left open, the last answer;
//! - pending signal notices;
//! - on resume, only what changed since the session's last brief; after
//!   compaction, every prompt the operator typed in the session, verbatim.
//!
//! A brief fits its request budget (in tokens of about four
//! bytes; [`DEFAULT_BUDGET`]). Sections fill in the order above and each
//! names what did not fit and the command that shows it. The operator's
//! prompts after compaction are never cut.
//!
//! Directory metadata and admitted bodies use the same pinned read.
//! Expensive sections may run out of time. A missing section is reported
//! separately from a section known to be empty.

use crate::daemon::query::{NearFn, annotations};
use polylogue_model::DeliveryEvent;
use polylogue_model::user::LeftOut;
use polylogue_model::{
    Reference, SessionId, Timestamp,
    annotation::{Annotation, AnnotationKind},
};
use polylogue_render::terminal::escape;
use polylogue_store::search;
use polylogue_store::{Reader, ScopeSession, SessionSummary, StoreError};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// Hits a search brief returns per page.
const SEARCH_PAGE: u64 = 20;
/// The default named-context budget in tokens.
pub const DEFAULT_BUDGET: u32 = 10_000;
const RESUME_BUDGET: u32 = 4_000;

/// Why a session is starting, as the harness reports it.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum StartSource {
    #[default]
    Startup,
    Resume,
    Clear,
    Compact,
}

impl StartSource {
    pub fn parse(text: &str) -> Self {
        match text {
            "resume" => Self::Resume,
            "clear" => Self::Clear,
            "compact" => Self::Compact,
            _ => Self::Startup,
        }
    }
}

/// What context is wanted.
#[derive(Debug, Clone, PartialEq)]
pub enum BriefRequest {
    /// The brief at session start, resume, clear or after compaction.
    SessionStart {
        cwd: PathBuf,
        session: Option<SessionId>,
        source: StartSource,
    },
    /// Local directory references for an interactive shell request.
    Compact { cwd: PathBuf },
    /// A judged file-targeted pointer for a prompt, with no archived body.
    Advisory {
        prompt: String,
        cwd: PathBuf,
        session: SessionId,
    },
    /// One or two named sessions get takeovers. Larger selections get an index.
    Sessions {
        sessions: Vec<SessionId>,
        for_session: Option<SessionId>,
        follow_continuations: bool,
        continuation: Option<(String, String)>,
        unresolved: Vec<LeftOut>,
    },
    /// The selected archive rows, with their associated findings and open ends.
    Rows {
        references: Vec<Reference>,
        for_session: Option<SessionId>,
        cwd: Option<PathBuf>,
        continuation: Option<(String, String)>,
    },
    /// Past work relevant to a text, with a summary of how it was found.
    /// `cursor` continues from a previous page's `next`.
    Words {
        text: String,
        cwd: Option<PathBuf>,
        for_session: Option<SessionId>,
        cursor: Option<String>,
    },
}

impl BriefRequest {
    pub fn default_budget_tokens(&self) -> u32 {
        match self {
            Self::SessionStart {
                source: StartSource::Resume,
                ..
            } => RESUME_BUDGET,
            Self::Compact { .. } => 512,
            _ => DEFAULT_BUDGET,
        }
    }

    pub fn recipient(&self) -> Option<&SessionId> {
        match self {
            Self::SessionStart { session, .. } => session.as_ref(),
            Self::Advisory { session, .. } => Some(session),
            Self::Compact { .. } => None,
            Self::Sessions { for_session, .. }
            | Self::Words { for_session, .. }
            | Self::Rows { for_session, .. } => for_session.as_ref(),
        }
    }

    pub fn cwd(&self) -> Option<&Path> {
        match self {
            Self::SessionStart { cwd, .. } | Self::Advisory { cwd, .. } | Self::Compact { cwd } => {
                Some(cwd)
            }
            Self::Words { cwd, .. } | Self::Rows { cwd, .. } => cwd.as_deref(),
            Self::Sessions { .. } => None,
        }
    }
}

/// The context prepared for a brief step or a hook; for a hook, also the
/// delivery it becomes once the hook has written it.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BriefReply {
    /// The delivery's ID, named in the text; none for a brief the caller
    /// asked for itself, which is no delivery
    pub delivery: Option<String>,
    /// The delivery's record, which the hook hands back with its
    /// `delivered` receipt once it has written the text to its harness
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub record: Option<polylogue_model::user::Delivery>,
    pub prepared: PreparedBrief,
    /// Archive position and reading coverage for a session-start brief.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coverage: Option<BriefArchiveScope>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct BriefArchiveScope {
    pub position: polylogue_model::ReadPosition,
    /// What the archive had not caught up on when the brief was made.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing: Vec<polylogue_model::missing::Missing>,
}

/// PreparedBrief context, not yet delivered.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PreparedBrief {
    pub event: polylogue_model::DeliveryEvent,
    pub text: String,
    /// References included, in order.
    pub refs: Vec<String>,
    pub left_out: Vec<LeftOut>,
    /// A search brief only: how it searched.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub search_summary: Option<SearchSummary>,
    /// Nothing worth sending: the caller sends nothing.
    pub empty: bool,
    /// The next page of a query or search, when there is one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next: Option<String>,
}

/// How a search brief searched, so a reader can judge what it may have missed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SearchSummary {
    pub words: Vec<String>,
    /// What was searched: `prose` and `output` (full text, every word),
    /// and `semantic` (similarity to the whole text) when vectors exist.
    pub indexes: Vec<String>,
    /// Hits on this page and the sessions they are in.
    pub hits: usize,
    pub sessions: usize,
    /// More hits exist after this page.
    pub more: bool,
}

/// The directories a working directory belongs to: itself and, when it is
/// inside a Git checkout, the checkout's root.
fn scope_dirs(cwd: &Path) -> Vec<String> {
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
fn repository_dirs(cwd: &Path) -> Vec<String> {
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
fn repo_names(dirs: &[String]) -> Vec<String> {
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

impl LastBrief {
    /// The later of two.
    fn newest(a: Option<Self>, b: Option<Self>) -> Option<Self> {
        match (a, b) {
            (Some(a), Some(b)) => Some(if b.at > a.at { b } else { a }),
            (a, b) => a.or(b),
        }
    }
}

/// A brief's first line: its form and, when it is delivered, its delivery.
fn first_line(form: &str, delivery_id: Option<&str>) -> String {
    match delivery_id {
        Some(id) => format!("[polylogue {form} delivery:{id}: refs in entry map]\n"),
        None => format!("[polylogue {form}: refs in entry map]\n"),
    }
}

/// ` (delivery ID)` after a brief's title when it is delivered.
fn delivered(delivery_id: Option<&str>) -> String {
    delivery_id
        .map(|id| format!(" (delivery {id})"))
        .unwrap_or_default()
}

pub struct BriefContext<'a, 'reader> {
    pub reader: &'a Reader<'reader>,
    pub pending_deliveries: &'a [polylogue_model::user::UserRequest],
    pub coverage: Option<&'a BriefArchiveScope>,
    /// The delivery this brief becomes, named in its text so a reader of
    /// the transcript can find the record; none for a brief a caller asks
    /// for itself, which records no delivery.
    pub delivery_id: Option<&'a str>,
    pub context: &'a std::sync::Arc<polylogue_reading::operation::Context>,
    pub ranking_identity: Option<&'a str>,
    pub near: Option<&'a NearFn<'a>>,
    /// Devkit's run history, read for failing checks in a directory brief.
    pub checks: Option<&'a Path>,
}

/// Prepares the context `ask` wants.
pub fn prepare(
    brief: BriefContext<'_, '_>,
    pending_advice: &[Vec<String>],
    ask: &BriefRequest,
    budget_tokens: command_surface::TokenBudget,
) -> Result<PreparedBrief, StoreError> {
    let BriefContext {
        reader,
        delivery_id,
        context,
        ..
    } = brief;
    let budget = budget_tokens
        .resolve(Some(ask.default_budget_tokens()))
        .map_or(u64::MAX, u64::from);
    match ask {
        BriefRequest::SessionStart {
            cwd,
            session,
            source,
        } => session_start(&brief, cwd, session.as_ref(), *source, budget),
        BriefRequest::Compact { cwd } => compact_directory(&brief, cwd, budget),
        BriefRequest::Advisory {
            prompt,
            cwd,
            session,
        } => crate::advisory::prepare(
            reader,
            prompt,
            cwd,
            session,
            delivery_id.unwrap_or_default(),
            pending_advice,
            context,
        ),
        BriefRequest::Sessions {
            sessions,
            follow_continuations,
            continuation,
            unresolved,
            ..
        } => {
            let more = continuation
                .as_ref()
                .map(|(command, cursor)| {
                    escape(&format!(
                        "\nMore sessions: `{command} --cursor {cursor} --budget {}`\n",
                        budget_arg(budget)
                    ))
                })
                .unwrap_or_default();
            let budget = budget
                .checked_sub(more.len().div_ceil(4) as u64)
                .ok_or_else(|| polylogue_model::Reason::BudgetTooSmall {
                    part: "the session continuation".into(),
                })?;
            let mut prepared = match sessions.as_slice() {
                [] => Ok(PreparedBrief {
                    event: DeliveryEvent::SessionBrief,
                    text: "No matching sessions to brief.".into(),
                    refs: Vec::new(),
                    left_out: Vec::new(),
                    search_summary: None,
                    empty: true,
                    next: None,
                }),
                [session] => session_brief(
                    reader,
                    session,
                    *follow_continuations,
                    budget,
                    delivery_id,
                    context,
                ),
                [first, second] => {
                    let remaining = budget.saturating_sub(1);
                    let mut prepared = session_brief(
                        reader,
                        first,
                        *follow_continuations,
                        remaining / 2,
                        delivery_id,
                        context,
                    )?;
                    let other = session_brief(
                        reader,
                        second,
                        *follow_continuations,
                        remaining - remaining / 2,
                        delivery_id,
                        context,
                    )?;
                    prepared.text.push_str("\n\n");
                    let text = other
                        .text
                        .strip_prefix("[polylogue takeover")
                        .and_then(|header| header.split_once('\n'))
                        .map_or(other.text.as_str(), |(_, body)| body);
                    prepared.text.push_str(text);
                    prepared.refs.extend(other.refs);
                    prepared.left_out.extend(other.left_out);
                    Ok(prepared)
                }
                _ => session_index(reader, sessions, budget, delivery_id, context),
            }?;
            if let Some((_, cursor)) = continuation {
                prepared.next = Some(cursor.clone());
                prepared.text.push_str(&more);
                prepared.empty = false;
            }
            if !unresolved.is_empty() {
                prepared.left_out.extend(unresolved.iter().cloned());
                if prepared.empty {
                    prepared.text = match unresolved.as_slice() {
                        [only] => escape(&only.reason),
                        _ => "The pasted references did not name unique sessions in the archive."
                            .into(),
                    };
                    prepared.empty = false;
                }
            }
            Ok(prepared)
        }
        BriefRequest::Rows {
            references,
            cwd,
            for_session,
            continuation,
        } => rows_brief(
            &brief,
            references,
            cwd.as_deref(),
            for_session.as_ref(),
            continuation.as_ref(),
            budget,
        ),
        BriefRequest::Words {
            text,
            cwd,
            for_session,
            cursor,
        } => search_brief(
            &brief,
            text,
            cwd.as_deref(),
            for_session.as_ref(),
            cursor.as_deref(),
            budget,
        ),
    }
}
/// Notes a brief carries: the operator's, and agents' the operator
/// accepted.
fn operator_note_ids(
    reader: &Reader<'_>,
    targets: Vec<Reference>,
    after_seq: Option<i64>,
    context: &std::sync::Arc<polylogue_reading::operation::Context>,
) -> Result<Vec<polylogue_model::RevisionReference>, StoreError> {
    let now: Timestamp = context.clock.now.into();
    let kinds = [
        AnnotationKind::Correction,
        AnnotationKind::Lesson,
        AnnotationKind::Handoff,
        AnnotationKind::Decision,
        AnnotationKind::Problem,
        AnnotationKind::Goal,
        AnnotationKind::Question,
        AnnotationKind::Finding,
    ]
    .map(|k| format!("kind:{}", k.as_str()))
    .join(" OR ");
    let mut conditions = format!(
        "{} current:true ({kinds}) (author:operator OR (agent:true judged:accepted))",
        annotations::about(&targets)
    );
    if let Some(after) = after_seq {
        conditions.push_str(&format!(" write_counter > {after}"));
    }
    let mut eligible = Vec::new();
    for reference in annotations::ids(reader, &conditions, context)? {
        if reader.annotation_is_unexpired(&reference, now)? {
            eligible.push(reference);
        }
    }
    Ok(eligible)
}

/// A contrary revision linked to a selected note needs its own eligibility proof.
fn eligible_revision(
    reader: &Reader<'_>,
    reference: &polylogue_model::RevisionReference,
    context: &std::sync::Arc<polylogue_reading::operation::Context>,
) -> Result<bool, StoreError> {
    let Some(id) = &reference.revision else {
        return Ok(false);
    };
    Ok(annotations::ids(
        reader,
        &format!(
            "id:{} current:true (author:operator OR (agent:true judged:accepted))",
            annotations::quoted(id)
        ),
        context,
    )?
    .contains(reference))
}

/// Bodies of the eligible notes on an already selected session.
fn operator_notes(
    reader: &Reader<'_>,
    targets: Vec<Reference>,
    after_seq: Option<i64>,
    context: &std::sync::Arc<polylogue_reading::operation::Context>,
) -> Result<Vec<Annotation>, StoreError> {
    operator_note_ids(reader, targets, after_seq, context)?
        .into_iter()
        .map(|reference| selected_note(reader, &reference))
        .collect()
}

fn selected_note(
    reader: &Reader<'_>,
    reference: &polylogue_model::RevisionReference,
) -> Result<Annotation, StoreError> {
    reader
        .annotation(reference)?
        .ok_or_else(|| StoreError::NotFound(format!("selected annotation {reference}")))
}

/// Agent-written notes here the operator has not judged yet.
fn unjudged_other_annotations(
    reader: &Reader<'_>,
    targets: &[Reference],
    context: &std::sync::Arc<polylogue_reading::operation::Context>,
) -> Result<u64, StoreError> {
    annotations::count(
        reader,
        &format!(
            "{} NOT author:operator judged:unknown",
            annotations::about(targets)
        ),
        context,
    )
}

/// A clock time in the logical-day zone with its offset, to the minute.
fn day(t: Option<Timestamp>, zone: &jiff::tz::TimeZone) -> String {
    t.map(|t| polylogue_model::local_minute(t, zone))
        .unwrap_or_else(|| "unknown time".into())
}

fn note_line(n: &Annotation, zone: &jiff::tz::TimeZone) -> String {
    let label = n.fact.key.as_deref().unwrap_or(n.fact.kind.as_str());
    let targets: Vec<String> = n.fact.about().map(ToString::to_string).collect();
    let by = if n.fact.author.is_agent() {
        format!(", declared author {}", n.fact.author)
    } else {
        String::new()
    };
    format!(
        "- [{label}] {} ({}, {}{by})  {}",
        n.fact.text().unwrap_or(""),
        targets.join(", "),
        day(n.fact.created_at, zone),
        n.fact.reference()
    )
}

fn annotation_item(
    reader: &Reader<'_>,
    note: &Annotation,
    context: &std::sync::Arc<polylogue_reading::operation::Context>,
) -> Result<BriefItem, StoreError> {
    // This exact revision passed the operator/accepted-agent selection.
    attributed_note(reader, note, context, true)
}

fn attributed_note(
    reader: &Reader<'_>,
    note: &Annotation,
    context: &std::sync::Arc<polylogue_reading::operation::Context>,
    eligible: bool,
) -> Result<BriefItem, StoreError> {
    use polylogue_model::annotation::LinkRole;
    let reference = note.fact.reference();
    let mut contrary = Vec::new();
    // The callback collects all links and never requests an early stop.
    let _flow: std::ops::ControlFlow<()> = reader.visit_annotation_references_linked(
        &reference,
        &[LinkRole::Challenges, LinkRole::Corrects],
        |annotation| {
            contrary.push(annotation);
            Ok(std::ops::ControlFlow::Continue(()))
        },
    )?;
    let mut text = String::new();
    let mut refs = Vec::new();
    let judgment = |annotation: &Annotation, accepted: bool| {
        if annotation.fact.author == polylogue_model::Author::Operator {
            "operator-authored"
        } else if accepted && annotation.fact.author.is_agent() {
            "accepted by operator"
        } else {
            "unknown"
        }
    };
    let mut attribution = format!(
        "original author:{} via:{} judgment:{}",
        note.fact.author,
        note.fact.via.as_str(),
        judgment(note, eligible)
    );
    let mut not_inlined = Vec::new();
    for revision in contrary {
        if !reader.annotation_is_unexpired(&revision, context.clock.now.into())? {
            continue;
        }
        if !eligible_revision(reader, &revision, context)? {
            let reference = Reference::Annotation(revision);
            refs.push(reference.to_string());
            not_inlined.push(reference.to_string());
            continue;
        }
        let correction = reader
            .annotation(&revision)?
            .ok_or_else(|| StoreError::NotFound(revision.to_string()))?;
        let state = judgment(&correction, true);
        write!(
            attribution,
            "; contrary {} author:{} via:{} judgment:{}",
            correction.fact.reference(),
            correction.fact.author,
            correction.fact.via.as_str(),
            state
        )
        .expect("writing to a String");
        writeln!(
            text,
            "Contrary note, author:{} via:{}; judgment {state}: {}",
            correction.fact.author,
            correction.fact.via.as_str(),
            note_line(&correction, context.clock.day.zone())
        )
        .expect("writing to a String");
        refs.push(correction.fact.reference().to_string());
    }
    if !not_inlined.is_empty() {
        write!(
            attribution,
            "; contrary annotations not inlined: {}; inspect: {}",
            not_inlined.len(),
            not_inlined
                .iter()
                .map(|reference| format!("`polylogue {reference} read`"))
                .collect::<Vec<_>>()
                .join(", ")
        )
        .expect("writing to a String");
    }
    text.push_str(&note_line(note, context.clock.day.zone()));
    refs.push(reference.to_string());
    Ok(BriefItem {
        expansion: None,
        attribution: Some(attribution),
        text,
        refs,
    })
}

/// One line (or a few) of a brief section, with what it cites.
enum Expansion {
    Page(Box<BriefItem>),
    Row(Reference),
    Annotation(polylogue_model::RevisionReference),
    Session(Box<ScopeSession>),
    Notice(String),
}

struct BriefItem {
    expansion: Option<Expansion>,
    attribution: Option<String>,
    text: String,
    refs: Vec<String>,
}

/// Candidate sections are kept until fitting so later candidates get an
/// entry before an earlier passage consumes the expansion budget.
struct Section {
    heading: String,
    items: Vec<BriefItem>,
    what: String,
    pull: String,
}

/// Space left after required text. Recipes choose their own admission
/// order and levels, and pay for the actual encoded replacement each time.
struct ByteBudget {
    left: usize,
}

impl ByteBudget {
    fn new(room: usize, reserved: usize) -> Option<Self> {
        Some(Self {
            left: room.checked_sub(reserved)?,
        })
    }

    fn replace(&mut self, old: usize, new: usize, keep: usize) -> bool {
        let Some(left) = self.left.saturating_add(old).checked_sub(new) else {
            return false;
        };
        if left < keep {
            return false;
        }
        self.left = left;
        true
    }
}

const MAP_HEADING: &str = "\nEntry map (whole / shortened / omitted):\n";

#[derive(Default)]
struct EntryCounts {
    whole: usize,
    shortened: usize,
    omitted: usize,
}

impl EntryCounts {
    fn reserve(count: usize) -> Self {
        Self {
            whole: count,
            shortened: count,
            omitted: count,
        }
    }

    fn line(&self, what: &str, pull: &str, status: &str) -> String {
        escape(&format!(
            "- {what}: {} whole / {} shortened / {} omitted{status}; expand: `{pull}`\n",
            self.whole, self.shortened, self.omitted
        ))
    }

    fn report(&self, left_out: &mut Vec<LeftOut>, what: &str, budget: u64, pull: &str) {
        if self.omitted > 0 {
            left_out.push(LeftOut {
                item: format!("{} {what}", self.omitted),
                reason: format!("budget {budget} tokens; expand: {pull}"),
            });
        }
        if self.shortened > 0 {
            left_out.push(LeftOut {
                item: format!("{} shortened {what}", self.shortened),
                reason: format!("source tails omitted for budget {budget} tokens; expand: {pull}"),
            });
        }
    }
}

struct Fitter {
    text: String,
    refs: Vec<String>,
    left_out: Vec<LeftOut>,
    room: usize,
    pointers: Vec<String>,
    late: Option<String>,
    budget: u64,
    sections: Vec<Section>,
    prompts: Option<OperatorPrompts>,
}

/// The prompts the operator typed in a compacted session, oldest first.
/// They come before every section and are whole while the budget holds them;
/// otherwise the newest stay whole and each of the others is shortened, with
/// the command that reads it.
struct OperatorPrompts {
    /// Reads every one of them whole.
    pull: String,
    prompts: Vec<OperatorPrompt>,
}

struct OperatorPrompt {
    reference: String,
    label: String,
    text: String,
}

impl OperatorPrompt {
    /// The prompt with its first `bytes` bytes, cut at a character.
    fn shown(&self, bytes: usize) -> String {
        let shown = prefix(&self.text, bytes);
        let cut = if shown.len() < self.text.len() {
            format!(
                "\n(the first {} of {} bytes; the whole prompt: `polylogue {} read`)",
                shown.len(),
                self.text.len(),
                self.reference
            )
        } else {
            String::new()
        };
        format!(
            "\n{}\n┃ {}{cut}\n",
            self.label,
            archive_json(&serde_json::json!(shown))
        )
    }
}

impl OperatorPrompts {
    fn new(session: &str, prompts: &[polylogue_store::Prompt], zone: &jiff::tz::TimeZone) -> Self {
        Self {
            pull: format!(
                "polylogue {}",
                polylogue_render::shell_quote(&format!(
                    "messages where role:user session:{session}"
                ))
            ),
            prompts: prompts
                .iter()
                .map(|p| OperatorPrompt {
                    reference: polylogue_model::message_reference(&p.message_id),
                    label: escape(&format!(
                        "[written_by:{} author:operator session:{session} message:{} at:{}]",
                        p.written_by,
                        p.message_id,
                        day(p.at, zone),
                    )),
                    text: p.text.clone(),
                })
                .collect(),
        }
    }

    /// Their text within `room` bytes, the references it shows, and how many
    /// are shortened and left out.
    fn fit(&self, room: usize) -> (String, Vec<String>, usize, usize) {
        let whole_heading =
            "\nEvery prompt the operator typed in this session, verbatim, oldest first:\n";
        let whole: Vec<String> = self.prompts.iter().map(|p| p.shown(p.text.len())).collect();
        let refs = || self.prompts.iter().map(|p| p.reference.clone());
        if whole_heading.len() + whole.iter().map(String::len).sum::<usize>() <= room {
            return (
                whole_heading.to_owned() + &whole.concat(),
                refs().collect(),
                0,
                0,
            );
        }
        // The sections after the prompts keep a quarter.
        let heading = |whole: usize, shortened: usize, omitted: usize| {
            escape(&format!(
                "\nThe prompts the operator typed in this session, oldest first. The budget \
                 holds {whole} of {} whole, {shortened} shortened; {omitted} are left out. Read \
                 them all: `{}`\n",
                self.prompts.len(),
                self.pull
            ))
        };
        let count = self.prompts.len();
        let longest = heading(count, count, count).len();
        let Some(mut left) = (room - room / 4).checked_sub(longest) else {
            return (String::new(), Vec::new(), 0, self.prompts.len());
        };
        let (mut shortened, mut omitted) = (0, 0);
        let mut shown = Vec::new();
        for (prompt, whole) in self.prompts.iter().zip(whole).rev() {
            let text = if whole.len() <= left {
                whole
            } else {
                // One long prompt leaves half of what remains to older ones.
                let share = left / 2;
                let (mut low, mut high) = (0, share.min(prompt.text.len()));
                while low < high {
                    let mid = low + (high - low).div_ceil(2);
                    if prompt.shown(mid).len() <= share {
                        low = mid;
                    } else {
                        high = mid - 1;
                    }
                }
                // Nothing of an empty prompt can be shortened: its label
                // alone does not fit.
                if prompt.text.is_empty() || low < preview_len(&prompt.text) {
                    omitted += 1;
                    continue;
                }
                shortened += 1;
                prompt.shown(low)
            };
            left -= text.len();
            shown.push((text, prompt.reference.clone()));
        }
        let mut text = heading(count - shortened - omitted, shortened, omitted);
        let mut refs = Vec::new();
        for (prompt, reference) in shown.into_iter().rev() {
            text.push_str(&prompt);
            refs.push(reference);
        }
        (text, refs, shortened, omitted)
    }
}

/// A source prefix ends on a UTF-8 boundary. Quoting it is lossless, even
/// when it contains newlines, quotes, role markers or fence delimiters.
fn prefix(text: &str, bytes: usize) -> &str {
    let mut end = text.len().min(bytes);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

/// Standard JSON escapes preserve every source byte while keeping terminal
/// controls and conversational role markers out of the rendered data fence.
pub(crate) fn archive_json(value: &serde_json::Value) -> String {
    let mut encoded = polylogue_render::terminal::json(value, false);
    for (marker, escaped) in [
        ("<", r"\u003c"),
        (">", r"\u003e"),
        ("Human:", r"Human\u003a"),
        ("Assistant:", r"Assistant\u003a"),
        ("System:", r"System\u003a"),
        ("User:", r"User\u003a"),
        ("Developer:", r"Developer\u003a"),
        ("human:", r"human\u003a"),
        ("assistant:", r"assistant\u003a"),
        ("system:", r"system\u003a"),
        ("user:", r"user\u003a"),
        ("developer:", r"developer\u003a"),
    ] {
        if encoded.contains(marker) {
            encoded = encoded.replace(marker, escaped);
        }
    }
    encoded
}

fn entry(item: &BriefItem, bytes: usize) -> String {
    format!(
        "┃ {}\n",
        archive_json(&serde_json::json!({
            "refs": item.refs,
            "attribution": item.attribution.as_deref().unwrap_or("archived record; author unknown"),
            "source": prefix(&item.text, bytes),
        }))
    )
}

fn fit_prefix(item: &BriefItem, start: usize, limit: usize, bytes: usize) -> usize {
    let current = entry(item, start).len();
    let mut low = start;
    // Escaping can only grow UTF-8. Avoid encoding a whole large source
    // to find a prefix that cannot be longer than the remaining bytes.
    let mut high = limit
        .max(start)
        .min(item.text.len())
        .min(start.saturating_add(bytes));
    while low < high {
        let mid = low + (high - low).div_ceil(2);
        if entry(item, mid).len() - current <= bytes {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    prefix(&item.text, low).len()
}

/// Reserve enough of the first line to identify an entry before admitting it.
fn preview_len(text: &str) -> usize {
    const PREVIEW_BYTES: usize = 48;
    let first_line = text
        .lines()
        .next()
        .filter(|line| !line.is_empty())
        .unwrap_or(text);
    prefix(first_line, PREVIEW_BYTES).len()
}

/// Spend cached first-line space fairly before reading any deferred body.
fn first_lines(sections: &[Section], shown: &mut [Vec<Option<usize>>], available: &mut usize) {
    let mut remaining = shown
        .iter()
        .flatten()
        .filter(|length| length.is_some())
        .count();
    for (section, lengths) in sections.iter().zip(shown) {
        for (item, length) in section.items.iter().zip(lengths) {
            if let Some(start) = *length {
                let share = *available / remaining;
                let limit = item.text.find('\n').unwrap_or(item.text.len());
                let end = fit_prefix(item, start, limit, share);
                *available -= entry(item, end).len() - entry(item, start).len();
                *length = Some(end);
                remaining -= 1;
            }
        }
    }
}

impl Fitter {
    fn new(budget: u64, header: String) -> Result<Self, StoreError> {
        let header = escape(&with_notices(&header));
        let bytes = usize::try_from(budget.saturating_mul(4)).unwrap_or(usize::MAX);
        if header.len() > bytes {
            return Err(polylogue_model::Reason::BudgetTooSmall {
                part: "the required header".into(),
            }
            .into());
        }
        Ok(Self {
            room: bytes - header.len(),
            text: header,
            refs: Vec::new(),
            left_out: Vec::new(),
            pointers: Vec::new(),
            late: None,
            budget,
            sections: Vec::new(),
            prompts: None,
        })
    }

    fn section(&mut self, heading: &str, items: Vec<BriefItem>, what: &str, pull: &str) {
        if !items.is_empty() {
            self.sections.push(Section {
                heading: escape(&format!("\n{heading}\n")),
                items,
                what: what.into(),
                pull: pull.into(),
            });
        }
    }

    fn finish(
        mut self,
        closing: &str,
        mut expand: impl FnMut(&BriefItem) -> Result<Option<BriefItem>, StoreError>,
    ) -> Result<(String, Vec<String>, Vec<LeftOut>), StoreError> {
        // Reserve the required entry map at its largest possible counts/status,
        // not a second token limit. Counts are
        // computed over every candidate before any source expansion.
        let mut maps: Vec<String> = self
            .sections
            .iter()
            .map(|section| {
                EntryCounts::reserve(section.items.len()).line(
                    &section.what,
                    &section.pull,
                    &format!(
                        "; details not available (deadline, read failure, budget): {}",
                        section.items.len().saturating_mul(2)
                    ),
                )
            })
            .collect();
        let mut tail = String::new();
        for pointer in &self.pointers {
            writeln!(tail, "- {pointer}").expect("writing to a String");
        }
        if let Some(late) = &self.late {
            writeln!(tail, "{late}").expect("writing to a String");
        }
        writeln!(tail, "{closing}").expect("writing to a String");
        let tail = escape(&tail);
        let reserved = MAP_HEADING.len() + maps.iter().map(String::len).sum::<usize>() + tail.len();
        let Some(mut available) = ByteBudget::new(self.room, reserved) else {
            return Err(polylogue_model::Reason::BudgetTooSmall {
                part: "the required entry map".into(),
            }
            .into());
        };
        let has_prompts = self.prompts.is_some();
        if let Some(prompts) = self.prompts.take() {
            let (text, refs, shortened, omitted) = prompts.fit(available.left);
            available.left -= text.len();
            self.text.push_str(&text);
            self.refs.extend(refs);
            EntryCounts {
                whole: 0,
                shortened,
                omitted,
            }
            .report(
                &mut self.left_out,
                "operator prompts",
                self.budget,
                &prompts.pull,
            );
        }
        let mut shown: Vec<Vec<Option<usize>>> = Vec::new();
        // Admit a candidate only when its preview and attribution fit.
        for section in &self.sections {
            let mut lengths = vec![None; section.items.len()];
            let mut heading_added = false;
            for (item, length) in section.items.iter().zip(&mut lengths) {
                let first = preview_len(&item.text);
                let cost = entry(item, first).len()
                    + if heading_added {
                        0
                    } else {
                        section.heading.len()
                    };
                if available.replace(0, cost, 0) {
                    *length = Some(first);
                    heading_added = true;
                }
            }
            shown.push(lengths);
        }
        if !has_prompts && !self.sections.is_empty() && shown.iter().flatten().all(Option::is_none)
        {
            return Err(polylogue_model::Reason::BudgetTooSmall {
                part: "one candidate entry".into(),
            }
            .into());
        }
        first_lines(&self.sections, &mut shown, &mut available.left);
        // Only selected candidates may read their stored summaries or bodies,
        // under the caller's existing limit.
        let mut unavailable: Vec<Vec<&'static str>> = vec![Vec::new(); self.sections.len()];
        for (section_index, (section, lengths)) in
            self.sections.iter_mut().zip(&mut shown).enumerate()
        {
            for (item, length) in section.items.iter_mut().zip(lengths) {
                let Some(start) = *length else {
                    continue;
                };
                if available.left == 0 {
                    continue;
                }
                // Replace a contents entry only when the whole cited page fits.
                if let Some(Expansion::Page(full)) = &item.expansion {
                    let bytes = full.text.len();
                    if available.replace(entry(item, start).len(), entry(full, bytes).len(), 0) {
                        let Some(Expansion::Page(full)) = item.expansion.take() else {
                            unreachable!()
                        };
                        *item = *full;
                        *length = Some(bytes);
                    } else {
                        self.left_out.push(LeftOut {
                            item: item.refs.join(" "),
                            reason: "full page exceeds budget, showing contents".into(),
                        });
                    }
                    continue;
                }
                let expanded = match expand(item) {
                    Ok(Some(expanded)) => expanded,
                    Ok(None) => continue,
                    Err(error) => {
                        unavailable[section_index].push(
                            if matches!(error, StoreError::ReadDeadlineExceeded) {
                                "deadline"
                            } else {
                                "read failure"
                            },
                        );
                        self.left_out.push(LeftOut {
                            item: format!("details of {}", item.refs.join(" ")),
                            reason: format!("not available ({error})"),
                        });
                        BriefItem {
                            expansion: None,
                            attribution: item.attribution.clone(),
                            refs: item.refs.clone(),
                            text: format!("Details not available ({error}).\n{}", item.text),
                        }
                    }
                };
                let first = preview_len(&expanded.text);
                let before = entry(item, start).len();
                let after = entry(&expanded, first).len();
                if available.replace(before, after, 0) {
                    *item = expanded;
                    *length = Some(first);
                } else {
                    unavailable[section_index].push("budget");
                    self.left_out.push(LeftOut {
                        item: format!("details of {}", item.refs.join(" ")),
                        reason: format!(
                            "budget cannot fit source attribution; expand: {}",
                            section.pull
                        ),
                    });
                }
            }
        }
        // First give every selected candidate its share of a useful first
        // line; then spend the remaining expansion budget in stable order.
        first_lines(&self.sections, &mut shown, &mut available.left);
        for (section, lengths) in self.sections.iter().zip(&mut shown) {
            for (item, length) in section.items.iter().zip(lengths) {
                if let Some(start) = *length {
                    let end = fit_prefix(item, start, item.text.len(), available.left);
                    available.left -= entry(item, end).len() - entry(item, start).len();
                    *length = Some(end);
                }
            }
        }
        for (section_index, ((section, lengths), map)) in
            self.sections.iter().zip(shown).zip(&mut maps).enumerate()
        {
            let whole = lengths
                .iter()
                .zip(&section.items)
                .filter(|(length, item)| **length == Some(item.text.len()))
                .count();
            let omitted = lengths.iter().filter(|length| length.is_none()).count();
            let shortened = section.items.len() - whole - omitted;
            if omitted < section.items.len() {
                self.text.push_str(&section.heading);
            }
            for (item, length) in section.items.iter().zip(lengths) {
                if let Some(length) = length {
                    self.text.push_str(&entry(item, length));
                    self.refs.extend(item.refs.iter().cloned());
                }
            }
            // Replacing the long reservation with these counts only releases
            // space. Every section keeps its pull command, even when omitted.
            let failures = unavailable[section_index].len();
            unavailable[section_index].sort_unstable();
            unavailable[section_index].dedup();
            let status = if failures == 0 {
                String::new()
            } else {
                format!(
                    "; details not available ({}): {failures}",
                    unavailable[section_index].join(", ")
                )
            };
            let counts = EntryCounts {
                whole,
                shortened,
                omitted,
            };
            *map = counts.line(&section.what, &section.pull, &status);
            counts.report(
                &mut self.left_out,
                &section.what,
                self.budget,
                &section.pull,
            );
        }
        self.text.push_str(MAP_HEADING);
        for map in maps {
            self.text.push_str(&map);
        }
        self.text.push_str(&tail);
        Ok((self.text, self.refs, self.left_out))
    }
}

/// The sections that ran into the brief's deadline. Each section that reads
/// the archive runs through [`LateSections::section`]; one that meets the
/// deadline is left out with reason `deadline`, and the brief answers with
/// the sections it has instead of nothing.
#[derive(Default)]
struct LateSections {
    late: Vec<&'static str>,
    failed: Vec<LeftOut>,
}

impl LateSections {
    fn section<T>(
        &mut self,
        reader: &Reader<'_>,
        what: &'static str,
        work: impl FnOnce() -> Result<T, StoreError>,
    ) -> Option<T> {
        match reader.check().and_then(|()| work()) {
            Ok(value) => Some(value),
            Err(StoreError::ReadDeadlineExceeded) => {
                self.late.push(what);
                None
            }
            Err(error) => {
                self.failed.push(LeftOut {
                    item: what.into(),
                    reason: format!("not available ({error})"),
                });
                None
            }
        }
    }

    fn show_failures(&mut self, fit: &mut Fitter) {
        for failure in self.failed.drain(..) {
            fit.pointers
                .push(format!("{}: {}", failure.item, failure.reason));
            fit.left_out.push(failure);
        }
    }
}

/// Peers already passed the live and visibility predicates on this read.
fn live_items(
    live: &[polylogue_store::ScopedLiveSession],
    now: i64,
    zone: &jiff::tz::TimeZone,
) -> Vec<BriefItem> {
    live.iter()
        .map(|peer| {
            let s = &peer.session;
            let id = s.session.id.to_string();
            let state = peer.state.as_str();
            let title = s
                .session
                .title
                .as_deref()
                .map_or("untitled".into(), |t| t.to_owned());
            let mut line = format!("- {id}  {title}: {state}");
            if let Some(on) = s.waiting_on_at(now) {
                write!(line, " ({on})").expect("writing to a String");
            }
            if let Some(cwd) = s.session.cwd.as_deref() {
                write!(line, ", in {cwd}").expect("writing to a String");
            }
            if let Some(task) = s.task() {
                write!(line, ", task {task}").expect("writing to a String");
            }
            if s.edited_files() > 0 {
                let files = s.edited_files();
                let noun = if files == 1 { "file" } else { "files" };
                write!(line, ", uncommitted edits to {files} {noun}").expect("writing to a String");
            }

            if let Some(todo) = s.todo() {
                write!(line, ", doing \"{}\"", todo).expect("writing to a String");
            }
            if let Some(at) = s.last_event_at().and_then(Timestamp::from_unix_ms) {
                write!(line, ", last event {}", day(Some(at), zone)).expect("writing to a String");
            }
            BriefItem {
                expansion: None,
                attribution: None,
                text: line,
                refs: vec![format!("session:{id}")],
            }
        })
        .collect()
}

/// What a recent session did, in a few lines, from its stored summary and
/// its live facts.
/// One key's recorded runs: count, total and longest; calls with no
/// result or no usable clocks are counted beside them, never as durations.
fn command_time_line(c: &polylogue_store::measure::time::CommandTime) -> String {
    let ms =
        |ms: i64| polylogue_render::duration(ms as u64, polylogue_render::DurationUnit::Second);
    let mut line = if c.timed == 0 {
        format!("- {}: no timed run", c.key)
    } else {
        format!(
            "- {}: {} timed, {} total, longest {}",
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

fn session_item(
    s: &ScopeSession,
    summary: Option<&SessionSummary>,
    now: i64,
    zone: &jiff::tz::TimeZone,
) -> BriefItem {
    let id = s.session.id.to_string();
    let mut refs = vec![format!("session:{id}")];
    let counted = s.session.messages.map_or_else(
        || "messages not counted yet".to_owned(),
        |n| format!("{n} messages"),
    );
    let mut text = format!(
        "- {}  recorded title: {}  ({counted})  {id}",
        day(s.session.last_activity, zone),
        s.session
            .title
            .as_deref()
            .map_or_else(|| "untitled".into(), |t| t.to_owned()),
    );
    if let Some(tree) = &s.worktree {
        write!(text, "  [worktree {tree}]").expect("writing to a String");
    }
    if !s.members.is_empty() {
        let members: Vec<String> = s
            .members
            .iter()
            .map(|(kind, n)| match kind.as_str() {
                "main" => format!("{n} continued, forked or resumed"),
                kind => format!("{n} {kind}{}", if *n == 1 { "" } else { "s" }),
            })
            .collect();
        write!(text, "\n    with: {}", members.join(", "))
            .expect("writing to String is infallible");
    }
    let mut did = Vec::new();
    let mut open = Vec::new();
    if let Some(work) = summary {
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
    }
    if let Some(task) = s.task() {
        did.push(format!("claimed {task}; no close or release observed"));
    }
    if !did.is_empty() {
        write!(text, "\n    did: {}", did.join("; ")).expect("writing to String is infallible");
    }
    if let Some(work) = summary {
        refs.extend(work.unfinished_calls.iter().map(ToString::to_string));
    }
    if s.open_tool_call() || summary.is_some_and(|w| !w.unfinished_calls.is_empty()) {
        open.push("a tool call never finished".to_owned());
    }
    if let Some(w) = s.waiting_on_at(now) {
        open.push(format!("waiting on {w}"));
    }
    if !open.is_empty() {
        write!(text, "\n    open: {}", open.join("; ")).expect("writing to String is infallible");
    }
    if let Some(answer) = summary
        .and_then(|w| w.last_answer.as_ref())
        .map(|answer| answer.text.as_str())
    {
        match structured_answer(answer) {
            Some(fields) if !fields.is_empty() => {
                write!(text, "\n    last answer fields:").expect("writing to a String");
                for field in fields {
                    write!(text, "\n      {field}").expect("writing to a String");
                }
                write!(text, "\n      rest: `polylogue session:{id} read --last 1`")
                    .expect("writing to a String");
            }
            _ => {
                write!(text, "\n    last answer: \"{}\"", answer).expect("writing to a String");
            }
        }
    }
    BriefItem {
        expansion: Some(Expansion::Session(Box::new(s.clone()))),
        attribution: Some(format!(
            "archived session; {} messages; last observed {}; current external state unverified",
            s.session
                .messages
                .map_or("unknown".into(), |count| count.to_string()),
            day(s.session.last_activity, zone)
        )),
        text,
        refs,
    }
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

fn compact_directory(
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
    )?;
    let ids = reader.recent_ids(&dirs, RECENT + 1)?;
    let more = ids.len() > RECENT;
    fit.section(
        "Recent sessions:",
        ids.into_iter()
            .take(RECENT)
            .map(|session| BriefItem {
                text: String::new(),
                refs: vec![Reference::Session(session).to_string()],
                expansion: None,
                attribution: None,
            })
            .collect(),
        "recent sessions",
        "polylogue here",
    );
    if more {
        let omission = match reader.count_under(&dirs) {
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
        };
        fit.left_out.push(omission);
    }
    let (text, refs, left_out) = fit.finish("", |_| Ok(None))?;
    Ok(PreparedBrief {
        event: DeliveryEvent::SessionBrief,
        text,
        empty: refs.is_empty() && left_out.is_empty(),
        refs,
        left_out,
        search_summary: None,
        next: None,
    })
}

fn directory_methods(
    brief: &BriefContext<'_, '_>,
    cwd: &Path,
) -> Result<Vec<BriefItem>, StoreError> {
    use crate::daemon::query::{self, QueryRequest};
    use polylogue_model::read::Applicability;
    let reader = brief.reader;
    let reviewed = "kind:method current:true (author:operator OR (agent:true judged:accepted))";
    let candidates = annotations::list(reader, reviewed, brief.context)?;
    if candidates.is_empty() {
        return Ok(Vec::new());
    }
    let request = QueryRequest::new("", std::sync::Arc::clone(brief.context));
    let mut options = query::execution_options(reader, &request, 0)
        .map_err(|failure| annotations::store_error(&failure, reviewed))?;
    options.here = Some(
        crate::daemon::here::scope(cwd, reader)
            .map_err(|failure| annotations::store_error(&failure, reviewed))?,
    );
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
            Applicability::Applicable => items.push(BriefItem {
                expansion: None,
                attribution: Some(format!(
                    "{} via {}",
                    note.fact.author,
                    note.fact.via.as_str()
                )),
                text: format!(
                    "{} · polylogue {reference} read",
                    note.fact.key.unwrap_or_default()
                ),
                refs: vec![reference],
            }),
            Applicability::Unassessed => unknown += 1,
            Applicability::NotApplicable => {}
        }
    }
    if unknown > 0 {
        items.push(BriefItem{expansion:None,attribution:Some("archive checks".into()),text:format!("{unknown} methods unassessed. Read conditions with polylogue 'annotations where {reviewed}' read"),refs:vec![]});
    }
    Ok(items)
}

fn compact_boundary(reader: &Reader<'_>, session: &SessionId) -> Result<BriefItem, StoreError> {
    use polylogue_store::items::ItemLookup;
    let mut item = BriefItem {
        expansion: None,
        attribution: Some("latest recorded session boundary".into()),
        text: "no recorded compaction boundary".into(),
        refs: vec![Reference::Session(session.clone()).to_string()],
    };
    let Some(state) = reader.item_state(session)? else {
        return Ok(item);
    };
    let Some(i) = reader.item_find(
        state.session_pk,
        ItemLookup::Compaction,
        0..state.entries,
        false,
    )?
    else {
        return Ok(item);
    };
    let rows = reader.item_window(state.session_pk, i..i + 1, true, 1, |_| true)?;
    let ids = rows
        .first()
        .and_then(|row| row.entry.compaction.as_ref())
        .map(|boundary| boundary.evicted.as_slice())
        .unwrap_or_default();
    // A boundary alone does not say which earlier messages were kept.
    if let Some((first, rest)) = ids.split_first() {
        let first = Reference::Message(first.clone()).to_string();
        item.text = format!("{} recorded messages, first {first}", ids.len());
        item.refs.push(first);
        if let Some(last) = rest.last() {
            let last = Reference::Message(last.clone()).to_string();
            item.text.push_str(&format!(", last {last}"));
            item.refs.push(last);
        }
    } else {
        item.text = "not available (the boundary names no dropped messages)".into();
    }
    Ok(item)
}

fn session_start(
    brief: &BriefContext<'_, '_>,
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
    let mut deadline = LateSections::default();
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
    match (brief.coverage, gap) {
        (_, Some(reason)) => {
            writeln!(
                header,
                "The archive has not caught up yet: {reason}. `polylogue status` shows the rest."
            )
            .expect("writing to a String");
        }
        (Some(_), None) => {
            writeln!(
                header,
                "The archive had caught up with its inputs when this brief was made."
            )
            .expect("writing to a String");
        }
        (None, None) => {
            writeln!(
                header,
                "Whether the archive is behind was not read for this brief; `polylogue status` shows it."
            ).expect("writing to a String");
        }
    }
    if let Some(p) = &previous {
        writeln!(
            header,
            "Changes since your last brief at {}.",
            day(Some(p.at), context.clock.day.zone())
        )
        .expect("writing to a String");
    }
    let prompts = match &me {
        Some(s) if source == StartSource::Compact => deadline
            .section(reader, "operator prompts", || reader.prompts(s))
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
    let mut notes = deadline
        .section(reader, "operator notes", || {
            operator_note_ids(reader, targets.clone(), previous.map(|p| p.seq), context)
        })
        .unwrap_or_default();
    let live = deadline.section(reader, "live sessions", || {
        reader.live_under(&dirs, me.as_deref(), now.unix_ms())
    });
    let recent = deadline.section(reader, "recent sessions", || {
        reader.sessions_under(&dirs, me.as_deref(), previous.map(|p| p.at))
    });
    // Empty after excluding the receiver or applying the delivery delta
    // says nothing about the original directory population.
    let no_sessions = recent.as_ref().is_some_and(|rows| rows.is_empty())
        && ((me.is_none() && previous.is_none())
            || deadline
                .section(reader, "directory membership", || {
                    reader.recent_ids(&dirs, 1)
                })
                .is_some_and(|ids| ids.is_empty()));
    let mut recent = recent.unwrap_or_default();
    label_worktrees(&mut recent, &scope_dirs(cwd), &dirs);
    if let Some(repos) = deadline.section(reader, "repository scope", || reader.repos_under(&dirs))
    {
        let extra: Vec<_> = repos
            .into_iter()
            .map(Reference::Repo)
            .filter(|r| !targets.contains(r))
            .collect();
        if !extra.is_empty() {
            targets.extend(extra.iter().cloned());
            if let Some(additional) = deadline.section(reader, "repository notes", || {
                operator_note_ids(reader, extra, previous.map(|p| p.seq), context)
            }) {
                let mut known: std::collections::HashSet<_> = notes.iter().cloned().collect();
                notes.extend(additional.into_iter().filter(|r| known.insert(r.clone())));
            }
        }
    }
    let beads = deadline.section(reader, "open Beads", || reader.open_beads(&dirs));
    let annotation_scope = targets
        .iter()
        .map(|reference| {
            format!(
                "about:{}",
                serde_json::to_string(&reference.to_string()).expect("reference serializes")
            )
        })
        .collect::<Vec<_>>()
        .join(" OR ");
    let operator_notes_command = format!(
        "polylogue {}",
        polylogue_render::shell_quote(&format!(
            "annotations where author:operator ({annotation_scope})"
        ))
    );
    let other_annotations_command = format!(
        "polylogue {}",
        polylogue_render::shell_quote(&format!(
            "annotations where NOT author:operator judged:unknown ({annotation_scope})"
        ))
    );

    // A harness session a hook starts may hold no Polylogue instructions;
    // a caller that asks for a brief already reads the tool's.
    let with_manual = delivery_id.is_some()
        && matches!(
            source,
            StartSource::Startup | StartSource::Clear | StartSource::Compact
        );
    if with_manual {
        header.push_str("\nAgent manual:\n");
        header.push_str(&crate::explain::text());
        header.push('\n');
    }
    if no_sessions {
        writeln!(header, "No session is recorded for this directory: {here}.")
            .expect("writing to a String");
    }
    let mut fit = Fitter::new(budget, header)?;
    if let Some(session) = &me
        && !prompts.is_empty()
    {
        fit.prompts = Some(OperatorPrompts::new(
            session,
            &prompts,
            context.clock.day.zone(),
        ));
    }
    if source == StartSource::Compact
        && let Some(id) = session
    {
        let pull = format!("polylogue session:{id} read");
        if let Some(Some((reference, plan))) =
            deadline.section(reader, "latest plan", || reader.latest_plan(id))
        {
            fit.section(
                "Latest recorded plan:",
                vec![BriefItem {
                    expansion: None,
                    attribution: Some("recorded tool input".into()),
                    text: archive_json(&plan),
                    refs: vec![reference.to_string()],
                }],
                "latest plan",
                &pull,
            );
        }
        if let Some(Some(summary)) =
            deadline.section(reader, "recent failures", || reader.session_summary(id))
        {
            fit.section(
                "Failed calls in the latest exchange:",
                summary
                    .failed_calls
                    .into_iter()
                    .map(|(reference, text)| BriefItem {
                        expansion: None,
                        attribution: Some("recorded tool outcome".into()),
                        text,
                        refs: vec![reference.to_string()],
                    })
                    .collect(),
                "failed tool calls",
                &pull,
            );
        }
        if let Some(item) = deadline.section(reader, "compaction boundary", || {
            compact_boundary(reader, id)
        }) {
            fit.section(
                "Messages dropped by compaction:",
                vec![item],
                "compaction boundary",
                &pull,
            );
        }
    }

    fit.section(
        "Notes from the operator:",
        notes.into_iter().map(|reference| BriefItem {
            text: format!("Scoped annotation {reference}"),
            refs: vec![Reference::Annotation(reference.clone()).to_string()],
            expansion: Some(Expansion::Annotation(reference)),
            attribution: Some("operator's or accepted annotation, exact revision; content not expanded; recheck before use".into()),
        }).collect(),
        "operator notes",
        &operator_notes_command,
    );
    if let Some(pages) = deadline.section(reader, "pages", || pages::scoped(brief, &targets)) {
        fit.section("Pages here:", pages, "pages", "polylogue pages");
    }
    if let Some(methods) =
        deadline.section(reader, "method checks", || directory_methods(brief, cwd))
    {
        fit.section(
            "Methods that apply here:",
            methods,
            "methods",
            "polylogue 'annotations where kind:method applies:here' read",
        );
    }
    if let Some(live) = live {
        fit.section(
            "Other agents working here now:",
            live_items(&live, now.unix_ms(), context.clock.day.zone()),
            "live sessions",
            "polylogue running",
        );
    }
    let beads: Vec<BriefItem> = beads
        .unwrap_or_default()
        .into_iter()
        .map(|b| BriefItem {
                expansion: None,
                attribution: None,
            text: format!(
                "- {}: last observed claim by {}; session last active {}; no close or release observed; current external state unverified",
                b.id,
                b.session,
                day(b.last_active, context.clock.day.zone())
            ),
            refs: vec![format!("session:{}", b.session)],
        })
        .collect();
    fit.section(
        "Bead claims last observed here, with no observed close or release:",
        beads,
        "open Beads",
        "polylogue 'task:*'",
    );
    let sessions = recent
        .iter()
        .map(|s| {
            session_item(
                s,
                None,
                context.clock.now.as_millisecond(),
                context.clock.day.zone(),
            )
        })
        .collect();
    fit.section(
        "Recent sessions here, and what they did:",
        sessions,
        "recent sessions",
        &format!(
            "polylogue {}",
            polylogue_render::shell_quote(&format!("cwd:{}", annotations::quoted(&here))),
        ),
    );
    // What recorded commands took in these sessions: the same call
    // intervals a session's time attributes, never an estimate per stage.
    let ids: Vec<String> = recent.iter().map(|s| s.session.id.to_string()).collect();
    if let Some(commands) = deadline.section(reader, "command durations", || {
        polylogue_store::measure::time::command_times(reader, &ids)
    }) {
        let commands = commands
            .into_iter()
            .map(|c| BriefItem {
                expansion: None,
                attribution: None,
                text: command_time_line(&c),
                refs: Vec::new(),
            })
            .collect();
        fit.section(
            "Recorded command durations in those sessions (call to its result):",
            commands,
            "command durations",
            &format!(
                "polylogue {} --json",
                polylogue_render::shell_quote(&format!(
                    "cwd:{} | measure time",
                    annotations::quoted(&here)
                )),
            ),
        );
    }
    // Checks that failed in a checkout here with no later pass there.
    if let Some(history) = brief.checks
        && let Some(failing) = deadline.section(reader, "failing checks", || {
            polylogue_store::devkit_checks::failing(history, &dirs).map_err(StoreError::from)
        })
    {
        let failing = failing
            .into_iter()
            .map(|c| {
                let place = Path::new(&c.checkout)
                    .file_name()
                    .map_or(c.checkout.clone(), |n| n.to_string_lossy().into_owned());
                let mut text = format!(
                    "- {} {} in {place}: {} failed run{} since its last pass; latest {} (run {})",
                    c.command,
                    c.args,
                    c.failures,
                    if c.failures == 1 { "" } else { "s" },
                    day(
                        Timestamp::from_unix_ms(c.latest_at_ms),
                        context.clock.day.zone()
                    ),
                    c.latest_run,
                );
                if let Some(failure) = &c.failure {
                    write!(text, ": {failure}").expect("writing to a String");
                }
                BriefItem {
                    expansion: None,
                    attribution: Some("devkit run history; not re-run".into()),
                    text,
                    refs: Vec::new(),
                }
            })
            .collect();
        fit.section(
            "Checks that failed here with no later pass:",
            failing,
            "failing checks",
            "cargo xtask history",
        );
    }
    let notices = deadline.section(reader, "notices", || {
        reader.pending_notice_candidates(&dirs, me.as_deref())
    });
    let (notices, inspect_count) = notices.unwrap_or_default();
    if inspect_count > 0 {
        fit.left_out.push(LeftOut {
            item: format!("{inspect_count} signal records"),
            reason: "recipient/directory scope or historical effect state requires inspection"
                .into(),
        });
        fit.pointers.push(format!("{inspect_count} signal records require recipient/directory scope or effect-state inspection; inspect: `polylogue notices`"));
    }
    let notices = notices
        .into_iter()
        .map(|row| BriefItem {
            expansion: Some(Expansion::Notice(row.id.clone())),
            attribution: Some(format!(
                "sender:notice; last observed {}; no outcome recorded",
                day(Some(row.at), context.clock.day.zone())
            )),
            text: format!("Signal notice {}; contents not expanded", row.id),
            refs: vec![format!("delivery:{}", row.id)],
        })
        .collect();
    fit.section("Signal notices:", notices, "notices", "polylogue notices");

    if let Some(other_annotations @ 1..) =
        deadline.section(reader, "annotations by other authors", || {
            unjudged_other_annotations(reader, &targets, context)
        })
    {
        fit.left_out.push(LeftOut {
            item: format!("{other_annotations} annotations by other authors"),
            reason: "an annotation by another author needs an eligible operator judgment before injection".into(),
        });
        fit.pointers.push(format!(
            "{other_annotations} annotations by other authors, not yet accepted: `{other_annotations_command}`"
        ));
    }
    deadline.show_failures(&mut fit);
    if !deadline.late.is_empty() {
        for what in &deadline.late {
            fit.left_out.push(LeftOut {
                item: (*what).into(),
                reason: "deadline".into(),
            });
        }
        fit.late = Some(format!(
            "Not available before the deadline: {}; the whole brief: `polylogue brief --cwd {} --deadline none`",
            deadline.late.join(", "),
            polylogue_render::shell_quote(&here)
        ));
    }
    let no_candidates = fit.refs.is_empty()
        && fit.sections.is_empty()
        && fit.pointers.is_empty()
        && fit.late.is_none();
    let closing = if no_candidates && previous.is_some() {
        "Nothing changed."
    } else {
        "Earlier work on a topic: `polylogue 'WORDS' brief`."
    };
    let (text, refs, left_out) = fit.finish(closing, |item| {
        if let Some(Expansion::Annotation(reference)) = &item.expansion {
            let note = selected_note(reader, reference)?;
            return annotation_item(reader, &note, context).map(Some);
        }

        if let Some(Expansion::Notice(delivery)) = &item.expansion {
            let Some((_, text)) = reader.delivery(delivery)? else {
                return Err(StoreError::NotFound(format!("delivery {delivery}")));
            };
            return Ok(Some(BriefItem {
                expansion: None,
                attribution: item.attribution.clone(),
                text,
                refs: item.refs.clone(),
            }));
        }
        let Some(Expansion::Session(session)) = &item.expansion else {
            return Ok(None);
        };
        reader.check()?;
        let mut expanded = session_item(
            session,
            reader.session_summary(&session.session.id)?.as_ref(),
            context.clock.now.as_millisecond(),
            context.clock.day.zone(),
        );
        let notes = operator_notes(
            reader,
            vec![Reference::Session(session.session.id.clone())],
            previous.map(|p| p.seq),
            context,
        )?;
        let mut text = String::new();
        for note in notes {
            let note = annotation_item(reader, &note, context)?;
            writeln!(text, "{}", note.text).expect("writing to a String");
            if let Some(attribution) = &note.attribution {
                let target = expanded.attribution.get_or_insert_with(String::new);
                write!(target, "; {attribution}").expect("writing to a String");
            }
            expanded.refs.extend(note.refs);
        }
        if let Some(prompt) = reader.latest_prompt(&session.session.id.to_string())? {
            text.push_str(&prompt.text);
            text.push_str("\n\nStored session/model record:\n");
            expanded
                .refs
                .push(polylogue_model::message_reference(&prompt.message_id));
            let attribution = expanded.attribution.get_or_insert_with(String::new);
            write!(attribution, "; latest observed request recorded written_by:{} message:{}; older prompts: `polylogue session:{} read --view dialogue`", prompt.written_by, prompt.message_id, session.session.id).expect("writing to a String");
        }
        text.push_str(&expanded.text);
        expanded.text = text;
        Ok(Some(expanded))
    })?;
    let empty = refs.is_empty() && left_out.is_empty() && !with_manual;
    Ok(PreparedBrief {
        event: match source {
            StartSource::Startup | StartSource::Clear => DeliveryEvent::SessionStart,
            StartSource::Resume => DeliveryEvent::Resume,
            StartSource::Compact => DeliveryEvent::Compaction,
        },
        text,
        refs,
        left_out,
        search_summary: None,
        empty,
        next: None,
    })
}
/// One line per session (title, harness, directory, last activity, live
/// state, reference); the budget decides how many lines, and the entry map
/// counts the rest.
fn session_index(
    reader: &Reader<'_>,
    sessions: &[SessionId],
    budget: u64,
    delivery_id: Option<&str>,
    context: &std::sync::Arc<polylogue_reading::operation::Context>,
) -> Result<PreparedBrief, StoreError> {
    let zone = context.clock.day.zone();
    let now = context.clock.now.as_millisecond();
    let mut items = Vec::with_capacity(sessions.len());
    for session in sessions {
        reader.check()?;
        let id = session.to_string();
        let harness = session.origin().to_string();
        let text = match reader.session_header(session)? {
            None => missing_session(session),
            Some((found, title)) => {
                let live = reader.live_state(&id, now)?;
                let last = live
                    .as_ref()
                    .and_then(|live| live.last_active_at)
                    .and_then(Timestamp::from_unix_ms);
                format!(
                    "{} · {harness} · {} · last active {} · {}",
                    title.as_deref().unwrap_or("untitled"),
                    found.cwd.last().map_or("directory unknown", String::as_str),
                    day(last, zone),
                    live.map_or("unknown", |live| live.view.state.as_str()),
                )
            }
        };
        items.push(BriefItem {
            expansion: None,
            attribution: Some(format!(
                "archived session metadata; session:{id}; live state at {}",
                day(Some(context.clock.now.into()), zone)
            )),
            text,
            refs: vec![format!("session:{id}")],
        });
    }
    let mut fit = Fitter::new(
        budget,
        format!(
            "{}Polylogue index of {} sessions named together{}\n",
            first_line("session index", delivery_id),
            sessions.len(),
            delivered(delivery_id)
        ),
    )?;
    fit.section(
        &format!(
            "Times are in {}.\nOne line per session: title, harness, directory, last activity, live state:",
            context.clock.day.zone_name()
        ),
        items,
        "sessions",
        "polylogue REF brief",
    );
    let (text, refs, left_out) =
        fit.finish("\n`polylogue REF brief` for any of these.", |_| Ok(None))?;
    Ok(PreparedBrief {
        event: DeliveryEvent::SessionBrief,
        text,
        refs,
        left_out,
        search_summary: None,
        empty: false,
        next: None,
    })
}

fn rows_brief(
    brief: &BriefContext<'_, '_>,
    references: &[Reference],
    cwd: Option<&Path>,
    recipient: Option<&SessionId>,
    continuation: Option<&(String, String)>,
    budget: u64,
) -> Result<PreparedBrief, StoreError> {
    let reader = brief.reader;
    let context = brief.context;
    let mut fitter = Fitter::new(budget, first_line("rows brief", brief.delivery_id))?;
    let mut rows = Vec::new();
    for reference in references {
        if let Reference::Page(page) = reference {
            let stored = reader
                .page(page)?
                .ok_or_else(|| StoreError::NotFound(reference.to_string()))?;
            rows.push(pages::entry_for(brief, &stored, true)?);
            continue;
        }
        let line = format!(
            "polylogue {} read",
            polylogue_render::shell_quote(&reference.to_string())
        );
        rows.push(BriefItem {
            expansion: Some(Expansion::Row(reference.clone())),
            attribution: Some(format!("{}; read: {line}", reference.kind().as_str())),
            text: "Selected reference. Content not expanded.".into(),
            refs: vec![reference.to_string()],
        });
    }
    let mut notes = Vec::new();
    if !references.is_empty() {
        for annotation in operator_notes(reader, references.to_vec(), None, context)? {
            notes.push(annotation_item(reader, &annotation, context)?);
        }
    }
    fitter.section("Selected rows", rows, "rows", "polylogue REF read");
    fitter.section(
        "Decisions, findings and open ends",
        notes,
        "annotations",
        "polylogue annotation:ID read",
    );
    let unjudged = if references.is_empty() {
        0
    } else {
        unjudged_other_annotations(reader, references, context)?
    };
    let mut closing = format!(
        "{} rows; {unjudged} agent annotations without operator judgment.",
        references.len()
    );
    if let Some((query, cursor)) = continuation {
        let command = brief_command(query, cwd, recipient);
        let budget = budget_arg(budget);
        writeln!(
            closing,
            "\nMore rows: `{command} --cursor {cursor} --budget {budget}`"
        )
        .expect("writing to a String");
    }
    let room = fitter.room;
    let (text, refs, left_out) = fitter.finish(&closing, |item| {
        let Some(Expansion::Row(reference)) = &item.expansion else {
            return Ok(None);
        };
        let missing = || StoreError::NotFound(reference.to_string());
        let mut attribution = item.attribution.clone();
        let text = match reference {
            Reference::Message(id) => {
                let passage = reader.passage(&id.to_string())?.ok_or_else(missing)?;
                if let Some(label) = &mut attribution {
                    write!(label, "; written by {}", passage.written_by)
                        .expect("writing to a String");
                }
                passage.text
            }
            Reference::Session(id) => {
                let (_, title) = reader.session_header(id)?.ok_or_else(missing)?;
                title.unwrap_or_else(|| "No recorded title.".into())
            }
            Reference::Document(id) => {
                let document = reader.select_document(id)?.ok_or_else(missing)?;
                let mut text = String::new();
                // Once the raw text exceeds the entire envelope it cannot
                // fit. Keep the overflow so the fitter reports shortening.
                document.visit_blocks(polylogue_store::read::VisitFrom::First, |_, block| {
                    if let Some(part) = block.text() {
                        if !text.is_empty() {
                            text.push_str("\n\n");
                        }
                        text.push_str(prefix(
                            part,
                            room.saturating_sub(text.len()).saturating_add(4),
                        ));
                    }
                    if text.len() > room {
                        std::ops::ControlFlow::Break(())
                    } else {
                        std::ops::ControlFlow::Continue(())
                    }
                })?;
                text
            }
            Reference::Annotation(revision) => {
                let annotation = reader.annotation(revision)?.ok_or_else(missing)?;
                let exact = polylogue_model::RevisionReference::exact(
                    annotation.fact.root.clone(),
                    annotation.fact.id.clone(),
                );
                if reader.annotation_is_unexpired(&exact, context.clock.now.into())?
                    && eligible_revision(reader, &exact, context)?
                {
                    return annotation_item(reader, &annotation, context).map(Some);
                }
                "Annotation outside the current brief policy. Read the reference for details."
                    .into()
            }
            _ => return Ok(None),
        };
        Ok(Some(BriefItem {
            expansion: None,
            attribution,
            refs: item.refs.clone(),
            text,
        }))
    })?;
    Ok(PreparedBrief {
        event: DeliveryEvent::SessionBrief,
        text,
        refs,
        left_out,
        search_summary: None,
        empty: references.is_empty(),
        next: continuation.map(|(_, cursor)| cursor.clone()),
    })
}

pub(crate) fn brief_command(
    selection: &str,
    cwd: Option<&Path>,
    recipient: Option<&SessionId>,
) -> String {
    let mut command = format!(
        "polylogue {} brief",
        polylogue_render::shell_quote(selection)
    );
    if let Some(cwd) = cwd {
        write!(
            command,
            " --cwd {}",
            polylogue_render::shell_quote(&cwd.to_string_lossy())
        )
        .expect("writing to a String");
    }
    if let Some(session) = recipient {
        write!(
            command,
            " --for {}",
            polylogue_render::shell_quote(&session.to_string())
        )
        .expect("writing to a String");
    }
    command
}

fn budget_arg(budget: u64) -> String {
    if budget == u64::MAX {
        "none".to_owned()
    } else {
        budget.to_string()
    }
}

pub(crate) fn missing_session(session: &SessionId) -> String {
    let mut text = format!("session {session} is not in the archive (yet)");
    if let Some(origin) = polylogue_sources::origin::by_name(session.origin().as_str())
        && origin.web.is_some()
    {
        write!(text, "; capture it with `polylogue import {}`", origin.name)
            .expect("writing to a String");
    }
    text
}

fn session_brief(
    reader: &Reader<'_>,
    session: &SessionId,
    follow_continuations: bool,
    budget: u64,
    delivery_id: Option<&str>,
    context: &std::sync::Arc<polylogue_reading::operation::Context>,
) -> Result<PreparedBrief, StoreError> {
    let asked = session;
    let successor = if follow_continuations {
        reader.latest_continuation(asked)?
    } else {
        None
    };
    let session = successor.as_ref().unwrap_or(asked);
    let id = session.to_string();
    let Some((s, title)) = reader.session_header(session)? else {
        return Ok(PreparedBrief {
            event: DeliveryEvent::SessionBrief,
            text: escape(&missing_session(session)),
            refs: vec![format!("session:{session}")],
            left_out: Vec::new(),
            search_summary: None,
            empty: false,
            next: None,
        });
    };
    let mut deadline = LateSections::default();
    let prompts = deadline
        .section(reader, "operator prompts", || reader.prompts(&id))
        .unwrap_or_default();
    let ancestors = deadline.section(reader, "recorded ancestry", || {
        reader.session_ancestors(session)
    });
    let ancestry_known = ancestors.is_some();
    let mut note_targets: Vec<_> = ancestors
        .into_iter()
        .flatten()
        .map(Reference::Session)
        .collect();
    note_targets.push(Reference::Session(session.clone()));
    let summary = deadline
        .section(reader, "last exchange and files", || {
            reader.session_summary(session)
        })
        .flatten();
    if let Some(answer) = summary.as_ref().and_then(|s| s.last_answer.as_ref()) {
        note_targets.push(Reference::Message(answer.message.clone()));
    }
    let notes = deadline.section(reader, "operator notes", || {
        operator_notes(reader, note_targets, None, context)
    });
    // Finish the operator's notes before discretionary counts and summaries.
    // A partial ancestry or an unread note cannot establish a missing goal.
    let rendered = notes.and_then(|notes| {
        deadline.section(reader, "operator note text", || {
            let mut goals = Vec::new();
            let mut others = Vec::new();
            for note in notes {
                let item = annotation_item(reader, &note, context)?;
                if note.fact.kind == AnnotationKind::Goal {
                    goals.push(item);
                } else {
                    others.push(item);
                }
            }
            Ok((goals, others))
        })
    });
    let no_goal = ancestry_known && rendered.as_ref().is_some_and(|(goals, _)| goals.is_empty());
    let no_notes = rendered.as_ref().is_some_and(|(_, notes)| notes.is_empty());
    let (goals, note_items) = rendered.unwrap_or_default();
    let messages = deadline.section(reader, "session messages", || {
        let selected = reader.select_messages(session, true)?;
        Ok((selected.len()?, selected.parents().issues.clone()))
    });
    let session_reference = Reference::Session(session.clone());
    let other_annotations = deadline.section(reader, "annotations by other authors", || {
        unjudged_other_annotations(reader, std::slice::from_ref(&session_reference), context)
    });
    let open_items = deadline
        .section(reader, "open items", || reader.open_items(&id))
        .flatten()
        .unwrap_or_default();
    let state = deadline
        .section(reader, "session state", || {
            reader.live_state(&id, context.clock.now.as_millisecond())
        })
        .flatten();

    let mut text = first_line("takeover", delivery_id);
    let mut refs = vec![format!("session:{id}")];
    writeln!(
        text,
        "Polylogue takeover of session {id}{}",
        delivered(delivery_id)
    )
    .expect("writing to a String");
    if session != asked {
        writeln!(text, "Continuation of session {asked}.").expect("writing to a String");
        refs.push(format!("session:{asked}"));
    }
    if let Some(title) = title {
        writeln!(text, "Title: {title}").expect("writing to a String");
    }
    if let Some(cwd) = s.cwd.last() {
        writeln!(text, "Working directory: {cwd}").expect("writing to a String");
    }
    let shown_state = state
        .as_ref()
        .map_or("unknown", |live| live.view.state.as_str());
    writeln!(text, "Session state: {shown_state}").expect("writing to a String");
    if let Some(url) = polylogue_sources::origin::conversation_url(session) {
        writeln!(text, "Provider conversation: {url}").expect("writing to a String");
    }
    if let Some((count, _)) = &messages {
        writeln!(text, "Messages available: {count}").expect("writing to a String");
    }
    let mut left_out = Vec::new();
    if let Some(other_annotations @ 1..) = other_annotations {
        writeln!(
            text,
            "Annotations by other authors, not yet accepted: {other_annotations}; list them with `polylogue {}`.",
            polylogue_render::shell_quote(&format!(
                "annotations where NOT author:operator judged:unknown about:{}",
                serde_json::to_string(&session_reference.to_string())
                    .expect("reference serializes")
            ))
        ).expect("writing to a String");
        left_out.push(LeftOut {
            item: format!("{other_annotations} annotations by other authors"),
            reason: "an annotation by another author needs an eligible operator judgment before injection".into(),
        });
    }
    for issue in messages.iter().flat_map(|(_, issues)| issues) {
        writeln!(text, "Parents incomplete: {issue}").expect("writing to a String");
        left_out.push(LeftOut {
            item: "inherited session content".into(),
            reason: issue.to_string(),
        });
    }
    if open_items.any() {
        writeln!(text, "Left open: {}.", open_items.phrases().join("; "))
            .expect("writing to a String");
    }
    let mut fit = Fitter::new(budget, text)?;
    deadline.show_failures(&mut fit);
    for what in deadline.late {
        fit.pointers
            .push(format!("{what}: not available (deadline)"));
        fit.left_out.push(LeftOut {
            item: what.into(),
            reason: "deadline".into(),
        });
    }
    fit.refs.append(&mut refs);
    fit.left_out.append(&mut left_out);
    let pull = format!("polylogue {id} read");
    if no_goal {
        fit.pointers
            .push("Goal: no eligible authored goal is recorded".into());
    }
    if s.instructions.is_none() {
        fit.pointers
            .push("Recorded instructions: none recorded".into());
    }
    if no_notes {
        fit.pointers
            .push("Notes from the operator on it: none recorded".into());
    }
    if let Some(summary) = &summary {
        if summary.last_answer.is_none() {
            fit.pointers
                .push("The latest model answer: none recorded".into());
        }
        if summary.files_changed == 0 {
            fit.pointers
                .push("Recent changed files: none recorded".into());
        }
        if summary.failed_calls.is_empty() {
            fit.pointers
                .push("Failed calls in the latest exchange: none recorded".into());
        }
    } else {
        for section in [
            "The latest model answer",
            "Recent changed files",
            "Failed calls in the latest exchange",
        ] {
            fit.pointers.push(format!(
                "{section}: not available (session summary unavailable)"
            ));
        }
    }
    fit.section("Recorded goal:", goals, "goal", &pull);
    if let Some(instructions) = &s.instructions {
        fit.section(
            "Recorded instructions:",
            vec![BriefItem {
                expansion: None,
                attribution: Some("session start record".into()),
                refs: vec![session_reference.to_string()],
                text: instructions.clone(),
            }],
            "effective context",
            &pull,
        );
    }
    fit.section(
        "Notes from the operator on it:",
        note_items,
        "operator notes",
        &pull,
    );
    fit.section(
        &format!(
            "Times are in {}.\nThe operator's prompts in it, oldest first:",
            context.clock.day.zone_name()
        ),
        prompts
            .iter()
            .map(|p| BriefItem {
                expansion: None,
                attribution: Some(format!(
                    "written_by:human; author:operator; session:{id}; message:{}; at:{}",
                    p.message_id,
                    day(p.at, context.clock.day.zone())
                )),
                text: p.text.clone(),
                refs: vec![polylogue_model::message_reference(&p.message_id)],
            })
            .collect(),
        "operator prompts",
        &pull,
    );
    fit.section(
        "The latest model answer:",
        summary
            .as_ref()
            .and_then(|s| s.last_answer.as_ref())
            .map(|answer| BriefItem {
                expansion: None,
                attribution: Some("written_by:model; last answer".into()),
                text: answer.text.clone(),
                refs: vec![Reference::Message(answer.message.clone()).to_string()],
            })
            .into_iter()
            .collect(),
        "last answer",
        &pull,
    );
    if let Some(summary) = summary {
        fit.section(
            "Calls without a recorded result:",
            summary
                .unfinished_calls
                .into_iter()
                .map(|reference| BriefItem {
                    expansion: None,
                    attribution: Some("archived call".into()),
                    text: reference.to_string(),
                    refs: vec![reference.to_string()],
                })
                .collect(),
            "unfinished calls",
            &pull,
        );
        if summary.files_changed > 0 {
            fit.section(
                &format!("Recent changed files ({} total):", summary.files_changed),
                summary
                    .recent_files
                    .into_iter()
                    .map(|file| BriefItem {
                        expansion: None,
                        attribution: Some("successful file operation in the session".into()),
                        text: file,
                        refs: vec![session_reference.to_string()],
                    })
                    .collect(),
                "changed files",
                &pull,
            );
        }
        fit.section(
            "Failed calls in the latest exchange:",
            summary
                .failed_calls
                .into_iter()
                .map(|(reference, text)| BriefItem {
                    expansion: None,
                    attribution: Some("recorded tool outcome".into()),
                    text,
                    refs: vec![reference.to_string()],
                })
                .collect(),
            "failed tool calls",
            &pull,
        );
    }
    let (text, refs, left_out) = fit.finish(
        &format!("\nThe full session: `{pull}`; its dialogue: `{pull} --view dialogue`; its changes: `{pull} --view changes`."),
        |_| Ok(None),
    )?;
    Ok(PreparedBrief {
        event: DeliveryEvent::SessionBrief,
        text,
        refs,
        left_out,
        search_summary: None,
        empty: false,
        next: None,
    })
}

/// One message a search brief found.
struct Hit {
    session: String,
    message: String,
    /// The lists that rank it, by name.
    found_in: Vec<&'static str>,
    snippet: Option<String>,
}

/// A search brief's query: messages with every word in prose, every word in
/// tool output and, with `similarity`, every message ranked by similarity
/// to the whole text, ranked together by reciprocal rank fusion. With three
/// words or more, the messages holding all but one of them in prose are
/// further lists, one per word left out: a message holding more of the
/// words is in more lists and fuses higher, and a message that misses one
/// word of the question is still found. With three words or more the
/// messages a person submitted that hold every word are a list of their
/// own, and with four or more so are those holding all but one. With
/// `directory`, the word hits in
/// sessions there rank once more, each word list in a list of its own. A
/// directory list holds hits only: ranking every message of the directory
/// would read the directory's whole history to place a handful of rows.
/// Also the name of each list, in `found_in`'s numbering.
fn search_query(
    words: &[String],
    text: &str,
    similarity: bool,
    directory: Option<&str>,
    excluded_sessions: &[SessionId],
) -> Option<(String, Vec<&'static str>)> {
    let quoted = |prefix: &str, words: &mut dyn Iterator<Item = &String>| {
        words
            .map(|w| format!("{prefix}{}", annotations::quoted(w)))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let mut excluded = String::from("NOT written_by:harness");
    for session in excluded_sessions {
        write!(
            excluded,
            " NOT session:{}",
            annotations::quoted(&session.to_string())
        )
        .expect("writing to a String");
    }
    let mut lists: Vec<(&'static str, String)> = Vec::new();
    let mut word_terms = Vec::new();
    if !words.is_empty() {
        for (name, prefix) in [("prose", ""), ("output", "output:")] {
            let terms = quoted(prefix, &mut words.iter());
            lists.push((name, format!("messages where {excluded} {terms}")));
            word_terms.push(terms);
        }
    }
    if words.len() >= 3 {
        // What people submitted is searched once more by itself: an agent
        // restating a person outranks the person's own, shorter message.
        // A conjunction of two common words filtered by writer reads every
        // message that holds both, so these lists keep three words or more.
        lists.push((
            PEOPLE,
            format!(
                "messages where {excluded} written_by:human {}",
                quoted("", &mut words.iter())
            ),
        ));
        for left_out in 0..words.len() {
            let rest = || {
                words
                    .iter()
                    .enumerate()
                    .filter(move |(at, _)| *at != left_out)
                    .map(|(_, word)| word)
            };
            lists.push((
                ONE_WORD_SHORT,
                format!("messages where {excluded} {}", quoted("", &mut rest())),
            ));
            if words.len() >= 4 {
                lists.push((
                    PEOPLE_ONE_WORD_SHORT,
                    format!(
                        "messages where {excluded} written_by:human {}",
                        quoted("", &mut rest())
                    ),
                ));
            }
        }
    }
    if similarity {
        lists.push((
            "semantic",
            format!(
                "messages where {excluded} similar:{}",
                annotations::quoted(text)
            ),
        ));
    }
    let ((_, first), rest) = lists.split_first()?;
    let mut query = first.clone();
    for (_, other) in rest {
        query.push_str(&format!(" | union ({other})"));
    }
    if let Some(dir) = directory {
        for terms in &word_terms {
            query.push_str(&format!(
                " | fuse (messages where {excluded} cwd:{} {terms})",
                annotations::quoted(dir)
            ));
        }
    }
    Some((query, lists.iter().map(|(name, _)| *name).collect()))
}

/// The lists of messages that hold all of a search brief's words but one.
const ONE_WORD_SHORT: &str = "prose, one word short";
/// The lists of messages a person submitted: with every word, and with all
/// but one.
const PEOPLE: &str = "what people wrote";
const PEOPLE_ONE_WORD_SHORT: &str = "what people wrote, one word short";
/// The prompt a person submitted before a hit an agent wrote, found by
/// reading back from the hit.
const PROMPT_BEFORE_A_HIT: &str = "the prompt before a hit";

/// The first line of every brief with the notices that follow it.
fn with_notices(header: &str) -> String {
    let (reference, rest) = header.split_once('\n').unwrap_or((header, ""));
    format!(
        "{reference}\n{}\nCheck facts about the code against the current files before acting on them.\n{rest}",
        polylogue_render::ARCHIVE_NOTICE
    )
}

fn search_brief(
    brief: &BriefContext<'_, '_>,
    text_in: &str,
    cwd: Option<&Path>,
    for_session: Option<&SessionId>,
    cursor: Option<&str>,
    budget: u64,
) -> Result<PreparedBrief, StoreError> {
    use polylogue_store::Neighbour;
    let BriefContext {
        reader,
        delivery_id,
        context,
        ranking_identity,
        near,
        ..
    } = *brief;
    let mut words = search::words(text_in);
    let mut seen_words = std::collections::BTreeSet::new();
    words.retain(|word| seen_words.insert(word.clone()));
    let text = text_in.trim();
    let directory = cwd.and_then(|c| scope_dirs(c).pop());
    let caller = context
        .invocation()
        .calling_session()
        .and_then(|id| SessionId::parse(id).ok());
    let recipient = for_session.or(caller.as_ref());
    let excluded_sessions = recipient
        .map(|session| reader.logical_sessions(session))
        .transpose()?
        .unwrap_or_default();
    let mut similarity = near.is_some() && !text.is_empty();
    let mut similarity_failed = None;
    let found = loop {
        let Some((query, indexes)) = search_query(
            &words,
            text,
            similarity,
            directory.as_deref(),
            &excluded_sessions,
        ) else {
            break None;
        };
        let answer = crate::daemon::query::page(
            reader,
            crate::daemon::query::QueryRequest {
                cursor,
                page_size: Some(SEARCH_PAGE),
                embeddings: similarity,
                ranking_identity: similarity
                    .then(|| ranking_identity.map(str::to_owned))
                    .flatten(),
                near: if similarity { near } else { None },
                ..crate::daemon::query::QueryRequest::new(&query, std::sync::Arc::clone(context))
            },
        );
        match answer {
            Ok(page) => {
                let rows = page
                    .value
                    .into_rows()
                    .map_err(|f| search_failure(&query, &f))?;
                break Some((rows, indexes));
            }
            // The provider could not embed the text: the words still search.
            Err(f) if similarity && f.code() == "embed" => {
                similarity = false;
                similarity_failed = Some(f.error.message);
            }
            Err(f) => return Err(search_failure(&query, &f)),
        }
    };
    let mut page: Vec<Hit> = Vec::new();
    let mut indexes: Vec<&'static str> = Vec::new();
    let mut next = None;
    if let Some((answer, names)) = found {
        let mut exhausted = false;
        for row in &answer.rows {
            let field = |name: &str| row.get(name).unwrap_or(&Value::Null);
            // Without fusion one list ranks every row it ranks at all.
            let mut found_in: Vec<&'static str> = match row.get("found_in") {
                Some(lists) => lists
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|n| names.get(n.as_u64()? as usize - 1).copied())
                    .collect(),
                None if field("rank").is_null() => vec![],
                None => vec![names[0]],
            };
            let mut named = Vec::new();
            found_in.retain(|name| {
                let new = !named.contains(name);
                named.push(*name);
                new
            });
            // Rows no list ranks (messages with no vector and no word)
            // come last: the hits have ended.
            if found_in.is_empty() {
                exhausted = true;
                break;
            }
            let (Some(session), Some(message)) = (field("session").as_str(), field("id").as_str())
            else {
                continue;
            };
            page.push(Hit {
                session: session.to_owned(),
                message: message.to_owned(),
                found_in,
                snippet: field("snippet")["text"].as_str().map(str::to_owned),
            });
        }
        if !exhausted {
            next = answer.next;
        }
        for name in names {
            if !indexes.contains(&name) {
                indexes.push(name);
            }
        }
    }
    let mut sessions: Vec<String> = Vec::new();
    for h in &page {
        if !sessions.contains(&h.session) {
            sessions.push(h.session.clone());
        }
    }

    let mut out = with_notices(&first_line("recall", delivery_id));
    writeln!(
        out,
        "Polylogue recall for {:?}{}",
        text_in.trim(),
        delivered(delivery_id)
    )
    .expect("writing to a String");
    if cursor.is_some() {
        writeln!(out, "A later page of hits.").expect("writing to a String");
    }
    if let Some(reason) = &similarity_failed {
        writeln!(out, "Similarity could not run ({reason}); words only.")
            .expect("writing to a String");
    }
    if page.is_empty() {
        writeln!(
            out,
            "No stored message matches{}.",
            if words.is_empty() {
                String::new()
            } else if words.len() >= 3 {
                format!(" all, or all but one, of: {}", words.join(", "))
            } else {
                format!(" all of: {}", words.join(", "))
            }
        )
        .expect("writing to a String");
        if !similarity && similarity_failed.is_none() {
            writeln!(
                out,
                "semantic search is off, so related work under other wording may exist"
            )
            .expect("writing to a String");
        }
    }

    // The messages found, and before each one an agent wrote the prompt a
    // person submitted last: the statement an agent discusses is usually
    // the prompt it answers, and full text cannot search by writer.
    let mut titles: Vec<(String, Option<String>)> = Vec::new();
    let mut title = |session: &str| -> Result<Option<String>, StoreError> {
        if let Some((_, title)) = titles.iter().find(|(id, _)| id == session) {
            return Ok(title.clone());
        }
        let title = match SessionId::parse(session) {
            Ok(id) => reader.display_title(&id)?,
            Err(_) => None,
        };
        titles.push((session.to_owned(), title.clone()));
        Ok(title)
    };
    let query_keys: Vec<String> = words
        .iter()
        .map(|word| polylogue_model::text::key(word))
        .collect();
    let held = |text: &str| {
        let mut held = vec![false; query_keys.len()];
        for (start, end) in polylogue_model::text::tokens(text) {
            let word = polylogue_model::text::key(&text[start..end]);
            if let Some(at) = query_keys.iter().position(|q| *q == word) {
                held[at] = true;
            }
        }
        held.into_iter().filter(|h| *h).count()
    };
    let enough = if words.len() >= 3 { 2 } else { 1 };
    let mut candidates: Vec<recall::Candidate> = Vec::new();
    let mut prompts: Vec<recall::Candidate> = Vec::new();
    for h in &page {
        let Some(passage) = reader.passage(&h.message)? else {
            continue;
        };
        let mut before = None;
        if passage.written_by != "human"
            && let Some(prompt) =
                reader.neighbouring_passage(&h.message, Neighbour::PromptBefore)?
        {
            let known = page.iter().any(|h| h.message == prompt.message)
                || prompts.iter().any(|c| c.passage.message == prompt.message);
            if !known && held(&prompt.text) >= enough {
                prompts.push(recall::Candidate {
                    title: title(&prompt.session)?,
                    passage: prompt.clone(),
                    found_in: vec![PROMPT_BEFORE_A_HIT],
                    snippet: None,
                    before: None,
                    after: None,
                });
            }
            before = Some(prompt);
        }
        candidates.push(recall::Candidate {
            title: title(&passage.session)?,
            passage,
            found_in: h.found_in.clone(),
            snippet: h.snippet.clone(),
            before,
            after: None,
        });
    }
    candidates.extend(prompts);
    let mut entries = recall::place(&words, candidates);

    let search_summary = SearchSummary {
        words: words.clone(),
        indexes: indexes.iter().map(|i| (*i).to_owned()).collect(),
        hits: page.len(),
        sessions: sessions.len(),
        more: next.is_some(),
    };
    let brief_command = brief_command(text, cwd, recipient);
    let budget_arg = budget_arg(budget);
    let mut closing = String::new();
    if search_summary.indexes.is_empty() {
        writeln!(
            closing,
            "\nNo search ran: the text has no words to look for."
        )
        .expect("writing to a String");
    } else {
        writeln!(
            closing,
            "\nHow this was found: {}, ranked together by reciprocal rank fusion{}; \
         {} hits in {} sessions{}. Before each hit an agent wrote, the last prompt a person \
         submitted was read and is listed when it holds the words. Order: what people wrote, \
         then what agents and tools wrote; within each, more of the distinct words first.",
            search_summary
                .indexes
                .iter()
                .map(|i| match i.as_str() {
                    "prose" => "every word in prose",
                    "output" => "every word in tool output",
                    ONE_WORD_SHORT => "all but one of the words in prose",
                    PEOPLE => "every word in what people wrote",
                    PEOPLE_ONE_WORD_SHORT => "all but one of the words in what people wrote",
                    _ => "similarity to the whole text",
                })
                .collect::<Vec<_>>()
                .join(", "),
            if directory.is_some() && !search_summary.words.is_empty() {
                ", with the hits in this directory's sessions ranked once more"
            } else {
                ""
            },
            search_summary.hits,
            search_summary.sessions,
            match &next {
                Some(c) => format!("; more: `{brief_command} --cursor {c} --budget {budget_arg}`"),
                None => String::new(),
            }
        )
        .expect("writing to a String");
    }
    let bytes = usize::try_from(budget.saturating_mul(4)).unwrap_or(usize::MAX);
    let mut out = escape(&out);
    let mut closing = escape(&closing);
    let Some(room) = bytes.checked_sub(out.len() + closing.len()) else {
        return Err(polylogue_model::Reason::BudgetTooSmall {
            part: "the required header".into(),
        }
        .into());
    };

    // Neighbouring turns are read for the entries that can be shown with
    // them, in order, so the reads follow the budget and not the page.
    let mut may_show = 0usize;
    for entry in &mut entries {
        let c = &mut entry.candidate;
        may_show = may_show.saturating_add(c.passage.text.len().min(2_000));
        if may_show > room {
            break;
        }
        if c.before.is_none() {
            c.before = reader.neighbouring_passage(&c.passage.message, Neighbour::Before)?;
        }
        c.after = reader.neighbouring_passage(&c.passage.message, Neighbour::After)?;
    }

    // Notes on the sessions found: the operator's as they are, others'
    // marked as data and labelled with their author, never as instructions.
    // They take at most a third of the room; the rest are counted.
    let mut notes = String::new();
    let mut note_refs = Vec::new();
    let mut notes_left_out = 0usize;
    let mut noted: Vec<&str> = Vec::new();
    for entry in &entries {
        let sid = entry.candidate.passage.session.as_str();
        if noted.contains(&sid) {
            continue;
        }
        noted.push(sid);
        let Ok(id) = SessionId::parse(sid) else {
            continue;
        };
        // Recall also shows unjudged notes as attributed data. Read the
        // accepted subset once per session, never infer trust from authorship.
        let about = annotations::about(&[Reference::Session(id)]);
        let session_notes = annotations::list(reader, &about, context)?;
        let accepted = if session_notes.iter().any(|n| n.fact.author.is_agent()) {
            annotations::ids(
                reader,
                &format!("{about} agent:true judged:accepted"),
                context,
            )?
        } else {
            Vec::new()
        };
        for note in session_notes {
            let judged = accepted
                .iter()
                .any(|r| r.revision.as_ref() == Some(&note.fact.id));
            let note = attributed_note(reader, &note, context, judged)?;
            let text = match &note.attribution {
                Some(author) => format!("({author})\n{}", recall::datamarked(&note.text, "")),
                None => format!("{}\n", note.text.trim_end()),
            };
            let text = escape(&text);
            if notes.len() + text.len() > room / 3 {
                notes_left_out += 1;
                continue;
            }
            if notes.is_empty() {
                notes.push_str("\nNotes on these sessions:\n\n");
            }
            notes.push_str(&text);
            note_refs.extend(note.refs);
        }
    }
    if !noted.is_empty() {
        let targets = noted
            .iter()
            .filter_map(|id| SessionId::parse(id).ok().map(Reference::Session))
            .collect::<Vec<_>>();
        let unjudged = unjudged_other_annotations(reader, &targets, context)?;
        if unjudged != 0 {
            writeln!(
                closing,
                "{unjudged} agent annotations on these sessions have no operator judgment."
            )
            .expect("writing to a String");
        }
    }
    // The unjudged-note count is part of the mandatory closing too.
    let room = bytes
        .checked_sub(out.len() + closing.len())
        .ok_or_else(|| polylogue_model::Reason::BudgetTooSmall {
            part: "the required closing".into(),
        })?;
    let pull = format!("{brief_command} --budget none");
    let Some(fitted) = recall::fit(
        &entries,
        &notes,
        words.len(),
        room,
        budget,
        &pull,
        context.clock.day.zone(),
    ) else {
        return Err(polylogue_model::Reason::BudgetTooSmall {
            part: "one candidate entry".into(),
        }
        .into());
    };
    out.push_str(&fitted.text);
    out.push_str(&closing);
    let mut refs = fitted.refs;
    refs.extend(note_refs);
    let mut left_out = fitted.left_out;
    if notes_left_out > 0 {
        left_out.push(LeftOut {
            item: format!("{notes_left_out} notes on these sessions"),
            reason: format!("budget {budget} tokens; expand: {pull}"),
        });
    }
    Ok(PreparedBrief {
        event: DeliveryEvent::SearchBrief,
        text: out,
        refs,
        left_out,
        search_summary: Some(search_summary),
        empty: false,
        next,
    })
}

mod pages;
mod recall;

#[cfg(test)]
mod tests;

/// A search brief query's failure keeps the code it failed with.
fn search_failure(query: &str, failure: &command_surface::Failure) -> StoreError {
    StoreError::Selection {
        code: failure
            .code
            .as_deref()
            .and_then(polylogue_model::Code::from_name)
            .unwrap_or(polylogue_model::Code::Internal),
        message: format!("search brief query {query:?}: {}", failure.message),
    }
}
