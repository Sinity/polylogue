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
//! bytes; [`DEFAULT_BUDGET`]). Its sections come in the order above, one
//! plain line per entry with the facts and quoted passages under it; `fit`
//! decides how much of each is shown and names the rest.
//!
//! Directory metadata and admitted bodies use the same pinned read.
//! Expensive sections may run out of time. A missing section is reported
//! separately from a section known to be empty.

use crate::daemon::query::NearFn;
use polylogue_model::user::LeftOut;
use polylogue_model::{DeliveryEvent, Reference, SessionId};
use polylogue_render::terminal::escape;
use polylogue_store::{Reader, StoreError};
use serde::{Deserialize, Serialize};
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

/// A brief's first line, ended.
fn first_line(form: &str, delivery_id: Option<&str>) -> String {
    polylogue_model::delivery::brief_first_line(form, delivery_id) + "\n"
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
        } => directory::session_start(&brief, cwd, session.as_ref(), *source, budget),
        BriefRequest::Compact { cwd } => directory::compact(&brief, cwd, budget),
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
                        "\nMore sessions: `{}`\n",
                        page_command(command, Some(cursor), budget)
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
                [session] => session::takeover(&brief, session, *follow_continuations, budget),
                [first, second] => {
                    let remaining = budget.saturating_sub(1);
                    let mut prepared =
                        session::takeover(&brief, first, *follow_continuations, remaining / 2)?;
                    let other = session::takeover(
                        &brief,
                        second,
                        *follow_continuations,
                        remaining - remaining / 2,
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
                _ => session::index(&brief, sessions, budget),
            }?;
            if let Some((_, cursor)) = continuation {
                prepared.next = Some(cursor.clone());
                prepared.text.push_str(&more);
                prepared.empty = false;
            }
            if !unresolved.is_empty() {
                prepared.left_out.extend(unresolved.iter().cloned());
                // A bare run of hexadecimal digits is as often a commit or
                // a task as a session, so one that names no session says
                // nothing; a full reference was meant as one.
                let named: Vec<_> = unresolved
                    .iter()
                    .filter(|left| !polylogue_query::defaults::id_shaped(&left.item))
                    .collect();
                if prepared.empty && !named.is_empty() {
                    prepared.text = match named.as_slice() {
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
        } => {
            if let [Reference::Study(asked)] = references.as_slice() {
                return study::study(&brief, asked, budget);
            }
            rows::rows(
                &brief,
                references,
                cwd.as_deref(),
                for_session.as_ref(),
                continuation.as_ref(),
                budget,
            )
        }
        BriefRequest::Words {
            text,
            cwd,
            for_session,
            cursor,
        } => search::recall_brief(
            &brief,
            text,
            cwd.as_deref(),
            for_session.as_ref(),
            cursor.as_deref(),
            budget,
        ),
    }
}
/// The first line of every brief with the notices that follow it.
fn with_notices(header: &str) -> String {
    let (reference, rest) = header.split_once('\n').unwrap_or((header, ""));
    let corpus = polylogue_render::commands::corpus().map_or(String::new(), |corpus| {
        let corpus = polylogue_render::shell_quote(corpus);
        format!(
            "This is the corpus {corpus}: add --corpus {corpus} to every polylogue command below.\n"
        )
    });
    format!(
        "{reference}\n{corpus}{}\nCheck facts about the code against the current files before acting on them.\n{rest}",
        polylogue_render::ARCHIVE_NOTICE
    )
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

/// Expand this page or request the next one, keeping its selection and scope.
fn page_command(command: &str, cursor: Option<&str>, budget: u64) -> String {
    let mut line = command.to_owned();
    if let Some(cursor) = cursor {
        write!(line, " --cursor {}", polylogue_render::shell_quote(cursor))
            .expect("writing to a String");
    }
    if budget == u64::MAX {
        line.push_str(" --budget none");
    } else {
        write!(line, " --budget {budget}").expect("writing to a String");
    }
    line
}

mod directory;
mod fit;
mod notes;
mod pages;
mod recall;
mod rows;
mod search;
mod session;
mod study;

pub(crate) use session::missing_session;

#[cfg(test)]
mod tests;
