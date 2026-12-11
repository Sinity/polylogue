//! `brief`: packaged context, chosen by the selection's form. No selection
//! is the directory's brief, one session is that session's brief (to take
//! it over), three or more named sessions are an index of them, and search
//! words are what is already known about them.
use super::{LineSubject, RowRule, Selection, StepDone, Verb};
use crate::brief::{BriefReply, BriefRequest};
use crate::commands::ToolAccess;
use crate::daemon::Failure;
use crate::daemon::handler::Call;
use crate::daemon::service::handlers::prepare_context;
use crate::protocol::line::StepAnswer;
use crate::protocol::steps::BriefStep;
use command_surface::{Answer, TokenBudget};
use polylogue_model::read::ReadBudget;
use polylogue_model::{Reason, Reference, SessionId, user::LeftOut};

#[cfg(test)]
mod tests;

pub(crate) struct Brief;
impl Verb for Brief {
    type Step = BriefStep;
    const NAME: &'static str = "brief";
    const ROWS: RowRule = RowRule::Any;
    const ACCESS: ToolAccess = ToolAccess::Read;
    fn run(step: BriefStep, selection: &Selection, call: &Call<'_>) -> Result<StepDone, Failure> {
        let for_session = step
            .for_session
            .as_deref()
            .map(|text| {
                SessionId::parse(text).map_err(|problem| {
                    Failure::refusal(Reason::BadReference {
                        text: text.into(),
                        problem: problem.to_string(),
                    })
                })
            })
            .transpose()?;
        let budget = match step.budget {
            ReadBudget::Tokens(tokens) => {
                TokenBudget::Tokens(u32::try_from(tokens).map_err(|_| {
                    Failure::refusal(Reason::BudgetTooLarge {
                        most: u64::from(u32::MAX),
                    })
                })?)
            }
            ReadBudget::Unlimited => TokenBudget::Unlimited,
            ReadBudget::Default => call.budget,
        };
        let cursor = step.cursor.clone();
        let call = Call {
            cursor: cursor.as_deref(),
            budget,
            ..*call
        };
        if step.compact {
            if !matches!(selection.given, LineSubject::None)
                || !step.mentions.is_empty()
                || for_session.is_some()
                || step.cursor.is_some()
                || step.source != Default::default()
            {
                return Err(Failure::bad_request(
                    "compact brief takes only a directory and a budget",
                ));
            }
            let cwd = call.directory(step.cwd.as_deref())?;
            return Ok(prepare_context(&call, BriefRequest::Compact { cwd })?
                .map(|reply| StepAnswer::Brief(Box::new(reply)))
                .into());
        }
        if !step.mentions.is_empty() {
            if !matches!(selection.given, LineSubject::None) {
                return Err(Failure::bad_request(
                    "brief mentions and a separate selection cannot be combined",
                ));
            }
            let answer = mentioned_sessions(step.mentions, for_session, &call)?;
            return Ok(answer
                .map(|reply| StepAnswer::Brief(Box::new(reply)))
                .into());
        }
        let answer = match form(selection) {
            Form::Directory => directory(step, for_session, &call)?,
            Form::Session(session) => sessions(vec![session], for_session, Vec::new(), &call)?,
            Form::SessionWord(text) => sessions(
                vec![one_session(&call, &text)?],
                for_session,
                Vec::new(),
                &call,
            )?,
            Form::Sessions(found) => sessions(found, for_session, Vec::new(), &call)?,
            Form::Query(query) => query_brief(&query, step.cwd, for_session, &call)?,
            Form::Rows(references) => rows_brief(references, step.cwd, for_session, None, &call)?,
            Form::Words(text) => words(text, step.cwd, for_session, &call)?,
            Form::Other => {
                return Err(crate::protocol::not_built(
                    "brief of a page or other rows",
                    "agent-context.md#brief",
                )
                .into());
            }
        };
        Ok(answer
            .map(|reply| StepAnswer::Brief(Box::new(reply)))
            .into())
    }
    fn would(_: &BriefStep, selection: &Selection, _: &Call<'_>) -> Result<String, Failure> {
        Ok(match form(selection) {
            Form::Directory => "would brief this directory".into(),
            Form::Session(session) => format!("would brief a takeover of {session}"),
            Form::SessionWord(text) => format!("would brief a takeover of {text}"),
            Form::Sessions(sessions) => {
                format!("would brief {} sessions", sessions.len())
            }
            Form::Query(query) => format!("would brief the archive rows selected by {query:?}"),
            Form::Rows(references) => format!("would brief {} archive rows", references.len()),
            Form::Words(query) => format!("would recall what is known about {query:?}"),
            Form::Other => {
                return Err(crate::protocol::not_built(
                    "brief of a page or other rows",
                    "agent-context.md#brief",
                )
                .into());
            }
        })
    }
}

fn mentioned_sessions(
    mentions: Vec<String>,
    for_session: Option<SessionId>,
    call: &Call<'_>,
) -> Result<Answer<BriefReply>, Failure> {
    let reader = call.reader()?;
    let context = call.context()?;
    let mut found = Vec::new();
    let mut unresolved = Vec::new();
    for mention in mentions {
        let candidates = match Reference::parse(&mention) {
            Ok(Reference::Session(session)) => {
                if reader.session(&session)?.is_none() {
                    unresolved.push(LeftOut {
                        item: mention,
                        reason: crate::brief::missing_session(&session),
                    });
                    continue;
                }
                vec![session]
            }
            _ if polylogue_query::defaults::id_shaped(&mention) => {
                match session_words(&reader, &mention, &context) {
                    Ok(sessions) => sessions,
                    Err(failure) if failure.code() == "not_found" => Vec::new(),
                    Err(failure) if failure.code() == "ambiguous" => {
                        unresolved.push(LeftOut {
                            item: mention,
                            reason: if failure.candidates().is_empty() {
                                failure.message.clone()
                            } else {
                                format!(
                                    "the prefix is ambiguous: {}",
                                    failure.candidates().join(", ")
                                )
                            },
                        });
                        continue;
                    }
                    Err(failure) => return Err(failure),
                }
            }
            _ => return Err(Failure::bad_request("a brief mention must name a session")),
        };
        match candidates.as_slice() {
            [id] => found.push(id.clone()),
            [] => unresolved.push(LeftOut {
                item: mention,
                reason: "the session is not in the archive".into(),
            }),
            several => unresolved.push(LeftOut {
                item: mention,
                reason: format!(
                    "the prefix is ambiguous: {}",
                    several
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            }),
        }
    }
    drop(reader);
    sessions(found, for_session, unresolved, call)
}

/// The brief of the caller's directory, at session start or later.
fn directory(
    step: BriefStep,
    for_session: Option<SessionId>,
    call: &Call<'_>,
) -> Result<Answer<BriefReply>, Failure> {
    let cwd = call.directory(step.cwd.as_deref())?;
    prepare_context(
        call,
        BriefRequest::SessionStart {
            cwd,
            session: for_session,
            source: step.source,
        },
    )
}

/// A brief of the sessions a line selected, excluding the receiving session.
fn sessions(
    mut sessions: Vec<SessionId>,
    for_session: Option<SessionId>,
    unresolved: Vec<LeftOut>,
    call: &Call<'_>,
) -> Result<Answer<BriefReply>, Failure> {
    let context = call.context()?;
    let for_session = for_session.or_else(|| {
        context
            .invocation()
            .calling_session()
            .and_then(|id| SessionId::parse(id).ok())
    });
    if let Some(recipient) = &for_session {
        let reader = call.reader()?;
        let excluded = reader.logical_sessions(recipient)?;
        sessions.retain(|session| !excluded.contains(session));
    }
    let mut seen = std::collections::HashSet::new();
    sessions.retain(|session| seen.insert(session.clone()));
    prepare_context(
        call,
        BriefRequest::Sessions {
            sessions,
            for_session,
            follow_continuations: true,
            unresolved,
        },
    )
}

fn query_brief(
    query: &str,
    cwd: Option<std::path::PathBuf>,
    recipient: Option<SessionId>,
    call: &Call<'_>,
) -> Result<Answer<BriefReply>, Failure> {
    call.runs_query(query);
    let reader = call.reader()?;
    let directory = call.directory(cwd.as_deref()).ok();
    let invocation = call
        .invocation
        .clone()
        .with_working_directory(directory.clone());
    let context = call.daemon.resolve_operation_context(invocation)?;
    let listing = crate::daemon::query::with_ranking(
        &reader,
        &call.daemon.warm,
        &call.daemon.config,
        call.invocation.allows_model_calls(),
        |identity, near| {
            let mut ask =
                crate::daemon::query::QueryRequest::new(query, context).ranked(identity, near);
            ask.cursor = call.cursor;
            ask.page_size = Some(20);
            crate::daemon::query::page(&reader, ask)
        },
    )?;
    let rows = listing.value.into_rows()?;
    let references = rows
        .references
        .ok_or_else(|| Failure::bad_request("a rows brief requires identifiable archive rows"))?;
    let next = rows.next.map(|cursor| (query.to_owned(), cursor));
    drop(reader);
    if rows.unit == "sessions" {
        let sessions_found = references
            .into_iter()
            .filter_map(|reference| match reference {
                Reference::Session(session) => Some(session),
                _ => None,
            })
            .collect();
        sessions(sessions_found, recipient, Vec::new(), call)
    } else {
        rows_brief(references, directory, recipient, next, call)
    }
}

fn rows_brief(
    mut references: Vec<Reference>,
    cwd: Option<std::path::PathBuf>,
    for_session: Option<SessionId>,
    continuation: Option<(String, String)>,
    call: &Call<'_>,
) -> Result<Answer<BriefReply>, Failure> {
    let mut seen = std::collections::HashSet::new();
    references.retain(|reference| seen.insert(reference.clone()));
    prepare_context(
        call,
        BriefRequest::Rows {
            references,
            for_session,
            cwd: call.directory(cwd.as_deref()).ok(),
            continuation,
        },
    )
}

/// What is already known about search words, a page at a time.
fn words(
    text: String,
    cwd: Option<std::path::PathBuf>,
    for_session: Option<SessionId>,
    call: &Call<'_>,
) -> Result<Answer<BriefReply>, Failure> {
    call.runs_query(&text);
    prepare_context(
        call,
        BriefRequest::Words {
            text,
            cwd: call.directory(cwd.as_deref()).ok(),
            for_session,
            cursor: call.cursor.map(str::to_owned),
        },
    )
}

/// Which brief the selection asks for.
enum Form {
    Directory,
    Session(SessionId),
    /// `latest`, `self` or a bare ID: one session the query names.
    SessionWord(String),
    /// Sessions named together.
    Sessions(Vec<SessionId>),
    /// A query with an explicit unit, filter or transform.
    Query(String),
    Rows(Vec<Reference>),
    /// Only words and quoted phrases.
    Words(String),
    Other,
}

fn form(selection: &Selection) -> Form {
    if let (LineSubject::Query(_), Some(references)) = (&selection.given, &selection.resolved) {
        return reference_form(references);
    }
    match &selection.given {
        LineSubject::None => Form::Directory,
        LineSubject::Reference(Reference::Session(session)) => Form::Session(session.clone()),
        LineSubject::Query(text) => {
            let text = text.trim();
            if matches!(text, "latest" | "self" | "last")
                || polylogue_query::defaults::id_shaped(text)
            {
                Form::SessionWord(text.to_owned())
            } else if search_words(text) {
                Form::Words(text.to_owned())
            } else {
                Form::Query(text.to_owned())
            }
        }
        LineSubject::References(references) => reference_form(references),
        LineSubject::Reference(Reference::Page(_)) => Form::Other,
        LineSubject::Reference(reference) => Form::Rows(vec![reference.clone()]),
    }
}

/// Words and quoted phrases only: no condition, unit or stage.
fn reference_form(references: &[Reference]) -> Form {
    references
        .iter()
        .map(|reference| match reference {
            Reference::Session(session) => Some(session.clone()),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()
        .map_or_else(|| Form::Rows(references.to_vec()), Form::Sessions)
}

fn search_words(text: &str) -> bool {
    let first = text.split_whitespace().next().unwrap_or_default();
    !text.is_empty()
        && !text.contains([':', '|', '(', ')'])
        && polylogue_query::ast::Unit::all().all(|unit| unit.name() != first)
}

/// The one session a session word names.
fn one_session(call: &Call<'_>, text: &str) -> Result<SessionId, Failure> {
    let reader = call.reader()?;
    let context = call.context()?;
    let rows = session_words(&reader, text, &context)?;
    match rows.as_slice() {
        [session] => Ok(session.clone()),
        _ => {
            let reason = Reason::NotOneSession {
                text: text.into(),
                rows: rows.len(),
            };
            Err(crate::protocol::refusal(&reason)
                .with_candidates(rows.iter().map(ToString::to_string).collect())
                .into())
        }
    }
}

/// Resolution of a bare ID or session alias is a read inside this request.
fn session_words(
    reader: &polylogue_store::Reader<'_>,
    text: &str,
    context: &std::sync::Arc<polylogue_reading::operation::Context>,
) -> Result<Vec<SessionId>, Failure> {
    let ask = crate::daemon::query::QueryRequest::new(text, std::sync::Arc::clone(context));
    let options = crate::daemon::query::execution_options(reader, &ask, 0)?;
    let selected = reader.prepare_query_selection(text, &options)?;
    if selected.program().unit != polylogue_query::ast::Unit::Sessions
        || selected.program().shape != polylogue_query::Shape::Rows
    {
        return Err(Failure::bad_request("a brief mention must name a session"));
    }
    let mut sessions = Vec::new();
    reader.visit_selection::<Failure>(
        &selected,
        polylogue_store::read::VisitFrom::First,
        None,
        |row| {
            if let Some(polylogue_model::read::ReadTarget::Session(session)) = &row.target {
                sessions.push(session.clone());
            }
            Ok(std::ops::ControlFlow::Continue(()))
        },
    )?;
    Ok(sessions)
}
