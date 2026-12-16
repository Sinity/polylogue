//! Resuming a session. Two ways are
//! kept apart:
//!
//! - **harness resume**: the harness's own command reopens the session with
//!   its full history (`claude --resume <id>`, `codex resume <id>`);
//! - **context-assisted continuation**: a new session starts with a
//!   session brief Polylogue prepares (`polylogue session:<id> brief`), for
//!   harnesses without harness resume or a session whose file is gone.
//!
//! Which sessions are worth resuming comes from what they left open, not
//! from how their text ended.

use crate::daemon::{Failure, query};
use polylogue_model::read::{ReadTarget, ReadyCall};
use polylogue_model::{Reference, SessionId};
use polylogue_store::{NearbySession, Reader, StoreError, read::VisitFrom};
use query_language::cursor::{Continuation, CursorSeal, OrderPosition, SealedCursor};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::{collections::HashSet, ops::ControlFlow, sync::Arc};

/// A command line to run in a directory. A harness resume runs in the
/// session's resume directory ([`Reader::resume_directory`]). `cwd` is `None`
/// when none was recorded: a preview says so instead of the line, and
/// running it is refused, never done in the caller's directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Command {
    pub program: String,
    pub args: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
}

/// Whether a harness resume reopens the session itself or opens the
/// harness's own fork of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reopen {
    Session,
    Fork,
}

/// The harness's own resume (or fork) command for a session, when it has
/// one; an error when building it refused the session's native ID.
fn harness_resume(
    session: &SessionId,
    cwd: Option<&str>,
    reopen: Reopen,
) -> Result<Option<Command>, polylogue_model::live::channel::UnsafeNativeId> {
    let Some(harness) = polylogue_model::live::channel::harness(session.origin().as_str()) else {
        return Ok(None);
    };
    let native = session.native().as_str();
    let argv = match reopen {
        Reopen::Session => harness.resume_command(native, None)?,
        Reopen::Fork => harness.fork_command(native)?,
    };
    let Some(mut argv) = argv.map(Vec::into_iter) else {
        return Ok(None);
    };
    Ok(argv.next().map(|program| Command {
        program,
        args: argv.collect(),
        cwd: cwd.map(str::to_owned),
    }))
}

/// Why a session has no harness resume command: building it refused the
/// session's native ID, which is never put in a command line. `None` for a
/// session that has a command, or has none for another reason.
pub fn unsafe_native_id(
    session: &SessionId,
) -> Option<polylogue_model::live::channel::UnsafeNativeId> {
    harness_resume(session, None, Reopen::Session).err()
}

/// How to continue a session: its harness resume command if any, and the
/// context-assisted way, which always exists.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub session: SessionId,
    pub harness_command: Option<Command>,
    pub context_assisted: Command,
}

pub fn plan(reader: &Reader<'_>, session: &SessionId, reopen: Reopen) -> Result<Plan, StoreError> {
    reader
        .session(session)?
        .ok_or_else(|| StoreError::NotFound(format!("session {session}")))?;
    let cwd = reader.resume_directory(session)?;
    Ok(Plan {
        session: session.clone(),
        harness_command: harness_resume(session, cwd.as_deref(), reopen)
            .ok()
            .flatten(),
        context_assisted: Command {
            program: "polylogue".into(),
            args: vec![
                Reference::Session(session.clone()).to_string(),
                "brief".into(),
            ],
            // Reading an archived session does not require its old directory.
            cwd: None,
        },
    })
}

/// One logical session at the continuation that would be resumed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResumableSession {
    pub session: NearbySession,
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CandidatePage {
    pub sessions: Vec<ResumableSession>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next: Option<ReadyCall>,
}

type Context = polylogue_reading::operation::Context;

const QUESTION: &str = "query:unfinished";
const FIELDS: &[&str] = &[
    "id",
    "kind",
    "title",
    "started",
    "last_active",
    "messages",
    "cwd",
];

/// The saved unfinished question selects physical members. Each family
/// occupies one row even when it straddles pages or only an earlier
/// member matched the question.
pub(crate) fn resumable(
    reader: &Reader<'_>,
    cwd: &Path,
    caller: Option<&SessionId>,
    limit: usize,
    cursor: Option<&str>,
    context: &Arc<Context>,
    mut emit: impl FnMut(ResumableSession) -> Result<(), Failure>,
) -> Result<Option<String>, Failure> {
    let invocation = context
        .invocation()
        .clone()
        .with_working_directory(Some(cwd.to_owned()))
        .with_calling_session(caller.map(ToString::to_string));
    let scoped = Arc::new(Context::standalone(invocation, context.clock.day.clone()));
    let ask = query::QueryRequest::new(QUESTION, scoped);
    let mut options = query::execution_options(reader, &ask, polylogue_reading::seed(QUESTION))?;
    let plan = reader.prepare_query_plan(QUESTION, &options)?;
    let physical = physical_question(&plan)?;
    let seal = CursorSeal::new(reader.cursor_key()?);
    let binding = canonical_json::canonical_hash(
        "polylogue-resume-candidates",
        &serde_json::json!([
            cwd,
            caller,
            context.invocation().authorship.author,
            options.here,
            reader.index_identity()?,
            reader.lineage_version()?,
        ]),
    )
    .map_err(Failure::internal)?
    .to_hex()
    .to_string();
    let cursor = cursor
        .map(|cursor| {
            reader.open_cursor(
                &SealedCursor::from_wire(cursor),
                plan.query_id(),
                |_| Ok(options.clock.day.zone().clone()),
                |held| {
                    held.versions.get("resume") == Some(&binding)
                        && held.clock.day == options.clock.day
                },
            )
        })
        .transpose()?;
    if let Some(cursor) = &cursor {
        options.clock = cursor.context.clock.clone();
    }
    let selected = reader.prepare_query_selection(&physical, &options)?;
    if selected.program().unit != polylogue_query::ast::Unit::Sessions
        || selected.program().shape != polylogue_query::Shape::Rows
        || selected.program().measure.is_some()
    {
        return Err(Failure::bad_request(
            "unfinished must select sessions to resume",
        ));
    }
    let mut cursor_context = selected.cursor_context().clone();
    cursor_context.query = plan.query_id();
    cursor_context.versions.insert("resume".into(), binding);
    if let Some(cursor) = &cursor {
        polylogue_store::query::continuation::check_resolved_times(
            &cursor.context,
            &selected.program().resolved_times,
        )?;
    }
    let excluded = caller
        .map(|caller| reader.logical_sessions(caller))
        .transpose()?
        .unwrap_or_default()
        .into_iter()
        .collect::<HashSet<_>>();
    let mut count = 0;
    let mut last: Option<OrderPosition> = None;
    let mut more = false;
    let from = cursor
        .as_ref()
        .map_or(VisitFrom::First, |cursor| VisitFrom::After(&cursor.after));
    reader.visit_selection::<Failure>(&selected, from, None, |row| {
        let Some(ReadTarget::Session(id)) = row.target else {
            return Err(Failure::bad_request(
                "unfinished must select sessions to resume",
            ));
        };
        if excluded.contains(&id) {
            return Ok(ControlFlow::Continue(()));
        }
        let family = reader.logical_sessions(&id)?;
        let (session, matched) = if family.len() == 1 {
            (
                session_fields(reader, &id, &options.clock)?,
                vec![id.clone()],
            )
        } else {
            // The work resumes at the root's newest continuation; spawned
            // and forked members are not places to resume it.
            let root = reader.logical_root(&id)?;
            let tips = [reader.latest_continuation(&root)?.unwrap_or(root)];
            let mut matching = Vec::new();
            for member in family {
                if member == id
                    || reader.selection_contains(
                        &selected,
                        &Reference::Session(member.clone()),
                        None,
                    )?
                {
                    matching.push(session_fields(reader, &member, &options.clock)?);
                }
            }
            // Prefer the newest matching member as the family's place in
            // the query, including when the tip did not itself match.
            matching.sort_by_key(continuation_order);
            let representative = &matching.last().expect("the current row matched").id;
            if representative != &id {
                return Ok(ControlFlow::Continue(()));
            }
            let tip = tips
                .into_iter()
                .filter_map(|tip| match session_fields(reader, &tip, &options.clock) {
                    Err(error) if error.kind == command_surface::FailureKind::NotFound => None,
                    found => Some(found),
                })
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .max_by_key(continuation_order)
                .ok_or_else(|| Failure::not_found("continuation has no recorded session"))?;
            (
                tip,
                matching.into_iter().rev().map(|member| member.id).collect(),
            )
        };
        if count == limit {
            more = true;
            return Ok(ControlFlow::Break(()));
        }
        let mut reasons = Vec::new();
        for member in &matched {
            for reason in reasons_for(reader, member, &ask.context)? {
                let reason = if member == &session.id {
                    reason
                } else {
                    format!("{reason} ({member})")
                };
                if !reasons.contains(&reason) {
                    reasons.push(reason);
                }
            }
        }
        if reasons.is_empty() {
            reasons.push("matches the unfinished saved query".into());
        }
        emit(ResumableSession { session, reasons })?;
        count += 1;
        last = Some(row.position);
        Ok(ControlFlow::Continue(()))
    })?;
    let next = last
        .filter(|_| more)
        .map(|after| {
            seal.seal(&Continuation {
                context: cursor_context,
                after,
            })
            .map(|cursor| cursor.as_str().to_owned())
            .map_err(Failure::from)
        })
        .transpose()?;
    Ok(next)
}

/// Resume groups only continuation/resume links. Lift the listing's
/// broader session fold at the source, before the saved query's stages.
fn physical_question(plan: &polylogue_query::plan::Plan) -> Result<String, Failure> {
    use polylogue_query::ast::{Condition, ConditionKind, Source, Unit};
    let mut query = plan.expanded_query().query().clone();
    let Source::Unit {
        unit, condition, ..
    } = &mut query.source
    else {
        return Err(Failure::bad_request(
            "unfinished must select sessions to resume",
        ));
    };
    if unit != Unit::Sessions.name() {
        return Err(Failure::bad_request(
            "unfinished must select sessions to resume",
        ));
    }
    let main = Condition {
        span: Default::default(),
        kind: ConditionKind::Match {
            field: "kind".into(),
            value: polylogue_query::ast::Value::scalar("main"),
        },
    };
    *condition = Some(match condition.take() {
        None => main,
        Some(original) => Condition {
            span: original.span,
            kind: ConditionKind::And {
                conditions: vec![original, main],
            },
        },
    });
    Ok(query_language::format::format_query(
        &query,
        plan.catalog(),
    )?)
}

fn continuation_order(
    session: &NearbySession,
) -> (
    Option<polylogue_model::Timestamp>,
    Option<polylogue_model::Timestamp>,
    SessionId,
) {
    (session.started, session.last_activity, session.id.clone())
}

fn nearby(mut value: serde_json::Value) -> Result<NearbySession, Failure> {
    let fields = value
        .as_object_mut()
        .ok_or_else(|| Failure::bad_request("unfinished must select session rows"))?;
    if let Some(last) = fields.remove("last_active") {
        fields.insert("last_activity".into(), last);
    }
    serde_json::from_value(value).map_err(Failure::internal)
}

fn session_fields(
    reader: &Reader<'_>,
    id: &SessionId,
    clock: &query_language::time::Clock,
) -> Result<NearbySession, Failure> {
    let fields = reader.session_fields(id, FIELDS, clock)?;
    if fields.is_empty() {
        return Err(Failure::not_found(format!("session {id}")));
    }
    nearby(serde_json::Value::Object(
        fields
            .into_iter()
            .map(|field| (field.name, field.value))
            .collect(),
    ))
}

fn reasons_for(
    reader: &Reader<'_>,
    session: &SessionId,
    context: &Arc<Context>,
) -> Result<Vec<String>, Failure> {
    use crate::daemon::query::annotations;
    use polylogue_model::{
        RevisionReference,
        annotation::{AnnotationKind, LinkRole, values::Outcome},
    };
    let mut reasons = reader
        .open_items(&session.to_string())?
        .unwrap_or_default()
        .phrases();
    let conditions = format!(
        "{} (kind:handoff OR kind:problem OR kind:outcome)",
        annotations::about(&[Reference::Session(session.clone())]),
    );
    for note in annotations::list(reader, &conditions, context)? {
        let text = note.fact.text().unwrap_or_default();
        match note.fact.kind {
            AnnotationKind::Outcome if text == Outcome::Partial.as_str() => {
                reasons.push("partial outcome".into());
            }
            AnnotationKind::Handoff => {
                let root = Reference::Annotation(RevisionReference {
                    root: note.fact.root.clone(),
                    revision: None,
                });
                let conditions = format!("links_to:{}", annotations::quoted(&root.to_string()));
                let answered =
                    annotations::list(reader, &conditions, context)?
                        .iter()
                        .any(|reply| {
                            reply.fact.links.iter().any(|link| {
                                link.role == LinkRole::RepliesTo
                                    && matches!(&link.reference, Reference::Annotation(target)
                                if target.root == note.fact.root)
                            })
                        });
                if !answered {
                    reasons.push(if note.fact.author == polylogue_model::Author::Operator {
                        format!("open handoff: {text}")
                    } else {
                        "open handoff".into()
                    });
                }
            }
            AnnotationKind::Problem if note.fact.author == polylogue_model::Author::Operator => {
                reasons.push(format!("problem: {text}"));
            }
            _ => {}
        }
    }
    Ok(reasons)
}

#[cfg(test)]
mod tests;
