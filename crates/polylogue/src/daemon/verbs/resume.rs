//! `resume`: one session's resume command through its own tool, the open
//! sessions here when there is no selection, or with `--in` its work
//! continued in a new session of another harness.
use super::{LineSubject, RowRule, Selection, StepDone, Verb, sessions};
use crate::commands::ToolAccess;
use crate::daemon::Failure;
use crate::daemon::handler::Call;
use crate::daemon::service::acts;
use crate::protocol::acts::ActReply;
use crate::protocol::line::{Rows, Step, StepAnswer};
use crate::protocol::resume;
use crate::protocol::steps::ResumeStep;
use command_surface::{Answer, RunnableRequest};
use polylogue_model::{Reason, SessionId, read::ReadyCall};

#[cfg(test)]
mod tests;

/// Sessions worth resuming that `resume` with no selection lists.
const RESUMABLE: usize = 10;

pub(crate) struct Resume;
impl Verb for Resume {
    type Step = ResumeStep;
    const NAME: &'static str = "resume";
    const EXAMPLES: &'static [&'static str] = &[
        "polylogue resume",
        "polylogue self resume --in codex",
        "polylogue self resume --fork",
    ];
    const ROWS: RowRule = RowRule::One;
    const ACCESS: ToolAccess = ToolAccess::Act;
    fn run(step: ResumeStep, selection: &Selection, call: &Call<'_>) -> Result<StepDone, Failure> {
        let session = session(&step, selection, call)?;
        match (&step.harness, session) {
            (None, session) => Ok(resume(session, &step, call)?
                .map(|found| StepAnswer::Resume(Box::new(found)))
                .into()),
            (Some(_), None) => Err(Reason::ResumeInNeedsSession {}.into()),
            (Some(harness), Some(session)) => Ok(acts::resume_in(
                call.daemon,
                call.invocation,
                &continuation(&step, harness, &session, call),
            )?
            .map(|continued| StepAnswer::Acted(vec![ActReply::Continued(Box::new(continued))]))
            .into()),
        }
    }
    fn would(step: &ResumeStep, selection: &Selection, call: &Call<'_>) -> Result<String, Failure> {
        let session = session(step, selection, call)?;
        match (&step.harness, session) {
            (None, session) => {
                let answer = resume(session, step, call)?;
                let found = match answer.outcome {
                    command_surface::Outcome::Error(error)
                    | command_surface::Outcome::ErrorAfter { error, .. } => {
                        return Err(error.into());
                    }
                    command_surface::Outcome::Ok(found)
                    | command_surface::Outcome::Empty(found)
                    | command_surface::Outcome::Degraded { value: found, .. } => found,
                };
                match found {
                    resume::Answer::Plan(plan) => {
                        let command = plan.harness_command.ok_or_else(|| {
                            match crate::resume::unsafe_native_id(&plan.session) {
                                Some(unsafe_id) => Failure::refused(unsafe_id.to_string()),
                                None => Failure::refusal(Reason::NoHarnessResume {
                                    session: plan.session.to_string(),
                                }),
                            }
                        })?;
                        if command.cwd.is_none() {
                            return Err(Reason::ResumeDirectoryUnknown {
                                line: crate::cli::print::command_line(&plan.context_assisted),
                            }
                            .into());
                        }
                        Ok(format!(
                            "would resume {} with {}",
                            plan.session,
                            crate::cli::print::command_line(&command)
                        ))
                    }
                    found @ resume::Answer::Sessions(_) => Ok(crate::cli::print::resume(
                        &found,
                        command_surface::TextStyle::Plain,
                    )),
                }
            }
            (Some(_), None) => Err(Reason::ResumeInNeedsSession {}.into()),
            (Some(harness), Some(session)) => {
                let briefing = acts::briefing(
                    call.daemon,
                    call.invocation,
                    &continuation(step, harness, &session, call),
                )?;
                let tokens = polylogue_model::read::estimate_tokens(&briefing.text);
                Ok(format!(
                    "would continue {session} in {harness} with a brief of {tokens} tokens"
                ))
            }
        }
    }
}

/// With a session, its resume commands; without, the sessions in the
/// caller's directory worth resuming.
fn resume(
    session: Option<SessionId>,
    step: &ResumeStep,
    call: &Call<'_>,
) -> Result<Answer<resume::Answer>, Failure> {
    if let Some(session) = session {
        let reader = call.reader()?;
        let reopen = if step.fork {
            crate::resume::Reopen::Fork
        } else {
            crate::resume::Reopen::Session
        };
        return Ok(match crate::resume::plan(&reader, &session, reopen) {
            Ok(plan) => {
                if step.fork
                    && plan.harness_command.is_none()
                    && crate::resume::unsafe_native_id(&plan.session).is_none()
                {
                    return Err(Failure::refusal(Reason::NoHarnessFork {
                        session: session.to_string(),
                        line: format!("polylogue {session} resume --in HARNESS"),
                    }));
                }
                if let Some(cwd) = plan
                    .harness_command
                    .as_ref()
                    .and_then(|command| command.cwd.as_deref())
                    && !std::path::Path::new(cwd).is_dir()
                {
                    return Err(Failure::refused(format!(
                        "{}; continue with context instead: {}",
                        missing_directory(cwd).message,
                        crate::cli::print::command_line(&plan.context_assisted),
                    )));
                }
                Answer::ok(resume::Answer::Plan(plan))
            }
            Err(e) => crate::daemon::service::store_error(&e),
        });
    }
    let (cwd, caller, context) = scope(step, call)?;
    let reader = call.reader()?;
    let mut sessions = Vec::new();
    let cursor = crate::resume::resumable(
        &reader,
        &cwd,
        caller.as_ref(),
        step.page_size.map_or(RESUMABLE, |size| {
            usize::try_from(size.get()).unwrap_or(usize::MAX)
        }),
        step.cursor.as_deref(),
        &context,
        |session| {
            sessions.push(session);
            Ok(())
        },
    )?;
    let next = cursor
        .map(|cursor| {
            let arguments = serde_json::to_value(Rows {
                steps: vec![Step::Resume(ResumeStep {
                    cwd: Some(cwd),
                    for_session: caller.map(|session| session.to_string()),
                    cursor: Some(cursor),
                    ..step.clone()
                })],
                ..Rows::default()
            })
            .map_err(Failure::internal)?;
            let mut request = RunnableRequest::new(
                "rows",
                arguments,
                polylogue_store::user_writes::new_request_id(),
            );
            if let Some(accepted) = context.invocation().accepted_request() {
                request.deadline = accepted.deadline;
                request.fresh = accepted.fresh;
                request.format = accepted.format;
            }
            Ok::<_, Failure>(ReadyCall { request })
        })
        .transpose()?;
    let empty = sessions.is_empty();
    let page = resume::Answer::Sessions(crate::resume::CandidatePage { sessions, next });
    Ok(if empty {
        Answer::empty(page)
    } else {
        Answer::ok(page)
    })
}

fn scope(
    step: &ResumeStep,
    call: &Call<'_>,
) -> Result<
    (
        std::path::PathBuf,
        Option<SessionId>,
        std::sync::Arc<polylogue_reading::operation::Context>,
    ),
    Failure,
> {
    let cwd = call.directory(step.cwd.as_deref())?;
    if !cwd.is_dir() {
        return Err(missing_directory(&cwd.display().to_string()));
    }
    let context = call.context()?;
    let caller = step
        .for_session
        .as_deref()
        .or_else(|| {
            step.cursor
                .is_none()
                .then(|| context.invocation().calling_session())
                .flatten()
        })
        .map(|text| {
            SessionId::parse(text).map_err(|error| {
                Failure::refusal(Reason::BadReference {
                    text: text.into(),
                    problem: error.to_string(),
                })
            })
        })
        .transpose()?;
    Ok((cwd, caller, context))
}

pub(crate) fn candidates(
    step: &ResumeStep,
    call: &Call<'_>,
    mut emit: impl FnMut(crate::protocol::line::Candidate) -> Result<(), Failure>,
) -> Result<usize, Failure> {
    let (cwd, caller, context) = scope(step, call)?;
    let reader = call.reader()?;
    if polylogue_model::missing::degrades(&call.daemon.missing(&reader)?) {
        return Err(Failure::not_yet_available(
            "the picker needs a complete population",
        ));
    }
    let mut count = 0;
    crate::resume::resumable(
        &reader,
        &cwd,
        caller.as_ref(),
        usize::MAX,
        None,
        &context,
        |session| {
            emit(crate::protocol::line::Candidate::resume(count, &session))?;
            count += 1;
            Ok(())
        },
    )?;
    Ok(count)
}

fn missing_directory(cwd: &str) -> Failure {
    Failure::refused(format!(
        "directory_missing: {cwd} does not exist here as a directory"
    ))
}

/// The new session `resume --in HARNESS` starts for `session`.
fn continuation<'a>(
    step: &'a ResumeStep,
    harness: &'a str,
    session: &'a SessionId,
    call: &'a Call<'_>,
) -> acts::Continuation<'a> {
    acts::Continuation {
        request_id: call.request_id,
        source: session,
        harness,
        cwd: step.cwd.as_deref(),
        at: step.at.as_deref(),
        stop_source: step.stop_source,
    }
}

/// The one session resumed; none when the line names no rows.
fn session(
    step: &ResumeStep,
    selection: &Selection,
    call: &Call<'_>,
) -> Result<Option<SessionId>, Failure> {
    if step.fork
        && (selection.given == LineSubject::None
            || step.harness.is_some()
            || step.at.is_some()
            || step.cwd.is_some()
            || step.stop_source)
    {
        return Err(Reason::ResumeForkOptions {}.into());
    }
    if selection.given == LineSubject::None {
        if step.harness.is_none() && (step.at.is_some() || step.stop_source) {
            return Err(Reason::ResumeOptionsNeedIn {}.into());
        }
        return Ok(None);
    }
    if step.for_session.is_some() || step.cursor.is_some() || step.page_size.is_some() {
        return Err(Failure::bad_request(
            "resume --for, --cursor and --page-size apply only to candidates without a selection",
        ));
    }
    if step.harness.is_none() && (step.at.is_some() || step.cwd.is_some() || step.stop_source) {
        return Err(Reason::ResumeOptionsNeedIn {}.into());
    }
    match sessions("resume", selection)?.as_slice() {
        [] => Err(Failure::not_found(
            "resume found no session in the selection",
        )),
        [session] => {
            // A fork is a new session, so the source may be running.
            if step.harness.is_none() && !step.fork {
                acts::refuse_running_resume(call.daemon, session)?;
            }
            Ok(Some(session.clone()))
        }
        several => Err(crate::protocol::failure(
            polylogue_model::Code::Ambiguous,
            format!("resume takes one session; {} match", several.len()),
        )
        .with_candidates(several.iter().map(ToString::to_string).collect())
        .into()),
    }
}
