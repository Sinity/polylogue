//! The acts on live sessions: `send`, `answer` and `interrupt`. A web-chat
//! session's turns go through [`acts::web_chat`]. Each recipient's act is
//! its own request: the step's own ID alone, `<step>-<n>` when the step has
//! several.
use super::{RowRule, Selection, StepDone, Verb, sessions};
use crate::commands::ToolAccess;
use crate::daemon::Failure;
use crate::daemon::handler::Call;
use crate::daemon::service::acts;
use crate::protocol::acts::{
    ActReply, NotSentReason, SendReport, SendTarget, SkipReason, SkippedSession,
};
use crate::protocol::line::StepAnswer;
use crate::protocol::steps::{AnswerStep, InterruptStep, SendStep};
use command_surface::{Answer as Answered, Envelope, Outcome};
use polylogue_model::live::channel::{Channel, SessionAct, channel};
use polylogue_model::{Reason, Reference, SessionId};

#[cfg(test)]
mod tests;

pub(crate) struct Send;
impl Verb for Send {
    type Step = SendStep;
    const NAME: &'static str = "send";
    const EXAMPLES: &'static [&'static str] =
        &["polylogue session:codex:019d0f2a send 'rebase on master first'"];
    const ROWS: RowRule = RowRule::Things;
    const ACCESS: ToolAccess = ToolAccess::Act;
    fn run(step: SendStep, selection: &Selection, call: &Call<'_>) -> Result<StepDone, Failure> {
        let targets = recipients(selection)?;
        send(&step, &targets, call, false).map(|answer| answer.map(StepAnswer::Sent).into())
    }
    fn would(step: &SendStep, selection: &Selection, call: &Call<'_>) -> Result<String, Failure> {
        let targets = recipients(selection)?;
        let several = targets.len() > 1;
        targets
            .iter()
            .map(|target| {
                let d = call.daemon;
                let now = d.config.requests.now().unix_ms();
                if let Some(before) = step.hosted_before {
                    let session = session_id(target)?;
                    let reach = acts::session_state(d, &session, now)?;
                    let delivery = match acts::check_hosted_send(d, &session, reach.as_ref(), before) {
                        Ok(()) => "hosted (immediate submission required)".to_owned(),
                        Err(reason) => format!("refused: {reason}"),
                    };
                    return Ok(format!("would send {:?} to {target}: {delivery}", step.text));
                }
                let session = if let Some(name) = target.strip_prefix("role:") {
                    acts::role(d, call.invocation, name)?;
                    match acts::role_instance(d, name, now)? {
                        acts::RoleInstance::Running(session) => session,
                        acts::RoleInstance::Starting(session) => {
                            return Ok(format!(
                                "would send {:?} to {target}: refused: {}",
                                step.text,
                                acts::instance_starting(name, &session).error.message
                            ));
                        }
                        acts::RoleInstance::None => {
                            let delivery = if let Err(why) = acts::may_wake(call.invocation) {
                                format!("refused: unsupported: {why}")
                            } else if acts::role_cwd(d, name)?.is_some() {
                                "hosted".to_owned()
                            } else {
                                format!(
                                    "refused: no_live_instance: the role {name} has no running session and none ran before"
                                )
                            };
                            return Ok(format!(
                                "would send {:?} to {target}: {delivery}",
                                step.text
                            ));
                        }
                    }
                } else {
                    session_id(target)?
                };
                if acts::web_chat::conversation(&session).is_some() {
                    let result = match acts::web_chat::preview_send(call, &session, &step.text, &step.attach) {
                        Ok(()) => "the browser extension, held for the operator's answer".to_owned(),
                        Err(error) => format!("refused: {}: {}", error.code(), error.message),
                    };
                    return Ok(format!("would send {:?} to {target}: {result}", step.text));
                }
                let delivery =
                    would_reach(call, &session, SessionAct::Send { live: several }, several, |_, way| {
                        Ok(match (way, acts::may_wake(call.invocation)) {
                            (Channel::Inbox | Channel::Resume, Err(why)) => {
                                format!("refused: unsupported: {why}")
                            }
                            _ => channel_words(way, &session).to_owned(),
                        })
                    })?;
                Ok(format!(
                    "would send {:?} to {target}: {delivery}",
                    step.text
                ))
            })
            .collect::<Result<Vec<_>, Failure>>()
            .map(|lines| lines.join("\n"))
    }
}

/// How a dry run names the channel an act would take to `session`.
fn channel_words(way: Channel, session: &SessionId) -> &'static str {
    match way {
        Channel::Protocol => "hosted",
        Channel::Hook => "mailbox",
        Channel::Resume => "resumed headlessly",
        Channel::Inbox if session.origin().as_str() == "codex" => {
            "the thread's queue on Codex's app-server, which starts a turn in an idle thread"
        }
        Channel::Inbox => {
            "the session's inbox socket, which wakes an idle session and acknowledges nothing"
        }
        Channel::Browser => "the browser extension",
    }
}

/// What a dry run says a live act on `session` would meet: `describe` words
/// the channel it would take; a refusal and a missing session read the same
/// for every act. With `only_running`, a session not running is skipped.
fn would_reach(
    call: &Call<'_>,
    session: &SessionId,
    act: SessionAct,
    only_running: bool,
    describe: impl FnOnce(&polylogue_model::live::LiveFacts, Channel) -> Result<String, Failure>,
) -> Result<String, Failure> {
    let d = call.daemon;
    let now = d.config.requests.now().unix_ms();
    Ok(match acts::session_state(d, session, now)? {
        Some(reach) => {
            let probe = reach.probe(&d.acts, session);
            if only_running
                && !polylogue_model::live::channel::runs(reach.state, &probe)
                && !reach.subagent
            {
                format!("skipped: {}", reach.state.as_str())
            } else {
                match channel(act, reach.state, &probe) {
                    Ok(way) => describe(&reach.facts, way)?,
                    Err(reason) => {
                        format!("refused: {}: {}", reason.reason.as_str(), reason.detail)
                    }
                }
            }
        }
        None if only_running => "skipped: ended".to_owned(),
        None => "refused: session missing".to_owned(),
    })
}

/// A session reference as an act takes it.
fn session_id(text: &str) -> Result<SessionId, Failure> {
    SessionId::parse(text).map_err(|problem| {
        Failure::refusal(Reason::BadReference {
            text: text.into(),
            problem: problem.to_string(),
        })
    })
}

/// `send TEXT` to each target: one session or role alone is sent to
/// whatever its state; of several, the running ones are, and the others are
/// skipped with the line that sends to each alone, since resuming spends.
/// Each target's act decides and records its own skip, so a repeat of the
/// step repeats what each target got, whatever their states are now.
pub(crate) fn send(
    step: &SendStep,
    targets: &[String],
    call: &Call<'_>,
    running_only: bool,
) -> Result<Answered<SendReport>, Failure> {
    // Several targets are several even when the sender is among them: the
    // rest are sent to as a group (ended ones skipped), never as one named
    // alone, which would resume it.
    let several = running_only || targets.len() > 1;
    // The sender is never its own recipient: among several it is left out;
    // alone, its act refuses it.
    let me = match &call.invocation.authorship.author {
        polylogue_model::Author::Agent(Some(session)) => Some(session.to_string()),
        _ => None,
    };
    let targets: Vec<String> = if targets.len() > 1 {
        targets
            .iter()
            .filter(|target| Some(*target) != me.as_ref())
            .cloned()
            .collect()
    } else {
        targets.to_vec()
    };
    let targets = targets.as_slice();
    let mut report = SendReport {
        reached: Vec::new(),
        skipped: Vec::new(),
    };
    let mut envelope = Envelope::default();
    let mut outcome = Outcome::Empty(());
    for (n, target) in targets.iter().enumerate() {
        let request_id = recipient_request(call, n, targets.len());
        let one = &Call {
            request_id: &request_id,
            ..*call
        };
        let web_chat = SessionId::parse(target)
            .ok()
            .filter(|session| acts::web_chat::conversation(session).is_some());
        let reached = if let Some(session) = web_chat.filter(|_| step.hosted_before.is_none()) {
            acts::web_chat::send(one, &session, &step.text, &step.attach)?.map(SendTarget::WebChat)
        } else {
            if !step.attach.is_empty() {
                return Err(crate::protocol::not_built(
                    "send --attach to a harness session",
                    "session-control.md#send",
                )
                .into());
            }
            acts::send(
                one.daemon,
                one.invocation,
                one.request_id,
                target,
                &step.text,
                several,
                step.about.clone(),
                step.hosted_before,
            )?
            .map(SendTarget::Session)
        };
        let reached = super::gather(reached, &mut outcome, &mut envelope)?;
        // Of several, a session that was not running, or missing, is listed
        // as skipped with the line that sends to it alone.
        if several
            && let SendTarget::Session(sent) = &reached
            && let [only] = sent.deliveries.as_slice()
            && let Some(reason) = match &only.reason {
                Some(NotSentReason::SessionNotLive { state }) => {
                    Some(SkipReason::SessionNotRunning { state: *state })
                }
                Some(NotSentReason::SessionMissing) => Some(SkipReason::SessionMissing),
                _ => None,
            }
        {
            report.skipped.push(SkippedSession {
                session: target.clone(),
                reason,
                line: format!(
                    "polylogue {} send {}",
                    target,
                    polylogue_render::shell_quote(&step.text)
                ),
            });
            continue;
        }
        report.reached.push(reached);
    }
    use crate::protocol::acts::ActOutcome;
    let unconfirmed = report
        .reached
        .iter()
        .filter_map(|reached| match reached {
            SendTarget::Session(sent) => Some(&sent.deliveries),
            SendTarget::WebChat(_) => None,
        })
        .flatten()
        .filter(|delivery| matches!(delivery.outcome, ActOutcome::NotSent | ActOutcome::Unknown));
    let mut missing: Vec<_> = unconfirmed
        .map(|delivery| format!("message to {}", delivery.session))
        .collect();
    missing.extend(
        report
            .skipped
            .iter()
            .map(|skipped| format!("message to {}", skipped.session)),
    );
    if !missing.is_empty() {
        super::merge_outcome(&mut outcome, Outcome::Degraded { value: (), missing });
    }
    Ok(Answered {
        outcome: outcome.map(|()| report),
        envelope,
    })
}

/// Sessions or one role, preserving its send-time resolution.
fn recipients(selection: &Selection) -> Result<Vec<String>, Failure> {
    let references = selection.references()?;
    references
        .iter()
        .map(|reference| match reference {
            Reference::Session(session) => Ok(session.to_string()),
            Reference::Role(name) if references.len() == 1 => Ok(format!("role:{name}")),
            other => Err(Failure::refusal(Reason::ActsOnSessions {
                verb: "send".into(),
                reference: other.to_string(),
            })),
        })
        .collect()
}

pub(crate) struct Answer;
impl Verb for Answer {
    type Step = AnswerStep;
    const NAME: &'static str = "answer";
    const EXAMPLES: &'static [&'static str] = &["polylogue session:codex:019d0f2a answer allow"];
    const ROWS: RowRule = RowRule::Things;
    const ACCESS: ToolAccess = ToolAccess::Act;
    fn run(step: AnswerStep, selection: &Selection, call: &Call<'_>) -> Result<StepDone, Failure> {
        let approve = approves(&step)?;
        each_session(Self::NAME, selection, call, |session, call| {
            if acts::web_chat::conversation(&session).is_some() {
                return Ok(acts::web_chat::answer(
                    call,
                    &session,
                    &step.value,
                    step.reason.clone(),
                )?
                .map(ActReply::WebChat));
            }
            Ok(acts::answer(
                call.daemon,
                call.invocation,
                call.request_id,
                &session,
                approve,
                step.reason.clone(),
                step.standing,
            )?
            .map(ActReply::Answered))
        })
    }
    fn would(step: &AnswerStep, selection: &Selection, call: &Call<'_>) -> Result<String, Failure> {
        approves(step)?;
        sessions("answer", selection)?
            .iter()
            .map(|session| {
                if acts::web_chat::conversation(session).is_some() {
                    let result = match acts::web_chat::preview_answer(call, session, &step.value) {
                        Ok(()) => "its held web chat turn".to_owned(),
                        Err(error) => format!("refused: {}: {}", error.code(), error.message),
                    };
                    return Ok(format!(
                        "would answer {} for {session}: {result}",
                        step.value
                    ));
                }
                let result = would_reach(call, session, SessionAct::Answer, false, |facts, way| {
                    let waiting = if way==Channel::Protocol {
                        call.daemon.acts.host_request(session).map_err(Failure::io)?.is_some()
                    }else{facts.pending_request.is_some()};
                    Ok(match way {
                        Channel::Hook if !step.standing => "refused: the harness already shows its own prompt for this request; answer it in the terminal or use --standing",
                        _ if waiting => "waiting on a permission",
                        _ => "not waiting on a permission",
                    }
                    .to_owned())
                })?;
                Ok(format!("would answer {} for {session}: {result}", step.value))
            })
            .collect::<Result<Vec<_>, Failure>>()
            .map(|lines| lines.join("\n"))
    }
}

/// `allow` approves and `deny` refuses; an answer in words is not built.
fn approves(step: &AnswerStep) -> Result<bool, Failure> {
    match step.value.as_str() {
        "allow" => Ok(true),
        "deny" => Ok(false),
        _ => {
            Err(crate::protocol::not_built("answer with text", "session-control.md#answer").into())
        }
    }
}

pub(crate) struct Interrupt;
impl Verb for Interrupt {
    type Step = InterruptStep;
    const NAME: &'static str = "interrupt";
    const EXAMPLES: &'static [&'static str] = &["polylogue session:codex:019d0f2a interrupt"];
    const ROWS: RowRule = RowRule::Things;
    const ACCESS: ToolAccess = ToolAccess::Act;
    fn run(_: InterruptStep, selection: &Selection, call: &Call<'_>) -> Result<StepDone, Failure> {
        each_session(Self::NAME, selection, call, |session, call| {
            Ok(
                acts::interrupt(call.daemon, call.invocation, call.request_id, &session)?
                    .map(ActReply::Interrupted),
            )
        })
    }
    fn would(_: &InterruptStep, selection: &Selection, call: &Call<'_>) -> Result<String, Failure> {
        sessions("interrupt", selection)?
            .iter()
            .map(|session| {
                let result = would_reach(call, session, SessionAct::Interrupt, false, |_, way| {
                    Ok(channel_words(way, session).to_owned())
                })?;
                Ok(format!("would interrupt {session}: {result}"))
            })
            .collect::<Result<Vec<_>, Failure>>()
            .map(|lines| lines.join("\n"))
    }
}

/// The request ID of recipient `n` of `of`: the step's own when it is the
/// only one, `<step>-<n>` when the step has several.
fn recipient_request(call: &Call<'_>, n: usize, of: usize) -> String {
    if of > 1 {
        format!("{}-{}", call.request_id, n + 1)
    } else {
        call.request_id.to_owned()
    }
}

/// One act per session, each its own request; the first failure stops the step.
fn each_session(
    verb: &str,
    selection: &Selection,
    call: &Call<'_>,
    one: impl Fn(SessionId, &Call<'_>) -> Result<Answered<ActReply>, Failure>,
) -> Result<StepDone, Failure> {
    let mut acted = Vec::new();
    let mut envelope = Envelope::default();
    let mut outcome = Outcome::Empty(());
    let sessions = sessions(verb, selection)?;
    let of = sessions.len();
    for (n, session) in sessions.into_iter().enumerate() {
        let request_id = recipient_request(call, n, of);
        let answer = one(
            session,
            &Call {
                request_id: &request_id,
                ..*call
            },
        )?;
        acted.push(super::gather(answer, &mut outcome, &mut envelope)?);
    }
    Ok(Answered {
        outcome: outcome.map(|()| StepAnswer::Acted(acted)),
        envelope,
    }
    .into())
}
