//! The acts on live sessions: `send`, `answer` and `interrupt`. A web-chat
//! session's turns go through [`acts::web_chat`]. A message to harness
//! sessions is one request under the step's own ID. Each other act is one
//! request per session: the step's ID alone, `<step>-<n>` for several.
use super::{RowRule, Selection, StepDone, Verb, sessions};
use crate::daemon::Failure;
use crate::daemon::handler::Call;
use crate::daemon::service::acts;
use crate::protocol::acts::{
    ActReply, NotSentReason, SendReport, SendTarget, SkipReason, SkippedSession,
};
use crate::protocol::line::StepAnswer;
use crate::protocol::steps::{AnswerStep, InterruptStep, SendStep};
use crate::protocol::verbs::LineVerb as _;
use command_surface::{Answer as Answered, Envelope, Outcome};
use polylogue_model::live::channel::{Channel, RefusalReason, SessionAct, channel};
use polylogue_model::{Reason, Reference, SessionId};

#[cfg(test)]
mod tests;

pub(crate) struct Send;
impl Verb for Send {
    type Step = SendStep;
    const ROWS: RowRule = RowRule::Things;
    fn run(step: SendStep, selection: &Selection, call: &Call<'_>) -> Result<StepDone, Failure> {
        let targets = recipients(selection)?;
        send(&step, &targets, call, false).map(|answer| answer.map(StepAnswer::Sent).into())
    }
    fn would(step: &SendStep, selection: &Selection, call: &Call<'_>) -> Result<String, Failure> {
        let targets = recipients(selection)?;
        let several = targets.len() > 1;
        let targets = without_sender(targets, call);
        if let [target] = targets.as_slice()
            && !several
            && matches!(&call.invocation.authorship.author,
                polylogue_model::Author::Agent(Some(me)) if me.to_string() == *target)
        {
            return Ok(format!(
                "would send {:?} to {target}: refused: the sender is never its own recipient",
                step.text
            ));
        }
        targets
            .iter()
            .map(|target| {
                let delivery = would_send(step, target, several, call)?;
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
/// for every act.
fn would_reach(
    call: &Call<'_>,
    session: &SessionId,
    act: SessionAct,
    describe: impl FnOnce(&polylogue_model::live::LiveFacts, Channel) -> Result<String, Failure>,
) -> Result<String, Failure> {
    let d = call.daemon;
    let now = d.config.requests.now().unix_ms();
    let reach = acts::session_state(d, session, now)?;
    match channel(act, reach.state, &reach.probe(&d.acts, session)) {
        Ok(way) => describe(&reach.facts, way),
        Err(refusal) if refusal.reason == RefusalReason::SessionMissing => {
            Ok("refused: session missing".to_owned())
        }
        Err(reason) => Ok(format!(
            "refused: {}: {}",
            reason.reason.as_str(),
            reason.detail
        )),
    }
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

/// Whom a send goes to of its `targets`. The sender is never its own
/// recipient: among several it is left out; alone, the act refuses it.
fn without_sender(mut targets: Vec<String>, call: &Call<'_>) -> Vec<String> {
    if targets.len() > 1
        && let polylogue_model::Author::Agent(Some(me)) = &call.invocation.authorship.author
    {
        let me = me.to_string();
        targets.retain(|target| *target != me);
    }
    targets
}

/// Whether a target's message is a turn for the browser extension.
fn web_chat(target: &str, step: &SendStep) -> Option<SessionId> {
    SessionId::parse(target)
        .ok()
        .filter(|session| acts::web_chat::conversation(session).is_some())
        .filter(|_| step.hosted_before.is_none())
}

/// Why one of several recipients is listed as skipped instead of reached:
/// it was not running, or is missing, since resuming spends.
fn skipped(reason: &NotSentReason) -> Option<SkipReason> {
    match reason {
        NotSentReason::SessionNotLive { state } => {
            Some(SkipReason::SessionNotRunning { state: *state })
        }
        NotSentReason::SessionMissing => Some(SkipReason::SessionMissing),
        _ => None,
    }
}

/// `send TEXT` to the targets: one session or role alone is sent to
/// whatever its state; of several, the running ones are, and the others are
/// skipped with the line that sends to each alone. The harness sessions
/// share one message; a web chat's turn is an act of its own. A skip is
/// recorded with the message, so a repeat of the step repeats what each
/// target got, whatever their states are now.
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
    let targets = without_sender(targets.to_vec(), call);
    let (chats, sessions): (Vec<_>, Vec<_>) = targets
        .into_iter()
        .partition(|target| web_chat(target, step).is_some());
    if !sessions.is_empty() && !step.attach.is_empty() {
        return Err(crate::protocol::not_built(
            "send --attach to a harness session",
            "session-control.md#send",
        )
        .into());
    }
    let mut report = SendReport {
        reached: Vec::new(),
        skipped: Vec::new(),
    };
    let mut missing = Vec::new();
    let mut envelope = Envelope::default();
    let mut outcome = Outcome::Empty(());
    if !sessions.is_empty() {
        let answer = acts::send_message(
            call.daemon,
            call.invocation,
            call.request_id,
            &sessions,
            &acts::Message {
                text: &step.text,
                about: step.about.as_deref(),
                live: several,
                hosted_before: step.hosted_before,
            },
        )?;
        let mut sent = super::gather(answer, &mut outcome, &mut envelope)?;
        sent.deliveries.retain(|delivery| {
            use crate::protocol::acts::ActOutcome;
            if matches!(delivery.outcome, ActOutcome::NotSent | ActOutcome::Unknown) {
                missing.push(format!("message to {}", delivery.session));
            }
            let Some(reason) = delivery
                .reason
                .as_ref()
                .filter(|_| several)
                .and_then(skipped)
            else {
                return true;
            };
            report.skipped.push(SkippedSession {
                session: delivery.session.to_string(),
                reason,
                line: format!(
                    "polylogue {} send {}",
                    delivery.session,
                    polylogue_render::shell_quote(&step.text)
                ),
            });
            false
        });
        if !sent.deliveries.is_empty() {
            report.reached.push(SendTarget::Session(sent));
        }
    }
    let of = sessions.len() + chats.len();
    for (n, target) in chats.iter().enumerate() {
        let request_id = recipient_request(call, sessions.len() + n, of);
        let one = &Call {
            request_id: &request_id,
            ..*call
        };
        let chat = acts::web_chat::send(one, &session_id(target)?, &step.text, &step.attach)?;
        let chat = super::gather(chat, &mut outcome, &mut envelope)?;
        report.reached.push(SendTarget::WebChat(chat));
    }
    if !missing.is_empty() {
        super::merge_outcome(&mut outcome, Outcome::Degraded { value: (), missing });
    }
    Ok(Answered {
        outcome: outcome.map(|()| report),
        envelope,
    })
}

/// What `send` would do with one of its targets.
fn would_send(
    step: &SendStep,
    target: &str,
    several: bool,
    call: &Call<'_>,
) -> Result<String, Failure> {
    let d = call.daemon;
    let session = if let Some(name) = target.strip_prefix("role:") {
        acts::role(d, call.invocation, name)?;
        match acts::role_instance(d, name, d.config.requests.now().unix_ms())? {
            acts::RoleInstance::Running(session) => session,
            acts::RoleInstance::Starting(session) => {
                return Ok(format!(
                    "refused: {}",
                    acts::instance_starting(name, &session).error.message
                ));
            }
            acts::RoleInstance::None => {
                return Ok(if let Err(why) = acts::may_wake(call.invocation) {
                    format!("refused: unsupported: {why}")
                } else if acts::role_cwd(d, name)?.is_some() {
                    "hosted".to_owned()
                } else {
                    format!(
                        "refused: no_live_instance: the role {name} has no running session and none ran before"
                    )
                });
            }
        }
    } else {
        session_id(target)?
    };
    if web_chat(target, step).is_some() {
        return Ok(
            match acts::web_chat::preview_send(call, &session, &step.text, &step.attach) {
                Ok(()) => "the browser extension, held for the operator's answer".to_owned(),
                Err(error) => format!("refused: {}: {}", error.code(), error.message),
            },
        );
    }
    let (_, chosen) =
        acts::send_channel(d, call.invocation, &session, several, step.hosted_before)?;
    Ok(match chosen {
        Ok(_) if step.hosted_before.is_some() => {
            "hosted (immediate submission required)".to_owned()
        }
        Ok(way) => channel_words(way, &session).to_owned(),
        Err(NotSentReason::SessionNotLive { state }) if several => {
            format!("skipped: {}", state.as_str())
        }
        Err(NotSentReason::SessionMissing) if several => "skipped: session missing".to_owned(),
        Err(NotSentReason::SessionUnsettled) if step.hosted_before.is_none() => {
            "held until it is settled whether the session runs".to_owned()
        }
        Err(reason) => format!("refused: {reason}"),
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
    const ROWS: RowRule = RowRule::Things;
    fn run(step: AnswerStep, selection: &Selection, call: &Call<'_>) -> Result<StepDone, Failure> {
        each_session(Self::Step::NAME, selection, call, |session, call| {
            if acts::web_chat::conversation(&session).is_some() {
                if step.pending.is_some() {
                    return Err(Failure::bad_request(
                        "a hosted request cannot answer a web turn",
                    ));
                }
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
                &step,
            )?
            .map(|report| ActReply::Session(Box::new(report))))
        })
    }
    fn would(step: &AnswerStep, selection: &Selection, call: &Call<'_>) -> Result<String, Failure> {
        sessions("answer", selection)?
            .iter()
            .map(|session| {
                if acts::web_chat::conversation(session).is_some() {
                    if step.pending.is_some() {
                        return Err(Failure::bad_request("a hosted request cannot answer a web turn"));
                    }
                    let result = match acts::web_chat::preview_answer(call, session, &step.value) {
                        Ok(()) => "its held web chat turn".to_owned(),
                        Err(error) => format!("refused: {}: {}", error.code(), error.message),
                    };
                    return Ok(format!(
                        "would answer {} for {session}: {result}",
                        step.value
                    ));
                }
                let result = would_reach(call, session, SessionAct::Answer, |facts, way| {
                    let acts = &call.daemon.acts;
                    let shown = match way {
                        Channel::Protocol => acts.host_request(session).map_err(Failure::io)?,
                        _ => None,
                    };
                    let waiting = match way {
                        Channel::Protocol => shown.is_some(),
                        _ => facts.pending_request.is_some(),
                    };
                    if way == Channel::Hook && !step.standing {
                        return Ok("refused: the harness already shows its own prompt for this request; answer it in the terminal or use --standing".to_owned());
                    }
                    if !waiting {
                        return Ok("not waiting on a permission".to_owned());
                    }
                    Ok(match acts::check_answer(call.daemon, call.invocation, session, shown.as_ref(), step) {
                        Ok(_) if shown.as_ref().is_some_and(crate::live_acts::ShownRequest::asks_for_text) => "waiting on a question".to_owned(),
                        Ok(_) => "waiting on a permission".to_owned(),
                        Err(refusal) => format!("refused: {}", refusal.error.message),
                    })
                })?;
                Ok(format!("would answer {} for {session}: {result}", step.value))
            })
            .collect::<Result<Vec<_>, Failure>>()
            .map(|lines| lines.join("\n"))
    }
}

pub(crate) struct Interrupt;
impl Verb for Interrupt {
    type Step = InterruptStep;
    const ROWS: RowRule = RowRule::Things;
    fn run(_: InterruptStep, selection: &Selection, call: &Call<'_>) -> Result<StepDone, Failure> {
        each_session(Self::Step::NAME, selection, call, |session, call| {
            Ok(
                acts::interrupt(call.daemon, call.invocation, call.request_id, &session)?
                    .map(|report| ActReply::Session(Box::new(report))),
            )
        })
    }
    fn would(_: &InterruptStep, selection: &Selection, call: &Call<'_>) -> Result<String, Failure> {
        sessions("interrupt", selection)?
            .iter()
            .map(|session| {
                let result = would_reach(call, session, SessionAct::Interrupt, |_, way| {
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
