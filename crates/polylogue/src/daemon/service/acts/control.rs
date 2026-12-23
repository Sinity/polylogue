//! Answers to permission requests, and interrupts.
use super::record::{
    Waiting, accepted_act, act_record, act_state, author, hosted_facts, now, record_outcome,
    refused, repeat_note, waiting_now,
};
use super::running::session_state;
use crate::daemon::service::{Daemon, Failure, error};
use crate::hosting::SendFailure;
use crate::protocol::acts::{ActOutcome, AnswerReply, InterruptReply, NotSentReason};
use command_surface::Answer;
use polylogue_model::authored::{DeliveryFacts, DeliveryRecord};
use polylogue_model::delivery::Control;
use polylogue_model::live::channel::{Channel, SessionAct, channel};
use polylogue_model::user::{Delivery, UserWrite};
use polylogue_model::{DeliveryEvent, DeliverySender, Reason, SessionId};
use polylogue_reading::operation::Invocation;
use serde_json::Value;

/// The pending request an answer is about, as `request:<session>#<at>`.
pub(super) fn request_reference(session: &SessionId, at: i64) -> String {
    format!("request:{session}#{at}")
}

/// Whether `author` may allow another session's request: allowing spends
/// the operator's trust in the asking session, so it is his, or that of the
/// author who started the hosted session here (`starter`); an unknown
/// author is no one's match. A denial is anyone's.
pub(super) fn may_allow(
    author: &polylogue_model::Author,
    starter: Option<&polylogue_model::Author>,
) -> bool {
    use polylogue_model::Author;
    *author == Author::Operator
        || (!matches!(author, Author::Unattributed | Author::Agent(None))
            && starter == Some(author))
}

/// An answer to a session's pending permission request, or, with
/// `standing`, to the same tool and input whenever it asks next. Accepted
/// before it reaches the harness; a repeat of the request ID repeats the
/// accepted answer and its outcome, whatever the session waits on now.
#[allow(clippy::too_many_arguments)]
pub(crate) fn answer(
    d: &Daemon,
    invocation: &Invocation,
    request_id: &str,
    session: &SessionId,
    approve: bool,
    text: Option<String>,
    standing: bool,
) -> Result<Answer<AnswerReply>, Failure> {
    let _act: crate::live_acts::ActLock<'_> = d.acts.act_lock(request_id);
    if let Some(record) = accepted_act(d, invocation, request_id, DeliveryEvent::Control)? {
        return answer_reply(&record, waiting_now(d, &record), true);
    }
    let now = now(d);
    let Some(reach) = session_state(d, session, now)? else {
        return Ok(error(
            polylogue_model::Code::NotFound,
            format!("no session {session}"),
        ));
    };
    let chosen = match channel(
        SessionAct::Answer,
        reach.state,
        &reach.probe(&d.acts, session),
    ) {
        Ok(chosen) => chosen,
        // Nothing is recorded: no answer was accepted. The reason is the
        // one a send or an interrupt records for the same channel refusal.
        Err(refusal) => {
            return Ok(Failure::refusal(Reason::ActNotSent {
                delivery: request_id.to_owned(),
                reason: refused(&refusal, reach.state),
            })
            .answer());
        }
    };
    // A hosted session's requests come to Polylogue's connection; an
    // observed one's from its permission hook, into its live facts.
    let (reference, tool, input, shown) = if chosen == Channel::Protocol {
        let Some(request) = d.acts.host_request(session).map_err(Failure::io)? else {
            return Ok(error(
                polylogue_model::Code::Refused,
                "the hosted session has no pending request to answer",
            ));
        };
        (request.reference(session), None, Value::Null, Some(request))
    } else {
        let Some(pending) = reach.facts.pending_request else {
            return Ok(error(
                polylogue_model::Code::Refused,
                "the session has no pending permission request to answer",
            ));
        };
        (
            request_reference(session, pending.at),
            Some(pending.tool),
            pending.input,
            None,
        )
    };
    let starter = shown
        .as_ref()
        .and_then(|question| d.acts.host_starter(session, question));
    if approve && !may_allow(&invocation.authorship.author, starter.as_ref()) {
        return Err(Failure::refusal(Reason::AllowNeedsOperator {
            session: session.to_string(),
        }));
    }
    if !standing && chosen == Channel::Hook {
        return Ok(error(
            polylogue_model::Code::Refused,
            "the harness already shows its own prompt for this request: answer it in the terminal, \
             or answer ahead with --standing for the same tool and input next time",
        ));
    }
    let written = author(
        d,
        invocation,
        request_id.to_owned(),
        UserWrite::Deliver(Delivery {
            recipient_kind: "session".into(),
            recipient_id: Some(session.to_string()),
            sender: DeliverySender::Act,
            event: DeliveryEvent::Control,
            cwd: reach.cwd,
            text: text.clone().unwrap_or_default(),
            refs: vec![reference.clone()],
            left_out: Vec::new(),
            read_position: None,
            channel: Some(chosen),
            control: Some(Control::Answer {
                request: reference,
                approve,
                text: text.clone(),
                standing,
                tool,
                input,
            }),
            chat: None,
        }),
    )?;
    let accepted = act_record(d, request_id)?;
    if written.repeat || accepted.deciding_event().is_some() {
        return answer_reply(&accepted, waiting_now(d, &accepted), written.repeat);
    }
    let waiting = if chosen == Channel::Protocol {
        let result = match &shown {
            Some(shown) => d.acts.host_answer(session, shown, approve, text.as_deref()),
            None => Err(SendFailure::NotSent(
                "the hosted session showed no request".into(),
            )),
        };
        let facts = match result {
            Ok(Some(cancellation)) => DeliveryFacts::not_sent(
                NotSentReason::Cancelled {
                    options: cancellation.options,
                },
                Some(Channel::Protocol),
            ),
            given => hosted_facts(
                given.map(|_| ()),
                "answered over the hosted connection",
                "the answer",
            ),
        };
        record_outcome(d, invocation, request_id, facts)?;
        Waiting::Nowhere
    } else {
        Waiting::Mailbox
    };
    answer_reply(&act_record(d, request_id)?, waiting, false)
}

pub(super) const STANDING_NOTE: &str =
    "applies when the session next asks for the same tool and input";

pub(super) fn already_answered<T>(reference: &str, answer: &str) -> Answer<T> {
    error(
        polylogue_model::Code::Conflict,
        format!("already_answered: {reference} was answered by delivery:{answer}"),
    )
}

/// The reply to an answer, from its record: what came of it, or a conflict
/// naming the earlier answer that won. `repeated` marks the reply as the
/// repeat of an accepted request.
pub(super) fn answer_reply(
    record: &DeliveryRecord,
    waiting: Waiting,
    repeated: bool,
) -> Result<Answer<AnswerReply>, Failure> {
    let Some(Control::Answer { request, .. }) = &record.prepared.control else {
        return Err(Failure::internal(format!(
            "{} records no answer",
            record.id
        )));
    };
    let state = act_state(record, waiting)?;
    if let Some(NotSentReason::AlreadyAnswered { delivery }) = &state.reason {
        return Ok(already_answered(request, delivery));
    }
    let mut note = state
        .reason
        .as_ref()
        .map(ToString::to_string)
        .or(state.note);
    // An answer recorded before channels were typed, whose text names none.
    if state.channel.is_none() {
        note = Some(match note {
            Some(note) => format!("its channel is not recorded; {note}"),
            None => "its channel is not recorded".into(),
        });
    }
    Ok(Answer::ok(AnswerReply {
        delivery: record.id.clone(),
        request: request.clone(),
        channel: state.channel,
        outcome: state.outcome,
        cancellation: state.cancellation,
        note: if repeated {
            repeat_note(record.at, note)
        } else {
            note
        },
        undo: "none: an answer cannot be taken back".into(),
    }))
}

/// Stops a session's turn, recorded as a `control` delivery with its
/// outcome. A repeat of the request ID repeats that record and interrupts
/// nothing, so it never stops a turn that started since.
pub(crate) fn interrupt(
    d: &Daemon,
    invocation: &Invocation,
    request_id: &str,
    session: &SessionId,
) -> Result<Answer<InterruptReply>, Failure> {
    interrupt_turn(d, invocation, request_id, session, None)
}

pub(super) fn interrupt_turn(
    d: &Daemon,
    invocation: &Invocation,
    request_id: &str,
    session: &SessionId,
    source: Option<Result<String, SendFailure>>,
) -> Result<Answer<InterruptReply>, Failure> {
    let _act: crate::live_acts::ActLock<'_> = d.acts.act_lock(request_id);
    if let Some(record) = accepted_act(d, invocation, request_id, DeliveryEvent::Control)? {
        return interrupt_reply(session, &record, true);
    }
    let now = now(d);
    let Some(reach) = session_state(d, session, now)? else {
        return Ok(error(
            polylogue_model::Code::NotFound,
            format!("no session {session}"),
        ));
    };
    let chosen = channel(
        SessionAct::Interrupt,
        reach.state,
        &reach.probe(&d.acts, session),
    )
    .map_err(|refusal| refused(&refusal, reach.state));
    author(
        d,
        invocation,
        request_id.to_owned(),
        UserWrite::Deliver(Delivery {
            recipient_kind: "session".into(),
            recipient_id: Some(session.to_string()),
            sender: DeliverySender::Act,
            event: DeliveryEvent::Control,
            cwd: reach.cwd.clone(),
            text: String::new(),
            refs: Vec::new(),
            left_out: Vec::new(),
            read_position: None,
            channel: chosen.as_ref().ok().copied(),
            control: Some(Control::Interrupt),
            chat: None,
        }),
    )?;
    let facts = match chosen {
        Ok(_) => hosted_facts(
            source
                .transpose()
                .and_then(|bound| d.acts.host_interrupt(session, bound)),
            "interrupted over the hosted connection",
            "the interrupt",
        ),
        Err(reason) => DeliveryFacts::not_sent(reason, None),
    };
    record_outcome(d, invocation, request_id, facts)?;
    interrupt_reply(session, &act_record(d, request_id)?, false)
}

/// The reply to an interrupt, from its record: refused with the reason it
/// was not sent, or what came of it.
pub(super) fn interrupt_reply(
    session: &SessionId,
    record: &DeliveryRecord,
    repeated: bool,
) -> Result<Answer<InterruptReply>, Failure> {
    let state = act_state(record, Waiting::Nowhere)?;
    if state.outcome == ActOutcome::NotSent {
        let why = match (state.reason, &state.note) {
            (Some(reason), _) => {
                return Ok(Failure::refusal(Reason::ActNotSent {
                    delivery: record.id.clone(),
                    reason,
                })
                .answer());
            }
            (None, Some(note)) => note.clone(),
            (None, None) => "why it was not sent is not recorded".into(),
        };
        return Ok(error(
            polylogue_model::Code::Refused,
            format!("not_sent: {why}"),
        ));
    }
    Ok(Answer::ok(InterruptReply {
        session: session.clone(),
        delivery: record.id.clone(),
        channel: Channel::Protocol,
        outcome: state.outcome,
        note: if repeated {
            repeat_note(record.at, state.note)
        } else {
            state.note
        },
        undo: "none: an interrupted turn is not resumed".into(),
    }))
}
