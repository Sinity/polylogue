//! Answers to permission requests, and interrupts.
use super::record::{
    accepted_act, act_record, act_report, author, hosted_facts, now, record_outcome, refused,
};
use super::running::session_state;
use crate::daemon::service::{Daemon, Failure, error};
use crate::hosting::SendFailure;
use crate::protocol::acts::{ActOutcome, ActReport, NotSentReason};
use crate::protocol::steps::AnswerStep;
use command_surface::Answer;
use polylogue_model::authored::DeliveryFacts;
use polylogue_model::delivery::Control;
use polylogue_model::live::channel::{Channel, RefusalReason, SessionAct, channel};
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

/// Refuses to allow `session`'s request, `shown` when a hosted connection
/// holds it, unless the caller may ([`may_allow`]).
pub(crate) fn check_allow(
    d: &Daemon,
    invocation: &Invocation,
    session: &SessionId,
    shown: Option<&crate::live_acts::ShownRequest>,
) -> Result<(), Failure> {
    let starter = shown.and_then(|question| d.acts.host_starter(session, question));
    if may_allow(&invocation.authorship.author, starter.as_ref()) {
        return Ok(());
    }
    Err(Failure::refusal(Reason::AllowNeedsOperator {
        session: session.to_string(),
    }))
}

/// Decide against the question shown on this connection. A free-form
/// response must never turn into a permission decision or standing grant.
pub(crate) fn check_answer(
    d: &Daemon,
    invocation: &Invocation,
    session: &SessionId,
    shown: Option<&crate::live_acts::ShownRequest>,
    step: &AnswerStep,
) -> Result<(bool, Option<String>), Failure> {
    if let Some(expected) = &step.pending
        && shown.is_none_or(|request| request.identity(session) != *expected)
    {
        return Err(Failure::conflict(
            "the displayed request is no longer pending; review the current request",
        ));
    }
    if shown.is_some_and(crate::live_acts::ShownRequest::asks_for_text) {
        if step.standing || step.reason.is_some() || step.value.trim().is_empty() {
            return Err(Failure::bad_value(
                "answer a question with nonempty text without --standing or --reason",
            ));
        }
        check_allow(d, invocation, session, shown)?;
        return Ok((false, Some(step.value.clone())));
    }
    let approve = match step.value.as_str() {
        "allow" => true,
        "deny" => false,
        _ => {
            return Err(Failure::bad_value(
                "a permission request takes answer allow or answer deny",
            ));
        }
    };
    if approve {
        check_allow(d, invocation, session, shown)?;
    }
    Ok((approve, step.reason.clone()))
}

/// An answer to a session's pending permission request, or, with
/// `standing`, to the same tool and input whenever it asks next. Accepted
/// before it reaches the harness; a repeat of the request ID repeats the
/// accepted answer and its outcome, whatever the session waits on now.
pub(crate) fn answer(
    d: &Daemon,
    invocation: &Invocation,
    request_id: &str,
    session: &SessionId,
    step: &AnswerStep,
) -> Result<Answer<ActReport>, Failure> {
    let _act: crate::live_acts::ActLock<'_> = d.acts.act_lock(request_id);
    if let Some(record) = accepted_act(d, invocation, request_id, DeliveryEvent::Control)? {
        return Ok(answer_reply(act_report(d, &record, true)?));
    }
    let now = now(d);
    let reach = session_state(d, session, now)?;
    let chosen = match channel(
        SessionAct::Answer,
        reach.state,
        &reach.probe(&d.acts, session),
    ) {
        Ok(chosen) => chosen,
        Err(refusal) if refusal.reason == RefusalReason::SessionMissing => {
            return Ok(error(
                polylogue_model::Code::NotFound,
                format!("no session {session}"),
            ));
        }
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
    let (approve, text) = check_answer(d, invocation, session, shown.as_ref(), step)?;
    let standing = step.standing;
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
        return Ok(answer_reply(act_report(d, &accepted, written.repeat)?));
    }
    if chosen == Channel::Protocol {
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
    }
    let record = act_record(d, request_id)?;
    Ok(answer_reply(act_report(d, &record, false)?))
}

/// The reply to an answer: what came of it, or a conflict naming the earlier
/// answer that won.
pub(super) fn answer_reply(report: ActReport) -> Answer<ActReport> {
    match (&report.reason, &report.request) {
        (Some(NotSentReason::AlreadyAnswered { delivery }), Some(request)) => error(
            polylogue_model::Code::Conflict,
            format!("already_answered: {request} was answered by delivery:{delivery}"),
        ),
        _ => Answer::ok(report),
    }
}

/// Stops a session's turn, recorded as a `control` delivery with its
/// outcome. A repeat of the request ID repeats that record and interrupts
/// nothing, so it never stops a turn that started since.
pub(crate) fn interrupt(
    d: &Daemon,
    invocation: &Invocation,
    request_id: &str,
    session: &SessionId,
) -> Result<Answer<ActReport>, Failure> {
    interrupt_turn(d, invocation, request_id, session, None)
}

pub(super) fn interrupt_turn(
    d: &Daemon,
    invocation: &Invocation,
    request_id: &str,
    session: &SessionId,
    source: Option<Result<String, SendFailure>>,
) -> Result<Answer<ActReport>, Failure> {
    let _act: crate::live_acts::ActLock<'_> = d.acts.act_lock(request_id);
    if let Some(record) = accepted_act(d, invocation, request_id, DeliveryEvent::Control)? {
        return Ok(interrupt_reply(act_report(d, &record, true)?));
    }
    let now = now(d);
    let reach = session_state(d, session, now)?;
    let chosen = channel(
        SessionAct::Interrupt,
        reach.state,
        &reach.probe(&d.acts, session),
    )
    .map_err(|refusal| refused(&refusal, reach.state));
    if matches!(chosen, Err(NotSentReason::SessionMissing)) {
        return Ok(error(
            polylogue_model::Code::NotFound,
            format!("no session {session}"),
        ));
    }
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
    let record = act_record(d, request_id)?;
    Ok(interrupt_reply(act_report(d, &record, false)?))
}

/// The reply to an interrupt: refused with the reason it was not sent, or
/// what came of it.
pub(super) fn interrupt_reply(report: ActReport) -> Answer<ActReport> {
    if report.outcome != ActOutcome::NotSent {
        return Answer::ok(report);
    }
    match report.reason {
        Some(reason) => Failure::refusal(Reason::ActNotSent {
            delivery: report.delivery,
            reason,
        })
        .answer(),
        None => error(
            polylogue_model::Code::Refused,
            format!("not_sent: {}", report.note.unwrap_or_default()),
        ),
    }
}
