//! What an act's delivery records: accepting it, the outcome its channel
//! reported, and the reply every act and every repeat of it derives from that
//! record.
use super::recipients::role_of;
use crate::daemon::service::{Daemon, Failure, authored_preparation};
use crate::hosting::SendFailure;
use crate::protocol::acts::{Act, ActOutcome, ActReport, AnswerCancellation, NotSentReason};
use command_surface::Answer;
use polylogue_model::authored::{DeliveryFacts, DeliveryRecord};
use polylogue_model::delivery::Control;
use polylogue_model::live::channel::Channel;
use polylogue_model::user::{UserOutcome, UserWrite};
use polylogue_model::{DeliveryEvent, DeliveryOutcome, SessionId};
use polylogue_reading::operation::Invocation;
use polylogue_store::user_writes::{MailRequest, Mailbox, Taken};

pub(super) fn now(d: &Daemon) -> i64 {
    d.config.requests.now().unix_ms()
}

/// Writes one authored record and returns what the writer reports.
pub(in crate::daemon::service) fn author(
    d: &Daemon,
    invocation: &Invocation,
    request_id: String,
    write: UserWrite,
) -> Result<UserOutcome, Failure> {
    let writes = &d.writer();
    invocation.check_parent_lifetime()?;
    let request = invocation.request(request_id, write);
    if matches!(
        &request.write,
        UserWrite::Deliver(_) | UserWrite::Delivered(_) | UserWrite::DeliveryEvent { .. }
    ) {
        Ok(writes
            .archive()
            .accept_delivery(request)?
            .recv()
            .map_err(|std::sync::mpsc::RecvError| polylogue_store::StoreError::WriterGone)??
            .outcome
            .outcome)
    } else {
        Ok(writes
            .archive()
            .user(polylogue_store::writer::CheckedRequest {
                request,
                scope: None,
                preparation: Some(authored_preparation()),
                parent: None,
            })?)
    }
}

/// Records an act's outcome and waits for the commit, so the reply never
/// states an outcome a repeat of the request could not read back.
pub(super) fn record_outcome(
    d: &Daemon,
    invocation: &Invocation,
    delivery: &str,
    facts: DeliveryFacts,
) -> Result<(), Failure> {
    d.writer()
        .archive()
        .accept_delivery(outcome_request(invocation, delivery, facts))?
        .recv()
        .map_err(|std::sync::mpsc::RecvError| polylogue_store::StoreError::WriterGone)??;
    Ok(())
}

/// The daemon's own worker `name`, the author of what it records unasked.
pub(super) fn worker(d: &Daemon, name: &'static str) -> Invocation {
    d.invocation(&polylogue_reading::operation::Context::worker_authorship(
        name,
    ))
}

/// Records an outcome no caller waits for: a write that fails is counted
/// and reported by status. Answers whether it was recorded.
pub(super) fn report_outcome(
    d: &Daemon,
    invocation: &Invocation,
    delivery: &str,
    facts: DeliveryFacts,
) -> bool {
    match record_outcome(d, invocation, delivery, facts) {
        Ok(()) => true,
        Err(error) => {
            d.acts.delivery_write_failed(delivery, &error.message);
            false
        }
    }
}

/// What giving `what` to a hosted connection came to, as its delivery
/// records it; `taken` says what the harness accepted.
pub(super) fn hosted_facts(
    given: Result<(), SendFailure>,
    taken: impl Into<String>,
    what: &str,
) -> DeliveryFacts {
    let channel = Some(Channel::Protocol);
    match given {
        Ok(()) => DeliveryFacts::new(DeliveryOutcome::Delivered, channel, taken),
        Err(SendFailure::NotSent(message)) => {
            DeliveryFacts::not_sent(NotSentReason::Failed { message }, channel)
        }
        // Written to the connection and unanswered: it may have arrived.
        Err(SendFailure::Unknown(why)) => DeliveryFacts::new(
            DeliveryOutcome::Unknown,
            channel,
            format!("{what} could not be confirmed: {why}"),
        ),
    }
}

pub(super) fn conflict(request_id: &str) -> Failure {
    polylogue_store::StoreError::Conflict(request_id.into()).into()
}

/// The act a request ID already accepted: its delivery record with every
/// event recorded so far. A repeat is answered from it and reaches no one.
/// The line an act belongs to has compared the whole request before any
/// step runs; what remains here is that the ID recorded an `event` act of
/// the same author. `start` runs outside a line and compares its own
/// request ([`same_start_asked`]).
pub(super) fn accepted_act(
    d: &Daemon,
    invocation: &Invocation,
    request_id: &str,
    event: DeliveryEvent,
) -> Result<Option<DeliveryRecord>, Failure> {
    let Some(accepted) = d.writer().archive().accepted_act(request_id)? else {
        return Ok(None);
    };
    if accepted.request.authorship != invocation.authorship {
        return Err(conflict(request_id));
    }
    match (
        accepted.request.write,
        accepted.deliveries.into_iter().next(),
    ) {
        (UserWrite::Deliver(_), Some(record)) if record.prepared.event == event => Ok(Some(record)),
        _ => Err(conflict(request_id)),
    }
}

/// The deliveries of the message a request ID already accepted. Sends
/// accepted before a message and its deliveries were one request have none
/// under the ID itself; their deliveries are found by theirs.
pub(super) fn accepted_send(
    d: &Daemon,
    invocation: &Invocation,
    request_id: &str,
) -> Result<Option<Vec<DeliveryRecord>>, Failure> {
    let writer = d.writer();
    let archive = writer.archive();
    Ok(match archive.accepted_act(request_id)? {
        Some(accepted) if accepted.request.authorship != invocation.authorship => {
            return Err(conflict(request_id));
        }
        Some(accepted) => {
            matches!(accepted.request.write, UserWrite::Send { .. }).then_some(accepted.deliveries)
        }
        None => Some(archive.separate_deliveries(request_id)?).filter(|sent| !sent.is_empty()),
    })
}

/// The record of a delivery this act has just accepted, read back with
/// the events its channel reported: what the reply is derived from.
pub(super) fn act_record(d: &Daemon, delivery: &str) -> Result<DeliveryRecord, Failure> {
    d.writer()
        .archive()
        .delivery(delivery)?
        .ok_or_else(|| Failure::internal(format!("the accepted act {delivery} has no record")))
}

pub(super) fn outcome_request(
    invocation: &Invocation,
    delivery: &str,
    facts: DeliveryFacts,
) -> polylogue_model::user::UserRequest {
    invocation.request(
        polylogue_store::user_writes::new_request_id(),
        UserWrite::delivery_event(delivery, facts),
    )
}

pub(super) fn consume(
    d: &Daemon,
    invocation: &Invocation,
    request: &str,
    session: &SessionId,
    action: Mailbox,
) -> Result<Taken, Failure> {
    invocation.check_parent_lifetime()?;
    Ok(d.writer().archive().consume(
        polylogue_model::user::UserRequest {
            id: request.to_owned(),
            machine: invocation.machine.clone(),
            authorship: invocation.authorship.clone(),
            at: invocation.at,
            write: MailRequest {
                session: session.clone(),
                action,
            },
        },
        invocation.parent_lifetime(),
    )?)
}

/// Why a channel refused an act, as the reason its delivery records.
pub(super) fn refused(
    refusal: &polylogue_model::live::channel::Refusal,
    state: polylogue_model::live::LiveState,
) -> NotSentReason {
    use polylogue_model::live::channel::RefusalReason;
    match refusal.reason {
        RefusalReason::SessionUnsettled => NotSentReason::SessionUnsettled,
        RefusalReason::SessionMissing => NotSentReason::SessionMissing,
        RefusalReason::SessionNotLive => NotSentReason::SessionNotLive { state },
        RefusalReason::Unsupported => NotSentReason::Unsupported {
            message: refusal.detail.clone(),
        },
        // Only a resume is refused because the session runs.
        RefusalReason::SessionRunning => NotSentReason::Unsupported {
            message: format!("{}: {}", refusal.reason.as_str(), refusal.detail),
        },
    }
}

/// What the act's record says came of it now. `repeated` marks the reply as
/// the repeat of an accepted request.
pub(super) fn act_report(
    d: &Daemon,
    record: &DeliveryRecord,
    repeated: bool,
) -> Result<ActReport, Failure> {
    let mut report = report(record, |session| d.acts.host_queued(session, &record.id))?;
    if repeated {
        let repeat = format!(
            "repeats the act this request ID accepted at {}; nothing was sent again (a new request ID acts again)",
            record.at
        );
        report.note = Some(match report.note {
            Some(note) => format!("{note}; {repeat}"),
            None => repeat,
        });
    }
    Ok(report)
}

/// `host_queued` says whether the delivery waits in the session's hosted
/// connection, which no record shows.
pub(super) fn report(
    record: &DeliveryRecord,
    host_queued: impl Fn(&SessionId) -> bool,
) -> Result<ActReport, Failure> {
    let prepared = &record.prepared;
    let session = SessionId::parse(prepared.recipient_id.as_deref().unwrap_or_default())
        .map_err(Failure::internal)?;
    let (act, undo) = match (&prepared.control, prepared.event) {
        (Some(Control::Answer { .. }), _) => (Act::Answer, "none: an answer cannot be taken back"),
        (Some(Control::Interrupt), _) => {
            (Act::Interrupt, "none: an interrupted turn is not resumed")
        }
        (None, DeliveryEvent::FirstTurn) => (Act::Start, "none: interrupt it, or let it finish"),
        (None, _) => (Act::Message, "none: a sent message cannot be taken back"),
    };
    let deciding = record.deciding_event();
    let detail = deciding.and_then(|event| event.facts.detail.clone());
    // The channel that last handed it over, else the one it was accepted for.
    let channel = record
        .events
        .iter()
        .rev()
        .find_map(|event| event.facts.channel)
        .or_else(|| record.route());
    let routed = |to| {
        record.events.iter().any(|event| {
            event.facts.outcome == DeliveryOutcome::Routed && event.facts.channel == Some(to)
        })
    };
    let mailed = record.route() == Some(Channel::Hook);
    let resumed = channel == Some(Channel::Resume);
    let inbox = channel == Some(Channel::Inbox);
    let mut reason = None;
    let mut cancellation = None;
    let (outcome, note) = match deciding.map(|event| event.facts.outcome) {
        Some(DeliveryOutcome::Delivered) if resumed => (ActOutcome::Started, None),
        Some(DeliveryOutcome::Delivered) => (ActOutcome::Delivered, None),
        Some(DeliveryOutcome::InConversation) => (
            ActOutcome::InConversation,
            inbox.then(|| {
                "written to the session's inbox; its transcript shows the turn the harness made of it".into()
            }),
        ),
        Some(DeliveryOutcome::Failed) => (
            if resumed {
                ActOutcome::Started
            } else {
                ActOutcome::Delivered
            },
            Some(format!(
                "the run it started then failed: {}",
                detail.unwrap_or_default()
            )),
        ),
        Some(DeliveryOutcome::NotSent) => {
            match deciding.and_then(|event| event.facts.reason.clone()) {
                Some(NotSentReason::Cancelled { options }) => {
                    cancellation = Some(AnswerCancellation { options });
                    (ActOutcome::Cancelled, None)
                }
                Some(why) => {
                    let note = (why == NotSentReason::SessionUnsettled && record.was_held())
                        .then(|| "held for an hour without it being settled whether the session runs".to_owned());
                    reason = Some(why);
                    (ActOutcome::NotSent, note)
                }
                // Recorded before reasons were typed, with text that names
                // none exactly.
                None => (
                    ActOutcome::NotSent,
                    Some(match detail {
                        Some(detail) => {
                            format!("why it was not sent is not recorded; its note says: {detail}")
                        }
                        None => "why it was not sent is not recorded".into(),
                    }),
                ),
            }
        }
        Some(DeliveryOutcome::Unknown) => (
            ActOutcome::Unknown,
            match (detail, inbox) {
                (Some(detail), true) => Some(format!(
                    "{detail}; the harness gives it to the session (an idle one starts a turn) as its inbound setting allows, and it is recorded in_conversation once the session's transcript shows it"
                )),
                (detail, _) => detail,
            },
        ),
        // No other outcome decides a delivery. Only committed routing evidence
        // moves an unspent resume: a missing child or an empty queue does not
        // establish that it never ran.
        _ if record.held() => (
            ActOutcome::Prepared,
            Some(
                if prepared.channel == Some(Channel::Resume) {
                    "held for up to an hour: whether the session runs is not settled yet; its next tool result or prompt takes the message, or once it is settled the session is reached as by a new send"
                } else {
                    "held for up to an hour: whether the session runs is not settled yet; its next tool result or prompt takes the message, and it is not sent if the session has stopped"
                }
                .into(),
            ),
        ),
        _ => match record.route() {
            _ if mailed => (
                ActOutcome::Prepared,
                Some(
                    if act == Act::Answer {
                        "applies when the session next asks for the same tool and input"
                    } else {
                        "reaches the session at its next tool result or prompt"
                    }
                    .into(),
                ),
            ),
            Some(Channel::Resume) if routed(Channel::Resume) => (ActOutcome::Queued, None),
            Some(Channel::Protocol) if host_queued(&session) => (
                ActOutcome::Prepared,
                Some("waits for the running prompt; recorded when it is sent".into()),
            ),
            _ => (
                ActOutcome::Unknown,
                Some(
                    "accepted and handed toward the harness, but no outcome was recorded: the daemon stopped before the harness's answer was committed"
                        .into(),
                ),
            ),
        },
    };
    Ok(ActReport {
        act,
        session,
        delivery: record.id.clone(),
        channel,
        outcome,
        reason,
        cancellation,
        note: match note {
            // Every answer had a channel, so the record lacks it.
            Some(note) if act == Act::Answer && channel.is_none() => {
                Some(format!("its channel is not recorded; {note}"))
            }
            note => note,
        },
        request: match &prepared.control {
            Some(Control::Answer { request, .. }) => Some(request.clone()),
            _ => None,
        },
        role: role_of(&prepared.refs).filter(|_| act == Act::Start),
        briefed_from: None,
        at: None,
        stop_source: None,
        undo: undo.into(),
    })
}

/// The reply to a session's start, degraded (exit 5) when its first turn was
/// not confirmed.
pub(super) fn started(report: ActReport) -> Answer<ActReport> {
    if report.outcome == ActOutcome::Delivered {
        return Answer::ok(report);
    }
    let missing = format!(
        "the first turn of {} is {}",
        report.session,
        report.outcome.as_str()
    );
    Answer {
        outcome: command_surface::Outcome::Degraded {
            value: report,
            missing: vec![missing],
        },
        envelope: Default::default(),
    }
}
