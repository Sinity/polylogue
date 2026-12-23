//! What an act's delivery records: accepting it, the outcome its channel
//! reported, and the reply every act and every repeat of it derives from that
//! record.
use super::control::STANDING_NOTE;
use super::start::FirstTurn;
use crate::daemon::service::{Daemon, Failure, authored_preparation};
use crate::hosting::SendFailure;
use crate::protocol::acts::{ActOutcome, AnswerCancellation, DeliveredSession, NotSentReason};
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
    let Some(accepted) = d.writer().archive().accepted_delivery(request_id)? else {
        return Ok(None);
    };
    if accepted.request.authorship != invocation.authorship
        || !matches!(accepted.request.write, UserWrite::Deliver(_))
    {
        return Err(conflict(request_id));
    }
    accepted
        .delivery
        .filter(|record| record.prepared.event == event)
        .map(Some)
        .ok_or_else(|| conflict(request_id))
}

/// The record of a delivery this act has just accepted, read back with
/// the events its channel reported: what the reply is derived from.
pub(super) fn act_record(d: &Daemon, delivery: &str) -> Result<DeliveryRecord, Failure> {
    d.writer()
        .archive()
        .accepted_delivery(delivery)?
        .and_then(|accepted| accepted.delivery)
        .ok_or_else(|| Failure::internal(format!("the accepted act {delivery} has no record")))
}

/// The note a repeated request's reply carries beside its outcome's own.
pub(super) fn repeat_note(at: polylogue_model::Timestamp, note: Option<String>) -> Option<String> {
    let repeat = format!(
        "repeats the act this request ID accepted at {at}; nothing was sent again (a new request ID acts again)"
    );
    Some(match note {
        Some(note) => format!("{note}; {repeat}"),
        None => repeat,
    })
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

/// Where an act with no deciding event waits now, which says what its lack
/// of events means.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Waiting {
    /// In the session's mailbox until its hook claims it.
    Mailbox,
    /// In a hosted connection's queue behind the running prompt.
    HostQueue,
    /// Behind the session's running headless resume.
    Resume,
    /// Nowhere: it was handed toward its channel and the daemon stopped
    /// before the answer was committed.
    Nowhere,
}

/// Only committed routing evidence can transfer an unspent resume. A
/// missing child or empty queue does not establish that it never ran.
pub(super) fn waiting_now(d: &Daemon, record: &DeliveryRecord) -> Waiting {
    let session = record
        .prepared
        .recipient_id
        .as_deref()
        .and_then(|id| SessionId::parse(id).ok());
    match record.prepared.channel {
        Some(Channel::Hook) => Waiting::Mailbox,
        Some(Channel::Resume) => {
            let routed = |channel| {
                record.events.iter().any(|e| {
                    e.facts.outcome == DeliveryOutcome::Routed && e.facts.channel == Some(channel)
                })
            };
            if routed(Channel::Hook) {
                Waiting::Mailbox
            } else if routed(Channel::Resume) {
                Waiting::Resume
            } else {
                Waiting::Nowhere
            }
        }
        Some(Channel::Protocol)
            if session.is_some_and(|session| d.acts.host_queued(&session, &record.id)) =>
        {
            Waiting::HostQueue
        }
        _ => Waiting::Nowhere,
    }
}

/// What an act's record says came of it: the channel, the outcome and its
/// reason, cancellation or note. Every reply to an act, the first and any
/// repeat, is derived here from the one stored record.
pub(super) struct ActState {
    pub(super) channel: Option<Channel>,
    pub(super) outcome: ActOutcome,
    pub(super) reason: Option<NotSentReason>,
    pub(super) cancellation: Option<AnswerCancellation>,
    pub(super) note: Option<String>,
}

pub(super) fn act_state(record: &DeliveryRecord, waiting: Waiting) -> Result<ActState, Failure> {
    let events = &record.events;
    let deciding = record.deciding_event();
    let state = deciding.map(|event| event.facts.outcome);
    let detail = deciding.and_then(|event| event.facts.detail.clone());
    // The channel that last handed it over, else the one it was accepted
    // for; one still pending in the mailbox waits for the session's hook.
    let transferred = record.events.iter().any(|e| {
        e.facts.outcome == DeliveryOutcome::Routed && e.facts.channel == Some(Channel::Hook)
    });
    let channel = match (state, waiting) {
        _ if transferred => Some(Channel::Hook),
        (None, Waiting::Mailbox) => Some(Channel::Hook),
        _ => events
            .iter()
            .rev()
            .find_map(|event| event.facts.channel)
            .or(record.prepared.channel),
    };
    let resumed = channel == Some(Channel::Resume);
    let inbox = channel == Some(Channel::Inbox);
    let answer = matches!(record.prepared.control, Some(Control::Answer { .. }));
    let mut out = ActState {
        channel,
        outcome: ActOutcome::Unknown,
        reason: None,
        cancellation: None,
        note: None,
    };
    match state {
        Some(DeliveryOutcome::Delivered) if resumed => out.outcome = ActOutcome::Started,
        Some(DeliveryOutcome::Delivered) => out.outcome = ActOutcome::Delivered,
        Some(DeliveryOutcome::InConversation) => {
            out.outcome = ActOutcome::InConversation;
            out.note = inbox.then(|| {
                "written to the session's inbox; its transcript shows the turn the harness made of it".into()
            });
        }
        Some(DeliveryOutcome::Failed) => {
            out.outcome = if resumed {
                ActOutcome::Started
            } else {
                ActOutcome::Delivered
            };
            out.note = Some(format!(
                "the run it started then failed: {}",
                detail.unwrap_or_default()
            ));
        }
        Some(DeliveryOutcome::NotSent) => {
            match deciding.and_then(|event| event.facts.reason.clone()) {
                Some(NotSentReason::Cancelled { options }) => {
                    out.outcome = ActOutcome::Cancelled;
                    out.cancellation = Some(AnswerCancellation { options });
                }
                Some(reason) => {
                    out.outcome = ActOutcome::NotSent;
                    out.reason = Some(reason);
                }
                // Recorded before reasons were typed, with text that names
                // none exactly.
                None => {
                    out.outcome = ActOutcome::NotSent;
                    out.note = Some(match detail {
                        Some(detail) => {
                            format!("why it was not sent is not recorded; its note says: {detail}")
                        }
                        None => "why it was not sent is not recorded".into(),
                    });
                }
            }
        }
        Some(DeliveryOutcome::Unknown) => {
            out.note = match (detail, inbox) {
                (Some(detail), true) => Some(format!(
                    "{detail}; the harness gives it to the session (an idle one starts a turn) as its inbound setting allows, and it is recorded in_conversation once the session's transcript shows it"
                )),
                (detail, _) => detail,
            };
        }
        // `state` never answers `used`: no event decided it.
        None
        | Some(
            DeliveryOutcome::Used
            | DeliveryOutcome::Routed
            | DeliveryOutcome::Tracking
            | DeliveryOutcome::Closed
            | DeliveryOutcome::Progress,
        ) => match waiting {
            Waiting::Mailbox => {
                out.outcome = ActOutcome::Prepared;
                out.note = Some(
                    if answer {
                        STANDING_NOTE
                    } else {
                        "reaches the session at its next tool result or prompt"
                    }
                    .into(),
                );
            }
            Waiting::HostQueue => {
                out.outcome = ActOutcome::Prepared;
                out.note = Some("waits for the running prompt; recorded when it is sent".into());
            }
            Waiting::Resume => out.outcome = ActOutcome::Queued,
            Waiting::Nowhere => {
                out.note = Some(
                    "accepted and handed toward the harness, but no outcome was recorded: the daemon stopped before the harness's answer was committed"
                        .into(),
                );
            }
        },
    }
    Ok(out)
}

/// One recipient's row of a send, from its delivery's record.
pub(super) fn delivered_session(
    session: &SessionId,
    record: &DeliveryRecord,
    waiting: Waiting,
) -> Result<DeliveredSession, Failure> {
    let state = act_state(record, waiting)?;
    Ok(DeliveredSession {
        session: session.clone(),
        delivery: Some(record.id.clone()),
        channel: state.channel,
        outcome: state.outcome,
        reason: state.reason,
        note: state.note,
        started: None,
    })
}

/// What a first turn's reply lacks when its delivery is not confirmed.
pub(super) fn unconfirmed(first: &FirstTurn) -> Option<String> {
    (first.outcome != ActOutcome::Delivered).then(|| {
        format!(
            "the first turn of {} is {}",
            first.session,
            first.outcome.as_str()
        )
    })
}

/// A reply, degraded (exit 5) when what it reports was not confirmed.
pub(super) fn confirmed_or_degraded<T>(reply: T, missing: Option<String>) -> Answer<T> {
    match missing {
        None => Answer::ok(reply),
        Some(missing) => Answer {
            outcome: command_surface::Outcome::Degraded {
                value: reply,
                missing: vec![missing],
            },
            envelope: Default::default(),
        },
    }
}
