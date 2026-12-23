//! Messages over a control connection Polylogue holds, and what connecting
//! to surviving hosts at start settles.
use super::record::{Waiting, hosted_facts, now, record_outcome, report_outcome, worker};
use super::running::{Reach, session_state};
use crate::daemon::service::{Daemon, Failure};
use crate::hosting::SendFailure;
use crate::protocol::acts::NotSentReason;
use polylogue_model::authored::DeliveryFacts;
use polylogue_model::live::channel::Channel;
use polylogue_model::{DeliveryEvent, DeliveryOutcome, DeliverySender, SessionId};
use polylogue_reading::operation::Invocation;

pub(crate) fn check_hosted_send(
    d: &Daemon,
    session: &SessionId,
    reach: Option<&Reach>,
    before: polylogue_model::Timestamp,
) -> Result<(), NotSentReason> {
    check_send_deadline(d, before).map_err(|error| NotSentReason::Failed {
        message: error.to_string(),
    })?;
    let reach = reach.ok_or(NotSentReason::SessionMissing)?;
    if !reach.settled || reach.state == polylogue_model::live::LiveState::Unknown {
        return Err(NotSentReason::SessionUnsettled);
    }
    if !reach.state.active() {
        return Err(NotSentReason::SessionNotLive { state: reach.state });
    }
    if reach.subagent || !d.acts.is_hosted(session) {
        return Err(NotSentReason::Unsupported {
            message: "an exact, reachable hosted session is required".into(),
        });
    }
    Ok(())
}

pub(super) fn check_send_deadline(
    d: &Daemon,
    before: polylogue_model::Timestamp,
) -> std::io::Result<()> {
    if d.config.requests.now() >= before {
        return Err(std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            "hosted send deadline expired",
        ));
    }
    Ok(())
}

/// Submits a new hosted message and records the result before confirming
/// a direct submission. On loss of the connection after writing began,
/// the prepared record still prevents a retry from submitting it again.
/// Answers where the message waits when the connection queued it.
pub(super) fn protocol_send(
    d: &Daemon,
    invocation: &Invocation,
    session: &SessionId,
    delivery: &str,
    pack: &str,
    hosted_before: Option<polylogue_model::Timestamp>,
) -> Result<Waiting, Failure> {
    let channel = Some(Channel::Protocol);
    let check = |before| {
        invocation
            .check_parent_lifetime()
            .map_err(std::io::Error::other)?;
        check_send_deadline(d, before)
    };
    if let Some(before) = hosted_before {
        let eligible = check(before)
            .map_err(Failure::io)
            .and_then(|()| session_state(d, session, now(d)))
            .map_err(|failure| NotSentReason::Failed {
                message: failure.error.message,
            })
            .and_then(|reach| check_hosted_send(d, session, reach.as_ref(), before));
        // The delivery is already accepted, but no transport has taken
        // it. Even a cancelled eligibility read has a known outcome.
        if let Err(reason) = eligible {
            record_outcome(
                d,
                invocation,
                delivery,
                DeliveryFacts::not_sent(reason, channel),
            )?;
            return Ok(Waiting::Nowhere);
        }
    }
    let before_submit = hosted_before.map(|before| move || check(before));
    let check = before_submit
        .as_ref()
        .map(|check| check as &crate::hosting::BeforeSend<'_>);
    let sent = match d
        .acts
        .host_send(session, pack, delivery, hosted_before.zip(check))
    {
        Ok(false) => return Ok(Waiting::HostQueue),
        sent => sent.map(|_| ()),
    };
    let facts = hosted_facts(sent, "sent over the hosted connection", "submission");
    record_outcome(d, invocation, delivery, facts)?;
    Ok(Waiting::Nowhere)
}

/// Settles what the hosted sessions connected again at start can tell:
/// prompts their hosts still run are recorded `delivered`; a session whose
/// start was never accepted (the daemon stopped between creating it and
/// recording its first turn) is ended; a first turn accepted but never
/// given to the harness is recorded `not_sent` and its session ended. A
/// first turn the host was given with no outcome recorded stays `unknown`:
/// the host cannot say whether the harness took it, and only the
/// session's transcript can.
pub(in crate::daemon::service) fn recover_host_submissions(d: &Daemon) {
    let invocation = worker(d, "hosted");
    for reattached in d.acts.reattach() {
        for delivery in &reattached.accepted {
            if let Err(error) =
                recover_host_submission(d, &invocation, &reattached.session, delivery)
            {
                d.acts.delivery_write_failed(delivery, &error.message);
            }
        }
        if let Some(start) = &reattached.start_request
            && let Err(error) = settle_start(d, &invocation, &reattached, start)
        {
            d.acts.delivery_write_failed(start, &error.message);
        }
    }
}

pub(super) fn settle_start(
    d: &Daemon,
    invocation: &Invocation,
    reattached: &crate::live_acts::Reattached,
    start: &str,
) -> Result<(), Failure> {
    let session = &reattached.session;
    let Some(accepted) = d.writer().archive().accepted_delivery(start)? else {
        if reattached.submitted.is_some_and(|count| count > 0) {
            return Err(Failure::internal(format!(
                "the host for {session} has submitted work without a matching start"
            )));
        }
        d.acts.abandon_host(session);
        polylogue_store::log!(
            warning,
            "ended hosted session {session}: its start {start} was never accepted, so it never got a turn"
        );
        return Ok(());
    };
    let unresolved = accepted
        .delivery
        .is_some_and(|record| record.outcome().is_none());
    if unresolved
        && !reattached.accepted.iter().any(|id| id == start)
        && reattached.submitted == Some(0)
    {
        record_outcome(
            d,
            invocation,
            start,
            DeliveryFacts::not_sent(
                NotSentReason::Failed {
                    message: "the daemon stopped before the first turn was given to the harness"
                        .into(),
                },
                Some(Channel::Protocol),
            ),
        )?;
        d.acts.abandon_host(session);
        polylogue_store::log!(
            warning,
            "ended hosted session {session}: its first turn {start} was accepted but never given to the harness"
        );
    }
    Ok(())
}

pub(super) fn recover_host_submission(
    d: &Daemon,
    invocation: &Invocation,
    session: &SessionId,
    delivery: &str,
) -> Result<(), Failure> {
    let Some(prepared) = d
        .writer()
        .archive()
        .accepted_delivery(delivery)?
        .and_then(|accepted| accepted.delivery)
    else {
        return Ok(());
    };
    if prepared.prepared.sender == DeliverySender::Act
        && prepared.prepared.channel == Some(Channel::Protocol)
        && matches!(
            prepared.prepared.event,
            DeliveryEvent::Message | DeliveryEvent::FirstTurn
        )
        && prepared.prepared.recipient_id.as_deref() == Some(session.to_string().as_str())
        // The host's record is the acknowledgement an unconfirmed
        // submission lacked.
        && matches!(
            prepared.outcome(),
            None | Some(DeliveryOutcome::Unknown)
        )
    {
        record_outcome(
            d,
            invocation,
            delivery,
            DeliveryFacts::new(
                DeliveryOutcome::Delivered,
                Some(Channel::Protocol),
                "the reattached host identified the accepted delivery",
            ),
        )?;
    }
    Ok(())
}

/// Records what happened to a message that waited for a hosted session's
/// running prompt.
pub(super) fn record_sent(d: &Daemon, delivery: &str, sent: Result<(), SendFailure>) {
    let facts = hosted_facts(
        sent,
        "sent over the hosted connection after the running prompt",
        "submission",
    );
    report_outcome(d, &worker(d, "hosted"), delivery, facts);
}
