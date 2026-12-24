//! Messages through a Claude Code session's own inbox, which acknowledges
//! nothing: the transcript shows what arrived.
use super::observer::{Scope, observe, register, transcript_offset};
use super::record::{consume, now, record_outcome};
use crate::daemon::service::{Daemon, Failure};
use crate::hook::handed_over::TranscriptOffset;
use crate::protocol::acts::NotSentReason;
use polylogue_model::authored::DeliveryFacts;
use polylogue_model::live::channel::Channel;
use polylogue_model::{DeliveryOutcome, SessionId};
use polylogue_reading::operation::Invocation;
use polylogue_store::user_writes::{Mailbox, new_request_id};
use std::sync::mpsc;
use std::time::Duration;

/// Only a verified peer may receive the message. An inbox acknowledges
/// nothing. The caller waits for independent transcript evidence.
pub(super) fn inbox_send(
    d: &Daemon,
    invocation: &Invocation,
    session: &SessionId,
    delivery: &str,
    pack: &str,
) -> Result<bool, Failure> {
    let channel = Some(Channel::Inbox);
    let not_sent = |message: String| -> Result<bool, Failure> {
        record_outcome(
            d,
            invocation,
            delivery,
            DeliveryFacts::not_sent(NotSentReason::Failed { message }, channel),
        )?;
        Ok(false)
    };
    let Some(inbox) = crate::inbox::find(&d.acts.claude_sessions(), session, &d.acts.inbox_host())
    else {
        return not_sent("the session's inbox is gone".into());
    };
    let mut pinned = None;
    let begin = || {
        pinned = inbox
            .transcript
            .as_deref()
            .and_then(|path| transcript_offset(d, session, path));
        begin_inbox(d, invocation, session, delivery, pinned.as_ref())?;
        invocation.check_parent_lifetime()?;
        Ok(())
    };
    match crate::inbox::send(
        &inbox,
        &d.acts.claude_sessions(),
        session,
        &d.acts.inbox_host(),
        pack,
        begin,
    ) {
        Err(crate::inbox::SendError::Unclaimed(error)) => return Err(error),
        Err(crate::inbox::SendError::NotSent(message)) => return not_sent(message),
        Err(crate::inbox::SendError::Unknown(message)) => record_outcome(
            d,
            invocation,
            delivery,
            DeliveryFacts::new(DeliveryOutcome::Unknown, channel, message),
        )?,
        Ok(()) => {}
    }
    if let Some(anchor) = pinned {
        register(
            d,
            session,
            Channel::Inbox,
            anchor,
            vec![delivery.to_owned()],
        );
        return Ok(true);
    }
    Ok(false)
}

/// Records that the message is about to be written to an inbox, and where the
/// recipient's transcript ended by then. The write may arrive from here on.
pub(super) fn begin_inbox(
    d: &Daemon,
    invocation: &Invocation,
    session: &SessionId,
    delivery: &str,
    anchor: Option<&TranscriptOffset>,
) -> Result<(), Failure> {
    let begin = Mailbox::BeginInbox {
        id: delivery.to_owned(),
        anchor: anchor
            .map(TranscriptOffset::encode)
            .transpose()
            .map_err(Failure::io)?,
    };
    consume(d, invocation, &new_request_id(), session, begin).map(drop)
}

/// Ask the single observer to advance. Only a committed confirmation
/// removes a delivery from the wait. The observer continues after timeout.
pub(super) fn await_inbox_seen(
    d: &Daemon,
    invocation: &Invocation,
    mut watches: Vec<(SessionId, String)>,
) -> Vec<String> {
    let wait = d.acts.inbox_seen_wait();
    let start = std::time::Instant::now();
    let mut until = start + wait;
    // Leave the reply time to go out before the caller's own deadline.
    if let Some(deadline) = invocation
        .parent_lifetime()
        .and_then(|parent| parent.deadline())
    {
        until = until.min(
            deadline
                .checked_sub(std::time::Duration::from_millis(250))
                .unwrap_or(start),
        );
    }
    while !watches.is_empty() && invocation.check_parent_lifetime().is_ok() {
        let remaining = until.saturating_duration_since(std::time::Instant::now());
        if remaining.is_zero() {
            break;
        }
        let Some(reply) = observe(d, now(d), Scope::Inbox(watches.clone())) else {
            break;
        };
        loop {
            let remaining = until.saturating_duration_since(std::time::Instant::now());
            if remaining.is_zero() || invocation.check_parent_lifetime().is_err() {
                return watches.into_iter().map(|(_, id)| id).collect();
            }
            match reply.recv_timeout(remaining.min(Duration::from_millis(50))) {
                Ok(pending) => {
                    watches = pending;
                    break;
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return watches.into_iter().map(|(_, id)| id).collect();
                }
            }
        }
        if !watches.is_empty() {
            std::thread::sleep(
                until
                    .saturating_duration_since(std::time::Instant::now())
                    .min(Duration::from_millis(50)),
            );
        }
    }
    watches.into_iter().map(|(_, id)| id).collect()
}
