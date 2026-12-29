//! What a hook takes for its session, and what is closed when the session
//! stops before one does.
use super::observer::{Scope, observe, register, transcript_offset};
use super::record::{consume, now, worker};
use super::running::{index_current, running_apart_from_hosting};
use super::send::route_held;
use crate::daemon::handler::Call;
use crate::daemon::service::{Daemon, Failure};
use crate::hook::handed_over::TranscriptOffset;
use crate::protocol::acts::{
    Claim, ClaimedDeliveries, ClaimedDelivery, NotSentReason, Permission, PermissionDecision,
};
use command_surface::Answer;
use polylogue_model::SessionId;
use polylogue_model::live::channel::Channel;
use polylogue_model::live::channel::Running;
use polylogue_reading::operation::Invocation;
use polylogue_store::user_writes::{Mailbox, new_request_id};
use std::collections::BTreeMap;
use std::sync::mpsc;
use std::time::Duration;

pub(super) fn claim(
    call: &Call<'_>,
    arguments: Claim,
) -> Result<Answer<ClaimedDeliveries>, Failure> {
    let d = call.daemon;
    let session = &arguments.session;
    if arguments.observe_only {
        if let Some(done) = observe(d, now(d), Scope::Hook(session.clone())) {
            // A hook cannot hold the client past its observation window.
            // The observer owns delivery tracking even after that window.
            if let Err(mpsc::RecvTimeoutError::Disconnected) =
                done.recv_timeout(Duration::from_millis(500))
            {
                d.acts.mailbox_failed("observe hook", "observer stopped");
            }
        }
        return Ok(Answer::ok(ClaimedDeliveries {
            deliveries: vec![],
            settled: vec![],
        }));
    }
    let anchor = arguments
        .transcript
        .as_deref()
        .and_then(|path| transcript_offset(d, session, path));
    let action = Mailbox::Mail {
        anchor: anchor
            .as_ref()
            .map(TranscriptOffset::encode)
            .transpose()
            .map_err(Failure::io)?,
        unanswered: arguments.unanswered,
    };
    // Lower before the writer reads. A later message raises its own hint.
    crate::mailbox::lower(d.acts.mail(), session).map_err(Failure::io)?;
    let taken =
        consume(d, call.invocation, call.request_id, session, action).inspect_err(|error| {
            d.acts.mailbox_failed("claim mail", &error.message);
            // Re-arm failures are counted and retried by hand_to_hook.
            // The original claim failure belongs to the caller.
            d.acts.hand_to_hook(session).ok();
        })?;
    if let Some(anchor) = anchor
        && !taken.changed.is_empty()
    {
        register(d, session, Channel::Hook, anchor, taken.changed);
    }
    Ok(Answer::ok(ClaimedDeliveries {
        deliveries: taken
            .mail
            .into_iter()
            .map(|(id, text)| ClaimedDelivery { id, text })
            .collect(),
        settled: taken.settled,
    }))
}

pub(super) fn transfer(
    d: &Daemon,
    invocation: &Invocation,
    session: &SessionId,
    id: String,
) -> Result<(), Failure> {
    consume(
        d,
        invocation,
        &new_request_id(),
        session,
        Mailbox::Transfer { id },
    )?;
    d.acts.hand_to_hook(session).map_err(Failure::io)
}

/// Messages and notices still pending for sessions that stopped running
/// reach no hook: each is recorded `not_sent:session_<state>` (`ended`,
/// `stale`, or `missing` when the session has no live state) and the flag
/// lowered, once the index has caught up with the archive; until then their
/// flags are raised. Run by the live worker after each change, and at start
/// for every session with pending items (a resumed run queued when the
/// daemon stopped is among them).
/// `starting` reads every session with pending items and only raises their
/// flags: the index has not caught up at start, so nothing is closed and no
/// live state or catch-up counts are read, which would cost the archive's
/// size before the daemon serves. Otherwise only sessions whose flag is up
/// are looked at. Items already handed out are left to their hook or run.
pub(crate) fn finish_ended(d: &Daemon, now: i64, starting: bool) {
    if !starting && d.archive.write_hold().held() {
        return;
    }
    let invocation = worker(d, "mailbox");
    if let Err(error) = finish_pending(d, &invocation, now, starting) {
        d.acts
            .retry_mail
            .store(true, std::sync::atomic::Ordering::Relaxed);
        d.acts
            .mailbox_failed("settle pending deliveries", &error.message);
    }
    if !starting
        && let Some(done) = observe(d, now, Scope::Refresh)
        && let Err(error) = done.recv()
    {
        d.acts.mailbox_failed("refresh observation", error);
    }
}

pub(super) fn finish_pending(
    d: &Daemon,
    invocation: &Invocation,
    now: i64,
    starting: bool,
) -> Result<(), Failure> {
    let writes = d.writer();
    let archive = writes.archive();
    if starting {
        // Startup runs before new messages are taken. Only a committed queue entry
        // without a launch claim can switch routes.
        for (session, id) in archive.pending_mail(true, None)? {
            if let Ok(session) = SessionId::parse(&session)
                && let Err(error) = transfer(d, invocation, &session, id)
            {
                d.acts
                    .mailbox_failed("transfer queued resume", &error.message);
            }
        }
    }
    let hosted = d.acts.hosted_sessions();
    let flagged = crate::mailbox::flagged(d.acts.mail()).map_err(Failure::io)?;
    let refresh = starting
        || d.acts
            .retry_mail
            .swap(false, std::sync::atomic::Ordering::Relaxed);
    if !refresh && flagged.is_empty() && hosted.is_empty() {
        return Ok(());
    }
    let mut sessions = BTreeMap::<SessionId, Vec<String>>::new();
    let scope = (!refresh).then_some(flagged.as_slice());
    for id in &flagged {
        sessions.insert(id.clone(), vec![]);
    }
    for (session, id) in archive.pending_mail(false, scope)? {
        if let Ok(session) = SessionId::parse(&session) {
            sessions.entry(session).or_default().push(id);
        }
    }
    if starting {
        for (session, ids) in sessions {
            if !ids.is_empty() {
                // hand_to_hook records a failed flag and schedules another
                // pass. Keep restoring flags for the other pending sessions.
                d.acts.hand_to_hook(&session).ok();
            }
        }
        return Ok(());
    }
    // The state can settle between this and the look below. A message still
    // held is not closed then: the next pass gives it its route.
    let mut held = Vec::new();
    for (session, ids) in &mut sessions {
        ids.retain(|id| {
            let still = route_held(d, invocation, session, id, now).unwrap_or_else(|error| {
                d.acts
                    .mailbox_failed("route a held message", &error.message);
                true
            });
            if still {
                held.push(session.clone());
            }
            !still
        });
    }
    for session in held {
        d.acts.hand_to_hook(&session).ok();
    }
    let stopped = {
        let reader = d.reads.reader()?;
        let current = index_current(&reader);
        for session in hosted {
            let state = match reader.live_state(&session.to_string(), now) {
                Ok(state) => state,
                Err(error) => {
                    d.acts
                        .mailbox_failed(&format!("read live state for {session}"), error);
                    continue;
                }
            };
            if state.as_ref().is_some_and(|s| {
                s.stopped() && s.view.state == polylogue_model::live::LiveState::Ended
            }) && matches!(
                running_apart_from_hosting(d, &session, state.as_ref(), &current).running,
                Running::Stopped
            ) {
                d.acts.release_host(&session);
            }
        }
        let mut stopped = Vec::new();
        for (id, pending) in sessions {
            let session = id.to_string();
            // A session the caught-up index does not know is missing; one it
            // knows ends only by `stopped`; neither while it runs by its live
            // harness record or its hosted connection.
            let ended = if !d.acts.is_hosted(&id) {
                let state = match reader.live_state(&session, now) {
                    Ok(state) => state,
                    Err(error) => {
                        d.acts
                            .mailbox_failed(&format!("read live state for {session}"), error);
                        continue;
                    }
                };
                if state
                    .as_ref()
                    .is_none_or(polylogue_store::LiveSession::stopped)
                {
                    match running_apart_from_hosting(d, &id, state.as_ref(), &current).running {
                        Running::Absent if !d.acts.is_hosted(&id) => Some(None),
                        Running::Stopped if !d.acts.is_hosted(&id) => {
                            Some(state.map(|state| state.view.state))
                        }
                        _ => None,
                    }
                } else {
                    None
                }
            } else {
                None
            };
            match ended {
                Some(state) => stopped.push((id, state, pending)),
                None => {
                    if !pending.is_empty() {
                        // A failed hint is retried by hand_to_hook. Continue
                        // settling the other sessions in this snapshot.
                        d.acts.hand_to_hook(&id).ok();
                    }
                }
            }
        }
        stopped
    };
    for (session, state, expected) in stopped {
        let reason = state.map_or(NotSentReason::SessionMissing, |state| {
            NotSentReason::SessionNotLive { state }
        });
        // Clear before the transaction, then re-arm any message queued outside
        // this snapshot, including one just before the clear.
        crate::mailbox::lower(d.acts.mail(), &session).map_err(Failure::io)?;
        let closed = consume(
            d,
            invocation,
            &new_request_id(),
            &session,
            Mailbox::Close { expected, reason },
        )
        .inspect_err(|_| {
            // Preserve the close failure. hand_to_hook handles flag retries.
            d.acts.hand_to_hook(&session).ok();
        })?;
        if closed.still_pending {
            // A failed flag is counted and retried independently of the
            // remaining closes in this batch.
            d.acts.hand_to_hook(&session).ok();
        }
    }
    Ok(())
}

/// The synchronous permission hook asks for a decision: a standing answer
/// for the same tool and input. The hook records delivery after writing it.
pub(super) fn permission(
    call: &Call<'_>,
    a: Permission,
) -> Result<Answer<PermissionDecision>, Failure> {
    if a.session.origin().as_str() != crate::hook::Harness::ClaudeCode.origin() || a.tool.is_empty()
    {
        return Err(Failure::bad_value(
            "expected a Claude Code permission request",
        ));
    }
    let taken = consume(
        call.daemon,
        call.invocation,
        call.request_id,
        &a.session,
        Mailbox::Standing {
            tool: a.tool,
            input: a.input,
        },
    )?;
    let Some((id, approve, text)) = taken.permission else {
        return Ok(Answer::ok(PermissionDecision {
            decision: None,
            text: None,
            delivery: None,
        }));
    };
    Ok(Answer::ok(PermissionDecision {
        decision: Some(if approve { "approve" } else { "deny" }.to_owned()),
        text,
        delivery: Some(id),
    }))
}
