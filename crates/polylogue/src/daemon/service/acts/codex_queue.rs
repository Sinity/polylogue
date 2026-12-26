//! Messages through a Codex thread's queue on the shared app-server.
use super::inbox::begin_inbox;
use super::observer::{register, transcript_offset};
use super::record::record_outcome;
use crate::daemon::service::{Daemon, Failure};
use crate::protocol::acts::NotSentReason;
use polylogue_model::authored::DeliveryFacts;
use polylogue_model::live::channel::Channel;
use polylogue_model::{DeliveryOutcome, SessionId};
use polylogue_reading::operation::Invocation;
use serde_json::{Value, json};

/// How long the Codex queue route waits for a turn to take what it queued.
pub(super) const QUEUE_TAKEN: std::time::Duration = std::time::Duration::from_secs(2);

/// Puts an accepted message in a Codex thread's queue on the shared
/// app-server (`thread/queue/add`, with the delivery ID as the client
/// message ID), for a loaded thread on a connection subscribed first
/// (`thread/resume`, which subscribes a connection to a thread's
/// notifications). A standalone Codex process is verified by its current
/// main Stop hook and observed only through the rollout.
/// A queued submission can still be edited or dropped, so it
/// stays `unknown`, as recorded before the submission. It is `delivered`
/// only when the app-server reports the user message item that carries this
/// delivery's client ID (a `userMessage` item whose `clientId` is the
/// delivery) starting on the thread. With no such report within a moment, or
/// a connection that closes while waiting, the reply is `unknown`; the
/// thread's rollout is then watched from its end before the submission, and
/// the user message item Codex completes there for this client ID moves the
/// delivery `in_conversation` whenever a turn takes it (true when that watch
/// is registered). A refusal is `not_sent`; an answer lost after the request
/// was written is `unknown`. Codex does not deduplicate client message IDs,
/// so nothing is submitted again for this delivery.
pub(super) fn codex_queue_send(
    d: &Daemon,
    invocation: &Invocation,
    session: &SessionId,
    delivery: &str,
    pack: &str,
) -> Result<bool, Failure> {
    use crate::live_events::{CodexConnection, CodexRefusal, WaitOutcome};
    let channel = Some(Channel::Inbox);
    let record = |outcome, detail| {
        record_outcome(
            d,
            invocation,
            delivery,
            DeliveryFacts::new(outcome, channel, detail),
        )
    };
    let not_sent = |message| {
        record_outcome(
            d,
            invocation,
            delivery,
            DeliveryFacts::not_sent(NotSentReason::Failed { message }, channel),
        )
        .map(|()| false)
    };
    let thread = session.native().as_str();
    let target = d
        .acts
        .codex_for_act()
        .and_then(|socket| CodexConnection::open_experimental(&socket))
        .and_then(|mut connection| {
            let (target, subscribed) = connection.queue_target(thread)?;
            Ok((connection, target, subscribed))
        });
    let (mut connection, target, subscribed) = match target {
        Ok(target) => target,
        Err(error) => {
            return not_sent(format!(
                "Codex's app-server could not be reached or subscribed to the thread: {error}"
            ));
        }
    };
    // The rollout's end before the submission: the item Codex completes
    // when a turn takes it lands after this.
    let pinned = target
        .pointer("/thread/path")
        .and_then(Value::as_str)
        .map(std::path::Path::new)
        .and_then(|path| transcript_offset(d, session, path));
    if !subscribed
        && (pinned.is_none()
            || d.callers.current_hook(session) != crate::hook::open_calls::HookPresence::IdleCodex
            || d.acts.is_hosted(session))
    {
        return not_sent("no idle standalone Codex process with an identifiable rollout".into());
    }
    begin_inbox(d, invocation, session, delivery, pinned.as_ref())?;
    invocation.check_parent_lifetime()?;
    let added = connection.call(
        "thread/queue/add",
        json!({
            "threadId": thread,
            "clientUserMessageId": delivery,
            "input": [{"type": "text", "text": pack, "text_elements": []}],
        }),
    );
    let watch = || {
        let Some(anchor) = pinned else { return false };
        register(
            d,
            session,
            Channel::Inbox,
            anchor,
            vec![delivery.to_owned()],
        );
        true
    };
    let submission = match added {
        Ok(answer) => answer
            .pointer("/queuedSubmission/id")
            .and_then(Value::as_str)
            .unwrap_or("unnamed")
            .to_owned(),
        Err(error)
            if error
                .get_ref()
                .is_some_and(|cause| cause.downcast_ref::<CodexRefusal>().is_some()) =>
        {
            return not_sent(error.to_string());
        }
        Err(error) => {
            let detail = format!("the thread queue's answer was lost: {error}");
            record(DeliveryOutcome::Unknown, detail)?;
            // The request may have made it through. Keep watching even
            // when this connection cannot acknowledge the submission.
            return Ok(watch());
        }
    };
    let watched = watch();
    if !subscribed {
        return Ok(watched);
    }
    let taken = |message: &Value| started_user_message(message, thread, delivery);
    let mut started = connection.take_pending().iter().any(taken);
    let until = std::time::Instant::now() + QUEUE_TAKEN;
    let never = crossbeam_channel::never();
    let mut closed = false;
    while !started {
        let left = until.saturating_duration_since(std::time::Instant::now());
        if left.is_zero() {
            break;
        }
        match connection.next(left, &never) {
            WaitOutcome::Arrived(message) => started = taken(&message),
            WaitOutcome::Closed => {
                closed = true;
                break;
            }
            _ => break,
        }
    }
    closed |= !started && !connection.is_running();
    if !started {
        if closed {
            record(
                DeliveryOutcome::Unknown,
                format!(
                    "queued on the thread by Codex's app-server as submission {submission}, whose connection closed before any turn took it; a queued submission can still be dropped"
                ),
            )?;
        }
        return Ok(watched);
    }
    record(
        DeliveryOutcome::Delivered,
        format!("a turn on the thread took submission {submission}"),
    )?;
    Ok(watched)
}

/// Whether `message` is the app-server reporting, on `thread`, the user
/// message item whose client ID is `delivery`: an `item/started` or
/// `item/completed` notification of that item, or a `turn/started` whose
/// items hold it. Any other notification, whatever text it carries, is not.
pub(super) fn started_user_message(message: &Value, thread: &str, delivery: &str) -> bool {
    let ours = |item: &Value| item["type"] == "userMessage" && item["clientId"] == delivery;
    let params = &message["params"];
    if params["threadId"] != thread {
        return false;
    }
    match message["method"].as_str() {
        Some("item/started" | "item/completed") => ours(&params["item"]),
        Some("turn/started") => params["turn"]["items"]
            .as_array()
            .is_some_and(|items| items.iter().any(ours)),
        _ => false,
    }
}
