//! Sending a message: accepted and recorded per recipient before any channel
//! takes it.
use super::codex_queue::codex_queue_send;
use super::hosted::{check_hosted_send, protocol_send};
use super::inbox::{await_inbox_seen, inbox_send};
use super::recipients::{
    Recipients, Role, address, annotation_reference, caller_session, recipients,
    recorded_recipients, role_cwd, role_of, role_reference, role_text,
};
use super::record::{
    Waiting, accepted_act, act_record, author, conflict, delivered_session, now, record_outcome,
    refused, repeat_note, waiting_now,
};
use super::resume::resume_send;
use super::running::{may_wake, refuse_wake, session_state};
use super::start::{FirstTurn, NewSession, first_turn_of, start_session};
use crate::daemon::service::{Daemon, Failure, error};
use crate::protocol::acts::{DeliveredSession, NotSentReason, SendReply};
use command_surface::Answer;
use polylogue_model::authored::DeliveryFacts;
use polylogue_model::live::channel::{Channel, SessionAct, channel};
use polylogue_model::user::{Delivery, UserWrite};
use polylogue_model::{DeliveryEvent, DeliverySender, Reason, SessionId};
use polylogue_reading::operation::Invocation;
use serde_json::json;

/// Repeats only the receipt. The record already chose the recipient and
/// channel, even if the current connection or live state has changed.
pub(super) fn previous_send(
    d: &Daemon,
    invocation: &Invocation,
    delivery: &str,
    session: &SessionId,
) -> Result<Option<DeliveredSession>, Failure> {
    let Some(record) = accepted_act(d, invocation, delivery, DeliveryEvent::Message)? else {
        return Ok(None);
    };
    let mut row = delivered_session(session, &record, waiting_now(d, &record))?;
    row.note = repeat_note(record.at, row.note);
    Ok(Some(row))
}

/// How the recipient reaches the sender with a reply. A subagent is
/// addressed by no channel on its own, so a message a subagent wrote names
/// its parent, the session whose process runs it, as where a reply goes;
/// with no parent known, the note on the message is the reply.
pub(super) fn reply_line(invocation: &Invocation) -> String {
    use polylogue_model::Author;
    let send = "with a `send` step (tool `polylogue_act`)";
    match (&invocation.authorship.author, invocation.process_session()) {
        (Author::Agent(Some(_)), Some(parent)) => {
            format!("Sent by a subagent of {parent}; reply to {parent} {send}.")
        }
        (Author::Agent(Some(session)), None)
            if session.origin().as_str() == crate::hook::Harness::ClaudeCode.origin()
                && session.native().as_str().starts_with("agent-") =>
        {
            "Sent by a subagent, which a send cannot reach; reply with the note.".into()
        }
        _ => format!("Reach the sender {send}."),
    }
}

/// The message pack: the text, what it is about, how to answer, and the
/// delivery reference.
pub(super) fn message_text(
    delivery: &str,
    message: &str,
    author: &str,
    reply: &str,
    text: &str,
    about: Option<&str>,
) -> String {
    let family = annotation_reference(message);
    let first = polylogue_model::Reference::Annotation(polylogue_model::RevisionReference::exact(
        message.into(),
        message.into(),
    ));
    let mut pack = format!(
        "{}\n{text}\n",
        polylogue_model::delivery::message_header(author, delivery, &family)
    );
    if let Some(about) = about {
        pack.push_str(&format!("About: {about}\n"));
    }
    let arguments = json!({
        "selection": first.to_string(),
        "steps": [{"verb":"note", "as":"finding", "text":"Your answer", "replies_to":[first.to_string()]}]
    });
    pack.push_str(&format!(
        "To record a reply, use `polylogue_write` with operation `rows` and replace the answer text in `{arguments}`. {reply}"
    ));
    pack
}

/// Sends `text` to whom `target` names. The act is accepted before anything
/// reaches a harness: the recipients are resolved and recorded with the text
/// (the message annotation, then one delivery per recipient, refused and
/// missing recipients included), so a repeat of the request ID repeats each
/// recipient's record and reaches no one.
#[allow(clippy::too_many_arguments)]
pub(crate) fn send(
    d: &Daemon,
    invocation: &Invocation,
    request_id: &str,
    target: &str,
    text: &str,
    live: bool,
    about: Option<String>,
    hosted_before: Option<polylogue_model::Timestamp>,
) -> Result<Answer<SendReply>, Failure> {
    if text.trim().is_empty() {
        return Err(Reason::MessageNeedsText {}.into());
    }
    let _act: crate::live_acts::ActLock<'_> = d.acts.act_lock(request_id);
    // A role address is decided, and any instance it starts launched, one
    // send at a time: a send arriving during a launch then finds it.
    let _role: Option<crate::live_acts::ActLock<'_>> = address(target)
        .strip_prefix("role:")
        .map(|name| d.acts.act_lock(&format!("\0role:{name}")));
    let now = now(d);
    let author_name = invocation.authorship.author.to_string();
    // An accepted request repeats what it did: the role instance it started,
    // or the sessions its message went to. Resolving the address again could
    // now name someone else.
    if let Some(first) = accepted_act(d, invocation, request_id, DeliveryEvent::FirstTurn)? {
        let role = role_of(&first.prepared.refs).ok_or_else(|| conflict(request_id))?;
        return Ok(Answer::ok(new_instance_reply(
            first_turn_of(&first, true)?,
            request_id,
            &role,
        )));
    }
    let sessions = match recorded_recipients(d, invocation, request_id)? {
        Some(sessions) => sessions,
        None => match recipients(d, invocation, target, now, hosted_before.is_some())? {
            Recipients::Sessions(mut sessions) => {
                if let Some(me) = caller_session(invocation) {
                    if sessions.len() == 1 && sessions[0] == *me {
                        return Ok(error(
                            polylogue_model::Code::Refused,
                            "the sender is never its own recipient",
                        ));
                    }
                    sessions.retain(|session| session != me);
                }
                sessions
            }
            Recipients::NewInstance(role) => {
                return message_new_instance(
                    d,
                    invocation,
                    request_id,
                    &role,
                    text,
                    about.as_deref(),
                );
            }
        },
    };
    if sessions.is_empty() {
        return Ok(error(
            polylogue_model::Code::NotFound,
            "the address names no session",
        ));
    }
    let subject = about
        .as_deref()
        .map(polylogue_model::Reference::parse)
        .transpose()
        .map_err(Failure::bad_value)?;
    let annotation = polylogue_model::annotation::NewAnnotation {
        kind: polylogue_model::annotation::AnnotationKind::Message,
        key: None,
        value: Some(json!(polylogue_model::annotation::values::SentMessage {
            text: text.to_owned(),
            subject,
            reply_to: None,
            hosted_before,
        })),
        valid_until: None,
        links: sessions
            .iter()
            .map(|s| polylogue_model::annotation::NewAnnotationLink {
                role: polylogue_model::annotation::LinkRole::About,
                reference: polylogue_model::Reference::Session(s.clone()),
            })
            .collect(),
    };
    let message = author(
        d,
        invocation,
        format!("{request_id}-message"),
        UserWrite::Assert {
            annotations: vec![annotation],
        },
    )?;
    // Each recipient's row is derived from its record once every channel
    // has reported, by the code a repeat of the request uses.
    let mut rows: Vec<Result<DeliveredSession, (String, Waiting)>> = Vec::new();
    let mut watches = Vec::new();
    for (n, session) in sessions.iter().enumerate() {
        let delivery = format!("{request_id}-{n}");
        if message.repeat
            && let Some(previous) = previous_send(d, invocation, &delivery, session)?
        {
            rows.push(Ok(previous));
            continue;
        }
        let pack = message_text(
            &delivery,
            &message.id,
            &author_name,
            &reply_line(invocation),
            text,
            about.as_deref(),
        );
        let reach = session_state(d, session, now)?;
        // The channel the act takes, or why none does: decided, and
        // recorded with the delivery, before anything is attempted.
        let chosen = match (hosted_before, &reach) {
            (Some(before), reach) => {
                check_hosted_send(d, session, reach.as_ref(), before).map(|()| Channel::Protocol)
            }
            (None, None) => Err(NotSentReason::SessionMissing),
            (None, Some(reach)) => match channel(
                SessionAct::Send { live },
                reach.state,
                &reach.probe(&d.acts, session),
            ) {
                // Waking an idle session or resuming an ended one is the
                // wake rule's.
                Ok(Channel::Inbox | Channel::Resume) if may_wake(invocation).is_err() => {
                    Err(NotSentReason::Unsupported {
                        message: may_wake(invocation).err().unwrap_or_default(),
                    })
                }
                Ok(chosen) => Ok(chosen),
                Err(refusal) => Err(refused(&refusal, reach.state)),
            },
        };
        let direct =
            hosted_before.is_some() || matches!(chosen, Ok(Channel::Protocol | Channel::Inbox));
        let prepared = author(
            d,
            invocation,
            delivery.clone(),
            UserWrite::Deliver(Delivery {
                recipient_kind: "session".into(),
                recipient_id: Some(session.to_string()),
                sender: if direct {
                    DeliverySender::Act
                } else {
                    DeliverySender::Send
                },
                event: DeliveryEvent::Message,
                cwd: reach.as_ref().and_then(|reach| reach.cwd.clone()),
                text: pack.clone(),
                refs: vec![annotation_reference(&message.id)],
                left_out: Vec::new(),
                read_position: None,
                channel: chosen.as_ref().ok().copied(),
                control: None,
                chat: None,
            }),
        )?;
        if prepared.repeat {
            let previous = previous_send(d, invocation, &delivery, session)?
                .ok_or_else(|| Failure::internal("the repeated send has no delivery record"))?;
            rows.push(Ok(previous));
            continue;
        }
        let not_sent = |reason: NotSentReason, channel: Option<Channel>| {
            record_outcome(
                d,
                invocation,
                &delivery,
                DeliveryFacts::not_sent(reason, channel),
            )
            .map(|()| Waiting::Nowhere)
        };
        let waiting = match chosen {
            Err(reason) => not_sent(reason, None)?,
            Ok(Channel::Browser) => {
                return Err(Failure::internal(
                    "a message to a session never goes through the browser extension",
                ));
            }
            Ok(Channel::Hook) => {
                d.acts.hand_to_hook(session).map_err(Failure::io)?;
                Waiting::Mailbox
            }
            Ok(Channel::Resume) => resume_send(d, invocation, session, &delivery, &pack)?,
            Ok(Channel::Protocol) => {
                protocol_send(d, invocation, session, &delivery, &pack, hosted_before)?
            }
            Ok(Channel::Inbox) if session.origin().as_str() == "codex" => {
                if codex_queue_send(d, invocation, session, &delivery, &pack)? {
                    watches.push((session.clone(), delivery.clone()));
                }
                Waiting::Nowhere
            }
            Ok(Channel::Inbox) => {
                if inbox_send(d, invocation, session, &delivery, &pack)? {
                    watches.push((session.clone(), delivery.clone()));
                }
                Waiting::Nowhere
            }
        };
        rows.push(Err((delivery, waiting)));
    }
    let unseen = await_inbox_seen(d, invocation, watches);
    let wait = d.acts.inbox_seen_wait();
    let deliveries = rows
        .into_iter()
        .zip(&sessions)
        .map(|(row, session)| {
            let (delivery, waiting) = match row {
                Ok(previous) => return Ok(previous),
                Err(fresh) => fresh,
            };
            let mut row = delivered_session(session, &act_record(d, &delivery)?, waiting)?;
            if unseen.contains(&delivery)
                && let Some(note) = &mut row.note
            {
                note.push_str(&format!(
                    "; not shown within {:.1} s of the write",
                    wait.as_secs_f64()
                ));
            }
            Ok(row)
        })
        .collect::<Result<_, Failure>>()?;
    Ok(Answer::ok(SendReply {
        message: Some(message.id),
        deliveries,
        undo: "none: a sent message cannot be taken back".into(),
    }))
}

/// The first turn's message text for a new role instance, which has no message
/// annotation to answer: the reply goes as a note replying to the
/// delivery, or as a message to the sender.
pub(super) fn new_instance_message_text(
    delivery: &str,
    author: &str,
    reply: &str,
    text: &str,
    about: Option<&str>,
) -> String {
    let mut pack = format!(
        "{}\n{text}\n",
        polylogue_model::delivery::first_turn_message_header(author)
    );
    if let Some(about) = about {
        pack.push_str(&format!("About: {about}\n"));
    }
    pack.push_str(&format!(
        "To record a reply, include `\"replies_to\":[\"delivery:{delivery}\"]` in the `note` step of `polylogue_write`. {reply}"
    ));
    pack
}

/// A message to a role with no running instance starts one, in the directory
/// its latest instance ran in, with the message as its first turn.
pub(super) fn message_new_instance(
    d: &Daemon,
    invocation: &Invocation,
    request_id: &str,
    role: &Role,
    text: &str,
    about: Option<&str>,
) -> Result<Answer<SendReply>, Failure> {
    refuse_wake(invocation)?;
    let Some(cwd) = role_cwd(d, &role.name)? else {
        return Ok(error(
            polylogue_model::Code::Refused,
            format!(
                "no_live_instance: the role {} has no running session and none ran before to take a directory from; start one with `polylogue start --role {} --cwd DIR TEXT`",
                role.name, role.name
            ),
        ));
    };
    let author_name = invocation.authorship.author.to_string();
    let pack = new_instance_message_text(
        request_id,
        &author_name,
        &reply_line(invocation),
        text,
        about,
    );
    let first = match start_session(
        d,
        invocation,
        NewSession {
            request_id,
            harness: &role.harness,
            cwd: &cwd,
            text: role_text(role, &pack),
            refs: vec![
                role_reference(&role.name),
                annotation_reference(&role.annotation),
            ],
        },
    )? {
        Ok(first) => first,
        Err(refused) => return Ok(refused.answer()),
    };
    Ok(Answer::ok(new_instance_reply(
        first, request_id, &role.name,
    )))
}

/// The reply to a message that started a role's instance.
pub(super) fn new_instance_reply(first: FirstTurn, request_id: &str, role: &str) -> SendReply {
    SendReply {
        message: None,
        deliveries: vec![DeliveredSession {
            session: first.session,
            delivery: Some(request_id.to_owned()),
            channel: Some(Channel::Protocol),
            outcome: first.outcome,
            reason: None,
            note: first.note,
            started: Some(role.to_owned()),
        }],
        undo: "none: a sent message cannot be taken back".into(),
    }
}
