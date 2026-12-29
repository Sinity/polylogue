//! Sending a message: accepted and recorded per recipient before any channel
//! takes it.
use super::codex_queue::codex_queue_send;
use super::hosted::{check_hosted_send, protocol_send};
use super::inbox::{await_inbox_seen, inbox_send};
use super::recipients::{
    Recipients, Role, address, annotation_reference, caller_session, recipients, role_cwd,
    role_reference, role_text,
};
use super::record::{
    accepted_act, accepted_send, act_report, author, consume, now, record_outcome, refused,
};
use super::resume::resume_send;
use super::running::{may_wake, refuse_wake, session_state};
use super::start::{NewSession, start_session};
use crate::daemon::service::{Daemon, Failure, error};
use crate::protocol::acts::{ActReport, NotSentReason, SendReply};
use command_surface::Answer;
use polylogue_model::annotation::values::SentMessage;
use polylogue_model::annotation::{AnnotationKind, LinkRole, NewAnnotation, NewAnnotationLink};
use polylogue_model::authored::{DeliveryFacts, DeliveryRecord};
use polylogue_model::live::channel::{Channel, RefusalReason, SessionAct, channel};
use polylogue_model::user::{Delivery, UserWrite};
use polylogue_model::{
    DeliveryEvent, DeliveryOutcome, DeliverySender, Reason, Reference, SessionId,
};
use polylogue_reading::operation::Invocation;
use polylogue_store::user_writes::{Mailbox, new_request_id};
use serde_json::json;

/// What a message says and how far it may go to arrive.
pub(crate) struct Message<'a> {
    pub text: &'a str,
    pub about: Option<&'a str>,
    /// Refuse an ended session rather than resume it.
    pub live: bool,
    /// Only a hosted session takes it, and only before this time.
    pub hosted_before: Option<polylogue_model::Timestamp>,
}

/// The channel a message to `session` takes now, or why none does, with the
/// session's directory. A send records it before anything is attempted.
pub(crate) fn send_channel(
    d: &Daemon,
    invocation: &Invocation,
    session: &SessionId,
    live: bool,
    hosted_before: Option<polylogue_model::Timestamp>,
) -> Result<(Option<String>, Result<Channel, NotSentReason>), Failure> {
    let reach = session_state(d, session, now(d))?;
    let chosen = match hosted_before {
        Some(before) => check_hosted_send(d, session, &reach, before).map(|()| Channel::Protocol),
        None => match channel(
            SessionAct::Send { live },
            reach.state,
            &reach.probe(&d.acts, session),
        ) {
            // Waking an idle session or resuming an ended one is the wake
            // rule's.
            Ok(chosen @ (Channel::Inbox | Channel::Resume)) => may_wake(invocation)
                .map(|()| chosen)
                .map_err(|message| NotSentReason::Unsupported { message }),
            Ok(chosen) => Ok(chosen),
            Err(refusal) => Err(refused(&refusal, reach.state)),
        },
    };
    Ok((reach.cwd, chosen))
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

/// Sends a message to whom `targets` name: sessions, or one address. The act
/// is accepted before anything reaches a harness: one request records the
/// message, its recipients and each one's channel, so a repeat of the
/// request ID repeats each recipient's record and reaches no one.
pub(crate) fn send_message(
    d: &Daemon,
    invocation: &Invocation,
    request_id: &str,
    targets: &[String],
    message: &Message<'_>,
) -> Result<Answer<SendReply>, Failure> {
    let Message {
        text,
        about,
        live,
        hosted_before,
    } = *message;
    if text.trim().is_empty() {
        return Err(Reason::MessageNeedsText {}.into());
    }
    let _act: crate::live_acts::ActLock<'_> = d.acts.act_lock(request_id);
    // A role address is decided, and any instance it starts launched, one
    // send at a time: a send arriving during a launch then finds it.
    let _role: Option<crate::live_acts::ActLock<'_>> = match targets {
        [target] => address(target)
            .strip_prefix("role:")
            .map(|name| d.acts.act_lock(&format!("\0role:{name}"))),
        _ => None,
    };
    // An accepted request repeats what it did: the sessions its message went
    // to, or the role instance it started. Resolving the address again could
    // now name someone else.
    if let Some(accepted) = accepted_send(d, invocation, request_id)? {
        return send_reply(d, &accepted, true);
    }
    if let Some(first) = accepted_act(d, invocation, request_id, DeliveryEvent::FirstTurn)? {
        return Ok(new_instance_reply(act_report(d, &first, true)?));
    }
    let mut sessions = match recipients(d, invocation, targets, hosted_before.is_some())? {
        Recipients::Sessions(sessions) => sessions,
        Recipients::NewInstance(role) => {
            return message_new_instance(d, invocation, request_id, &role, text, about);
        }
    };
    if let Some(me) = caller_session(invocation) {
        if sessions.len() == 1 && sessions[0] == *me {
            return Ok(error(
                polylogue_model::Code::Refused,
                "the sender is never its own recipient",
            ));
        }
        sessions.retain(|session| session != me);
    }
    if sessions.is_empty() {
        return Ok(error(
            polylogue_model::Code::NotFound,
            "the address names no session",
        ));
    }
    let annotation = NewAnnotation {
        kind: AnnotationKind::Message,
        key: None,
        value: Some(json!(SentMessage {
            text: text.to_owned(),
            subject: about
                .map(Reference::parse)
                .transpose()
                .map_err(Failure::bad_value)?,
            reply_to: None,
            hosted_before,
        })),
        valid_until: None,
        links: sessions
            .iter()
            .map(|session| NewAnnotationLink {
                role: LinkRole::About,
                reference: Reference::Session(session.clone()),
            })
            .collect(),
    };
    let author_name = invocation.authorship.author.to_string();
    let mut chosen = Vec::with_capacity(sessions.len());
    let mut deliveries = Vec::with_capacity(sessions.len());
    for (n, session) in sessions.iter().enumerate() {
        let (cwd, way) = send_channel(d, invocation, session, live, hosted_before)?;
        let way = match way {
            Err(NotSentReason::SessionUnsettled) if hosted_before.is_none() => {
                Route::Held(may_wake(invocation).is_ok().then_some(if live {
                    Channel::Inbox
                } else {
                    Channel::Resume
                }))
            }
            Ok(channel) => Route::Now(channel),
            Err(reason) => Route::Refused(reason),
        };
        let direct = hosted_before.is_some()
            || matches!(way, Route::Now(Channel::Protocol | Channel::Inbox));
        deliveries.push(Delivery {
            recipient_kind: "session".into(),
            recipient_id: Some(session.to_string()),
            sender: if direct {
                DeliverySender::Act
            } else {
                DeliverySender::Send
            },
            event: DeliveryEvent::Message,
            cwd,
            text: message_text(
                &UserWrite::sent_id(request_id, n),
                request_id,
                &author_name,
                &reply_line(invocation),
                text,
                about,
            ),
            refs: vec![annotation_reference(request_id)],
            left_out: Vec::new(),
            read_position: None,
            channel: way.accepted(),
            control: None,
            chat: None,
        });
        chosen.push(way);
    }
    author(
        d,
        invocation,
        request_id.to_owned(),
        UserWrite::Send {
            message: Box::new(annotation),
            deliveries: deliveries.clone(),
        },
    )?;
    let mut watches = Vec::new();
    let mut failed = None;
    for (n, ((session, chosen), delivery)) in
        sessions.iter().zip(chosen).zip(&deliveries).enumerate()
    {
        let id = UserWrite::sent_id(request_id, n);
        // Every recipient is accepted, so one that fails here does not keep
        // the message from the others.
        match hand_over(
            d,
            invocation,
            session,
            &id,
            &delivery.text,
            chosen,
            hosted_before,
        ) {
            Ok(true) => watches.push((session.clone(), id)),
            Ok(false) => {}
            Err(failure) => failed = failed.or(Some(failure)),
        }
    }
    if let Some(failure) = failed {
        return Err(failure);
    }
    let unseen = await_inbox_seen(d, invocation, watches);
    let accepted = accepted_send(d, invocation, request_id)?
        .ok_or_else(|| Failure::internal("the accepted send has no record"))?;
    let mut answer = send_reply(d, &accepted, false)?;
    if let command_surface::Outcome::Ok(reply) = &mut answer.outcome {
        for row in &mut reply.deliveries {
            if unseen.contains(&row.delivery)
                && let Some(note) = &mut row.note
            {
                note.push_str(&format!(
                    "; not shown within {:.1} s of the write",
                    d.acts.inbox_seen_wait().as_secs_f64()
                ));
            }
        }
    }
    Ok(answer)
}

/// What becomes of a message to one session.
pub(super) enum Route {
    Now(Channel),
    /// Whether the session runs is not settled: the message waits in its
    /// mailbox, where its hook may take it, until it is ([`route_held`]).
    /// The channel says how far it may go then ([`DeliveryRecord::was_held`]).
    Held(Option<Channel>),
    Refused(NotSentReason),
}

impl Route {
    /// The channel its delivery is accepted for.
    fn accepted(&self) -> Option<Channel> {
        match self {
            Self::Now(channel) => Some(*channel),
            Self::Held(furthest) => *furthest,
            Self::Refused(_) => None,
        }
    }
}

/// How long a message is held. A session whose state settles later is no
/// longer the one its sender had in mind.
pub(super) const HOLD_MS: i64 = 60 * 60 * 1000;

/// Gives the held message `id` the route a send now would take, once its
/// session's live state is settled, and answers whether it is still held.
/// The hook may take it at any time before: a route is written only over a
/// message nobody has taken.
pub(super) fn route_held(
    d: &Daemon,
    invocation: &Invocation,
    session: &SessionId,
    id: &str,
    now: i64,
) -> Result<bool, Failure> {
    let Some(record) = d
        .writer()
        .archive()
        .delivery(id)?
        .filter(DeliveryRecord::held)
    else {
        return Ok(false);
    };
    let refuse = |reason| {
        let expected = vec![id.to_owned()];
        let close = Mailbox::Close { expected, reason };
        consume(d, invocation, &new_request_id(), session, close).map(|_| false)
    };
    if now.saturating_sub(record.at.unix_ms()) >= HOLD_MS {
        return refuse(NotSentReason::SessionUnsettled);
    }
    let furthest = record.prepared.channel;
    let reach = session_state(d, session, now)?;
    let probe = reach.probe(&d.acts, session);
    let live = furthest != Some(Channel::Resume);
    let chosen = channel(SessionAct::Send { live }, reach.state, &probe);
    polylogue_store::fault::check("held.route", id)?;
    let channel = match chosen {
        Ok(Channel::Inbox) if furthest.is_none() && probe.hooks => Channel::Hook,
        Ok(Channel::Inbox) if furthest.is_none() => {
            return refuse(NotSentReason::Unsupported {
                message: "only its inbox reaches the session, and the sender may not wake it"
                    .into(),
            });
        }
        Ok(channel) => channel,
        Err(refusal) if refusal.reason == RefusalReason::SessionUnsettled => return Ok(true),
        Err(refusal) => return refuse(refused(&refusal, reach.state)),
    };
    let route = Mailbox::Route {
        id: id.to_owned(),
        channel,
    };
    let taken = consume(d, invocation, &new_request_id(), session, route)?;
    if !taken.changed.is_empty() {
        let text = &record.prepared.text;
        hand_over(d, invocation, session, id, text, Route::Now(channel), None)?;
    }
    Ok(false)
}

/// Gives an accepted delivery to its channel. Answers whether its
/// recipient's transcript is watched for it.
fn hand_over(
    d: &Daemon,
    invocation: &Invocation,
    session: &SessionId,
    delivery: &str,
    pack: &str,
    route: Route,
    hosted_before: Option<polylogue_model::Timestamp>,
) -> Result<bool, Failure> {
    let chosen = match route {
        Route::Now(channel) => channel,
        Route::Held(_) => {
            let detail = "held until the session's live state is settled";
            let facts = DeliveryFacts::new(DeliveryOutcome::Routed, None, detail);
            record_outcome(d, invocation, delivery, facts)?;
            Channel::Hook
        }
        Route::Refused(reason) => {
            let facts = DeliveryFacts::not_sent(reason, None);
            record_outcome(d, invocation, delivery, facts)?;
            return Ok(false);
        }
    };
    match chosen {
        Channel::Browser => {
            return Err(Failure::internal(
                "a message to a session never goes through the browser extension",
            ));
        }
        Channel::Hook => d.acts.hand_to_hook(session).map_err(Failure::io)?,
        Channel::Resume => resume_send(d, invocation, session, delivery, pack)?,
        Channel::Protocol => {
            protocol_send(d, invocation, session, delivery, pack, hosted_before)?;
        }
        Channel::Inbox if session.origin().as_str() == "codex" => {
            return codex_queue_send(d, invocation, session, delivery, pack);
        }
        Channel::Inbox => return inbox_send(d, invocation, session, delivery, pack),
    }
    Ok(false)
}

/// The reply to a send, from its accepted deliveries.
fn send_reply(
    d: &Daemon,
    accepted: &[DeliveryRecord],
    repeated: bool,
) -> Result<Answer<SendReply>, Failure> {
    let message = accepted
        .first()
        .and_then(|record| record.prepared.refs.first())
        .and_then(|reference| reference.strip_prefix("annotation:"));
    Ok(Answer::ok(SendReply {
        message: message.map(str::to_owned),
        deliveries: accepted
            .iter()
            .map(|record| act_report(d, record, repeated))
            .collect::<Result<_, _>>()?,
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
    Ok(
        match start_session(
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
            Ok(first) => new_instance_reply(first),
            Err(refused) => refused.answer(),
        },
    )
}

/// The reply to a message that started a role's instance.
fn new_instance_reply(first: ActReport) -> Answer<SendReply> {
    Answer::ok(SendReply {
        message: None,
        deliveries: vec![first],
    })
}
