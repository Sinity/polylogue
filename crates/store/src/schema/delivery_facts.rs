//! The conversion that gives `authored.db`'s deliveries their typed facts
//! (format 3). Earlier builds kept the channel that handed an event over and
//! why a `not_sent` event was not sent only in the event's text, and an
//! answer's or interrupt's act as JSON in the delivery's compressed body.
//! This reads those forms once, inside the opening transaction, and writes
//! the typed columns and every stored copy of the record (each request's own
//! write and its effect), so the file holds the one shape this build reads
//! and a bundle exported from it imports into this build. No text is
//! changed: each event keeps its text as its note and a control delivery its
//! body. A fact the old text does not decide is left unrecorded, never
//! guessed.
use crate::{Result, StoreError};
use polylogue_model::authored::{AuthoredEffect, DeliveryEvent};
use polylogue_model::delivery::{Control, NotSentReason};
use polylogue_model::live::LiveState;
use polylogue_model::live::channel::Channel;
use polylogue_model::user::{Delivery, UserRequest, UserWrite};
use rusqlite::{Connection, params};
use std::collections::BTreeMap;

/// What one event's text decides.
#[derive(Debug, Clone, PartialEq)]
struct EventFacts {
    channel: Option<Channel>,
    reason: Option<NotSentReason>,
}

/// What a delivery's rows decide.
#[derive(Debug, Clone, PartialEq)]
struct DeliveryFacts {
    channel: Option<Channel>,
    /// A control delivery's act. Its body keeps the JSON it was read from.
    control: Option<Control>,
}

type EventKey = (String, String);

pub(super) fn convert(conn: &Connection, schema: &str) -> Result<()> {
    let events = event_facts(conn, schema)?;
    let deliveries = delivery_facts(conn, schema, &events)?;
    for ((delivery, request), facts) in &events {
        conn.execute(
            &format!(
                "UPDATE {schema}.delivery_event SET channel=?3, reason=?4 WHERE delivery=?1 AND request=?2"
            ),
            params![
                delivery,
                request,
                facts.channel.map(Channel::as_str),
                facts.reason.as_ref().map(serde_json::to_string).transpose()?
            ],
        )?;
    }
    for (id, facts) in &deliveries {
        conn.execute(
            &format!("UPDATE {schema}.delivery SET channel=?2 WHERE id=?1"),
            params![id, facts.channel.map(Channel::as_str)],
        )?;
        if let Some(control) = &facts.control {
            conn.execute(
                &format!("UPDATE {schema}.delivery SET control=?2 WHERE id=?1"),
                params![id, serde_json::to_string(control)?],
            )?;
        }
    }
    rewrite_requests(conn, schema, &events, &deliveries)
}

fn event_facts(conn: &Connection, schema: &str) -> Result<BTreeMap<EventKey, EventFacts>> {
    let mut statement = conn.prepare(&format!(
        "SELECT e.delivery, e.request, e.outcome, e.detail, d.sender, d.event
         FROM {schema}.delivery_event e JOIN {schema}.delivery d ON d.id = e.delivery"
    ))?;
    let rows = statement.query_map([], |row| {
        Ok((
            (row.get::<_, String>(0)?, row.get::<_, String>(1)?),
            row.get::<_, String>(2)?,
            row.get::<_, Option<String>>(3)?,
            row.get::<_, String>(4)?,
            row.get::<_, String>(5)?,
        ))
    })?;
    let mut out = BTreeMap::new();
    for row in rows {
        let (key, outcome, detail, sender, event) = row?;
        let facts = event_from_text(&sender, &event, &outcome, detail.as_deref().unwrap_or(""));
        out.insert(key, facts);
    }
    Ok(out)
}

/// The facts an event's text decides, by the forms earlier builds wrote.
fn event_from_text(sender: &str, event: &str, outcome: &str, detail: &str) -> EventFacts {
    let (inbox, text) = match detail.strip_prefix("inbox: ") {
        Some(rest) => (true, rest),
        None => (false, detail),
    };
    let reason = (outcome == "not_sent")
        .then(|| reason_from_text(text))
        .flatten();
    const PROTOCOL: &[&str] = &[
        "the first turn of a session hosted over ",
        "accepted by the hosted relay",
        "submission could not be confirmed: ",
        "the answer could not be confirmed: ",
        "the interrupt could not be confirmed: ",
        "the first turn could not be confirmed: ",
    ];
    let channel = if inbox {
        Some(Channel::Inbox)
    } else if text.starts_with("resumed headlessly") {
        Some(Channel::Resume)
    } else if text.starts_with("claimed by the session's hook")
        || text == "written to the harness hook output"
    {
        Some(Channel::Hook)
    } else if text.contains("over the hosted connection")
        || PROTOCOL.iter().any(|form| text.starts_with(form))
    {
        Some(Channel::Protocol)
    } else {
        match &reason {
            // Only a headless resume looks for a directory or a resume command.
            Some(NotSentReason::DirectoryUnknown | NotSentReason::DirectoryMissing { .. }) => {
                Some(Channel::Resume)
            }
            Some(NotSentReason::Unsupported { message })
                if message.ends_with(" has no headless resume") =>
            {
                Some(Channel::Resume)
            }
            // Only a headless resume's worker stops.
            Some(NotSentReason::Failed { message })
                if message.starts_with("the resume worker stopped: ") =>
            {
                Some(Channel::Resume)
            }
            // A direct message (an inbox failure says so), an answer, an
            // interrupt and a first turn fail only on the hosted connection.
            // A failed `send` message proves nothing: builds of late November
            // stored every message as `send`.
            Some(NotSentReason::Failed { .. }) => match (sender, event) {
                ("act", "message" | "control" | "first_turn") => Some(Channel::Protocol),
                _ => None,
            },
            _ => None,
        }
    };
    EventFacts { channel, reason }
}

/// The reason a `not_sent` event's text names, or `None` when it names none
/// this build can state exactly.
fn reason_from_text(text: &str) -> Option<NotSentReason> {
    let inside = |prefix: &str| text.strip_prefix(prefix)?.strip_suffix(')');
    Some(match text {
        "session_missing" => NotSentReason::SessionMissing,
        "session_unsettled" => NotSentReason::SessionUnsettled,
        "directory_unknown" => NotSentReason::DirectoryUnknown,
        _ => {
            if let Some(path) = inside("directory_missing(") {
                NotSentReason::DirectoryMissing { path: path.into() }
            } else if let Some(message) = inside("failed(") {
                NotSentReason::Failed {
                    message: message.into(),
                }
            } else if let Some(message) = text.strip_prefix("unsupported: ") {
                NotSentReason::Unsupported {
                    message: message.into(),
                }
            } else if let Some(state) = text
                .strip_prefix("session_not_live: the session is ")
                .or_else(|| text.strip_prefix("session_"))
            {
                NotSentReason::SessionNotLive {
                    state: LiveState::from_name(state)?,
                }
            } else if let Some(list) =
                inside("permission request cancelled: no matching option (offered: ")
            {
                // A Debug-printed list of strings: JSON while no option needs
                // an escape the two spell differently.
                NotSentReason::Cancelled {
                    options: serde_json::from_str(list).ok()?,
                }
            } else {
                NotSentReason::AlreadyAnswered {
                    delivery: text.strip_prefix("already_answered by delivery:")?.into(),
                }
            }
        }
    })
}

fn delivery_facts(
    conn: &Connection,
    schema: &str,
    events: &BTreeMap<EventKey, EventFacts>,
) -> Result<BTreeMap<String, DeliveryFacts>> {
    let mut statement = conn.prepare(&format!(
        "SELECT id, sender, event, body FROM {schema}.delivery"
    ))?;
    let rows = statement.query_map([], |row| {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, String>(2)?,
            row.get::<_, Vec<u8>>(3)?,
        ))
    })?;
    // A delivery's events in stored order, for "the first that ...".
    let mut ordered: BTreeMap<&str, Vec<&EventFacts>> = BTreeMap::new();
    let mut order = conn.prepare(&format!(
        "SELECT delivery, request FROM {schema}.delivery_event ORDER BY delivery, at, request"
    ))?;
    let keys: Vec<EventKey> = order
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
        .collect::<rusqlite::Result<_>>()?;
    for key in &keys {
        if let Some((delivery, facts)) = events.get_key_value(key) {
            ordered.entry(delivery.0.as_str()).or_default().push(facts);
        }
    }
    let mut out = BTreeMap::new();
    for row in rows {
        let (id, sender, event, body) = row?;
        let events = ordered.get(id.as_str()).map(Vec::as_slice).unwrap_or(&[]);
        let first = |of: &[Channel]| {
            events
                .iter()
                .find_map(|e| e.channel.filter(|channel| of.contains(channel)))
        };
        let any = |channel| events.iter().any(|e| e.channel == Some(channel));
        let facts = match (sender.as_str(), event.as_str()) {
            (_, "control") => {
                let (control, chosen) = old_control(&id, &body)?;
                // The hosted path records its outcome before it replies, so a
                // standing answer with no event waits in the mailbox.
                let pending_standing =
                    events.is_empty() && matches!(control, Control::Answer { standing: true, .. });
                DeliveryFacts {
                    channel: chosen
                        .or_else(|| first(&[Channel::Hook, Channel::Protocol]))
                        .or(pending_standing.then_some(Channel::Hook)),
                    control: Some(control),
                }
            }
            (_, "first_turn") => DeliveryFacts {
                channel: Some(Channel::Protocol),
                control: None,
            },
            // A direct message: the inbox or the hosted connection took it.
            ("act", "message") => DeliveryFacts {
                channel: first(&[Channel::Inbox, Channel::Protocol]),
                control: None,
            },
            // A message resumed headlessly was accepted for the resume. A
            // hook's claim or the sweep proves only that it waited in the
            // mailbox, where a resume no longer queued waits too.
            ("send", "message") => DeliveryFacts {
                channel: any(Channel::Resume).then_some(Channel::Resume),
                control: None,
            },
            // Context a hook wrote itself, and notices, name no channel.
            _ => DeliveryFacts {
                channel: None,
                control: None,
            },
        };
        out.insert(id, facts);
    }
    Ok(out)
}

/// An answer's body as builds before typed facts wrote it; `channel` was
/// added on 2026-12-07, and is absent before.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct OldAnswer {
    request: String,
    decision: String,
    text: Option<String>,
    standing: bool,
    tool: Option<String>,
    input: serde_json::Value,
    #[serde(default)]
    channel: Option<String>,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct OldInterrupt {
    interrupt: bool,
}

/// The act and chosen channel a control delivery's body held. A body that
/// is neither form is refused, naming the delivery.
fn old_control(id: &str, body: &[u8]) -> Result<(Control, Option<Channel>)> {
    let refuse = |why: String| StoreError::ConversionRefused {
        database: "authored",
        row: format!("delivery {id}"),
        problem: format!(
            "it is a control delivery whose body this build cannot read as an answer or an interrupt ({why})"
        ),
    };
    let text = crate::encoding::unpack_text(body).map_err(|error| refuse(error.to_string()))?;
    if let Ok(OldInterrupt { interrupt: true }) = serde_json::from_str(&text) {
        return Ok((Control::Interrupt, None));
    }
    let answer: OldAnswer =
        serde_json::from_str(&text).map_err(|error| refuse(error.to_string()))?;
    let approve = match answer.decision.as_str() {
        "approve" => true,
        "deny" => false,
        other => return Err(refuse(format!("decision `{other}`"))),
    };
    let channel = answer
        .channel
        .map(|name| Channel::from_name(&name).ok_or_else(|| refuse(format!("channel `{name}`"))))
        .transpose()?;
    Ok((
        Control::Answer {
            request: answer.request,
            approve,
            text: answer.text,
            standing: answer.standing,
            tool: answer.tool,
            input: answer.input,
        },
        channel,
    ))
}

/// Sets the typed facts in every stored copy of a delivery record: the
/// request that wrote a delivery or an event, and every effect that carries
/// the delivery. A changed request gets its content hash again.
fn rewrite_requests(
    conn: &Connection,
    schema: &str,
    events: &BTreeMap<EventKey, EventFacts>,
    deliveries: &BTreeMap<String, DeliveryFacts>,
) -> Result<()> {
    // Every request whose own write is a delivery or an event, and every
    // request whose effect carries a delivery record: a notice commit that
    // wrote only notice events carries the deliveries it reports on.
    let mut statement = conn.prepare(&format!(
        "SELECT id, request, effect FROM {schema}.request WHERE effect IS NOT NULL
            OR id IN (SELECT id FROM {schema}.delivery)
            OR id IN (SELECT request FROM {schema}.delivery_event)"
    ))?;
    let rows: Vec<(String, Vec<u8>, Option<Vec<u8>>)> = statement
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?
        .collect::<rusqlite::Result<_>>()?;
    let writes_delivery: std::collections::BTreeSet<&str> = deliveries
        .keys()
        .map(String::as_str)
        .chain(events.keys().map(|(_, request)| request.as_str()))
        .collect();
    let refused = |id: &str, what: &str, problem: String| StoreError::ConversionRefused {
        database: "authored",
        row: format!("request {id}"),
        problem: format!("its stored {what} cannot be read by this build: {problem}"),
    };
    let set_delivery = |delivery: &mut Delivery, facts: &DeliveryFacts| {
        delivery.channel = facts.channel;
        delivery.control = facts.control.clone();
    };
    let set_event = |delivery: &str, event: &mut DeliveryEvent| {
        if let Some(facts) = events.get(&(delivery.to_owned(), event.request.clone())) {
            event.facts.channel = facts.channel;
            event.facts.reason = facts.reason.clone();
        }
    };
    for (id, packed, effect) in rows {
        let effect = effect
            .map(|effect| {
                crate::encoding::unpack_json::<serde_json::Value>(&effect)
                    .map_err(|error| refused(&id, "effect", error.to_string()))
            })
            .transpose()?;
        let carries = effect.as_ref().is_some_and(|effect| {
            effect["deliveries"]
                .as_array()
                .is_some_and(|deliveries| !deliveries.is_empty())
        });
        if !carries && !writes_delivery.contains(id.as_str()) {
            continue;
        }
        let mut request: UserRequest = crate::encoding::unpack_json(&packed)
            .map_err(|error| refused(&id, "write", error.to_string()))?;
        let before = request.clone();
        match &mut request.write {
            UserWrite::Deliver(delivery) | UserWrite::Delivered(delivery) => {
                if let Some(facts) = deliveries.get(&request.id) {
                    set_delivery(delivery, facts);
                }
            }
            UserWrite::DeliveryEvent {
                delivery,
                channel,
                reason,
                ..
            } => {
                if let Some(facts) = events.get(&(delivery.clone(), request.id.clone())) {
                    *channel = facts.channel;
                    *reason = facts.reason.clone();
                }
            }
            _ => {}
        }
        if request != before {
            conn.execute(
                &format!("UPDATE {schema}.request SET request=?2, content_hash=?3 WHERE id=?1"),
                params![
                    id,
                    crate::authored_records::pack(&request)?,
                    &crate::authored_records::request_hash(&request)?[..]
                ],
            )?;
        }
        let Some(effect) = effect.filter(|_| carries) else {
            continue;
        };
        let mut effect: AuthoredEffect = serde_json::from_value(effect)
            .map_err(|error| refused(&id, "effect", error.to_string()))?;
        let before = effect.clone();
        for change in &mut effect.deliveries {
            let record = &mut change.delivery;
            if let Some(facts) = deliveries.get(&record.id) {
                set_delivery(&mut record.prepared, facts);
            }
            for event in record
                .events
                .iter_mut()
                .chain(change.added_events.iter_mut())
            {
                set_event(&record.id, event);
            }
        }
        if effect != before {
            conn.execute(
                &format!("UPDATE {schema}.request SET effect=?2 WHERE id=?1"),
                params![id, crate::authored_records::pack(&effect)?],
            )?;
        }
    }
    Ok(())
}
