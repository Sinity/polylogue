//! A Gemini conversation as the browser extension captures it through the
//! page's own data call (`hNvQHb`): `{"conversation": <list row or null>,
//! "turns": [...]}`, the turns newest first as the page receives them. The
//! data is positional arrays; what this module reads, and where:
//!
//! - a turn is `[[c_ID, r_ID], [c_ID, r_ID, rc_ID] | null, prompt, reply,
//!   [seconds, nanoseconds], …]`; its second element names the turn and the
//!   chosen reply it follows, absent on the first turn;
//! - the prompt is `[[text, _, _, files…], …]`;
//! - the reply is `[candidates, _, _, chosen rc_ID, …]` with the model's
//!   display name at index 21; a candidate is `[rc_ID, [text…], …]`, its
//!   thinking at `[37][0][0]` and its media under index 12;
//! - a file is `[_, kind, name, URL | null, …]` with a numeric kind;
//! - a list row is `[c_ID, title, _, _, _, [seconds, nanoseconds], …]`.
//!
//! Turns and replies keep the provider's IDs (`r_…` for a prompt, `rc_…` for
//! a reply), so captures of one conversation at different times unite. A
//! Takeout of the same conversation has no shared IDs; its turns are paired
//! by the repeated-turn rule (docs/measures.md). Everything else in a turn
//! stays in the stored capture.

use super::ORIGIN;
use crate::RecordOutcome;
use crate::document::{Sink, message_id, session_id};
use crate::time::SourceTime;
use polylogue_model::{
    Attachment, AttachmentDirection, Block, Event, IdKind, Json, Message, MessageId, PromptKind,
    Role, Session, SessionKind, TitleSource,
};

/// Index of the model's display name in a turn's reply.
const MODEL: usize = 21;
/// Index of a candidate's media.
const MEDIA: usize = 12;
/// Index of a candidate's thinking.
const THINKING: usize = 37;

/// Reads the captured conversation `native` (the capture's
/// `provider_session_id`) from its provider payload.
pub(crate) fn capture(raw: &Json, native: Option<&str>, sink: &mut Sink<'_>) {
    let Some(sid) = native
        .filter(|id| !id.is_empty())
        .and_then(|id| session_id(ORIGIN, id))
    else {
        sink.records.record(
            "conversation",
            &RecordOutcome::unreadable("no usable provider_session_id"),
        );
        return;
    };
    let conversation = format!("c_{}", sid.native().as_str());
    let mut session = Session::new(sid.clone(), SessionKind::Main);
    if let Some(title) = raw.pointer("/conversation/1").and_then(Json::as_str) {
        session.offer_title(title, TitleSource::Generated);
    }
    let turns = raw.get("turns").and_then(Json::as_array);
    let Some(turns) = turns else {
        sink.records.record(
            "conversation",
            &RecordOutcome::unreadable("no Gemini turns array"),
        );
        return;
    };
    // Turns of another conversation are refused below and must not move
    // this conversation's start or choose its shown path.
    let owned =
        |turn: &&Json| turn.pointer("/0/0").and_then(Json::as_str) == Some(conversation.as_str());
    for at in turns
        .iter()
        .filter(owned)
        .filter_map(|turn| time(turn.get(4)))
    {
        session
            .offer_start(at.timestamp(), at.accuracy())
            .expect("decoded source time is valid");
    }
    sink.out.sessions.push(session);
    sink.records.record("conversation", &RecordOutcome::Used);
    // Oldest first, so positions follow the conversation.
    for turn in turns.iter().rev() {
        if !owned(&turn) {
            sink.records.record(
                "turn",
                &RecordOutcome::unreadable("turn of another conversation"),
            );
            continue;
        }
        match read_turn(turn, &sid, sink) {
            Ok(()) => sink.records.record("turn", &RecordOutcome::Used),
            Err(reason) => sink
                .records
                .record("turn", &RecordOutcome::unreadable(reason)),
        }
    }
    // The newest turn's chosen reply ends the conversation's shown path.
    if let Some(leaf) = turns
        .iter()
        .find(owned)
        .and_then(|turn| turn.pointer("/3/3"))
        .and_then(Json::as_str)
        .and_then(|id| message_id(ORIGIN, id))
    {
        let (at, accuracy) = crate::time::parts(None);
        sink.out.push_event(Event {
            session: Some(sid),
            kind: "active_leaf".into(),
            at,
            at_quality: accuracy.quality,
            at_precision: accuracy.precision,
            at_until: accuracy.until,
            after: Some(leaf),
            range: None,
            data: Json::Null,
        });
    }
}

/// One turn: its prompt, then each candidate reply after it.
fn read_turn(
    turn: &Json,
    sid: &polylogue_model::SessionId,
    sink: &mut Sink<'_>,
) -> Result<(), &'static str> {
    let prompt_id = turn
        .pointer("/0/1")
        .and_then(Json::as_str)
        .and_then(|id| message_id(ORIGIN, id))
        .ok_or("turn without a usable r_ ID")?;
    let at = time(turn.get(4));
    let prompt = turn.pointer("/2/0").ok_or("turn without a prompt")?;
    let mut blocks = Vec::new();
    if let Some(text) = prompt
        .get(0)
        .and_then(Json::as_str)
        .filter(|t| !t.is_empty())
    {
        blocks.push(Block::Text {
            text: text.to_owned(),
        });
    }
    // The prompt's own text is its first element; its files follow.
    for part in prompt.as_array().into_iter().flatten().skip(1) {
        files(part, AttachmentDirection::Input, &mut blocks);
    }
    let parent = turn
        .pointer("/1/2")
        .and_then(Json::as_str)
        .and_then(|id| message_id(ORIGIN, id));
    sink.push_message(
        IdKind::Native,
        message(prompt_id.clone(), sid, parent, Role::User, at, None, blocks),
    );
    let model = turn
        .pointer(&format!("/3/{MODEL}"))
        .and_then(Json::as_str)
        .filter(|m| !m.is_empty());
    let candidates = turn.pointer("/3/0").and_then(Json::as_array);
    for candidate in candidates.into_iter().flatten() {
        let Some(id) = candidate
            .get(0)
            .and_then(Json::as_str)
            .and_then(|id| message_id(ORIGIN, id))
        else {
            sink.records.record(
                "reply",
                &RecordOutcome::unreadable("reply without a usable rc_ ID"),
            );
            continue;
        };
        let mut blocks = Vec::new();
        if let Some(thinking) = candidate
            .pointer(&format!("/{THINKING}/0/0"))
            .and_then(Json::as_str)
            .filter(|t| !t.is_empty())
        {
            blocks.push(Block::Thinking {
                summary: None,
                text: Some(thinking.to_owned()),
                signature: None,
                redacted: false,
            });
        }
        let text = candidate
            .get(1)
            .and_then(Json::as_array)
            .into_iter()
            .flatten()
            .filter_map(Json::as_str)
            .filter(|t| !t.is_empty())
            .collect::<Vec<_>>()
            .join("\n\n");
        if !text.is_empty() {
            blocks.push(Block::Text { text });
        }
        if let Some(media) = candidate.get(MEDIA) {
            files(media, AttachmentDirection::Output, &mut blocks);
        }
        sink.push_message(
            IdKind::Native,
            message(
                id,
                sid,
                Some(prompt_id.clone()),
                Role::Assistant,
                at,
                model,
                blocks,
            ),
        );
        sink.records.record("reply", &RecordOutcome::Used);
    }
    Ok(())
}

/// The files under `value`, each once: arrays `[_, kind, name, URL | null, …]`
/// whose kind is a number and whose name has an extension.
fn files(value: &Json, direction: AttachmentDirection, blocks: &mut Vec<Block>) {
    let Some(items) = value.as_array() else {
        return;
    };
    let name = items
        .get(2)
        .and_then(Json::as_str)
        .filter(|name| name.contains('.') && !name.trim().is_empty());
    let url = items.get(3).filter(|url| url.is_null() || url.is_string());
    if let (Some(name), Some(url), Some(true)) = (name, url, items.get(1).map(Json::is_number)) {
        let url = url
            .as_str()
            .filter(|url| url.starts_with("https://"))
            .map(str::to_owned);
        let seen = blocks.iter().any(|block| {
            block
                .attachments()
                .iter()
                .any(|file| file.name.as_deref() == Some(name) && file.url == url)
        });
        if !seen {
            blocks.push(Block::File(Attachment {
                name: Some(name.to_owned()),
                url,
                direction,
                ..Attachment::default()
            }));
        }
        return;
    }
    for item in items {
        files(item, direction, blocks);
    }
}

/// `[seconds, nanoseconds]` since the epoch.
fn time(value: Option<&Json>) -> Option<SourceTime> {
    let seconds = value?.get(0)?.as_i64()?;
    let nanos = value?.get(1).and_then(Json::as_i64).unwrap_or(0);
    crate::time::epoch_nanos(&Json::from(
        seconds.checked_mul(1_000_000_000)?.checked_add(nanos)?,
    ))
}

fn message(
    id: MessageId,
    session: &polylogue_model::SessionId,
    parent: Option<MessageId>,
    role: Role,
    at: Option<SourceTime>,
    model: Option<&str>,
    blocks: Vec<Block>,
) -> Message {
    let (at, accuracy) = crate::time::parts(at);
    Message {
        id,
        session: session.clone(),
        parent,
        role,
        at,
        at_quality: accuracy.quality,
        at_precision: accuracy.precision,
        at_until: accuracy.until,
        model: model.map(str::to_owned),
        prompt_kind: (role == Role::User).then_some(PromptKind::Prose),
        blocks,
        usage: Default::default(),
        stop_reason: None,
        reported_cost_usd: None,
        duration_ms: None,
        attrs: Default::default(),
        production: Default::default(),
    }
}

#[cfg(test)]
mod tests;
