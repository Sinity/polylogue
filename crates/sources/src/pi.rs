//! Pi's append-only session tree. Entry IDs belong to the session that
//! contains them, including when Pi copies a branch into a new session.

mod fields;

use std::io::BufRead;
use std::path::Path;

use polylogue_model::{
    Alias, ApiError, Attachment, AttachmentDirection, Block, CompactionBoundary, Event, Json,
    JsonExt, KeptRange, Message, MessageId, Production, PromptKind, RecordOutcome, Role, Session,
    SessionId, SessionKind, TitleSource, ToolAction, ToolOutcome, UnknownReason, Usage,
};

use crate::document::{message_id, session_id, time_of};
use crate::origin::ParserPart;
use crate::parse::{MessageRow, Output, Parse, Parser};
use crate::{Record, Records};

pub const ORIGIN: &str = "pi";
pub const PART: ParserPart = ParserPart::new(ORIGIN, 1);

fn header_id(value: &Json) -> Option<SessionId> {
    if value.str("type") != Some("session")
        || value.str("cwd").is_none()
        || value.str("timestamp").is_none()
        || value.get("version").is_some_and(|v| v.as_u64().is_none())
    {
        return None;
    }
    let id = value.str("id")?;
    session_id(ORIGIN, id)
}

pub fn recognize_lines(path: &Path, input: &mut dyn BufRead) -> std::io::Result<bool> {
    if path.extension().is_none_or(|ext| ext != "jsonl") {
        return Ok(false);
    }
    let mut line = Vec::new();
    loop {
        line.clear();
        if input.read_until(b'\n', &mut line)? == 0 {
            return Ok(false);
        }
        if !line.iter().all(u8::is_ascii_whitespace) {
            return Ok(serde_json::from_slice::<Json>(&line)
                .is_ok_and(|value| header_id(&value).is_some()));
        }
    }
}

pub fn open(path: &Path) -> Option<Parse> {
    path.extension()
        .is_some_and(|ext| ext == "jsonl")
        .then(|| Parse::Lines(Box::new(Pi)))
}

struct Pi;

#[derive(Clone, Default, serde::Deserialize, serde::Serialize)]
enum State {
    #[default]
    Header,
    Rejected,
    Session(SessionId),
}

impl Parser for Pi {
    type ParserState = State;

    fn kind(&self, value: &Json) -> String {
        value.str("type").unwrap_or("?").into()
    }

    fn parse_record(
        &self,
        state: &mut Self::ParserState,
        record: Record<'_>,
        entry: &Json,
        out: &mut Output,
        records: &mut Records,
    ) -> RecordOutcome {
        let kind = entry.str("type").unwrap_or("?");
        let session = match state {
            State::Header => {
                *state = State::Rejected;
                let Some(id) = header_id(entry) else {
                    return RecordOutcome::unreadable("missing Pi session header");
                };
                let version = entry["version"].as_u64().unwrap_or(1);
                if version != 3 {
                    return RecordOutcome::unreadable(format!(
                        "unsupported Pi session version {version}"
                    ));
                }
                let mut session = Session::new(id.clone(), SessionKind::Main);
                session.cwd.extend(entry.str("cwd").map(str::to_owned));
                let (at, time) = crate::time::parts(entry.get("timestamp").and_then(time_of));
                session.set_time(at, time).expect("valid source time");
                *state = State::Session(id.clone());
                out.sessions.push(session);
                out.push_event(event(id, None, record, "pi_session", entry));
                return RecordOutcome::Used;
            }
            State::Rejected => {
                return RecordOutcome::unreadable("missing supported Pi session header");
            }
            State::Session(_) if kind == "session" => {
                return RecordOutcome::unreadable("unexpected second Pi session header");
            }
            State::Session(session) => session,
        };
        let Some(id) = entry_id(session, entry["id"].as_str()) else {
            return RecordOutcome::unreadable("missing or invalid Pi entry ID");
        };
        let parent = match entry.get("parentId") {
            Some(Json::Null) => None,
            value => match entry_id(session, value.and_then(Json::as_str)) {
                Some(parent) => Some(parent),
                None => return RecordOutcome::unreadable("missing or invalid Pi parentId"),
            },
        };
        let range = (record.offset, record.offset + record.bytes.len() as u64);

        let parsed = match kind {
            "message" => parse_message(entry, session, id.clone(), parent.clone(), out)
                .map(|message| (message, &fields::MESSAGE)),
            "custom_message" => Ok((
                custom_message(entry, session, id.clone(), parent.clone(), out),
                &fields::CUSTOM_MESSAGE,
            )),
            "compaction" | "branch_summary" => {
                let Some(summary) = entry.str("summary") else {
                    return unread_entry(
                        out,
                        session,
                        record,
                        entry,
                        id,
                        parent,
                        "missing Pi summary",
                    );
                };
                let prompt = match kind {
                    "compaction" => {
                        let first = entry_id(session, entry.str("firstKeptEntryId"));
                        let kept_range = first
                            .filter(|first| first != &id)
                            .zip(parent.clone())
                            .map(|(first, last)| KeptRange { first, last });
                        let boundary = CompactionBoundary {
                            summary: Some(id.clone()),
                            pre_tokens: entry["tokensBefore"].as_u64(),
                            kept_range,
                            ..Default::default()
                        };
                        let mut boundary_event =
                            event(session.clone(), parent.clone(), record, "compaction", entry);
                        boundary_event.data =
                            serde_json::to_value(boundary).expect("boundary serializes");
                        out.push_event(boundary_event);
                        PromptKind::CompactionSummary
                    }
                    _ => PromptKind::InjectedContext,
                };
                let mut message = message(
                    entry,
                    session,
                    id.clone(),
                    parent.clone(),
                    Role::System,
                    Some(prompt),
                );
                message.blocks.push(Block::Text {
                    text: summary.to_owned(),
                });
                Ok((
                    message,
                    if kind == "compaction" {
                        &fields::COMPACTION
                    } else {
                        &fields::BRANCH_SUMMARY
                    },
                ))
            }
            _ => {
                if kind == "session_info"
                    && let Some(name) = entry.str("name")
                {
                    let mut update = Session::new(session.clone(), SessionKind::Main);
                    update.offer_title(name, TitleSource::Custom);
                    out.sessions.push(update);
                }
                let known = matches!(
                    kind,
                    "session_info"
                        | "model_change"
                        | "thinking_level_change"
                        | "usage"
                        | "custom"
                        | "context_edit"
                        | "label"
                );
                keep_entry(out, session, record, entry, id, parent);
                return if known {
                    RecordOutcome::Used
                } else {
                    RecordOutcome::unreadable(format!("unknown Pi entry type {kind}"))
                };
            }
        };
        match parsed {
            Ok((mut message, fields)) => {
                message
                    .attrs
                    .extend(crate::fields::attributes(entry, fields));
                out.messages.push(MessageRow {
                    offset: range.0,
                    end: range.1,
                    id_kind: Default::default(),
                    page_text: false,
                    response: None,
                    message,
                    attributes: Default::default(),
                });
                records.fields(kind, entry, fields);
                RecordOutcome::Used
            }
            Err(reason) => unread_entry(out, session, record, entry, id, parent, reason),
        }
    }
}

fn entry_id(session: &SessionId, entry: Option<&str>) -> Option<MessageId> {
    let entry = entry.filter(|id| !id.is_empty() && !id.contains(':'))?;
    message_id(ORIGIN, &format!("{}:{entry}", session.native()))
}

fn event(
    session: SessionId,
    after: Option<MessageId>,
    record: Record<'_>,
    kind: &str,
    data: &Json,
) -> Event {
    let (at, time) = crate::time::parts(data.get("timestamp").and_then(time_of));
    Event {
        session: Some(session),
        kind: kind.into(),
        at,
        at_quality: time.quality,
        at_precision: time.precision,
        at_until: time.until,
        after,
        range: Some((record.offset, record.offset + record.bytes.len() as u64)),
        data: data.clone(),
    }
}

fn keep_entry(
    out: &mut Output,
    session: &SessionId,
    record: Record<'_>,
    entry: &Json,
    id: MessageId,
    parent: Option<MessageId>,
) {
    // A later append can name this entry without re-reading the prefix.
    out.aliases.push(Alias {
        offset: record.offset,
        end: record.offset + record.bytes.len() as u64,
        name: id,
        target: parent.clone(),
    });
    let kind = entry.str("type").unwrap_or("unknown");
    out.push_event(event(
        session.clone(),
        parent,
        record,
        &format!("pi_{kind}"),
        entry,
    ));
}

fn unread_entry(
    out: &mut Output,
    session: &SessionId,
    record: Record<'_>,
    entry: &Json,
    id: MessageId,
    parent: Option<MessageId>,
    reason: impl Into<String>,
) -> RecordOutcome {
    keep_entry(out, session, record, entry, id, parent);
    RecordOutcome::unreadable(reason)
}

fn message(
    entry: &Json,
    session: &SessionId,
    id: MessageId,
    parent: Option<MessageId>,
    role: Role,
    prompt_kind: Option<PromptKind>,
) -> Message {
    let (at, time) = crate::time::parts(entry.get("timestamp").and_then(time_of));
    Message {
        id,
        session: session.clone(),
        parent,
        role,
        at,
        at_quality: time.quality,
        at_precision: time.precision,
        at_until: time.until,
        model: None,
        prompt_kind,
        blocks: Vec::new(),
        usage: Usage::default(),
        stop_reason: None,
        reported_cost_usd: None,
        duration_ms: None,
        production: Production::default(),
        attrs: Default::default(),
    }
}

fn custom_message(
    entry: &Json,
    session: &SessionId,
    id: MessageId,
    parent: Option<MessageId>,
    out: &mut Output,
) -> Message {
    let mut result = message(
        entry,
        session,
        id,
        parent,
        Role::System,
        Some(PromptKind::InjectedContext),
    );
    result.blocks = content(entry.get("content"), out);
    result
}

fn parse_message(
    entry: &Json,
    session: &SessionId,
    id: MessageId,
    parent: Option<MessageId>,
    out: &mut Output,
) -> Result<Message, String> {
    let wire = &entry["message"];
    let role = wire.str("role").ok_or("missing Pi message role")?;
    let (model_role, prompt_kind) = match role {
        // The native user role includes RPC and SDK prompts.
        "user" => (Role::User, None),
        "assistant" => (Role::Assistant, None),
        "system" | "bashExecution" | "toolResult" => (Role::System, Some(PromptKind::Harness)),
        "custom" | "branchSummary" => (Role::System, Some(PromptKind::InjectedContext)),
        "compactionSummary" => (Role::System, Some(PromptKind::CompactionSummary)),
        _ => return Err(format!("unknown role {role}")),
    };
    let mut result = message(entry, session, id, parent, model_role, prompt_kind);
    result.blocks = match role {
        "toolResult" => vec![tool_result(wire, out)],
        "bashExecution" => content(wire.get("output"), out),
        "branchSummary" | "compactionSummary" => content(wire.get("summary"), out),
        _ => content(wire.get("content"), out),
    };
    if model_role == Role::Assistant {
        let tokens = &wire["usage"];
        let reasoning = tokens["reasoning"].as_u64();
        result.usage = Usage {
            input: tokens["input"].as_u64(),
            cached_input: tokens["cacheRead"].as_u64(),
            cache_write: tokens["cacheWrite"].as_u64(),
            cache_write_long: tokens["cacheWriteLong"].as_u64(),
            output: tokens["output"]
                .as_u64()
                .and_then(|count| count.checked_sub(reasoning.unwrap_or(0))),
            reasoning,
            ..Usage::default()
        };
        result.model = wire.str("model").map(str::to_owned);
        result.stop_reason = wire.str("stopReason").map(str::to_owned);
        result.reported_cost_usd = tokens["cost"]["total"].as_number().cloned();
        result.duration_ms = wire["durationMs"].as_u64();
        result.production.effort = wire
            .str("providerThinkingLevel")
            .or(wire.str("thinkingLevel"))
            .map(str::to_owned);
        if result.stop_reason.as_deref() == Some("error") {
            result.production.api_error = Some(ApiError {
                kind: "error".into(),
                status: None,
            });
        }
    }
    Ok(result)
}

fn tool_result(wire: &Json, out: &mut Output) -> Block {
    let mut text = Vec::new();
    let mut attachments = Vec::new();
    let mut other = Vec::new();
    match wire.get("content") {
        Some(Json::Array(parts)) => {
            for part in parts {
                match part.str("type") {
                    Some("text") if let Some(body) = part.str("text") => text.push(body),
                    Some("image") => attachments.push(image(part, out)),
                    _ => other.push(part.clone()),
                }
            }
        }
        Some(Json::String(body)) => text.push(body),
        Some(value) if !value.is_null() => other.push(value.clone()),
        _ => {}
    }
    let details = wire.get("details").cloned();
    Block::ToolResult {
        reported_duration_ms: wire["durationMs"].as_u64(),
        call_id: wire.str("toolCallId").map(str::to_owned),
        outcome: match wire["isError"].as_bool() {
            Some(true) => ToolOutcome::Error { reason: None },
            Some(false) => ToolOutcome::Ok,
            None => ToolOutcome::Unknown {
                reason: UnknownReason::StatusFieldUnreadable,
            },
        },
        output: (!text.is_empty()).then(|| text.join("\n")),
        data: if other.is_empty() {
            details
        } else {
            Some(serde_json::json!({"details": details, "other_content": other}))
        },
        attachments,
    }
}

fn content(value: Option<&Json>, out: &mut Output) -> Vec<Block> {
    match value {
        None | Some(Json::Null) => Vec::new(),
        Some(Json::String(text)) => vec![Block::Text { text: text.clone() }],
        Some(Json::Array(blocks)) => blocks
            .iter()
            .map(|block| content_block(block, out))
            .collect(),
        Some(other) => vec![Block::Other {
            type_name: "content".into(),
            data: other.clone(),
        }],
    }
}

fn content_block(block: &Json, out: &mut Output) -> Block {
    let kind = block.str("type").unwrap_or("?");
    match kind {
        "text" if let Some(text) = block.str("text") => Block::Text { text: text.into() },
        "thinking" => Block::Thinking {
            summary: None,
            text: block.str("thinking").map(str::to_owned),
            signature: block.str("thinkingSignature").map(str::to_owned),
            redacted: block["redacted"].as_bool().unwrap_or(false),
        },
        "image" => Block::Image(image(block, out)),
        "toolCall" => tool_call(block),
        _ => Block::Other {
            type_name: kind.into(),
            data: block.clone(),
        },
    }
}

fn image(block: &Json, out: &mut Output) -> Attachment {
    let mut attachment = Attachment {
        media_type: block.str("mimeType").map(str::to_owned),
        direction: AttachmentDirection::Input,
        ..Default::default()
    };
    crate::inline_bytes::attach(
        &mut attachment,
        crate::inline_bytes::decode_bytes(block.str("data")),
        &mut out.blobs,
    );
    attachment
}

fn tool_call(block: &Json) -> Block {
    let tool = block.str("name");
    let input = &block["arguments"];
    let action = match tool {
        Some("bash") => ToolAction::Shell,
        Some("read") => ToolAction::FileRead,
        Some("write") => ToolAction::FileWrite,
        Some("edit") => ToolAction::FileEdit,
        Some("find" | "grep" | "ls") => ToolAction::Search,
        _ => ToolAction::Other,
    };
    Block::ToolCall {
        call_id: block.str("id").map(str::to_owned),
        tool: tool.map(str::to_owned),
        action,
        input: input.clone(),
        written_text: (action == ToolAction::FileWrite)
            .then(|| input.str("content"))
            .flatten()
            .map(str::to_owned),
        command: (action == ToolAction::Shell)
            .then(|| input.str("command"))
            .flatten()
            .map(str::to_owned),
        path: input.str("path").map(str::to_owned),
        run_by_script: false,
    }
}

#[cfg(test)]
mod tests;
