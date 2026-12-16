//! Generic OpenAI chat transcripts: a JSON array of chat messages
//! (`[{"role", "content"}, …]`), or an object holding one (`{"messages":
//! […]}`, optionally with `id`, `model` and `title`), as many tools and
//! scripts save them. One file is one session.
//!
//! A session takes the document's provider ID, or the input's content
//! address. Messages without a provider ID are named by content.

use polylogue_model::JsonExt;
/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("openai-chat", 3);

use crate::document::first_byte;
use crate::document::{Sink, first_key, message_id, session_id};
use crate::export::{ExportParser, ExportState, ItemSink, ScanError, ScanStats};
use crate::fields::ExpectedType as T;
use crate::fields::{Fields, Rule};
use crate::parse::{Output, Parse};
use crate::{RecordOutcome, Records};
use polylogue_model::{
    Attachment, AttachmentDirection, Block, Json, Message, PromptKind, Role, Session, SessionKind,
    TitleSource, ToolAction, ToolOutcome, Usage,
};
use std::path::Path;

pub const ORIGIN: &str = "openai-chat";

/// An array whose first message opens with `role`, or an object whose first
/// key is `messages`.
pub fn recognize(path: &Path, head: &crate::document::Head<'_>) -> bool {
    let head = head.bytes;
    let json = path.extension().is_some_and(|e| e == "json");
    json && matches!(
        (first_byte(head), first_key(head)),
        (Some(b'['), Some("role")) | (Some(b'{'), Some("messages"))
    )
}

pub fn open(_path: &Path) -> Option<Parse> {
    Some(Parse::Export(Box::new(OpenAiChat {
        state: ChatState::default(),
    })))
}

pub(crate) struct OpenAiChat {
    state: ChatState,
}

#[derive(Default)]
struct ChatState {
    metadata: Option<(String, Json)>,
    session: Option<polylogue_model::SessionId>,
    model: Option<String>,
    previous: Option<polylogue_model::MessageId>,
    position: u64,
}

static DOCUMENT_FIELDS: Fields = Fields::new(
    "document",
    &[
        ("messages", Rule::Read(T::Array)),
        ("id", Rule::Read(T::String)),
        ("model", Rule::Read(T::String)),
        ("title", Rule::Read(T::String)),
    ],
);

static MESSAGE_FIELDS: Fields = Fields::new(
    "message",
    &[
        ("id", Rule::Read(T::String)),
        ("tool_calls[].id", Rule::Read(T::String)),
        ("tool_calls[].type", Rule::Read(T::String)),
        ("tool_calls[].function.name", Rule::Read(T::String)),
        (
            "tool_calls[].function.arguments",
            Rule::ReadWhole("complete parsed tool input"),
        ),
        ("function_call.name", Rule::Read(T::String)),
        (
            "function_call.arguments",
            Rule::Kept("complete parsed tool input"),
        ),
        ("content[].type", Rule::Read(T::String)),
        ("content[].text", Rule::Read(T::String)),
        ("content[].image_url.url", Rule::Read(T::String)),
        ("role", Rule::Read(T::String)),
        ("content", Rule::Read(T::StringOrArray)),
        (
            "name",
            Rule::Kept("the speaker's name in a multi-party chat"),
        ),
        ("tool_calls", Rule::Read(T::Array)),
        ("tool_call_id", Rule::Read(T::String)),
        ("reasoning", Rule::Read(T::StringOrArray)),
        ("reasoning_content", Rule::Read(T::StringOrArray)),
        ("refusal", Rule::Read(T::String)),
        ("function_call", Rule::Read(T::Object)),
    ],
);

impl ExportParser for OpenAiChat {
    fn scan(
        &mut self,
        input: &str,
        reader: &mut dyn crate::export::Input,
        item: &mut dyn ItemSink,
    ) -> Result<ScanStats, ScanError> {
        self.state = ChatState::default();
        let (metadata, stats) =
            crate::export::scan_array_or_nested(reader, &["messages"], |range, raw| {
                item.push(range, Default::default(), raw.get().as_bytes())
            })?;
        self.state.metadata = Some((format!("~{input}"), metadata));
        Ok(stats)
    }
    fn begin(
        &mut self,
        length: u64,
        _first: Option<&[u8]>,
    ) -> Result<Option<crate::parse::ParseStep>, String> {
        let (fallback, doc) = self
            .state
            .metadata
            .take()
            .ok_or("chat metadata not scanned")?;
        let mut output = Output::default();
        let mut records = Records::default();
        self.start_session(
            &doc,
            &fallback,
            &mut Sink::new(&mut output, &mut records, 0..length),
        );
        Ok(Some(crate::parse::ParseStep {
            output,
            counts: records.finish().map_err(|e| e.to_string())?,
            start: 0,
            consumed: length,
            repeats_whole_conversations: false,
        }))
    }
    fn item(
        &mut self,
        bytes: &[u8],
        sink: &mut Sink<'_>,
        _: &mut dyn ExportState,
    ) -> Result<(), String> {
        let m: Json = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        let m = &m;
        let Some(sid) = self.state.session.clone() else {
            return Ok(());
        };
        let i = self.state.position;
        self.state.position += 1;
        let kind = m
            .str("role")
            .filter(|s| !s.is_empty())
            .unwrap_or("?")
            .to_owned();
        sink.records.fields(&kind, m, &MESSAGE_FIELDS);
        let role = match kind.as_str() {
            "user" => Role::User,
            "assistant" => Role::Assistant,
            "system" | "developer" => Role::System,
            // A tool's answer reaches the model in the user's turn.
            "tool" | "function" => Role::User,
            other => {
                sink.records.record(
                    &kind,
                    &RecordOutcome::unreadable(format!("unknown role {other}")),
                );
                return Ok(());
            }
        };
        let mut blocks = blocks(m, role, &mut sink.out.blobs);
        if blocks.is_empty() {
            sink.records
                .record(&kind, &RecordOutcome::skipped("a message with no content"));
            return Ok(());
        }
        let (id, id_kind) = match m.str("id").filter(|s| !s.is_empty()) {
            Some(native) => (message_id(ORIGIN, native), polylogue_model::IdKind::Native),
            None => (
                crate::content_ids::named_blocks(&sid, role, &mut blocks, i),
                polylogue_model::IdKind::Content,
            ),
        };
        let Some(id) = id else {
            sink.records
                .record(&kind, &RecordOutcome::unreadable("unusable message ID"));
            return Ok(());
        };
        let harness = matches!(kind.as_str(), "tool" | "function");
        let message = {
            let (at, time_accuracy) = crate::time::parts(None);
            Message {
                id: id.clone(),
                session: sid.clone(),
                parent: self.state.previous.replace(id),
                role,
                at,
                at_quality: time_accuracy.quality,
                at_precision: time_accuracy.precision,
                at_until: time_accuracy.until,
                model: (role == Role::Assistant)
                    .then(|| self.state.model.clone())
                    .flatten(),
                prompt_kind: (role == Role::User).then_some(if harness {
                    PromptKind::Harness
                } else {
                    PromptKind::Prose
                }),
                blocks,
                usage: Usage::default(),
                stop_reason: None,
                reported_cost_usd: None,
                duration_ms: None,
                attrs: crate::fields::attributes(m, &MESSAGE_FIELDS),
                production: Default::default(),
            }
        };
        sink.push_message(id_kind, message);
        sink.records.record(&kind, &RecordOutcome::Used);
        Ok(())
    }
}

impl OpenAiChat {
    fn start_session(&mut self, doc: &Json, fallback: &str, sink: &mut Sink<'_>) {
        let header = match doc {
            Json::Array(_) => None,
            Json::Object(_) => match doc.array("messages") {
                Some(_) => Some(doc),
                None => {
                    return sink
                        .records
                        .record("chat", &RecordOutcome::unreadable("no messages array"));
                }
            },
            _ => {
                return sink
                    .records
                    .record("chat", &RecordOutcome::unreadable("not an array or object"));
            }
        };
        if let Some(h) = header {
            sink.records.fields("chat", h, &DOCUMENT_FIELDS);
        }
        let native = header
            .and_then(|h| h.str("id").filter(|s| !s.is_empty()))
            .unwrap_or(fallback);
        let Some(sid) = session_id(ORIGIN, native) else {
            return sink
                .records
                .record("chat", &RecordOutcome::unreadable("unusable session name"));
        };
        let mut session = Session::new(sid.clone(), SessionKind::Main);
        if let Some(title) = header.and_then(|h| h.str("title").filter(|s| !s.is_empty())) {
            session.offer_title(title, TitleSource::Generated);
        }
        sink.out.sessions.push(session);
        sink.records.record("chat", &RecordOutcome::Used);
        self.state.session = Some(sid);
        self.state.model =
            header.and_then(|h| h.str("model").filter(|s| !s.is_empty()).map(str::to_owned));
    }
}

/// The blocks of one chat message. Inline image bytes (`data:` URLs) go to
/// `blobs`.
pub(crate) fn blocks(
    m: &Json,
    role: Role,
    blobs: &mut Vec<crate::parse::ExtractedBlob>,
) -> Vec<Block> {
    let mut blocks = Vec::new();
    for key in ["reasoning_content", "reasoning"] {
        if let Some(text) = m.str(key).filter(|s| !s.is_empty()) {
            blocks.push(Block::Thinking {
                summary: None,
                text: Some(text.to_owned()),
                signature: None,
                redacted: false,
            });
        }
    }
    let direction = if role == Role::User {
        AttachmentDirection::Input
    } else {
        AttachmentDirection::Output
    };
    let mut content = Vec::new();
    match m.get("content") {
        Some(Json::String(text)) if !text.is_empty() => {
            content.push(Block::Text { text: text.clone() })
        }
        Some(Json::Array(parts)) => {
            for p in parts {
                match p.str("type").filter(|s| !s.is_empty()) {
                    Some("text") | Some("input_text") | Some("output_text") => {
                        if let Some(text) = p.str("text").filter(|s| !s.is_empty()) {
                            content.push(Block::Text {
                                text: text.to_owned(),
                            });
                        }
                    }
                    Some("image_url") => {
                        let url = p
                            .pointer("/image_url/url")
                            .or_else(|| p.get("image_url"))
                            .and_then(Json::as_str);
                        content.push(Block::Image(image(url, direction, blobs)));
                    }
                    Some(other) => content.push(Block::Other {
                        type_name: other.to_owned(),
                        data: p.clone(),
                    }),
                    None => {}
                }
            }
        }
        _ => {}
    }
    if let Some(call_id) = m.str("tool_call_id").filter(|s| !s.is_empty()) {
        // A tool's answer: its text is the output, its images and files the
        // result's attachments, and any other part its data.
        let mut attachments = Vec::new();
        let mut texts = Vec::new();
        let mut other = Vec::new();
        for block in content {
            match block {
                Block::Text { text } => texts.push(text),
                Block::Image(a) | Block::File(a) => attachments.push(a),
                Block::Other { data, .. } => other.push(data),
                _ => {}
            }
        }
        blocks.push(Block::ToolResult {
            reported_duration_ms: None,
            call_id: Some(call_id.to_owned()),
            outcome: ToolOutcome::Unknown {
                reason: polylogue_model::UnknownReason::StatusFieldUnreadable,
            },
            output: Some(texts.join("\n")),
            data: (!other.is_empty()).then_some(Json::Array(other)),
            attachments,
        });
    } else {
        blocks.extend(content);
    }
    if let Some(refusal) = m.str("refusal").filter(|s| !s.is_empty()) {
        blocks.push(Block::Other {
            type_name: "refusal".into(),
            data: Json::String(refusal.to_owned()),
        });
    }
    let calls = m.array("tool_calls").cloned().unwrap_or_default();
    // The older single call; `null` states that there is none.
    let older = m
        .get("function_call")
        .filter(|f| f.is_object())
        .map(|f| serde_json::json!({"function": f}));
    if let Some(malformed) = m
        .get("function_call")
        .filter(|f| !f.is_null() && !f.is_object())
    {
        blocks.push(Block::Other {
            type_name: "function_call".into(),
            data: malformed.clone(),
        });
    }
    for call in calls.iter().chain(older.iter()) {
        let function = call.get("function").cloned().unwrap_or(Json::Null);
        let input = function
            .str("arguments")
            .and_then(|a| serde_json::from_str(a).ok())
            .or_else(|| function.get("arguments").cloned())
            .unwrap_or(Json::Null);
        blocks.push(Block::ToolCall {
            written_text: None,
            run_by_script: false,
            call_id: call.str("id").filter(|s| !s.is_empty()).map(str::to_owned),
            tool: function
                .str("name")
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
            action: ToolAction::Other,
            input,
            command: None,
            path: None,
        });
    }
    blocks
}

/// An image a message gives by URL. A `data:` URL carries the bytes
/// themselves: they are decoded into a blob, or the attachment says why
/// they could not be; any other URL is kept as the image's address.
fn image(
    url: Option<&str>,
    direction: AttachmentDirection,
    blobs: &mut Vec<crate::parse::ExtractedBlob>,
) -> Attachment {
    let mut attachment = Attachment {
        direction,
        ..Attachment::default()
    };
    match url.and_then(|u| u.strip_prefix("data:")) {
        Some(data) => {
            let (header, payload) = data.split_once(',').unwrap_or((data, ""));
            let mut params = header.split(';');
            attachment.media_type = params.next().filter(|m| !m.is_empty()).map(str::to_owned);
            let decoded = if params.any(|p| p == "base64") {
                crate::inline_bytes::decode_bytes(Some(payload))
            } else {
                Err(polylogue_model::AttachmentFailure::InvalidBase64)
            };
            crate::inline_bytes::attach(&mut attachment, decoded, blobs);
        }
        None => attachment.url = url.filter(|u| !u.is_empty()).map(str::to_owned),
    }
    attachment
}

#[cfg(test)]
mod tests;
