//! claude.ai conversations: the export's `conversations.json` (an array),
//! and the same conversation JSON a browser capture carries. Claude Design
//! chats (`design_chats/<uuid>.json` in the export) are a separate origin,
//! `claude-design`, read here too.
//!
//! A conversation is a tree by `parent_message_uuid`; every branch is
//! kept. Content blocks follow the Anthropic message format (text,
//! thinking, tool use and results); claude.ai runs some tools itself, so a
//! tool result can sit in the assistant message that made the call.

use polylogue_model::JsonExt;
/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("claude-ai", 6);
pub const DESIGN_PART: crate::origin::ParserPart =
    crate::origin::ParserPart::new("claude-design", 2);

mod fields;
mod sidecars;

use crate::fields::ExpectedType as T;

use crate::RecordOutcome;
use crate::document::first_byte;
use crate::document::{Sink, first_key, message_id, session_id, time_of};
use crate::fields::{Fields, Rule};
use crate::inline_bytes::{self, InlineDescriptor};
use crate::parse::{DocumentParser, ExtractedBlob, Parse};
use polylogue_model::{
    Attachment, AttachmentDirection, BlobHash, Block, Document, DocumentId, DocumentPurpose, Event,
    IdKind, Json, Message, MessageId, NativeId, PromptKind, Role, Session, SessionId, SessionKind,
    TitleSource, ToolAction, ToolOutcome,
};
use std::collections::{HashMap, HashSet};
use std::path::Path;

pub const ORIGIN: &str = "claude-ai";
pub(crate) const DESIGN_ORIGIN: &str = "claude-design";

/// The parent the export writes for a conversation's first message.
const ROOT_PARENT: &str = "00000000-0000-4000-8000-000000000000";

/// `conversations.json` whose conversations start with `uuid` (ChatGPT's
/// export has the same name and never does).
///
/// One conversation alone (`uuid` and `chat_messages`) is recognized
/// whatever the file is named, once the whole document is read. A project
/// read whole names itself by its `docs` or `prompt_template`; its path alone
/// does not.
pub fn recognize(path: &Path, head: &crate::document::Head<'_>) -> bool {
    use crate::document::{Kind, ShapeKey};
    if head.shape.is_some()
        && head.holds(ShapeKey::Uuid, Kind::String)
        && head.holds(ShapeKey::ChatMessages, Kind::Array)
    {
        return true;
    }
    if sidecars::recognize(path, head.bytes) {
        return head.shape.is_none()
            || !project_path(path)
            || (head.holds(ShapeKey::Uuid, Kind::String)
                && (head.has(ShapeKey::Docs) || head.has(ShapeKey::PromptTemplate)));
    }
    let head = head.bytes;
    let named = path.extension().is_some_and(|ext| ext == "json");
    named && first_byte(head) == Some(b'[') && first_key(head) == Some("uuid")
}

/// A project of the export: `projects.json`, or a file under `projects/`.
/// Its path alone declares no export around it.
pub(crate) fn project_path(path: &Path) -> bool {
    path.extension()
        .is_some_and(|extension| extension == "json")
        && (path.file_name().is_some_and(|name| name == "projects.json")
            || path
                .parent()
                .and_then(Path::file_name)
                .is_some_and(|name| name == "projects"))
}

pub fn open(path: &Path) -> Option<Parse> {
    sidecars::open(path).or_else(|| Some(Parse::Export(Box::new(Export))))
}

/// `design_chats/<uuid>.json`: one Claude Design chat.
pub(crate) fn recognize_design(path: &Path, head: &crate::document::Head<'_>) -> bool {
    use crate::document::{Kind, ShapeKey};
    in_design_dir(path)
        && head.top() == Some(Kind::Object)
        && head.holds(ShapeKey::Uuid, Kind::String)
}

pub(crate) fn open_design(path: &Path) -> Option<Parse> {
    in_design_dir(path).then(|| Parse::Document(Box::new(Design)))
}

fn in_design_dir(path: &Path) -> bool {
    let is_json = path.extension().is_some_and(|e| e == "json");
    let dir = path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str());
    is_json && dir == Some("design_chats")
}

pub struct Export;

fn activity_at(raw: &[u8]) -> Option<i64> {
    // The conversation's update or create time, else the newest
    // time of one of its messages.
    #[derive(serde::Deserialize)]
    struct Timed {
        created_at: Option<Json>,
    }
    #[derive(serde::Deserialize)]
    struct Header {
        updated_at: Option<Json>,
        created_at: Option<Json>,
        #[serde(default)]
        chat_messages: Vec<Timed>,
    }
    let header = serde_json::from_slice::<Header>(raw).ok()?;
    let at = header.updated_at.as_ref().and_then(time_of);
    at.or_else(|| header.created_at.as_ref().and_then(time_of))
        .or_else(|| {
            header
                .chat_messages
                .iter()
                .filter_map(|m| m.created_at.as_ref().and_then(time_of))
                .max_by_key(|at| at.unix_ms())
        })
        .map(crate::time::SourceTime::unix_ms)
}

impl crate::export::ExportParser for Export {
    fn scan(
        &mut self,
        _: &str,
        reader: &mut dyn crate::export::Input,
        item: &mut dyn crate::export::ItemSink,
    ) -> Result<crate::export::ScanStats, crate::export::ScanError> {
        crate::export::scan_array_or_object(reader, |range, raw| {
            item.push(
                range,
                crate::export::ItemOrder {
                    newest_at: activity_at(raw.get().as_bytes()),
                    ..Default::default()
                },
                raw.get().as_bytes(),
            )
        })
    }

    fn item(
        &mut self,
        bytes: &[u8],
        sink: &mut Sink<'_>,
        _: &mut dyn crate::export::ExportState,
    ) -> Result<(), String> {
        let value: Json = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        let value = &value;
        conversation(value, sink);
        Ok(())
    }
}

static MESSAGE_FIELDS: Fields = Fields::new(
    "claude_message",
    &[
        ("content[].remaining", Rule::Read(T::Number)),
        ("attachments[].file_name", Rule::Read(T::String)),
        ("attachments[].file_type", Rule::Read(T::String)),
        ("attachments[].file_size", Rule::Read(T::Number)),
        ("attachments[].extracted_content", Rule::Read(T::String)),
        ("attachments[].file_uuid", Rule::Read(T::String)),
        ("attachments[].id", Rule::Read(T::String)),
        ("attachments[].file_kind", Rule::Read(T::String)),
        ("files[].file_name", Rule::Read(T::String)),
        ("files[].file_type", Rule::Read(T::String)),
        ("files[].file_size", Rule::Read(T::Number)),
        ("files[].size_bytes", Rule::Read(T::Number)),
        ("files[].extracted_content", Rule::Read(T::String)),
        ("files[].file_uuid", Rule::Read(T::String)),
        ("files[].uuid", Rule::Read(T::String)),
        ("files[].file_kind", Rule::Read(T::String)),
        ("files_v2[].file_name", Rule::Read(T::String)),
        ("files_v2[].file_type", Rule::Read(T::String)),
        ("files_v2[].file_size", Rule::Read(T::Number)),
        ("files_v2[].size_bytes", Rule::Read(T::Number)),
        ("files_v2[].extracted_content", Rule::Read(T::String)),
        ("files_v2[].file_uuid", Rule::Read(T::String)),
        ("files_v2[].uuid", Rule::Read(T::String)),
        ("files_v2[].file_kind", Rule::Read(T::String)),
        ("content[].type", Rule::Read(T::String)),
        ("content[].text", Rule::Read(T::String)),
        ("content[].thinking", Rule::Read(T::String)),
        ("content[].signature", Rule::Read(T::String)),
        ("content[].thinking_hidden", Rule::Read(T::Boolean)),
        (
            "content[].summaries",
            Rule::ReadWhole("summaries in indexed block attributes"),
        ),
        (
            "content[].citations",
            Rule::ReadWhole("citation blocks and indexed attributes"),
        ),
        (
            "content[].start_timestamp",
            Rule::ReadWhole("indexed block time"),
        ),
        (
            "content[].stop_timestamp",
            Rule::ReadWhole("indexed block time"),
        ),
        (
            "content[].cut_off",
            Rule::ReadWhole("message content attributes: the block was cut off"),
        ),
        (
            "content[].flags",
            Rule::ReadWhole("message content attributes"),
        ),
        (
            "content[].display_content",
            Rule::ReadWhole("message content attributes: the call as displayed"),
        ),
        ("content[].id", Rule::Read(T::String)),
        ("content[].name", Rule::Read(T::String)),
        (
            "content[].input",
            Rule::ReadWhole("tool input in call block"),
        ),
        (
            "content[].content",
            Rule::ReadWhole("complete structured tool content"),
        ),
        ("content[].tool_use_id", Rule::Read(T::String)),
        ("content[].is_error", Rule::Read(T::Boolean)),
        (
            "content[].structured_content",
            Rule::ReadWhole("structured tool result"),
        ),
        ("content[].source.type", Rule::Read(T::String)),
        ("content[].source.media_type", Rule::Read(T::String)),
        ("content[].source.data", Rule::Read(T::String)),
        ("content[].source.url", Rule::Read(T::String)),
        ("uuid", Rule::Read(T::String)),
        ("text", Rule::Read(T::String)),
        ("content", Rule::Read(T::StringOrArray)),
        ("sender", Rule::Read(T::String)),
        ("index", Rule::Kept("the provider's message index")),
        ("created_at", Rule::Read(T::StringOrNumber)),
        (
            "updated_at",
            Rule::Excluded("edit time; the creation time orders messages"),
        ),
        (
            "edited_at",
            Rule::Excluded("edit time; the creation time orders messages"),
        ),
        // The model that wrote this message; it overrides the conversation's.
        ("model", Rule::Read(T::String)),
        (
            "metadata",
            Rule::Kept("message settings such as the thinking configuration"),
        ),
        (
            "truncated",
            Rule::Kept("the export marks a message it shortened"),
        ),
        ("attachments", Rule::Read(T::Array)),
        ("files", Rule::Read(T::Array)),
        ("files_v2", Rule::Read(T::Array)),
        (
            "sync_sources",
            Rule::Kept("connected drive and repository sources"),
        ),
        ("parent_message_uuid", Rule::Read(T::String)),
        ("stop_reason", Rule::Read(T::String)),
        ("input_mode", Rule::Kept("how the prompt was entered")),
        ("compaction_summary", Rule::Read(T::Array)),
        ("compaction_summary[].type", Rule::Read(T::String)),
        ("compaction_summary[].text", Rule::Read(T::String)),
        (
            "compaction_summary[].citations",
            Rule::ReadWhole("summary block citation metadata"),
        ),
    ],
)
.shape(
    &[],
    &[
        crate::fields::KnownKinds {
            path: "sender",
            values: &["human", "assistant"],
        },
        crate::fields::KnownKinds {
            path: "content[].type",
            values: &[
                "text",
                "voice_note",
                "thinking",
                "tool_use",
                "tool_result",
                "image",
                "document",
                "token_budget",
            ],
        },
    ],
);

static CONVERSATION_FIELDS: Fields = Fields::new(
    "claude_conversation",
    &[
        ("", Rule::Kept("conversation settings event")),
        ("uuid", Rule::Read(T::String)),
        ("name", Rule::Read(T::String)),
        ("created_at", Rule::Read(T::StringOrNumber)),
        ("updated_at", Rule::Read(T::StringOrNumber)),
        ("chat_messages", Rule::Read(T::Array)),
    ],
);

/// One claude.ai conversation object, shared with browser captures.
pub(crate) fn conversation(conv: &Json, sink: &mut Sink<'_>) {
    let Some(native) = conv.text("uuid") else {
        sink.records
            .record("conversation", &RecordOutcome::unreadable("no uuid"));
        return;
    };
    let Some(sid) = session_id(ORIGIN, native) else {
        sink.records
            .record("conversation", &RecordOutcome::unreadable("unusable uuid"));
        return;
    };
    let Some(messages) = conv.array("chat_messages") else {
        sink.records.record(
            "conversation",
            &RecordOutcome::unreadable("no chat_messages"),
        );
        return;
    };
    let mut session = Session::new(sid.clone(), SessionKind::Main);
    if let Some(name) = conv.text("name") {
        session.offer_title(name, TitleSource::Generated);
    }
    if let Some(summary) = conv.text("summary") {
        session.offer_title(summary, TitleSource::Summary);
    }
    if let Some(at) = conv.get("created_at").and_then(time_of) {
        session.offer_start(at);
    }
    sink.out.sessions.push(session);
    sink.records.record("conversation", &RecordOutcome::Used);

    // Account, project, settings and model are kept whole as one event.
    if let Some(obj) = conv.as_object() {
        let settings: serde_json::Map<String, Json> = obj
            .iter()
            .filter(|(k, _)| k.as_str() != "chat_messages")
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        sink.push_event(Event::new(
            Some(sid.clone()),
            "conversation_settings",
            conv.get("updated_at").and_then(time_of),
            Json::Object(settings),
        ));
    }

    sink.records.fields(
        "conversation",
        &crate::fields::header(conv, &["chat_messages"]),
        &CONVERSATION_FIELDS,
    );
    let model = conv.text("model").map(str::to_owned);
    let mut stated_messages = HashSet::new();
    let mut refused = crate::document::RefusedMessages::default();
    for m in messages.iter() {
        if sender_role(m.str("sender").unwrap_or("")).is_none()
            && let Some(uuid) = m.text("uuid")
        {
            refused.insert(uuid, stated_parent(m));
        }
    }
    for (i, m) in messages.iter().enumerate() {
        // A compaction summary occupies the place immediately before its
        // message. They can have the same content and need distinct positions.
        let position = i as u64 * 2;
        let kind = m.text("sender").unwrap_or("?").to_owned();
        sink.records.fields(&kind, m, &MESSAGE_FIELDS);
        match message(
            &sid,
            position + 1,
            m,
            model.as_deref(),
            &refused,
            &mut stated_messages,
            &mut sink.out.blobs,
        ) {
            Ok((mut msg, id_kind, first_statement)) => {
                // Summaries are readable messages; the boundary names that
                // message and preserves the provider's replacement context.
                if let Some(summary) = m
                    .array("compaction_summary")
                    .filter(|parts| !parts.is_empty())
                {
                    let mut blocks: Vec<_> = summary
                        .iter()
                        .filter_map(|part| {
                            part.text("text").map(|text| Block::Text {
                                text: text.to_owned(),
                            })
                        })
                        .collect();
                    let summary_id = (!blocks.is_empty())
                        .then(|| {
                            crate::content_ids::named_blocks(
                                &sid,
                                Role::User,
                                &mut blocks,
                                position,
                            )
                        })
                        .flatten();
                    if let Some(id) = &summary_id {
                        let mut summary_message = context_summary(
                            sid.clone(),
                            id.clone(),
                            msg.parent.clone(),
                            msg.source_time(),
                            blocks,
                        );
                        let details = content_details(summary);
                        if !details.is_empty() {
                            summary_message
                                .attrs
                                .insert("content".into(), Json::Array(details));
                        }
                        sink.push_message(IdKind::Content, summary_message);
                    }
                    sink.push_event(Event {
                        after: msg.parent.clone(),
                        ..Event::new(
                            Some(sid.clone()),
                            "compaction",
                            msg.source_time(),
                            serde_json::to_value(polylogue_model::CompactionBoundary {
                                summary: summary_id,
                                ..Default::default()
                            })
                            .expect("boundary is JSON"),
                        )
                    });
                }
                // Compaction boundaries are separate observations. Each
                // native message takes its first array statement.
                if first_statement {
                    for document in attachment_documents(m, &msg, id_kind, i) {
                        sink.push_document(document);
                    }
                    // The attachment text participates in content naming and
                    // is read from its document after the message is named.
                    msg.blocks.retain(|block| {
                        !matches!(block, Block::Other { type_name, .. } if type_name == "attachment_text")
                    });
                    sink.push_message(id_kind, msg);
                }
                sink.records.record(&kind, &RecordOutcome::Used);
            }
            Err(d) => sink.records.record(&kind, &d),
        }
    }
    if let Some(leaf) = conv.text("current_leaf_message_uuid")
        && let Some(id) = message_id(ORIGIN, leaf)
    {
        sink.push_event(Event {
            after: Some(id),
            ..Event::new(Some(sid), "active_leaf", None, Json::Null)
        });
    }
}

/// What a sender says: author, prompt kind and attachment direction;
/// `None` for a sender this reader does not know.
fn sender_role(sender: &str) -> Option<(Role, Option<PromptKind>, AttachmentDirection)> {
    match sender {
        "human" => Some((
            Role::User,
            Some(PromptKind::Prose),
            AttachmentDirection::Input,
        )),
        "assistant" => Some((Role::Assistant, None, AttachmentDirection::Output)),
        _ => None,
    }
}

/// The parent a message names; the export's root placeholder names none.
fn stated_parent(m: &Json) -> Option<&str> {
    m.text("parent_message_uuid").filter(|p| *p != ROOT_PARENT)
}

fn message(
    sid: &SessionId,
    position: u64,
    m: &Json,
    model: Option<&str>,
    refused: &crate::document::RefusedMessages<'_>,
    stated_messages: &mut HashSet<MessageId>,
    blobs: &mut Vec<ExtractedBlob>,
) -> Result<(Message, IdKind, bool), RecordOutcome> {
    let (role, prompt_kind, direction) = match m.text("sender") {
        Some(sender) => sender_role(sender)
            .ok_or_else(|| RecordOutcome::unreadable(format!("unknown role {sender}")))?,
        None => return Err(RecordOutcome::unreadable("no sender")),
    };
    let native = m
        .text("uuid")
        .map(|uuid| {
            message_id(ORIGIN, uuid).ok_or_else(|| RecordOutcome::unreadable("unusable uuid"))
        })
        .transpose()?;
    let first_statement = native
        .as_ref()
        .is_none_or(|id| stated_messages.insert(id.clone()));
    let mut blocks = Vec::new();
    let mut media = InlineMedia::default();
    if first_statement {
        media.collect(m, blobs);
        blocks = conversation_blocks(m, direction, &media);
    }
    let (id, id_kind) = match native {
        Some(id) => (id, IdKind::Native),
        None => (
            crate::content_ids::named_blocks(sid, role, &mut blocks, position)
                .ok_or_else(|| RecordOutcome::unreadable("unusable uuid"))?,
            IdKind::Content,
        ),
    };
    blobs.extend(media.blobs);
    let parent = refused
        .parent(stated_parent(m))
        .and_then(|p| message_id(ORIGIN, p));
    Ok({
        let message = Message {
            parent,
            model: (role == Role::Assistant)
                .then(|| {
                    m.text("model")
                        .map(str::to_owned)
                        .or_else(|| model.map(str::to_owned))
                })
                .flatten(),
            prompt_kind,
            blocks,
            stop_reason: m.text("stop_reason").map(str::to_owned),
            attrs: if first_statement {
                content_attrs(m)
            } else {
                Default::default()
            },
            ..Message::new(id, sid.clone(), role, m.get("created_at").and_then(time_of))
        };
        (message, id_kind, first_statement)
    })
}

fn conversation_blocks(
    m: &Json,
    direction: AttachmentDirection,
    media: &InlineMedia,
) -> Vec<Block> {
    let mut blocks = Vec::new();
    if let Some(text) = m.text("content") {
        blocks.push(Block::Text {
            text: text.to_owned(),
        });
    }
    for (position, b) in m.array("content").into_iter().flatten().enumerate() {
        if let Some(block) = content_block(b, direction, media) {
            blocks.push(block);
        }
        if let Some(citations) = b
            .get("citations")
            .filter(|value| !value.is_null() && !value.as_array().is_some_and(Vec::is_empty))
        {
            blocks.push(Block::Other {
                type_name: "citations".into(),
                data: serde_json::json!({"block":position,"citations":citations}),
            });
        }
    }
    // Older exports carry only the flat text, and content whose blocks all
    // hold nothing (an empty text block) does not hide it.
    if blocks.is_empty()
        && let Some(text) = m.text("text").map(str::to_owned)
    {
        blocks.push(Block::Text { text });
    }
    blocks.extend(attachments(m, direction));
    blocks
}

fn content_attrs(message: &Json) -> serde_json::Map<String, Json> {
    let mut attrs = crate::fields::attributes(message, &MESSAGE_FIELDS);
    if let Some(value) = message.get("metadata") {
        attrs.insert("metadata".into(), value.clone());
    }
    let details = message
        .array("content")
        .map(|parts| content_details(parts))
        .unwrap_or_default();
    if !details.is_empty() {
        attrs.insert("content".into(), Json::Array(details));
    }
    attrs
}

fn content_details(parts: &[Json]) -> Vec<Json> {
    parts
        .iter()
        .enumerate()
        .filter_map(|(position, block)| {
            let fields: serde_json::Map<String, Json> = block
                .as_object()?
                .iter()
                .filter(|(key, _)| {
                    !matches!(
                        key.as_str(),
                        "type" | "text" | "thinking" | "signature" | "input" | "content" | "source"
                    )
                })
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect();
            (!fields.is_empty()).then(|| serde_json::json!({"position":position,"fields":fields}))
        })
        .collect()
}

/// One content block. Provider-only kinds remain structured index blocks.
fn content_block(b: &Json, direction: AttachmentDirection, media: &InlineMedia) -> Option<Block> {
    let kind = b.text("type").unwrap_or("");
    Some(match kind {
        "text" | "voice_note" => Block::Text {
            text: b.text("text").map(str::to_owned)?,
        },
        "thinking" => {
            // Summaries are written for display; when the reasoning itself
            // is withheld they are all that remains of it.
            let summaries: Vec<&str> = b
                .array("summaries")
                .into_iter()
                .flatten()
                .filter_map(|s| s.text("summary").or_else(|| s.text("text")))
                .collect();
            Block::Thinking {
                text: b.text("thinking").map(str::to_owned),
                summary: (!summaries.is_empty()).then(|| summaries.join("\n")),
                signature: b.text("signature").map(str::to_owned),
                redacted: b.bool("thinking_hidden") == Some(true),
            }
        }
        "tool_use" => Block::ToolCall {
            written_text: None,
            run_by_script: false,
            call_id: b.text("id").map(str::to_owned),
            tool: b.text("name").map(str::to_owned),
            action: action(b.text("name").unwrap_or("")),
            input: b.get("input").cloned().unwrap_or(Json::Null),
            command: b
                .pointer("/input/command")
                .and_then(Json::as_str)
                .map(str::to_owned),
            path: b
                .pointer("/input/path")
                .or_else(|| b.pointer("/input/file_path"))
                .and_then(Json::as_str)
                .map(str::to_owned),
        },
        "image" => Block::Image(media_attachment(b, direction, media)),
        "document" => Block::File(media_attachment(b, direction, media)),
        "tool_result" => tool_result(b, direction, media),

        other => Block::Other {
            type_name: other.to_owned(),
            data: b.clone(),
        },
    })
}

fn media_attachment(
    block: &Json,
    direction: AttachmentDirection,
    media: &InlineMedia,
) -> Attachment {
    let mut attachment = Attachment {
        name: block
            .text("name")
            .map(str::to_owned)
            .or_else(|| block.text("title").map(str::to_owned)),
        media_type: block
            .pointer("/source/media_type")
            .and_then(Json::as_str)
            .map(str::to_owned),
        url: block
            .pointer("/source/url")
            .and_then(Json::as_str)
            .map(str::to_owned),
        direction,
        ..Attachment::default()
    };
    if let Some(decoded) = media.descriptors.get(&std::ptr::from_ref(block)) {
        inline_bytes::describe(&mut attachment, *decoded);
    }
    attachment
}

/// Holds descriptors and new originals while one message is interpreted.
/// Keys identify nodes in that borrowed JSON tree and are never dereferenced.
#[derive(Default)]
struct InlineMedia {
    descriptors: HashMap<*const Json, InlineDescriptor>,
    blobs: Vec<ExtractedBlob>,
}

impl InlineMedia {
    fn collect(&mut self, value: &Json, kept: &[ExtractedBlob]) {
        if matches!(value.str("type"), Some("image" | "document"))
            && let Some(decoded) = value.get("source").and_then(inline_bytes::decode_anthropic)
        {
            let descriptor = decoded.map(|bytes| {
                let hash = BlobHash::of(&bytes);
                let size = bytes.len() as u64;
                if !kept.iter().chain(&self.blobs).any(|blob| blob.hash == hash) {
                    self.blobs.push(ExtractedBlob { hash, size, bytes });
                }
                (hash, size)
            });
            self.descriptors
                .insert(std::ptr::from_ref(value), descriptor);
        }
        match value {
            Json::Array(items) => {
                for item in items {
                    self.collect(item, kept);
                }
            }
            Json::Object(object) => {
                for item in object.values() {
                    self.collect(item, kept);
                }
            }
            _ => {}
        }
    }
}

/// What a claude.ai tool does, by its name.
fn action(tool: &str) -> ToolAction {
    match tool {
        "web_search" | "web_fetch" => ToolAction::Web,
        "repl" | "analysis" => ToolAction::Code,
        "google_drive_search" | "conversation_search" | "recent_chats" => ToolAction::Search,
        _ => ToolAction::Other,
    }
}

fn tool_result(b: &Json, direction: AttachmentDirection, media: &InlineMedia) -> Block {
    let mut texts = Vec::new();
    let mut attachments = Vec::new();
    match b.get("content") {
        Some(Json::String(s)) => texts.push(s.clone()),
        Some(Json::Array(items)) => {
            for item in items {
                match item.text("type") {
                    Some("text") => {
                        if let Some(t) = item.text("text").map(str::to_owned) {
                            texts.push(t);
                        }
                    }
                    Some("image" | "document") => {
                        attachments.push(media_attachment(item, direction, media))
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
    let error = b.bool("is_error") == Some(true);
    let mut structured = b
        .get("structured_content")
        .filter(|v| !v.is_null())
        .cloned();
    if let Some(items) = b.array("content") {
        structured = Some(serde_json::json!({"structured_content":structured,"content":items}));
    }

    Block::ToolResult {
        reported_duration_ms: None,
        call_id: b.text("tool_use_id").map(str::to_owned),
        outcome: if error {
            ToolOutcome::Error { reason: None }
        } else {
            ToolOutcome::Ok
        },
        output: (!texts.is_empty()).then(|| texts.join("\n")),
        data: structured,
        attachments,
        output_file: None,
    }
}

/// A provider extraction is text from a file, independent of its bytes.
/// A filename can repeat within one upload, so preserve each source slot.
fn attachment_documents<'a>(
    raw: &'a Json,
    message: &'a Message,
    id_kind: IdKind,
    message_position: usize,
) -> impl Iterator<Item = Document> + 'a {
    raw.array("attachments")
        .into_iter()
        .flatten()
        .enumerate()
        .filter_map(move |(position, value)| {
            let text = value.text("extracted_content")?;
            let session = message.session.native().as_str();
            let item = message.id.native().as_str();
            let name = format!(
                "attachment:{}:{session}:{}:{item}:{position}",
                session.len(),
                item.len()
            );
            let id = DocumentId::new(message.session.origin().clone(), NativeId::new(&name).ok()?);
            let mut document = Document::new(id, DocumentPurpose::Context);
            document.title = value.text("file_name").map(str::to_owned);
            document.set_time(message.source_time());
            document.metadata = serde_json::json!({
                "session": message.session,
                "message": (id_kind == IdKind::Native).then_some(&message.id),
                "message_position": message_position,
                "attachment_position": position,
                "source_kind": "extracted_attachment",
            });
            document.blocks.push(Block::Text {
                text: text.to_owned(),
            });
            Some(document)
        })
}

/// Uploaded files: `attachments` (with the text claude.ai extracted from
/// them) and `files` (by file UUID).
fn attachments(m: &Json, direction: AttachmentDirection) -> Vec<Block> {
    let mut out = Vec::new();
    for a in m.array("attachments").into_iter().flatten() {
        out.push(Block::File(Attachment {
            name: a.text("file_name").map(str::to_owned),
            media_type: a.text("file_type").map(str::to_owned),
            size: a.u64("file_size"),
            source_id: a
                .text("file_uuid")
                .or_else(|| a.text("id"))
                .map(str::to_owned),
            direction,
            ..Attachment::default()
        }));
        if let Some(text) = a.text("extracted_content").map(str::to_owned) {
            // The text claude.ai read out of the file and gave the model.
            out.push(Block::Other {
                type_name: "attachment_text".into(),
                data: serde_json::json!({"file_name": a.get("file_name"), "text": text}),
            });
        }
    }
    for key in ["files", "files_v2"] {
        for f in m.array(key).into_iter().flatten() {
            let image = f.text("file_kind") == Some("image")
                || f.text("file_type").is_some_and(|t| t.starts_with("image/"));
            let attachment = Attachment {
                name: f.text("file_name").map(str::to_owned),
                media_type: f.text("file_type").map(str::to_owned),
                source_id: f
                    .text("file_uuid")
                    .or_else(|| f.text("uuid"))
                    .map(str::to_owned),
                size: f.u64("file_size").or_else(|| f.u64("size_bytes")),
                direction,
                ..Attachment::default()
            };
            out.push(if image {
                Block::Image(attachment)
            } else {
                Block::File(attachment)
            });
        }
    }
    out
}

/// One Claude Design chat file.
pub(crate) struct Design;

impl DocumentParser for Design {
    fn document(&self, bytes: &[u8], sink: &mut Sink<'_>) {
        let chat = match serde_json::from_slice::<Json>(bytes) {
            Ok(v) if v.is_object() => v,
            Ok(_) => {
                return sink
                    .records
                    .record("chat", &RecordOutcome::unreadable("not an object"));
            }
            Err(e) => {
                return sink.records.record(
                    "chat",
                    &RecordOutcome::unreadable(format!("malformed JSON: {e}")),
                );
            }
        };
        design_chat(&chat, sink);
    }
}

fn design_chat(chat: &Json, sink: &mut Sink<'_>) {
    let Some(sid) = chat.text("uuid").and_then(|u| session_id(DESIGN_ORIGIN, u)) else {
        sink.records
            .record("chat", &RecordOutcome::unreadable("no uuid"));
        return;
    };
    let mut session = Session::new(sid.clone(), SessionKind::Main);
    if let Some(title) = chat.text("title") {
        session.offer_title(title, TitleSource::Generated);
    }
    if let Some(at) = chat.get("created_at").and_then(time_of) {
        session.offer_start(at);
    }
    sink.out.sessions.push(session);
    sink.records.record("chat", &RecordOutcome::Used);
    if let Some(project) = chat.get("project").filter(|p| !p.is_null()) {
        sink.push_event(Event::new(
            Some(sid.clone()),
            "design_project",
            None,
            project.clone(),
        ));
    }
    let mut previous: Option<polylogue_model::MessageId> = None;
    for m in chat.array("messages").into_iter().flatten() {
        let role_name = m.text("role").unwrap_or("?").to_owned();
        let Some(id) = m.text("uuid").and_then(|u| message_id(DESIGN_ORIGIN, u)) else {
            sink.records
                .record(&role_name, &RecordOutcome::unreadable("no uuid"));
            continue;
        };
        let (role, prompt_kind, direction) = match role_name.as_str() {
            "user" => (
                Role::User,
                Some(PromptKind::Prose),
                AttachmentDirection::Input,
            ),
            "assistant" => (Role::Assistant, None, AttachmentDirection::Output),
            other => {
                sink.records.record(
                    other,
                    &RecordOutcome::unreadable(format!("unknown role {other}")),
                );
                continue;
            }
        };
        let mut media = InlineMedia::default();
        media.collect(m, &sink.out.blobs);
        let body = m.get("content").unwrap_or(&Json::Null);
        let mut blocks = Vec::new();
        match body.get("content") {
            Some(Json::String(text)) if !text.is_empty() => {
                blocks.push(Block::Text { text: text.clone() })
            }
            Some(Json::Array(items)) => blocks.extend(
                items
                    .iter()
                    .filter_map(|b| content_block(b, direction, &media)),
            ),
            _ => {}
        }
        for a in body.array("attachments").into_iter().flatten() {
            let mut attachment = media_attachment(a, direction, &media);
            attachment.source_id = a.text("id").map(str::to_owned);
            attachment.name = attachment
                .name
                .or_else(|| a.text("file_name").map(str::to_owned));
            attachment.media_type = attachment.media_type.or_else(|| {
                a.str("type")
                    .or_else(|| a.str("mime_type"))
                    .filter(|kind| !kind.is_empty())
                    .map(str::to_owned)
            });
            let image = attachment
                .media_type
                .as_deref()
                .is_some_and(|kind| kind.starts_with("image/"));
            blocks.push(if image {
                Block::Image(attachment)
            } else {
                Block::File(attachment)
            });
        }
        let message = Message {
            parent: previous.replace(id.clone()),
            prompt_kind,
            blocks,
            ..Message::new(
                id,
                sid.clone(),
                role,
                m.get("created_at")
                    .and_then(time_of)
                    .or_else(|| body.get("timestamp").and_then(time_of)),
            )
        };
        sink.out.blobs.extend(media.blobs);
        sink.push_message(polylogue_model::IdKind::Native, message);
        sink.records.record(&role_name, &RecordOutcome::Used);
    }
}

/// A provider's context summary is harness material, not another model turn.
fn context_summary(
    session: SessionId,
    id: MessageId,
    parent: Option<MessageId>,
    at: Option<polylogue_model::SourceTime>,
    blocks: Vec<polylogue_model::Block>,
) -> polylogue_model::Message {
    polylogue_model::Message {
        parent,
        prompt_kind: Some(polylogue_model::PromptKind::CompactionSummary),
        blocks,
        ..polylogue_model::Message::new(id, session, polylogue_model::Role::User, at)
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod sidecars_tests;
