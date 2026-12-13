//! Grok conversations: the account export, one stored conversation decoded at
//! a time, and the same conversation JSON a browser capture carries (see
//! `browser_capture`). Response order stays as supplied, independently of
//! derived identity hashing.

use polylogue_model::JsonExt;
/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("grok", 3);

mod identity;

use crate::document::{Sink, message_id, session_id};
use crate::export::{ExportParser, ExportState, ItemSink, ScanError, ScanStats};
use crate::fields::ExpectedType as T;
use crate::fields::{Fields, Rule};
use crate::parse::{MessageRow, Output, Parse, ParseStep};
use crate::{RecordOutcome, Records};
use polylogue_model::{
    Attachment, AttachmentDirection, Block, Event, Json, Message, PromptKind, Role, Session,
    SessionKind, TitleSource,
};
use std::collections::HashMap;
use std::path::Path;

pub const ORIGIN: &str = "grok";

/// The account export. Read whole (an import), its structure decides
/// whatever the file is called: a top-level `conversations` array whose first
/// element holds a `conversation` object and a `responses` array. Under the
/// export's own name an empty `conversations` array is enough. From its first
/// bytes alone (a found file), only the export's name and an object qualify.
pub fn recognize(path: &Path, head: &crate::document::Head<'_>) -> bool {
    use crate::document::{Kind, ShapeKey};
    let named = path.file_name().is_some_and(|name| name == EXPORT);
    match head.shape {
        Some(_) => {
            let grok_conversation = head.first_element_holds(
                ShapeKey::Conversations,
                ShapeKey::Conversation,
                Kind::Object,
            ) && head.first_element_holds(
                ShapeKey::Conversations,
                ShapeKey::Responses,
                Kind::Array,
            );
            head.holds(ShapeKey::Conversations, Kind::Array) && (named || grok_conversation)
        }
        None => named && head.top() == Some(Kind::Object),
    }
}

/// The account export's one file.
pub(crate) const EXPORT: &str = "prod-grok-backend.json";

pub fn open(_: &Path) -> Option<Parse> {
    Some(Parse::Export(Box::new(Export::default())))
}

#[derive(Default)]
pub struct Export {
    metadata: Option<Json>,
    conversation_occurrences: HashMap<String, usize>,
}

static EXPORT_FIELDS: Fields = Fields::new("export", &[("conversations", Rule::Read(T::Array))]);
static CONVERSATION_FIELDS: Fields = Fields::new(
    "conversation",
    &[
        ("id", Rule::Read(T::String)),
        ("conversationId", Rule::Read(T::String)),
        ("title", Rule::Read(T::String)),
        ("create_time", Rule::Read(T::StringOrNumber)),
        ("createTime", Rule::Read(T::StringOrNumber)),
    ],
);
static RESPONSE_FIELDS: Fields = Fields::new(
    "response",
    &[
        ("id", Rule::Read(T::String)),
        ("responseId", Rule::Read(T::String)),
        ("sender", Rule::Read(T::String)),
        ("message", Rule::Read(T::String)),
        ("create_time", Rule::Read(T::StringOrNumber)),
        ("createTime", Rule::Read(T::StringOrNumber)),
        ("model", Rule::Read(T::String)),
        ("parentResponseId", Rule::Read(T::String)),
        ("fileAttachmentsMetadata", Rule::Read(T::Array)),
        (
            "fileAttachmentsMetadata[].fileMetadataId",
            Rule::Read(T::String),
        ),
        ("fileAttachmentsMetadata[].fileName", Rule::Read(T::String)),
        (
            "fileAttachmentsMetadata[].fileMimeType",
            Rule::Read(T::String),
        ),
        ("fileAttachmentsMetadata[].fileUri", Rule::Read(T::String)),
        ("imageAttachments", Rule::Read(T::Array)),
        ("imageAttachments[]", Rule::Read(T::StringOrObject)),
        ("imageAttachments[].url", Rule::Read(T::String)),
        ("steps", Rule::ReadWhole("one grok_step block per step")),
    ],
);
static WRAPPER_FIELDS: Fields = Fields::new(
    "wrapper",
    &[
        ("conversation", Rule::Read(T::Object)),
        ("responses", Rule::Read(T::Array)),
    ],
);
static RESPONSE_WRAPPER_FIELDS: Fields =
    Fields::new("response_wrapper", &[("response", Rule::Read(T::Object))]);

fn activity_at(raw: &[u8]) -> Option<i64> {
    let value: Json = serde_json::from_slice(raw).ok()?;
    value
        .array("responses")?
        .iter()
        .filter_map(|entry| {
            let fields = entry.get("response").unwrap_or(entry);
            identity::time(fields).ok().flatten()
        })
        .map(crate::time::SourceTime::unix_ms)
        .max()
}

impl ExportParser for Export {
    fn scan(
        &mut self,
        _input: &str,
        reader: &mut dyn crate::export::Input,
        item: &mut dyn ItemSink,
    ) -> Result<ScanStats, ScanError> {
        self.conversation_occurrences.clear();
        self.metadata = None;
        let (metadata, stats) =
            crate::export::scan_nested_unique(reader, &["conversations"], |range, raw| {
                item.push(
                    range,
                    crate::export::ItemOrder {
                        newest_at: activity_at(raw.get().as_bytes()),
                        ..Default::default()
                    },
                    raw.get().as_bytes(),
                )
            })?;
        self.metadata = Some(metadata);
        Ok(stats)
    }

    fn begin(&mut self, length: u64, _: Option<&[u8]>) -> Result<Option<ParseStep>, String> {
        let metadata = self
            .metadata
            .take()
            .ok_or("Grok export metadata was not scanned")?;
        let mut records = Records::default();
        records.fields("export", &metadata, &EXPORT_FIELDS);
        records.record(
            "export",
            &if metadata.get("conversations").is_some_and(Json::is_array) {
                RecordOutcome::Used
            } else {
                RecordOutcome::unreadable("Grok export has no conversations array")
            },
        );
        Ok(Some(ParseStep {
            output: Output::default(),
            counts: records.finish().map_err(|error| error.to_string())?,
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
        let value: Json = serde_json::from_slice(bytes).map_err(|error| error.to_string())?;
        self.conversation(&value, sink);
        Ok(())
    }
}

impl Export {
    fn conversation(&mut self, value: &Json, sink: &mut Sink<'_>) {
        let Some(conversation) = value.get("conversation").filter(|value| value.is_object()) else {
            sink.records.record(
                "conversation",
                &RecordOutcome::unreadable("no Grok conversation object"),
            );
            return;
        };
        let Some(responses) = value.array("responses") else {
            sink.records.record(
                "conversation",
                &RecordOutcome::unreadable("no Grok responses array"),
            );
            return;
        };
        sink.records.fields(
            "conversation wrapper",
            &crate::fields::header(value, &["conversation", "responses"]),
            &WRAPPER_FIELDS,
        );
        sink.records
            .fields("conversation", conversation, &CONVERSATION_FIELDS);
        let mut warnings = Vec::new();
        let native = match identity::native_id(conversation, "id", "conversationId") {
            Ok(Some(id)) => id.to_owned(),
            Ok(None) => {
                let hash = identity::conversation(conversation, responses, value);
                let n = self
                    .conversation_occurrences
                    .entry(hash.clone())
                    .or_default();
                let id = format!("~{hash}-{n}");
                if *n > 0 {
                    warnings.push(
                        "equal conversations without an ID are indistinguishable in the file"
                            .to_owned(),
                    );
                }
                *n += 1;
                id
            }
            Err(reason) => {
                sink.records
                    .record("conversation", &RecordOutcome::unreadable(reason));
                return;
            }
        };
        let Some(sid) = session_id(ORIGIN, &native) else {
            sink.records.record(
                "conversation",
                &RecordOutcome::unreadable("unusable Grok conversation identity"),
            );
            return;
        };
        let mut session = Session::new(sid.clone(), SessionKind::Main);
        if let Some(title) = conversation
            .str("title")
            .filter(|title| title.trim() != "New chat")
        {
            session.offer_title(title, TitleSource::Generated);
        }
        let (at, time_accuracy) = crate::time::parts(time(conversation, &mut warnings));
        session
            .set_time(at, time_accuracy)
            .expect("decoded source time is valid");
        sink.out.sessions.push(session);
        sink.records.record("conversation", &RecordOutcome::Used);
        let mut refused = crate::document::RefusedMessages::default();
        for entry in responses {
            let fields = entry.get("response").unwrap_or(entry);
            let sender = fields.str("sender").map(str::trim);
            if !sender.is_some_and(|sender| {
                ["human", "user", "assistant", "grok"]
                    .iter()
                    .any(|known| sender.eq_ignore_ascii_case(known))
            }) && let Ok(Some(native)) = identity::native_id(fields, "id", "responseId")
            {
                refused.insert(native, stated_parent(fields));
            }
        }
        for entry in responses {
            let fields = if let Some(response) = entry.get("response") {
                sink.records.fields(
                    "response wrapper",
                    &crate::fields::header(entry, &["response"]),
                    &RESPONSE_WRAPPER_FIELDS,
                );
                response
            } else {
                entry
            };
            sink.records.fields("response", fields, &RESPONSE_FIELDS);
            let Some(fields) = fields.as_object().map(|_| fields) else {
                sink.records.record(
                    "response",
                    &RecordOutcome::unreadable("Grok response is not an object"),
                );
                continue;
            };
            let sender = fields
                .str("sender")
                .map(|sender| sender.trim().to_ascii_lowercase());
            let role = match sender.as_deref() {
                Some("human" | "user") => Role::User,
                Some("assistant" | "grok") => Role::Assistant,
                other => {
                    sink.records.record(
                        "response",
                        &RecordOutcome::unreadable(match other {
                            Some(other) => format!("unknown role {other}"),
                            None => "no sender".to_owned(),
                        }),
                    );
                    continue;
                }
            };
            let Some(text) = fields.str("message") else {
                sink.records.record(
                    "response",
                    &RecordOutcome::unreadable("Grok message is not a supplied string"),
                );
                continue;
            };
            let mut blocks = vec![Block::Text {
                text: text.to_owned(),
            }];
            blocks.extend(attachments(fields, role));
            blocks.extend(
                fields
                    .array("steps")
                    .into_iter()
                    .flatten()
                    .map(|step| Block::Other {
                        type_name: "grok_step".into(),
                        data: step.clone(),
                    }),
            );
            let offset = sink.position();
            // A response without an ID is named by what it says
            // (`crate::content_ids`), so equal responses settle by order.
            let (id, id_kind) = match identity::native_id(fields, "id", "responseId") {
                Ok(Some(native)) => (message_id(ORIGIN, native), polylogue_model::IdKind::Native),
                Ok(None) => (
                    crate::content_ids::named(&sid, role, &blocks, offset),
                    polylogue_model::IdKind::Content,
                ),
                Err(reason) => {
                    sink.records
                        .record("response", &RecordOutcome::unreadable(reason));
                    continue;
                }
            };
            let Some(id) = id else {
                sink.records.record(
                    "response",
                    &RecordOutcome::unreadable("unusable Grok message identity"),
                );
                continue;
            };
            let at = time(fields, &mut warnings);
            let model = if role == Role::Assistant {
                match fields.get("model") {
                    Some(Json::String(model)) => Some(model.clone()),
                    Some(value) if !value.is_null() => {
                        warnings.push("non-string response model was not inferred".into());
                        None
                    }
                    _ => None,
                }
            } else {
                None
            };
            sink.out.messages.push(MessageRow {
                response: None,
                page_text: false,
                id_kind,
                offset,
                end: offset + 1,
                message: {
                    let (at, time_accuracy) = crate::time::parts(at);
                    Message {
                        id,
                        session: sid.clone(),
                        parent: refused
                            .parent(stated_parent(fields))
                            .and_then(|id| message_id(ORIGIN, id)),
                        role,
                        at,
                        at_quality: time_accuracy.quality,
                        at_precision: time_accuracy.precision,
                        at_until: time_accuracy.until,
                        model,
                        prompt_kind: (role == Role::User).then_some(PromptKind::Prose),
                        blocks,
                        usage: Default::default(),
                        stop_reason: None,
                        reported_cost_usd: None,
                        duration_ms: None,
                        attrs: Default::default(),
                        production: Default::default(),
                    }
                },
                attributes: Default::default(),
            });
            sink.records.record("response", &RecordOutcome::Used);
        }
        if !warnings.is_empty() {
            warnings.sort();
            warnings.dedup();
            sink.out.push_event({
                let (at, time_accuracy) = crate::time::parts(None);
                Event {
                    session: Some(sid),
                    kind: "grok_import_diagnostic".into(),
                    at,
                    at_quality: time_accuracy.quality,
                    at_precision: time_accuracy.precision,
                    at_until: time_accuracy.until,
                    after: None,
                    range: None,
                    data: serde_json::json!({"warnings": warnings}),
                }
            });
        }
    }
}

/// The conversation a browser capture's provider payload holds: the page's
/// `conversation` and `responses` replies, each possibly wrapped once more
/// under its own name. `session` is the capture's session, whose
/// `provider_session_id` names a conversation whose metadata states no ID.
pub(crate) fn capture(raw: &Json, session: &Json, sink: &mut Sink<'_>) {
    let mut conversation = raw
        .get("conversation")
        .map(|value| value.get("conversation").unwrap_or(value))
        .filter(|value| value.is_object())
        .cloned()
        .unwrap_or_else(|| Json::Object(Default::default()));
    if conversation.get("id").is_none()
        && conversation.get("conversationId").is_none()
        && let Some(id) = session.get("provider_session_id")
    {
        conversation["conversationId"] = id.clone();
    }
    let responses = raw
        .get("responses")
        .map(|value| value.get("responses").unwrap_or(value))
        .cloned()
        .unwrap_or(Json::Null);
    Export::default().conversation(
        &serde_json::json!({"conversation": conversation, "responses": responses}),
        sink,
    );
}

/// The files a response names: uploads by their Grok file ID, and images by
/// their URL.
fn attachments(response: &Json, role: Role) -> Vec<Block> {
    let direction = if role == Role::User {
        AttachmentDirection::Input
    } else {
        AttachmentDirection::Output
    };
    let text =
        |value: &Json, key: &str| value.str(key).filter(|s| !s.is_empty()).map(str::to_owned);
    let files = response
        .array("fileAttachmentsMetadata")
        .into_iter()
        .flatten()
        .map(|file| {
            Block::File(Attachment {
                source_id: text(file, "fileMetadataId"),
                name: text(file, "fileName"),
                media_type: text(file, "fileMimeType"),
                url: text(file, "fileUri"),
                direction,
                ..Attachment::default()
            })
        });
    let images = response
        .array("imageAttachments")
        .into_iter()
        .flatten()
        .filter_map(|image| {
            let url = image
                .as_str()
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .or_else(|| text(image, "url"))?;
            Some(Block::Image(Attachment {
                source_id: Some(url.clone()),
                url: Some(url),
                direction,
                ..Attachment::default()
            }))
        });
    files.chain(images).collect()
}

fn time(fields: &Json, warnings: &mut Vec<String>) -> Option<crate::time::SourceTime> {
    match identity::time(fields) {
        Ok(time) => time,
        Err(reason) => {
            warnings.push(reason.into());
            None
        }
    }
}

/// The response a response answers, when it names one.
fn stated_parent(fields: &Json) -> Option<&str> {
    fields.str("parentResponseId").filter(|id| !id.is_empty())
}

#[cfg(test)]
mod tests;
