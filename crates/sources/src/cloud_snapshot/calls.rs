//! `codex-mcp-observed/1`: MCP calls of one Codex thread, which the client
//! library that supplies its history does not know, decoded by another
//! program from what the library passed on unread.
//!
//! Each names the entry of one history it was decoded from, by its place in
//! that history's list. Which history that is stands in the description of
//! this file ([`polylogue_model::cloud::Snapshot::base_digest`]), so the
//! store finds the entry and gives the call its place. What a call says is
//! that program's reading of an undocumented form: its messages carry what
//! the file says of that (`status`) as `mapping`.

use super::record::{earlier, scoped};
use crate::RecordOutcome;
use crate::codex::items;
use crate::document::Sink;
use crate::export::{ExportState, Input, ItemSink, ScanError, ScanStats, scan_nested_unique};
use crate::fields::{ExpectedType as T, Fields, KnownKinds, Rule};
use crate::parse::ExtractedBlob;
use crate::time::epoch_millis;
use polylogue_model::cloud::thread;
use polylogue_model::{
    Attachment, AttachmentDirection, Block, IdKind, Json, JsonExt as _, Message, PromptKind, Role,
    SessionId, SourceTime, ToolOutcome, UnknownReason,
};

pub(super) use thread::CALLS_SCHEMA as SCHEMA;

const CALL: &str = "decoded call";

pub(super) static WRAPPER: Fields = Fields::new(
    SCHEMA,
    &[
        ("schema", Rule::Read(T::String)),
        ("provider", Rule::Read(T::String)),
        ("session_id", Rule::Read(T::String)),
        ("status", Rule::Read(T::String)),
        ("items", Rule::Read(T::Array)),
    ],
);

static FIELDS: Fields = Fields::new(
    CALL,
    &[
        ("ordinal", Rule::Read(T::Number)),
        ("turn_id", Rule::Read(T::String)),
        ("started_at_ms", Rule::Read(T::Number)),
        ("completed_at_ms", Rule::Read(T::Number)),
        ("category", Rule::Read(T::String)),
        (
            "bytes",
            Rule::Kept("the size of what the call was decoded from"),
        ),
        (
            "tool_sha256",
            Rule::Kept("the digest of what the call was decoded from"),
        ),
        ("server", Rule::Read(T::String)),
        ("tool", Rule::Read(T::String)),
        ("tool_label", Rule::Read(T::String)),
        ("candidate_id", Rule::Read(T::String)),
        ("arguments", Rule::ReadWhole("the call's input")),
        ("content", Rule::ReadWhole("the result's parts")),
        ("structured", Rule::ReadWhole("the result's data")),
    ],
)
.shape(
    &[],
    &[KnownKinds {
        path: "category",
        values: &["mcp"],
    }],
);

pub(super) struct Calls {
    session: SessionId,
    /// What the file says of how sure its fields are.
    mapping: Option<String>,
}

impl Calls {
    pub(super) fn scan(
        session: SessionId,
        reader: &mut dyn Input,
        items: &mut dyn ItemSink,
    ) -> Result<(Json, Self, ScanStats), ScanError> {
        let (wrapper, stats) = scan_nested_unique(reader, &["items"], |range, raw| {
            items.push(range, Default::default(), raw.get().as_bytes())
        })?;
        let mapping = wrapper.text("status").map(str::to_owned);
        Ok((wrapper, Self { session, mapping }, stats))
    }

    pub(super) fn call(
        &mut self,
        bytes: &[u8],
        sink: &mut Sink<'_>,
        state: &mut dyn ExportState,
    ) -> Result<(), String> {
        let outcome = match serde_json::from_slice::<Json>(bytes) {
            Ok(call) => {
                sink.records.fields(CALL, &call, &FIELDS);
                self.read(&call, sink, state)?
            }
            Err(error) => RecordOutcome::unreadable(error.to_string()),
        };
        sink.records.record(CALL, &outcome);
        Ok(())
    }

    fn read(
        &self,
        call: &Json,
        sink: &mut Sink<'_>,
        state: &mut dyn ExportState,
    ) -> Result<RecordOutcome, String> {
        let Some(place) = call
            .u64("ordinal")
            .and_then(|ordinal| ordinal.checked_mul(2))
        else {
            return Ok(RecordOutcome::unreadable(
                "a decoded call without the place of its entry",
            ));
        };
        let turn = call.text("turn_id");
        let started = call.get("started_at_ms").and_then(epoch_millis);
        let completed = call.get("completed_at_ms").and_then(epoch_millis);
        let stamp = thread::stamp(
            turn,
            started.map(SourceTime::unix_ms),
            completed.map(SourceTime::unix_ms),
        );
        // The same call decoded from another history is the same message:
        // only the place of its entry can be another one there.
        let mut content = call.clone();
        if let Some(content) = content.as_object_mut() {
            content.remove("ordinal");
        }
        let content = &blake3::hash(content.to_string().as_bytes()).to_hex()[..16];
        let equal = earlier(state, &thread::call(&stamp, content, 0))?;
        let name = thread::call(&stamp, content, equal);

        let message = |name: &str, role, at| -> Result<Message, String> {
            let mut message =
                Message::new(scoped(&self.session, name)?, self.session.clone(), role, at);
            for (key, value) in [("turn_id", turn), ("mapping", self.mapping.as_deref())] {
                if let Some(value) = value {
                    message.attrs.insert(key.into(), value.into());
                }
            }
            Ok(message)
        };
        let mut request = message(&name, Role::Assistant, started.or(completed))?;
        request.production.response_boundary_unknown = Some(true);
        for key in ["candidate_id", "tool_label"] {
            if let Some(value) = call.text(key) {
                request.attrs.insert(key.into(), value.into());
            }
        }
        let tool = format!(
            "mcp__{}__{}",
            call.text("server").unwrap_or("mcp"),
            call.text("tool").unwrap_or("tool")
        );
        // The pair is told from others by the entry's own name: the ID the
        // call may have had is a guess of the program that decoded it.
        request.blocks.push(Block::ToolCall {
            call_id: Some(name.clone()),
            action: items::action(&tool),
            tool: Some(tool),
            input: call.get("arguments").cloned().unwrap_or(Json::Null),
            written_text: None,
            command: None,
            path: None,
            run_by_script: false,
        });
        sink.push_message(IdKind::Scoped, request).attributes.order = Some(place);

        let parts = call.array("content").map_or(&[][..], Vec::as_slice);
        let structured = call.get("structured").filter(|data| !data.is_null());
        if completed.is_none() && parts.is_empty() && structured.is_none() {
            return Ok(RecordOutcome::Used);
        }
        let mut result = message(&thread::result(&name), Role::User, completed)?;
        result.prompt_kind = Some(PromptKind::Harness);
        let answer = Answer::read(parts, &mut sink.out.blobs);
        result.blocks.push(Block::ToolResult {
            reported_duration_ms: None,
            call_id: Some(name),
            // The file has no field for it.
            outcome: ToolOutcome::Unknown {
                reason: UnknownReason::StatusFieldUnreadable,
            },
            output: answer.text,
            data: match (answer.others.is_empty(), structured) {
                (true, structured) => structured.cloned(),
                (false, structured) => Some(serde_json::json!({
                    "content": answer.others,
                    "structured": structured,
                })),
            },
            attachments: answer.attachments,
            output_file: None,
        });
        sink.push_message(IdKind::Scoped, result).attributes.order = Some(place + 1);
        Ok(RecordOutcome::Used)
    }
}

/// The parts of an MCP result.
#[derive(Default)]
struct Answer {
    text: Option<String>,
    attachments: Vec<Attachment>,
    /// Parts of other kinds, as they are.
    others: Vec<Json>,
}

impl Answer {
    fn read(parts: &[Json], blobs: &mut Vec<ExtractedBlob>) -> Self {
        let mut answer = Self::default();
        let mut texts = Vec::new();
        for part in parts {
            match (part.str("type"), part.str("text")) {
                (Some("text"), Some(text)) => texts.push(text),
                (Some("image" | "audio"), _) if part.str("data").is_some() => {
                    let mut attachment = Attachment {
                        media_type: part.text("mimeType").map(str::to_owned),
                        direction: AttachmentDirection::Output,
                        ..Attachment::default()
                    };
                    crate::inline_bytes::attach(
                        &mut attachment,
                        crate::inline_bytes::decode_bytes(part.str("data")),
                        blobs,
                    );
                    answer.attachments.push(attachment);
                }
                _ => answer.others.push(part.clone()),
            }
        }
        answer.text = (!texts.is_empty()).then(|| texts.join("\n"));
        answer
    }
}

#[cfg(test)]
mod tests;
