//! Gemini CLI sessions under `~/.gemini/tmp/<project>/chats/` and subagent
//! sessions one level below it. Legacy JSON documents are rewritten;
//! JSONL recordings replay the CLI's append and update records.
//!
//! Messages are `user` and `gemini` turns; `info` and `error` entries are
//! the CLI's own notices (a cancelled request, an API error) and become
//! events. A tool call carries its result in the same turn, so call and
//! result sit together in the assistant message.

use polylogue_model::JsonExt;
/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("gemini-cli", 4);

mod jsonl;
mod tool_output;

use crate::document::{Kind, ShapeKey, Sink, message_id, session_id, time_of};
use crate::export::{ExportParser, ExportState, ItemSink, ScanError, ScanStats};
use crate::fields::ExpectedType as T;
use crate::fields::{Fields, Rule};
use crate::parse::{MessageRow, Output, Parse};
use crate::{RecordOutcome, Records};
use polylogue_model::{
    Block, Event, Json, Message, PromptKind, Role, Session, SessionKind, TitleSource, ToolAction,
    Usage,
};
use std::path::Path;

pub const ORIGIN: &str = "gemini-cli";
pub(crate) const LOCATIONS: &[&str] = &[
    ".gemini/tmp/*/chats/*.json",
    ".gemini/tmp/*/chats/*/*.json",
    ".gemini/tmp/*/chats/session-*.jsonl",
    ".gemini/tmp/*/chats/*/*.jsonl",
];

fn in_chats_dir(path: &Path) -> bool {
    path.extension()
        .is_some_and(|e| matches!(e.to_str(), Some("json" | "jsonl")))
        && path
            .ancestors()
            .skip(1)
            .take(2)
            .any(|dir| dir.file_name().is_some_and(|name| name == "chats"))
}

pub fn recognize(path: &Path, head: &crate::document::Head<'_>) -> bool {
    if !in_chats_dir(path) {
        return false;
    }
    if is_jsonl(path) {
        return jsonl::recognize(head.bytes);
    }
    head.top() == Some(Kind::Object)
        && head.holds(ShapeKey::SessionId, Kind::String)
        && (head.shape.is_none() || head.holds(ShapeKey::Messages, Kind::Array))
}

fn is_jsonl(path: &Path) -> bool {
    path.extension().is_some_and(|ext| ext == "jsonl")
}

/// `gemini --resume <id>`.
pub fn open(path: &Path) -> Option<Parse> {
    in_chats_dir(path).then(|| {
        Parse::Export(Box::new(GeminiCli {
            jsonl: is_jsonl(path),
            ..GeminiCli::default()
        }))
    })
}

#[derive(Default)]
pub(crate) struct GeminiCli {
    state: SessionState,
    jsonl: bool,
    recording: Option<jsonl::Recording>,
    /// The ID of the document's first message, which names a subagent chat.
    first_message: Option<String>,
}

#[derive(Default)]
struct SessionState {
    metadata: Option<Json>,
    session: Option<polylogue_model::SessionId>,
    previous: Option<polylogue_model::MessageId>,
}

static MESSAGE_FIELDS: Fields = Fields::new(
    "unlisted_message",
    &[
        ("content[]", Rule::Read(T::StringOrObject)),
        ("content[].text", Rule::Read(T::String)),
        ("thoughts[].subject", Rule::Read(T::String)),
        ("thoughts[].description", Rule::Read(T::String)),
        (
            "thoughts[].timestamp",
            Rule::Excluded("Gemini thought time not interpreted as message time"),
        ),
        ("tokens.input", Rule::Read(T::Number)),
        ("tokens.output", Rule::Read(T::Number)),
        ("tokens.cached", Rule::Read(T::Number)),
        ("tokens.thoughts", Rule::Read(T::Number)),
        (
            "tokens.tool",
            Rule::Excluded("Gemini tool-token kind has no matching usage token kind"),
        ),
        (
            "tokens.total",
            Rule::Excluded("reported aggregate; individual token kinds are read"),
        ),
        ("id", Rule::Read(T::String)),
        ("timestamp", Rule::Read(T::StringOrNumber)),
        ("type", Rule::Read(T::String)),
        ("content", Rule::Read(T::StringOrArray)),
        (
            "displayContent",
            Rule::Excluded("the prompt as shown, with file references collapsed"),
        ),
        ("thoughts", Rule::Read(T::Array)),
        ("model", Rule::Read(T::String)),
        ("tokens", Rule::Read(T::Object)),
        ("toolCalls", Rule::Read(T::Array)),
        ("toolCalls[].id", Rule::Read(T::String)),
        ("toolCalls[].name", Rule::Read(T::String)),
        ("toolCalls[].args", Rule::ReadWhole("complete call input")),
        (
            "toolCalls[].result",
            Rule::ReadWhole("complete result data as written"),
        ),
        ("toolCalls[].status", Rule::Read(T::String)),
        (
            "toolCalls[].timestamp",
            Rule::Excluded("the turn's time places the call"),
        ),
        (
            "toolCalls[].resultDisplay",
            Rule::ReadWhole("Gemini result display data"),
        ),
        (
            "toolCalls[].displayName",
            Rule::Excluded("label for the tool name"),
        ),
        (
            "toolCalls[].description",
            Rule::Excluded("the tool's own description"),
        ),
        (
            "toolCalls[].renderOutputAsMarkdown",
            Rule::Excluded("display setting"),
        ),
    ],
)
.shape(
    &[],
    &[crate::fields::KnownKinds {
        path: "type",
        values: &["user", "gemini", "info", "error"],
    }],
);

fn activity_at(raw: &[u8]) -> Option<i64> {
    let message: Json = serde_json::from_slice(raw).ok()?;
    message
        .get("timestamp")
        .and_then(time_of)
        .map(crate::time::SourceTime::unix_ms)
}

impl ExportParser for GeminiCli {
    fn scan(
        &mut self,
        _input: &str,
        reader: &mut dyn crate::export::Input,
        item: &mut dyn ItemSink,
    ) -> Result<ScanStats, ScanError> {
        self.state = SessionState::default();
        self.first_message = None;
        if self.jsonl {
            let (recording, stats) = jsonl::scan(reader, item)?;
            self.first_message = recording.first_message.clone();
            self.recording = Some(recording);
            return Ok(stats);
        }
        let first_message = &mut self.first_message;
        let (metadata, stats) = crate::export::scan_nested(reader, &["messages"], |range, raw| {
            if first_message.is_none() {
                *first_message = serde_json::from_str::<Json>(raw.get())
                    .ok()
                    .and_then(|m| m.str("id").filter(|id| !id.is_empty()).map(str::to_owned));
            }
            item.push(
                range,
                crate::export::ItemOrder {
                    newest_at: activity_at(raw.get().as_bytes()),
                    ..Default::default()
                },
                raw.get().as_bytes(),
            )
        })?;
        self.state.metadata = Some(metadata);
        Ok(stats)
    }
    fn begin(
        &mut self,
        length: u64,
        _first: Option<&[u8]>,
    ) -> Result<Option<crate::parse::ParseStep>, String> {
        let mut output = Output::default();
        let records = if let Some(recording) = self.recording.take() {
            let jsonl::Recording {
                metadata,
                mut records,
                project_range,
                kind_range,
                first_message: _,
            } = recording;
            if let Some(doc) = metadata {
                self.start_session(&doc, &mut Sink::new(&mut output, &mut records));
                for row in &mut output.events {
                    row.event.range = match row.event.kind.as_str() {
                        "project" => project_range,
                        "session_kind_unknown" => kind_range,
                        _ => None,
                    };
                }
            }
            records
        } else {
            let doc = self
                .state
                .metadata
                .take()
                .ok_or("session metadata not scanned")?;
            let mut records = Records::default();
            self.start_session(&doc, &mut Sink::new(&mut output, &mut records));
            for row in &mut output.events {
                row.event.range = Some((0, length));
            }
            records
        };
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
        let kind = m
            .str("type")
            .filter(|s| !s.is_empty())
            .unwrap_or("?")
            .to_owned();
        let Some(sid) = self.state.session.clone() else {
            sink.records
                .record(&kind, &RecordOutcome::unreadable("no session"));
            return Ok(());
        };
        sink.records.fields(&kind, m, &MESSAGE_FIELDS);
        let role = match kind.as_str() {
            "user" => Role::User,
            "gemini" => Role::Assistant,
            "info" | "error" | "warning" if self.jsonl || kind != "warning" => {
                sink.out.push_event({
                    let (at, time_accuracy) =
                        crate::time::parts(m.get("timestamp").and_then(time_of));
                    Event {
                        session: Some(sid.clone()),
                        kind: if kind == "error" {
                            "api_error"
                        } else {
                            "notice"
                        }
                        .into(),
                        at,
                        at_quality: time_accuracy.quality,
                        at_precision: time_accuracy.precision,
                        at_until: time_accuracy.until,
                        after: self.state.previous.clone(),
                        range: None,
                        data: m.get("content").cloned().unwrap_or(Json::Null),
                    }
                });
                sink.records.record(&kind, &RecordOutcome::Used);
                return Ok(());
            }
            other => {
                sink.records
                    .record(other, &RecordOutcome::skipped(format!("type {other}")));
                return Ok(());
            }
        };
        let Some(id) = m
            .str("id")
            .filter(|s| !s.is_empty())
            .and_then(|i| message_id(ORIGIN, i))
        else {
            sink.records
                .record(&kind, &RecordOutcome::unreadable("no id"));
            return Ok(());
        };
        let message = {
            let (at, time_accuracy) = crate::time::parts(m.get("timestamp").and_then(time_of));
            Message {
                id: id.clone(),
                session: sid.clone(),
                parent: self.state.previous.replace(id),
                role,
                at,
                at_quality: time_accuracy.quality,
                at_precision: time_accuracy.precision,
                at_until: time_accuracy.until,
                model: m.str("model").filter(|s| !s.is_empty()).map(str::to_owned),
                prompt_kind: (role == Role::User).then_some(PromptKind::Prose),
                blocks: blocks(m),
                usage: usage(m.get("tokens")),
                stop_reason: None,
                reported_cost_usd: None,
                duration_ms: None,
                attrs: Default::default(),
                production: Default::default(),
            }
        };
        let offset = sink.position();
        sink.out.messages.push(MessageRow {
            response: None,
            page_text: false,
            id_kind: polylogue_model::IdKind::Native,
            offset,
            end: offset + 1,
            message,
            attributes: Default::default(),
        });
        sink.records.record(&kind, &RecordOutcome::Used);
        Ok(())
    }
}

impl GeminiCli {
    fn start_session(&mut self, doc: &Json, sink: &mut Sink<'_>) {
        if !doc.is_object() {
            return sink
                .records
                .record("session", &RecordOutcome::unreadable("not an object"));
        }
        let Some(stated_id) = doc.str("sessionId").filter(|s| !s.is_empty()) else {
            return sink
                .records
                .record("session", &RecordOutcome::unreadable("no sessionId"));
        };
        let Some(parent) = session_id(ORIGIN, stated_id) else {
            return sink
                .records
                .record("session", &RecordOutcome::unreadable("no sessionId"));
        };
        // A kind this parser does not know reads as a main session and is
        // reported with the value the file gave.
        let stated_kind = doc.str("kind").filter(|s| !s.is_empty());
        let kind = match stated_kind {
            Some("subagent") => SessionKind::Subagent,
            _ => SessionKind::Main,
        };
        // A subagent chat carries its parent's sessionId. It is its own
        // session, named by its first message, spawned by the parent. Main
        // documents sharing a sessionId are segments of one resumed session.
        let sid = if kind == SessionKind::Subagent {
            let Some(sid) = self
                .first_message
                .as_deref()
                .and_then(|first| session_id(ORIGIN, &format!("{stated_id}/{first}")))
            else {
                return sink.records.record(
                    "session",
                    &RecordOutcome::skipped("subagent chat with no message yet"),
                );
            };
            sink.out.links.push(polylogue_model::Link {
                kind: polylogue_model::LinkKind::Spawn,
                copies_prefix: false,
                reason: None,
                parent,
                child: sid.clone(),
                branch_point: None,
                call_id: None,
                evidence: "subagent_document".into(),
            });
            sid
        } else {
            parent
        };
        if let Some(unknown) = stated_kind.filter(|kind| !matches!(*kind, "main" | "subagent")) {
            let (at, time_accuracy) = crate::time::parts(None);
            sink.out.push_event(Event {
                session: Some(sid.clone()),
                kind: "session_kind_unknown".into(),
                at,
                at_quality: time_accuracy.quality,
                at_precision: time_accuracy.precision,
                at_until: time_accuracy.until,
                after: None,
                range: None,
                data: serde_json::json!({"kind": unknown}),
            });
        }
        let mut session = Session::new(sid.clone(), kind);
        if let Some(summary) = doc.str("summary").filter(|s| !s.is_empty()) {
            session.offer_title(summary, TitleSource::Summary);
        }
        if let Some(at) = doc.get("startTime").and_then(time_of) {
            session
                .offer_start(at.timestamp(), at.accuracy())
                .expect("decoded source time is valid");
        }
        for dir in doc
            .array("directories")
            .into_iter()
            .flatten()
            .filter_map(Json::as_str)
        {
            session.offer_cwd(dir);
        }
        sink.out.sessions.push(session);
        sink.records.record("session", &RecordOutcome::Used);
        if let Some(hash) = doc.str("projectHash").filter(|s| !s.is_empty()) {
            sink.out.push_event({
                let (at, time_accuracy) = crate::time::parts(None);
                Event {
                    session: Some(sid.clone()),
                    kind: "project".into(),
                    at,
                    at_quality: time_accuracy.quality,
                    at_precision: time_accuracy.precision,
                    at_until: time_accuracy.until,
                    after: None,
                    range: None,
                    data: serde_json::json!({"project_hash": hash}),
                }
            });
        }

        self.state.session = Some(sid);
    }
}

/// What a Gemini CLI tool does, by its name. MCP tools are named
/// `mcp_<server>_<tool>`.
fn action(tool: &str) -> ToolAction {
    match tool {
        "run_shell_command" => ToolAction::Shell,
        "read_file" | "read_many_files" => ToolAction::FileRead,
        "write_file" => ToolAction::FileWrite,
        "replace" | "edit" => ToolAction::FileEdit,
        "glob" | "grep_search" | "search_file_content" | "list_directory" => ToolAction::Search,
        "google_web_search" | "web_fetch" => ToolAction::Web,
        "codebase_investigator" => ToolAction::Subagent,
        t if t.starts_with("mcp_") => ToolAction::Mcp,
        _ => ToolAction::Other,
    }
}

fn blocks(m: &Json) -> Vec<Block> {
    let mut out = Vec::new();
    for t in m.array("thoughts").into_iter().flatten() {
        let text = match (
            t.str("subject").filter(|s| !s.is_empty()),
            t.str("description").filter(|s| !s.is_empty()),
        ) {
            (Some(s), Some(d)) => Some(format!("{s}\n\n{d}")),
            (s, d) => s.or(d).map(str::to_owned),
        };
        out.push(Block::Thinking {
            summary: None,
            text,
            signature: None,
            redacted: false,
        });
    }
    if let Some(text) = crate::document::text_of(m.get("content")) {
        out.push(Block::Text { text });
    }
    for call in m.array("toolCalls").into_iter().flatten() {
        let args = call.get("args").cloned().unwrap_or(Json::Null);
        let name = call.str("name").filter(|s| !s.is_empty());
        out.push(Block::ToolCall {
            written_text: None,
            run_by_script: false,
            call_id: call.str("id").filter(|s| !s.is_empty()).map(str::to_owned),
            tool: name.map(str::to_owned),
            action: action(name.unwrap_or("")),
            command: args.str("command").map(str::to_owned),
            path: args
                .get("file_path")
                .or_else(|| args.get("absolute_path"))
                .or_else(|| args.get("path"))
                .and_then(Json::as_str)
                .map(str::to_owned),
            input: args,
        });
        out.push(tool_output::result(call));
    }
    out
}

/// Gemini reports input including the cached part; the counts split it.
fn usage(tokens: Option<&Json>) -> Usage {
    let Some(t) = tokens else {
        return Usage::default();
    };
    let n = |k: &str| t.u64(k);
    let cached = n("cached");
    Usage {
        input: Usage::uncached_input(n("input"), cached),
        input_including_cache: n("input"),
        cached_input: cached,
        cache_write: None,
        output: n("output"),
        reasoning: n("thoughts"),
        ..Usage::default()
    }
}

#[cfg(test)]
mod tests;
