//! Grok CLI sessions: `~/.grok/sessions/<cwd>/<session>/chat_history.jsonl`,
//! where `<cwd>` is the working directory percent-encoded (`%2Fworkspace%2F…`).
//!
//! The history is the model's message list, appended a line at a time:
//! `system`, `user`, `reasoning`, `assistant` (with tool calls) and
//! `tool_result`. Lines hold no IDs and no times, so a message is named by
//! its content (`content_ids`), which a rewritten or edited history keeps for
//! every unchanged message; unknown times stay unknown. A `reasoning` line
//! belongs to the assistant message after it, and shows on its own when the
//! run stopped before that message.

use polylogue_model::JsonExt;
/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("grok-cli", 1);

use crate::document::{Head, first_key, session_id, text_of};
use crate::fields::ExpectedType as T;
use crate::fields::{Fields, Rule};
use crate::lines::Record;
use crate::parse::{MessageRow, Output, Parse, Parser};
use crate::{RecordOutcome, Records};
use polylogue_model::{
    Block, Event, Json, Message, MessageId, PromptKind, Role, Session, SessionKind, ToolAction,
    ToolOutcome,
};
use serde::{Deserialize, Serialize};
use std::io::{self, BufRead};
use std::path::Path;

pub const ORIGIN: &str = "grok-cli";
pub(crate) const LOCATIONS: &[&str] = &[".grok/sessions/*/*/chat_history.jsonl"];

/// The session and working directory a history file belongs to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HistoryFilePlace {
    pub(crate) session: String,
    pub(crate) cwd: Option<String>,
}

impl HistoryFilePlace {
    pub fn from_path(path: &Path) -> Option<Self> {
        if path.file_name()? != "chat_history.jsonl" {
            return None;
        }
        let dir = path.parent()?;
        let session = dir.file_name()?.to_str()?.to_owned();
        let cwd = dir
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            // `%2Fworkspace%2Fproject` is `/workspace/project`.
            .map(|name| {
                percent_encoding::percent_decode_str(name)
                    .decode_utf8_lossy()
                    .into_owned()
            });
        Some(Self { session, cwd })
    }
}

pub(crate) fn recognize(path: &Path, head: &Head<'_>) -> bool {
    // A history with this prefix can start with a future record type.
    HistoryFilePlace::from_path(path).is_some() && first_key(head.bytes) == Some("type")
}

pub(crate) fn recognize_lines(path: &Path, reader: &mut dyn BufRead) -> io::Result<bool> {
    if HistoryFilePlace::from_path(path).is_none() {
        return Ok(false);
    }
    // The captured history retains bad records. Any known record can
    // establish the format; a malformed line cannot hide its neighbors.
    let mut line = Vec::new();
    while reader.read_until(b'\n', &mut line)? != 0 {
        if let Ok(value) = serde_json::from_slice::<Json>(&line)
            && value
                .str("type")
                .is_some_and(|kind| RECORD_TYPES.contains(&kind))
        {
            return Ok(true);
        }
        line.clear();
    }
    Ok(false)
}

pub fn open(path: &Path) -> Option<Parse> {
    HistoryFilePlace::from_path(path).map(|place| Parse::Lines(Box::new(GrokCli { place })))
}

pub(crate) struct GrokCli {
    pub(crate) place: HistoryFilePlace,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct ParserState {
    /// The previous message, the next one's parent.
    last: Option<MessageId>,
    /// The response key of reasoning waiting for the assistant message it
    /// belongs to; the rows are joined into one message by that key.
    #[serde(default)]
    response: Option<String>,
    /// The session's facts were sent.
    announced: bool,
}

const RECORD_TYPES: &[&str] = &[
    "user",
    "assistant",
    "tool_result",
    "system",
    "reasoning",
    "backend_tool_call",
];

static FIELDS: Fields = Fields::new(
    "unlisted_record",
    &[
        ("tool_calls[].id", Rule::Read(T::String)),
        ("tool_calls[].name", Rule::Read(T::String)),
        (
            "tool_calls[].arguments",
            Rule::ReadWhole("complete parsed tool input"),
        ),
        ("content[].type", Rule::Read(T::String)),
        ("content[].text", Rule::Read(T::String)),
        ("type", Rule::Read(T::String)),
        ("content", Rule::Read(T::StringOrArray)),
        ("id", Rule::Read(T::String)),
        ("summary", Rule::Read(T::String)),
        (
            "encrypted_content",
            Rule::Kept("reasoning only the provider can read"),
        ),
        ("status", Rule::Excluded("completion of the reasoning step")),
        ("model_id", Rule::Read(T::String)),
        (
            "model_fingerprint",
            Rule::Kept("the model build's fingerprint"),
        ),
        ("reasoning_effort", Rule::Read(T::String)),
        ("tool_calls", Rule::Read(T::Array)),
        ("tool_call_id", Rule::Read(T::String)),
        ("synthetic_reason", Rule::Read(T::String)),
        (
            "prompt_index",
            Rule::Excluded("the CLI's count of typed prompts"),
        ),
        ("kind", Rule::Read(T::String)),
    ],
)
.shape(
    &[],
    &[crate::fields::KnownKinds {
        path: "type",
        values: RECORD_TYPES,
    }],
);

/// What a Grok CLI tool does, by its name.
fn action(tool: &str) -> ToolAction {
    match tool {
        "run_terminal_command" | "monitor" => ToolAction::Shell,
        "read_file" => ToolAction::FileRead,
        "write" => ToolAction::FileWrite,
        "search_replace" => ToolAction::FileEdit,
        "grep" | "list_dir" | "search_tool" => ToolAction::Search,
        "web_fetch" | "web_search" => ToolAction::Web,
        _ => ToolAction::Other,
    }
}

impl Parser for GrokCli {
    type ParserState = ParserState;

    fn kind(&self, value: &Json) -> String {
        value
            .str("type")
            .filter(|s| !s.is_empty())
            .unwrap_or("?")
            .to_owned()
    }

    fn parse_record(
        &self,
        parser_state: &mut ParserState,
        record: Record<'_>,
        value: &Json,
        out: &mut Output,
        records: &mut Records,
    ) -> RecordOutcome {
        let kind = self.kind(value);
        records.fields(&kind, value, &FIELDS);
        let Some(sid) = session_id(ORIGIN, &self.place.session) else {
            return RecordOutcome::unreadable("unusable session directory name");
        };
        if !parser_state.announced {
            let mut session = Session::new(sid.clone(), SessionKind::Main);
            if let Some(cwd) = &self.place.cwd {
                session.offer_cwd(cwd);
            }
            out.sessions.push(session);
            parser_state.announced = true;
        }
        let end = record.offset + record.bytes.len() as u64;
        if kind == "backend_tool_call" {
            // A tool the provider ran itself (web search).
            out.push_event({
                let (at, time_accuracy) = crate::time::parts(None);
                Event {
                    session: Some(sid),
                    kind: "backend_tool_call".into(),
                    at,
                    at_quality: time_accuracy.quality,
                    at_precision: time_accuracy.precision,
                    at_until: time_accuracy.until,
                    after: parser_state.last.clone(),
                    range: Some((record.offset, end)),
                    data: value.get("kind").cloned().unwrap_or(Json::Null),
                }
            });
            return RecordOutcome::Used;
        }
        // Reasoning is a row of its own as soon as it is read, so a run that
        // stops before its answer still shows it; the assistant line after
        // it carries the same response key and the rows join into one message.
        let response = match kind.as_str() {
            "reasoning" => Some(
                parser_state
                    .response
                    .get_or_insert_with(|| format!("reasoning@{}", record.offset))
                    .clone(),
            ),
            "assistant" => parser_state.response.take(),
            _ => {
                parser_state.response = None;
                None
            }
        };
        let (role, prompt_kind, blocks) = match kind.as_str() {
            "reasoning" => {
                let summaries: Vec<&str> = value
                    .array("summary")
                    .into_iter()
                    .flatten()
                    .filter_map(|s| s.str("text").filter(|s| !s.is_empty()))
                    .collect();
                let text = (!summaries.is_empty()).then(|| summaries.join("\n"));
                let thinking = Block::Thinking {
                    summary: None,
                    redacted: text.is_none() && value.get("encrypted_content").is_some(),
                    text,
                    signature: None,
                };
                (Role::Assistant, None, vec![thinking])
            }
            "system" => (
                Role::System,
                None,
                text_of(value.get("content"))
                    .map(|text| vec![Block::Text { text }])
                    .unwrap_or_default(),
            ),
            "user" => {
                let synthetic = value.get("synthetic_reason").is_some_and(|r| !r.is_null());
                (
                    Role::User,
                    Some(if synthetic {
                        PromptKind::Harness
                    } else {
                        PromptKind::Prose
                    }),
                    text_of(value.get("content"))
                        .map(|text| vec![Block::Text { text }])
                        .unwrap_or_default(),
                )
            }
            "assistant" => {
                let mut blocks = Vec::new();
                if let Some(text) = text_of(value.get("content")) {
                    blocks.push(Block::Text { text });
                }
                for call in value.array("tool_calls").into_iter().flatten() {
                    let raw = call.get("arguments");
                    // Arguments are a JSON string; kept as written when not JSON.
                    let input = match raw.and_then(Json::as_str) {
                        Some(s) => serde_json::from_str(s).unwrap_or(Json::String(s.to_owned())),
                        None => raw.cloned().unwrap_or(Json::Null),
                    };
                    blocks.push(Block::ToolCall {
                        written_text: None,
                        run_by_script: false,
                        call_id: call.str("id").filter(|s| !s.is_empty()).map(str::to_owned),
                        tool: call
                            .str("name")
                            .filter(|s| !s.is_empty())
                            .map(str::to_owned),
                        action: action(call.str("name").filter(|s| !s.is_empty()).unwrap_or("")),
                        command: input.str("command").map(str::to_owned),
                        path: input
                            .get("target_file")
                            .or_else(|| input.get("path"))
                            .or_else(|| input.get("file_path"))
                            .or_else(|| input.get("target_directory"))
                            .and_then(Json::as_str)
                            .map(str::to_owned),
                        input,
                    });
                }
                (Role::Assistant, None, blocks)
            }
            "tool_result" => (
                Role::User,
                Some(PromptKind::Harness),
                vec![Block::ToolResult {
                    reported_duration_ms: None,
                    call_id: value
                        .str("tool_call_id")
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned),
                    outcome: ToolOutcome::Unknown {
                        reason: polylogue_model::UnknownReason::StatusFieldUnreadable,
                    },
                    output: text_of(value.get("content")),
                    data: None,
                    attachments: Vec::new(),
                }],
            ),
            other => return RecordOutcome::skipped(format!("record type {other}")),
        };
        let Some(id) = crate::content_ids::named(&sid, role, &blocks, record.offset) else {
            return RecordOutcome::unreadable("unusable message ID");
        };
        let production = polylogue_model::Production {
            effort: value
                .str("reasoning_effort")
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
            ..Default::default()
        };
        // The encrypted content of a reasoning line stays in the stored record.
        let attrs = if kind == "reasoning" {
            Default::default()
        } else {
            crate::fields::attributes(value, &FIELDS)
        };
        out.messages.push(MessageRow {
            response,
            page_text: false,
            id_kind: polylogue_model::IdKind::Content,
            offset: record.offset,
            end,
            message: {
                let (at, time_accuracy) = crate::time::parts(None);
                Message {
                    id: id.clone(),
                    session: sid,
                    parent: parser_state.last.replace(id),
                    role,
                    at,
                    at_quality: time_accuracy.quality,
                    at_precision: time_accuracy.precision,
                    at_until: time_accuracy.until,
                    model: value
                        .str("model_id")
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned),
                    prompt_kind,
                    blocks,
                    usage: Default::default(),
                    stop_reason: None,
                    reported_cost_usd: None,
                    duration_ms: None,
                    attrs,
                    production,
                }
            },
            attributes: Default::default(),
        });
        RecordOutcome::Used
    }
}

#[cfg(test)]
mod tests;
