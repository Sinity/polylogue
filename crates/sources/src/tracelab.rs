//! TraceLab round traces: one JSON line for each model call of a Claude Code
//! or Codex session, published without any text. A line holds the call's token
//! counts, the time and length of what went in and came out, and its tool
//! calls with their timing and status.
//!
//! What the publisher left out stays stated as left out: a prompt or an
//! answer is an `omitted_text` block with its length in characters, a tool
//! call's input and a result's data name the length under `omitted`, and
//! reasoning has no text. Nothing is made up to fill the gaps.
//!
//! A line restates the tool results that went into its call. The line whose
//! call requested a tool has that tool's result with its timing, so results
//! are read there. Lines are not promised to form one line of descent, so no
//! message names a parent.

use crate::document::{message_id, session_id};
use crate::fields::ExpectedType as T;
use crate::fields::{Fields, Rule, attributes};
use crate::lines::Record;
use crate::parse::{MessageRow, Output, Parse, Parser};
use crate::time::{SourceTime, rfc3339};
use crate::{RecordOutcome, Records};
use polylogue_model::{
    Block, IdKind, Json, JsonExt, Message, Role, Session, SessionId, SessionKind, ToolAction,
    ToolOutcome, UnknownReason, Usage,
};
use serde::{Deserialize, Serialize};
use std::io::BufRead;
use std::path::Path;

pub const ORIGIN: &str = "tracelab";
/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("tracelab", 1);

/// The first record decides: a round names itself and its session, and lists
/// its timing events and tools.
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
            return Ok(serde_json::from_slice::<Json>(&line).is_ok_and(|round| {
                round.text("round_id").is_some()
                    && round.text("session_id").is_some()
                    && round.array("timing_events").is_some()
                    && round.array("tools").is_some()
            }));
        }
    }
}

pub fn open(path: &Path) -> Option<Parse> {
    path.extension()
        .is_some_and(|ext| ext == "jsonl")
        .then(|| Parse::Lines(Box::new(TraceLab)))
}

const COUNTED: Rule = Rule::Excluded("a sum over the round's events, which are read");
const LAUNCHED: Rule = Rule::ReadWhole("what the publisher kept of a command, in the call's input");

static ROUND: Fields = Fields::new(
    "round",
    &[
        ("provider", Rule::Read(T::String)),
        ("session_id", Rule::Read(T::String)),
        ("round_id", Rule::Read(T::String)),
        (
            "round_index",
            Rule::Kept("the round's place in its session"),
        ),
        (
            "turn_id",
            Rule::Kept("the harness turn the round belongs to"),
        ),
        (
            "project",
            Rule::Kept("the publisher's pseudonym for the project"),
        ),
        ("user", Rule::Kept("the publisher's pseudonym for the user")),
        (
            "store",
            Rule::Excluded("the harness directory, which the provider implies"),
        ),
        (
            "trace_key",
            Rule::Excluded("the provider, session and round joined"),
        ),
        ("model", Rule::Read(T::String)),
        ("input_tokens_total", Rule::Read(T::Number)),
        ("prefix_tokens", Rule::Read(T::Number)),
        ("newly_append_tokens", Rule::Read(T::Number)),
        ("claude_uncached_input_tokens", Rule::Read(T::Number)),
        ("claude_cache_creation_input_tokens", Rule::Read(T::Number)),
        (
            "claude_cache_creation_1h_input_tokens",
            Rule::Read(T::Number),
        ),
        (
            "claude_cache_read_input_tokens",
            Rule::Excluded("the prefix tokens under the provider's name"),
        ),
        ("output_tokens", Rule::Read(T::Number)),
        ("reasoning_output_tokens", Rule::Read(T::Number)),
        ("timing_events", Rule::Read(T::Array)),
        ("timing_events[].event_type", Rule::Read(T::String)),
        ("timing_events[].timestamp", Rule::Read(T::String)),
        (
            "timing_events[].source",
            Rule::Excluded("the harness record the publisher read the event from"),
        ),
        ("timing_events[].content_chars", Rule::Read(T::Number)),
        (
            "timing_events[].result_chars",
            Rule::Excluded("the requesting round's tool has the result"),
        ),
        (
            "timing_events[].is_error",
            Rule::Excluded("the requesting round's tool has the result"),
        ),
        (
            "timing_events[].tool_call_id",
            Rule::Excluded("the tool at the event's index names the call"),
        ),
        (
            "timing_events[].tool_name",
            Rule::Excluded("the tool at the event's index names it"),
        ),
        ("timing_events[].tool_index", Rule::Read(T::Number)),
        ("tools", Rule::Read(T::Array)),
        ("tools[].tool_index", Rule::Read(T::Number)),
        ("tools[].tool_name", Rule::Read(T::String)),
        ("tools[].tool_call_id", Rule::Read(T::String)),
        (
            "tools[].emitted_at",
            Rule::Excluded("the call's own timing event has the time"),
        ),
        ("tools[].result_at", Rule::Read(T::String)),
        ("tools[].input_chars", Rule::Read(T::Number)),
        ("tools[].result_chars", Rule::Read(T::Number)),
        (
            "tools[].tool_wall_latency_ms",
            Rule::Excluded("the time between the call and its result, both read"),
        ),
        ("tools[].tool_internal_latency_ms", Rule::Read(T::Number)),
        ("tools[].is_error", Rule::Read(T::Boolean)),
        ("tools[].executables", LAUNCHED),
        ("tools[].executable_parse_status", LAUNCHED),
        ("tools[].executable_parse_reason", LAUNCHED),
        ("tools[].command_skeleton", LAUNCHED),
        ("tools[].continuation_of_tool_call_id", LAUNCHED),
        (
            "tools[].command_status",
            Rule::ReadWhole("the command's state, in the result's data"),
        ),
        (
            "tools[].command_exit_code",
            Rule::ReadWhole("the command's exit code, in the result's data"),
        ),
        ("current_input_event_count", COUNTED),
        ("current_user_message_count", COUNTED),
        ("current_tool_result_count", COUNTED),
        ("current_user_message_chars", COUNTED),
        ("current_tool_result_chars", COUNTED),
        ("current_input_chars", COUNTED),
        ("first_input_event_type", COUNTED),
    ],
);

/// The session of the round before, and the earliest time stated for it: a
/// session is stated again only when a round changes one of them.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ParserState {
    session: Option<String>,
    started: Option<i64>,
}

struct TraceLab;

impl Parser for TraceLab {
    type ParserState = ParserState;

    fn kind(&self, _: &Json) -> String {
        "round".into()
    }

    fn parse_record(
        &self,
        state: &mut ParserState,
        record: Record<'_>,
        value: &Json,
        out: &mut Output,
        records: &mut Records,
    ) -> RecordOutcome {
        records.fields("round", value, &ROUND);
        let (Some(native), Some(round_id)) = (value.text("session_id"), value.text("round_id"))
        else {
            return RecordOutcome::unreadable("a round without a session or round ID");
        };
        let Some(session) = session_id(ORIGIN, native) else {
            return RecordOutcome::unreadable("an unusable session ID");
        };
        let round = Round {
            value,
            prefix: format!(
                "{}{round_id}",
                IdKind::Scoped
                    .session_prefix(native)
                    .expect("a scoped ID has a session prefix")
            ),
            session,
            range: record.range(),
        };
        let Some(messages) = round.messages() else {
            return RecordOutcome::unreadable("an unusable round ID");
        };
        state_session(state, &round, out);
        out.messages.extend(messages);
        RecordOutcome::Used
    }
}

fn state_session(state: &mut ParserState, round: &Round<'_>, out: &mut Output) {
    let started = round
        .events()
        .filter_map(|event| event.get("timestamp").and_then(rfc3339))
        .min_by_key(|at| at.unix_ms());
    let known = state.session.as_deref() == Some(round.session.native().as_str());
    let earlier =
        started.is_some_and(|at| state.started.is_none_or(|before| at.unix_ms() < before));
    if known && !earlier {
        return;
    }
    let mut session = Session::new(round.session.clone(), SessionKind::Main);
    session.model_provider = round.value.text("provider").map(str::to_owned);
    if let Some(at) = started {
        session.offer_start(at);
    }
    state.session = Some(round.session.native().as_str().to_owned());
    state.started = started.map(SourceTime::unix_ms);
    out.sessions.push(session);
}

struct Round<'a> {
    value: &'a Json,
    /// How the ID of each of the round's messages starts.
    prefix: String,
    session: SessionId,
    range: (u64, u64),
}

impl Round<'_> {
    fn events(&self) -> impl Iterator<Item = &Json> {
        self.value.array("timing_events").into_iter().flatten()
    }

    fn row(&self, part: &str, role: Role, at: Option<SourceTime>) -> Option<MessageRow> {
        let id = message_id(ORIGIN, &format!("{}{part}", self.prefix))?;
        Some(MessageRow::new(
            self.range,
            IdKind::Scoped,
            Message::new(id, self.session.clone(), role, at),
        ))
    }

    /// What went into the call, the call itself, then its tools' results.
    /// `None` when the round's ID cannot name a message.
    fn messages(&self) -> Option<Vec<MessageRow>> {
        let mut rows = Vec::new();
        let mut answer = Vec::new();
        let mut answered = None;
        let tools = self.value.array("tools").map_or(&[][..], Vec::as_slice);
        let mut called = vec![false; tools.len()];
        for event in self.events() {
            let at = event.get("timestamp").and_then(rfc3339);
            let block = match event.str("event_type") {
                Some("user_message") => {
                    let mut row = self.row(&format!(":input-{}", rows.len()), Role::User, at)?;
                    row.message.blocks.push(omitted_text(event));
                    rows.push(row);
                    continue;
                }
                Some("text") => omitted_text(event),
                Some("reasoning") => Block::Thinking {
                    text: None,
                    summary: None,
                    signature: None,
                    redacted: false,
                },
                Some("tool_call") => {
                    let place = tools
                        .iter()
                        .position(|tool| tool.u64("tool_index") == event.u64("tool_index"));
                    let Some(place) = place.filter(|place| !called[*place]) else {
                        continue;
                    };
                    called[place] = true;
                    self.call(&tools[place])
                }
                // A result is read from the round that requested it, and a
                // usage report is the round's own counts.
                _ => continue,
            };
            answered = answered.or(at);
            answer.push(block);
        }
        // A tool without a timing event was still called.
        for (tool, _) in tools.iter().zip(&called).filter(|(_, called)| !**called) {
            answer.push(self.call(tool));
        }
        let mut row = self.row("", Role::Assistant, answered)?;
        row.message.model = self.value.text("model").map(str::to_owned);
        row.message.usage = usage(self.value);
        row.message.attrs = attributes(self.value, &ROUND);
        row.message.blocks = answer;
        rows.push(row);
        for (place, tool) in tools.iter().enumerate() {
            let at = tool.get("result_at").and_then(rfc3339);
            if at.is_none() && tool.bool("is_error").is_none() {
                continue;
            }
            let mut row = self.row(&format!(":result-{place}"), Role::User, at)?;
            row.message.prompt_kind = Some(polylogue_model::PromptKind::Harness);
            row.message.blocks.push(result(tool));
            rows.push(row);
        }
        Some(rows)
    }

    fn call(&self, tool: &Json) -> Block {
        let name = tool.text("tool_name");
        let mut input = kept(
            tool,
            &[
                "executables",
                "executable_parse_status",
                "executable_parse_reason",
                "command_skeleton",
                "continuation_of_tool_call_id",
            ],
        );
        input.insert("omitted".into(), characters(tool, "input_chars"));
        Block::ToolCall {
            written_text: None,
            run_by_script: false,
            call_id: tool.text("tool_call_id").map(str::to_owned),
            tool: name.map(str::to_owned),
            action: name.map_or(ToolAction::Other, |name| match self.value.str("provider") {
                Some("codex") => crate::codex::action(name),
                _ => crate::claude_code::blocks::action(name),
            }),
            input: Json::Object(input),
            command: None,
            path: None,
        }
    }
}

fn result(tool: &Json) -> Block {
    let mut data = kept(tool, &["command_status", "command_exit_code"]);
    data.insert("omitted".into(), characters(tool, "result_chars"));
    Block::ToolResult {
        reported_duration_ms: tool.u64("tool_internal_latency_ms"),
        call_id: tool.text("tool_call_id").map(str::to_owned),
        outcome: match (tool.bool("is_error"), tool.i64("command_exit_code")) {
            (_, Some(0)) => ToolOutcome::ExitZero,
            (_, Some(code)) => ToolOutcome::Error {
                reason: Some(polylogue_model::ErrorReason::ExitCode(code)),
            },
            (Some(true), None) => ToolOutcome::Error { reason: None },
            (Some(false), None) => ToolOutcome::Ok,
            (None, None) => ToolOutcome::Unknown {
                reason: UnknownReason::StatusFieldUnreadable,
            },
        },
        output: None,
        data: Some(Json::Object(data)),
        attachments: Vec::new(),
        output_file: None,
    }
}

/// The stated values among `names`: the publisher writes null for the rest.
fn kept(tool: &Json, names: &[&str]) -> serde_json::Map<String, Json> {
    names
        .iter()
        .filter_map(|name| Some(((*name).to_owned(), tool.get(*name)?.clone())))
        .filter(|(_, value)| !value.is_null())
        .collect()
}

/// How long the text left out was; null when the publisher does not say.
fn characters(value: &Json, field: &str) -> Json {
    serde_json::json!({ "characters": value.u64(field) })
}

fn omitted_text(event: &Json) -> Block {
    Block::Other {
        type_name: polylogue_model::OMITTED_TEXT.into(),
        data: characters(event, "content_chars"),
    }
}

/// The round's counts. The appended input holds Claude's cache writes, and
/// the output holds the reasoning where the provider counts it.
fn usage(round: &Json) -> Usage {
    let appended = round.u64("newly_append_tokens");
    let written = round.u64("claude_cache_creation_input_tokens");
    let output = round.u64("output_tokens");
    let reasoning = round.u64("reasoning_output_tokens");
    Usage {
        input: round
            .u64("claude_uncached_input_tokens")
            .or_else(|| appended?.checked_sub(written.unwrap_or(0))),
        cached_input: round.u64("prefix_tokens"),
        cache_write: written,
        cache_write_long: round.u64("claude_cache_creation_1h_input_tokens"),
        input_including_cache: round.u64("input_tokens_total"),
        output: output.and_then(|all| all.checked_sub(reasoning.unwrap_or(0))),
        reasoning,
        ..Usage::default()
    }
}

#[cfg(test)]
mod tests;
