//! Native event streams of agent harnesses, as evidence of a session in
//! their own right: what `claude -p --output-format stream-json` and
//! `codex exec --json` print, saved to a file, and what the holder of a live
//! control connection (Claude Code stream-json, the Agent Client Protocol,
//! Codex's app-server) receives, written to the `stream` spool.
//!
//! [`claude`], [`acp`] and [`codex_server`] decide once, for both, what a
//! native message is: an [`Fact::Event`], a finished [`Fact::Message`] of the
//! conversation, a [`Fact::Part`] of one that never arrives whole, or a
//! tick that is only [`Fact::Counted`].
//!
//! A finished message is kept whole, because the session's transcript can
//! be missing, late, partial or never written. Where the harness gives the
//! message the ID its transcript gives it, the stream states the message
//! under that ID, and the transcript, a `live` route, supplies it once it
//! arrives. That holds for Claude Code's messages, and for a Codex thread's
//! agent messages, reasoning and the tool items a code-mode script ran.
//! Every other finished item is an event with its whole content and its
//! native ID: a Codex item that has a call of its own in the rollout, a
//! user message, a `codex exec` item (numbered per run, without times) and
//! what an ACP agent says.
//!
//! Two things a Claude Code stream says differently are not read as the
//! message's: its token usage is a count taken while the response was being
//! written, and its stop reason is always null. A subagent's messages
//! arrive under the main session's ID, so they are events that name the
//! call they belong to and never messages of the main session.

use crate::claude_code::{ClaudeCode, File, ParserState as ClaudeState};
use crate::hook_spool::{HookSpool, snake_case};
use crate::lines::Record;
use crate::parse::{Output, Parse, Parser};
use crate::{RecordOutcome, Records};
use polylogue_model::live::STREAM_PREFIX;
use polylogue_model::{Event, Json, JsonExt, Session, SessionId, SessionKind};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::BTreeMap;
use std::io::BufRead;
use std::path::Path;

/// Saved output of a harness, imported.
pub const ORIGIN: &str = "harness-stream";
/// The spool that the holders of control connections write.
pub const HOSTED: &str = "hosted-stream";
/// The spool directory and `route` of a control connection's lines.
pub const ROUTE: &str = "stream";
/// The `event` of a spooled line that carries a finished native message.
pub const MESSAGE: &str = "message";
pub(crate) const LOCATIONS: &[&str] = &["polylogue/hooks/stream/*.ndjson"];
/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("harness-stream", 1);

/// What one native message is.
#[derive(Debug, Clone, PartialEq)]
pub enum Fact {
    /// A finished message or item of the conversation, whole.
    Message { id: Option<String>, data: Json },
    /// A piece of a message the protocol never sends whole.
    Part { name: String, text: String },
    Event {
        name: String,
        /// The harness's own ID of the message, which every copy of the
        /// stream shares.
        id: Option<String>,
        data: Json,
    },
    /// A progress tick, a part of a message that follows whole, or a message
    /// that can carry a credential, under the name it is counted by.
    Counted(String),
}

impl Fact {
    fn event(name: &str, id: Option<&str>, data: Json) -> Self {
        Self::Event {
            name: snake_case(&name.replace('/', "_")),
            id: id.map(str::to_owned),
            data,
        }
    }

    fn counted(name: &str) -> Self {
        Self::Counted(snake_case(&name.replace('/', "_")))
    }
}

/// Events that restate a whole setting each time. A writer keeps one only
/// when it differs from the last it kept.
pub const RESTATED: &[&str] = &[
    "init",
    "commands_changed",
    "update_available_commands_update",
    "thread_settings_updated",
];

/// Replaces `field` of `object` by its size in bytes.
fn sized(object: &mut Json, field: &str) {
    if let Some(map) = object.as_object_mut()
        && let Some(value) = map.remove(field).filter(|value| !value.is_null())
    {
        let bytes = match &value {
            Json::String(text) => text.len(),
            other => other.to_string().len(),
        };
        map.insert(format!("{field}_bytes"), bytes.into());
    }
}

fn without(mut object: Json, fields: &[&str]) -> Json {
    if let Some(map) = object.as_object_mut() {
        for field in fields {
            map.remove(*field);
        }
    }
    object
}

/// A message Claude Code's stream-json output carries.
pub fn claude(message: &Json) -> Fact {
    let ty = message.text("type").unwrap_or("untyped");
    let id = message.text("uuid");
    let name = match ty {
        "system" => message.text("subtype").unwrap_or(ty),
        _ => ty,
    };
    match name {
        "assistant" | "user" if message.text("parent_tool_use_id").is_some() => Fact::event(
            "subagent_message",
            id,
            json!({
                "uuid": message.get("uuid"),
                "role": ty,
                "message_id": message.pointer("/message/id"),
                "parent_tool_use_id": message.get("parent_tool_use_id"),
                "timestamp": message.get("timestamp"),
                "message": message.get("message"),
            }),
        ),
        "assistant" | "user" => Fact::Message {
            id: id.map(str::to_owned),
            data: message.clone(),
        },
        "stream_event" | "tool_progress" | "thinking_tokens"
        | "task_progress" | "hook_progress" | "keep_alive" | "control_request_progress"
        // Its output can hold a sign-in address or code.
        | "auth_status" => Fact::counted(name),
        "result" => {
            let mut data = message.clone();
            // A finished turn's text is its last message.
            if message.bool("is_error") != Some(true) {
                sized(&mut data, "result");
            }
            Fact::event(name, id, data)
        }
        "control_request" => {
            let mut data = message.clone();
            // The call `tool_use_id` names holds the input.
            if let Some(request) = data.get_mut("request") {
                sized(request, "input");
            }
            Fact::event(name, id, data)
        }
        _ => Fact::event(name, id, message.clone()),
    }
}

/// A message an Agent Client Protocol agent sends.
pub fn acp(message: &Json) -> Fact {
    let params = message.get("params").cloned().unwrap_or(Json::Null);
    match message.text("method") {
        Some("session/update") => {
            let update = params.get("update").cloned().unwrap_or(Json::Null);
            let kind = update.text("sessionUpdate").unwrap_or("unnamed");
            let finished = matches!(update.text("status"), Some("completed" | "failed"));
            match (kind, update.pointer("/content/text").and_then(Json::as_str)) {
                (
                    "agent_message_chunk" | "agent_thought_chunk" | "user_message_chunk",
                    Some(text),
                ) => Fact::Part {
                    name: kind.trim_end_matches("_chunk").to_owned(),
                    text: text.to_owned(),
                },
                ("tool_call_update", _) if !finished => Fact::counted(kind),
                ("tool_call" | "tool_call_update", _) => Fact::event(kind, None, update.clone()),
                _ => Fact::event(&format!("update_{kind}"), None, update.clone()),
            }
        }
        Some("session/request_permission") => {
            let call = params.get("toolCall");
            let field = |name: &str| call.and_then(|call| call.get(name)).cloned();
            Fact::event(
                "request_permission",
                None,
                json!({
                    "request_id": message.get("id"),
                    "tool_call": {
                        "toolCallId": field("toolCallId"),
                        "kind": field("kind"),
                    },
                    "options": params.get("options"),
                }),
            )
        }
        Some(method) => Fact::event(method, None, params),
        None => Fact::event("response", None, without(message.clone(), &["jsonrpc"])),
    }
}

/// A notification or request of Codex's app-server for one thread.
pub fn codex_server(message: &Json) -> Fact {
    let method = message.text("method").unwrap_or("response");
    let mut data = message.get("params").cloned().unwrap_or(Json::Null);
    let delta = method.ends_with("elta") || method.ends_with("/progress");
    match method {
        _ if delta => return Fact::counted(method),
        "item/completed" => {
            // A generated image is a file the item names; its bytes in the
            // message are a second copy.
            if data.pointer("/item/type").and_then(Json::as_str) == Some("imageGeneration") {
                sized(&mut data["item"], "result");
            }
            return Fact::Message { id: None, data };
        }
        // Completed items hold what these build up, the rollout the token
        // counts and the registry route the status.
        "item/started"
        | "item/fileChange/patchUpdated"
        | "item/reasoning/summaryPartAdded"
        | "item/commandExecution/terminalInteraction"
        | "turn/diff/updated"
        | "thread/tokenUsage/updated"
        | "thread/status/changed"
        | "thread/realtime/sdp" => return Fact::counted(method),
        "turn/started" | "turn/completed" => {
            if let Some(turn) = data.get_mut("turn") {
                *turn = without(turn.take(), &["items"]);
            }
        }
        "thread/started" => {
            if let Some(thread) = data.get_mut("thread") {
                *thread = without(thread.take(), &["turns", "preview"]);
            }
        }
        // The item each names holds the command, the arguments or the change.
        _ => {
            for field in ["command", "commandActions", "arguments", "action"] {
                sized(&mut data, field);
            }
        }
    }
    if let (Some(map), Some(id)) = (data.as_object_mut(), message.get("id")) {
        map.insert("request_id".into(), id.clone());
    }
    Fact::event(method, None, data)
}

/// Which harness printed a line, when the line is one of its stream's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Printed {
    Claude,
    CodexExec,
}

fn printed(line: &Json) -> Option<Printed> {
    let ty = line.text("type")?;
    if ty == "thread.started" && line.text("thread_id").is_some() {
        return Some(Printed::CodexExec);
    }
    // A transcript names its session `sessionId`.
    let claude = line.text("session_id").is_some()
        && line.text("uuid").is_some()
        && line.get("sessionId").is_none()
        && matches!(
            ty,
            "system" | "assistant" | "user" | "result" | "stream_event" | "rate_limit_event"
        );
    claude.then_some(Printed::Claude)
}

/// A line the holder of a control connection wrote to the spool.
fn is_spooled(line: &Json) -> bool {
    line.text("route") == Some(ROUTE)
}

/// The first JSON object decides. Lines before it that are not JSON are a
/// shell's or the harness's own notices, saved with the stream.
pub fn recognize_lines(_path: &Path, input: &mut dyn BufRead) -> std::io::Result<bool> {
    const NOTICES: usize = 64;
    let mut line = Vec::new();
    for _ in 0..NOTICES {
        line.clear();
        if input.read_until(b'\n', &mut line)? == 0 {
            return Ok(false);
        }
        if let Ok(value @ Json::Object(_)) = serde_json::from_slice::<Json>(&line) {
            return Ok(printed(&value).is_some());
        }
    }
    Ok(false)
}

pub fn open(_path: &Path) -> Option<Parse> {
    Some(Parse::Lines(Box::new(HarnessStream)))
}

pub(crate) struct HarnessStream;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct ParserState {
    claude: ClaudeState,
    /// The `codex exec` run being read; a file can hold several.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    run: Option<Run>,
    #[serde(default)]
    runs: u64,
}

/// What is still open in a `codex exec` run.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Run {
    thread: String,
    run: u64,
    turn: u64,
    /// Lines read of the run, which tell apart events alike in all else.
    line: u64,
    turn_open: bool,
    /// Items started and not completed, by their ID in the run.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    items: BTreeMap<String, Json>,
    range: (u64, u64),
}

impl Run {
    fn event(&self, name: &str, mut data: Json, range: (u64, u64), out: &mut Output) {
        if let Some(map) = data.as_object_mut() {
            map.remove("type");
            map.insert("protocol".into(), "codex_exec_json".into());
            map.insert("run".into(), self.run.into());
            map.insert("turn".into(), self.turn.into());
            map.insert("line".into(), self.line.into());
        }
        out.push_event(Event {
            range: Some(range),
            ..Event::new(
                session_id("codex", &self.thread),
                format!("{STREAM_PREFIX}{}", snake_case(name)),
                None,
                data,
            )
        });
    }

    /// The stream ended, or another run began, with these still open.
    fn end(&self, out: &mut Output) {
        for item in self.items.values() {
            let data = json!({"item": item, "reason": "the stream ended before it completed"});
            self.event("item_unfinished", data, self.range, out);
        }
        if self.turn_open {
            let data = json!({"reason": "the stream ended before the turn did"});
            self.event("turn_unfinished", data, self.range, out);
        }
    }
}

fn session_id(origin: &str, native: &str) -> Option<SessionId> {
    SessionId::parse(&format!("{origin}:{native}")).ok()
}

impl HarnessStream {
    fn codex(
        state: &mut ParserState,
        ty: &str,
        record: Record<'_>,
        v: &Json,
        out: &mut Output,
    ) -> RecordOutcome {
        if ty == "thread.started" {
            let Some(session) = v.text("thread_id").and_then(|id| session_id("codex", id)) else {
                return RecordOutcome::unreadable("thread.started names no thread");
            };
            if let Some(run) = state.run.take() {
                run.end(out);
            }
            state.runs += 1;
            state.run = Some(Run {
                thread: session.native().to_string(),
                run: state.runs,
                ..Run::default()
            });
            out.sessions.push(Session::new(session, SessionKind::Main));
        }
        let Some(run) = &mut state.run else {
            return RecordOutcome::skipped("event before a thread was named");
        };
        run.line += 1;
        run.range = record.range();
        let id = v
            .pointer("/item/id")
            .and_then(Json::as_str)
            .unwrap_or_default()
            .to_owned();
        match ty {
            "turn.started" => {
                run.turn += 1;
                run.turn_open = true;
            }
            "turn.completed" | "turn.failed" => run.turn_open = false,
            "item.started" | "item.updated" => {
                run.items.insert(id, v["item"].clone());
                return RecordOutcome::skipped(
                    "its completion, or the stream's end, carries the item",
                );
            }
            "item.completed" => {
                run.items.remove(&id);
                run.event(ty, json!({"item": v["item"]}), record.range(), out);
                return RecordOutcome::Used;
            }
            _ => {}
        }
        run.event(ty, v.clone(), record.range(), out);
        RecordOutcome::Used
    }

    fn claude_message(
        state: &mut ParserState,
        native: &str,
        record: Record<'_>,
        message: &Json,
        out: &mut Output,
        records: &mut Records,
    ) -> RecordOutcome {
        let reader = ClaudeCode {
            file: File::Main {
                stem: native.to_owned(),
            },
        };
        let message = transcript_record(native, message);
        reader.parse_record(&mut state.claude, record, &message, out, records)
    }

    /// A finished message a control connection carried.
    fn spooled_message(
        state: &mut ParserState,
        record: Record<'_>,
        line: &Json,
        out: &mut Output,
        records: &mut Records,
    ) -> RecordOutcome {
        let message = line.pointer("/payload/message").unwrap_or(&Json::Null);
        let Some(native) = line.text("session_id") else {
            return RecordOutcome::skipped("message names no session");
        };
        match line.text("provider") {
            Some(crate::claude_code::ORIGIN) => {
                Self::claude_message(state, native, record, message, out, records)
            }
            Some("codex") => {
                let at = message
                    .get("completedAtMs")
                    .and_then(crate::time::epoch_millis)
                    .or_else(|| line.get("at_ns").and_then(crate::time::epoch_nanos))
                    .map(crate::time::SourceTime::captured);
                crate::codex::server_item(native, record, message, at, out).unwrap_or_else(|| {
                    let mut data = line["payload"].clone();
                    if let (Some(map), Some(id)) = (data.as_object_mut(), line.get("event_id")) {
                        map.insert("event_id".into(), id.clone());
                    }
                    out.push_event(Event {
                        range: Some(record.range()),
                        ..Event::new(
                            session_id("codex", native),
                            format!("{STREAM_PREFIX}item_completed"),
                            at,
                            data,
                        )
                    });
                    RecordOutcome::Used
                })
            }
            _ => RecordOutcome::unreadable("message of a harness whose messages are not read"),
        }
    }

    fn claude(
        state: &mut ParserState,
        record: Record<'_>,
        v: &Json,
        out: &mut Output,
        records: &mut Records,
    ) -> RecordOutcome {
        let Some(native) = v.text("session_id") else {
            return RecordOutcome::skipped("message names no session");
        };
        let Some(session) = session_id(crate::claude_code::ORIGIN, native) else {
            return RecordOutcome::unreadable("unusable session ID");
        };
        let (name, id, mut data) = match claude(v) {
            Fact::Message { data, .. } => {
                return Self::claude_message(state, native, record, &data, out, records);
            }
            Fact::Counted(_) | Fact::Part { .. } => {
                return RecordOutcome::skipped(
                    "progress, or a part of a message that follows whole",
                );
            }
            Fact::Event { name, id, data } => (name, id, data),
        };
        if name == "init" {
            let mut stated = Session::new(session.clone(), SessionKind::Main);
            if let Some(cwd) = v.text("cwd") {
                stated.offer_cwd(cwd);
            }
            stated.tool_version = v.text("claude_code_version").map(str::to_owned);
            out.sessions.push(stated);
        }
        if let Some(map) = data.as_object_mut() {
            map.insert("protocol".into(), "claude_stream_json".into());
            if let Some(id) = id {
                map.insert("event_id".into(), id.into());
            }
        }
        out.push_event(Event {
            range: Some(record.range()),
            ..Event::new(
                Some(session),
                format!("{STREAM_PREFIX}{name}"),
                v.get("timestamp").and_then(crate::time::rfc3339),
                data,
            )
        });
        RecordOutcome::Used
    }
}

/// A stream's message under the names its transcript record uses, without
/// the usage, which the stream takes before the response is finished.
fn transcript_record(session: &str, v: &Json) -> Json {
    let mut out = serde_json::Map::new();
    out.insert("sessionId".into(), session.into());
    for (stream, transcript) in [
        ("type", "type"),
        ("uuid", "uuid"),
        ("timestamp", "timestamp"),
        ("request_id", "requestId"),
        ("tool_use_result", "toolUseResult"),
        ("thinking_duration_ms", "thinkingDurationMs"),
        ("isSynthetic", "isMeta"),
        ("error", "error"),
    ] {
        if let Some(value) = v.get(stream).filter(|value| !value.is_null()) {
            out.insert(transcript.into(), value.clone());
        }
    }
    if let Some(message) = v.get("message") {
        out.insert("message".into(), without(message.clone(), &["usage"]));
    }
    // A program writes this protocol's input, so a prompt in it states no
    // person as its writer.
    if v.text("type") == Some("user") && v.get("tool_use_result").is_none() {
        out.insert("promptSource".into(), "sdk".into());
    }
    Json::Object(out)
}

impl Parser for HarnessStream {
    type ParserState = ParserState;

    fn kind(&self, value: &Json) -> String {
        if is_spooled(value) {
            return HookSpool::default().kind(value);
        }
        match (value.text("type"), value.text("subtype")) {
            (Some(ty), Some(subtype)) => format!("{ty}/{subtype}"),
            (Some(ty), _) => ty.to_owned(),
            (None, _) => "?".to_owned(),
        }
    }

    fn parse_record(
        &self,
        state: &mut ParserState,
        record: Record<'_>,
        value: &Json,
        out: &mut Output,
        records: &mut Records,
    ) -> RecordOutcome {
        if is_spooled(value) {
            if value.text("event") == Some(MESSAGE) {
                return Self::spooled_message(state, record, value, out, records);
            }
            let spool = HookSpool::default();
            return spool.parse_record(&mut Default::default(), record, value, out, records);
        }
        let Some(ty) = value.text("type") else {
            return RecordOutcome::skipped("no type field");
        };
        if value.get("session_id").is_some() || printed(value) == Some(Printed::Claude) {
            return Self::claude(state, record, value, out, records);
        }
        Self::codex(state, ty, record, value, out)
    }

    fn flush(&self, state: &mut ParserState, out: &mut Output, finished: bool) {
        if finished && let Some(run) = state.run.take() {
            run.end(out);
        }
    }
}

#[cfg(test)]
mod tests;
