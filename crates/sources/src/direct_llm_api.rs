//! Direct provider API calls as the `sinnix-llm` client captures them: one
//! sinnix-capture-v1 JSONL record before each request is sent, then one with
//! the observed result, in daily files of the client's capture directory.
//!
//! A run (the calls sharing the client's run identifier) is one session and
//! each call is one turn: the request's system text, tools, output format
//! and messages are the prompt side, the response's content the answer. A
//! call without a run is a session of its own. A retry repeats the call's
//! ID with a higher attempt number and stays the same turn. The calling
//! agent session, when the client records one, spawned the run.
//!
//! Every record is also an event of its session: `api_request` says a
//! request was sent, `api_result` what came back (status, completeness,
//! transport error, the provider's error, a partial body as observed). Only
//! a complete 2xx result states the answer, so an error is a turn with that
//! error and no answer, and a request without a result is a turn whose
//! outcome is unknown. Every name is the call's, so a call whose request
//! and result lie in different files (across midnight) is one turn.
//! Headers stay in the stored record and never become text.

use crate::document::{message_id, session_id};
use crate::fields::ExpectedType as T;
use crate::fields::{Fields, Rule};
use crate::lines::Record;
use crate::parse::{MessageRow, Output, Parse, Parser};
use crate::time::{self, SourceTime};
use crate::{RecordOutcome, Records};
use polylogue_model::{
    Block, Event, IdKind, Json, JsonExt, Link, LinkKind, Message, MessageId, Role, Session,
    SessionId, SessionKind, ToolAction, Usage,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::Path;

pub const ORIGIN: &str = "direct-llm-api";
/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("direct-llm-api", 5);

/// The client's capture directory: its own variable, which the client
/// writes to and a deployment sets for both.
pub const ROOT: crate::origin::Root = crate::origin::Root {
    env: Some("SINNIX_LLM_CAPTURE_DIR"),
    default: ".local/state/sinnix-llm",
};
/// The daily capture files, named after the directory (the lane).
pub(crate) const LOCATIONS: &[&str] = &["*.jsonl"];

const ENVELOPE_SCHEMA: &str = "sinnix-capture-v1";

/// A request parameter that changes nothing a reader is shown.
const PARAMETER: Rule = Rule::Kept("a request parameter in the stored record");

/// A capture record: the writer puts its keys in sorted order, so a record
/// opens with `host`. The location has already narrowed the file down to
/// the client's directory.
pub fn recognize(_path: &Path, head: &crate::document::Head<'_>) -> bool {
    crate::document::first_key(head.bytes) == Some("host")
}

pub fn open(_path: &Path) -> Option<Parse> {
    Some(Parse::Lines(Box::new(DirectApi)))
}

static ENVELOPE: Fields = Fields::new(
    "record",
    &[
        ("schema", Rule::Read(T::String)),
        ("schema_version", Rule::Read(T::Number)),
        ("ts", Rule::Read(T::Number)),
        (
            "lane",
            Rule::Kept("the capture lane, which names the directory"),
        ),
        (
            "host",
            Rule::Kept("the capturing machine, which the input records"),
        ),
        ("seq", Rule::Kept("the capture writer's sequence number")),
        ("raw_ref", Rule::Kept("always empty for this lane")),
        ("payload.call_id", Rule::Read(T::String)),
        ("payload.attempt", Rule::Read(T::Number)),
        ("payload.phase", Rule::Read(T::String)),
        ("payload.url", Rule::Read(T::String)),
        ("payload.method", Rule::Kept("always POST")),
        ("payload.completeness", Rule::Read(T::String)),
        ("payload.http_status", Rule::Read(T::Number)),
        ("payload.transport_error", Rule::Read(T::String)),
        ("payload.credentials_redacted", Rule::Read(T::Boolean)),
        ("payload.body.encoding", Rule::Read(T::String)),
        ("payload.body.data", Rule::Read(T::String)),
        ("payload.run", Rule::Read(T::String)),
        ("payload.caller.harness", Rule::Read(T::String)),
        ("payload.caller.session", Rule::Read(T::String)),
        (
            "payload.headers",
            Rule::Kept("HTTP headers stay in the stored record and never become text"),
        ),
        (
            "payload.polylogue",
            Rule::Kept("the client's former note that no reader took the lane"),
        ),
    ],
);

static MESSAGES_REQUEST: Fields = Fields::new(
    "messages request",
    &[
        ("model", Rule::Read(T::String)),
        ("system", Rule::Read(T::StringOrArray)),
        ("system[].type", Rule::Read(T::String)),
        ("system[].text", Rule::Read(T::String)),
        (
            "system[].cache_control",
            Rule::Excluded("a cache directive; the response's usage says what was cached"),
        ),
        ("messages", Rule::Read(T::Array)),
        ("messages[].role", Rule::Read(T::String)),
        (
            "messages[].content",
            Rule::ReadWhole("message content, read as Anthropic content blocks"),
        ),
        (
            "tools",
            Rule::ReadWhole("the declared tools, kept as a block"),
        ),
        (
            "output_config",
            Rule::ReadWhole("the output format, kept as a block"),
        ),
        ("max_tokens", PARAMETER),
        ("temperature", PARAMETER),
        ("top_p", PARAMETER),
        ("top_k", PARAMETER),
        ("stop_sequences", PARAMETER),
        ("metadata", PARAMETER),
        ("thinking", PARAMETER),
        ("tool_choice", PARAMETER),
        ("service_tier", PARAMETER),
        ("container", PARAMETER),
        ("mcp_servers", PARAMETER),
        ("context_management", PARAMETER),
        ("inference_geo", PARAMETER),
    ],
);

static RESPONSES_REQUEST: Fields = Fields::new(
    "responses request",
    &[
        ("model", Rule::Read(T::String)),
        ("instructions", Rule::Read(T::String)),
        ("input", Rule::Read(T::StringOrArray)),
        (
            "input[]",
            Rule::ReadWhole("an input item, read as a chat message"),
        ),
        (
            "tools",
            Rule::ReadWhole("the declared tools, kept as a block"),
        ),
        (
            "text",
            Rule::ReadWhole("the output format, kept as a block"),
        ),
        ("max_output_tokens", PARAMETER),
        ("reasoning", PARAMETER),
        ("store", PARAMETER),
        ("temperature", PARAMETER),
        ("top_p", PARAMETER),
        ("metadata", PARAMETER),
        ("tool_choice", PARAMETER),
        ("parallel_tool_calls", PARAMETER),
        ("previous_response_id", PARAMETER),
        ("service_tier", PARAMETER),
        ("truncation", PARAMETER),
        ("include", PARAMETER),
        ("prompt_cache_key", PARAMETER),
        ("safety_identifier", PARAMETER),
        ("user", PARAMETER),
    ],
);

static DECISIONS_REQUEST: Fields = Fields::new(
    "decisions request",
    &[
        ("model", Rule::Read(T::String)),
        ("input", Rule::Read(T::StringOrArray)),
        ("questions", Rule::Read(T::Array)),
        ("questions[].name", Rule::Read(T::String)),
        ("questions[].type", Rule::Read(T::String)),
        ("questions[].instructions", Rule::Read(T::String)),
        (
            "questions[].options",
            Rule::ReadWhole("the question's options, kept with the questions block"),
        ),
        (
            "questions[].levels",
            Rule::ReadWhole("the question's levels, kept with the questions block"),
        ),
        ("metadata", PARAMETER),
        ("prompt_cache_key", PARAMETER),
        ("service_tier", PARAMETER),
    ],
);

static MESSAGES_RESPONSE: Fields = Fields::new(
    "messages response",
    &[
        ("id", Rule::Read(T::String)),
        ("type", Rule::Read(T::String)),
        ("role", Rule::Read(T::String)),
        ("model", Rule::Read(T::String)),
        (
            "content",
            Rule::ReadWhole("the answer, read as Anthropic content blocks"),
        ),
        ("stop_reason", Rule::Read(T::String)),
        ("usage.input_tokens", Rule::Read(T::Number)),
        ("usage.output_tokens", Rule::Read(T::Number)),
        ("usage.cache_read_input_tokens", Rule::Read(T::Number)),
        ("usage.cache_creation_input_tokens", Rule::Read(T::Number)),
        (
            "usage.cache_creation.ephemeral_1h_input_tokens",
            Rule::Read(T::Number),
        ),
        (
            "usage.cache_creation.ephemeral_5m_input_tokens",
            Rule::Kept("the five-minute part of the cache writes, which the total implies"),
        ),
        (
            "usage.output_tokens_details.thinking_tokens",
            Rule::Read(T::Number),
        ),
        ("usage.service_tier", Rule::Read(T::String)),
        ("usage.speed", Rule::Read(T::String)),
        (
            "usage.inference_geo",
            Rule::Kept("where the provider served the call"),
        ),
        (
            "usage.server_tool_use",
            Rule::Kept("server tool counts in the stored record"),
        ),
        (
            "stop_sequence",
            Rule::Kept("the stop sequence that ended the answer"),
        ),
        (
            "stop_details",
            Rule::Kept("provider stop details in the stored record"),
        ),
        (
            "container",
            Rule::Kept("the code execution container, when one ran"),
        ),
        (
            "diagnostics",
            Rule::Kept("provider diagnostics in the stored record"),
        ),
        (
            "context_management",
            Rule::Kept("provider context edits in the stored record"),
        ),
    ],
);

static RESPONSES_RESPONSE: Fields = Fields::new(
    "responses response",
    &[
        ("id", Rule::Read(T::String)),
        ("object", Rule::Read(T::String)),
        ("model", Rule::Read(T::String)),
        ("status", Rule::Read(T::String)),
        ("incomplete_details.reason", Rule::Read(T::String)),
        ("output", Rule::ReadWhole("the answer's output items")),
        ("usage.input_tokens", Rule::Read(T::Number)),
        (
            "usage.input_tokens_details.cached_tokens",
            Rule::Read(T::Number),
        ),
        ("usage.output_tokens", Rule::Read(T::Number)),
        (
            "usage.output_tokens_details.reasoning_tokens",
            Rule::Read(T::Number),
        ),
        (
            "usage.total_tokens",
            Rule::Kept("the sum of the counts read"),
        ),
        ("service_tier", Rule::Read(T::String)),
        (
            "created_at",
            Rule::Kept("the provider's creation time; the capture times the call"),
        ),
        (
            "completed_at",
            Rule::Kept("the provider's completion time in the stored record"),
        ),
        ("error", Rule::Kept("always empty in a returned response")),
        // The response echoes the request's settings.
        ("instructions", PARAMETER),
        ("max_output_tokens", PARAMETER),
        ("parallel_tool_calls", PARAMETER),
        ("previous_response_id", PARAMETER),
        ("reasoning", PARAMETER),
        ("store", PARAMETER),
        ("temperature", PARAMETER),
        ("text", PARAMETER),
        ("tool_choice", PARAMETER),
        ("tools", PARAMETER),
        ("top_p", PARAMETER),
        ("truncation", PARAMETER),
        ("metadata", PARAMETER),
        ("user", PARAMETER),
        ("background", PARAMETER),
        ("max_tool_calls", PARAMETER),
        ("prompt_cache_key", PARAMETER),
        ("safety_identifier", PARAMETER),
        ("top_logprobs", PARAMETER),
        ("billing", PARAMETER),
    ],
);

static DECISIONS_RESPONSE: Fields = Fields::new(
    "decisions response",
    &[
        ("id", Rule::Read(T::String)),
        ("object", Rule::Read(T::String)),
        ("model", Rule::Read(T::String)),
        ("status", Rule::Read(T::String)),
        ("answers", Rule::ReadWhole("the answers, one block each")),
        ("usage.input_tokens", Rule::Read(T::Number)),
        (
            "usage.input_tokens_details.cached_tokens",
            Rule::Read(T::Number),
        ),
        (
            "usage.input_tokens_details.cache_write_tokens",
            Rule::Read(T::Number),
        ),
        (
            "usage.input_tokens_details.cache_write_tokens_details.ttl_12h_tokens",
            Rule::Read(T::Number),
        ),
        (
            "usage.input_tokens_details.cache_write_tokens_details.ttl_30m_tokens",
            Rule::Kept("the cache writes that are not 12-hour writes"),
        ),
        ("usage.output_tokens", Rule::Read(T::Number)),
        (
            "usage.total_tokens",
            Rule::Kept("the sum of the counts read"),
        ),
        ("service_tier", Rule::Read(T::String)),
        (
            "created_at",
            Rule::Kept("the provider's creation time; the capture times the call"),
        ),
    ],
);

static ERROR_RESPONSE: Fields = Fields::new(
    "error response",
    &[
        ("type", Rule::Read(T::String)),
        ("error.type", Rule::Read(T::String)),
        ("error.message", Rule::Read(T::String)),
        ("error.code", Rule::Read(T::StringOrNumber)),
        ("error.param", Rule::Read(T::String)),
        ("request_id", Rule::Kept("the provider's request ID")),
    ],
);

/// The provider API a call went to, from the path of its URL.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Endpoint {
    /// Anthropic Messages.
    Messages,
    /// OpenAI Responses.
    Responses,
    /// OpenAI Decisions.
    Decisions,
}

impl Endpoint {
    fn name(self) -> &'static str {
        match self {
            Self::Messages => "messages",
            Self::Responses => "responses",
            Self::Decisions => "decisions",
        }
    }

    fn of(url: &str) -> Option<Self> {
        let path = url.split(['?', '#']).next()?;
        match path.rsplit('/').next()? {
            "messages" => Some(Self::Messages),
            "responses" => Some(Self::Responses),
            "decisions" => Some(Self::Decisions),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ParserState {
    /// Sessions this chain has stated, so each is stated once with its link.
    stated: BTreeSet<String>,
}

pub(crate) struct DirectApi;

impl Parser for DirectApi {
    type ParserState = ParserState;

    fn kind(&self, value: &Json) -> String {
        match value.pointer("/payload/phase").and_then(Json::as_str) {
            Some(phase @ ("request" | "result")) => phase.to_owned(),
            _ => "?".to_owned(),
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
        records.fields("record", value, &ENVELOPE);
        if value.str("schema") != Some(ENVELOPE_SCHEMA) {
            return RecordOutcome::unreadable("not a sinnix-capture-v1 record");
        }
        let Some(payload) = value.get("payload").filter(|p| p.is_object()) else {
            return RecordOutcome::unreadable("a capture record without a payload");
        };
        let Some(call) = payload.str("call_id").filter(|id| !id.is_empty()) else {
            return RecordOutcome::unreadable("a call record without a call ID");
        };
        let Some(endpoint) = payload.str("url").and_then(Endpoint::of) else {
            return RecordOutcome::unreadable("a call to an endpoint no reader reads");
        };
        let run = payload.str("run").filter(|run| !run.is_empty());
        let Some(session) = session_id(ORIGIN, run.unwrap_or(call)) else {
            return RecordOutcome::unreadable("an unusable run or call ID");
        };
        let call = Call {
            id: call,
            endpoint,
            session,
            attempt: payload.u64("attempt").unwrap_or(1),
            at: value.get("ts").and_then(time::epoch_seconds),
            range: (record.offset, record.offset + record.bytes.len() as u64),
        };
        state_session(state, out, &call.session, payload);
        match payload.str("phase") {
            Some("request") => request(out, records, &call, payload),
            Some("result") => result(out, records, &call, payload),
            _ => RecordOutcome::unreadable("a record that is neither a request nor a result"),
        }
    }
}

/// What every record of a call says about it.
struct Call<'a> {
    id: &'a str,
    endpoint: Endpoint,
    session: SessionId,
    attempt: u64,
    at: Option<SourceTime>,
    range: (u64, u64),
}

impl Call<'_> {
    /// A message of this call, named by the call and its part.
    fn message(&self, part: &str, role: Role) -> Option<Message> {
        let id = message_id(ORIGIN, &format!("{}:{part}", self.id))?;
        Some(message(id, self.session.clone(), role, self.at))
    }

    /// The event a record of this call is: that the request was sent, or
    /// what came back.
    fn event(&self, kind: &str, data: Json) -> Event {
        let (at, accuracy) = time::parts(self.at);
        Event {
            session: Some(self.session.clone()),
            kind: kind.to_owned(),
            at,
            at_quality: accuracy.quality,
            at_precision: accuracy.precision,
            at_until: accuracy.until,
            after: None,
            range: Some(self.range),
            data,
        }
    }
}

/// States a run's session the first time the chain names it, with the
/// agent session that started it when the client recorded one.
fn state_session(state: &mut ParserState, out: &mut Output, session: &SessionId, payload: &Json) {
    if !state.stated.insert(session.to_string()) {
        return;
    }
    out.sessions
        .push(Session::new(session.clone(), SessionKind::Main));
    let caller = payload.get("caller");
    let harness = caller.and_then(|c| c.str("harness"));
    let native = caller
        .and_then(|c| c.str("session"))
        .filter(|s| !s.is_empty());
    // The harness names its own origin: `claude-code` or `codex`.
    if let Some(parent) = harness.zip(native).and_then(|(h, n)| session_id(h, n)) {
        out.links.push(Link {
            kind: LinkKind::Spawn,
            copies_prefix: false,
            reason: None,
            parent,
            child: session.clone(),
            branch_point: None,
            call_id: None,
            evidence: "payload.caller.session".into(),
        });
    }
}

/// A request: the event that it was sent and, for the call's first
/// attempt, its prompt. A retry sends the same body again.
fn request(
    out: &mut Output,
    records: &mut Records,
    call: &Call<'_>,
    payload: &Json,
) -> RecordOutcome {
    let body = body_json(payload);
    out.push_event(call.event(
        "api_request",
        serde_json::json!({
            "call_id": call.id,
            "attempt": call.attempt,
            "endpoint": call.endpoint.name(),
            "model": body.as_ref().and_then(|b| b.get("model")),
        }),
    ));
    if call.attempt > 1 {
        return RecordOutcome::Used;
    }
    let Some(body) = body else {
        return RecordOutcome::unreadable("a request body that is not UTF-8 JSON");
    };
    let declared = match call.endpoint {
        Endpoint::Messages => &MESSAGES_REQUEST,
        Endpoint::Responses => &RESPONSES_REQUEST,
        Endpoint::Decisions => &DECISIONS_REQUEST,
    };
    records.fields(declared.kind(""), &body, declared);
    let prompt = match prompt(call.endpoint, &body, &mut out.blobs) {
        Ok(prompt) => prompt,
        Err(reason) => return RecordOutcome::unreadable(reason),
    };
    for (index, (role, blocks)) in prompt.into_iter().enumerate() {
        let part = if role == Role::System {
            "system".to_owned()
        } else {
            format!("request:{index}")
        };
        let Some(mut message) = call.message(&part, role) else {
            return RecordOutcome::unreadable("an unusable call ID");
        };
        message.blocks = blocks;
        if role == Role::Assistant {
            message.model = body.str("model").map(str::to_owned);
        }
        push(out, call.range, message);
    }
    RecordOutcome::Used
}

/// A result: the event of what came back and, when a complete answer
/// came, the answer. An HTTP error, a transport error and a cut-short body
/// are results with no answer; a partial body is kept in the event as
/// observed.
fn result(
    out: &mut Output,
    records: &mut Records,
    call: &Call<'_>,
    payload: &Json,
) -> RecordOutcome {
    let status = payload.u64("http_status");
    let completeness = payload.str("completeness").unwrap_or("unknown");
    let transport_error = payload.str("transport_error");
    let mut data = serde_json::json!({
        "call_id": call.id,
        "attempt": call.attempt,
        "http_status": status,
        "completeness": completeness,
        "transport_error": transport_error,
    });
    if payload.get("credentials_redacted").and_then(Json::as_bool) == Some(true) {
        data["credentials_redacted"] = Json::Bool(true);
    }
    let body = body_json(payload);
    match (status, &body) {
        (Some(200..=299), Some(body)) if completeness == "complete" => {
            let declared = match call.endpoint {
                Endpoint::Messages => &MESSAGES_RESPONSE,
                Endpoint::Responses => &RESPONSES_RESPONSE,
                Endpoint::Decisions => &DECISIONS_RESPONSE,
            };
            records.fields(declared.kind(""), body, declared);
            let Some(mut message) = call.message("answer", Role::Assistant) else {
                return RecordOutcome::unreadable("an unusable call ID");
            };
            fill_answer(&mut message, call.endpoint, body, &mut out.blobs);
            message
                .attrs
                .insert("attempt".into(), Json::from(call.attempt));
            push(out, call.range, message);
        }
        (Some(_), Some(body)) if body.get("error").is_some() => {
            records.fields(ERROR_RESPONSE.kind(""), body, &ERROR_RESPONSE);
            data["error"] = serde_json::json!({
                "type": body.pointer("/error/type").or_else(|| body.get("type")),
                "message": body.pointer("/error/message"),
                "code": body.pointer("/error/code"),
            });
        }
        _ => {
            if let Some(text) = payload
                .pointer("/body/data")
                .and_then(Json::as_str)
                .filter(|text| !text.is_empty())
            {
                data["body"] = Json::String(text.to_owned());
                data["body_encoding"] = payload
                    .pointer("/body/encoding")
                    .cloned()
                    .unwrap_or(Json::Null);
            }
        }
    }
    out.push_event(call.event("api_result", data));
    RecordOutcome::Used
}

fn message(id: MessageId, session: SessionId, role: Role, at: Option<SourceTime>) -> Message {
    let (at, accuracy) = time::parts(at);
    Message {
        id,
        session,
        parent: None,
        role,
        at,
        at_quality: accuracy.quality,
        at_precision: accuracy.precision,
        at_until: accuracy.until,
        model: None,
        prompt_kind: None,
        blocks: Vec::new(),
        usage: Usage::default(),
        stop_reason: None,
        reported_cost_usd: None,
        duration_ms: None,
        production: Default::default(),
        attrs: Default::default(),
    }
}

fn push(out: &mut Output, (offset, end): (u64, u64), message: Message) {
    out.messages.push(MessageRow {
        offset,
        end,
        id_kind: IdKind::Native,
        page_text: false,
        response: None,
        message,
        attributes: Default::default(),
    });
}

/// The body a record carries, when it is UTF-8 JSON.
fn body_json(payload: &Json) -> Option<Json> {
    if payload.pointer("/body/encoding").and_then(Json::as_str) != Some("utf-8") {
        return None;
    }
    serde_json::from_str(payload.pointer("/body/data")?.as_str()?).ok()
}

/// The prompt side of a request: the system message (system text, tools,
/// output format), then the request's own messages, each with its role.
/// The system message comes first even where the API takes it in another
/// field, and is left out when the request has none of it. A message whose
/// role the API does not define makes the request unreadable: its reason.
fn prompt(
    endpoint: Endpoint,
    body: &Json,
    blobs: &mut Vec<crate::parse::ExtractedBlob>,
) -> Result<Vec<(Role, Vec<Block>)>, String> {
    let mut system = Vec::new();
    let mut messages = Vec::new();
    match endpoint {
        Endpoint::Messages => {
            match body.get("system") {
                Some(Json::String(text)) => system.push(text_block(text)),
                Some(Json::Array(parts)) => system.extend(
                    parts
                        .iter()
                        .filter_map(|part| part.str("text"))
                        .map(text_block),
                ),
                _ => {}
            }
            for item in body.array("messages").into_iter().flatten() {
                let role = match item.str("role") {
                    Some("user") => Role::User,
                    Some("assistant") => Role::Assistant,
                    Some(other) => return Err(format!("unknown role {other}")),
                    None => return Err("a message with no role".into()),
                };
                let content = item.get("content").unwrap_or(&Json::Null);
                messages.push((
                    role,
                    crate::claude_code::blocks::blocks(item, content, blobs),
                ));
            }
        }
        Endpoint::Responses => {
            if let Some(text) = body.str("instructions") {
                system.push(text_block(text));
            }
            match body.get("input") {
                Some(Json::String(text)) => messages.push((Role::User, vec![text_block(text)])),
                Some(Json::Array(items)) => {
                    for item in items {
                        messages.push(input_item(item, blobs)?);
                    }
                }
                _ => {}
            }
        }
        Endpoint::Decisions => {
            let mut blocks = Vec::new();
            match body.get("input") {
                Some(Json::String(text)) => blocks.push(text_block(text)),
                Some(Json::Array(items)) => {
                    for item in items {
                        blocks.extend(input_item(item, blobs)?.1);
                    }
                }
                _ => {}
            }
            // Each question's instructions are prompt text; their names,
            // types, options and levels stay together in one block.
            let questions = body.array("questions").into_iter().flatten();
            blocks.extend(
                questions
                    .filter_map(|q| q.str("instructions"))
                    .map(text_block),
            );
            if let Some(questions) = body.get("questions") {
                blocks.push(Block::Other {
                    type_name: "questions".into(),
                    data: questions.clone(),
                });
            }
            messages.push((Role::User, blocks));
        }
    }
    let tools = body.get("tools").filter(|t| !t.is_null());
    let format = match endpoint {
        Endpoint::Messages => body.get("output_config"),
        Endpoint::Responses => body.get("text"),
        Endpoint::Decisions => None,
    }
    .filter(|f| !f.is_null());
    if let Some(tools) = tools {
        system.push(Block::Other {
            type_name: "tools".into(),
            data: tools.clone(),
        });
    }
    if let Some(format) = format {
        system.push(Block::Other {
            type_name: "output_format".into(),
            data: format.clone(),
        });
    }
    let mut prompt = Vec::new();
    if !system.is_empty() {
        prompt.push((Role::System, system));
    }
    prompt.extend(messages);
    Ok(prompt)
}

fn text_block(text: &str) -> Block {
    Block::Text {
        text: text.to_owned(),
    }
}

/// One Responses input item: a message as the chat reader reads it, or an
/// item of another type kept as a block. An item of another type has no
/// role of its own: an output sent back (`*_output`) is the caller's, any
/// other (a call, reasoning) repeats the model's. A message with a role the
/// API does not define, or with none, is an error: its reason.
fn input_item(
    item: &Json,
    blobs: &mut Vec<crate::parse::ExtractedBlob>,
) -> Result<(Role, Vec<Block>), String> {
    let typed = item.str("type").filter(|ty| *ty != "message");
    let role = match (item.str("role"), typed) {
        (Some("user"), _) => Role::User,
        (Some("assistant"), _) => Role::Assistant,
        (Some("system" | "developer"), _) => Role::System,
        (Some(other), _) => return Err(format!("unknown role {other}")),
        (None, Some(ty)) if ty.ends_with("_output") => Role::User,
        (None, Some(_)) => Role::Assistant,
        (None, None) => return Err("a message with no role".into()),
    };
    Ok(match typed {
        None => (role, crate::openai_chat::blocks(item, role, blobs)),
        Some(_) => (role, output_item(item, blobs)),
    })
}

/// The answer's content, model, usage and stop reason from a complete
/// response body.
fn fill_answer(
    message: &mut Message,
    endpoint: Endpoint,
    body: &Json,
    blobs: &mut Vec<crate::parse::ExtractedBlob>,
) {
    message.model = body.str("model").map(str::to_owned);
    if let Some(id) = body.str("id") {
        message
            .attrs
            .insert("response_id".into(), Json::String(id.to_owned()));
    }
    match endpoint {
        Endpoint::Messages => {
            let content = body.get("content").unwrap_or(&Json::Null);
            message.blocks = crate::claude_code::blocks::blocks(body, content, blobs);
            message.stop_reason = body.str("stop_reason").map(str::to_owned);
            if let Some(usage) = body.get("usage") {
                message.usage = crate::claude_code::usage(usage);
            }
        }
        Endpoint::Responses => {
            message.blocks = body
                .array("output")
                .into_iter()
                .flatten()
                .flat_map(|item| output_item(item, blobs))
                .collect();
            message.stop_reason = match body.str("status") {
                Some("incomplete") => body
                    .pointer("/incomplete_details/reason")
                    .and_then(Json::as_str)
                    .or(Some("incomplete")),
                status => status,
            }
            .map(str::to_owned);
            if let Some(usage) = body.get("usage") {
                message.usage = openai_usage(usage, body.str("service_tier"));
            }
        }
        Endpoint::Decisions => {
            message.blocks = body
                .array("answers")
                .into_iter()
                .flatten()
                .map(|answer| Block::Other {
                    type_name: if answer.str("type") == Some("refusal") {
                        "refusal"
                    } else {
                        "decision"
                    }
                    .into(),
                    data: answer.clone(),
                })
                .collect();
            message.stop_reason = body.str("status").map(str::to_owned);
            if let Some(usage) = body.get("usage") {
                message.usage = openai_usage(usage, body.str("service_tier"));
            }
        }
    }
}

/// One Responses output item as blocks.
fn output_item(item: &Json, blobs: &mut Vec<crate::parse::ExtractedBlob>) -> Vec<Block> {
    match item.str("type") {
        Some("message") => crate::openai_chat::blocks(item, Role::Assistant, blobs),
        Some("reasoning") => {
            let summary: Vec<&str> = item
                .array("summary")
                .into_iter()
                .flatten()
                .filter_map(|part| part.str("text"))
                .collect();
            let encrypted = item.str("encrypted_content").is_some();
            // OpenAI returns the reasoning itself only encrypted; the summary
            // is written for display and kept apart from it.
            vec![Block::Thinking {
                text: None,
                summary: (!summary.is_empty()).then(|| summary.join("\n\n")),
                signature: None,
                redacted: encrypted,
            }]
        }
        Some("function_call") => vec![Block::ToolCall {
            written_text: None,
            run_by_script: false,
            call_id: item.str("call_id").map(str::to_owned),
            tool: item.str("name").map(str::to_owned),
            action: ToolAction::Other,
            input: item
                .str("arguments")
                .and_then(|a| serde_json::from_str(a).ok())
                .or_else(|| item.get("arguments").cloned())
                .unwrap_or(Json::Null),
            command: None,
            path: None,
        }],
        other => vec![Block::Other {
            type_name: other.unwrap_or("output").to_owned(),
            data: item.clone(),
        }],
    }
}

/// OpenAI usage: input and output totals include their cached and
/// reasoning parts, which [`Usage`] keeps apart. A part larger than its
/// total leaves the remainder unknown.
fn openai_usage(u: &Json, service_tier: Option<&str>) -> Usage {
    let detail = |path: &str| u.pointer(path).and_then(Json::as_u64);
    let cached = detail("/input_tokens_details/cached_tokens");
    let written = detail("/input_tokens_details/cache_write_tokens");
    // Writes kept for 12 hours are the longer-lived part of `written`, which
    // `Usage` keeps in the same place as Anthropic's one-hour writes.
    let written_long = detail("/input_tokens_details/cache_write_tokens_details/ttl_12h_tokens");
    let reasoning = detail("/output_tokens_details/reasoning_tokens");
    // OpenAI reports cache writes only where it bills them; a missing count
    // is no writes, while a missing cached count leaves the split unknown.
    let input = Usage::uncached_input(u.u64("input_tokens"), cached)
        .and_then(|uncached| uncached.checked_sub(written.unwrap_or(0)));
    let output = u
        .u64("output_tokens")
        .and_then(|total| total.checked_sub(reasoning.unwrap_or(0)));
    Usage {
        input,
        cached_input: cached,
        cache_write: written,
        output,
        reasoning,
        cache_write_long: written_long,
        service_tier: service_tier
            .filter(|tier| !tier.is_empty())
            .map(str::to_owned),
        speed: None,
        input_including_cache: u.u64("input_tokens"),
    }
}

#[cfg(test)]
mod tests;
