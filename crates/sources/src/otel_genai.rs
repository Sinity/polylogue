//! OpenTelemetry GenAI spans, as OTLP JSON trace exports
//! (`{"resourceSpans": …}`, one document or one per line as the file
//! exporter writes them), following the GenAI semantic conventions.
//!
//! A conversation is a span's `gen_ai.conversation.id`, its recorded
//! parent's conversation, or its trace. Model calls can repeat their input
//! history across spans. Tool executions contribute a call and its result.
//! Spans that are not GenAI spans are counted and set aside.

use polylogue_model::JsonExt;
/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("otel-genai", 1);

mod spans;
mod stream;

use crate::document::first_byte;
use crate::document::{Sink, first_key, message_id, session_id};
use crate::export::{ExportParser, ExportState};
use crate::fields::{ExpectedType as T, Fields, Rule};
use crate::parse::{MessageRow, Parse, ParseStep};
use crate::{RecordOutcome, Records};
use polylogue_model::{
    Block, Event, Json, Message, PromptKind, Role, Session, SessionKind, ToolAction, ToolOutcome,
    Usage,
};
use std::collections::BTreeMap;
use std::path::Path;

pub const ORIGIN: &str = "otel-genai";

pub fn recognize(path: &Path, head: &crate::document::Head<'_>) -> bool {
    use crate::document::{Kind, ShapeKey};
    let ext = path.extension().and_then(|e| e.to_str());
    if !matches!(ext, Some("json" | "jsonl")) {
        return false;
    }
    match head.shape {
        Some(_) => {
            head.top() == Some(Kind::Object) && head.holds(ShapeKey::ResourceSpans, Kind::Array)
        }
        // A JSONL trace is no one JSON value: its first line decides.
        None => {
            first_byte(head.bytes) == Some(b'{') && first_key(head.bytes) == Some("resourceSpans")
        }
    }
}

pub fn open(_path: &Path) -> Option<Parse> {
    Some(Parse::Export(Box::new(OtelGenAi::default())))
}

#[derive(Default)]
pub(crate) struct OtelGenAi {
    refused_lines: u64,
}

static SPAN_FIELDS: Fields = Fields::new(
    "span",
    &[
        ("", Rule::Kept("complete span event as written")),
        ("traceId", Rule::Read(T::String)),
        ("spanId", Rule::Read(T::String)),
        ("parentSpanId", Rule::Read(T::String)),
        ("startTimeUnixNano", Rule::Read(T::StringOrNumber)),
        ("endTimeUnixNano", Rule::Read(T::StringOrNumber)),
        ("status.code", Rule::Read(T::StringOrNumber)),
    ],
);

/// One span with its attributes decoded from OTLP `AnyValue`s.
struct Span<'a> {
    trace: &'a str,
    start: Option<crate::time::SourceTime>,
    end_ns: Option<u64>,
    start_ns: Option<u64>,
    attrs: BTreeMap<String, Json>,
    raw: &'a Json,
}

fn nanos(span: &Json, key: &str) -> Option<u64> {
    span.get(key).and_then(|v| match v {
        Json::String(t) => t.parse().ok(),
        other => other.as_u64(),
    })
}

fn span(raw: &Json) -> Span<'_> {
    let start_ns = nanos(raw, "startTimeUnixNano");
    Span {
        trace: raw.str("traceId").unwrap_or(""),
        start: raw
            .get("startTimeUnixNano")
            .and_then(crate::time::epoch_nanos),
        start_ns,
        end_ns: nanos(raw, "endTimeUnixNano"),
        attrs: attributes(raw.get("attributes")),
        raw,
    }
}

impl Span<'_> {
    fn explicit_conversation(&self) -> Option<&str> {
        self.attrs
            .get("gen_ai.conversation.id")
            .and_then(Json::as_str)
            .filter(|id| !id.is_empty())
    }

    fn is_genai(&self) -> bool {
        self.attrs.keys().any(|k| k.starts_with("gen_ai."))
    }

    fn interval(&self) -> Option<crate::time::SourceTime> {
        let start = self.start?;
        Some(
            self.raw
                .get("endTimeUnixNano")
                .and_then(crate::time::epoch_nanos)
                .and_then(|end| start.with_until(end.timestamp()))
                .unwrap_or(start),
        )
    }
}

impl ExportParser for OtelGenAi {
    fn newest_time(&self) -> fn(&[u8]) -> Option<i64> {
        |raw| {
            let value: Json = serde_json::from_slice(raw).ok()?;
            let parsed = span(&value);
            if !parsed.is_genai() {
                return None;
            }
            // A tool span's result message is stamped with the span's end; its
            // call, and every message of a model span, with its start.
            let is_tool = parsed
                .attrs
                .get("gen_ai.operation.name")
                .and_then(Json::as_str)
                == Some("execute_tool");
            let end = is_tool
                .then(|| {
                    value
                        .get("endTimeUnixNano")
                        .and_then(crate::time::epoch_nanos)
                })
                .flatten();
            parsed
                .start
                .into_iter()
                .chain(end)
                .map(crate::time::SourceTime::unix_ms)
                .max()
        }
    }

    fn scan(
        &mut self,
        _input: &str,
        reader: &mut dyn crate::export::Input,
        items: &mut dyn crate::export::ItemSink,
    ) -> Result<crate::export::ScanStats, crate::export::ScanError> {
        self.refused_lines = 0;
        let (stats, refused) = stream::scan(reader, items)?;
        self.refused_lines = refused;
        Ok(stats)
    }
    fn begin(&mut self, length: u64, _: Option<&[u8]>) -> Result<Option<ParseStep>, String> {
        if self.refused_lines == 0 {
            return Ok(None);
        }
        let mut records = Records::default();
        for _ in 0..self.refused_lines {
            records.record("line", &RecordOutcome::unreadable("malformed JSON line"));
        }
        Ok(Some(ParseStep {
            output: Default::default(),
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
        first_sessions: &mut dyn ExportState,
    ) -> Result<(), String> {
        let value: Json = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        let value = &value;
        let span = span(value);
        let op = span
            .attrs
            .get("gen_ai.operation.name")
            .and_then(Json::as_str);
        if !span.is_genai() {
            static UNUSED: crate::fields::Fields = crate::fields::Fields::new("unused", &[]);
            sink.records.fields("span", value, &UNUSED);
            sink.records
                .record("span", &RecordOutcome::skipped("not a GenAI span"));
            return Ok(());
        }
        let selected = spans::selected(first_sessions, value)?;
        let conversation = selected
            .as_ref()
            .map(|(conversation, _)| conversation.as_str())
            .or_else(|| span.explicit_conversation())
            .unwrap_or(span.trace);
        let Some(sid) = session_id(ORIGIN, conversation) else {
            sink.records.record(
                "span",
                &RecordOutcome::unreadable("unusable conversation ID"),
            );
            return Ok(());
        };
        let kind = op.unwrap_or("gen_ai");
        sink.records.fields(kind, value, &SPAN_FIELDS);
        if let Some((_, winner)) = &selected {
            let id = value.str("spanId").expect("selected span has an ID");
            let hash = spans::digest(value, bytes);
            let key = format!("span\0{}\0{id}\0{hash}", span.trace);
            if first_sessions.claim_native_id(&key, &sid)?.is_some() {
                sink.records
                    .record(kind, &RecordOutcome::skipped("repeated OpenTelemetry span"));
                return Ok(());
            }
            if hash.to_hex().as_str() != winner.as_str() {
                let mut evidence = span_event(&span, &sid);
                evidence.kind = "otel_conflicting_span_id".into();
                evidence.data = serde_json::json!({
                    "reason": "different spans share the trace and span IDs",
                    "span": span.raw,
                });
                sink.out.push_event(evidence);
                sink.records.record(
                    kind,
                    &RecordOutcome::unreadable("conflicting OpenTelemetry span ID"),
                );
                return Ok(());
            }
        }
        if first_sessions
            .claim_native_id(&format!("session\0{conversation}"), &sid)?
            .is_none()
        {
            let mut s = Session::new(sid.clone(), SessionKind::Main);
            if let Some(at) = span.start {
                s.offer_start(at.timestamp(), at.accuracy())
                    .expect("decoded source time is valid");
            }
            sink.out.sessions.push(s);
        }
        sink.out.push_event(span_event(&span, &sid));
        match op {
            Some("execute_tool") => tool_span(&span, &sid, sink),
            _ => model_span(&span, &sid, first_sessions, sink)?,
        }
        sink.records.record(kind, &RecordOutcome::Used);
        Ok(())
    }
}

/// OTLP attributes (`[{"key", "value": AnyValue}]`) as plain JSON.
fn attributes(value: Option<&Json>) -> BTreeMap<String, Json> {
    let mut map = BTreeMap::new();
    for kv in value.and_then(Json::as_array).into_iter().flatten() {
        if let (Some(k), Some(v)) = (kv.str("key"), kv.get("value")) {
            map.insert(k.to_owned(), any_value(v));
        }
    }
    map
}

fn any_value(v: &Json) -> Json {
    for key in ["stringValue", "boolValue", "doubleValue", "bytesValue"] {
        if let Some(x) = v.get(key) {
            return x.clone();
        }
    }
    if let Some(i) = v.get("intValue") {
        return match i {
            Json::String(s) => s
                .parse::<i64>()
                .map(Json::from)
                .unwrap_or_else(|_| i.clone()),
            other => other.clone(),
        };
    }
    if let Some(items) = v.pointer("/arrayValue/values").and_then(Json::as_array) {
        return Json::Array(items.iter().map(any_value).collect());
    }
    if let Some(kv) = v.pointer("/kvlistValue/values") {
        return Json::Object(attributes(Some(kv)).into_iter().collect());
    }
    v.clone()
}

/// A messages attribute: a JSON string (the conventions' recommended
/// form) or an already structured array. `None` when the attribute is
/// present but holds no array of messages.
fn messages_attr(span: &Span, key: &str) -> Option<Vec<Json>> {
    match span.attrs.get(key) {
        None | Some(Json::Null) => Some(Vec::new()),
        Some(Json::String(s)) => serde_json::from_str::<Json>(s)
            .ok()
            .and_then(|v| v.as_array().cloned()),
        Some(Json::Array(items)) => Some(items.clone()),
        Some(_) => None,
    }
}

/// An event beside the span's own that says what of it could not be read.
fn span_diagnostic(span: &Span<'_>, sid: &polylogue_model::SessionId, data: Json) -> Event {
    let mut event = span_event(span, sid);
    event.kind = "otel_span_diagnostic".into();
    event.data = data;
    event
}

fn model_span(
    span: &Span,
    sid: &polylogue_model::SessionId,
    first_sessions: &mut dyn ExportState,
    sink: &mut Sink<'_>,
) -> Result<(), String> {
    let mut messages = |key: &str| {
        messages_attr(span, key).unwrap_or_else(|| {
            sink.out.push_event(span_diagnostic(
                span,
                sid,
                serde_json::json!({
                    "attribute": key,
                    "reason": "not a JSON array of messages; no messages were read from it",
                }),
            ));
            Vec::new()
        })
    };
    let inputs = messages("gen_ai.input.messages");
    let outputs = messages("gen_ai.output.messages");
    let model = span
        .attrs
        .get("gen_ai.response.model")
        .or_else(|| span.attrs.get("gen_ai.request.model"))
        .and_then(Json::as_str)
        .map(str::to_owned);
    let tokens = |k: &str| span.attrs.get(k).and_then(Json::as_u64);
    let cached = tokens("gen_ai.usage.cache_read.input_tokens");
    // The call's usage goes on the first output message this span stores,
    // even when outputs before it were empty or stored by another span.
    let mut usage = Some(Usage {
        input: tokens("gen_ai.usage.input_tokens").and_then(|i| i.checked_sub(cached.unwrap_or(0))),
        cached_input: cached,
        output: tokens("gen_ai.usage.output_tokens"),
        ..Usage::default()
    });
    let n = inputs.len();
    // Number equal messages in the supplied history so copies keep their
    // IDs. Outputs belong to this call even when the span did not include
    // an earlier equal output in its history.
    let mut occurrences = std::collections::HashMap::<String, u64>::new();
    let mut previous = None;
    for (place, m) in inputs.iter().chain(outputs.iter()).enumerate() {
        let is_output = place >= n;
        let role = match m.str("role") {
            Some("user") => Role::User,
            Some("system") => Role::System,
            Some("tool") => Role::User,
            Some("assistant") => Role::Assistant,
            _ => {
                sink.out.push_event(span_diagnostic(
                    span,
                    sid,
                    serde_json::json!({
                        "attribute": if is_output { "gen_ai.output.messages" } else { "gen_ai.input.messages" },
                        "position": if is_output { place - n } else { place },
                        "role": m.get("role"),
                        "reason": "message without a recognized role; authorship was not assigned",
                    }),
                ));
                continue;
            }
        };
        let blocks = parts(m);
        if blocks.is_empty() {
            continue;
        }
        let mut next_to_store = None;
        let (id, id_kind) = match m.str("id").filter(|s| !s.is_empty()) {
            Some(native) => (message_id(ORIGIN, native), polylogue_model::IdKind::Native),
            None => {
                let Some(name) = crate::content_ids::unnumbered_message_id(sid, role, &blocks)
                else {
                    continue;
                };
                let occurrence = occurrences.entry(name.clone()).or_default();
                let mut number = *occurrence;
                *occurrence += 1;
                let key = format!("message-occurrence\0{name}");
                if is_output && let Some(next) = first_sessions.metadata(&key)? {
                    let next = u64::from_le_bytes(
                        next.as_slice()
                            .try_into()
                            .map_err(|_| "invalid OpenTelemetry message occurrence")?,
                    );
                    number = number.max(next);
                }
                next_to_store = Some((key, number + 1));
                let id = crate::content_ids::numbered(ORIGIN, &name, number);
                (id, polylogue_model::IdKind::Content)
            }
        };
        let Some(id) = id else {
            continue;
        };
        let parent = previous.replace(id.clone());
        if first_sessions
            .claim_native_id(&format!("message\0{id}"), sid)?
            .is_some()
        {
            continue;
        }
        if let Some((key, next)) = next_to_store {
            // A newly claimed input extends the sequence: all earlier
            // occurrences of the same content were visited before it.
            first_sessions.remember_metadata(&key, &next.to_le_bytes())?;
        }
        let message = {
            let (at, time_accuracy) = crate::time::parts(if is_output { span.start } else { None });
            Message {
                id,
                session: sid.clone(),
                parent,
                role,
                at,
                at_quality: time_accuracy.quality,
                at_precision: time_accuracy.precision,
                at_until: time_accuracy.until,
                model: is_output.then(|| model.clone()).flatten(),
                prompt_kind: (role == Role::User).then_some(if m.str("role") == Some("tool") {
                    PromptKind::Harness
                } else {
                    PromptKind::Prose
                }),
                blocks,
                usage: if is_output {
                    usage.take().unwrap_or_default()
                } else {
                    Usage::default()
                },
                stop_reason: m.str("finish_reason").map(str::to_owned),
                reported_cost_usd: None,
                duration_ms: match (is_output, span.start_ns, span.end_ns) {
                    (true, Some(a), Some(b)) if b >= a => Some((b - a) / 1_000_000),
                    _ => None,
                },
                attrs: if is_output {
                    [("otel_span_clock".into(), serde_json::json!({
                    "basis":"call_start", "startTimeUnixNano":span.raw.get("startTimeUnixNano"),
                    "endTimeUnixNano":span.raw.get("endTimeUnixNano")
                }))].into_iter().collect()
                } else {
                    Default::default()
                },
                production: Default::default(),
            }
        };
        let offset = sink.position();
        sink.out.messages.push(MessageRow {
            response: None,
            page_text: false,
            id_kind,
            offset,
            end: offset + 1,
            message,
            attributes: Default::default(),
        });
    }
    Ok(())
}

fn span_event(span: &Span<'_>, sid: &polylogue_model::SessionId) -> Event {
    let (at, time_accuracy) = crate::time::parts(span.interval());
    Event {
        session: Some(sid.clone()),
        kind: "otel_span".into(),
        at,
        at_quality: time_accuracy.quality,
        at_precision: time_accuracy.precision,
        at_until: time_accuracy.until,
        after: None,
        range: None,
        data: span.raw.clone(),
    }
}

fn tool_outcome(status: Option<&Json>) -> ToolOutcome {
    match (status.and_then(Json::as_u64), status.and_then(Json::as_str)) {
        (Some(1), _) | (_, Some("1" | "STATUS_CODE_OK")) => ToolOutcome::Ok,
        (Some(2), _) | (_, Some("2" | "STATUS_CODE_ERROR")) => ToolOutcome::Error { reason: None },
        _ => ToolOutcome::Unknown {
            reason: polylogue_model::UnknownReason::StatusFieldUnreadable,
        },
    }
}

fn tool_span(span: &Span<'_>, sid: &polylogue_model::SessionId, sink: &mut Sink<'_>) {
    let coordinate = match span.raw.str("spanId").filter(|id| !id.is_empty()) {
        Some(id) if !span.trace.is_empty() => format!("{}:{id}", span.trace),
        _ => format!("span:{}", blake3::hash(span.raw.to_string().as_bytes())),
    };
    let call_id = span
        .attrs
        .get("gen_ai.tool.call.id")
        .and_then(Json::as_str)
        .filter(|id| !id.is_empty())
        .unwrap_or(&coordinate)
        .to_owned();
    let call = message_id(ORIGIN, &format!("{coordinate}:tool-call")).unwrap();
    let result = message_id(ORIGIN, &format!("{coordinate}:tool-result")).unwrap();
    let tool = span
        .attrs
        .get("gen_ai.tool.name")
        .and_then(Json::as_str)
        .map(str::to_owned);
    let arguments = span.attrs.get("gen_ai.tool.call.arguments");
    let input = match arguments {
        Some(Json::String(text)) => {
            serde_json::from_str(text).unwrap_or_else(|_| Json::String(text.clone()))
        }
        Some(raw) => raw.clone(),
        None => Json::Null,
    };
    let offset = sink.position();
    let mut emit = |id, parent, role, block, time| {
        let (at, accuracy) = crate::time::parts(time);
        let is_result = role == Role::User;
        sink.out.messages.push(MessageRow {
            response: None,
            page_text: false,
            id_kind: polylogue_model::IdKind::Native,
            offset,
            end: offset + 1,
            message: Message {
                id,
                session: sid.clone(),
                parent,
                role,
                at,
                at_quality: accuracy.quality,
                at_precision: accuracy.precision,
                at_until: accuracy.until,
                model: None,
                prompt_kind: is_result.then_some(PromptKind::Harness),
                blocks: vec![block],
                usage: Usage::default(),
                stop_reason: None,
                reported_cost_usd: None,
                duration_ms: None,
                production: polylogue_model::Production {
                    response_boundary_unknown: (!is_result).then_some(true),
                    ..Default::default()
                },
                attrs: Default::default(),
            },
            attributes: Default::default(),
        });
    };
    emit(
        call.clone(),
        None,
        Role::Assistant,
        Block::ToolCall {
            call_id: Some(call_id.clone()),
            tool,
            action: ToolAction::Other,
            input,
            written_text: None,
            command: None,
            path: None,
            run_by_script: false,
        },
        span.start,
    );

    let output = span.attrs.get("gen_ai.tool.call.result");
    let status = span.raw.pointer("/status/code");
    if output.is_some() || status.is_some() || span.end_ns.is_some() {
        let ended = span
            .raw
            .get("endTimeUnixNano")
            .and_then(crate::time::epoch_nanos);
        emit(
            result,
            Some(call),
            Role::User,
            Block::ToolResult {
                reported_duration_ms: None,
                call_id: Some(call_id),
                outcome: tool_outcome(status),
                output: output.map(|value| match value {
                    Json::String(s) => s.clone(),
                    other => other.to_string(),
                }),
                data: None,
                attachments: Vec::new(),
            },
            ended,
        );
    }
}

/// The conventions' message parts: text, reasoning, tool calls and tool
/// call responses; others kept whole.
fn parts(m: &Json) -> Vec<Block> {
    let mut blocks = Vec::new();
    for p in m.array("parts").into_iter().flatten() {
        let text = || p.str("content").map(str::to_owned);
        match p.str("type") {
            Some("text") => {
                if let Some(t) = text() {
                    blocks.push(Block::Text { text: t });
                }
            }
            Some("reasoning") => blocks.push(Block::Thinking {
                text: text(),
                signature: None,
                redacted: false,
            }),
            Some("tool_call") => blocks.push(Block::ToolCall {
                written_text: None,
                run_by_script: false,
                call_id: p.str("id").map(str::to_owned),
                tool: p.str("name").map(str::to_owned),
                action: ToolAction::Other,
                input: p.get("arguments").cloned().unwrap_or(Json::Null),
                command: None,
                path: None,
            }),
            Some("tool_call_response") => blocks.push(Block::ToolResult {
                reported_duration_ms: None,
                call_id: p.str("id").map(str::to_owned),
                outcome: ToolOutcome::Unknown {
                    reason: polylogue_model::UnknownReason::StatusFieldUnreadable,
                },
                output: match p.get("response") {
                    Some(Json::String(s)) => Some(s.clone()),
                    Some(other) => Some(other.to_string()),
                    None => None,
                },
                data: None,
                attachments: Vec::new(),
            }),
            Some(other) => blocks.push(Block::Other {
                type_name: other.to_owned(),
                data: p.clone(),
            }),
            None => {}
        }
    }
    blocks
}

#[cfg(test)]
mod tests;
