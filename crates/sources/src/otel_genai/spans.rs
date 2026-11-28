//! Span identity and parent lookups over the bounded export staging store.
use super::*;
use crate::export::ItemSink;

pub const VERSION: u32 = 1;

parser_modules! {}

#[derive(serde::Deserialize, serde::Serialize)]
struct RecordedSpan {
    parent: Option<String>,
    conversation: Option<String>,
    digest: String,
}

fn identity(span: &Json) -> Option<(&str, &str)> {
    let trace = span.str("traceId").filter(|id| !id.is_empty())?;
    let id = span.str("spanId").filter(|id| !id.is_empty())?;
    Some((trace, id))
}

pub(super) fn digest(value: &Json, raw: &[u8]) -> blake3::Hash {
    canonical_json::canonical_hash("polylogue-otel-span", value)
        .unwrap_or_else(|_| blake3::hash(raw))
}

fn span_key(trace: &str, id: &str) -> String {
    format!("otel-span\0{trace}\0{id}")
}

fn conversation_key(trace: &str, id: &str) -> String {
    format!("otel-conversation\0{trace}\0{id}")
}

pub(super) fn stage(
    sink: &mut dyn ItemSink,
    raw: &[u8],
    value: &Json,
) -> Result<Option<blake3::Hash>, String> {
    let Some((trace, id)) = identity(value) else {
        return Ok(None);
    };
    let hash = digest(value, raw);
    let mut explicit = None;
    let mut genai = false;
    for attribute in value.array("attributes").into_iter().flatten() {
        let (Some(key), Some(value)) = (attribute.str("key"), attribute.get("value")) else {
            continue;
        };
        genai |= key.starts_with("gen_ai.");
        if key == "gen_ai.conversation.id" {
            explicit = value
                .get("stringValue")
                .and_then(Json::as_str)
                .filter(|id| !id.is_empty());
        }
    }
    let record = RecordedSpan {
        parent: value
            .str("parentSpanId")
            .filter(|id| !id.is_empty())
            .map(str::to_owned),
        conversation: explicit.map(str::to_owned),
        digest: hash.to_hex().to_string(),
    };
    let start = nanos(value, "startTimeUnixNano");
    let mut rank = [0; 42];
    rank[0] = u8::from(!genai);
    rank[1] = u8::from(start.is_some());
    rank[2..10].copy_from_slice(&start.unwrap_or_default().to_be_bytes());
    rank[10..].copy_from_slice(hash.as_bytes());
    let data = serde_json::to_vec(&record).map_err(|e| e.to_string())?;
    sink.stage_metadata(&span_key(trace, id), &rank, &data)?;
    Ok(Some(hash))
}

fn read_span(
    state: &mut dyn ExportState,
    trace: &str,
    id: &str,
) -> Result<Option<RecordedSpan>, String> {
    state
        .metadata(&span_key(trace, id))?
        .map(|data| serde_json::from_slice(&data).map_err(|e| e.to_string()))
        .transpose()
}

fn remembered(
    state: &mut dyn ExportState,
    trace: &str,
    id: &str,
) -> Result<Option<String>, String> {
    state
        .metadata(&conversation_key(trace, id))?
        .map(|data| String::from_utf8(data).map_err(|e| e.to_string()))
        .transpose()
}

fn walk_parents(
    state: &mut dyn ExportState,
    trace: &str,
    id: &str,
    record: &RecordedSpan,
) -> Result<String, String> {
    let mut anchor = id.to_owned();
    let mut remaining = 1usize;
    let mut stride = 1usize;
    let mut parent = record.parent.clone();
    while let Some(id) = parent {
        if let Some(conversation) = remembered(state, trace, &id)? {
            return Ok(conversation);
        }
        let Some(record) = read_span(state, trace, &id)? else {
            break;
        };
        if let Some(conversation) = record.conversation {
            return Ok(conversation);
        }
        // A parent cycle supplies no conversation. Check a moving anchor
        // over doubling spans so even a long chain needs constant memory.
        if id == anchor {
            break;
        }
        remaining -= 1;
        if remaining == 0 {
            anchor = id;
            stride = stride.saturating_mul(2);
            remaining = stride;
        }
        parent = record.parent;
    }
    Ok(trace.to_owned())
}

fn resolve(
    state: &mut dyn ExportState,
    trace: &str,
    id: &str,
    record: &RecordedSpan,
) -> Result<String, String> {
    if let Some(conversation) = &record.conversation {
        return Ok(conversation.clone());
    }
    if record.parent.is_none() {
        return Ok(trace.to_owned());
    }
    if let Some(conversation) = remembered(state, trace, id)? {
        return Ok(conversation);
    }
    let conversation = walk_parents(state, trace, id, record)?;
    state.remember_metadata(&conversation_key(trace, id), conversation.as_bytes())?;
    // Record the result along this path so later items do not walk it again.
    let mut parent = record.parent.clone();
    while let Some(id) = parent {
        if remembered(state, trace, &id)?.is_some() {
            break;
        }
        let Some(record) = read_span(state, trace, &id)? else {
            break;
        };
        if record.conversation.is_some() {
            break;
        }
        state.remember_metadata(&conversation_key(trace, &id), conversation.as_bytes())?;
        parent = record.parent;
    }
    Ok(conversation)
}

pub(super) fn selected(
    state: &mut dyn ExportState,
    value: &Json,
) -> Result<Option<(String, String)>, String> {
    let Some((trace, id)) = identity(value) else {
        return Ok(None);
    };
    let Some(record) = read_span(state, trace, id)? else {
        return Ok(None);
    };
    let conversation = resolve(state, trace, id, &record)?;
    Ok(Some((conversation, record.digest)))
}
