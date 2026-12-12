//! Datasette LLM conversations and responses from the captured SQLite rows.

use crate::document::{Sink, message_id, session_id};
use crate::export::{
    ExportParser, ExportState, Input, ItemSink, ScanError, ScanStats, decode_row_dump_line,
    scan_row_dump,
};
use crate::fields::{ExpectedType as T, Fields, Rule};
use crate::parse::{Parse, ParseStep};
use crate::row_dump::{self, GONE_SKIPPED, Line};
use crate::{RecordOutcome, Records, time};
use polylogue_model::{
    Block, IdKind, Json, JsonExt, Message, PromptKind, Role, Session, SessionKind, TitleSource,
    Usage,
};
use std::collections::{BTreeMap, HashSet};
use std::path::Path;

pub const ORIGIN: &str = "llm";
/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("datasette-llm", 2);

pub(crate) fn is_database(path: &Path) -> bool {
    path.file_name()
        .is_some_and(|name| name == "logs.db" || name == "logs.db.jsonl")
}

pub fn recognize(path: &Path, head: &crate::document::Head<'_>) -> bool {
    is_database(path) && crate::document::starts_object_lines(head.bytes)
}

pub fn open(path: &Path) -> Option<Parse> {
    is_database(path).then(|| Parse::Export(Box::<Database>::default()))
}

static CONVERSATION: Fields = Fields::new(
    "conversation",
    &[
        ("id", Rule::Read(T::String)),
        ("name", Rule::Read(T::String)),
        (
            "model",
            Rule::Kept("the conversation's default model, kept in the original row"),
        ),
    ],
);

static RESPONSE: Fields = Fields::new(
    "response",
    &[
        ("id", Rule::Read(T::String)),
        ("conversation_id", Rule::Read(T::String)),
        ("system", Rule::Read(T::String)),
        ("prompt", Rule::Read(T::String)),
        ("response", Rule::Read(T::String)),
        ("datetime_utc", Rule::Read(T::String)),
        ("model", Rule::Read(T::String)),
        ("resolved_model", Rule::Read(T::String)),
        ("duration_ms", Rule::Read(T::Number)),
        ("input_tokens", Rule::Read(T::Number)),
        ("output_tokens", Rule::Read(T::Number)),
        (
            "token_details",
            Rule::Kept("provider token details in the original row"),
        ),
        (
            "prompt_json",
            Rule::Kept("original request JSON in the stored row"),
        ),
        (
            "response_json",
            Rule::Kept("original response JSON in the stored row"),
        ),
        (
            "options_json",
            Rule::Kept("original request options in the stored row"),
        ),
        (
            "schema_id",
            Rule::Kept("reference to the stored response schema row"),
        ),
    ],
);

#[derive(Default)]
struct Database {
    superseded: BTreeMap<&'static str, u64>,
}

impl ExportParser for Database {
    fn scan(
        &mut self,
        _input: &str,
        reader: &mut dyn Input,
        items: &mut dyn ItemSink,
    ) -> Result<ScanStats, ScanError> {
        self.superseded.clear();
        let mut seen = HashSet::new();
        scan_row_dump(reader, |range, raw| {
            let Ok(value) = serde_json::from_slice(raw) else {
                return items.push(
                    range,
                    crate::export::ItemOrder {
                        sort: vec![3],
                        ..Default::default()
                    },
                    raw,
                );
            };
            let (order, table, newest_at) = match Line::of(&value) {
                Ok(Line::Schema { .. }) => (vec![0], None, None),
                Ok(Line::Row {
                    table: "conversations",
                    ..
                }) => (vec![1], Some("conversations"), None),
                Ok(Line::Row {
                    table: "responses",
                    row,
                }) => {
                    // LLM reads a conversation's responses in native ID order.
                    let mut order = vec![2];
                    order.extend_from_slice(row.str("id").unwrap_or_default().as_bytes());
                    let newest_at = row
                        .get("datetime_utc")
                        .and_then(time::rfc3339)
                        .map(crate::time::SourceTime::unix_ms);
                    (order, Some("responses"), newest_at)
                }
                _ => (vec![3], None, None),
            };
            let key = table.and_then(|_| row_dump::key(&value));
            if let Some((key, table)) = key.as_ref().zip(table)
                && !seen.insert(key.clone())
            {
                *self.superseded.entry(table).or_default() += 1;
            }
            items.push(
                range,
                crate::export::ItemOrder {
                    sort: order,
                    replace: key.as_deref(),
                    newest_at,
                },
                raw,
            )
        })
    }

    fn begin(&mut self, length: u64, _: Option<&[u8]>) -> Result<Option<ParseStep>, String> {
        let mut records = Records::default();
        for (table, count) in &self.superseded {
            for _ in 0..*count {
                records.record(
                    table,
                    &RecordOutcome::skipped("superseded row stays in the stored input"),
                );
            }
        }
        Ok(Some(ParseStep {
            output: Default::default(),
            counts: records.finish().map_err(|error| error.to_string())?,
            start: 0,
            consumed: length,
            repeats_whole_conversations: true,
        }))
    }

    fn item(
        &mut self,
        bytes: &[u8],
        sink: &mut Sink<'_>,
        state: &mut dyn ExportState,
    ) -> Result<(), String> {
        let value = decode_row_dump_line(bytes)?;
        let (table, outcome) = match Line::read(&value, sink.records) {
            Ok(Line::Schema { schema, metadata }) => {
                for (table, definition) in schema {
                    sink.records.unknown_table_schema(table, definition);
                }
                for (table, metadata) in metadata.into_iter().flatten() {
                    sink.records.table_metadata(table, metadata);
                }
                ("schema", RecordOutcome::Used)
            }
            Ok(Line::Gone { table }) => (table, RecordOutcome::skipped(GONE_SKIPPED)),
            Ok(Line::Row {
                table: "conversations",
                row,
            }) => ("conversations", conversation(row, sink, state)?),
            Ok(Line::Row {
                table: "responses",
                row,
            }) => ("responses", response(row, sink, state)?),
            Ok(Line::Row { table, row }) => {
                sink.records.unknown_table("row", table, row);
                (
                    table,
                    RecordOutcome::skipped("table kept as original Datasette LLM rows"),
                )
            }
            Err(outcome) => (value.str("t").unwrap_or("row"), outcome),
        };
        sink.records.record(table, &outcome);
        Ok(())
    }
}

fn conversation(
    row: &Json,
    sink: &mut Sink<'_>,
    state: &mut dyn ExportState,
) -> Result<RecordOutcome, String> {
    sink.records.fields("conversations", row, &CONVERSATION);
    let Some(id) = row.str("id").and_then(|id| session_id(ORIGIN, id)) else {
        return Ok(RecordOutcome::unreadable("conversation row without an ID"));
    };
    state.claim_native_id(id.native().as_str(), &id)?;
    let mut session = Session::new(id, SessionKind::Main);
    if let Some(name) = row.str("name") {
        session.offer_title(name, TitleSource::Generated);
    }
    sink.out.sessions.push(session);
    Ok(RecordOutcome::Used)
}

#[cfg(test)]
mod tests;

fn response(
    row: &Json,
    sink: &mut Sink<'_>,
    state: &mut dyn ExportState,
) -> Result<RecordOutcome, String> {
    sink.records.fields("responses", row, &RESPONSE);
    let Some(native) = row.str("id").filter(|id| !id.is_empty()) else {
        return Ok(RecordOutcome::unreadable("response row without an ID"));
    };
    let Some(conversation) = row.str("conversation_id") else {
        return Ok(RecordOutcome::unreadable(
            "response row without a conversation ID",
        ));
    };
    let Some(session) = session_id(ORIGIN, conversation) else {
        return Ok(RecordOutcome::unreadable("empty response conversation ID"));
    };
    if state.claim_native_id(conversation, &session)?.is_none() {
        sink.out
            .sessions
            .push(Session::new(session.clone(), SessionKind::Main));
    }
    let mut previous = state.last_message(&session)?;
    let requested = row.str("model");
    let model = row.str("resolved_model").or(requested);
    for (field, role, prompt_kind) in [
        ("system", Role::System, Some(PromptKind::Harness)),
        ("prompt", Role::User, Some(PromptKind::Prose)),
        ("response", Role::Assistant, None),
    ] {
        let Some(text) = row.str(field) else { continue };
        let id =
            message_id(ORIGIN, &format!("{field}:{native}")).ok_or("invalid LLM message ID")?;
        let assistant = role == Role::Assistant;
        let recorded = if assistant {
            row.get("datetime_utc").and_then(time::rfc3339)
        } else {
            None
        };
        let (at, accuracy) = time::parts(recorded);
        let mut message = Message {
            id: id.clone(),
            session: session.clone(),
            parent: previous,
            role,
            at,
            at_quality: accuracy.quality,
            at_precision: accuracy.precision,
            at_until: accuracy.until,
            model: model.filter(|_| assistant).map(str::to_owned),
            prompt_kind,
            blocks: vec![Block::Text {
                text: text.to_owned(),
            }],
            usage: Usage::default(),
            stop_reason: None,
            reported_cost_usd: None,
            duration_ms: None,
            production: Default::default(),
            attrs: Default::default(),
        };
        if assistant {
            message.duration_ms = row.get("duration_ms").and_then(Json::as_u64);
            message.production.requested_model = requested
                .filter(|name| Some(*name) != model)
                .map(str::to_owned);
            // LLM's counters are totals. Without a provider breakdown they
            // are the only reported counts. Keep totals with the response
            // when a breakdown exists without guessing their components.
            if row.get("token_details").is_none_or(Json::is_null) {
                message.usage.input = row.get("input_tokens").and_then(Json::as_u64);
                message.usage.output = row.get("output_tokens").and_then(Json::as_u64);
            } else {
                for field in ["input_tokens", "output_tokens"] {
                    if let Some(value) = row.get(field).filter(|value| value.is_u64()) {
                        message.attrs.insert(field.into(), value.clone());
                    }
                }
            }
        }
        sink.push_message(IdKind::Native, message);
        previous = Some(id);
    }
    if let Some(previous) = previous {
        state.set_last_message(&session, &previous)?;
    }
    Ok(RecordOutcome::Used)
}
