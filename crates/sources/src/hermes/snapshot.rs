//! Hermes' optional conversation files and `/save` exports.

/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("hermes-snapshot", 2);

use crate::document::{Sink, message_id, time_of};
use crate::export::{self, ExportParser, ExportState, Input, ItemSink, ScanError, ScanStats};
use crate::fields::{ExpectedType as T, Fields, Rule};
use crate::parse::{Output, Parse, ParseStep};
use crate::{RecordOutcome, Records, content_ids};
use polylogue_model::{Event, IdKind, Json, JsonExt, MessageRow, Session, SessionId, SessionKind};
use std::collections::HashMap;
use std::path::Path;

pub const ORIGIN: &str = "hermes-snapshot";

pub(crate) const LOCATIONS: &[&str] = &[
    "sessions/session_*.json",
    "sessions/saved/*.json",
    "profiles/*/sessions/session_*.json",
    "profiles/*/sessions/saved/*.json",
];

fn home(path: &Path) -> Option<&Path> {
    if path.extension()? != "json" {
        return None;
    }
    let dir = path.parent()?;
    if dir.file_name()? == "saved" {
        let sessions = dir.parent()?;
        (sessions.file_name()? == "sessions")
            .then(|| sessions.parent())
            .flatten()
    } else if dir.file_name()? == "sessions" && path.file_name()?.to_str()?.starts_with("session_")
    {
        dir.parent()
    } else {
        None
    }
}

pub fn recognize(path: &Path, _: &crate::document::Head<'_>) -> bool {
    // Keep the original even when its fields or document syntax are unreadable.
    home(path).is_some()
}

pub fn open(path: &Path) -> Option<Parse> {
    Some(Parse::Export(Box::new(Snapshot {
        profile: super::identity::home_profile(home(path)?),
        ..Snapshot::default()
    })))
}

#[derive(Default)]
struct Snapshot {
    profile: String,
    metadata: Option<Json>,
    session: Option<SessionId>,
    model: Option<String>,
    occurrences: HashMap<String, u64>,
    next: u64,
}

static ROOT: Fields = Fields::new(
    "snapshot",
    &[
        ("session_id", Rule::Read(T::String)),
        ("model", Rule::Read(T::String)),
        ("session_start", Rule::Read(T::StringOrNumber)),
        ("system_prompt", Rule::Read(T::String)),
        ("messages", Rule::Read(T::Array)),
        ("base_url", Rule::Kept("the provider endpoint")),
        ("platform", Rule::Kept("the Hermes client platform")),
        (
            "last_updated",
            Rule::Kept("file refresh time; not the session end"),
        ),
        (
            "message_count",
            Rule::Kept("messages are counted from the array"),
        ),
        ("tools", Rule::Kept("the provider tool catalog")),
    ],
);

static MESSAGE: Fields = Fields::new(
    "snapshot message",
    &[
        ("role", Rule::Read(T::String)),
        ("content", Rule::Read(T::StringOrArray)),
        ("message_id", Rule::Read(T::String)),
        ("platform_message_id", Rule::Read(T::String)),
        ("tool_calls", Rule::Read(T::Array)),
        ("tool_call_id", Rule::Read(T::String)),
        ("tool_name", Rule::Read(T::String)),
        ("reasoning", Rule::Read(T::StringOrArray)),
        ("reasoning_content", Rule::Read(T::StringOrArray)),
        ("reasoning_details", Rule::Read(T::Array)),
        ("codex_reasoning_items", Rule::Read(T::Array)),
        ("codex_message_items", Rule::Read(T::Array)),
        ("timestamp", Rule::Read(T::StringOrNumber)),
        ("finish_reason", Rule::Read(T::String)),
        ("token_count", Rule::Read(T::Number)),
        ("_db_persisted", Rule::Kept("Hermes' internal write marker")),
    ],
);

fn activity_at(raw: &[u8]) -> Option<i64> {
    let message: Json = serde_json::from_slice(raw).ok()?;
    message
        .get("timestamp")
        .and_then(crate::time::epoch_seconds)
        .map(crate::time::SourceTime::unix_ms)
}

impl ExportParser for Snapshot {
    fn scan(
        &mut self,
        _: &str,
        reader: &mut dyn Input,
        items: &mut dyn ItemSink,
    ) -> Result<ScanStats, ScanError> {
        let (metadata, stats) = export::scan_nested_unique(reader, &["messages"], |range, raw| {
            items.push(
                range,
                crate::export::ItemOrder {
                    newest_at: activity_at(raw.get().as_bytes()),
                    ..Default::default()
                },
                raw.get().as_bytes(),
            )
        })?;
        self.metadata = Some(metadata);
        self.session = None;
        self.model = None;
        self.occurrences.clear();
        self.next = 0;
        Ok(stats)
    }

    fn begin(&mut self, length: u64, _: Option<&[u8]>) -> Result<Option<ParseStep>, String> {
        let metadata = self
            .metadata
            .take()
            .ok_or("Hermes snapshot was not scanned")?;
        let mut records = Records::default();
        records.fields("snapshot", &metadata, &ROOT);
        let mut output = Output::default();
        match metadata
            .str("session_id")
            .filter(|id| !id.is_empty())
            .and_then(|id| super::session_key(id, &self.profile))
            .filter(|_| metadata.get("messages").is_some_and(Json::is_array))
        {
            Some(id) => {
                self.model = super::native(&metadata, "model");
                let mut session = Session::new(id.clone(), SessionKind::Main);
                // A local wall time with no offset does not name an instant.
                let (started, quality) =
                    crate::time::parts(metadata.get("session_start").and_then(time_of));
                session
                    .set_time(started, quality)
                    .map_err(|e| e.to_string())?;
                session.instructions = super::native(&metadata, "system_prompt");
                output.sessions.push(session);
                self.session = Some(id);
                records.record("snapshot", &RecordOutcome::Used);
            }
            None => records.record(
                "snapshot",
                &RecordOutcome::unreadable("expected a Hermes session ID and messages array"),
            ),
        }
        Ok(Some(ParseStep {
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
        state: &mut dyn ExportState,
    ) -> Result<(), String> {
        let Some(session) = self.session.as_ref() else {
            sink.records.record(
                "messages",
                &RecordOutcome::unreadable("Hermes snapshot has no owning session"),
            );
            return Ok(());
        };
        let raw: Json = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        sink.records.fields("messages", &raw, &MESSAGE);
        let Some(row) = raw.as_object() else {
            sink.records.record(
                "messages",
                &RecordOutcome::unreadable("expected a Hermes message object"),
            );
            return Ok(());
        };
        let mut row = row.clone();
        if !row.contains_key("platform_message_id")
            && let Some(id) = raw.str("message_id")
        {
            row.insert("platform_message_id".into(), Json::String(id.to_owned()));
        }
        // The SQLite form stores nested fields as JSON text. Feed its reader
        // the same shape without altering the original record or its range.
        for field in [
            "tool_calls",
            "reasoning_details",
            "codex_reasoning_items",
            "codex_message_items",
        ] {
            if let Some(data @ Json::Array(_)) = row.get_mut(field) {
                *data = Json::String(serde_json::to_string(data).map_err(|e| e.to_string())?);
            }
        }
        if let Some(content @ Json::Array(_)) = row.get_mut("content") {
            *content = crate::document::text_of(Some(content)).map_or(Json::Null, Json::String);
        }
        let row = Json::Object(row);
        let temporary = message_id(super::ORIGIN, &format!("{}:snapshot", session.native()))
            .ok_or("invalid Hermes snapshot message ID")?;
        let (mut message, diagnostics) =
            match super::message::parse(&row, temporary, session.clone(), self.model.clone()) {
                Ok(result) => result,
                Err(reason) => {
                    sink.records
                        .record("messages", &RecordOutcome::unreadable(reason));
                    return Ok(());
                }
            };
        // Each export item has a new sink. Give provisional content IDs the
        // snapshot's item order so a repeated message can name its predecessor.
        let position = self.next;
        self.next += 1;
        let (id, id_kind) = match super::message::native_seed(&row) {
            Some(seed) => {
                let number = self.occurrences.entry(seed.clone()).or_default();
                let suffix = super::message::occurrence(seed, *number);
                *number += 1;
                (
                    message_id(super::ORIGIN, &format!("{}:{suffix}", session.native())),
                    IdKind::Native,
                )
            }
            None => (
                content_ids::named_blocks(session, message.role, &mut message.blocks, position),
                IdKind::Content,
            ),
        };
        let id = id.ok_or("invalid Hermes snapshot message ID")?;
        message.parent = state.last_message(session)?;
        state.set_last_message(session, &id)?;
        message.id = id.clone();
        for (kind, data) in diagnostics {
            let (at, quality) = (message.at, message.time_accuracy());
            sink.out.push_event(Event {
                session: Some(session.clone()),
                kind,
                at,
                at_quality: quality.quality,
                at_precision: quality.precision,
                at_until: quality.until,
                after: Some(id.clone()),
                range: None,
                data,
            });
        }
        sink.out.messages.push(MessageRow {
            offset: position,
            end: position + 1,
            id_kind,
            page_text: false,
            response: None,
            message,
            attributes: Default::default(),
        });
        sink.records.record("messages", &RecordOutcome::Used);
        Ok(())
    }
}
