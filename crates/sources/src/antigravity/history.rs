//! The Antigravity CLI prompt history, `antigravity-cli/history.jsonl`: one
//! row per prompt or slash command, each a prompt event on its conversation.
use crate::document::session_id;
use crate::fields::{ExpectedType as T, Fields, KnownKinds, Rule};
use crate::lines::{NoState, Record};
use crate::parse::{Output, Parse, Parser};
use crate::{RecordOutcome, Records};
use polylogue_model::{Event, Json, JsonExt};
use std::path::Path;

/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart =
    crate::origin::ParserPart::new("antigravity-history", 1);

pub const LOCATION: &str = ".gemini/antigravity-cli/history.jsonl";

static FIELDS: Fields = Fields::new(
    "prompt",
    &[
        ("display", Rule::Read(T::String)),
        ("timestamp", Rule::Read(T::Number)),
        ("conversationId", Rule::Read(T::String)),
        ("workspace", Rule::Read(T::String)),
        ("type", Rule::Read(T::String)),
    ],
)
.shape(
    &[],
    &[KnownKinds {
        path: "type",
        values: &["slash_command"],
    }],
);

pub fn recognize(path: &Path) -> bool {
    path.file_name().is_some_and(|name| name == "history.jsonl")
        && path
            .parent()
            .and_then(Path::file_name)
            .is_some_and(|dir| dir == "antigravity-cli")
}

pub fn open(path: &Path) -> Option<Parse> {
    recognize(path).then(|| Parse::Lines(Box::new(History)))
}

struct History;

impl Parser for History {
    type ParserState = NoState;

    fn kind(&self, _: &Json) -> String {
        "prompt".into()
    }

    fn parse_record(
        &self,
        _: &mut NoState,
        record: Record<'_>,
        v: &Json,
        out: &mut Output,
        records: &mut Records,
    ) -> RecordOutcome {
        records.fields("prompt", v, &FIELDS);
        let Some(id) = v.str("conversationId").filter(|s| !s.is_empty()) else {
            return RecordOutcome::skipped("prompt without a conversation ID");
        };
        let Some(session) = session_id(super::ORIGIN, id) else {
            return RecordOutcome::unreadable("unusable conversation ID");
        };
        if v.str("display").is_none() {
            return RecordOutcome::skipped("prompt without text");
        }
        let (at, accuracy) =
            crate::time::parts(v.get("timestamp").and_then(crate::time::epoch_millis));
        out.push_event(Event {
            session: Some(session),
            kind: "prompt".into(),
            at,
            at_quality: accuracy.quality,
            at_precision: accuracy.precision,
            at_until: accuracy.until,
            after: None,
            range: Some((record.offset, record.offset + record.bytes.len() as u64)),
            data: v.clone(),
        });
        RecordOutcome::Used
    }
}

#[cfg(test)]
mod tests;
