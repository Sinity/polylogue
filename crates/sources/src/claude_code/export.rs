//! An imported transcript is immutable and identified by its bytes. Use the
//! ordinary export scan so a later record can disprove a file-wide owner
//! before the first delivery. Restart reopens the same bytes and replays
//! the already delivered prefix, never a growing map in the checkpoint.
use super::{ClaudeCode, File, ParserState, session_id};
use crate::document::Sink;
use crate::export::{
    ExportParser, ExportState, Input, ItemOrder, ItemSink, ScanError, ScanStats, scan_row_dump,
};
use crate::lines::{self, Record};
use crate::parse::{self, Parser};
use polylogue_model::{Event, Json, JsonExt};

#[derive(Default)]
pub(super) struct Transcript {
    state: ParserState,
    owner: Option<String>,
    mixed: bool,
    last_end: u64,
}

impl ExportParser for Transcript {
    // When a later fragment extends a response it keeps the first
    // fragment's offset, even across intervening deliveries.
    fn ordered_by_source_offset(&self) -> bool {
        true
    }

    fn scan(
        &mut self,
        _: &str,
        reader: &mut dyn Input,
        items: &mut dyn ItemSink,
    ) -> Result<ScanStats, ScanError> {
        *self = Self::default();
        let mut linked = false;
        let stats = scan_row_dump(reader, |range, raw| {
            let (records, _) = lines::lines(raw, range.start, true);
            for record in records {
                let (start, end) = record.range();
                self.last_end = end;
                if let Ok(v) = serde_json::from_slice::<Json>(record.bytes) {
                    if let Some(id) = v.text("sessionId").filter(|id| session_id(id).is_some()) {
                        self.mixed |= self.owner.get_or_insert_with(|| id.to_owned()) != id;
                    } else {
                        linked |= reference(&v).is_some();
                    }
                }
                items.push(start..end, ItemOrder::default(), record.bytes)?;
            }
            Ok(())
        })?;
        // A single owner needs no message index. For a mixed file with
        // links, use the existing disk-backed metadata of this scan.
        if self.mixed && linked {
            reader
                .rewind()
                .map_err(|e| ScanError::Input(serde_json::Error::io(e)))?;
            scan_row_dump(reader, |range, raw| {
                for record in lines::lines(raw, range.start, true).0 {
                    let Ok(v) = serde_json::from_slice::<Json>(record.bytes) else {
                        continue;
                    };
                    if let (Some(uuid), Some(id)) = (v.text("uuid"), v.text("sessionId")) {
                        // A key retains its least rank. Equal extrema prove
                        // agreement even for an A, B, A sequence. Include
                        // length so neither rank can prefix the other.
                        let mut rank = (id.len() as u64).to_be_bytes().to_vec();
                        rank.extend_from_slice(id.as_bytes());
                        items.stage_metadata(&format!("min/{uuid}"), &rank, id.as_bytes())?;
                        for byte in &mut rank {
                            *byte = !*byte;
                        }
                        items.stage_metadata(&format!("max/{uuid}"), &rank, id.as_bytes())?;
                    }
                }
                Ok(())
            })?;
        }
        Ok(stats)
    }

    fn item(
        &mut self,
        bytes: &[u8],
        sink: &mut Sink<'_>,
        index: &mut dyn ExportState,
    ) -> Result<(), String> {
        let range = sink.source();
        let record = Record {
            offset: range.start,
            bytes,
        };
        let mut owner = None;
        let value = serde_json::from_slice::<Json>(bytes);
        if let Ok(v) = &value
            && v.text("sessionId").is_none()
        {
            if !self.mixed {
                owner.clone_from(&self.owner);
            } else if let Some(link) = reference(v)
                && let Some(id) = index.metadata(&format!("min/{link}"))?
                && index.metadata(&format!("max/{link}"))?.as_ref() == Some(&id)
            {
                owner = Some(String::from_utf8(id).map_err(|e| e.to_string())?);
            }
        }
        let parser = ClaudeCode {
            file: File::Export { owner },
        };
        match value {
            Ok(v)
                if parser.local_session(&v).is_none()
                    && matches!(
                        v.text("type"),
                        Some("ai-title" | "custom-title" | "agent-name" | "summary")
                    )
                    && v.get("message").is_none() =>
            {
                sink.records
                    .record(&parser.kind(&v), &crate::RecordOutcome::Used);
                sink.push_event(Event::new(None, "title", None, v));
            }
            Ok(v) => {
                parse::read_record(&parser, &mut self.state, record, &v, sink.out, sink.records)
            }
            Err(error) => sink.records.record(
                "?",
                &crate::RecordOutcome::unreadable(format!("malformed JSON: {error}")),
            ),
        }
        parser.flush(&mut self.state, sink.out, range.end == self.last_end);
        Ok(())
    }
}

fn reference(v: &Json) -> Option<&str> {
    v.text("messageId").or_else(|| v.text("leafUuid"))
}

#[cfg(test)]
mod tests;
