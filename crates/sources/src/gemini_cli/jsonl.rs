//! Replay the JSONL recording used by Gemini CLI's `loadConversationRecord`.

use crate::export::{Input, ItemOrder, ItemSink, ScanError, ScanStats};
use crate::{RecordOutcome, Records};
use polylogue_model::{Json, JsonExt};
use serde_json::value::RawValue;
use std::collections::{BTreeMap, HashMap};
use std::io::{self, Read as _};
use std::ops::Range;

type Object<'a> = BTreeMap<String, &'a RawValue>;

pub(super) fn recognize(prefix: &[u8]) -> bool {
    let first = prefix
        .split(|&byte| byte == b'\n')
        .next()
        .unwrap_or_default();
    if let Ok(object) = serde_json::from_slice::<Object<'_>>(first) {
        return is_header(&object);
    }
    // Native headers start with sessionId, often filling the recognition
    // prefix before projectHash. The replay checks the complete header.
    !prefix.contains(&b'\n')
        && crate::document::first_byte(prefix) == Some(b'{')
        && crate::document::first_key(prefix) == Some("sessionId")
}

#[derive(Default)]
pub(super) struct Recording {
    pub(super) metadata: Option<Json>,
    pub(super) records: Records,
    pub(super) project_range: Option<(u64, u64)>,
    pub(super) kind_range: Option<(u64, u64)>,
    /// The ID of the first message that survives replay.
    pub(super) first_message: Option<String>,
}

struct MessageAt {
    id: String,
    bytes: Range<u64>,
    is_turn: bool,
}

#[derive(Default)]
struct Replay {
    recording: Recording,
    metadata: serde_json::Map<String, Json>,
    // JS Map preserves the first insertion order when a record is replaced.
    positions: HashMap<String, usize>,
    messages: Vec<MessageAt>,
}

impl Replay {
    fn message(&mut self, id: String, row: &Object<'_>, bytes: Range<u64>) {
        let is_turn = matches!(string(row, "type").as_deref(), Some("user" | "gemini"))
            && super::message_id(super::ORIGIN, &id).is_some();
        if let Some(&index) = self.positions.get(&id) {
            self.messages[index].bytes = bytes;
            self.messages[index].is_turn = is_turn;
            self.superseded();
        } else {
            self.positions.insert(id.clone(), self.messages.len());
            self.messages.push(MessageAt { id, bytes, is_turn });
        }
    }

    fn superseded(&mut self) {
        self.recording.records.record(
            "message",
            &RecordOutcome::skipped("superseded during Gemini CLI replay"),
        );
    }

    fn truncate(&mut self, from: usize) {
        let count = self.messages.len() - from;
        for removed in self.messages.drain(from..) {
            self.positions.remove(&removed.id);
        }
        for _ in 0..count {
            self.superseded();
        }
    }

    fn metadata(&mut self, fields: &Object<'_>, line: &[u8], range: Range<u64>, update: bool) {
        let messages = fields
            .get("messages")
            .map(|raw| serde_json::from_str::<Vec<&RawValue>>(raw.get()));
        // Parser details may quote input. Record only which checkpoint field failed.
        if let Some(Err(_)) = messages {
            self.unreadable("checkpoint messages is not a list of records");
        }
        if let Some(Ok(messages)) = messages {
            if update {
                self.truncate(0);
            }
            for raw in messages {
                if let Ok(row) = serde_json::from_str::<Object<'_>>(raw.get())
                    && let Some(id) = string(&row, "id")
                {
                    let start =
                        range.start + (raw.get().as_ptr().addr() - line.as_ptr().addr()) as u64;
                    self.message(id, &row, start..start + raw.get().len() as u64);
                } else {
                    self.unreadable("checkpoint message has no ID");
                }
            }
        }
        // $set is a shallow assignment. An explicit null clears the old
        // value, while an absent key leaves it in place.
        for key in [
            "sessionId",
            "projectHash",
            "startTime",
            "kind",
            "summary",
            "directories",
        ] {
            if let Some(value) = fields
                .get(key)
                .and_then(|raw| serde_json::from_str(raw.get()).ok())
            {
                self.metadata.insert(key.into(), value);
                match key {
                    "kind" => self.recording.kind_range = Some((range.start, range.end)),
                    "projectHash" => self.recording.project_range = Some((range.start, range.end)),
                    _ => {}
                }
            }
        }
        if update {
            self.recording.records.record("$set", &RecordOutcome::Used);
        }
    }

    fn unreadable(&mut self, reason: &str) {
        self.recording
            .records
            .record("JSONL", &RecordOutcome::unreadable(reason));
    }

    fn line(&mut self, line: &[u8], range: Range<u64>) {
        if line.iter().all(u8::is_ascii_whitespace) {
            return;
        }
        let row = match serde_json::from_slice::<Object<'_>>(line) {
            Ok(row) => row,
            Err(error) => {
                self.unreadable(if error.is_eof() && !line.ends_with(b"\n") {
                    "incomplete Gemini CLI record at end of input"
                } else {
                    "malformed Gemini CLI JSONL object"
                });
                return;
            }
        };
        let object = line.trim_ascii();
        let start = range.start + (object.as_ptr().addr() - line.as_ptr().addr()) as u64;
        let range = start..start + object.len() as u64;
        if let Some(target) = string(&row, "$rewindTo") {
            // A target that was never read cannot establish what the rewind
            // removed, so the readable history stays and the rewind is reported.
            if let Some(&position) = self.positions.get(&target) {
                self.truncate(position);
                self.recording
                    .records
                    .record("$rewindTo", &RecordOutcome::Used);
            } else {
                self.recording.records.record(
                    "$rewindTo",
                    &RecordOutcome::unreadable("rewind target was never read"),
                );
            }
        } else if let Some(id) = string(&row, "id") {
            self.message(id, &row, range);
        } else if let Some(update) = row.get("$set") {
            match serde_json::from_str::<Object<'_>>(update.get()) {
                Ok(fields) => self.metadata(&fields, object, range, true),
                Err(_) => self.unreadable("Gemini CLI $set is not an object"),
            }
        } else if is_header(&row) {
            self.metadata(&row, object, range, false);
        } else {
            self.unreadable("unrecognized Gemini CLI JSONL record");
        }
    }
}

fn string(object: &Object<'_>, key: &str) -> Option<String> {
    serde_json::from_str(object.get(key)?.get()).ok()
}

fn is_header(object: &Object<'_>) -> bool {
    ["sessionId", "projectHash"]
        .into_iter()
        .all(|key| string(object, key).is_some())
}

fn input_error(error: io::Error) -> ScanError {
    ScanError::Input(serde_json::Error::io(error))
}

pub(super) fn scan(
    reader: &mut dyn Input,
    sink: &mut dyn ItemSink,
) -> Result<(Recording, ScanStats), ScanError> {
    let mut replay = Replay::default();
    let mut stats = ScanStats::default();
    let mut bytes = Vec::new();
    let mut offset = 0;
    loop {
        bytes.clear();
        let read = reader.read_until(b'\n', &mut bytes).map_err(input_error)?;
        if read == 0 {
            break;
        }
        let line = if offset == 0 {
            crate::document::after_byte_order_mark(&bytes)
        } else {
            &bytes
        };
        let end = offset + read as u64;
        replay.line(line, end - line.len() as u64..end);
        offset = end;
        stats.elements += 1;
        stats.peak_element_bytes = stats.peak_element_bytes.max(read);
    }

    let metadata = Json::Object(replay.metadata);
    let has_identity = metadata
        .str("sessionId")
        .and_then(|id| super::session_id(super::ORIGIN, id))
        .is_some()
        && metadata
            .str("projectHash")
            .is_some_and(|hash| !hash.is_empty());
    if !has_identity || !replay.messages.iter().any(|row| row.is_turn) {
        let reason = if has_identity {
            "no surviving conversation turns"
        } else {
            "no Gemini CLI session identity"
        };
        replay
            .recording
            .records
            .record("session", &RecordOutcome::unreadable(reason));
        for _ in replay.messages {
            replay
                .recording
                .records
                .record("message", &RecordOutcome::skipped(reason));
        }
        return Ok((replay.recording, stats));
    }
    replay.recording.metadata = Some(metadata);
    replay.recording.first_message = replay.messages.first().map(|row| row.id.clone());

    // Keep only IDs and offsets during replay. Reopen the immutable bytes
    // and stage each surviving record, in a single forward pass. The export
    // sink delivers those records in their logical insertion order.
    drop(replay.positions);
    let mut messages = replay.messages.into_iter().enumerate().collect::<Vec<_>>();
    messages.sort_unstable_by_key(|(_, row)| row.bytes.start);
    reader.rewind().map_err(input_error)?;
    offset = 0;
    for (order, row) in messages {
        let gap = row.bytes.start - offset;
        if io::copy(&mut (&mut *reader).take(gap), &mut io::sink()).map_err(input_error)? != gap {
            return Err(input_error(io::ErrorKind::UnexpectedEof.into()));
        }
        bytes.resize((row.bytes.end - row.bytes.start) as usize, 0);
        reader.read_exact(&mut bytes).map_err(input_error)?;
        offset = row.bytes.end;
        sink.push(
            row.bytes,
            ItemOrder {
                sort: order.to_be_bytes().to_vec(),
                // Replay uses a borrowed field map. A surviving body must
                // still pass the full value decoder to contribute its time.
                newest_at: super::activity_at(&bytes),
                replace: None,
            },
            &bytes,
        )
        .map_err(ScanError::Callback)?;
    }
    // The export driver validates EOF on the final traversal as well.
    io::copy(reader, &mut io::sink()).map_err(input_error)?;
    Ok((replay.recording, stats))
}
