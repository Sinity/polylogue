//! A rollout's recorded identity, independent of its location or encoding.

use crate::origin::RecordedId;
use polylogue_model::Json;
use polylogue_model::JsonExt;
use std::io::BufRead;

/// Releases with observed overstated copied-fork boundaries. An unknown
/// version or prerelease does not opt into inferred boundaries.
pub(crate) fn legacy_fork_boundary(version: &str) -> bool {
    let mut parts = version.split('.');
    matches!(
        (parts.next(), parts.next(), parts.next(), parts.next()),
        (Some("0"), Some("144" | "145" | "146" | "147"), Some(patch), None)
            if patch.parse::<u64>().is_ok()
    )
}

/// Reads the first nonempty record. Only a rollout header establishes
/// identity; file names and conversation text do not.
pub(crate) fn rollout_id(mut reader: impl BufRead) -> std::io::Result<RecordedId> {
    let mut line = Vec::new();
    let mut first = true;
    loop {
        line.clear();
        if reader.read_until(b'\n', &mut line)? == 0 {
            return Ok(RecordedId::Incomplete);
        }
        let record = if std::mem::take(&mut first) {
            crate::document::after_byte_order_mark(&line)
        } else {
            &line
        };
        if record.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let Ok(value) = serde_json::from_slice::<Json>(record) else {
            return Ok(if line.ends_with(b"\n") {
                RecordedId::Unrecognized
            } else {
                RecordedId::Incomplete
            });
        };
        // A mid-2025 header has no type and names the session at the top level.
        let header = match value.str("type").filter(|t| !t.is_empty()) {
            Some("session_meta") => value.get("payload"),
            None => Some(&value),
            Some(_) => None,
        };
        let Some((header, id)) =
            header.and_then(|h| Some((h, h.str("id").filter(|id| !id.is_empty())?)))
        else {
            return Ok(RecordedId::Unrecognized);
        };
        return Ok(RecordedId::Named(match history_page(header, id) {
            Some(record) => format!("{id}:page:{record}"),
            None => id.to_owned(),
        }));
    }
}

/// Where a later page of a paginated thread takes up the thread's history:
/// the header's `history_base` names the same thread and the number of its
/// records the page continues from. `None` for a thread's first file.
pub(crate) fn history_page(header: &Json, id: &str) -> Option<u64> {
    if header.str("history_mode") != Some("paginated") {
        return None;
    }
    let base = header.get("history_base")?;
    (base.str("thread_id") == Some(id))
        .then(|| base.u64("end_ordinal_exclusive"))
        .flatten()
}

/// The working directory a rollout record states for what follows it: a
/// session header's or a turn context's. A mid-2025 header has no type and
/// states it at the top level.
pub(crate) fn recorded_directory(record: &Json) -> Option<&str> {
    let holder = match record.str("type").filter(|t| !t.is_empty()) {
        Some("session_meta" | "turn_context") => record.get("payload")?,
        None if record.get("id").is_some() => record,
        _ => return None,
    };
    holder.str("cwd").filter(|cwd| !cwd.is_empty())
}
