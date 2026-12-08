//! Evidence that a delivery handed over to a session (by its hook, or
//! through its inbox) entered its addressee's conversation: the delivery's
//! reference, as a whole token, in an item the harness itself inserted into
//! the addressee's own transcript after the hand-over (the hook context it
//! attached, or the user turn it made of a message its inbox took). A
//! reference in a tool result, a queued but not dequeued prompt, a hook's
//! printed output, a side conversation, a prompt a person typed, a record
//! kept for the transcript only, or before the hand-over is no such
//! evidence.
use crate::mailbox::HandedOver;
use serde_json::Value;
use std::path::{Path, PathBuf};

/// The texts a Claude Code transcript line carries into the model's
/// conversation as the harness's own insertion: a hook's additional
/// context, or the text of a user turn the harness made of a message from
/// another process (`origin.kind` `peer`, which its inbox writes). A typed
/// prompt has no such origin, a tool result is the tool's output, and a
/// compaction summary or a record kept for the transcript only is no turn
/// put before the model as sent. A side conversation's lines carry none
/// for the session.
fn inserted_texts(line: &Value) -> Vec<&str> {
    fn strings(value: &Value) -> Vec<&str> {
        match value {
            Value::String(text) => vec![text.as_str()],
            Value::Array(items) => items
                .iter()
                .filter_map(|item| match item {
                    Value::String(text) => Some(text.as_str()),
                    Value::Object(block) if block.get("type") == Some(&Value::from("text")) => {
                        block.get("text").and_then(Value::as_str)
                    }
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        }
    }
    if line["isSidechain"] == true
        || line["isCompactSummary"] == true
        || line["isVisibleInTranscriptOnly"] == true
    {
        return Vec::new();
    }
    match line["type"].as_str() {
        Some("attachment") if line["attachment"]["type"] == "hook_additional_context" => {
            strings(&line["attachment"]["content"])
        }
        Some("user") if line["origin"]["kind"] == "peer" => strings(&line["message"]["content"]),
        _ => Vec::new(),
    }
}

/// Whether `text` names `delivery:<id>` as a whole reference: the ID is not
/// the start of a longer ID (`…-1` inside `…-10`, `r` inside `r.1` or
/// `r:1`, since IDs may hold dots and colons; a dot or colon that ends a
/// sentence or clause ends the ID), and `delivery` is not the end of a
/// longer word.
pub(crate) fn names_delivery(text: &str, id: &str) -> bool {
    let reference = format!("delivery:{id}");
    let id_char = |c: char| c.is_ascii_alphanumeric() || c == '-' || c == '_';
    text.match_indices(&reference).any(|(at, _)| {
        let before = text[..at].chars().next_back();
        let mut after = text[at + reference.len()..].chars();
        let longer = match after.next() {
            Some(c) if id_char(c) => true,
            Some('.' | ':') => after.next().is_some_and(id_char),
            _ => false,
        };
        !before.is_some_and(id_char) && !longer
    })
}

/// The deliveries among `ids` that the complete transcript lines `lines`
/// show inserted into the conversation.
pub(crate) fn shown<'a>(lines: &str, ids: &'a [String]) -> Vec<&'a str> {
    let texts: Vec<Value> = lines
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect();
    ids.iter()
        .filter(|id| {
            texts
                .iter()
                .flat_map(inserted_texts)
                .any(|text| names_delivery(text, id))
        })
        .map(String::as_str)
        .collect()
}

/// The transcript a note watches: its recorded path, or, for a subagent
/// whose file was not there at the hand-over, the same file under one of
/// the session's workflow directories.
pub(crate) fn located(recorded: &Path) -> PathBuf {
    if recorded.exists() {
        return recorded.to_owned();
    }
    let found = (|| {
        let file = recorded.file_name()?;
        let subagents = recorded.parent()?;
        if subagents.file_name()? != "subagents" {
            return None;
        }
        std::fs::read_dir(subagents.join("workflows"))
            .ok()?
            .filter_map(Result::ok)
            .map(|run| run.path().join(file))
            .find(|path| path.exists())
    })();
    found.unwrap_or_else(|| recorded.to_owned())
}

/// The transcript's complete lines from `offset`, and where they end.
pub(crate) fn transcript_after(path: &Path, offset: u64) -> std::io::Result<(String, u64)> {
    use std::io::{Read as _, Seek as _};
    let mut file = std::fs::File::open(path)?;
    file.seek(std::io::SeekFrom::Start(offset))?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    let complete = bytes
        .iter()
        .rposition(|b| *b == b'\n')
        .map_or(0, |at| at + 1);
    bytes.truncate(complete);
    let read_to = offset + u64::try_from(complete).unwrap_or(0);
    Ok((String::from_utf8_lossy(&bytes).into_owned(), read_to))
}

/// Settles what the notes' transcripts now show: each delivery shown is
/// handed to `record`, and goes from its note once `record` took it. A note
/// whose transcript cannot be read now waits as it is. Its position moves
/// past the lines read only when every delivery they showed was recorded,
/// so a confirmation the daemon did not take is found again next time.
pub(crate) fn settle(
    entries: Vec<HandedOver>,
    read: impl Fn(&Path, u64) -> std::io::Result<(String, u64)>,
    mut record: impl FnMut(&str) -> bool,
) -> Vec<HandedOver> {
    let mut kept = Vec::new();
    for mut entry in entries {
        let Ok((lines, read_to)) = read(&located(&entry.transcript), entry.offset) else {
            kept.push(entry);
            continue;
        };
        let shown: Vec<String> = shown(&lines, &entry.deliveries)
            .into_iter()
            .map(str::to_owned)
            .collect();
        let mut unrecorded = false;
        entry.deliveries.retain(|id| {
            if !shown.contains(id) {
                return true;
            }
            let recorded = record(id);
            unrecorded |= !recorded;
            !recorded
        });
        if !unrecorded {
            entry.offset = read_to;
        }
        if !entry.deliveries.is_empty() {
            kept.push(entry);
        }
    }
    kept
}

#[cfg(test)]
mod tests;
