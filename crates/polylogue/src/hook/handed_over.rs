//! Evidence that a delivery handed over to a session (by its hook, or
//! through its inbox) entered its addressee's conversation: an item the
//! harness itself inserted into the addressee's own transcript after the
//! hand-over that carries the delivery's message, recognised by the item's
//! structure and by Polylogue's header ([`message_header`]) at the start of
//! the message. The item is the hook context the harness attached, or the
//! user turn its inbox made of a message from another process. A reference
//! anywhere else (a tool result, a queued but not dequeued prompt, a hook's
//! printed output, a side conversation, a prompt a person typed, a
//! subagent's report, a later message or brief that quotes the reference, a
//! record kept for the transcript only, or anything before the hand-over)
//! is no such evidence.
use crate::mailbox::HandedOver;
use serde_json::Value;
use std::path::{Path, PathBuf};

/// The first line of a message Polylogue hands to a session: who sent it,
/// its delivery, and the message annotation's family.
pub(crate) fn message_header(author: &str, delivery: &str, family: &str) -> String {
    format!("Message from {author} (delivery:{delivery}, {family}):")
}

/// Whether `line` is [`message_header`] for the delivery `id`.
fn is_message_header(line: &str, id: &str) -> bool {
    line.starts_with("Message from ")
        && line.ends_with("):")
        && line.contains(&format!(" (delivery:{id}, "))
}

/// The texts of a message's content: a string, or its text blocks.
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

/// Whether a Claude Code transcript line is an item the harness inserted
/// into the session's own conversation carrying the message of delivery
/// `id`:
/// - a hook's additional context in which a block (the start of the
///   context, or a part after a blank line, as the hook joins the messages
///   it hands over) begins with the message's header;
/// - a user turn the harness's inbox made of a message from another
///   process (`origin.kind` `peer`, with the socket peer it verified),
///   whose message (`origin.body`, or the content after the harness's
///   first line) begins with the header. Polylogue writes plain messages,
///   so its own are never another session's report or envelope.
///
/// A side conversation's lines, a compaction summary and a record kept for
/// the transcript only are no turn put before the model as sent.
fn carries(line: &Value, id: &str) -> bool {
    if line["isSidechain"] == true
        || line["isCompactSummary"] == true
        || line["isVisibleInTranscriptOnly"] == true
    {
        return false;
    }
    let first_line_is_header = |text: &str| {
        text.lines()
            .next()
            .is_some_and(|first| is_message_header(first, id))
    };
    match line["type"].as_str() {
        Some("attachment") if line["attachment"]["type"] == "hook_additional_context" => {
            strings(&line["attachment"]["content"])
                .into_iter()
                .any(|text| {
                    std::iter::once(text)
                        .chain(text.match_indices("\n\n").map(|(at, _)| &text[at + 2..]))
                        .any(first_line_is_header)
                })
        }
        Some("user")
            if line["origin"]["kind"] == "peer" && line["origin"]["verifiedPeerPid"].is_u64() =>
        {
            match line["origin"]["body"].as_str() {
                Some(body) => first_line_is_header(body),
                None => strings(&line["message"]["content"])
                    .into_iter()
                    .filter_map(|text| text.split_once('\n').map(|(_, message)| message))
                    .any(first_line_is_header),
            }
        }
        _ => false,
    }
}

/// The deliveries among `ids` that the complete transcript lines `lines`
/// show inserted into the conversation.
pub(crate) fn shown<'a>(lines: &str, ids: &'a [String]) -> Vec<&'a str> {
    let items: Vec<Value> = lines
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect();
    ids.iter()
        .filter(|id| items.iter().any(|item| carries(item, id)))
        .map(String::as_str)
        .collect()
}

/// The transcript a note watches: its recorded path, or, where the file
/// was not there at the hand-over, the same file where it appears: for a
/// subagent under one of the session's workflow directories, for a
/// session under any project directory (the recorded one is derived from
/// the session's directory, and the harness may name its project
/// directory otherwise).
pub(crate) fn located(recorded: &Path) -> PathBuf {
    if recorded.exists() {
        return recorded.to_owned();
    }
    let found = (|| {
        let file = recorded.file_name()?;
        let parent = recorded.parent()?;
        let candidates = if parent.file_name()? == "subagents" {
            parent.join("workflows")
        } else {
            let projects = parent.parent()?;
            if projects.file_name()? != "projects" {
                return None;
            }
            projects.to_owned()
        };
        std::fs::read_dir(candidates)
            .ok()?
            .filter_map(Result::ok)
            .map(|directory| directory.path().join(file))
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

/// What [`settle`] left: the notes still waiting, and whether every note's
/// transcript was read and every delivery it showed was recorded.
pub(crate) struct Settled {
    pub kept: Vec<HandedOver>,
    pub complete: bool,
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
) -> Settled {
    let mut kept = Vec::new();
    let mut complete = true;
    // Each transcript is looked for once per pass, and a note follows its
    // transcript to where it was found, so the next pass finds it with one
    // `stat`.
    let mut found = std::collections::BTreeMap::<PathBuf, PathBuf>::new();
    for mut entry in entries {
        let path = found
            .entry(entry.transcript.clone())
            .or_insert_with(|| located(&entry.transcript))
            .clone();
        if path.exists() {
            entry.transcript = path;
        }
        let Ok((lines, read_to)) = read(&entry.transcript, entry.offset) else {
            complete = false;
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
        complete &= !unrecorded;
        if !unrecorded {
            entry.offset = read_to;
        }
        if !entry.deliveries.is_empty() {
            kept.push(entry);
        }
    }
    Settled { kept, complete }
}

#[cfg(test)]
mod tests;
