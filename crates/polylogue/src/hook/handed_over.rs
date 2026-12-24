//! Evidence that a delivery handed over to a session (by its hook, or
//! through its inbox) entered its addressee's conversation: an item the
//! harness itself inserted into the addressee's own transcript after the
//! hand-over that carries the delivery's message, recognised by the item's
//! structure and by Polylogue's header ([`message_header`]) at the start of
//! the message. The item is the hook context the harness attached, the
//! user turn or running-turn attachment Claude Code's inbox made of a
//! message from another process, or the user message item Codex completed
//! for the queued submission whose client ID is the delivery. A reference
//! anywhere else (a tool result, a queued but not dequeued prompt, a hook's
//! printed output, a side conversation, a prompt a person typed, a
//! subagent's report, a later message or brief that quotes the reference, a
//! record kept for the transcript only, or anything before the hand-over)
//! is no such evidence.
use polylogue_model::{SessionId, live::channel::Channel};
use serde_json::Value;
use std::fs::File;
use std::io;
use std::os::unix::fs::{FileExt as _, MetadataExt as _};
use std::path::{Path, PathBuf};

/// The first line of a message Polylogue hands to a session: who sent it,
/// its delivery, and the message annotation's family.
pub(crate) fn message_header(author: &str, delivery: &str, family: &str) -> String {
    format!("Message from {author} (delivery:{delivery}, {family}):")
}

/// The author and the delivery a message's first line names.
fn author_and_delivery(text: &str) -> Option<(&str, &str)> {
    let line = text
        .lines()
        .next()?
        .strip_prefix("Message from ")?
        .strip_suffix("):")?;
    let (author, rest) = line.split_once(" (delivery:")?;
    let (id, _) = rest.split_once(", ")?;
    Some((author, id))
}

/// Who sent the message Polylogue handed over as `text`; `None` when the
/// text does not open with a message's header.
pub(super) fn author(text: &str) -> Option<&str> {
    author_and_delivery(text).map(|(author, _)| author)
}

fn header(text: &str) -> Option<&str> {
    author_and_delivery(text).map(|(_, delivery)| delivery)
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

/// Extract each header once, keeping its native item kind. A queued
/// prompt, hook stdout or a reference quoted in prose is not evidence of it.
fn headers(line: &Value) -> Option<(Channel, Vec<&str>)> {
    if [
        "isSidechain",
        "isCompactSummary",
        "isVisibleInTranscriptOnly",
    ]
    .iter()
    .any(|key| {
        line.get(*key)
            .is_some_and(|flag| flag.as_bool() != Some(false))
    }) {
        return None;
    }
    match line["type"].as_str()? {
        "attachment" if line["attachment"]["type"] == "hook_additional_context" => {
            let ids = strings(&line["attachment"]["content"])
                .into_iter()
                .flat_map(|text| {
                    std::iter::once(text).chain(
                        text.match_indices("\n\n")
                            .map(move |(at, _)| &text[at + 2..]),
                    )
                })
                .filter_map(header)
                .collect();
            Some((Channel::Hook, ids))
        }
        "user" if verified_peer(&line["origin"]) => {
            let ids = match line["origin"].get("body") {
                Some(body) => header(body.as_str()?).into_iter().collect(),
                None => strings(&line["message"]["content"])
                    .into_iter()
                    .filter_map(|text| header(text.split_once('\n')?.1))
                    .collect(),
            };
            Some((Channel::Inbox, ids))
        }
        // A peer message that arrived during a turn, which Claude Code
        // attaches to the turn at its next tool result.
        "attachment"
            if line["attachment"]["type"] == "queued_command"
                && verified_peer(&line["attachment"]["origin"]) =>
        {
            let body = line["attachment"]["origin"]["body"].as_str()?;
            Some((Channel::Inbox, header(body).into_iter().collect()))
        }
        // Codex completed the user message item of a queued submission; its
        // client ID is the delivery Polylogue queued.
        "event_msg"
            if line["payload"]["type"] == "item_completed"
                && line["payload"]["item"]["type"] == "UserMessage" =>
        {
            let id = line["payload"]["item"]["client_id"].as_str()?;
            Some((Channel::Inbox, vec![id]))
        }
        _ => None,
    }
}

/// A message origin Claude Code verified as another local process.
fn verified_peer(origin: &Value) -> bool {
    origin["kind"] == "peer"
        && origin["verifiedPeerPid"]
            .as_u64()
            .is_some_and(|pid| pid > 0)
}

/// Pin the file and the bytes at the boundary. Path, length or wall
/// clock alone cannot distinguish rotation and truncate/rewrite.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
struct Generation {
    device: u64,
    inode: u64,
    created: Option<std::time::SystemTime>,
}
impl Generation {
    fn of(file: &File) -> io::Result<Self> {
        let m = file.metadata()?;
        Ok(Self {
            device: m.dev(),
            inode: m.ino(),
            created: m.created().ok(),
        })
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct TranscriptOffset {
    path: PathBuf,
    generation: Option<Generation>,
    floor: u64,
    boundary: [u8; 32],
    partial: bool,
}

fn open(path: &Path) -> io::Result<File> {
    if !std::fs::symlink_metadata(path)?.is_file() {
        return Err(io::Error::other("not a regular transcript"));
    }
    File::open(path)
}

fn boundary(file: &File, end: u64) -> io::Result<([u8; 32], bool)> {
    let mut window = [0; 4096];
    let start = end.saturating_sub(window.len() as u64);
    let bytes = &mut window[..(end - start) as usize];
    file.read_exact_at(bytes, start)?;
    Ok((
        *blake3::hash(bytes).as_bytes(),
        bytes.last().is_some_and(|b| *b != b'\n'),
    ))
}

/// A subagent's native rows identify the parent and agent separately.
/// A relocated file must provide positive native identity. A Codex item
/// names its thread.
fn addressed(line: &Value, session: &SessionId, path: &Path, required: bool) -> bool {
    let native = session.native().as_str();
    if session.origin().as_str() == "codex" {
        return line["payload"]["thread_id"].as_str() == Some(native);
    }
    let parent = path
        .ancestors()
        .find(|p| p.file_name().is_some_and(|v| v == "subagents"))
        .and_then(Path::parent)
        .and_then(Path::file_name)
        .and_then(|x| x.to_str());
    let agent = native.strip_prefix("agent-").filter(|_| parent.is_some());
    let matches = |key: &str, want: &str| {
        line.get(key)
            .map_or(!required, |v| v.as_str() == Some(want))
    };
    if let Some(agent) = agent {
        matches("sessionId", parent.unwrap_or(native)) && matches("agentId", agent)
    } else {
        matches("sessionId", native) && line.get("agentId").is_none_or(Value::is_null)
    }
}

/// The expected path comes from the hook or registry. Where Claude
/// chooses another project or workflow directory, accept only an
/// unambiguous file whose native records identify this recipient.
pub(crate) fn located(recorded: &Path, session: &SessionId) -> PathBuf {
    if recorded.exists() || session.origin().as_str() != "claude-code" {
        return recorded.to_owned();
    }
    let found = (|| {
        let file = recorded.file_name()?;
        let parent = recorded.parent()?;
        let root = if parent.file_name()? == "subagents" {
            parent.join("workflows")
        } else if parent.parent()?.file_name()? == "projects" {
            parent.parent()?.to_owned()
        } else {
            return None;
        };
        relocated(&root, file, session)
    })();
    found.unwrap_or_else(|| recorded.to_owned())
}

pub(crate) fn relocated(
    root: &Path,
    file: &std::ffi::OsStr,
    session: &SessionId,
) -> Option<PathBuf> {
    let mut matches = std::fs::read_dir(root)
        .ok()?
        .filter_map(Result::ok)
        .map(|dir| dir.path().join(file))
        .filter(|path| {
            let Ok(file) = open(path) else {
                return false;
            };
            use std::io::BufRead as _;
            let mut reader = io::BufReader::new(file);
            let mut bytes = Vec::new();
            // Native metadata may precede the first session item.
            while let Ok(n) = reader.read_until(b'\n', &mut bytes) {
                if n == 0 || !bytes.ends_with(b"\n") {
                    break;
                }
                if let Ok(line) = serde_json::from_slice::<Value>(&bytes)
                    && line.get("sessionId").is_some()
                {
                    return addressed(&line, session, path, true);
                }
                bytes.clear();
            }
            false
        });
    let one = matches.next()?;
    matches.next().is_none().then_some(one)
}

impl TranscriptOffset {
    /// A Claude Code transcript is `<session>.jsonl`; a Codex rollout is
    /// `rollout-<time>-<thread>.jsonl`.
    fn addressed_path(session: &SessionId, path: &Path) -> bool {
        let native = session.native().as_str();
        let stem = path.file_stem().and_then(|x| x.to_str());
        let named = match session.origin().as_str() {
            "claude-code" => stem == Some(native),
            "codex" => stem.is_some_and(|stem| {
                stem.starts_with("rollout-")
                    && stem
                        .strip_suffix(native)
                        .is_some_and(|rest| rest.ends_with('-'))
            }),
            _ => false,
        };
        named && path.is_absolute() && path.extension().is_some_and(|ext| ext == "jsonl")
    }

    pub(crate) fn before(session: &SessionId, path: &Path) -> io::Result<Self> {
        if !Self::addressed_path(session, path) {
            return Err(io::Error::other(
                "transcript does not identify the recipient",
            ));
        }
        let path = located(path, session);
        match open(&path) {
            Ok(file) => {
                let floor = file.metadata()?.len();
                let (boundary, partial) = boundary(&file, floor)?;
                Ok(Self {
                    path,
                    generation: Some(Generation::of(&file)?),
                    floor,
                    boundary,
                    partial,
                })
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(Self {
                path,
                generation: None,
                floor: 0,
                boundary: *blake3::hash(&[]).as_bytes(),
                partial: false,
            }),
            Err(error) => Err(error),
        }
    }

    pub(crate) fn encode(&self) -> io::Result<String> {
        serde_json::to_string(self).map_err(io::Error::other)
    }
}

pub(crate) struct Watch {
    pub anchor: TranscriptOffset,
    pub channel: Channel,
    pub stopped_since: Option<i64>,
}

/// One continuation per active generation. A partial record stays here
/// across bounded reads. Its start is the committed replay point on failure.
#[derive(Default)]
pub(crate) struct Transcripts {
    cursors: std::collections::BTreeMap<Generation, Cursor>,
}
struct Cursor {
    start: u64,
    partial: Vec<u8>,
    skip: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Progress {
    Complete,
    Pending,
    Partial,
    Unavailable,
    Seen,
}

impl Transcripts {
    pub(crate) fn observe(
        &mut self,
        session: &SessionId,
        watches: &mut std::collections::BTreeMap<String, Watch>,
        mut bind: impl FnMut(&str, Channel, &TranscriptOffset) -> bool,
        mut seen: impl FnMut(&str, u64) -> bool,
    ) -> std::collections::BTreeMap<String, Progress> {
        use std::collections::BTreeMap;
        let mut groups = BTreeMap::<Generation, (File, Vec<String>)>::new();
        let mut progress = BTreeMap::new();
        let mut located_paths = BTreeMap::<PathBuf, PathBuf>::new();
        for (id, watch) in watches.iter_mut() {
            progress.insert(id.clone(), Progress::Unavailable);
            let anchor = &mut watch.anchor;
            if !TranscriptOffset::addressed_path(session, &anchor.path)
                || (anchor.generation.is_none() && anchor.floor != 0)
            {
                continue;
            }
            let path = if anchor.generation.is_none() {
                located_paths
                    .entry(anchor.path.clone())
                    .or_insert_with(|| located(&anchor.path, session))
                    .clone()
            } else {
                anchor.path.clone()
            };
            let Ok(file) = open(&path) else { continue };
            let Ok(generation) = Generation::of(&file) else {
                continue;
            };
            if let Some(expected) = &anchor.generation {
                if expected != &generation {
                    continue;
                }
            } else {
                let mut pinned = anchor.clone();
                pinned.path = path;
                pinned.generation = Some(generation.clone());
                if !bind(id, watch.channel, &pinned) {
                    continue;
                }
                *anchor = pinned;
            }
            if !boundary(&file, anchor.floor).is_ok_and(|b| b == (anchor.boundary, anchor.partial))
            {
                continue;
            }
            groups
                .entry(generation)
                .or_insert_with(|| (file, Vec::new()))
                .1
                .push(id.clone());
        }
        for (generation, (file, ids)) in groups {
            let first = ids
                .iter()
                .map(|id| &watches[id].anchor)
                .min_by_key(|a| a.floor)
                .expect("group has a delivery");
            let cursor = self.cursors.entry(generation).or_insert_with(|| Cursor {
                start: first.floor,
                partial: Vec::new(),
                skip: first.partial,
            });
            let Ok(size) = file.metadata().map(|m| m.len()) else {
                continue;
            };
            let read_at = cursor.start + cursor.partial.len() as u64;
            if size < read_at {
                continue;
            }
            // Never finish a buffered record with bytes from a different
            // tail after a same-file rewrite.
            if !cursor.partial.is_empty() && size > read_at {
                let tail = &cursor.partial[cursor.partial.len().saturating_sub(4096)..];
                let mut current = [0; 4096];
                if file
                    .read_exact_at(&mut current[..tail.len()], read_at - tail.len() as u64)
                    .is_err()
                    || &current[..tail.len()] != tail
                {
                    continue;
                }
            }
            let mut bytes = vec![0; (size - read_at).min(256 * 1024) as usize];
            let Ok(n) = file.read_at(&mut bytes, read_at) else {
                continue;
            };
            // Match only this pass's validated offsets. Another claim can
            // share the inode but have a different, invalidated boundary.
            let eligible: std::collections::BTreeSet<_> = ids.iter().map(String::as_str).collect();
            let mut failed = false;
            for chunk in bytes[..n].split_inclusive(|b| *b == b'\n') {
                if !chunk.ends_with(b"\n") {
                    cursor.partial.extend_from_slice(chunk);
                    break;
                }
                let previous = cursor.partial.len();
                cursor.partial.extend_from_slice(chunk);
                if !cursor.skip
                    && let Ok(line) = serde_json::from_slice::<Value>(&cursor.partial)
                    && let Some((kind, headers)) = headers(&line)
                {
                    for id in headers {
                        if let Some(watch) = watches.get(id)
                            && eligible.contains(id)
                            && watch.channel == kind
                            && cursor.start >= watch.anchor.floor
                            && progress.get(id) != Some(&Progress::Seen)
                            && addressed(
                                &line,
                                session,
                                &watch.anchor.path,
                                kind == Channel::Inbox || watch.anchor.floor == 0,
                            )
                        {
                            if seen(id, cursor.start) {
                                progress.insert(id.to_owned(), Progress::Seen);
                            } else {
                                failed = true;
                                break;
                            }
                        }
                    }
                }
                if failed {
                    cursor.partial.truncate(previous);
                    break;
                }
                cursor.skip = false;
                cursor.start += cursor.partial.len() as u64;
                cursor.partial.clear();
            }
            let status = if failed || cursor.start + (cursor.partial.len() as u64) < size {
                Progress::Pending
            } else if cursor.partial.is_empty() {
                Progress::Complete
            } else {
                Progress::Partial
            };
            for id in ids {
                if progress[&id] != Progress::Seen {
                    progress.insert(id, status);
                }
            }
        }
        progress
    }

    pub(crate) fn retain<'a>(&mut self, watches: impl Iterator<Item = &'a Watch>) {
        let active: std::collections::BTreeSet<_> = watches
            .filter_map(|w| w.anchor.generation.as_ref())
            .collect();
        self.cursors
            .retain(|generation, _| active.contains(generation));
    }
}

#[cfg(test)]
mod tests;
