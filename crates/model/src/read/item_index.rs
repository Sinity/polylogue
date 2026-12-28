//! Transcript lines: for each physical session, an ordered list of the
//! layout items a transcript can show, each with its token estimates in the
//! collapsed and the full form. The session summary writes them from the
//! session's rows; reads page them with running sums and a binary search,
//! and read bodies only for the lines of one page.
use super::{EntryKey, Expansion, ReadOptions, View, estimate_tokens};
use crate::{Block, Message, PromptKind, ToolAction, WrittenBy};
use serde::{Deserialize, Serialize};

mod counts;
pub use counts::*;

stored_names! {
    name, parse;
    /// What an entry stands for. One message gives a header entry and one entry
    /// per stored block; an event gives one entry.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum EntryKind {
        Header => "header",
        Text => "text",
        Thinking => "thinking",
        /// Reasoning kept only as a provider signature: never shown.
        ThinkingEncrypted => "thinking_encrypted",
        Call => "call",
        Result => "result",
        Attachment => "attachment",
        Other => "other",
        Event => "event",
    }
}

/// The context facts an in-place event carries for composition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Boundary {
    /// Everything before is replaced by the summary that follows.
    Compaction,
    /// The header of the newest compaction's harness summary message.
    CompactionSummary,
    /// Named tool results are removed from the context.
    Microcompaction,
}
impl Boundary {
    pub fn of_event(kind: &str) -> Option<Self> {
        match kind {
            "compaction" => Some(Self::Compaction),
            "microcompaction" => Some(Self::Microcompaction),
            _ => None,
        }
    }
}

/// One index entry. Everything here is known without decoding a body again.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IndexEntry {
    pub key: EntryKey,
    pub kind: EntryKind,
    pub written_by: WrittenBy,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_kind: Option<PromptKind>,
    /// On the active path: yes, no, or unknown (no marked leaf).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_path: Option<bool>,
    /// A message with more than one stored reply.
    #[serde(default)]
    pub branch_point: bool,
    /// Milliseconds since the epoch, when the source gave a time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<i64>,
    /// Estimated tokens of the one-line form.
    pub tokens_line: u64,
    /// Estimated tokens of the full form.
    pub tokens_full: u64,
    /// Tells what the entry shows from what it showed before. Two texts can
    /// cost the same tokens, and a cursor holds only while what it passed is
    /// the same. Zero on a message's header.
    #[serde(skip)]
    pub digest: u32,
    /// Lines of a tool result's output, which the head-and-tail cut removes.
    #[serde(default)]
    pub output_lines: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action: Option<ToolAction>,
    /// The call's target, cut to 120 characters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    /// The provider call ID of a call or result, for pairing on a page.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call_id: Option<String>,
    /// An event's kind, as stored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boundary: Option<Boundary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compaction: Option<crate::CompactionBoundary>,
    /// The provider-reported input of the response that produced a model
    /// message: plain input plus cache reads plus cache writes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_tokens: Option<u64>,
    /// For a microcompaction: the call IDs whose results it removed from
    /// the context.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cleared: Vec<String>,
}
impl IndexEntry {
    pub fn is_header(&self) -> bool {
        self.kind == EntryKind::Header
    }
}

/// Facts about a message that come from its row rather than its body.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MessagePlace {
    pub active_path: Option<bool>,
    pub branch_point: bool,
}

const TARGET_CHARACTERS: usize = 120;

fn message_base(
    message: &Message,
    place: MessagePlace,
    written_by: WrittenBy,
    key: EntryKey,
    kind: EntryKind,
) -> IndexEntry {
    let at = message.at.map(|at| at.unix_ms());
    IndexEntry {
        key,
        kind,
        written_by,
        prompt_kind: message.prompt_kind,
        active_path: place.active_path,
        branch_point: place.branch_point,
        at,
        tokens_line: 0,
        tokens_full: 0,
        digest: 0,
        output_lines: 0,
        action: None,
        target: None,
        call_id: None,
        event_kind: None,
        boundary: None,
        compaction: None,
        context_tokens: None,
        cleared: Vec::new(),
    }
}

/// The header facts of a message's entries.
fn message_header(message: &Message, place: MessagePlace, written_by: WrittenBy) -> IndexEntry {
    let header_line = header_tokens(message);
    let mut header = message_base(
        message,
        place,
        written_by,
        EntryKey::header(&message.id),
        EntryKind::Header,
    );
    header.tokens_line = header_line;
    header.tokens_full = header_line;
    if message.prompt_kind == Some(crate::PromptKind::CompactionSummary) {
        header.boundary = Some(Boundary::CompactionSummary);
    }
    if written_by == WrittenBy::Model {
        header.context_tokens = message.usage.total_input();
    }
    header
}

/// Transcript measurements independent of which session shows the block.
/// A prepared message can release the text and structured payload after
/// measuring them. Provider call IDs stay with the block for pairing.
#[derive(Debug, Clone)]
pub struct BlockMetrics {
    kind: EntryKind,
    tokens_line: u64,
    tokens_full: u64,
    digest: u32,
    output_lines: u64,
    action: Option<ToolAction>,
    target: Option<String>,
}

impl BlockMetrics {
    pub fn of(block: &Block) -> Self {
        let mut entry = Self {
            kind: EntryKind::Other,
            tokens_line: 0,
            tokens_full: 0,
            digest: 0,
            output_lines: 0,
            action: None,
            target: None,
        };
        match block {
            Block::Text { text } => {
                entry.kind = EntryKind::Text;
                entry.tokens_full = estimate(text);
                entry.tokens_line = entry.tokens_full;
                entry.digest = digest(&[text]);
            }
            Block::Thinking {
                text,
                summary,
                signature,
                redacted,
            } => {
                entry.kind =
                    if text.is_none() && summary.is_none() && signature.is_some() && !redacted {
                        EntryKind::ThinkingEncrypted
                    } else {
                        EntryKind::Thinking
                    };
                let text = block.text().unwrap_or("");
                entry.tokens_line = THINKING_LINE;
                entry.tokens_full = estimate(text).max(THINKING_LINE);
                entry.digest = digest(&[text]);
            }
            Block::ToolCall {
                tool,
                action,
                input,
                command,
                path,
                ..
            } => {
                entry.kind = EntryKind::Call;
                let target = command
                    .as_deref()
                    .or(path.as_deref())
                    .unwrap_or_else(|| first_string(input));
                let target: String = target.chars().take(TARGET_CHARACTERS).collect();
                let input_text = input.to_string();
                entry.tokens_line =
                    estimate(tool.as_deref().unwrap_or("tool")) + estimate(&target) + CALL_LINE;
                entry.tokens_full = entry.tokens_line + estimate(&input_text);
                entry.digest = digest(&[tool.as_deref().unwrap_or(""), &target, &input_text]);
                entry.action = Some(*action);
                entry.target = Some(target);
            }
            Block::ToolResult { output, .. } => {
                entry.kind = EntryKind::Result;
                let output = output.as_deref().unwrap_or("");
                entry.output_lines = output.lines().count() as u64;
                entry.tokens_line = 0;
                entry.tokens_full = estimate(output);
                entry.digest = digest(&[output]);
            }
            Block::Image(attachment) | Block::File(attachment) => {
                entry.kind = EntryKind::Attachment;
                entry.tokens_line =
                    estimate(attachment.name.as_deref().unwrap_or("attachment")) + CALL_LINE;
                entry.tokens_full = entry.tokens_line;
                let body = attachment.blob.map(|blob| blob.to_string());
                entry.digest = digest(&[
                    attachment.name.as_deref().unwrap_or(""),
                    body.as_deref().unwrap_or(""),
                ]);
            }
            // The body is never shown, so it takes no reading budget.
            Block::Encrypted { .. } => {
                entry.kind = EntryKind::Other;
                entry.tokens_line = CALL_LINE;
                entry.tokens_full = CALL_LINE;
            }
            Block::Other { type_name, data } => {
                let text = data.to_string();
                entry.kind = EntryKind::Other;
                entry.tokens_line = estimate(type_name) + CALL_LINE;
                entry.tokens_full = entry.tokens_line + estimate(&text);
                entry.digest = digest(&[type_name, &text]);
            }
        }
        entry
    }

    pub fn heap_bytes(&self) -> usize {
        self.target.as_ref().map_or(0, String::capacity)
    }
}

/// The entries of one stored message, header first, blocks in their original
/// order. `ordinals` are the stored blocks' original positions.
pub fn message_entries(
    message: &Message,
    ordinals: &[u64],
    place: MessagePlace,
) -> Vec<IndexEntry> {
    measured_message_entries(
        message,
        ordinals,
        place,
        message.blocks.iter().map(BlockMetrics::of),
    )
}

/// Bind already measured blocks to the final message identity and header.
pub fn measured_message_entries(
    message: &Message,
    ordinals: &[u64],
    place: MessagePlace,
    metrics: impl IntoIterator<Item = BlockMetrics>,
) -> Vec<IndexEntry> {
    let written_by = WrittenBy::of(message);
    let mut entries = Vec::with_capacity(message.blocks.len() + 1);
    entries.push(message_header(message, place, written_by));
    for ((ordinal, block), metrics) in ordinals.iter().zip(&message.blocks).zip(metrics) {
        let key = EntryKey::Message {
            message: message.id.clone(),
            block: Some(*ordinal),
        };
        let mut entry = message_base(message, place, written_by, key, metrics.kind);
        entry.tokens_line = metrics.tokens_line;
        entry.tokens_full = metrics.tokens_full;
        entry.digest = metrics.digest;
        entry.output_lines = metrics.output_lines;
        entry.action = metrics.action;
        entry.target = metrics.target;
        if let Block::ToolCall { call_id, .. } | Block::ToolResult { call_id, .. } = block {
            entry.call_id.clone_from(call_id);
        }
        entries.push(entry);
    }
    entries
}

/// The entry of one in-place event. `hash` is its content's; `cleared` is
/// what a microcompaction removed, empty for any other event.
pub fn event_entry(
    id: &str,
    kind: &str,
    at: Option<i64>,
    data_bytes: u64,
    hash: crate::BlobHash,
    cleared: Vec<String>,
) -> IndexEntry {
    let boundary = Boundary::of_event(kind);
    // A boundary reads as one line; any other event is shown with its data.
    let tokens = if boundary.is_some() {
        EVENT_LINE
    } else {
        EVENT_LINE.max(data_bytes.div_ceil(4))
    };
    IndexEntry {
        key: EntryKey::Event { event: id.into() },
        kind: EntryKind::Event,
        written_by: WrittenBy::Harness,
        prompt_kind: None,
        active_path: None,
        branch_point: false,
        at,
        tokens_line: tokens,
        tokens_full: tokens,
        digest: short(hash.0),
        output_lines: 0,
        action: None,
        target: None,
        call_id: None,
        event_kind: Some(kind.into()),
        boundary,
        compaction: None,
        context_tokens: None,
        cleared,
    }
}

const THINKING_LINE: u64 = 4;
const CALL_LINE: u64 = 4;
const EVENT_LINE: u64 = 8;
const HARNESS_LINE: u64 = 24;

/// A digest of what a block shows, each part with its length.
fn digest(parts: &[&str]) -> u32 {
    let mut hasher = blake3::Hasher::new();
    for part in parts {
        hasher.update(&(part.len() as u64).to_le_bytes());
        hasher.update(part.as_bytes());
    }
    short(*hasher.finalize().as_bytes())
}
fn short([a, b, c, d, ..]: [u8; 32]) -> u32 {
    u32::from_le_bytes([a, b, c, d])
}
fn estimate(text: &str) -> u64 {
    estimate_tokens(text) as u64
}
fn header_tokens(message: &Message) -> u64 {
    // Time, author, model and the message reference.
    8 + message.model.as_deref().map_or(0, estimate) + estimate(&message.id.to_string())
}
fn first_string(input: &serde_json::Value) -> &str {
    match input {
        serde_json::Value::String(text) => text,
        serde_json::Value::Object(fields) => fields
            .values()
            .find_map(serde_json::Value::as_str)
            .unwrap_or_default(),
        _ => "",
    }
}

/// How each entry kind is shown in one reading: derived from the view and
/// the expansion options, and the one rule the pager, the index sums and
/// layout agree on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShowProfile {
    pub view: View,
    pub tools: Expansion,
    pub thinking: Expansion,
    pub harness: Expansion,
    pub branches: bool,
    pub output_lines: u64,
}
impl ShowProfile {
    pub fn of(options: &ReadOptions) -> Self {
        Self {
            view: options.view,
            tools: options.tools(),
            thinking: options.thinking(),
            harness: options.harness(),
            branches: options.branches(),
            output_lines: options.output_lines(),
        }
    }

    /// Whether the message an entry belongs to is shown at all.
    fn keeps_message(&self, entry: &IndexEntry) -> bool {
        let harness = entry.written_by == WrittenBy::Harness;
        let kept = match self.view {
            View::Transcript | View::Context | View::Raw | View::Changes => true,
            View::Dialogue => {
                !harness && entry.written_by != WrittenBy::Tool && entry.kind != EntryKind::Event
            }
            View::Overview
            | View::Tree
            | View::Time
            | View::Live
            | View::Trace
            | View::Compare
            | View::Contents => false,
        };
        if !kept {
            return false;
        }
        if entry.active_path == Some(false) && !self.branches {
            return false;
        }
        !(harness && entry.kind != EntryKind::Event && self.harness == Expansion::None)
    }

    /// The estimated tokens of an entry in this reading; `None` when the
    /// reading hides it. A header's cost counts only when one of its blocks
    /// is shown, or the view shows headers alone; [`ShowProfile::shows`]
    /// applies that rule.
    pub fn cost(&self, entry: &IndexEntry) -> Option<u64> {
        if !self.keeps_message(entry) {
            return None;
        }
        let full = |level: Expansion| level == Expansion::Full;
        // The changes view reads what changed files and what ran.
        if self.view == View::Changes {
            return match entry.kind {
                // The index class cannot distinguish which events contain
                // repository observations. Layout selects their recorded facts.
                EntryKind::Event | EntryKind::Header => Some(entry.tokens_line),
                // Laid out as the call's line, with its edit when it has one.
                EntryKind::Call
                    if entry
                        .action
                        .is_some_and(ToolAction::changes_files_or_runs_commands) =>
                {
                    Some(entry.tokens_line)
                }
                _ => None,
            };
        }
        // A raw reading shows one item per message or event. A message's
        // individual blocks neither display nor take up their own slots.
        if self.view == View::Raw {
            return matches!(entry.kind, EntryKind::Header | EntryKind::Event)
                .then_some(entry.tokens_line);
        }
        // A collapsed harness message is its header and one line of its text.
        if entry.written_by == WrittenBy::Harness
            && entry.kind != EntryKind::Event
            && self.harness == Expansion::Collapsed
        {
            return Some(match entry.kind {
                EntryKind::Header => entry.tokens_line,
                EntryKind::Text => entry.tokens_full.min(HARNESS_LINE),
                _ => 0,
            });
        }
        Some(match entry.kind {
            EntryKind::Header => entry.tokens_line,
            EntryKind::Event => entry.tokens_line,
            EntryKind::Text => entry.tokens_full,
            EntryKind::ThinkingEncrypted => return None,
            EntryKind::Thinking => {
                if self.view == View::Dialogue || self.thinking == Expansion::None {
                    return None;
                }
                if full(self.thinking) {
                    entry.tokens_full
                } else {
                    entry.tokens_line
                }
            }
            EntryKind::Call => {
                if !self.shows_calls() {
                    return None;
                }
                if full(self.tools) {
                    entry.tokens_full
                } else {
                    entry.tokens_line
                }
            }
            EntryKind::Result => {
                if !self.shows_calls() {
                    return None;
                }
                if full(self.tools) {
                    self.output_cost(entry)
                } else {
                    0
                }
            }
            // An Other entry may carry a prose citation. The view filter
            // checks its type and fields before emitting any item.
            EntryKind::Attachment | EntryKind::Other => {
                if self.view == View::Dialogue && entry.kind == EntryKind::Attachment
                    || self.view == View::Changes
                {
                    return None;
                }
                entry.tokens_line
            }
        })
    }

    fn shows_calls(&self) -> bool {
        self.tools != Expansion::None
            && self
                .view
                .block_kinds()
                .contains(&crate::BlockKind::ToolCall)
    }

    /// Output shown as its first and last `output_lines` lines.
    fn output_cost(&self, entry: &IndexEntry) -> u64 {
        let shown = self.output_lines.saturating_mul(2);
        if self.output_lines == 0 || entry.output_lines <= shown || entry.output_lines == 0 {
            return entry.tokens_full;
        }
        entry
            .tokens_full
            .saturating_mul(shown)
            .div_ceil(entry.output_lines)
            .saturating_add(CALL_LINE)
    }
}

#[cfg(test)]
mod tests;
