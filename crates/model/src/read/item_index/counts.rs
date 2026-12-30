//! Running counts over a session's index entries, so a reading knows how
//! many entries it shows before a place without reading them. Whether a
//! reading shows an entry depends only on the entry's class: its kind, who
//! wrote its message, whether it is off the active path, and for a header
//! the kinds of block its message holds. The writer keeps, on each unit's
//! first entry, the counts per class of every entry before it and the
//! running sum of their full-form token estimates; a reading combines them
//! with [`ShowProfile::shows`].
use super::{EntryKind, Expansion, HARNESS_LINE, IndexEntry, ShowProfile, View};
use crate::{PromptKind, ToolAction, WrittenBy};
use std::collections::BTreeMap;

/// What decides whether a reading shows an entry, packed in 15 bits: the
/// kind (4), the author (2), off the active path (1), and for a header the
/// kinds of block its message holds (8).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EntryClass(u16);

/// An entry's kind as its class sees it: calls split by whether they change
/// files or run commands, events by the context boundary they are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ClassKind {
    Header = 0,
    Text = 1,
    Thinking = 2,
    ThinkingEncrypted = 3,
    ChangeCall = 4,
    Call = 5,
    Result = 6,
    Attachment = 7,
    Other = 8,
    Compaction = 9,
    Microcompaction = 10,
    Event = 11,
}
const KINDS: [ClassKind; 12] = [
    ClassKind::Header,
    ClassKind::Text,
    ClassKind::Thinking,
    ClassKind::ThinkingEncrypted,
    ClassKind::ChangeCall,
    ClassKind::Call,
    ClassKind::Result,
    ClassKind::Attachment,
    ClassKind::Other,
    ClassKind::Compaction,
    ClassKind::Microcompaction,
    ClassKind::Event,
];
/// The kinds a message's blocks can have.
const BLOCK_KINDS: [ClassKind; 8] = [
    ClassKind::Text,
    ClassKind::Thinking,
    ClassKind::ThinkingEncrypted,
    ClassKind::ChangeCall,
    ClassKind::Call,
    ClassKind::Result,
    ClassKind::Attachment,
    ClassKind::Other,
];

/// Who wrote an entry's message, as far as showing it depends on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum ClassAuthor {
    /// The model or a person writing anything but a prompt, and every event.
    Other = 0,
    Harness = 1,
    /// A person's prompt: what opens a turn.
    Prompt = 2,
    Tool = 3,
}

fn class_kind(entry: &IndexEntry) -> ClassKind {
    use super::Boundary;
    match entry.kind {
        EntryKind::Header => ClassKind::Header,
        EntryKind::Text => ClassKind::Text,
        EntryKind::Thinking => ClassKind::Thinking,
        EntryKind::ThinkingEncrypted => ClassKind::ThinkingEncrypted,
        EntryKind::Call
            if entry
                .action
                .is_some_and(ToolAction::changes_files_or_runs_commands) =>
        {
            ClassKind::ChangeCall
        }
        EntryKind::Call => ClassKind::Call,
        EntryKind::Result => ClassKind::Result,
        EntryKind::Attachment => ClassKind::Attachment,
        EntryKind::Other => ClassKind::Other,
        EntryKind::Event => match entry.boundary {
            Some(Boundary::Compaction) => ClassKind::Compaction,
            Some(Boundary::Microcompaction) => ClassKind::Microcompaction,
            None | Some(Boundary::CompactionSummary) => ClassKind::Event,
        },
    }
}

impl EntryClass {
    pub(super) fn new(kind: ClassKind, author: ClassAuthor, off_path: bool, blocks: u8) -> Self {
        Self(kind as u16 | (author as u16) << 4 | u16::from(off_path) << 6 | u16::from(blocks) << 7)
    }
    /// The class as stored.
    pub fn bits(self) -> u16 {
        self.0
    }
    /// A stored class; `None` for bits no class has.
    pub fn from_bits(bits: u16) -> Option<Self> {
        let class = Self(bits);
        ((bits & 0xF) < KINDS.len() as u16 && bits >> 15 == 0).then_some(class)
    }
    pub fn kind(self) -> ClassKind {
        KINDS[usize::from(self.0 & 0xF)]
    }
    fn author(self) -> ClassAuthor {
        match (self.0 >> 4) & 3 {
            1 => ClassAuthor::Harness,
            2 => ClassAuthor::Prompt,
            3 => ClassAuthor::Tool,
            _ => ClassAuthor::Other,
        }
    }
    fn off_path(self) -> bool {
        self.0 & (1 << 6) != 0
    }
    /// For a header, the kinds of block its message holds, one bit per
    /// entry of `BLOCK_KINDS`.
    fn blocks(self) -> u8 {
        (self.0 >> 7) as u8
    }
    /// A person's prompt: the header that opens a turn.
    pub fn is_prompt(self) -> bool {
        self.kind() == ClassKind::Header && self.author() == ClassAuthor::Prompt
    }
    pub fn is_call(self) -> bool {
        matches!(self.kind(), ClassKind::ChangeCall | ClassKind::Call)
    }
    pub fn is_header(self) -> bool {
        self.kind() == ClassKind::Header
    }
}

fn class_author(entry: &IndexEntry) -> ClassAuthor {
    if entry.kind == EntryKind::Event {
        ClassAuthor::Other
    } else if entry.written_by == WrittenBy::Tool {
        ClassAuthor::Tool
    } else if entry.written_by == WrittenBy::Harness {
        ClassAuthor::Harness
    } else if entry.written_by == WrittenBy::Human && entry.prompt_kind == Some(PromptKind::Prose) {
        ClassAuthor::Prompt
    } else {
        ClassAuthor::Other
    }
}

/// Each entry's class. A header's class names the kinds of block its
/// message holds: the blocks after it up to the next header or event.
pub fn entry_classes(entries: &[IndexEntry]) -> Vec<EntryClass> {
    let mut out = Vec::with_capacity(entries.len());
    let mut at = 0;
    while at < entries.len() {
        let entry = &entries[at];
        let author = class_author(entry);
        let off_path = entry.active_path == Some(false);
        if entry.kind != EntryKind::Header {
            out.push(EntryClass::new(class_kind(entry), author, off_path, 0));
            at += 1;
            continue;
        }
        let end = entries[at + 1..]
            .iter()
            .position(|next| next.kind == EntryKind::Header || next.kind == EntryKind::Event)
            .map_or(entries.len(), |offset| at + 1 + offset);
        let mut blocks = 0u8;
        for block in &entries[at + 1..end] {
            let kind = class_kind(block);
            if let Some(bit) = BLOCK_KINDS.iter().position(|known| *known == kind) {
                blocks |= 1 << bit;
            }
        }
        out.push(EntryClass::new(ClassKind::Header, author, off_path, blocks));
        for block in &entries[at + 1..end] {
            out.push(EntryClass::new(class_kind(block), author, off_path, 0));
        }
        at = end;
    }
    out
}

/// The visibility decision also tells the token estimator what to count.
/// A collapsed result still has a place even when its own cost is zero.
enum Cost {
    Line,
    Full,
    Output,
    HarnessLine,
    Zero,
}

impl ShowProfile {
    fn cost_basis(&self, kind: ClassKind, author: ClassAuthor, off_path: bool) -> Option<Cost> {
        use ClassKind::*;
        if !self.view.takes_message_range() || (off_path && !self.branches) {
            return None;
        }
        let event = matches!(kind, Event | Compaction | Microcompaction);
        if event || author == ClassAuthor::Tool {
            if self.view == View::Dialogue {
                return None;
            }
        } else if author == ClassAuthor::Harness && !self.view.shows_harness(self.harness) {
            return None;
        }
        // Layout inspects the actual event for repository observations.
        if self.view == View::Changes {
            return (event || matches!(kind, Header | ChangeCall)).then_some(Cost::Line);
        }
        if self.view == View::Raw {
            return (event || kind == Header).then_some(Cost::Line);
        }
        if !event && author == ClassAuthor::Harness && self.harness == Expansion::Collapsed {
            return Some(match kind {
                Header => Cost::Line,
                Text => Cost::HarnessLine,
                _ => Cost::Zero,
            });
        }
        Some(match kind {
            Header | Event | Compaction | Microcompaction => Cost::Line,
            Text => Cost::Full,
            ThinkingEncrypted => return None,
            Thinking => match self.thinking {
                _ if self.view == View::Dialogue => return None,
                Expansion::None => return None,
                Expansion::Full => Cost::Full,
                _ => Cost::Line,
            },
            Call | ChangeCall | Result if !self.shows_calls() => return None,
            Call | ChangeCall if self.tools == Expansion::Full => Cost::Full,
            Call | ChangeCall => Cost::Line,
            Result if self.tools == Expansion::Full => Cost::Output,
            Result => Cost::Zero,
            Attachment if self.view == View::Dialogue => return None,
            // Other can carry prose citations. Layout checks their fields.
            Attachment | Other => Cost::Line,
        })
    }

    /// The estimated tokens of an entry, before a header is checked
    /// against its message's block kinds by [Self::shows].
    pub fn cost(&self, entry: &IndexEntry) -> Option<u64> {
        Some(
            match self.cost_basis(
                class_kind(entry),
                class_author(entry),
                entry.active_path == Some(false),
            )? {
                Cost::Line => entry.tokens_line,
                Cost::Full => entry.tokens_full,
                Cost::Output => self.output_cost(entry),
                Cost::HarnessLine => entry.tokens_full.min(HARNESS_LINE),
                Cost::Zero => 0,
            },
        )
    }

    /// Whether this reading shows entries of `class`, decided from the class
    /// alone: a header counts only when the view shows headers alone or one
    /// of its message's block kinds is shown.
    pub fn shows(&self, class: EntryClass) -> bool {
        let shown = |kind| {
            self.cost_basis(kind, class.author(), class.off_path())
                .is_some()
        };
        if !shown(class.kind()) {
            return false;
        }
        if class.kind() != ClassKind::Header
            || matches!(self.view, View::Transcript | View::Context | View::Raw)
        {
            return true;
        }
        BLOCK_KINDS
            .iter()
            .enumerate()
            .any(|(bit, kind)| class.blocks() & (1 << bit) != 0 && shown(*kind))
    }
}

/// Counts per class of the entries before a place, and the running sum of
/// their full-form token estimates (what the context meter estimates from).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ItemCounts {
    pub tokens_full: u64,
    pub classes: BTreeMap<EntryClass, u64>,
}
impl ItemCounts {
    pub fn add(&mut self, entry: &IndexEntry, class: EntryClass) {
        self.tokens_full = self.tokens_full.saturating_add(entry.tokens_full);
        *self.classes.entry(class).or_default() += 1;
    }
    /// The entries counted here and not in `earlier`, a prefix of them.
    pub fn since(&self, earlier: &ItemCounts) -> ItemCounts {
        ItemCounts {
            tokens_full: self.tokens_full.saturating_sub(earlier.tokens_full),
            classes: self
                .classes
                .iter()
                .map(|(class, count)| {
                    (
                        *class,
                        count.saturating_sub(earlier.classes.get(class).copied().unwrap_or(0)),
                    )
                })
                .filter(|(_, count)| *count > 0)
                .collect(),
        }
    }
    /// The entries counted whose class satisfies `which`.
    pub fn count(&self, which: impl Fn(EntryClass) -> bool) -> u64 {
        self.classes
            .iter()
            .filter(|(class, _)| which(**class))
            .map(|(_, count)| count)
            .sum()
    }
    /// The entries counted that `profile` shows.
    pub fn shown(&self, profile: &ShowProfile) -> u64 {
        self.count(|class| profile.shows(class))
    }
}
