//! What a parse step hands the writer: rows, the bytes they carried inline,
//! and the record counts that show every record was dealt with. One type for
//! the parser and the writer, so neither restates the other.

use crate::{BlobHash, Document, Event, Link, Message, Session, SessionId, ToolOutcome};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Rows one parse step produced. Sessions and messages are upserts keyed by
/// their IDs: a later step may send a longer version of the same message
/// (one still being written), and writing it again is harmless.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Output {
    /// Facts about every session the step touched. The writer merges them
    /// into what it already holds ([`Session::merge`]).
    pub sessions: Vec<Session>,
    pub messages: Vec<MessageRow>,
    /// Textual provider records without conversation roles or usage.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub documents: Vec<DocumentRow>,
    pub events: Vec<EventRow>,
    /// Exact statements of provider relationships or references.
    pub links: Vec<Link>,
    /// Records that are not messages but stand in a chain of parents, each
    /// saying which name it stands for ([`Alias`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<Alias>,
    /// Copied-prefix evidence is independent of provider relationship markers.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub copies: Vec<crate::event::CopyObservation>,
    /// Outcomes learned after the result was written, for tool calls that
    /// ran in the background.
    pub background: Vec<BackgroundUpdate>,
    /// Bytes the input carried inline (base64 images), for the blob store.
    /// Blocks refer to them by hash.
    pub blobs: Vec<ExtractedBlob>,
    /// What the source records about directories: Polylogue's own lookups,
    /// and what a harness wrote about the checkout it ran in.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub directories: Vec<crate::DirectoryStatement>,
}

/// A value a parser leaves in the stored bytes rather than the index: an
/// opaque payload no search or reading uses until it is shown, such as
/// encrypted reasoning or a compaction's restated history. The index holds
/// where it is; a reader takes it from the record when it shows the value.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StoredField {
    /// For a message, the block holding the value; none for an event.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block: Option<u64>,
    /// Where the value is in what was parsed, as a JSON pointer: in the
    /// block (`/signature`) or in the event's data (`/replacement_history`).
    pub field: String,
    /// The record holding the value: its byte range in the input, and the
    /// value's JSON pointer in the record.
    pub start: u64,
    pub end: u64,
    pub pointer: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ExtractedBlob {
    pub hash: BlobHash,
    pub size: u64,
    #[serde(skip)]
    pub bytes: Vec<u8>,
}

/// A name that stands for another: a record that is not a message of its
/// own (a later record of a split response, a progress or attachment
/// record) but that a child may name as its parent. `target` is the name as
/// the record writes it; `None` stands for no message at all. A parent named
/// through aliases is the nearest message they lead to.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Alias {
    pub offset: u64,
    pub end: u64,
    pub name: crate::MessageId,
    pub target: Option<crate::MessageId>,
}

/// A document as one input holds it, with the record's byte range.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DocumentRow {
    pub offset: u64,
    pub end: u64,
    pub document: Document,
}

/// A message as one input holds it. `offset` is where its first record
/// starts in the input and `end` where its last record ends, so the stored
/// byte range covers every record the message was built from. The same
/// message at the same offset may be sent again, longer (a response still
/// being written); the writer replaces it. At another offset or in another
/// input it is another version; the writer keeps every version and composes
/// the shown message from them field group by field group.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct MessageRow {
    pub offset: u64,
    pub end: u64,
    /// Whether the message's ID came from the source or from its content.
    #[serde(default, skip_serializing_if = "IdKind::is_native")]
    pub id_kind: IdKind,
    /// Read from the page's text rather than the provider's data: partial
    /// fidelity, outranked by every other route ([`crate::Route::PageText`]).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub page_text: bool,
    /// The key the source gives the records of one response written as
    /// several records (Claude Code's `message.id`). Rows of one chain with
    /// the same session and key are one message, named by the first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response: Option<String>,
    pub message: Message,
    /// What the step states about the message besides the message itself.
    #[serde(default, skip_serializing_if = "MessageAttributes::is_empty")]
    pub attributes: MessageAttributes,
}

impl MessageRow {
    /// A row citing `range`, the message's bytes in its input, with nothing
    /// else said about it.
    pub fn new(range: (u64, u64), id_kind: crate::IdKind, message: Message) -> Self {
        Self {
            offset: range.0,
            end: range.1,
            id_kind,
            page_text: false,
            response: None,
            message,
            attributes: Default::default(),
        }
    }

    /// The message's stated placement. A portable reading can place a
    /// message in a different conversation from its selected original body.
    pub fn session(&self) -> &SessionId {
        self.attributes
            .owner
            .as_ref()
            .unwrap_or(&self.message.session)
    }
}

/// What a step states about one of its messages that is not part of the
/// message: where values left in the stored bytes are, the hook fields its
/// record cites, and what an imported bundle declares of it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct MessageAttributes {
    /// Values the parser leaves in the stored bytes: the index keeps where
    /// each is and reads it from those bytes when it is shown.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stored_fields: Vec<StoredField>,
    /// Native parser claims. The receiving commit validates their source
    /// before promoting them to observed injection evidence.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hook_fields: Vec<crate::ParsedHookField>,
    /// Imported hook evidence remains declared, independent of local capture.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub declared_injections: Vec<crate::injection::InjectionEvidence>,
    /// Physical placement declared by a portable reading.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner: Option<SessionId>,
    /// An explicit place in its session's reading order; byte ranges stay local.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub order: Option<u64>,
    /// The original blocks an imported message shows, with their source version.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_selection: Option<crate::bundle::ShownBlocks>,
}

impl MessageAttributes {
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// An event as one step states it, with what the step states about it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct EventRow {
    #[serde(flatten)]
    pub event: Event,
    /// Values the parser leaves in the stored bytes, in the event's data.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stored_fields: Vec<StoredField>,
    /// A stable exported identity and its original stated sources. The
    /// containing input still owns the local bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub imported: Option<crate::bundle::ImportedEventIdentity>,
    /// An identity already derived from the original complete parse, kept
    /// when earlier source values are hidden.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
}

impl From<Event> for EventRow {
    fn from(event: Event) -> Self {
        Self {
            event,
            stored_fields: Vec::new(),
            imported: None,
            id: None,
        }
    }
}

impl Output {
    /// Adds an event the step states with nothing else said about it.
    pub fn push_event(&mut self, event: Event) {
        self.events.push(event.into());
    }

    /// Adds what a record says of a directory. A source that repeats it with
    /// every record makes one statement of a step, over their period.
    pub fn state_directory(&mut self, statement: crate::DirectoryStatement) {
        let repeated = self
            .directories
            .iter_mut()
            .rev()
            .find(|said| said.path == statement.path)
            .filter(|said| said.was == statement.was);
        if let (Some(said), Some(at)) = (repeated, statement.at)
            && let Some(first) = said.at
        {
            let last = said.until.unwrap_or(first).max(at);
            let first = first.min(at);
            said.at = Some(first);
            said.until = (last > first).then_some(last);
        } else {
            self.directories.push(statement);
        }
    }

    /// Adds another step's rows after these. Every field is named, so a new
    /// one cannot be left behind.
    pub fn append(&mut self, next: Self) {
        let Self {
            sessions,
            messages,
            documents,
            events,
            links,
            aliases,
            copies,
            background,
            blobs,
            directories,
        } = next;
        self.sessions.extend(sessions);
        self.messages.extend(messages);
        self.documents.extend(documents);
        self.events.extend(events);
        self.links.extend(links);
        self.aliases.extend(aliases);
        self.copies.extend(copies);
        self.background.extend(background);
        self.blobs.extend(blobs);
        self.directories.extend(directories);
    }
}

impl MessageRow {
    /// The row's route, from its input's route.
    pub fn route(&self, input: crate::Route) -> crate::Route {
        if self.page_text {
            crate::Route::PageText
        } else {
            input
        }
    }
}

stored_names! {
    /// Where a message's ID came from. A content ID names a message by what it
    /// says (`content_ids` in the sources crate), so a rewritten input that no
    /// longer holds the message no longer shows it; a native ID stays shown from
    /// the older chain that held it. A scoped ID is a source's own ID that the
    /// parser made unique by writing its session into it; like a native ID it
    /// stays shown from the older chain. Content and scoped IDs carry their
    /// session, so a copy's message of either kind is shown with the ID the
    /// session that records the copy gives it; a native ID is the source's
    /// and is never rewritten, whatever it is spelled like.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    pub enum IdKind {
        #[default]
        Native => "native",
        Content => "content",
        Scoped => "scoped",
    }
}

impl IdKind {
    pub fn is_native(&self) -> bool {
        *self == Self::Native
    }

    /// How an ID of this kind starts in the session whose native ID is
    /// `session`: `<session>~` for a content ID, `<length>:<session>#` for a
    /// scoped one (the length keeps a session ID holding `#` unambiguous).
    /// `None` for a native ID, which carries no session. Producers write
    /// their IDs with it and the writer rebinds only this exact start.
    pub fn session_prefix(self, session: &str) -> Option<String> {
        match self {
            Self::Native => None,
            Self::Content => Some(format!("{session}~")),
            Self::Scoped => Some(format!("{}:{session}#", session.len())),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct BackgroundUpdate {
    /// The originating turn when the provider scopes call IDs to turns.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result_at: Option<crate::Timestamp>,
    #[serde(default)]
    pub result_at_evidence: crate::TimeAccuracy,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reported_duration_ms: Option<u64>,
    pub session: SessionId,
    pub task_id: String,
    /// The tool call that started the task, when the notice names it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call_id: Option<String>,
    pub outcome: ToolOutcome,
    /// Where the task's full output was written, when the notice says.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_file: Option<String>,
    /// A reading of the call's own item, which the agent waited for, and not
    /// of a task that went on without it. The readings different records
    /// give of one item complete each other.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub of_item: bool,
}

/// Where a message sits in its session. A session reads in this order:
/// its parents' messages first (through its links), then its own by key.
/// The key is the input and byte offset of the record that opened the
/// message, so a response that closes after a later user message still
/// sorts where it opened. `input` is the store's small key for the input,
/// assigned in the order inputs were first seen.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Serialize,
    Deserialize,
    schemars::JsonSchema,
)]
pub struct OrderKey {
    pub input: i64,
    pub offset: u64,
}

/// How one record ended. Every record ends in exactly one.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RecordOutcome {
    /// The record became rows: messages, events, links, session facts.
    Used,
    /// Understood, and set aside rather than turned into rows. The reason is
    /// shown with the count, so a reader knows what was set aside and why.
    Skipped { reason: String },
    /// Not a record the parser can read: malformed JSON, a value of the
    /// wrong shape. The bytes stay stored.
    Unreadable { reason: String },
}

impl RecordOutcome {
    pub fn skipped(reason: impl Into<String>) -> Self {
        Self::Skipped {
            reason: reason.into(),
        }
    }

    pub fn unreadable(reason: impl Into<String>) -> Self {
        Self::Unreadable {
            reason: reason.into(),
        }
    }
}

crate::stored_names! {
    /// The type of a JSON value.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum JsonType {
        Null => "null",
        Boolean => "boolean",
        Number => "number",
        String => "string",
        Array => "array",
        Object => "object",
    }
}

/// The values of one type at one path of one kind of record that the
/// parser's declaration does not expect or that nothing reads
/// (docs/archive.md, format drift). It never holds what a value says.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnexpectedField {
    pub record_kind: String,
    /// The table of a row dump the records are rows of.
    pub table: Option<String>,
    pub path: String,
    pub json_type: JsonType,
    pub count: u64,
    /// How many of them are leaves nothing reads or keeps.
    pub unused: u64,
    /// How many of them name a kind the declaration does not list.
    pub unknown_kinds: u64,
    /// They are rows of a table no parser knows.
    pub unknown_table: bool,
    /// The types the declaration expects here; none where it says nothing.
    pub expected: Vec<JsonType>,
    /// Declared as a map whose member names are data.
    pub dynamic_map: bool,
    /// The kinds the declaration lists here.
    pub known_kinds: Vec<String>,
    /// Where the last record that held one ends in the input, when the
    /// parser reads records one by one; otherwise the step's own end.
    pub last_end: Option<u64>,
}

/// Which declared fields the records of one kind held.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeldFields {
    pub record_kind: String,
    pub table: Option<String>,
    /// The declaration as it stands in the parser: a JSON array of each
    /// path with the types it expects, the record's own first.
    pub declaration: String,
    /// One bit for each path of the declaration, in its order from the lowest
    /// bit of the first byte: whether any record held a value there.
    pub held: Vec<u8>,
}

impl UnexpectedField {
    fn name(&self) -> (&str, Option<&str>, &str, JsonType) {
        (
            &self.record_kind,
            self.table.as_deref(),
            &self.path,
            self.json_type,
        )
    }
}

impl HeldFields {
    fn name(&self) -> (&str, Option<&str>, &str) {
        (&self.record_kind, self.table.as_deref(), &self.declaration)
    }
}

/// Outcomes and fields of one parse step. Outcome counts
/// sum to its records; the writer refuses a step whose counts do not.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecordCounts {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unexpected_fields: Vec<UnexpectedField>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub held_fields: Vec<HeldFields>,
    pub records: u64,
    pub used: BTreeMap<String, u64>,
    /// Keyed by `record kind: reason`.
    pub skipped: BTreeMap<String, u64>,
    pub unreadable: BTreeMap<String, u64>,
    /// Contradictory fields in otherwise usable records, by kind and reason.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub field_faults: BTreeMap<String, u64>,
    /// Wire leaves neither read nor retained in parsed rows, by `record kind.path`. Not a
    /// failure: it shows where a parser falls behind its format.
    pub unread_fields: BTreeMap<String, u64>,
}

#[derive(Debug, Clone, thiserror::Error, PartialEq, Eq)]
#[error("{records} records read but {counted} counted")]
pub struct CountMismatch {
    pub records: u64,
    pub counted: u64,
}

impl RecordCounts {
    pub fn add(&mut self, kind: &str, outcome: &RecordOutcome) {
        let bump = |m: &mut BTreeMap<_, u64>, k| *m.entry(k).or_default() += 1;
        match outcome {
            RecordOutcome::Used => bump(&mut self.used, kind.to_owned()),
            RecordOutcome::Skipped { reason } => {
                bump(&mut self.skipped, format!("{kind}: {reason}"))
            }
            RecordOutcome::Unreadable { reason } => {
                bump(&mut self.unreadable, format!("{kind}: {reason}"))
            }
        }
    }

    pub fn unread(&mut self, kind: &str, path: &str) {
        *self
            .unread_fields
            .entry(format!("{kind}.{path}"))
            .or_default() += 1;
    }

    pub fn counted(&self) -> u64 {
        self.used.values().sum::<u64>()
            + self.skipped.values().sum::<u64>()
            + self.unreadable.values().sum::<u64>()
    }

    pub fn check(&self) -> Result<(), CountMismatch> {
        let counted = self.counted();
        if counted == self.records {
            Ok(())
        } else {
            Err(CountMismatch {
                records: self.records,
                counted,
            })
        }
    }

    /// Leaves one entry for each field and each declaration, in the order of
    /// their names. Where two entries say different things of what is
    /// expected, the earlier one is kept.
    pub fn combine_fields(&mut self) {
        self.unexpected_fields
            .sort_by(|a, b| a.name().cmp(&b.name()));
        self.unexpected_fields.dedup_by(|later, kept| {
            let same = later.name() == kept.name();
            if same {
                kept.count += later.count;
                kept.unused += later.unused;
                kept.unknown_kinds += later.unknown_kinds;
                kept.unknown_table |= later.unknown_table;
                kept.last_end = kept.last_end.max(later.last_end);
            }
            same
        });
        self.held_fields.sort_by(|a, b| a.name().cmp(&b.name()));
        self.held_fields.dedup_by(|later, kept| {
            let same = later.name() == kept.name();
            if same {
                for (kept, later) in kept.held.iter_mut().zip(&later.held) {
                    *kept |= later;
                }
            }
            same
        });
    }

    pub fn merge(&mut self, other: &RecordCounts) {
        self.records += other.records;
        self.unexpected_fields
            .extend(other.unexpected_fields.iter().cloned());
        self.held_fields.extend(other.held_fields.iter().cloned());
        self.combine_fields();
        let add = |into: &mut BTreeMap<String, u64>, from: &BTreeMap<String, u64>| {
            for (k, v) in from {
                *into.entry(k.clone()).or_default() += v;
            }
        };
        add(&mut self.used, &other.used);
        add(&mut self.skipped, &other.skipped);
        add(&mut self.unreadable, &other.unreadable);
        add(&mut self.field_faults, &other.field_faults);
        add(&mut self.unread_fields, &other.unread_fields);
    }
}

#[cfg(test)]
mod tests;
