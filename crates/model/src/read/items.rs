use super::{BranchState, ItemPlace, ReadOptions, View};
use crate::{Author, Block, MessageId, Session, SessionId, TimeAccuracy, Timestamp};
pub use command_surface::ValueState;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Figure {
    pub name: String,
    pub value: ValueState<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
}

impl Figure {
    /// A figure of `session` left out because computing it reads more than
    /// one page of a reading holds: deferred, with the command that computes
    /// it without a deadline.
    pub fn deferred(name: &str, session: &SessionId) -> Self {
        Self {
            name: name.to_owned(),
            value: ValueState::deferred(deferred_figures_command(session, &[name])),
            unit: None,
        }
    }

    pub fn is_deferred(&self) -> bool {
        self.value.is_deferred()
    }
}

/// The command that computes the named figures of `session` without a
/// deadline.
pub fn deferred_figures_command(session: &SessionId, fields: &[&str]) -> String {
    format!(
        "polylogue {} --fields {} --deadline none",
        crate::command::shell_quote(&format!("session:{session}")),
        fields.join(",")
    )
}

/// One admitted invocation. Transports derive their forms when presenting it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(transparent)]
pub struct ReadyCall {
    pub request: command_surface::RunnableRequest,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Source {
    #[serde(rename = "ref")]
    pub reference: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<MessageId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_session: Option<SessionId>,
    /// Byte offset in the original block for verbatim text only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_start: Option<u64>,
    #[serde(default)]
    pub inherited: bool,
}
impl Source {
    pub fn record(reference: impl Into<String>) -> Self {
        Self {
            reference: reference.into(),
            message: None,
            block: None,
            text_start: None,
            source_session: None,
            inherited: false,
        }
    }
    pub fn block(message: &MessageId, session: &SessionId, ordinal: u64, inherited: bool) -> Self {
        Self {
            reference: format!("block:{message}#{ordinal}"),
            message: Some(message.clone()),
            block: Some(ordinal),
            text_start: None,
            source_session: Some(session.clone()),
            inherited,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TimeValue {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<Timestamp>,
    pub evidence: TimeAccuracy,
}
impl TimeValue {
    pub fn unknown() -> Self {
        Self {
            at: None,
            evidence: TimeAccuracy::UNKNOWN,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReadHeader {
    pub target: String,
    pub view: View,
    pub title: ValueState<String>,
    pub kind: HeaderKind,
    #[serde(default)]
    pub figures: Vec<Figure>,
    /// The logical-day zone the reading shows clock times in (an IANA name).
    /// Text views print times in it with their offset and say so once.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zone: Option<String>,
    /// What a streamed reading states once, in its `begin` event: the
    /// snapshot it was read at and the options as accepted, which a bundle's
    /// manifest records. A page carries its compact snapshot beside its
    /// document instead, inside the page's byte budget.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<Box<crate::bundle::ReadSnapshot>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub options: Option<Box<ReadOptions>>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum HeaderKind {
    SavedQuery(Box<SavedQueryHeader>),
    Session {
        session: Box<Session>,
    },
    Logical {
        root: SessionId,
        /// The physical sessions the reading joins, in reading order.
        physical_sessions: Vec<SessionId>,
        own_messages: ValueState<u64>,
        inherited_messages: ValueState<u64>,
    },
    Document {
        purpose: ValueState<String>,
        author: ValueState<String>,
    },
    Event {
        event_type: String,
    },
    Record {
        record_type: String,
    },
    Query {
        query: String,
    },
}

/// Identity stays in every page; growing saved history is carried by items.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SavedQueryHeader {
    pub name: String,
    pub selected_revision: String,
    pub query_id: crate::Reference,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SavedQueryItem {
    Revision(crate::saved_queries::SavedRevision),
    SavedResult(crate::saved_queries::SavedResultSummary),
    Watch {
        reference: Option<String>,
    },
    Dependent {
        reference: String,
        resave: Vec<ReadyCall>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AnnotationMark {
    /// The common family of competing visible revisions at this read position.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub concurrent_root: Option<String>,
    pub reference: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    pub author: Author,
    pub kind: String,
    pub value: serde_json::Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub open: Option<ReadyCall>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AlternateMark {
    pub reference: String,
    pub key: String,
    pub original: String,
    pub stale: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub show_original: Option<ReadyCall>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MessageHeader {
    pub role: crate::Role,
    pub time: TimeValue,
    pub author: ValueState<String>,
    pub model: ValueState<String>,
    #[serde(default)]
    pub annotations: Vec<AnnotationMark>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alternate: Option<AlternateMark>,
    #[serde(default)]
    pub inherited: bool,
    #[serde(default)]
    pub branch: BranchState,
    /// The context meter, when the reading shows it: the provider-reported
    /// input (`value`), the running estimate since the last boundary
    /// (`inferred`), or `unknown`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<ValueState<u64>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComparedAnswer {
    pub label: String,
    pub answer: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReadItem {
    pub source: Source,
    pub kind: ItemKind,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ItemKind {
    /// A source named by the provider. The original metadata stays in the archive.
    ProviderCitation {
        title: Option<String>,
        url: String,
    },
    Comparison {
        prompt: Option<String>,
        columns: Vec<ComparedAnswer>,
    },
    LinkIssue {
        issue: super::ParentIssue,
    },
    MessageHeader {
        header: Box<MessageHeader>,
    },
    Text {
        text: String,
    },
    Thinking {
        words: ValueState<u64>,
        content: ThinkingContent,
    },
    Call {
        call: Box<CallItem>,
    },
    Attachment {
        attachment: Box<crate::Attachment>,
        supplied_by: ValueState<String>,
        availability: ValueState<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        link: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        inline_bytes: Option<Vec<u8>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        verified_hash: Option<crate::BlobHash>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        open: Option<Box<ReadyCall>>,
    },
    Other {
        type_name: String,
        data: serde_json::Value,
    },
    Indicator {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        time: Option<TimeValue>,
        indicator: IndicatorKind,
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        expand: Option<Box<ReadyCall>>,
    },
    Omission {
        count: ValueState<u64>,
        unit: String,
        why: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        continue_call: Option<Box<ReadyCall>>,
    },
    Card {
        card: Box<Card>,
    },
    Raw {
        record: Box<RawRecord>,
    },
    /// One slot of a page, in the page's reading order.
    Slot {
        slot: Box<SlotItem>,
    },
    /// A lossless chunk of a complete encoded ReadItem. Its outer Source names
    /// the acknowledged query, not the original native record inside the JSON.
    Fragment {
        text: String,
        position: ItemPlace,
        until: u64,
        total: u64,
    },
    /// A piece of an item cut along its text at one of a page's bounds: a
    /// transcript's text item in every format, and in the formats a person
    /// reads any item with a text of its own, under `heading`.
    /// The source is the item's own; `position` names the item
    /// (`item_hash` digests its complete encoding) and the piece's first
    /// character; `position.character`, `until` and `total` count the
    /// text's Unicode characters. Joining a text's pieces gives back the
    /// text; without a `heading`, the item is that source with that text. A piece ends
    /// before a line that starts a block where the page has one in its
    /// second half, else before a line.
    TextPiece {
        text: String,
        position: ItemPlace,
        until: u64,
        total: u64,
        /// The lines of the Markdown construct the piece starts inside: a
        /// code fence's opening line, or a table's header rows. They are
        /// not part of the text; a renderer reads the piece after them, so
        /// that it shows as it did in the whole text.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        opens_inside: Option<String>,
        /// What the item shows besides the text: all of it above the first
        /// piece, its own line above a later one. The text then prints
        /// literally, but for a page's authored text, which is Markdown as
        /// a text item is; that has no heading.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        heading: Option<Box<ItemKind>>,
    },
}

/// One slot of a page as a reading shows it: where it sits on the page and
/// what it shows at this read.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SlotItem {
    /// The slot's own annotation, which `withdraw` takes.
    pub slot: String,
    /// The slot's exact revision shown, `ROOT@REV`: the base its check-in
    /// expects.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    /// The heading slot it sits under; none at the top of the page.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<String>,
    /// Its order key among the slots under the same heading.
    pub position: String,
    pub mode: crate::annotation::values::SlotMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub form: Option<crate::annotation::values::SlotForm>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub caption: Option<String>,
    /// Its place in the board layout, as stored; the linear layout does not
    /// read it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x: Option<serde_json::Number>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y: Option<serde_json::Number>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub w: Option<serde_json::Number>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub h: Option<serde_json::Number>,
    /// Who placed it.
    pub author: Author,
    pub shows: SlotContent,
}

/// Operator judgments concern just the revision displayed in this slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PageReview {
    Proposed,
    Accepted,
    Rejected,
    Deferred,
    Conflict,
}

impl PageReview {
    pub fn label(self) -> &'static str {
        match self {
            Self::Proposed => "proposed",
            Self::Accepted => "accepted by operator",
            Self::Rejected => "rejected by operator",
            Self::Deferred => "deferred by operator",
            Self::Conflict => "conflicting operator judgments",
        }
    }
}

/// The last unambiguous operator-authored or accepted text on this revision's ancestry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AcceptedText {
    pub annotation: String,
    pub author: Author,
    pub text: String,
    pub citations: Vec<Citation>,
}

/// What a slot shows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SlotContent {
    /// A section title; the slots under it name this slot as their parent.
    Heading { text: String, level: u8 },
    /// An authored annotation's text, which is Markdown with references.
    Text {
        annotation: String,
        annotation_kind: String,
        author: Author,
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        review: Option<PageReview>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        accepted: Option<Box<AcceptedText>>,
        /// Each place the text cites, with how its source stands now.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        citations: Vec<Citation>,
        /// What else the annotation records; absent when there is nothing.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        facts: Option<Box<StatementFacts>>,
    },
    /// Captured text quoted exactly from its source.
    Excerpt {
        text: String,
        author: ValueState<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session: Option<String>,
        time: TimeValue,
        /// Whether the source still reads as it did when the slot was placed.
        state: crate::annotation::TargetState,
    },
    /// A thing shown in place as a card.
    Card { card: Box<Card> },
    /// A question asked at this read, with the rows of its first page.
    Query {
        query: String,
        evaluation: SlotQueryEvaluation,
        table: ValueState<SlotTable>,
        open: Box<ReadyCall>,
    },
    /// The target cannot be shown: it is not stored yet (for a page, a red
    /// link), it was withdrawn, it is too large for a page, or reading it
    /// failed for the stated reason.
    Absent {
        state: crate::annotation::TargetState,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
    /// Stored claims about the slot's body conflict.
    Unsupported { reason: String },
}

/// What an authored statement records beside its text and citations.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StatementFacts {
    /// When it was written, if its record says.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub written_at: Option<Timestamp>,
    /// What a decision was chosen over.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub alternatives: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constraints: Vec<String>,
    /// What would reverse a decision.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reverse_if: Option<String>,
    /// What supports the statement as a whole (its `evidence` links).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evidence: Vec<Citation>,
    /// Its typed relations to other annotations.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub relations: Vec<StatementRelation>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StatementRelation {
    pub role: crate::annotation::LinkRole,
    pub reference: String,
}

/// Who wrote the words at a captured place, in which session and when.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CapturedPlace {
    pub author: ValueState<String>,
    pub session: String,
    pub time: TimeValue,
}

/// One cited place and how it stands at this read, computed from the text
/// read now against the hash and parser version stored with the citation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Citation {
    pub reference: String,
    pub state: crate::annotation::TargetState,
    /// The words cited, as they read when the citation was written.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quote: Option<String>,
    /// The text the reference names now, when it differs from what was cited.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub now: Option<String>,
    /// The parser version the cited text was read under when cited, and the
    /// one it is read under now when that differs: the source was re-parsed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cited_under: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub read_under: Option<String>,
    /// Why a missing source could not be read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Where the cited words were written, for a place in a session.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub place: Option<Box<CapturedPlace>>,
}

/// A live preview uses the reader's scope. A saved result refers to already
/// kept values even when its original source changes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SlotQueryEvaluation {
    Live {
        here: ValueState<crate::query_objects::HereScope>,
        /// Resolved question identity, available after binding. No run is kept.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        query_id: Option<query_language::identity::QueryId>,
    },
    Saved {
        result: crate::Reference,
    },
}

/// The bounded projection of a query answer, with native row identity even
/// when the displayed columns do not include it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SlotTable {
    pub unit: String,
    pub columns: Vec<String>,
    pub rows: Vec<SlotRow>,
    /// Values after these were left out of the preview.
    pub more: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub incomplete: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SlotRow {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<crate::Reference>,
    pub cells: Vec<serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum ThinkingContent {
    Collapsed,
    Encrypted,
    Redacted,
    Text {
        text: String,
    },
    /// Only a summary of the reasoning was kept: the provider withheld,
    /// encrypted or redacted the reasoning itself.
    Summary {
        text: String,
    },
    /// A summary standing alone, not expanded.
    CollapsedSummary,
    Absent {
        blocks: u64,
    },
}
stored_names! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum IndicatorKind {
        Continues => "continues",
        Branches => "branches",
        Compacted => "compacted",
        Microcompacted => "microcompacted",
        RateLimited => "rate_limited",
        ModelSwitch => "model_switch",
        AwaySummary => "away_summary",
        Harness => "harness",
        Turn => "turn",
        LinkIssue => "link_issue",
        Stale => "stale",
        Alternate => "alternate",
        Selected => "selected",
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CallItem {
    /// A result with no prepared call, distinct from a call whose tool name is unknown.
    #[serde(default)]
    pub orphan: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call_id: Option<String>,
    pub tool: ValueState<String>,
    pub target: ValueState<String>,
    pub action: crate::ToolAction,
    pub outcome: ValueState<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit: Option<i64>,
    pub duration_ms: ValueState<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_line: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_excerpt: Option<OutputExcerpt>,
    /// The file beside the session the output is read from, when the
    /// transcript holds only a part of it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_file: Option<OutputFileRead>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result_source: Option<Source>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub child: Option<Box<DelegationCard>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edit: Option<EditView>,
}
/// The stored file a call's whole output was read from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OutputFileRead {
    pub name: String,
    pub size: u64,
}
/// Explicitly omitted middle of a tool result. Original bytes remain in the
/// canonical record; `open` reads that exact source block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OutputExcerpt {
    pub parts: Vec<OutputPart>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub open: Option<ReadyCall>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum OutputPart {
    Text {
        text: String,
        from: u64,
        until: u64,
    },
    Omission {
        lines: u64,
        characters: u64,
        from: u64,
        until: u64,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DelegationCard {
    pub child: String,
    pub objective: ValueState<String>,
    pub result: ValueState<String>,
    pub duration_ms: ValueState<u64>,
    pub cost: ValueState<serde_json::Value>,
    pub retries: Vec<String>,
    pub result_use: ValueState<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub open: Option<ReadyCall>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EditView {
    pub path: String,
    pub before: ValueState<String>,
    pub after: ValueState<String>,
    pub diff: ValueState<String>,
    pub applied: bool,
    pub failed_edits: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Card {
    Interval {
        interval: Box<super::Interval>,
    },
    SavedQuery {
        item: Box<SavedQueryItem>,
    },
    Trace(Box<super::TraceCard>),
    Run {
        query_id: Option<crate::Reference>,
        read_position: crate::ReadPosition,
        author: Author,
        count: Option<u64>,
        exact: Option<bool>,
        outcome: Option<crate::query_objects::RunOutcome>,
    },
    Fields {
        title: String,
        figures: Vec<Figure>,
    },
    Session {
        session: Box<Session>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        annotations: Vec<AnnotationMark>,
        #[serde(default)]
        lineage_complete: ValueState<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        open: Option<Box<ReadyCall>>,
    },
    LinkNode {
        reference: String,
        lineage: Option<Box<super::SessionLineage>>,
        title: ValueState<String>,
        parents: Vec<String>,
        own_messages: ValueState<u64>,
        inherited_messages: ValueState<u64>,
        own_cost: ValueState<serde_json::Value>,
        tree_cost: ValueState<serde_json::Value>,
        /// This is the session the links view was asked about.
        asked: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        open: Option<Box<ReadyCall>>,
    },
    LinkEdge {
        from: String,
        to: String,
        relation: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
        branch_point: Option<String>,
        spawning_call: Option<String>,
        copies_prefix: bool,
        cross_link: bool,
    },
    Change {
        edit: EditView,
    },
    Live(Box<LiveCard>),
    Delegation {
        card: Box<DelegationCard>,
    },
}
/// A session's live state as it was observed. It carries states and
/// instants; how long something has lasted is worded where it is shown.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LiveCard {
    /// When the state was observed.
    pub at: Timestamp,
    pub state: crate::live::LiveState,
    /// When the state began, as far as the events say.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub since: Option<Timestamp>,
    /// Whether the session's process is known alive or known gone; absent
    /// when it was not observed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub process_alive: Option<bool>,
    /// When the session's process was seen gone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub process_gone_at: Option<Timestamp>,
    /// What the harness gave as the reason of the end.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ended_because: Option<String>,
    /// The harness registry's own word for the session, verbatim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub harness_says: Option<String>,
    /// What it waits for from the operator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub waiting_on: Option<crate::live::WaitingOn>,
    /// What it waits on other than the operator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stall: Option<crate::live::Stall>,
    /// The tool call open now; absent when none is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call: Option<RunningCall>,
    pub task: ValueState<String>,
    pub peers: Vec<String>,
    /// The harness first, then its children.
    pub processes: Vec<Process>,
}
/// A tool call that has started and not finished.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RunningCall {
    pub tool: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub since: Option<Timestamp>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Process {
    /// `harness` or `child`.
    pub role: String,
    pub pid: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<i64>,
    pub command: ValueState<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_at: Option<Timestamp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ended_at: Option<Timestamp>,
    /// Its exit was seen. An end without it is when it was last watched.
    pub exit_seen: bool,
    /// The tool call it started during.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    pub used: ValueState<ProcessUse>,
}
/// What a process used while its session ran in it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProcessUse {
    pub counters: crate::live::usage::Counters,
    /// Another session ran in the process as well, so its use is in here too.
    pub shared: bool,
    /// When the counters were last read, in Unix milliseconds.
    pub read_at: i64,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RawRecord {
    pub reference: String,
    pub input: String,
    pub media_type: String,
    pub bytes: Vec<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub document_source: Option<DocumentRawSource>,
}

/// The original input interval and parsed version behind a document reading.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DocumentRawSource {
    pub chain: i64,
    pub start: u64,
    pub end: u64,
    pub version: String,
    pub shown: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReferencedBy {
    pub reference: String,
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub open: Option<ReadyCall>,
}
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReadFooter {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimator: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub coverage: Vec<OmissionCount>,
    #[serde(default)]
    pub referenced_by: Vec<ReferencedBy>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next: Option<ReadyCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous: Option<ReadyCall>,
    /// On the last page of a session reading: the call that reads what is
    /// appended after it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub follow: Option<ReadyCall>,
    /// Layout items emitted on this page. Selection counts belong in header figures.
    pub shown: u64,
    /// The named message owning the start of a continued session page.
    /// A fragment or a decoration can cite a different message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub place: Option<MessageId>,
    /// For a session reading: the shown index entries before this page.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position: Option<u64>,
    /// The reading's total in the unit `position` counts (a session
    /// reading's shown index entries), only when known without scanning the
    /// selection.
    pub count: ValueState<u64>,
    /// The source records a stream carried beside its items, by kind, so a
    /// receiver checks it got them all. Pages carry none.
    #[serde(default, skip_serializing_if = "crate::bundle::Counts::is_empty")]
    pub counts: crate::bundle::Counts,
    /// The bound that ended a page that has a next page.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ended_by: Option<PageEnd>,
}

/// Which of a page's bounds ended it, with that bound's value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "bound", rename_all = "snake_case", deny_unknown_fields)]
pub enum PageEnd {
    /// The token budget (`--budget N`).
    Tokens { limit: u64 },
    /// The number of entries a page holds.
    Items { limit: u64 },
    /// The transfer bound: the bytes one page may carry, whatever the budget.
    Bytes { limit: u64 },
}
impl std::fmt::Display for PageEnd {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Tokens { limit } => write!(f, "the {limit}-token budget"),
            Self::Items { limit } => write!(f, "the {limit}-entry page size"),
            Self::Bytes { limit } => write!(f, "the {limit}-byte transfer bound"),
        }
    }
}

/// Aggregated omission counts stay bounded by the finite target kinds/views.
/// Individual omitted references remain ordinary streamed Omission items.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OmissionCount {
    pub target: TargetKind,
    pub view: View,
    pub omitted: u64,
    pub accepted_views: Vec<View>,
}
stored_names! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum TargetKind {
        Session => "session",
        Message => "message",
        Block => "block",
        Document => "document",
        Event => "event",
        Authored => "authored",
        Query => "query",
    }
}
/// A bounded page. Full reads emit the same parts without collecting a session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReadDocument {
    pub header: ReadHeader,
    pub items: Vec<ReadItem>,
    pub footer: ReadFooter,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "part", content = "value", rename_all = "snake_case")]
pub enum ReadPart {
    Header(ReadHeader),
    Item(ReadItem),
    Footer(Box<ReadFooter>),
}
impl ReadDocument {
    pub fn into_parts(self) -> impl Iterator<Item = ReadPart> {
        std::iter::once(ReadPart::Header(self.header))
            .chain(self.items.into_iter().map(ReadPart::Item))
            .chain(std::iter::once(ReadPart::Footer(Box::new(self.footer))))
    }
}
/// The original ordinal remains meaningful when a view omits earlier blocks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceBlock {
    pub source: Source,
    pub block: Block,
}
