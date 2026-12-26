use crate::{Json, MessageId, SessionId, Timestamp};
use serde::{Deserialize, Serialize};

/// A recorded fact from an input, optionally tied to a conversation.
/// Without a conversation, it belongs to its input and record range.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Event {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session: Option<SessionId>,
    /// Plain snake_case name: `compaction`, `permission_mode`, `hook_run`.
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<Timestamp>,
    #[serde(default = "crate::time::unknown_quality")]
    pub at_quality: crate::TimeQuality,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at_precision: Option<crate::Precision>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at_until: Option<Timestamp>,
    /// The message the event follows, when the source places it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<MessageId>,
    /// The byte range of the record the event came from, in its input. It
    /// places the event among the input's messages and cites its bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range: Option<(u64, u64)>,
    /// Native fields kept as written, or the typed data of a normalized
    /// observation (`observations`). A native event is used as written.
    pub data: Json,
}

impl Event {
    /// An event with nothing said about where among the messages it lies.
    pub fn new(
        session: Option<SessionId>,
        kind: impl Into<String>,
        at: Option<crate::SourceTime>,
        data: Json,
    ) -> Self {
        let accuracy = at.map_or(crate::TimeAccuracy::UNKNOWN, crate::SourceTime::accuracy);
        Self {
            session,
            kind: kind.into(),
            at: at.map(crate::SourceTime::timestamp),
            at_quality: accuracy.quality,
            at_precision: accuracy.precision,
            at_until: accuracy.until,
            after: None,
            range: None,
            data,
        }
    }
}

/// Provider context metadata normalized once, while reading the source.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompactionBoundary {
    pub summary: Option<MessageId>,
    pub pre_tokens: Option<u64>,
    pub post_tokens: Option<u64>,
    pub trigger: Option<String>,
    /// The messages the source says it removed: none when it records no
    /// such list, which an empty list does not mean.
    pub evicted: Option<Vec<MessageId>>,
    #[serde(default)]
    pub kept: Vec<MessageId>,
    pub kept_range: Option<KeptRange>,
    /// The recorded attachment point, separate from the stored segment.
    pub kept_after: Option<MessageId>,
    /// Native replacement records describe kept context, never new messages.
    #[serde(default)]
    pub replacement_history: Json,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KeptRange {
    pub first: MessageId,
    pub last: MessageId,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MicrocompactionBoundary {
    pub tokens_saved: Option<u64>,
    #[serde(default)]
    pub removed_calls: Vec<String>,
    #[serde(default)]
    pub removed_attachments: Vec<String>,
}

stored_names! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum LinkKind {
        Spawn => "spawn",
        Fork => "fork",
        Continuation => "continuation",
        Resume => "resume",
        Reference => "reference",
    }
}

stored_names! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum ReferenceReason {
        Briefing => "briefing",
        Send => "send",
        Mention => "mention",
    }
}

pub static LINK_KIND_NAMES: &[&str] = LinkKind::NAMES;
pub static LINK_REASON_NAMES: &[&str] = ReferenceReason::NAMES;

/// A relationship between two sessions, from an explicit marker in the
/// source, never from guessing.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Link {
    pub kind: LinkKind,
    /// A recorded copied prefix is independent of the provider's relation kind.
    #[serde(default)]
    pub copies_prefix: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<ReferenceReason>,
    pub parent: SessionId,
    pub child: SessionId,
    /// The parent's message the child branched from or was spawned by.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch_point: Option<MessageId>,
    /// The tool call in the parent that spawned the child.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call_id: Option<String>,
    /// The source field that states the link, for display and audit.
    pub evidence: String,
}

impl Link {
    /// A link the source states in the field `evidence`, with no message or
    /// call named at either end.
    pub fn new(
        kind: LinkKind,
        parent: SessionId,
        child: SessionId,
        evidence: impl Into<String>,
    ) -> Self {
        Self {
            kind,
            copies_prefix: false,
            reason: None,
            parent,
            child,
            branch_point: None,
            call_id: None,
            evidence: evidence.into(),
        }
    }
}

/// Original reading coordinates keep independently observed copy orders separate.
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, schemars::JsonSchema,
)]
pub struct PrefixSource {
    pub input: String,
    pub chain: i64,
    pub parse_version: String,
}

crate::stored_names! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum CopyMode {
        Listed => "listed",
        FromChain => "from_chain",
        Restated => "restated",
    }
}

/// One reading's observations of the same pair. A restatement records the
/// conversation that restated the message as `child`; its `parent` is the
/// owner at the time of projection and supplies no relationship and is never chosen.
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(deny_unknown_fields)]
pub struct CopyRun<S = Option<PrefixSource>> {
    pub parent: SessionId,
    pub child: SessionId,
    pub mode: CopyMode,
    pub source: S,
}

impl<S> CopyRun<S> {
    pub fn map_source<T>(self, map: impl FnOnce(S) -> T) -> CopyRun<T> {
        CopyRun {
            parent: self.parent,
            child: self.child,
            mode: self.mode,
            source: map(self.source),
        }
    }
}

/// Declarations and member observations can arrive in separate parse steps.
/// For a native observation, the writer supplies the emitting reading.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CopyObservation {
    Source {
        run: CopyRun,
        /// A projected bundle can carry fewer copied messages than this reading.
        expected_members: Option<u64>,
    },
    Member {
        run: CopyRun,
        message: MessageId,
        /// Source record coordinate and position within that record. Export
        /// framing supplies the first coordinate for native observations.
        position: [u64; 2],
        /// Block agreement recorded for a restatement at the source cut.
        agreeing_blocks: Option<crate::BlobHash>,
    },
}

impl Link {
    /// Coordinates distinguish conflicting statements of the same relationship.
    /// Source paths and copied-prefix observations remain metadata of a statement.
    pub fn key(
        &self,
    ) -> (
        LinkKind,
        &SessionId,
        &SessionId,
        Option<&MessageId>,
        Option<&str>,
        Option<ReferenceReason>,
    ) {
        (
            self.kind,
            &self.parent,
            &self.child,
            self.branch_point.as_ref(),
            self.call_id.as_deref(),
            self.reason,
        )
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        match (self.kind, self.reason) {
            (LinkKind::Reference, None) => Err("a reference link requires its reason"),
            (LinkKind::Reference, Some(_)) => Ok(()),
            (_, Some(_)) => Err("a provider link has no reference reason"),
            (_, None) => Ok(()),
        }
    }

    /// The portable identity of this recorded statement, including its coordinates.
    pub fn selection_tag(&self) -> String {
        blake3::hash(
            &serde_json::to_vec(&("polylogue.link.selection.v2", self.key()))
                .expect("typed link identity"),
        )
        .to_hex()
        .to_string()
    }
}

#[cfg(test)]
mod tests;

source_time!(Event, at, at_quality, at_precision, at_until);
