//! Recorded links from a shown item to the preserved source bytes.
use crate::{BlobHash, FieldGroup, MessageId, Reference, Route, SessionId};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TraceCard {
    pub item: Reference,
    pub chain: Vec<TraceStep>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TraceStep {
    /// The caller is the recorded message author. A successful shell is
    /// not a receipt for each stage, nor evidence of Git authorship.
    Invocation {
        call: Reference,
        session: SessionId,
        written_by: String,
        action: String,
        git: Vec<String>,
        result: Option<Reference>,
        outcome: String,
        exit_code: Option<i64>,
        reported_commits: Vec<String>,
        session_cwd: Option<String>,
    },
    /// A literal, successful object inspection, independent of any
    /// command that produced or published the commit.
    CommitObject {
        call: Reference,
        result: Reference,
        commit: String,
        parents: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tree: Option<String>,
    },
    /// A successful literal operation. Selection is a request, never proof of surviving bytes.
    GitObservation {
        call: Reference,
        result: Reference,
        observation: GitObservation,
    },
    /// A place named by the call, never an inferred topic.
    Directory {
        path: String,
        basis: String,
        repository: Option<String>,
        checkout: Option<String>,
        main: Option<String>,
        covered_by_records: bool,
    },
    /// A reported write at this line. When a revision was read, its bytes
    /// also match. Equality cannot establish which write reached a commit.
    MatchingWrite {
        call: Reference,
        result: Reference,
        session: SessionId,
        written_by: String,
        path: String,
        line: usize,
        line_hash: BlobHash,
        patch_hash: BlobHash,
    },
    /// The range is in the transcript. A projected range may address a
    /// placeholder, not the bytes whose hash is shown.
    Paste {
        boundary: PasteBoundary,
        span: Option<Reference>,
        history: Option<TraceRange>,
        hook: Option<String>,
        cache: Option<TraceRange>,
        cache_key: Option<String>,
        body_hash: Option<BlobHash>,
    },
    /// A verbatim occurrence in another indexed prose block.
    Occurrence {
        span: Reference,
        body_hash: BlobHash,
        at_ms: Option<i64>,
    },
    /// The file revision named by a recorded read and the requested one-based line.
    FileRead {
        path: String,
        commit: String,
        line: usize,
    },
    Record {
        reference: Reference,
    },
    InputRecord {
        input: String,
        chain: i64,
        start: u64,
        end: u64,
        route: Route,
        /// This statement carries the displayed message.
        shown: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        stated_message: Option<MessageId>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        stated_session: Option<SessionId>,
        /// Displayed groups credited to this statement instead of the one that holds them.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        field_groups: Vec<FieldGroup>,
    },
    /// Other stored chains that hold the same bytes at this range.
    MatchingInputBytes {
        input: String,
        chains: Vec<i64>,
        start: u64,
        end: u64,
    },
    StoredBytes {
        blob: BlobHash,
        size: u64,
        offset: u64,
        length: u64,
        blob_offset: u64,
    },
    ReaderVersion {
        parse_version: String,
        status: String,
        parsed_upto: u64,
    },
    Unavailable {
        reason: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum GitObservation {
    Selection {
        operation: String,
        operands: Vec<String>,
    },
    /// Object creation, with no assertion about branch movement or publication.
    CommitTree {
        tree: String,
        parents: Vec<String>,
        commit: String,
    },
    IndexTree {
        tree: String,
    },
    RemoteHead {
        remote: String,
        branch: String,
        commit: String,
    },
    /// None for the index side of a cached diff. Each pair comes from one raw Git record.
    BlobChange {
        base: String,
        target: Option<String>,
        path: String,
        before: Option<String>,
        after: Option<String>,
        old_mode: String,
        new_mode: String,
    },
    TreeEntry {
        revision: String,
        path: String,
        mode: String,
        blob: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TraceRange {
    pub input: String,
    pub chain: i64,
    pub start: u64,
    pub end: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PasteBoundary {
    Exact,
    Projected,
    WholeMessageFallback,
    HashOnly,
}
