//! Recorded links from a shown item to the preserved source bytes.
use crate::{BlobHash, FieldGroup, MessageId, Reference, Route, SessionId};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TraceCard {
    pub item: Reference,
    pub chain: Vec<TraceStep>,
    pub missing: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TraceStep {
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
