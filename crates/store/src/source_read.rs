//! Where and how a capture read happened: the source it read, the byte range
//! and the observed file or database state. The writer checks the extents a
//! step stores against it; a step that stores no extents keeps it in its
//! observation's `details_json` (`capture_read`).
use crate::OptionExt as _;
use crate::{InputKey, Result, StoreError};
use serde::{Deserialize, Serialize};
mod input;

/// How the bytes were read: by capture from where the tool writes them, or by
/// an explicit `import`. Set by the capture code, never by the bytes' content.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ReadRoute {
    NativeCapture,
    ExplicitImport,
}

/// One read of a source as the capture code made it, before bytes already
/// stored are trimmed and before its chain is chosen. A parsed payload cannot
/// create one; a step without one says nothing about how it was read.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SourceRead {
    pub version: u32,
    pub route: ReadRoute,
    pub source: SourceSelector,
    pub range: RawRange,
    pub hash: polylogue_model::BlobHash,
    pub observed_at: polylogue_model::Timestamp,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_state: Option<SourceFileState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_total: Option<u64>,
    /// The body's content-defined chunks, in order, when it is stored as
    /// chunks; empty when it is one blob.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub chunks: Vec<crate::Chunk>,
}
impl SourceRead {
    pub const VERSION: u32 = 1;

    pub fn validate_for(&self, input: &crate::InputKey) -> Result<()> {
        let inconsistent =
            || StoreError::internal("capture read does not match its observed state or input");
        if self.version != Self::VERSION || self.source.origin != input.format {
            return Err(inconsistent());
        }
        self.range.length()?;
        let Some(file_state) = &self.file_state else {
            return if self.raw_total.is_none() {
                Ok(())
            } else {
                Err(inconsistent())
            };
        };
        file_state.validate()?;
        let stream = file_state.stream();
        let window = file_state.window();
        if stream.source != self.source
            || stream.input.id != input.id
            || stream.input.format != input.format
            || self.range.start < window.start
            || self.range.end > window.end
            || self
                .raw_total
                .is_some_and(|end| end != window.end || end != self.range.end)
            || matches!(file_state,
                SourceFileState::File { stream: RawStream { role: RawStreamRole::ProviderBytes, .. }, observed, .. }
                if self.raw_total.is_some_and(|end| end != observed.size))
        {
            return Err(inconsistent());
        }
        Ok(())
    }
}

/// The declared input format and exact native location. Display paths and
/// host labels cannot identify a filesystem observation.
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(deny_unknown_fields)]
pub struct SourceSelector {
    pub origin: String,
    pub machine: String,
    pub path_bytes: Vec<u8>,
}

/// Ready means the source's identity is known: one stored input observed at
/// the location, with a commit position.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum SourceStatus {
    Ready,
    #[default]
    MissingEvidence,
}

/// Original decoded source interval physically acquired, before overlap trim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RawRange {
    pub start: u64,
    pub end: u64,
}
impl RawRange {
    pub fn length(self) -> Result<u64> {
        self.end
            .checked_sub(self.start)
            .or_internal("reversed captured source range")
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ConfirmedSource {
    pub input: String,
    pub observation: crate::input_rows::ObservationRow,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SourceSnapshot {
    pub status: SourceStatus,
    pub confirmed: Option<ConfirmedSource>,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RawStream {
    pub source: SourceSelector,
    #[serde(with = "input")]
    #[schemars(with = "input::Identity")]
    pub input: InputKey,
    pub role: RawStreamRole,
}

impl PartialEq for RawStream {
    fn eq(&self, other: &Self) -> bool {
        self.source == other.source
            && self.input.id == other.input.id
            && self.input.format == other.input.format
            && self.role == other.role
    }
}
impl Eq for RawStream {}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "role", rename_all = "snake_case")]
pub enum RawStreamRole {
    ProviderBytes,
    DecodedMember {
        codec: String,
        member_index: u64,
        path_bytes: Vec<u8>,
    },
    DatabaseDump,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FileTime {
    pub seconds: i64,
    pub nanos: u32,
}

/// Read from the opened provider FD before I/O, then checked against that FD
/// and its current path after acquisition. Encoded scratch-file metadata is not
/// provider identity. Missing or changed evidence yields no generation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FileSnapshot {
    pub device: u64,
    pub inode: u64,
    pub size: u64,
    pub modified: FileTime,
    pub changed: FileTime,
}

/// A random name for one read transaction on a tool database, chosen while
/// that transaction is open. It only tells reads apart: it is not the
/// database's revision or order. Every transaction, after a restart too, gets
/// a new one.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DatabaseSnapshotToken {
    pub nonce: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SourceFileState {
    File {
        stream: RawStream,
        observed: FileSnapshot,
        window: RawRange,
    },
    Database {
        stream: RawStream,
        snapshot: DatabaseSnapshotToken,
        window: RawRange,
    },
}

impl SourceFileState {
    pub fn stream(&self) -> &RawStream {
        match self {
            Self::File { stream, .. } | Self::Database { stream, .. } => stream,
        }
    }
    pub fn window(&self) -> RawRange {
        match self {
            Self::File { window, .. } | Self::Database { window, .. } => *window,
        }
    }
    pub fn validate(&self) -> Result<()> {
        let stream = self.stream();
        self.window().length()?;
        if stream.source.origin != stream.input.format
            || stream.input.id.is_empty()
            || stream.source.machine.is_empty()
            || stream.source.path_bytes.is_empty()
        {
            return Err(StoreError::internal(
                "byte cursor stream identity is incomplete",
            ));
        }
        match self {
            Self::File {
                observed, stream, ..
            } => {
                if observed.modified.nanos >= 1_000_000_000
                    || observed.changed.nanos >= 1_000_000_000
                {
                    return Err(StoreError::internal(
                        "provider file time has invalid nanoseconds",
                    ));
                }
                match &stream.role {
                    RawStreamRole::ProviderBytes if self.window().end <= observed.size => {}
                    RawStreamRole::DecodedMember { codec, .. } if !codec.is_empty() => {}
                    _ => {
                        return Err(StoreError::internal(
                            "observed file state has an incompatible stream window or role",
                        ));
                    }
                }
            }
            Self::Database {
                snapshot, stream, ..
            } => {
                if uuid::Uuid::parse_str(&snapshot.nonce)
                    .ok()
                    .is_none_or(|id| id.is_nil())
                {
                    return Err(StoreError::internal("consistent-read nonce is missing"));
                }
                match &stream.role {
                    RawStreamRole::DatabaseDump => {}
                    _ => {
                        return Err(StoreError::internal(
                            "observed database state has an incompatible stream role",
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}
