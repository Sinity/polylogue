//! Transfer units for the same selected, projected reading. Directory and file
//! destinations belong to the client and never cross this boundary.
use super::{Format, ReadDocument, ReadPart};
use crate::bundle::{Record, SelectionProof};
use serde::{Deserialize, Serialize};

/// Paging and streaming share selection and view; only transfer changes.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum ReadDelivery {
    #[default]
    Page,
    Stream,
    /// A stream a directory bundle is written from: it also carries the
    /// bytes of the present attachments its records name.
    Bundle,
}
impl ReadDelivery {
    /// Records go out as they are read, with no pages.
    pub fn streams(self) -> bool {
        self != Self::Page
    }
}

/// One page of a reading: its document (header, items and footer) with the
/// output choice and the compact snapshot the page was read at. A stream
/// sends the same header in its `begin` event, the same items in `record`
/// events, and the footer in its `complete` event.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReadPage {
    /// Effective output choice from the original acknowledged execution.
    pub format: Format,
    pub snapshot: ReadPageSnapshot,
    pub document: ReadDocument,
}

/// The compact reading proof and unavailable ranking for a budgeted page.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReadPageSnapshot {
    pub selection: SelectionKey,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution: Option<crate::RunId>,
    pub ran_at: crate::Timestamp,
    pub read_position: crate::ReadPosition,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing: Vec<crate::missing::Missing>,
    /// A semantic ranking that could not run.
    pub incomplete: Vec<String>,
}
impl From<&crate::bundle::ReadSnapshot> for ReadPageSnapshot {
    fn from(snapshot: &crate::bundle::ReadSnapshot) -> Self {
        Self {
            selection: SelectionKey::from(&snapshot.selection),
            execution: snapshot.execution.clone(),
            ran_at: snapshot.ran_at,
            read_position: snapshot.read_position.clone(),
            missing: snapshot.missing.clone(),
            incomplete: snapshot.incomplete.clone(),
        }
    }
}

/// A page commits to a fixed population without repeating it in every frame.
/// The stream header and bundle manifest have the full ordered witness.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SelectionKey {
    Query { query: crate::BlobHash },
    Fixed { identity: crate::BlobHash },
    Empty { query: crate::BlobHash },
}

impl SelectionKey {
    pub fn address(reference: &crate::Reference) -> Result<Self, serde_json::Error> {
        let identity =
            crate::query_objects::FixedReadPopulation::identity(std::slice::from_ref(reference))?;
        Ok(Self::Fixed {
            identity: crate::BlobHash(identity.0),
        })
    }
}

impl From<&SelectionProof> for SelectionKey {
    fn from(proof: &SelectionProof) -> Self {
        match *proof {
            SelectionProof::Query { query } => Self::Query { query },
            SelectionProof::Fixed { identity, .. } => Self::Fixed { identity },
            SelectionProof::Empty { query } => Self::Empty { query },
        }
    }
}

/// Portable source records and presentation-only evidence are explicit kinds.
/// An omission never stands in for an unavailable canonical record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ReadRecord {
    Original {
        record: Box<Record>,
        parts: Vec<ReadPart>,
    },
    Presentation {
        parts: Vec<ReadPart>,
    },
}

impl ReadRecord {
    pub fn record(&self) -> Option<&Record> {
        match self {
            Self::Original { record, .. } => Some(record),
            Self::Presentation { .. } => None,
        }
    }

    pub fn parts(&self) -> &[ReadPart] {
        match self {
            Self::Original { parts, .. } | Self::Presentation { parts, .. } => parts,
        }
    }
}

/// A bounded slice of a declared content-addressed blob. The receiver validates
/// contiguous offsets, declared size and the whole content hash before use.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReadBlobChunk {
    pub hash: crate::BlobHash,
    pub offset: u64,
    /// Standard padded base64, independent of the transport framing.
    pub base64: String,
}
