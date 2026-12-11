//! Stored provider text that is not a conversation turn.
use crate::{Block, DocumentId, Json, Timestamp};
use serde::{Deserialize, Serialize};

stored_names! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum DocumentPurpose {
        Instruction => "instruction",
        Context => "context",
        Memory => "memory",
        Transcript => "transcript",
    }
}

stored_names! {
    /// A purpose, project creator or upload does not by itself establish a writer.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub enum DocumentAuthorship {
        #[default]
        Unknown => "unknown",
        Human => "human",
        Model => "model",
        Harness => "harness",
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Document {
    pub id: DocumentId,
    pub purpose: DocumentPurpose,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// The provider's time for the source record, not an inferred writing time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_time: Option<Timestamp>,
    #[serde(default = "crate::time::unknown_quality")]
    pub source_time_quality: crate::TimeQuality,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_time_precision: Option<crate::Precision>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_time_until: Option<Timestamp>,
    /// The provider's explicit sequence for this document's content stream.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_sequence: Option<u64>,
    /// A provider's reported revision for the observed projection, when it
    /// can be used for ordering but does not establish a content cursor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_revision: Option<u64>,
    #[serde(default)]
    pub authorship: DocumentAuthorship,
    pub blocks: Vec<Block>,
    /// Source descriptors. Projected text is held only in blocks.
    #[serde(default, skip_serializing_if = "Json::is_null")]
    pub metadata: Json,
}

source_time!(
    Document,
    source_time,
    source_time_quality,
    source_time_precision,
    source_time_until
);

impl Document {
    pub fn new(id: DocumentId, purpose: DocumentPurpose) -> Self {
        Self {
            id,
            purpose,
            title: None,
            source_time: None,
            source_time_quality: crate::TimeQuality::Unknown,
            source_time_precision: None,
            source_time_until: None,
            source_sequence: None,
            source_revision: None,
            authorship: DocumentAuthorship::Unknown,
            blocks: Vec::new(),
            metadata: Json::Null,
        }
    }
}
