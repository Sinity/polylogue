//! Store/service-prepared facts. Rendering does not resolve parents, fetch
//! blobs, read grants or choose archive rows.
use super::{
    AnnotationMark, Card, DelegationCard, EditView, IndicatorKind, PresentationMap, RawRecord,
    ReadError, ReadyCall, Source, SourceBlock, ValueState,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum BranchState {
    Active,
    Abandoned {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        n: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        total: Option<u64>,
    },
    Unknown {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        versions: Option<u64>,
    },
}
impl Default for BranchState {
    fn default() -> Self {
        Self::Unknown { versions: None }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PreparedIndicator {
    pub source: Source,
    pub kind: IndicatorKind,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expand: Option<ReadyCall>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ToolPair {
    /// Emit once at this selected position; the service resolves a call's row
    /// by ID even when it is outside the current page.
    pub emit_at: String,
    pub call: SourceBlock,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<SourceBlock>,
    #[serde(default)]
    pub running: bool,
    #[serde(default)]
    pub duration_ms: ValueState<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_line: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub child: Option<DelegationCard>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edit: Option<EditView>,
    /// Set when the result's output was read from its file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_file: Option<super::OutputFileRead>,
}
impl ToolPair {
    pub fn validate(&self) -> Result<(), ReadError> {
        if !matches!(self.call.block, crate::Block::ToolCall { .. })
            || self
                .result
                .as_ref()
                .is_some_and(|result| !matches!(result.block, crate::Block::ToolResult { .. }))
        {
            return Err(ReadError::invalid(
                "tool pair needs a call and optional result",
            ));
        }
        if let (
            crate::Block::ToolCall {
                call_id: Some(call),
                ..
            },
            Some(SourceBlock {
                block:
                    crate::Block::ToolResult {
                        call_id: Some(result),
                        ..
                    },
                ..
            }),
        ) = (&self.call.block, &self.result)
            && call != result
        {
            return Err(ReadError::invalid("tool pair call IDs disagree"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ContextState {
    pub selected: bool,
    pub complete: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default)]
    pub evicted: Vec<String>,
    #[serde(default)]
    pub not_recorded: Vec<String>,
}
/// Selection expansion over an indivisible frozen authored request. The
/// service establishes current grants over every fact, effect and native parent
/// before supplying these facts; this value is not a grant or admission proof.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AuthoredSelection {
    pub selected: crate::Reference,
}

/// Evidence is per record/page, never an entire session required to produce
/// the next item. Alternates change layout, not the canonical source record.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LayoutFacts {
    #[serde(default)]
    pub lineage_complete: ValueState<bool>,
    #[serde(default)]
    pub inherited: bool,
    #[serde(default)]
    pub branch: BranchState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<ContextState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authored: Option<AuthoredSelection>,
    /// Current observations keyed by the exact annotation revision.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub registrations: BTreeMap<String, crate::saved_queries::Registration>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub checks: BTreeMap<String, ClaimCheck>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub methods: BTreeMap<String, MethodAssessment>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub rubric_progress: BTreeMap<String, RubricProgress>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub resolutions: BTreeMap<String, ForecastResolution>,
    #[serde(default)]
    pub before: Vec<PreparedIndicator>,
    #[serde(default)]
    pub after: Vec<PreparedIndicator>,
    /// Original ordinal -> prepared relationship. No stream-order pairing.
    #[serde(default)]
    pub tool_pairs: BTreeMap<u64, ToolPair>,
    #[serde(default)]
    pub output_calls: BTreeMap<u64, ReadyCall>,
    #[serde(default)]
    pub annotations: Vec<AnnotationMark>,
    #[serde(default)]
    pub alternates: PresentationMap,
    #[serde(default)]
    pub cards: Vec<Card>,
    #[serde(default)]
    pub raw: Vec<RawRecord>,
    /// Canonical source reference -> original block ordinal -> attachment positions.
    #[serde(default)]
    pub attachments: BTreeMap<String, BTreeMap<u64, Vec<AttachmentFacts>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expand_inherited: Option<ReadyCall>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AttachmentFacts {
    #[serde(default)]
    pub supplied_by: ValueState<String>,
    #[serde(default)]
    pub availability: ValueState<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub link: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub open: Option<Box<ReadyCall>>,
    /// Minted only after a complete granted read hashes to the pinned candidate.
    /// Historical attachment claims do not establish this value or availability.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified_hash: Option<crate::BlobHash>,
    /// The store has resolved access and supplied original content bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inline_bytes: Option<Vec<u8>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum ClaimCheck {
    Unchecked,
    Unknown {
        reason: String,
    },
    Holds,
    Fails {
        rows: Vec<serde_json::Map<String, serde_json::Value>>,
        more: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RubricProgress {
    pub rows: u64,
    pub answered: u64,
    pub remaining: u64,
}

/// Calibration excludes unknown clocks, competing outcomes and observations
/// made at or before the forecast. A partial outcome stays partial.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum ForecastResolution {
    Unresolved,
    Conflicting,
    Undated,
    AlreadyResolved,
    Eligible {
        resolution: crate::Reference,
        at: crate::Timestamp,
        outcome: crate::annotation::values::Outcome,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Applicability {
    Applicable,
    NotApplicable,
    Unassessed,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct MethodAssessment {
    pub state: Applicability,
    pub conditions: BTreeMap<String, ClaimCheck>,
}

impl MethodAssessment {
    pub fn new(conditions: BTreeMap<String, ClaimCheck>) -> Self {
        let state = if conditions
            .values()
            .any(|result| matches!(result, ClaimCheck::Fails { .. }))
        {
            Applicability::NotApplicable
        } else if conditions
            .values()
            .all(|result| matches!(result, ClaimCheck::Holds))
        {
            Applicability::Applicable
        } else {
            Applicability::Unassessed
        };
        Self { state, conditions }
    }
}

impl ClaimCheck {
    pub fn assess(
        expectation: crate::annotation::values::Expectation,
        rows: Vec<serde_json::Map<String, serde_json::Value>>,
        more: bool,
        count: Option<u64>,
        summary: bool,
    ) -> Result<Self, String> {
        use crate::annotation::values::Expectation;
        let holds = match expectation {
            Expectation::Rows(want) => rows.is_empty() != want,
            Expectation::Count(test) => test.holds(&count.ok_or("exact count unavailable")?.into()),
            Expectation::Aggregate(test) => {
                if !summary || more || rows.len() != 1 || rows[0].len() != 1 {
                    return Err("expected one aggregate value".into());
                }
                test.holds(
                    rows[0]
                        .values()
                        .next()
                        .and_then(|v| v.as_number())
                        .ok_or("aggregate is not numeric")?,
                )
            }
        };
        Ok(if holds {
            Self::Holds
        } else {
            Self::Fails { rows, more }
        })
    }
}
