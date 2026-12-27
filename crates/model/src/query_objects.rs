//! Immutable queries and the bindings of their executions.

use crate::{ReadPosition, Timestamp, authorship::Authorship};
use query_language::{cursor::CursorContext, identity::QueryId, time::ClockWire};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// One stored query. Its identity covers what it means, not the names it was
/// asked with or when it ran. The saved queries it names are stored queries of
/// their own.
#[derive(Debug, Clone, PartialEq)]
pub struct QueryObject {
    pub id: QueryId,
    /// The canonical text, which names saved queries by their identity. It is
    /// the only stored form of the query: running it again reads this text.
    pub text: String,
    pub normal_form: query_language::depth::NormalForm,
    pub parameters: BTreeMap<String, String>,
    pub edges: Vec<QueryEdge>,
}

/// The revision a saved name stood for when a query was bound.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResolvedDefinition {
    pub name: String,
    pub revision: String,
    pub root: String,
    pub query_id: QueryId,
}

/// Repository paths and the keys of the repositories recorded there, captured
/// for this execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HereScope {
    pub paths: Vec<String>,
    pub repositories: Vec<String>,
}

/// Execution choices that remain after semantic references have been bound.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QueryExecutionOptions {
    /// Accepted fixed read population, in order and at its original reference grain.
    /// Absent for a query population; an empty vector selects no records.
    pub references: Option<Vec<crate::Reference>>,
    pub fields: Vec<String>,
    pub self_session: Option<crate::SessionId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub here: Option<HereScope>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seen_marks_of: Option<String>,
    pub embeddings: bool,
    pub why: bool,
    /// The actual provider, model and vector basis required by this execution.
    pub ranking_identity: Option<String>,
}

/// What a run was asked and resolved. Running it again reads the stored query
/// `context.query` names, and never current names or the wall clock.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RerunBinding {
    pub definitions: Vec<ResolvedDefinition>,
    pub context: CursorContext<ClockWire>,
    pub access_fingerprint: Option<String>,
    pub original_text: String,
}

impl PartialEq for RerunBinding {
    fn eq(&self, other: &Self) -> bool {
        self.definitions == other.definitions
            && self.context.query == other.context.query
            && self.context.clock == other.context.clock
            && self.context.resolved_times == other.context.resolved_times
            && self.context.random_seed == other.context.random_seed
            && self.context.read_positions == other.context.read_positions
            && self.context.versions == other.context.versions
            && self.access_fingerprint == other.access_fingerprint
            && self.original_text == other.original_text
    }
}

/// Complete accepted inputs, kept before an execution exposes continuation calls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExecutionBinding {
    pub replay: RerunBinding,
    pub query_options: QueryExecutionOptions,
    pub presentation: ExecutionPresentation,
    /// Original trusted envelope without credentials; provenance grants no authority.
    /// Internal calls may have none. Replay uses current operation validation.
    pub accepted_request: Option<serde_json::Value>,
}

/// Selected source facts are read under the authenticated snapshot, not copied here.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ExecutionPresentation {
    Query,
    Read {
        options: Box<crate::read::ReadOptions>,
        delivery: crate::read::ReadDelivery,
        format: crate::read::Format,
        /// Logical limits before reserving this response's envelope bytes.
        page_budget: Option<crate::read::PageBudget>,
    },
}

/// An exact object read has no semantic query or invented query identity.
/// Serialized fields record inputs; only a current pinned Reader derives them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObjectExecutionBinding {
    pub reference: crate::Reference,
    pub content_hash: crate::BlobHash,
    pub access_fingerprint: Option<String>,
    pub versions: BTreeMap<String, String>,
    pub presentation: ExecutionPresentation,
    pub accepted_request: Option<serde_json::Value>,
}
impl ObjectExecutionBinding {
    pub fn validate(&self) -> Result<(), ExecutionBindingError> {
        let target = match &self.reference {
            crate::Reference::Request(id) => {
                !id.is_empty() && matches!(&self.presentation, ExecutionPresentation::Read { .. })
            }
            crate::Reference::Alternate { revision, .. } => {
                revision.revision.is_some()
                    && matches!(&self.presentation, ExecutionPresentation::Read { .. })
            }
            crate::Reference::Run(_) => matches!(
                &self.presentation,
                ExecutionPresentation::Read { options, .. }
                    if matches!(options.view, crate::read::View::Transcript | crate::read::View::Raw)
            ),
            _ => false,
        };
        if !target {
            return Err(ExecutionBindingError::ObjectTarget);
        }
        validate_presentation(&self.presentation)
    }
    pub fn hash(&self) -> Result<crate::BlobHash, serde_json::Error> {
        metadata_hash("polylogue-object-execution-binding-v1", self)
    }
}

// The query filter uses the same state names as the tagged outcome.
macro_rules! run_outcomes {
    ($($variant:ident $({ $field:ident: $ty:ty })? => $state:literal),+ $(,)?) => {
        #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
        #[serde(tag = "state", deny_unknown_fields)]
        pub enum RunOutcome {
            $(#[serde(rename = $state)] $variant $({ $field: $ty })?),+
        }

        impl RunOutcome {
            /// The state names accepted by a `runs` outcome filter.
            pub const STATES: &'static [&'static str] = &[$($state),+];
        }
    };
}

run_outcomes! {
    Ok => "ok",
    Error { kind: String } => "error",
}

/// One accepted execution. Authorship is computed at the daemon boundary.
///
/// `binding_hash` and `record_hash` cover the record as it was accepted. A run
/// from before queries were stored as text was hashed with its syntax tree, so
/// its hashes are read from their columns and never computed again.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QueryRun {
    pub id: crate::RunId,
    pub query_id: Option<QueryId>,
    pub at: Timestamp,
    pub read_position: ReadPosition,
    pub machine: String,
    pub authorship: Authorship,
    pub binding: RunBinding,
}

/// The inputs an execution ran with.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum RunBinding {
    /// An ordered population accepted for finite reading without a query.
    FixedRead {
        population: FixedReadPopulation,
    },
    OriginalObject {
        execution: Box<ObjectExecutionBinding>,
    },
    Original {
        execution: Box<ExecutionBinding>,
    },
}
/// The displayed identity of the accepted selection and its ordered exact targets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FixedReadPopulation {
    pub identity: QueryId,
    pub references: Vec<crate::Reference>,
}

impl FixedReadPopulation {
    /// Commit to each ordered occurrence, including repeats.
    pub fn identity(references: &[crate::Reference]) -> Result<QueryId, serde_json::Error> {
        let mut digest = blake3::Hasher::new();
        digest.update(b"polylogue.fixed-read.occurrences\0");
        serde_json::to_writer(&mut digest, references)?;
        Ok(QueryId(*digest.finalize().as_bytes()))
    }
}

impl RunBinding {
    pub fn original(&self) -> Option<&ExecutionBinding> {
        match self {
            Self::Original { execution } => Some(execution),
            Self::OriginalObject { .. } | Self::FixedRead { .. } => None,
        }
    }
    /// Stable action identity belongs to the original execution, not the page.
    pub fn binding_hash(&self) -> Result<crate::BlobHash, serde_json::Error> {
        match self {
            Self::Original { execution } => execution.hash(),
            Self::OriginalObject { execution } => execution.hash(),
            Self::FixedRead { population } => metadata_hash("polylogue-fixed-read-v1", population),
        }
    }
}
impl QueryRun {
    pub fn binding_hash(&self) -> Result<crate::BlobHash, serde_json::Error> {
        self.binding.binding_hash()
    }
    /// Hash of this invocation, including its position and request.
    pub fn record_hash(&self) -> Result<crate::BlobHash, serde_json::Error> {
        metadata_hash("polylogue-query-run-begin-v1", self)
    }
}

/// Completion never replaces the immutable execution inputs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QueryRunOutcome {
    pub run: crate::RunId,
    pub binding_hash: crate::BlobHash,
    pub run_hash: crate::BlobHash,
    pub at: Timestamp,
    pub outcome: RunOutcome,
    pub count: Option<u64>,
    pub exact: bool,
    /// Observed page result; this does not certify receipt by the client.
    pub next: Option<crate::read::ReadyCall>,
}

/// The original beginning and any recorded completion of one execution.
/// An absent completion is pending, not an empty successful result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecordedRun {
    pub run: QueryRun,
    pub outcome: Option<QueryRunOutcome>,
}

#[derive(Debug, thiserror::Error)]
pub enum ExecutionBindingError {
    #[error("exact object execution requires a request read or a transcript/raw run read")]
    ObjectTarget,
    #[error(transparent)]
    Read(#[from] crate::read::ReadError),
    #[error("paged reading requires its resolved logical budget; streaming has none")]
    PageBudget,
}
impl ExecutionBinding {
    /// Shape only. A serialized binding alone grants nothing.
    pub fn validate_presentation(&self) -> Result<(), ExecutionBindingError> {
        validate_presentation(&self.presentation)
    }
    /// Stable identity across JSON map insertion orders and feature unions.
    pub fn hash(&self) -> Result<crate::BlobHash, serde_json::Error> {
        metadata_hash("polylogue-execution-binding-v1", self)
    }
}
fn validate_presentation(
    presentation: &ExecutionPresentation,
) -> Result<(), ExecutionBindingError> {
    if let ExecutionPresentation::Read {
        options,
        delivery,
        page_budget,
        ..
    } = presentation
    {
        options.validate()?;
        if matches!(delivery, crate::read::ReadDelivery::Page) != page_budget.is_some() {
            return Err(ExecutionBindingError::PageBudget);
        }
    }
    Ok(())
}
fn metadata_hash(tag: &str, value: &impl Serialize) -> Result<crate::BlobHash, serde_json::Error> {
    canonical_json::canonical_hash(tag, value)
        .map(|hash| crate::BlobHash(*hash.as_bytes()))
        .map_err(serde::ser::Error::custom)
}

stored_names! {
    /// Why a record of an earlier form could not be brought to this one. Its
    /// original bytes are kept.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Unreadable {
        /// The record is damaged or of a form no release wrote.
        Damaged => "damaged",
        /// The query names something that is gone, so it has no text now.
        NoText => "no_text",
        /// The declarations changed, so its text is another query now.
        OtherMeaning => "other_meaning",
    }
}

impl std::fmt::Display for Unreadable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Damaged => "its record is damaged",
            Self::NoText => "it uses a unit or field that no longer exists",
            Self::OtherMeaning => "its text means something else in this version",
        })
    }
}

/// Composition is recorded in semantic query coordinates, not mutable names.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "how", rename_all = "snake_case", deny_unknown_fields)]
pub enum QueryEdge {
    Saved { query: QueryId },
    Result { result: String },
    Combine { query: QueryId },
    In { query: QueryId },
}

stored_names! {
    /// How a query uses what an edge names: the `how` of a [`QueryEdge`].
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum QueryEdgeKind {
        Saved => "saved",
        Result => "result",
        Combine => "combine",
        In => "in",
    }
}

impl QueryEdge {
    pub fn kind(&self) -> QueryEdgeKind {
        match self {
            Self::Saved { .. } => QueryEdgeKind::Saved,
            Self::Result { .. } => QueryEdgeKind::Result,
            Self::Combine { .. } => QueryEdgeKind::Combine,
            Self::In { .. } => QueryEdgeKind::In,
        }
    }
}

#[cfg(test)]
mod tests;
