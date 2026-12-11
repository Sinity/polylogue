//! Immutable queries and the bindings of their executions.

use crate::bundle::{
    TextFragmentError, TextFragmentRange, TextSourceVersion, TextSpanOrigin,
    fragments::seek::SourceSpanSeek,
};
use crate::{ReadPosition, Timestamp, authorship::Authorship};
use query_language::{
    ast::Query,
    catalog::{OutputSchema, OutputSource},
    cursor::CursorContext,
    identity::QueryId,
    time::ClockWire,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Semantic source declaration captured with a query.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SourceOutput {
    pub source: OutputSource,
    pub schema: OutputSchema,
}
impl SourceOutput {
    pub fn catalog_output(&self) -> query_language::catalog::SourceOutput {
        query_language::catalog::SourceOutput {
            source: self.source.clone(),
            schema: self.schema.clone(),
        }
    }
}

/// Semantic identity excludes display names and the clock of an execution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QueryObject {
    pub id: QueryId,
    pub normal_form: serde_json::Value,
    pub parameters: BTreeMap<String, String>,
    /// The canonical tree. Its text is formatted from it and parsed again
    /// wherever positions in it are needed; its own spans are never read.
    pub query: Query,
    pub source_outputs: Vec<SourceOutput>,
    pub definitions: Vec<SavedQueryDefinition>,
    pub dependencies: Vec<QueryId>,
    pub edges: Vec<QueryEdge>,
}

/// The complete semantic body of a dependency, addressed by its own hash.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SavedQueryDefinition {
    pub query_id: QueryId,
    pub normal_form: serde_json::Value,
    pub parameters: BTreeMap<String, String>,
    /// The canonical tree, as in [`QueryObject::query`].
    pub query: Query,
    pub source_outputs: Vec<SourceOutput>,
}

/// A saved definition as it was bound, including its actual syntax.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FrozenDefinition {
    pub name: String,
    pub root: String,
    pub revision: String,
    pub query_id: QueryId,
    pub ast: Query,
}

/// Repository paths and recorded repository identities captured for this execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HereScope {
    pub paths: Vec<String>,
    pub repo_roots: Vec<String>,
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

/// Rebinding uses these captured inputs, never current names or the wall clock.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RerunBinding {
    pub bound_ast: Query,
    pub source_outputs: Vec<SourceOutput>,
    pub definitions: Vec<FrozenDefinition>,
    pub context: CursorContext<ClockWire>,
    pub access_fingerprint: Option<String>,
    pub original_text: String,
}

impl PartialEq for RerunBinding {
    fn eq(&self, other: &Self) -> bool {
        self.bound_ast == other.bound_ast
            && self.source_outputs == other.source_outputs
            && self.definitions == other.definitions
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

/// Complete accepted inputs retained before an execution exposes continuation calls.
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
        #[serde(default, skip_serializing_if = "Option::is_none")]
        direct_source: Option<Box<ReadSpanBinding>>,
    },
}

/// An exact object read has no semantic query or invented query identity.
/// Serialized fields record inputs; only a current pinned Reader derives them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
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
            crate::Reference::Request(id) => !id.is_empty(),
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
        let ExecutionPresentation::Read {
            direct_source: None,
            ..
        } = &self.presentation
        else {
            return Err(ExecutionBindingError::ObjectTarget);
        };
        validate_presentation(&self.presentation, Some(&self.reference))
    }
    pub fn hash(&self) -> Result<crate::BlobHash, serde_json::Error> {
        metadata_hash("polylogue-object-execution-binding-v1", self)
    }
}

/// One actual selected span source, never a native/fragment fallback on replay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ReadSpanBinding {
    Native {
        span: NormalizedReadSpan,
    },
    Fragments {
        origin: TextSpanOrigin,
        version: TextSourceVersion,
        /// Digest of the actual indexed stored-grain metadata, not permissions.
        membership: crate::BlobHash,
    },
}
impl ReadSpanBinding {
    pub fn origin(&self) -> &TextSpanOrigin {
        match self {
            Self::Native { span } => &span.origin,
            Self::Fragments { origin, .. } => origin,
        }
    }
    pub fn validate(&self) -> Result<(), TextFragmentError> {
        match self {
            Self::Native { span } => span.validate(),
            Self::Fragments {
                origin, version, ..
            } => version.validate_container(span_container(origin)?),
        }
    }
}

/// Span coordinates the resolver produced, stored with the run that read
/// them. The source identity is metadata, never a claim that all source
/// text was read.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NormalizedReadSpan {
    pub origin: TextSpanOrigin,
    pub version: TextSourceVersion,
    pub seek: SourceSpanSeek,
}
impl NormalizedReadSpan {
    pub fn new(
        origin: TextSpanOrigin,
        version: TextSourceVersion,
        seek: SourceSpanSeek,
    ) -> Result<Self, TextFragmentError> {
        let value = Self {
            origin,
            version,
            seek,
        };
        value.validate()?;
        Ok(value)
    }
    /// Global UTF-8 bounds only. The unavailable remainder stays unknown.
    pub fn coverage(&self) -> TextFragmentRange {
        TextFragmentRange {
            start: self.origin.start,
            end: self.origin.end,
            total_bytes: None,
        }
    }
    /// Metadata checks only. The authenticated Reader validates current grant,
    /// source version/content and the indexed field/UTF-8 boundary mapping.
    pub fn validate(&self) -> Result<(), TextFragmentError> {
        let container = span_container(&self.origin)?;
        self.version.validate_container(container)?;
        self.seek.validate(container, &self.coverage())
    }
}

fn span_container(origin: &TextSpanOrigin) -> Result<&crate::Reference, TextFragmentError> {
    let crate::Reference::Span {
        container,
        unit,
        start,
        end,
    } = &origin.reference
    else {
        return Err(TextFragmentError::Origin);
    };
    if crate::Reference::parse(&origin.reference.to_string())
        .ok()
        .as_ref()
        != Some(&origin.reference)
        || origin.start > origin.end
        || matches!(unit, crate::SpanUnit::Bytes) && (*start != origin.start || *end != origin.end)
    {
        return Err(TextFragmentError::Origin);
    }
    Ok(container)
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FixedReadPopulation {
    pub identity: QueryId,
    pub references: Vec<crate::Reference>,
}

impl RunBinding {
    pub fn original(&self) -> Option<&ExecutionBinding> {
        match self {
            Self::Original { execution } => Some(execution),
            Self::OriginalObject { .. } | Self::FixedRead { .. } => None,
        }
    }
    #[cfg(any(test, feature = "fixture"))]
    pub fn original_mut(&mut self) -> Option<&mut ExecutionBinding> {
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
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
    #[error(transparent)]
    Span(#[from] TextFragmentError),
    #[error("paged reading requires its resolved logical budget; streaming has none")]
    PageBudget,
    #[error("span-source metadata differs from the accepted direct presentation")]
    SpanTarget,
}
impl ExecutionBinding {
    /// Shape only. A serialized binding alone grants nothing.
    pub fn validate_presentation(&self) -> Result<(), ExecutionBindingError> {
        validate_presentation(
            &self.presentation,
            self.query_options
                .references
                .as_deref()
                .and_then(|references| match references {
                    [reference] => Some(reference),
                    _ => None,
                }),
        )
    }
    /// Stable identity across JSON map insertion orders and feature unions.
    pub fn hash(&self) -> Result<crate::BlobHash, serde_json::Error> {
        metadata_hash("polylogue-execution-binding-v1", self)
    }
}
fn validate_presentation(
    presentation: &ExecutionPresentation,
    reference: Option<&crate::Reference>,
) -> Result<(), ExecutionBindingError> {
    if let ExecutionPresentation::Read {
        options,
        delivery,
        page_budget,
        direct_source,
        ..
    } = presentation
    {
        options.validate()?;
        if matches!(delivery, crate::read::ReadDelivery::Page) != page_budget.is_some() {
            return Err(ExecutionBindingError::PageBudget);
        }
        if let Some(source) = direct_source {
            source.validate()?;
            if reference != Some(&source.origin().reference) {
                return Err(ExecutionBindingError::SpanTarget);
            }
        }
    }
    Ok(())
}
fn metadata_hash(tag: &str, value: &impl Serialize) -> Result<crate::BlobHash, serde_json::Error> {
    canonical_json::canonical_hash(tag, value)
        .map(|hash| crate::BlobHash(*hash.as_bytes()))
        .map_err(serde::ser::Error::custom)
}

/// Composition is recorded in semantic query coordinates, not mutable names.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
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
