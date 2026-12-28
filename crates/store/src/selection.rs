//! Prepared queries and streaming rows bound to one Reader and access scope.
pub use crate::query::{Param, Program, RowKind};
use crate::{ReadScopeToken, Reader, SqlValue, StoreError};
use polylogue_model::query_objects::ResolvedDefinition;
use polylogue_model::{DocumentId, MessageId, Reference, RevisionReference, SessionId};
use polylogue_model::{query_objects::FixedReadPopulation, read::ReadTarget};
use polylogue_query::catalog::reference_unit;
pub use polylogue_query::plan::Plan;
use polylogue_query::{
    Options, QueryError, Shape,
    ast::{ConditionKind, Unit},
};
use query_language::{
    bind::BoundQuery,
    cursor::{CursorContext, OrderPosition},
    identity::QueryId,
};
use rusqlite::OptionalExtension as _;
use serde_json::Value;

mod execution;
pub use execution::bind_execution;
mod prepare;
pub(crate) use prepare::{ProvisionalQueries, prepare_query_plan_on, saved_result_id, stored_plan};
mod shipped;
pub use shipped::shipped_bindings;

mod keyed;
use std::{collections::BTreeMap, ops::ControlFlow, sync::Arc};

/// The session fields that depend on its responses.
#[cfg(test)]
pub(crate) const SESSION_RESPONSE_FIELDS: &[&str] =
    &["model", "cost", "subagent_cost", "cost_complete"];

/// What is known of a session's page at its provider.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProviderPage {
    Known(String),
    /// Its records state none, and its origin declares none.
    None,
    /// The session's summary has not reached all its records.
    Pending,
}

/// One field of a session's row: its value as a listing shows it (null when
/// unknown) and the unit its column kind gives it (dollars, milliseconds).
#[derive(Debug, Clone, PartialEq)]
pub struct SessionField {
    pub name: String,
    pub value: Value,
    pub unit: Option<&'static str>,
}

impl From<query_language::Error> for StoreError {
    fn from(error: query_language::Error) -> Self {
        Self::Query(QueryError::Language {
            diagnostic: error.to_string(),
            error: Box::new(error),
        })
    }
}

impl StoreError {
    pub(crate) fn selection(code: polylogue_model::Code, message: impl Into<String>) -> Self {
        Self::Selection {
            code,
            message: message.into(),
        }
    }
}

/// Provider work is injected; preparing or visiting never selects a provider.
pub type NearFn<'a> = dyn Fn(&str) -> Result<Arc<crate::vectors::Similarity>, StoreError> + 'a;

pub struct PreparedSelection<'read> {
    reader: usize,
    visiting: std::cell::Cell<bool>,
    pinned: std::marker::PhantomData<&'read ()>,
    plan: Plan,
    program: Program,
    scope: ReadScopeToken,
    context: CursorContext,
    options: Options,
    execution_options: polylogue_model::query_objects::QueryExecutionOptions,
}
impl PreparedSelection<'_> {
    pub fn query_objects(
        &self,
    ) -> Result<Vec<polylogue_model::query_objects::QueryObject>, StoreError> {
        Ok(self.plan.query_objects()?)
    }
    pub fn plan(&self) -> &Plan {
        &self.plan
    }
    pub fn query_id(&self) -> QueryId {
        self.plan.query_id()
    }
    pub fn bound_query(&self) -> &BoundQuery {
        self.plan.bound_query()
    }
    /// Resolve the ranking before reading metadata and records.
    pub fn ranking(
        &mut self,
        reader: &Reader<'_>,
        near: Option<&NearFn<'_>>,
    ) -> Result<(), StoreError> {
        self.program.ranking(reader, near)
    }

    /// Transfer the executable root and what its context read to a paged listing.
    pub fn into_execution(self) -> (Plan, Program, CursorContext) {
        (self.plan, self.program, self.context)
    }

    pub fn program(&self) -> &Program {
        &self.program
    }
    pub fn definitions(&self) -> &[ResolvedDefinition] {
        self.plan.definitions()
    }
    pub fn cursor_context(&self) -> &CursorContext {
        &self.context
    }
    pub fn scope_token(&self) -> ReadScopeToken {
        self.scope.clone()
    }

    /// The selection is read by the reader, and in the access scope, that
    /// prepared it, and that scope still holds.
    fn check_owner(&self, reader: &Reader<'_>) -> Result<(), StoreError> {
        check_selection_owner(self.reader, &self.scope, reader)
    }
}
/// A population already chosen by the caller. It cannot execute a query.
pub struct FixedSelection<'read> {
    reader: usize,
    pinned: std::marker::PhantomData<&'read ()>,
    scope: ReadScopeToken,
    query_id: QueryId,
    saved_definition: Option<Box<ResolvedDefinition>>,
    clock: query_language::time::Clock,
    targets: Vec<ReadTarget>,
}

/// An address opens a single source, even when it spans many query rows.
pub enum ReadInput<'read> {
    Address(FixedSelection<'read>),
    Query(Box<PreparedSelection<'read>>),
}

impl FixedSelection<'_> {
    pub fn direct_target(&self) -> Option<&ReadTarget> {
        match self.targets.as_slice() {
            [target] => Some(target),
            _ => None,
        }
    }

    pub fn population(&self) -> FixedReadPopulation {
        FixedReadPopulation {
            identity: self.query_id,
            references: self.targets.iter().map(ReadTarget::reference).collect(),
        }
    }

    pub fn query_id(&self) -> QueryId {
        self.query_id
    }

    pub fn saved_definition(&self) -> Option<&ResolvedDefinition> {
        self.saved_definition.as_deref()
    }

    pub fn clock(&self) -> &query_language::time::Clock {
        &self.clock
    }

    fn check_owner(&self, reader: &Reader<'_>) -> Result<(), StoreError> {
        check_selection_owner(self.reader, &self.scope, reader)
    }
}

fn check_selection_owner(
    owner: usize,
    scope: &ReadScopeToken,
    reader: &Reader<'_>,
) -> Result<(), StoreError> {
    scope.check()?;
    if owner != std::ptr::from_ref(reader).cast::<()>() as usize
        || !scope.same(&reader.scope_token())
    {
        return Err(StoreError::selection(
            polylogue_model::Code::ScopeChanged,
            "selection belongs to another reader or access scope",
        ));
    }
    Ok(())
}

enum Cells {
    Read,
    Targets,
    Capture,
}

#[derive(Debug, Clone)]
pub struct SelectionRow {
    pub hit: Option<Reference>,
    pub target: Option<ReadTarget>,
    pub values: Value,
    pub position: OrderPosition,
    pub identity: Option<RowIdentity>,
    pub aggregates: BTreeMap<String, Option<f64>>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RowIdentity {
    Entity { unit: Unit, key: Vec<Value> },
    Group { keys: BTreeMap<String, Value> },
    Summary,
    Distinct { values: BTreeMap<String, Value> },
}
impl RowIdentity {
    fn from_row(program: &Program, row: &Value) -> Option<Self> {
        // Each slot's value under the output name it holds.
        let named = |columns: &[String]| -> BTreeMap<String, Value> {
            columns
                .iter()
                .map(|column| {
                    (
                        program
                            .column_slots
                            .iter()
                            .find_map(|(name, slot)| (slot == column).then(|| name.clone()))
                            .unwrap_or_else(|| column.clone()),
                        row[column].clone(),
                    )
                })
                .collect()
        };
        Some(match &program.row_kind {
            RowKind::UnitRows { unit, columns } => Self::Entity {
                unit: *unit,
                key: columns.iter().map(|column| row[column].clone()).collect(),
            },
            RowKind::Group { columns } => Self::Group {
                keys: named(columns),
            },
            RowKind::Summary => Self::Summary,
            RowKind::Distinct { columns } if !program.ranked => Self::Distinct {
                values: named(columns),
            },
            _ => return None,
        })
    }
}

/// The cursor version naming the price catalog a reading priced under.
pub const PRICES_VERSION: &str = "prices";

impl Reader<'_> {
    /// The ID of the saved result that `name`, an ID or a name, means now.
    pub fn saved_result_id(&self, name: &str) -> crate::Result<String> {
        prepare::saved_result_id(self.conn()?, name)
    }

    /// Bind a query at its declared grain using this Reader's immutable definitions.
    /// Execution options and the captured clock stay outside the query's identity.
    pub fn prepare_query_plan(&self, text: &str, options: &Options) -> Result<Plan, StoreError> {
        let conn = self.conn()?;
        let plan = prepare_query_plan_on(conn, conn, text, &options.origins, None);
        self.conn()?;
        self.with_columns(plan?, options)
    }
    /// `plan` with the asked fields among the columns `options` names.
    fn with_columns(&self, plan: Plan, options: &Options) -> Result<Plan, StoreError> {
        let columns =
            crate::annotations::fields::named_in(self.conn()?, &options.fields.join(" "))?;
        Ok(plan.with_columns(columns)?)
    }
    /// A query always runs at the stated grain, including atomic ranges.
    pub fn prepare_query_selection<'read>(
        &'read self,
        text: &str,
        options: &Options,
    ) -> crate::Result<PreparedSelection<'read>> {
        let plan = self.prepare_query_plan(text, options)?;
        self.prepare_plan_selection(plan, options)
    }

    /// Prepare a new question or an authenticated replay on this reader.
    pub fn prepare_plan_selection<'read>(
        &'read self,
        plan: Plan,
        options: &Options,
    ) -> crate::Result<PreparedSelection<'read>> {
        // Resolve once, before lowering. The SQL and authenticated continuation
        // must agree even when the caller supplied no seed.
        let mut options = options.clone();
        let seed = *options
            .random_seed
            .get_or_insert_with(|| uuid::Uuid::now_v7().as_u128() as u64);
        self.with_clock(&options.clock, || {
            let program = self.lower_plan(&plan, &options)?;
            self.validate_selection(&program)?;
            self.finish_selection(plan, program, &options, seed)
        })
    }

    /// Resolve an implicit address before query lowering. Explicit unit
    /// conditions, pipelines and saved definitions retain query semantics.
    pub fn prepare_read<'read>(
        &'read self,
        text: &str,
        named: Option<&Reference>,
        options: &Options,
    ) -> crate::Result<ReadInput<'read>> {
        // A named result already has a literal source and optional row
        // offset. Leave a textual query's quoting and transforms intact.
        if matches!(named, Some(Reference::Result { .. })) {
            return self
                .prepare_query_selection(text, options)
                .map(|query| ReadInput::Query(Box::new(query)));
        }
        match named.cloned().or_else(|| Reference::parse(text).ok()) {
            Some(Reference::Run(_)) => {
                return self
                    .prepare_query_selection(text, options)
                    .map(|query| ReadInput::Query(Box::new(query)));
            }
            Some(reference) if reference_unit(&reference).is_some() => {
                return self
                    .address(reference, &options.clock)
                    .map(ReadInput::Address);
            }
            _ => {}
        }
        let conn = self.conn()?;
        let (syntax, bindings) =
            prepare::named_definitions(conn, conn, text, &options.origins, None)?;
        self.conn()?;
        if let Some(reference) = direct_reference(&syntax)? {
            return self
                .address(reference, &options.clock)
                .map(ReadInput::Address);
        }
        let plan = polylogue_query::plan::prepare_parsed(text, syntax, &bindings)?;
        self.prepare_plan_selection(self.with_columns(plan, options)?, options)
            .map(|query| ReadInput::Query(Box::new(query)))
    }

    pub fn address<'read>(
        &'read self,
        reference: Reference,
        clock: &query_language::time::Clock,
    ) -> crate::Result<FixedSelection<'read>> {
        let target = self.bind_direct_reference(reference)?;
        let reference = target.reference();
        let mut params = Vec::new();
        let unit = reference_unit(&reference)
            .ok_or_else(|| StoreError::internal("read target has no native unit"))?;
        let members = membership(unit, &reference, &mut params)?;
        if let Some(members) = members
            && !self
                .query(&format!("SELECT 1 FROM ({members}) LIMIT 1"), &params)?
                .is_empty()
        {
            let single = std::slice::from_ref(&reference);
            return self.bound_targets(
                vec![target],
                FixedReadPopulation::identity(single)?,
                None,
                clock,
            );
        }
        Err(StoreError::selection(
            polylogue_model::Code::NotFound,
            "referenced source is unavailable",
        ))
    }

    /// Bind accepted references to this reader without building a SQL
    /// selection. The plan supplies only the reading's question and identity.
    pub fn prepare_fixed_selection<'read>(
        &'read self,
        text: &str,
        references: &[Reference],
        options: &Options,
        accepted: Option<&polylogue_model::query_objects::RerunBinding>,
    ) -> Result<FixedSelection<'read>, StoreError> {
        if !references.is_empty() {
            return self.prepare_bound_population(references, &options.clock);
        }
        let (query_id, saved_definition) = match accepted {
            Some(accepted) => {
                let asked = polylogue_query::parse(&accepted.original_text).ok();
                let definition = asked
                    .as_ref()
                    .and_then(polylogue_query::plan::whole_saved_name)
                    .and_then(|name| accepted.definitions.iter().find(|d| d.name == name))
                    .cloned();
                (accepted.context.query, definition)
            }
            None => {
                let question = self.prepare_query_plan(text, options)?;
                let definition = question.saved_source().and_then(|name| {
                    question
                        .definitions()
                        .iter()
                        .find(|definition| definition.name == name)
                });
                (question.query_id(), definition.cloned())
            }
        };
        self.bound_targets(Vec::new(), query_id, saved_definition, &options.clock)
    }

    /// The query the run `binding` ran, as it asked it, with the columns
    /// `options` names. Only a run accepted under this build's declarations
    /// continues.
    pub fn rerun(
        &self,
        binding: &polylogue_model::query_objects::RerunBinding,
        options: &Options,
    ) -> Result<Plan, StoreError> {
        polylogue_query::plan::check_declarations(binding)?;
        let conn = self.conn()?;
        let id = binding.context.query;
        let plan = stored_plan(conn, conn, None, id)?.ok_or_else(|| QueryError::StaleCursor {
            reason: format!("query:{id} of this run is not stored; run the query again"),
        })?;
        self.with_columns(plan.asked_by(binding), options)
    }

    /// Compose an already accepted population using the current reader.
    pub fn prepare_bound_population<'read>(
        &'read self,
        references: &[Reference],
        clock: &query_language::time::Clock,
    ) -> Result<FixedSelection<'read>, StoreError> {
        let targets = references
            .iter()
            .cloned()
            .map(|reference| self.bind_direct_reference(reference))
            .collect::<Result<Vec<_>, _>>()?;
        // A continuation replays the concrete occurrences, even if a family
        // has since advanced or the call ID has become ambiguous.
        let canonical;
        let occurrences = if references.iter().any(|reference| {
            matches!(
                reference,
                Reference::ToolCall(..)
                    | Reference::Annotation(RevisionReference { revision: None, .. })
            )
        }) {
            canonical = targets
                .iter()
                .map(ReadTarget::reference)
                .collect::<Vec<_>>();
            &canonical[..]
        } else {
            references
        };
        self.bound_targets(
            targets,
            FixedReadPopulation::identity(occurrences)?,
            None,
            clock,
        )
    }

    fn bound_targets<'read>(
        &'read self,
        targets: Vec<ReadTarget>,
        query_id: QueryId,
        saved_definition: Option<ResolvedDefinition>,
        clock: &query_language::time::Clock,
    ) -> Result<FixedSelection<'read>, StoreError> {
        let scope = self.scope_token();
        scope.check()?;
        Ok(FixedSelection {
            reader: std::ptr::from_ref(self).cast::<()>() as usize,
            pinned: std::marker::PhantomData,
            scope,
            query_id,
            saved_definition: saved_definition.map(Box::new),
            clock: clock.clone(),
            targets,
        })
    }

    /// Bind an annotation family to its current revision and a tool call
    /// to the same original block a tool_calls row selects.
    fn bind_direct_reference(&self, reference: Reference) -> Result<ReadTarget, StoreError> {
        let reference = match reference {
            Reference::ToolCall(..) => {
                let Some(polylogue_model::read::Source {
                    message: Some(message),
                    block: Some(n),
                    ..
                }) = self.reading_item(&reference)?
                else {
                    return Err(StoreError::selection(
                        polylogue_model::Code::NotFound,
                        "referenced tool call is unavailable",
                    ));
                };
                return Ok(ReadTarget::Block { message, n });
            }
            Reference::Annotation(revision) if revision.revision.is_none() => {
                let row = self.annotation(&revision)?.ok_or_else(|| {
                    StoreError::selection(
                        polylogue_model::Code::NotFound,
                        "annotation family has no current revision",
                    )
                })?;
                Reference::Annotation(RevisionReference {
                    root: row.fact.root,
                    revision: Some(row.fact.id),
                })
            }
            reference => reference,
        };
        ReadTarget::try_from(reference).map_err(|error| {
            StoreError::selection(polylogue_model::Code::InvalidQuery, error.to_string())
        })
    }

    fn finish_selection<'read>(
        &'read self,
        plan: Plan,
        program: Program,
        options: &Options,
        seed: u64,
    ) -> Result<PreparedSelection<'read>, StoreError> {
        let scope = self.scope_token();
        scope.check()?;
        let position = self.read_position()?;
        let index_file = self.index_identity()?;
        let versions = BTreeMap::from([
            ("compiler".into(), "shared-query-v1".into()),
            (
                "catalog".into(),
                polylogue_query::plan::catalog_fingerprint().to_owned(),
            ),
            ("definitions".into(), plan.query_id().to_string()),
            // Costs are priced on read: a page or count goes on only under
            // the catalog it began with.
            (
                PRICES_VERSION.into(),
                self.archive().price_hash().to_owned(),
            ),
        ]);
        let context = crate::query::continuation::context(
            plan.query_id(),
            &position,
            index_file,
            &program,
            seed,
            versions,
        )?;
        scope.check()?;
        Ok(PreparedSelection {
            reader: std::ptr::from_ref(self).cast::<()>() as usize,
            visiting: std::cell::Cell::new(false),
            pinned: std::marker::PhantomData,
            plan,
            program,
            scope,
            context,
            execution_options: crate::query::execute::options_snapshot(options, false, None)?,
            options: options.clone(),
        })
    }

    /// What the values of `program`'s answer are computed under: a kept
    /// result carries it, so that two of them can say why they differ.
    pub fn basis(&self, program: &Program) -> crate::Result<BTreeMap<String, String>> {
        let conn = self.conn()?;
        let mut basis =
            BTreeMap::from([("prices".to_owned(), self.archive().price_hash().to_owned())]);
        for name in &program.asked {
            if let Some(wording) = crate::annotations::wording(conn, name)? {
                basis.insert(format!("the wording of {name}"), wording);
            }
        }
        for recorded in ["group_versions", "summary_versions"] {
            let versions: BTreeMap<String, serde_json::Value> =
                match crate::meta_get(conn, recorded)? {
                    Some(json) => serde_json::from_str(&json)?,
                    None => BTreeMap::new(),
                };
            for (name, version) in versions {
                // Tables added to a group under one rule change no row.
                let version = version.get("rule").unwrap_or(&version);
                basis.insert(format!("derivation {name}"), version.to_string());
            }
        }
        Ok(basis)
    }

    /// One session's values of these fields of the sessions unit, exactly
    /// as a listing of that session shows them: a reader that states a
    /// session's figures reads them here, not from SQL of its own. Empty
    /// when the index holds no such session.
    pub fn session_fields(
        &self,
        session: &SessionId,
        fields: &[&str],
        clock: &query_language::time::Clock,
    ) -> Result<Vec<SessionField>, StoreError> {
        let options = Options {
            clock: clock.clone(),
            origins: polylogue_sources::origin::ORIGINS
                .iter()
                .map(|origin| origin.name.to_owned())
                .collect(),
            page_size: None,
            random_seed: None,
            embeddings: false,
            self_session: None,
            here: None,
            seen_marks_of: None,
            fields: fields.iter().map(|field| (*field).to_owned()).collect(),
            conversation_session: None,
        };
        let prepared = match self.prepare_query_selection(
            &format!(
                "sessions where {}",
                reference_atom(&ReadTarget::Session(session.clone()))
            ),
            &options,
        ) {
            Ok(prepared) => prepared,
            Err(error) if error.code() == polylogue_model::Code::NotFound => {
                return Ok(Vec::new());
            }
            Err(error) => return Err(error),
        };
        let mut row = None;
        self.visit_query_values(prepared.program(), |value| {
            row = Some(value);
            Ok::<_, StoreError>(ControlFlow::Break(()))
        })?;
        let Some(row) = row else {
            return Ok(Vec::new());
        };
        Ok(prepared
            .program()
            .columns
            .iter()
            // An answer adds the unpriced count behind a cost; the caller
            // gets the fields it named.
            .take(fields.len())
            .map(|column| SessionField {
                value: row[&column.name].clone(),
                unit: match column.kind {
                    polylogue_query::ColKind::Money => Some("USD"),
                    polylogue_query::ColKind::Duration => Some("ms"),
                    _ => None,
                },
                name: column.name.clone(),
            })
            .collect())
    }

    /// The provider page of a session: the conversation page its origin
    /// declares for its ID, else the last page its own records came to. A
    /// page named in a message, a commit or a pointer file is not its own.
    pub fn provider_page(&self, session: &SessionId) -> Result<ProviderPage, StoreError> {
        if let Some(url) = polylogue_sources::origin::conversation_url(session) {
            return Ok(ProviderPage::Known(url));
        }
        let conn = self.conn()?;
        let Some(pk) = conn
            .prepare_cached("SELECT pk FROM session WHERE id = ?1")?
            .query_row([session.to_string()], |row| row.get::<_, i64>(0))
            .optional()?
        else {
            return Ok(ProviderPage::None);
        };
        // Rows a pending summary has not reached can hold a later page.
        if !crate::summary::is_current(conn, "links", pk)? {
            return Ok(ProviderPage::Pending);
        }
        Ok(conn
            .prepare_cached(
                "SELECT url FROM session_url WHERE session_pk = ?1 \
                 ORDER BY row_key DESC, url LIMIT 1",
            )?
            .query_row([pk], |row| row.get(0))
            .optional()?
            .map_or(ProviderPage::None, ProviderPage::Known))
    }

    /// Decode one row at a time. A callback break stops SQLite immediately;
    /// no previous body or complete answer is built to seek a page.
    pub fn visit_selection<E>(
        &self,
        selection: &PreparedSelection<'_>,
        from: crate::read::VisitFrom<&OrderPosition>,
        mut visit: impl FnMut(SelectionRow) -> Result<ControlFlow<()>, E>,
    ) -> Result<(), E>
    where
        E: From<StoreError>,
    {
        self.with_selection(selection, |_| {
            use crate::read::VisitFrom;
            let (after, reverse) = match from {
                VisitFrom::First => (None, false),
                VisitFrom::At(at) => (self.row_before(selection, at).map_err(E::from)?, false),
                VisitFrom::After(after) => (Some(after.values.clone()), false),
                VisitFrom::Before(before) => (Some(before.values.clone()), true),
                VisitFrom::Last => (None, true),
            };
            self.visit_selection_scoped_in_direction(
                selection,
                after.as_deref(),
                reverse,
                Cells::Read,
                &mut visit,
            )
        })
    }

    /// Walk exact accepted row positions. Repeated references remain distinct
    /// places, and cancellation and disclosure are checked by the pinned reader.
    pub fn visit_fixed_selection<E>(
        &self,
        selection: &FixedSelection<'_>,
        from: crate::read::VisitFrom<&OrderPosition>,
        mut visit: impl FnMut(SelectionRow) -> Result<ControlFlow<()>, E>,
    ) -> Result<(), E>
    where
        E: From<StoreError>,
    {
        selection.check_owner(self).map_err(E::from)?;
        use crate::read::VisitFrom;
        let index_of = |at: &OrderPosition| {
            let index = at
                .values
                .first()
                .and_then(Value::as_u64)
                .and_then(|index| usize::try_from(index).ok())
                .ok_or_else(|| {
                    E::from(StoreError::selection(
                        polylogue_model::Code::InvalidQuery,
                        "fixed population cursor has no row position",
                    ))
                })?;
            if selection
                .targets
                .get(index)
                .is_none_or(|target| target.reference().to_string() != at.row_identity)
            {
                return Err(E::from(StoreError::selection(
                    polylogue_model::Code::StaleCursor,
                    "fixed population cursor no longer names its row",
                )));
            }
            Ok(index)
        };
        let end = selection.targets.len();
        let (mut positions, reverse) = match from {
            VisitFrom::First => (0..end, false),
            VisitFrom::Last => (0..end, true),
            VisitFrom::At(at) => (index_of(at)?..end, false),
            VisitFrom::After(at) => (index_of(at)? + 1..end, false),
            VisitFrom::Before(at) => (0..index_of(at)?, true),
        };
        while let Some(index) = if reverse {
            positions.next_back()
        } else {
            positions.next()
        } {
            let target = &selection.targets[index];
            self.check().map_err(E::from)?;
            selection.scope.check().map_err(E::from)?;
            if visit(SelectionRow {
                hit: None,
                target: Some(target.clone()),
                values: Value::Null,
                identity: None,
                aggregates: BTreeMap::new(),
                position: OrderPosition {
                    values: vec![serde_json::json!(index)],
                    row_identity: target.reference().to_string(),
                },
            })?
            .is_break()
            {
                break;
            }
        }
        Ok(())
    }

    pub fn fixed_selection_contains(
        &self,
        selection: &FixedSelection<'_>,
        reference: &Reference,
    ) -> Result<bool, StoreError> {
        selection.check_owner(self)?;
        for target in &selection.targets {
            let outer = target.reference();
            if &outer == reference || self.selection_reference_contains(&outer, reference)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Resolve the ordered occurrences of a newly accepted line. Capturing
    /// includes the same hit and child evidence as listing. A target-only
    /// consumer can stop without formatting or retaining any public cells.
    pub fn visit_occurrences<E: From<StoreError>>(
        &self,
        selection: &PreparedSelection<'_>,
        capture: bool,
        mut visit: impl FnMut(usize, SelectionRow) -> Result<ControlFlow<()>, E>,
    ) -> Result<(), E> {
        self.with_selection(selection, |_| {
            let mut ordinal = 0;
            self.visit_selection_scoped_in_direction(
                selection,
                None,
                false,
                if capture {
                    Cells::Capture
                } else {
                    Cells::Targets
                },
                &mut |row| {
                    let flow = visit(ordinal, row)?;
                    ordinal += 1;
                    Ok(flow)
                },
            )
        })
    }

    fn visit_selection_scoped_in_direction<E>(
        &self,
        selection: &PreparedSelection<'_>,
        after: Option<&[serde_json::Value]>,
        reverse: bool,
        cells: Cells,
        visit: &mut impl FnMut(SelectionRow) -> Result<ControlFlow<()>, E>,
    ) -> Result<(), E>
    where
        E: From<StoreError>,
    {
        let _visit = VisitGuard {
            previous: selection.visiting.replace(true),
            cell: &selection.visiting,
        };
        selection.check_owner(self).map_err(E::from)?;
        // The enclosing selection context has validated the program once.
        let program = &selection.program;
        let mut emit = |mut row: Value, hit| {
            selection.scope.check().map_err(E::from)?;
            let order = program
                .order
                .iter()
                .map(|key| row[&key.column].clone())
                .collect::<Vec<_>>();
            let target = row_target(program, &row);
            let identity = RowIdentity::from_row(program, &row);
            let aggregates = aggregate_values(program, &row);
            let row_identity = target
                .as_ref()
                .map(|target| target.reference().to_string())
                .or_else(|| {
                    identity
                        .as_ref()
                        .map(|key| serde_json::to_string(key).expect("row identity is JSON"))
                })
                .unwrap_or_else(|| serde_json::to_string(&order).expect("order position is JSON"));
            if matches!(cells, Cells::Targets) {
                row = Value::Null;
            } else {
                crate::query::execute::present(program, &mut row).map_err(E::from)?;
            }
            visit(SelectionRow {
                hit,
                target,
                values: row,
                identity,
                aggregates,
                position: OrderPosition {
                    values: order,
                    row_identity,
                },
            })
        };
        if !matches!(cells, Cells::Capture) || !program.needs_enrichment() {
            // A reading starts at the hit its session's listing shows.
            let hits = matches!(cells, Cells::Read) && program.unit == Unit::Sessions;
            return self.visit_page(program, after, None, reverse, -1, |mut row| {
                let hit = if hits {
                    crate::query::execute::snippets(self, program, std::slice::from_mut(&mut row))?
                        .remove(&0)
                } else {
                    None
                };
                emit(row, hit)
            });
        }
        let mut batch = Vec::new();
        let mut flush = |rows: &mut Vec<Value>| {
            let mut hits = crate::query::execute::enrich(self, program, rows)?;
            for (index, row) in rows.drain(..).enumerate() {
                if emit(row, hits.remove(&index))?.is_break() {
                    return Ok::<_, E>(ControlFlow::Break(()));
                }
            }
            Ok(ControlFlow::Continue(()))
        };
        self.visit_page(program, after, None, reverse, -1, |row| {
            batch.push(row);
            if batch.len() == crate::query::execute::HYDRATE_BATCH {
                flush(&mut batch)
            } else {
                Ok(ControlFlow::Continue(()))
            }
        })?;
        if !batch.is_empty() {
            let _flow = flush(&mut batch)?;
        }
        Ok(())
    }

    /// Visit the match rows of a selection with one top-level pattern and no
    /// stages, bound from the same expanded question, definitions and
    /// options as its rows. Returns the match program whose columns the
    /// rows have, or `None` when the selection has no match part.
    pub fn visit_selection_matches<E>(
        &self,
        selection: &PreparedSelection<'_>,
        visit: impl FnMut(Value) -> Result<ControlFlow<()>, E>,
    ) -> Result<Option<Program>, E>
    where
        E: From<StoreError>,
    {
        selection.check_owner(self).map_err(E::from)?;
        let options = &selection.options;
        let Some(bound) = selection
            .plan
            .match_rows(options)
            .map_err(|error| E::from(error.into()))?
        else {
            return Ok(None);
        };
        let mut program = self
            .with_clock(&options.clock, || {
                self.lower_bound_plan(&selection.plan, Some(&bound), options)
            })
            .map_err(E::from)?;
        program.similarity.clone_from(&selection.program.similarity);
        self.visit_query_values(&program, visit)?;
        selection.scope.check().map_err(E::from)?;
        Ok(Some(program))
    }

    /// Run a consumer on this prepared relation under its clock, ranking,
    /// pinned reader and disclosure scope. SQL consumers use Program::population_sql.
    pub fn with_selection<T, E>(
        &self,
        selection: &PreparedSelection<'_>,
        run: impl FnOnce(&Program) -> Result<T, E>,
    ) -> Result<T, E>
    where
        E: From<StoreError>,
    {
        selection.check_owner(self).map_err(E::from)?;
        self.with_query_context(&selection.program, || {
            let result = run(&selection.program);
            selection.scope.check().map_err(E::from)?;
            result
        })
    }

    /// Visit all recorded conversation memberships without hydrating
    /// message bodies. The shown message's chosen session does not show it is the only one.
    pub fn visit_message_sessions(
        &self,
        message: &MessageId,
        mut visit: impl FnMut(SessionId) -> crate::Result<ControlFlow<()>>,
    ) -> crate::Result<()> {
        let conn = self.conn()?;
        let message = crate::chain_names::resolved_message(conn, message)?.to_string();
        let (sql, id) = crate::query::references::message_sessions(&message);
        let mut statement = conn.prepare_cached(sql)?;
        let mut rows = statement.query([id])?;
        while let Some(row) = rows.next()? {
            self.conn()?;
            let id: String = row.get(0)?;
            let session = crate::ResultExt::or_internal(
                SessionId::parse(&id),
                "a message membership has an invalid session identity",
            )?;
            if visit(session)?.is_break() {
                break;
            }
        }
        self.conn()?;
        Ok(())
    }

    /// Membership uses the already-prepared selection, including its stages.
    /// Ranked membership is evaluated inside the visit callback's shared ranking scope.
    pub fn selection_contains(
        &self,
        selection: &PreparedSelection<'_>,
        reference: &Reference,
    ) -> Result<bool, StoreError> {
        if selection.visiting.get() {
            return self.selection_contains_scoped(selection, reference);
        }
        self.with_selection(selection, |_| {
            let _visit = VisitGuard {
                previous: selection.visiting.replace(true),
                cell: &selection.visiting,
            };
            self.selection_contains_scoped(selection, reference)
        })
    }
    fn selection_contains_scoped(
        &self,
        selection: &PreparedSelection<'_>,
        reference: &Reference,
    ) -> Result<bool, StoreError> {
        selection.check_owner(self)?;
        if selection.program.near.is_some() && !selection.visiting.get() {
            return Err(StoreError::selection(
                polylogue_model::Code::Embed,
                "ranked membership needs the active selection visit",
            ));
        }
        if selection.program.shape != Shape::Rows {
            return Err(StoreError::selection(
                polylogue_model::Code::InvalidQuery,
                "grouped or summarized rows have no member records",
            ));
        }
        let mut params = values(&selection.program.params);
        let Some(predicate) = membership(selection.program.unit, reference, &mut params)? else {
            return Ok(false);
        };
        let members = selection.program.population_sql();
        let sql = format!(
            "SELECT EXISTS(SELECT 1 FROM ({members}) selected WHERE selected._pk IN ({predicate})) AS present"
        );
        Ok(self
            .query(&sql, &params)?
            .first()
            .and_then(|row| row["present"].as_i64())
            == Some(1))
    }
    fn selection_reference_contains(
        &self,
        outer: &Reference,
        inner: &Reference,
    ) -> Result<bool, StoreError> {
        let mut params = vec![];
        let Some(outer) = membership(Unit::Messages, outer, &mut params)? else {
            return Ok(false);
        };
        let Some(inner) = membership(Unit::Messages, inner, &mut params)? else {
            return Ok(false);
        };
        Ok(self.query(&format!("SELECT EXISTS(SELECT 1 FROM ({outer}) a JOIN ({inner}) b ON a.pk=b.pk) AS present"),&params)?.first().and_then(|row|row["present"].as_i64())==Some(1))
    }
    pub fn validate_selection(&self, program: &Program) -> Result<(), StoreError> {
        crate::read::limit::ReadLimit::runs_program(program.ranked || program.near.is_some());
        for cutoff in &program.annotation_cutoffs {
            self.prepare_annotation_history(*cutoff)?;
        }
        for check in &program.id_checks {
            let found = self.query(&check.sql, &values(&check.params))?;
            let ids = found
                .iter()
                .filter_map(|row| row["id"].as_str().map(str::to_owned))
                .collect::<Vec<_>>();
            match ids.len() {
                1 => {}
                // A field condition on an ID no session has is a condition no
                // row meets: the query answers empty, and a waiting listing
                // keeps waiting for the session.
                0 if !check.reference => {}
                0 => {
                    return Err(StoreError::Selection {
                        code: polylogue_model::Code::NotFound,
                        message: if check.word.starts_with("https://") {
                            format!("no recorded session says that {} is its page", check.word)
                        } else {
                            format!("no session or message has an ID starting {:?}", check.word)
                        },
                    });
                }
                _ => {
                    return Err(StoreError::Ambiguous {
                        reference: check.word.clone(),
                        candidates: ids,
                    });
                }
            }
        }
        Ok(())
    }
    /// The saved queries and saved results `text` names, read from this
    /// pinned snapshot, and nothing else (see [`prepare::named_definitions`]).
    pub fn selection_definitions(
        &self,
        text: &str,
        origins: &[String],
    ) -> Result<polylogue_query::Bindings, StoreError> {
        let conn = self.conn()?;
        let values = prepare::named_definitions(conn, conn, text, origins, None);
        self.conn()?;
        values.map(|(_, bindings)| bindings)
    }

    /// Lower a plan against the saved results it reads as this snapshot holds
    /// them: lowering checks each against the plan's bound columns.
    pub fn lower_plan(&self, plan: &Plan, options: &Options) -> Result<Program, StoreError> {
        self.lower_bound_plan(plan, None, options)
    }

    /// The counts that explain the answer `plan` gives under `options`, or
    /// `None` when the read deadline passed first: the answer stands without
    /// them.
    pub fn explanations(
        &self,
        plan: &Plan,
        options: &Options,
    ) -> Result<Option<crate::query::Explanations>, StoreError> {
        let compiled = self.current_saved_results(plan).and_then(|saved_results| {
            Ok(crate::query::compile::explanations(
                plan,
                None,
                options,
                &saved_results,
                crate::query::compile::Methods::Read(self),
            )?)
        });
        // A condition that reads the archive reports its own error for a read
        // the deadline stopped.
        self.by_deadline(compiled.map_err(|error| self.check().err().unwrap_or(error)))
    }

    /// What was read, or `None` when the read deadline stopped it. A
    /// cancelled read is still an error.
    pub(crate) fn by_deadline<T>(
        &self,
        read: Result<T, StoreError>,
    ) -> Result<Option<T>, StoreError> {
        match read {
            Ok(value) => Ok(Some(value)),
            Err(StoreError::ReadDeadlineExceeded) => {
                self.scope_token().check()?;
                if let Some(limit) = self.limit() {
                    limit.cancellation.check()?;
                }
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    fn lower_bound_plan(
        &self,
        plan: &Plan,
        bound: Option<&polylogue_query::bound::QueryBinding>,
        options: &Options,
    ) -> Result<Program, StoreError> {
        let saved_results = self.current_saved_results(plan)?;
        Ok(crate::query::compile::lower_with_methods(
            plan,
            bound,
            options,
            &saved_results,
            crate::query::compile::Methods::Read(self),
        )?)
    }

    /// The saved results `plan` names, as this snapshot holds them.
    fn current_saved_results(
        &self,
        plan: &Plan,
    ) -> Result<crate::query::compile::SavedResults, StoreError> {
        let conn = self.conn()?;
        let saved_results = saved_results_named(
            conn,
            plan.bindings().saved_results.keys().map(String::as_str),
        )?;
        self.conn()?;
        Ok(saved_results)
    }
}
/// The saved results with these ids, read from their stored columns; an id
/// with no stored result is absent from the map.
pub(crate) fn saved_results_named<'a>(
    conn: &rusqlite::Connection,
    ids: impl IntoIterator<Item = &'a str>,
) -> crate::Result<BTreeMap<String, polylogue_query::SavedResultSource>> {
    let ids: Vec<&str> = ids.into_iter().collect();
    if ids.is_empty() {
        return Ok(BTreeMap::new());
    }
    let mut statement = conn.prepare_cached(
        "SELECT id,unit,shape,columns_json,match_columns_json,output_json,row_identity
         FROM authored.saved_result WHERE id IN (SELECT value FROM json_each(?1))",
    )?;
    let mut rows = statement.query([serde_json::to_string(&ids)?])?;
    let mut values = BTreeMap::new();
    while let Some(row) = rows.next()? {
        let id: String = row.get(0)?;
        // A column that does not decode was refused at write; read back,
        // the reader reports it as stored data.
        let damaged = |field: &str, error: &dyn std::fmt::Display| {
            StoreError::stored_data(format!("saved result {id}: {field}: {error}"))
        };
        let shape: Option<String> = row.get(2)?;
        let shape = shape
            .map(|shape| serde_json::from_value(serde_json::Value::String(shape)))
            .transpose()
            .map_err(|error| damaged("shape", &error))?;
        let json = |column: usize, field: &str| -> crate::Result<String> {
            row.get::<_, String>(column)
                .map_err(|error| damaged(field, &error))
        };
        let source = polylogue_query::SavedResultSource {
            unit: row.get(1)?,
            shape,
            columns: serde_json::from_str(&json(3, "columns_json")?)
                .map_err(|error| damaged("columns_json", &error))?,
            match_columns: serde_json::from_str(&json(4, "match_columns_json")?)
                .map_err(|error| damaged("match_columns_json", &error))?,
            output_metadata: serde_json::from_str(&json(5, "output_json")?)
                .map_err(|error| damaged("output_json", &error))?,
            row_identity: row.get(6)?,
        };
        values.insert(id, source);
    }
    Ok(values)
}

/// The parts of a reply body a saved result stores; each row is kept as the
/// exact JSON text the reply held.
#[derive(serde::Deserialize)]
struct SavedResultBody<'a> {
    #[serde(borrow)]
    unit: Option<&'a serde_json::value::RawValue>,
    #[serde(borrow)]
    columns: Option<&'a serde_json::value::RawValue>,
    #[serde(borrow)]
    match_columns: Option<&'a serde_json::value::RawValue>,
    #[serde(borrow)]
    shape: Option<&'a serde_json::value::RawValue>,
    #[serde(borrow, default)]
    rows: Option<Vec<&'a serde_json::value::RawValue>>,
    #[serde(borrow, default)]
    matches: Option<Vec<&'a serde_json::value::RawValue>>,
    #[serde(borrow, default)]
    identities: Option<&'a serde_json::value::RawValue>,
    #[serde(borrow)]
    output_metadata: Option<&'a serde_json::value::RawValue>,
    #[serde(borrow)]
    incomplete: Option<&'a serde_json::value::RawValue>,
}

/// One stored row of a saved result: its unit row's identity, when the
/// result keeps one, and its values, both as JSON text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SavedRow {
    pub(crate) identity: Option<String>,
    pub(crate) values: String,
}

/// A reply body taken apart into what `saved_result` and
/// `saved_result_row` store.
#[derive(Debug)]
pub(crate) struct SavedParts {
    pub(crate) source: polylogue_query::SavedResultSource,
    pub(crate) rows: Vec<SavedRow>,
    pub(crate) matches: Vec<SavedRow>,
    /// What the reply said it was missing, JSON (`[]` when complete).
    pub(crate) coverage: String,
}

/// The one decoder of a saved result's reply body (`Save.rows_json`), shared
/// by the writers, which refuse a body it cannot read and store the parts it
/// returns, and by every check of a recorded Save.
pub(crate) fn decode_saved_result_body(id: &str, body: &str) -> crate::Result<SavedParts> {
    let damaged = |field: &str, message: &dyn std::fmt::Display| {
        StoreError::from(polylogue_model::Reason::BadSavedResult {
            id: id.to_owned(),
            field: field.into(),
            problem: message.to_string(),
        })
    };
    if !body.trim_start().starts_with('{') {
        return Err(damaged("rows_json", &"a saved body must be an object"));
    }
    let mut parser = serde_json::Deserializer::from_str(body);
    parser.disable_recursion_limit();
    let parts = <SavedResultBody<'_> as serde::Deserialize>::deserialize(&mut parser)
        .and_then(|parts| parser.end().map(|()| parts))
        .map_err(|error| damaged("rows_json", &error))?;
    fn part<T: serde::de::DeserializeOwned>(
        value: Option<&serde_json::value::RawValue>,
    ) -> Result<Option<T>, serde_json::Error> {
        value
            .map(|value| serde_json::from_str(value.get()))
            .transpose()
    }
    let unit: String = part(parts.unit)
        .map_err(|error| damaged("unit", &error))?
        .ok_or_else(|| damaged("unit", &"missing"))?;
    let columns = part(parts.columns)
        .map_err(|error| damaged("columns", &error))?
        .ok_or_else(|| damaged("columns", &"missing"))?;
    let match_columns = part(parts.match_columns)
        .map_err(|error| damaged("match_columns", &error))?
        .unwrap_or_default();
    let shape: Option<polylogue_query::Shape> =
        part(parts.shape).map_err(|error| damaged("shape", &error))?;
    let rows = parts
        .rows
        .ok_or(polylogue_model::Reason::SavedRowsMissing {})?;
    let identities: Option<Vec<&serde_json::value::RawValue>> = match parts.identities {
        Some(identities) => Some(
            serde_json::from_str(identities.get())
                .map_err(|error| damaged("identities", &error))?,
        ),
        None => None,
    };
    let row_identity = matches!(shape, Some(polylogue_query::Shape::Rows)) && identities.is_some();
    let identities = identities.filter(|_| row_identity);
    if let Some(identities) = &identities
        && identities.len() != rows.len()
    {
        return Err(damaged(
            "identities",
            &format_args!("{} identities for {} rows", identities.len(), rows.len()),
        ));
    }
    let output_metadata = part(parts.output_metadata)
        .map_err(|error| damaged("output_metadata", &error))?
        .unwrap_or_default();
    let coverage = parts
        .incomplete
        .map_or_else(|| "[]".to_owned(), |value| value.get().to_owned());
    let stored = |row: &serde_json::value::RawValue,
                  identity: Option<&serde_json::value::RawValue>| {
        SavedRow {
            identity: identity.map(|identity| identity.get().to_owned()),
            values: row.get().to_owned(),
        }
    };
    Ok(SavedParts {
        rows: rows
            .iter()
            .enumerate()
            .map(|(n, row)| stored(row, identities.as_ref().map(|all| all[n])))
            .collect(),
        matches: parts
            .matches
            .unwrap_or_default()
            .into_iter()
            .map(|row| stored(row, None))
            .collect(),
        coverage,
        source: polylogue_query::SavedResultSource {
            output_metadata,
            shape,
            row_identity,
            unit,
            columns,
            match_columns,
        },
    })
}
struct VisitGuard<'a> {
    previous: bool,
    cell: &'a std::cell::Cell<bool>,
}
impl Drop for VisitGuard<'_> {
    fn drop(&mut self) {
        self.cell.set(self.previous);
    }
}
pub fn values(params: &[Param]) -> Vec<SqlValue> {
    params
        .iter()
        .map(|p| match p {
            Param::Int(n) => SqlValue::Int(*n),
            Param::Real(n) => SqlValue::Real(*n),
            Param::Text(s) => SqlValue::Text(s.clone()),
        })
        .collect()
}
pub fn sql_value(value: &Value) -> SqlValue {
    match value {
        Value::Null => SqlValue::Null,
        Value::Bool(value) => SqlValue::Int(i64::from(*value)),
        Value::Number(n) => n
            .as_i64()
            .map(SqlValue::Int)
            .unwrap_or_else(|| SqlValue::Real(n.as_f64().unwrap_or_default())),
        Value::String(s) => SqlValue::Text(s.clone()),
        other => SqlValue::Text(other.to_string()),
    }
}

fn reference_atom(target: &ReadTarget) -> String {
    let reference = target.reference();
    let kind = reference.kind().as_str();
    let written = reference.to_string();
    let value = &written[kind.len() + 1..];
    format!("{kind}:{}", polylogue_query::quoted(value))
}
fn direct_reference(query: &polylogue_query::ast::Query) -> Result<Option<Reference>, StoreError> {
    use polylogue_query::ast::{Source, Value as Scalar};
    if !query.transforms.is_empty() || !query.attach.is_empty() {
        return Ok(None);
    }
    let Source::Unit {
        implicit,
        condition: Some(condition),
        ..
    } = &query.source
    else {
        return Ok(None);
    };
    let reference = match &condition.kind {
        ConditionKind::Reference { reference } => match Reference::parse(reference) {
            Ok(reference) => reference,
            Err(
                polylogue_model::ReferenceError::NoKind(_)
                | polylogue_model::ReferenceError::UnknownKind(_),
            ) => return Ok(None),
            Err(error) => {
                return Err(StoreError::selection(
                    polylogue_model::Code::InvalidQuery,
                    error.to_string(),
                ));
            }
        },
        ConditionKind::Match {
            field,
            value: Scalar::Scalar { text, .. },
        } if matches!(
            field.as_str(),
            "session"
                | "message"
                | "block"
                | "document"
                | "event"
                | "span"
                | "annotation"
                | "delivery"
        ) =>
        {
            Reference::parse(&format!("{field}:{text}")).map_err(|error| {
                StoreError::selection(polylogue_model::Code::InvalidQuery, error.to_string())
            })?
        }
        _ => return Ok(None),
    };
    if reference_unit(&reference).is_none() {
        return Ok(None);
    }
    if *implicit {
        Ok(Some(reference))
    } else {
        Ok(None)
    }
}
fn identity_target(unit: Unit, values: &[Value]) -> Option<ReadTarget> {
    let text = |at: usize| values.get(at)?.as_str();
    match unit {
        Unit::Sessions => SessionId::parse(text(0)?).ok().map(ReadTarget::Session),
        // An order is the message that gave it.
        Unit::Messages | Unit::Orders => MessageId::parse(text(0)?).ok().map(ReadTarget::Message),
        Unit::Documents => DocumentId::parse(text(0)?).ok().map(ReadTarget::Document),
        Unit::Events => Some(ReadTarget::Event(text(0)?.to_owned())),
        // A slot is an annotation, so its row is read and withdrawn as one.
        Unit::Annotations | Unit::Slots => Some(ReadTarget::Annotation {
            root: text(1)?.to_owned(),
            revision: text(0)?.to_owned(),
        }),
        Unit::Deliveries => Some(ReadTarget::Delivery(text(0)?.to_owned())),
        Unit::Blocks | Unit::ToolCalls => Some(ReadTarget::Block {
            message: MessageId::parse(text(0)?).ok()?,
            n: values.get(1)?.as_u64()?,
        }),
        _ => None,
    }
}
/// The native identity carried by a raw query row before presentation.
pub fn row_reference(program: &Program, row: &Value) -> Option<Reference> {
    row_target(program, row).map(|target| target.reference())
}

fn row_target(program: &Program, row: &Value) -> Option<ReadTarget> {
    if program.shape != Shape::Rows {
        return None;
    }
    let RowKind::UnitRows { unit, columns } = &program.row_kind else {
        return None;
    };
    identity_target(
        *unit,
        &columns
            .iter()
            .map(|name| row[name].clone())
            .collect::<Vec<_>>(),
    )
}

fn aggregate_values(program: &Program, row: &Value) -> BTreeMap<String, Option<f64>> {
    if !matches!(program.shape, Shape::Groups | Shape::Summary) {
        return BTreeMap::new();
    }
    let keys = match &program.row_kind {
        RowKind::Group { columns } => columns.as_slice(),
        _ => &[],
    };
    program
        .columns
        .iter()
        .filter(|column| {
            matches!(
                column.kind,
                polylogue_query::ColKind::Number
                    | polylogue_query::ColKind::Money
                    | polylogue_query::ColKind::Duration
                    | polylogue_query::ColKind::DurationSeconds
            ) && !keys
                .iter()
                .any(|key| key == program.column_slot(&column.name))
        })
        .map(|column| {
            (
                column.name.clone(),
                row[program.column_slot(&column.name)].as_f64(),
            )
        })
        .collect()
}

fn membership(
    unit: Unit,
    reference: &Reference,
    params: &mut Vec<SqlValue>,
) -> Result<Option<String>, StoreError> {
    Ok(crate::query::references::membership(
        unit,
        reference,
        &mut |value| {
            params.push(SqlValue::Text(value));
            format!("?{}", params.len())
        },
    ))
}

#[cfg(test)]
mod tests;
