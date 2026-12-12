//! Prepared queries and streaming rows bound to one Reader and access scope.
pub use crate::query::{Param, Program, RowKind};
use crate::{ReadScopeToken, Reader, SqlValue, StoreError};
use polylogue_model::read::ReadTarget;
use polylogue_model::{DocumentId, MessageId, Reference, RevisionReference, SessionId};
use polylogue_query::catalog::{reference_unit, target_unit};
pub use polylogue_query::plan::{Plan, ResolvedDefinition};
use polylogue_query::{
    Options, QueryError, Shape,
    ast::{ConditionKind, Unit},
};
use query_language::{
    bind::BoundQuery,
    cursor::{CursorContext, OrderPosition},
    identity::QueryId,
};
use serde_json::Value;

mod execution;
pub use execution::bind_execution;
mod prepare;
pub(crate) use prepare::{ProvisionalQueries, prepare_query_plan_on};
mod shipped;
pub use shipped::shipped_bindings;

mod keyed;
use std::{collections::BTreeMap, ops::ControlFlow, sync::Arc};

/// Fields a session reading can project together when its deadline is lifted,
/// in the order it attempts them individually under a step allowance.
pub const SESSION_RESPONSE_FIELDS: &[&str] = &["model", "cost", "subagent_cost", "cost_complete"];

/// One field of a session's row: its value as a listing shows it (null when
/// unknown) and the unit its column kind gives it (dollars, milliseconds).
#[derive(Debug, Clone, PartialEq)]
pub struct SessionField {
    pub name: String,
    pub value: Value,
    pub unit: Option<&'static str>,
}

#[derive(Debug, thiserror::Error)]
pub enum SelectionError {
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error(transparent)]
    Query(#[from] QueryError),
    #[error(transparent)]
    Language(#[from] query_language::Error),
    #[error("{message}")]
    Invalid {
        kind: polylogue_model::Code,
        message: String,
    },
}
impl SelectionError {
    pub(crate) fn invalid(kind: polylogue_model::Code, message: impl Into<String>) -> Self {
        Self::Invalid {
            kind,
            message: message.into(),
        }
    }

    /// Preserve typed query diagnostics and Store control failures at accepting
    /// and metadata boundaries. No string code is reclassified here.
    pub fn into_store_error(self) -> StoreError {
        match self {
            Self::Store(error) => error,
            Self::Query(error) => StoreError::Query(error),
            Self::Language(error) => StoreError::Query(QueryError::Language {
                diagnostic: error.to_string(),
                error: Box::new(error),
            }),
            Self::Invalid { kind, message } => StoreError::Selection {
                code: kind,
                message,
            },
        }
    }
    /// The product failure code: the store's one mapping for a store error,
    /// and the diagnostic's own code otherwise.
    pub fn code(&self) -> polylogue_model::Code {
        match self {
            Self::Store(error) => error.code(),
            Self::Query(error) => error.kind(),
            Self::Language(error) => error.kind.into(),
            Self::Invalid { kind, .. } => *kind,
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
    direct: Option<ReadTarget>,
    execution_options: polylogue_model::query_objects::QueryExecutionOptions,
}
impl PreparedSelection<'_> {
    pub fn query_object(
        &self,
    ) -> Result<polylogue_model::query_objects::QueryObject, SelectionError> {
        Ok(self.plan.query_object()?)
    }
    pub fn plan(&self) -> &Plan {
        &self.plan
    }
    pub fn direct_target(&self) -> Option<&ReadTarget> {
        self.direct.as_ref()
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
    ) -> Result<Option<Arc<crate::vectors::Similarity>>, SelectionError> {
        self.program.ranking(reader, near)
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
    fn check_owner(&self, reader: &Reader<'_>) -> Result<(), SelectionError> {
        check_selection_owner(self.reader, &self.scope, reader)
    }
}
/// A population already chosen by the caller. It cannot execute a query.
pub struct FixedSelection<'read> {
    reader: usize,
    pinned: std::marker::PhantomData<&'read ()>,
    scope: ReadScopeToken,
    query_id: QueryId,
    saved_definition: Option<ResolvedDefinition>,
    clock: query_language::time::Clock,
    targets: Vec<ReadTarget>,
}

impl FixedSelection<'_> {
    pub fn references(&self) -> Vec<Reference> {
        self.targets.iter().map(ReadTarget::reference).collect()
    }

    pub fn query_id(&self) -> QueryId {
        self.query_id
    }

    pub fn saved_definition(&self) -> Option<&ResolvedDefinition> {
        self.saved_definition.as_ref()
    }

    pub fn clock(&self) -> &query_language::time::Clock {
        &self.clock
    }

    fn check_owner(&self, reader: &Reader<'_>) -> Result<(), SelectionError> {
        check_selection_owner(self.reader, &self.scope, reader)
    }
}

fn check_selection_owner(
    owner: usize,
    scope: &ReadScopeToken,
    reader: &Reader<'_>,
) -> Result<(), SelectionError> {
    scope.check()?;
    if owner != std::ptr::from_ref(reader).cast::<()>() as usize
        || !scope.same(&reader.scope_token())
    {
        return Err(SelectionError::invalid(
            polylogue_model::Code::ScopeChanged,
            "selection belongs to another reader or access scope",
        ));
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct SelectionRow {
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

impl Reader<'_> {
    /// Bind a query at its declared grain using this Reader's immutable definitions.
    /// Execution options and the captured clock stay outside the query's identity.
    pub fn prepare_query_plan(
        &self,
        text: &str,
        options: &Options,
    ) -> Result<Plan, SelectionError> {
        let conn = self.conn()?;
        let plan = prepare_query_plan_on(conn, conn, text, &options.bindings(), None);
        self.conn()?;
        plan
    }
    /// Evaluate the full row selection, including an atomic unit-row
    /// range. Read-target source grouping is a separate presentation input.
    pub fn prepare_query_selection<'read>(
        &'read self,
        text: &str,
        options: &Options,
    ) -> Result<PreparedSelection<'read>, SelectionError> {
        self.with_clock(&options.clock, || {
            let plan = self.prepare_query_plan(text, options)?;
            let program = self.lower_plan(&plan, options)?;
            self.validate_selection(&program)?;
            self.finish_selection(plan, program, None, options)
        })
    }

    /// Resolve names and references once against this pinned read. Incoming
    /// saved query and saved result maps are replaced with the Reader snapshot.
    pub fn prepare_selection<'read>(
        &'read self,
        target: &str,
        options: &Options,
    ) -> Result<PreparedSelection<'read>, SelectionError> {
        self.with_clock(&options.clock, || {
            self.prepare_selection_scoped(target, options)
        })
    }
    fn prepare_selection_scoped<'read>(
        &'read self,
        target: &str,
        options: &Options,
    ) -> Result<PreparedSelection<'read>, SelectionError> {
        if matches!(Reference::parse(target), Ok(Reference::Run(_))) {
            return self.prepare_query_selection(target, options);
        }
        self.check()?;
        let scope = self.scope_token();
        scope.check()?;
        let bindings = self.selection_definitions(target, &options.origins)?;
        let direct = match Reference::parse(target)
            .ok()
            .filter(|reference| reference_unit(reference).is_some())
        {
            Some(reference) => Some(reference),
            None => {
                let parsed = polylogue_query::parse::with_catalog(target, &bindings.catalog())?;
                direct_reference(&parsed)?
            }
        };
        let direct = direct
            .map(|reference| self.bind_direct_reference(reference))
            .transpose()?;
        if let Some(target) = &direct {
            let mut params = Vec::new();
            // A reference outside its unit's membership names no stored row.
            let present = match membership(target_unit(target), &target.reference(), &mut params)? {
                Some(members) => !self
                    .query(&format!("SELECT 1 FROM ({members}) LIMIT 1"), &params)?
                    .is_empty(),
                None => false,
            };
            if !present {
                return Err(SelectionError::invalid(
                    polylogue_model::Code::NotFound,
                    "referenced source is unavailable",
                ));
            }
        }
        let addressed = direct.as_ref().map(reference_query);
        let plan = polylogue_query::plan::prepare(
            addressed.as_deref().unwrap_or(target),
            &bindings,
            |_| Ok(()),
        )?;
        let mut current = options.clone();
        current.saved_results = bindings.saved_results;
        let mut program = crate::query::lower(&plan, &current)?;
        self.validate_selection(&program)?;
        program.query = target.to_owned();
        self.finish_selection(plan, program, direct, options)
    }

    /// Bind accepted references to this reader without building a SQL
    /// selection. The plan supplies only the reading's question and identity.
    pub fn prepare_fixed_selection<'read>(
        &'read self,
        text: &str,
        references: &[Reference],
        options: &Options,
        accepted: Option<&polylogue_model::query_objects::RerunBinding>,
    ) -> Result<FixedSelection<'read>, SelectionError> {
        let (query_id, saved_definition) = match (references.is_empty(), accepted) {
            (false, _) => (polylogue_query::plan::reference_union_id(references)?, None),
            (true, Some(accepted)) => {
                let ast = &accepted.bound_ast;
                let root = match &ast.source {
                    polylogue_query::ast::Source::Saved {
                        name,
                        condition: None,
                        ..
                    } if ast.attach.is_empty() && ast.transforms.is_empty() => Some(name.as_str()),
                    _ => None,
                };
                let definition = root
                    .and_then(|root| {
                        accepted
                            .definitions
                            .iter()
                            .find(|definition| definition.query_id.to_string() == root)
                    })
                    .map(|definition| ResolvedDefinition {
                        name: definition.name.clone(),
                        revision: definition.revision.clone(),
                        root: definition.root.clone(),
                        query_id: definition.query_id,
                    });
                (accepted.context.query, definition)
            }
            (true, None) => {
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
        self.fixed_selection(references, query_id, saved_definition, &options.clock)
    }

    /// Compose an already accepted population using the current reader.
    pub fn prepare_bound_population<'read>(
        &'read self,
        references: &[Reference],
        identity: QueryId,
        clock: &query_language::time::Clock,
    ) -> Result<FixedSelection<'read>, SelectionError> {
        self.fixed_selection(references, identity, None, clock)
    }

    fn fixed_selection<'read>(
        &'read self,
        references: &[Reference],
        query_id: QueryId,
        saved_definition: Option<ResolvedDefinition>,
        clock: &query_language::time::Clock,
    ) -> Result<FixedSelection<'read>, SelectionError> {
        let scope = self.scope_token();
        let targets = references
            .iter()
            .cloned()
            .map(|reference| self.bind_direct_reference(reference))
            .collect::<Result<_, _>>()?;
        scope.check()?;
        Ok(FixedSelection {
            reader: std::ptr::from_ref(self).cast::<()>() as usize,
            pinned: std::marker::PhantomData,
            scope,
            query_id,
            saved_definition,
            clock: clock.clone(),
            targets,
        })
    }

    /// The one point where a selected reference becomes a read target: an
    /// annotation family binds its current revision, other kinds are refused.
    fn bind_direct_reference(&self, reference: Reference) -> Result<ReadTarget, SelectionError> {
        let reference = match reference {
            Reference::Annotation(revision) if revision.revision.is_none() => {
                let row = self.annotation(&revision)?.ok_or_else(|| {
                    SelectionError::invalid(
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
            SelectionError::invalid(polylogue_model::Code::InvalidQuery, error.to_string())
        })
    }

    fn finish_selection<'read>(
        &'read self,
        plan: Plan,
        program: Program,
        direct: Option<ReadTarget>,
        options: &Options,
    ) -> Result<PreparedSelection<'read>, SelectionError> {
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
        ]);
        let mut context = CursorContext {
            query: plan.query_id(),
            clock: options.clock.clone(),
            resolved_times: program.resolved_times.clone(),
            random_seed: options.random_seed.unwrap_or(0),
            read_positions: BTreeMap::from([
                ("index_instance".into(), position.index_instance),
                ("index".into(), position.index.to_string()),
                ("inputs".into(), position.inputs.to_string()),
                ("authored".into(), position.authored.to_string()),
                ("queries".into(), position.queries.to_string()),
                (
                    "index_file".into(),
                    format!("{}:{}", index_file.0, index_file.1),
                ),
            ]),
            versions,
        };
        crate::query::continuation::compact_resolved_times(&mut context)?;
        scope.check()?;
        Ok(PreparedSelection {
            reader: std::ptr::from_ref(self).cast::<()>() as usize,
            visiting: std::cell::Cell::new(false),
            pinned: std::marker::PhantomData,
            plan,
            program,
            scope,
            context,
            direct,
            execution_options: crate::query::execute::options_snapshot(options, false, None)?,
        })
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
    ) -> Result<Vec<SessionField>, SelectionError> {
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
            saved: Default::default(),
            fields: fields.iter().map(|field| (*field).to_owned()).collect(),
            saved_results: Default::default(),
            conversation_session: None,
        };
        let prepared = match self
            .prepare_selection(&Reference::Session(session.clone()).to_string(), &options)
        {
            Ok(prepared) => prepared,
            Err(error) if error.code() == polylogue_model::Code::NotFound => {
                return Ok(Vec::new());
            }
            Err(error) => return Err(error),
        };
        let mut row = None;
        if fields == SESSION_RESPONSE_FIELDS {
            // A stored ID can still be a stub. Let the selection program
            // choose the row, just as it does for the individual fields.
            let keys = self.query_keys(
                prepared.program(),
                crate::query::execute::QueryPopulation::Answer,
            )?;
            if let Some(&pk) = keys.first() {
                row = self
                    .query(
                        &crate::query::fields::session_responses(),
                        &[SqlValue::Int(pk)],
                    )?
                    .pop();
                if let Some(row) = &mut row {
                    crate::query::execute::present(prepared.program(), row)?;
                }
            }
            prepared.scope.check()?;
        } else {
            self.visit_query_values(prepared.program(), None, |value| {
                row = Some(value);
                Ok::<_, SelectionError>(ControlFlow::Break(()))
            })?;
        }
        let Some(row) = row else {
            return Ok(Vec::new());
        };
        Ok(prepared
            .program()
            .columns
            .iter()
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

    /// The provider page of a web-chat session, when its origin declares
    /// conversation pages.
    pub fn conversation_url(session: &SessionId) -> Option<String> {
        polylogue_sources::origin::conversation_url(session)
    }

    /// Decode one row at a time. A callback break stops SQLite immediately;
    /// no previous body or complete answer is built to seek a page.
    pub fn visit_selection<E>(
        &self,
        selection: &PreparedSelection<'_>,
        from: crate::read::VisitFrom<&OrderPosition>,
        near: Option<&NearFn<'_>>,
        mut visit: impl FnMut(SelectionRow) -> Result<ControlFlow<()>, E>,
    ) -> Result<(), E>
    where
        E: From<SelectionError>,
    {
        self.in_selection_context(selection, near, || {
            use crate::read::VisitFrom;
            let (after, reverse) = match from {
                VisitFrom::First => (None, false),
                VisitFrom::At(at) if selection.direct.is_none() => {
                    (self.row_before(selection, at).map_err(E::from)?, false)
                }
                VisitFrom::At(_) => (None, false),
                VisitFrom::After(after) => (Some(after.values.clone()), false),
                VisitFrom::Before(_) if selection.direct.is_some() => return Ok(()),
                VisitFrom::Before(before) => (Some(before.values.clone()), true),
                VisitFrom::Last => (None, true),
            };
            self.visit_selection_scoped_in_direction(
                selection,
                after.as_deref(),
                reverse,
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
        E: From<SelectionError>,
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
                    E::from(SelectionError::invalid(
                        polylogue_model::Code::InvalidQuery,
                        "fixed population cursor has no row position",
                    ))
                })?;
            if selection
                .targets
                .get(index)
                .is_none_or(|target| target.reference().to_string() != at.row_identity)
            {
                return Err(E::from(SelectionError::invalid(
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
            self.check()
                .map_err(SelectionError::from)
                .map_err(E::from)?;
            selection
                .scope
                .check()
                .map_err(SelectionError::from)
                .map_err(E::from)?;
            if visit(SelectionRow {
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
    ) -> Result<bool, SelectionError> {
        selection.check_owner(self)?;
        for target in &selection.targets {
            let outer = target.reference();
            if &outer == reference || self.selection_reference_contains(&outer, reference)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn visit_selection_scoped_in_direction<E>(
        &self,
        selection: &PreparedSelection<'_>,
        after: Option<&[serde_json::Value]>,
        reverse: bool,
        visit: &mut impl FnMut(SelectionRow) -> Result<ControlFlow<()>, E>,
    ) -> Result<(), E>
    where
        E: From<SelectionError>,
    {
        let _visit = VisitGuard {
            previous: selection.visiting.replace(true),
            cell: &selection.visiting,
        };
        selection.check_owner(self).map_err(E::from)?;
        // The enclosing selection context has validated the program once.
        let program = &selection.program;
        self.visit_page(program, after, None, reverse, -1, |mut row| {
            selection
                .scope
                .check()
                .map_err(SelectionError::from)
                .map_err(E::from)?;
            let order = program
                .order
                .iter()
                .map(|key| row[&key.column].clone())
                .collect::<Vec<_>>();
            let target = selection
                .direct
                .clone()
                .or_else(|| row_target(program, &row));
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
            crate::query::execute::present(program, &mut row).map_err(E::from)?;
            let flow = visit(SelectionRow {
                target,
                values: row,
                identity,
                aggregates,
                position: OrderPosition {
                    values: order,
                    row_identity,
                },
            })?;
            // A direct reference selects its one row.
            Ok(if selection.direct.is_some() {
                ControlFlow::Break(())
            } else {
                flow
            })
        })
    }

    fn in_selection_context<T, E>(
        &self,
        selection: &PreparedSelection<'_>,
        near: Option<&NearFn<'_>>,
        run: impl FnOnce() -> Result<T, E>,
    ) -> Result<T, E>
    where
        E: From<SelectionError>,
    {
        selection.check_owner(self).map_err(E::from)?;
        self.validate_selection(&selection.program)
            .map_err(E::from)?;
        self.with_query_context(&selection.program, near, || {
            let result = run();
            selection
                .scope
                .check()
                .map_err(SelectionError::from)
                .map_err(E::from)?;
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
            let session = SessionId::parse(&id).map_err(|_| {
                StoreError::internal("a message membership has an invalid session identity")
            })?;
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
        near: Option<&NearFn<'_>>,
    ) -> Result<bool, SelectionError> {
        if selection.visiting.get() {
            return self.selection_contains_scoped(selection, reference);
        }
        self.in_selection_context(selection, near, || {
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
    ) -> Result<bool, SelectionError> {
        selection.check_owner(self)?;
        if selection.program.near.is_some() && !selection.visiting.get() {
            return Err(SelectionError::invalid(
                polylogue_model::Code::Embed,
                "ranked membership needs the active selection visit",
            ));
        }
        if selection.program.shape != Shape::Rows {
            return Err(SelectionError::invalid(
                polylogue_model::Code::InvalidQuery,
                "grouped or summarized rows have no member records",
            ));
        }
        if let Some(direct) = &selection.direct {
            let direct = direct.reference();
            if &direct == reference {
                return Ok(true);
            }
            if matches!(direct, Reference::MessageRange { .. }) {
                return self.selection_reference_contains(&direct, reference);
            }
        }
        let mut params = values(&selection.program.params);
        let Some(predicate) = membership(selection.program.unit, reference, &mut params)? else {
            return Ok(false);
        };
        let sql = format!(
            "SELECT EXISTS(SELECT 1 FROM ({}) selected WHERE selected._pk IN ({predicate})) AS present",
            selection
                .program
                .statements
                .members(selection.program.counts_near)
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
    ) -> Result<bool, SelectionError> {
        let mut params = vec![];
        let Some(outer) = membership(Unit::Messages, outer, &mut params)? else {
            return Ok(false);
        };
        let Some(inner) = membership(Unit::Messages, inner, &mut params)? else {
            return Ok(false);
        };
        Ok(self.query(&format!("SELECT EXISTS(SELECT 1 FROM ({outer}) a JOIN ({inner}) b ON a.pk=b.pk) AS present"),&params)?.first().and_then(|row|row["present"].as_i64())==Some(1))
    }
    pub fn validate_selection(&self, program: &Program) -> Result<(), SelectionError> {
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
                    return Err(SelectionError::Invalid {
                        kind: polylogue_model::Code::NotFound,
                        message: format!(
                            "no session or message has an ID starting {:?}",
                            check.word
                        ),
                    });
                }
                _ => {
                    return Err(SelectionError::Store(StoreError::Ambiguous {
                        reference: check.word.clone(),
                        candidates: ids,
                    }));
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
    ) -> Result<polylogue_query::Bindings, SelectionError> {
        let conn = self.conn()?;
        let values = prepare::named_definitions(conn, conn, text, origins, None);
        self.conn()?;
        values
    }

    /// Lower a plan against the saved results it reads as this snapshot holds
    /// them: lowering checks each against the plan's bound columns.
    pub fn lower_plan(&self, plan: &Plan, options: &Options) -> Result<Program, SelectionError> {
        let conn = self.conn()?;
        let mut options = options.clone();
        options.saved_results = saved_results_named(
            conn,
            plan.bindings().saved_results.keys().map(String::as_str),
        )?;
        self.conn()?;
        Ok(crate::query::lower(plan, &options)?)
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
        Some(identities) if identities.get().starts_with('[') => Some(
            serde_json::from_str(identities.get())
                .map_err(|error| damaged("identities", &error))?,
        ),
        _ => None,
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
fn direct_reference(
    query: &polylogue_query::ast::Query,
) -> Result<Option<Reference>, SelectionError> {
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
                return Err(SelectionError::invalid(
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
                SelectionError::invalid(polylogue_model::Code::InvalidQuery, error.to_string())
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
fn reference_query(target: &ReadTarget) -> String {
    format!(
        "{} where {}",
        target_unit(target).name(),
        reference_atom(target)
    )
}

fn identity_target(unit: Unit, values: &[Value]) -> Option<ReadTarget> {
    let text = |at: usize| values.get(at)?.as_str();
    match unit {
        Unit::Sessions => SessionId::parse(text(0)?).ok().map(ReadTarget::Session),
        Unit::Messages => MessageId::parse(text(0)?).ok().map(ReadTarget::Message),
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
) -> Result<Option<String>, SelectionError> {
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
