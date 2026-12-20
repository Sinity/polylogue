//! Stored queries (query objects), their runs and run outcomes.

use crate::ConnExt as _;
use crate::row::{Rows as _, row};
use crate::{Reader, Result, StoreError};
use polylogue_model::query_objects::{
    ExecutionBinding, QueryEdge, QueryObject, QueryRun, QueryRunOutcome, RunBinding,
};
use query_language::identity::{QueryId, query_id_from_normal_form};
use rusqlite::{Connection, OptionalExtension, params};
use std::collections::BTreeMap;

fn query_id(
    normal_form: &serde_json::Value,
    parameters: &BTreeMap<String, String>,
) -> Result<QueryId> {
    query_id_from_normal_form(normal_form, parameters)
        .map_err(|error| crate::StoreError::internal(error.to_string()))
}

pub(crate) fn validate_object(object: &QueryObject) -> Result<()> {
    polylogue_query::plan::validate_object(object)
        .map_err(|error| crate::StoreError::internal(error.to_string()))?;
    validate_integrity(object)
}

pub(crate) fn validate_integrity(object: &QueryObject) -> Result<()> {
    if query_id(&object.normal_form, &object.parameters)? != object.id {
        return Err(crate::StoreError::internal(
            "query hash does not identify its normal form",
        ));
    }
    let mut definitions = BTreeMap::new();
    for definition in &object.definitions {
        if query_id(&definition.normal_form, &definition.parameters)? != definition.query_id {
            return Err(crate::StoreError::internal(
                "query definition hash does not identify its normal form",
            ));
        }
        if let Some(prior) = definitions.insert(definition.query_id.to_string(), definition)
            && prior != definition
        {
            return Err(crate::StoreError::internal(
                "one query definition has conflicting saved bodies",
            ));
        }
    }
    for dependency in &object.dependencies {
        if !definitions.contains_key(&dependency.to_string()) {
            return Err(crate::StoreError::internal(
                "a query dependency has no saved definition",
            ));
        }
    }
    for edge in &object.edges {
        match edge {
            QueryEdge::Saved { query } | QueryEdge::Combine { query } | QueryEdge::In { query }
                if !object.dependencies.contains(query) =>
            {
                return Err(crate::StoreError::internal(
                    "a composition edge has no saved query dependency",
                ));
            }
            QueryEdge::Result { result } if result.is_empty() => {
                return Err(crate::StoreError::internal(
                    "a query composition edge has an empty result identity",
                ));
            }
            _ => {}
        }
    }
    Ok(())
}

/// Saved result schemas must agree with the column metadata readers bind.
pub(crate) fn validate_result_bindings(conn: &Connection, object: &QueryObject) -> Result<()> {
    let outputs = object.source_outputs.iter().chain(
        object
            .definitions
            .iter()
            .flat_map(|definition| &definition.source_outputs),
    );
    let result_outputs: Vec<_> = outputs
        .filter(|output| {
            matches!(
                output.source,
                query_language::catalog::OutputSource::Result { .. }
            )
        })
        .collect();
    if result_outputs.is_empty() {
        return Ok(());
    }
    // Only the saved results these outputs name are read.
    let ids: Vec<&str> = result_outputs
        .iter()
        .filter_map(|output| match &output.source {
            query_language::catalog::OutputSource::Result { reference, .. } => {
                Some(reference.strip_prefix("result:").unwrap_or(reference))
            }
            _ => None,
        })
        .collect();
    let saved_results = crate::selection::saved_results_named(conn, ids)?;
    let bindings = polylogue_query::Bindings {
        saved_results,
        ..Default::default()
    };
    let catalog = bindings.catalog();
    for output in result_outputs {
        let query_language::catalog::OutputSource::Result { reference, .. } = &output.source else {
            unreachable!()
        };
        let Some(bound) = catalog
            .source_outputs
            .iter()
            .find(|candidate| candidate.source == output.source)
        else {
            return Err(StoreError::NotFound(format!(
                "stored result schema {reference}"
            )));
        };
        if bound.schema != output.schema {
            return Err(crate::StoreError::internal(format!(
                "saved result schema {reference} differs from its bound column metadata"
            )));
        }
    }
    Ok(())
}

pub(crate) fn validate_run(run: &QueryRun) -> Result<()> {
    if run.machine.trim().is_empty() {
        return Err(crate::StoreError::internal(
            "a query run requires its accepting machine",
        ));
    }
    match &run.binding {
        RunBinding::Original { execution } => validate_execution(run, execution),
        RunBinding::FixedRead { population } => {
            if run.query_id.is_some() || population.references.is_empty() {
                return Err(StoreError::internal(
                    "a fixed read requires a population and no query",
                ));
            }
            for reference in &population.references {
                polylogue_model::read::ReadTarget::try_from(reference.clone())
                    .map_err(|error| StoreError::internal(error.to_string()))?;
            }
            Ok(())
        }
        RunBinding::OriginalObject { execution } => {
            if run.query_id.is_some() {
                return Err(crate::StoreError::internal("an object read has no query"));
            }
            execution
                .validate()
                .map_err(|error| crate::StoreError::internal(error.to_string()))
        }
    }
}
fn validate_execution(run: &QueryRun, execution: &ExecutionBinding) -> Result<()> {
    if Some(execution.replay.context.query) != run.query_id {
        return Err(crate::StoreError::internal(
            "a recorded run refers to a different query",
        ));
    }
    for (key, expected) in [
        ("index_instance", run.read_position.index_instance.clone()),
        ("index", run.read_position.index.to_string()),
        ("inputs", run.read_position.inputs.to_string()),
        ("authored", run.read_position.authored.to_string()),
        ("queries", run.read_position.queries.to_string()),
    ] {
        if execution
            .replay
            .context
            .read_positions
            .get(key)
            .is_some_and(|recorded| recorded != &expected)
        {
            return Err(crate::StoreError::internal(
                "a recorded run carries conflicting archive positions",
            ));
        }
    }
    execution
        .validate_presentation()
        .map_err(|error| crate::StoreError::internal(error.to_string()))?;
    Ok(())
}

pub(crate) fn equivalent(left: &QueryObject, right: &QueryObject) -> bool {
    // Spans and display aliases may differ. The typed closure and the
    // declarations of saved results it reads are evidence beyond the
    // top-level normal form. The declarations of the built-in sources are
    // the catalog of the build that first stored the question: a later build
    // that adds a field or rewords its help asks the same question.
    left.id == right.id
        && left.normal_form == right.normal_form
        && left.parameters == right.parameters
        && stored_outputs(&left.source_outputs) == stored_outputs(&right.source_outputs)
        && left.edges == right.edges
        && left.dependencies == right.dependencies
        && left.definitions.len() == right.definitions.len()
        && left
            .definitions
            .iter()
            .zip(&right.definitions)
            .all(|(a, b)| {
                a.query_id == b.query_id
                    && a.normal_form == b.normal_form
                    && a.parameters == b.parameters
                    && stored_outputs(&a.source_outputs) == stored_outputs(&b.source_outputs)
            })
}

/// Whether both records carry the same source declarations, the build's
/// catalog included.
fn same_catalog(left: &QueryObject, right: &QueryObject) -> bool {
    left.source_outputs == right.source_outputs
        && left
            .definitions
            .iter()
            .zip(&right.definitions)
            .all(|(a, b)| a.source_outputs == b.source_outputs)
}

/// The source declarations a stored saved result fixes, rather than the
/// build's catalog.
fn stored_outputs(
    outputs: &[polylogue_model::query_objects::SourceOutput],
) -> Vec<&polylogue_model::query_objects::SourceOutput> {
    outputs
        .iter()
        .filter(|output| {
            matches!(
                output.source,
                query_language::catalog::OutputSource::Result { .. }
            )
        })
        .collect()
}

/// The outcome stored for a run.
fn stored_run_outcome(
    conn: &Connection,
    id: &polylogue_model::RunId,
) -> Result<Option<QueryRunOutcome>> {
    let body: Option<Vec<u8>> = conn.scalar_optional(
        "SELECT outcome_record FROM queries.query_run WHERE id=?1 AND outcome_record IS NOT NULL",
        [id.as_str()],
    )?;
    body.map(|body| crate::encoding::unpack_json(&body))
        .transpose()
}

fn pack(value: &impl serde::Serialize) -> Result<Vec<u8>> {
    Ok(crate::encoding::pack_bytes(&serde_json::to_vec(value)?)?)
}

/// Stores a query and its dependencies in the caller's queries.db transaction.
/// Return a different selected body so the authored writer can check its own view.
pub(crate) fn apply_object(
    conn: &Connection,
    object: &QueryObject,
    commit_number: i64,
) -> Result<Option<QueryObject>> {
    validate_integrity(object)?;
    if commit_number <= 0 {
        return Err(StoreError::internal(
            "query commit position must be positive",
        ));
    }
    let id = object.id.to_string();
    if let Some(bytes) = conn
        .scalar_optional::<Vec<u8>>("SELECT definition FROM queries.query WHERE hash=?1", [&id])?
    {
        let existing: QueryObject = crate::encoding::unpack_json(&bytes)?;
        if existing == *object {
            return Ok(None);
        }
        if !equivalent(&existing, object) {
            return Err(StoreError::Conflict(format!("query:{id}")));
        }
        if !same_catalog(&existing, object) {
            // The stored record keeps the catalog of the build that first
            // asked; this build runs the question with its own.
            return Ok(None);
        }
        validate_object(&existing)?;
        validate_result_bindings(conn, &existing)?;
        return Ok(Some(existing));
    }
    conn.execute(
        "INSERT INTO queries.query(hash,normal_form,definition,commit_number) VALUES (?1,?2,?3,?4)",
        params![
            id,
            serde_json::to_string(&object.normal_form)?,
            pack(object)?,
            commit_number,
        ],
    )?;
    for edge in &object.edges {
        let depends_on = match edge {
            QueryEdge::Saved { query } | QueryEdge::Combine { query } | QueryEdge::In { query } => {
                format!("query:{query}")
            }
            QueryEdge::Result { result } => format!("result:{result}"),
        };
        let kind = edge.kind().as_str();
        conn.execute(
            "INSERT OR IGNORE INTO queries.query_dependency(query,depends_on,kind,detail) VALUES (?1,?2,?3,?4)",
            params![id, depends_on, kind, pack(edge)?],
        )?;
    }
    Ok(None)
}

struct StoredExecution {
    binding_hash: Option<String>,
    run_hash: Option<String>,
    body: Option<Vec<u8>>,
}

/// Stores a run's begin record. Either record of a run may be stored first.
pub(crate) fn apply_run(conn: &Connection, run: &QueryRun, commit_number: i64) -> Result<()> {
    validate_run(run)?;
    let binding_hash = run.binding_hash()?.to_string();
    let run_hash = run.record_hash()?.to_string();
    let existing: Option<StoredExecution> = conn
        .query_row(
            "SELECT binding_hash,run_hash,begin_record FROM queries.query_run WHERE id=?1",
            [run.id.as_str()],
            |row| {
                Ok(StoredExecution {
                    binding_hash: row.get(0)?,
                    run_hash: row.get(1)?,
                    body: row.get(2)?,
                })
            },
        )
        .optional()?;
    if let Some(StoredExecution {
        binding_hash: hash,
        run_hash: intent_hash,
        body,
    }) = existing
    {
        if hash.as_ref().is_some_and(|hash| hash != &binding_hash)
            || intent_hash.as_ref().is_some_and(|hash| hash != &run_hash)
        {
            return Err(StoreError::Conflict(format!("run:{}", run.id)));
        }
        if let Some(body) = body {
            let existing: QueryRun = crate::encoding::unpack_json(&body)?;
            return if existing == *run {
                Ok(())
            } else {
                Err(StoreError::Conflict(format!("run:{}", run.id)))
            };
        }
    }
    let query_reference = match &run.binding {
        RunBinding::OriginalObject { execution } => Some(execution.reference.to_string()),
        _ => None,
    };
    conn.execute(
        "INSERT INTO queries.query_run(id,binding_hash,run_hash,query,started_at,read_position,author,via,commit_number,begin_record,query_reference) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11) ON CONFLICT(id) DO UPDATE SET binding_hash=excluded.binding_hash,run_hash=excluded.run_hash,query=excluded.query,query_reference=excluded.query_reference,started_at=excluded.started_at,read_position=excluded.read_position,author=excluded.author,via=excluded.via,commit_number=excluded.commit_number,begin_record=excluded.begin_record",
        params![run.id.as_str(),binding_hash,run_hash,run.query_id.map(|query_id| query_id.to_string()),run.at.unix_ms(),run.read_position.to_string(),serde_json::to_string(&run.authorship.author)?,run.authorship.via.as_str(),commit_number,pack(run)?,query_reference],
    )?;
    Ok(())
}

pub(crate) fn validate_run_outcome(outcome: &QueryRunOutcome) -> Result<()> {
    if outcome.exact && outcome.count.is_none() {
        return Err(crate::StoreError::internal(
            "an exact run outcome requires a known count",
        ));
    }
    if let polylogue_model::query_objects::RunOutcome::Error { kind } = &outcome.outcome
        && kind.is_empty()
    {
        return Err(crate::StoreError::internal(
            "a failed query run requires its error kind",
        ));
    }
    Ok(())
}

pub(crate) fn apply_run_outcome(conn: &Connection, outcome: &QueryRunOutcome) -> Result<()> {
    validate_run_outcome(outcome)?;
    let hash = outcome.binding_hash.to_string();
    let existing: Option<StoredExecution> = conn
        .query_row(
            "SELECT binding_hash,run_hash,outcome_record FROM queries.query_run WHERE id=?1",
            [outcome.run.as_str()],
            |row| {
                Ok(StoredExecution {
                    binding_hash: row.get(0)?,
                    run_hash: row.get(1)?,
                    body: row.get(2)?,
                })
            },
        )
        .optional()?;
    if let Some(StoredExecution {
        binding_hash: existing_hash,
        run_hash: intent_hash,
        body,
    }) = existing
    {
        if existing_hash.as_ref().is_some_and(|known| known != &hash)
            || intent_hash
                .as_ref()
                .is_some_and(|known| known != &outcome.run_hash.to_string())
        {
            return Err(StoreError::Conflict(format!("run:{}", outcome.run)));
        }
        if let Some(body) = body {
            let existing: QueryRunOutcome = crate::encoding::unpack_json(&body)?;
            return if existing == *outcome {
                Ok(())
            } else {
                Err(StoreError::Conflict(format!("run outcome:{}", outcome.run)))
            };
        }
    }
    conn.execute(
        "INSERT INTO queries.query_run(id,binding_hash,run_hash,outcome,count,exact,finished_at,outcome_record) VALUES (?1,?2,?3,?4,?5,?6,?7,?8) ON CONFLICT(id) DO UPDATE SET outcome=excluded.outcome,count=excluded.count,exact=excluded.exact,finished_at=excluded.finished_at,outcome_record=excluded.outcome_record",
        params![outcome.run.as_str(),hash,outcome.run_hash.to_string(),serde_json::to_string(&outcome.outcome)?,outcome.count.map(|count|count.to_string()),outcome.exact,outcome.at.unix_ms(),pack(outcome)?],
    )?;
    Ok(())
}

fn prefix(prefix: &str) -> Result<String> {
    if !polylogue_model::is_query_hash(prefix) {
        return Err(polylogue_model::Reason::BadQueryHash {
            prefix: prefix.into(),
        }
        .into());
    }
    Ok(prefix.to_owned())
}

pub(crate) fn lookup_run(
    conn: &Connection,
    id: &polylogue_model::RunId,
) -> Result<Option<QueryRun>> {
    let body: Option<Vec<u8>> = conn.scalar_optional(
        "SELECT begin_record FROM queries.query_run WHERE id=?1 AND begin_record IS NOT NULL",
        [id.as_str()],
    )?;
    body.map(|body| crate::encoding::unpack_json(&body))
        .transpose()
}

/// The stored query object whose hash starts with `key`, for readers and for
/// a write that names a saved query. The caller keeps its scope guard.
pub(crate) fn query_object_on(conn: &Connection, key: &str) -> Result<Option<QueryObject>> {
    let key = prefix(key)?;
    let mut found = BTreeMap::<String, QueryObject>::new();
    let mut statement = conn.prepare(
        "SELECT hash,definition FROM queries.query WHERE hash LIKE ?1 || '%' ORDER BY hash LIMIT 2",
    )?;
    let bodies = statement.query_map([&key], |row| <(String, Vec<u8>)>::try_from(row))?;
    for body in bodies {
        let (stored, body) = body?;
        found.insert(stored, crate::encoding::unpack_json(&body)?);
    }
    if found.len() > 1 {
        return Err(crate::StoreError::Ambiguous {
            reference: format!("query:{key}"),
            candidates: found.keys().map(|id| format!("query:{id}")).collect(),
        });
    }
    Ok(found.into_values().next())
}

impl Reader<'_> {
    /// Visit the names that were supplied, without executing the question
    /// again or decoding its request envelope, dependencies and presentation.
    pub(crate) fn visit_recent_names(
        &self,
        since: i64,
        mut visit: impl FnMut(i64, &polylogue_model::Reference) -> Result<()>,
    ) -> Result<()> {
        use polylogue_model::query_objects::{FixedReadPopulation, QueryExecutionOptions};
        use serde::Deserialize;

        // Project the begin record. A query's syntax is shared across runs,
        // but each accepted population belongs to just one execution.
        #[derive(Deserialize)]
        struct Begin<'a> {
            query_id: Option<QueryId>,
            #[serde(borrow)]
            binding: Binding<'a>,
        }
        #[derive(Deserialize)]
        struct Binding<'a> {
            population: Option<FixedReadPopulation>,
            #[serde(borrow)]
            execution: Option<Execution<'a>>,
        }
        #[derive(Deserialize)]
        struct Execution<'a> {
            query_options: QueryExecutionOptions,
            #[serde(borrow)]
            replay: Replay<'a>,
        }
        #[derive(Deserialize)]
        struct Replay<'a> {
            #[serde(borrow)]
            bound_ast: &'a serde_json::value::RawValue,
        }

        // Check the cutoff in the covering index before fetching a body.
        // Object reads address the stored request or run, not its contents.
        let mut runs = self.conn()?.prepare(
            "SELECT recent.started_at, r.begin_record
             FROM queries.query_run recent INDEXED BY query_run_query
             CROSS JOIN queries.query_run r ON r.id=recent.id
             WHERE recent.started_at >= ?1 AND r.query_reference IS NULL
             ORDER BY recent.query DESC, recent.started_at DESC",
        )?;
        let mut rows = runs.query([since])?;
        let mut previous = None;
        while let Some(row) = rows.next()? {
            self.check()?;
            let at = row.get(0)?;
            let packed = row.get_ref(1)?.as_blob().map_err(StoreError::stored_data)?;
            let bytes = crate::encoding::unpack_bytes(packed)?;
            let begin: Begin<'_> = serde_json::from_slice(&bytes)?;
            let references = match (
                begin.query_id,
                begin.binding.population,
                begin.binding.execution,
            ) {
                (None, Some(population), None) => population.references,
                (Some(query_id), None, Some(execution)) => {
                    if let Some(references) = execution.query_options.references {
                        references
                    } else {
                        if previous == Some(query_id) {
                            continue;
                        }
                        previous = Some(query_id);
                        let query = crate::encoding::read_json(
                            execution.replay.bound_ast.get().as_bytes(),
                        )?;
                        polylogue_query::plan::named_references(query)
                    }
                }
                _ => return Err(StoreError::stored_data("invalid query run binding")),
            };
            for reference in &references {
                self.check()?;
                visit(at, reference)?;
            }
        }
        self.check()
    }

    pub fn query_object(&self, key: &str) -> Result<Option<QueryObject>> {
        let found = query_object_on(self.conn()?, key)?;
        self.check()?;
        Ok(found)
    }

    pub fn query_run(&self, id: &polylogue_model::RunId) -> Result<Option<QueryRun>> {
        let found = lookup_run(self.conn()?, id)?;
        self.check()?;
        Ok(found)
    }

    /// Retrieve a fixed population for the principal who accepted it.
    /// Returning references here does not grant access to their records.
    pub fn fixed_read_population(
        &self,
        id: &polylogue_model::RunId,
        machine: &str,
        authorship: &polylogue_model::authorship::Authorship,
    ) -> Result<polylogue_model::query_objects::FixedReadPopulation> {
        let unavailable = || StoreError::NotFound(format!("fixed read {id}"));
        let run = self
            .query_run(id)?
            .filter(|run| run.machine == machine && &run.authorship == authorship)
            .ok_or_else(unavailable)?;
        if &run.id != id {
            return Err(StoreError::stored_data(
                "fixed read beginning names another run",
            ));
        }
        validate_run(&run)?;
        match run.binding {
            RunBinding::FixedRead { population } => Ok(population),
            _ => Err(unavailable()),
        }
    }

    pub fn query_run_outcome(
        &self,
        id: &polylogue_model::RunId,
    ) -> Result<Option<QueryRunOutcome>> {
        let found = stored_run_outcome(self.conn()?, id)?;
        self.check()?;
        Ok(found)
    }
}

row! {
    struct RegistrationRow {
        root: String,
        id: String,
    }
    statements {
        // A current execution may not have reached this snapshot. A plain-text
        // claim, even one mentioning the hash, is not a check.
        const EARLIEST = "SELECT root,id FROM authored.annotation
            WHERE kind IN ('saved_query','claim','finding')
              AND created_at < min(?1,coalesce((
                  SELECT started_at FROM queries.query_run WHERE query=?2
                  AND started_at IS NOT NULL ORDER BY started_at,id LIMIT 1
              ),?1))
              AND CASE WHEN json_valid(value) THEN
                 CASE kind WHEN 'saved_query' THEN json_extract(value,'$.hash')=?2
                 ELSE json_extract(value,'$.check.query')=?3 END END
            ORDER BY created_at,id LIMIT 1";
    }
}

impl Reader<'_> {
    /// The run in progress may not yet be visible to its own read snapshot.
    /// Original timestamps, never local commit order, also work after import.
    pub fn registration(
        &self,
        id: QueryId,
        at: polylogue_model::Timestamp,
    ) -> Result<polylogue_model::saved_queries::Registration> {
        use polylogue_model::{Reference, RevisionReference, saved_queries::Registration};
        let conn = self.conn()?;
        let key = id.to_string();
        let question = Reference::Query {
            key: key.clone(),
            parameters: Vec::new(),
        };
        let registered_by = conn
            .maybe(
                &RegistrationRow::EARLIEST,
                params![at.unix_ms(), key, question.to_string()],
            )?
            .map(|row| Reference::Annotation(RevisionReference::exact(row.root, row.id)));
        Ok(Registration {
            question,
            registered_by,
        })
    }
}

#[cfg(test)]
pub(crate) mod tests;
