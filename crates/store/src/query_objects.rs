//! Stored queries (query objects), their runs and run outcomes.

use crate::row::{Rows as _, row};
use crate::{Reader, Result, StoreError};
use polylogue_model::query_objects::{
    ExecutionBinding, QueryEdge, QueryObject, QueryRun, QueryRunOutcome, RunBinding, Unreadable,
};
use query_language::identity::QueryId;
use rusqlite::{Connection, OptionalExtension, params};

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

fn pack(value: &impl serde::Serialize) -> Result<Vec<u8>> {
    Ok(crate::encoding::pack_bytes(&serde_json::to_vec(value)?)?)
}

/// Stores queries in the caller's queries.db transaction, each after those it
/// names. A query already stored is the same query: its identity covers what
/// it means. Only one that could not be read gets its text now.
pub(crate) fn apply_objects(
    conn: &Connection,
    objects: &[QueryObject],
    commit_number: i64,
) -> Result<()> {
    if commit_number <= 0 {
        return Err(StoreError::internal(
            "query commit position must be positive",
        ));
    }
    for object in objects {
        let identity = query_language::identity::query_id_from_normal_form(
            &object.normal_form,
            &object.parameters,
        );
        if identity.map_err(StoreError::internal)? != object.id {
            return Err(StoreError::internal(
                "a query's identity differs from its normal form",
            ));
        }
        store_object(conn, object, commit_number)?;
    }
    Ok(())
}

/// [`apply_objects`] of one query whose identity was checked.
pub(crate) fn store_object(
    conn: &Connection,
    object: &QueryObject,
    commit_number: i64,
) -> Result<()> {
    let id = object.id.to_string();
    conn.execute(
        "INSERT INTO queries.query(hash,normal_form,commit_number,text,parameters) VALUES (?1,?2,?3,?4,?5)
         ON CONFLICT(hash) DO UPDATE SET text=excluded.text,parameters=excluded.parameters,unreadable=NULL
         WHERE text IS NULL",
        params![
            id,
            serde_json::to_string(&object.normal_form)?,
            commit_number,
            object.text,
            serde_json::to_string(&object.parameters)?,
        ],
    )?;
    for edge in &object.edges {
        let depends_on = match edge {
            QueryEdge::Saved { query } | QueryEdge::Combine { query } | QueryEdge::In { query } => {
                format!("query:{query}")
            }
            QueryEdge::Result { result } => format!("result:{result}"),
        };
        conn.execute(
            "INSERT OR IGNORE INTO queries.query_dependency(query,depends_on,kind,detail) VALUES (?1,?2,?3,?4)",
            params![id, depends_on, edge.kind().as_str(), pack(edge)?],
        )?;
    }
    Ok(())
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

row! {
    pub(crate) struct RunRow {
        binding_hash: String,
        run_hash: String,
        begin_record: Option<Vec<u8>>,
        outcome_record: Option<Vec<u8>>,
        unreadable: Option<Unreadable>,
    }
    statements {
        const OF = "SELECT binding_hash,run_hash,begin_record,outcome_record,unreadable
            FROM queries.query_run WHERE id=?1";
    }
}

impl RunRow {
    fn begun(&self, id: &polylogue_model::RunId) -> Result<Option<QueryRun>> {
        if let Some(why) = self.unreadable {
            return Err(cannot_read(format!("run:{id}"), why));
        }
        self.begin_record
            .as_deref()
            .map(crate::encoding::unpack_json)
            .transpose()
    }

    /// The outcome, which belongs to the beginning stored with it: the hashes
    /// it names are those of this row.
    fn ended(&self) -> Result<Option<QueryRunOutcome>> {
        let Some(record) = &self.outcome_record else {
            return Ok(None);
        };
        let outcome: QueryRunOutcome = crate::encoding::unpack_json(record)?;
        validate_run_outcome(&outcome)?;
        if outcome.binding_hash.to_string() != self.binding_hash
            || outcome.run_hash.to_string() != self.run_hash
        {
            return Err(StoreError::stored_data(
                "stored run completion belongs to another execution",
            ));
        }
        Ok(Some(outcome))
    }
}

fn cannot_read(reference: String, why: Unreadable) -> StoreError {
    StoreError::ReferenceUnavailable {
        reference,
        reason: format!("it cannot be read again: {why}"),
    }
}

pub(crate) fn lookup_run(
    conn: &Connection,
    id: &polylogue_model::RunId,
) -> Result<Option<QueryRun>> {
    match conn.maybe(&RunRow::OF, [id.as_str()])? {
        Some(row) => row.begun(id),
        None => Ok(None),
    }
}

row! {
    struct QueryRow {
        hash: String,
        text: Option<String>,
        normal_form: String,
        parameters: Option<String>,
        unreadable: Option<Unreadable>,
    }
    statements {
        const BY_PREFIX = "SELECT hash,text,normal_form,parameters,unreadable
            FROM queries.query WHERE hash LIKE ?1 || '%' ORDER BY hash LIMIT 2";
    }
}

/// The stored query whose hash starts with `key`, for readers and for a write
/// that names a saved query. The caller keeps its scope guard.
pub(crate) fn query_object_on(conn: &Connection, key: &str) -> Result<Option<QueryObject>> {
    let mut found = conn.all(&QueryRow::BY_PREFIX, [prefix(key)?])?;
    if found.len() > 1 {
        return Err(StoreError::Ambiguous {
            reference: format!("query:{key}"),
            candidates: found
                .iter()
                .map(|row| format!("query:{}", row.hash))
                .collect(),
        });
    }
    let Some(row) = found.pop() else {
        return Ok(None);
    };
    if let Some(why) = row.unreadable {
        return Err(cannot_read(format!("query:{}", row.hash), why));
    }
    let (Some(text), Some(parameters)) = (row.text, row.parameters) else {
        return Err(StoreError::stored_data("a stored query has no text"));
    };
    let mut edges = conn.prepare_cached(
        "SELECT detail FROM queries.query_dependency WHERE query=?1 ORDER BY kind,depends_on",
    )?;
    let edges = edges
        .query_map([&row.hash], |row| row.get::<_, Vec<u8>>(0))?
        .map(|detail| crate::encoding::unpack_json(&detail?))
        .collect::<Result<_>>()?;
    Ok(Some(QueryObject {
        id: polylogue_query::plan::query_id_from_reference(&format!("query:{}", row.hash))?,
        text,
        normal_form: query_language::depth::NormalForm(query_language::depth::decode(
            row.normal_form.as_bytes(),
        )?),
        parameters: serde_json::from_str(&parameters)?,
        edges,
    }))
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

        // A query's text is shared across runs, but each accepted population
        // belongs to just one execution.
        #[derive(Deserialize)]
        struct Begin {
            query_id: Option<QueryId>,
            binding: Binding,
        }
        #[derive(Deserialize)]
        struct Binding {
            population: Option<FixedReadPopulation>,
            execution: Option<Execution>,
        }
        #[derive(Deserialize)]
        struct Execution {
            query_options: QueryExecutionOptions,
        }

        // Check the cutoff in the covering index before fetching a body.
        // Object reads address the stored request or run, not its contents.
        let mut runs = self.conn()?.prepare(
            "SELECT recent.started_at, r.begin_record, q.text, q.parameters
             FROM queries.query_run recent INDEXED BY query_run_query
             CROSS JOIN queries.query_run r ON r.id=recent.id
             LEFT JOIN queries.query q ON q.hash=recent.query
             WHERE recent.started_at >= ?1 AND r.query_reference IS NULL AND r.unreadable IS NULL
             ORDER BY recent.query DESC, recent.started_at DESC",
        )?;
        let mut rows = runs.query([since])?;
        let mut previous = None;
        while let Some(row) = rows.next()? {
            self.check()?;
            let at = row.get(0)?;
            let packed = row.get_ref(1)?.as_blob().map_err(StoreError::stored_data)?;
            let bytes = crate::encoding::unpack_bytes(packed)?;
            let begin: Begin = serde_json::from_slice(&bytes)?;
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
                        // A question without a readable text names nothing.
                        let (Some(text), Some(parameters)) = (
                            row.get::<_, Option<String>>(2)?,
                            row.get::<_, Option<String>>(3)?,
                        ) else {
                            continue;
                        };
                        let bindings = polylogue_query::Bindings {
                            asked: polylogue_query::asked::declared_in(&serde_json::from_str(
                                &parameters,
                            )?)?,
                            ..Default::default()
                        };
                        match polylogue_query::parse::with_catalog(&text, &bindings.catalog()) {
                            Ok(query) => polylogue_query::plan::named_references(query),
                            Err(_) => continue,
                        }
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
        let row = self.conn()?.maybe(&RunRow::OF, [id.as_str()])?;
        self.check()?;
        row.map_or(Ok(None), |row| row.ended())
    }

    /// Both records of a run.
    pub(crate) fn recorded_run(
        &self,
        id: &polylogue_model::RunId,
    ) -> Result<(Option<QueryRun>, Option<QueryRunOutcome>)> {
        let row = self.conn()?.maybe(&RunRow::OF, [id.as_str()])?;
        self.check()?;
        row.map_or(Ok((None, None)), |row| Ok((row.begun(id)?, row.ended()?)))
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
