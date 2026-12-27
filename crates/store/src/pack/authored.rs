//! Authored requests, annotations, queries and runs, as their records state
//! them and as authored.db and queries.db keep them.
//!
//! What they hold is carried as the JSON it was stored as, so that a build
//! whose types have gained a field still reads an older pack.

use super::records::{Annotation, Query, Record, Request, Run};
use super::{Outcome, malformed};
use crate::{ConnExt as _, Result, StoreError};
use polylogue_model::Reference;
use polylogue_model::annotation::{AnnotationFact, LinkRole};
use polylogue_model::authored::{ImportAttribution, PreparedRequest};
use polylogue_model::query_objects::{QueryEdge, QueryObject, QueryRun, QueryRunOutcome};
use query_language::depth;
use rusqlite::Connection;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

fn typed<T: DeserializeOwned>(value: &Value, name: &str) -> Result<T> {
    serde_json::from_value(value.clone()).map_err(|error| malformed(name, error))
}

fn stated(value: &impl Serialize) -> Result<Value> {
    Ok(serde_json::to_value(value)?)
}

/// Refuses a statement that breaks its own rules, whatever is stored here.
fn sound<T>(result: Result<T>, name: &str) -> Result<T> {
    result.map_err(|error| malformed(name, error))
}

impl Request {
    pub(super) fn of(prepared: &PreparedRequest) -> Result<Self> {
        Ok(Self {
            id: prepared.request.id.clone(),
            prepared: stated(prepared)?,
        })
    }

    pub(super) fn prepared(&self, name: &str) -> Result<PreparedRequest> {
        let prepared: PreparedRequest = typed(&self.prepared, name)?;
        if prepared.request.id != self.id {
            return Err(malformed(name, "it holds another request"));
        }
        sound(crate::authored_records::validate(&prepared), name)?;
        Ok(prepared)
    }
}

impl Annotation {
    pub(super) fn of(fact: &AnnotationFact, imports: &[ImportAttribution]) -> Result<Self> {
        Ok(Self {
            id: fact.id.clone(),
            fact: stated(fact)?,
            imports: imports.iter().map(stated).collect::<Result<_>>()?,
        })
    }

    pub(super) fn parts(&self, name: &str) -> Result<(AnnotationFact, Vec<ImportAttribution>)> {
        let fact: AnnotationFact = typed(&self.fact, name)?;
        if fact.id != self.id {
            return Err(malformed(name, "it holds another annotation"));
        }
        fact.validate().map_err(|error| malformed(name, error))?;
        let fact = sound(crate::annotations::canonical_fact(&fact), name)?;
        let imports = self.imports.iter().map(|import| typed(import, name));
        Ok((fact, imports.collect::<Result<_>>()?))
    }
}

/// What a query record's object holds. Its normal form can nest without
/// limit, so it is read by the decoder that bounds its depth.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct QueryStated {
    text: String,
    normal_form: Value,
    parameters: BTreeMap<String, String>,
    edges: Vec<QueryEdge>,
}

impl Query {
    pub(super) fn of(object: &QueryObject) -> Result<Self> {
        Ok(Self {
            id: object.id.to_string(),
            object: stated(&QueryStated {
                text: object.text.clone(),
                normal_form: stated(&object.normal_form)?,
                parameters: object.parameters.clone(),
                edges: object.edges.clone(),
            })?,
        })
    }

    pub(super) fn object(&self, name: &str) -> Result<QueryObject> {
        let stated: QueryStated = typed(&self.object, name)?;
        let id = polylogue_query::plan::query_id_from_reference(&format!("query:{}", self.id))
            .map_err(|error| malformed(name, error))?;
        let normal_form = depth::decode(stated.normal_form.to_string().as_bytes())
            .map_err(|error| malformed(name, error))?;
        let object = QueryObject {
            id,
            text: stated.text,
            normal_form: depth::NormalForm(normal_form),
            parameters: stated.parameters,
            edges: stated.edges,
        };
        sound(crate::query_objects::check_identity(&object), name)?;
        Ok(object)
    }
}

impl Run {
    pub(super) fn of(
        id: &str,
        run: Option<&QueryRun>,
        outcome: Option<&QueryRunOutcome>,
    ) -> Result<Self> {
        Ok(Self {
            id: id.to_owned(),
            run: run.map(stated).transpose()?,
            outcome: outcome.map(stated).transpose()?,
        })
    }

    pub(super) fn parts(&self, name: &str) -> Result<(Option<QueryRun>, Option<QueryRunOutcome>)> {
        let run: Option<QueryRun> = self.run.as_ref().map(|v| typed(v, name)).transpose()?;
        let outcome: Option<QueryRunOutcome> =
            self.outcome.as_ref().map(|v| typed(v, name)).transpose()?;
        if run.is_none() && outcome.is_none() {
            return Err(malformed(name, "it states neither a start nor an end"));
        }
        if run.as_ref().is_some_and(|run| run.id.as_str() != self.id)
            || outcome
                .as_ref()
                .is_some_and(|outcome| outcome.run.as_str() != self.id)
        {
            return Err(malformed(name, "it holds another run"));
        }
        if let Some(run) = &run {
            sound(crate::query_objects::validate_run(run), name)?;
        }
        if let Some(outcome) = &outcome {
            sound(crate::query_objects::validate_run_outcome(outcome), name)?;
        }
        if let (Some(run), Some(outcome)) = (&run, &outcome)
            && (sound(run.binding_hash().map_err(StoreError::internal), name)?
                != outcome.binding_hash
                || sound(run.record_hash().map_err(StoreError::internal), name)?
                    != outcome.run_hash)
        {
            return Err(malformed(name, "its end belongs to another start"));
        }
        Ok((run, outcome))
    }
}

/// Admits one record of authored.db or queries.db in its file's
/// transaction. What a record that conflicts wrote is undone.
pub(crate) fn admit(
    tx: &mut rusqlite::Transaction<'_>,
    record: &Record,
    commit_number: i64,
) -> Result<Outcome> {
    let part = tx.savepoint()?;
    let name = record.identity();
    let admitted = match record {
        Record::Request(request) => admit_request(&part, &request.prepared(&name)?, commit_number),
        Record::Annotation(annotation) => {
            let (fact, imports) = annotation.parts(&name)?;
            admit_annotation(&part, &fact, &imports, commit_number)
        }
        Record::Query(query) => {
            let before = part.total_changes();
            crate::query_objects::apply_objects(&part, &[query.object(&name)?], commit_number)
                .map(|()| changed(&part, before))
        }
        Record::Run(run) => {
            let (run, outcome) = run.parts(&name)?;
            admit_run(&part, run.as_ref(), outcome.as_ref(), commit_number)
        }
        _ => {
            return Err(StoreError::internal(
                "a record sent to another file's writer",
            ));
        }
    };
    match admitted {
        Ok(outcome) => {
            part.commit()?;
            Ok(outcome)
        }
        // It cannot stand beside what is here; both statements are kept.
        Err(StoreError::Conflict(_) | StoreError::Refused(_) | StoreError::Invalid(_)) => {
            drop(part);
            Ok(Outcome::Conflicting)
        }
        Err(error) => Err(error),
    }
}

fn changed(conn: &Connection, before: u64) -> Outcome {
    if conn.total_changes() == before {
        Outcome::Repeated
    } else {
        Outcome::Accepted
    }
}

fn admit_request(
    conn: &Connection,
    prepared: &PreparedRequest,
    commit_number: i64,
) -> Result<Outcome> {
    if crate::authored_records::already_restored(conn, prepared)? {
        return Ok(Outcome::Repeated);
    }
    crate::authored_records::restore(conn, prepared, commit_number)?;
    unresolved(conn, &prepared.effect.annotations)
}

fn admit_annotation(
    conn: &Connection,
    fact: &AnnotationFact,
    imports: &[ImportAttribution],
    commit_number: i64,
) -> Result<Outcome> {
    let known = crate::annotations::get(conn, &fact.id)?;
    match &known {
        Some(known) if known.fact != *fact => return Err(StoreError::Conflict(fact.id.clone())),
        Some(_) => {}
        None => crate::annotations::apply(conn, std::slice::from_ref(fact), commit_number)?,
    }
    let mut new = known.is_none();
    for import in imports {
        if !crate::annotations::imports::contains(conn, &fact.id, import)? {
            crate::annotations::imports::record(conn, &fact.id, import, commit_number)?;
            new = true;
        }
    }
    if new {
        unresolved(conn, std::slice::from_ref(fact))
    } else {
        Ok(Outcome::Repeated)
    }
}

/// Whether what was just admitted revises or withdraws a revision that is
/// not here. It takes effect when that one arrives.
fn unresolved(conn: &Connection, facts: &[AnnotationFact]) -> Result<Outcome> {
    for link in facts.iter().flat_map(|fact| &fact.links) {
        if !matches!(link.role, LinkRole::Revises | LinkRole::Withdraws) {
            continue;
        }
        let (sql, revision) = match &link.reference {
            Reference::Annotation(of) => (
                "SELECT EXISTS(SELECT 1 FROM authored.annotation WHERE id = ?1)",
                &of.revision,
            ),
            Reference::Alternate { revision: of, .. } => (
                "SELECT EXISTS(SELECT 1 FROM authored.alternate WHERE id = ?1)",
                &of.revision,
            ),
            _ => continue,
        };
        if let Some(revision) = revision
            && !conn.exists(sql, [revision])?
        {
            return Ok(Outcome::Unresolved);
        }
    }
    Ok(Outcome::Accepted)
}

fn admit_run(
    conn: &Connection,
    run: Option<&QueryRun>,
    outcome: Option<&QueryRunOutcome>,
    commit_number: i64,
) -> Result<Outcome> {
    let before = conn.total_changes();
    if let Some(run) = run {
        crate::query_objects::apply_run(conn, run, commit_number)?;
    }
    if let Some(outcome) = outcome {
        crate::query_objects::apply_run_outcome(conn, outcome)?;
    }
    let result = changed(conn, before);
    if result == Outcome::Accepted
        && let Some(query) = run.and_then(|run| run.query_id)
        && !conn.exists(
            "SELECT EXISTS(SELECT 1 FROM queries.query WHERE hash = ?1)",
            [query.to_string()],
        )?
    {
        return Ok(Outcome::Unresolved);
    }
    Ok(result)
}
