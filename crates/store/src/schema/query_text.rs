//! The conversions that leave a query one stored form, its text: format 2 of
//! `queries.db` and format 11 of `authored.db`. Earlier builds kept a query's
//! syntax tree and the columns of its sources beside its text, in the query
//! and again in every run. This file alone knows that form. The additions
//! before these steps kept the bytes of every record they change; a record
//! that cannot be brought to the present form stays as it was, with the
//! reason beside it, and the archive opens.
use crate::Result;
use crate::activity::{ActivityGuard, doing_on};
use crate::query_objects::store_object;
use polylogue_model::query_objects::{QueryObject, QueryRun, Unreadable};
use polylogue_model::user::{UserRequest, UserWrite};
use polylogue_query::{Bindings, asked, plan};
use query_language::{ast::Query, catalog, depth, identity};
use rusqlite::{Connection, params};
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::sync::Arc;

/// The stored form of a query. Its other fields repeat these or its columns.
#[derive(Deserialize)]
struct StoredQuery {
    #[serde(flatten)]
    root: StoredNode,
    /// Every query it is composed of, under its own identity.
    definitions: Vec<StoredDefinition>,
}

#[derive(Deserialize)]
struct StoredDefinition {
    query_id: identity::QueryId,
    #[serde(flatten)]
    node: StoredNode,
}

#[derive(Deserialize)]
struct StoredNode {
    normal_form: Value,
    parameters: BTreeMap<String, String>,
    query: Query,
    source_outputs: Vec<catalog::SourceOutput>,
}

impl StoredNode {
    /// The query in its present form. Its recorded source columns are needed
    /// once more, to read its tree.
    fn object(self, id: identity::QueryId) -> std::result::Result<QueryObject, Unreadable> {
        let normal_form = depth::NormalForm(self.normal_form);
        let recorded = identity::query_id_from_normal_form(&normal_form, &self.parameters);
        if recorded.ok() != Some(id) {
            return Err(Unreadable::Damaged);
        }
        let Ok(asked) = asked::declared_in(&self.parameters) else {
            return Err(Unreadable::Damaged);
        };
        let mut catalog = Bindings {
            asked: asked.clone(),
            ..Default::default()
        }
        .catalog();
        Arc::make_mut(&mut catalog).source_outputs = self.source_outputs;
        let Ok(text) = query_language::format::format_query(&self.query, &catalog) else {
            return Err(Unreadable::NoText);
        };
        let Ok(now) = identity::normal_form(&self.query, &catalog) else {
            return Err(Unreadable::NoText);
        };
        if depth::NormalForm(now) != normal_form {
            return Err(Unreadable::OtherMeaning);
        }
        let Ok(edges) = plan::edges(&self.query, &catalog, &asked) else {
            return Err(Unreadable::OtherMeaning);
        };
        Ok(QueryObject {
            id,
            text,
            normal_form,
            parameters: self.parameters,
            edges,
        })
    }
}

/// The records a step brought to the present form, and those it could not.
#[derive(Debug, Default, PartialEq)]
pub(super) struct Counted {
    pub converted: usize,
    pub unreadable: BTreeMap<&'static str, usize>,
}

impl Counted {
    fn add(&mut self, unreadable: Option<Unreadable>) {
        match unreadable {
            None => self.converted += 1,
            Some(why) => *self.unreadable.entry(why.as_str()).or_default() += 1,
        }
    }
}

/// Where a step is, for the daemon's report while it opens: the journal says
/// it every ten seconds.
struct Progress {
    what: &'static str,
    done: usize,
    of: usize,
    shown: Option<ActivityGuard>,
}

impl Progress {
    fn new(what: &'static str, of: usize) -> Self {
        if of > 0 {
            crate::log!(
                info,
                "{what}: {of}, once for this archive; if it is stopped, the next start begins it again"
            );
        }
        Self {
            what,
            done: 0,
            of,
            shown: None,
        }
    }

    fn next(&mut self) {
        if self.done.is_multiple_of(100) {
            // The earlier count goes before the new one is shown.
            self.shown = None;
            let count = format!("{} of {}", self.done, self.of);
            self.shown = Some(doing_on(self.what, count));
        }
        self.done += 1;
    }
}

pub(super) fn queries(conn: &Connection, schema: &str) -> Result<()> {
    convert_queries(conn, schema)?;
    convert_runs(conn, schema)?;
    Ok(())
}

pub(super) fn convert_queries(conn: &Connection, schema: &str) -> Result<Counted> {
    let mut counted = Counted::default();
    let mut select = conn.prepare(&format!(
        "SELECT q.hash, q.commit_number, b.definition FROM {schema}.query q
         JOIN {schema}.query_before_text b ON b.hash = q.hash ORDER BY q.commit_number, q.hash"
    ))?;
    // Read before the first write: a definition named by another query may
    // get a row of its own below.
    let stored = select
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?
        .collect::<rusqlite::Result<Vec<(String, i64, Vec<u8>)>>>()?;
    let mut progress = Progress::new("converting kept queries", stored.len());
    for (hash, commit_number, definition) in stored {
        progress.next();
        let converted = convert_query(conn, &hash, commit_number, &definition)?;
        if let Err(why) = &converted {
            conn.execute(
                &format!("UPDATE {schema}.query SET unreadable=?2 WHERE hash=?1 AND text IS NULL"),
                params![hash, why.as_str()],
            )?;
        }
        counted.add(converted.err());
    }
    Ok(counted)
}

/// Writes the query's text and a row for each saved query it names. A named
/// one that cannot be read has no row, which its reader reports.
fn convert_query(
    conn: &Connection,
    hash: &str,
    commit_number: i64,
    definition: &[u8],
) -> Result<std::result::Result<(), Unreadable>> {
    let Ok(id) = plan::query_id_from_reference(&format!("query:{hash}")) else {
        return Ok(Err(Unreadable::Damaged));
    };
    let Some(StoredQuery { root, definitions }) = crate::encoding::unpack_bytes(definition)
        .ok()
        .and_then(|bytes| depth::decode(&bytes).ok())
    else {
        return Ok(Err(Unreadable::Damaged));
    };
    let mut named = plan::referenced_query_ids(&root.query);
    let object = match root.object(id) {
        Ok(object) => object,
        Err(why) => return Ok(Err(why)),
    };
    store_object(conn, &object, commit_number)?;
    let mut nodes: BTreeMap<String, StoredNode> = definitions
        .into_iter()
        .map(|definition| (definition.query_id.to_string(), definition.node))
        .collect();
    while let Some(id) = named.pop() {
        let Some(node) = nodes.remove(&id.to_string()) else {
            continue;
        };
        named.extend(plan::referenced_query_ids(&node.query));
        if let Ok(object) = node.object(id) {
            store_object(conn, &object, commit_number)?;
        }
    }
    Ok(Ok(()))
}

pub(super) fn convert_runs(conn: &Connection, schema: &str) -> Result<Counted> {
    let mut counted = Counted::default();
    let mut progress = Progress::new(
        "converting kept query runs",
        rows_in(conn, schema, "query_run_before_text")?,
    );
    let mut select = conn.prepare(&format!(
        "SELECT id, begin_record FROM {schema}.query_run_before_text"
    ))?;
    let mut rows = select.query([])?;
    while let Some(row) = rows.next()? {
        progress.next();
        let (id, record): (String, Vec<u8>) = (row.get(0)?, row.get(1)?);
        let converted = crate::encoding::unpack_json::<Value>(&record)
            .ok()
            .and_then(|mut run| {
                present_execution(run.pointer_mut("/binding/execution")?)?;
                QueryRun::deserialize(&run).ok()?;
                Some(run)
            });
        match &converted {
            Some(run) => conn.execute(
                &format!("UPDATE {schema}.query_run SET begin_record=?2 WHERE id=?1"),
                params![id, crate::encoding::pack_json(run)?],
            )?,
            None => conn.execute(
                &format!("UPDATE {schema}.query_run SET unreadable=?2 WHERE id=?1"),
                params![id, Unreadable::Damaged.as_str()],
            )?,
        };
        counted.add(converted.is_none().then_some(Unreadable::Damaged));
    }
    Ok(counted)
}

fn rows_in(conn: &Connection, schema: &str, table: &str) -> Result<usize> {
    let count = format!("SELECT count(*) FROM {schema}.{table}");
    Ok(conn.query_row(&count, [], |row| row.get::<_, i64>(0))? as usize)
}

pub(super) fn requests(conn: &Connection, schema: &str) -> Result<()> {
    convert_requests(conn, schema)?;
    Ok(())
}

/// An input line's request holds the execution that chose its rows. Its
/// `content_hash` covers the request without that execution, so it stays, and
/// the request repeated by its ID is still the same request. One that cannot
/// be converted is left as it is and refused by its reader.
pub(super) fn convert_requests(conn: &Connection, schema: &str) -> Result<Counted> {
    let mut counted = Counted::default();
    let mut progress = Progress::new(
        "looking for kept queries in requests",
        rows_in(conn, schema, "request")?,
    );
    let mut select = conn.prepare(&format!("SELECT id, request FROM {schema}.request"))?;
    let mut rows = select.query([])?;
    let mut converted = Vec::new();
    while let Some(row) = rows.next()? {
        progress.next();
        let (id, record): (String, Vec<u8>) = (row.get(0)?, row.get(1)?);
        // Few requests hold an execution, and only of the earlier form with a
        // tree: the others are not even parsed.
        let Ok(text) = crate::encoding::unpack_text(&record) else {
            continue;
        };
        if !text.contains("\"bound_ast\"") {
            continue;
        }
        let Ok(mut request) = crate::encoding::read_json::<Value>(text.as_bytes()) else {
            continue;
        };
        if request.pointer("/write/write").and_then(Value::as_str) != Some("resolve_line") {
            continue;
        }
        let Some(execution) = request.pointer_mut("/write/retained/binding") else {
            continue;
        };
        let read = present_execution(execution).is_some()
            && UserRequest::<UserWrite>::deserialize(&request).is_ok();
        if read {
            converted.push((id, record, crate::encoding::pack_json(&request)?));
        }
        counted.add((!read).then_some(Unreadable::Damaged));
    }
    for (id, before, after) in converted {
        conn.execute(
            &format!("INSERT INTO {schema}.request_before_text(id, request) VALUES (?1, ?2)"),
            params![id, before],
        )?;
        conn.execute(
            &format!("UPDATE {schema}.request SET request=?2 WHERE id=?1"),
            params![id, after],
        )?;
    }
    Ok(counted)
}

/// Takes the trees and what repeats the stored query out of one execution, and
/// names the repositories it ran in by their keys. Every other field stays as
/// it is. `None` when it is not of the earlier form.
fn present_execution(execution: &mut Value) -> Option<()> {
    let replay = execution.get_mut("replay")?.as_object_mut()?;
    depth::json::drop(replay.remove("bound_ast")?);
    replay.remove("source_outputs")?;
    replay.remove("asked");
    for definition in replay.get_mut("definitions")?.as_array_mut()? {
        depth::json::drop(definition.as_object_mut()?.remove("ast")?);
    }
    if let Some(here) = execution.pointer_mut("/query_options/here")
        && let Some(here) = here.as_object_mut()
    {
        // The hash of a repository's first commit is the key of one without a
        // remote; `InRepository::has_key` finds one with a remote by it.
        let keys = here
            .remove("repo_roots")?
            .as_array()?
            .iter()
            .map(|root| Some(Value::from(format!("root:{}", root.as_str()?))))
            .collect::<Option<Vec<_>>>()?;
        here.insert("repositories".into(), keys.into());
    }
    Some(())
}

#[cfg(test)]
pub(crate) mod tests;
