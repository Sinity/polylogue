//! One binder serves pinned reads and accepting original and authored views.
use super::*;
use polylogue_model::query_objects::{QueryEdge, QueryObject};
use polylogue_query::{Bindings, SavedQuery, SavedQueryBody};
use rusqlite::Connection;
use std::collections::BTreeSet;

/// Immutable questions defined by the authored prefix of this request, each
/// after those it names.
#[derive(Default)]
pub(crate) struct ProvisionalQueries(Vec<QueryObject>);
impl ProvisionalQueries {
    pub(crate) fn record(&mut self, plan: &Plan) -> Result<(), StoreError> {
        for object in plan.query_objects()? {
            if self.object(object.id).is_none() {
                self.0.push(object);
            }
        }
        Ok(())
    }
    /// Uniqueness is over the union at the supplying cut. The same full
    /// identity can be present both on disk and in this request.
    fn by_prefix(
        &self,
        prefix: &str,
        stored: Option<QueryId>,
    ) -> Result<Option<QueryId>, QueryError> {
        let mut found = stored;
        for object in &self.0 {
            if !object.id.to_string().starts_with(prefix) {
                continue;
            }
            if let Some(other) = found
                && other != object.id
            {
                return Err(QueryError::Ambiguous {
                    what: format!("query:{prefix}"),
                    candidates: vec![other.to_string(), object.id.to_string()],
                });
            }
            found = Some(object.id);
        }
        Ok(found)
    }
    fn object(&self, id: QueryId) -> Option<&QueryObject> {
        self.0.iter().find(|object| object.id == id)
    }
    pub(crate) fn into_objects(self) -> Vec<QueryObject> {
        self.0
    }
}

/// The caller owns both pinned snapshots and their source/scope guards. Typed
/// references resolve only in `original`; authored metadata comes only from
/// `authored`, including earlier uncommitted effects. No execution clock is needed.
pub(crate) fn prepare_query_plan_on(
    original: &Connection,
    authored: &Connection,
    text: &str,
    origins: &[String],
    provisional: Option<&ProvisionalQueries>,
) -> Result<Plan, StoreError> {
    if original.is_autocommit() || authored.is_autocommit() {
        return Err(QueryError::Unavailable {
            reason: "query preparation requires pinned original and authored views".into(),
        }
        .into());
    }
    if let Ok(Reference::Run(id)) = Reference::parse(text) {
        let run = crate::query_objects::lookup_run(original, &id)?.ok_or_else(|| {
            StoreError::selection(
                polylogue_model::Code::NotFound,
                format!("no saved run {id}"),
            )
        })?;
        let query_id = run.query_id.ok_or_else(|| {
            StoreError::selection(
                polylogue_model::Code::BadRequest,
                "this run read an object and has no query to run again",
            )
        })?;
        // Only the immutable query is reused. Lowering resolves time, here
        // and private reading marks with this invocation's execution options.
        return stored_plan(original, authored, provisional, query_id)?.ok_or_else(|| {
            QueryError::Unavailable {
                reason: format!("run:{id}: query:{query_id} is unavailable"),
            }
            .into()
        });
    }
    let (parsed, bindings) = named_definitions(original, authored, text, origins, provisional)?;
    // `self` stays in the query: the compiler binds it to the calling
    // session of each execution, so a saved query follows whoever runs it.
    Ok(polylogue_query::plan::prepare_parsed(
        text, parsed, &bindings,
    )?)
}

/// The definitions a query names, and only those: its saved names with
/// their saved dependencies, the saved queries it names by hash or by
/// prefix, and the saved results it or those definitions read. Other saved
/// queries and saved bodies are never read, so an unrelated query costs the
/// same however many of them are stored.
pub(crate) fn named_definitions(
    original: &Connection,
    authored: &Connection,
    text: &str,
    origins: &[String],
    provisional: Option<&ProvisionalQueries>,
) -> crate::Result<(polylogue_query::ast::Query, Bindings)> {
    let mut bindings = Bindings {
        origins: origins.to_vec(),
        asked: crate::annotations::fields::named_in(authored, text)?,
        ..Default::default()
    };
    // Names are read from the syntax before any definition is loaded. Some
    // syntax (a join's `match.` fields) is checked against a saved result's
    // columns, so text that does not parse alone is read again with the saved
    // results it spells out. Text that still does not parse names nothing
    // more; preparing it reports why.
    let parsed = match polylogue_query::parse::with_catalog(text, &bindings.catalog()) {
        Ok(parsed) => parsed,
        Err(_) => {
            (bindings.saved_results, bindings.saved_result_names) = named_saved_result_bindings(
                authored,
                query_language::parse::spelled_result_ids(text, &bindings.catalog())
                    .iter()
                    .map(String::as_str),
            )?;
            polylogue_query::parse::with_catalog(text, &bindings.catalog())?
        }
    };
    let names: BTreeSet<String> = polylogue_query::plan::referenced_saved_names(&parsed)
        .into_iter()
        .collect();
    let mut definitions =
        crate::annotations::saved_query_snapshot(authored, names.iter().map(String::as_str))?
            .definitions;
    for name in &names {
        if let Some((saved_name, revision)) = name.rsplit_once('@') {
            let revision = revision
                .parse::<u32>()
                .ok()
                .filter(|number| *number > 0)
                .ok_or_else(|| QueryError::BadValue {
                    field: "query".into(),
                    value: name.clone(),
                    position: 0,
                    message: "a saved revision is a positive integer: query:NAME@N".into(),
                })?;
            let definition = crate::annotations::named_revision(authored, saved_name, revision)?;
            definitions.insert(name.clone(), vec![definition]);
        }
    }
    let mut stored = Vec::new();
    for (name, definitions) in definitions {
        let definitions = definitions
            .into_iter()
            .map(|definition| saved_query(original, provisional, definition, &mut stored))
            .collect::<Result<_, _>>()?;
        bindings.saved.insert(name, definitions);
    }
    if names.iter().any(|name| !bindings.saved.contains_key(name)) {
        let shipped = super::shipped_bindings(origins)?;
        for name in &names {
            if !bindings.saved.contains_key(name)
                && let Some(definitions) = shipped.get(name)
            {
                bindings.saved.insert(name.clone(), definitions.clone());
                for definition in definitions {
                    let hash = definition.hash.to_string();
                    if let Some(nodes) = shipped.get(&hash) {
                        bindings.saved.entry(hash).or_insert_with(|| nodes.clone());
                    }
                }
            }
        }
    }
    // `query:<prefix>`: a unique prefix of 8 or more hex characters names the
    // saved query it starts. A saved name is never shaped like a question
    // hash, so a prefix cannot shadow one.
    let mut by_prefix = Vec::new();
    for name in &names {
        let prefix = name.len() < 64 && polylogue_model::is_query_hash(name);
        if !prefix || bindings.saved.contains_key(name) {
            continue;
        }
        let id = crate::query_objects::query_object_on(original, name)?.map(|object| object.id);
        let id = match provisional {
            Some(prepared) => prepared.by_prefix(name, id)?,
            None => id,
        }
        .ok_or_else(|| QueryError::Unavailable {
            reason: format!("saved query:{name} is unavailable"),
        })?;
        by_prefix.push((name, id));
    }
    let named = polylogue_query::plan::referenced_query_ids(&parsed);
    for id in named.into_iter().chain(by_prefix.iter().map(|(_, id)| *id)) {
        if bindings.saved.contains_key(&id.to_string()) {
            continue;
        }
        let objects =
            stored_objects(original, provisional, id)?.ok_or_else(|| QueryError::Unavailable {
                reason: format!("the stored body of saved query:{id} is unavailable"),
            })?;
        stored.extend(objects);
    }
    // A field asked again under its name keeps the values it has now.
    for object in &stored {
        for name in object.parameters.keys() {
            if !bindings.asked.contains_key(name)
                && let Some(current) = crate::annotations::fields::shape(authored, name)?
            {
                bindings.asked.insert(name.clone(), current);
            }
        }
    }
    bindings.add_stored(&stored)?;
    // A name reads the text stored under its identity, and shares its tree.
    for object in &stored {
        let body = bindings.saved[&object.id.to_string()][0].body.clone();
        for definition in bindings.saved.values_mut().flatten() {
            if definition.hash == object.id && definition.conflicts.is_empty() {
                definition.body = body.clone();
            }
        }
    }
    for (name, id) in by_prefix {
        let definitions = bindings.saved[&id.to_string()].clone();
        bindings.saved.insert(name.clone(), definitions);
    }
    let mut results: BTreeSet<String> = polylogue_query::plan::referenced_saved_results(&parsed)
        .into_iter()
        .collect();
    results.extend(results_of(&stored));
    (bindings.saved_results, bindings.saved_result_names) =
        named_saved_result_bindings(authored, results.iter().map(String::as_str))?;
    Ok((parsed, bindings))
}

/// The saved results the stored queries read.
fn results_of(objects: &[QueryObject]) -> impl Iterator<Item = String> + '_ {
    objects.iter().flat_map(|object| {
        object.edges.iter().filter_map(|edge| match edge {
            QueryEdge::Result { result } => {
                Some(result.strip_prefix("result:").unwrap_or(result).to_owned())
            }
            _ => None,
        })
    })
}

/// The saved result `name` names now: the one with that ID, else the newest
/// kept under that name.
pub(crate) fn saved_result_id(conn: &Connection, name: &str) -> crate::Result<String> {
    use rusqlite::OptionalExtension as _;
    conn.prepare_cached(
        "SELECT id FROM authored.saved_result WHERE id=?1 OR name=?1
         ORDER BY id=?1 DESC,ran_at DESC,id DESC LIMIT 1",
    )?
    .query_row([name], |row| row.get(0))
    .optional()?
    .ok_or_else(|| StoreError::Selection {
        code: polylogue_model::Code::NotFound,
        message: format!("no saved result named {name}"),
    })
}
fn named_saved_result_bindings<'a>(
    conn: &Connection,
    ids: impl IntoIterator<Item = &'a str>,
) -> crate::Result<(
    BTreeMap<String, polylogue_query::SavedResultSource>,
    BTreeMap<String, String>,
)> {
    let ids = ids.into_iter().collect::<BTreeSet<_>>();
    let mut saved_results = saved_results_named(conn, ids.iter().copied())?;
    let mut names = BTreeMap::new();
    for name in ids {
        // Client request IDs are opaque. An exact existing ID always remains
        // addressable, even when it could also be a saved name.
        if saved_results.contains_key(name) {
            continue;
        }
        names.insert(name.to_owned(), saved_result_id(conn, name)?);
    }
    saved_results.extend(saved_results_named(
        conn,
        names.values().map(String::as_str),
    )?);
    for (name, id) in &names {
        let value = saved_results
            .get(id)
            .ok_or_else(|| StoreError::NotFound(format!("result:{id}")))?;
        saved_results.insert(name.clone(), value.clone());
    }
    Ok((saved_results, names))
}

/// The saved query of one annotation. What is stored for it joins `stored`; a
/// query that is not stored, or cannot be read, stays unavailable under its
/// name until something runs it.
fn saved_query(
    original: &Connection,
    provisional: Option<&ProvisionalQueries>,
    definition: crate::annotations::CurrentSavedDefinition,
    stored: &mut Vec<QueryObject>,
) -> Result<SavedQuery, StoreError> {
    let hash = QueryId(definition.value.hash.0);
    let denominator = definition
        .value
        .denominator
        .as_deref()
        .map(polylogue_query::plan::query_id_from_reference)
        .transpose()?;
    let mut body = SavedQueryBody::Unavailable {
        reason: format!("saved query:{hash} stored body"),
    };
    if definition.conflicts.is_empty() {
        match stored_objects(original, provisional, hash) {
            Ok(Some(objects)) => stored.extend(objects),
            Ok(None) => {}
            Err(
                error @ (StoreError::Invalid(_)
                | StoreError::Internal(_)
                | StoreError::StoredValue { .. }
                | StoreError::ReferenceUnavailable { .. }),
            ) => {
                body = SavedQueryBody::Unavailable {
                    reason: error.to_string(),
                };
            }
            Err(error) => return Err(error),
        }
    }
    Ok(SavedQuery {
        text: definition.value.text,
        revision: definition.reference.revision.ok_or_else(|| {
            StoreError::selection(
                polylogue_model::Code::Store,
                "saved definition does not name a revision",
            )
        })?,
        root: definition.reference.root,
        hash,
        denominator,
        conflicts: definition.conflicts,
        body,
    })
}

/// The query `id` and every saved query it needs, `id` last. Only the authored
/// writer sees queries pending in the current request.
fn stored_objects(
    original: &Connection,
    provisional: Option<&ProvisionalQueries>,
    id: QueryId,
) -> Result<Option<Vec<QueryObject>>, StoreError> {
    let mut found: Vec<QueryObject> = Vec::new();
    let mut wanted = vec![id];
    while let Some(next) = wanted.pop() {
        if found.iter().any(|object| object.id == next) {
            continue;
        }
        let object = match crate::query_objects::query_object_on(original, &next.to_string())? {
            Some(object) => object,
            None => match provisional.and_then(|prepared| prepared.object(next)) {
                Some(object) => object.clone(),
                None if next == id => return Ok(None),
                None => {
                    return Err(StoreError::ReferenceUnavailable {
                        reference: format!("query:{id}"),
                        reason: format!("query:{next}, which it names, is not stored"),
                    });
                }
            },
        };
        wanted.extend(object.edges.iter().filter_map(|edge| match edge {
            QueryEdge::Saved { query } => Some(*query),
            _ => None,
        }));
        found.push(object);
    }
    found.reverse();
    Ok(Some(found))
}

/// The plan that runs the stored query `id` again, under no current name.
pub(crate) fn stored_plan(
    original: &Connection,
    authored: &Connection,
    provisional: Option<&ProvisionalQueries>,
    id: QueryId,
) -> Result<Option<Plan>, StoreError> {
    let Some(objects) = stored_objects(original, provisional, id)? else {
        return Ok(None);
    };
    let results: Vec<String> = results_of(&objects).collect();
    let results = saved_results_named(authored, results.iter().map(String::as_str))?;
    Ok(Some(polylogue_query::plan::rerun(&objects, results)?))
}

#[cfg(test)]
mod tests;
