//! One binder serves pinned reads and accepting original and authored views.
use super::*;
use polylogue_query::{Bindings, Definitions, SavedQuery, SavedQueryBody, plan::CheckedQuery};
use rusqlite::Connection;
use std::collections::BTreeSet;
use std::sync::Arc;

/// Immutable questions defined by the authored prefix of this request.
#[derive(Default)]
pub(crate) struct ProvisionalQueries {
    objects: BTreeMap<String, Arc<CheckedQuery>>,
}
impl ProvisionalQueries {
    pub(crate) fn record(&mut self, plan: &Plan) -> Result<(), StoreError> {
        let object = plan.query_object()?;
        if self.holds(&object)? {
            return Ok(());
        }
        self.keep(crate::query_objects::check_object(object)?)
    }
    pub(crate) fn keep(&mut self, checked: Arc<CheckedQuery>) -> Result<(), StoreError> {
        if !self.holds(checked.object())? {
            let id = checked.object().id.to_string();
            self.objects.insert(id, checked);
        }
        Ok(())
    }
    /// Whether this request already defines the question `object` states.
    fn holds(
        &self,
        object: &polylogue_model::query_objects::QueryObject,
    ) -> Result<bool, StoreError> {
        match self.objects.get(&object.id.to_string()) {
            Some(held) if crate::query_objects::equivalent(held.object(), object) => Ok(true),
            Some(_) => Err(StoreError::Conflict(format!("query:{}", object.id))),
            None => Ok(false),
        }
    }
    /// Uniqueness is over the union at the supplying cut. The same full
    /// identity can be present both on disk and in this request.
    fn by_prefix(
        &self,
        prefix: &str,
        stored: Option<QueryId>,
    ) -> Result<Option<QueryId>, QueryError> {
        let mut found = stored;
        for (key, object) in self.objects.range(prefix.to_owned()..) {
            if !key.starts_with(prefix) {
                break;
            }
            if let Some(other) = found
                && other != object.object().id
            {
                return Err(QueryError::Ambiguous {
                    what: format!("query:{prefix}"),
                    candidates: vec![other.to_string(), object.object().id.to_string()],
                });
            }
            found = Some(object.object().id);
        }
        Ok(found)
    }
    pub(crate) fn object(&self, id: QueryId) -> Option<&Arc<CheckedQuery>> {
        self.objects.get(&id.to_string())
    }
    pub(crate) fn objects(
        &self,
    ) -> impl Iterator<Item = &polylogue_model::query_objects::QueryObject> {
        self.objects.values().map(|checked| checked.object())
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
        let stored = crate::query_objects::query_object_on(original, &query_id.to_string())?;
        let checked = match stored {
            Some(object) => CheckedQuery::check(object)?,
            None => provisional
                .and_then(|prepared| prepared.object(query_id).cloned())
                .ok_or_else(|| QueryError::Unavailable {
                    reason: format!("run:{id}: query:{query_id} is unavailable"),
                })?,
        };
        // Only the immutable query is reused. Lowering resolves time, here
        // and private reading marks with this invocation's execution options.
        return Ok(checked.into_plan());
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
    bindings.saved = saved_queries_from(original, authored, provisional, definitions)?;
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
    for name in &names {
        let prefix = name.len() < 64 && polylogue_model::is_query_hash(name);
        if !prefix || bindings.saved.contains_key(name) {
            continue;
        }
        let stored = crate::query_objects::query_object_on(original, name)?;
        let stored_id = stored.as_ref().map(|object| object.id);
        let found = match provisional {
            Some(prepared) => prepared.by_prefix(name, stored_id)?,
            None => stored_id,
        }
        .ok_or_else(|| QueryError::Unavailable {
            reason: format!("saved query:{name} is unavailable"),
        })?;
        let mut saved_nodes =
            definitions_of(authored, stored, provisional, found)?.ok_or_else(|| {
                QueryError::Unavailable {
                    reason: format!("the stored body of saved query:{found} is unavailable"),
                }
            })?;
        let definition = saved_nodes[&found.to_string()].clone();
        saved_nodes.insert(name.clone(), definition);
        keep_missing(&mut bindings.saved, saved_nodes);
    }
    for id in polylogue_query::plan::referenced_query_ids(&parsed) {
        if bindings.saved.contains_key(&id.to_string()) {
            continue;
        }
        let saved_nodes =
            stored_bindings(original, authored, provisional, id)?.ok_or_else(|| {
                QueryError::Unavailable {
                    reason: format!("the stored body of saved query:{id} is unavailable"),
                }
            })?;
        keep_missing(&mut bindings.saved, saved_nodes);
    }
    for definition in bindings.saved.values().flatten() {
        if let SavedQueryBody::Available {
            object: Some(checked),
            ..
        } = &definition.body
        {
            let written = &checked.plan().bindings().asked;
            for name in written.keys() {
                if !bindings.asked.contains_key(name)
                    && let Some(current) = crate::annotations::fields::shape(authored, name)?
                {
                    bindings.asked.insert(name.clone(), current);
                }
            }
            polylogue_query::asked::merge(&mut bindings.asked, written.clone())?;
        }
    }
    let mut saved_results: BTreeSet<String> =
        polylogue_query::plan::referenced_saved_results(&parsed)
            .into_iter()
            .collect();
    for definition in bindings.saved.values().flatten() {
        if let SavedQueryBody::Available {
            parsed: Some(parsed),
            ..
        } = &definition.body
        {
            saved_results.extend(polylogue_query::plan::referenced_saved_results(parsed));
        }
    }
    (bindings.saved_results, bindings.saved_result_names) =
        named_saved_result_bindings(authored, saved_results.iter().map(String::as_str))?;
    Ok((parsed, bindings))
}

/// Merge definitions, keeping the ones already bound.
fn keep_missing(into: &mut Definitions, from: Definitions) {
    for (id, nodes) in from {
        into.entry(id).or_insert(nodes);
    }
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

fn saved_queries_from(
    original: &Connection,
    conn: &Connection,
    provisional: Option<&ProvisionalQueries>,
    definitions: BTreeMap<String, Vec<crate::annotations::CurrentSavedDefinition>>,
) -> Result<Definitions, StoreError> {
    let mut saved = Definitions::new();
    for (name, definitions) in definitions {
        for definition in definitions {
            let hash = QueryId(definition.value.hash.0);
            let denominator = definition
                .value
                .denominator
                .as_deref()
                .map(|reference| {
                    polylogue_query::plan::query_id_from_reference(reference)
                        .map_err(StoreError::from)
                })
                .transpose()?;
            let mut value = SavedQuery {
                text: definition.value.text,
                revision: definition.reference.revision.clone().ok_or_else(|| {
                    StoreError::selection(
                        polylogue_model::Code::Store,
                        "saved definition does not name a revision",
                    )
                })?,
                root: definition.reference.root,
                hash,
                denominator,
                conflicts: definition.conflicts,
                body: SavedQueryBody::Unavailable {
                    reason: format!("saved query:{hash} stored body"),
                },
            };
            if value.conflicts.is_empty() {
                match stored_bindings(original, conn, provisional, hash) {
                    Ok(Some(saved_nodes)) => {
                        value.body = saved_nodes[&hash.to_string()][0].body.clone();
                        keep_missing(&mut saved, saved_nodes);
                    }
                    Ok(None) => {}
                    Err(error)
                        if !matches!(
                            error,
                            StoreError::NotFound(_)
                                | StoreError::Query(_)
                                | StoreError::Selection { .. }
                                | StoreError::Invalid(_)
                                | StoreError::Refused(_)
                                | StoreError::Internal(_)
                                | StoreError::StoredValue { .. }
                                | StoreError::ReferenceUnavailable { .. }
                                | StoreError::Ambiguous { .. }
                        ) =>
                    {
                        return Err(error);
                    }
                    Err(error) => {
                        value.body = SavedQueryBody::Unavailable {
                            reason: error.to_string(),
                        }
                    }
                }
            }

            saved.entry(name.clone()).or_default().push(value);
        }
    }
    Ok(saved)
}

/// Shared stored-body resolver for named annotations and explicit typed hashes.
/// Only the authored writer sees definitions pending in the current request.
fn stored_bindings(
    original: &Connection,
    authored: &Connection,
    provisional: Option<&ProvisionalQueries>,
    hash: QueryId,
) -> Result<Option<Definitions>, StoreError> {
    let stored = crate::query_objects::query_object_on(original, &hash.to_string())?;
    definitions_of(authored, stored, provisional, hash)
}

/// The definitions of `stored`, or of the query `hash` this request defines
/// when none is stored.
fn definitions_of(
    authored: &Connection,
    stored: Option<polylogue_model::query_objects::QueryObject>,
    provisional: Option<&ProvisionalQueries>,
    hash: QueryId,
) -> Result<Option<Definitions>, StoreError> {
    let checked = if let Some(object) = stored {
        crate::query_objects::validate_result_bindings(authored, &object)?;
        CheckedQuery::check(object)?
    } else if let Some(checked) = provisional.and_then(|prepared| prepared.object(hash)) {
        crate::query_objects::validate_result_bindings(authored, checked.object())?;
        checked.clone()
    } else {
        return Ok(None);
    };
    Ok(Some(checked.saved_queries()?))
}

#[cfg(test)]
mod tests;
