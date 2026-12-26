//! Saving a query object and replaying it use Polylogue's built-in declarations.
use super::*;
use crate::asked::{self, AskedFields};
use polylogue_model::query_objects::{QueryEdge, QueryObject};
use query_language::identity;
use std::collections::BTreeSet;

fn language(error: query_language::Error) -> QueryError {
    QueryError::language(error, "")
}

/// The version of the built-in declarations, independent of transport vocabulary.
/// This belongs in execution bindings, never in query identity.
/// The built-in catalog is fixed for the life of the process, so it is hashed once.
pub fn catalog_fingerprint() -> &'static str {
    static FINGERPRINT: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
        // Catalog has no arbitrary JSON maps; derived struct serialization has stable
        // field order even when serde_json's preserve_order feature is enabled.
        // Help text does not change what a query means, so editing it must
        // not stale stored runs.
        let mut meaning = (*crate::catalog::catalog(&[])).clone();
        for unit in &mut meaning.units {
            unit.help.clear();
            for field in &mut unit.fields {
                field.help.clear();
                field.read_as.clear();
            }
        }
        for function in &mut meaning.functions {
            function.help.clear();
        }
        for extension in &mut meaning.extensions {
            extension.help.clear();
        }
        let bytes = serde_json::to_vec(&meaning).expect("built-in catalog is serializable");
        blake3::hash(&bytes).to_hex().to_string()
    });
    &FINGERPRINT
}
fn parse_id(name: &str) -> Result<QueryId, QueryError> {
    if name.len() != 64 || !polylogue_model::is_query_hash(name) {
        return Err(QueryError::invalid(format!(
            "saved source {name:?} has no resolved question identity"
        )));
    }
    let hash = polylogue_model::BlobHash::parse(name)
        .map_err(|error| QueryError::invalid(format!("invalid question identity: {error}")))?;
    Ok(QueryId(hash.0))
}
/// Parse the `query:<hash>` reference carried by saved figure denominators.
pub fn query_id_from_reference(reference: &str) -> Result<QueryId, QueryError> {
    polylogue_model::Reference::parse(reference)
        .ok()
        .and_then(|reference| reference.query_id())
        .ok_or_else(|| QueryError::invalid("expected an exact lowercase query:<hash> reference"))
}
/// Saved names used by typed source and condition nodes, including nested
/// queries. Payload strings are not names. This inspects syntax only and does
/// not resolve definitions or load the objects they name.
pub fn referenced_saved_names(query: &Query) -> Vec<String> {
    let names = std::cell::RefCell::new(BTreeSet::new());
    let mut query = query.clone();
    walk(
        &mut query,
        &mut |query| {
            if let Source::Saved { name, .. } = &query.source {
                names.borrow_mut().insert(name.clone());
            }
            Ok(())
        },
        &mut |condition, _| {
            if let ConditionKind::Saved { name, .. } = &condition.kind {
                names.borrow_mut().insert(name.clone());
            }
            Ok(())
        },
    )
    .expect("collecting typed saved names is infallible");
    names.into_inner().into_iter().collect()
}

/// Kept results (`result:<id>`, by id) read as sources anywhere in the query,
/// nested queries included. Syntax only, like [`referenced_saved_names`].
pub fn referenced_saved_results(query: &Query) -> Vec<String> {
    let ids = std::cell::RefCell::new(BTreeSet::new());
    let mut query = query.clone();
    walk(
        &mut query,
        &mut |query| {
            if let Source::Result { reference, .. } = &query.source {
                ids.borrow_mut().insert(
                    reference
                        .strip_prefix("result:")
                        .unwrap_or(reference)
                        .to_owned(),
                );
            }
            Ok(())
        },
        &mut |condition, _| {
            if let ConditionKind::Reference { reference } = &condition.kind
                && let Some(result) = reference.strip_prefix(crate::filter::IN_RESULT)
            {
                ids.borrow_mut().insert(result.to_owned());
            }
            Ok(())
        },
    )
    .expect("collecting typed saved result references is infallible");
    ids.into_inner().into_iter().collect()
}

/// Saved query objects the parsed query names by hash. Other text, field
/// values and saved names are not object lookups.
pub fn referenced_query_ids(query: &Query) -> Vec<QueryId> {
    referenced_saved_names(query)
        .iter()
        .filter_map(|name| parse_id(name).ok())
        .collect()
}

fn edge_key(edge: &QueryEdge) -> String {
    match edge {
        QueryEdge::Saved { query } => format!("saved:{query}"),
        QueryEdge::Result { result } => format!("result:{result}"),
        QueryEdge::Combine { query } => format!("combine:{query}"),
        QueryEdge::In { query } => format!("in:{query}"),
    }
}
/// The query's normal form, the field declarations it depends on, and the
/// identity both give it.
struct Identified {
    query_id: QueryId,
    normal_form: serde_json::Value,
    parameters: BTreeMap<String, String>,
}
fn identified(
    query: &Query,
    catalog: &Catalog,
    asked: &AskedFields,
) -> Result<Identified, QueryError> {
    let normal_form = identity::normal_form(query, catalog).map_err(language)?;
    let parameters = asked::parameters(&normal_form, asked)?;
    Ok(Identified {
        query_id: identity::query_id_from_normal_form(&normal_form, &parameters)
            .map_err(language)?,
        normal_form,
        parameters,
    })
}
pub(super) fn query_id(
    query: &Query,
    catalog: &Catalog,
    asked: &AskedFields,
) -> Result<QueryId, QueryError> {
    let identified = identified(query, catalog, asked)?;
    query_language::depth::json::drop(identified.normal_form);
    Ok(identified.query_id)
}
/// What `query`, whose saved names are identities, is composed of.
pub fn edges(
    query: &Query,
    catalog: &Catalog,
    asked: &AskedFields,
) -> Result<Vec<QueryEdge>, QueryError> {
    let output = std::cell::RefCell::new(Vec::new());
    let mut query = query.clone();
    walk(
        &mut query,
        &mut |query| {
            match &query.source {
                Source::Saved { name, .. } => output.borrow_mut().push(QueryEdge::Saved {
                    query: parse_id(name)?,
                }),
                Source::Result { reference, .. } => output.borrow_mut().push(QueryEdge::Result {
                    result: reference.clone(),
                }),
                _ => {}
            }
            for stage in &query.transforms {
                if let TransformKind::Combine { query, .. }
                | TransformKind::Join { query, .. }
                | TransformKind::Diff { query } = &stage.kind
                {
                    output.borrow_mut().push(QueryEdge::Combine {
                        query: query_id(query, catalog, asked)?,
                    });
                }
            }
            Ok(())
        },
        &mut |condition, _| {
            match &condition.kind {
                ConditionKind::Saved { name, .. } => output.borrow_mut().push(QueryEdge::Saved {
                    query: parse_id(name)?,
                }),
                ConditionKind::Reference { reference } => {
                    if let Some(result) = reference.strip_prefix(crate::filter::IN_RESULT) {
                        output.borrow_mut().push(QueryEdge::Result {
                            result: format!("result:{result}"),
                        });
                    }
                }
                ConditionKind::In { query, .. } => output.borrow_mut().push(QueryEdge::In {
                    query: query_id(query, catalog, asked)?,
                }),
                _ => {}
            }
            Ok(())
        },
    )?;
    let mut output = output.into_inner();
    output.sort_by_key(edge_key);
    output.dedup();
    Ok(output)
}
/// The query as it is stored: its text with every saved name replaced by the
/// identity it had, which is enough to plan the same query again.
pub(super) fn from_plan(plan: &Plan) -> Result<QueryObject, QueryError> {
    let (catalog, asked) = (&plan.identity_catalog, &plan.bindings.asked);
    let root = identified(&plan.identity, catalog, asked)?;
    Ok(QueryObject {
        id: plan.query_id,
        text: crate::reads::format(&plan.identity, catalog).map_err(language)?,
        normal_form: root.normal_form,
        parameters: root.parameters,
        edges: edges(&plan.identity, catalog, asked)?,
    })
}

impl Bindings {
    /// Binds stored queries under their identities, with the archive's fields
    /// they were asked with.
    pub fn add_stored(&mut self, objects: &[QueryObject]) -> Result<(), QueryError> {
        for object in objects {
            asked::merge(&mut self.asked, asked::declared_in(&object.parameters)?)?;
            let name = object.id.to_string();
            self.saved.entry(name.clone()).or_insert_with(|| {
                vec![crate::SavedQuery {
                    text: object.text.clone(),
                    revision: name.clone(),
                    root: name,
                    hash: object.id,
                    denominator: None,
                    conflicts: vec![],
                    body: crate::SavedQueryBody::Available {
                        syntax: object.text.clone(),
                        parsed: Default::default(),
                    },
                }]
            });
        }
        Ok(())
    }
}

/// Plans a stored query again from its text, over the definitions stored with
/// it: `objects` as [`Plan::query_objects`] gives them, the query last. The
/// text is read by the declarations of this build. When it no longer reads as
/// the same query it is refused, never run as another one.
pub fn rerun(
    objects: &[QueryObject],
    saved_results: BTreeMap<String, crate::SavedResultSource>,
) -> Result<Plan, QueryError> {
    let Some(object) = objects.last() else {
        return Err(QueryError::invalid("no stored query to run again"));
    };
    let refused = |why: String| QueryError::Unavailable {
        reason: format!("query:{} cannot be run again: {why}", object.id),
    };
    let mut bindings = Bindings {
        saved_results,
        ..Default::default()
    };
    bindings.add_stored(objects)?;
    let mut plan = prepare(&object.text, &bindings).map_err(|error| refused(error.to_string()))?;
    if plan.query_id != object.id {
        return Err(refused(
            "its text means something else in this version".into(),
        ));
    }
    // Its names are identities; none was resolved for this run.
    plan.definitions.clear();
    Ok(plan)
}

/// Refuses to continue a run accepted under other declarations: its pages
/// would not be of one answer.
pub fn check_declarations(
    binding: &polylogue_model::query_objects::RerunBinding,
) -> Result<(), QueryError> {
    let accepted = binding
        .context
        .versions
        .get("catalog")
        .ok_or_else(|| QueryError::invalid("accepted execution has no catalog identity"))?;
    if accepted != catalog_fingerprint() {
        return Err(QueryError::StaleCursor {
            reason: "the query declarations changed since this run; run the query again".into(),
        });
    }
    Ok(())
}
