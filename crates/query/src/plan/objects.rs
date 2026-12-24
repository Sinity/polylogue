//! Saving a query object and replaying it use Polylogue's built-in declarations.
use super::*;
use crate::asked::{self, AskedFields};
use polylogue_model::query_objects::{QueryEdge, QueryObject, SavedQueryDefinition, SourceOutput};
use query_language::identity;
use std::collections::{BTreeSet, VecDeque};
use std::sync::Arc;

fn language(error: query_language::Error) -> QueryError {
    QueryError::language(error, "")
}
fn built_in_catalog() -> Arc<Catalog> {
    crate::catalog::catalog(&[])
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
        let mut meaning = (*built_in_catalog()).clone();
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
fn catalog(outputs: &[SourceOutput], asked: &AskedFields) -> Arc<Catalog> {
    let mut catalog = built_in_catalog();
    if !asked.is_empty() {
        crate::catalog::with_asked(Arc::make_mut(&mut catalog), asked);
    }
    if !outputs.is_empty() {
        Arc::make_mut(&mut catalog).source_outputs =
            outputs.iter().map(SourceOutput::catalog_output).collect();
    }
    catalog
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

fn sources(query: &Query) -> Result<Vec<(Source, OutputSource)>, QueryError> {
    let mut sources = Vec::new();
    let mut query = query.clone();
    walk(
        &mut query,
        &mut |query| {
            let key = match &query.source {
                Source::Saved {
                    name, arguments, ..
                } => OutputSource::Saved {
                    name: name.clone(),
                    arguments: arguments.clone(),
                },
                Source::Result {
                    reference, part, ..
                } => OutputSource::Result {
                    reference: reference.clone(),
                    part: *part,
                },
                _ => return Ok(()),
            };
            sources.push((query.source.clone(), key));
            Ok(())
        },
        &mut |_, _| Ok(()),
    )?;
    Ok(sources)
}
fn used_outputs(
    query: &Query,
    catalog: &Catalog,
) -> Result<Vec<query_language::catalog::SourceOutput>, QueryError> {
    let mut outputs: Vec<query_language::catalog::SourceOutput> = Vec::new();
    for (source, key) in sources(query)? {
        // Shared binding matches arguments, including lexical
        // quoting and argument order. Its validated catalog rejects duplicates.
        let schema = catalog
            .source_output(&source)
            .cloned()
            .ok_or_else(|| QueryError::invalid("source needs exactly one saved output schema"))?;
        let output = query_language::catalog::SourceOutput {
            source: key,
            schema,
        };
        if !outputs.contains(&output) {
            outputs.push(output);
        }
    }
    Ok(outputs)
}
fn capture_outputs(query: &Query, catalog: &Catalog) -> Result<Vec<SourceOutput>, QueryError> {
    used_outputs(query, catalog)?
        .into_iter()
        .map(|output| {
            Ok(SourceOutput {
                source: output.source,
                schema: output.schema,
            })
        })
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
fn edges(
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
fn dependencies(edges: &[QueryEdge]) -> Vec<QueryId> {
    let mut ids = BTreeMap::new();
    for edge in edges {
        if let QueryEdge::Saved { query } | QueryEdge::Combine { query } | QueryEdge::In { query } =
            edge
        {
            ids.insert(query.to_string(), *query);
        }
    }
    ids.into_values().collect()
}
/// An inline composition body saved as a definition, like a named input,
/// unless one with its identity is already there or it is `except`.
fn add_inline_definition(
    query: &Query,
    catalog: &Catalog,
    asked: &AskedFields,
    except: Option<QueryId>,
    definitions: &mut Vec<SavedQueryDefinition>,
) -> Result<(), QueryError> {
    let identified = identified(query, catalog, asked)?;
    if except == Some(identified.query_id)
        || definitions
            .iter()
            .any(|node| node.query_id == identified.query_id)
    {
        query_language::depth::json::drop(identified.normal_form);
        return Ok(());
    }
    definitions.push(SavedQueryDefinition {
        query_id: identified.query_id,
        normal_form: identified.normal_form,
        parameters: identified.parameters,
        query: query.clone(),
        source_outputs: capture_outputs(query, catalog)?,
    });
    Ok(())
}
pub(super) fn from_plan(plan: &Plan) -> Result<QueryObject, QueryError> {
    if let Some(object) = &plan.saved_object {
        return Ok((**object).clone());
    }
    let outputs = capture_outputs(&plan.identity, &plan.identity_catalog)?;
    let catalog = &plan.identity_catalog;
    let asked = &plan.bindings.asked;
    let mut saved_definitions = plan.saved_definitions.clone();
    // Inline composition bodies are saved as definitions, like named inputs.
    let mut query = plan.identity.clone();
    let mut first = true;
    walk(
        &mut query,
        &mut |query| {
            if first {
                first = false;
                return Ok(());
            }
            add_inline_definition(query, catalog, asked, None, &mut saved_definitions)
        },
        &mut |_, _| Ok(()),
    )?;
    saved_definitions.sort_by_key(|node| node.query_id.to_string());
    saved_definitions.dedup_by_key(|node| node.query_id);
    let edges = edges(&plan.identity, catalog, asked)?;
    let root = identified(&plan.identity, catalog, asked)?;
    let object = QueryObject {
        id: plan.query_id,
        normal_form: root.normal_form,
        parameters: root.parameters,
        query: plan.identity.clone(),
        source_outputs: outputs,
        definitions: saved_definitions,
        dependencies: dependencies(&edges),
        edges,
    };
    Ok(object)
}
fn all_outputs(object: &QueryObject) -> Result<Vec<SourceOutput>, QueryError> {
    let mut outputs: Vec<SourceOutput> = Vec::new();
    for output in object.source_outputs.iter().chain(
        object
            .definitions
            .iter()
            .flat_map(|node| node.source_outputs.iter()),
    ) {
        let output = output.clone();
        if let Some(previous) = outputs.iter().find(|old| old.source == output.source) {
            if previous != &output {
                return Err(QueryError::invalid("conflicting saved output schemas"));
            }
        } else {
            outputs.push(output);
        }
    }
    Ok(outputs)
}
/// A stored query checked once against the current declarations, with the
/// plan that runs it again. The declarations may have changed since it was
/// stored, and a damaged record must not run, so nothing uses a stored query
/// any other way.
#[derive(Clone, Debug)]
pub struct CheckedQuery {
    object: Arc<QueryObject>,
    plan: Plan,
}
impl PartialEq for CheckedQuery {
    fn eq(&self, other: &Self) -> bool {
        self.object == other.object
    }
}
impl CheckedQuery {
    /// Check the object against the built-in declarations and the complete
    /// immutable set of definitions. This function performs no reads.
    pub fn check(object: QueryObject) -> Result<Arc<Self>, QueryError> {
        let actual = identity::query_id_from_normal_form(&object.normal_form, &object.parameters)
            .map_err(language)?;
        if actual != object.id {
            return Err(QueryError::invalid(
                "saved question hash differs from its normal form",
            ));
        }
        for node in &object.definitions {
            if identity::query_id_from_normal_form(&node.normal_form, &node.parameters)
                .map_err(language)?
                != node.query_id
            {
                return Err(QueryError::invalid(
                    "saved dependency hash differs from its normal form",
                ));
            }
        }
        let catalog = runtime_catalog(&object)?;
        let asked = asked_by(&object)?;
        check_node(
            object.id,
            &object.normal_form,
            &object.parameters,
            &object.query,
            &object.source_outputs,
        )?;
        let actual_edges = edges(&object.query, &catalog, &asked)?;
        if actual_edges != object.edges || dependencies(&actual_edges) != object.dependencies {
            return Err(QueryError::invalid(
                "question composition edges do not match its syntax",
            ));
        }
        let mut nodes = Vec::new();
        let mut by_id = BTreeMap::new();
        for node in &object.definitions {
            let bound = check_node(
                node.query_id,
                &node.normal_form,
                &node.parameters,
                &node.query,
                &node.source_outputs,
            )?;
            nodes.push((node.query_id, bound));
            if by_id.insert(node.query_id.to_string(), node).is_some() {
                return Err(QueryError::invalid("duplicate saved question body"));
            }
        }
        let mut seen = BTreeSet::new();
        let mut queue = VecDeque::from(object.dependencies.clone());
        while let Some(id) = queue.pop_front() {
            let key = id.to_string();
            if !seen.insert(key.clone()) {
                continue;
            }
            let node = by_id
                .get(&key)
                .ok_or_else(|| QueryError::invalid(format!("missing saved question {id}")))?;
            queue.extend(dependencies(&edges(&node.query, &catalog, &asked)?));
        }
        if seen.len() != by_id.len() {
            return Err(QueryError::invalid(
                "question contains an unrelated saved definition",
            ));
        }
        let bindings = kept_bindings(&object, nodes, &catalog)?;
        // A supplied schema cannot add a field outside the relation its saved
        // definition declares. Saved outputs remain identified immutable inputs.
        for output in &catalog.source_outputs {
            if let OutputSource::Saved { name, arguments } = &output.source {
                let source = Query {
                    source: Source::Saved {
                        name: name.clone(),
                        arguments: arguments.clone(),
                        condition: None,
                        output: SourceColumns::Known,
                    },
                    attach: vec![],
                    transforms: vec![],
                };
                let expanded = crate::compile::source::expand_ast(source, &bindings, None)?;
                let expanded = crate::reads::bind(&expanded, &catalog)
                    .map_err(language)?
                    .into_query();
                let (_, actual) = crate::compile::schema::output_metadata(&expanded, &catalog)?;
                if actual != output.schema {
                    return Err(QueryError::invalid(
                        "saved output schema differs from its saved definition",
                    ));
                }
            }
        }
        let object = Arc::new(object);
        let plan = plan_again(&object, bindings, catalog)?;
        Ok(Arc::new(Self { object, plan }))
    }

    pub fn object(&self) -> &QueryObject {
        &self.object
    }
    /// The query as it runs again, without resolving current names.
    pub fn plan(&self) -> &Plan {
        &self.plan
    }
    pub fn into_plan(self: Arc<Self>) -> Plan {
        Arc::unwrap_or_clone(self).plan
    }

    /// Whether `id` is the query or one of its saved definitions.
    pub(crate) fn defines(&self, id: QueryId) -> bool {
        self.object.id == id
            || self
                .object
                .definitions
                .iter()
                .any(|node| node.query_id == id)
    }

    /// The query and its definitions as saved queries, each under its
    /// identity, so a saved name can point at one without resolving mutable
    /// aliases. Their trees have positions in the text they show.
    pub fn saved_queries(self: &Arc<Self>) -> Result<crate::Definitions, QueryError> {
        let plan = &self.plan;
        let mut saved = plan.bindings.saved.clone();
        saved.insert(
            self.object.id.to_string(),
            vec![frozen(self.object.id, plan.text.clone(), None)],
        );
        for definition in saved.values_mut().flatten() {
            let crate::SavedQueryBody::Available {
                syntax,
                object,
                parsed,
            } = &mut definition.body
            else {
                unreachable!("a checked definition has its body")
            };
            let tree = crate::reads::parse(syntax, &plan.catalog).map_err(language)?;
            *parsed = Some(Arc::new(tree));
            *object = Some(self.clone());
        }
        Ok(saved)
    }

    /// A saved node and exactly its dependencies.
    pub(super) fn definition_with_dependencies(
        &self,
        query_id: QueryId,
    ) -> Result<(SavedQueryDefinition, Vec<SavedQueryDefinition>), QueryError> {
        let object = &*self.object;
        let node = if query_id == object.id {
            root_definition(object)
        } else {
            object
                .definitions
                .iter()
                .find(|node| node.query_id == query_id)
                .cloned()
                .ok_or_else(|| QueryError::invalid("saved query differs from its declared hash"))?
        };
        let catalog = &self.plan.catalog;
        let asked = &self.plan.bindings.asked;
        let mut queue = VecDeque::from(dependencies(&edges(&node.query, catalog, asked)?));
        let mut seen = BTreeSet::new();
        let mut dependency_nodes = Vec::new();
        while let Some(id) = queue.pop_front() {
            if !seen.insert(id.to_string()) {
                continue;
            }
            let dependency = object
                .definitions
                .iter()
                .find(|node| node.query_id == id)
                .ok_or_else(|| QueryError::invalid(format!("missing saved query:{id}")))?;
            queue.extend(dependencies(&edges(&dependency.query, catalog, asked)?));
            dependency_nodes.push(dependency.clone());
        }
        Ok((node, dependency_nodes))
    }
}

/// A definition kept with a stored query, named by its identity.
fn frozen(id: QueryId, syntax: String, parsed: Option<Query>) -> crate::SavedQuery {
    let name = id.to_string();
    crate::SavedQuery {
        text: syntax.clone(),
        revision: name.clone(),
        root: name,
        hash: id,
        denominator: None,
        conflicts: vec![],
        body: crate::SavedQueryBody::Available {
            object: None,
            syntax,
            parsed: parsed.map(Arc::new),
        },
    }
}

pub(super) fn root_definition(object: &QueryObject) -> SavedQueryDefinition {
    SavedQueryDefinition {
        query_id: object.id,
        normal_form: query_language::depth::json::clone(&object.normal_form),
        parameters: object.parameters.clone(),
        query: object.query.clone(),
        source_outputs: object.source_outputs.clone(),
    }
}

/// The archive's fields the query and its definitions name.
fn asked_by(object: &QueryObject) -> Result<AskedFields, QueryError> {
    let mut asked = asked::declared_in(&object.parameters)?;
    for node in &object.definitions {
        asked::merge(&mut asked, asked::declared_in(&node.parameters)?)?;
    }
    Ok(asked)
}
/// Bind only the declarations kept with this immutable set of definitions.
fn runtime_catalog(object: &QueryObject) -> Result<Arc<Catalog>, QueryError> {
    Ok(catalog(&all_outputs(object)?, &asked_by(object)?))
}
/// The definitions and saved result columns kept with `object`, whose
/// definitions are bound as `nodes`.
fn kept_bindings(
    object: &QueryObject,
    nodes: Vec<(QueryId, BoundQuery)>,
    catalog: &Catalog,
) -> Result<Bindings, QueryError> {
    let mut bindings = Bindings {
        asked: asked_by(object)?,
        ..Default::default()
    };
    for (id, bound) in nodes {
        let syntax = crate::reads::render_bound(&bound, catalog).map_err(language)?;
        let mut query = bound.into_query();
        diagnostics::clear_spans(&mut query);
        let definition = frozen(id, syntax, Some(query));
        bindings.saved.insert(id.to_string(), vec![definition]);
    }
    for output in all_outputs(object)? {
        if let OutputSource::Result { reference, part } = &output.source {
            let id = reference
                .strip_prefix("result:")
                .ok_or_else(|| QueryError::invalid("saved output has no stored result identity"))?;
            let unit = output.schema.unit.clone().unwrap_or_default();
            let columns = output
                .schema
                .fields
                .iter()
                .map(|field| {
                    use query_language::catalog::FieldKind;
                    let kind = match field.kind {
                        FieldKind::Integer | FieldKind::Number => crate::ColKind::Number,
                        FieldKind::Money => crate::ColKind::Money,
                        FieldKind::Time => crate::ColKind::Time,
                        FieldKind::Duration => crate::ColKind::Duration,
                        FieldKind::Bool => crate::ColKind::Bool,
                        FieldKind::Json => crate::ColKind::Json,
                        FieldKind::List(ref inner) if **inner == FieldKind::Reference => {
                            crate::ColKind::Ids
                        }
                        FieldKind::List(_) => crate::ColKind::Json,
                        _ => crate::ColKind::Text,
                    };
                    crate::Column {
                        name: field.name.clone(),
                        kind,
                        reference: (field.kind == FieldKind::Reference)
                            .then(|| {
                                field
                                    .unit
                                    .as_deref()
                                    .and_then(crate::ColumnReference::from_unit)
                            })
                            .flatten(),
                    }
                })
                .collect();
            let saved_result = bindings
                .saved_results
                .entry(id.to_owned())
                .or_insert_with(|| crate::SavedResultSource {
                    output_metadata: Default::default(),
                    shape: None,
                    row_identity: false,
                    unit: unit.clone(),
                    columns: vec![],
                    match_columns: vec![],
                });
            if !saved_result.unit.is_empty() && !unit.is_empty() && saved_result.unit != unit {
                return Err(QueryError::invalid(
                    "saved output parts disagree about their row domain",
                ));
            }
            if saved_result.unit.is_empty() {
                saved_result.unit = unit;
            }
            match part {
                ResultPart::Rows => {
                    saved_result.columns = columns;
                    saved_result.output_metadata.rows = Some(output.schema.clone());
                }
                ResultPart::Matches => {
                    saved_result.match_columns = columns;
                    saved_result.output_metadata.matches = Some(output.schema.clone());
                }
            }
        }
    }
    Ok(bindings)
}
fn check_node(
    id: QueryId,
    form: &serde_json::Value,
    parameters: &BTreeMap<String, String>,
    query: &Query,
    outputs: &[SourceOutput],
) -> Result<BoundQuery, QueryError> {
    let asked = asked::declared_in(parameters)?;
    let catalog = catalog(outputs, &asked);
    if asked::parameters(form, &asked)? != *parameters {
        return Err(QueryError::invalid(
            "stored query does not declare the fields it names",
        ));
    }
    let actual = identity::query_id_from_normal_form(form, parameters).map_err(language)?;
    // Normal forms are as deep as the query; the shared walkers compare and
    // drop them without recursing on the stack.
    use query_language::depth::json;
    let written = identity::normal_form(query, &catalog).map_err(language)?;
    let agrees = json::equal(&written, form);
    json::drop(written);
    if actual != id || !agrees {
        return Err(QueryError::invalid(
            "question identity, normal form and typed syntax disagree",
        ));
    }
    let bound = crate::reads::bind(query, &catalog).map_err(language)?;
    let rebound = identity::normal_form(bound.query(), &catalog).map_err(language)?;
    let agrees = json::equal(&rebound, form);
    json::drop(rebound);
    if !agrees {
        return Err(QueryError::invalid(
            "saved question changes when bound to built-in declarations",
        ));
    }
    let recorded: Vec<_> = outputs.iter().map(SourceOutput::catalog_output).collect();
    if used_outputs(query, &catalog)? != recorded {
        return Err(QueryError::invalid(
            "question contains unused or unordered output schemas",
        ));
    }
    Ok(bound)
}
/// Rebuild the same query from accepted execution inputs, without resolving
/// saved names against a newer catalog snapshot.
pub fn rerun_binding(
    binding: &polylogue_model::query_objects::RerunBinding,
) -> Result<Plan, QueryError> {
    let outputs: Vec<SourceOutput> = binding
        .source_outputs
        .iter()
        .map(|output| SourceOutput {
            source: output.source.clone(),
            schema: output.schema.clone(),
        })
        .collect();
    let asked = &binding.asked;
    let catalog = catalog(&outputs, asked);
    let mut definitions = Vec::new();
    let mut queries = vec![binding.bound_ast.clone()];
    queries.extend(
        binding
            .definitions
            .iter()
            .map(|definition| definition.ast.clone()),
    );
    for mut query in queries {
        walk(
            &mut query,
            &mut |query| {
                let root = Some(binding.context.query);
                add_inline_definition(query, &catalog, asked, root, &mut definitions)
            },
            &mut |_, _| Ok(()),
        )?;
    }
    let edges = edges(&binding.bound_ast, &catalog, asked)?;
    let root = identified(&binding.bound_ast, &catalog, asked)?;
    let object = QueryObject {
        id: binding.context.query,
        normal_form: root.normal_form,
        parameters: root.parameters,
        query: binding.bound_ast.clone(),
        source_outputs: capture_outputs(&binding.bound_ast, &catalog)?,
        definitions,
        dependencies: dependencies(&edges),
        edges,
    };
    let expected = binding
        .context
        .versions
        .get("catalog")
        .map(String::as_str)
        .ok_or_else(|| QueryError::invalid("accepted execution has no catalog identity"))?;
    if expected != catalog_fingerprint() {
        return Err(QueryError::StaleCursor {
            reason: "the query declarations changed since this run; run the query again".into(),
        });
    }
    let mut plan = rerun(&object)?;
    plan.text = binding.original_text.clone();
    plan.definitions = binding
        .definitions
        .iter()
        .map(|definition| ResolvedDefinition {
            name: definition.name.clone(),
            revision: definition.revision.clone(),
            root: definition.root.clone(),
            query_id: definition.query_id,
        })
        .collect();
    Ok(plan)
}

/// Reconstruct a pure plan without resolving current aliases or reading data.
pub fn rerun(object: &QueryObject) -> Result<Plan, QueryError> {
    Ok(CheckedQuery::check(object.clone())?.into_plan())
}

/// The plan of an object checked against `catalog`, over the definitions
/// kept with it.
fn plan_again(
    object: &Arc<QueryObject>,
    bindings: Bindings,
    catalog: Arc<Catalog>,
) -> Result<Plan, QueryError> {
    let mut query = object.query.clone();
    diagnostics::clear_spans(&mut query);
    query_language::format::canonicalize(&mut query, &catalog).map_err(language)?;
    let original = Arc::new(crate::reads::bind(&query, &catalog).map_err(language)?);
    let text = crate::reads::render_bound(&original, &catalog).map_err(language)?;
    let mut diagnostics = Diagnostics::new(&text);
    let mut splices_saved_source = false;
    walk(
        &mut query,
        &mut |query| {
            splices_saved_source |= matches!(query.source, Source::Saved { .. });
            Ok(())
        },
        &mut |_, _| Ok(()),
    )?;
    let (expanded, expanded_text) = if splices_saved_source {
        let expanded = expand_bound(original.query(), &catalog, &bindings, &mut diagnostics)?;
        let presentation = crate::reads::render_bound(&expanded, &catalog).map_err(language)?;
        (Arc::new(expanded), presentation)
    } else {
        (original.clone(), text.clone())
    };
    Ok(Plan {
        saved_object: Some(object.clone()),
        original,
        expanded,
        expanded_text,
        diagnostics,
        text,
        identity: object.query.clone(),
        bindings,
        catalog: catalog.clone(),
        definitions: vec![],
        saved_definitions: object.definitions.clone(),
        identity_catalog: catalog,
        query_id: object.id,
    })
}
