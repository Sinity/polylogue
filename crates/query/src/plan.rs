//! A bound query keeps its source references instead of replacing identity with a plan hash.
use crate::{Bindings, QueryError, ast::*};
use query_language::{
    bind::BoundQuery,
    catalog::{Catalog, OutputSource, SourceOutput},
    identity::QueryId,
};
use serde::Serialize;
use std::collections::BTreeMap;
mod diagnostics;
mod objects;
mod values;
pub(crate) use diagnostics::Diagnostics;
pub use objects::{
    catalog_fingerprint, query_id_from_reference, referenced_query_ids, referenced_saved_names,
    referenced_saved_results, rerun, rerun_binding, saved_query_bindings, validate_object,
};
use std::sync::Arc;

#[derive(Clone, Debug, Serialize)]
pub struct ResolvedDefinition {
    pub name: String,
    pub revision: String,
    pub root: String,
    pub query_id: QueryId,
}
#[derive(Clone, Debug)]
pub struct Plan {
    saved_object: Option<polylogue_model::query_objects::QueryObject>,
    original: BoundQuery,
    expanded: BoundQuery,
    expanded_text: String,
    diagnostics: Diagnostics,
    text: String,
    identity: Query,
    catalog: Arc<Catalog>,
    definitions: Vec<ResolvedDefinition>,
    bindings: Bindings,
    saved_definitions: Vec<polylogue_model::query_objects::SavedQueryDefinition>,
    identity_catalog: Arc<Catalog>,
    query_id: QueryId,
}
impl Plan {
    /// Clock-free output metadata from this plan's already resolved relation.
    pub fn output_schema(&self) -> Result<query_language::catalog::OutputSchema, QueryError> {
        crate::compile::schema::bound_output_metadata(&self.expanded, &self.catalog)
            .map(|(produced, _)| produced)
    }
    /// Declarations of the physical columns this producer emits.
    pub fn output_schema_for_columns(
        &self,
        columns: &[crate::Column],
    ) -> Result<query_language::catalog::OutputSchema, QueryError> {
        use query_language::catalog::{Field, FieldKind};
        let (mut produced, scope) =
            crate::compile::schema::bound_output_metadata(&self.expanded, &self.catalog)?;
        let mut fields = Vec::with_capacity(columns.len());
        for column in columns {
            let mut field = produced
                .fields
                .iter()
                .find(|field| field.name == column.name)
                .or_else(|| scope.fields.iter().find(|field| field.name == column.name))
                .or_else(|| {
                    let mut candidates = scope
                        .fields
                        .iter()
                        .filter(|field| column_name(&field.name) == column.name);
                    let field = candidates.next()?;
                    candidates.next().is_none().then_some(field)
                })
                .cloned();
            if field.is_none() && column.kind != crate::ColKind::Text {
                field = Some(Field {
                    kind: crate::compile::source::column_kind(column.kind),
                    ..Field::default()
                });
            }
            let mut field = field.ok_or_else(|| QueryError::Unavailable {
                reason: format!(
                    "producer has no logical declaration for column {:?}",
                    column.name
                ),
            })?;
            field.name = column.name.clone();
            if column.reference.is_some() {
                // The producer's column fixes the reference target. Filter-only
                // catalog matching rules need not describe its emitted value.
                field.kind = FieldKind::Reference;
                field.unit = column.reference.map(|reference| reference.unit().into());
            }
            fields.push(field);
        }
        produced.fields = fields;
        produced.main_time = produced
            .main_time
            .filter(|name| produced.fields.iter().any(|field| &field.name == name));
        Ok(produced)
    }
    /// Queryable fields of this resolved relation, separate from columns.
    pub fn relation_scope(&self) -> Result<query_language::catalog::OutputSchema, QueryError> {
        let produced = self.output_schema()?;
        crate::compile::schema::relation_scope(&self.expanded, &produced)
    }
    pub fn bindings(&self) -> &Bindings {
        &self.bindings
    }
    pub fn query_object(&self) -> Result<polylogue_model::query_objects::QueryObject, QueryError> {
        objects::from_plan(self)
    }
    /// The expanded query bound whole for one execution: times resolved
    /// against its clock, its columns, origins and conversation resolver.
    pub fn bound(
        &self,
        options: &crate::Options,
    ) -> Result<crate::bound::QueryBinding, QueryError> {
        let binder = crate::filter::Binder {
            text: self.diagnostic_text(),
            origins: &options.origins,
            clock: &options.clock,
            conversation_session: options.conversation_session,
            saved: &self.bindings.saved,
            catalog: &self.catalog,
            expanding: &[],
            fields: &options.fields,
            saved_results: &self.bindings.saved_results,
        };
        crate::bound::QueryBinding::of(
            self.expanded.query().clone(),
            Some(crate::bound::TypingAt {
                typing: self.expanded.typing(),
                base: Default::default(),
            }),
            &binder,
        )
        .map_err(|error| self.locate_diagnostic(error))
    }
    pub fn expanded_query(&self) -> &BoundQuery {
        &self.expanded
    }
    /// Display the expanded query without changing its execution or source locations.
    pub fn expanded_text(&self) -> &str {
        &self.expanded_text
    }
    /// Positions in the execution tree address the caller's text and any
    /// saved bodies that supplied its nodes.
    pub fn diagnostic_text(&self) -> &str {
        &self.diagnostics.text
    }
    pub fn locate_diagnostic(&self, error: QueryError) -> QueryError {
        self.diagnostics.locate(error)
    }
    pub fn text(&self) -> &str {
        &self.text
    }
    pub fn bound_query(&self) -> &BoundQuery {
        &self.original
    }
    #[cfg(test)]
    pub fn identity_query(&self) -> &Query {
        &self.identity
    }
    /// The saved query invoked as a whole, including typed arguments.
    pub fn saved_source(&self) -> Option<&str> {
        let query = self.original.query();
        if query.transforms.is_empty()
            && query.attach.is_empty()
            && let Source::Saved {
                name,
                condition: None,
                ..
            } = &query.source
        {
            Some(name)
        } else {
            None
        }
    }
    pub fn catalog(&self) -> &Arc<Catalog> {
        &self.catalog
    }
    pub fn definitions(&self) -> &[ResolvedDefinition] {
        &self.definitions
    }
    pub fn query_id(&self) -> QueryId {
        self.query_id
    }
    /// Figures declare the denominator of the root measurement, independently
    /// of count predicates used only to select rows.
    pub fn requires_denominator(&self) -> bool {
        self.expanded.query().transforms.iter().any(|transform| {
            matches!(transform.kind, TransformKind::Aggregate { .. })
                || crate::transform_spans::measures(transform)
        })
    }
}

/// The identity of the implicit session query that names these references.
pub fn reference_union_id(
    references: &[polylogue_model::Reference],
) -> Result<QueryId, QueryError> {
    let condition = Condition {
        span: Span::default(),
        kind: ConditionKind::Or {
            conditions: references
                .iter()
                .map(|reference| Condition {
                    span: Span::default(),
                    kind: ConditionKind::Reference {
                        reference: reference.to_string(),
                    },
                })
                .collect(),
        },
    };
    let query = Query {
        source: Source::Unit {
            unit: "sessions".into(),
            implicit: true,
            condition: Some(condition),
        },
        attach: vec![],
        transforms: vec![],
    };
    query_language::identity::query_id(&query, &crate::catalog::catalog(&[]), &BTreeMap::new())
        .map_err(|error| QueryError::language(error, ""))
}

/// Product reference resolution is explicit and happens against the caller's pinned read.
pub fn prepare(
    text: &str,
    options: &Bindings,
    mut resolve: impl FnMut(&mut ConditionKind) -> Result<(), QueryError>,
) -> Result<Plan, QueryError> {
    prepare_inner(text, options, &mut resolve, &mut Vec::new())
}
fn prepare_inner(
    text: &str,
    options: &Bindings,
    resolve: &mut impl FnMut(&mut ConditionKind) -> Result<(), QueryError>,
    stack: &mut Vec<String>,
) -> Result<Plan, QueryError> {
    query_language::depth::deeper(|| {
        let mut catalog = options.catalog();
        let mut query = crate::parse::with_catalog(text, &catalog)?;
        let written = query.clone();
        walk(
            &mut query,
            &mut |query| {
                if let Source::Result { reference, .. } = &mut query.source {
                    let name = reference.strip_prefix("result:").unwrap_or(reference);
                    if let Some(id) = options.saved_result_names.get(name) {
                        *reference = format!("result:{id}");
                    }
                }
                Ok(())
            },
            &mut |_| Ok(()),
        )?;
        let mut definitions = Vec::new();
        let mut saved_definitions: Vec<polylogue_model::query_objects::SavedQueryDefinition> =
            Vec::new();
        let mut identities = BTreeMap::<String, QueryId>::new();
        let mut splices_saved_source = false;
        walk(
            &mut query,
            &mut |query| {
                if let Source::Saved {
                    name, arguments, ..
                } = &query.source
                {
                    splices_saved_source = true;
                    let mut source = query.clone();
                    source.transforms.clear();
                    source.attach.clear();
                    if let Source::Saved { condition, .. } = &mut source.source {
                        *condition = None;
                    }
                    let source = crate::compile::source::expand_ast(source, options, None)?;
                    let (_, schema) = crate::compile::schema::output_metadata(&source, &catalog)?;
                    let source = OutputSource::Saved {
                        name: name.clone(),
                        arguments: arguments.clone(),
                    };
                    if catalog.source_output(&query.source).is_none() {
                        Arc::make_mut(&mut catalog)
                            .source_outputs
                            .push(SourceOutput { source, schema });
                    }
                }
                Ok(())
            },
            &mut |_| Ok(()),
        )?;
        normalize_references(&mut query, &options.origins)?;

        let bound =
            crate::reads::bind(&query, &catalog).map_err(|e| QueryError::language(e, text))?;
        let (mut query, typing) = bound.into_parts();
        values::normalize(&mut query, &typing)?;
        walk(&mut query, &mut |_| Ok(()), &mut |condition| {
            resolve(&mut condition.kind)
        })?;
        normalize_references(&mut query, &options.origins)?;
        // Every AND, OR and set in the order the canonical text parses to,
        // so every spelling of a query is one tree. The nodes keep the
        // spans of the text the caller wrote, where refusals are placed.
        query_language::format::canonicalize(&mut query, &catalog)
            .map_err(|e| QueryError::language(e, text))?;
        let original =
            crate::reads::bind(&query, &catalog).map_err(|e| QueryError::language(e, text))?;
        values::check(&mut original.query().clone(), original.typing())?;
        let original_text = text.to_owned();
        let mut identity = original.query().clone();
        for name in referenced_saved_names(&identity) {
            if identities.contains_key(&name) {
                continue;
            }
            crate::compile::source::refuse_cycle(&name, stack, 0)?;
            let definition = crate::compile::saved_definition(&name, options)?;
            if let crate::SavedQueryBody::Available {
                object: Some(object),
                ..
            } = &definition.body
            {
                let (node, dependency_nodes) =
                    objects::definition_with_dependencies(object, definition.hash)?;
                for node in std::iter::once(node).chain(dependency_nodes) {
                    if !saved_definitions
                        .iter()
                        .any(|existing| existing.query_id == node.query_id)
                    {
                        saved_definitions.push(node);
                    }
                }
                definitions.push(ResolvedDefinition {
                    name: name.clone(),
                    revision: definition.revision.clone(),
                    root: definition.root.clone(),
                    query_id: definition.hash,
                });
                identities.insert(name, definition.hash);
                continue;
            }
            stack.push(name.clone());
            let nested = prepare_inner(definition.executable_text()?, options, resolve, stack)?;
            stack.pop();
            if nested.query_id != definition.hash {
                return Err(QueryError::invalid(format!(
                    "saved query {name:?} differs from its declared hash"
                )));
            }
            let object = nested.query_object()?;
            saved_definitions.push(objects::root_definition(&object));
            for dependency in object.definitions {
                if !saved_definitions
                    .iter()
                    .any(|known| known.query_id == dependency.query_id)
                {
                    saved_definitions.push(dependency);
                }
            }
            definitions.push(ResolvedDefinition {
                name: name.clone(),
                revision: definition.revision.clone(),
                root: definition.root.clone(),
                query_id: nested.query_id,
            });
            for definition in nested.definitions {
                if !definitions
                    .iter()
                    .any(|d| d.name == definition.name && d.revision == definition.revision)
                {
                    definitions.push(definition);
                }
            }
            identities.insert(name, nested.query_id);
        }
        walk(
            &mut identity,
            &mut |query| {
                if let Source::Unit { implicit, .. } = &mut query.source {
                    *implicit = false;
                }
                if let Source::Saved { name, .. } = &mut query.source {
                    *name = identities[name].to_string();
                }
                Ok(())
            },
            &mut |condition| {
                if let ConditionKind::Saved { name, .. } = &mut condition.kind {
                    *name = identities[name].to_string();
                }
                Ok(())
            },
        )?;
        // Saved sources are named by their query identity; without one
        // the identity catalog is the catalog itself.
        let mut identity_catalog = catalog.clone();
        if identity_catalog.source_outputs.iter().any(
            |output| matches!(&output.source, OutputSource::Saved { name, .. } if identities.contains_key(name)),
        ) {
            for output in &mut Arc::make_mut(&mut identity_catalog).source_outputs {
                if let OutputSource::Saved { name, .. } = &mut output.source
                    && let Some(hash) = identities.get(name)
                {
                    *name = hash.to_string();
                }
            }
        }
        let query_id =
            query_language::identity::query_id(&identity, &identity_catalog, &BTreeMap::new())
                .map_err(|e| QueryError::language(e, text))?;
        let mut diagnostics = Diagnostics::new(text);
        let (expanded, expanded_text) = if splices_saved_source {
            let expanded = expand_bound(original.query(), &catalog, options, &mut diagnostics)?;
            let presentation = crate::reads::render_bound(&expanded, &catalog)
                .map_err(|error| QueryError::language(error, text))?;
            (expanded, presentation)
        } else {
            (original.clone(), original_text)
        };
        crate::transform_spans::check_measure_last(
            &expanded.query().transforms,
            &written.transforms,
        )
        .map_err(|error| diagnostics.locate(error))?;
        let mut bindings = options.clone();
        // Names are presentation bindings, never additional stored results.
        // Every source in this plan now names the resolved immutable ID.
        let aliases = &bindings.saved_result_names;
        bindings
            .saved_results
            .retain(|name, _| !aliases.contains_key(name));
        Ok(Plan {
            saved_object: None,
            expanded,
            expanded_text,
            diagnostics,
            text: text.to_owned(),
            original,
            identity,
            catalog,
            definitions,
            bindings,
            saved_definitions,
            identity_catalog,
            query_id,
        })
    })
}

/// Splice and bind saved sources as syntax with their own diagnostic text.
fn expand_bound(
    query: &Query,
    catalog: &Catalog,
    bindings: &Bindings,
    diagnostics: &mut Diagnostics,
) -> Result<BoundQuery, QueryError> {
    let mut query = crate::compile::source::expand_ast(query.clone(), bindings, Some(diagnostics))
        .map_err(|error| diagnostics.locate(error))?;
    query_language::format::canonicalize(&mut query, catalog)
        .and_then(|()| crate::reads::bind(&query, catalog))
        .map_err(|error| diagnostics.locate(QueryError::language(error, &diagnostics.text)))
}

pub(crate) fn walk(
    query: &mut Query,
    on_query: &mut impl FnMut(&mut Query) -> Result<(), QueryError>,
    on_condition: &mut impl FnMut(&mut Condition) -> Result<(), QueryError>,
) -> Result<(), QueryError> {
    query_language::depth::deeper(|| {
        on_query(query)?;
        match &mut query.source {
            Source::Unit { condition, .. }
            | Source::Saved { condition, .. }
            | Source::Result { condition, .. } => {
                if let Some(c) = condition {
                    visit_condition(c, on_query, on_condition)?;
                }
            }
        }
        for attachment in &mut query.attach {
            for window in &mut attachment.windows {
                if let Window::Where(c) = window {
                    visit_condition(c, on_query, on_condition)?;
                }
            }
        }
        for stage in &mut query.transforms {
            match &mut stage.kind {
                TransformKind::Where { condition: c }
                | TransformKind::Scope {
                    condition: Some(c), ..
                } => visit_condition(c, on_query, on_condition)?,
                TransformKind::Combine { query, .. }
                | TransformKind::Join { query, .. }
                | TransformKind::Diff { query } => walk(query, on_query, on_condition)?,
                TransformKind::Extension { arguments, .. } => {
                    visit_extensions(arguments, on_query, on_condition)?
                }
                _ => {}
            }
        }
        Ok(())
    })
}
fn visit_condition(
    c: &mut Condition,
    on_query: &mut impl FnMut(&mut Query) -> Result<(), QueryError>,
    on_condition: &mut impl FnMut(&mut Condition) -> Result<(), QueryError>,
) -> Result<(), QueryError> {
    query_language::depth::deeper(|| {
        on_condition(c)?;
        match &mut c.kind {
            ConditionKind::And { conditions }
            | ConditionKind::Or { conditions }
            | ConditionKind::Sequence {
                steps: conditions, ..
            } => {
                for c in conditions {
                    visit_condition(c, on_query, on_condition)?;
                }
            }
            ConditionKind::Not { condition: c }
            | ConditionKind::Exists {
                condition: Some(c), ..
            }
            | ConditionKind::Count {
                condition: Some(c), ..
            } => visit_condition(c, on_query, on_condition)?,
            ConditionKind::In { query, .. } | ConditionKind::Order { query, .. } => {
                walk(query, on_query, on_condition)?
            }
            ConditionKind::Extension { arguments, .. } => {
                visit_extensions(arguments, on_query, on_condition)?
            }
            _ => {}
        }
        Ok(())
    })
}
fn visit_extensions(
    arguments: &mut [ExtensionArgument],
    on_query: &mut impl FnMut(&mut Query) -> Result<(), QueryError>,
    on_condition: &mut impl FnMut(&mut Condition) -> Result<(), QueryError>,
) -> Result<(), QueryError> {
    query_language::depth::deeper(|| {
        for argument in arguments {
            match argument {
                ExtensionArgument::Query(query) => walk(query, on_query, on_condition)?,
                ExtensionArgument::Condition(condition) => {
                    visit_condition(condition, on_query, on_condition)?
                }
                ExtensionArgument::Optional(arguments) | ExtensionArgument::List(arguments) => {
                    visit_extensions(arguments, on_query, on_condition)?
                }
                _ => {}
            }
        }
        Ok(())
    })
}

fn normalize_references(query: &mut Query, origins: &[String]) -> Result<(), QueryError> {
    walk(query, &mut |_| Ok(()), &mut |condition| {
        let ConditionKind::Reference { reference: text } = &condition.kind else {
            return Ok(());
        };
        let reference = polylogue_model::Reference::parse_with_origins(text, |origin| {
            origins.iter().any(|known| known == origin)
        })
        .ok();
        if let Some(reference) = reference.filter(|r| crate::catalog::reference_unit(r).is_some()) {
            condition.kind = ConditionKind::Reference {
                reference: reference.to_string(),
            };
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests;
