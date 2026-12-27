//! A bound query keeps its source references instead of replacing identity with a plan hash.
use crate::{Bindings, QueryError, ast::*};
use polylogue_model::query_objects::{QueryObject, RerunBinding, ResolvedDefinition};
use query_language::{
    bind::BoundQuery,
    catalog::{Catalog, OutputSource, SourceOutput},
    identity::QueryId,
};
use std::collections::BTreeMap;
mod diagnostics;
mod objects;
mod values;
pub(crate) use diagnostics::Diagnostics;
pub use objects::{
    catalog_fingerprint, check_declarations, edges, query_id_from_reference, referenced_query_ids,
    referenced_saved_names, referenced_saved_results, rerun,
};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct Plan {
    original: Arc<BoundQuery>,
    expanded: Arc<BoundQuery>,
    expanded_text: String,
    diagnostics: Diagnostics,
    text: String,
    identity: Query,
    catalog: Arc<Catalog>,
    definitions: Vec<ResolvedDefinition>,
    bindings: Bindings,
    /// The saved queries it names, each after those it names itself.
    saved_definitions: Vec<Arc<Plan>>,
    identity_catalog: Arc<Catalog>,
    query_id: QueryId,
}
impl Plan {
    /// Describe the original selection before expansion. Keep expressions
    /// with their operators and quoting where a paraphrase would lose scope.
    pub fn read_as(&self) -> String {
        let query = self.bound_query().query();
        let Source::Unit {
            unit, condition, ..
        } = &query.source
        else {
            return self.text.clone();
        };
        let mut description = unit.clone();
        if let Some(condition) = condition {
            let fragment = self
                .text
                .get(condition.span.start..condition.span.end)
                .unwrap_or(&self.text);
            match &condition.kind {
                ConditionKind::Text {
                    text,
                    mode: query_language::ast::TextMode::Word,
                } if !Unit::from_name(unit).is_some_and(|u| {
                    crate::defaults::is_reference(condition, u, &self.bindings.origins)
                }) =>
                {
                    description.push_str(&format!(" containing the word {text:?}"))
                }
                ConditionKind::Match { field, .. } => {
                    description.push_str(&format!(" matching {fragment}"));
                    if let Some(declaration) = self.catalog.field(unit, field)
                        && !declaration.read_as.is_empty()
                    {
                        description.push_str(&format!(" ({})", declaration.read_as));
                    }
                }
                _ => description.push_str(&format!(" where {fragment}")),
            }
        }
        for span in query
            .attach
            .iter()
            .map(|a| &a.span)
            .chain(query.transforms.iter().map(|t| &t.span))
        {
            if let Some(stage) = self.text.get(span.start..span.end) {
                description.push_str(", then ");
                description.push_str(stage.trim_start_matches('|').trim());
            }
        }
        description
    }

    /// Clock-free output metadata from this plan's already resolved relation.
    pub fn output_schema(&self) -> Result<query_language::catalog::OutputSchema, QueryError> {
        crate::compile::schema::bound_output_metadata(&self.expanded, &self.catalog)
            .map(|(produced, _)| produced)
    }
    /// Queryable fields of this resolved relation, separate from columns.
    pub fn relation_scope(&self) -> Result<query_language::catalog::OutputSchema, QueryError> {
        let produced = self.output_schema()?;
        crate::compile::schema::relation_scope(&self.expanded, &produced)
    }
    /// This plan with the asked fields its reader wants as columns: the
    /// query, and so its identity, stay the same.
    pub fn with_columns(mut self, asked: crate::asked::AskedFields) -> Result<Self, QueryError> {
        crate::asked::merge(&mut self.bindings.asked, asked)?;
        Ok(self)
    }
    pub fn bindings(&self) -> &Bindings {
        &self.bindings
    }
    pub fn query_object(&self) -> Result<QueryObject, QueryError> {
        objects::from_plan(self)
    }
    /// What is stored to run this query again: the saved queries it names,
    /// then the query itself.
    pub fn query_objects(&self) -> Result<Vec<QueryObject>, QueryError> {
        self.saved_definitions
            .iter()
            .map(|saved| saved.query_object())
            .chain([self.query_object()])
            .collect()
    }
    /// This stored query as the run `binding` asked it: in its own words, with
    /// the names it resolved then.
    pub fn asked_by(mut self, binding: &RerunBinding) -> Self {
        self.text.clone_from(&binding.original_text);
        self.definitions.clone_from(&binding.definitions);
        self
    }
    /// The expanded query bound whole for one execution: times resolved
    /// against its clock, its columns, origins and conversation resolver.
    pub fn bound(
        &self,
        options: &crate::Options,
    ) -> Result<crate::bound::QueryBinding, QueryError> {
        self.bind_execution(&self.expanded, options)
    }

    /// Whether the query may rank by `similar:`. A saved condition's own body
    /// is not read here, so one counts as if it might.
    pub fn may_rank_by_similarity(&self) -> bool {
        let mut found = false;
        walk(
            &mut self.expanded.query().clone(),
            &mut |_| Ok(()),
            &mut |condition, _| {
                found |= matches!(
                    condition.kind,
                    ConditionKind::Saved { .. }
                        | ConditionKind::Rank {
                            list: RankList::Similar,
                            ..
                        }
                );
                Ok(())
            },
        )
        .expect("looking for a ranking is infallible");
        found
    }

    /// The optional match output belongs to this exact expanded question.
    /// Appending a stage changes positional typing, so bind that tree anew.
    pub fn match_rows(
        &self,
        options: &crate::Options,
    ) -> Result<Option<crate::bound::QueryBinding>, QueryError> {
        let query = self.expanded.query();
        let Source::Unit {
            condition: Some(condition),
            ..
        } = &query.source
        else {
            return Ok(None);
        };
        if !query.transforms.is_empty()
            || !query.attach.is_empty()
            || crate::bound::match_patterns(condition).len() != 1
        {
            return Ok(None);
        }
        let mut query = query.clone();
        query.transforms.push(Transform {
            kind: TransformKind::Matches,
            span: Span::default(),
        });
        let bound = crate::reads::bind(&query, &self.catalog).map_err(|error| {
            self.locate_diagnostic(QueryError::language(error, self.diagnostic_text()))
        })?;
        self.bind_execution(&Arc::new(bound), options).map(Some)
    }

    fn bind_execution(
        &self,
        bound: &Arc<BoundQuery>,
        options: &crate::Options,
    ) -> Result<crate::bound::QueryBinding, QueryError> {
        let binder = crate::filter::Binder {
            text: self.diagnostic_text(),
            origins: &options.origins,
            clock: &options.clock,
            conversation_session: options.conversation_session,
            saved: &self.bindings.saved,
            asked: &self.bindings.asked,
            catalog: &self.catalog,
            expanding: &[],
            fields: &options.fields,
            saved_results: &self.bindings.saved_results,
        };
        crate::bound::QueryBinding::of_bound(bound, &binder)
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
        whole_saved_name(self.original.query())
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

/// The saved name a query consists of, arguments aside.
pub fn whole_saved_name(query: &Query) -> Option<&str> {
    match &query.source {
        Source::Saved {
            name,
            condition: None,
            ..
        } if query.transforms.is_empty() && query.attach.is_empty() => Some(name),
        _ => None,
    }
}

pub fn prepare(text: &str, options: &Bindings) -> Result<Plan, QueryError> {
    let query = crate::parse::with_catalog(text, &options.catalog())?;
    prepare_parsed(text, query, options)
}

/// Bind the syntax whose names were resolved on the supplying snapshot.
/// Keep the original text for diagnostics, including inside saved definitions.
pub fn prepare_parsed(text: &str, query: Query, options: &Bindings) -> Result<Plan, QueryError> {
    prepare_inner(text, query, options, &mut Vec::new(), &mut BTreeMap::new())
}
fn prepare_inner(
    text: &str,
    mut query: Query,
    options: &Bindings,
    stack: &mut Vec<String>,
    // The definitions already planned for this query: each is planned once,
    // however many others name it.
    planned: &mut BTreeMap<String, Arc<Plan>>,
) -> Result<Plan, QueryError> {
    query_language::depth::deeper(|| {
        let mut catalog = options.catalog();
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
            &mut |condition, _| {
                if let ConditionKind::Reference { reference } = &mut condition.kind
                    && let Some(id) = reference
                        .strip_prefix(crate::filter::IN_RESULT)
                        .and_then(|name| options.saved_result_names.get(name))
                {
                    *reference = format!("{}{id}", crate::filter::IN_RESULT);
                }
                Ok(())
            },
        )?;
        let mut definitions = Vec::new();
        let mut saved_definitions: Vec<Arc<Plan>> = Vec::new();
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
                    if catalog.source_output(&query.source).is_some() {
                        return Ok(());
                    }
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
                    Arc::make_mut(&mut catalog)
                        .source_outputs
                        .push(SourceOutput { source, schema });
                }
                Ok(())
            },
            &mut |_, _| Ok(()),
        )?;
        normalize_references(&mut query, &options.origins)?;

        let bound =
            crate::reads::bind(&query, &catalog).map_err(|e| QueryError::language(e, text))?;
        let (mut query, typing) = bound.into_parts();
        values::normalize(&mut query, &typing, &options.origins)?;
        normalize_references(&mut query, &options.origins)?;
        // Every AND, OR and set in the order the canonical text parses to,
        // so every spelling of a query is one tree. The nodes keep the
        // spans of the text the caller wrote, where refusals are placed.
        query_language::format::canonicalize(&mut query, &catalog)
            .map_err(|e| QueryError::language(e, text))?;
        let original = Arc::new(
            crate::reads::bind(&query, &catalog).map_err(|e| QueryError::language(e, text))?,
        );
        values::check(&mut original.query().clone(), original.typing())?;
        let original_text = text.to_owned();
        let mut identity = original.query().clone();
        for name in referenced_saved_names(&identity) {
            if identities.contains_key(&name) {
                continue;
            }
            crate::compile::source::refuse_cycle(&name, stack, 0)?;
            let definition = crate::compile::saved_definition(&name, &options.saved)?;
            let hash = definition.hash.to_string();
            let nested = match planned.get(&hash) {
                Some(nested) => nested.clone(),
                None => {
                    stack.push(name.clone());
                    let body = definition.executable_text()?;
                    let syntax = definition.tree(&options.catalog())?;
                    let nested = prepare_inner(body, syntax, options, stack, planned)?;
                    stack.pop();
                    if nested.query_id != definition.hash {
                        return Err(QueryError::invalid(format!(
                            "saved query {name:?} differs from its declared hash"
                        )));
                    }
                    let nested = Arc::new(nested);
                    planned.insert(hash, nested.clone());
                    nested
                }
            };
            definitions.push(ResolvedDefinition {
                name: name.clone(),
                revision: definition.revision.clone(),
                root: definition.root.clone(),
                query_id: nested.query_id,
            });
            for definition in &nested.definitions {
                // A stored text names its dependencies by identity: no name
                // was resolved there.
                if definition.name != definition.query_id.to_string()
                    && !definitions
                        .iter()
                        .any(|d| d.name == definition.name && d.revision == definition.revision)
                {
                    definitions.push(definition.clone());
                }
            }
            identities.insert(name, nested.query_id);
            for saved in nested.saved_definitions.iter().chain([&nested]) {
                if !saved_definitions
                    .iter()
                    .any(|known| known.query_id == saved.query_id)
                {
                    saved_definitions.push(saved.clone());
                }
            }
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
            &mut |condition, _| {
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
        let query_id = objects::query_id(&identity, &identity_catalog, &options.asked)?;
        let mut diagnostics = Diagnostics::new(text);
        let (expanded, expanded_text) = if splices_saved_source {
            let expanded = expand_bound(original.query(), &catalog, options, &mut diagnostics)?;
            let presentation = crate::reads::render_bound(&expanded, &catalog)
                .map_err(|error| QueryError::language(error, text))?;
            (Arc::new(expanded), presentation)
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

/// Names explicitly supplied by the question. Text matches, aliases and
/// unrelated literals never become addresses, even if they look like IDs.
/// The caller owns the decoded tree, so traversal needs no second copy.
pub fn named_references(mut query: Query) -> Vec<polylogue_model::Reference> {
    use crate::fields::{self, FieldId};
    use polylogue_model::{MessageId, Reference, SessionId};

    fn collect(value: &Value, target: Option<Unit>, names: &mut Vec<Reference>) {
        match value {
            Value::Set { values } => {
                for member in values {
                    collect(member, target, names);
                }
            }
            Value::Scalar { text, .. } => {
                let name = match target {
                    Some(Unit::Sessions) => SessionId::parse(text).ok().map(Reference::Session),
                    Some(Unit::Messages) => MessageId::parse(text).ok().map(Reference::Message),
                    _ => Reference::parse(text).ok(),
                };
                names.extend(name);
            }
            _ => {}
        }
    }

    let mut names = Vec::new();
    walk(&mut query, &mut |_| Ok(()), &mut |condition, scope| {
        let (field, value) = match &condition.kind {
            ConditionKind::Reference { reference } => {
                names.extend(Reference::parse(reference).ok());
                return Ok(());
            }
            ConditionKind::Match { field, value } => (field, value),
            ConditionKind::Compare {
                left: Expression::Field { name: field },
                op: Op::Eq | Op::Ne,
                right: Expression::Value { value },
            }
            | ConditionKind::Compare {
                left: Expression::Value { value },
                op: Op::Eq | Op::Ne,
                right: Expression::Field { name: field },
            } => (field, value),
            _ => return Ok(()),
        };
        let Some(unit) = scope.and_then(Unit::from_name) else {
            return Ok(());
        };
        // No field defined in the archive takes a session by its ID.
        let id = fields::lookup_with_session(unit, field);
        let target = match id {
            Some(FieldId::SessionsParent | FieldId::ToolCallsChild) => Some(Unit::Sessions),
            _ => fields::reference_target(unit, field),
        };
        if matches!(target, Some(Unit::Sessions | Unit::Messages))
            || id.is_some_and(|id| id.declaration().reference_argument)
        {
            collect(value, target, &mut names);
        }
        Ok(())
    })
    .expect("collecting explicit references is infallible");
    names
}

pub(crate) fn walk(
    query: &mut Query,
    on_query: &mut impl FnMut(&mut Query) -> Result<(), QueryError>,
    on_condition: &mut impl FnMut(&mut Condition, Option<&str>) -> Result<(), QueryError>,
) -> Result<(), QueryError> {
    query_language::depth::deeper(|| {
        on_query(query)?;
        let (mut scope, condition) = match &mut query.source {
            Source::Unit {
                unit, condition, ..
            } => (Some(unit.as_str()), condition),
            Source::Saved { condition, .. } | Source::Result { condition, .. } => (None, condition),
        };
        if let Some(c) = condition {
            visit_condition(c, scope, on_query, on_condition)?;
        }
        for attachment in &mut query.attach {
            for window in &mut attachment.windows {
                if let Window::Where(c) = window {
                    visit_condition(c, Some(&attachment.unit), on_query, on_condition)?;
                }
            }
        }
        // A share reads the rows entering the grouping before it.
        let mut grouped = None;
        for stage in &mut query.transforms {
            if let TransformKind::Aggregate { aggregates } = &mut stage.kind {
                for aggregate in aggregates {
                    if let AggregateFunction::Share(c) = &mut aggregate.function {
                        visit_condition(c, grouped.unwrap_or(scope), on_query, on_condition)?;
                    }
                }
            }
            grouped = matches!(stage.kind, TransformKind::Group { .. }).then_some(scope);
            match &mut stage.kind {
                TransformKind::Where { condition } => {
                    visit_condition(condition, scope, on_query, on_condition)?
                }
                TransformKind::Scope { unit, condition } => {
                    scope = Some(unit);
                    if let Some(c) = condition {
                        visit_condition(c, scope, on_query, on_condition)?;
                    }
                }
                TransformKind::Combine { query, .. }
                | TransformKind::Join { query, .. }
                | TransformKind::Diff { query } => {
                    walk(query, on_query, on_condition)?;
                    scope = None;
                }
                TransformKind::Extension { arguments, .. } => {
                    visit_extensions(arguments, scope, on_query, on_condition)?;
                    scope = None;
                }
                // Projected columns may shadow any name on the source unit.
                TransformKind::Fields { .. }
                | TransformKind::Group { .. }
                | TransformKind::Aggregate { .. }
                | TransformKind::Matches => scope = None,
                _ => {}
            }
        }
        Ok(())
    })
}
fn visit_condition(
    c: &mut Condition,
    scope: Option<&str>,
    on_query: &mut impl FnMut(&mut Query) -> Result<(), QueryError>,
    on_condition: &mut impl FnMut(&mut Condition, Option<&str>) -> Result<(), QueryError>,
) -> Result<(), QueryError> {
    query_language::depth::deeper(|| {
        on_condition(c, scope)?;
        match &mut c.kind {
            ConditionKind::And { conditions } | ConditionKind::Or { conditions } => {
                for c in conditions {
                    visit_condition(c, scope, on_query, on_condition)?;
                }
            }
            ConditionKind::Sequence { unit, steps, .. } => {
                for c in steps {
                    visit_condition(c, Some(unit), on_query, on_condition)?;
                }
            }
            ConditionKind::Not { condition: c } => {
                visit_condition(c, scope, on_query, on_condition)?
            }
            ConditionKind::Exists {
                unit,
                condition: Some(c),
            }
            | ConditionKind::Count {
                unit,
                condition: Some(c),
                ..
            } => visit_condition(c, Some(unit), on_query, on_condition)?,
            ConditionKind::In { query, .. } | ConditionKind::Order { query, .. } => {
                walk(query, on_query, on_condition)?
            }
            ConditionKind::Extension { arguments, .. } => {
                visit_extensions(arguments, scope, on_query, on_condition)?
            }
            _ => {}
        }
        Ok(())
    })
}
fn visit_extensions(
    arguments: &mut [ExtensionArgument],
    scope: Option<&str>,
    on_query: &mut impl FnMut(&mut Query) -> Result<(), QueryError>,
    on_condition: &mut impl FnMut(&mut Condition, Option<&str>) -> Result<(), QueryError>,
) -> Result<(), QueryError> {
    query_language::depth::deeper(|| {
        for argument in arguments {
            match argument {
                ExtensionArgument::Query(query) => walk(query, on_query, on_condition)?,
                ExtensionArgument::Condition(condition) => {
                    visit_condition(condition, scope, on_query, on_condition)?
                }
                ExtensionArgument::Optional(arguments) | ExtensionArgument::List(arguments) => {
                    visit_extensions(arguments, scope, on_query, on_condition)?
                }
                _ => {}
            }
        }
        Ok(())
    })
}

fn normalize_references(query: &mut Query, origins: &[String]) -> Result<(), QueryError> {
    walk(query, &mut |_| Ok(()), &mut |condition, _| {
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
