//! Product definitions become shared syntax before the shared binder validates it.
use super::*;
use query_language::catalog::{Catalog, FieldKind, OutputSource, SourceOutput};

pub(crate) fn catalog(options: &Bindings) -> std::sync::Arc<Catalog> {
    let mut shared = crate::catalog::catalog(&options.origins);
    if options.saved_results.is_empty() {
        return shared;
    }
    let catalog = std::sync::Arc::make_mut(&mut shared);
    for (id, saved_result) in &options.saved_results {
        for part in [ResultPart::Rows, ResultPart::Matches] {
            let schema = saved_result.output_schema(part);
            catalog.source_outputs.push(SourceOutput {
                source: OutputSource::Result {
                    reference: format!("result:{id}"),
                    part,
                },
                schema,
            });
        }
    }
    shared
}

pub(crate) fn expand(text: &str, options: &Bindings) -> Result<Query, QueryError> {
    expand_ast(parse_query(text, options)?, options, None)
}

/// Expand the already parsed query.
pub(crate) fn expand_ast(
    mut query: Query,
    options: &Bindings,
    diagnostics: Option<&mut crate::plan::Diagnostics>,
) -> Result<Query, QueryError> {
    Expansion {
        options,
        stack: vec![],
        diagnostics,
    }
    .query(&mut query, 0)?;
    Ok(query)
}

struct Expansion<'a> {
    options: &'a Bindings,
    stack: Vec<String>,
    diagnostics: Option<&'a mut crate::plan::Diagnostics>,
}

impl Expansion<'_> {
    fn query(&mut self, query: &mut Query, position: usize) -> Result<(), QueryError> {
        query_language::depth::deeper(|| {
            if let Source::Saved {
                name,
                arguments,
                condition,
                ..
            } = query.source.clone()
            {
                let (mut base, definition) = saved_body(
                    &name,
                    &arguments,
                    position,
                    &self.options.saved,
                    &catalog(self.options),
                    &self.stack,
                )?;
                let body_start = match &mut self.diagnostics {
                    Some(diagnostics) => diagnostics.include(
                        &mut base,
                        &name,
                        definition.executable_text()?,
                        position,
                    ),
                    None => position,
                };
                self.stack.push(name.clone());
                self.query(&mut base, body_start)?;
                self.stack.pop();
                // A caller's `| where` straight after the saved source would
                // join its selection; it narrows the saved rows as an inline
                // condition does.
                // A saved result has no unit defaults to keep.
                let piped = matches!(base.source, Source::Unit { .. })
                    && base.transforms.is_empty()
                    && base.attach.is_empty()
                    && matches!(
                        query.transforms.first(),
                        Some(Transform {
                            kind: TransformKind::Where { .. },
                            ..
                        })
                    );
                if let Some(condition) = &condition
                    && (!base.transforms.is_empty() || !base.attach.is_empty())
                {
                    return Err(QueryError::Invalid {
                        message: format!(
                            "query:{name} is a shaped result (it has transforms); read it as `query:{name} | where …`, it cannot take conditions"
                        ),
                        position: condition.span.start,
                    });
                }
                if condition.is_some() || piped {
                    let Source::Unit {
                        condition: base_condition,
                        ..
                    } = &mut base.source
                    else {
                        return Err(not_built("inline conditions on this saved source"));
                    };
                    // The saved relation bound its own defaults, and the caller's
                    // conditions only narrow it. Its text stays spliced in, so its
                    // top-level `exists` or `seq` still feeds `| matches`; its
                    // membership beside the caller's conditions keeps a top-level
                    // condition such as `hidden:*` from lifting a default it bound,
                    // written inline or in a `where` stage.
                    let saved = Condition {
                        span: Span {
                            start: position,
                            end: position,
                        },
                        kind: ConditionKind::Saved {
                            name: name.clone(),
                            arguments: arguments.clone(),
                        },
                    };
                    let mut conditions: Vec<Condition> =
                        base_condition.take().into_iter().collect();
                    conditions.push(saved);
                    conditions.extend(condition.clone());
                    *base_condition = Some(Condition {
                        span: condition.as_ref().map_or(
                            Span {
                                start: position,
                                end: position,
                            },
                            |condition| condition.span,
                        ),
                        kind: ConditionKind::And { conditions },
                    });
                }
                base.transforms.append(&mut query.transforms);
                base.attach.append(&mut query.attach);
                *query = base;
            }
            match &mut query.source {
                Source::Unit {
                    condition: Some(condition),
                    ..
                }
                | Source::Result {
                    condition: Some(condition),
                    ..
                } => self.condition(condition)?,
                _ => {}
            }
            for attachment in &mut query.attach {
                for window in &mut attachment.windows {
                    if let Window::Where(condition) = window {
                        self.condition(condition)?;
                    }
                }
            }
            for stage in &mut query.transforms {
                let position = stage.span.start;
                match &mut stage.kind {
                    TransformKind::Where { condition }
                    | TransformKind::Scope {
                        condition: Some(condition),
                        ..
                    } => self.condition(condition)?,
                    TransformKind::Combine { query, .. }
                    | TransformKind::Join { query, .. }
                    | TransformKind::Diff { query } => self.query(query, position)?,
                    TransformKind::Extension { arguments, .. } => {
                        self.extensions(arguments, position)?
                    }
                    _ => {}
                }
            }
            Ok(())
        })
    }

    fn condition(&mut self, condition: &mut Condition) -> Result<(), QueryError> {
        query_language::depth::deeper(|| {
            let position = condition.span.start;
            match &mut condition.kind {
                ConditionKind::And { conditions }
                | ConditionKind::Or { conditions }
                | ConditionKind::Sequence {
                    steps: conditions, ..
                } => {
                    for condition in conditions {
                        self.condition(condition)?;
                    }
                }
                ConditionKind::Not { condition }
                | ConditionKind::Exists {
                    condition: Some(condition),
                    ..
                }
                | ConditionKind::Count {
                    condition: Some(condition),
                    ..
                } => self.condition(condition)?,
                ConditionKind::In { query, .. } | ConditionKind::Order { query, .. } => {
                    self.query(query, position)?
                }
                ConditionKind::Extension { arguments, .. } => {
                    self.extensions(arguments, position)?
                }
                _ => {}
            }
            Ok(())
        })
    }
    fn extensions(
        &mut self,
        arguments: &mut [ExtensionArgument],
        position: usize,
    ) -> Result<(), QueryError> {
        query_language::depth::deeper(|| {
            for argument in arguments {
                match argument {
                    ExtensionArgument::Query(query) => self.query(query, position)?,
                    ExtensionArgument::Condition(condition) => self.condition(condition)?,
                    ExtensionArgument::Optional(arguments) | ExtensionArgument::List(arguments) => {
                        self.extensions(arguments, position)?
                    }
                    _ => {}
                }
            }
            Ok(())
        })
    }
}

/// Refuses a saved query that names itself through the ones expanding
/// around it, naming the chain (docs/query.md: Grammar).
pub(crate) fn refuse_cycle(
    name: &str,
    expanding: &[String],
    position: usize,
) -> Result<(), QueryError> {
    if expanding.iter().any(|outer| outer == name) {
        return Err(QueryError::Invalid {
            message: format!(
                "query:{name} refers to itself (through {} -> {name})",
                expanding.join(" -> ")
            ),
            position,
        });
    }
    Ok(())
}

/// The body of the saved query `name` with its parameters bound to
/// `arguments`: the query its declared identity hashed, never its current
/// text, and the definition it came from. `expanding` holds the saved
/// queries already being expanded around this one, outermost first; naming
/// one of them again is the one cycle refusal.
pub(crate) fn saved_body<'o>(
    name: &str,
    arguments: &[Argument],
    position: usize,
    definitions: &'o Definitions,
    catalog: &Catalog,
    expanding: &[String],
) -> Result<(Query, &'o SavedQuery), QueryError> {
    refuse_cycle(name, expanding, position)?;
    let definition = saved::saved_definition(name, definitions)?;
    if let crate::SavedQueryBody::Available {
        object: Some(object),
        ..
    } = &definition.body
        && definition.hash != object.id
        && !object
            .definitions
            .iter()
            .any(|node| node.query_id == definition.hash)
    {
        return Err(QueryError::invalid(
            "saved query differs from its declared hash",
        ));
    }
    // The body is read from its canonical text, which a stored object's
    // tree is formatted to, so its spans are where the parser puts them in
    // that text: a refusal inside the body names a place in it. A stored
    // object's body was parsed once when its definition was made.
    let mut body = match &definition.body {
        crate::SavedQueryBody::Available {
            parsed: Some(parsed),
            ..
        } => parsed.as_ref().clone(),
        _ => crate::parse::with_catalog(definition.executable_text()?, catalog)?,
    };
    saved::Parameters::new(name, arguments).bind(&mut body, position)?;
    Ok((body, definition))
}

pub fn column_kind(kind: ColKind) -> FieldKind {
    match kind {
        ColKind::Text => FieldKind::Text,
        ColKind::Ids => FieldKind::List(Box::new(FieldKind::Reference)),
        ColKind::Json => FieldKind::Json,
        ColKind::Number => FieldKind::Number,
        ColKind::Money => FieldKind::Money,
        ColKind::Time => FieldKind::Time,
        ColKind::Duration | ColKind::DurationSeconds => FieldKind::Duration,
        ColKind::Bool => FieldKind::Bool,
    }
}
