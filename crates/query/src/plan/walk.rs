//! Visit each query before its children, including children introduced by a
//! saved source. Only comparison checks need to construct paths into Typing.
use super::*;
use query_language::scope::NodePath;

pub(crate) fn walk(
    query: &mut Query,
    on_query: &mut impl FnMut(&mut Query) -> Result<(), QueryError>,
    on_condition: &mut impl FnMut(&mut Condition, Option<&str>) -> Result<(), QueryError>,
) -> Result<(), QueryError> {
    walk_at(
        query,
        0,
        None,
        &mut |q, _| on_query(q),
        &mut |c, scope, _| on_condition(c, scope),
    )
}

pub(crate) fn walk_at(
    query: &mut Query,
    position: usize,
    path: Option<NodePath>,
    on_query: &mut impl FnMut(&mut Query, usize) -> Result<(), QueryError>,
    on_condition: &mut impl FnMut(
        &mut Condition,
        Option<&str>,
        Option<&NodePath>,
    ) -> Result<(), QueryError>,
) -> Result<(), QueryError> {
    Walk {
        on_query,
        on_condition,
    }
    .query(query, position, path)
}

struct Walk<Q, C> {
    on_query: Q,
    on_condition: C,
}

impl<Q, C> Walk<Q, C>
where
    Q: FnMut(&mut Query, usize) -> Result<(), QueryError>,
    C: FnMut(&mut Condition, Option<&str>, Option<&NodePath>) -> Result<(), QueryError>,
{
    fn query(
        &mut self,
        query: &mut Query,
        position: usize,
        path: Option<NodePath>,
    ) -> Result<(), QueryError> {
        query_language::depth::deeper(|| {
            (self.on_query)(query, position)?;
            let (mut scope, condition) = match &mut query.source {
                Source::Unit {
                    unit, condition, ..
                } => (Some(unit.as_str()), condition),
                Source::Saved { condition, .. } | Source::Result { condition, .. } => {
                    (None, condition)
                }
            };
            let path = path.as_ref();
            if let Some(c) = condition {
                self.condition(c, scope, path.map(|p| p.field("source").field("condition")))?;
            }
            for (i, attachment) in query.attach.iter_mut().enumerate() {
                for (j, window) in attachment.windows.iter_mut().enumerate() {
                    if let Window::Where(c) = window {
                        let at = path.map(|p| {
                            p.field("attach")
                                .index(i)
                                .field("windows")
                                .index(j)
                                .field("where")
                        });
                        self.condition(c, Some(&attachment.unit), at)?;
                    }
                }
            }
            // A share reads the rows entering the grouping before it.
            let mut grouped = None;
            for (index, stage) in query.transforms.iter_mut().enumerate() {
                let at = || path.map(|p| p.field("transforms").index(index).field("kind"));
                let input = grouped.take().unwrap_or(scope);
                match &mut stage.kind {
                    TransformKind::Where { condition } => {
                        self.condition(condition, scope, at().map(|p| p.field("condition")))?
                    }
                    TransformKind::Scope { unit, condition } => {
                        scope = Some(unit);
                        if let Some(c) = condition {
                            self.condition(c, scope, at().map(|p| p.field("condition")))?;
                        }
                    }
                    TransformKind::Combine { query, .. }
                    | TransformKind::Join { query, .. }
                    | TransformKind::Diff { query } => {
                        self.query(query, stage.span.start, at().map(|p| p.field("query")))?;
                        scope = None;
                    }
                    TransformKind::Extension { arguments, .. } => {
                        self.extensions(
                            arguments,
                            scope,
                            stage.span.start,
                            at().map(|p| p.field("arguments")),
                        )?;
                        scope = None;
                    }
                    TransformKind::Aggregate { aggregates } => {
                        for (i, aggregate) in aggregates.iter_mut().enumerate() {
                            if let AggregateFunction::Share(c) = &mut aggregate.function {
                                self.condition(
                                    c,
                                    input,
                                    at().map(|p| crate::bound::share_path(p, i)),
                                )?;
                            }
                        }
                        scope = None;
                    }
                    TransformKind::Group { .. } => {
                        grouped = Some(scope);
                        scope = None;
                    }
                    // Projected columns may shadow any name on the source unit.
                    TransformKind::Fields { .. } | TransformKind::Matches => scope = None,
                    _ => {}
                }
            }
            Ok(())
        })
    }

    fn condition(
        &mut self,
        c: &mut Condition,
        scope: Option<&str>,
        path: Option<NodePath>,
    ) -> Result<(), QueryError> {
        query_language::depth::deeper(|| {
            let at = path.map(|p| p.field("kind"));
            (self.on_condition)(c, scope, at.as_ref())?;
            let at = at.as_ref();
            match &mut c.kind {
                ConditionKind::And { conditions } | ConditionKind::Or { conditions } => {
                    for (i, c) in conditions.iter_mut().enumerate() {
                        self.condition(c, scope, at.map(|p| p.field("conditions").index(i)))?;
                    }
                }
                ConditionKind::Sequence { unit, steps, .. } => {
                    for (i, c) in steps.iter_mut().enumerate() {
                        self.condition(c, Some(unit), at.map(|p| p.field("steps").index(i)))?;
                    }
                }
                ConditionKind::Not { condition: c } => {
                    self.condition(c, scope, at.map(|p| p.field("condition")))?
                }
                ConditionKind::Exists {
                    unit,
                    condition: Some(c),
                }
                | ConditionKind::Count {
                    unit,
                    condition: Some(c),
                    ..
                } => self.condition(c, Some(unit), at.map(|p| p.field("condition")))?,
                ConditionKind::In { query, .. } | ConditionKind::Order { query, .. } => {
                    self.query(query, c.span.start, at.map(|p| p.field("query")))?
                }
                ConditionKind::Extension { arguments, .. } => self.extensions(
                    arguments,
                    scope,
                    c.span.start,
                    at.map(|p| p.field("arguments")),
                )?,
                _ => {}
            }
            Ok(())
        })
    }

    fn extensions(
        &mut self,
        arguments: &mut [ExtensionArgument],
        scope: Option<&str>,
        position: usize,
        path: Option<NodePath>,
    ) -> Result<(), QueryError> {
        query_language::depth::deeper(|| {
            for (i, argument) in arguments.iter_mut().enumerate() {
                let child = |field| path.as_ref().map(|p| p.index(i).field(field));
                match argument {
                    ExtensionArgument::Query(query) => {
                        self.query(query, position, child("query"))?
                    }
                    ExtensionArgument::Condition(condition) => {
                        self.condition(condition, scope, child("condition"))?
                    }
                    ExtensionArgument::Optional(arguments) => {
                        self.extensions(arguments, scope, position, child("optional"))?
                    }
                    ExtensionArgument::List(arguments) => {
                        self.extensions(arguments, scope, position, child("list"))?
                    }
                    _ => {}
                }
            }
            Ok(())
        })
    }
}
