//! A query bound whole, before lowering: its selection, and what each
//! transform read as a relation stage needs bound (a query it reads, the
//! condition it puts on the relation's rows, the unit rows it selects).
//! Binding happens once here; the store lowers the result and binds nothing
//! itself (docs/query.md: Units and fields, Stages). Where a part cannot be
//! bound, the binding keeps the error, which the store refuses with when it
//! reaches that part, so a query is refused for the first part it lowers.
use crate::{
    QueryError,
    ast::*,
    fields::FieldId,
    filter::{Binder, FieldTest, Filter, Test, TimeTest, bind_unit},
    nested::Nested,
    predicate::{ScalarPredicate, expression_reads},
    selection::{FieldSelection, Selection, contains_order, top_level_refs},
};
use query_language::{
    bind::BoundQuery,
    catalog::NaturalMatch,
    scope::{NodePath, Scope, Typing},
};
use std::sync::Arc;

#[derive(Debug, Clone, PartialEq)]
pub struct QueryBinding {
    /// The query as the shared binder bound it, read by position for its
    /// source, stages, fields, groups and aggregates.
    syntax: Syntax,
    /// Shared field declarations at this query's output boundary.
    output: Option<Scope>,
    /// What a unit source selects; `None` for a saved result.
    pub selection: Option<Selection>,
    /// A source condition holding an order condition, read over the
    /// relation the selection's rows form.
    pub source_condition: Option<RelationCondition>,
    /// What each transform needs bound when it is lowered as a relation
    /// stage, by its index.
    pub stages: Vec<TransformBinding>,
}

/// The exact shared root, or syntax owned by an independently bound operand.
#[derive(Clone)]
enum Syntax {
    Shared(Arc<BoundQuery>),
    Owned(Arc<Query>),
}

impl Syntax {
    fn query(&self) -> &Query {
        match self {
            Self::Shared(bound) => bound.query(),
            Self::Owned(query) => query,
        }
    }
}

impl std::fmt::Debug for Syntax {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(self.query(), f)
    }
}

impl PartialEq for Syntax {
    fn eq(&self, other: &Self) -> bool {
        self.query() == other.query()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum TransformBinding {
    /// Nothing beyond the transform as written.
    None,
    /// `| where` over a relation.
    Where(Box<RelationCondition>),
    /// `| agg`: the condition of each `share`, in the aggregates' order,
    /// over the rows the aggregates read.
    Shares(Vec<Option<RelationCondition>>),
    /// The query a combination, join or diff reads, or the query over the
    /// related unit of `| UNIT where …`.
    Query(Result<Box<QueryBinding>, QueryError>),
    /// `| matches`, `| measure` or another unit transform over a relation:
    /// the relation's unit selected by the patterns it carries (each
    /// top-level `exists` or `seq` of the source and later `| where`
    /// stages), then the transform.
    UnitRows(Result<Box<Selection>, QueryError>),
}

/// A condition over a relation's rows, mirroring its written form. Each
/// node can also be read over the relation's unit rows, from the leaves
/// bound to that unit, when it holds no order condition.
#[derive(Debug, Clone, PartialEq)]
pub struct RelationCondition {
    pub span: Span,
    /// An order condition is somewhere in this condition.
    pub has_order: bool,
    pub kind: RelationTest,
}

#[derive(Debug, Clone, PartialEq)]
pub enum RelationTest {
    All(Nested<Vec<RelationCondition>>),
    Any(Nested<Vec<RelationCondition>>),
    Not(Nested<Box<RelationCondition>>),
    /// `before(…)`, `after(…)` and the other order relations, with the
    /// query whose rows they match.
    Order {
        relation: OrderRelation,
        within: Option<Distance>,
        at: TimePoint,
        scope: Option<String>,
        pick: MatchChoice,
        query: Result<Box<QueryBinding>, QueryError>,
        /// This order condition exposes its matching row (`match.`) after
        /// the whole condition.
        exposed: bool,
    },
    /// A leaf with a native unit alternative where its contract differs.
    Leaf {
        leaf: RelationLeaf,
        unit: UnitLeaf,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum RelationLeaf {
    Scalar(ScalarPredicate),
    /// `F:known` or `F:unknown`.
    Presence {
        field: String,
        known: bool,
    },
    /// `F:VALUE`, matched as the relation's field declares; `list` when the
    /// field holds a list.
    Match {
        field: String,
        value: Value,
        natural: NaturalMatch,
        list: bool,
    },
    /// A native condition with no interpretation over arbitrary derived values.
    Native {
        fields: Vec<String>,
    },
}

/// Whether the file that says a row decides alone if it matches `filter`.
fn reads_its_file(filter: &Filter) -> bool {
    use FieldId::*;
    query_language::depth::deeper(|| match filter {
        Filter::All(parts) | Filter::Any(parts) => parts.iter().all(reads_its_file),
        Filter::Not(inner) => reads_its_file(inner),
        Filter::Word(_) => true,
        Filter::Related { target, filter, .. } => {
            *target == Unit::Sessions && reads_its_file(filter)
        }
        Filter::Field(test) => matches!(
            test.field,
            SessionsOrigin
                | MessagesSince
                | MessagesUntil
                | MessagesRole
                | MessagesModel
                | BlocksSince
                | BlocksUntil
                | BlocksKind
                | EventsSince
                | EventsUntil
                | EventsKind
                | EventsOrigin
        ),
        _ => false,
    })
}

#[derive(Debug, Clone, PartialEq)]
pub enum UnitLeaf {
    /// Unit rows and relation columns use the same scalar predicate.
    Scalar,
    /// Native-field binding, or its diagnostic if this unit cannot answer it.
    Bound(Box<Result<Filter, QueryError>>),
}

impl RelationCondition {
    /// This condition over the relation's unit rows, composed from its
    /// leaves bound to that unit, as binding the whole condition gives it.
    pub fn unit_filter(&self) -> Result<Filter, QueryError> {
        query_language::depth::deeper(|| match &self.kind {
            RelationTest::All(parts) => Ok(Filter::All(
                parts
                    .iter()
                    .map(RelationCondition::unit_filter)
                    .collect::<Result<_, _>>()?,
            )),
            RelationTest::Any(parts) => Ok(Filter::Any(
                parts
                    .iter()
                    .map(RelationCondition::unit_filter)
                    .collect::<Result<_, _>>()?,
            )),
            RelationTest::Not(inner) => Ok(Filter::Not(Box::new(inner.unit_filter()?).into())),
            RelationTest::Order { .. } => Err(QueryError::NotBuilt {
                what: "this shared condition".into(),
            }),
            RelationTest::Leaf {
                leaf: RelationLeaf::Scalar(predicate),
                unit: UnitLeaf::Scalar,
            } => Ok(Filter::Scalar {
                predicate: predicate.clone(),
                span: self.span,
            }),
            RelationTest::Leaf {
                unit: UnitLeaf::Bound(filter),
                ..
            } => filter.as_ref().clone(),
            RelationTest::Leaf {
                unit: UnitLeaf::Scalar,
                ..
            } => {
                unreachable!("shared unit predicate must be a scalar relation leaf")
            }
        })
    }
    /// Whether the predicate needs one of the columns supplied by its relation.
    pub fn reads(&self, field: &impl Fn(&str) -> bool) -> bool {
        query_language::depth::deeper(|| match &self.kind {
            RelationTest::All(parts) | RelationTest::Any(parts) => {
                parts.iter().any(|part| part.reads(field))
            }
            RelationTest::Not(inner) => inner.reads(field),
            RelationTest::Order { .. } => false,
            RelationTest::Leaf { leaf, .. } => match leaf {
                RelationLeaf::Scalar(predicate) => predicate.reads(&mut |name| field(name)),
                RelationLeaf::Presence { field: name, .. }
                | RelationLeaf::Match { field: name, .. } => field(name),
                RelationLeaf::Native { fields } => fields.iter().any(|name| field(name)),
            },
        })
    }
}

/// What binding a relation condition reads: the unit of the relation's
/// rows, the fields in scope before it, and the operand types.
struct RelationScope<'s> {
    unit: Option<Unit>,
    fields: Option<&'s Scope>,
    typing: Option<&'s TypingAt<'s>>,
}

/// The shared binder's typing for one query: the query's typing read
/// under the path of the query's root.
#[derive(Clone)]
pub struct TypingAt<'t> {
    pub typing: &'t Typing,
    pub base: NodePath,
}

impl<'t> TypingAt<'t> {
    pub(crate) fn at(&self, path: &NodePath) -> Self {
        let mut base = self.base.clone();
        base.0.extend(path.0.iter().cloned());
        Self {
            typing: self.typing,
            base,
        }
    }

    fn query(&self) -> Option<&query_language::scope::QueryScope> {
        self.typing.query(&self.base)
    }

    pub(crate) fn subtree_prefix(&self, left: &Expression) -> Result<bool, QueryError> {
        // Literals have no operand address. A missing address for a written
        // field or function, however, must not change path matching to text.
        if matches!(left, Expression::Value { .. }) {
            return Ok(false);
        }
        let path = self.base.field("kind").field("left");
        let operand = self
            .typing
            .operand(&path)
            .map_err(|error| QueryError::Unavailable {
                reason: error.to_string(),
            })?;
        Ok(operand
            .is_some_and(|operand| operand.result.field.natural_match() == NaturalMatch::Subtree))
    }
}

impl QueryBinding {
    /// `query` bound to Polylogue's units, fields and stages; `typing` is
    /// the shared binder's scopes and operand types for it, when the shared
    /// binder bound it.
    pub(crate) fn of(
        query: Query,
        typing: TypingAt<'_>,
        binder: &Binder<'_>,
    ) -> Result<Self, QueryError> {
        Self::bind(Syntax::Owned(Arc::new(query)), typing, binder)
    }

    pub(crate) fn of_bound(
        bound: &Arc<BoundQuery>,
        binder: &Binder<'_>,
    ) -> Result<Self, QueryError> {
        Self::bind(
            Syntax::Shared(bound.clone()),
            TypingAt {
                typing: bound.typing(),
                base: NodePath::default(),
            },
            binder,
        )
    }

    pub fn query(&self) -> &Query {
        self.syntax.query()
    }

    /// The time none of this query's rows can come before, when nothing but
    /// what one file says decides whether a row is among them: messages,
    /// blocks or events with a top-level `since:`, listed or counted. Their
    /// other conditions read the row itself or its session's origin, which
    /// no other file changes. A session can be joined, and a tool call
    /// answered, by a file of another time, so those have none.
    pub fn rows_since(&self) -> Option<query_language::time::Time> {
        let selection = self.selection.as_ref()?;
        let since = match selection.unit {
            Unit::Messages => FieldId::MessagesSince,
            Unit::Blocks => FieldId::BlocksSince,
            Unit::Events => FieldId::EventsSince,
            _ => return None,
        };
        let filter = selection.filter.as_ref()?;
        let lists_or_counts = self
            .query()
            .transforms
            .iter()
            .skip(selection.stages_from)
            .all(|transform| match &transform.kind {
                TransformKind::Limit { .. } | TransformKind::Offset { .. } => true,
                TransformKind::Aggregate { aggregates } => aggregates.iter().all(|aggregate| {
                    aggregate.function == AggregateFunction::Count && aggregate.arguments.is_empty()
                }),
                _ => false,
            });
        if !lists_or_counts
            || self.source_condition.is_some()
            || selection.semantic.is_some()
            || selection.measured
            || !selection.attach.is_empty()
            || selection.field_selection != FieldSelection::Default
            || !reads_its_file(filter)
        {
            return None;
        }
        let top: &[Filter] = match filter {
            Filter::All(parts) => parts,
            one => std::slice::from_ref(one),
        };
        top.iter().find_map(|part| match part {
            Filter::Field(FieldTest {
                field,
                test: Test::Time(TimeTest::Within(at)),
                ..
            }) if *field == since => Some(at.value),
            _ => None,
        })
    }

    pub fn output_field(&self, name: &str) -> Option<query_language::catalog::Field> {
        self.output
            .as_ref()?
            .field(name)
            .map(crate::compile::schema::output_field)
    }

    fn bind(syntax: Syntax, typing: TypingAt<'_>, binder: &Binder<'_>) -> Result<Self, QueryError> {
        let query = syntax.query();
        let typing = Some(&typing);
        let selection = Selection::of(query, binder, typing)?;
        let scope = typing.and_then(TypingAt::query);
        let (first, mut unit) = match (&selection, &query.source) {
            (Some(selection), _) => (selection.relations_from, Some(selection.unit)),
            (None, Source::Result { reference, .. }) => {
                let id = reference.strip_prefix("result:").unwrap_or(reference);
                (
                    Some(0),
                    binder
                        .saved_results
                        .get(id)
                        .and_then(|saved_result| Unit::from_name(&saved_result.unit)),
                )
            }
            (None, _) => (None, None),
        };
        let source_condition = match &query.source {
            Source::Unit {
                condition: Some(condition),
                ..
            } if contains_order(condition) => Some(relation_condition(
                condition,
                &RelationScope {
                    unit,
                    fields: scope.map(|scope| &scope.source),
                    typing,
                },
                NodePath::default().field("source").field("condition"),
                condition.exposed_order(),
                binder,
            )?),
            _ => None,
        };
        let mut patterns: Vec<&Condition> = match &query.source {
            Source::Unit {
                condition: Some(condition),
                ..
            } => match_patterns(condition),
            _ => vec![],
        };
        let mut stages = vec![TransformBinding::None; query.transforms.len()];
        for (index, transform) in query.transforms.iter().enumerate() {
            if first.is_none_or(|first| index < first) {
                continue;
            }
            stages[index] = match &transform.kind {
                TransformKind::Where { condition } => {
                    let binding = TransformBinding::Where(Box::new(relation_condition(
                        condition,
                        &RelationScope {
                            unit,
                            fields: scope
                                .and_then(|scope| scope.transforms.get(index))
                                .map(|transform| &transform.before),
                            typing,
                        },
                        transform_path(index).field("condition"),
                        condition.exposed_order(),
                        binder,
                    )?));
                    patterns.extend(match_patterns(condition));
                    binding
                }
                TransformKind::Combine { query, .. }
                | TransformKind::Join { query, .. }
                | TransformKind::Diff { query } => TransformBinding::Query(
                    binder
                        .nested_query(
                            query,
                            typing.map(|typing| typing.at(&transform_path(index).field("query"))),
                        )
                        .map(Box::new),
                ),
                TransformKind::Scope {
                    unit: target,
                    condition,
                } => {
                    let related = bind_unit(target).and_then(|target| {
                        let query = Query {
                            source: Source::Unit {
                                unit: target.name().into(),
                                implicit: false,
                                condition: condition.clone(),
                            },
                            transforms: vec![],
                            attach: vec![],
                        };
                        binder.nested_query(&query, None).map(Box::new)
                    });
                    unit = bind_unit(target).ok();
                    patterns = condition.as_ref().map(match_patterns).unwrap_or_default();
                    TransformBinding::Query(related)
                }
                TransformKind::Fields { .. }
                | TransformKind::Sort { .. }
                | TransformKind::Limit { .. }
                | TransformKind::First { .. }
                | TransformKind::Offset { .. }
                | TransformKind::Distinct
                | TransformKind::Group { .. }
                | TransformKind::AsOf { .. } => TransformBinding::None,
                TransformKind::Aggregate { aggregates } => {
                    // Grouped rows are read as they were before the grouping.
                    let grouped = index > 0
                        && matches!(
                            query.transforms[index - 1].kind,
                            TransformKind::Group { .. }
                        );
                    let rows = RelationScope {
                        unit,
                        fields: scope
                            .and_then(|scope| scope.transforms.get(index - usize::from(grouped)))
                            .map(|transform| &transform.before),
                        typing,
                    };
                    TransformBinding::Shares(
                        aggregates
                            .iter()
                            .enumerate()
                            .map(|(at, aggregate)| match &aggregate.function {
                                AggregateFunction::Share(condition) => relation_condition(
                                    condition,
                                    &rows,
                                    share_path(transform_path(index), at),
                                    None,
                                    binder,
                                )
                                .map(Some),
                                _ => Ok(None),
                            })
                            .collect::<Result<_, QueryError>>()?,
                    )
                }
                _ => {
                    let binding =
                        TransformBinding::UnitRows(unit_rows(unit, &patterns, transform, binder));
                    if matches!(transform.kind, TransformKind::Matches) {
                        patterns.clear();
                    }
                    binding
                }
            };
        }
        let output = scope.map(|scope| {
            scope
                .transforms
                .last()
                .map_or(&scope.source, |stage| &stage.after)
                .clone()
        });
        Ok(QueryBinding {
            syntax,
            output,
            selection,
            source_condition,
            stages,
        })
    }
}

/// Where the condition of the aggregate at `index` is in the syntax tree.
pub(crate) fn share_path(transform: NodePath, index: usize) -> NodePath {
    transform
        .field("aggregates")
        .index(index)
        .field("function")
        .field("share")
}

pub(crate) fn transform_path(index: usize) -> NodePath {
    NodePath::default()
        .field("transforms")
        .index(index)
        .field("kind")
}

/// The selection a unit transform over a relation reads: the relation's
/// unit under `patterns`, then the transform.
fn unit_rows(
    unit: Option<Unit>,
    patterns: &[&Condition],
    transform: &Transform,
    binder: &Binder<'_>,
) -> Result<Box<Selection>, QueryError> {
    let unit = unit.ok_or_else(|| QueryError::NotBuilt {
        what: "this unit transform after a change of row grain".into(),
    })?;
    let condition = (matches!(transform.kind, TransformKind::Matches) && !patterns.is_empty())
        .then(|| Condition {
            kind: ConditionKind::And {
                conditions: patterns.iter().map(|&pattern| pattern.clone()).collect(),
            },
            span: transform.span,
        });
    let query = Query {
        source: Source::Unit {
            unit: unit.name().into(),
            implicit: false,
            condition,
        },
        transforms: vec![transform.clone()],
        attach: vec![],
    };
    Ok(Box::new(
        Selection::of(&query, binder, None)?.expect("a unit source"),
    ))
}

/// The top-level `exists` and `seq` conditions, which `| matches` reads.
pub(crate) fn match_patterns(condition: &Condition) -> Vec<&Condition> {
    top_level_refs(condition)
        .into_iter()
        .filter(|condition| {
            matches!(
                condition.kind,
                ConditionKind::Exists { .. } | ConditionKind::Sequence { .. }
            )
        })
        .collect()
}

fn relation_condition(
    condition: &Condition,
    scope: &RelationScope<'_>,
    path: NodePath,
    exposed: Option<&Condition>,
    binder: &Binder<'_>,
) -> Result<RelationCondition, QueryError> {
    query_language::depth::deeper(|| {
        let typing = scope.typing.map(|typing| typing.at(&path));
        let no_unit = || QueryError::NotBuilt {
            what: "conditions on these rows".into(),
        };
        let leaf = |leaf: RelationLeaf| {
            let unit = scope
                .unit
                .ok_or_else(no_unit)
                .and_then(|unit| binder.bind(condition, unit, typing.clone()));
            RelationTest::Leaf {
                leaf,
                unit: UnitLeaf::Bound(Box::new(unit)),
            }
        };
        let parts = |conditions: &[Condition]| {
            conditions
                .iter()
                .enumerate()
                .map(|(index, part)| {
                    relation_condition(
                        part,
                        scope,
                        path.field("kind").field("conditions").index(index),
                        exposed,
                        binder,
                    )
                })
                .collect::<Result<Vec<_>, _>>()
        };
        let kind = match &condition.kind {
            ConditionKind::Order {
                relation,
                query,
                within,
                at,
                scope: order_scope,
                pick,
            } => RelationTest::Order {
                relation: *relation,
                within: within.clone(),
                at: *at,
                scope: order_scope.clone(),
                pick: pick.clone(),
                query: binder
                    .nested_query(
                        query,
                        scope
                            .typing
                            .map(|typing| typing.at(&path.field("kind").field("query"))),
                    )
                    .map(Box::new),
                exposed: exposed.is_some_and(|exposed| std::ptr::eq(exposed, condition)),
            },
            ConditionKind::And { conditions } => RelationTest::All(parts(conditions)?.into()),
            ConditionKind::Or { conditions } => RelationTest::Any(parts(conditions)?.into()),
            ConditionKind::Not { condition: inner } => RelationTest::Not(
                Box::new(relation_condition(
                    inner,
                    scope,
                    path.field("kind").field("condition"),
                    exposed,
                    binder,
                )?)
                .into(),
            ),
            ConditionKind::Compare { .. } | ConditionKind::Between { .. } => {
                let predicate = ScalarPredicate::bind(&condition.kind, typing.as_ref())?
                    .expect("a scalar comparison");
                let unit = match scope
                    .unit
                    .ok_or_else(no_unit)
                    .and_then(|unit| binder.bind_native_scalar(condition, unit))
                {
                    Ok(None) => UnitLeaf::Scalar,
                    Ok(Some(filter)) => UnitLeaf::Bound(Box::new(Ok(filter))),
                    Err(error) => UnitLeaf::Bound(Box::new(Err(error))),
                };
                RelationTest::Leaf {
                    leaf: RelationLeaf::Scalar(predicate),
                    unit,
                }
            }
            ConditionKind::Match {
                field,
                value: value @ (Value::Unknown | Value::Known),
            } => leaf(RelationLeaf::Presence {
                field: field.clone(),
                known: matches!(value, Value::Known),
            }),
            ConditionKind::Match { field, value } => {
                let info = scope.fields.and_then(|fields| fields.field(field));
                leaf(RelationLeaf::Match {
                    field: field.clone(),
                    value: value.clone(),
                    natural: info
                        .map(|info| info.field.natural_match())
                        .unwrap_or(NaturalMatch::Equal),
                    list: info.is_some_and(|info| {
                        matches!(info.field.kind, query_language::catalog::FieldKind::List(_))
                    }),
                })
            }
            _ => leaf(RelationLeaf::Native {
                fields: native_condition_fields(&condition.kind),
            }),
        };
        let has_order = match &kind {
            RelationTest::Order { .. } => true,
            RelationTest::All(parts) | RelationTest::Any(parts) => {
                parts.iter().any(|part| part.has_order)
            }
            RelationTest::Not(inner) => inner.has_order,
            RelationTest::Leaf { .. } => false,
        };
        Ok(RelationCondition {
            span: condition.span,
            has_order,
            kind,
        })
    })
}

fn native_condition_fields(condition: &ConditionKind) -> Vec<String> {
    match condition {
        ConditionKind::Since { field, .. } | ConditionKind::Until { field, .. } => {
            vec![field.clone()]
        }
        ConditionKind::TimeRange { left, .. } | ConditionKind::In { left, .. } => {
            let mut fields = Vec::new();
            expression_reads(left, &mut |name| {
                fields.push(name.to_owned());
                false
            });
            fields
        }
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests;
