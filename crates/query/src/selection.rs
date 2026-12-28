//! What a query over a unit selects, in one form however it was written:
//! the unit, the defaults its own conditions leave in place, the conditions
//! that filter its rows, the text that ranks them, the stages that follow,
//! the attached rows and the columns shown (docs/query.md: Defaults,
//! Stages, AttachClause rows; docs/search.md). `A B`, `A | where B` and
//! `(A) AND (B)` select alike. Field selection and attachment sit beside the
//! selection and never decide which rows it holds.
use crate::{
    QueryError,
    ast::*,
    bound::{TypingAt, transform_path},
    defaults::Defaults,
    filter::{Binder, Filter, bind_unit},
    search::Search,
    transform_spans::TransformSpan,
};
use query_language::scope::NodePath;

#[derive(Debug, Clone, PartialEq)]
pub struct Selection {
    pub unit: Unit,
    /// The defaults the selection's top-level conditions leave in place:
    /// the source's and those of the `| where` stages that are part of it.
    pub defaults: Defaults,
    /// The conditions as written, joined by AND: the source's condition
    /// without its `similar:` term, then each `| where` stage that directly
    /// follows the source and means the same as its conjunction.
    pub written: Vec<Condition>,
    /// Those conditions bound to the unit's fields: what selects the rows,
    /// or `None` for every row. An order condition among them makes the
    /// source a relation boundary, which reads them instead.
    pub filter: Option<Filter>,
    /// Each top-level condition outside an order condition, bound, for
    /// `--why` to count alone.
    pub clauses: Vec<Clause>,
    /// What the words search for and which index ranks by them.
    pub search: Search,
    /// The `similar:` text the rows rank by.
    pub semantic: Option<Semantic>,
    pub order: Order,
    /// The index of the first transform that stays a stage; the filter
    /// holds the `| where` stages before it.
    pub stages_from: usize,
    /// The stages from `stages_from` on.
    pub stages: Vec<TransformSpan>,
    /// The index of the first stage that reads the selection's rows as a
    /// relation, or `None` when every stage reads the selection itself.
    pub relations_from: Option<usize>,
    /// A `| measure` stage measures the selection, whose population then
    /// includes hidden sessions.
    pub measured: bool,
    pub attach: Vec<AttachClause>,
    pub field_selection: FieldSelection,
}

/// Rows attached to each result row (`with messages(id)[last:1]`).
#[derive(Debug, Clone, PartialEq)]
pub struct AttachClause {
    pub span: Span,
    /// What binding made of the attachment, refused where it is read.
    pub rows: Result<AttachedRows, QueryError>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AttachedRows {
    pub unit: Unit,
    pub fields: Vec<String>,
    /// Each window's condition, bound to the unit.
    pub filters: Vec<Filter>,
    /// The defaults all the windows' top-level conditions leave in place.
    pub defaults: Defaults,
    pub first: Option<u64>,
    pub last: Option<u64>,
}

/// A `similar:` ranking: the text whose embedding the rows are compared
/// with, and the unit whose stored texts are compared (a row unit without
/// its own similarity ranks by its session's).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Semantic {
    pub text: String,
    pub unit: Unit,
    pub span: Span,
}

/// How the selection's rows are ordered (docs/search.md: Hits and
/// ranking, Fusion).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Order {
    /// The unit's own order: time, then identity.
    Default,
    /// By one ranking, lower first.
    Ranked(Ranking),
    /// By the words' relevance and the similarity together, fused by
    /// reciprocal rank.
    Fused,
    /// A later stage sorts, groups, aggregates, rescopes or measures the
    /// rows before anything reads their order: no similarity is computed
    /// for it.
    Sorted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Ranking {
    /// The search leg's bm25 relevance.
    Relevance,
    /// Similarity to the semantic leg's text.
    Similarity,
}

/// The columns each row shows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FieldSelection {
    /// The unit's own columns and the fields the conditions name.
    Default,
    /// Exactly these fields (`--fields`), `prefix.field` paths included.
    Fields(Vec<String>),
    /// The unit's own columns and these fields beside them where the unit
    /// has them (`--fields +messages,+cost`): what a caller asks for when
    /// it does not know which unit the selection will be.
    Added(Vec<String>),
}

impl FieldSelection {
    /// The selection `fields` asks for: every name written with `+` adds
    /// to the unit's own columns; none written so replaces them. A list
    /// that mixes the two is refused, since it would not say which.
    fn of(fields: &[String]) -> Result<Self, QueryError> {
        let added: Vec<String> = fields
            .iter()
            .filter_map(|field| field.strip_prefix('+').map(str::to_owned))
            .collect();
        Ok(match (fields.len(), added.len()) {
            (0, _) => Self::Default,
            (_, 0) => Self::Fields(fields.to_vec()),
            (all, some) if all == some => Self::Added(added),
            _ => {
                return Err(QueryError::invalid(
                    "fields either name every column (id,title) or add to the unit's own with + on each (+messages,+cost), not both",
                ));
            }
        })
    }
}

impl Selection {
    /// The selection of a query whose source is a unit, or `None` for a
    /// saved query or saved result as the source; its columns are the ones
    /// the binder was asked for.
    pub fn of(
        query: &Query,
        binder: &Binder<'_>,
        typing: Option<&TypingAt<'_>>,
    ) -> Result<Option<Selection>, QueryError> {
        Self::bind(query, binder, true, typing)
    }

    /// [`Selection::of`], counting each top-level condition alone only when
    /// `counts_alone`: a selection that stands as one condition has no
    /// clauses.
    pub(crate) fn bind(
        query: &Query,
        binder: &Binder<'_>,
        counts_alone: bool,
        typing: Option<&TypingAt<'_>>,
    ) -> Result<Option<Selection>, QueryError> {
        let origins = binder.origins;
        let fields = binder.fields;
        let Source::Unit {
            unit, condition, ..
        } = &query.source
        else {
            return Ok(None);
        };
        let Some(unit) = Unit::from_name(unit.strip_prefix("pl.").unwrap_or(unit)) else {
            return Err(QueryError::NotBuilt {
                what: format!("unit {unit}"),
            });
        };
        let stage_start = stages_from(query);
        let mut top = Vec::new();
        if let Some(condition) = condition {
            conjuncts_at(
                condition,
                typing.map(|at| at.at(&NodePath::default().field("source").field("condition"))),
                &mut top,
            );
        }
        let (semantic, removed) = lift_similar(&mut top, unit, origins)?;
        for (index, stage) in query.transforms[..stage_start].iter().enumerate() {
            if let TransformKind::Where { condition } = &stage.kind {
                conjuncts_at(
                    condition,
                    typing.map(|at| at.at(&transform_path(index).field("condition"))),
                    &mut top,
                );
            }
        }
        let has_order = top.iter().any(|(condition, _)| contains_order(condition));
        let relations_from = if has_order {
            Some(0)
        } else {
            query.transforms[stage_start..]
                .iter()
                .position(|stage| relational(&stage.kind))
                .map(|at| at + stage_start)
        };
        let measured = query.transforms[stage_start..]
            .iter()
            .any(crate::transform_spans::measures);
        // Conjunctions share one population, including adjacent where stages.
        let defaults = Defaults::bind(
            unit,
            &top.iter()
                .map(|(condition, _)| *condition)
                .collect::<Vec<_>>(),
            origins,
        );
        let mut filters = Vec::new();
        let mut clauses = Vec::new();
        for (condition, typing) in top {
            // When an order term exists, the relation binds its full condition.
            // Independent filters still supply the individual why counts.
            if has_order && (!counts_alone || contains_order(condition)) {
                continue;
            }
            let filter = binder.bind(condition, unit, typing)?;
            if counts_alone {
                clauses.push(Clause {
                    text: clause_text(condition, unit, binder)?,
                    filter: filter.clone(),
                });
            }
            if !has_order {
                filters.push(filter);
            }
        }
        // Restore the source and where-stage groupings used by snippet
        // terms, keeping the bound leaves in the order they were visited.
        let mut leaves = filters.into_iter();
        let (written, mut filters): (Vec<_>, Vec<_>) =
            condition
                .iter()
                .chain(query.transforms[..stage_start].iter().filter_map(
                    |stage| match &stage.kind {
                        TransformKind::Where { condition } => Some(condition),
                        _ => None,
                    },
                ))
                .filter_map(|condition| group_conjuncts(condition, removed, &mut leaves))
                .unzip();
        debug_assert!(leaves.next().is_none());
        let filter = match filters.len() {
            0 => None,
            1 => filters.pop().flatten(),
            _ if has_order => None,
            _ => Some(Filter::All(filters.into_iter().flatten().collect())),
        };
        let search = Search::of(filter.as_ref(), unit);
        let order = if !order_read(&query.transforms[stage_start..]) {
            Order::Sorted
        } else {
            match (search.rank.is_some(), semantic.is_some()) {
                (true, true) => Order::Fused,
                (true, false) => Order::Ranked(Ranking::Relevance),
                (false, true) => Order::Ranked(Ranking::Similarity),
                (false, false) => Order::Default,
            }
        };
        Ok(Some(Selection {
            unit,
            defaults,
            written,
            filter,
            clauses,
            search,
            semantic,
            order,
            stages_from: stage_start,
            stages: crate::transform_spans::stages(&query.transforms, stage_start)?,
            relations_from,
            measured,
            attach: query
                .attach
                .iter()
                .enumerate()
                .map(|(index, attachment)| AttachClause {
                    span: attachment.span,
                    rows: attached_rows(
                        attachment,
                        binder,
                        typing.map(|at| at.at(&NodePath::default().field("attach").index(index))),
                    ),
                })
                .collect(),
            field_selection: FieldSelection::of(fields)?,
        }))
    }

    /// The written conditions at the top level, parenthesized ANDs
    /// flattened.
    pub fn top_level(&self) -> Vec<Condition> {
        self.written.iter().flat_map(top_level).collect()
    }

    /// The bound conditions joined to the whole filter by AND.
    pub fn conjuncts(&self) -> Vec<&Filter> {
        let mut leaves = vec![];
        if let Some(filter) = &self.filter {
            conjuncts(filter, &mut leaves);
        }
        leaves
    }
}

/// The parts of a bound filter joined by AND, nested conjunctions
/// flattened: binding gives `Filter::All` for exactly the written ANDs, so
/// these are the written top-level conditions, bound.
fn conjuncts<'f>(filter: &'f Filter, out: &mut Vec<&'f Filter>) {
    query_language::depth::deeper(|| match filter {
        Filter::All(all) => all.iter().for_each(|part| conjuncts(part, out)),
        leaf => out.push(leaf),
    })
}

/// A top-level condition written as the query reads it back.
fn clause_text(
    condition: &Condition,
    unit: Unit,
    binder: &Binder<'_>,
) -> Result<String, QueryError> {
    let query = Query {
        source: Source::Unit {
            unit: unit.name().into(),
            implicit: false,
            condition: Some(condition.clone()),
        },
        transforms: vec![],
        attach: vec![],
    };
    let text = crate::reads::format(&query, binder.catalog)
        .map_err(|error| QueryError::language(error, binder.text))?;
    let prefix = format!("{} where ", unit.name());
    Ok(text.strip_prefix(&prefix).unwrap_or(&text).to_owned())
}

/// An attachment's unit, fields and windows, its window conditions bound.
fn attached_rows(
    attachment: &Attachment,
    binder: &Binder<'_>,
    typing: Option<TypingAt<'_>>,
) -> Result<AttachedRows, QueryError> {
    let unit = bind_unit(&attachment.unit)?;
    let mut filters = vec![];
    let mut top = vec![];
    let (mut first, mut last) = (None, None);
    for (index, window) in attachment.windows.iter().enumerate() {
        match window {
            Window::Where(condition) => {
                top.extend(top_level_refs(condition));
                let path = NodePath::default()
                    .field("windows")
                    .index(index)
                    .field("where");
                filters.push(binder.bind(
                    condition,
                    unit,
                    typing.as_ref().map(|at| at.at(&path)),
                )?);
            }
            Window::First(n) => first = Some(*n),
            Window::Last(n) => last = Some(*n),
        }
    }
    Ok(AttachedRows {
        unit,
        fields: attachment.fields.clone(),
        filters,
        defaults: Defaults::bind(unit, &top, binder.origins),
        first,
        last,
    })
}

/// One top-level condition: its text and its bound form.
#[derive(Debug, Clone, PartialEq)]
pub struct Clause {
    pub text: String,
    pub filter: Filter,
}

/// How many `| where` stages directly after a unit source join its
/// selection: the index of the first transform that stays a stage. A stage stays a stage when the conjunction would mean
/// something else: an order condition (whose matching row the stage replaces),
/// `latest` (the newest session meeting every condition beside it)
/// and `| matches` (which reads its pattern from the stage).
pub fn stages_from(query: &Query) -> usize {
    let Source::Unit { condition, .. } = &query.source else {
        return 0;
    };
    let newest = |c: &Condition| top_level(c).iter().any(newest_word);
    if condition
        .as_ref()
        .is_some_and(|c| contains_order(c) || newest(c))
        || query
            .transforms
            .iter()
            .any(|stage| matches!(stage.kind, TransformKind::Matches))
    {
        return 0;
    }
    query
        .transforms
        .iter()
        .take_while(|stage| match &stage.kind {
            TransformKind::Where { condition } => !contains_order(condition) && !newest(condition),
            _ => false,
        })
        .count()
}

/// Whether anything reads the order of rows entering `stages`: a row
/// selection (`limit`, `first`, `offset`, `| group by K | first N`), a
/// diff, or the answer itself, unless a sort, grouping, aggregate, rescope,
/// `| matches` or `| measure` replaces it first.
fn order_read(stages: &[Transform]) -> bool {
    let mut inherited = true;
    let mut group_input = None;
    for stage in stages {
        match &stage.kind {
            TransformKind::Group { .. } => {
                group_input = Some(inherited);
                inherited = false;
                continue;
            }
            TransformKind::First { .. } if group_input.is_some() => {
                inherited = group_input.take().expect("group input order");
                if inherited {
                    return true;
                }
            }
            TransformKind::Limit { .. }
            | TransformKind::Offset { .. }
            | TransformKind::First { .. } => {
                if inherited {
                    return true;
                }
            }
            TransformKind::Sort { .. }
            | TransformKind::Aggregate { .. }
            | TransformKind::Scope { .. }
            | TransformKind::Matches => inherited = false,
            TransformKind::Extension { name, .. } if name == crate::catalog::MEASURE => {
                inherited = false
            }
            TransformKind::Diff { .. } => return true,
            TransformKind::Combine {
                how: Combination::Union | Combination::Fuse,
                ..
            } => inherited = true,
            _ => {}
        }
        group_input = None;
    }
    inherited
}

/// A stage that reads the rows entering it as a relation.
fn relational(kind: &TransformKind) -> bool {
    matches!(
        kind,
        TransformKind::Where { .. }
            | TransformKind::Sort { .. }
            | TransformKind::Fields { .. }
            | TransformKind::Group { .. }
            | TransformKind::Aggregate { .. }
            | TransformKind::First { .. }
            | TransformKind::Limit { .. }
            | TransformKind::Offset { .. }
            | TransformKind::Distinct
            | TransformKind::Join { .. }
            | TransformKind::Diff { .. }
            | TransformKind::Scope { .. }
            | TransformKind::Matches
            | TransformKind::Combine { .. }
    )
}

/// Takes the one `similar:` term out of the source's top-level ANDs. A
/// second one, or one under OR or NOT, stays in the condition, where
/// lowering refuses it. A field the unit does not have stays too, for the
/// unknown-field answer.
fn lift_similar<'a>(
    conditions: &mut Vec<(&'a Condition, Option<TypingAt<'_>>)>,
    unit: Unit,
    origins: &[String],
) -> Result<(Option<Semantic>, Option<&'a Condition>), QueryError> {
    let Some(unit) = similar_unit(unit) else {
        return Ok((None, None));
    };
    let Some((index, (condition, value))) =
        conditions
            .iter()
            .enumerate()
            .find_map(|(index, (condition, _))| match &condition.kind {
                ConditionKind::Rank {
                    list: RankList::Similar,
                    value,
                } => Some((index, (*condition, value))),
                _ => None,
            })
    else {
        return Ok((None, None));
    };
    let semantic = Semantic {
        text: similar_text(value, origins, condition.span)?,
        unit,
        span: condition.span,
    };
    conditions.remove(index);
    Ok((Some(semantic), Some(condition)))
}

/// The unit whose similarity ranks `unit`'s rows (docs/search.md, Forms
/// and meaning): its own when it declares `similar`, a block's message's,
/// else its session's.
fn similar_unit(unit: Unit) -> Option<Unit> {
    if unit == Unit::Annotations || crate::fields::lookup(unit, "similar").is_some() {
        Some(unit)
    } else if unit == Unit::Blocks {
        Some(Unit::Messages)
    } else if crate::fields::has_session(unit)
        && crate::fields::lookup(Unit::Sessions, "similar").is_some()
    {
        Some(Unit::Sessions)
    } else {
        None
    }
}

fn similar_text(value: &Value, origins: &[String], span: Span) -> Result<String, QueryError> {
    let Value::Scalar { text, quoted } = value else {
        return Err(QueryError::Invalid {
            message: "similar takes similar:VALUE".into(),
            position: span.start,
        });
    };
    if *quoted && text.contains(char::is_whitespace) {
        return Ok(text.clone());
    }
    use polylogue_model::Reference;
    match Reference::parse_with_origins(text, |origin| origins.iter().any(|known| known == origin))
    {
        Ok(seed @ (Reference::Session(_) | Reference::Message(_) | Reference::Annotation(_))) => {
            Ok(seed.to_string())
        }
        Ok(_) => Err(QueryError::Invalid {
            message: "similar takes a session, message or annotation reference".into(),
            position: span.start,
        }),
        Err(_)
            if text.split_once(':').is_some_and(|(kind, _)| {
                matches!(kind, "session" | "message" | "annotation")
                    || origins.iter().any(|origin| origin == kind)
            }) =>
        {
            Err(QueryError::Invalid {
                message: "invalid similarity seed".into(),
                position: span.start,
            })
        }
        Err(_) => Ok(text.clone()),
    }
}

/// Binding expands origin shorthand. Never send a stored item's address
/// through the provider's text embedding path.
pub fn stored_seed(text: &str) -> Option<polylogue_model::Reference> {
    polylogue_model::Reference::parse(text).ok()
}

/// The conditions joined to the rest of the `where` by AND, with
/// parenthesized ANDs flattened.
pub fn top_level(c: &Condition) -> Vec<Condition> {
    top_level_refs(c).into_iter().cloned().collect()
}

/// [`top_level`] without copying the conditions.
pub fn top_level_refs(c: &Condition) -> Vec<&Condition> {
    let mut conditions = Vec::new();
    conjuncts_at(c, None, &mut conditions);
    conditions
        .into_iter()
        .map(|(condition, _)| condition)
        .collect()
}

/// Flatten only the conjunction, retaining the addresses of the original
/// operands. Removing a ranking term never renumbers a nested query.
fn conjuncts_at<'a, 't>(
    condition: &'a Condition,
    typing: Option<TypingAt<'t>>,
    into: &mut Vec<(&'a Condition, Option<TypingAt<'t>>)>,
) {
    query_language::depth::deeper(|| match &condition.kind {
        ConditionKind::And { conditions } => {
            for (index, condition) in conditions.iter().enumerate() {
                let path = NodePath::default()
                    .field("kind")
                    .field("conditions")
                    .index(index);
                conjuncts_at(condition, typing.as_ref().map(|at| at.at(&path)), into);
            }
        }
        _ => into.push((condition, typing)),
    });
}

/// Rebuild the original conjunctions from the bound leaves. Diagnostic
/// locations play no part in choosing a leaf or its group.
fn group_conjuncts(
    condition: &Condition,
    removed: Option<&Condition>,
    leaves: &mut impl Iterator<Item = Filter>,
) -> Option<(Condition, Option<Filter>)> {
    if removed.is_some_and(|rank| std::ptr::eq(rank, condition)) {
        return None;
    }
    query_language::depth::deeper(|| {
        if let ConditionKind::And { conditions } = &condition.kind {
            let (written, filters): (Vec<_>, Vec<_>) = conditions
                .iter()
                .filter_map(|condition| group_conjuncts(condition, removed, leaves))
                .unzip();
            if written.is_empty() {
                return None;
            }
            let filters: Vec<_> = filters.into_iter().flatten().collect();
            Some((
                Condition {
                    span: condition.span,
                    kind: ConditionKind::And {
                        conditions: written,
                    },
                },
                (!filters.is_empty()).then(|| Filter::All(filters.into())),
            ))
        } else {
            Some((condition.clone(), leaves.next()))
        }
    })
}

/// An order condition anywhere outside a nested query: its matching row makes
/// the condition a relation boundary.
pub fn contains_order(condition: &Condition) -> bool {
    query_language::depth::deeper(|| match &condition.kind {
        ConditionKind::Order { .. } => true,
        ConditionKind::And { conditions } | ConditionKind::Or { conditions } => {
            conditions.iter().any(contains_order)
        }
        ConditionKind::Not { condition } => contains_order(condition),
        _ => false,
    })
}

/// `latest`: the newest session, resolved inside the query.
fn newest_word(condition: &Condition) -> bool {
    match &condition.kind {
        ConditionKind::Reference { reference } => matches!(reference.as_str(), "latest"),
        ConditionKind::Text {
            text,
            mode: TextMode::Word,
        } => matches!(text.as_str(), "latest"),
        _ => false,
    }
}

#[cfg(test)]
mod tests;
