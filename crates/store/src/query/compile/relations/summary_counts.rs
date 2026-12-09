//! Counts a session summary already holds. A summary that keeps, per
//! session, how many rows of a unit meet a condition, by a key of those
//! rows, answers any count of that population narrowed only by conditions
//! on the row's session and grouped by the key and session fields: each
//! session whose summary is current contributes its stored counts, and
//! every other session contributes its rows, read as the query would read
//! them. The rule is stated on the population, the group keys and the
//! aggregate, so every spelling of such a count reaches it.
use super::*;
use polylogue_query::defaults::DefaultId;
use polylogue_query::fields::FieldId;
use polylogue_query::filter::{FieldTest, Test};

/// A per-session count kept by a session summary.
struct SummaryCount {
    unit: Unit,
    /// The condition the summary's population adds to `defaults`.
    condition: fn(&Filter) -> bool,
    /// The unit's defaults the summary's population applies itself.
    defaults: &'static [DefaultId],
    /// The summary whose version says the column is current.
    summary: &'static str,
    /// The session column holding `[key, count]` pairs.
    column: &'static str,
    /// The field the pairs are keyed by, and its expression on the unit's
    /// rows.
    key: (&'static str, &'static str),
}

/// Failed calls by tool, from the tool failures summary
/// (`crate::session_sql::failed_calls` is its population).
const SUMMARY_COUNTS: &[SummaryCount] = &[SummaryCount {
    unit: Unit::ToolCalls,
    condition: failed_calls,
    defaults: &[
        DefaultId::NotDuplicate,
        DefaultId::OnActivePath,
        DefaultId::CountedCalls,
    ],
    summary: "tool_failures",
    column: "tool_error_counts",
    key: ("tool", "{t}.tool"),
}];

/// `outcome:error`, in any of its spellings.
fn failed_calls(filter: &Filter) -> bool {
    let Filter::Field(FieldTest {
        field: FieldId::ToolCallsOutcome,
        test,
        ..
    }) = filter
    else {
        return false;
    };
    match test {
        Test::OneOf {
            values,
            unknown: false,
        } => !values.is_empty() && values.iter().all(|value| value == "error"),
        Test::TextCompare(Op::Eq, value) => value == "error",
        _ => false,
    }
}

/// Whether `filter` tests only the session of a `unit` row: its fields, or
/// a relation that reads the row's own session (`session.`, never
/// `child.`, which reads sessions the row's call spawned).
fn on_session(unit: Unit, filter: &Filter) -> bool {
    query_language::depth::deeper(|| match filter {
        Filter::All(parts) | Filter::Any(parts) => parts.iter().all(|part| on_session(unit, part)),
        Filter::Not(inner) => on_session(unit, inner),
        Filter::Session { .. } => true,
        Filter::Related { prefix, target, .. } => {
            *target == Unit::Sessions
                && crate::query::units::spec(unit)
                    .relations
                    .iter()
                    .any(|relation| {
                        relation.prefix == prefix
                            && matches!(relation.via, crate::query::units::Via::Same)
                    })
        }
        Filter::Field(test) => test.field.declaration().unit == Unit::Sessions,
        _ => false,
    })
}

/// A count a summary answers: the summary, the conditions on sessions,
/// whether hidden sessions stay out, and the grouping and its counts.
pub(super) struct Counting<'q> {
    count: &'static SummaryCount,
    sessions: Vec<&'q Filter>,
    filter: &'q Filter,
    visible: bool,
    defaults: Vec<DefaultId>,
    pub keys: Option<&'q [query_language::ast::Column]>,
    pub aggregates: &'q [Aggregate],
    pub at: usize,
}

impl<'a> Compiler<'a> {
    /// The summary that answers `transforms` over `selection`, when one
    /// does.
    pub(super) fn summary_count<'q>(
        &self,
        selection: &'q Selection,
        transforms: &'q [Transform],
    ) -> Option<Counting<'q>> {
        if selection.measured || selection.semantic.is_some() || !selection.attach.is_empty() {
            return None;
        }
        let filter = selection.filter.as_ref()?;
        let (keys, aggregates, at) = match transforms {
            [group, rest @ ..] if group_keys(group).is_some() => match rest {
                [] => (group_keys(group), &[][..], group.span.start),
                [aggregate] => (group_keys(group), counts(aggregate)?, aggregate.span.start),
                _ => return None,
            },
            [aggregate] => (None, counts(aggregate)?, aggregate.span.start),
            _ => return None,
        };
        SUMMARY_COUNTS.iter().find_map(|count| {
            if count.unit != selection.unit {
                return None;
            }
            let defaults = &selection.defaults.plain;
            if !count.defaults.iter().all(|id| defaults.contains(id))
                || defaults
                    .iter()
                    .any(|id| !count.defaults.contains(id) && *id != DefaultId::Visible)
            {
                return None;
            }
            let conjuncts = selection.conjuncts();
            let (population, sessions): (Vec<&Filter>, Vec<&Filter>) = conjuncts
                .into_iter()
                .partition(|filter| (count.condition)(filter));
            if population.is_empty()
                || !sessions.iter().all(|filter| on_session(count.unit, filter))
            {
                return None;
            }
            // Each key is an expression over the summary's key and the
            // session's fields, read as the unit reads them.
            if let Some(keys) = keys {
                let mut trial = self.nested(self.text);
                let ok = keys.iter().all(|key| {
                    trial
                        .sql_expression_with(&key.expression, at, &mut |compiler, name, at| {
                            summary_field(compiler, count, name, at)
                        })
                        .is_ok()
                });
                if !ok {
                    return None;
                }
            }
            Some(Counting {
                count,
                sessions,
                filter,
                visible: defaults.contains(&DefaultId::Visible),
                defaults: defaults.clone(),
                keys,
                aggregates,
                at,
            })
        })
    }

    /// `relation` becomes the counts of `counting`, one row per session and
    /// key, then the grouping and aggregate over them.
    pub(super) fn summary_count_rows(
        &mut self,
        relation: &mut Relation,
        counting: &Counting<'_>,
    ) -> Result<(), QueryError> {
        let count = counting.count;
        let unit = count.unit;
        // The sessions the counts come from: their conditions, read as the
        // unit reads them, and visibility where it applies.
        let shown = RowContext {
            unit,
            a: self.fresh(),
        };
        let s = shown.a.s.clone();
        let mut conditions = vec![];
        if counting.visible {
            conditions.push(units::default_sql(DefaultId::Visible, &shown.a));
        }
        for filter in &counting.sessions {
            conditions.push(self.lower(filter, &shown, LoweringContext::plain(false))?);
        }
        // Every other session's rows, read with the query's whole condition.
        let rows = RowContext {
            unit,
            a: self.fresh(),
        };
        let mut population: Vec<String> = counting
            .defaults
            .iter()
            .map(|id| units::default_sql(*id, &rows.a))
            .collect();
        population.push(self.lower(counting.filter, &rows, LoweringContext::plain(false))?);
        let current = crate::session_sql::current(&s, count.summary);
        let key = rows.a.expand(count.key.1);
        let session_pk = rows.a.expand(units::spec(unit).session_pk);
        let sql = format!(
            "WITH shown AS MATERIALIZED (
                SELECT {s}.pk AS _session, {s}.{column} AS counts, {current} AS ready
                FROM session {s} WHERE {where_shown}
             )
             SELECT h._session, json_extract(entry.value, '$[0]') AS {name},
                    json_extract(entry.value, '$[1]') AS _count
             FROM shown h JOIN json_each(h.counts) entry WHERE h.ready
             UNION ALL
             SELECT h._session, {key} AS {name}, count(*) AS _count
             FROM shown h CROSS JOIN {from}
             WHERE {session_pk} = h._session AND NOT h.ready AND {population}
             GROUP BY h._session, {key}",
            column = count.column,
            where_shown = and_all(&conditions),
            name = column_sql(count.key.0),
            from = base_from(unit, &rows.a),
            population = and_all(&population),
        );
        relation.program.derived_mut().rows = sql;
        relation.program.derived_mut().count = None;
        relation.program.derived_mut().members = None;
        relation.program.columns = vec![Column {
            name: count.key.0.into(),
            kind: ColKind::Text,
            reference: None,
        }];
        relation.program.column_slots.clear();
        relation.program.time_text_columns.clear();
        relation.sources = vec![
            RowSource {
                prefix: String::new(),
                unit: Unit::Sessions,
                key: "_session".into(),
            },
            RowSource {
                prefix: "session.".into(),
                unit: Unit::Sessions,
                key: "_session".into(),
            },
        ];
        relation.open_fields = true;
        self.relation_aggregate(
            relation,
            counting.keys,
            counting.aggregates,
            counting.at,
            "coalesce(sum(r._count), 0)",
        )
    }
}

/// A field of a summary's rows: its key, or a field of the row's session
/// as the unit names it (bare, or after `session.`).
fn summary_field(
    compiler: &mut Compiler<'_>,
    count: &SummaryCount,
    name: &str,
    at: usize,
) -> Result<(String, ColKind), QueryError> {
    let session_field = name.strip_prefix("session.").or_else(|| {
        polylogue_query::fields::lookup_with_session(count.unit, name)
            .filter(|id| id.declaration().unit == Unit::Sessions)
            .map(|_| name)
    });
    if name == count.key.0 {
        return Ok((String::new(), ColKind::Text));
    }
    let Some(field) = session_field else {
        return Err(QueryError::Invalid {
            message: format!("{name} is not kept by a session summary"),
            position: at,
        });
    };
    let context = RowContext {
        unit: Unit::Sessions,
        a: compiler.fresh(),
    };
    compiler.expr(field, &context, at)
}

fn group_keys(transform: &Transform) -> Option<&[query_language::ast::Column]> {
    match &transform.kind {
        TransformKind::Group { keys } => Some(keys),
        _ => None,
    }
}

/// The aggregates of `transform` when each counts rows.
fn counts(transform: &Transform) -> Option<&[Aggregate]> {
    match &transform.kind {
        TransformKind::Aggregate { aggregates }
            if aggregates.iter().all(|aggregate| {
                matches!(aggregate.function, AggregateFunction::Count)
                    && aggregate.arguments.is_empty()
            }) =>
        {
            Some(aggregates)
        }
        _ => None,
    }
}
