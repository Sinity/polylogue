//! Counts by tool and session fields need only the tool name, session key
//! and multiplicity. Failed calls already have a per-session summary.
//! For a whole-population count the calls themselves supply these fields,
//! with message visibility checked from the sparse set of marked messages.
use super::*;
use polylogue_query::defaults::DefaultId;
use polylogue_query::fields::FieldId;
use polylogue_query::filter::{FieldTest, Test};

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

/// Whether `filter` tests only the session of a call: its fields, or
/// a relation that reads the row's own session (`session.`, never
/// `child.`, which reads sessions the row's call spawned).
fn on_session(filter: &Filter) -> bool {
    query_language::depth::deeper(|| match filter {
        Filter::All(parts) | Filter::Any(parts) => parts.iter().all(on_session),
        Filter::Not(inner) => on_session(inner),
        Filter::Related { prefix, target, .. } => {
            *target == Unit::Sessions
                && crate::query::units::spec(Unit::ToolCalls)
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

/// The unit defaults, optionally restricted to failures in selected sessions.
pub(super) struct CallCount<'q> {
    /// None counts all calls. Some restricts failures to these sessions.
    failures: Option<Vec<&'q Filter>>,
    visible: bool,
    keys: Option<&'q [query_language::ast::Column]>,
    aggregates: &'q [Aggregate],
    at: usize,
}

impl Compiler<'_> {
    pub(super) fn call_count<'q>(
        &self,
        selection: &'q Selection,
        transforms: &'q [Transform],
    ) -> Option<CallCount<'q>> {
        if selection.unit != Unit::ToolCalls
            || selection.measured
            || selection.semantic.is_some()
            || !selection.attach.is_empty()
        {
            return None;
        }
        use DefaultId::{CountedCalls, NotDuplicate, OnActivePath, Visible};
        let visible = match selection.defaults.plain.as_slice() {
            [NotDuplicate, OnActivePath, CountedCalls, Visible] => true,
            [NotDuplicate, OnActivePath, CountedCalls] => false,
            _ => return None,
        };
        // A selective query should seek its own calls, not read marks from
        // other sessions. Only failures have a summary for restricted scopes.
        let failures = if selection.filter.is_some() {
            let (errors, sessions): (Vec<_>, Vec<_>) = selection
                .conjuncts()
                .into_iter()
                .partition(|filter| failed_calls(filter));
            if errors.is_empty() || !sessions.iter().all(|filter| on_session(filter)) {
                return None;
            }
            Some(sessions)
        } else {
            None
        };
        let (keys, aggregates, at) = match transforms {
            [group, rest @ ..] if group_keys(group).is_some() => match rest {
                [] => (group_keys(group), &[][..], group.span.start),
                [aggregate] => (group_keys(group), counts(aggregate)?, aggregate.span.start),
                _ => return None,
            },
            [aggregate] => (None, counts(aggregate)?, aggregate.span.start),
            _ => return None,
        };
        if let Some(keys) = keys {
            let mut trial = self.nested(self.text);
            for key in keys {
                trial
                    .sql_expression_with(&key.expression, at, &mut count_field)
                    .ok()?;
            }
        }
        Some(CallCount {
            failures,
            visible,
            keys,
            aggregates,
            at,
        })
    }

    pub(super) fn call_count_rows(
        &mut self,
        relation: &mut Relation,
        counting: &CallCount<'_>,
    ) -> Result<(), QueryError> {
        let shown = RowContext {
            unit: Unit::ToolCalls,
            a: self.fresh(),
        };
        let s = &shown.a.s;
        let mut conditions = vec![];
        if counting.visible {
            conditions.push(units::default_sql(DefaultId::Visible, &shown.a));
        }
        let sql = if let Some(sessions) = &counting.failures {
            if !sessions.is_empty() {
                conditions.push(self.lower_conjuncts(
                    sessions,
                    &shown,
                    LoweringContext::plain(false),
                )?);
            }
            format!(
                "WITH shown AS MATERIALIZED (
                    SELECT {s}.pk AS _session, {s}.tool_error_counts AS counts, {current} AS ready
                    FROM session {s} WHERE {where_shown}
                 )
                 SELECT h._session, json_extract(entry.value, '$[0]') AS tool,
                        json_extract(entry.value, '$[1]') AS _count
                 FROM shown h JOIN json_each(h.counts) entry WHERE h.ready
                 UNION ALL
                 SELECT h._session, t.tool, count(*)
                 FROM shown h CROSS JOIN tool_call t ON t.session_pk = h._session
                 JOIN block b ON b.pk = t.call_block_pk JOIN message m ON m.pk = b.message_pk
                 WHERE NOT h.ready AND {failed}
                 GROUP BY h._session, t.tool",
                current = crate::session_sql::current(s, "counts"),
                where_shown = and_all(&conditions),
                failed = crate::session_sql::failed_calls("t", "m"),
            )
        } else {
            // An unmarked message is shown by both defaults. Only marked
            // messages can exclude a call. Both block keys are non-null.
            format!(
                "SELECT t.session_pk AS _session, t.tool, 1 AS _count
                 FROM tool_call t JOIN session {s} ON {s}.pk = t.session_pk
                 WHERE {shown} AND {counted} AND t.call_block_pk NOT IN (
                     SELECT b.pk FROM message m INDEXED BY message_marked
                     CROSS JOIN block b ON b.message_pk = m.pk
                     WHERE (m.on_active_path IS NOT NULL OR m.duplicate_of IS NOT NULL)
                       AND NOT ({own})
                 )",
                shown = and_all(&conditions),
                counted = fields::counts_as_action("t"),
                own = fields::own_messages("m", None),
            )
        };
        relation.rows = RowSql::Derived(sql);
        relation.count = None;
        relation.members = None;
        relation.columns = vec![RelationColumn::native(
            Column {
                name: "tool".into(),
                kind: ColKind::Text,
                reference: None,
            },
            Unit::ToolCalls,
            "tool",
        )];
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
            &[],
            counting.at,
            "coalesce(sum(r._count), 0)",
        )
    }
}

/// The tool name or a field of the call's session
/// as the unit names it (bare, or after `session.`).
fn count_field(
    compiler: &mut Compiler<'_>,
    name: &str,
    at: usize,
) -> Result<(String, ColKind), QueryError> {
    let session_field = name.strip_prefix("session.").or_else(|| {
        polylogue_query::asked::field_with_session(&compiler.bindings.asked, Unit::ToolCalls, name)
            .filter(|id| id.declaration().unit == Unit::Sessions)
            .map(|_| name)
    });
    if name == "tool" {
        return Ok((String::new(), ColKind::Text));
    }
    let Some(field) = session_field else {
        return Err(QueryError::Invalid {
            message: format!("{name} is not a tool name or session field"),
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
