//! Counts of failed calls by tool. A current session contributes its summary
//! counts. A pending session contributes the same rows as a tool call query
//! would read from this snapshot.
use super::*;
use polylogue_query::defaults::declared;

pub(super) fn grouping<'a>(
    selection: &Selection,
    transforms: &'a [Transform],
) -> Option<(&'a [query_language::ast::Column], &'a [Aggregate], usize)> {
    if selection.unit != Unit::ToolCalls
        || selection.defaults.plain != declared(Unit::ToolCalls)
        || selection.measured
        || !selection
            .filter
            .as_ref()
            .is_some_and(super::super::custom_fields::only_failed_calls)
    {
        return None;
    }
    let [group, rest @ ..] = transforms else {
        return None;
    };
    let TransformKind::Group { keys } = &group.kind else {
        return None;
    };
    if !matches!(
        keys.as_slice(),
        [key] if matches!(&key.expression, Expression::Field { name } if name == "tool")
    ) {
        return None;
    }
    match rest {
        [] => Some((keys, &[], group.span.start)),
        [aggregate] => match &aggregate.kind {
            TransformKind::Aggregate { aggregates }
                if matches!(aggregates.as_slice(), [count]
                    if matches!(count.function, AggregateFunction::Count)
                    && count.arguments.is_empty()) =>
            {
                Some((keys, aggregates, aggregate.span.start))
            }
            _ => None,
        },
        _ => None,
    }
}

pub(super) fn rows() -> String {
    let visible = fields::hidden("s");
    let current = crate::session_sql::current("s", "tool_failures");
    let population = crate::session_sql::failed_calls("t", "m");
    format!(
        "WITH shown AS MATERIALIZED (
            SELECT s.pk, s.tool_error_counts, {current} AS ready
            FROM session s WHERE NOT {visible}
         )
         SELECT json_extract(entry.value, '$[0]') AS tool,
                json_extract(entry.value, '$[1]') AS _failure_count
         FROM shown s JOIN json_each(s.tool_error_counts) entry WHERE s.ready
         UNION ALL
         SELECT t.tool, count(*) FROM shown s
         CROSS JOIN tool_call t ON t.session_pk=s.pk
         JOIN block b ON b.pk=t.call_block_pk JOIN message m ON m.pk=b.message_pk
         WHERE NOT s.ready AND {population}
         GROUP BY t.tool"
    )
}
