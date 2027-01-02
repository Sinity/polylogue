//! Additive counts over whole sessions. Combine stored multiplicities with
//! rows from sessions whose figures are stale or whose live call can turn
//! an unknown outcome into a pending one.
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

/// The default call population in selected sessions, optionally failures only.
pub(super) struct CallCount<'q> {
    sessions: Vec<&'q Filter>,
    tools: Vec<&'q Filter>,
    window: Vec<&'q Filter>,
    failures: bool,
    groups_outcomes: bool,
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
        let visible = units::call_visibility(&selection.defaults.plain)?;
        let (errors, sessions): (Vec<_>, Vec<_>) = selection
            .conjuncts()
            .into_iter()
            .partition(|filter| failed_calls(filter));
        let (tools, rest): (Vec<_>, Vec<_>) = sessions.into_iter().partition(|term| match term {
            Filter::Field(FieldTest {
                field: FieldId::ToolCallsTool | FieldId::ToolCallsMcpServer,
                ..
            }) => true,
            Filter::Scalar { predicate, .. } => {
                !predicate.reads(&mut |name| !matches!(name, "tool" | "mcp_server"))
            }
            _ => false,
        });
        let (window, sessions): (Vec<_>, Vec<_>) = rest.into_iter().partition(|term| {
            matches!(
                term,
                Filter::Field(FieldTest {
                    field: FieldId::ToolCallsSince | FieldId::ToolCallsUntil,
                    test: Test::Time(TimeTest::Within(_)),
                    ..
                })
            )
        });
        // A failure narrowed to a tool can seek the sparse failure index.
        // Without tool keys, let the ordinary time index lead a window.
        if (!errors.is_empty() && !tools.is_empty())
            || (!window.is_empty() && tools.is_empty())
            || !sessions.iter().all(|filter| on_session(filter))
        {
            return None;
        }
        let (keys, aggregates, at) = match transforms {
            [group, rest @ ..] if group_keys(group).is_some() => match rest {
                [] => (group_keys(group), &[][..], group.span.start),
                [aggregate] => (group_keys(group), counts(aggregate)?, aggregate.span.start),
                _ => return None,
            },
            [aggregate] => (None, counts(aggregate)?, aggregate.span.start),
            _ => return None,
        };
        let mut groups_outcomes = false;
        if let Some(keys) = keys {
            let mut trial = self.nested(self.text);
            for key in keys {
                trial
                    .sql_expression_with(&key.expression, at, &mut |compiler, name, at| {
                        groups_outcomes |= name == "outcome";
                        count_field(compiler, name, at)
                    })
                    .ok()?;
            }
        }
        Some(CallCount {
            sessions,
            tools,
            window,
            failures: !errors.is_empty(),
            groups_outcomes,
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
        if !counting.sessions.is_empty() {
            conditions.push(self.lower_conjuncts(
                &counting.sessions,
                &shown,
                LoweringContext::plain(false),
            )?);
        }
        let call = RowContext::plain(Unit::ToolCalls);
        let lower = |compiler: &mut Self, filters: &[&Filter]| {
            if filters.is_empty() {
                Ok("1".to_owned())
            } else {
                compiler.lower_conjuncts(filters, &call, LoweringContext::plain(false))
            }
        };
        let tool = lower(self, &counting.tools)?;
        let time = lower(self, &counting.window)?;
        // A session's count proves that it never used the tool, and its last
        // message that it ended before the period. In the others, check the
        // call and its result message: the start alone cannot tell whether a
        // call overlaps the window. `until` seeks each session's calls by it.
        let since = counting
            .window
            .iter()
            .filter_map(|filter| match filter {
                Filter::Field(FieldTest {
                    field: FieldId::ToolCallsSince,
                    test: Test::Time(TimeTest::Within(at)),
                    ..
                }) => Some(crate::query::time::ceil_ms(self.resolved(at).start())),
                _ => None,
            })
            .max();
        let ended = since.map_or("0".to_owned(), |since| {
            format!(
                "({} AND coalesce(CASE WHEN {s}.last_active_until IS NOT NULL
                     THEN {s}.last_active_until <= {since}
                     WHEN {s}.last_active_precision = 'instant' THEN {s}.last_active_at < {since} END, 0))",
                crate::session_sql::current(s, "inputs")
            )
        });
        let (coverage, totals, individual) = if counting.window.is_empty() {
            (
                String::new(),
                "SELECT * FROM matching UNION ALL",
                "NOT s.ready",
            )
        } else {
            // Call starts are message times. An answered call, however, tests
            // the result message for `since`, even if it is off the active
            // path. In that case own_span alone cannot cover all the clocks.
            // Probe once per matching session, not per tool or per call.
            let mut proof = vec![crate::session_sql::current("k", "values")];
            if let Some(start) = since {
                proof.push(format!("json_extract(b.value,'$[0]') >= {start}"));
                proof.push(crate::session_sql::unmarked("k.pk"));
            }
            for filter in &counting.window {
                if let Filter::Field(FieldTest {
                    field: FieldId::ToolCallsUntil,
                    test: Test::Time(TimeTest::Within(at)),
                    ..
                }) = filter
                {
                    let end = crate::query::time::ceil_ms(self.resolved(at).until_bound());
                    proof.push(format!("json_extract(b.value,'$[1]') < {end}"));
                }
            }
            (
                format!(
                    "covered AS MATERIALIZED (
                    SELECT k.pk FROM (SELECT DISTINCT _session AS pk FROM matching) k
                    CROSS JOIN session_field_count b ON b.session_pk=k.pk AND b.field='own_span'
                    WHERE {}
                ),",
                    and_all(&proof)
                ),
                "SELECT * FROM matching WHERE _session IN (SELECT pk FROM covered) UNION ALL",
                "NOT s.ready OR s._session IN (SELECT _session FROM matching EXCEPT SELECT pk FROM covered)",
            )
        };
        let restrict = if counting.failures {
            " WHERE outcome='error'"
        } else {
            ""
        };
        // A live call changes unknown to pending. Neither is an error, and
        // both count once toward the tool. Only outcome keys need that split.
        // A hook opening a call also sets last_at in the same live fold.
        // Seek that ID once per live session. Duplicate IDs make the whole
        // session ineligible, without multiplying its rows in the fallback.
        let (pending, closed, live, outcome) = if counting.groups_outcomes {
            let aliases = fields::Aliases::plain();
            (
                format!(
                    "pending AS MATERIALIZED (
                    SELECT s.pk FROM session s CROSS JOIN tool_call t ON t.session_pk=s.pk
                    WHERE s.live_last_at IS NOT NULL AND {}
                ),",
                    aliases.expand(fields::OPEN_CALL)
                ),
                format!(" AND {s}.pk NOT IN (SELECT pk FROM pending)"),
                "CROSS JOIN session live ON live.pk=s._session",
                fields::Aliases {
                    s: "live".into(),
                    ..aliases
                }
                .expand(fields::CALL_OUTCOME_VALUE),
            )
        } else {
            (
                String::new(),
                String::new(),
                "",
                "nullif(t.outcome,'unknown')".into(),
            )
        };
        let sql = format!(
            "WITH {pending} shown AS MATERIALIZED (
                SELECT {s}.pk AS _session, {s}.tool_counts AS counts,
                       ({current}{closed}) AS ready,
                       {ended} AS ended
                FROM session {s} WHERE {where_shown}
             ), matching AS (
                SELECT * FROM (
                SELECT s._session, json_extract(entry.value,'$[0]') AS tool,
                       nullif(json_extract(entry.value,'$[1]'),'unknown') AS outcome,
                       json_extract(entry.value,'$[2]') AS _count
                FROM shown s CROSS JOIN jsonb_each(s.counts) entry WHERE s.ready AND NOT s.ended
                ) t WHERE {tool}
             ), {coverage} calls AS (
                {totals}
                SELECT s._session, t.tool, {outcome} AS outcome, 1 AS _count
                FROM shown s {live} CROSS JOIN tool_call t ON t.session_pk=s._session
                CROSS JOIN block b ON b.pk=t.call_block_pk CROSS JOIN message m ON m.pk=b.message_pk
                WHERE ({individual}) AND {tool} AND {time} AND {own} AND {counted}
             ) SELECT * FROM calls{restrict}",
            current = crate::session_sql::current(s, "tool_counts"),
            where_shown = and_all(&conditions),
            counted = fields::counts_as_action("t"),
            own = fields::own_messages("m", None),
        );
        relation.rows = RowSql::Derived(sql);
        relation.count = None;
        relation.members = None;
        relation.columns = ["tool", "outcome"]
            .into_iter()
            .map(|name| {
                RelationColumn::native(
                    Column {
                        name: name.into(),
                        kind: ColKind::Text,
                        reference: None,
                    },
                    Unit::ToolCalls,
                    name,
                )
            })
            .collect();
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

/// The tool name, outcome or a field of the call's session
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
    if matches!(name, "tool" | "outcome") {
        return Ok((String::new(), ColKind::Text));
    }
    let Some(field) = session_field else {
        return Err(QueryError::Invalid {
            message: format!("{name} is not a tool name, outcome or session field"),
            position: at,
        });
    };
    let context = RowContext {
        unit: Unit::Sessions,
        a: compiler.fresh(),
    };
    compiler.expr(field, &context, at)
}
