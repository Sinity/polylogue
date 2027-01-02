//! Stages after the conditions: `| sort by`, `| group by` with its
//! aggregates and conditions on groups, and attached rows.

use super::*;

/// A session price and its unpriced responses feed several aggregate
/// columns. Read each once per input row, keeping only the scalar inputs
/// needed by the grouping. Cheaper aggregates can stay in a single scan.
pub(super) struct AggregateInputs<'a> {
    pub count: &'a str,
    pub projected: Option<Vec<String>>,
}

impl AggregateInputs<'_> {
    pub fn value(&mut self, sql: String) -> String {
        let Some(columns) = &mut self.projected else {
            return sql;
        };
        let index = columns.iter().position(|v| v == &sql).unwrap_or_else(|| {
            columns.push(sql);
            columns.len() - 1
        });
        format!("v{index}")
    }
}

impl<'a> Compiler<'a> {
    pub(super) fn note_field(&mut self, field: &str) {
        if field == "clustered_time" || field.ends_with(".clustered_time") {
            let note = format!(
                "clustered_time uses a {}-minute gap, extended across paired tools",
                polylogue_model::derived::CLUSTER_GAP_MS / 60_000
            );
            if !self.notes.contains(&note) {
                self.notes.push(note);
            }
        }
    }

    /// Finds the unit a field belongs to before its name becomes an alias.
    pub(super) fn field_reference(field: &str, scope: &RowContext) -> Option<ColumnReference> {
        let lower = field.to_ascii_lowercase();
        if lower == "session" && fields::has_session(scope.unit) {
            return polylogue_query::fields::column_reference(scope.unit, &lower);
        }
        if let Some((prefix, rest)) = lower.split_once('.')
            && let Some(rel) = units::spec(scope.unit).relation(prefix)
        {
            return match rel.via {
                Via::Same | Via::Session(_) => {
                    Self::field_reference(rest, &RowContext::plain(rel.target))
                }
                Via::Exists { .. } => None,
            };
        }
        fields::lookup(scope.unit, &lower)
            .or_else(|| {
                fields::has_session(scope.unit)
                    .then(|| fields::lookup(Unit::Sessions, &lower))
                    .flatten()
            })
            .filter(|id| fields::rule(*id).sql.is_some())
            .and_then(|id| id.declaration().column_reference())
    }

    /// The same typed selector supplies query lowering and unit facets.
    pub(super) fn expr(
        &mut self,
        field: &str,
        scope: &RowContext,
        at: usize,
    ) -> Result<(String, ColKind), QueryError> {
        query_language::depth::deeper(|| {
            self.note_field(field);
            expression::Expressions {
                text: self.text,
                now: self.opts.clock.now.as_millisecond(),
                asked: &self.bindings.asked,
                aliases: &mut self.aliases,
            }
            .expr(field, scope, at)
        })
    }

    pub(super) fn has_aggregate_evidence(unit: Unit, field: &str) -> bool {
        if unit.response_token_total(field) || unit.measures_response(field) {
            return true;
        }
        match unit {
            Unit::Sessions => {
                session_derivation(field).is_some() || matches!(field, "cost" | "tree_cost")
            }
            Unit::Turns | Unit::Orders => field == "cost",
            _ => false,
        }
    }

    fn aggregate_evidence(
        scope: &RowContext,
        function: &AggregateFunction,
        field: &str,
        argument: &str,
        expr: &str,
        rows: &mut AggregateInputs<'_>,
    ) -> Vec<(String, String, ColKind)> {
        let mut out = vec![];
        let flat_field = column_name(argument);
        if scope.unit == Unit::Sessions
            && let Some(name) = session_derivation(field)
        {
            out.push((
                format!("pending_{flat_field}"),
                format!(
                    "coalesce(sum(NOT ({})),0)",
                    rows.value(crate::session_sql::current(&scope.a.s, name))
                ),
                ColKind::Number,
            ));
        }
        if scope.unit == Unit::Sessions && matches!(field, "tool_time" | "tool_time_union") {
            out.push((
                format!("unmeasured_calls_{flat_field}"),
                format!(
                    "CASE WHEN count(*)=0 THEN 0 ELSE sum({}) END",
                    rows.value(crate::session_sql::span(&scope.a.s, "tool_untimed"))
                ),
                ColKind::Number,
            ));
        }
        // Partly priced rows contribute a lower bound, and the responses
        // without a price say by how much of the work. A tree cost is also
        // partial when a spawning call names an unstored child.
        if matches!(function, AggregateFunction::Sum | AggregateFunction::Avg) {
            let s = &scope.a.s;
            let (partial, responses) = match (scope.unit, field) {
                (Unit::Turns, field) if scope.unit.response_token_total(field) => {
                    (Some(format!("{}.missing_{field}", scope.a.row)), None)
                }
                (Unit::Sessions, field) if scope.unit.response_token_total(field) => {
                    let missing = rows.value(format!(
                        "EXISTS (SELECT 1 FROM message m WHERE m.session_pk={s}.pk AND {} AND m.{field} IS NULL)",
                        crate::session_sql::own_responses()
                    ));
                    (Some(missing), None)
                }
                (Unit::Turns, "cost") => (
                    Some(scope.a.expand("NOT {r}.cost_complete")),
                    Some(scope.a.expand("{r}.unpriced_responses")),
                ),
                (Unit::Orders, "cost") => (
                    Some(format!(
                        "NOT {}",
                        crate::query::orders::cost_complete(&scope.a)
                    )),
                    Some(crate::query::orders::unpriced_responses(&scope.a)),
                ),
                (Unit::Sessions, "cost") => {
                    let count = rows.value(crate::measure::unpriced_in(&format!("{s}.pk")));
                    (Some(format!("{count} > 0")), Some(count))
                }
                (Unit::Sessions, "tree_cost") => {
                    let tree = fields::spawn_tree(s);
                    let count = rows.value(crate::measure::unpriced_in(&tree));
                    let missing = rows.value(format!(
                        "EXISTS (SELECT 1 FROM session_link xl JOIN session xs ON xs.id = xl.parent_id \
                         WHERE xl.kind = 'spawn' AND NOT EXISTS (SELECT 1 FROM session xc WHERE xc.id = xl.child_id) AND xs.pk IN ({tree}))"
                    ));
                    (Some(format!("({count} > 0 OR {missing})")), Some(count))
                }
                (Unit::Messages, "cost") => (
                    None,
                    Some(format!(
                        "({} AND ({expr}) IS NULL)",
                        crate::session_sql::own_response(&scope.a.m)
                    )),
                ),
                _ => (None, None),
            };
            if let Some(partial) = partial {
                out.push((
                    format!("partial_{flat_field}"),
                    format!("count(CASE WHEN ({expr}) IS NOT NULL AND {partial} THEN 1 END)"),
                    ColKind::Number,
                ));
            }
            if let Some(responses) = responses {
                out.push((
                    format!("unpriced_{flat_field}"),
                    format!("coalesce(sum({responses}),0)"),
                    ColKind::Number,
                ));
            }
        }
        out
    }

    /// One aggregate's columns: its value, then what qualifies it.
    /// `rows.count` counts the rows entering the grouping, and `only` is the
    /// condition a row meets to enter this aggregate, when some do not.
    pub(super) fn agg_with<F>(
        &mut self,
        f: &Aggregate,
        at: usize,
        field: &mut F,
        evidence: Option<(&RowContext, &str)>,
        rows: &mut AggregateInputs<'_>,
        only: Option<&str>,
    ) -> Result<Vec<(String, String, ColKind)>, QueryError>
    where
        F: FnMut(&mut Self, &str, usize) -> Result<(String, ColKind), QueryError>,
    {
        let col = f.column();
        if !f.function.arguments().contains(&f.arguments.len()) {
            return Err(QueryError::Invalid {
                message: format!(
                    "{} received the wrong number of arguments",
                    f.function.name()
                ),
                position: at,
            });
        }
        if f.arguments.is_empty() {
            return Ok(vec![(col, rows.count.into(), ColKind::Number)]);
        }
        let inputs = f
            .arguments
            .iter()
            .map(|argument| {
                let (sql, kind) = self.sql_expression_with(argument, at, field)?;
                Ok((rows.value(sql), kind))
            })
            .collect::<Result<Vec<_>, QueryError>>()?;
        let (expr, kind) = &inputs[0];
        let kind = *kind;
        if !matches!(
            f.function,
            AggregateFunction::Count
                | AggregateFunction::CountDistinct
                | AggregateFunction::Histogram
        ) {
            for ((_, kind), argument) in inputs.iter().zip(&f.arguments) {
                scalar(*kind, &argument.column(), at)?;
            }
        }
        let only = only.map_or_else(String::new, |rows| format!(" FILTER (WHERE {rows})"));
        let value = |sql: String, kind| Self::display_value(&sql, kind);
        let (sql, result_kind) = match &f.function {
            AggregateFunction::Count => (format!("count({expr}){only}"), ColKind::Number),
            AggregateFunction::CountDistinct => {
                (format!("count(DISTINCT {expr}){only}"), ColKind::Number)
            }
            AggregateFunction::Sum if kind == ColKind::Money => {
                (format!("pl_money_sum({expr}){only}"), kind)
            }
            // A sum over no rows is 0; a sum whose members are all unknown
            // stays unknown and the unknown count says so.
            AggregateFunction::Sum => (
                value(
                    format!(
                        "CASE WHEN count(*){only} = 0 THEN 0 ELSE pl_finite_aggregate(sum({expr}){only}, count({expr}){only}) END"
                    ),
                    kind,
                ),
                kind,
            ),
            // An average amount is integer nano-USD, rounded once.
            AggregateFunction::Avg if kind == ColKind::Money => {
                (format!("pl_money_avg({expr}){only}"), kind)
            }
            AggregateFunction::Avg => (
                value(
                    format!("pl_finite_aggregate(avg({expr}){only}, count({expr}){only})"),
                    kind,
                ),
                kind,
            ),
            AggregateFunction::Min => (value(format!("min({expr}){only}"), kind), kind),
            AggregateFunction::Max => (value(format!("max({expr}){only}"), kind), kind),
            // The percentile aggregate ranks floats; an amount comes back as
            // integer nano-USD.
            // Amounts rank as integers, so every nano-USD stays exact.
            AggregateFunction::Percentile(p) if kind == ColKind::Money => {
                (format!("pl_integer_percentile({expr}, {p}){only}"), kind)
            }
            AggregateFunction::Percentile(p) => (
                value(format!("pl_percentile({expr}, {p}){only}"), kind),
                kind,
            ),
            AggregateFunction::Covered => {
                let (end, end_kind) = &inputs[1];
                let duration = |kind| matches!(kind, ColKind::Duration | ColKind::DurationSeconds);
                if *end_kind != kind && !(duration(*end_kind) && duration(kind)) {
                    return Err(QueryError::Invalid {
                        message: "covered endpoints require the same dimension".into(),
                        position: at,
                    });
                }
                let result_kind = if kind == ColKind::Time {
                    ColKind::Duration
                } else {
                    kind
                };
                (
                    value(format!("pl_union_length({expr}, {end}){only}"), result_kind),
                    result_kind,
                )
            }
            AggregateFunction::Correlation => (
                format!("pl_correlation({expr}, {}){only}", inputs[1].0),
                ColKind::Number,
            ),
            // Its operand is a condition, not an argument: the relation
            // compiles it to its own columns.
            AggregateFunction::Share(_) => {
                return Err(not_built("a share outside an aggregate stage"));
            }
            AggregateFunction::Histogram => (
                format!("pl_histogram({expr}, '{}'){only}", column_kind_name(kind)),
                ColKind::Json,
            ),
        };
        let mut out = vec![(col, sql, result_kind)];
        for (argument, (sql, _)) in f.arguments.iter().zip(&inputs) {
            if let Expression::Field { .. } = argument {
                let name = format!("unknown_{}", argument.column());
                if !out.iter().skip(1).any(|(prior, _, _)| prior == &name) {
                    out.push((
                        name,
                        format!("count(*){only} - count({sql}){only}"),
                        ColKind::Number,
                    ));
                }
            }
        }
        if let Some((scope, native)) = evidence
            && let Expression::Field { name } = &f.arguments[0]
        {
            out.extend(Self::aggregate_evidence(
                scope,
                &f.function,
                native,
                name,
                expr,
                rows,
            ));
        }
        Ok(out)
    }

    /// Rows attached to each of a page's rows, compiled as their own
    /// statement with their own parameters.
    pub(super) fn attach(
        &mut self,
        child: &polylogue_query::selection::AttachClause,
        parent: &RowContext,
        measured: bool,
    ) -> Result<AttachedRowsPlan, QueryError> {
        let mut compiler = self.nested(self.text);
        compiler.aliases = self.aliases;
        let attach = compiler.attached(child, parent, measured);
        self.aliases = compiler.aliases;
        self.absorb(compiler);
        attach
    }

    fn attached(
        &mut self,
        child: &polylogue_query::selection::AttachClause,
        parent: &RowContext,
        measured: bool,
    ) -> Result<AttachedRowsPlan, QueryError> {
        let span = child.span;
        let child = child.rows.as_ref().map_err(Clone::clone)?;
        let unit = child.unit;
        let sc = RowContext::plain(unit);
        let defaults = child.defaults.get(measured);
        let mut w = self.defaults(&sc, defaults);
        for filter in &child.filters {
            w.push(self.lower(filter, &sc, LoweringContext::plain(measured))?);
        }
        let mut select = vec![];
        let mut columns = vec![];
        for f in &child.fields {
            let lower = f.to_ascii_lowercase();
            let (expr, kind) = if unit == Unit::Messages && lower == "text" {
                (
                    format!(
                        "(SELECT group_concat(pl_text_at(pl_group_body(xg.body,xg.at,xg.length), tx.start, tx.length), char(10)) FROM (SELECT xb.text_id FROM block xb WHERE xb.message_pk = {}.pk AND xb.kind = 'text' ORDER BY xb.position) xbs JOIN text tx ON tx.id = xbs.text_id JOIN content_group xg ON xg.id = tx.group_id)",
                        sc.a.m
                    ),
                    ColKind::Text,
                )
            } else {
                self.expr(f, &sc, span.start)?
            };
            select.push(format!("{expr} AS {}", column_name(f)));
            columns.push(Column {
                name: column_name(f),
                kind,
                reference: Self::field_reference(f, &sc),
            });
        }
        let incoming = parent.unit == Unit::Annotations && unit == Unit::Links;
        if !incoming {
            let session = if parent.unit == Unit::Sessions {
                Ok("_parents.value".to_owned())
            } else {
                Err(not_built(&format!(
                    "attaching {} to {}",
                    unit.name(),
                    parent.unit.name()
                )))
            };
            w.push(self.under_parent(parent.unit, &sc, "_parents.value", session)?);
        }
        self.sessions_within_bounds(&sc, defaults, &mut w, true);
        let (first, last) = (child.first, child.last);
        // `[first:n]` keeps each parent's first n children and `[last:n]` the
        // last n of those.
        let kept = match (first, last) {
            (None, None) => "1".to_owned(),
            (Some(first), None) => format!("_ordinal <= {first}"),
            (None, Some(last)) => format!("_ordinal > _sibling_count - {last}"),
            (Some(first), Some(last)) => {
                format!("_ordinal <= {first} AND _ordinal > min(_sibling_count, {first}) - {last}")
            }
        };
        let order = order_terms(&self.default_order(&sc, None));
        let n = self.parameter_count() + 1;
        if child.fields.is_empty() {
            // No field list attaches the unit's own columns.
            let (_, own) = row_columns(unit, &sc.a, self.opts.clock.now.as_millisecond());
            for row in own {
                select.push(format!("{} AS {}", row.sql, column_sql(&row.column.name)));
                columns.push(row.column);
            }
        }
        let select = select.join(", ");
        let shown = columns
            .iter()
            .map(|column| column_sql(&column.name))
            .collect::<Vec<_>>()
            .join(", ");
        let from = if incoming {
            let revisions = crate::annotations::sql::revisions(parent.a.as_of);
            // Follow only replacement edges from the exact selected revision.
            // UNION visits a revision once per hit, even across a diamond or cycle.
            self.ctes.push(format!(
                "_revisions(value,ref) AS (
                   SELECT p.value,pl_reference('annotation',a.root,a.id)
                   FROM json_each(?{n}) p CROSS JOIN authored.annotation a ON a.rowid=p.value
                   UNION
                   SELECT v.value,pl_reference('annotation',a.root,a.id)
                   FROM _revisions v CROSS JOIN authored.annotation_link l ON l.ref=v.ref AND l.role='revises'
                   CROSS JOIN authored.annotation a ON a.id=l.annotation
                   JOIN {revisions} h ON h.kind='annotation' AND h.id=a.id AND h.state<>'withdrawn'
                 )"
            ));
            // Keep each current writer's actual target, not the original hit
            // substituted for an intermediate revision.
            sc.a.expand(&format!(
                "_revisions _parents CROSS JOIN authored.annotation_link {{r}} ON {{r}}.ref=_parents.ref
                   AND {{r}}.role IN ('revises','withdraws','corrects','challenges','qualifies','supports','replies_to')
                 CROSS JOIN authored.annotation {{r}}a ON {{r}}a.id={{r}}.annotation AND {{r}}a.kind<>'seen'
                 JOIN {revisions} {{r}}c ON {{r}}c.kind='annotation' AND {{r}}c.id={{r}}.annotation AND {{r}}c.state='current'"
            ))
        } else {
            format!(
                "json_each(?{n}) _parents CROSS JOIN {}",
                self.base_from(unit, &sc.a)
            )
        };
        let ctes = if self.ctes.is_empty() {
            String::new()
        } else {
            format!("WITH RECURSIVE {} ", self.ctes.join(", "))
        };
        let sql = format!(
            "{ctes}SELECT _parent, {shown} FROM (SELECT _parents.value AS _parent, {select}, \
             row_number() OVER (PARTITION BY _parents.value ORDER BY {order}) AS _ordinal, \
             count(*) OVER (PARTITION BY _parents.value) AS _sibling_count \
             FROM {from} WHERE {}) WHERE {kept} ORDER BY _parent, _ordinal",
            and_all(&w),
        );
        Ok(AttachedRowsPlan {
            name: unit.name().to_owned(),
            sql,
            params: self.params.take(),
            columns,
        })
    }
}

fn session_derivation(field: &str) -> Option<&'static str> {
    if let Some((_, column)) = crate::session_sql::COUNT_FIELDS
        .iter()
        .find(|(name, _)| *name == field)
    {
        Some(crate::session_sql::count_owner(column))
    } else if matches!(
        field,
        "wall_span"
            | "clustered_time"
            | "tool_time"
            | "tool_time_union"
            | "tool_untimed"
            | "ends_with"
            | "last_stop_reason"
            | "waiting_model"
            | "waiting_human"
    ) {
        Some("session_span")
    } else {
        None
    }
}

fn column_kind_name(kind: ColKind) -> &'static str {
    match kind {
        ColKind::Text => "text",
        ColKind::Ids | ColKind::Json => "json",
        ColKind::Number => "number",
        ColKind::Money => "money",
        ColKind::Time => "time",
        ColKind::Duration => "duration",
        ColKind::DurationSeconds => "duration_seconds",
        ColKind::Bool => "bool",
    }
}
