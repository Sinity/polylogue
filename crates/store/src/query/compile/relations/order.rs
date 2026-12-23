//! Order relations keep source times and full-scope positions across stages.
use super::*;

struct PairOrder {
    ctes: Vec<String>,
    predicate: String,
    distance: String,
    distance_key: String,
    coarse: String,
    outer_unknown: String,
}

pub(super) struct MatchColumns {
    columns: Vec<RelationColumn>,
    sources: Vec<RowSource>,
}

impl MatchColumns {
    pub(super) fn install(self, relation: &mut Relation) {
        relation
            .columns
            .retain(|column| !column.name.starts_with("match."));
        relation.columns.extend(self.columns);
        relation
            .sources
            .retain(|source| !source.prefix.starts_with("match."));
        relation.sources.extend(self.sources);
    }
}

impl Compiler<'_> {
    #[allow(
        clippy::too_many_arguments,
        reason = "Mirrors the fixed order-expression fields."
    )]
    pub(super) fn rel_order_pair(
        &mut self,
        outer: &Relation,
        outer_input: &str,
        mut inner: Relation,
        relation: OrderRelation,
        within: Option<&Distance>,
        point: TimePoint,
        scope: Option<&str>,
        pick: &MatchChoice,
        at: usize,
    ) -> Result<(String, String, MatchColumns), QueryError> {
        let pair = self.pair_order(outer, &inner, relation, within, point, scope, at)?;
        let index = self.slot();
        let chosen = self.slot();
        let unknown = self.slot();
        let matched = self.slot();
        let inner_name = self.slot();
        let outer_name = self.slot();
        let ctes = if pair.ctes.is_empty() {
            String::new()
        } else {
            format!("{}, ", pair.ctes.join(", "))
        };
        let matching_row_order = match pick {
            MatchChoice::Nearest => format!(
                "{}, {}, {}",
                pair.coarse,
                pair.distance_key,
                identity_sql(&inner, "i")
            ),
            MatchChoice::FirstBy { keys } => {
                if keys.is_empty() {
                    return Err(order_invalid("pick first by requires a sort key", at));
                }
                let mut terms = vec![];
                for key in keys {
                    let exact_distance = matches!(&key.expression,
                        Expression::Function { name, arguments } if name == "abs"
                            && matches!(arguments.as_slice(), [Expression::Field { name }] if name == "match.distance"));
                    let (sql, kind) = if exact_distance
                        && !matches!(within, Some(Distance::Steps { .. }))
                    {
                        (pair.distance_key.clone(), ColKind::Text)
                    } else {
                        self.sql_expression_with(&key.expression, at, &mut |compiler, name, at| {
                            match name {
                                "match.distance" => {
                                    Ok(if matches!(within, Some(Distance::Steps { .. })) {
                                        (pair.distance.clone(), ColKind::Number)
                                    } else {
                                        (
                                            format!("({}) * 1000.0", pair.distance),
                                            ColKind::DurationSeconds,
                                        )
                                    })
                                }
                                "match.coarse" => Ok((pair.coarse.clone(), ColKind::Bool)),
                                "match.id" => {
                                    inner.field_on(compiler, "id", at, "i").or_else(|_| {
                                        let columns = identity_columns(&inner);
                                        let identity =
                                            if matches!(inner.row_kind, RowKind::UnitRows { .. })
                                                && columns.len() == 1
                                            {
                                                format!("i.{}", column_sql(&columns[0]))
                                            } else {
                                                format!("json_array({})", identity_sql(&inner, "i"))
                                            };
                                        Ok((identity, ColKind::Text))
                                    })
                                }
                                _ => inner.field_on(compiler, name, at, "i"),
                            }
                        })?
                    };
                    scalar(kind, &key.expression.column(), at)?;
                    terms.push(format!("({sql}) IS NULL"));
                    terms.push(format!(
                        "({sql}){}",
                        if key.descending { " DESC" } else { "" }
                    ));
                }
                terms.push(identity_sql(&inner, "i"));
                terms.join(", ")
            }
        };
        let mut select_list = vec!["r.*".into()];
        let projected = self.project_match(
            &inner,
            &mut select_list,
            within.map(|_| {
                (
                    pair.distance.as_str(),
                    if matches!(within, Some(Distance::Steps { .. })) {
                        ColKind::Number
                    } else {
                        ColKind::DurationSeconds
                    },
                )
            }),
        );
        select_list.push(format!(
            "CASE WHEN i.{} IS NOT NULL THEN 1 WHEN r.{} THEN NULL ELSE 0 END AS {}",
            column_sql(&index),
            column_sql(&unknown),
            column_sql(&matched)
        ));
        let inner_input = self.input(&mut inner);
        let sql = format!(
            "WITH {ctes}{inner_name} AS MATERIALIZED (SELECT i.*, row_number() OVER (ORDER BY {}) AS {} FROM {inner_input} i), \
             {outer_name} AS MATERIALIZED (SELECT r.*, \
             (SELECT i.{} FROM {inner_name} i WHERE ({}) ORDER BY {matching_row_order} LIMIT 1) AS {}, \
             (({}) OR EXISTS (SELECT 1 FROM {inner_name} i WHERE ({}) IS NULL)) AS {} FROM {outer_input} r) \
             SELECT {} FROM {outer_name} r LEFT JOIN {inner_name} i ON i.{} = r.{} ORDER BY {}",
            qualified_order(&inner.order, "i"),
            column_sql(&index),
            column_sql(&index),
            pair.predicate,
            column_sql(&chosen),
            pair.outer_unknown,
            pair.predicate,
            column_sql(&unknown),
            select_list.join(", "),
            column_sql(&index),
            column_sql(&chosen),
            qualified_order(&outer.order, "r")
        );
        Ok((
            self.step(sql),
            format!("r.{}", column_sql(&matched)),
            projected,
        ))
    }

    pub(super) fn rel_join_pair(
        &mut self,
        outer: &mut Relation,
        mut inner: Relation,
        on: &JoinOn,
        at: usize,
    ) -> Result<(), QueryError> {
        let pair = match on {
            JoinOn::Order {
                relation,
                within,
                at: point,
                scope,
            } => self.pair_order(
                outer,
                &inner,
                *relation,
                within.as_ref(),
                *point,
                scope.as_deref(),
                at,
            )?,
            JoinOn::Key { left, right } => {
                let (left, _) = outer.field_on(self, left, at, "r")?;
                let (right, _) = inner.field_on(self, right, at, "i")?;
                PairOrder {
                    ctes: vec![],
                    predicate: format!("({left}) = ({right})"),
                    distance: "NULL".into(),
                    distance_key: "NULL".into(),
                    coarse: "(0 + 0)".into(),
                    outer_unknown: "0".into(),
                }
            }
        };
        let mut select_list = vec!["r.*".into()];
        let projected = self.project_match(
            &inner,
            &mut select_list,
            matches!(
                on,
                JoinOn::Order {
                    within: Some(_),
                    ..
                }
            )
            .then_some((
                pair.distance.as_str(),
                if matches!(
                    on,
                    JoinOn::Order {
                        within: Some(Distance::Steps { .. }),
                        ..
                    }
                ) {
                    ColKind::Number
                } else {
                    ColKind::DurationSeconds
                },
            )),
        );
        let mut identity = identity_columns(outer);
        for key in identity_columns(&inner) {
            let slot = self.slot();
            select_list.push(format!("i.{} AS {}", column_sql(&key), column_sql(&slot)));
            identity.push(slot);
        }
        if matches!(on, JoinOn::Order { .. }) {
            for value in [&pair.coarse, &pair.distance_key] {
                let slot = self.slot();
                select_list.push(format!("{value} AS {}", column_sql(&slot)));
                outer.order.push(OrderKey::ascending(&slot));
            }
        }
        for key in identity_columns(&inner) {
            let slot = self.slot();
            select_list.push(format!("i.{} AS {}", column_sql(&key), column_sql(&slot)));
            outer.order.push(OrderKey::ascending(&slot));
        }
        let ctes = if pair.ctes.is_empty() {
            String::new()
        } else {
            format!("WITH {} ", pair.ctes.join(", "))
        };
        let inner_input = self.input(&mut inner);
        let outer_input = self.input(outer);
        let sql = format!(
            "{ctes}SELECT {} FROM {outer_input} r JOIN {inner_input} i ON ({}) ORDER BY {}",
            select_list.join(", "),
            pair.predicate,
            relation_order(&outer.order)
        );
        self.set_rows(outer, sql);
        projected.install(outer);
        outer.row_kind = RowKind::Distinct { columns: identity };
        outer.count = None;
        outer.members = None;
        Ok(())
    }

    fn project_match(
        &mut self,
        inner: &Relation,
        select_list: &mut Vec<String>,
        distance: Option<(&str, ColKind)>,
    ) -> MatchColumns {
        let sources: Vec<_> = inner
            .sources
            .iter()
            .map(|source| {
                let slot = self.slot();
                select_list.push(format!(
                    "i.{} AS {}",
                    column_sql(&source.key),
                    column_sql(&slot)
                ));
                RowSource {
                    prefix: format!("match.{}", source.prefix),
                    unit: source.unit,
                    key: slot,
                }
            })
            .collect();
        let mut columns: Vec<_> = inner
            .columns
            .iter()
            .map(|column| {
                let slot = self.slot();
                select_list.push(format!(
                    "i.{} AS {}",
                    column_sql(&column.slot),
                    column_sql(&slot)
                ));
                let mut output = column.clone();
                output.declaration.name = format!("match.{}", column.name);
                output.slot = slot;
                output.native_value = false;
                if let Some(evidence) = &mut output.evidence {
                    evidence.source = match inner
                        .sources
                        .iter()
                        .position(|source| *source == evidence.source)
                    {
                        Some(index) => sources[index].clone(),
                        None => {
                            let slot = self.slot();
                            select_list.push(format!(
                                "i.{} AS {}",
                                column_sql(&evidence.source.key),
                                column_sql(&slot)
                            ));
                            RowSource {
                                prefix: format!("match.{}", evidence.source.prefix),
                                unit: evidence.source.unit,
                                key: slot,
                            }
                        }
                    };
                }
                output
            })
            .collect();
        if let Some((distance, kind)) = distance {
            let slot = self.slot();
            select_list.push(format!("{distance} AS {}", column_sql(&slot)));
            let name = "match.distance";
            columns.retain(|column| column.name != name);
            columns.push(RelationColumn::new(
                Column {
                    name: name.into(),
                    kind,
                    reference: None,
                },
                slot,
            ));
        }
        MatchColumns { columns, sources }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Mirrors order inputs shared by predicates and joins."
    )]
    fn pair_order(
        &mut self,
        outer: &Relation,
        inner: &Relation,
        relation: OrderRelation,
        within: Option<&Distance>,
        point: TimePoint,
        scope: Option<&str>,
        at: usize,
    ) -> Result<PairOrder, QueryError> {
        if let Some(Distance::Steps { count }) = within {
            let timeline = self.fresh().row;
            let mut ctes = vec![];
            let left = self.order_position(outer, "r", scope, at, &timeline, &mut ctes)?;
            let right = self.order_position(inner, "i", scope, at, &timeline, &mut ctes)?;
            let distance = format!("(({}) - ({}))", right.1, left.1);
            let direction = match relation {
                OrderRelation::Before => format!("{distance} > 0"),
                OrderRelation::After => format!("{distance} < 0"),
                _ => "1".into(),
            };
            let limit = self.bind(Param::Text(count.to_string()));
            return Ok(PairOrder {
                ctes,
                predicate: format!(
                    "CASE WHEN ({}) IS NULL THEN NULL WHEN ({}) IS NULL THEN NULL ELSE (({}) = ({}) AND ({distance}) != 0 AND abs({distance}) <= CAST({limit} AS REAL) AND ({direction})) END",
                    left.1, right.1, left.0, right.0
                ),
                distance_key: format!("abs({distance})"),
                distance,
                coarse: "(0 + 0)".into(),
                outer_unknown: format!("({}) IS NULL", left.1),
            });
        }
        if outer.sources.is_empty() || inner.sources.is_empty() {
            return Err(QueryError::Unavailable {
                reason: "source time accuracy was not kept for this relation".into(),
            });
        }
        let (left, left_storage) = self.message_order_time(outer, "r")?;
        let (right, right_storage) = self.message_order_time(inner, "i")?;
        let within = match within {
            Some(Distance::Time { duration }) => {
                let text = duration
                    .text()
                    .ok_or_else(|| order_invalid("order window requires a fixed duration", at))?;
                let nanos = text
                    .strip_suffix("ns")
                    .and_then(|n| n.parse::<u128>().ok())
                    .or_else(|| {
                        query_language::time::duration(text)
                            .and_then(|v| v.as_nanos().try_into().ok())
                    })
                    .ok_or_else(|| order_invalid("order window requires a fixed duration", at))?;
                self.bind(Param::Text(nanos.to_string()))
            }
            _ => "NULL".into(),
        };
        let point = match point {
            TimePoint::When => "when",
            TimePoint::Start => "start",
            TimePoint::End => "end",
            TimePoint::MatchWhen
                if !matches!(relation, OrderRelation::During | OrderRelation::Containing) =>
            {
                "match.when"
            }
            TimePoint::MatchWhen | TimePoint::MatchStart | TimePoint::MatchEnd => {
                return Err(not_built(
                    "matched span endpoints require a source with a declared span; Polylogue rows record occurrence times only",
                ));
            }
        };
        Ok(PairOrder {
            ctes: vec![],
            predicate: format!(
                "pl_time_order({left}, '{left_storage}', {right}, '{right_storage}', '{}', {within}, '{point}')",
                relation.name()
            ),
            distance: format!(
                "pl_time_distance({left}, '{left_storage}', {right}, '{right_storage}', '{point}')"
            ),
            distance_key: format!(
                "pl_time_distance_key({left}, '{left_storage}', {right}, '{right_storage}', '{point}')"
            ),
            coarse: format!(
                "NOT (pl_time_is_instant({left}, '{left_storage}') AND pl_time_is_instant({right}, '{right_storage}'))"
            ),
            outer_unknown: format!(
                "pl_time_order({left}, '{left_storage}', {left}, '{left_storage}', 'near', NULL, 'when') IS NULL"
            ),
        })
    }

    fn message_order_time(
        &mut self,
        relation: &Relation,
        alias: &str,
    ) -> Result<(String, &'static str), QueryError> {
        let Some(source) = relation
            .sources
            .iter()
            .find(|source| source.prefix.is_empty())
        else {
            return Err(QueryError::Unavailable {
                reason: "source times were not kept for this relation".into(),
            });
        };
        let context = RowContext {
            unit: source.unit,
            a: self.fresh(),
        };
        let unordered = || QueryError::Unavailable {
            reason: format!(
                "{} rows have no stored time to order by",
                source.unit.name()
            ),
        };
        let field = polylogue_query::units::spec(source.unit)
            .main_time
            .ok_or_else(unordered)?;
        let time = fields::stored_time(source.unit, field, &context.a).ok_or_else(unordered)?;
        let key = context.a.expand(units::spec(source.unit).key);
        Ok((
            format!(
                "(SELECT {} FROM {} WHERE {key} = {alias}.{})",
                time.bytes,
                self.base_from(source.unit, &context.a),
                column_sql(&source.key)
            ),
            time.storage.as_str(),
        ))
    }

    fn order_position(
        &mut self,
        relation: &Relation,
        alias: &str,
        scope: Option<&str>,
        at: usize,
        timeline: &str,
        ctes: &mut Vec<String>,
    ) -> Result<(String, String), QueryError> {
        let Some(source) = relation
            .sources
            .iter()
            .find(|source| source.prefix.is_empty())
        else {
            return Err(QueryError::Unavailable {
                reason: "full-scope step positions were not kept for this relation".into(),
            });
        };
        if scope.is_some_and(|name| name != "session_tool_calls") {
            return Err(order_invalid("tool calls step in session_tool_calls", at));
        }
        let a = self.fresh();
        let spec = units::spec(source.unit);
        let (terms, included) = match source.unit {
            Unit::ToolCalls => (
                format!("{}.session_order, {}.id, {}.position", a.m, a.m, a.cb),
                format!(
                    "{} AND {}",
                    fields::own_messages(&a.m, None),
                    fields::counts_as_action(&a.t)
                ),
            ),
            _ => return Err(order_invalid("unit has no step order of its own", at)),
        };
        let session = child_session_column(source.unit, &a);
        let key = a.expand(spec.key);
        let rows = format!(
            "SELECT {key} AS timeline_key, {session} AS parent, row_number() OVER (PARTITION BY {session} ORDER BY {terms}) AS position FROM {} WHERE {included}",
            self.base_from(source.unit, &a)
        );
        if ctes.is_empty() {
            ctes.push(format!("{timeline} AS MATERIALIZED ({rows})"));
        }
        let selected = format!(
            "FROM {timeline} timeline WHERE timeline.timeline_key = {alias}.{}",
            column_sql(&source.key)
        );
        Ok((
            format!("(SELECT parent {selected})"),
            format!("(SELECT position {selected})"),
        ))
    }
}

fn order_invalid(message: &str, position: usize) -> QueryError {
    QueryError::Invalid {
        message: message.into(),
        position,
    }
}
fn identity_columns(relation: &Relation) -> Vec<String> {
    match &relation.row_kind {
        RowKind::UnitRows { columns, .. }
        | RowKind::Group { columns }
        | RowKind::Distinct { columns }
            if !columns.is_empty() =>
        {
            columns.clone()
        }
        _ => vec!["_pk".into()],
    }
}
fn identity_sql(relation: &Relation, alias: &str) -> String {
    identity_columns(relation)
        .iter()
        .map(|key| format!("{alias}.{}", column_sql(key)))
        .collect::<Vec<_>>()
        .join(", ")
}
fn qualified_order(order: &[OrderKey], alias: &str) -> String {
    if order.is_empty() {
        "1".into()
    } else {
        order
            .iter()
            .map(|key| {
                format!(
                    "{alias}.{}{}",
                    column_sql(&key.column),
                    if key.descending { " DESC" } else { "" }
                )
            })
            .collect::<Vec<_>>()
            .join(", ")
    }
}
