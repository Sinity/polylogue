//! Side-by-side recorded fields, with unknown and varying values kept visible.
use super::Selection;
use crate::query::fields::{
    self, Aliases, Expr,
    FieldId::{self, *},
};
use crate::session_sql;
use crate::{Reader, Result, SqlValue};
use rusqlite::types::Value as Sql;
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;

const FIELDS: &[FieldId] = &[
    SessionsOrigin,
    SessionsMessages,
    SessionsHumanPrompts,
    SessionsHumanCommands,
    SessionsWords,
    SessionsHumanWords,
    SessionsModelWords,
    SessionsThinkingMessages,
    SessionsCompactions,
    SessionsToolCalls,
    SessionsErrors,
    SessionsWallSpan,
    SessionsClusteredTime,
    SessionsToolTime,
    SessionsToolTimeUnion,
    SessionsToolUntimed,
    SessionsEndsWith,
    SessionsLastStopReason,
    SessionsWaitingModel,
    SessionsWaitingHuman,
    SessionsCost,
];

fn name(id: FieldId) -> &'static str {
    if id == SessionsCost {
        "cost_nusd"
    } else {
        id.declaration().name
    }
}

const DEFAULT_FIELDS: &str = "origin,messages,human_prompts,words,tool_calls,errors,wall_span,clustered_time,tool_time,tool_untimed,ends_with";

#[derive(schemars::JsonSchema, Debug, Serialize)]
pub struct ComparedSession {
    pub session: String,
    pub values: BTreeMap<String, Value>,
    pub pending: bool,
}

#[derive(schemars::JsonSchema, Debug, Serialize)]
pub struct Comparison {
    pub sessions: Vec<ComparedSession>,
    pub varies: Vec<String>,
    pub unknown: BTreeMap<String, u64>,
    pub pending: u64,
    pub parameters: &'static [polylogue_model::derived::Parameter],
}

fn fields(options: &str) -> Result<Vec<FieldId>> {
    let names = if options.is_empty() {
        DEFAULT_FIELDS
    } else {
        options
    };
    let mut fields = Vec::new();
    for field in names.split(',').map(str::trim) {
        let Some(id) = FIELDS.iter().copied().find(|&id| name(id) == field) else {
            return Err(polylogue_model::Reason::UnknownChoice {
                field: "contrast".into(),
                value: field.into(),
                known: FIELDS.iter().copied().map(name).collect(),
            }
            .into());
        };
        if !fields.contains(&id) {
            fields.push(id);
        }
    }
    Ok(fields)
}

/// A single pending session can supply a missing fold once. Both SQL
/// consumers see the very same scalar bindings and currentness predicates.
pub fn compare(
    reader: &Reader<'_>,
    selection: &Selection<'_>,
    options: &str,
) -> Result<Comparison> {
    let fields = fields(options)?;
    let conn = reader.conn()?;
    let (condition, mut params) = selection.member_condition("s.pk")?;
    let (page, mut page_params) = selection.session_page()?;
    let single = selection.single(reader)?;
    let declared = |id| {
        fields::rule(id)
            .sql
            .expect("a comparison field has an expression")
    };
    let projection = fields.iter().copied().map(declared).collect::<Vec<_>>();
    let mut pending = vec![];
    let mut behind = |group, needed| -> Result<Option<i64>> {
        if needed {
            if let Some(pk) = single {
                if !crate::summary::is_current(conn, group, pk)? {
                    return Ok(Some(pk));
                }
            } else {
                pending.push(format!("NOT {}", session_sql::current("s", group)));
            }
        }
        Ok(None)
    };
    let mut stale_counts = None;
    for owner in ["counts", "tool_counts"] {
        let needed = projection
            .iter()
            .any(|e| matches!(e, Expr::Count(column) if session_sql::count_owner(column)==owner));
        stale_counts = stale_counts.or(behind(owner, needed)?);
    }
    let counts = stale_counts
        .map(|pk| crate::summary::counts::read(conn, pk, false))
        .transpose()?
        .map(serde_json::to_value)
        .transpose()?;
    let timing = behind(
        "session_span",
        projection
            .iter()
            .any(|e| matches!(e, Expr::Span(_) | Expr::Waiting(_))),
    )?
    .map(|pk| super::time::compute(conn, pk, polylogue_model::derived::CLUSTER_GAP_MS))
    .transpose()?;
    let span = timing
        .as_ref()
        .map(|(span, _)| serde_json::to_value(span))
        .transpose()?;
    let mut columns = vec![];
    let mut aggregates = vec![];
    for (&id, expr) in fields.iter().zip(projection) {
        let field = name(id);
        let live = match expr {
            Expr::Count(_) => counts.as_ref().map(|c| c[field].clone()),
            Expr::Span(column) => span.as_ref().map(|s| s[column].clone()),
            Expr::Waiting(party) => timing.as_ref().map(|(_, parties)| {
                parties
                    .iter()
                    .find(|p| p.party.as_str() == party && p.key.is_empty())
                    .map_or(Value::Null, |p| Value::from(p.ms))
            }),
            _ => None,
        };
        let sql = if let Some(value) = live {
            let value = match value {
                Value::Null => SqlValue::Null,
                Value::String(s) => SqlValue::Text(s),
                n => SqlValue::Int(n.as_i64().expect("numeric session summary")),
            };
            page_params.to_mut().push(value.clone());
            params.to_mut().push(value);
            format!("?{}", params.len())
        } else if let Expr::Count(column) = expr {
            session_sql::current_count("s", column)
        } else {
            expr.render(&Aliases::plain(), 0)
        };
        columns.push(format!("({sql}) COLLATE BINARY AS {field}"));
        aggregates.push(format!(
            "min({field}) IS NOT max({field}) OR (count({field})>0 AND count({field})<count(*)), count(*)-count({field})"
        ));
    }
    if pending.is_empty() {
        pending.push("0".to_owned());
    }
    columns.push(format!("({}) AS pending", pending.join(" OR ")));
    let projection = columns.join(",");
    // Materialize once before reducing: otherwise SQLite may evaluate
    // correlated counts and costs again for every aggregate.
    let (varies, unknown, pending) = conn.query_row(
        &format!(
            "WITH compared AS MATERIALIZED (SELECT {projection} FROM session s WHERE {condition})
            SELECT {},coalesce(sum(pending),0) FROM compared",
            aggregates.join(",")
        ),
        rusqlite::params_from_iter(params.iter()),
        |row| {
            let mut varies = vec![];
            let mut unknown = BTreeMap::new();
            for (i, &id) in fields.iter().enumerate() {
                if row.get::<_, bool>(i * 2)? {
                    varies.push(name(id).to_owned());
                }
                unknown.insert(name(id).to_owned(), row.get::<_, u64>(i * 2 + 1)?);
            }
            Ok((varies, unknown, row.get::<_, u64>(fields.len() * 2)?))
        },
    )?;
    let sessions = conn
        .prepare(&format!("SELECT s.id,{projection} {page}"))?
        .query_map(rusqlite::params_from_iter(page_params.iter()), |row| {
            let mut values = BTreeMap::new();
            for (i, &id) in fields.iter().enumerate() {
                let value = match row.get::<_, Sql>(i + 1)? {
                    Sql::Integer(n) => Value::from(n),
                    Sql::Text(s) => Value::from(s),
                    Sql::Null => Value::Null,
                    _ => unreachable!("session comparisons return only text and integers"),
                };
                values.insert(name(id).to_owned(), value);
            }
            Ok(ComparedSession {
                session: row.get(0)?,
                values,
                pending: row.get(fields.len() + 1)?,
            })
        })?
        .collect::<rusqlite::Result<_>>()?;
    Ok(Comparison {
        sessions,
        varies,
        unknown,
        pending,
        parameters: polylogue_model::derived::TIME_PARAMETERS,
    })
}

#[cfg(test)]
mod tests;
