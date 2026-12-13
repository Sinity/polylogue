//! Measurement reads: tokens by kind, cost, subscription quota, and the
//! measures over sessions and tool calls. Each runs at read time over the
//! sessions a query selects; facts that depend only on one session's rows
//! come from derivations (`session_span`, message cost). Every figure says
//! how many items it could not count; unknown is never shown as zero.
//! Hidden sessions stay in every figure: hiding changes what is listed, not
//! what was used.

/// The row grain transferred by a paged measure.
#[derive(Clone, Copy)]
pub enum Paging {
    Sessions,
    Facets,
    /// The responses `usage` counts, in time order.
    Responses,
}

pub mod comparison;
pub mod daily;
pub mod facets;
pub mod outlook;
pub mod quota;
mod reports;
pub mod survival;
pub mod time;
pub mod tool_calls;
mod usage;
use crate::StoreError;
use crate::query::fields::STRUCTURAL_KINDS;
use crate::query::{OrderKey, PageColumns, Param, Program, Statements};
use rusqlite::types::Value as Sql;
use serde_json::Value;
pub(crate) use usage::{cost_of, own_responses_sum, unpriced_in};

pub use usage::{
    ModelUsage, Money, RecordedUsage, SessionUsage, TokenCount, TokensByKind, Totals,
    UnpricedModel, UsageMeasure, sessions, unpriced_models_since, usage,
};

use crate::ConnExt as _;
use crate::{Reader, Result};

/// Whether a consumer reuses its input across statements.
#[derive(Clone, Copy)]
pub enum Access {
    Once,
    Repeated,
    Page(Paging),
}

/// Session measures describe the selected occurrences. Message measures
/// include structural descendants, deduplicated even for overlapping roots.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Grain {
    Sessions,
    Messages,
}

#[derive(Debug, Clone, Copy, Default)]
enum Members<'a> {
    #[default]
    Archive,
    One(i64),
    Query(&'a str, &'a [Param]),
    Stored,
    Ordered {
        offset: u64,
        end: u64,
        total: u64,
        single: Option<i64>,
    },
}

#[derive(Debug, Clone, Default)]
pub struct Selection<'a> {
    members: Members<'a>,
    /// Unix ms bounds on a message's time, `since` inclusive.
    pub since: Option<i64>,
    pub until: Option<i64>,
    /// Only records without a representable source time.
    pub undated: bool,
    /// Only sessions of these origins (`claude-code`, `codex`, …).
    pub origins: Option<Vec<String>>,
}

impl Selection<'_> {
    pub fn one(pk: i64) -> Self {
        Self {
            members: Members::One(pk),
            ..Self::default()
        }
    }

    /// Ordered occurrences and distinct membership have different grains.
    fn page_end(&self) -> (u64, u64) {
        let Members::Ordered { end, total, .. } = self.members else {
            unreachable!("only session pages carry ordinals")
        };
        (end, total)
    }

    fn single(&self, reader: &Reader<'_>) -> Result<Option<i64>> {
        if let Members::Ordered { single, .. } = self.members {
            return Ok(single);
        }
        let (condition, params) = self.session_condition("s.pk")?;
        Ok(reader.conn()?.query_row(
            &format!(
                "SELECT CASE WHEN count(*)=1 THEN min(pk) END FROM session s WHERE {condition}"
            ),
            rusqlite::params_from_iter(params),
            |r| r.get(0),
        )?)
    }

    fn session_page(&self) -> Result<(String, Vec<Sql>)> {
        if let Members::Ordered { offset, end, .. } = self.members {
            return Ok((
                format!(
                    "FROM temp.measure_order o CROSS JOIN session s ON s.pk=o.pk
                WHERE o.ordinal>{offset} AND o.ordinal<={end} ORDER BY o.ordinal"
                ),
                vec![],
            ));
        }
        let (condition, params) = self.session_condition("s.pk")?;
        Ok((
            format!("FROM session s WHERE {condition} ORDER BY s.id"),
            params,
        ))
    }

    /// The same selection, narrowed to one origin's sessions.
    pub fn for_origin(mut self, origin: &str) -> Self {
        self.origins = Some(vec![origin.to_owned()]);
        self
    }

    /// The SQL condition on `m` (message) and `s` (session), with its
    /// parameters.
    pub(crate) fn condition(&self) -> (String, Vec<rusqlite::types::Value>) {
        let mut clauses = vec!["1".to_owned()];
        let mut params = self.parameters();
        if let Some(since) = self.since {
            params.push(since.into());
            clauses.push(format!("m.at >= ?{}", params.len()));
        }
        if let Some(until) = self.until {
            params.push(until.into());
            clauses.push(format!("m.at < ?{}", params.len()));
        }
        if self.undated {
            clauses.push(format!(
                "(m.at IS NULL OR m.at < {} OR m.at > {})",
                jiff::Timestamp::MIN.as_millisecond(),
                jiff::Timestamp::MAX.as_millisecond()
            ));
        }
        self.session_clauses("m.session_pk", &mut clauses, &mut params);
        (clauses.join(" AND "), params)
    }

    /// The SQL condition on a session primary key column, for figures read
    /// from per-session facts. Those facts have no message times, so a
    /// time-bounded selection is refused.
    fn session_condition(&self, column: &str) -> Result<(String, Vec<rusqlite::types::Value>)> {
        if self.since.is_some() || self.until.is_some() || self.undated {
            return Err(polylogue_model::Reason::MeasureTakesNoTimeBounds {}.into());
        }
        let mut clauses = vec!["1".to_owned()];
        let mut params = self.parameters();
        self.session_clauses(column, &mut clauses, &mut params);
        Ok((clauses.join(" AND "), params))
    }

    fn session_clauses(
        &self,
        column: &str,
        clauses: &mut Vec<String>,
        params: &mut Vec<rusqlite::types::Value>,
    ) {
        if let Some(origins) = &self.origins {
            let mut marks = vec![];
            for o in origins {
                params.push(o.clone().into());
                marks.push(format!("?{}", params.len()));
            }
            clauses.push(format!(
                "{column} IN (SELECT pk FROM session WHERE origin IN ({}))",
                marks.join(",")
            ));
        }
        match self.members {
            Members::Archive => {}
            Members::One(pk) => {
                params.push(pk.into());
                clauses.push(format!("{column} = ?{}", params.len()));
            }
            Members::Stored => {
                clauses.push(format!("{column} IN (SELECT pk FROM temp.measure_member)"))
            }
            Members::Query(sql, _) => clauses.push(format!("{column} IN ({sql})")),
            Members::Ordered { .. } => {
                clauses.push(format!("{column} IN (SELECT pk FROM temp.measure_order)"))
            }
        }
    }

    fn parameters(&self) -> Vec<Sql> {
        let Members::Query(_, params) = self.members else {
            return vec![];
        };
        params
            .iter()
            .map(|p| match p {
                Param::Int(i) => Sql::Integer(*i),
                Param::Real(r) => Sql::Real(*r),
                Param::Text(s) => Sql::Text(s.clone()),
            })
            .collect()
    }
}

/// Transfer bounds do not narrow the measured population. A saved report
/// consumes the complete projection on its original reader.
#[derive(Clone, Copy, Default)]
pub struct Page<'a> {
    pub after: Option<&'a [Value]>,
    pub offset: u64,
    pub size: Option<u64>,
}

pub struct Transfer {
    pub rows: Vec<Value>,
    pub count: u64,
    pub next: Option<Vec<Value>>,
}

impl Paging {
    pub fn arity(self) -> usize {
        match self {
            Self::Sessions => 1,
            Self::Facets | Self::Responses => 2,
        }
    }

    pub fn project(
        self,
        reader: &Reader<'_>,
        scope: &Selection<'_>,
        page: Page<'_>,
        options: &str,
    ) -> Result<Transfer> {
        let (source, params, keys) = match self {
            Self::Sessions => {
                let (end, count) = scope.page_end();
                return Ok(Transfer {
                    rows: vec![],
                    count,
                    next: (end < count).then(|| vec![end.into()]),
                });
            }
            Self::Facets => (facets::query(options)?, vec![], ["family", "value"]),
            Self::Responses => {
                let (sql, params) = usage::responses_query(scope, options);
                (sql, params, ["time_order", "id"])
            }
        };
        let order = keys.map(|column| OrderKey {
            column: column.into(),
            ..Default::default()
        });
        let mut bindings = params
            .into_iter()
            .map(|p| match p {
                Sql::Integer(i) => crate::SqlValue::Int(i),
                Sql::Real(r) => crate::SqlValue::Real(r),
                Sql::Text(s) => crate::SqlValue::Text(s),
                Sql::Null => crate::SqlValue::Null,
                Sql::Blob(_) => unreachable!("measure conditions use scalar parameters"),
            })
            .collect::<Vec<_>>();
        let rows = if page.size.is_some() {
            format!("SELECT projected.*, count(*) OVER () AS _count FROM ({source}) projected")
        } else {
            source
        };
        let sql = crate::query::compile::page_of(
            &rows,
            &order,
            bindings.len(),
            page.after.map(|_| false),
            false,
            PageColumns::All,
        );
        if let Some(after) = page.after {
            bindings.extend(after.iter().map(crate::selection::sql_value));
        }
        bindings.push(crate::SqlValue::Int(
            page.size.and_then(|n| i64::try_from(n).ok()).unwrap_or(-1),
        ));
        let mut rows = reader.query(&sql, &bindings)?;
        let count = rows
            .first()
            .and_then(|r| r["_count"].as_u64())
            .unwrap_or(rows.len() as u64);
        for row in &mut rows {
            if let Some(row) = row.as_object_mut() {
                row.remove("_count");
            }
        }
        let next = rows
            .last()
            .filter(|_| page.offset + (rows.len() as u64) < count)
            .map(|r| keys.iter().map(|&key| r[key].clone()).collect());
        Ok(Transfer { rows, count, next })
    }
}

impl Reader<'_> {
    /// Use the prepared root under its query context. A single scan can
    /// consume the relation directly. Reused sets live only in this scope.
    pub fn with_measure<T, E: From<StoreError>>(
        &self,
        program: &Program,
        grain: Grain,
        access: Access,
        page: Page<'_>,
        run: impl FnOnce(&Selection<'_>) -> std::result::Result<T, E>,
    ) -> std::result::Result<T, E> {
        self.check()?;
        let measure = program.measure.as_ref().expect("measured selection");
        let mut scope = Selection::default();
        if grain == Grain::Messages {
            (scope.since, scope.until) = (measure.since, measure.until);
        }
        if measure.everything && !matches!(access, Access::Page(Paging::Sessions | Paging::Facets))
        {
            return run(&scope);
        }
        let conn = self.conn()?;
        let ordered = matches!(access, Access::Page(Paging::Sessions));
        let sql = if ordered {
            let source = match &program.statements {
                Statements::Derived(rows) => &rows.rows,
                Statements::Keyed(rows) => &rows.keys,
            };
            format!(
                "SELECT _pk FROM ({source}) ORDER BY {}",
                crate::query::compile::order_by(&program.order)
            )
        } else {
            let members = program.population_sql();
            let roots = format!("SELECT _pk FROM ({members})");
            if grain == Grain::Messages {
                format!(
                    "WITH RECURSIVE logical(pk) AS ({roots}
                    UNION SELECT lc.pk FROM logical
                    JOIN session lp ON lp.pk=logical.pk
                    JOIN session_link l ON l.parent_id=lp.id
                    JOIN session lc ON lc.id=l.child_id
                    WHERE l.kind IN ({STRUCTURAL_KINDS})) SELECT pk FROM logical"
                )
            } else {
                roots
            }
        };
        if matches!(access, Access::Once | Access::Page(Paging::Responses)) {
            // The compiler shares one binding vector across membership,
            // ranking and projection. Only the slots named by this statement
            // belong before the measure's own time and origin parameters.
            let n = conn
                .prepare(&sql)
                .map_err(StoreError::from)?
                .parameter_count();
            scope.members = Members::Query(&sql, &program.params[..n]);
            return run(&scope);
        }
        let params = crate::selection::values(&program.params);
        if conn.is_autocommit() {
            return Err(StoreError::internal("measurement needs a pinned reader").into());
        }
        conn.execute_batch("SAVEPOINT measurement")
            .map_err(StoreError::from)?;
        let mut prepare = || -> Result<()> {
            let fill = |target: &str| -> Result<u64> {
                let mut statement =
                    conn.prepare(&format!("INSERT OR IGNORE INTO temp.{target} {sql}"))?;
                let n = statement.parameter_count();
                Ok(statement.execute(rusqlite::params_from_iter(params.iter().take(n)))? as u64)
            };
            if ordered {
                conn.execute_batch("CREATE TEMP TABLE measure_order(ordinal INTEGER PRIMARY KEY,pk INTEGER NOT NULL) STRICT;
                    CREATE INDEX temp.measure_pk ON measure_order(pk)")?;
                let total = fill("measure_order(pk)")?;
                let single = conn.query_row(
                    "SELECT CASE WHEN min(pk)=max(pk) THEN min(pk) END FROM temp.measure_order",
                    [],
                    |r| r.get(0),
                )?;
                let end = page
                    .size
                    .map_or(total, |size| page.offset.saturating_add(size).min(total));
                scope.members = Members::Ordered {
                    offset: page.offset,
                    end,
                    total,
                    single,
                };
            } else {
                conn.execute_batch(
                    "CREATE TEMP TABLE measure_member(pk INTEGER PRIMARY KEY) STRICT",
                )?;
                fill("measure_member(pk)")?;
                scope.members = Members::Stored;
                if let Some(defaults) = &measure.population_sql {
                    conn.execute_batch(
                        "CREATE TEMP TABLE measure_default(pk INTEGER PRIMARY KEY) STRICT",
                    )?;
                    conn.execute(&format!("INSERT INTO temp.measure_default {defaults}"), [])?;
                }
            }
            self.check()
        };
        let result = prepare().map_err(E::from).and_then(|()| run(&scope));
        let cleanup = conn
            .execute_batch("ROLLBACK TO measurement; RELEASE measurement")
            .map_err(StoreError::from);
        let value = result?;
        cleanup?;
        self.check()?;
        Ok(value)
    }
}

/// Sessions in `selection` that a current `hidden` note hides. They stay in
/// every figure; this says how many figures include.
pub(crate) fn hidden_sessions(reader: &Reader<'_>, selection: &Selection) -> Result<u64> {
    let (cond, params) = selection.condition();
    let sql = format!(
        "SELECT count(DISTINCT s.pk) FROM message m JOIN session s ON s.pk = m.session_pk
         WHERE {cond} AND EXISTS (
           SELECT 1 FROM authored.annotation hn JOIN authored.annotation_link ht ON ht.annotation = hn.id AND ht.role = 'about'
           WHERE hn.kind = 'hidden' AND ht.ref = 'session:' || s.id
             AND {} )",
        crate::annotations::sql::current_annotation("hn")
    );
    let n: i64 = reader
        .conn()?
        .scalar(&sql, rusqlite::params_from_iter(params))?;
    Ok(n as u64)
}

#[cfg(test)]
mod tests;
