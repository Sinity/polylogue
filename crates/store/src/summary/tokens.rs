//! The tokens of a session's own responses, summed over those one price row
//! prices alike: the same model, UTC day, tier, speed and side of every
//! price limit ([`polylogue_model::price::PROMPT_BANDS`]). A sum then costs
//! what its responses cost, under any prices, so a listing prices a few rows
//! a session instead of every message (`session_sql::cost_of`).

use super::{Kind, Output, Summary, ordered::MessageChange};
use crate::Result;
use crate::session_sql;
use polylogue_model::price::PROMPT_BANDS;
use rusqlite::types::Value;
use rusqlite::{Connection, params_from_iter};

pub(super) const SUMMARY: Summary = Summary {
    name: "tokens",
    version: super::Version::Rules(1),
    kind: Kind::AfterOrdered(compute),
};

/// What one price needs to be the same.
pub(super) const KEY: [&str; 7] = [
    "state",
    "model",
    "day",
    "service_tier",
    "speed",
    "prompt_band",
    "reported",
];
pub(super) const SUMS: [&str; 9] = [
    "responses",
    "input",
    "output",
    "cache_read",
    "cache_write",
    "reasoning",
    "cache_write_long",
    "provider_cost_nusd",
    "provider_costs",
];
const COLUMNS: usize = KEY.len() + SUMS.len();
const DAY_MS: i64 = 86_400_000;

/// The rows of one session.
pub(crate) type Rows = Vec<Vec<Value>>;

/// The rows of the session `?1`, from its messages. What a message counts
/// for is computed before the rows are grouped: grouping them directly sorts
/// each with its whole `attrs_json`, which in a long session writes megabytes
/// of temporary file for every line added to it.
pub(super) fn rows_sql() -> String {
    groups(Input::All)
}

enum Input {
    All,
    Through,
    Append,
    Tail(usize),
    Advance(usize),
}

fn groups(input: Input) -> String {
    let band = PROMPT_BANDS.iter().rev().fold(String::new(), |sql, band| {
        format!("{sql} WHEN prompt > {band} THEN {band}")
    });
    let key = KEY.join(", ");
    let suffix = match input {
        Input::All => "",
        Input::Through => "AND m.session_order <= ?2",
        Input::Advance(_) => "AND m.session_order > ?2 AND m.session_order <= ?3",
        Input::Append | Input::Tail(_) => "AND m.session_order > ?2",
    };
    let mut sql = format!(
        "WITH response AS MATERIALIZED (SELECT CASE WHEN {boundary} THEN 2
                                 WHEN m.input_tokens IS NULL OR m.output_tokens IS NULL
                                   OR coalesce(m.cache_write_long_tokens, 0) > coalesce(m.cache_write_tokens, 0) THEN 1
                                 ELSE 0 END AS state,
                            m.model, (m.at - ((m.at % {DAY_MS}) + {DAY_MS}) % {DAY_MS}) / {DAY_MS} AS day,
                            m.service_tier, m.speed,
                            (m.input_tokens IS NOT NULL) + 2 * (m.output_tokens IS NOT NULL)
                              + 4 * (m.cache_read_tokens IS NOT NULL) + 8 * (m.cache_write_tokens IS NOT NULL)
                              + 16 * (m.reasoning_tokens IS NOT NULL)
                              + 32 * (m.cache_write_long_tokens IS NOT NULL) AS reported,
                            coalesce(m.input_tokens, 0) + coalesce(m.cache_read_tokens, 0)
                              + coalesce(m.cache_write_tokens, 0) AS prompt,
                            m.input_tokens AS input, m.output_tokens AS output,
                            m.cache_read_tokens AS cache_read, m.cache_write_tokens AS cache_write,
                            m.reasoning_tokens AS reasoning, m.cache_write_long_tokens AS cache_write_long,
                            m.provider_cost_nusd
                     FROM message m
                     WHERE m.session_pk = ?1 AND m.duplicate_of IS NULL
                       AND m.role = 'assistant' AND m.written_by = 'model' {suffix}),
              priced AS (SELECT *, CASE{band} ELSE 0 END AS prompt_band FROM response) ",
        boundary = session_sql::response_boundary_unknown("m"),
    );
    if matches!(input, Input::Append | Input::Tail(_) | Input::Advance(_)) {
        // Put each old group before its new responses. SQL sum preserves
        // NULL for unreported fields and detects integer overflow, including
        // a charge crossing the limit before a later refund.
        let columns = SUMS.join(", ");
        let sums = SUMS.map(|column| format!("sum({column})")).join(", ");
        let prior = match input {
            Input::Tail(0) | Input::Advance(0) => "session_tokens WHERE 0",
            Input::Tail(n) | Input::Advance(n) => {
                let row = format!("({})", vec!["?"; COLUMNS].join(","));
                let values = vec![row; n].join(",");
                sql.push_str(&format!(", prior({key},{columns}) AS (VALUES {values}) "));
                "prior"
            }
            _ => "session_tokens WHERE session_pk=?1",
        };
        sql.push_str(&format!(
            "SELECT {key}, {sums} FROM (
             SELECT {key}, {columns} FROM {prior}
             UNION ALL
             SELECT {key}, 1, input, output, cache_read, cache_write, reasoning,
                    cache_write_long, provider_cost_nusd, provider_cost_nusd IS NOT NULL FROM priced
             )"
        ));
    } else {
        sql.push_str(&format!(
            "SELECT {key}, count(*), sum(input), sum(output), sum(cache_read), sum(cache_write),
                sum(reasoning), sum(cache_write_long), sum(provider_cost_nusd), count(provider_cost_nusd)
             FROM priced"
        ));
    }
    sql.push_str(&format!(" GROUP BY {key} ORDER BY {key}"));
    sql
}

fn read(conn: &Connection, sql: &str, args: impl rusqlite::Params) -> Result<Rows> {
    Ok(conn
        .prepare_cached(sql)?
        .query_map(args, |row| {
            (0..COLUMNS).map(|column| row.get(column)).collect()
        })?
        .collect::<rusqlite::Result<_>>()?)
}

// The bundled SQLite accepts 32766 variables. Reserve three for the
// session and both bounds. EndStates charges the actual group bytes.
const MAX_GROUPS: usize = (32766 - 3) / COLUMNS;

/// Keep price groups at the same cut as the command runs.
/// Bind their original SQLite values, preserving absent fields and exact
/// integer charges. A highly varied session uses the ordinary full query.
pub(super) struct Prefix(Rows);

impl Prefix {
    pub(super) fn read(conn: &Connection, pk: i64, through: &[u8]) -> Result<Option<Self>> {
        let sql = format!("{} LIMIT {}", groups(Input::Through), MAX_GROUPS + 1);
        let rows = read(conn, &sql, rusqlite::params![pk, through])?;
        Ok((rows.len() <= MAX_GROUPS).then_some(Self(rows)))
    }

    pub(super) fn size(&self) -> usize {
        self.0.capacity() * size_of::<Vec<Value>>()
            + self
                .0
                .iter()
                .map(|row| {
                    row.capacity() * size_of::<Value>()
                        + row
                            .iter()
                            .map(|v| match v {
                                Value::Text(s) => s.capacity(),
                                Value::Blob(b) => b.capacity(),
                                _ => 0,
                            })
                            .sum::<usize>()
                })
                .sum::<usize>()
    }

    pub(super) fn advance(
        &self,
        conn: &Connection,
        pk: i64,
        after: &[u8],
        through: &[u8],
    ) -> Result<Option<Self>> {
        let rows = self.extend(conn, pk, after, Some(through))?;
        Ok((rows.len() <= MAX_GROUPS).then_some(Self(rows)))
    }

    pub(super) fn finish(&self, conn: &Connection, pk: i64, after: &[u8]) -> Result<Rows> {
        self.extend(conn, pk, after, None)
    }

    fn extend(
        &self,
        conn: &Connection,
        pk: i64,
        after: &[u8],
        through: Option<&[u8]>,
    ) -> Result<Rows> {
        let sql = if through.is_some() {
            format!(
                "{} LIMIT {}",
                groups(Input::Advance(self.0.len())),
                MAX_GROUPS + 1
            )
        } else {
            groups(Input::Tail(self.0.len()))
        };
        let args = [&pk as &dyn rusqlite::ToSql, &after]
            .into_iter()
            .chain(through.as_ref().map(|end| end as &dyn rusqlite::ToSql))
            .chain(self.0.iter().flatten().map(|v| v as &dyn rusqlite::ToSql));
        read(conn, &sql, params_from_iter(args))
    }
}

fn compute(
    conn: &Connection,
    session_pk: i64,
    out: &mut Output,
    messages: &MessageChange,
) -> Result<()> {
    if out.tokens.is_some() {
        return Ok(());
    }
    out.tokens = match messages {
        MessageChange::Unchanged => None,
        MessageChange::Replay => Some(read(conn, &rows_sql(), [session_pk])?),
        MessageChange::Appended { after, .. } => Some(read(
            conn,
            &groups(Input::Append),
            rusqlite::params![session_pk, after],
        )?),
    };
    Ok(())
}

/// Replaces the session's rows where they differ.
pub(super) fn apply(tx: &Connection, session_pk: i64, rows: &Rows) -> Result<()> {
    let columns = [KEY.as_slice(), SUMS.as_slice()].concat().join(", ");
    let key = KEY.join(", ");
    let stored = read(
        tx,
        &format!("SELECT {columns} FROM session_tokens WHERE session_pk = ?1 ORDER BY {key}"),
        [session_pk],
    )?;
    if stored == *rows {
        return Ok(());
    }
    tx.prepare_cached("DELETE FROM session_tokens WHERE session_pk = ?1")?
        .execute([session_pk])?;
    let places = vec!["?"; COLUMNS + 1].join(", ");
    let mut insert = tx.prepare_cached(&format!(
        "INSERT INTO session_tokens(session_pk, {columns}) VALUES ({places})"
    ))?;
    for row in rows {
        insert.execute(params_from_iter(
            std::iter::once(&Value::Integer(session_pk)).chain(row),
        ))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
