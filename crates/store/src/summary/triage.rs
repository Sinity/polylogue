//! What a session's own rows say for `ends_open` and `triage_score`
//! (docs/measures.md, Open and triage facts). Annotations are not read
//! here: they are written apart from the index, so a query joins them when
//! it reads. Nor is the comparison with the repository's other sessions,
//! which one session's change would make stale in many others.

use super::{Kind, Output, Summary};
use crate::Result;
use crate::session_sql::{ROW_FACTS, cost_of};
use rusqlite::{Connection, params};

pub(super) const SUMMARY: Summary = Summary {
    name: "triage",
    version: super::Version::Priced(1),
    kind: Kind::AfterOrdered(compute),
};

/// One row of `session_triage`.
pub(crate) struct Facts {
    /// The values of [`ROW_FACTS`], in its order.
    rows: [i64; ROW_FACTS.len()],
    cost_nusd: Option<i64>,
}

fn compute(conn: &Connection, session_pk: i64, out: &mut Output) -> Result<()> {
    let facts = ROW_FACTS.map(|(_, sql)| sql("?1")).join(", ");
    out.triage = Some(
        conn.prepare_cached(&format!("SELECT {facts}, {}", cost_of("?1")))?
            .query_row([session_pk], |row| {
                let mut rows = [0; ROW_FACTS.len()];
                for (i, value) in rows.iter_mut().enumerate() {
                    *value = row.get(i)?;
                }
                Ok(Facts {
                    rows,
                    cost_nusd: row.get(ROW_FACTS.len())?,
                })
            })?,
    );
    Ok(())
}

pub(super) fn apply(tx: &Connection, session_pk: i64, facts: &Facts) -> Result<()> {
    let columns = ROW_FACTS.map(|(column, _)| column).join(", ");
    let [prompt, call, unrecovered, streak] = facts.rows;
    tx.prepare_cached(&format!(
        "INSERT OR REPLACE INTO session_triage(session_pk, {columns}, cost_nusd)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)"
    ))?
    .execute(params![
        session_pk,
        prompt,
        call,
        unrecovered,
        streak,
        facts.cost_nusd
    ])?;
    Ok(())
}
