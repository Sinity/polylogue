//! What a session's own rows say for `ends_open` and `triage_score`
//! (docs/measures.md, Open and triage facts). Annotations are not read
//! here: they are written apart from the index, so a query joins them when
//! it reads. Nor is the comparison with the repository's other sessions,
//! which one session's change would make stale in many others, nor any
//! cost, which depends on the reader's prices.

use super::{Kind, Summary};
use crate::Result;
use crate::session_sql::ROW_FACTS;
use rusqlite::{Connection, params};

pub(super) const SUMMARY: Summary = Summary {
    name: "triage",
    version: super::Version::Rules(1),
    kind: Kind::AfterOrdered(|conn, pk, out| {
        out.triage = Some(facts(conn, pk)?);
        Ok(())
    }),
};

/// One row of `session_triage`: the values of [`ROW_FACTS`], in its order.
pub(crate) struct Facts(pub(super) [i64; ROW_FACTS.len()]);

pub(super) fn facts(conn: &Connection, session_pk: i64) -> Result<Facts> {
    let facts = ROW_FACTS.map(|(_, sql)| sql("?1")).join(", ");
    Ok(conn
        .prepare_cached(&format!("SELECT {facts}"))?
        .query_row([session_pk], |row| {
            Ok(Facts([row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?]))
        })?)
}

pub(super) fn apply(tx: &Connection, session_pk: i64, facts: &Facts) -> Result<()> {
    let columns = ROW_FACTS.map(|(column, _)| column).join(", ");
    let [prompt, call, unrecovered, streak] = facts.0;
    tx.prepare_cached(&format!(
        "INSERT OR REPLACE INTO session_triage(session_pk, {columns}) VALUES (?1, ?2, ?3, ?4, ?5)"
    ))?
    .execute(params![session_pk, prompt, call, unrecovered, streak])?;
    Ok(())
}
