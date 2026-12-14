//! API-equivalent message cost from recorded usage and the price catalog row
//! in force at the message's time.

use super::{RowValue, Version};
use crate::Result;
use polylogue_model::{Catalog, Usage};
use rusqlite::{Connection, params};

pub(super) const ROW_VALUE: RowValue = RowValue {
    name: "cost",
    version: Version::Catalog(2),
    compute: |conn, pk, catalog, out| {
        out.cost = compute(conn, pk, catalog)?;
        Ok(())
    },
};

/// The `message m` columns a response's cost is computed from, in the
/// order [`usage_at`] reads them.
pub(crate) const USAGE_COLUMNS: &str = "m.input_tokens, m.output_tokens, m.cache_read_tokens, \
     m.cache_write_tokens, m.reasoning_tokens, m.cache_write_1h_tokens, m.service_tier, m.speed";

/// The usage in [`USAGE_COLUMNS`], read from `row` starting at column `first`.
pub(crate) fn usage_at(row: &rusqlite::Row<'_>, first: usize) -> rusqlite::Result<Usage> {
    let n = |i| {
        row.get::<_, Option<i64>>(first + i)
            .map(|v| v.map(|v| v as u64))
    };
    Ok(Usage {
        input_including_cache: None,
        input: n(0)?,
        output: n(1)?,
        cached_input: n(2)?,
        cache_write: n(3)?,
        reasoning: n(4)?,
        cache_write_1h: n(5)?,
        service_tier: row.get(first + 6)?,
        speed: row.get(first + 7)?,
    })
}

/// The session's messages whose cost changes, with their new cost.
fn compute(
    conn: &Connection,
    session_pk: i64,
    catalog: &Catalog,
) -> Result<Vec<(i64, Option<i64>)>> {
    let mut read = conn.prepare_cached(&format!(
        "SELECT pk, model, cost_nusd, at, {USAGE_COLUMNS} FROM message m WHERE session_pk = ?1"
    ))?;
    let rows = read.query_map([session_pk], |r| {
        Ok((
            r.get::<_, i64>(0)?,
            r.get::<_, Option<String>>(1)?,
            usage_at(r, 4)?,
            r.get::<_, Option<i64>>(2)?,
            r.get::<_, Option<i64>>(3)?,
        ))
    })?;
    let mut changed = Vec::new();
    for row in rows {
        let (pk, model, usage, stored, at) = row?;
        let cost = catalog.cost_nusd(model.as_deref(), at, &usage);
        if cost != stored {
            changed.push((pk, cost));
        }
    }
    Ok(changed)
}

pub(super) fn apply(tx: &Connection, costs: &[(i64, Option<i64>)]) -> Result<()> {
    let mut write = tx.prepare_cached("UPDATE message SET cost_nusd = ?2 WHERE pk = ?1")?;
    for (pk, cost) in costs {
        write.execute(params![pk, cost])?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
