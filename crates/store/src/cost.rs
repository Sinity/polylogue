//! A response's API-equivalent cost, derived when it is read.
//!
//! The index stores a message's usage, model and time, never a catalog
//! price. Every reading prices it through the one SQL function `pl_cost`
//! under the price catalog its archive was opened with, so a changed
//! catalog changes every reported cost before any index write. A session's
//! stored total ([`crate::summary::triage`]) is read only under the catalog
//! that priced it. Continuations
//! and counts bind the catalog's hash ([`crate::Archive::price_hash`]).
//! A response the catalog cannot price has no cost (NULL), never zero.

use polylogue_model::{Catalog, Usage};
use rusqlite::functions::FunctionFlags;
use rusqlite::{Connection, Row};
use std::sync::Arc;

/// The `message m` columns a response's cost is computed from, in the
/// order [`usage_at`] reads them.
pub(crate) const USAGE_COLUMNS: &str = "m.input_tokens, m.output_tokens, m.cache_read_tokens, \
     m.cache_write_tokens, m.reasoning_tokens, m.cache_write_long_tokens, m.service_tier, m.speed";

/// The usage in [`USAGE_COLUMNS`], read from `row` starting at column `first`.
pub(crate) fn usage_at(row: &Row<'_>, first: usize) -> rusqlite::Result<Usage> {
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
        cache_write_long: n(5)?,
        service_tier: row.get(first + 6)?,
        speed: row.get(first + 7)?,
    })
}

/// [`COST`] as a literal, for SQL assembled at compile time.
macro_rules! cost_sql {
    () => {
        "pl_cost(m.model,m.at,m.input_tokens,m.output_tokens,m.cache_read_tokens,\
         m.cache_write_tokens,m.reasoning_tokens,m.cache_write_long_tokens,m.service_tier,m.speed)"
    };
}
pub(crate) use cost_sql;

/// The cost in nano-USD of the message row aliased `m`, or NULL when the
/// catalog cannot price it.
pub(crate) const COST: &str = cost_sql!();

/// Registers `pl_cost` on `conn`, pricing under `catalog`.
pub(crate) fn register(conn: &Connection, catalog: Arc<Catalog>) -> rusqlite::Result<()> {
    // Deterministic for the connection: its catalog is fixed when it opens.
    let flags = FunctionFlags::SQLITE_UTF8.union(FunctionFlags::SQLITE_DETERMINISTIC);
    let prices = Arc::clone(&catalog);
    conn.create_scalar_function("pl_prices", 0, flags, move |_| {
        serde_json::to_string(&prices.price_rows().collect::<Vec<_>>())
            .map_err(|error| rusqlite::Error::UserFunctionError(Box::new(error)))
    })?;
    conn.create_scalar_function("pl_cost", 10, flags, move |ctx| {
        let model: Option<String> = ctx.get(0)?;
        let at: Option<i64> = ctx.get(1)?;
        let n = |i| ctx.get::<Option<i64>>(i).map(|v| v.map(|v| v as u64));
        let usage = Usage {
            input_including_cache: None,
            input: n(2)?,
            output: n(3)?,
            cached_input: n(4)?,
            cache_write: n(5)?,
            reasoning: n(6)?,
            cache_write_long: n(7)?,
            service_tier: ctx.get(8)?,
            speed: ctx.get(9)?,
        };
        Ok(catalog.cost_nusd(model.as_deref(), at, &usage))
    })
}

#[cfg(test)]
mod tests;
