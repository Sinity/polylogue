//! A response's API-equivalent cost, derived when it is read.
//!
//! The index stores a message's usage, model and time, never a catalog
//! price. Every reading prices it through the one SQL function `pl_cost`
//! under the price catalog its archive was opened with, so a changed
//! catalog changes every reported cost without an index write. Continuations
//! and counts bind the catalog's hash ([`crate::Archive::price_hash`]).
//! A response the catalog cannot price has no cost (NULL), never zero.

use polylogue_model::{Catalog, Usage};
use rusqlite::functions::{Context, FunctionFlags};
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

/// The cost in pico-USD of the message row aliased `m`, exact: a sum of
/// them is rounded once, by `pl_nusd`. A sum above 9 million dollars does
/// not fit and is refused.
pub(crate) const EXACT_COST: &str = "pl_cost_pico(m.model,m.at,m.input_tokens,m.output_tokens,m.cache_read_tokens,\
     m.cache_write_tokens,m.reasoning_tokens,m.cache_write_long_tokens,m.service_tier,m.speed,NULL)";

/// The cost in pico-USD of the `session_tokens` row aliased `t`. A prompt
/// one token above the row's limit is priced as each of its prompts is.
pub(crate) const TOKENS_COST: &str = "CASE WHEN t.state=0 THEN pl_cost_pico(t.model,t.day*86400000,t.input,t.output,\
     t.cache_read,t.cache_write,t.reasoning,t.cache_write_long,t.service_tier,t.speed,t.prompt_band+1) END";

/// Registers the price functions on `conn`, pricing under `catalog`.
pub(crate) fn register(conn: &Connection, catalog: Arc<Catalog>) -> rusqlite::Result<()> {
    // Deterministic for the connection: its catalog is fixed when it opens.
    let flags = FunctionFlags::SQLITE_UTF8.union(FunctionFlags::SQLITE_DETERMINISTIC);
    let prices = Arc::clone(&catalog);
    conn.create_scalar_function("pl_prices", 0, flags, move |_| {
        serde_json::to_string(&prices.price_rows().collect::<Vec<_>>())
            .map_err(|error| rusqlite::Error::UserFunctionError(Box::new(error)))
    })?;
    // Whether `session_tokens` can be priced: an override may change its
    // price at a prompt size the rows are not kept apart by.
    let fits = catalog.fits_prompt_bands();
    conn.create_scalar_function("pl_prices_fit", 0, flags, move |_| Ok(fits))?;
    conn.create_scalar_function("pl_nusd", 1, flags, |ctx| {
        ctx.get::<Option<i64>>(0)?
            .map(|pico| {
                polylogue_model::price::nano_usd(pico.into()).ok_or_else(|| too_large("a cost"))
            })
            .transpose()
    })?;
    let exact = Arc::clone(&catalog);
    conn.create_scalar_function("pl_cost_pico", 11, flags, move |ctx| {
        let (model, at, usage) = arguments(ctx)?;
        let prompt = match ctx.get::<Option<i64>>(10)? {
            Some(prompt) => prompt as u64,
            None => usage.total_input().unwrap_or_default(),
        };
        exact
            .price_tokens(model.as_deref(), at, &usage, prompt)
            .ok()
            .map(|pico| i64::try_from(pico).ok().ok_or_else(|| too_large("a cost")))
            .transpose()
    })?;
    conn.create_scalar_function("pl_cost", 10, flags, move |ctx| {
        let (model, at, usage) = arguments(ctx)?;
        Ok(catalog.cost_nusd(model.as_deref(), at, &usage))
    })
}

fn too_large(what: &str) -> rusqlite::Error {
    rusqlite::Error::UserFunctionError(format!("{what} is too large to count").into())
}

/// The model, time and usage in a price function's first ten arguments.
fn arguments(ctx: &Context<'_>) -> rusqlite::Result<(Option<String>, Option<i64>, Usage)> {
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
    Ok((ctx.get(0)?, ctx.get(1)?, usage))
}

#[cfg(test)]
mod tests;
