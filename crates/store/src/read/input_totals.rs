//! Stored input, revision and decoded-byte totals at one capture position.
//! Parsing only changes the index. Independent blob puts also change the
//! segment end, so a capture counter alone cannot identify these totals.

use super::Reader;
use crate::{ConnExt as _, Result};
use rusqlite::OptionalExtension as _;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Position {
    capture: i64,
    segment: Option<(String, u64)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct InputTotals {
    pub inputs: u64,
    pub revisions: u64,
    pub stored_bytes: u64,
}

pub(super) struct CachedTotals {
    position: Position,
    totals: InputTotals,
}

impl Reader<'_> {
    pub(super) fn input_totals(&self) -> Result<InputTotals> {
        let conn = self.conn()?;
        let index_instance = self.read_position()?.index_instance;
        let position = Position {
            capture: conn.scalar(
                "SELECT coalesce((SELECT CAST(value AS INTEGER) FROM inputs.meta
                                  WHERE key = 'capture_commit'), 0)",
                [],
            )?,
            segment: conn
                .prepare_cached(
                    "SELECT name, committed_length FROM inputs.segment_file
                     ORDER BY name DESC LIMIT 1",
                )?
                .query_row([], |row| Ok((row.get(0)?, row.get(1)?)))
                .optional()?,
        };
        let scope = self.scope_token();
        let cache = &self.pool.input_totals;
        if let Some(totals) = cache.with(&scope, &index_instance, |held| {
            held.filter(|held| held.position == position)
                .map(|held| held.totals)
        }) {
            self.check()?;
            return Ok(totals);
        }
        let totals = InputTotals {
            inputs: conn.scalar("SELECT count(*) FROM inputs.input", [])?,
            revisions: conn.scalar("SELECT count(*) FROM inputs.revision", [])?,
            stored_bytes: conn.scalar("SELECT coalesce(sum(length), 0) FROM inputs.blob", [])?,
        };
        self.check()?;
        // An older pinned read can still need its own totals after another
        // reader published newer ones; it must not displace that newer cache.
        let keep = position.clone();
        cache.store(
            scope,
            index_instance,
            CachedTotals { position, totals },
            |held| held.position >= keep,
        );
        Ok(totals)
    }
}

#[cfg(test)]
mod tests;
