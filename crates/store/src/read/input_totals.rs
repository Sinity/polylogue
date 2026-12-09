//! Stored input, revision and decoded-byte totals at one capture position.
//! Parsing only changes the index. Independent blob puts also change the
//! segment end, so a capture counter alone cannot identify these totals.
//! After the first count, append-only rows advance the totals by indexed
//! ranges. SQLite's schema version prevents reusing rowids after VACUUM.

use super::Reader;
use crate::{ConnExt as _, Result};
use rusqlite::{OptionalExtension as _, params};

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Position {
    capture: i64,
    segment: Option<(String, u64)>,
}

#[derive(Clone, Copy)]
struct RowPositions {
    schema_version: i64,
    input: i64,
    blob: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct InputTotals {
    pub inputs: u64,
    pub revisions: u64,
    pub stored_bytes: u64,
}

/// The input totals at one archive position, with the row positions they
/// were counted to.
#[derive(Clone)]
pub(super) struct InputTotalsAt {
    position: Position,
    rows: RowPositions,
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
        let previous = cache.with(&scope, &index_instance, |held| held.cloned());
        if let Some(previous) = &previous
            && previous.position == position
        {
            self.check()?;
            return Ok(previous.totals);
        }
        // These marks and every count below belong to this reader's pinned
        // snapshot. Rowids only name append ranges within one schema version:
        // VACUUM increments it and may renumber the rows.
        let rows = RowPositions {
            schema_version: conn
                .pragma_query_value(Some("inputs"), "schema_version", |row| row.get(0))?,
            input: conn.scalar("SELECT coalesce(max(rowid), 0) FROM inputs.input", [])?,
            blob: conn.scalar("SELECT coalesce(max(rowid), 0) FROM inputs.blob", [])?,
        };
        let previous = previous.filter(|held| {
            held.position.capture <= position.capture
                && held.position.segment <= position.segment
                && held.rows.schema_version == rows.schema_version
                && held.rows.input <= rows.input
                && held.rows.blob <= rows.blob
        });
        let totals = if let Some(previous) = previous {
            // SUM keeps the full-count path's signed-integer overflow checks.
            // Revision continuations keep their original commit number, so
            // this range counts only newly inserted revisions.
            InputTotals {
                inputs: conn.scalar(
                    "SELECT sum(n) FROM (
                         SELECT ?1 AS n
                         UNION ALL
                         SELECT count(*) FROM inputs.input
                         WHERE rowid > ?2 AND rowid <= ?3
                     )",
                    params![previous.totals.inputs, previous.rows.input, rows.input],
                )?,
                revisions: conn.scalar(
                    "SELECT sum(n) FROM (
                         SELECT ?1 AS n
                         UNION ALL
                         SELECT count(*) FROM inputs.revision
                         WHERE commit_number > ?2 AND commit_number <= ?3
                     )",
                    params![
                        previous.totals.revisions,
                        previous.position.capture,
                        position.capture
                    ],
                )?,
                stored_bytes: conn.scalar(
                    "SELECT sum(length) FROM (
                         SELECT ?1 AS length
                         UNION ALL
                         SELECT length FROM inputs.blob
                         WHERE rowid > ?2 AND rowid <= ?3
                     )",
                    params![previous.totals.stored_bytes, previous.rows.blob, rows.blob],
                )?,
            }
        } else {
            InputTotals {
                inputs: conn.scalar("SELECT count(*) FROM inputs.input", [])?,
                revisions: conn.scalar("SELECT count(*) FROM inputs.revision", [])?,
                stored_bytes: conn
                    .scalar("SELECT coalesce(sum(length), 0) FROM inputs.blob", [])?,
            }
        };
        self.check()?;
        // An older pinned read can still need its own totals after another
        // reader published newer ones; it must not displace that newer cache.
        let keep = position.clone();
        cache.store(
            scope,
            index_instance,
            InputTotalsAt {
                position,
                rows,
                totals,
            },
            |held| held.position >= keep,
        );
        Ok(totals)
    }
}

#[cfg(test)]
mod tests;
