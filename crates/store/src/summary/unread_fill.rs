//! The first fill of an index nobody reads until it is selected, because it
//! is built beside the serving one. Its batches only store what the inputs
//! state. Its end composes every session once
//! from those statements, range by range, and its last
//! transaction computes the marks transcripts and folds read, builds the
//! indexes only reads use, which the fill leaves out, queues all prose for
//! search, and marks every session, whose fold then publishes its transcript once
//! ([`super::lines::First`]). The result is the one the same
//! statements give transaction by transaction.

use crate::{ConnExt as _, Result};
use rusqlite::Connection;

/// The key in the index's meta that such a fill runs under, across
/// restarts, with one of the values below.
const UNREAD_FILL: &str = "unread_fill";

/// Batches store statements and compose nothing.
const STORING: &str = "storing";

/// The end of the fill began to compose. A batch now composes what it
/// changes, as in any index: a row composed already would otherwise stay
/// after the statements it came from were withdrawn. So a range composed
/// once stays right, and an end that was stopped goes on after the last
/// one ([`composed_through`]).
const COMPOSING: &str = "composing";

/// Until composition begins a later batch only stores its statements. It
/// may change a match on an earlier hook page, so resume only on the same
/// index commit. A completed scan has no next page.
const NAMING: &str = "unread_fill_naming";

pub(crate) fn naming_after(index: &Connection) -> Result<Option<i64>> {
    if let Some(value) = crate::meta_get(index, NAMING)? {
        let (counter, last): (i64, Option<i64>) = serde_json::from_str(&value)?;
        if crate::meta_get(index, "commit_number")? == Some(counter.to_string()) {
            return Ok(last);
        }
    }
    Ok(Some(0))
}

pub(crate) fn named(tx: &Connection, counter: i64, last: Option<i64>) -> Result<()> {
    crate::meta_set(tx, NAMING, serde_json::to_string(&(counter, last))?)
}

/// Last settled logical key in the private index. An empty value marks
/// the end, including a stop before the publication transaction commits.
pub(crate) const SETTLED: &str = "unread_fill_settled";

/// The statement tables composed range by range. The index's meta names
/// for each the last key whose range is composed.
const COMPOSED: [(&str, &str); 2] = [
    ("message_parse", "unread_fill_composed_message_parse"),
    ("event_parse", "unread_fill_composed_event_parse"),
];

fn composed_key(table: &str) -> &'static str {
    let named = COMPOSED.iter().find(|(name, _)| *name == table);
    named.expect("a table composed by ranges").1
}

/// The last key of `table` whose statements are composed; 0 for none.
pub(crate) fn composed_through(index: &Connection, table: &str) -> Result<i64> {
    crate::meta_get(index, composed_key(table))?.map_or(Ok(0), |last| {
        last.parse().map_err(|error| {
            crate::StoreError::stored_data(format!("the end of a composed range: {error}"))
        })
    })
}

/// Records it, in the transaction that writes the rows.
pub(crate) fn set_composed_through(tx: &Connection, table: &str, last: i64) -> Result<()> {
    crate::meta_set(tx, composed_key(table), last.to_string())
}

/// Whether batches leave what they change to the end of the fill.
pub(crate) fn storing(index: &Connection) -> Result<bool> {
    Ok(crate::meta_get(index, UNREAD_FILL)?.as_deref() == Some(STORING))
}

/// Has every later batch compose what it changes.
pub(crate) fn begin_composing(tx: &Connection) -> Result<()> {
    crate::meta_set(tx, UNREAD_FILL, COMPOSING)
}

/// Build dense read indexes in key order after composition.
const DEFERRED_INDEXES: &[&str] = &[
    "message_time",
    "event_time",
    "event_kind",
    "event_session_order",
    "tool_call_session",
    "tool_call_action",
    "tool_call_result_time",
    "tool_call_outcome_time",
    "tool_call_failure_time",
    "tool_call_repo_command",
    "tool_call_result",
    "tool_call_time",
];

/// Most times are instants. Keep the sparse period indexes during insertion
/// to avoid scanning every message and event again for the few intervals.
/// A fill resumed from an earlier build may still need either index.
const PERIOD_INDEXES: &[&str] = &["message_period", "event_period"];

/// The triggers that queue prose. A fill changes a message's facts several
/// times, so its end queues each block once ([`crate::search::prose`]).
const PROSE_TRIGGERS: &[&str] = &[
    "prose_block_added",
    "prose_block_removed",
    "prose_message_changed",
    "prose_document_block_added",
    "prose_document_block_removed",
    "prose_document_changed",
];

pub(crate) fn running(index: &Connection) -> Result<bool> {
    index.exists(
        "SELECT EXISTS(SELECT 1 FROM main.meta WHERE key = ?1)",
        [UNREAD_FILL],
    )
}

/// Whether the index holds everything such a fill leaves to its end.
pub(crate) fn finished(index: &Connection) -> Result<bool> {
    Ok(!running(index)? && missing_indexes(index)?.is_empty())
}

/// Starts such a fill in an index that holds no input yet. One with
/// inputs goes on as it began.
pub(crate) fn begin(index: &Connection) -> Result<()> {
    if crate::index::file::IndexStart::recorded(index)?.is_none()
        || index.exists("SELECT EXISTS(SELECT 1 FROM input_key)", [])?
    {
        return Ok(());
    }
    let tx = crate::unit::Unit::begin(index)?;
    crate::meta_set(&tx, UNREAD_FILL, STORING)?;
    for name in DEFERRED_INDEXES {
        tx.execute_batch(&format!("DROP INDEX IF EXISTS main.{name}"))?;
    }
    for name in PROSE_TRIGGERS {
        tx.execute_batch(&format!("DROP TRIGGER IF EXISTS main.{name}"))?;
    }
    tx.commit()
}

/// Ends the fill, in the caller's transaction.
pub(crate) fn finish(tx: &Connection) -> Result<()> {
    if !running(tx)? {
        return build_indexes(tx);
    }
    let declared = declared_index()?;
    restore_indexes(tx, &declared, &missing_indexes(tx)?)?;
    let started = std::time::Instant::now();
    // Publishing marks changes messages and events, never the session keys.
    let mut sessions = 0u64;
    {
        let mut statement = tx.prepare("SELECT pk FROM session ORDER BY pk")?;
        for pk in statement.query_map([], |row| row.get::<_, i64>(0))? {
            super::publish_marks(tx, pk?)?;
            sessions += 1;
        }
    }
    let counter = crate::archive::bump_counter(tx)?;
    tx.execute("UPDATE session SET commit_number = ?1", [counter])?;
    tx.execute(
        "INSERT INTO summary_pending(session_pk, from_order, observed_at)
         SELECT pk, X'', last_active_at FROM session WHERE true
         ON CONFLICT(session_pk) DO UPDATE SET from_order = X'', marked = marked + 1",
        [],
    )?;
    for name in PROSE_TRIGGERS {
        // A build that made the search group anew during the fill has them.
        tx.execute_batch(&format!("DROP TRIGGER IF EXISTS main.{name}"))?;
        restore(tx, &declared, "trigger", name)?;
    }
    crate::search::prose::queue::refill(tx)?;
    for key in COMPOSED
        .map(|(_, key)| key)
        .into_iter()
        .chain([NAMING, SETTLED, UNREAD_FILL])
    {
        tx.execute("DELETE FROM main.meta WHERE key = ?1", [key])?;
    }
    crate::log!(
        info,
        "writer: the ended fill marked {} sessions in {:.3} s",
        sessions,
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Builds the indexes such a fill left out, which reads name.
pub(crate) fn build_indexes(index: &Connection) -> Result<()> {
    let missing = missing_indexes(index)?;
    if missing.is_empty() {
        return Ok(());
    }
    restore_indexes(index, &declared_index()?, &missing)
}

fn restore_indexes(index: &Connection, declared: &Connection, missing: &[&str]) -> Result<()> {
    let started = std::time::Instant::now();
    for name in missing {
        restore(index, declared, "index", name)?;
    }
    crate::log!(
        info,
        "writer: built {} indexes the fill left out in {:.3} s",
        missing.len(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Reads the tables the missing indexes are built from on `workers`: the
/// writer builds an index by reading its table row by row, which from
/// storage takes several times as long as from memory.
pub(crate) fn read_ahead(index: &Connection, workers: &super::parallel::FoldWorkers) -> Result<()> {
    fn read(index: &Connection, (table, first, last): (&str, i64, i64)) -> Result<()> {
        // Named as no index, the count walks the table's own pages.
        index.scalar::<i64>(
            &format!("SELECT count(*) FROM {table} NOT INDEXED WHERE pk BETWEEN ?1 AND ?2"),
            [first, last],
        )?;
        Ok(())
    }
    if missing_indexes(index)?.is_empty() {
        return Ok(());
    }
    for table in ["message", "event", "tool_call"] {
        let ranges = key_ranges(index, table)?
            .into_iter()
            .map(|(first, last)| (table, first, last))
            .collect();
        workers.map(index, ranges, read)?;
    }
    Ok(())
}

/// Primary keys one read of a whole table covers at the end of a
/// fill: a bounded share of the work for each worker.
const KEYS: i64 = 65_536;

/// The ranges of [`KEYS`] primary keys that hold rows of `table`. Keys of
/// withdrawn rows leave gaps, which are sought over.
fn key_ranges(conn: &Connection, table: &str) -> Result<Vec<(i64, i64)>> {
    let mut ranges = Vec::new();
    let mut next =
        conn.scalar_optional::<i64>(&format!("SELECT pk FROM {table} ORDER BY pk LIMIT 1"), [])?;
    while let Some(first) = next {
        let last = first.saturating_add(KEYS - 1);
        ranges.push((first, last));
        next = conn.scalar_optional(
            &format!("SELECT pk FROM {table} WHERE pk>?1 ORDER BY pk LIMIT 1"),
            [last],
        )?;
    }
    Ok(ranges)
}

fn missing_indexes(index: &Connection) -> Result<Vec<&'static str>> {
    // sqlite_schema has no index on name. Read it once, retaining the
    // declaration order needed to build the missing indexes.
    let mut missing: Vec<_> = DEFERRED_INDEXES
        .iter()
        .chain(PERIOD_INDEXES)
        .copied()
        .collect();
    let mut present =
        index.prepare_cached("SELECT name FROM main.sqlite_schema WHERE type = 'index'")?;
    let mut rows = present.query([])?;
    while let Some(row) = rows.next()? {
        let name: String = row.get(0)?;
        missing.retain(|candidate| *candidate != name);
        if missing.is_empty() {
            break;
        }
    }
    Ok(missing)
}

/// A later step can replace a definition or rename a column it uses.
/// Read the resulting SQL from an empty index at this build's layout.
fn declared_index() -> Result<Connection> {
    use crate::schema::{GROUPS, groups, laid_out};
    laid_out(&groups::sql(GROUPS))
}

fn restore(index: &Connection, declared: &Connection, kind: &str, name: &str) -> Result<()> {
    let sql = declared.scalar::<String>(
        "SELECT sql FROM main.sqlite_schema WHERE type = ?1 AND name = ?2",
        [kind, name],
    )?;
    index.execute_batch(&sql)?;
    Ok(())
}

#[cfg(test)]
mod tests;
