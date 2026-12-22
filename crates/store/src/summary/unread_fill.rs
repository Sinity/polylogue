//! The first fill of an index nobody reads until it is selected: one built
//! beside the serving index, or prepared on an archive copy. Its composing
//! transactions publish no transcript, mark no session pending and keep no
//! index that only reads use. The transaction that ends the fill computes
//! the marks transcripts and folds read, builds those indexes and marks
//! every session, whose fold then publishes its transcript once
//! ([`super::lines::unpublished`]). The result is the one the same
//! rows give transaction by transaction.

use crate::{ConnExt as _, Result};
use rusqlite::Connection;

/// Set in the index's meta while such a fill runs, across restarts.
const UNREAD_FILL: &str = "unread_fill";

/// Indexes no composing transaction reads.
const READ_INDEXES: &[&str] = &[
    "message_time",
    "message_period",
    "event_time",
    "event_period",
    "event_kind",
    "event_session_order",
    "tool_call_session",
    "tool_call_action",
    "tool_call_result_time",
    "tool_call_outcome_time",
    "tool_call_failure_time",
    "tool_call_repo_command",
    "tool_call_result",
    "tool_call_script",
    "tool_call_time",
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

/// Starts such a fill in an index that holds no session yet. One with
/// sessions goes on as it began.
pub(crate) fn begin(index: &Connection) -> Result<()> {
    if crate::index::file::IndexStart::recorded(index)?.is_none()
        || index.exists("SELECT EXISTS(SELECT 1 FROM session)", [])?
    {
        return Ok(());
    }
    let tx = crate::unit::Unit::begin(index)?;
    crate::meta_set(&tx, UNREAD_FILL, "1")?;
    for name in READ_INDEXES {
        tx.execute_batch(&format!("DROP INDEX IF EXISTS main.{name}"))?;
    }
    tx.commit()
}

/// Ends the fill, in the caller's transaction.
pub(crate) fn finish(tx: &Connection) -> Result<()> {
    build_indexes(tx)?;
    if !running(tx)? {
        return Ok(());
    }
    let started = std::time::Instant::now();
    let sessions: Vec<i64> = tx
        .prepare("SELECT pk FROM session")?
        .query_map([], |row| row.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    for &pk in &sessions {
        super::publish_marks(tx, pk)?;
    }
    let counter = crate::archive::bump_counter(tx)?;
    tx.execute("UPDATE session SET commit_number = ?1", [counter])?;
    tx.execute(
        "INSERT INTO summary_pending(session_pk, from_order, observed_at)
         SELECT pk, X'', last_active_at FROM session WHERE true
         ON CONFLICT(session_pk) DO UPDATE SET from_order = X'', marked = marked + 1",
        [],
    )?;
    tx.execute("DELETE FROM main.meta WHERE key = ?1", [UNREAD_FILL])?;
    crate::log!(
        info,
        "writer: the ended fill marked {} sessions in {:.3} s",
        sessions.len(),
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
    let started = std::time::Instant::now();
    for name in &missing {
        index.execute_batch(declaration(name))?;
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
    // The statements standing apart were found by reading `message`.
    for table in ["event", "tool_call"] {
        let ranges = crate::writer::key_ranges(index, table)?
            .into_iter()
            .map(|(first, last)| (table, first, last))
            .collect();
        workers.map(index, ranges, read)?;
    }
    Ok(())
}

fn missing_indexes(index: &Connection) -> Result<Vec<&'static str>> {
    let mut missing = Vec::new();
    for name in READ_INDEXES {
        if !index.exists(
            "SELECT EXISTS(SELECT 1 FROM main.sqlite_schema WHERE type = 'index' AND name = ?1)",
            [name],
        )? {
            missing.push(*name);
        }
    }
    Ok(missing)
}

/// The statement that creates the index `name`, from the table groups' SQL.
fn declaration(name: &str) -> &'static str {
    let start = format!("CREATE INDEX {name} ON ");
    crate::schema::groups::GROUPS
        .iter()
        .find_map(|group| {
            let sql = &group.sql[group.sql.find(&start)?..];
            Some(&sql[..=sql.find(';')?])
        })
        .expect("a table group declares every index left out")
}

#[cfg(test)]
mod tests;
