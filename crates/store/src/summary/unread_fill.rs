//! The first fill of an index nobody reads until it is selected: one built
//! beside the serving index, or prepared on an archive copy. Its batches
//! only store what the inputs state. Its end composes every session once
//! from those statements, range by range ([`Stage`]), and its last
//! transaction computes the marks transcripts and folds read, builds the
//! indexes only reads use, which the fill leaves out, queues all prose for
//! search, and marks every session, whose fold then publishes its transcript once
//! ([`super::lines::unpublished`]). The result is the one the same
//! statements give transaction by transaction.

use crate::{ConnExt as _, Result};
use rusqlite::Connection;

/// The [`Stage`] in the index's meta while such a fill runs, across restarts.
const UNREAD_FILL: &str = "unread_fill";

/// How far such a fill has come. A batch that commits after composition
/// began composes what it changes, as in any index: the ranges still to
/// come then find those rows as they would write them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Stage {
    /// Batches store statements and compose nothing.
    Storing,
    /// The messages first stated up to this statement are composed.
    Messages(i64),
    /// Every message is, and the events first stated up to this statement.
    Events(i64),
    /// Everything is composed.
    Composed,
}

/// The stage of the fill, while one runs.
pub(crate) fn stage(index: &Connection) -> Result<Option<Stage>> {
    crate::meta_get(index, UNREAD_FILL)?
        .map(|stage| serde_json::from_str(&stage).map_err(crate::StoreError::from))
        .transpose()
}

/// Whether a batch composes what it changes, rather than leaving it to the
/// end of the fill.
pub(crate) fn composes(index: &Connection) -> Result<bool> {
    Ok(stage(index)? != Some(Stage::Storing))
}

pub(crate) fn set_stage(tx: &Connection, stage: Stage) -> Result<()> {
    crate::meta_set(tx, UNREAD_FILL, serde_json::to_string(&stage)?)
}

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
    set_stage(&tx, Stage::Storing)?;
    for name in READ_INDEXES {
        tx.execute_batch(&format!("DROP INDEX IF EXISTS main.{name}"))?;
    }
    for name in PROSE_TRIGGERS {
        tx.execute_batch(&format!("DROP TRIGGER IF EXISTS main.{name}"))?;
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
    for name in PROSE_TRIGGERS {
        // A build that made the search group anew during the fill has them.
        tx.execute_batch(&format!("DROP TRIGGER IF EXISTS main.{name}"))?;
        tx.execute_batch(declaration("TRIGGER", name, "\nEND;"))?;
    }
    crate::search::prose::queue::refill(tx)?;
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
        index.execute_batch(declaration("INDEX", name, ";"))?;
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

/// The statement that creates the index or trigger `name`, from the table
/// groups' SQL.
fn declaration(what: &str, name: &str, end: &str) -> &'static str {
    let start = format!("CREATE {what} {name}");
    crate::schema::groups::GROUPS
        .iter()
        .find_map(|group| {
            let (at, _) = group
                .sql
                .match_indices(&start)
                .find(|(at, _)| group.sql[at + start.len()..].starts_with(char::is_whitespace))?;
            let sql = &group.sql[at..];
            Some(&sql[..sql.find(end)? + end.len()])
        })
        .expect("a table group declares everything a fill leaves out")
}

#[cfg(test)]
mod tests;
