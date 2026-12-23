//! The search files pinned by an ordinary reader. Each file advances its
//! revision in the transaction that changes its postings and rank statistics.

use super::files::{FILES, ID, schema};
use crate::{ConnExt as _, Result, StoreError, paths::HomePaths};
use rusqlite::{Connection, Transaction};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SearchPosition {
    pub set: String,
    pub revisions: [u64; FILES],
    pub prose: u64,
}

/// Pins the full-text files while the reader holds the snapshot lock.
pub(crate) fn pin(conn: &Connection) -> Result<bool> {
    if !super::files::attached(conn)? {
        return Ok(true);
    }
    crate::fault::check("search.before_pin", conn.path().unwrap_or_default())?;
    conn.scalar::<bool>("SELECT pl_prose_pin()", [])?;
    super::files::matches_selected(conn)
}

/// Lets go of the prose entries a finished read held, whose files a merge
/// may since have replaced.
pub(crate) fn release(conn: &Connection) -> Result<()> {
    if super::files::attached(conn)? {
        conn.scalar::<bool>("SELECT pl_prose_release()", [])?;
    }
    Ok(())
}

fn has_revision(conn: &Connection, schema: &str) -> Result<bool> {
    conn.scalar(
        "SELECT EXISTS(SELECT 1 FROM pragma_table_info('search_file', ?1) WHERE name = 'revision')",
        [schema],
    )
}

/// Upgrade an existing derived file in place. Its prior contents are the
/// baseline at revision zero, including for readers that already pinned it.
pub(crate) fn prepare(conn: &Connection, paths: &HomePaths) -> Result<()> {
    if !has_revision(conn, "main")? {
        let _publication = crate::snapshot_lock::hold(paths)?;
        conn.execute_batch(
            "ALTER TABLE search_file ADD COLUMN revision INTEGER NOT NULL DEFAULT 0
             CHECK (revision >= 0)",
        )?;
    }
    Ok(())
}

pub(crate) fn position(conn: &Connection) -> Result<Option<SearchPosition>> {
    // In-memory fixtures have no independently published files.
    let Some(set) = crate::meta_get(conn, ID)? else {
        return Ok(None);
    };
    let mut revisions = [0; FILES];
    for (number, revision) in revisions.iter_mut().enumerate() {
        let schema = schema(number);
        if has_revision(conn, &schema)? {
            *revision = conn.scalar(&format!("SELECT revision FROM {schema}.search_file"), [])?;
        }
    }
    let prose = conn.scalar("SELECT pl_prose_revision()", [])?;
    Ok(Some(SearchPosition {
        set,
        revisions,
        prose,
    }))
}

/// Only full-text statements consult these independently committed files.
/// Each names every file by the schema it is attached under.
pub(crate) fn reads_postings(sql: &str) -> bool {
    sql.contains(&format!("{}.", schema(0))) || sql.contains(super::PROSE_CALL)
}

/// Whether a compiled relation can consume corpus-wide relevance scores.
pub(crate) fn ranks_postings(sql: &str) -> bool {
    sql.contains(&format!("{}(", super::rank::NAME)) || sql.contains(super::PROSE_RANK)
}

/// The snapshot lock keeps the shard commits out of snapshot
/// capture. Tokenization and checkpoints stay outside it.
pub(crate) fn commit(tx: Transaction<'_>, paths: &HomePaths) -> Result<()> {
    if tx.execute("UPDATE search_file SET revision = revision + 1", [])? != 1 {
        return Err(StoreError::stored_data(
            "the full-text file has no unique identity",
        ));
    }
    let _publication = crate::snapshot_lock::hold_with_wait(paths, || {
        crate::fault::check("search.waiting_for_snapshot", tx.path().unwrap_or_default())
    })?;
    tx.commit()?;
    Ok(())
}
