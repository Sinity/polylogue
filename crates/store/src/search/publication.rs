//! The search files pinned by an ordinary reader. Each file advances its
//! revision in the transaction that changes its postings and rank statistics.

use super::files::ID;
use crate::{ConnExt as _, Result, StoreError, paths::HomePaths};
use rusqlite::{Connection, Transaction};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SearchPosition {
    pub set: String,
    pub output: u64,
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

pub(crate) fn position(conn: &Connection) -> Result<Option<SearchPosition>> {
    // In-memory fixtures have no independently published files.
    let Some(set) = crate::meta_get(conn, ID)? else {
        return Ok(None);
    };
    let output = conn.scalar("SELECT revision FROM output.search_file", [])?;
    let prose = conn.scalar("SELECT pl_prose_revision()", [])?;
    Ok(Some(SearchPosition { set, output, prose }))
}

/// The snapshot lock keeps the output commit out of snapshot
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
