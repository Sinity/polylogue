//! One group of writes on a connection that takes effect together or not
//! at all. On a connection with no transaction open it is a transaction of
//! its own. Inside an open transaction (an index batch) it joins that
//! transaction: a unit that fails before changing a row leaves the batch as
//! it was, and one that fails after rolls the whole transaction back, which
//! its writer handles as a lost batch.
//!
//! A unit inside a batch takes no savepoint. While a savepoint is open,
//! SQLite copies every existing page a statement changes into the
//! statement journal, once for the savepoint and again for each statement
//! inside it. For a large batch that is hundreds of megabytes, several
//! times the index's own growth during a rebuild. The journal is held in
//! memory (`SQLITE_STMTJRNL_SPILL` in `.cargo/config.toml`).
use crate::Result;
use rusqlite::Connection;

/// Begins a write transaction on `conn`'s main database alone.
fn begin_on_main(conn: &Connection) -> Result<()> {
    conn.execute_batch("BEGIN; UPDATE main.meta SET value = value WHERE key = ''")
        .inspect_err(|_| {
            if !conn.is_autocommit()
                && let Err(error) = conn.execute_batch("ROLLBACK")
            {
                crate::log!(error, "rollback: {error}");
            }
        })?;
    Ok(())
}

std::thread_local! {
    /// A joined unit on this thread rolled back the transaction it joined.
    static ROLLED_BACK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether a joined unit rolled back its batch since this was last asked,
/// as opposed to SQLite ending the transaction itself.
pub(crate) fn take_rolled_back() -> bool {
    ROLLED_BACK.replace(false)
}

pub(crate) struct Unit<'c> {
    conn: &'c Connection,
    /// Inside an open transaction: the connection's row changes when the
    /// unit began.
    joined: Option<u64>,
    open: bool,
}

impl<'c> Unit<'c> {
    /// Begins the unit. A transaction of its own begins as a write on the
    /// connection's main database, so it waits for the write lock like any
    /// writer (a transaction that has read cannot wait to write). It is
    /// not `BEGIN IMMEDIATE`, which begins on every attached file too: on
    /// the index writer's connection that takes the full-text files'
    /// write locks from their threads and fixes the state of the attached
    /// archive files the transaction sees.
    pub(crate) fn begin(conn: &'c Connection) -> Result<Self> {
        let joined = (!conn.is_autocommit()).then(|| conn.total_changes());
        if joined.is_none() {
            crate::activity::statements::profile_start(|| begin_on_main(conn))?;
        }
        Ok(Self {
            conn,
            joined,
            open: true,
        })
    }

    /// Hand the first unit's transaction to the batch writer. Later units
    /// already belong to that same transaction.
    pub(crate) fn release_into_batch(mut self) -> Result<()> {
        self.open = false;
        Ok(())
    }

    pub(crate) fn commit(mut self) -> Result<()> {
        if self.joined.is_some() {
            return self.release_into_batch();
        }
        self.conn.execute_batch("COMMIT")?;
        self.open = false;
        Ok(())
    }
}

impl Drop for Unit<'_> {
    fn drop(&mut self) {
        // SQLite ends the whole transaction itself after some failures (a
        // full disk, an interrupt): there is then nothing left to undo.
        if !self.open || self.conn.is_autocommit() {
            return;
        }
        // A joined unit that changed nothing leaves its batch whole; one
        // that changed rows cannot be separated from its batch.
        match self.joined {
            None => {
                if let Err(error) = self.conn.execute_batch("ROLLBACK") {
                    crate::log!(error, "rollback: {error}");
                }
            }
            Some(before) if self.conn.total_changes() != before => {
                if let Err(error) = self.conn.execute_batch("ROLLBACK") {
                    crate::log!(error, "rollback: {error}");
                }
                ROLLED_BACK.set(true);
            }
            Some(_) => {}
        }
    }
}

impl std::ops::Deref for Unit<'_> {
    type Target = Connection;

    fn deref(&self) -> &Connection {
        self.conn
    }
}

#[cfg(test)]
mod tests;
