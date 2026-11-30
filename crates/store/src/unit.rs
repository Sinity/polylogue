//! One group of writes on a connection that takes effect together or not
//! at all. On a connection with no transaction open it is a transaction of
//! its own; inside the index writer's open batch
//! ([`crate::writer`], docs/architecture.md, index commits) it is a
//! savepoint, so a group that fails is undone alone and the batch goes on.
use crate::Result;
use rusqlite::Connection;

/// Begins a write transaction on `conn`'s main database alone.
pub(crate) fn begin_on_main(conn: &Connection) -> Result<()> {
    conn.execute_batch("BEGIN; UPDATE main.meta SET value = value WHERE key = ''")
        .inspect_err(|_| {
            if !conn.is_autocommit() {
                let _ = conn.execute_batch("ROLLBACK");
            }
        })?;
    Ok(())
}

pub(crate) struct Unit<'c> {
    conn: &'c Connection,
    nested: bool,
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
        let nested = !conn.is_autocommit();
        if nested {
            conn.execute_batch("SAVEPOINT unit")?;
        } else {
            begin_on_main(conn)?;
        }
        Ok(Self {
            conn,
            nested,
            open: true,
        })
    }

    pub(crate) fn commit(mut self) -> Result<()> {
        self.conn.execute_batch(if self.nested {
            "RELEASE unit"
        } else {
            "COMMIT"
        })?;
        self.open = false;
        Ok(())
    }
}

impl Drop for Unit<'_> {
    fn drop(&mut self) {
        // SQLite ends the whole transaction itself after some failures (a
        // full disk, an interrupt): there is then nothing left to undo.
        if self.open && !self.conn.is_autocommit() {
            let _ = self.conn.execute_batch(if self.nested {
                "ROLLBACK TO unit; RELEASE unit"
            } else {
                "ROLLBACK"
            });
        }
    }
}

impl std::ops::Deref for Unit<'_> {
    type Target = Connection;

    fn deref(&self) -> &Connection {
        self.conn
    }
}
