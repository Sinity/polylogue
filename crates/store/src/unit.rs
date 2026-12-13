//! One group of writes on a connection that takes effect together or not
//! at all. On a connection with no transaction open it is a transaction of
//! its own. The first parse can roll back a newly opened index batch in
//! full. Subsequent units use savepoints to preserve their predecessors.
use crate::Result;
use rusqlite::Connection;

/// Begins a write transaction on `conn`'s main database alone.
fn begin_on_main(conn: &Connection) -> Result<()> {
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
            conn.prepare_cached("SAVEPOINT unit")?.execute([])?;
        } else {
            begin_on_main(conn)?;
        }
        Ok(Self {
            conn,
            nested,
            open: true,
        })
    }

    /// Hand the first unit's transaction to the batch writer. Later units
    /// release their savepoint into that same transaction.
    pub(crate) fn release_into_batch(mut self) -> Result<()> {
        if self.nested {
            self.conn.prepare_cached("RELEASE unit")?.execute([])?;
        }
        self.open = false;
        Ok(())
    }

    pub(crate) fn commit(mut self) -> Result<()> {
        if self.nested {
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
        // If the savepoint cannot be restored, the outer transaction
        // cannot safely publish any of its units.
        if !self.nested
            || self
                .conn
                .execute_batch("ROLLBACK TO unit; RELEASE unit")
                .is_err()
        {
            let _ = self.conn.execute_batch("ROLLBACK");
        }
    }
}

impl std::ops::Deref for Unit<'_> {
    type Target = Connection;

    fn deref(&self) -> &Connection {
        self.conn
    }
}
