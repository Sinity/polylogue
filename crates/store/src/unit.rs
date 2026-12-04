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
    boundary: Boundary,
    open: bool,
}

enum Boundary {
    Transaction,
    Savepoint,
    EmptyBatch,
}

impl<'c> Unit<'c> {
    /// Earlier units need no protection when this unit starts a fresh batch.
    pub(crate) fn in_empty_batch(conn: &'c Connection) -> Self {
        debug_assert!(!conn.is_autocommit());
        Self {
            conn,
            boundary: Boundary::EmptyBatch,
            open: true,
        }
    }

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
            boundary: if nested {
                Boundary::Savepoint
            } else {
                Boundary::Transaction
            },
            open: true,
        })
    }

    pub(crate) fn commit(mut self) -> Result<()> {
        match self.boundary {
            Boundary::Savepoint => self.conn.execute_batch("RELEASE unit")?,
            Boundary::Transaction => self.conn.execute_batch("COMMIT")?,
            Boundary::EmptyBatch => {}
        }
        self.open = false;
        Ok(())
    }
}

impl Drop for Unit<'_> {
    fn drop(&mut self) {
        // SQLite ends the whole transaction itself after some failures (a
        // full disk, an interrupt): there is then nothing left to undo.
        if self.open && !self.conn.is_autocommit() {
            let _ = self.conn.execute_batch(match self.boundary {
                Boundary::Savepoint => "ROLLBACK TO unit; RELEASE unit",
                Boundary::Transaction | Boundary::EmptyBatch => "ROLLBACK",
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
