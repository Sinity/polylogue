//! One group of writes on a connection that takes effect together or not
//! at all. On a connection with no transaction open it is a transaction of
//! its own; inside the index writer's open batch
//! ([`crate::writer`], docs/architecture.md, index commits) it is a
//! savepoint, so a group that fails is undone alone and the batch goes on.
use crate::Result;
use rusqlite::Connection;

pub(crate) struct Unit<'c> {
    conn: &'c Connection,
    nested: bool,
    open: bool,
}

impl<'c> Unit<'c> {
    /// Begins the unit; a transaction of its own takes the write lock at
    /// once, since a deferred one cannot upgrade behind another writer.
    pub(crate) fn begin(conn: &'c Connection) -> Result<Self> {
        let nested = !conn.is_autocommit();
        conn.execute_batch(if nested {
            "SAVEPOINT unit"
        } else {
            "BEGIN IMMEDIATE"
        })?;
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
