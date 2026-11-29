//! The index writer's map from content hash to row key, for texts and
//! content groups (layout/WRITE-PATH.md 2.6). The writer is the only
//! writer of both tables, so the map it keeps is the table's own answer
//! without a lookup, and `text` needs no index on its hash: uniqueness of
//! `text.hash` is kept here. `content_group` keeps its unique index, which
//! the map saves a probe of.
//!
//! A transaction takes the map with its change record
//! ([`crate::change_summary::ChangeSummary`]) and the writer takes it back
//! only once the transaction has committed; a transaction that fails drops
//! the map with its record, and the next one loads it again from the table.

use crate::Result;
use rusqlite::Connection;
use std::collections::HashMap;

/// Text and content group keys by hash, as the committed tables plus the
/// open transaction's own writes hold them.
#[derive(Debug, Default)]
pub(crate) struct KeysByHash {
    texts: HashMap<[u8; 32], i64>,
    groups: HashMap<[u8; 32], i64>,
}

impl KeysByHash {
    /// Reads every text and content group key (one scan of each table).
    pub(crate) fn load(conn: &Connection) -> Result<Self> {
        Ok(Self {
            texts: keys(conn, "SELECT hash, id FROM text")?,
            groups: keys(conn, "SELECT hash, id FROM content_group")?,
        })
    }

    pub(crate) fn text(&self, hash: &[u8; 32]) -> Option<i64> {
        self.texts.get(hash).copied()
    }

    pub(crate) fn text_added(&mut self, hash: [u8; 32], id: i64) {
        self.texts.insert(hash, id);
    }

    pub(crate) fn text_removed(&mut self, hash: &[u8; 32]) {
        self.texts.remove(hash);
    }

    pub(crate) fn group(&self, hash: &[u8; 32]) -> Option<i64> {
        self.groups.get(hash).copied()
    }

    pub(crate) fn group_added(&mut self, hash: [u8; 32], id: i64) {
        self.groups.insert(hash, id);
    }

    pub(crate) fn group_removed(&mut self, hash: &[u8; 32]) {
        self.groups.remove(hash);
    }
}

fn keys(conn: &Connection, sql: &str) -> Result<HashMap<[u8; 32], i64>> {
    let mut statement = conn.prepare(sql)?;
    let mut rows = statement.query([])?;
    let mut out = HashMap::new();
    while let Some(row) = rows.next()? {
        let hash: [u8; 32] = row.get(0)?;
        out.insert(hash, row.get(1)?);
    }
    Ok(out)
}
