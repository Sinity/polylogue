//! Commit numbers order work within an archive file. Two copies can
//! have the same number after accepting different writes. An index that
//! moves between homes must also name the native commits it took in.

use crate::ConnExt as _;
use crate::paths::HomePaths;
use crate::source::{self, ArchiveSchema};
use crate::{Result, StoreError};
use rusqlite::Connection;

pub(crate) const SCHEMA: &str = "CREATE TABLE commit_identity (
    commit_number INTEGER PRIMARY KEY,
    identity BLOB NOT NULL CHECK(length(identity) = 16)
) STRICT;
INSERT INTO commit_identity(commit_number, identity)
VALUES (coalesce((SELECT CAST(value AS INTEGER) FROM meta WHERE key='commit_number'), 0), randomblob(16));";

const INPUTS: &str = "inputs_commit_identity";
const AUTHORED: &str = "authored_commit_identity";
const EMPTY: &str = "empty";

pub(super) fn record(conn: &Connection, schema: ArchiveSchema, number: u64) -> Result<()> {
    if matches!(schema, ArchiveSchema::Inputs | ArchiveSchema::Authored) {
        conn.execute(
            &format!(
                "INSERT INTO {}.commit_identity(commit_number, identity) VALUES (?1, randomblob(16))",
                schema.name(),
            ),
            [number],
        )?;
    }
    Ok(())
}

/// A new derived generation starts with an authenticated empty prefix.
/// An older index cannot acquire a seal for rows it already held.
pub(crate) fn start(index: &Connection) -> Result<()> {
    crate::meta_set(index, INPUTS, EMPTY)?;
    crate::meta_set(index, AUTHORED, EMPTY)
}

pub(crate) fn follow(index: &Connection, schema: ArchiveSchema, number: u64) -> Result<()> {
    let key = index_key(schema);
    if crate::meta_get(index, key)?.is_some() {
        let identity = at(index, schema, number)?.ok_or_else(|| {
            StoreError::stored_data(format!("{} commit {number} has no identity", schema.name()))
        })?;
        crate::meta_set(index, key, identity)?;
    }
    Ok(())
}

/// The candidate and the owner must agree on each file's accepted prefix.
/// Queries and vectors are not taken in by an index generation.
pub(super) fn verify(
    index: &Connection,
    paths: &HomePaths,
    position: super::Position,
) -> Result<()> {
    let conn = Connection::open_in_memory()?;
    source::attach(
        &conn,
        paths,
        &[ArchiveSchema::Inputs, ArchiveSchema::Authored],
    )?;
    for (schema, number) in [
        (ArchiveSchema::Inputs, position.inputs),
        (ArchiveSchema::Authored, position.authored),
    ] {
        let sealed = crate::meta_get(index, index_key(schema))?;
        let actual = at(&conn, schema, number)?;
        if sealed.is_none() || sealed != actual {
            return Err(StoreError::invalid(format!(
                "the prepared index's {} commit {number} does not match this archive's history",
                schema.name(),
            )));
        }
    }
    Ok(())
}

fn index_key(schema: ArchiveSchema) -> &'static str {
    match schema {
        ArchiveSchema::Inputs => INPUTS,
        ArchiveSchema::Authored => AUTHORED,
        _ => unreachable!("an index follows inputs and authored history"),
    }
}

fn at(conn: &Connection, schema: ArchiveSchema, number: u64) -> Result<Option<String>> {
    if number == 0 {
        return Ok(Some(EMPTY.into()));
    }
    conn.scalar_optional(
        &format!(
            "SELECT hex(identity) FROM {}.commit_identity WHERE commit_number=?1",
            schema.name(),
        ),
        [number],
    )
}
