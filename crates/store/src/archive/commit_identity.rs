//! Commit numbers order work within an archive file. Two copies can
//! have the same number after accepting different writes. An index that
//! stays in place needs the same proof as one moved between homes.

use super::Position;
use crate::ConnExt as _;
use crate::source::ArchiveSchema;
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

/// Only an empty generation may start without consulting the archive.
pub(crate) fn start(index: &Connection) -> Result<()> {
    for key in [INPUTS, AUTHORED] {
        index.execute(
            "INSERT INTO main.meta(key,value) VALUES (?1,'0 empty')",
            [key],
        )?;
    }
    Ok(())
}

/// The highest snapshot used, even when contiguous progress is still behind.
/// Only a matching identity at this exact position proves the earlier prefix.
fn proven(
    index: &Connection,
    source: &Connection,
    schema: ArchiveSchema,
    head: u64,
) -> Result<Option<u64>> {
    let Some(value) = crate::meta_get(index, index_key(schema))? else {
        return Ok(None);
    };
    let Some((number, identity)) = value.split_once(' ') else {
        return Ok(None);
    };
    let Ok(number) = number.parse::<u64>() else {
        return Ok(None);
    };
    if number > head || at(source, schema, number)?.as_deref() != Some(identity) {
        return Ok(None);
    }
    Ok(Some(number))
}

/// Extend the proof in the same transaction as the derived rows. Both
/// connections still hold their snapshots. Never replace an absent or
/// divergent proof with the identity of the archive now beside the index.
pub(crate) fn advance(
    index: &Connection,
    source: &Connection,
    schema: ArchiveSchema,
    head: u64,
) -> Result<()> {
    debug_assert!(!index.is_autocommit() && !source.is_autocommit());
    let previous = proven(index, source, schema, head)?.ok_or_else(|| {
        StoreError::stored_data(format!("unproven {} index history", schema.name()))
    })?;
    if head > previous {
        let identity = at(source, schema, head)?.ok_or_else(|| {
            StoreError::stored_data(format!("{} commit {head} has no identity", schema.name()))
        })?;
        crate::meta_set(index, index_key(schema), format!("{head} {identity}"))?;
    }
    Ok(())
}

/// The interval is scheduling state only. Its entire suffix must already
/// be covered, as must both contiguous cursors. Queries and vectors are
/// never inputs to an index generation.
pub(crate) fn matches(
    index: &Connection,
    source: &Connection,
    progress: Position,
    head: Position,
) -> Result<bool> {
    let required = match crate::writer::taking_in(index) {
        Ok(None) => progress.inputs,
        Ok(Some((through, below))) if progress.inputs < below && below < through => through,
        Ok(Some(_)) | Err(StoreError::StoredValue { .. }) => return Ok(false),
        Err(error) => return Err(error),
    };
    Ok(proven(index, source, ArchiveSchema::Inputs, head.inputs)?
        .is_some_and(|number| number >= required)
        && proven(index, source, ArchiveSchema::Authored, head.authored)?
            .is_some_and(|number| number >= progress.authored))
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
