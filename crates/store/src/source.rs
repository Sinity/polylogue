//! The archive files as other connections see them: each attached under its
//! schema name (`inputs`, `authored`, `queries`, `vectors`), every archive
//! table named `<schema>.<table>` in SQL, and the SQL helpers over
//! `inputs.observation` that decide how an imported input is parsed.
use crate::ConnExt as _;
use crate::OptionExt as _;
use crate::paths::HomePaths;
use crate::{Result, StoreError};
use rusqlite::{Connection, OptionalExtension};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
mod confirmed;

/// One archive file, by the schema name it is attached under.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ArchiveSchema {
    Inputs,
    Authored,
    Queries,
    Vectors,
}

impl ArchiveSchema {
    pub const ALL: [ArchiveSchema; 4] =
        [Self::Inputs, Self::Authored, Self::Queries, Self::Vectors];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Inputs => "inputs",
            Self::Authored => "authored",
            Self::Queries => "queries",
            Self::Vectors => "vectors",
        }
    }

    pub fn path(self, paths: &HomePaths) -> PathBuf {
        match self {
            Self::Inputs => paths.inputs_db(),
            Self::Authored => paths.authored_db(),
            Self::Queries => paths.queries_db(),
            Self::Vectors => paths.vectors_db(),
        }
    }
}

/// Attaches archive files read-only under their schema names.
pub fn attach(conn: &Connection, paths: &HomePaths, schemas: &[ArchiveSchema]) -> Result<()> {
    for schema in schemas {
        attach_readonly(conn, &schema.path(paths), *schema)?;
    }
    Ok(())
}

pub(crate) fn attach_readonly(conn: &Connection, path: &Path, schema: ArchiveSchema) -> Result<()> {
    // SQLite treats the path of a file URI as encoded, even when the URI
    // is bound as a parameter. The archive path is a literal filename.
    let mut uri = String::from("file:");
    for &byte in path.as_os_str().as_encoded_bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'_') {
            uri.push(char::from(byte));
        } else {
            write!(uri, "%{byte:02X}").expect("writing to a string");
        }
    }
    uri.push_str("?mode=ro");
    conn.execute(
        "ATTACH DATABASE ?1 AS ?2",
        rusqlite::params![uri, schema.name()],
    )?;
    Ok(())
}

/// Attaches one archive file writable under its schema name, in WAL with
/// every commit synced. A writer's connection is an in-memory main plus this,
/// so its SQL names the file's tables as every reader does.
pub fn attach_writable(conn: &Connection, paths: &HomePaths, schema: ArchiveSchema) -> Result<()> {
    attach_unopened(conn, paths, schema)?;
    use_log(conn, schema.name())
}

/// Attaches one archive file writable with its journal mode untouched, so
/// [`crate::schema::archive_file::open`] checks its format before anything
/// changes the file; that open switches it to WAL once it is accepted.
pub(crate) fn attach_unopened(
    conn: &Connection,
    paths: &HomePaths,
    schema: ArchiveSchema,
) -> Result<()> {
    // Request a device-cache flush for durable commits and before SQLite
    // recycles a durable WAL frame. NORMAL writers sync after publishing.
    if cfg!(target_os = "macos") {
        conn.pragma_update(None, "fullfsync", true)?;
        conn.pragma_update(None, "checkpoint_fullfsync", true)?;
    }
    let path = schema.path(paths);
    let path = path
        .to_str()
        .ok_or_else(|| StoreError::Invalid(format!("{} is not UTF-8", path.display())))?;
    conn.execute(
        "ATTACH DATABASE ?1 AS ?2",
        rusqlite::params![path, schema.name()],
    )?;
    conn.pragma_update(None, "foreign_keys", true)?;
    Ok(())
}

/// Puts the attached file `name` in WAL with every commit synced.
pub(crate) fn use_log(conn: &Connection, name: &str) -> Result<()> {
    conn.execute_batch(&format!(
        "PRAGMA {name}.journal_mode=WAL; PRAGMA {name}.synchronous=FULL;"
    ))?;
    Ok(())
}

/// The attached archive schemas of `conn`.
fn attached(conn: &Connection) -> Result<Vec<ArchiveSchema>> {
    let names: Vec<String> = conn
        .prepare("SELECT name FROM pragma_database_list")?
        .query_map([], |row| row.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    Ok(ArchiveSchema::ALL
        .into_iter()
        .filter(|schema| names.iter().any(|name| name == schema.name()))
        .collect())
}

/// `meta.commit_number` of one attached archive file; 0 before its first commit.
pub fn commit_number(conn: &Connection, schema: ArchiveSchema) -> Result<u64> {
    let value: Option<String> = conn.scalar_optional(
        &format!(
            "SELECT value FROM {}.meta WHERE key='commit_number'",
            schema.name()
        ),
        [],
    )?;
    value.map_or(Ok(0), |value| {
        value.parse::<u64>().map_err(|_| {
            StoreError::stored_data(format!("{}: commit_number is not a count", schema.name()))
        })
    })
}

/// The first statement of a read transaction: reads each attached archive
/// file's commit number, which starts SQLite's read snapshot on every one of
/// them at once, and returns them as the read's archive position.
pub fn pin(conn: &Connection) -> Result<crate::archive::Position> {
    let mut position = crate::archive::Position::default();
    for schema in attached(conn)? {
        let number = commit_number(conn, schema)?;
        match schema {
            ArchiveSchema::Inputs => position.inputs = number,
            ArchiveSchema::Authored => position.authored = number,
            ArchiveSchema::Queries => position.queries = number,
            ArchiveSchema::Vectors => {}
        }
    }
    Ok(position)
}

/// The format an import read its input as, on an observation aliased `o`.
pub(crate) const IMPORT_FORMAT: &str = "json_extract(o.details_json, '$.import_format')";

/// The observations aliased `o` that state an import format.
pub(crate) const STATES_IMPORT_FORMAT: &str = "o.kind = 'imported' AND json_valid(o.details_json)
    AND json_type(o.details_json, '$.import_format') = 'text'";

/// Which of an input's stated import formats its chains are parsed as: a
/// recognized format before the kept-file one, then the newest observation.
/// An input never has two recognized formats (`check_import_format`).
pub(crate) const IMPORT_FORMAT_ORDER: &str = "(json_extract(o.details_json, '$.import_format') = 'export-file'), o.commit_number DESC, o.id DESC";

/// The source state a capture read samples before provider I/O: the stored
/// observation at `source`. An inputs file with no commit yet leaves it
/// unknown only when it already holds inputs.
pub(crate) fn snapshot(
    conn: &Connection,
    source: &crate::source_read::SourceSelector,
) -> Result<crate::source_read::SourceSnapshot> {
    use crate::source_read::SourceStatus;
    let (mut status, confirmed) = confirmed::confirmed_source(conn, source)?;
    if commit_position(conn)?.is_none() && status == SourceStatus::Ready {
        status = SourceStatus::MissingEvidence;
    }
    Ok(crate::source_read::SourceSnapshot { status, confirmed })
}

/// The inputs file's commit number, or 0 when it holds no input yet; none
/// when it holds inputs but no commit number.
fn commit_position(conn: &Connection) -> Result<Option<u64>> {
    let position: Option<String> = conn.scalar_optional(
        "SELECT value FROM inputs.meta WHERE key='commit_number'",
        [],
    )?;
    if let Some(position) = position {
        return position.parse::<u64>().map(Some).map_err(|_| {
            StoreError::stored_data("inputs commit number is not a nonnegative integer")
        });
    }
    let empty: bool = conn.scalar("SELECT NOT EXISTS(SELECT 1 FROM inputs.input)", [])?;
    Ok(empty.then_some(0))
}

/// A chain's length: that of its latest revision. A chain's revisions never
/// get shorter (the capture writer refuses a step that would make one
/// shorter), so this is also its longest. Every reader takes a chain's
/// length from here or from [`chain_length_sql`].
pub(crate) fn chain_length(conn: &Connection, input: &str, chain: i64) -> Result<Option<u64>> {
    let length: Option<i64> = conn.scalar_optional(
        &format!("SELECT {}", chain_length_sql("?1", "?2")),
        rusqlite::params![input, chain],
    )?;
    length
        .map(|length| {
            u64::try_from(length).map_err(|_| StoreError::stored(0, "negative revision length"))
        })
        .transpose()
}

/// The SQL expression of [`chain_length`] for the chain `chain` of input
/// `input` (SQL expressions); NULL for a chain with no revision.
pub(crate) fn chain_length_sql(input: &str, chain: &str) -> String {
    format!(
        "(SELECT length FROM inputs.revision WHERE input = {input} AND chain = {chain}
          ORDER BY number DESC LIMIT 1)"
    )
}

/// The inputs commit by which every stored extent covering the requested
/// prefix was committed. A zero-length prefix covers no extent, so it is
/// committed when the chain's earliest revision was; None when the chain has
/// no revision, or when its extents do not cover the prefix.
pub(crate) fn committed_through(
    conn: &Connection,
    input: &str,
    chain: i64,
    through: u64,
) -> Result<Option<u64>> {
    let through = i64::try_from(through)
        .map_err(|_| StoreError::internal("source position exceeds SQLite's integer range"))?;
    // A chain only grows, its extents placed one after another and each
    // committed no earlier than the one before: the commit through a byte
    // is that of the extent holding the byte before it, found in one probe.
    let last: Option<(i64, i64, i64)> = conn
        .prepare_cached(
            "SELECT chain_offset,length,commit_number FROM inputs.extent
             WHERE input=?1 AND chain=?2 AND chain_offset<?3 ORDER BY chain_offset DESC LIMIT 1",
        )?
        .query_row(rusqlite::params![input, chain, through], |row| {
            Ok((row.get(0)?, row.get(1)?, row.get(2)?))
        })
        .optional()?;
    if let Some((offset, length, position)) = last {
        if length < 0 {
            return Err(StoreError::stored(1, "negative source extent length"));
        }
        if position < 0 {
            return Err(StoreError::stored(2, "negative source commit position"));
        }
        let end = offset
            .checked_add(length)
            .or_stored("source extent endpoint overflow")?;
        return Ok((end >= through).then_some(position as u64));
    }
    if through == 0 {
        let position: Option<i64> = conn.scalar(
            "SELECT min(commit_number) FROM inputs.revision WHERE input=?1 AND chain=?2",
            rusqlite::params![input, chain],
        )?;
        return position
            .map(|position| {
                u64::try_from(position)
                    .map_err(|_| StoreError::stored(0, "negative source commit position"))
            })
            .transpose();
    }
    Ok(None)
}

/// The commit and location that captured a chain's prefix through `through`:
/// the input's latest observation committed with or before its last byte.
/// An append at an unchanged location records none of its own.
pub(crate) fn parse_commit(
    conn: &Connection,
    input: &str,
    chain: i64,
    through: u64,
) -> Result<crate::wire_shapes::ParseCommit> {
    let sequence = committed_through(conn, input, chain, through)?
        .ok_or_else(|| StoreError::internal("a parse has no committed source prefix"))?;
    let sequence = i64::try_from(sequence).map_err(|_| {
        StoreError::internal("source commit position exceeds SQLite's integer range")
    })?;
    let observation = conn
        .query_row(
            "SELECT o.id,o.seen_at FROM inputs.observation o WHERE o.input=?1 AND o.commit_number<=?2
             ORDER BY o.commit_number DESC, o.id DESC LIMIT 1",
            rusqlite::params![input, sequence],
            |row| <(_, _)>::try_from(row),
        )
        .optional()?;
    let (observation, observed_at_ms) =
        observation.map_or((None, None), |(id, time)| (Some(id), Some(time)));
    Ok(crate::wire_shapes::ParseCommit {
        sequence,
        id: None,
        observation,
        observed_at_ms,
    })
}

#[cfg(test)]
mod tests;
