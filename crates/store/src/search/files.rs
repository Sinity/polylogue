//! The full-text files of an index (docs/search.md: Index maintenance).
//! An index's entries are split among [`FILES`] SQLite files by text key.
//! They live in `index/search/<id>/` ([`crate::paths::HomePaths::search_dir`]),
//! named by the index's meta `search_files`: moving the index file never
//! moves them, and the name commits with the index. Opening an index checks
//! that each file has its search set's identity and the number matching its
//! name. A set leaves after the index that named it; one left by a crash
//! between the two is removed at the next open ([`sweep`]).
//!
//! Every connection opened on an index attaches its files as `search_0` …
//! ([`attach`]).

use crate::ConnExt as _;
use crate::paths::HomePaths;
use crate::{Result, StoreError};
use rusqlite::Connection;
use std::path::{Path, PathBuf};

/// How many files hold an index's entries. Results do not depend on it.
pub(crate) const FILES: usize = 4;

/// The schema of one file.
pub(crate) const SCHEMA: &str = include_str!("../schema/search.sql");

/// The meta key naming an index's set of full-text files.
const META: &str = "search_files";
const ID: &str = "search_set";

/// The value of [`META`] for an index held in memory: its files are
/// in-memory databases attached to its one connection.
const IN_MEMORY: &str = ":memory:";

/// The file holding text `id`'s entries. A search thread selects its
/// file's queue rows by the same rule in SQL
/// ([`crate::text_rows::pending_entries`]).
#[cfg(any(test, feature = "fixture"))]
pub(crate) fn file_of(id: i64) -> usize {
    id.rem_euclid(FILES as i64) as usize
}

/// The schema name file `n` is attached under.
pub(crate) fn schema(n: usize) -> String {
    format!("search_{n}")
}

/// The archive home of an index file: index files live one directory below
/// it (`index/index.db`, `scratch/catch-up.db`).
fn home_of(index: &Path) -> Option<HomePaths> {
    Some(HomePaths::of(index.parent()?.parent()?))
}

/// The path of the main database `conn` has open, or `None` in memory.
fn main_path(conn: &Connection) -> Option<PathBuf> {
    conn.path()
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
}

/// The set named in the index meta of `conn`, when its main database is an
/// index.
fn named(conn: &Connection) -> Result<Option<String>> {
    if !conn.exists(
        "SELECT EXISTS(SELECT 1 FROM main.sqlite_schema WHERE type='table' AND name='meta')",
        [],
    )? {
        return Ok(None);
    }
    conn.scalar_optional("SELECT value FROM main.meta WHERE key=?1", [META])
}

/// The paths of the files of the index `conn` has open, or `None` when it
/// has none or holds them in memory.
pub(crate) fn paths(conn: &Connection) -> Result<Option<Vec<PathBuf>>> {
    let Some(name) = named(conn)? else {
        return Ok(None);
    };
    if name == IN_MEMORY {
        return Ok(None);
    }
    let index = main_path(conn).ok_or_else(|| {
        StoreError::Invalid("an index in memory names full-text files on disk".into())
    })?;
    Ok(Some(paths_in(&index, &name)?))
}

fn paths_in(index: &Path, name: &str) -> Result<Vec<PathBuf>> {
    if !valid_name(name) {
        return Err(StoreError::stored_data(
            "the index names an invalid full-text set",
        ));
    }
    let home =
        home_of(index).ok_or_else(|| StoreError::Invalid("an index file has no home".into()))?;
    Ok((0..FILES).map(|n| home.search_file(name, n)).collect())
}

/// A set's name: 32 hex digits.
fn valid_name(name: &str) -> bool {
    name.len() == 32 && name.bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// Names and creates the full-text files of a new index, in the transaction
/// that creates its schema.
pub(crate) fn create(conn: &Connection) -> Result<()> {
    let Some(index) = main_path(conn) else {
        crate::meta_set(conn, META, IN_MEMORY)?;
        return Ok(());
    };
    let id = uuid::Uuid::now_v7().simple().to_string();
    let files = paths_in(&index, &id)?;
    let dir = files[0].parent().expect("a file in the directory");
    std::fs::create_dir_all(dir)?;
    for (number, path) in files.iter().enumerate() {
        let file = Connection::open(path)?;
        file.pragma_update(None, "journal_mode", "wal")?;
        file.execute_batch(SCHEMA)?;
        file.execute(
            "INSERT INTO search_file(id, number) VALUES (?1, ?2)",
            rusqlite::params![id, number],
        )?;
        drop(file);
        std::fs::File::open(path)?.sync_all()?;
    }
    std::fs::File::open(dir)?.sync_all()?;
    if let Some(parent) = dir.parent() {
        std::fs::File::open(parent)?.sync_all()?;
    }
    crate::meta_set(conn, ID, &id)?;
    crate::meta_set(conn, META, &id)?;
    Ok(())
}

/// Gives the index `conn` has open (writable, with no transaction open) a
/// new empty full-text set in place of one that is missing or does not
/// match it, and queues the `search` group's recompute, which fills the new
/// set (layout/OPEN.md step 6): the index's other groups keep serving. The
/// old set is removed by the next [`sweep`]. Attaches the new files.
pub(crate) fn replace(conn: &Connection) -> Result<()> {
    for n in 0..FILES {
        let name = schema(n);
        if conn.exists(
            "SELECT EXISTS(SELECT 1 FROM pragma_database_list WHERE name=?1)",
            [&name],
        )? {
            conn.execute("DETACH DATABASE ?1", [&name])?;
        }
    }
    let tx = rusqlite::Transaction::new_unchecked(conn, rusqlite::TransactionBehavior::Immediate)?;
    create(&tx)?;
    crate::writer::queue_recompute(&tx, "search")?;
    tx.commit()?;
    attach(conn)
}

/// Checks the files attached to an index against the set it created.
pub(crate) fn verify_identity(conn: &Connection) -> Result<()> {
    let id = crate::meta_get(conn, ID)?
        .ok_or_else(|| StoreError::stored_data("the index names no full-text set"))?;
    for number in 0..FILES {
        let valid: bool = conn.scalar(
            &format!(
                "SELECT count(*) = 1 AND coalesce(min(id = ?1 AND number = ?2), 0)
                      FROM {}.search_file",
                schema(number)
            ),
            rusqlite::params![id, number],
        )?;
        if !valid {
            return Err(StoreError::stored_data(format!(
                "full-text file {number} does not belong at that position in the index"
            )));
        }
    }
    Ok(())
}

/// Whether `conn` has its index's files attached.
pub(crate) fn attached(conn: &Connection) -> Result<bool> {
    conn.exists(
        "SELECT EXISTS(SELECT 1 FROM pragma_database_list WHERE name=?1)",
        [schema(0)],
    )
}

/// Attaches the full-text files of the index `conn` has open, and the
/// functions that rank over them. Nothing happens for a database that is
/// not an index or whose files are already attached. A file that is
/// missing is an error: an index's files leave only after it.
pub(crate) fn attach(conn: &Connection) -> Result<()> {
    let Some(name) = named(conn)? else {
        return Ok(());
    };
    if attached(conn)? {
        return Ok(());
    }
    if name == IN_MEMORY {
        for n in 0..FILES {
            conn.execute("ATTACH DATABASE ':memory:' AS ?1", [schema(n)])?;
            conn.execute_batch(&in_schema(SCHEMA, &schema(n)))?;
        }
    } else {
        let index = main_path(conn)
            .ok_or_else(|| StoreError::Invalid("an index in memory names files on disk".into()))?;
        for (n, path) in paths_in(&index, &name)?.into_iter().enumerate() {
            if !std::fs::metadata(&path)?.is_file() {
                return Err(StoreError::stored_data(format!(
                    "the index's full-text path {} is not a file",
                    path.display()
                )));
            }
            conn.execute(
                "ATTACH DATABASE ?1 AS ?2",
                rusqlite::params![path.to_string_lossy(), schema(n)],
            )?;
        }
    }
    super::rank::register(conn)
}

/// The schema text with its statements aimed at `schema`.
fn in_schema(sql: &str, schema: &str) -> String {
    sql.replace(
        "CREATE VIRTUAL TABLE ",
        &format!("CREATE VIRTUAL TABLE {schema}."),
    )
    .replace("CREATE TABLE ", &format!("CREATE TABLE {schema}."))
    .replace("INSERT INTO ", &format!("INSERT INTO {schema}."))
}

/// The search group's refill (layout GROUPS.md): after the group's tables
/// are recreated, every text a block or document block holds is a member
/// of the indexes its blocks' kinds name and waits for its entry, the
/// trigram index on tool calls is rebuilt, and the alternates' search text
/// is taken again from authored.db. The search thread then writes the
/// entries through the ordinary queue. Returns how many entries wait. The
/// caller holds the index writer's transaction.
pub(crate) fn refill(conn: &Connection) -> Result<u64> {
    conn.execute(
        "UPDATE text SET indexed = b.bits
         FROM (SELECT text_id, max(bit) | min(bit) AS bits FROM (
                   SELECT text_id, iif(kind IN ('tool_result','tool_call'), 2, 1) AS bit
                   FROM block WHERE text_id IS NOT NULL
                   UNION ALL
                   SELECT text_id, 1 FROM document_block WHERE text_id IS NOT NULL)
               GROUP BY text_id) b
         WHERE text.id = b.text_id AND text.indexed <> b.bits",
        [],
    )?;
    conn.execute(
        "UPDATE text SET indexed = 0 WHERE indexed <> 0
           AND NOT EXISTS (SELECT 1 FROM block WHERE text_id = text.id)
           AND NOT EXISTS (SELECT 1 FROM document_block WHERE text_id = text.id)",
        [],
    )?;
    let waiting = conn.execute(
        "INSERT OR IGNORE INTO search_pending(text_id, fts_table)
         SELECT t.id, b.bit FROM text t JOIN (SELECT 1 AS bit UNION ALL SELECT 2) b
         ON t.indexed & b.bit <> 0",
        [],
    )?;
    conn.execute(
        "INSERT INTO tool_call_trigram(tool_call_trigram) VALUES ('rebuild')",
        [],
    )?;
    crate::alternates::project(conn)?;
    Ok(waiting as u64)
}

/// Removes the full-text sets under `home` that no index file names: left
/// by a crash between removing an index and its files, or by an index that
/// failed before its schema committed. The caller holds the archive lock.
/// The index files are `index/index.db` and the catch-up index being
/// prepared in scratch; no other store is opened. A busy or unreadable
/// index defers collection to the next open.
pub(crate) fn sweep(home: &Path) -> Result<()> {
    let paths = HomePaths::of(home);
    let mut named = std::collections::HashSet::new();
    for index in [paths.index_db(), paths.catch_up_db()] {
        if !index.is_file() {
            continue;
        }
        match Connection::open_with_flags(
            &index,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .map_err(StoreError::from)
        .and_then(|conn| {
            conn.busy_timeout(crate::index::file::INSPECTION_WAIT)?;
            self::named(&conn)
        }) {
            Ok(Some(name)) => {
                named.insert(name);
            }
            Ok(None) => {}
            Err(_) => return Ok(()),
        }
    }
    let sets = match std::fs::read_dir(paths.index_dir().join("search")) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    for entry in sets {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if valid_name(&name) && entry.file_type()?.is_dir() && !named.contains(&name) {
            match std::fs::remove_dir_all(entry.path()) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }
    }
    Ok(())
}
