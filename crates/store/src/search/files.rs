//! The full-text files of an index (docs/search.md: Index maintenance).
//! An index's entries are split among [`FILES`] SQLite files by text key.
//! They live in `search/<id>/` beside the index database,
//! named by the index's meta `search_files`: moving the index file never
//! moves them, and the name commits with the index. Opening an index checks
//! that each file has its search set's identity and the number matching its
//! name. A set leaves after the index that named it; one left by a crash
//! between the two is removed at the next open ([`sweep`]).
//!
//! Every connection opened on an index attaches its files as `search_0` …
//! ([`attach`]). The set's directory also holds the prose index
//! ([`super::prose`]); the files hold tool output.

use super::prose::Prose;
use crate::ConnExt as _;
use crate::paths::HomePaths;
use crate::{Result, StoreError};
use rusqlite::Connection;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

/// How many files hold an index's entries. Results do not depend on it.
pub(crate) const FILES: usize = 4;

/// The schema of one file.
pub(crate) const SCHEMA: &str = include_str!("../schema/search.sql");

/// The meta key naming an index's set of full-text files.
const META: &str = "search_files";
pub(super) const ID: &str = "search_set";

/// How the value of [`META`] starts for an index held in memory: its files
/// are in-memory databases attached to its one connection.
const IN_MEMORY: &str = ":memory:";

/// The file holding text `id`'s entries. A search thread selects its
/// file's queue rows by the same rule in SQL
/// ([`crate::text_rows::pending_entries`]).
#[cfg(test)]
pub(crate) fn file_of(id: i64) -> usize {
    id.rem_euclid(FILES as i64) as usize
}

/// The schema name file `n` is attached under.
pub(crate) fn schema(n: usize) -> String {
    format!("search_{n}")
}

/// The path of the main database `conn` has open, or `None` in memory.
fn main_path(conn: &Connection) -> Option<PathBuf> {
    conn.path()
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
}

/// The set named in the index meta of `conn`, when its main database is an
/// index.
pub(crate) fn named(conn: &Connection) -> Result<Option<String>> {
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
    if name.starts_with(IN_MEMORY) {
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
    let directory = index
        .parent()
        .ok_or_else(|| StoreError::Invalid("an index file has no directory".into()))?;
    Ok((0..FILES)
        .map(|n| HomePaths::search_file(directory, name, n))
        .collect())
}

/// A set's name: 32 hex digits.
fn valid_name(name: &str) -> bool {
    name.len() == 32 && name.bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// Names and creates the full-text files of a new index, in the transaction
/// that creates its schema.
pub(crate) fn create(conn: &Connection) -> Result<()> {
    let Some(index) = main_path(conn) else {
        let name = format!("{IN_MEMORY}{}", uuid::Uuid::now_v7().simple());
        crate::meta_set(conn, META, name)?;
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
    super::prose::create(&dir.join(super::prose::DIRECTORY))?;
    std::fs::File::open(dir)?.sync_all()?;
    if let Some(parent) = dir.parent() {
        std::fs::File::open(parent)?.sync_all()?;
    }
    crate::meta_set(conn, ID, &id)?;
    crate::meta_set(conn, META, &id)?;
    Ok(())
}

/// Release any files opened with the old index before selecting a new set.
pub(crate) fn detach(conn: &Connection) -> Result<()> {
    for n in 0..FILES {
        let name = schema(n);
        if conn.exists(
            "SELECT EXISTS(SELECT 1 FROM pragma_database_list WHERE name=?1)",
            [&name],
        )? {
            conn.execute("DETACH DATABASE ?1", [&name])?;
        }
    }
    Ok(())
}

/// Gives the index `conn` has open (writable, with no transaction open) a
/// new empty full-text set in place of one that is missing or does not
/// match it, and queues the `search` group's recompute, which fills the new
/// set (docs/architecture.md, The index file): the index's other groups keep serving. The
/// old set is removed by the next [`sweep`]. Attaches the new files.
pub(crate) fn replace(conn: &Connection) -> Result<()> {
    detach(conn)?;
    let tx = rusqlite::Transaction::new_unchecked(conn, rusqlite::TransactionBehavior::Immediate)?;
    create(&tx)?;
    crate::writer::queue_recompute(&tx, "search")?;
    tx.commit()?;
    attach(conn)
}

/// Checks the files attached to an index against the set it created.
pub(crate) fn verify_identity(conn: &Connection) -> Result<()> {
    if !matches_selected(conn)? {
        return Err(StoreError::stored_data(
            "the attached full-text files do not belong to the selected set",
        ));
    }
    Ok(())
}

/// Pins each attachment and verifies that the selected index names that set.
pub(crate) fn matches_selected(conn: &Connection) -> Result<bool> {
    static MATCHES: OnceLock<String> = OnceLock::new();
    let sql = MATCHES.get_or_init(|| {
        let checks = (0..FILES)
            .map(|number| {
                format!(
                    "(SELECT count(*) = 1 AND coalesce(min(id = selected.id AND number = {number}), 0)
                      FROM {}.search_file)",
                    schema(number)
                )
            })
            .collect::<Vec<_>>();
        format!(
            "SELECT EXISTS(SELECT 1 FROM main.meta WHERE key='{META}' AND value LIKE '{IN_MEMORY}%')
                    OR (selected.id IS NOT NULL AND ({}))
             FROM (SELECT (SELECT value FROM main.meta WHERE key='{ID}') AS id) selected",
            checks.join(" AND ")
        )
    });
    conn.scalar(sql, [])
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
    if name.starts_with(IN_MEMORY) {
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
    super::rank::register(conn)?;
    match prose(conn)? {
        Some(prose) => super::prose::table::attach(conn, prose),
        None => Ok(()),
    }
}

/// The prose index of the index `conn` has open.
pub(crate) fn prose(conn: &Connection) -> Result<Option<Arc<Prose>>> {
    let Some(name) = named(conn)? else {
        return Ok(None);
    };
    let directory = match paths(conn)? {
        Some(files) => {
            let set = files[0].parent().expect("a file in the directory");
            Some(set.join(super::prose::DIRECTORY))
        }
        None => None,
    };
    Prose::open(&name, directory.as_deref()).map(Some)
}

/// Checks that the prose index holds nothing the index has lost
/// ([`super::prose::queue::verify`]).
pub(crate) fn verify_prose(conn: &Connection) -> Result<()> {
    match prose(conn)? {
        Some(prose) => super::prose::queue::verify(conn, &prose),
        None => Ok(()),
    }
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

/// Queues every tool output text and every block of prose for the ordinary
/// search threads; the group starts with an empty set. Refreshes authored
/// search text in the same writer transaction. Returns the number of
/// entries waiting.
pub(crate) fn refill(conn: &Connection) -> Result<u64> {
    let waiting = conn.execute(
        "INSERT INTO output_pending(text_id, wanted)
         SELECT DISTINCT text_id, 1 FROM block WHERE text_id IS NOT NULL AND role = 2
         ORDER BY 1
         ON CONFLICT (text_id) DO UPDATE SET wanted = 1",
        [],
    )?;
    crate::alternates::project(conn)?;
    let waiting = waiting as u64 + super::prose::queue::refill(conn)?;
    mark_refill(conn)?;
    Ok(waiting)
}

/// Meta: the last text and prose owner queued when the index was filled or
/// its search group was. What is queued later comes from new lines.
const REFILL: &str = "search_refill";

pub(crate) fn mark_refill(conn: &Connection) -> Result<()> {
    conn.execute(
        "INSERT OR REPLACE INTO main.meta(key, value) SELECT ?1, json_array(
             (SELECT max(text_id) FROM main.output_pending),
             (SELECT max(owner) FROM main.prose_pending))",
        [REFILL],
    )?;
    Ok(())
}

/// Whether a text queued by the last refill still waits.
pub(crate) fn refilling(conn: &Connection) -> Result<bool> {
    conn.scalar(
        "SELECT EXISTS (SELECT 1 FROM main.meta m WHERE m.key = ?1 AND (
             EXISTS (SELECT 1 FROM main.output_pending WHERE text_id <= m.value ->> 0)
             OR EXISTS (SELECT 1 FROM main.prose_pending WHERE owner <= m.value ->> 1)))",
        [REFILL],
    )
}

/// Whether a waiting text is the first of its session, which no search
/// finds until it is taken in. For a queue of bounded length.
pub(crate) fn new_session_waits(conn: &Connection) -> Result<bool> {
    conn.scalar(
        "SELECT EXISTS (SELECT 1 FROM main.prose_pending p
             JOIN main.block b ON b.pk = p.owner / 2
             JOIN main.message m ON m.pk = b.message_pk
             WHERE p.owner % 2 = 0 AND NOT EXISTS (
                 SELECT 1 FROM main.message o JOIN main.block e ON e.message_pk = o.pk
                 WHERE o.session_pk = m.session_pk AND o.session_order < m.session_order
                   AND e.text_id IS NOT NULL))",
        [],
    )
}

/// The caller holds the directory exclusively, before the writer pins it.
/// Keep the selected files and retire only superseded search sets.
pub(crate) fn sweep(index: &Connection, directory: &Path) -> Result<()> {
    let Some(selected) = named(index)?.filter(|name| valid_name(name)) else {
        return Ok(());
    };
    verify_identity(index)?;
    let sets = match std::fs::read_dir(directory.join("search")) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    for entry in sets {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if valid_name(&name) && entry.file_type()?.is_dir() && name != selected {
            match std::fs::remove_dir_all(entry.path()) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }
    }
    Ok(())
}
