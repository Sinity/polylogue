//! The full-text files beside an index (docs/search.md: Index maintenance).
//! An index's entries are split among [`FILES`] SQLite files by text key, so
//! a build fills them on separate threads. They live in one directory under
//! the archive root, named by the index's meta `search_files`: renaming the
//! index file (building, installing, setting aside) never moves them, and the
//! name commits with the index. A completed build checks that each file
//! has its search set's identity and the number matching its name.
//! A directory leaves after its index file;
//! one left by a crash between the two is removed at the next open
//! ([`sweep`]).
//!
//! Every connection opened on an index attaches its files as `search_0` …
//! ([`attach`]); a build's writer does not, since its files are written by
//! the fill threads until the build ends.

use crate::ConnExt as _;
use crate::cancellation::Cancellation;
use crate::{Result, StoreError};
use rusqlite::{Connection, OpenFlags, TransactionBehavior};
use std::path::{Path, PathBuf};

/// How many files hold an index's entries. Results do not depend on it.
pub(crate) const FILES: usize = 4;

/// The schema of one file.
pub(crate) const SCHEMA: &str = include_str!("../schema/search.sql");

/// The meta key naming an index's directory of full-text files.
const META: &str = "search_files";
const ID: &str = "search_set";
/// A private file created for durable fill transactions. Older builds
/// wrote with their journals in memory and synchronization disabled.
const BUILD_VERSION: u32 = 1;

/// The value of [`META`] for an index held in memory: its files are
/// in-memory databases attached to its one connection.
const IN_MEMORY: &str = ":memory:";

/// The file holding text `id`'s entries.
pub(crate) fn file_of(id: i64) -> usize {
    id.rem_euclid(FILES as i64) as usize
}

/// The schema name file `n` is attached under.
pub(crate) fn schema(n: usize) -> String {
    format!("search_{n}")
}

/// The archive root of an index file: index files live in the root or in
/// its rebuild's directory.
fn root_of(index: &Path) -> Option<&Path> {
    let parent = index.parent()?;
    if parent.file_name() == Some(std::ffi::OsStr::new(crate::index::file::DIR)) {
        parent.parent()
    } else {
        Some(parent)
    }
}

/// The path of the main database `conn` has open, or `None` in memory.
fn main_path(conn: &Connection) -> Option<PathBuf> {
    conn.path()
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
}

/// The directory named in the index meta of `conn`, when its main database
/// is an index.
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
            "the index names an invalid full-text directory",
        ));
    }
    let root = root_of(index)
        .ok_or_else(|| StoreError::Invalid("an index file has no directory".into()))?;
    let dir = root.join(name);
    Ok((0..FILES).map(|n| dir.join(format!("{n}.db"))).collect())
}

fn valid_name(name: &str) -> bool {
    name.strip_prefix("search-")
        .is_some_and(|id| id.len() == 32 && id.bytes().all(|byte| byte.is_ascii_hexdigit()))
}

/// Names and creates the full-text files of a new index, in the transaction
/// that creates its schema. A build's files keep a rollback journal until
/// the build ends, when they switch to WAL with the index
/// ([`crate::archive::index_build::ready`]); any other index's files are in
/// WAL from the start.
pub(crate) fn create(conn: &Connection, building: bool) -> Result<()> {
    let Some(index) = main_path(conn) else {
        crate::meta_set(conn, META, IN_MEMORY)?;
        return Ok(());
    };
    let id = uuid::Uuid::now_v7().simple().to_string();
    let name = format!("search-{id}");
    let files = paths_in(&index, &name)?;
    let dir = files[0].parent().expect("a file in the directory");
    std::fs::create_dir(dir)?;
    for (number, path) in files.iter().enumerate() {
        let file = Connection::open(path)?;
        if !building {
            file.pragma_update(None, "journal_mode", "wal")?;
        }
        file.execute_batch(SCHEMA)?;
        file.execute(
            "INSERT INTO search_file(id, number) VALUES (?1, ?2)",
            rusqlite::params![id, number],
        )?;
        if building {
            file.pragma_update(None, "user_version", BUILD_VERSION)?;
        }
        drop(file);
        std::fs::File::open(path)?.sync_all()?;
    }
    std::fs::File::open(dir)?.sync_all()?;
    if let Some(root) = dir.parent() {
        std::fs::File::open(root)?.sync_all()?;
    }
    crate::meta_set(conn, ID, &id)?;
    crate::meta_set(conn, META, &name)?;
    Ok(())
}

/// Checks the files attached to an index against the set it created.
/// The set can move without changing identity.
pub(crate) fn verify_identity(conn: &Connection) -> Result<()> {
    let id = crate::meta_get(conn, ID)?
        .ok_or_else(|| StoreError::stored_data("the index names no full-text set"))?;
    for number in 0..FILES {
        verify_file(conn, &schema(number), &id, number)?;
    }
    Ok(())
}

fn verify_file(conn: &Connection, schema: &str, id: &str, number: usize) -> Result<()> {
    let valid: bool = conn.scalar(
        &format!(
            "SELECT count(*) = 1 AND coalesce(min(id = ?1 AND number = ?2), 0)
                  FROM {schema}.search_file"
        ),
        rusqlite::params![id, number],
    )?;
    if !valid {
        return Err(StoreError::stored_data(format!(
            "full-text file {number} does not belong at that position in the index"
        )));
    }
    Ok(())
}

/// Opens files for private fill. An older snapshot can name files that
/// have since been published. Keep those files with the serving index.
pub(crate) fn build_files(
    index: &Connection,
    stop: &Cancellation,
    recovering: bool,
) -> Result<Vec<Connection>> {
    let paths = paths(index)?
        .ok_or_else(|| StoreError::stored_data("the build names no full-text files"))?;
    let id = crate::meta_get(index, ID)?
        .ok_or_else(|| StoreError::stored_data("the build names no full-text set"))?;
    if recovering {
        let path = main_path(index).expect("the build names files on disk");
        let root = root_of(&path).expect("the build file has an archive root");
        let installed = crate::index::file::Paths::of(root).index;
        if installed.try_exists()? {
            let served = Connection::open_with_flags(&installed, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
            served.busy_timeout(crate::archive::BUSY_TIMEOUT)?;
            if named(&served)? == named(index)? {
                return Err(StoreError::stored_data(
                    "the saved build names the installed index's full-text files",
                ));
            }
        }
    }
    let mut files = Vec::with_capacity(FILES);
    for (number, path) in paths.iter().enumerate() {
        stop.check()?;
        if !std::fs::metadata(path)?.is_file() {
            return Err(StoreError::stored_data(format!(
                "full-text file {number} is not a file"
            )));
        }
        let file = Connection::open_with_flags(
            path,
            OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        file.busy_timeout(crate::archive::BUSY_TIMEOUT)?;
        let cancelled = stop.clone();
        crate::cancellation::interrupt_on(&file, move || cancelled.check())?;
        verify_file(&file, "main", &id, number)?;
        if recovering {
            let version: u32 = file.scalar("PRAGMA user_version", [])?;
            if version != BUILD_VERSION {
                return Err(StoreError::stored_data(
                    "the saved full-text files did not use durable fill transactions",
                ));
            }
            // Check the database's structure. The native journal proves
            // atomic postings, sizes and totals without retokenizing texts.
            let check: String = file.scalar("PRAGMA quick_check(1)", [])?;
            if check != "ok" {
                return Err(StoreError::stored_data(format!(
                    "full-text file {number} failed SQLite's check: {check}"
                )));
            }
        }
        files.push(file);
    }
    for file in &files {
        // Keep committed entries across a stop or a hot rollback journal.
        // Publication switches these files to WAL with the main database.
        let mode: String = file.scalar("PRAGMA journal_mode=persist", [])?;
        if mode != "persist" {
            return Err(StoreError::stored_data(
                "a private full-text file could not use a rollback journal",
            ));
        }
        file.pragma_update(None, "synchronous", "full")?;
        file.pragma_update(None, "cache_size", -16_384)?;
    }
    Ok(files)
}

/// Gives a verified main database replacement files when its previous
/// files did not survive or belonged to an older build format.
pub(crate) fn replace_build(index: &mut Connection) -> Result<()> {
    let path =
        main_path(index).ok_or_else(|| StoreError::internal("the build file has no pathname"))?;
    let root =
        root_of(&path).ok_or_else(|| StoreError::internal("the build file has no archive root"))?;
    let tx = index.transaction_with_behavior(TransactionBehavior::Immediate)?;
    create(&tx, true)?;
    tx.commit()?;
    sweep(root)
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

/// Removes the directories of full-text files under `root` that no index
/// file names: left by a crash between removing an index and its files, or
/// by a build that failed before its schema committed. The caller holds the
/// archive lock. Index files are `index*.db` in the root (`index.db`) and the build directory's files; no other store
/// is opened. A busy or unreadable index defers collection to the next open.
pub(crate) fn sweep(root: &Path) -> Result<()> {
    let mut named = std::collections::HashSet::new();
    for dir in [root.to_path_buf(), root.join(crate::index::file::DIR)] {
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        };
        for entry in entries {
            let path = entry?.path();
            let index_file = dir != root
                || path
                    .file_name()
                    .is_some_and(|name| name.to_string_lossy().starts_with("index"));
            if index_file && path.extension().is_some_and(|ext| ext == "db") && path.is_file() {
                match Connection::open_with_flags(
                    &path,
                    rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY
                        | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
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
        }
    }
    for entry in std::fs::read_dir(root)? {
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
