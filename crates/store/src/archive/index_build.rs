//! Which index file each reader opens, and the index's open. There is one
//! index, `index/index.db`. The archive's open installs an empty one when
//! there is none, or when the one there cannot be read (another archive,
//! ahead of its archive, another base schema), and catch-up fills it newest
//! first through the ordinary writer.
//!
//! The files and what they mean are [`crate::index::file`]'s. This module
//! keeps, per archive and process, the index state as the archive's holder
//! found or made it; a process that does not hold the archive derives it
//! from disk on each use.

use crate::ConnExt as _;
use crate::index::file::{self, IndexStart, IndexState, InstalledIndex};
use crate::{Result, StoreError, archive::Archive};
use polylogue_model::LockExt;
use rusqlite::{Connection, OpenFlags};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// The index state of one archive in this process, shared by every
/// [`Archive`] value for the same root.
pub(crate) struct State {
    root: PathBuf,
    inner: Mutex<IndexFilesState>,
}

impl std::fmt::Debug for State {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("State").finish_non_exhaustive()
    }
}

#[derive(Default)]
struct IndexFilesState {
    /// The index as the archive's holder in this process found or made it;
    /// `None` in a process that does not hold the archive, which derives it
    /// from disk on each use.
    files: Option<IndexState>,
    /// The checked installed index, handed to the writer at startup so
    /// SQLite need not reconstruct the write-ahead log again.
    prepared_index: Option<Connection>,
}

pub(crate) fn state(root: &Path) -> Arc<State> {
    static ARCHIVES: OnceLock<Mutex<std::collections::HashMap<PathBuf, Weak<State>>>> =
        OnceLock::new();
    let key = crate::read::scope::root_key(root);
    let mut archives = ARCHIVES.get_or_init(Default::default).locked();
    archives.retain(|_, state| state.strong_count() > 0);
    if let Some(state) = archives.get(&key).and_then(Weak::upgrade) {
        return state;
    }
    let state = Arc::new(State {
        root: root.to_path_buf(),
        inner: Mutex::default(),
    });
    archives.insert(key, Arc::downgrade(&state));
    state
}

impl State {
    fn files(&self) -> Result<IndexState> {
        let known = self.inner.locked().files.clone();
        match known {
            Some(files) => Ok(files),
            None => IndexState::read_paths(&crate::paths::HomePaths::of(&self.root)),
        }
    }

    fn opened(&self, files: IndexState, prepared_index: Option<Connection>) {
        *self.inner.locked() = IndexFilesState {
            files: Some(files),
            prepared_index,
        };
    }

    pub(crate) fn take_prepared_index(&self) -> Option<Connection> {
        self.inner.locked().prepared_index.take()
    }

    fn holds(&self) -> bool {
        self.inner.locked().files.is_some()
    }
}

impl Archive {
    /// The index file: `index/index.db`.
    pub fn index_db(&self) -> PathBuf {
        self.paths.index_db()
    }

    /// A read connection to the index that refuses application writes.
    pub(crate) fn open_index_read(&self) -> Result<Connection> {
        let conn = self.open_index_connection(&self.index_db())?;
        conn.pragma_update(None, "query_only", true)?;
        Ok(conn)
    }

    /// An internal read connection with TEMP writes available to hydration
    /// and tool-database comparisons. Its facade owns application-write refusal.
    pub(crate) fn open_index_connection(&self, path: &Path) -> Result<Connection> {
        if self.index_build.holds() {
            return super::open_read_connection(path);
        }
        // A separate process's install cannot be excluded with the local
        // state: wait while the holder replaces the file.
        let start = std::time::Instant::now();
        let _publication = crate::write_lock::wait_shared(self, || {
            self.stop().check()?;
            if let Some(limit) = crate::read::limit::ReadLimit::current() {
                limit.check()?;
            }
            if start.elapsed() >= super::BUSY_TIMEOUT {
                return Err(StoreError::Invalid("the index is being installed".into()));
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
            Ok(())
        })?;
        let conn = super::open_read_connection(path)?;
        crate::search::files::verify_identity(&conn)?;
        Ok(conn)
    }

    /// The index file readers open, or why there is none to read.
    pub(crate) fn served_index(&self) -> Result<PathBuf> {
        let files = self.index_build.files()?;
        if files.serves() {
            return Ok(self.index_db());
        }
        Err(StoreError::IndexBuilding(
            files.reason().unwrap_or(IndexStart::NoIndex),
        ))
    }

    /// The installed index and what it means.
    pub fn index_state(&self) -> Result<IndexState> {
        self.index_build.files()
    }

    /// What `status` shows of the index.
    pub fn index_status(&self) -> Result<IndexStatus> {
        Ok(IndexStatus {
            files: self.index_state()?,
        })
    }
}

/// What `status` shows of the index: the installed index and what it means.
#[derive(
    Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize, schemars::JsonSchema,
)]
pub struct IndexStatus {
    #[serde(flatten)]
    pub files: IndexState,
}

/// Opens the index at archive open. The caller holds the archive lock, and
/// nothing else in this process has the index open. With no usable index,
/// an empty one is installed for catch-up.
pub(crate) fn prepare(archive: &Archive, mut step: impl FnMut(&'static str)) -> Result<()> {
    step("reading the archive position");
    drop(archive.index_build.take_prepared_index());
    let paths = &archive.paths;
    std::fs::create_dir_all(paths.index_dir())?;
    file::remove_database(&paths.catch_up_db())?;
    let id = crate::archive::metadata::read(paths)?
        .ok_or_else(|| StoreError::internal("the archive was opened without archive.json"))?
        .archive_id;
    let position = file::archive_position(paths)?;
    let file::Inspected {
        files,
        connection: inspected,
        search_files_invalid,
    } = IndexState::inspect(paths, &id, position, &mut step)?;
    let start = match &files.installed {
        InstalledIndex::Current { .. } => {
            if search_files_invalid {
                // The writer's connection attaches the full-text files, so
                // the new set is named first, on a connection without them.
                step("replacing the invalid full-text files");
                let index = Connection::open(paths.index_db())?;
                index.busy_timeout(super::BUSY_TIMEOUT)?;
                crate::search::files::replace(&index)?;
            }
            step("opening the installed index writer");
            let index =
                crate::archive::open_runtime_writer(&paths.index_db(), super::cache::SETUP)?;
            drop(inspected);
            step("checking the installed index groups");
            match archive.ensure_index(&index) {
                Ok(()) => {
                    crate::fault::check("index.after_creation", "")?;
                    step("checking the index read generation");
                    crate::archive::index_instance::open(archive, &index)?;
                    step("reclaiming superseded message claims");
                    crate::message_claims::reclaim(&index, paths)?;
                    archive.index_build.opened(files, Some(index));
                    return Ok(());
                }
                Err(error) => match IndexStart::of(&error) {
                    Some(start) => start,
                    None => return Err(error),
                },
            }
        }
        InstalledIndex::None => {
            drop(inspected);
            IndexStart::NoIndex
        }
        InstalledIndex::Unusable { why } => {
            drop(inspected);
            why.clone()
        }
    };
    let index = install_empty(archive, &start, &id, &mut step)?;
    crate::fault::check("index.after_creation", "")?;
    crate::archive::index_instance::open(archive, &index)?;
    let files = IndexState {
        installed: InstalledIndex::Current {
            archive: id,
            position: Default::default(),
        },
    };
    archive.index_build.opened(files, Some(index));
    Ok(())
}

/// Creates the empty current index in `index/catch-up.db`, switches it to
/// WAL and renames it over `index/index.db`; returns the writer's connection.
fn install_empty(
    archive: &Archive,
    start: &IndexStart,
    id: &file::ArchiveId,
    mut step: impl FnMut(&'static str),
) -> Result<Connection> {
    let paths = &archive.paths;
    crate::log!(info, "index: starting an empty index: {start}");
    step("creating an empty index");
    let catch_up = paths.catch_up_db();
    {
        let index = open_setup(&catch_up)?;
        archive.ensure_index(&index)?;
        file::record_start(&index, start, id)?;
    }
    step("enabling the empty index's write-ahead log");
    to_wal(&catch_up)?;
    step("installing the empty index");
    {
        // Readers in other processes do not start a read while the file
        // under them is replaced.
        let _publication = crate::write_lock::hold(paths)?;
        file::remove_database(&paths.index_db())?;
        std::fs::rename(&catch_up, paths.index_db())?;
        file::sync_directory(&paths.index_dir())?;
    }
    crate::fault::check(
        "index.install.after_rename",
        &paths.home().to_string_lossy(),
    )?;
    crate::archive::open_runtime_writer(&paths.index_db(), super::cache::SETUP)
}

/// A connection for creating the empty index: a rollback journal on disk
/// with every commit synced, switched to WAL once it is complete.
fn open_setup(path: &Path) -> Result<Connection> {
    let conn = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_WRITE
            | OpenFlags::SQLITE_OPEN_CREATE
            | OpenFlags::SQLITE_OPEN_NO_MUTEX
            | OpenFlags::SQLITE_OPEN_URI,
    )?;
    conn.pragma_update(None, "journal_mode", "delete")?;
    conn.pragma_update(None, "synchronous", "full")?;
    conn.busy_timeout(super::BUSY_TIMEOUT)?;
    Ok(conn)
}

/// Syncs a finished database file and switches it to WAL while nothing has
/// it open.
fn to_wal(path: &Path) -> Result<()> {
    File::open(path)?.sync_all()?;
    {
        let conn = open_setup(path)?;
        let mode: String = conn.scalar("PRAGMA main.journal_mode = wal", [])?;
        if mode != "wal" {
            return Err(StoreError::Invalid(format!(
                "the new index stayed in journal mode {mode}"
            )));
        }
    }
    // Closing the last connection checkpointed and removed the log; a log
    // left with frames in it would hold part of the index.
    for suffix in ["-wal", "-shm"] {
        let log = file::with_suffix(path, suffix);
        match std::fs::metadata(&log) {
            Ok(metadata) if suffix == "-wal" && metadata.len() > 0 => {
                return Err(StoreError::Invalid(format!(
                    "the new index left {} bytes in its write-ahead log",
                    metadata.len()
                )));
            }
            Ok(_) => file::remove(&log)?,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }
    File::open(path)?.sync_all()?;
    Ok(())
}
