//! Which index file each reader opens, and the index's open.
//! `index/index.db` selects the whole installed generation. Archive open
//! installs an empty index when the existing one is missing or unusable.
//! Catch-up fills it newest first through the ordinary writer.
//!
//! The files and what they mean are [`crate::index::file`]'s. This module
//! keeps, per archive and process, the index state as the archive's holder
//! found or made it; a process that does not hold the archive derives it
//! from disk on each use.

use crate::ConnExt as _;
use crate::archive::writer::Position;
use crate::index::file::{self, IndexStart, IndexState, InstalledIndex};
use crate::{Result, StoreError, archive::Archive};
use polylogue_model::LockExt;
use rusqlite::{Connection, OpenFlags};
use std::fs::{self, File, TryLockError};
use std::os::unix::fs::{MetadataExt as _, symlink};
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
    prepared_index: Option<PreparedIndex>,
    /// Files open in this process, shared by writers and readers.
    held_files: std::collections::HashMap<(u64, u64), Weak<IndexFiles>>,
}

pub(super) struct PreparedIndex {
    connection: Connection,
    identity: (u64, u64),
}

fn file_identity(path: &Path) -> Option<(u64, u64)> {
    let metadata = std::fs::metadata(path).ok()?;
    Some((metadata.dev(), metadata.ino()))
}

/// One physical index catalog and the directory containing its side files.
pub(crate) struct IndexFiles {
    pub(crate) path: PathBuf,
    pub(crate) identity: (u64, u64),
    pub(crate) census: crate::read::completeness::CensusCache,
    pub(crate) summaries: crate::summary::ask::SummaryWorkerHandle,
    pub(crate) resident: Arc<crate::resident::ResidentSet>,
    _pin: File,
}

impl IndexFiles {
    /// Makes the built index, its text entries and content durable before
    /// changing the selector. A SQLite checkpoint may be copying a WAL into
    /// its database, so sync both files and let SQLite order that copy.
    pub(crate) fn sync(&self) -> Result<()> {
        let index = super::open_read_connection(&self.path)?;
        let search = crate::search::files::paths(&index)?
            .ok_or_else(|| StoreError::internal("the replacement has no full-text files"))?;
        for path in std::iter::once(&self.path).chain(search.iter()) {
            sync_if_present(&file::with_suffix(path, "-wal"))?;
            File::open(path)?.sync_all()?;
        }
        if let Some(child) = search.first().and_then(|path| path.parent()) {
            file::sync_directory(child)?;
            if let Some(parent) = child.parent() {
                file::sync_directory(parent)?;
            }
        }
        sync_if_present(&file::with_suffix(
            &self.path,
            crate::content::CONTENT_SUFFIX,
        ))?;
        Ok(())
    }
}

fn sync_if_present(path: &Path) -> Result<()> {
    match File::open(path) {
        Ok(file) => Ok(file.sync_all()?),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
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

    fn opened(&self, files: IndexState, index: Connection) {
        let identity = index.path().and_then(|path| file_identity(Path::new(path)));
        let mut state = self.inner.locked();
        state.files = Some(files);
        state.prepared_index = identity.map(|identity| PreparedIndex {
            connection: index,
            identity,
        });
    }

    pub(super) fn take_prepared_index(&self) -> Option<PreparedIndex> {
        self.inner.locked().prepared_index.take()
    }

    fn prepared_index_for(&self, identity: (u64, u64)) -> Option<PreparedIndex> {
        let mut state = self.inner.locked();
        if state
            .prepared_index
            .as_ref()
            .is_some_and(|prepared| prepared.identity == identity)
        {
            state.prepared_index.take()
        } else {
            None
        }
    }

    fn holds(&self) -> bool {
        self.inner.locked().files.is_some()
    }
}

impl Archive {
    /// Resolves a catalog path once and keeps its files available until the
    /// last owner drops them. The root pin prevents a sweep from removing the
    /// resolved directory before its own pin is acquired.
    pub(crate) fn index_files_at(&self, path: &Path) -> Result<Arc<IndexFiles>> {
        let root = self.paths.index_dir().canonicalize()?;
        let admission = File::open(&root)?;
        admission.lock_shared()?;
        let path = path.canonicalize()?;
        let metadata = fs::metadata(&path)?;
        let directory = path
            .parent()
            .ok_or_else(|| StoreError::internal("the index file has no directory"))?;
        let pin = if directory == root {
            admission
        } else {
            let pin = File::open(directory)?;
            pin.lock_shared()?;
            pin
        };
        let identity = (metadata.dev(), metadata.ino());
        let mut state = self.index_build.inner.locked();
        if let Some(held) = state.held_files.get(&identity).and_then(Weak::upgrade) {
            return Ok(held);
        }
        state.held_files.retain(|_, files| files.strong_count() > 0);
        let files = Arc::new(IndexFiles {
            path,
            identity,
            census: Default::default(),
            summaries: Default::default(),
            resident: Default::default(),
            _pin: pin,
        });
        state.held_files.insert(identity, Arc::downgrade(&files));
        Ok(files)
    }

    /// Makes a second index to read and write without selecting it.
    pub(crate) fn prepare_replacement(&self) -> Result<Arc<IndexFiles>> {
        let archive = super::metadata::read(&self.paths)?
            .ok_or_else(|| StoreError::internal("the archive has no metadata"))?;
        let directory = create_empty(self, &IndexStart::NoIndex, &archive.archive_id, |_| {})?;
        let files = self.index_files_at(&directory.path().join("index.db"))?;
        {
            let index = super::open_runtime_writer(&files.path, super::cache::SETUP)?;
            crate::archive::index_instance::open(&index, None)?;
        }
        file::sync_directory(directory.path())?;
        file::sync_directory(&self.paths.index_dir())?;
        let _ = directory.keep();
        Ok(files)
    }

    /// Installs a replacement only if the archive still matches the replayed
    /// position. The callback switches writer routing before new reads start.
    pub(crate) fn publish_replacement(
        &self,
        files: &IndexFiles,
        position: Position,
        on_selected: impl FnOnce(),
    ) -> Result<bool> {
        let archive = super::metadata::read(&self.paths)?
            .ok_or_else(|| StoreError::internal("the archive has no metadata"))?
            .archive_id;
        let selection = prepare_selector(&self.paths, &files.path)?;
        let published = select(self, &selection, false, Some(position), || {
            {
                let mut state = self.index_build.inner.locked();
                state.files = Some(IndexState {
                    installed: InstalledIndex::Current { archive, position },
                });
                state.prepared_index = None;
            }
            on_selected();
        });
        if matches!(published, Ok(true)) {
            // Rename made the selection visible. A failed directory sync
            // cannot put the old writer back in service in this process.
            finish_selection(&self.paths)?;
        }
        published
    }

    /// The index file: `index/index.db`.
    pub fn index_db(&self) -> PathBuf {
        self.paths.index_db()
    }

    /// Reuse the checked connection from archive open when it still names
    /// the installed index. A private build never takes that connection.
    pub(crate) fn open_index_writer_at(
        &self,
        files: &IndexFiles,
        cache_mib: i64,
    ) -> Result<Connection> {
        if let Some(prepared) = self.index_build.prepared_index_for(files.identity) {
            super::writer_settings(&prepared.connection, cache_mib)?;
            return Ok(prepared.connection);
        }
        super::open_runtime_writer(&files.path, cache_mib)
    }

    /// A read connection to the index that refuses application writes.
    #[cfg(test)]
    pub(crate) fn open_index_read(&self) -> Result<Connection> {
        let conn = self.open_index_connection(&self.index_db())?;
        conn.pragma_update(None, "query_only", true)?;
        Ok(conn)
    }

    /// An internal read connection with TEMP writes available to hydration.
    /// Its facade owns application-write refusal.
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

    /// What `status` shows of the index. The position the index was opened
    /// at is kept from the open; a current index's position is the one
    /// `writer`, the serving index's writer, has taken in since.
    pub fn index_status(&self, writer: &crate::writer::WriterSender) -> Result<IndexStatus> {
        let mut files = self.index_state()?;
        if let InstalledIndex::Current { position, .. } = &mut files.installed {
            let followed = writer.followed_position();
            position.inputs = followed.inputs;
            position.authored = followed.authored;
        }
        Ok(IndexStatus { files })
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

/// The checked files of a prepared index. Its pin keeps them available
/// through startup replay and publication.
pub struct PreparedReplacement(pub(crate) Arc<IndexFiles>);

/// Checks an index built by this release against the archive. The archive
/// writer lock excludes another publisher. The old selection is untouched.
pub(super) fn open_prepared(
    archive: &Archive,
    directory: &std::ffi::OsStr,
) -> Result<PreparedReplacement> {
    let paths = &archive.paths;
    let root = paths.index_dir().canonicalize()?;
    let path = root.join(directory).join("index.db");
    if !generation_name(directory) || path.canonicalize()? != path {
        return Err(StoreError::invalid(
            "the prepared index must be a generation directory in index/",
        ));
    }
    let archive_id = super::metadata::read(paths)?
        .ok_or_else(|| StoreError::internal("the archive was opened without archive.json"))?
        .archive_id;
    let position = file::archive_position(paths)?;
    let InstalledIndex::Current {
        position: index_position,
        ..
    } = file::installed(&path, Some((&archive_id, position)))?
    else {
        return Err(StoreError::invalid(
            "the prepared index does not match this archive",
        ));
    };
    let files = archive.index_files_at(&path)?;
    {
        let index = super::open_read_connection(&path)?;
        super::commit_identity::verify(&index, paths, index_position)?;
        if !crate::schema::groups::prepared(&index)? || crate::writer::taking_in(&index)?.is_some()
        {
            return Err(StoreError::invalid(
                "the prepared index does not match this release",
            ));
        }
        crate::search::files::attach(&index)?;
        crate::search::files::verify_identity(&index)?;
    }
    if file_identity(&paths.index_db()) != Some(files.identity) {
        let index = super::open_runtime_writer(&path, super::cache::SETUP)?;
        let tx = index.unchecked_transaction()?;
        super::index_instance::rotate(&tx)?;
        tx.commit()?;
    }
    Ok(PreparedReplacement(files))
}

/// Opens the index at archive open. The caller holds the archive lock, and
/// nothing else in this process has the index open. With no usable index,
/// an empty one is installed for catch-up.
pub(crate) fn prepare(archive: &Archive, mut step: impl FnMut(&'static str)) -> Result<()> {
    step("reading the archive position");
    drop(archive.index_build.take_prepared_index());
    let paths = &archive.paths;
    std::fs::create_dir_all(paths.index_dir())?;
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
            let selected = paths.index_db().canonicalize()?;
            let index = crate::archive::open_runtime_writer(&selected, super::cache::SETUP)?;
            drop(inspected);
            step("checking the installed index groups");
            let schema = {
                let _write = crate::write_lock::hold(paths)?;
                crate::schema::ensure_index(&index)
            };
            match schema {
                Ok(_) => {
                    crate::fault::check("index.after_creation", "")?;
                    step("checking the index read generation");
                    crate::archive::index_instance::open(&index, Some(&archive.read_scope))?;
                    archive.index_build.opened(files, index);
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
    crate::archive::index_instance::open(&index, Some(&archive.read_scope))?;
    let files = IndexState {
        installed: InstalledIndex::Current {
            archive: id,
            position: Default::default(),
        },
    };
    archive.index_build.opened(files, index);
    Ok(())
}

/// Creates a complete, empty index on the index filesystem.
fn create_empty(
    archive: &Archive,
    start: &IndexStart,
    id: &file::ArchiveId,
    mut step: impl FnMut(&'static str),
) -> Result<tempfile::TempDir> {
    let paths = &archive.paths;
    crate::log!(info, "index: starting an empty index: {start}");
    step("creating an empty index");
    let parent = paths.index_dir();
    let generation = tempfile::Builder::new()
        .prefix(GENERATION_PREFIX)
        .rand_bytes(GENERATION_NAME_LENGTH)
        .permissions(fs::metadata(&parent)?.permissions())
        .tempdir_in(&parent)?;
    let candidate = generation.path().join("index.db");
    {
        let index = open_setup(&candidate)?;
        crate::schema::ensure_index(&index)?;
        file::record_start(&index, start, id)?;
    }
    step("enabling the empty index's write-ahead log");
    to_wal(&candidate)?;
    Ok(generation)
}

fn install_empty(
    archive: &Archive,
    start: &IndexStart,
    id: &file::ArchiveId,
    mut step: impl FnMut(&'static str),
) -> Result<Connection> {
    let paths = &archive.paths;
    let generation = create_empty(archive, start, id, &mut step)?;
    let candidate = generation.path().join("index.db");
    let selection = prepare_selector(paths, &candidate)?;
    step("installing the empty index");
    // The archive is unchanged when only its index schema changes.
    let reset_scope = !matches!(start, IndexStart::TablesChanged);
    select(archive, &selection, reset_scope, None, || {})?;
    // On a sync failure the selector still names this directory.
    let _ = generation.keep();
    finish_selection(paths)?;
    crate::archive::open_runtime_writer(&candidate, super::cache::SETUP)
}

/// Makes the candidate's directory entry durable and prepares the relative selector.
fn prepare_selector(paths: &crate::paths::HomePaths, candidate: &Path) -> Result<PathBuf> {
    let directory = candidate
        .parent()
        .ok_or_else(|| StoreError::internal("an index file has no directory"))?;
    let name = directory
        .file_name()
        .ok_or_else(|| StoreError::internal("an index directory has no name"))?;
    let selection = directory.join("select");
    let target = Path::new(name).join("index.db");
    if let Err(error) = symlink(&target, &selection)
        && (error.kind() != std::io::ErrorKind::AlreadyExists
            || fs::read_link(&selection).as_ref().ok() != Some(&target))
    {
        return Err(error.into());
    }
    file::sync_directory(directory)?;
    file::sync_directory(&paths.index_dir())?;
    Ok(selection)
}

/// Changes the selection between read starts. If the archive advanced past
/// the candidate, it keeps the old selection and the caller keeps replaying.
fn select(
    archive: &Archive,
    selection: &Path,
    reset_scope: bool,
    replayed: Option<Position>,
    on_selected: impl FnOnce(),
) -> Result<bool> {
    let paths = &archive.paths;
    crate::fault::check(
        "index.install.before_rename",
        &paths.home().to_string_lossy(),
    )?;
    let _publication = crate::write_lock::hold(paths)?;
    if let Some(position) = replayed {
        let current = file::archive_position(paths)?;
        if !current.index_covers(&position) || !position.index_covers(&current) {
            return Ok(false);
        }
    }
    if reset_scope {
        archive.read_scope.begin_reset()?;
    }
    let published = fs::rename(selection, paths.index_db());
    if reset_scope {
        archive.read_scope.finish_reset();
    }
    published?;
    on_selected();
    Ok(true)
}

/// Syncs the new directory entry outside the lock used to open reads.
fn finish_selection(paths: &crate::paths::HomePaths) -> Result<()> {
    file::sync_directory(&paths.index_dir())?;
    crate::fault::check(
        "index.install.after_rename",
        &paths.home().to_string_lossy(),
    )
}

const GENERATION_PREFIX: &str = "generation-";
const GENERATION_NAME_LENGTH: usize = 16;

fn generation_name(name: &std::ffi::OsStr) -> bool {
    name.to_str()
        .and_then(|name| name.strip_prefix(GENERATION_PREFIX))
        .is_some_and(|name| {
            name.len() == GENERATION_NAME_LENGTH
                && name.bytes().all(|byte| byte.is_ascii_alphanumeric())
        })
}

fn can_collect(directory: &File) -> Result<bool> {
    match directory.try_lock() {
        Ok(()) => Ok(true),
        Err(TryLockError::WouldBlock) => Ok(false),
        Err(TryLockError::Error(error)) => Err(error.into()),
    }
}

/// Collects unselected index files once their handles are gone. Returns false
/// if some files are still held and can be collected on a later turn.
pub(crate) fn sweep(archive: &Archive) -> Result<bool> {
    let paths = &archive.paths;
    let root = paths.index_dir().canonicalize()?;
    let directory = File::open(&root)?;
    if !can_collect(&directory)? {
        return Ok(false);
    }
    let selected = paths.index_db().canonicalize()?;
    let selected_directory = selected
        .parent()
        .ok_or_else(|| StoreError::internal("the selected index has no directory"))?;
    let mut all_released = true;
    for entry in fs::read_dir(&root)? {
        let entry = entry?;
        if generation_name(&entry.file_name())
            && entry.file_type()?.is_dir()
            && entry.path() != selected_directory
        {
            let old = File::open(entry.path())?;
            if can_collect(&old)? {
                fs::remove_dir_all(entry.path())?;
            } else {
                all_released = false;
            }
        }
    }
    if selected_directory.parent() == Some(root.as_path())
        && selected_directory.file_name().is_some_and(generation_name)
    {
        for suffix in [crate::content::CONTENT_SUFFIX, "-journal", "-wal", "-shm"] {
            file::remove(&file::with_suffix(&paths.index_db(), suffix))?;
        }
        let search = root.join("search");
        if search.is_dir() {
            fs::remove_dir_all(search)?;
        }
    }
    // Earlier binaries staged an empty index by this name.
    file::remove_database(&root.join("catch-up.db"))?;
    if selected_directory == root {
        crate::search::files::sweep(&selected)?;
    } else {
        let selected_files = File::open(selected_directory)?;
        if can_collect(&selected_files)? {
            crate::search::files::sweep(&selected)?;
        }
    }
    Ok(all_released)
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

#[cfg(test)]
mod tests;
