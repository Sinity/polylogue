//! Which index files exist under an archive root, and what they mean
//! (docs/architecture.md, Durability: the index file). [`IndexFiles::at`] is
//! the one derivation from disk: the archive's open and any process that
//! opens the archive without holding it use it. The archive's holder
//! creates and publishes the files.
//!
//! The files:
//! - `index.db`: the installed index, with its write-ahead log and the
//!   full-text files its meta names. It stays in place until a rebuild's
//!   file is renamed over it.
//! - `index-rebuild/reason.json`: why a rebuild runs. It is the first file
//!   written into the directory, so every later state of the rebuild knows
//!   its reason, and it is removed only by the install.
//! - `index-rebuild/build.db`: the rebuild being written with synced SQLite transactions;
//!   `index-rebuild/parsed/` holds durable groups of parser outputs and
//!   `index-rebuild/sorted/` holds the merge's disposable working runs.
//!   `index-rebuild/loaded/` holds the sealed streams for resuming assembly.
//! - `index-rebuild/ready.db`: the finished rebuild, synced and in WAL,
//!   until it is renamed over `index.db`.
//!
//! An index belongs to one archive: its meta holds the archive's identity
//! (`archive_id`, from `archive.db`'s meta) and the record position it has
//! taken in (`archive_position`). An index of another archive, or one ahead
//! of the archive beside it, is never read: it is [`Installed::Unusable`]
//! and a rebuild replaces it.
//!
//! What a crash leaves at each point of [`IndexFiles::step`], and what the
//! next open does with it:
//!
//! | interrupted | on disk | derived | the open |
//! |---|---|---|---|
//! | `Start`, before `reason.json` is renamed into place | the directory, perhaps `reason.json.partial` | rebuilding `No` | discards the directory and starts the rebuild again for the reason the installed index gives |
//! | after `Start`, any time before `Ready` | `reason.json`, perhaps `parsed/`, `build.db` and `sorted/` | `Writing { reason }` | resumes a compatible load and assembly, or rebuilds them from sealed parse groups |
//! | `Ready`, before or after its rename | `reason.json` with `build.db` or `ready.db` | `Writing` or `Ready` | rebuilds, or installs |
//! | `Install`, after `reason.json` is removed | `ready.db` | `Ready` | installs |
//! | `Install`, after the rename | `index.db` is the rebuild; perhaps an emptied directory | rebuilding `No` | removes the directory |

use crate::archive::writer::Position;
use crate::{ConnExt as _, Result, StoreError, schema};
use rusqlite::{Connection, OpenFlags};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd as _;
use std::path::{Path, PathBuf};

/// The directory beside `index.db` that holds a rebuild.
pub const DIR: &str = "index-rebuild";

/// The index's meta key holding the identity of the archive it was built from.
pub(crate) const ARCHIVE_ID: &str = "archive_id";

/// The index's meta key holding the record position it has taken in.
pub(crate) const ARCHIVE_POSITION: &str = "archive_position";

/// The checked archive cut carried by an index reused offline.
pub const REUSED_FROM: &str = "reused_from";

/// The index's meta key holding why it replaced the index before it.
const REBUILD: &str = "index_rebuild";

/// An inspection can leave the existing files in place when SQLite is busy.
pub(crate) const INSPECTION_WAIT: std::time::Duration = std::time::Duration::from_millis(100);

/// The files of an archive's index, under its root.
pub(crate) struct Paths {
    pub index: PathBuf,
    pub catch_up: PathBuf,
    pub dir: PathBuf,
    pub reason: PathBuf,
    pub build: PathBuf,
    pub ready: PathBuf,
    /// The sorted files a rebuild prepares its readings into.
    pub sorted: PathBuf,
    /// Immutable streams paired with the SQLite load boundary.
    pub loaded: PathBuf,
}

impl Paths {
    pub(crate) fn of(root: &Path) -> Self {
        let dir = root.join(DIR);
        Self {
            index: root.join("index.db"),
            catch_up: root.join(".index-catch-up.db"),
            reason: dir.join("reason.json"),
            build: dir.join("build.db"),
            ready: dir.join("ready.db"),
            sorted: dir.join("sorted"),
            loaded: dir.join("loaded"),
            dir,
        }
    }
}

/// An archive's identity: 32 hex digits, random, written once into
/// `archive.db`'s meta when the file is created.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(transparent)]
pub struct ArchiveId(pub String);

/// Why an index is rebuilt, or why the installed one cannot be read.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum RebuildReason {
    /// The archive had no index: a new archive, or one whose index was moved
    /// away. Never the reason an installed index is unusable.
    NoIndex,
    /// Its tables, indexes or triggers differ from this build's.
    SchemaDiffers,
    /// A full-text file is missing or does not belong to the installed index.
    InvalidSearchFiles,
    /// It is at another index format version.
    FormatVersion { found: u32, wanted: u32 },
    /// It carries no Polylogue format identity: written before the baseline.
    OlderFormat,
    /// It was built from another archive, or names none.
    OtherArchive,
    /// It has taken in record positions the archive beside it does not have:
    /// `archive.db` is older than the index (put back from a copy).
    AheadOfArchive { index: u64, archive: u64 },
}

impl std::fmt::Display for RebuildReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoIndex => write!(f, "the archive had no index"),
            Self::SchemaDiffers => write!(f, "its tables changed"),
            Self::InvalidSearchFiles => write!(f, "its full-text files are missing or invalid"),
            Self::FormatVersion { found, wanted } => {
                write!(f, "its format changed ({found} to {wanted})")
            }
            Self::OlderFormat => write!(f, "it was written by an older Polylogue"),
            Self::OtherArchive => write!(f, "it was built from another archive"),
            Self::AheadOfArchive { index, archive } => write!(
                f,
                "it is ahead of its archive (index at record position {index}, archive at {archive})"
            ),
        }
    }
}

impl RebuildReason {
    /// The reason an opened index must be replaced, for the refusals that
    /// mean "another schema". Any other error is not a reason to replace it.
    pub(crate) fn of(error: &StoreError) -> Option<Self> {
        match error {
            StoreError::OtherFormat {
                database: "index", ..
            } => Some(Self::SchemaDiffers),
            StoreError::IndexVersion { found, wanted } => Some(Self::FormatVersion {
                found: *found,
                wanted: *wanted,
            }),
            StoreError::OlderFormat { database: "index" } => Some(Self::OlderFormat),
            _ => None,
        }
    }
}

/// Why an index replaced the one before it: written as `reason.json` when the
/// rebuild starts and into the new index's meta, where `status` reads it
/// (`store.index_rebuild`) once it is installed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IndexRebuild {
    pub reason: RebuildReason,
    /// The schema identity of the index it replaces; none when there was
    /// none, or it could not be read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_schema: Option<String>,
    /// The schema identity of this build's index.
    pub schema: String,
}

impl IndexRebuild {
    /// A rebuild of this build's schema, replacing an index of
    /// `previous_schema`, for `reason`.
    pub(crate) fn new(reason: RebuildReason, previous_schema: Option<String>) -> Result<Self> {
        Ok(Self {
            reason,
            previous_schema,
            schema: schema::build_index_identity()?,
        })
    }

    /// The record an index holds of the rebuild that made it.
    pub(crate) fn recorded(index: &Connection) -> Result<Option<Self>> {
        if !crate::ConnExt::exists(
            index,
            "SELECT EXISTS(SELECT 1 FROM main.sqlite_schema WHERE type='table' AND name='meta')",
            [],
        )? {
            return Ok(None);
        }
        crate::meta_get(index, REBUILD)?
            .map(|value| serde_json::from_str(&value).map_err(StoreError::from))
            .transpose()
    }
}

/// The index at `index.db`, as this build reads it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum Installed {
    /// No index file.
    None,
    /// An index of this archive that this build reads, at the record
    /// position it has taken in. Its read indexes may differ from this
    /// build's, which a rebuild then corrects while reads go on from it.
    Current {
        archive: ArchiveId,
        position: Position,
    },
    /// An index this build does not read: another format, another archive,
    /// or ahead of its archive. Reads answer `index_building` until a
    /// rebuild replaces it.
    Unusable { why: RebuildReason },
}

impl Installed {
    pub(crate) fn is_current(&self) -> bool {
        matches!(self, Self::Current { .. })
    }
}

/// The rebuild in `index-rebuild/`, if any.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum Rebuilding {
    No,
    /// `build.db` is being written, for `reason`.
    Writing {
        reason: RebuildReason,
    },
    /// `ready.db` is finished and waits to be renamed over `index.db`.
    Ready,
}

/// Which index files exist, and what they mean: the pair `status` shows.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct IndexFiles {
    pub installed: Installed,
    pub rebuilding: Rebuilding,
}

/// A change to the index files ([`IndexFiles::step`]).
#[derive(Debug, Clone)]
pub enum Transition {
    /// Writes `reason.json`, then clears any earlier attempt's `build.db`
    /// and sorted files: a rebuild starts, or starts again.
    Start(IndexRebuild),
    /// Renames the finished `build.db` to `ready.db`.
    Ready,
    /// Removes the rebuild's directory and everything in it.
    Discard,
}

impl IndexFiles {
    /// The index files under `root`, beside the archive `archive` at record
    /// `position`.
    pub fn at(root: &Path, archive: &ArchiveId, position: Position) -> Result<Self> {
        Self::inspect(root, archive, position, |_| {}).map(|(files, _)| files)
    }

    /// Inspects the installed file and keeps its SQLite log open while
    /// the writer opens its own connection.
    pub(crate) fn inspect(
        root: &Path,
        archive: &ArchiveId,
        position: Position,
        mut step: impl FnMut(&'static str),
    ) -> Result<(Self, Option<Connection>)> {
        step("opening and checking the installed index reader");
        let (mut files, index) = Self::inspect_main(root, archive, position)?;
        if files.serves() {
            step("opening and checking the installed search files");
            let conn = index.as_ref().expect("an installed index has a connection");
            conn.busy_timeout(INSPECTION_WAIT)?;
            let search = crate::search::files::attach(conn)
                .and_then(|()| crate::search::files::verify_identity(conn));
            conn.busy_timeout(crate::archive::BUSY_TIMEOUT)?;
            if let Err(error) = search {
                if !invalid_index_data(&error) {
                    return Err(error);
                }
                crate::log!(
                    warning,
                    "index: installed full-text files are invalid: {error}"
                );
                files.installed = Installed::Unusable {
                    why: RebuildReason::InvalidSearchFiles,
                };
            }
        }
        Ok((files, index))
    }

    fn inspect_main(
        root: &Path,
        archive: &ArchiveId,
        position: Position,
    ) -> Result<(Self, Option<Connection>)> {
        let paths = Paths::of(root);
        let index = open_installed(&paths.index)?;
        let files = Self {
            rebuilding: rebuilding(&paths)?,
            installed: installed_in(index.as_ref(), Some((archive, position)))?,
        };
        Ok((files, index))
    }

    /// [`Self::at`] for a process that does not hold the archive: the
    /// archive's identity and position are read from `archive.db` first.
    pub fn read(root: &Path) -> Result<Self> {
        Self::read_files(root, true)
    }

    /// Resolves paths for readers outside the archive holder. Their
    /// connections check the full-text files when opened.
    pub(crate) fn read_paths(root: &Path) -> Result<Self> {
        Self::read_files(root, false)
    }

    fn read_files(root: &Path, full: bool) -> Result<Self> {
        let archive = root.join("archive.db");
        if !archive.try_exists()? {
            let paths = Paths::of(root);
            return Ok(Self {
                rebuilding: rebuilding(&paths)?,
                installed: installed(&paths.index, None)?,
            });
        }
        let (id, position) = archive_identity(&crate::archive::open_read(&archive)?)?;
        if full {
            Self::at(root, &id, position)
        } else {
            Self::inspect_main(root, &id, position).map(|(files, _)| files)
        }
    }

    /// Whether reads are served from `index.db`.
    pub fn serves(&self) -> bool {
        self.installed.is_current()
    }

    /// Why a rebuild runs, or else why no index can be read.
    pub fn reason(&self) -> Option<RebuildReason> {
        match (&self.rebuilding, &self.installed) {
            (Rebuilding::Writing { reason }, _) => Some(reason.clone()),
            (_, Installed::None) => Some(RebuildReason::NoIndex),
            (_, Installed::Unusable { why }) => Some(why.clone()),
            (_, Installed::Current { .. }) => None,
        }
    }

    /// Moves the files under `root` to the next state. Each transition syncs
    /// what it renamed or wrote before it returns.
    pub fn step(&mut self, root: &Path, to: Transition) -> Result<()> {
        let paths = Paths::of(root);
        match (to, &self.rebuilding) {
            (Transition::Start(record), Rebuilding::No | Rebuilding::Writing { .. }) => {
                if !paths.dir.exists() {
                    fs::create_dir(&paths.dir)?;
                    crate::archive::no_cow(&paths.dir);
                    sync_directory(root)?;
                }
                let partial = paths.dir.join("reason.json.partial");
                {
                    let mut file = File::create(&partial)?;
                    serde_json::to_writer(&mut file, &record)?;
                    file.sync_all()?;
                }
                fs::rename(&partial, &paths.reason)?;
                remove_database(&paths.build)?;
                remove_tree(&paths.sorted)?;
                remove_tree(&paths.loaded)?;
                sync_directory(&paths.dir)?;
                crate::search::files::sweep(root)?;
                self.rebuilding = Rebuilding::Writing {
                    reason: record.reason,
                };
            }
            (Transition::Ready, Rebuilding::Writing { .. }) => {
                fs::rename(&paths.build, &paths.ready)?;
                sync_directory(&paths.dir)?;
                self.rebuilding = Rebuilding::Ready;
            }
            (Transition::Discard, _) => {
                remove_rebuild_dir(root, &paths)?;
                self.rebuilding = Rebuilding::No;
            }
            (to, from) => {
                return Err(StoreError::internal(format!(
                    "the index files cannot go from {from:?} by {to:?}"
                )));
            }
        }
        Ok(())
    }

    /// Publishes the validated rebuild. The writer is closed and the archive
    /// write lock excludes new read snapshots until the old log names are gone.
    pub(crate) fn promote(&mut self, paths: &Paths, ready: &ReadyIndex) -> Result<()> {
        let root = paths.index.parent().expect("the index has an archive root");
        if !matches!(self.rebuilding, Rebuilding::Ready) {
            return Err(StoreError::internal("no ready index to install"));
        }
        // A surviving reason with neither ready nor build would start
        // another rebuild after a crash just after promotion.
        remove(&paths.reason)?;
        sync_directory(&paths.dir)?;
        crate::fault::check("index.install.after_reason", &root.to_string_lossy())?;
        self.publish(paths, &paths.ready, ready)?;
        self.rebuilding = Rebuilding::No;
        Ok(())
    }

    /// Publishes a sealed candidate while the archive write lock excludes
    /// read starts. A startup catch-up index can leave a private build intact.
    pub(crate) fn publish(&mut self, paths: &Paths, from: &Path, ready: &ReadyIndex) -> Result<()> {
        if paths.index.try_exists()? {
            checkpoint_incumbent(&paths.index)?;
        } else {
            // A removed index can leave its journals behind. Clear their
            // names durably before a new index can occupy that path.
            clear_replaced_log(paths)?;
            remove(&with_suffix(&paths.index, "-journal"))?;
            sync_directory(paths.index.parent().expect("the index has an archive root"))?;
        }
        // A pipeline reader can have a snapshot of ready.db. Its
        // SQLite WAL locks belong to that inode and pathname. Publish
        // a separate inode whenever connections may have opened it.
        if ready.shared_memory {
            let directory = from.parent().expect("the candidate has a directory");
            let copy = tempfile::NamedTempFile::new_in(directory)?;
            copy_ready(from, &copy)?;
            fs::rename(copy.path(), &paths.index)?;
        } else {
            fs::rename(from, &paths.index)?;
        }
        self.installed = ready.installed.clone();
        Ok(())
    }
}

/// The ready file's identity, record position, and full-text files as
/// checked before promotion. These must name the writer's reopened index.
pub(crate) struct ReadyIndex {
    installed: Installed,
    pub(crate) generation: String,
    search: Vec<PathBuf>,
    shared_memory: bool,
}

impl ReadyIndex {
    pub(crate) fn read(path: &Path, id: &ArchiveId, position: Position) -> Result<Self> {
        if !fs::metadata(path)?.is_file() {
            return Err(StoreError::stored_data(
                "the ready index path is not a file",
            ));
        }
        let shared_memory = with_suffix(path, "-shm").try_exists()?;
        check_sealed(path)?;
        let index = open_database(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
        index.busy_timeout(INSPECTION_WAIT)?;
        if schema::version(&index)? == 0 {
            return Err(StoreError::stored_data("the ready index has no schema"));
        }
        schema::check_standalone_index(&index)?;
        let installed = current(&index)?;
        if !matches!(&installed, Installed::Current { archive, position: taken_in }
            if archive == id && *taken_in <= position)
        {
            return Err(StoreError::stored_data(
                "the ready index does not match its archive",
            ));
        }
        index_position(&index)?;
        let generation = index_generation(&index)?;
        check_wal_mode(&index, "main")?;
        let search = crate::search::files::paths(&index)?
            .ok_or_else(|| StoreError::stored_data("the ready index names no full-text files"))?;
        for path in &search {
            check_sealed(path)?;
        }
        crate::search::files::attach(&index)?;
        crate::search::files::verify_identity(&index)?;
        for n in 0..search.len() {
            let schema = crate::search::files::schema(n);
            check_wal_mode(&index, &schema)?;
            let complete: bool = index.scalar(
                &format!(
                    "SELECT EXISTS(SELECT 1 FROM {schema}.text_fts WHERE rowid=0)
                        AND EXISTS(SELECT 1 FROM {schema}.output_fts WHERE rowid=0)
                        AND (SELECT count(*) FROM {schema}.totals
                             WHERE name IN ('text_fts', 'output_fts')) = 2"
                ),
                [],
            )?;
            if !complete {
                return Err(StoreError::stored_data(
                    "a ready full-text file is missing an index's statistics",
                ));
            }
        }
        Ok(Self {
            installed,
            generation,
            search,
            shared_memory,
        })
    }

    /// A replacement uses a different directory, since the old index
    /// can still have readers accessing its own search files.
    pub(crate) fn check_separate_search(&self, incumbent: &Path) -> Result<()> {
        let Some(incumbent) = open_installed(incumbent)? else {
            return Ok(());
        };
        if crate::search::files::paths(&incumbent)?.as_ref() == Some(&self.search) {
            return Err(StoreError::stored_data(
                "the ready index names the installed index's full-text files",
            ));
        }
        Ok(())
    }

    pub(crate) fn verify_open(&self, index: &Connection) -> Result<()> {
        if current(index)? != self.installed
            || index_generation(index)? != self.generation
            || crate::search::files::paths(index)?.as_ref() != Some(&self.search)
            || !crate::search::files::attached(index)?
        {
            return Err(StoreError::stored_data(
                "the reopened index differs from the rebuild that was installed",
            ));
        }
        crate::search::files::verify_identity(index)
    }
}

/// Defects in the index files themselves. Lock and access failures leave
/// the files in place for a later attempt.
pub(crate) fn invalid_index_data(error: &StoreError) -> bool {
    match error {
        StoreError::Io(error) => error.kind() == std::io::ErrorKind::NotFound,
        StoreError::StoredValue { .. } | StoreError::Invalid(_) => true,
        StoreError::Sqlite(error) => {
            use rusqlite::{Error, ErrorCode};
            matches!(
                error.sqlite_error_code(),
                Some(ErrorCode::DatabaseCorrupt | ErrorCode::NotADatabase | ErrorCode::Unknown)
            ) || matches!(
                error,
                Error::QueryReturnedNoRows
                    | Error::InvalidColumnType(..)
                    | Error::FromSqlConversionFailure(..)
                    | Error::IntegralValueOutOfRange(..)
            )
        }
        error => RebuildReason::of(error).is_some(),
    }
}

/// The index generation stored in the main database.
pub(crate) fn index_generation(index: &Connection) -> Result<String> {
    crate::meta_get(index, "index_instance")?
        .filter(|generation| !generation.is_empty())
        .ok_or_else(|| StoreError::stored_data("the index names no generation"))
}

/// The archive position taken in by the index.
pub(crate) fn index_position(index: &Connection) -> Result<Position> {
    let position = crate::meta_get(index, ARCHIVE_POSITION)?
        .ok_or_else(|| StoreError::stored_data("the index names no archive position"))?;
    position
        .parse()
        .map(Position)
        .map_err(|_| StoreError::stored_data("the index's archive position is not a number"))
}

fn check_sealed(path: &Path) -> Result<()> {
    for suffix in ["-journal", "-wal"] {
        let log = with_suffix(path, suffix);
        match fs::metadata(&log) {
            Ok(metadata) if metadata.len() != 0 => {
                return Err(StoreError::stored_data(format!(
                    "the finished rebuild has an uncheckpointed log at {}",
                    log.display()
                )));
            }
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }
    Ok(())
}

fn check_wal_mode(conn: &Connection, schema: &str) -> Result<()> {
    let mode: String = conn.scalar(&format!("PRAGMA {schema}.journal_mode"), [])?;
    if mode != "wal" {
        return Err(StoreError::stored_data(format!(
            "a ready index database is in journal mode {mode}"
        )));
    }
    Ok(())
}

fn open_database(path: &Path, access: OpenFlags) -> Result<Connection> {
    Ok(Connection::open_with_flags(
        path,
        access | OpenFlags::SQLITE_OPEN_NO_MUTEX | OpenFlags::SQLITE_OPEN_URI,
    )?)
}

fn checkpoint_incumbent(index: &Path) -> Result<()> {
    let wal = with_suffix(index, "-wal");
    match fs::metadata(&wal) {
        Ok(metadata) if metadata.len() != 0 => {}
        Ok(_) => return Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    }
    let conn = open_database(index, OpenFlags::SQLITE_OPEN_READ_WRITE)?;
    conn.busy_timeout(std::time::Duration::from_millis(100))?;
    conn.set_db_config(
        rusqlite::config::DbConfig::SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE,
        true,
    )?;
    conn.pragma_update(None, "synchronous", "full")?;
    // Open the pager before requesting a checkpoint on this connection.
    conn.query_row("PRAGMA main.schema_version", [], |_| Ok(()))?;
    let (busy, remaining): (i64, i64) =
        conn.query_row("PRAGMA main.wal_checkpoint(TRUNCATE)", [], |row| {
            Ok((row.get(0)?, row.get(1)?))
        })?;
    if busy != 0 || remaining != 0 {
        return Err(StoreError::Invalid(
            "the installed index's write-ahead log could not be emptied".into(),
        ));
    }
    // A returned rename error must leave the incumbent and its published
    // commits intact. A crash just after rename must find no old WAL frames.
    File::open(&wal)?.sync_all()?;
    Ok(())
}

fn copy_ready(source: &Path, copy: &tempfile::NamedTempFile) -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        let file = File::open(source)?;
        // SAFETY: FICLONE takes the two open file descriptors by value.
        #[allow(unsafe_code)]
        let cloned =
            unsafe { libc::ioctl(copy.as_file().as_raw_fd(), libc::FICLONE, file.as_raw_fd()) };
        if cloned == 0 {
            copy.as_file().sync_all()?;
            return Ok(());
        }
    }
    fs::copy(source, copy.path())?;
    copy.as_file().sync_all()?;
    Ok(())
}

/// Removes old SQLite names only after the rename. Their log is empty,
/// so an interruption before removal leaves a readable installed index.
pub(crate) fn clear_replaced_log(paths: &Paths) -> Result<()> {
    for suffix in ["-wal", "-shm"] {
        remove(&with_suffix(&paths.index, suffix))?;
    }
    Ok(())
}

pub(crate) fn finish_install(root: &Path, paths: &Paths) -> Result<()> {
    sync_directory(root)?;
    if paths.dir.try_exists()? {
        sync_directory(&paths.dir)?;
    }
    crate::fault::check("index.install.after_rename", &root.to_string_lossy())?;
    remove_rebuild_dir(root, paths)
}

/// The full record of the rebuild in progress, from `reason.json`.
pub(crate) fn rebuild_record(root: &Path) -> Result<Option<IndexRebuild>> {
    match fs::read(Paths::of(root).reason) {
        Ok(bytes) => Ok(Some(serde_json::from_slice(&bytes)?)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

/// Records in a new index why it replaced the one before it, which archive
/// it is built from, and that it has taken in no record position yet.
pub(crate) fn record_start(
    index: &Connection,
    record: &IndexRebuild,
    archive: &ArchiveId,
) -> Result<()> {
    crate::meta_set(index, REBUILD, serde_json::to_string(record)?)?;
    crate::meta_set(index, ARCHIVE_ID, &archive.0)?;
    crate::meta_set(index, ARCHIVE_POSITION, "0")
}

/// The identity of the archive `conn` has open, and its record position.
pub(crate) fn archive_identity(conn: &Connection) -> Result<(ArchiveId, Position)> {
    let id = crate::meta_get(conn, ARCHIVE_ID)?
        .ok_or_else(|| StoreError::stored_data("archive.db names no archive identity"))?;
    let position = u64::try_from(crate::write_counter(conn)?)
        .map_err(|_| StoreError::stored_data("archive.db's write counter is negative"))?;
    Ok((ArchiveId(id), Position(position)))
}

fn rebuilding(paths: &Paths) -> Result<Rebuilding> {
    if paths.ready.exists() {
        return Ok(Rebuilding::Ready);
    }
    Ok(
        match rebuild_record(paths.dir.parent().unwrap_or(Path::new(".")))? {
            Some(record) => Rebuilding::Writing {
                reason: record.reason,
            },
            None => Rebuilding::No,
        },
    )
}

/// What `index` is beside the archive `archive` at its position; `None`
/// when there is no archive, so that any index there is of another one.
pub(crate) fn installed(
    index: &Path,
    archive: Option<(&ArchiveId, Position)>,
) -> Result<Installed> {
    installed_in(open_installed(index)?.as_ref(), archive)
}

fn open_installed(path: &Path) -> Result<Option<Connection>> {
    if !path.try_exists()? {
        return Ok(None);
    }
    let conn = open_database(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    conn.set_db_config(
        rusqlite::config::DbConfig::SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE,
        true,
    )?;
    conn.busy_timeout(crate::archive::BUSY_TIMEOUT)?;
    Ok(Some(conn))
}

fn installed_in(
    index: Option<&Connection>,
    archive: Option<(&ArchiveId, Position)>,
) -> Result<Installed> {
    let Some(conn) = index else {
        return Ok(Installed::None);
    };
    if let Err(error) = schema::check_standalone_index(conn) {
        let Some(why) = RebuildReason::of(&error) else {
            return Err(error);
        };
        // An index that differs only in its indexes is this build's tables:
        // it is read as it is until a rebuild replaces it.
        let readable = why == RebuildReason::SchemaDiffers
            && schema::index_identity(conn)? == schema::build_index_identity()?;
        if !readable {
            return Ok(Installed::Unusable { why });
        }
    } else if schema::version(conn)? == 0 {
        // An empty file: an index whose creation did not commit.
        return Ok(Installed::None);
    }
    let Some((archive, position)) = archive else {
        return Ok(Installed::Unusable {
            why: RebuildReason::OtherArchive,
        });
    };
    match current(conn)? {
        Installed::Current {
            archive: built_from,
            position: taken_in,
        } if built_from == *archive => {
            if taken_in > position {
                Ok(Installed::Unusable {
                    why: RebuildReason::AheadOfArchive {
                        index: taken_in.0,
                        archive: position.0,
                    },
                })
            } else {
                Ok(Installed::Current {
                    archive: built_from,
                    position: taken_in,
                })
            }
        }
        _ => Ok(Installed::Unusable {
            why: RebuildReason::OtherArchive,
        }),
    }
}

/// An index of this build's schema as its meta names it: the archive it was
/// built from and the position it has taken in.
fn current(index: &Connection) -> Result<Installed> {
    let Some(archive) = crate::meta_get(index, ARCHIVE_ID)? else {
        return Ok(Installed::Unusable {
            why: RebuildReason::OtherArchive,
        });
    };
    let position = crate::meta_get(index, ARCHIVE_POSITION)?
        .map(|kept| {
            kept.parse().map_err(|_| {
                StoreError::stored_data("the index's archive position is not a number")
            })
        })
        .transpose()?
        .unwrap_or(0);
    Ok(Installed::Current {
        archive: ArchiveId(archive),
        position: Position(position),
    })
}

/// Removes the rebuild before collecting its full-text files. Cleanup
/// consults every remaining index before removing a full-text directory.
fn remove_rebuild_dir(root: &Path, paths: &Paths) -> Result<()> {
    remove_tree(&paths.dir)?;
    sync_directory(root)?;
    crate::search::files::sweep(root)
}

/// Removes a SQLite database file with its journal, log and shared-memory
/// siblings. Full-text files are collected after the index paths settle.
pub(crate) fn remove_database(path: &Path) -> Result<()> {
    for suffix in ["-journal", "-wal", "-shm", ""] {
        remove(&with_suffix(path, suffix))?;
    }
    Ok(())
}

/// Removes a directory and everything in it, if present.
pub(crate) fn remove_tree(dir: &Path) -> Result<()> {
    match fs::remove_dir_all(dir) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

pub(crate) fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    PathBuf::from(name)
}

pub(crate) fn remove(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

pub(crate) fn sync_directory(dir: &Path) -> Result<()> {
    File::open(dir)?.sync_all()?;
    Ok(())
}

#[cfg(test)]
mod tests;
