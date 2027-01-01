//! The archive directory, its single-writer lock and connection settings.

pub(crate) mod commit_identity;
pub mod index_build;
pub(crate) mod index_instance;
pub(crate) mod metadata;
pub mod write_hold;
pub mod writer;
pub use metadata::Mode;
pub use writer::Position;

use crate::ConnExt as _;
use crate::OptionExt as _;
use crate::{Result, StoreError, schema};
use polylogue_model::LockExt as _;
use rusqlite::{Connection, OpenFlags, OptionalExtension as _, Transaction};
use std::fs::{self, File, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// Raises the index's commit number (`main.meta.commit_number`); one value
/// per transaction.
pub(crate) fn bump_counter(tx: &Connection) -> Result<i64> {
    raise_commit_number(tx, "main").map(|next| next as i64)
}

/// Raises the commit number of the archive file attached as `schema`; one
/// value per committed transaction of its writer. Every row the
/// transaction writes carries it in its `commit_number` column.
pub(crate) fn bump_file_counter(
    tx: &Transaction<'_>,
    schema: crate::source::ArchiveSchema,
) -> Result<u64> {
    let number = raise_commit_number(tx, schema.name())?;
    commit_identity::record(tx, schema, number)?;
    Ok(number)
}

fn raise_commit_number(tx: &Connection, schema: &str) -> Result<u64> {
    let current: Option<String> = tx
        .query_row(
            &format!("SELECT value FROM {schema}.meta WHERE key='commit_number'"),
            [],
            |row| row.get(0),
        )
        .optional()?;
    let current: u64 = match current {
        Some(value) => value.parse().map_err(|error| {
            StoreError::stored_data(format!(
                "{schema}.meta commit_number is not a number: {error}"
            ))
        })?,
        None => 0,
    };
    let next = current
        .checked_add(1)
        .or_internal("commit number exhausted")?;
    tx.execute(
        &format!(
            "INSERT INTO {schema}.meta(key,value) VALUES ('commit_number',?1)
             ON CONFLICT(key) DO UPDATE SET value=excluded.value"
        ),
        [next.to_string()],
    )?;
    Ok(next)
}

/// An opened archive directory (`$XDG_DATA_HOME/polylogue`). A directory
/// Polylogue creates has copy-on-write turned off on btrfs; an existing one
/// keeps its own setting. Blobs are checked with BLAKE3.
#[derive(Debug, Clone)]
pub struct Archive {
    /// Summary work in flight, in KiB: [`crate::memory::SUMMARY_WORK`], or
    /// less in a test whose sessions must take turns.
    summary_work_kib: u64,
    index_log: std::sync::Arc<IndexLogLimit>,
    pub root: PathBuf,
    /// Every path under the archive home ([`crate::paths`]).
    pub paths: crate::paths::HomePaths,
    /// The stop request of the process using this archive. Every reader the
    /// store hands out, the writer's long work and the engine's loop observe
    /// it; clones share it.
    stop: crate::cancellation::Cancellation,
    pub(crate) state: std::sync::Arc<OpenState>,
}

/// The state shared by handles from one open, independent of path aliases.
#[derive(Debug)]
pub(crate) struct OpenState {
    pub(crate) provider_calls: crate::vectors::ProviderCalls,
    pub(crate) scope: std::sync::Arc<crate::read::scope::ReadScopeState>,
    pub(crate) index: index_build::State,
    pub(crate) prices: std::sync::Arc<Prices>,
    /// The budgeted components of this open and what they use now.
    pub(crate) memory: crate::memory::Registry,
    owner: Mutex<Option<Arc<File>>>,
    /// Why an archive writer of this open stopped while the process went on.
    pub(crate) writer_exits: crate::writer_exit::WriterExits,
    pub(crate) write_hold: write_hold::WriteHold,
    pub(crate) quota_rows: Mutex<Option<String>>,
}

impl OpenState {
    /// Pins the native owner lock through one writable operation. Paid writes
    /// already in flight may finish while the daemon drains its workers.
    pub(crate) fn write_lease(&self) -> Result<Arc<File>> {
        self.owner.locked().clone().ok_or(StoreError::Stopped)
    }
}

/// The price catalog fixed when this archive is opened, which every reading
/// prices responses under ([`crate::cost`]).
#[derive(Debug)]
pub(crate) struct Prices {
    pub(crate) catalog: std::sync::Arc<polylogue_model::Catalog>,
    pub(crate) hash: std::sync::Arc<str>,
}

impl Prices {
    pub(crate) fn builtin() -> Self {
        Self::new(polylogue_model::Catalog::builtin_shared())
    }

    pub(crate) fn new(catalog: std::sync::Arc<polylogue_model::Catalog>) -> Self {
        let hash: std::sync::Arc<str> = catalog.hash().into();
        Self { catalog, hash }
    }
}

/// Held by the daemon for as long as it runs. Only the holder writes.
#[derive(Debug)]
pub struct ArchiveLock {
    /// Taken exactly once, even on failed database initialization. The
    /// owner retains its lock through diagnosis and outcome publication.
    opening: Option<Archive>,
    state: std::sync::Arc<OpenState>,
    stop: crate::cancellation::Cancellation,
}

impl Drop for ArchiveLock {
    fn drop(&mut self) {
        let _file: Option<Arc<File>> = self.state.owner.locked().take();
        self.stop.cancel();
        // Nothing can renew a scope after this owner's lock is released.
        if let Err(error) = self.state.scope.begin_reset() {
            crate::log!(error, "closing archive read scope: {error}");
        }
        drop(self.state.index.take_prepared_index());
    }
}

impl Archive {
    /// Every path under the archive home.
    pub fn paths(&self) -> &crate::paths::HomePaths {
        &self.paths
    }

    /// The last fill of an index measured from empty to its end.
    pub fn last_fill(&self) -> Result<Option<crate::run_state::Fill>> {
        crate::run_state::last_fill(&self.paths.run_state())
    }

    /// Keeps `fill` as the last one.
    pub fn record_fill(&self, fill: &crate::run_state::Fill) -> Result<()> {
        crate::run_state::record_fill(&self.paths.run_state(), fill)
    }

    /// The latest recorded discovery walk per machine, outside any index read.
    pub fn source_walks(&self) -> Result<Vec<polylogue_model::capture::FileWalk>> {
        self.paths.source_walks()
    }

    pub fn price_catalog(&self) -> &polylogue_model::Catalog {
        &self.state.prices.catalog
    }

    pub fn price_hash(&self) -> &str {
        &self.state.prices.hash
    }

    pub(crate) fn summary_work_kib(&self) -> u64 {
        self.summary_work_kib
    }
    #[cfg(any(test, feature = "fixture"))]
    pub fn with_summary_work_kib(mut self, kib: u64) -> Self {
        self.summary_work_kib = kib;
        self
    }
    pub fn index_log_limit(&self) -> IndexLogLimit {
        *self.index_log
    }
    #[cfg(any(test, feature = "fixture"))]
    pub fn with_index_log_limit(mut self, limit: IndexLogLimit) -> Self {
        self.index_log = std::sync::Arc::new(limit);
        self
    }

    /// The stop request of the process using this archive: cancelling it
    /// ends every read, wait and reconstructible write made through it with
    /// [`StoreError::Stopped`](crate::StoreError::Stopped). Requests derive
    /// their own cancellation from it with [`Cancellation::child`](crate::cancellation::Cancellation::child).
    pub fn stop(&self) -> &crate::cancellation::Cancellation {
        &self.stop
    }

    /// Why an archive writer stopped while this process went on, if one did.
    pub fn writer_failure(&self) -> Option<polylogue_model::Failure> {
        self.state.writer_exits.recorded()
    }

    /// Whether this archive takes authored writes yet.
    pub fn write_hold(&self) -> &write_hold::WriteHold {
        &self.state.write_hold
    }

    /// Ends the hold on authored writes for good, durably before the first
    /// one is taken. `first` runs before anyone else's is admitted. Whether
    /// they were held.
    pub fn accept_authored_writes(&self, first: impl FnOnce()) -> Result<bool> {
        let _owner: Arc<File> = self.state.write_lease()?;
        self.state.write_hold.accept(&self.paths, first)
    }

    /// Calls `wake` once an archive writer stops while this process goes
    /// on, including a stop that raced registration. The process stops so
    /// its service manager starts it again. A failed sync is reported by
    /// [`crate::storage_failure::on_failure`] instead.
    pub fn on_writer_failure(
        &self,
        wake: impl Fn() + Send + Sync + 'static,
    ) -> crate::cancellation::CancellationWake {
        self.state.writer_exits.on_failure(wake)
    }

    /// This archive as a new process would open it, with a stop request of
    /// its own: a test's restart after a stop.
    #[cfg(any(test, feature = "fixture"))]
    pub fn reopened(&self) -> Self {
        Self {
            stop: crate::cancellation::Cancellation::stop_request(),
            ..self.clone()
        }
    }

    /// A transition guard without SQL. Currentness still comes from a reader's
    /// confirmed checkpoint; this token alone cannot authorize cache activation.
    pub fn scope_token(&self) -> Result<crate::ReadScopeToken> {
        self.state.scope.token()
    }

    /// Start a new index instance in synthetic transport tests.
    /// This changes cursor identity only.
    #[cfg(any(test, feature = "fixture"))]
    pub fn advance_index_instance_for_test(&self) -> Result<()> {
        let mut index = open_write(&self.index_db(), cache::SETUP)?;
        index.pragma_update(None, "synchronous", 2)?;
        self.state.scope.begin_reset()?;
        let tx = index.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        index_instance::rotate(&tx)?;
        tx.commit()?;
        self.state.scope.finish_reset();
        Ok(())
    }

    /// Resolve content hashes in the committed catalog (`inputs.blob`) and
    /// read the immutable segment extents with the shared reader.
    pub fn blobs(&self) -> Result<crate::blobs::Blobs> {
        Ok(self.paths.blobs())
    }

    /// Creates one state for an open. Only a locked owner exports the
    /// resulting handle; local observers keep it inside their read pool.
    #[cfg(test)]
    pub(crate) fn with_paths(paths: crate::paths::HomePaths) -> Self {
        Self::with_catalog(paths, polylogue_model::Catalog::builtin_shared())
    }

    pub(crate) fn with_catalog(
        paths: crate::paths::HomePaths,
        catalog: std::sync::Arc<polylogue_model::Catalog>,
    ) -> Self {
        Self {
            summary_work_kib: crate::memory::SUMMARY_WORK >> 10,
            index_log: std::sync::Arc::default(),
            root: paths.home().to_path_buf(),
            paths,
            stop: crate::cancellation::Cancellation::stop_request(),
            state: std::sync::Arc::new(OpenState {
                provider_calls: Default::default(),
                scope: Default::default(),
                index: Default::default(),
                prices: std::sync::Arc::new(Prices::new(catalog)),
                memory: Default::default(),
                owner: Mutex::default(),
                writer_exits: Default::default(),
                write_hold: Default::default(),
                quota_rows: Default::default(),
            }),
        }
    }

    /// Claims and opens an archive at once, with the built-in prices, for
    /// tests.
    #[cfg(any(test, feature = "fixture"))]
    pub fn open_or_create(root: &Path) -> Result<(Self, ArchiveLock)> {
        let catalog = polylogue_model::Catalog::builtin_shared();
        Self::open_with_catalog(root, catalog, |_| {})
    }

    /// Claims and opens an archive at once, for tests: the two steps the
    /// daemon takes apart ([`Self::begin_open`], [`ArchiveLock::open`]).
    #[cfg(any(test, feature = "fixture"))]
    pub fn open_with_catalog(
        root: &Path,
        catalog: std::sync::Arc<polylogue_model::Catalog>,
        mut step: impl FnMut(&'static str),
    ) -> Result<(Self, ArchiveLock)> {
        step("locking the archive");
        let mut lock = Self::begin_open(root, catalog)?;
        let archive = lock.open(step)?;
        Ok((archive, lock))
    }

    /// Claims the archive without touching its scratch space or databases.
    /// Takes the writer lock; a second daemon on the same archive is refused.
    pub fn begin_open(root: &Path, catalog: Arc<polylogue_model::Catalog>) -> Result<ArchiveLock> {
        let archive = Self::with_catalog(crate::paths::HomePaths::of(root), catalog);
        metadata::check_layout(&archive.paths)?;
        archive.lock()
    }
}

impl ArchiveLock {
    /// Has the archive bound to this lock hold authored writes from its next
    /// open on, creating its `archive.json` when it is new. An archive whose
    /// hold the operator has ended is refused.
    pub fn hold_authored_writes(&self) -> Result<()> {
        let paths = match &self.opening {
            Some(archive) => &archive.paths,
            None => {
                return Err(StoreError::Internal(
                    "authored writes are held before the archive opens".into(),
                ));
            }
        };
        metadata::check_layout(paths)?;
        let mut json = metadata::open(paths)?;
        match json.authored_writes {
            Some(write_hold::AuthoredWrites::Held) => Ok(()),
            Some(write_hold::AuthoredWrites::Accepted) => {
                Err(polylogue_model::Reason::AuthoredWritesAccepted {}.into())
            }
            None => {
                json.authored_writes = Some(write_hold::AuthoredWrites::Held);
                metadata::write(paths, &json)
            }
        }
    }

    /// Opens only the archive bound to this lock, creating what a new one
    /// lacks. Without a usable index an empty one is installed, which
    /// catch-up fills. Keep the lock through writer shutdown, including
    /// when startup itself fails.
    pub fn open(&mut self, mut step: impl FnMut(&'static str)) -> Result<Archive> {
        let archive = self.opening.take().ok_or_else(|| {
            StoreError::stored_data("this archive owner already attempted to open")
        })?;
        metadata::check_layout(&archive.paths)?;
        let mut json = metadata::open(&archive.paths)?;
        // Stored bytes without their record: `inputs.db` was lost or left out
        // of a restore. A new record would treat them as an uncommitted tail
        // and cut them.
        if !archive.paths.inputs_db().try_exists()?
            && fs::read_dir(archive.paths.segments_dir())
                .is_ok_and(|mut entries| entries.next().is_some())
        {
            return Err(polylogue_model::Reason::ArchiveRecordMissing {
                archive: archive.root.display().to_string(),
            }
            .into());
        }
        // Every file is accepted before any is created or advanced, so a
        // refusal leaves the archive as it was.
        step("checking the archive files");
        let files = schema::ARCHIVE_FILES
            .into_iter()
            .map(|file| {
                schema::archive_file::inspect(
                    &file.schema.path(&archive.paths),
                    file,
                    json.files.contains(&file.schema),
                    &json.archive_id,
                )
                .map(|inspected| (file.schema, inspected))
            })
            .collect::<Result<Vec<_>>>()?;
        step("clearing scratch");
        clear_directory(&archive.paths.scratch_dir())?;
        fs::create_dir_all(archive.paths.staging_dir())?;
        fs::create_dir_all(archive.paths.segments_dir())?;
        let mut created = false;
        for (schema, inspected) in files {
            step(if inspected.is_older() {
                "adding this version's tables to an archive file"
            } else {
                "opening an archive file"
            });
            if schema == crate::source::ArchiveSchema::Authored && !json.files.contains(&schema) {
                create_checksummed(&schema.path(&archive.paths))?;
            }
            let missing_index = inspected.missing_index;
            let conn = inspected.finish(&json.archive_id)?;
            if let Some(sql) = missing_index {
                // One atomic CREATE INDEX over extent metadata only. A
                // stopped build leaves the original layout readable.
                step("indexing long extents");
                conn.execute_batch(sql)?;
            }
            if schema == crate::source::ArchiveSchema::Inputs {
                ensure_cursor_key(&conn)?;
            }
            created |= json.files.insert(schema);
        }
        if created {
            metadata::write(&archive.paths, &json)?;
        }
        archive.state.write_hold.opened(json.authored_writes);
        // Unused index files are collected by the serving loop, so
        // deleting an old generation never delays the start.
        index_build::prepare(&archive, &mut step)?;
        Ok(archive)
    }
}

impl Archive {
    fn lock(&self) -> Result<ArchiveLock> {
        let root = &self.root;
        let fresh = !root.exists();
        fs::create_dir_all(root)?;
        if fresh {
            no_cow(root);
        }
        let mut file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(self.paths.lock())?;
        match file.try_lock() {
            Ok(()) => {}
            Err(fs::TryLockError::WouldBlock) => {
                let holder = fs::read_to_string(self.paths.lock())
                    .ok()
                    .and_then(|text| text.trim().parse().ok());
                return Err(StoreError::Locked {
                    path: root.to_path_buf(),
                    holder,
                });
            }
            Err(fs::TryLockError::Error(error)) => return Err(error.into()),
        }
        // The holder's pid, so a refused second start can name it.
        file.set_len(0)?;
        file.write_all(format!("{}\n", std::process::id()).as_bytes())?;
        *self.state.owner.locked() = Some(Arc::new(file));
        Ok(ArchiveLock {
            opening: Some(self.clone()),
            state: std::sync::Arc::clone(&self.state),
            stop: self.stop.clone(),
        })
    }

    /// Private prepared output, cleared after the archive lock is taken on open.
    pub fn staging_dir(&self) -> PathBuf {
        self.paths.staging_dir()
    }
}

/// The signing secret belongs to the archive, so a replaced index can
/// authenticate an older cursor before refusing its generation.
fn ensure_cursor_key(conn: &Connection) -> Result<()> {
    let exists: bool = conn.scalar(
        "SELECT EXISTS (SELECT 1 FROM meta WHERE key = 'cursor_key')",
        [],
    )?;
    if !exists {
        use std::io::Read as _;
        let mut key = [0; 32];
        File::open("/dev/urandom")?.read_exact(&mut key)?;
        conn.execute(
            "INSERT INTO meta (key, value) VALUES ('cursor_key', ?1)",
            [hex::encode(key)],
        )?;
    }
    Ok(())
}

/// Deletes work files in `scratch/`. Only the archive lock holder writes
/// there, so anything present at open is left from a stop.
fn clear_directory(dir: &Path) -> Result<()> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e.into()),
    };
    for entry in entries {
        let entry = entry?;
        let removed = if entry.file_type()?.is_dir() {
            fs::remove_dir_all(entry.path())
        } else {
            fs::remove_file(entry.path())
        };
        match removed {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
    }
    Ok(())
}

/// Turns copy-on-write off for a new, empty directory on btrfs, so files
/// created in it inherit the flag (SQLite and blob files fragment badly
/// under copy-on-write). Such files are without btrfs's checksums: use it for
/// what can be computed again and for bytes named by their hash, which a read
/// can check. Best effort: other filesystems ignore it.
pub(crate) fn no_cow(dir: &Path) {
    copy_on_write("+C", dir);
}

/// Creates the empty file of a new `authored.db` with copy-on-write on, in a
/// directory that has it off. What a person wrote exists nowhere else and no
/// hash names its rows, so btrfs's checksums are the only thing that notices
/// a changed byte. The file is small, and its log keeps the directory's flag:
/// SQLite checks every frame of it.
fn create_checksummed(path: &Path) -> Result<()> {
    match OpenOptions::new().write(true).create_new(true).open(path) {
        Ok(_) => copy_on_write("-C", path),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(error) => return Err(error.into()),
    }
    Ok(())
}

fn copy_on_write(flag: &str, path: &Path) {
    // chattr may be absent, and other filesystems have no such flag.
    std::process::Command::new("chattr")
        .arg(flag)
        .arg(path)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .ok();
}

/// How long a connection waits for a lock another connection holds.
pub(crate) const BUSY_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

fn tune(conn: &Connection) -> Result<()> {
    conn.pragma_update(None, "journal_mode", "wal")?;
    conn.pragma_update(None, "synchronous", "normal")?;
    conn.pragma_update(None, "journal_size_limit", WAL_FILE_LIMIT)?;
    conn.pragma_update(None, "temp_store", "file")?;
    conn.busy_timeout(BUSY_TIMEOUT)?;
    enforce_references(conn)
}

/// Turns on the references and cascades the schemas declare. SQLite leaves
/// them off unless its build says otherwise, so each connection that writes
/// asks for them instead of relying on how the library was compiled.
pub(crate) fn enforce_references(conn: &Connection) -> Result<()> {
    conn.pragma_update(None, "foreign_keys", true)?;
    Ok(())
}

/// Page-cache targets of write connections, in MiB. Process memory also includes
/// parsed values, queued batches, SQLite temporary work and allocator overhead.
pub mod cache {
    /// Schema setup and one-off maintenance.
    pub const SETUP: i64 = 16;
}

/// Bytes of write-ahead log file kept after a checkpoint has copied the log
/// into the database: a restarted log is truncated to this, not left at the
/// size it once grew to.
const WAL_FILE_LIMIT: i64 = 64 << 20;

/// Pages of write-ahead log after which a write connection copies the log
/// into the database file: about 1 GB rather than 4 MB, so a page written by
/// many transactions reaches the database file once.
pub(crate) const WAL_AUTOCHECKPOINT: i64 = 262_144;

/// Starts the write-ahead log of `conn`'s database `schema` (at `path`) over
/// once it holds more than `limit` pages, waiting at most `wait` for readers
/// still reading the log. Returns whether the log was started over.
///
/// The automatic checkpoint copies the log into the database but leaves the
/// log in place while any reader uses it, and a steady stream of reads
/// (each commit wakes the readers that follow it) always has one: the log
/// then grows without bound, and every commit copies its pages again. This
/// checkpoint copies what is left, waits for the readers that started before
/// the copy finished (later readers read the database file), and truncates
/// the log. The writer calls it between its transactions; a log still in use
/// stays and is tried again after the next one.
pub(crate) fn restart_full_log(
    conn: &mut Connection,
    schema: &str,
    path: &Path,
    limit: i64,
    wait: std::time::Duration,
) -> Result<bool> {
    let page: i64 = conn.scalar(&format!("PRAGMA {schema}.page_size"), [])?;
    restart_log_over(conn, schema, path, limit.saturating_mul(page), wait)
}

fn restart_log_over(
    conn: &mut Connection,
    schema: &str,
    path: &Path,
    bytes: i64,
    wait: std::time::Duration,
) -> Result<bool> {
    let mut log = path.as_os_str().to_owned();
    log.push("-wal");
    let size = match std::fs::metadata(&log) {
        Ok(metadata) => metadata.len(),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error.into()),
    };
    if size <= bytes as u64 {
        return Ok(false);
    }
    copy_and_truncate_log(conn, schema, wait)
}

thread_local! {
    /// The frames in the main write-ahead log of the database this thread
    /// writes, after its last commit ([`count_log_frames`]).
    static LOG_FRAMES: std::cell::Cell<i64> = const { std::cell::Cell::new(0) };
}

/// Makes `conn`'s commits report the frames in its main log to the thread
/// that commits. A log file keeps its size once it has grown and is written
/// again from its start after it was copied whole, so its size does not say
/// how much it holds. Each thread that writes a database writes one, so one
/// count per thread is enough. Call it after setting `wal_autocheckpoint`,
/// which replaces the hook.
pub(crate) fn count_log_frames(conn: &mut Connection) -> rusqlite::Result<()> {
    conn.wal_hook(Some(
        |wal: &mut rusqlite::hooks::Wal, frames: std::ffi::c_int| {
            if wal.name() == c"main" {
                LOG_FRAMES.with(|held| held.set(i64::from(frames)));
            }
            Ok(())
        },
    ))
}

/// The bytes the log of the database this thread writes held after its
/// last commit, at `page` bytes a page.
pub(crate) fn log_bytes(page: u64) -> u64 {
    u64::try_from(LOG_FRAMES.with(std::cell::Cell::get))
        .unwrap_or(0)
        .saturating_mul(page)
}

/// Copies the write-ahead log of `conn`'s database `schema` into the
/// database and truncates it to nothing, so the next write appends to an
/// empty file; whether it was truncated. The connection that writes the
/// database calls it between two of its transactions, once the log holds
/// [`LOG_RESTART_BYTES`]: nothing is being written then, so each page in the
/// log is copied once, and a page many commits wrote is copied once for all
/// of them. Readers still on the log are waited for at most `wait`; with
/// one still there the log is copied as far as it can be and stays, and is
/// truncated after a later commit. Truncating, rather than writing the log
/// again from its start in place, keeps a large log that has left memory
/// from being read back: a frame (a page and its header) never covers whole
/// pages of the file, so overwriting one fills part of a page the file
/// system must read first.
pub(crate) fn copy_and_truncate_log(
    conn: &mut Connection,
    schema: &str,
    wait: std::time::Duration,
) -> Result<bool> {
    let _doing: crate::activity::ActivityGuard =
        crate::activity::doing("copying a SQLite log into its database");
    crate::activity::statements::busy_timeout(conn, wait)?;
    let busy = conn.query_row(
        &format!("PRAGMA {schema}.wal_checkpoint(TRUNCATE)"),
        [],
        |row| row.get::<_, i64>(0),
    );
    crate::activity::statements::busy_timeout(conn, BUSY_TIMEOUT)?;
    Ok(busy? == 0)
}

/// The log size at which a writer of an index file copies its log into the
/// file and truncates it ([`copy_and_truncate_log`]), and how long that waits for
/// readers.
pub(crate) const LOG_RESTART_BYTES: u64 = 64 << 20;
pub(crate) const LOG_RESTART_WAIT: std::time::Duration = std::time::Duration::from_secs(2);
/// The index log size past which the index writer's copies wait for readers
/// still on an earlier state of the log ([`LOG_RESTART_WAIT`] each) and the
/// writer holds its work back until the log is truncated ([`IndexLogLimit`]).
/// Below it a copy takes what no reader holds and returns at once: the writer
/// holds its work back for the copy, so a copy that waited for readers would
/// stop every worker for as long as another thread's read lasts.
pub(crate) const LOG_LIMIT_BYTES: u64 = 1 << 30;

/// When the index writer copies its write-ahead log into the index (once a
/// commit leaves `copy_after` bytes of it) and when it holds its work back
/// for it: while the log stays past `bytes` after a copy (a reader on an earlier state of
/// it kept the copy from its end or from truncating it), for at most
/// `hold`, after which it goes on writing (docs/architecture.md, index
/// commits). A large log costs its disk space, its shared-memory index
/// (32 KiB per 4,096 pages), a longer copy and, after a crash, a read of the
/// whole log when the index next opens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexLogLimit {
    pub copy_after: u64,
    pub bytes: u64,
    pub hold: std::time::Duration,
}

impl IndexLogLimit {
    /// For a fill nobody reads: a page several batches write is copied
    /// once, and batches go on while a copy runs.
    pub(crate) const UNREAD: Self = Self {
        copy_after: 512 << 20,
        bytes: 2 << 30,
        hold: std::time::Duration::from_secs(60),
    };
}

impl Default for IndexLogLimit {
    fn default() -> Self {
        Self {
            copy_after: LOG_RESTART_BYTES,
            bytes: LOG_LIMIT_BYTES,
            hold: std::time::Duration::from_secs(60),
        }
    }
}

/// How long an archive writer waits with nothing to do before it checks
/// its write-ahead log (docs/operations.md, idle and steady-state work).
pub(crate) const IDLE_AFTER: std::time::Duration = std::time::Duration::from_secs(5);

/// A writer thread's wait for its next message: once it has been idle for
/// [`IDLE_AFTER`], its idle work runs once, and the wait then has no bound
/// until a message comes.
#[derive(Default)]
pub(crate) struct Idle {
    done: bool,
}

impl Idle {
    /// The next message, or `None` when every sender is gone.
    pub(crate) fn receive<T>(
        &mut self,
        rx: &std::sync::mpsc::Receiver<T>,
        mut idle: impl FnMut(),
    ) -> Option<T> {
        use std::sync::mpsc::RecvTimeoutError;
        loop {
            if self.done {
                let message = rx.recv().ok();
                self.done = false;
                return message;
            }
            match rx.recv_timeout(IDLE_AFTER) {
                Ok(message) => return Some(message),
                Err(RecvTimeoutError::Timeout) => {
                    idle();
                    self.done = true;
                }
                Err(RecvTimeoutError::Disconnected) => return None,
            }
        }
    }
}

/// Prepared statements a write connection keeps.
const WRITER_STATEMENTS: usize = 512;

/// A connection the writer (or setup) uses. Each connection belongs to one
/// thread, so SQLite's own mutexes are off (they cost about 3% of the
/// writer's time).
pub fn open_write(path: &Path, cache_mib: i64) -> Result<Connection> {
    let conn = write_connection(path, cache_mib)?;
    crate::search::files::attach(&conn)?;
    Ok(conn)
}

fn write_connection(path: &Path, cache_mib: i64) -> Result<Connection> {
    let mut conn = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_WRITE
            | OpenFlags::SQLITE_OPEN_CREATE
            | OpenFlags::SQLITE_OPEN_NO_MUTEX
            | OpenFlags::SQLITE_OPEN_URI,
    )?;
    tune(&conn)?;
    crate::activity::trace_statements(&conn, crate::activity::Connection::Writer);
    crate::sql_functions::register_index(&conn)?;
    crate::content::sync_before_commits(&mut conn)?;
    crate::row_keys::watch_inserts(&mut conn)?;
    writer_settings(&conn, cache_mib)?;
    conn.pragma_update(None, "wal_autocheckpoint", WAL_AUTOCHECKPOINT)?;
    Ok(conn)
}

/// Releases unused clean pages from a connection's SQLite page cache back
/// to the allocator. Called once a writer or helper thread goes idle after a
/// burst or rebuild, so cold cache pages do not stay allocated or swapped out.
pub(crate) fn shrink_memory(conn: &Connection) {
    if let Err(error) = conn.execute_batch("PRAGMA shrink_memory;") {
        crate::log!(warning, "shrink memory: {error}");
    }
}

/// The statement cache and page cache of a write connection.
pub(crate) fn writer_settings(conn: &Connection, cache_mib: i64) -> Result<()> {
    // The writer runs a few hundred distinct statements per batch; rusqlite
    // keeps 16 by default, so most were parsed again for every batch.
    conn.set_prepared_statement_cache_capacity(WRITER_STATEMENTS);
    conn.pragma_update(None, "cache_size", -(cache_mib * 1024))?;
    // Mapped pages count as resident memory and speed up reads only; the
    // writer's reads go through its page cache.
    conn.pragma_update(None, "mmap_size", 0)?;
    Ok(())
}

/// Pipeline writers checkpoint between turns. Closing them must not start a
/// potentially large WAL copy. Committed frames remain readable.
/// Offline setup connections keep the usual checkpoint-on-close behavior.
pub(crate) fn open_runtime_writer(path: &Path, cache_mib: i64) -> Result<Connection> {
    let conn = runtime_catalog(path, cache_mib)?;
    crate::search::files::attach(&conn)?;
    Ok(conn)
}

/// At startup the selected search set can belong to an older rule.
/// Open the catalog first so the schema transaction can replace it.
fn runtime_catalog(path: &Path, cache_mib: i64) -> Result<Connection> {
    let conn = write_connection(path, cache_mib)?;
    conn.set_db_config(
        rusqlite::config::DbConfig::SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE,
        true,
    )?;
    Ok(conn)
}

/// The connection of one archive file's writer: `main` in memory with the
/// file attached writable under its schema name, so every statement names
/// its tables as `<schema>.<table>`. Its temporary tables spill to disk. Its
/// commits do not sync: every one goes through [`crate::snapshot_lock::commit`],
/// which syncs the file's log after the commit is visible, outside the
/// readers' lock.
pub(crate) fn open_archive_writer(
    archive: &Archive,
    schema: crate::source::ArchiveSchema,
) -> Result<Connection> {
    let conn = Connection::open_with_flags(
        ":memory:",
        OpenFlags::SQLITE_OPEN_READ_WRITE
            | OpenFlags::SQLITE_OPEN_NO_MUTEX
            | OpenFlags::SQLITE_OPEN_URI,
    )?;
    crate::source::attach_writable(&conn, &archive.paths, schema)?;
    conn.busy_timeout(BUSY_TIMEOUT)?;
    conn.pragma_update(Some(schema.name()), "synchronous", "normal")?;
    conn.pragma_update(Some(schema.name()), "journal_size_limit", WAL_FILE_LIMIT)?;
    conn.pragma_update(
        Some(schema.name()),
        "wal_autocheckpoint",
        WAL_AUTOCHECKPOINT,
    )?;
    conn.pragma_update(
        Some(schema.name()),
        "cache_size",
        -(crate::memory::mib(crate::memory::ARCHIVE_WRITER_CACHE) * 1024),
    )?;
    conn.set_prepared_statement_cache_capacity(WRITER_STATEMENTS);
    conn.pragma_update(None, "mmap_size", 0)?;
    crate::sql_functions::register_with_prices(
        &conn,
        std::sync::Arc::clone(&archive.state.prices),
    )?;
    conn.set_db_config(
        rusqlite::config::DbConfig::SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE,
        true,
    )?;
    conn.pragma_update(None, "temp_store", "file")?;
    conn.pragma_update(Some("temp"), "cache_size", -1024)?;
    crate::activity::trace_statements(&conn, crate::activity::Connection::ArchiveWriter);
    Ok(conn)
}

/// A read-only connection.
pub fn open_read(path: &Path) -> Result<Connection> {
    open_read_connection(path, std::sync::Arc::new(Prices::builtin()))
}

fn open_read_connection(path: &Path, prices: std::sync::Arc<Prices>) -> Result<Connection> {
    let mut conn = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_ONLY
            | OpenFlags::SQLITE_OPEN_NO_MUTEX
            | OpenFlags::SQLITE_OPEN_URI,
    )?;
    conn.set_db_config(
        rusqlite::config::DbConfig::SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE,
        true,
    )?;
    conn.busy_timeout(BUSY_TIMEOUT)?;
    crate::activity::trace_statements(&conn, crate::activity::Connection::Reader);
    if let Some(limit) = crate::read::limit::ReadLimit::current() {
        limit.install(&mut conn)?;
    }
    // One-off readers use the setup allocation; pools override every
    // database from their aggregate budget after attaching the archive files.
    conn.pragma_update(None, "cache_size", -(cache::SETUP * 1024))?;
    conn.pragma_update(None, "mmap_size", 0)?;
    conn.pragma_update(None, "temp_store", "file")?;
    conn.pragma_update(Some("temp"), "cache_size", -1024)?;
    crate::sql_functions::register_with_prices(&conn, prices)?;
    crate::search::files::attach(&conn)?;
    Ok(conn)
}

#[cfg(test)]
mod tests;
