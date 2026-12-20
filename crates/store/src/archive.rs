//! The archive directory, its single-writer lock and connection settings.

pub(crate) mod commit_identity;
pub mod index_build;
pub(crate) mod index_instance;
pub(crate) mod metadata;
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

/// One process allowance, split between the index writer's and readers'
/// caches and the work in flight. The allowance is the memory available when
/// the process starts, capped by its cgroup and ancestors. The budget is three
/// quarters of it, leaving room for the program, the allocator's slack and
/// the kernel. Nothing is capped at a fixed size: a machine with more memory
/// gives every share more.
#[derive(Debug, Clone, Copy)]
pub struct MemoryBudget {
    total: u64,
}
impl Default for MemoryBudget {
    fn default() -> Self {
        Self::from_allowance(4 << 30)
    }
}

/// A parse worker's own memory, at least, from the third of the budget the
/// workers share.
const WORKER_MEMORY: u64 = 128 << 20;

impl MemoryBudget {
    pub fn from_allowance(bytes: u64) -> Self {
        Self {
            total: bytes.saturating_mul(3).saturating_div(4),
        }
    }
    /// The share given to a replacement index writer running beside the
    /// serving writer, so both stay within the single process allowance.
    pub fn replacement(self) -> Self {
        Self {
            total: (self.total / 2).max(1),
        }
    }
    pub fn total(self) -> u64 {
        self.total
    }
    /// The index writer's page cache: half, so the pages of the indexes
    /// keyed at random (message and text IDs) stay resident while the index
    /// grows. Past the cache, every random insert and lookup reads a page
    /// back, and a full reindex slows as the index grows.
    pub fn writer_cache_mib(self) -> i64 {
        ((self.total / 2) >> 20).max(1) as i64
    }
    /// The composed message values a writer batch keeps from its parses,
    /// so composition need not read them back: a sixty-fourth.
    pub fn prepared_bytes(self) -> usize {
        usize::try_from(self.total / 64)
            .unwrap_or(usize::MAX)
            .max(32 << 20)
    }
    /// The page cache of each archive file's writer.
    pub fn archive_cache_mib(self) -> i64 {
        ((self.total / 32) >> 20).max(1) as i64
    }
    pub fn search_cache_mib(self) -> i64 {
        ((self.total / 64) >> 20).max(1) as i64
    }
    /// The read pool's caches together, and the parsed work in flight: each
    /// a sixteenth.
    pub fn readers(self) -> u64 {
        self.total / 16
    }
    pub fn in_flight(self) -> u64 {
        self.total / 16
    }
    /// The most the daemon's resident set may hold: an eighth.
    pub fn resident(self) -> u64 {
        self.total / 8
    }
    /// The estimated share for summary work in flight. A KiB per input
    /// row accounts for transcript entries, fold state and intermediate rows.
    pub(crate) fn summary_work_kib(self) -> u64 {
        (self.total / 16 / 1024).max(1)
    }
    /// Parse workers: one per core the process may use, as long as each has
    /// at least [`WORKER_MEMORY`] of a third of the budget.
    pub fn worker_count(self, cores: usize, requested: usize) -> usize {
        cores
            .min(requested)
            .min((self.total / 3 / WORKER_MEMORY) as usize)
            .max(1)
    }
}

/// An opened archive directory (`$XDG_DATA_HOME/polylogue`). A directory
/// Polylogue creates has copy-on-write turned off on btrfs; an existing one
/// keeps its own setting. Blobs are checked with BLAKE3.
#[derive(Debug, Clone)]
pub struct Archive {
    memory: MemoryBudget,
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
    owner: Mutex<Option<Arc<File>>>,
    /// Why an archive writer of this open stopped while the process went on.
    pub(crate) writer_exits: crate::writer_exit::WriterExits,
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

    pub fn memory_budget(&self) -> MemoryBudget {
        self.memory
    }
    pub fn with_memory_budget(mut self, budget: MemoryBudget) -> Self {
        self.memory = budget;
        self
    }
    pub fn index_log_limit(&self) -> IndexLogLimit {
        *self.index_log
    }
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
            memory: MemoryBudget::default(),
            index_log: std::sync::Arc::default(),
            root: paths.home().to_path_buf(),
            paths,
            stop: crate::cancellation::Cancellation::stop_request(),
            state: std::sync::Arc::new(OpenState {
                provider_calls: Default::default(),
                scope: Default::default(),
                index: Default::default(),
                prices: std::sync::Arc::new(Prices::new(catalog)),
                owner: Mutex::default(),
                writer_exits: Default::default(),
            }),
        }
    }

    /// Creates the directory with copy-on-write off and the databases at
    /// their current versions, or opens an existing one. Takes the writer
    /// lock; a second daemon on the same archive is refused. Without a usable
    /// index, the installed index starts empty and catch-up fills it.
    pub fn open_or_create(root: &Path) -> Result<(Self, ArchiveLock)> {
        Self::open_for_serving_with_progress(root, |_| {})
    }

    /// [`Self::open_or_create`], reporting each step before it starts.
    pub fn open_for_serving_with_progress(
        root: &Path,
        step: impl FnMut(&'static str),
    ) -> Result<(Self, ArchiveLock)> {
        let (archive, lock, _) = Self::open_with_prepared_index(
            root,
            None,
            polylogue_model::Catalog::builtin_shared(),
            step,
        )?;
        Ok((archive, lock))
    }

    /// Opens the archive's writer and optionally checks a prepared index
    /// directory. Its writer will catch up before selecting it.
    pub fn open_with_prepared_index(
        root: &Path,
        prepared: Option<&std::ffi::OsStr>,
        catalog: std::sync::Arc<polylogue_model::Catalog>,
        mut step: impl FnMut(&'static str),
    ) -> Result<(Self, ArchiveLock, Option<index_build::PreparedReplacement>)> {
        step("locking the archive");
        let mut lock = Self::begin_open(root, catalog)?;
        let (archive, prepared) = lock.open(prepared, step)?;
        Ok((archive, lock, prepared))
    }

    /// Claims the archive without touching its scratch space or databases.
    pub fn begin_open(root: &Path, catalog: Arc<polylogue_model::Catalog>) -> Result<ArchiveLock> {
        let archive = Self::with_catalog(crate::paths::HomePaths::of(root), catalog);
        metadata::check_layout(&archive.paths)?;
        archive.lock()
    }
}

impl ArchiveLock {
    /// Opens only the archive bound to this lock. Keep the lock through
    /// writer shutdown, including when startup itself fails.
    pub fn open(
        &mut self,
        prepared: Option<&std::ffi::OsStr>,
        mut step: impl FnMut(&'static str),
    ) -> Result<(Archive, Option<index_build::PreparedReplacement>)> {
        let archive = self.opening.take().ok_or_else(|| {
            StoreError::stored_data("this archive owner already attempted to open")
        })?;
        metadata::check_layout(&archive.paths)?;
        step("clearing scratch");
        clear_directory(&archive.paths.scratch_dir())?;
        fs::create_dir_all(archive.paths.staging_dir())?;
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
        fs::create_dir_all(archive.paths.segments_dir())?;
        let mut changed = false;
        for file in schema::ARCHIVE_FILES {
            step("opening and checking an archive file");
            let recorded = json.formats.get(file.schema);
            // A file archive.json records was lost; making it again empty
            // would hide the loss.
            if recorded != 0 && !file.schema.path(&archive.paths).try_exists()? {
                return Err(StoreError::stored_data(format!(
                    "archive.json names {}.db at format {recorded}, but the file is missing; \
                     put archive/ back from the backup it was taken with",
                    file.schema.name()
                )));
            }
            let conn = Connection::open_in_memory()?;
            // Closing the check must not copy a serving archive's committed
            // log into its file; the writers checkpoint between turns.
            conn.set_db_config(
                rusqlite::config::DbConfig::SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE,
                true,
            )?;
            crate::source::attach_unopened(&conn, &archive.paths, file.schema)?;
            let format = schema::archive_file::open(
                &conn,
                file,
                (recorded != 0).then_some(recorded),
                &json.archive_id,
            )?;
            if file.schema == crate::source::ArchiveSchema::Inputs {
                ensure_cursor_key(&conn)?;
            }
            if format != recorded {
                json.formats.set(file.schema, format);
                changed = true;
            }
        }
        if changed {
            metadata::write(&archive.paths, &json)?;
        }
        let replacement = if let Some(directory) = prepared {
            step("checking the prepared index");
            Some(index_build::open_prepared(&archive, directory)?)
        } else {
            // Unused index files are collected by the serving loop, so
            // deleting an old generation never delays the start.
            index_build::prepare(&archive, &mut step)?;
            None
        };
        Ok((archive, replacement))
    }
}

impl Archive {
    /// The archive's recorded mode, read without opening or creating a database.
    pub fn recorded_mode(root: &Path) -> Result<Option<Mode>> {
        Ok(metadata::read(&crate::paths::HomePaths::of(root))?.map(|json| json.mode))
    }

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
        "SELECT EXISTS (SELECT 1 FROM inputs.meta WHERE key = 'cursor_key')",
        [],
    )?;
    if !exists {
        use std::io::Read as _;
        let mut key = [0; 32];
        File::open("/dev/urandom")?.read_exact(&mut key)?;
        conn.execute(
            "INSERT INTO inputs.meta (key, value) VALUES ('cursor_key', ?1)",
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
/// under copy-on-write). Best effort: other filesystems ignore it.
pub(crate) fn no_cow(dir: &Path) {
    // chattr may be absent. Copy-on-write affects throughput only.
    std::process::Command::new("chattr")
        .arg("+C")
        .arg(dir)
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
    conn: &Connection,
    schema: &str,
    path: &Path,
    limit: i64,
    wait: std::time::Duration,
) -> Result<bool> {
    let mut log = path.as_os_str().to_owned();
    log.push("-wal");
    let size = match std::fs::metadata(&log) {
        Ok(metadata) => metadata.len(),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error.into()),
    };
    let page: i64 = conn.scalar(&format!("PRAGMA {schema}.page_size"), [])?;
    if size <= limit.saturating_mul(page) as u64 {
        return Ok(false);
    }
    let _doing: crate::activity::ActivityGuard =
        crate::activity::doing("checkpointing the SQLite log");
    conn.busy_timeout(wait)?;
    let busy = conn.scalar::<i64>(&format!("PRAGMA {schema}.wal_checkpoint(TRUNCATE)"), []);
    conn.busy_timeout(BUSY_TIMEOUT)?;
    Ok(busy? == 0)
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
pub(crate) fn count_log_frames(conn: &Connection) {
    conn.wal_hook(Some(
        |wal: &rusqlite::hooks::Wal, frames: std::ffi::c_int| {
            if wal.name() == c"main" {
                LOG_FRAMES.with(|held| held.set(i64::from(frames)));
            }
            Ok(())
        },
    ));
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
    conn: &Connection,
    schema: &str,
    wait: std::time::Duration,
) -> Result<bool> {
    let _doing: crate::activity::ActivityGuard =
        crate::activity::doing("copying a SQLite log into its database");
    conn.busy_timeout(wait)?;
    let busy = conn.query_row(
        &format!("PRAGMA {schema}.wal_checkpoint(TRUNCATE)"),
        [],
        |row| row.get::<_, i64>(0),
    );
    conn.busy_timeout(BUSY_TIMEOUT)?;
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

impl Default for IndexLogLimit {
    fn default() -> Self {
        Self {
            copy_after: LOG_RESTART_BYTES,
            bytes: LOG_LIMIT_BYTES,
            hold: std::time::Duration::from_secs(60),
        }
    }
}

/// How long an archive writer waits with nothing to do before it truncates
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
    let conn = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_WRITE
            | OpenFlags::SQLITE_OPEN_CREATE
            | OpenFlags::SQLITE_OPEN_NO_MUTEX
            | OpenFlags::SQLITE_OPEN_URI,
    )?;
    tune(&conn)?;
    crate::activity::trace_statements(&conn, crate::activity::Connection::Writer);
    crate::sql_functions::register_index(&conn)?;
    crate::content::sync_before_commits(&conn)?;
    crate::row_keys::watch_inserts(&conn)?;
    writer_settings(&conn, cache_mib)?;
    conn.pragma_update(None, "wal_autocheckpoint", WAL_AUTOCHECKPOINT)?;
    crate::search::files::attach(&conn)?;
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
    let conn = open_write(path, cache_mib)?;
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
        -(archive.memory_budget().archive_cache_mib() * 1024),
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
    let conn = Connection::open_with_flags(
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
        limit.install(&conn)?;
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
