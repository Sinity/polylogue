//! The engine: capture, and catch-up.
//!
//! ```text
//! capture:   a source changed  -> bytes and an observation commit to the archive
//! catch-up:  archive chains x one index's chain states -> parse what differs
//! ```
//!
//! The two share the archive and a pool of workers. [`catch_up`] never
//! reads a source, and is told only that the archive committed.
//! [`capture`] hands originals to the archive independently of the
//! selected index. It keeps selected readers for derived facts such as
//! the directories indexed sessions name. What is pending is computed
//! from the archive and the index each time it is needed, by the comparison
//! `status` reports, so there is no repair path and nothing to resume: a
//! restart reads the difference again. [`parse`] is the one way stored
//! bytes become index rows, for a file that grew, a first start, a new
//! parser version and an index being rebuilt alike.

pub mod atomic_write;
mod capture;
mod catch_up;
pub mod collect;
mod compressed;
mod local_files;
mod new_index;
mod parse;
mod pool;
mod read;
mod repo_lookup;
pub mod resources;
mod run;
mod watch;

use polylogue_model::LockExt;
use polylogue_sources::{ORIGINS, OriginSpec, Support};
use polylogue_store::{
    Archive, Change, FileFacts, InputKey, Observation, ReadPool, WriteReport, Writer,
};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

mod assistant;
pub use assistant::StoredAssistantEvent;

mod chain_names;
pub mod collectors;
mod databases;
mod file_capture;
mod import;
pub use import::{AcceptedImport, FileImport, ReceivedFiles};
mod retry;
mod source_read;

/// An origin has a parse only when its declared parser or generic row-dump
/// reader supplies one. Unparsed provider bytes have no parser version to invent.
fn has_parse(origin: &OriginSpec) -> bool {
    origin.support == Support::Parsed
        || (origin.support == Support::NoParser && origin.capture.is_row_dump())
}

/// One view of the built-in registry is shared by reparse planning and what a reply is missing.
pub fn parser_contracts() -> Vec<polylogue_store::ParserContract> {
    ORIGINS
        .iter()
        .map(|origin| {
            if origin.support == Support::Kept {
                polylogue_store::ParserContract::Kept {
                    origin: origin.name.to_owned(),
                }
            } else if !has_parse(origin) {
                polylogue_store::ParserContract::RawOnly {
                    origin: origin.name.to_owned(),
                }
            } else {
                polylogue_store::ParserContract::Expected {
                    origin: origin.name.to_owned(),
                    version: origin.parse_version(),
                }
            }
        })
        .collect()
}

/// Each parsed origin's name and current parse version: the origins whose
/// chains catch-up judges.
pub(crate) fn parser_versions() -> &'static [(String, String)] {
    static VERSIONS: std::sync::OnceLock<Vec<(String, String)>> = std::sync::OnceLock::new();
    VERSIONS.get_or_init(|| {
        parser_contracts()
            .into_iter()
            .filter_map(|contract| match contract {
                polylogue_store::ParserContract::Expected { origin, version } => {
                    Some((origin, version))
                }
                polylogue_store::ParserContract::Kept { .. }
                | polylogue_store::ParserContract::RawOnly { .. } => None,
            })
            .collect()
    })
}

#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error(transparent)]
    Store(polylogue_store::StoreError),
    /// A chain's bytes cannot be read under its parse version: it stands
    /// until either changes, and is the only error recorded against a chain.
    #[error("{0}")]
    Chain(polylogue_model::ChainFailure),
    #[error(transparent)]
    Blobs(#[from] hashed_blobs::Error),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Watch(#[from] notify::Error),
    /// The archive's stop request was made while the loop worked
    /// ([`polylogue_store::Archive::stop`]).
    #[error("the loop was asked to stop")]
    Stopped,
}

impl polylogue_model::HasCause for EngineError {
    fn cause(&self) -> polylogue_model::Cause {
        use polylogue_model::Cause;
        match self {
            Self::Store(error) => error.cause(),
            Self::Chain(failure) => failure.cause(),
            Self::Blobs(error) => polylogue_store::StoreError::blob_cause(error),
            Self::Io(error) => polylogue_store::StoreError::io_cause(error),
            Self::Watch(error) => match &error.kind {
                notify::ErrorKind::Io(error) => polylogue_store::StoreError::io_cause(error),
                notify::ErrorKind::MaxFilesWatch => Cause::Environment,
                _ => Cause::Bug,
            },
            Self::Stopped => Cause::Stopping,
        }
    }

    fn code(&self) -> polylogue_model::Code {
        use polylogue_model::Code;
        match self {
            Self::Store(error) => error.code(),
            Self::Chain(failure) => failure.code(),
            Self::Blobs(hashed_blobs::Error::Corrupt { .. } | hashed_blobs::Error::Refused(_)) => {
                Code::BlobCorrupt
            }
            Self::Blobs(_) | Self::Io(_) | Self::Watch(_) => Code::Io,
            Self::Stopped => Code::ShuttingDown,
        }
    }
}

impl EngineError {
    /// The source file changed since it was compared with the archive.
    pub(crate) fn source_changed(&self) -> bool {
        let store = match self {
            Self::Store(error) => Some(error),
            Self::Io(error) => error
                .get_ref()
                .and_then(|inner| inner.downcast_ref::<polylogue_store::StoreError>()),
            _ => None,
        };
        matches!(store, Some(polylogue_store::StoreError::SourceChanged(_)))
    }
}

impl From<polylogue_model::ChainFailure> for EngineError {
    fn from(failure: polylogue_model::ChainFailure) -> Self {
        Self::Chain(failure)
    }
}

impl From<polylogue_model::Reason> for EngineError {
    fn from(reason: polylogue_model::Reason) -> Self {
        Self::Store(reason.into())
    }
}

impl EngineError {
    /// A broken invariant in the engine: reported as a bug, never retried.
    pub fn internal(message: impl ToString) -> Self {
        Self::Store(polylogue_store::StoreError::internal(message))
    }
}

impl From<polylogue_store::StoreError> for EngineError {
    fn from(error: polylogue_store::StoreError) -> Self {
        match error {
            polylogue_store::StoreError::Stopped => Self::Stopped,
            error => Self::Store(error),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Config {
    /// The one wall clock supplied by the binary boundary.
    pub clock: polylogue_model::WallClock,
    /// The home directory origins' locations are relative to.
    pub home: PathBuf,
    /// Tools' own location variables (`CLAUDE_CONFIG_DIR`, `CODEX_HOME`)
    /// as the running user set them. An origin whose root names one of
    /// these reads from it instead of its default under `home`.
    pub tool_dirs: BTreeMap<String, PathBuf>,
    /// The process allowance shared by caches, queued work and parse workers.
    pub memory_budget: polylogue_store::archive::MemoryBudget,
    /// Parse workers, bounded by CPU and memory allowances.
    pub workers: usize,
    /// Combined SQLite page-cache target for client and loop readers.
    /// Mapped reader pages are disabled. This is not a total RSS limit.
    pub reader_memory_bytes: u64,
    /// Bytes in the parse pool at once. The pool takes new work
    /// only while the bytes in flight stay under this.
    pub bytes_in_flight: u64,
    /// `/etc/machine-id`: paths from two machines never collide.
    pub machine: String,
    pub host: String,
    /// The range one part reads at most (default 16 MiB), so a large file
    /// is stored and parsed in parts (a document origin's file is read
    /// whole); an export's items commit in deliveries
    /// of about this many of its bytes. Not a limit: a record longer than
    /// this doubles the range for its input until it fits.
    pub chunk: u64,
    /// How often tool databases are read again, how long an import waits
    /// for its parse before it answers, and how long a source that moved
    /// while it was read waits to be read again (two seconds).
    pub live_every: Duration,
    /// Whether the daemon captures: provider locations, spools, tool
    /// databases and collectors (`daemon --no-sources` turns it off).
    /// Without capture the loop parses what the archive already stores and
    /// imports what it is given.
    pub captures: bool,
}

impl Config {
    // A worker can hold one parse chain and one client chain. The loop
    // needs one extra reader, without a chain reservation.
    const CHAIN_BYTES_PER_WORKER: u64 = 2 * polylogue_store::blobs::CHAIN_CACHE_KIB * 1024;
    const MIN_READER_BYTES: u64 = 3 * 1024;

    /// Apply one process budget while preserving smaller explicit working budgets.
    pub fn with_memory_budget(mut self, budget: polylogue_store::archive::MemoryBudget) -> Self {
        self.memory_budget = budget;
        self.reader_memory_bytes = self.reader_memory_bytes.min(budget.readers());
        let slots = self
            .reader_memory_bytes
            .saturating_sub(Self::MIN_READER_BYTES)
            / (Self::CHAIN_BYTES_PER_WORKER + Self::MIN_READER_BYTES);
        // Keep zero workers and an undersized single slot as explicit
        // configuration errors in reader_memory_per_connection.
        let slots = usize::try_from(slots).unwrap_or(usize::MAX).max(1);
        self.workers = self.workers.min(budget.worker_count(slots, self.workers));
        self.bytes_in_flight = self.bytes_in_flight.min(budget.in_flight());
        self.chunk = self.chunk.min(16 << 20);
        self
    }

    /// One reader slot is kept for the loop; client reads have `workers`
    /// slots. All slots share one page-cache target, split again between index,
    /// archive and optional embeddings by the store. Integer division leaves unused bytes.
    /// The target first sets aside the handles of chains being read: one
    /// per parse worker and one per client slot.
    pub fn reader_memory_per_connection(&self) -> polylogue_store::Result<u64> {
        if self.workers == 0 {
            return Err(polylogue_model::Reason::NotPositive {
                field: "workers".into(),
            }
            .into());
        }
        let overflow = || polylogue_store::StoreError::internal("reader slot count overflow");
        let Ok(workers) = u64::try_from(self.workers) else {
            return Err(overflow());
        };
        let slots = workers.checked_add(1).ok_or_else(overflow)?;
        let chains = workers
            .checked_mul(Self::CHAIN_BYTES_PER_WORKER)
            .ok_or_else(overflow)?;
        let bytes = self.reader_memory_bytes.saturating_sub(chains) / slots;
        if bytes < Self::MIN_READER_BYTES {
            return Err(polylogue_model::Reason::BadConfiguration {
                problem: "the reader memory budget needs at least 3 KiB per connection".into(),
            }
            .into());
        }
        Ok(bytes)
    }

    /// The directory an origin's locations are relative to.
    pub fn root(&self, root: polylogue_sources::origin::Root) -> PathBuf {
        match root.env.and_then(|var| self.tool_dirs.get(var)) {
            Some(dir) if dir.is_absolute() => dir.clone(),
            Some(dir) => self.home.join(dir),
            None => self.home.join(root.default),
        }
    }

    /// Polylogue's own state directory (`$XDG_STATE_HOME/polylogue`): the
    /// spools, and what their writers keep beside them.
    pub fn state_dir(&self) -> PathBuf {
        self.root(polylogue_sources::origin::Root::STATE)
            .join(polylogue_sources::origin::STATE_DIR)
    }

    /// Where Polylogue's own writer puts the files of the spool origin
    /// `origin`, which the loop then collects.
    ///
    /// # Panics
    /// When `origin` is not a spool origin: the names are constants.
    pub fn spool_dir(&self, origin: &str) -> PathBuf {
        let spec = polylogue_sources::origin::by_name(origin)
            .unwrap_or_else(|| panic!("no origin {origin}"));
        let dir = spec
            .spool_dir()
            .unwrap_or_else(|| panic!("{origin} is not a spool origin"));
        self.root(spec.root).join(dir)
    }

    /// Construct from facts captured once by the binary. Location overrides
    /// are resolved to absolute paths before they cross this boundary.
    pub fn new(
        home: PathBuf,
        tool_dirs: BTreeMap<String, PathBuf>,
        machine: String,
        host: String,
        workers: usize,
        clock: polylogue_model::WallClock,
    ) -> Result<Self, EngineError> {
        if !home.is_absolute() || tool_dirs.values().any(|path| !path.is_absolute()) {
            return Err(polylogue_model::Reason::BadConfiguration {
                problem: "configured locations must be absolute".into(),
            }
            .into());
        }
        if workers == 0 || machine.trim().is_empty() || host.trim().is_empty() {
            return Err(polylogue_model::Reason::BadConfiguration {
                problem: "resource and host identity inputs must be nonempty".into(),
            }
            .into());
        }
        // The working shares at most; the budget the process is given
        // (`with_memory_budget`, which the engine applies) lowers them and
        // the worker count, so a default never caps a larger machine.
        Ok(Self {
            clock,
            home,
            tool_dirs,
            workers,
            memory_budget: Default::default(),
            reader_memory_bytes: 128 << 20,
            bytes_in_flight: 512 << 20,
            machine,
            host,
            chunk: 16 << 20,
            live_every: Duration::from_secs(2),
            captures: true,
        })
    }
}

/// Time and input bytes spent capturing ordinary files. Parallel ranges
/// contribute their durations separately.
#[derive(Debug, Default, Clone, Copy, Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct CaptureTimes {
    /// Source bytes read to establish equality with the archived prefix.
    pub prefix_bytes: u64,
    /// Of those, the bytes compared with stored bytes read back from the
    /// archive; the others were proved by the hash of a whole stored blob.
    #[serde(default)]
    pub prefix_stored_bytes: u64,
    /// Encoded segment bytes read to check the committed rollout blobs.
    #[serde(default)]
    pub prefix_encoded_bytes: u64,
    pub prefix_seconds: f64,
    /// From handing the capture to the pool to a worker starting it.
    pub worker_queue_seconds: f64,
    /// The worker's whole time, including range reads and preparing writes.
    pub worker_seconds: f64,
    /// Range checks and reads, apart from prefix comparison.
    pub range_read_seconds: f64,
    pub parse_seconds: f64,
    /// From handing a prepared range to the writer until its result arrives.
    pub write_ack_seconds: f64,
}

impl CaptureTimes {
    fn add(&mut self, other: Self) {
        self.prefix_bytes += other.prefix_bytes;
        self.prefix_stored_bytes += other.prefix_stored_bytes;
        self.prefix_encoded_bytes += other.prefix_encoded_bytes;
        self.prefix_seconds += other.prefix_seconds;
        self.worker_queue_seconds += other.worker_queue_seconds;
        self.worker_seconds += other.worker_seconds;
        self.range_read_seconds += other.range_read_seconds;
        self.parse_seconds += other.parse_seconds;
        self.write_ack_seconds += other.write_ack_seconds;
    }

    fn is_empty(&self) -> bool {
        self.prefix_bytes == 0
            && self.prefix_seconds == 0.0
            && self.worker_queue_seconds == 0.0
            && self.worker_seconds == 0.0
            && self.range_read_seconds == 0.0
            && self.parse_seconds == 0.0
            && self.write_ack_seconds == 0.0
    }
}

/// What the loop found and did over some time (between two idle points,
/// during one import, since it started), for `status`.
#[derive(Debug, Default, Clone, Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct Report {
    /// Authored records restored from imported bundles.
    pub authored: UserStateReport,
    /// Walks of every source, apart from looks at paths the watcher named.
    pub full_scans: u64,
    /// Source files looked at.
    pub inputs_seen: u64,
    pub inputs_changed: u64,
    /// Bytes read from input files and stored chains (captured bytes plus parsed bytes).
    pub bytes_read: u64,
    #[serde(default, skip_serializing_if = "CaptureTimes::is_empty")]
    pub file_capture: CaptureTimes,
    /// Bytes added to the archive: a blob or chunk it already held counts
    /// nothing.
    pub bytes_stored: u64,
    pub segment_syncs: u64,
    pub segment_bytes_written: u64,
    pub blobs_appended: u64,
    pub blobs_deduplicated: u64,
    #[serde(
        default,
        skip_serializing_if = "polylogue_store::ArchiveWriteWork::is_empty"
    )]
    pub archive_write: polylogue_store::ArchiveWriteWork,
    pub messages_written: u64,
    /// Sessions whose summaries were computed while a caller waited.
    pub sessions_summarized: u64,
    /// An import left previously queued derived values to the background worker.
    #[serde(default)]
    pub summaries_pending: bool,
    pub seconds: f64,
    /// Each stage's name and total seconds, in order of first use.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stages: Vec<(String, f64)>,
    pub unreadable_roots: Vec<PathBuf>,
    /// What failed, each with what it happened to and its cause. In
    /// `status`, what is failing now.
    pub errors: Vec<polylogue_model::Failure>,
    /// True when work is left that waits for a time to come: a source
    /// that moved while it was read, a chain to be read again.
    #[serde(default)]
    pub more_work: bool,
}

impl Report {
    /// Adds what was done later; unreadable roots and errors accumulate.
    /// Phases describe one report and are not added.
    pub fn add(&mut self, next: Report) {
        self.authored.applied += next.authored.applied;
        self.authored.present += next.authored.present;
        self.full_scans += next.full_scans;
        self.inputs_seen += next.inputs_seen;
        self.inputs_changed += next.inputs_changed;
        self.bytes_read += next.bytes_read;
        self.file_capture.add(next.file_capture);
        self.bytes_stored += next.bytes_stored;
        self.segment_syncs += next.segment_syncs;
        self.segment_bytes_written += next.segment_bytes_written;
        self.blobs_appended += next.blobs_appended;
        self.blobs_deduplicated += next.blobs_deduplicated;
        self.archive_write.add(next.archive_write);
        self.messages_written += next.messages_written;
        self.sessions_summarized += next.sessions_summarized;
        self.summaries_pending = next.summaries_pending;
        self.seconds += next.seconds;
        for root in next.unreadable_roots {
            if !self.unreadable_roots.contains(&root) {
                self.unreadable_roots.push(root);
            }
        }
        self.errors.extend(next.errors);
        self.more_work = next.more_work;
    }

    fn record_writes(&mut self, report: WriteReport) {
        self.messages_written += report.messages;
        self.segment_syncs += report.segment_syncs;
        self.segment_bytes_written += report.segment_bytes_written;
        self.blobs_appended += report.blobs_appended;
        self.blobs_deduplicated += report.blobs_deduplicated;
        self.archive_write.add(report.archive_write);
        self.errors.extend(report.errors);
    }
}

/// How long the loop runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lifetime {
    /// Until it is told to stop: the daemon's service.
    UntilStopped,
    /// Until the loop is idle with nothing queued
    /// (`daemon --until-idle`).
    UntilIdle,
}

/// What a loop did from its start to its end, for `daemon --until-idle`.
#[derive(Debug, Default, Clone, Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct RunSummary {
    /// Times the loop went from working to idle.
    pub times_idle: u64,
    /// Imports it took while running.
    pub imports: u64,
    /// Everything done, added together; `seconds` is the time the loop
    /// thread worked.
    pub work: Report,
}

/// What the running loop reports, for `status`. A client that waits for a
/// change to be read waits until the change shows and the loop is not
/// busy: rows become visible to readers before their summaries are.
#[derive(Debug, Default, Clone, Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct LoopStatus {
    pub full_scans: u64,
    /// Capture or catch-up has something found, pending or in flight, an
    /// import is being taken, or summaries are being computed.
    pub busy: bool,
    /// Times the loop went from working to idle since it started.
    pub times_idle: u64,
    /// What was done the last time the loop worked, with what is failing
    /// now.
    pub last_report: Report,
    /// Everything done since the loop started, added together.
    #[serde(default)]
    pub since_start: Report,
    /// When `last_report` ended.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_report_at: Option<polylogue_model::Timestamp>,
}

/// The running loop's [`LoopStatus`] and a count of the changes to what
/// `status` reports, so a client waits for the next change instead of
/// polling. The loop counts its own changes; the daemon counts the others
/// (a status snapshot read after a commit) with [`Self::changed`].
#[derive(Default)]
pub struct SharedLoopStatus {
    on_problem_change: std::sync::OnceLock<Box<dyn Fn() + Send + Sync>>,
    state: Mutex<(LoopStatus, u64)>,
    signal: std::sync::Condvar,
}

impl std::fmt::Debug for SharedLoopStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedLoopStatus")
            .field("state", &self.state)
            .finish_non_exhaustive()
    }
}

impl SharedLoopStatus {
    pub fn new(status: LoopStatus) -> Self {
        Self {
            on_problem_change: Default::default(),
            state: Mutex::new((status, 0)),
            signal: std::sync::Condvar::new(),
        }
    }

    pub fn get(&self) -> LoopStatus {
        self.state.locked().0.clone()
    }

    /// A new source problem may have no archive commit to wake observers.
    pub fn on_problem_change(&self, notify: impl Fn() + Send + Sync + 'static) {
        assert!(
            self.on_problem_change.set(Box::new(notify)).is_ok(),
            "problem observer already installed"
        );
    }

    /// Changes the loop's status and counts the change.
    pub fn update(&self, change: impl FnOnce(&mut LoopStatus)) {
        let mut state = self.state.locked();
        let before = state.0.last_report.unreadable_roots.clone();
        change(&mut state.0);
        let changed = before != state.0.last_report.unreadable_roots;
        state.1 += 1;
        drop(state);
        if changed && let Some(notify) = self.on_problem_change.get() {
            notify()
        }
        self.signal.notify_all();
    }

    /// Counts a change to something else `status` reports.
    pub fn changed(&self) {
        self.state.locked().1 += 1;
        self.signal.notify_all();
    }

    /// The changes counted since the loop started.
    pub fn changes(&self) -> u64 {
        self.state.locked().1
    }

    /// Waits until the count of changes passes `seen`, `until` comes, or
    /// the caller cancels. A cancellation wakes the wait without counting
    /// a status change.
    pub fn wait_past(
        self: &Arc<Self>,
        seen: u64,
        until: Instant,
        cancellation: Option<&polylogue_store::cancellation::Cancellation>,
    ) -> u64 {
        let _wake: Option<polylogue_store::cancellation::CancellationWake> =
            cancellation.map(|stop| {
                let status = Arc::clone(self);
                stop.on_cancel(move || {
                    let _state: std::sync::MutexGuard<'_, (LoopStatus, u64)> =
                        status.state.locked();
                    status.signal.notify_all();
                })
            });
        let mut state = self.state.locked();
        while state.1 <= seen && cancellation.is_none_or(|stop| !stop.is_cancelled()) {
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            state = polylogue_model::unpoisoned(self.signal.wait_timeout(state, left)).0;
        }
        state.1
    }

    /// Waits until `ready` holds for the loop's status or `until` comes;
    /// the status that held, or `None` when the time ran out.
    pub fn wait_for(
        &self,
        until: Instant,
        mut ready: impl FnMut(&LoopStatus) -> bool,
    ) -> Option<LoopStatus> {
        let mut state = self.state.locked();
        loop {
            if ready(&state.0) {
                return Some(state.0.clone());
            }
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return None;
            }
            state = polylogue_model::unpoisoned(self.signal.wait_timeout(state, left)).0;
        }
    }
}

#[derive(Debug, Default, Clone, Serialize, serde::Deserialize)]
pub struct ImportOptions {
    pub origin: Option<String>,
    /// Recognize and classify every member, storing nothing.
    pub dry_run: bool,
    /// Computed by the accepting channel; imported bytes never supply it.
    #[serde(skip)]
    pub authorship: Option<polylogue_model::authorship::Authorship>,
}

#[derive(Debug, Clone, Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct ImportRefusal {
    pub path: PathBuf,
    pub code: polylogue_model::Code,
    pub reason: String,
    /// The structures recognition actually tried, in order.
    pub structures_tried: Vec<String>,
    /// Where a text that begins as JSON first fails to parse.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub syntax: Option<SyntaxPosition>,
}

/// The first syntax failure of a refused JSON text. `byte` is the offset
/// in the member's bytes; `line` and `column` count from 1 as editors do.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct SyntaxPosition {
    pub byte: u64,
    pub line: u64,
    pub column: u64,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct ImportClassification {
    pub path: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub container_member: Option<ImportContainerMember>,
    pub origin: Option<String>,
    pub class: String,
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accepted: Option<ImportedMember>,
}

/// Where one classified member was stored, independent of its derived rows.
#[derive(Debug, Clone, Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct ImportedMember {
    pub input: String,
    pub chain: i64,
    pub bytes: u64,
}

/// The entry's original position in its container, including when names repeat.
#[derive(Debug, Clone, Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct ImportContainerMember {
    pub container: polylogue_model::BlobHash,
    pub position: u64,
}

#[derive(Debug, Default, Clone, Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct ImportPackage {
    pub path: PathBuf,
    /// The content address of the original file stored by this request.
    /// A directory or a dry run does not store a single original file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub original: Option<polylogue_model::BlobHash>,
    pub sessions: u64,
    pub documents: u64,
    pub assets: u64,
}

#[derive(Debug, Default, Clone, Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct ImportReport {
    pub packages: Vec<ImportPackage>,
    pub refused: Vec<ImportRefusal>,
    pub members: Vec<ImportClassification>,
    pub imported: Vec<PathBuf>,
    /// Files whose bytes are already in the archive.
    pub already_stored: Vec<PathBuf>,
    /// The user state Polylogue exports carried.
    pub user_state: UserStateReport,
    /// What the import did.
    pub work: Report,
    /// When what the import stored can be read.
    #[serde(default)]
    pub readable: Readable,
    /// Current parses with skipped or unreadable records. Known skips do not reduce readability.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub record_outcomes: Vec<ImportRecordOutcome>,
    /// The archive position after the import's commits. `readable` describes
    /// the accepted inputs as seen by a serving reader at or beyond this cut.
    #[serde(default)]
    pub position: polylogue_store::archive::writer::Position,
    /// The most encoded bytes held in scratch at once while members were
    /// handed on (`polylogue_store::staging::held_bytes`, sampled as each
    /// member arrives and before each group is stored).
    #[serde(skip)]
    pub scratch_peak: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct ImportRecordOutcome {
    pub path: PathBuf,
    #[serde(flatten)]
    pub records: polylogue_store::read::ImportRecordOutcomes,
}

/// Readability of the imported inputs that have parsers, in the serving index.
#[derive(
    Debug, Default, Clone, PartialEq, Eq, Serialize, serde::Deserialize, schemars::JsonSchema,
)]
#[serde(tag = "when", rename_all = "snake_case")]
pub enum Readable {
    #[default]
    Now,
    Incomplete {
        pending: Vec<PathBuf>,
        failed: Vec<polylogue_model::Failure>,
    },
}

/// Historical authored records restored through the recorded import ingress.
#[derive(
    Debug, Default, Clone, PartialEq, Eq, Serialize, serde::Deserialize, schemars::JsonSchema,
)]
pub struct UserStateReport {
    /// Written into this archive.
    pub applied: u64,
    /// Already here, from an earlier import or the archive's own history.
    pub present: u64,
}

/// Messages the loop thread waits on.
pub enum LoopMsg {
    /// Something changed under a watched location.
    Changed,
    /// Wake the scheduler for a group the inputs writer has already accepted.
    Received(ReceivedFiles),
    /// Account for work performed by one file import outside the loop.
    ImportWork(Box<Report>),
    AssistantEvent {
        frame: Box<polylogue_sources::assistant::Frame>,
        author: polylogue_model::authorship::Authorship,
        parent: Option<Arc<polylogue_store::writer::ParentLifetime>>,
        reply: SyncSender<polylogue_store::Result<StoredAssistantEvent>>,
    },
    /// Chains were made pending outside the loop (`dev reparse`): the
    /// walk reads every input again.
    WalkAgain,
    /// Build a new index beside the serving one, which serves once it has
    /// caught up.
    NewIndex {
        serving: Arc<std::sync::RwLock<polylogue_store::WriterSender>>,
        /// The request that asked: when it is cancelled or its deadline
        /// passes, the build is given up.
        parent: Option<Arc<polylogue_store::writer::ParentLifetime>>,
        reply: SyncSender<Result<polylogue_store::archive::writer::Position, EngineError>>,
    },
    /// Ends the loop: [`Engine::run`] returns once the tasks in flight have
    /// ended. The archive's stop request sends it to wake a waiting loop;
    /// that request also ends reads and parsing at their next check.
    Stop,
}

pub struct Engine {
    pub config: Config,
    pub archive: Archive,
    /// Dropped before the writers: workers finish what they hold first.
    pool: pool::Pool,
    /// Signalled when a task's result is with its owner.
    answered: crossbeam_channel::Receiver<()>,
    capture: capture::Capture,
    /// Brings the serving index to the archive.
    catch_up: catch_up::CatchUp,
    /// An empty index catching up beside the serving one, until it serves.
    new_index: Option<new_index::NewIndex>,
    writer: Writer,
    /// The serving index's readers.
    reads: Arc<ReadPool>,
    import_reads: ReadPool,
    blobs: Arc<polylogue_store::blobs::Blobs>,
    /// What the loop thread is doing since it was last idle.
    phases: run::Phases,
    /// The failure of the loop's last step, until a step works.
    loop_failure: Option<polylogue_model::Failure>,
    /// Authored records of imported bundles are restored once at open and
    /// after an import that could not finish restoring them.
    bundles_to_restore: bool,
    /// Index files no reader holds any more wait to be collected.
    collect_indexes: bool,
    /// A table group may wait to be recomputed: looked at when no input
    /// waits.
    recomputing: bool,
    recompute_stage: Option<polylogue_store::activity::StageHandle>,
}

impl Engine {
    /// A handle for user writes (notes, deliveries, settings), which go
    /// through the same writer as the loop's batches.
    pub fn writer(&self) -> polylogue_store::WriterSender {
        self.writer.sender()
    }

    /// Starts the writers on an archive the caller has locked.
    pub fn new(config: Config, archive: Archive) -> Result<Self, EngineError> {
        let budget = config.memory_budget;
        let config = config.with_memory_budget(budget);
        let archive = archive.with_memory_budget(config.memory_budget);
        let writer = Writer::start(&archive)?;
        let engine = Self::with_writer(config, archive, writer)?;
        polylogue_store::log!(
            info,
            "engine: {} parse workers, {} byte memory budget",
            engine.config.workers,
            engine.archive.memory_budget().total()
        );
        Ok(engine)
    }

    fn with_writer(config: Config, archive: Archive, writer: Writer) -> Result<Self, EngineError> {
        let read_memory = config.reader_memory_per_connection()?;
        let blobs = Arc::new(archive.blobs()?);
        let (answer, answered) = crossbeam_channel::bounded(1);
        let pool = pool::Pool::new(
            config.workers,
            config.bytes_in_flight,
            pool::Context {
                archive: archive.clone(),
                blobs: Arc::clone(&blobs),
                chunk: config.chunk,
                read_memory,
                originals: writer.archive().clone(),
            },
            answer.clone(),
        );
        let catch_up = catch_up::CatchUp::new(writer.sender(), read_memory, config.chunk, answer)?;
        pool.lend_to(&catch_up.writer);
        let reads = Arc::clone(&catch_up.reads);
        Ok(Self {
            capture: capture::Capture::new(
                config.clone(),
                archive.clone(),
                Arc::clone(&blobs),
                writer.sender(),
                Arc::clone(&reads),
            ),
            import_reads: writer.read_pool(1, read_memory)?,
            config,
            archive,
            pool,
            answered,
            catch_up,
            new_index: None,
            writer,
            reads,
            blobs,
            phases: Default::default(),
            loop_failure: None,
            bundles_to_restore: true,
            // An earlier run may have left unused index files.
            collect_indexes: true,
            recomputing: true,
            recompute_stage: None,
        })
    }
}

/// A location's input ID ([`polylogue_sources::InputIdentity::Location`]):
/// the first 32 hex digits of `blake3(machine \0 real path bytes)`, stable
/// for one file on one machine. The real path has its directory's symlinks
/// resolved, so a file reached through a linked directory (`~/.claude`
/// linked to `$CLAUDE_CONFIG_DIR`) is one input; the file itself need not
/// exist, so a deleted file keeps its ID.
pub(crate) fn location_id(machine: &str, path: &Path) -> String {
    let real = match (path.parent(), path.file_name()) {
        (Some(directory), Some(name)) => std::fs::canonicalize(directory)
            .map(|directory| directory.join(name))
            .unwrap_or_else(|_| path.to_owned()),
        _ => path.to_owned(),
    };
    let mut h = blake3::Hasher::new();
    h.update(machine.as_bytes());
    h.update(b"\0");
    h.update(real.as_os_str().as_encoded_bytes());
    h.finalize().to_hex()[..32].to_owned()
}

#[cfg(test)]
impl Engine {
    /// What a worker's task reads from, for a test that runs one itself.
    pub(crate) fn worker_context(&self) -> pool::Context {
        pool::Context {
            archive: self.archive.clone(),
            blobs: Arc::clone(&self.blobs),
            chunk: self.config.chunk,
            read_memory: self.config.reader_memory_per_connection().unwrap(),
            originals: self.writer.archive().clone(),
        }
    }

    /// Hands captures a test compared itself to the workers and waits for
    /// them and for the parses they lead to.
    #[cfg(test)]
    pub(crate) fn execute_captures(
        &mut self,
        files: Vec<file_capture::FileCapture>,
        report: &mut Report,
    ) -> Result<(), EngineError> {
        for file in files {
            self.capture.queue_file(file);
        }
        self.drive(report, None, Self::quiet)?;
        self.flush(report)
    }
}

#[cfg(test)]
fn test_config() -> Config {
    Config::new(
        PathBuf::from("/synthetic/home"),
        BTreeMap::new(),
        "synthetic-machine".into(),
        "synthetic-host".into(),
        2,
        polylogue_model::WallClock::fixed("2026-10-07T10:00:00Z".parse().unwrap()),
    )
    .unwrap()
}
