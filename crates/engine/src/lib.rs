//! The loop. One loop runs in the daemon:
//!
//! ```text
//! collect -> store -> parse -> derive -> wait
//! ```
//!
//! Each step finds its work by comparing what exists with what should
//! exist; there is no repair path, and `status` calls the same comparison.
//!
//! A parser's carried state is restored from the chain's committed parse
//! state when a plan continues it.

pub mod collect;
mod compressed;
mod local_files;
mod pool;
mod read;
mod replacement;
mod repo_lookup;
pub mod resources;
mod watch;

use databases::Databases;
use plan::{InputState, ParseWork};
use polylogue_model::LockExt;
use polylogue_sources::{ORIGINS, OriginSpec, Support};
use polylogue_store::{
    Archive, Change, FileFacts, InputKey, KnownInput, Observation, ReadPool, WriteReport, Writer,
};
use pool::{Pool, Priority};
use serde::Serialize;
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, SyncSender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

mod catch_up;
mod chain_names;
mod collectors;
mod databases;
mod failure_log;
mod file_capture;
mod import;
mod source_read;
pub use import::census::{
    Band, Census, ImportItem, OriginCensus, RefusedPath, Rows, Sessions, census,
};
pub use import::python_polylogue::{ClassCount, PythonImportReport, RefusedRow};
mod pass;
mod plan;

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
/// chains planning judges due.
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
    /// The archive's stop request was made while a pass ran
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
    /// The source file changed since its read was planned.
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
    /// The range one job reads at most (default 16 MiB), so a large file
    /// is stored and parsed in steps (a document origin's file is read whole
    /// in one job); an export's items commit in batches
    /// of about this many of its bytes. Not a limit: a record longer than
    /// this doubles the range for its input until it fits.
    pub chunk: u64,
    /// While a pass runs, its spools and recently written files are looked
    /// at this often, and what changed there goes ahead of the pass's
    /// remaining work (two seconds).
    pub live_every: Duration,
    /// Whether the loop reads capture sources: provider locations, spools,
    /// tool databases and collectors. Without them it parses and derives
    /// only what the archive already stores, and imports what it is given.
    pub reads_sources: bool,
}

impl Config {
    /// Apply one process budget while preserving smaller explicit working budgets.
    pub fn with_memory_budget(mut self, budget: polylogue_store::archive::MemoryBudget) -> Self {
        self.memory_budget = budget;
        self.workers = self
            .workers
            .min(budget.worker_count(self.workers, self.workers));
        self.reader_memory_bytes = self.reader_memory_bytes.min(budget.readers());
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
        let workers = u64::try_from(self.workers).map_err(|_| overflow())?;
        let slots = workers.checked_add(1).ok_or_else(overflow)?;
        let chains = workers
            .checked_mul(2 * polylogue_store::blobs::CHAIN_CACHE_KIB * 1024)
            .ok_or_else(overflow)?;
        let bytes = self.reader_memory_bytes.saturating_sub(chains) / slots;
        if bytes < 3 * 1024 {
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
            reads_sources: true,
        })
    }
}

/// Time and input bytes spent capturing ordinary files. Parallel ranges
/// contribute their durations separately.
#[derive(Debug, Default, Clone, Copy, Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct FileCaptureWork {
    /// Source bytes read to establish equality with the archived prefix.
    pub prefix_bytes: u64,
    pub prefix_seconds: f64,
    /// From worker submission to the start of the job.
    pub worker_queue_seconds: f64,
    /// Whole job time, including range reads, parsing, and preparing writes.
    pub worker_seconds: f64,
    /// Range checks and reads, apart from prefix comparison.
    pub range_read_seconds: f64,
    pub parse_seconds: f64,
    /// From handing a prepared range to the writer until its result arrives.
    pub write_ack_seconds: f64,
}

impl FileCaptureWork {
    fn add(&mut self, other: Self) {
        self.prefix_bytes += other.prefix_bytes;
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

/// What one pass of the loop found and did, for `status`.
#[derive(Debug, Default, Clone, Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct Pass {
    /// Historical effects accepted during stored-input replay.
    pub authored: UserStateReport,
    /// Whole-location scans, excluding changed paths and live-file checks.
    pub full_scans: u64,
    /// Input visits, summed across turns by run_pass.
    pub inputs_seen: u64,
    pub inputs_changed: u64,
    /// Bytes read from input files and stored chains (captured bytes plus parsed bytes).
    pub bytes_read: u64,
    #[serde(default, skip_serializing_if = "FileCaptureWork::is_empty")]
    pub file_capture: FileCaptureWork,
    /// Bytes the pass added to the archive: a blob or chunk it already
    /// held counts nothing.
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
    /// Sessions whose derived products the pass recomputed.
    pub sessions_derived: u64,
    /// An import left previously queued derived values to the background worker.
    #[serde(default)]
    pub derivation_pending: bool,
    pub seconds: f64,
    /// Each stage's name and total seconds, in order of first use.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stages: Vec<(String, f64)>,
    pub unreadable_roots: Vec<PathBuf>,
    /// What failed in the pass, each with what it happened to and its cause.
    pub errors: Vec<polylogue_model::Failure>,
    /// True when the pass left unfinished work (pending catch-up, database
    /// capture, source retries, or a yielded turn).
    #[serde(default)]
    pub more_work: bool,
}

impl Pass {
    /// Adds a later pass's work to this one; unreadable roots and errors
    /// accumulate. Phases describe one pass and are not aggregated.
    pub fn add(&mut self, next: Pass) {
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
        self.sessions_derived += next.sessions_derived;
        self.derivation_pending = next.derivation_pending;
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
        self.errors.extend(report.errors);
    }
}

/// How long the loop runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lifetime {
    /// Until it is told to stop: the daemon's service.
    UntilStopped,
    /// Until a pass ends with no work pending and nothing queued
    /// (`daemon --until-idle`).
    UntilIdle,
}

/// What a loop did from its start to its end, for `daemon --until-idle`.
#[derive(Debug, Default, Clone, Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct RunSummary {
    /// Passes the loop ran.
    pub passes: u64,
    /// Imports it took while running.
    pub imports: u64,
    /// The passes' work added together; `seconds` is the time spent in passes.
    pub work: Pass,
}

/// What the running loop reports, for `status`. A client that waits for a
/// change to be read waits until the change shows and the loop is not busy:
/// rows become visible to readers before the pass that wrote them has
/// derived from them.
#[derive(Debug, Default, Clone, Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct LoopStatus {
    pub full_scans: u64,
    /// A pass or import is running, or a capture continues
    /// in the next pass.
    pub busy: bool,
    /// Passes finished since the loop started.
    pub passes: u64,
    pub last_pass: Pass,
    /// Every pass's work added together since the loop started.
    #[serde(default)]
    pub since_start: Pass,
    /// When `last_pass` ended.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_pass_at: Option<polylogue_model::Timestamp>,
}

/// The running loop's [`LoopStatus`] and a count of the changes to what
/// `status` reports, so a client waits for the next change instead of
/// polling. The loop counts its own changes; the daemon counts the others
/// (a status snapshot read after a commit) with [`Self::changed`].
#[derive(Debug, Default)]
pub struct SharedLoopStatus {
    state: Mutex<(LoopStatus, u64)>,
    signal: std::sync::Condvar,
}

impl SharedLoopStatus {
    pub fn new(status: LoopStatus) -> Self {
        Self {
            state: Mutex::new((status, 0)),
            signal: std::sync::Condvar::new(),
        }
    }

    pub fn get(&self) -> LoopStatus {
        self.state.locked().0.clone()
    }

    /// Changes the loop's status and counts the change.
    pub fn update(&self, change: impl FnOnce(&mut LoopStatus)) {
        let mut state = self.state.locked();
        change(&mut state.0);
        state.1 += 1;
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
        let _wake = cancellation.map(|stop| {
            let status = Arc::clone(self);
            stop.on_cancel(move || {
                let _state = status.state.locked();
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
    pub structures_tried: Vec<String>,
}

#[derive(Debug, Clone, Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct ImportClassification {
    pub path: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub container_member: Option<ImportContainerMember>,
    pub origin: Option<String>,
    pub class: String,
    pub reason: Option<String>,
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
    pub pass: Pass,
    /// What became of each vector of a Python Polylogue vector store.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub python_import: Option<PythonImportReport>,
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

/// Runtime import failures retain typed store errors for the accepting
/// transport's shared error classifier, including changes of access scope.
#[derive(Debug)]
pub enum ImportFailure {
    Parent(polylogue_store::StoreError),
    Import(EngineError),
}

/// Messages the loop thread waits on.
pub enum LoopMsg {
    /// Something changed under a watched location.
    Changed,
    Import {
        paths: Vec<PathBuf>,
        /// The declared structure the paths are read as, or
        /// `python-vectors` for a Python Polylogue vector store.
        format: Option<String>,
        dry_run: bool,
        authorship: polylogue_model::authorship::Authorship,
        parent: Option<Arc<polylogue_store::writer::ParentLifetime>>,
        reply: SyncSender<Result<ImportReport, ImportFailure>>,
    },
    /// Chains were made pending outside the loop (`dev reparse`): the next
    /// turn runs a catch-up sweep, after the running one if any.
    Sweep,
    /// Build a new index beside the installed one and switch when caught up.
    ReplaceIndex {
        serving: Arc<std::sync::RwLock<polylogue_store::WriterSender>>,
        reply: SyncSender<Result<polylogue_store::archive::writer::Position, EngineError>>,
    },
    /// The private engine ended its current replay turn.
    ReplacementReady,
    /// Ends the loop at its next turn: a pass in progress yields as it does
    /// for an import, then [`Engine::run`] returns. The archive's stop
    /// request sends it to wake a loop waiting between passes; that request
    /// also ends the pass's reads and parsing at once.
    Stop,
}

struct Requests {
    receiver: crossbeam_channel::Receiver<LoopMsg>,
    pending: Option<LoopMsg>,
    yielding: Arc<std::sync::atomic::AtomicBool>,
    serving: bool,
    /// End of the watched-file turn between import requests.
    live_until: Option<Instant>,
}

pub struct Engine {
    requests: Option<Requests>,
    replacement: Option<replacement::Replay>,
    collect_indexes: bool,
    /// What is failing, logged when it starts and when it clears.
    failure_log: failure_log::FailureLog,
    /// The files the current pass planned to read.
    planned: HashSet<PathBuf>,
    /// Durable archive write work survives an error after an intermediate flush.
    archive_write: polylogue_store::ArchiveWriteWork,
    collectors: collectors::Collectors,
    pub config: Config,
    pub archive: Archive,
    /// Kept between runs. Drop the pool before the writer so that queued
    /// folds are released and workers can finish using the writer.
    parse_workers: Option<pool::Workers>,
    writer: Writer,
    reads: Arc<ReadPool>,
    import_reads: ReadPool,
    /// Authored acquisition resumes once at open and after a failed import.
    bundles_to_restore: bool,
    /// The existing archive scope that committed the cached confirmed state.
    read_scope: Option<polylogue_store::ReadScopeToken>,
    blobs: Arc<polylogue_store::blobs::Blobs>,
    inputs: BTreeMap<PathBuf, InputState>,
    /// `inputs` holds the watched inputs the index knows, for this scope.
    watched_loaded: bool,
    /// Paths whose new file facts the loop used before their observation commits.
    unconfirmed_observations: std::collections::BTreeSet<PathBuf>,
    /// Where the catch-up sweep of pending stored chains stands.
    catch_up: catch_up::CatchUp,
    /// When an import's parse stops waiting and the import answers.
    captures: Databases,
    /// Rollout captures waiting for a parse worker, the live ones first
    /// ([`compressed::RolloutCapture`]).
    rollout_captures: std::collections::VecDeque<compressed::RolloutCapture>,
    /// Sources that moved during a read and need their next observation.
    source_retries: std::collections::BTreeSet<PathBuf>,
    wake: Option<crossbeam_channel::Sender<LoopMsg>>,
    watcher: Option<watch::Roots>,
    databases: BTreeMap<PathBuf, &'static OriginSpec>,
    last_source_walk: Option<Instant>,
    collectors_at: Option<Instant>,
    capture_checked: Option<Instant>,
    lookups: repo_lookup::Background,
    /// When repository lookups were last refreshed; at most once a minute.
    lookups_at: Option<Instant>,
}

impl Engine {
    /// A handle for user writes (notes, deliveries, settings), which go
    /// through the same writer as the loop's batches.
    pub fn writer(&self) -> polylogue_store::WriterSender {
        self.writer.sender()
    }

    /// Commits the rows the writer holds and reports how many of each it wrote.
    fn flush_writes(&mut self) -> Result<WriteReport, EngineError> {
        let _doing = polylogue_store::activity::doing("waiting for the writer");
        let report = self.writer.flush_rows();
        let observed = std::mem::take(&mut self.unconfirmed_observations);
        if !observed.is_empty() && !matches!(&report, Ok(report) if report.errors.is_empty()) {
            // The aggregate report cannot confirm all the observations used
            // in memory. Reload their durable facts before planning again.
            self.source_retries.extend(observed);
            self.discard_confirmed_progress();
        }
        let report = report?;
        self.archive_write.add(report.archive_write);
        polylogue_store::activity::progressed();
        Ok(report)
    }

    /// Starts the writer on an archive the caller has locked.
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
        let reader_memory = config.reader_memory_per_connection()?;
        let reads = Arc::new(writer.read_pool(1, reader_memory)?);
        let import_reads = writer.read_pool(1, reader_memory)?;
        let (_, parsing_position) = reads.reader()?.parsing_position_mark()?;
        let blobs = Arc::new(archive.blobs()?);
        Ok(Self {
            config,
            archive,
            parse_workers: None,
            writer,
            reads,
            import_reads,
            bundles_to_restore: true,
            read_scope: None,
            blobs,
            inputs: BTreeMap::new(),
            watched_loaded: false,
            unconfirmed_observations: Default::default(),
            catch_up: catch_up::CatchUp::new(parsing_position == 0),
            captures: Databases::default(),
            rollout_captures: Default::default(),
            source_retries: Default::default(),
            wake: None,
            watcher: None,
            databases: BTreeMap::new(),
            last_source_walk: None,
            collectors_at: None,
            capture_checked: None,
            lookups: repo_lookup::Background::default(),
            lookups_at: None,
            collectors: collectors::Collectors::default(),
            requests: None,
            replacement: None,
            collect_indexes: false,
            failure_log: Default::default(),
            planned: HashSet::new(),
            archive_write: Default::default(),
        })
    }

    fn location_id(&self, path: &Path) -> String {
        location_id(&self.config.machine, path)
    }

    /// Cached confirmed state keeps its original token until invalidation.
    /// A reset between the caller's entry check and this call must not bind
    /// old state to a newly obtained token.
    fn cached_scope(&mut self) -> Result<polylogue_store::ReadScopeToken, EngineError> {
        let scope = match &self.read_scope {
            Some(scope) => scope.clone(),
            None => self.archive.scope_token()?,
        };
        scope.check()?;
        if self.read_scope.is_none() {
            self.read_scope = Some(scope.clone());
        }
        Ok(scope)
    }

    fn load(&mut self) -> Result<(), EngineError> {
        if self
            .read_scope
            .as_ref()
            .is_some_and(|scope| scope.check().is_err())
        {
            self.discard_confirmed_state();
        }
        let scope = self.cached_scope()?;
        // Kept replay plans from stored chains, not machine locations.
        // Leave discovery unloaded so enabling sources can still restore it.
        if !self.config.reads_sources || self.watched_loaded {
            return Ok(());
        }
        let reader = self.reads.reader()?;

        let known: Vec<KnownInput> = reader.known_watched_inputs(&self.config.machine)?;
        drop(reader);
        for mut k in known {
            let path_bytes = std::mem::take(&mut k.path_bytes);
            use std::os::unix::ffi::OsStringExt;
            let path = PathBuf::from(std::ffi::OsString::from_vec(path_bytes));
            self.adopt_watched_input(&path, k);
        }
        scope.check()?;
        self.watched_loaded = true;
        Ok(())
    }

    /// A watched location resolves identity before adopting its chain progress.
    /// Database refresh uses its selected input ID instead of resolving the path.
    fn adopt_watched_input(&mut self, path: &Path, known: KnownInput) {
        let Some(origin) = ORIGINS.iter().find(|origin| origin.name == known.format) else {
            return;
        };
        self.inputs
            .entry(path.to_path_buf())
            .or_insert_with(|| InputState::new(known.input_id.clone(), origin))
            .adopt_confirmed(
                &known.input_id,
                origin,
                known.facts,
                known.chain,
                known.stored,
            );
    }

    fn observation(&self, path: &Path, facts: Option<FileFacts>) -> Observation {
        Observation {
            machine: self.config.machine.clone(),
            host: self.config.host.clone(),
            path: path.display().to_string(),
            path_bytes: path.as_os_str().as_encoded_bytes().to_vec(),
            facts,
            seen_at_ms: self.config.clock.now().as_millisecond(),
            import: None,
            container: None,
            database: None,
        }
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
