//! Status answer types shared by discovery, transports and rendering.
mod sources;

pub use sources::{DriveRevisions, SourceCoverage, SourceWalks};

use command_surface::JsonSchema;
use polylogue_render::duration;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Arguments {
    /// One line for status bars: running sessions and the longest wait
    #[serde(default)]
    pub line: bool,
    /// Count stored vectors per model (reads the vector store)
    #[serde(default)]
    pub vectors: bool,
    /// Check the stored bytes against their hashes (CLI only)
    #[serde(default)]
    #[schemars(extend("unlisted" = true))]
    pub verify: bool,
    /// With --verify, check only the index and its full-text files
    #[serde(default)]
    #[schemars(extend("unlisted" = true))]
    pub index: bool,
    /// Write the checked revisions to this manifest
    #[schemars(extend("unlisted" = true))]
    pub manifest: Option<PathBuf>,
    /// Show all retained log records (up to 200) instead of the warning count
    #[serde(default)]
    pub log: bool,
    /// Show source and side-file inventories, all price gaps, token allowances, sessions, readers, threads, timings and logs
    #[serde(default)]
    pub details: bool,
    /// Redraw the view every 2 seconds until interrupted (CLI on a color terminal only)
    #[serde(default)]
    #[schemars(extend("unlisted" = true))]
    pub watch: bool,
    /// Answer once the daemon has caught up, or when this much time has passed (30s, 10m)
    pub wait: Option<String>,
    /// With --wait, answer once it has caught up after this many changes (the `changes` of an earlier answer)
    pub after_changes: Option<u64>,
}

/// How many log records an ordinary status answer carries.
pub const RECENT_LOG: usize = 20;

/// Seconds without progress after which a busy thread or stage says so.
pub const PROGRESS_SHOWN_AFTER: f64 = 10.;

/// How long a SQL statement runs before status lists it.
pub const STATEMENTS_AFTER: std::time::Duration = std::time::Duration::from_secs(3);

/// The web reader's listener as `status` reports it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct WebListener {
    /// What a browser opens, without the token: `https://NAME:PORT` under
    /// TLS, NAME being the certificate's first DNS name off loopback.
    pub origin: String,
    /// Whether the listener serves TLS.
    pub tls: bool,
    /// Why the certificate files on disk are not the ones served: a renewed
    /// pair that does not load, while the previous pair is still served.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub certificate_problem: Option<String>,
}

polylogue_model::stored_names! {
    /// What the headline reports.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum HeadlineState {
        /// Everything found so far is read.
        UpToDate => "up_to_date",
        /// Work that ends by itself is running.
        Working => "working",
        /// Something needs attention; `problems` lists it.
        Problem => "problem",
        /// The archive's figures are not read yet.
        NotReadYet => "not_read_yet",
    }
}

/// Where things stand, said once for every client: the start screen's first
/// line, `status --line`, the web's Home and the service manager's status.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Headline {
    pub state: HeadlineState,
    /// The first problem, the work running with its time left, why there
    /// are no figures yet, or `up to date`.
    pub words: String,
    /// What needs attention, the first being `words` when the state is a
    /// problem. These are the degraded reasons other than missing figures,
    /// which have their own state. Notes and work in progress are separate.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub problems: Vec<String>,
    /// `status --line`: the headline's words, the running and waiting
    /// counts, and each measured subscription window by tool
    /// (`up to date · 2 running · 1 waiting 7m · claude-code 5h 61% 7d 20%`).
    pub line: String,
}

/// The answer of `accept-writes`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct WritesAccepted {
    /// Whether this request ended the hold; false when the archive already
    /// accepted authored writes.
    pub were_held: bool,
}

impl Answer {
    /// What replies lack until the work in hand ends.
    pub(crate) fn missing(&self) -> impl Iterator<Item = &polylogue_model::missing::Missing> {
        self.work.iter().flat_map(|row| &row.missing)
    }
}

impl Headline {
    /// The words as a one-line form says them: with how many problems
    /// follow the first.
    pub fn in_a_line(&self) -> String {
        match (self.state, self.problems.len()) {
            (HeadlineState::Problem, more @ 2..) => {
                format!("{} (+{} more)", self.words, more - 1)
            }
            _ => self.words.clone(),
        }
    }
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
pub struct Answer {
    /// Where things stand in one line; the sections below hold the facts.
    pub headline: Headline,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub archive: Option<PathBuf>,
    /// The daemon's socket in its runtime directory, where a client sends
    /// the generated requests of an answer unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub socket: Option<PathBuf>,
    /// The web reader's listener; absent when it is not serving.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub web: Option<WebListener>,
    pub pid: u32,
    pub uptime_seconds: u64,
    /// This binary's version and the parser version of every origin.
    pub version: Version,
    /// How the daemon's previous run ended, as it recorded it beside the
    /// socket; absent when nothing was recorded since the machine started.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_run: Option<RunEnd>,
    /// The price catalog this daemon's costs are computed with.
    pub prices: Prices,
    /// What the archive's figures in this reply come from.
    pub figures_from: FiguresFrom,
    /// Changes to what status reports since the daemon started: the loop's
    /// work, and the snapshot read after a commit.
    pub changes: u64,
    /// Actionable work has converged for everything found so far. The
    /// watched folders have been checked, no import or pass is running,
    /// no live event lines await a spool retry, and a complete snapshot
    /// read after the writer's latest commit
    /// confirms no parsing, session details or search work is pending: the
    /// index has taken in the archive's latest commit and nothing is
    /// pending. A caller waiting for the daemon reads this and no other
    /// field.
    pub caught_up: bool,
    /// Evidence about the sources themselves, separate from stored archive totals.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sources: Option<SourceCoverage>,
    /// The work in hand and what ended in the last minute: name, unit, done
    /// of total, rate, time left, what replies lack until it ends, and the
    /// stages inside it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub work: Vec<polylogue_store::activity::Stage>,
    /// Every stored file's state by origin, from the latest count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub files: Option<polylogue_store::read::FileCounts>,
    /// Side files tools write beside their sessions, by origin and kind,
    /// with how many are linked to their session.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub side_files: Vec<polylogue_store::read::SideFiles>,
    /// Each origin's sessions and newest activity.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub origins: Vec<polylogue_store::read::OriginSessions>,
    /// The archive totals, from the snapshot; absent when none is read
    /// (`figures_from`) or it could not be read (`totals_error`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub store: Option<Store>,
    /// Which index files exist and what they mean: the installed index
    /// (`none`, `current` or `unusable` with why).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index: Option<polylogue_store::archive::index_build::IndexStatus>,
    /// Why the snapshot holds no archive totals.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub totals_error: Option<String>,
    /// Each subscription limit's current window, from the snapshot.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub quota: Vec<polylogue_store::measure::quota::CurrentWindow>,
    /// Why the snapshot holds no quota windows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quota_error: Option<String>,
    /// Exact stored counts, requested with --vectors or --verify.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vectors: Option<polylogue_store::vectors::VectorStatus>,
    /// Why requested vector counts could not be read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vectors_error: Option<String>,
    /// The background embedding fill: its provider, what it is doing, the
    /// free allowances and the month's spending. Absent while embeddings
    /// are off or the fill has not yet looked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding: Option<EmbeddingFill>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verification: Option<polylogue_store::verify::Verification>,
    pub pending_writes: PendingWrites,
    /// Why this archive takes no authored writes yet and what ends that;
    /// absent once it takes them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub writes_held: Option<String>,
    /// Last import poll per browser profile since this daemon started.
    #[serde(default)]
    pub extensions: BTreeMap<String, ExtensionContact>,
    /// Session starts without context after the latest successful start.
    pub session_starts_without_context: Option<MissingContext>,
    #[serde(flatten)]
    pub loop_status: polylogue_engine::LoopStatus,
    pub notice_rules: Option<NoticeRules>,
    /// Absent until a snapshot is read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notices: Option<Notices>,
    /// Absent until a snapshot is read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub running: Option<RunningSessions>,
    pub cache: CacheSummary,
    /// With --details: the work and resources of the daemon process since
    /// it started.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub counters: Option<Counters>,
    /// The daemon's latest log records, oldest first: the last
    /// [`RECENT_LOG`], or every kept one with `--log`.
    #[serde(default)]
    pub recent_log: Vec<polylogue_store::log::Record>,
    /// Each daemon thread that is doing something, with what, for how long
    /// and how long since it last made progress, and the SQL statements
    /// running longer than [`STATEMENTS_AFTER`], by thread name.
    #[serde(default)]
    pub threads: Vec<polylogue_store::activity::Thread>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slow_statements: Vec<polylogue_store::activity::SlowStatement>,
    /// The most recent finite reads that took a second or more to prepare,
    /// oldest first, with the time in each named stage, longest first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slow_reads: Vec<SlowRead>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flight: Option<Flight>,
    /// With `--details`: each budgeted component's fixed size and what it
    /// holds now, and the process's memory as the kernel counts it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory: Option<Memory>,
}

/// Process-local operation distributions and bounded diagnostic samples.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Flight {
    pub collection: Collection,
    pub completed: u64,
    pub latency: Vec<Latency>,
    pub samples: std::collections::VecDeque<Sample>,
    /// Requests recorded with their statements, because an earlier one of
    /// their kind missed its budget or deadline.
    pub captures: std::collections::VecDeque<Capture>,
    /// Captures that were due and not made, because another was too recent.
    pub captures_refused: u64,
    /// What the statements of each thread that follows commits cost since it
    /// started.
    pub background: Vec<polylogue_store::activity::KeptStatements>,
}

/// What the daemon records of the requests it answers. Each level includes
/// those before it.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Collection {
    Off,
    Counters,
    #[default]
    Samples,
    Triggered,
}

/// One request recorded in detail.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Capture {
    pub sample: Sample,
    /// The sample of the request that asked for it.
    pub trigger: u64,
    /// Its statements, most SQLite steps first.
    pub statements: Vec<CapturedStatement>,
    /// Distinct recorded texts outside the display limit.
    pub statements_left_out: u64,
    /// Executions whose text did not fit in the active capture.
    #[serde(default)]
    pub omitted_runs: u64,
}

/// A statement without its literals and values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CapturedStatement {
    pub sql: String,
    pub runs: u64,
    pub steps: u64,
    pub scan_steps: u64,
    pub sorts: u64,
    pub elapsed_us: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Latency {
    pub operation: String,
    /// The kind of client that asked.
    pub channel: String,
    pub outcome: String,
    /// Power-of-two microsecond intervals, with tails folded into the end bins.
    pub buckets: [u64; 32],
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Sample {
    pub id: u64,
    pub operation: String,
    pub channel: String,
    pub outcome: String,
    pub start_us: u64,
    pub wall_us: u64,
    pub cpu_us: Option<u64>,
    pub sqlite_steps: Option<u64>,
    pub busy_us: Option<u64>,
    pub stages_us: BTreeMap<String, u64>,
    /// The time of each part a brief was read in, in the order read,
    /// whatever stages it entered.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parts_us: Vec<(String, u64)>,
    /// Stage name, start and end in microseconds since dispatch.
    pub intervals_us: Vec<(String, u64, u64)>,
}

/// Memory against its fixed sizes (docs/operations.md, Memory).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Memory {
    pub components: Vec<polylogue_store::memory::Component>,
    pub process: polylogue_engine::resources::ProcessMemory,
}

/// A finite read that missed its budget or deadline, as its journal record
/// gives it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SlowRead {
    /// When it was recorded; absent if the clock could not be read.
    pub at: Option<polylogue_model::Timestamp>,
    pub operation: String,
    /// The request identifier, or a short hash of a caller-supplied one.
    pub request: String,
    pub degraded: bool,
    pub failed: bool,
    pub milliseconds: f64,
    pub sqlite_steps: u64,
    pub stages: Vec<StageTime>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StageTime {
    pub stage: String,
    pub milliseconds: f64,
}

impl SlowRead {
    /// `rows (request) answered in 1234.5 ms, 10 SQLite steps | page 1000.0 ms, …`
    pub fn summary(&self) -> String {
        let outcome = if self.failed {
            "failed"
        } else if self.degraded {
            "degraded"
        } else {
            "answered"
        };
        let mut line = format!(
            "{} ({}) {outcome} in {:.1} ms, {} SQLite steps",
            self.operation, self.request, self.milliseconds, self.sqlite_steps
        );
        if !self.stages.is_empty() {
            line.push_str(" | ");
            line.push_str(
                &self
                    .stages
                    .iter()
                    .map(|stage| format!("{} {:.1} ms", stage.stage, stage.milliseconds))
                    .collect::<Vec<_>>()
                    .join(", "),
            );
        }
        line
    }
}

/// The price catalog in force (`docs/measures.md`, The price catalog).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Prices {
    /// The catalog's content hash, which decides when costs are recomputed.
    pub hash: String,
    /// The human label shown beside the hash.
    pub label: String,
    /// Why `prices.toml` was refused, with its line and field; the built-in
    /// prices are in force.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Models responses of the last seven days name that the catalog has
    /// no price for, from the snapshot: their cost is unknown.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unpriced_models: Vec<polylogue_store::measure::UnpricedModel>,
}

/// How far back status looks for models with no price.
pub const UNPRICED_WINDOW_MS: i64 = 7 * 24 * 60 * 60 * 1000;

impl Prices {
    pub fn in_force(hash: &str, label: &str, error: Option<String>) -> Self {
        Self {
            hash: hash.to_owned(),
            label: label.to_owned(),
            error,
            unpriced_models: Vec::new(),
        }
    }
}

/// How a daemon run ended (docs/operations.md, how each run ended).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "end", rename_all = "snake_case")]
pub enum RunEnd {
    /// It stopped when asked, or ended its run until idle.
    Clean,
    /// Its start was refused (exit 78), for `reason`.
    Refused { reason: String },
    /// It failed: `kind` is the failure kind, `message` what failed.
    Failed { kind: String, message: String },
    /// It recorded no end: it was killed or crashed.
    Unknown,
}

impl std::fmt::Display for RunEnd {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Clean => write!(f, "clean"),
            Self::Refused { reason } => write!(f, "refused: {reason}"),
            Self::Failed { kind, message } => write!(f, "failed ({kind}): {message}"),
            Self::Unknown => write!(f, "unknown (killed or crashed)"),
        }
    }
}

/// This binary and the readers it carries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Version {
    /// The crate version (`0.41.0`).
    pub polylogue: String,
    /// The source revision it was built from, when the build recorded one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    /// The socket protocol it speaks ([`crate::protocol::wire::identity`]).
    pub protocol: String,
    /// Each origin with a reader and its parser version; with `--details`
    /// only, as the view's READERS section.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub parsers: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ExtensionProblem {
    /// Time recorded in the popup, in UTC.
    pub at: polylogue_model::Timestamp,
    /// Public summary. The browser keeps the full diagnostic locally.
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ExtensionContact {
    pub at_ms: i64,
    pub revision: Option<String>,
    pub installed_version: Option<String>,
    pub capture_version: Option<String>,
    /// Unknown until both the manifest and a capture name a version.
    pub version_mismatch: Option<bool>,
    pub problems: Vec<ExtensionProblem>,
}

impl Version {
    pub fn of_this_binary() -> Self {
        Self {
            polylogue: env!("CARGO_PKG_VERSION").to_owned(),
            revision: crate::protocol::wire::revision().map(str::to_owned),
            protocol: crate::protocol::wire::identity().to_owned(),
            parsers: polylogue_engine::parser_contracts()
                .into_iter()
                .filter_map(|contract| match contract {
                    polylogue_store::ParserContract::Expected { origin, version } => {
                        Some((origin, version))
                    }
                    _ => None,
                })
                .collect(),
        }
    }
}

/// What a status reply's archive figures come from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum FiguresFrom {
    /// The status snapshot read at `read_at`.
    Snapshot { read_at: polylogue_model::Timestamp },
    /// No snapshot has been read since `since`.
    NotReadYet { since: NotReadSince },
}

polylogue_model::stored_names! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum NotReadSince {
        /// The daemon started.
        Start => "start",
        /// A built index was installed.
        Install => "install",
    }
}

impl FiguresFrom {
    /// The one wording of a reply without figures, used by the reply's note,
    /// the view's headline and `--line`; none for a snapshot.
    pub fn words(&self) -> Option<&'static str> {
        match self {
            Self::Snapshot { .. } => None,
            Self::NotReadYet {
                since: NotReadSince::Start,
            } => Some("figures not read yet since the daemon started"),
            Self::NotReadYet {
                since: NotReadSince::Install,
            } => Some("figures not read yet since the new index was installed"),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct MissingContext {
    pub since: Option<polylogue_model::Timestamp>,
    pub causes: std::collections::BTreeMap<String, u64>,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
pub struct PendingWrites {
    pub delivery_outcomes: u64,
    pub delivery_write_failures: u64,
    pub mailbox_failures: u64,
    pub host_reattachment_failures: u64,
    /// Why Codex's app-server does not answer, while the status reader
    /// finds so; acts that would reach it are refused as unavailable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub codex_unreachable: Option<String>,
    pub live_event_lines: u64,
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(untagged, deny_unknown_fields)]
pub enum NoticeRules {
    Observed {
        rules: Vec<NoticeRule>,
        unusable: Vec<UnusableRule>,
        #[serde(default)]
        held: Vec<HeldNotice>,
    },
    Held {
        held: Vec<HeldNotice>,
    },
}
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HeldNotice {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<command_surface::Answer<()>>,
}
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NoticeRule {
    /// A known rule stays identifiable when its inputs are unavailable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub held: Option<Box<HeldNotice>>,
    pub id: String,
    pub name: String,
    pub query: String,
    pub author: String,
    /// When a notice from the rule was last produced; none if it never fired.
    pub last_fired: Option<polylogue_model::Timestamp>,
}
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UnusableRule {
    pub id: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum Notices {
    Measured { last_day: u64, latest: Vec<Notice> },
    Unavailable { error: String },
}
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Notice {
    pub id: String,
    pub at: polylogue_model::Timestamp,
    pub text: String,
    pub events: Vec<String>,
    pub outlets: Vec<polylogue_model::notice::Event>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CacheSummary {
    pub vectors: Option<Vectors>,
    pub vector_loads: u64,
    pub query_vectors_reused: u64,
    /// The resident set once the index has a budget.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resident: Option<polylogue_store::ResidentSummary>,
}
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Vectors {
    pub key: String,
    pub vectors: usize,
    /// This process's memory for them, without the pages of their search
    /// file, which the kernel can drop.
    pub memory_bytes: u64,
}

/// What the background fill of embeddings is doing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EmbeddingFill {
    pub provider: String,
    pub model: String,
    /// `off`, `embedding`, `current`, `paused`, `failed` or `stopped`.
    pub state: String,
    /// Why it is off, paused, failed or stopped.
    pub reason: Option<String>,
    /// The free allowances and the month's spending; absent for a provider
    /// that costs nothing.
    pub spending: Option<crate::embeddings::spending::Account>,
    /// Since the daemon started.
    pub vectors_stored: u64,
    pub texts_refused: u64,
    pub tokens_sent: u64,
    pub requests: u64,
}

impl EmbeddingFill {
    /// A stopped fill is already a degraded reason in the headline.
    pub(crate) fn stopped(&self) -> bool {
        self.state == "stopped"
    }
}

#[cfg(test)]
mod tests;

/// The sessions running now, waiting first; or why they could not be read.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum RunningSessions {
    Measured {
        /// How many of them wait on the operator.
        waiting: usize,
        sessions: Vec<polylogue_store::RunningSession>,
    },
    Unavailable {
        error: String,
    },
}

impl RunningSessions {
    /// The status line's running part: `3 running · 1 waiting 7m`, the
    /// wait being the longest; empty with nothing running.
    pub fn line(&self, now_ms: i64) -> String {
        let Self::Measured { waiting, sessions } = self else {
            return "running unavailable".into();
        };
        if sessions.is_empty() {
            return String::new();
        }
        let mut line = format!("{} running", sessions.len());
        if *waiting > 0 {
            line.push_str(&format!(" · {waiting} waiting"));
            let longest = sessions
                .iter()
                .filter(|s| s.state == polylogue_model::live::LiveState::Waiting)
                .filter_map(|s| s.since)
                .min();
            if let Some(since) = longest {
                line.push(' ');
                line.push_str(&duration(
                    u64::try_from(now_ms.saturating_sub(since)).unwrap_or_default(),
                    polylogue_render::DurationUnit::Minute,
                ));
            }
        }
        line
    }
}

/// Figures for stored inputs and their index.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct Store {
    /// The store's figures; `unused` is filled with --details only.
    #[serde(flatten)]
    pub figures: polylogue_store::Status,
    /// How the index writer's write-ahead log fared since the daemon started.
    #[serde(default)]
    pub index_log: polylogue_store::writer::IndexLog,
}

/// The daemon process's work and resources since it started: seconds per
/// pipeline stage, CPU time per kind of thread, its memory, and the index
/// writer's work.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Counters {
    #[serde(flatten)]
    pub process: polylogue_store::timing::ProcessCounters,
    /// The index writer's work.
    pub writer: polylogue_store::writer::WriterFacts,
}

impl Counters {
    pub fn now() -> Self {
        Self {
            process: polylogue_store::timing::ProcessCounters::now(),
            writer: polylogue_store::writer::facts(),
        }
    }
}

impl std::ops::Deref for Store {
    type Target = polylogue_store::Status;
    fn deref(&self) -> &Self::Target {
        &self.figures
    }
}

impl std::ops::DerefMut for Store {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.figures
    }
}

impl Store {
    pub fn from_snapshot(mut figures: polylogue_store::Status, details: bool) -> Self {
        if !details {
            figures.unused.clear();
        }
        Self {
            figures,
            index_log: polylogue_store::writer::facts().log,
        }
    }
}
