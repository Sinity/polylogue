//! Status answer types shared by discovery, transports and rendering.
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
    pub verify: bool,
    /// With --verify, check only the index and its full-text files
    #[serde(default)]
    pub index: bool,
    /// Write the checked revisions to this manifest
    pub manifest: Option<PathBuf>,
    /// Every log record the daemon keeps (200), not only the last 20
    #[serde(default)]
    pub log: bool,
    /// Include per-pattern capture counts, unread fields, readers, every thread, the parts of finished stages and progress log lines
    #[serde(default)]
    pub details: bool,
    /// Redraw the view every 2 seconds until interrupted (CLI on a color terminal only)
    #[serde(default)]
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
    /// problem: the reply's degraded reasons and notes less the unfinished
    /// work, which `missing` and `work` report with their progress.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub problems: Vec<String>,
    /// `status --line`: the headline's words, the running and waiting
    /// counts, and each measured subscription window by tool
    /// (`up to date · 2 running · 1 waiting 7m · claude-code 5h 61% 7d 20%`).
    pub line: String,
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
    /// and a complete current snapshot confirms no parsing, session
    /// details or search work is pending.
    pub caught_up: bool,
    /// The work the daemon has not finished, each item with its count and
    /// time left; empty when caught up.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing: Vec<polylogue_model::missing::Missing>,
    /// How long the pending work will take, computed by status: per kind
    /// of work in the unit it is paid in, with a range from the spread of
    /// the recent rate, and overall (the longest kind, since they run at
    /// once). Absent when nothing is pending.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_left: Option<crate::daemon::service::time_left::TimeLeft>,
    /// The long work running now and what ended in the last minute: name,
    /// unit, done of total, rate, time left, and the stages inside it.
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
    pub embedding: Option<crate::daemon::embedding::Status>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verification: Option<polylogue_store::verify::Verification>,
    pub pending_writes: PendingWrites,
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
    pub fn in_force(error: Option<String>) -> Self {
        let catalog = polylogue_model::Catalog::active();
        Self {
            hash: catalog.hash(),
            label: catalog.version.clone(),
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
    Measured {
        last_day: usize,
        latest: Vec<Notice>,
    },
    Unavailable {
        error: String,
    },
}
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Notice {
    pub id: String,
    pub at: polylogue_model::Timestamp,
    pub text: String,
    pub events: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CacheSummary {
    /// Whether the map of sessions by directory briefs answer from has been read since the
    /// daemon started.
    pub sessions_by_directory_loaded: bool,
    pub vectors: Option<Vectors>,
    pub vector_loads: u64,
    pub query_vectors_reused: u64,
    /// The resident set, once it was first prepared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resident: Option<Resident>,
}
/// What the resident set holds and how often reads found it
/// (docs/operations.md, The daemon's cache).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Resident {
    /// The bytes it may hold now.
    pub budget_bytes: u64,
    pub sessions: u64,
    pub session_bytes: u64,
    /// Reads of a session's transcript lines answered from memory, and
    /// those read from the index, once per read and session.
    pub session_hits: u64,
    pub session_misses: u64,
    pub groups: u64,
    pub group_bytes: u64,
    /// Decoded content groups found in memory, and those decoded again.
    pub group_hits: u64,
    pub group_misses: u64,
}
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Vectors {
    pub key: String,
    pub vectors: usize,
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

/// Archive figures with capture summaries for the status reply.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct Store {
    /// Visible logical sessions with a transcript.
    pub sessions: u64,
    /// Visible physical sessions with a transcript, counted separately.
    #[serde(default)]
    pub sessions_physical: u64,
    pub messages: u64,
    pub documents: u64,
    pub tool_calls: u64,
    pub inputs: u64,
    pub revisions: u64,
    /// Bytes of input content stored, decoded: what the inputs hold, not
    /// what the segment log takes on disk.
    pub stored_bytes: u64,
    /// Stored files by the state of their parse: `parsing`, `repeated`,
    /// `no_parser`, `done`, `waiting`, `refused`, or `failed` (`files` says
    /// the same by origin in plain states).
    pub parse_states: BTreeMap<String, u64>,
    /// The 20 most frequent unread fields, with --details only.
    pub unused: Vec<(String, u64)>,
    /// The number of distinct unread fields.
    pub unused_fields: u64,
    /// Unreadable records and field faults by kind.
    #[serde(default)]
    pub capture_faults: Vec<polylogue_store::CaptureFault>,
    /// Texts stored but not yet in the search index: how far search lags
    /// the writer.
    pub search_pending: u64,
    /// The count stopped at its bound. More texts are waiting when this is true.
    pub search_pending_is_minimum: bool,
    /// Sessions whose titles, counts and transcript lines are not computed yet.
    pub summaries_pending: u64,
    /// The latest confirmed full discovery walk from each source machine.
    pub file_walks: Vec<MachineScan>,
    /// Why this index started empty, as its creation recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index_start: Option<polylogue_store::index::file::IndexStart>,
    /// How the index writer's write-ahead log fared since the daemon started.
    #[serde(default)]
    pub index_log: IndexLog,
}

/// The index writer's write-ahead log since the daemon started
/// (docs/architecture.md, index commits): what readers kept from being
/// copied into the index and truncated, and what that cost.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct IndexLog {
    /// Copies of the log a reader on an earlier state of it stopped short.
    pub copies_stopped_short: u64,
    /// Wholly copied logs a reader kept from being truncated.
    pub truncations_refused: u64,
    /// The largest log a committed batch left, in bytes.
    pub largest_log_bytes: u64,
    /// Seconds the writer held its work back until the log, past its limit,
    /// was truncated.
    pub held_seconds: f64,
}

impl IndexLog {
    fn of(record: &polylogue_store::writer::WriterRecord) -> Self {
        Self {
            copies_stopped_short: record.copies_stopped_short,
            truncations_refused: record.truncations_refused,
            largest_log_bytes: record.largest_log_bytes,
            held_seconds: record.log_held.as_secs_f64(),
        }
    }
}

/// The last scan on one machine.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct MachineScan {
    pub machine: String,
    pub observed_at: polylogue_model::Timestamp,
    pub roots: Vec<Root>,
}

/// One watched root, with pattern counts only when requested.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct Root {
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path_bytes: Option<Vec<u8>>,
    pub status: polylogue_model::capture::Accessibility,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub collected: u64,
    pub ignored: u64,
    /// Matched by a location but not claimed by its origin; not stored.
    pub declined: u64,
    pub unrecognized: u64,
    pub unreadable: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub entries: Vec<polylogue_model::capture::PatternFileCount>,
}

impl Store {
    pub fn from_snapshot(
        store: polylogue_store::Status,
        details: bool,
        errors: &[polylogue_model::Failure],
        machine: &str,
    ) -> Self {
        use polylogue_model::capture::Classification;
        Self {
            sessions: store.sessions,
            sessions_physical: store.sessions_physical,
            messages: store.messages,
            documents: store.documents,
            tool_calls: store.tool_calls,
            inputs: store.inputs,
            revisions: store.revisions,
            stored_bytes: store.stored_bytes,
            parse_states: store.parse_states,
            unused: if details { store.unused } else { Vec::new() },
            unused_fields: store.unused_fields,
            capture_faults: store.capture_faults,
            search_pending: store.search_pending,
            search_pending_is_minimum: store.search_pending_is_minimum,
            summaries_pending: store.summaries_pending,
            index_log: IndexLog::of(&polylogue_store::writer::record()),
            file_walks: store
                .file_walks
                .into_iter()
                .map(|coverage| {
                    let errors = if coverage.machine == machine {
                        errors
                    } else {
                        &[]
                    };
                    MachineScan {
                        machine: coverage.machine,
                        observed_at: coverage.observed_at,
                        roots: coverage
                            .roots
                            .into_iter()
                            .map(|root| {
                                let path = String::from_utf8_lossy(&root.path_bytes).into_owned();
                                let count = |class| {
                                    root.entries
                                        .iter()
                                        .filter(|entry| entry.class == class)
                                        .map(|entry| entry.files)
                                        .sum()
                                };
                                Root {
                                    error: errors
                                        .iter()
                                        .find(|error| {
                                            error.subject == format!("source root {path}")
                                        })
                                        .map(ToString::to_string),
                                    path,
                                    path_bytes: std::str::from_utf8(&root.path_bytes)
                                        .is_err()
                                        .then_some(root.path_bytes),
                                    status: root.status,
                                    collected: count(Classification::Collected),
                                    ignored: count(Classification::Ignored),
                                    declined: count(Classification::Declined),
                                    unrecognized: count(Classification::Unrecognized),
                                    unreadable: root.unavailable_paths.len(),
                                    entries: if details { root.entries } else { Vec::new() },
                                }
                            })
                            .collect(),
                    }
                })
                .collect(),
            index_start: store.index_start,
        }
    }
}
