//! Read connections. The daemon keeps a pool; every read in one request
//! sees one consistent read transaction on `index.db` with the archive
//! files (`inputs`, `authored`, `queries`) attached.

use crate::ConnExt as _;
use crate::archive::Archive;
use crate::archive::index_build::IndexFiles;
use crate::archive::writer::Position;
use crate::blobs::FileFacts;
use crate::row::{Json, MessagePk, Rows as _, SessionPk, Statement, row};
pub use crate::search::publication::SearchPosition;
use crate::writer::WriterSender;
use crate::{Result, StoreError};
use polylogue_model::LockExt;
use polylogue_model::{
    Block, Message, MessageId, PromptKind, Role, Session, SessionId, Usage, bundle::ShownBlocks,
};
use rusqlite::{Connection, OptionalExtension, params};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::ThreadId;

mod assistant;
pub mod limit;
pub mod scope;

pub mod authored_read;
mod object;
pub use object::{ObjectRead, ObjectRecord};
pub(crate) mod completeness;
mod demand;
mod pending_chains;
pub use completeness::{
    COUNT_BOUND, FileCount, FileCounts, FileState, ParserContract, UnreadOutputs,
};
mod captured;
mod session_steps;
pub use session_steps::{SessionFile, SessionPlace, SessionStep, SessionSteps};
mod cursor_index_instance;
pub use cursor_index_instance::{authenticate as authenticate_cursor, open_cursor};
mod chain_state;
mod hook_fields;
mod import_counts;
mod known_inputs;
mod working_directories;
pub use import_counts::{ImportCounts, ImportRecordOutcomes, ImportedInput};
mod parents;
mod revisions;
mod transcript_at;
pub use transcript_at::{CapturedRevision, TranscriptCapture, TranscriptCaptures};
mod trace;
pub use revisions::RevisionPoint;
#[cfg(any(test, feature = "fixture"))]
mod tool_outcomes;
mod tool_pairs;
pub use captured::CapturedSession;
pub(crate) use pending_chains::reads_path;
pub use pending_chains::{FailedChain, PendingChain};
pub(crate) use tool_pairs::tool_result_reference;
pub use tool_pairs::{PairDetail, SelectedToolPair};
mod notices;
pub use notices::{LastFirings, UnsentBriefs};
mod order;
pub(crate) mod outliers;
mod rows;
pub(crate) mod session_counts;
mod snapshot_cache;
pub(crate) mod sources;
mod span;
mod status_totals;
pub use sources::OriginSessions;
pub use status_totals::SideFiles;
#[cfg(any(test, feature = "fixture"))]
mod source_observation;

pub use parents::{MessageSelection, ParentIssue, Parents};
pub(crate) use parents::{compare_session_messages, composed_keys};

/// Where a visit starts and which way it walks.
/// First, At and After walk forward; Before and Last walk backward.
pub enum VisitFrom<P> {
    First,
    At(P),
    After(P),
    Before(P),
    Last,
}

/// What a sourced message visit adds to each message.
pub struct MessageParse {
    /// Physical owner, independent of the content statement and composed history.
    pub owner: SessionId,
    pub blocks: ShownBlocks,
    pub committed: Option<u64>,
    pub ordinal: u64,
    /// Membership in the selected history is independent of the session
    /// named by the content statement.
    pub inherited: bool,
    /// Whether the message is on its session's active path; unknown when
    /// the session marks no active leaf.
    pub on_active_path: Option<bool>,
}

row! {
    /// Where one parse of a message's version ends in its chain.
    struct MessageVersionParse {
        input: String,
        chain: i64,
        source_end: i64,
    }
    statements {
        const OF_VERSION = "SELECT i.id AS input, r.chain, r.source_start + r.source_length AS source_end
            FROM message_parse r JOIN input_key i ON i.pk=r.input_pk WHERE r.message_pk=?1 AND r.hash=?2";
    }
}

/// The commit of a message's version: the latest of the commits of the
/// parses that state it, since a shown version can join the blocks of
/// several (a sparse export's union). Each parse's commit is the
/// archive's for its byte range.
fn version_commit(conn: &Connection, pk: MessagePk, hash: &[u8]) -> Result<Option<u64>> {
    let mut latest = None;
    for parse in conn.all(
        &MessageVersionParse::OF_VERSION,
        rusqlite::params![pk, hash],
    )? {
        let end = u64::try_from(parse.source_end).map_err(|error| {
            StoreError::stored(0, format!("negative message source endpoint: {error}"))
        })?;
        let commit = crate::source::committed_through(conn, &parse.input, parse.chain, end)?;
        let Some(commit) = commit else {
            return Ok(None);
        };
        latest = latest.max(Some(commit));
    }
    Ok(latest)
}

/// Decode one exact statement, including its original block layout and texts.
pub(crate) fn read_statement(
    conn: &Connection,
    reader: &mut crate::content::Reader,
    statement_pk: i64,
) -> Result<crate::writer::parses::StoredParse> {
    let (keys, layout, hash, content) = conn
        .prepare_cached(
            "SELECT text_keys,block_shape,hash,content_group,content_start,content_length
             FROM message_parse WHERE pk=?1",
        )?
        .query_row([statement_pk], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get(1)?,
                row.get::<_, Vec<u8>>(2)?,
                crate::content::ContentRange {
                    group: row.get(3)?,
                    start: row.get(4)?,
                    length: row.get(5)?,
                },
            ))
        })?;
    crate::writer::parses::read_known_parse(conn, reader, &keys, &layout, &hash, content)
}

row! {
    /// The index instance and the commit numbers of the index and the three
    /// attached archive files.
    struct ReadPosition {
        index_instance: String,
        index: i64,
        inputs: i64,
        authored: i64,
        queries: i64,
    }
    statements {
        const CURRENT = "SELECT (SELECT value FROM main.meta WHERE key='index_instance') AS index_instance,
            COALESCE((SELECT CAST(value AS INTEGER) FROM main.meta WHERE key='commit_number'),0) AS \"index\",
            COALESCE((SELECT CAST(value AS INTEGER) FROM inputs.meta WHERE key='commit_number'),0) AS inputs,
            COALESCE((SELECT CAST(value AS INTEGER) FROM authored.meta WHERE key='commit_number'),0) AS authored,
            COALESCE((SELECT CAST(value AS INTEGER) FROM queries.meta WHERE key='commit_number'),0) AS queries";
    }
}

row! {
    /// The shown message and the input and chain its parse came from.
    pub(crate) struct SessionMessageSource {
        owner: SessionId,
        session_pk: i64,
        on_active_path: Option<bool>,
        tool_only: bool,
        pk: MessagePk,
        pub(crate) input_pk: i64,
        pub(crate) input: String,
        pub(crate) source_chain: i64,
        pub(crate) source_start: i64,
        pub(crate) source_end: i64,
        version_hash: Vec<u8>,
        original_blocks: Option<String>,
        content_group: i64,
        content_start: i64,
        content_length: i64,
    }
    statements {
        pub(crate) const OF_MESSAGE = "SELECT s.id AS owner, m.session_pk, m.on_active_path, m.written_by='tool' AS tool_only, m.pk, p.input_pk, i.id AS input, p.chain AS source_chain,
            p.source_start, p.source_start+p.source_length AS source_end, p.hash AS version_hash,
            m.original_blocks, p.content_group, p.content_start, p.content_length
            FROM message m JOIN message_parse p ON p.pk=m.statement_pk JOIN input_key i ON i.pk=p.input_pk
            JOIN session s ON s.pk=m.session_pk WHERE m.id=?1";
    }
}

/// Who and when the selected content statement credits. Its session and
/// time can differ from the physical placement and composed presentation.
pub struct SourceAttribution {
    pub session: SessionId,
    pub time: polylogue_model::read::TimeValue,
    pub author: polylogue_model::WrittenBy,
}

impl SessionMessageSource {
    fn fields(&self, conn: &Connection, content: &mut crate::content::Reader) -> Result<Message> {
        let bytes = content.bytes(
            conn,
            crate::content::ContentRange {
                group: self.content_group,
                start: self.content_start,
                length: self.content_length,
            },
        )?;
        Ok(crate::encoding::read_message_fields(bytes)?.0)
    }
}

/// A line already selected in a physical transcript, before composition.
pub struct TranscriptPosition {
    pub session_pk: i64,
    pub seq: u64,
}

row! {
    /// The composed fields shown on a transcript header for a source record.
    struct ShownHeader {
        at_time: Json<(Option<polylogue_model::Timestamp>, polylogue_model::TimeAccuracy)>,
        model: Option<String>,
    }
    statements {
        const OF_VERSION = "SELECT m.at_time, m.model
            FROM message m JOIN message_parse p ON p.pk=m.statement_pk
            WHERE m.id=?1 AND p.hash=?2";
        const OF_STATED_VERSION = "SELECT m.at_time, m.model
            FROM message_parse p JOIN message m ON m.pk=p.message_pk AND m.statement_pk=p.pk
            WHERE p.message_id=?1 AND p.hash=?2
            ORDER BY m.id LIMIT 1";
    }
}

macro_rules! message_columns {
    () => {
        "SELECT m.pk, m.id, m.role, m.prompt_kind, m.model, m.at_time, m.parent_id,
            m.input_tokens, m.cache_read_tokens, m.cache_write_tokens, m.output_tokens,
            m.reasoning_tokens, m.service_tier, m.stop_reason, m.duration_ms, m.attrs_json,
            m.cache_write_long_tokens, m.speed, p.hash AS version_hash, m.original_blocks,
            source_input.id AS source_input, p.chain AS source_chain,
            m.on_active_path, p.content_group, p.content_start, p.content_length
            FROM message m JOIN message_parse p ON p.pk=m.statement_pk
            JOIN input_key source_input ON source_input.pk=p.input_pk
            WHERE m.session_pk = ?1 AND m.duplicate_of IS NULL "
    };
}

row! {
    /// A shown message's stored columns, read in session order.
    struct MessageRow {
        pk: MessagePk,
        id: MessageId,
        role: Role,
        prompt_kind: Option<PromptKind>,
        model: Option<String>,
        at_time: Json<(Option<polylogue_model::Timestamp>, polylogue_model::TimeAccuracy)>,
        parent_id: Option<MessageId>,
        input_tokens: Option<u64>,
        cache_read_tokens: Option<u64>,
        cache_write_tokens: Option<u64>,
        output_tokens: Option<u64>,
        reasoning_tokens: Option<u64>,
        service_tier: Option<String>,
        stop_reason: Option<String>,
        duration_ms: Option<u64>,
        attrs_json: Option<String>,
        cache_write_long_tokens: Option<u64>,
        speed: Option<String>,
        version_hash: Vec<u8>,
        original_blocks: Option<String>,
        source_input: String,
        source_chain: i64,
        on_active_path: Option<bool>,
        content_group: i64,
        content_start: i64,
        content_length: i64,
    }
    statements {
        const SESSION = concat!(
            message_columns!(),
            "ORDER BY m.session_order, m.id LIMIT -1 OFFSET ?2"
        );
        const BY_KEY = concat!(message_columns!(), "AND m.pk = ?2");
    }
}

row! {
    /// A count kept under a name.
    struct NamedCount {
        name: String,
        n: u64,
    }
    statements {
        const FIELDS = "SELECT item AS name, count AS n FROM capture_total
            WHERE is_field = 1 ORDER BY count DESC, item LIMIT 20";
        const FAULTS = "SELECT item AS name, count AS n FROM capture_total
            WHERE is_field = 0 ORDER BY count DESC, item";
    }
}

/// Read-only connections to one archive, reused across requests.
/// `max_readers` connections serve every read; one more is kept for the
/// [`ConnectionClass::Interactive`] checkouts, so status, completion and brief answers
/// never wait behind a full pool.
pub struct ReadPool {
    archive: Archive,
    local_observer: bool,
    state: Arc<Mutex<PoolState>>,
    available: Arc<Condvar>,
    max_readers: usize,
    cache_kib: i64,
    counts: Mutex<crate::query::execute::CountCache>,
    outliers: Arc<outliers::Cache>,
    session_counts: snapshot_cache::SnapshotCache<session_counts::Count>,
    /// Wakes waiting checkouts when the access scope changes.
    _scope_wake: Arc<scope::ResetWake>,
    /// The writer's file set, or none for reads that follow publication.
    index_files: Option<Arc<IndexFiles>>,
    #[cfg(any(test, feature = "fixture"))]
    changed: Condvar,
}

/// Which connections a checkout may take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConnectionClass {
    /// Answers that keep a budget while bulk reads hold every other
    /// connection: they may also take the reserved one.
    Interactive,
    Ordinary,
    /// Idle-priority work: one thread at a time holds such readers.
    Background,
}

#[derive(Default)]
struct PoolState {
    // Reader functions are installed once on a physical connection.
    // Keep their scope with it so a checkout can reuse compiled statements.
    idle: Vec<(IndexConnection, crate::sql_functions::ReadFunctions)>,
    closed: bool,
    /// Includes idle, checked-out and still-opening connections.
    live: usize,
    /// Checked-out and still-opening connections.
    in_use: usize,
    holders: HashMap<ThreadId, usize>,
    /// Readers held in the background class, by thread.
    background: HashMap<ThreadId, usize>,
    #[cfg(test)]
    waiters: usize,
}

/// One consistent read: a read transaction on `index.db` with the archive
/// files attached under their own names. Acquire, use and drop it on the same thread. Returned to
/// the pool when dropped. Holding a reader slot takes no read lock; the first
/// database access starts the read on both databases and checks them. A
/// reader following publication starts on the currently selected files.
/// Once a transaction starts it keeps those files until it ends. A reader
/// bound to a writer uses that writer's files across restarts.
pub struct Reader<'a> {
    pool: &'a ReadPool,
    /// The connection opened for this reader and the index file it names,
    /// until its read starts.
    opened: std::cell::RefCell<Option<IndexConnection>>,
    /// The connection and its index file once the read has started.
    started: std::cell::OnceCell<Box<StartedRead>>,
    // A transient composition borrows its parent’s slot and never returns its connection.
    holder: Option<ThreadId>,
    background: bool,
    limit: Option<limit::ReadLimit>,
    after: Option<(WriterSender, Position)>,
    search_position: std::cell::RefCell<Option<Option<SearchPosition>>>,
    scope: scope::ReadScopeToken,
    // Counting holders by ThreadId detects self-exhaustion only if live readers stay
    // on their checkout thread. The marker makes that invariant enforceable.
    thread_bound: std::marker::PhantomData<std::rc::Rc<()>>,
    pub(crate) vectors: VectorSlot,
    functions: crate::sql_functions::ReadFunctions,
    annotation_history_ready: std::cell::RefCell<std::collections::BTreeSet<i64>>,
    pub(crate) alternate_session: std::cell::RefCell<
        Option<(
            polylogue_model::SessionId,
            Option<polylogue_model::BlobHash>,
        )>,
    >,
    /// A hit can also be another hit's prompt or neighbouring turn.
    /// Share prose only while an entry still needs it in this snapshot.
    pub(crate) live_passages: std::cell::RefCell<HashMap<i64, std::rc::Weak<crate::Passage>>>,
    /// Count a session once for this read, even across many windows.
    pub(crate) resident_seen: std::cell::RefCell<std::collections::HashSet<i64>>,
    /// The read was ended ([`Self::restart`]); the next access starts a new
    /// one on the same connection.
    ended: std::cell::Cell<bool>,
    /// Counts the started read among those open on the index until it ends.
    open_read: std::cell::RefCell<Option<crate::timing::OpenRead>>,
}

/// A connection a read started on. A read ended by [`Reader::restart`]
/// that finds the index replaced starts on a new connection, `next`; the
/// earlier one stays open until the reader is dropped, since what it
/// returned may still be borrowed.
struct StartedRead {
    conn: Connection,
    files: Arc<IndexFiles>,
    next: std::cell::OnceCell<Box<StartedRead>>,
}

impl StartedRead {
    fn new((conn, files): IndexConnection) -> Box<Self> {
        Box::new(Self {
            conn,
            files,
            next: std::cell::OnceCell::new(),
        })
    }

    fn latest(&self) -> &Self {
        let mut latest = self;
        while let Some(next) = latest.next.get() {
            latest = next;
        }
        latest
    }
}

type IndexConnection = (Connection, Arc<IndexFiles>);

/// What the loop knows about a path from its last look, for comparing
/// with the file now.
#[derive(Debug, Clone, PartialEq, Serialize, serde::Deserialize)]
pub struct KnownInput {
    /// Entry order decides path ownership even when commits arrive out of order.
    observation_number: i64,
    #[serde(skip)]
    pub path: String,
    /// The location's bytes; `path` shows them as text.
    #[serde(with = "crate::encoding::bytes_as_text")]
    pub path_bytes: Vec<u8>,
    pub input_id: String,
    pub format: String,
    /// The file's facts at the last observation; `None` once it was seen
    /// gone.
    pub facts: Option<FileFacts>,
    /// The current revision chain and how many of its bytes are stored.
    pub chain: Option<i64>,
    pub stored: u64,
    /// Some of the stored bytes were appended with only the end before them
    /// compared with the file, and no whole comparison agreed since.
    pub end_only: bool,
    /// The inputs.db commit that recorded the latest of these facts. A
    /// commit is visible before its sync ends; only a position the writer
    /// published after its sync ([`crate::archive::writer::ArchiveSender::committed_position`])
    /// shows it on disk.
    pub committed_at: u64,
}

/// An input's latest chain: how much of it is stored and its state in the
/// index.
#[derive(Debug, Clone, PartialEq)]
pub struct LatestChain {
    pub chain: i64,
    pub stored: u64,
    pub state: polylogue_model::chain::ChainState,
}

/// How many pending search texts status counts exactly; past it the count
/// is a minimum, so a backfill's queue costs status a bounded scan.
pub const SEARCH_PENDING_BOUND: u64 = 1_000_000;

/// The pending search entries, counted up to `bound`, and whether there are
/// more: the scan reads at most `bound + 1` rows of the queue.
pub(crate) const SEARCH_PENDING_COUNT: &str =
    "SELECT count(*) FROM (SELECT 1 FROM main.output_pending
     UNION ALL SELECT 1 FROM main.prose_pending LIMIT ?1)";

fn search_pending(conn: &Connection, bound: u64) -> Result<(u64, bool)> {
    let limit = i64::try_from(bound).unwrap_or(i64::MAX - 1) + 1;
    let found: u64 = conn.scalar(SEARCH_PENDING_COUNT, [limit])?;
    Ok((found.min(bound), found > bound))
}

/// The capture counts as status shows them.
#[derive(Debug)]
struct CaptureCounts {
    top: Vec<(String, u64)>,
    fields: u64,
    faults: Vec<CaptureFault>,
}

#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Serialize,
    serde::Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum CaptureFaultCategory {
    UnreadableRecord,
    FieldFault,
}

/// Faults by record or field kind, with the most frequent reason.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct CaptureFault {
    pub category: CaptureFaultCategory,
    pub kind: String,
    pub count: u64,
    pub most_common_reason: String,
}

/// Counts from visible session summaries. A pending replacement can
/// add or retract messages, so the last values are not even lower bounds.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, serde::Deserialize, schemars::JsonSchema,
)]
pub struct SummaryTotals {
    pub messages: u64,
    pub tool_calls: u64,
}

/// Totals for `status`. Unknown is never shown as zero: a count that could
/// not be read is an error, not a 0.
#[derive(
    Debug, Clone, Default, PartialEq, Eq, Serialize, serde::Deserialize, schemars::JsonSchema,
)]
pub struct Status {
    /// Logical sessions, as the `sessions` unit lists them with no filter:
    /// each once, with its subagents, forks, continuations and resumes
    /// folded in; with a transcript and not hidden.
    pub sessions: u64,
    /// Every session, as `sessions where physical:true` lists them: subagents, forks,
    /// continuations and resumes counted on their own; with a transcript
    /// and not hidden.
    pub sessions_physical: u64,
    /// Visible physical sessions whose ancestry stops at a missing parent transcript.
    pub sessions_missing_ancestors: u64,
    /// Current only once every session summary has been published.
    #[serde(flatten)]
    pub totals: Option<SummaryTotals>,
    /// Last published counts while summaries are changing.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_summaries: Option<SummaryTotals>,
    /// Source markers without an accepted annotation request.
    pub unapplied_markers: u64,
    pub documents: u64,
    /// Bytes the stored files hold, decoded, each at every version of its
    /// content that is kept.
    pub stored_bytes: u64,
    /// Bytes the stored content takes on disk, compressed and each part once.
    pub disk_bytes: u64,
    /// The 20 most frequent unread fields.
    pub unused: Vec<(String, u64)>,
    /// The number of distinct unread fields.
    pub unused_fields: u64,
    /// Unreadable record and field faults in the indexed parses.
    #[serde(default)]
    pub capture_faults: Vec<CaptureFault>,
    /// Texts stored but not yet in the search index: how far search lags
    /// the writer. Counted up to [`SEARCH_PENDING_BOUND`].
    pub search_pending: u64,
    /// The count stopped at its bound: more texts than `search_pending` wait.
    pub search_pending_is_minimum: bool,
    /// Sessions waiting for new summaries. An earlier summary may still be visible.
    pub summaries_pending: u64,
    /// Why this index started empty, as its creation recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index_start: Option<crate::index::file::IndexStart>,
}

/// The page-cache shares of one reader slot: the index, each of the three
/// attached archive files, the output database, and the vectors.
const CACHE_SHARES: u64 = 6;

/// The archive files every read connection attaches.
const ARCHIVE_SCHEMAS: &[crate::source::ArchiveSchema] = &[
    crate::source::ArchiveSchema::Inputs,
    crate::source::ArchiveSchema::Authored,
    crate::source::ArchiveSchema::Queries,
];

impl ReadPool {
    /// A pool with a small connection and page-cache allocation.
    pub fn open(archive: &Archive) -> Result<Self> {
        Self::with_budget(archive, 4, 128 << 20)
    }

    /// `memory_bytes` is the combined SQLite page-cache target of the
    /// `max_readers` reader slots. Each slot holds [`CACHE_SHARES`] equal
    /// shares: the index, each archive file, the output database,
    /// and the optional vectors; the reserved connection takes one slot's
    /// share on top. Mmap is disabled
    /// so mapped pages cannot multiply outside that allocation.
    /// This is not a process RSS limit: result values and SQLite work space vary.
    pub fn with_budget(archive: &Archive, max_readers: usize, memory_bytes: u64) -> Result<Self> {
        Self::with_files(archive, None, max_readers, memory_bytes, false)
    }

    /// Local operator observation of the installed index. It uses disk
    /// publication waits and cannot issue an owner-bound write.
    pub fn observe(paths: &crate::paths::HomePaths) -> Result<Self> {
        Self::observe_with_budget(
            paths,
            4,
            128 << 20,
            polylogue_model::Catalog::builtin_shared(),
        )
    }

    pub fn observe_with_budget(
        paths: &crate::paths::HomePaths,
        max_readers: usize,
        memory_bytes: u64,
        catalog: Arc<polylogue_model::Catalog>,
    ) -> Result<Self> {
        let local = Archive::with_catalog(paths.clone(), catalog);
        Self::with_files(&local, None, max_readers, memory_bytes, true)
    }

    pub(crate) fn for_index(
        archive: &Archive,
        files: Arc<IndexFiles>,
        max_readers: usize,
        memory_bytes: u64,
    ) -> Result<Self> {
        Self::with_files(archive, Some(files), max_readers, memory_bytes, false)
    }

    fn with_files(
        archive: &Archive,
        index_files: Option<Arc<IndexFiles>>,
        max_readers: usize,
        memory_bytes: u64,
        local_observer: bool,
    ) -> Result<Self> {
        let divisor = u64::try_from(max_readers)
            .ok()
            .and_then(|n| n.checked_mul(CACHE_SHARES * 1024))
            .filter(|n| *n != 0)
            .ok_or_else(|| polylogue_model::Reason::NotPositive {
                field: "the read pool's connection limit".into(),
            })?;
        let cache_kib = i64::try_from(memory_bytes / divisor)
            .ok()
            .filter(|n| *n > 0)
            .ok_or_else(|| polylogue_model::Reason::BadConfiguration {
                problem: "the read pool budget needs at least 1 KiB per cache share per connection"
                    .into(),
            })?;
        let state = Arc::new(Mutex::new(PoolState::default()));
        let available = Arc::new(Condvar::new());
        let scope_wake: Arc<scope::ResetWake> = {
            let (state, available) = (Arc::clone(&state), Arc::clone(&available));
            Arc::new(move || wake_all(&state, &available))
        };
        archive.state.scope.on_reset(&scope_wake);
        Ok(Self {
            archive: archive.clone(),
            local_observer,
            state,
            available,
            max_readers,
            cache_kib,
            counts: Mutex::default(),
            outliers: Default::default(),
            session_counts: Default::default(),
            _scope_wake: scope_wake,
            index_files,
            #[cfg(any(test, feature = "fixture"))]
            changed: Condvar::new(),
        })
    }

    /// The connections reads may hold at once, besides the reserved one.
    #[cfg(any(test, feature = "fixture"))]
    pub fn max_readers(&self) -> usize {
        self.max_readers
    }

    #[cfg(any(test, feature = "fixture"))]
    pub fn checked_out(&self) -> usize {
        self.state.lock().unwrap().in_use
    }

    /// Wait for the reader count under the same lock that changes it.
    #[cfg(any(test, feature = "fixture"))]
    pub fn wait_for_checkouts(
        &self,
        count: impl std::ops::RangeBounds<usize>,
        timeout: std::time::Duration,
    ) -> bool {
        let (state, _) = self
            .changed
            .wait_timeout_while(self.state.lock().unwrap(), timeout, |state| {
                !count.contains(&state.in_use)
            })
            .unwrap();
        count.contains(&state.in_use)
    }

    /// The index file this pool reads and the file it names now: a file
    /// moved into its place is a new file, and a connection to the old one
    /// is not reused.
    fn index_identity(&self) -> Result<(u64, u64)> {
        if let Some(files) = &self.index_files {
            return Ok(files.identity);
        }
        let metadata = std::fs::metadata(self.archive.index_db())?;
        Ok((metadata.dev(), metadata.ino()))
    }

    fn files_for_open(&self) -> Result<Arc<IndexFiles>> {
        match &self.index_files {
            Some(files) => Ok(Arc::clone(files)),
            None => self.archive.index_files_at(&self.archive.index_db()),
        }
    }

    fn make_reader(
        &self,
        holder: Option<ThreadId>,
        background: bool,
        scope: scope::ReadScopeToken,
        limit: Option<limit::ReadLimit>,
        functions: crate::sql_functions::ReadFunctions,
    ) -> Reader<'_> {
        functions.checkout(
            scope.clone(),
            Arc::clone(&self.outliers),
            self.archive.stop().clone(),
            limit.clone(),
        );
        Reader {
            pool: self,
            opened: std::cell::RefCell::new(None),
            started: std::cell::OnceCell::new(),
            holder,
            background,
            limit,
            after: None,
            search_position: Default::default(),
            scope,
            thread_bound: std::marker::PhantomData,
            vectors: VectorSlot::default(),
            functions,
            annotation_history_ready: std::cell::RefCell::new(Default::default()),
            alternate_session: Default::default(),
            live_passages: Default::default(),
            resident_seen: Default::default(),
            ended: std::cell::Cell::new(false),
            open_read: Default::default(),
        }
    }

    fn connect(&self, path: &Path) -> Result<Connection> {
        let conn = self.archive.open_index_connection(path)?;
        // A complete status refresh crosses the default 16-statement
        // capacity. Retain its queries together on the pooled reader.
        conn.set_prepared_statement_cache_capacity(32);
        // Set temp storage before creating views: changing it drops TEMP objects.
        conn.pragma_update(None, "temp_store", "file")?;
        conn.pragma_update(Some("temp"), "cache_size", -1024)?;
        // The archive files, read-only, under their own names
        // (`inputs.observation`, `authored.annotation`, ...).
        crate::source::attach(&conn, &self.archive.paths, ARCHIVE_SCHEMAS)?;
        sources::register(&conn, self.archive.paths.clone())?;
        // Each view is a write to the temporary schema: one transaction per
        // connection instead of one per view.
        conn.execute_batch("BEGIN")?;
        match crate::sql_views::create(&conn) {
            Ok(()) => conn.execute_batch("COMMIT")?,
            Err(error) => {
                if let Err(error) = conn.execute_batch("ROLLBACK") {
                    crate::log!(error, "rollback: {error}");
                }
                return Err(error.into());
            }
        }
        for schema in ["main", "inputs", "authored", "queries"] {
            conn.pragma_update(Some(schema), "cache_size", -self.cache_kib)?;
            conn.pragma_update(Some(schema), "mmap_size", 0)?;
        }
        if crate::search::files::attached(&conn)? {
            let schema = crate::search::files::OUTPUT;
            conn.pragma_update(Some(schema), "cache_size", -self.cache_kib)?;
            conn.pragma_update(Some(schema), "mmap_size", 0)?;
        }
        Ok(conn)
    }

    /// Pins the commit scope without acquiring a SQL reader.
    pub fn scope_token(&self) -> Result<scope::ReadScopeToken> {
        // Releasing the owner stops reads, then invalidates every delivery
        // token. A new read must see the stop even if it raced that reset.
        let scope = self.archive.scope_token();
        self.archive.stop().check()?;
        scope
    }

    /// A request's reader: waits for a connection of its class until the
    /// request's deadline or cancellation, and reads under `limit`. Reuse the
    /// existing Reader within a request. Nested checkouts are allowed while
    /// capacity remains; waiting while this thread already holds a slot
    /// refuses to avoid deadlock.
    pub fn checkout(&self, class: ConnectionClass, limit: &limit::ReadLimit) -> Result<Reader<'_>> {
        limit::ReadLimit::during_stage("read connection checkout", || {
            self.acquire(class, Some(limit.clone()))
        })
    }

    /// Waits before taking a connection, then checks that the snapshot
    /// belongs to an index that has followed the required archive commit.
    pub fn checkout_after(
        &self,
        writer: &WriterSender,
        position: Position,
        class: ConnectionClass,
        limit: &limit::ReadLimit,
    ) -> Result<Reader<'_>> {
        loop {
            if !writer.followed_position().index_covers(&position) {
                limit::ReadLimit::set_stage("waiting for the index");
                writer.followed(position, Some(limit))?;
            }
            let mut reader = self.checkout(class, limit)?;
            if reader.projected_archive_position()?.index_covers(&position) {
                reader.after = Some((writer.clone(), position));
                return Ok(reader);
            }
        }
    }

    /// A reader for work outside a request (the loop, workers): the ordinary
    /// class, under the limit of the scope this thread runs in, if any.
    pub fn reader(&self) -> Result<Reader<'_>> {
        self.acquire(ConnectionClass::Ordinary, limit::ReadLimit::current())
    }

    /// A reader for work beside a loop that reads through this pool too: one
    /// thread at a time has one, so of two connections the loop always finds
    /// one free.
    pub fn background_reader(&self) -> Result<Reader<'_>> {
        self.acquire(ConnectionClass::Background, limit::ReadLimit::current())
    }

    /// Checks of SQLite's file structure need a new connection. FTS5's
    /// integrity check can use a cached segment list from an earlier read.
    pub(crate) fn verification_reader(&self) -> Result<Reader<'_>> {
        self.acquire_with(
            ConnectionClass::Ordinary,
            limit::ReadLimit::current(),
            false,
            |path| self.connect(path),
        )
    }

    fn acquire(
        &self,
        class: ConnectionClass,
        limit: Option<limit::ReadLimit>,
    ) -> Result<Reader<'_>> {
        self.acquire_with(class, limit, true, |path| self.connect(path))
    }

    /// [`Self::acquire`] with the first connection opened by `connect`.
    fn acquire_with(
        &self,
        class: ConnectionClass,
        limit: Option<limit::ReadLimit>,
        reuse_idle: bool,
        connect: impl FnOnce(&Path) -> Result<Connection>,
    ) -> Result<Reader<'_>> {
        let scope = self.scope_token()?;
        if let Some(limit) = &limit {
            limit.bind_scope(scope.clone())?;
        }
        let holder = std::thread::current().id();
        let capacity = self.max_readers + usize::from(class == ConnectionClass::Interactive);
        let background = class == ConnectionClass::Background;
        // The process's stop and a cancelled request wake a waiting checkout;
        // the deadline bounds the wait. Nothing polls.
        let stop = self.archive.stop();
        let wake = || {
            let (state, available) = (Arc::clone(&self.state), Arc::clone(&self.available));
            move || wake_all(&state, &available)
        };
        let _stop_wake: crate::cancellation::CancellationWake = stop.on_cancel(wake());
        let _cancel_wake: Option<crate::cancellation::CancellationWake> = limit
            .as_ref()
            .map(|limit| limit.cancellation.on_cancel(wake()));
        let idle = {
            let mut state = self.state.lock().map_err(pool_poisoned)?;
            let mut waited = false;
            loop {
                stop.check()?;
                scope.check()?;
                if let Some(limit) = &limit {
                    limit.check()?;
                }
                if state.closed {
                    return Err(StoreError::ReadPoolClosed);
                }
                let class_free = !background
                    || state.background.is_empty()
                    || state.background.contains_key(&holder);
                if state.in_use < capacity && class_free {
                    if waited {
                        limit::ReadLimit::set_stage("read connection checkout");
                    }
                    state.in_use += 1;
                    #[cfg(any(test, feature = "fixture"))]
                    self.changed.notify_all();
                    *state.holders.entry(holder).or_default() += 1;
                    if background {
                        *state.background.entry(holder).or_default() += 1;
                    }
                    match state.idle.pop() {
                        Some(conn) => break Some(conn),
                        None => {
                            state.live += 1;
                            break None;
                        }
                    }
                }
                if state.holders.contains_key(&holder) {
                    return Err(StoreError::ReadPoolNested);
                }
                #[cfg(test)]
                {
                    state.waiters += 1;
                    self.changed.notify_all();
                }
                waited = true;
                limit::ReadLimit::set_stage("waiting for a free reader");
                state = match limit.as_ref().and_then(limit::ReadLimit::remaining) {
                    Some(left) => {
                        self.available
                            .wait_timeout(state, left)
                            .map_err(pool_poisoned)?
                            .0
                    }
                    None => self.available.wait(state).map_err(pool_poisoned)?,
                };
                #[cfg(test)]
                {
                    state.waiters -= 1;
                }
            }
        };
        let (idle, functions) = match idle {
            Some((connection, functions)) => (Some(connection), functions),
            None => (None, crate::sql_functions::ReadFunctions::default()),
        };
        // A failed open also gives the slot back.
        let reader = self.make_reader(Some(holder), background, scope, limit, functions);
        // A replaced index is a new file, never an old inode reused. Compare
        // around the open without starting a read or delaying an unused slot.
        let idle = idle.filter(|(_, files)| {
            reuse_idle && self.index_identity().is_ok_and(|now| now == files.identity)
        });
        let (mut conn, files) = match idle {
            Some(connection) => connection,
            None => match open_new(&reader, connect)? {
                Some(connection) => connection,
                None => reader.open()?,
            },
        };
        reader.prepare(&mut conn)?;
        let mut state = self.state.lock().map_err(pool_poisoned)?;
        if state.closed {
            return Err(StoreError::ReadPoolClosed);
        }
        let idle_before = state.idle.len();
        state
            .idle
            .retain(|((_, idle), _)| idle.identity == files.identity);
        state.live -= idle_before - state.idle.len();
        *reader.opened.borrow_mut() = Some((conn, files));
        drop(state);
        Ok(reader)
    }

    /// Refuses new reads, wakes waiting checkouts and releases idle connections.
    /// Readers that have started keep their read; a slot not yet used must
    /// pass the closed check at its first read.
    pub fn close(&self) {
        let mut state = self.state.locked();
        state.closed = true;
        state.live -= state.idle.len();
        state.idle.clear();
        self.available.notify_all();
    }
}

/// Opens a new connection for `reader`, named as its own stage.
fn open_new(
    reader: &Reader<'_>,
    connect: impl FnOnce(&Path) -> Result<Connection>,
) -> Result<Option<IndexConnection>> {
    limit::ReadLimit::set_stage("opening a reader connection");
    reader.open_with(connect)
}

fn wake_all(state: &Mutex<PoolState>, available: &Condvar) {
    // Taking the lock orders the wake after a waiter's last check.
    let _held: std::sync::MutexGuard<'_, PoolState> = state.locked();
    available.notify_all();
}

fn pool_poisoned<T>(error: std::sync::PoisonError<T>) -> StoreError {
    StoreError::internal(format!("read pool lock poisoned: {error}"))
}

impl Drop for Reader<'_> {
    fn drop(&mut self) {
        self.functions.checkin();
        self.vectors.borrow_mut().take();
        let Some(holder) = self.holder else { return };
        let mut started = self.started.take();
        let mut latest = None;
        while let Some(link) = started {
            let StartedRead { conn, files, next } = *link;
            started = next.into_inner();
            latest = Some((conn, files));
        }
        let conn = latest
            .or_else(|| self.opened.get_mut().take())
            .and_then(|mut slot| {
                let conn = &mut slot.0;
                (conn.progress_handler(0, None::<fn() -> bool>).is_ok()
                    && conn
                        .busy_timeout(std::time::Duration::from_secs(30))
                        .is_ok()
                    && conn.execute_batch("ROLLBACK").is_ok()
                    && crate::search::publication::release(conn).is_ok())
                .then_some(slot)
            });
        let mut state = self.pool.state.locked();
        if let Some(held) = state.holders.get_mut(&holder) {
            *held -= 1;
            if *held == 0 {
                state.holders.remove(&holder);
            }
        }
        if self.background
            && let Some(held) = state.background.get_mut(&holder)
        {
            *held -= 1;
            if *held == 0 {
                state.background.remove(&holder);
            }
        }
        state.in_use -= 1;
        #[cfg(any(test, feature = "fixture"))]
        self.pool.changed.notify_all();
        match conn {
            Some((conn, files))
                if !state.closed
                    && self
                        .pool
                        .index_identity()
                        .is_ok_and(|now| now == files.identity) =>
            {
                state.idle.push(((conn, files), self.functions.clone()));
            }
            _ => state.live -= 1,
        }
        // A freed slot may suit only a reserved waiter, so every waiter looks.
        self.pool.available.notify_all();
    }
}

/// A parameter of read-only SQL, so callers outside the store need no
/// SQLite types.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[serde(untagged)]
pub enum SqlValue {
    Int(i64),
    Real(f64),
    Text(String),
    Null,
}

impl rusqlite::ToSql for SqlValue {
    fn to_sql(&self, out: rusqlite::types::Assign) -> rusqlite::Result<()> {
        match self {
            SqlValue::Int(n) => out.assign_int(*n),
            SqlValue::Real(f) => out.assign_real(*f),
            SqlValue::Text(s) => out.assign_transient_text(s),
            SqlValue::Null => out.assign_null(),
        }
    }
}

impl Reader<'_> {
    /// Pages this reader's connection had to read from its database files
    /// (`SQLITE_DBSTATUS_CACHE_MISS`, every attached database) since the last
    /// call, which resets the count. Tests bound a request's reads with it.
    #[cfg(any(test, feature = "fixture"))]
    pub fn take_page_reads(&self) -> Result<u64> {
        crate::memory::take_page_reads(self.conn()?)
            .ok_or_else(|| StoreError::internal("page read count is unavailable"))
    }

    /// As-of annotation reads need the current revisions among the records written
    /// before `cutoff`, computed once per cutoff in this read transaction. Present
    /// current revisions are stored and needs no preparation.
    pub(crate) fn prepare_annotation_history(&self, cutoff: i64) -> Result<()> {
        let conn = self.conn()?;
        if !self.annotation_history_ready.borrow().contains(&cutoff) {
            crate::annotations::current_revisions::prepare_history(conn, cutoff)?;
            self.check()?;
            self.annotation_history_ready.borrow_mut().insert(cutoff);
        }
        Ok(())
    }
    /// Retain this token through prepared or streamed delivery.
    pub fn scope_token(&self) -> scope::ReadScopeToken {
        self.scope.clone()
    }

    pub fn check(&self) -> Result<()> {
        self.pool.archive.stop().check()?;
        self.scope.check()?;
        self.limit.as_ref().map_or(Ok(()), limit::ReadLimit::check)
    }

    /// The optional embeddings read connection shares this reader's slot and
    /// cannot outlive it. Only one vector guard can be held.
    pub fn vectors(&self) -> Result<std::cell::RefMut<'_, crate::vectors::Vectors>> {
        self.vectors_access(false)
    }

    /// An embedding build uses the same connection and cache share.
    pub fn vectors_writer(&self) -> Result<std::cell::RefMut<'_, crate::vectors::Vectors>> {
        if self.pool.local_observer {
            return Err(StoreError::invalid(
                "a local observation cannot write vectors",
            ));
        }
        self.vectors_access(true)
    }

    fn vectors_access(
        &self,
        writable: bool,
    ) -> Result<std::cell::RefMut<'_, crate::vectors::Vectors>> {
        self.conn()?;
        let mut vectors = self.vectors.try_borrow_mut().map_err(|error| {
            StoreError::internal(format!(
                "this reader already has an embeddings database guard: {error}"
            ))
        })?;
        if vectors.as_ref().is_some_and(|v| writable && !v.writable()) {
            // Close before reopening, so a slot never owns two auxiliary connections.
            vectors.take();
        }
        if vectors.is_none() {
            *vectors = Some(crate::vectors::Vectors::for_reader(
                &self.pool.archive,
                self.pool.cache_kib,
                writable,
                self.limit.as_ref(),
            )?);
        }
        Ok(std::cell::RefMut::map(vectors, |v| {
            v.as_mut().expect("initialized vectors")
        }))
    }

    pub(crate) fn count_cache(&self) -> &Mutex<crate::query::execute::CountCache> {
        &self.pool.counts
    }

    /// Installing a connection hook requires exclusive access to this snapshot.
    pub(crate) fn conn_mut(&mut self) -> Result<&mut Connection> {
        self.conn()?;
        let mut current = self.started.get_mut().expect("started reader");
        while let Some(next) = current.next.get_mut() {
            current = next;
        }
        Ok(&mut current.conn)
    }

    pub(crate) fn conn(&self) -> Result<&Connection> {
        self.check()?;
        if let Some(started) = self.started.get() {
            loop {
                let latest = started.latest();
                // A restarted read can follow a newer selection.
                if !self.ended.get() {
                    return Ok(&latest.conn);
                }
                if self.start_on(&latest.conn, latest.files.identity)? {
                    self.ended.set(false);
                    return Ok(&latest.conn);
                }
                let mut reopened = self.open()?;
                self.prepare(&mut reopened.0)?;
                if latest.next.set(StartedRead::new(reopened)).is_err() {
                    return Err(StoreError::internal(
                        "read already reopened while preparing its replacement",
                    ));
                }
            }
        }
        loop {
            if self.start()? {
                let started = self
                    .opened
                    .borrow_mut()
                    .take()
                    .expect("a started reader holds its connection");
                let started = self.started.get_or_init(|| StartedRead::new(started));
                return Ok(&started.conn);
            }
            // The index was replaced before this read started: it starts on
            // the installed one.
            let (mut conn, files) = self.open()?;
            self.prepare(&mut conn)?;
            *self.opened.borrow_mut() = Some((conn, files));
        }
    }

    /// Retries if publication changed while the connection opened.
    fn open(&self) -> Result<IndexConnection> {
        loop {
            if let Some(connection) = self.open_with(|path| self.pool.connect(path))? {
                return Ok(connection);
            }
        }
    }

    fn open_with(
        &self,
        connect: impl FnOnce(&Path) -> Result<Connection>,
    ) -> Result<Option<IndexConnection>> {
        let files = self.pool.files_for_open()?;
        let conn = match &self.limit {
            Some(limit) => limit.scope(|| connect(&files.path)),
            None => connect(&files.path),
        };
        if self.pool.index_identity()? == files.identity {
            let conn = conn?;
            self.functions.register(&conn, self.archive().clone())?;
            Ok(Some((conn, files)))
        } else {
            Ok(None)
        }
    }

    /// Every reader observes the process's stop and the access scope; a
    /// request's reader also its own deadline and cancellation. The read
    /// transaction is begun and takes its snapshot at the first statement.
    fn prepare(&self, conn: &mut Connection) -> Result<()> {
        if let Some(limit) = &self.limit {
            limit.install(conn)?;
        } else if crate::activity::keeps_statements() {
            // A request that had the connection before may have taken the hook off.
            crate::activity::trace_statements(conn, crate::activity::Connection::Reader);
        }
        let (scope, stop, limit) = (
            self.scope.clone(),
            self.pool.archive.stop().clone(),
            self.limit.clone(),
        );
        crate::cancellation::interrupt_on(conn, move || {
            stop.check()?;
            scope.check()?;
            limit
                .as_ref()
                .map_or(Ok(()), limit::ReadLimit::count_and_check)
        })?;
        self.check()?;
        conn.execute_batch("BEGIN")?;
        Ok(())
    }

    /// Starts the read on both databases of the opened connection; false when
    /// the index it opened was replaced before the read started.
    fn start(&self) -> Result<bool> {
        let opened = self.opened.borrow();
        let (conn, files) = opened
            .as_ref()
            .expect("an unstarted reader holds its connection");
        self.start_on(conn, files.identity)
    }

    /// Starts the read on `conn`. Returns false when the pool's index has changed.
    fn start_on(&self, conn: &Connection, identity: (u64, u64)) -> Result<bool> {
        let started = limit::ReadLimit::during_stage("opening read snapshot", || {
            self.open_snapshot(conn, identity)
        })?;
        if started {
            self.open_read
                .replace(Some(crate::timing::OpenRead::begin()));
        }
        Ok(started)
    }

    fn open_snapshot(&self, conn: &Connection, identity: (u64, u64)) -> Result<bool> {
        // An unused slot holds no read and no lock. Start the read on
        // both databases and check them at the first database access.
        if self.pool.state.lock().map_err(pool_poisoned)?.closed {
            return Err(StoreError::ReadPoolClosed);
        }
        let waiting = std::time::Instant::now();
        let _shared = crate::snapshot_lock::wait_shared(&self.pool.archive, || {
            self.pool.archive.stop().check()?;
            self.scope.check()?;
            if conn.is_interrupted() {
                return Err(rusqlite::Error::SqliteFailure(
                    rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_INTERRUPT),
                    None,
                )
                .into());
            }
            if let Some(limit) = &self.limit {
                limit.check()?;
            }
            let state = self.pool.state.lock().map_err(pool_poisoned)?;
            if state.closed {
                return Err(StoreError::ReadPoolClosed);
            }
            if waiting.elapsed() >= std::time::Duration::from_secs(30) {
                return Err(rusqlite::Error::SqliteFailure(
                    rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_BUSY),
                    None,
                )
                .into());
            }
            drop(
                self.pool
                    .available
                    .wait_timeout(state, std::time::Duration::from_millis(5))
                    .map_err(pool_poisoned)?,
            );
            Ok(())
        })?;
        // This closed check under the lock is the read's start. Closing
        // before it refuses; a read that started here may finish afterward.
        if self.pool.state.lock().map_err(pool_poisoned)?.closed {
            return Err(StoreError::ReadPoolClosed);
        }
        if self.pool.index_identity()? != identity {
            return Ok(false);
        }
        // The archive and full-text files hold still while main and the
        // attachments are pinned. Main may advance, so the main snapshot
        // chooses an instant within that interval.
        const START: &str =
            "SELECT (SELECT count(*) FROM main.meta), (SELECT count(*) FROM inputs.meta),
             (SELECT count(*) FROM authored.meta), (SELECT count(*) FROM queries.meta)";
        let started = (|| -> Result<bool> {
            conn.prepare_cached(START)?.query_row([], |_| Ok(()))?;
            crate::search::publication::pin(conn)
        })();
        match started {
            Ok(true) => {}
            Ok(false) => {
                // A connection can outlive the search set it attached.
                conn.execute_batch("ROLLBACK")?;
                return Ok(false);
            }
            Err(error) => {
                // The index file may have been replaced before the read began.
                if self.pool.index_identity().ok() != Some(identity) {
                    return Ok(false);
                }
                return Err(error);
            }
        }
        if let Some((writer, position)) = &self.after
            && !crate::index::file::index_position(conn)?.index_covers(position)
        {
            conn.execute_batch("ROLLBACK; BEGIN")?;
            drop(_shared);
            limit::ReadLimit::set_stage("waiting for the index");
            writer.followed(*position, self.limit.as_ref())?;
            return Ok(false);
        }
        Ok(true)
    }

    /// End the current snapshot between independent status queries or
    /// before waiting for import summaries. The next access opens a new one.
    pub fn restart(&self) -> Result<()> {
        if let Some(started) = self.started.get()
            && !self.ended.get()
        {
            // An outstanding guard must keep its original view. Refuse
            // before rolling back any part of the read.
            let mut vectors = self.vectors.try_borrow_mut().map_err(|error| {
                StoreError::internal(format!(
                    "cannot restart a read with a borrowed vector snapshot: {error}"
                ))
            })?;
            let conn = &started.latest().conn;
            // Release inspects the attached databases. Running that query
            // after BEGIN would pin the next snapshot before the writer
            // we are about to wait for has committed.
            crate::search::publication::release(conn)?;
            conn.execute_batch("ROLLBACK; BEGIN")?;
            vectors.take();
            self.functions.end_snapshot();
            self.ended.set(true);
            self.open_read.replace(None);
            self.search_position.borrow_mut().take();
            self.annotation_history_ready.borrow_mut().clear();
            self.alternate_session.replace(None);
            self.live_passages.borrow_mut().clear();
            self.resident_seen.borrow_mut().clear();
        }
        Ok(())
    }

    /// The request limit this reader reads under, if any.
    pub(crate) fn limit(&self) -> Option<&limit::ReadLimit> {
        self.limit.as_ref()
    }

    pub(crate) fn archive(&self) -> &Archive {
        &self.pool.archive
    }

    /// The index file this reader's read transaction started on.
    pub fn index_identity(&self) -> Result<(u64, u64)> {
        Ok(self.index_files()?.identity)
    }

    pub(crate) fn index_files(&self) -> Result<&Arc<IndexFiles>> {
        self.conn()?;
        Ok(&self.started.get().expect("a started reader").latest().files)
    }

    /// The archive's signing secret. Index replacement changes the generation
    /// recorded in a cursor, leaving the old cursor's integrity verifiable.
    pub fn cursor_key(&self) -> Result<[u8; 32]> {
        let secret: String = self
            .conn()?
            .scalar("SELECT value FROM inputs.meta WHERE key = 'cursor_key'", [])?;
        let mut key = [0; 32];
        // A hex decoder error can contain a character of the secret.
        if hex::decode_to_slice(secret, &mut key).is_err() {
            return Err(StoreError::stored_data(
                "the archive has an invalid cursor key",
            ));
        }
        Ok(key)
    }

    /// Opens a read cursor sealed with the archive's key; see
    /// [`open_cursor`] for how a cursor from an earlier generation is refused.
    pub fn open_cursor(
        &self,
        cursor: &query_language::cursor::SealedCursor,
        query_id: query_language::identity::QueryId,
        resolve_zone: impl FnOnce(
            &str,
        )
            -> std::result::Result<jiff::tz::TimeZone, query_language::Error>,
        available: impl FnOnce(&query_language::cursor::CursorContext) -> bool,
    ) -> std::result::Result<query_language::cursor::Continuation, crate::StoreError> {
        let seal = query_language::cursor::CursorSeal::new(self.cursor_key()?);
        let index_instance = self.read_position()?.index_instance;
        Ok(open_cursor(
            &seal,
            &index_instance,
            cursor,
            query_id,
            resolve_zone,
            available,
        )?)
    }

    /// The commit numbers and the index identity of this reader's read.
    pub fn read_position(&self) -> Result<polylogue_model::ReadPosition> {
        let position = self.conn()?.one(&ReadPosition::CURRENT, [])?;
        polylogue_model::ReadPosition::new(
            position.index_instance,
            position.index,
            position.inputs,
            position.authored,
            position.queries,
        )
        .ok_or_else(|| crate::StoreError::stored_data("the index holds an invalid read position"))
    }

    /// The feed orders sessions by index instance and authored changes by
    /// the exact archive prefix visible in this snapshot.
    pub fn feed_position(&self) -> Result<polylogue_model::FeedPosition> {
        let read = self.read_position()?;
        let authored_identity = if read.authored == 0 {
            None
        } else {
            Some(self.authored_identity(read.authored)?.ok_or_else(|| {
                crate::StoreError::stored_data("the authored head has no commit identity")
            })?)
        };
        Ok(polylogue_model::FeedPosition {
            read,
            authored_identity,
        })
    }

    pub fn can_resume_authored(&self, position: &polylogue_model::FeedPosition) -> Result<bool> {
        Ok(position.read.authored == 0
            || (position.authored_identity.is_some()
                && self.authored_identity(position.read.authored)? == position.authored_identity))
    }

    fn authored_identity(&self, number: i64) -> Result<Option<String>> {
        crate::archive::commit_identity::at(
            self.conn()?,
            crate::source::ArchiveSchema::Authored,
            number as u64,
        )
    }

    /// The independent full-text publication seen by the same transaction.
    pub fn search_position(&self) -> Result<Option<SearchPosition>> {
        let conn = self.conn()?;
        if let Some(position) = self.search_position.borrow().as_ref() {
            return Ok(position.clone());
        }
        let position = crate::search::publication::position(conn)?;
        *self.search_position.borrow_mut() = Some(position.clone());
        Ok(position)
    }

    /// The archive commits taken in by the index in this read.
    pub fn projected_archive_position(&self) -> Result<Position> {
        crate::index::file::index_position(self.conn()?)
    }

    pub fn session(&self, id: &SessionId) -> Result<Option<Session>> {
        let conn = self.conn()?;
        Ok(conn
            .prepare_cached(&format!(
                "SELECT {}, instructions FROM session WHERE id = ?1",
                crate::session_row::HEADER_COLUMNS
            ))?
            .query_row([id.to_string()], |r| {
                crate::session_row::read(id.clone(), r)
            })
            .optional()?)
    }

    /// The session facts and display title of a reading, without source instructions.
    pub fn session_header(&self, id: &SessionId) -> Result<Option<(Session, Option<String>)>> {
        let conn = self.conn()?;
        Ok(conn
            .prepare_cached(&format!(
                "SELECT {}, {} AS display_title FROM session WHERE id = ?1",
                crate::session_row::HEADER_COLUMNS,
                crate::session_sql::display_title("session")
            ))?
            .query_row([id.to_string()], |r| {
                Ok((
                    crate::session_row::read_header(id.clone(), r)?,
                    r.get("display_title")?,
                ))
            })
            .optional()?)
    }

    /// The title the session is shown with ([`crate::session_sql::display_title`]).
    /// A recorded empty string stays present; a missing title stays unknown.
    pub fn display_title(&self, id: &SessionId) -> Result<Option<String>> {
        let conn = self.conn()?;
        Ok(conn
            .scalar_optional(
                &format!(
                    "SELECT {} FROM session WHERE id = ?1",
                    crate::session_sql::display_title("session")
                ),
                [id.to_string()],
            )?
            .flatten())
    }

    /// The session's messages in order, the shown version of each. With
    /// `with_parents`, its parent sessions' messages come first: a fork's parent prefix up
    /// to the branch point, and messages its file copied from another
    /// session, which are stored once, in the session they came from.
    pub fn messages(&self, id: &SessionId, with_parents: bool) -> Result<Vec<Message>> {
        let mut out = Vec::new();
        self.visit_messages(id, with_parents, |message| {
            out.push(message);
            std::ops::ControlFlow::Continue(())
        })?;
        Ok(out)
    }

    /// The content statement and its original block positions in this snapshot.
    /// Its header belongs to the source version, even when the session shows
    /// fields supplied by another statement.
    pub fn message_with_block_selection(
        &self,
        id: &MessageId,
    ) -> Result<Option<(Message, ShownBlocks)>> {
        let conn = self.conn()?;
        let id = crate::chain_names::resolved_message(conn, id)?;
        let Some(source) = conn.maybe(&SessionMessageSource::OF_MESSAGE, [id.to_string()])? else {
            return Ok(None);
        };
        self.read_source(&id, &source, None).map(Some)
    }

    /// The writer classified the visible blocks, including omissions.
    /// Only the tool-only distinction depends on their contents.
    pub fn source_attribution(&self, id: &MessageId) -> Result<Option<SourceAttribution>> {
        let id = crate::chain_names::resolved_message(self.conn()?, id)?;
        Ok(self.attribution(&id)?.map(|(_, attribution)| attribution))
    }

    /// The physical transcript already supplies a canonical ID. A context
    /// difference needs only the first prose block, or the exact removed
    /// block if it was prose. A cleared result must never quote a sibling.
    pub fn transcript_excerpt(
        &self,
        id: &MessageId,
        ordinal: Option<u64>,
    ) -> Result<Option<(SourceAttribution, Option<String>)>> {
        let Some((pk, attribution)) = self.attribution(id)? else {
            return Ok(None);
        };
        let text = crate::ordered_blocks::prose(self.conn()?, pk.0, ordinal)?;
        Ok(Some((attribution, text)))
    }

    fn attribution(&self, id: &MessageId) -> Result<Option<(MessagePk, SourceAttribution)>> {
        let conn = self.conn()?;
        let Some(source) = conn.maybe(&SessionMessageSource::OF_MESSAGE, [id.to_string()])? else {
            return Ok(None);
        };
        let mut content = crate::content::Reader::with_resident(Arc::clone(self.resident_groups()));
        let message = source.fields(conn, &mut content)?;
        let author = if source.tool_only {
            polylogue_model::WrittenBy::Tool
        } else {
            polylogue_model::WrittenBy::of(&message)
        };
        Ok(Some((
            source.pk,
            SourceAttribution {
                author,
                time: polylogue_model::read::TimeValue {
                    at: message.at,
                    evidence: message.time_accuracy(),
                },
                session: message.session,
            },
        )))
    }

    /// Keep a selected transcript line on its physical session. Only an
    /// external reference needs name resolution and pending-summary setup.
    pub fn sourced_message(
        &self,
        id: &MessageId,
        at: Option<TranscriptPosition>,
        block: Option<u64>,
    ) -> Result<Option<(Message, MessageParse)>> {
        let conn = self.conn()?;
        let resolved;
        let id = if at.is_some() {
            id
        } else {
            resolved = crate::chain_names::resolved_message(conn, id)?;
            &resolved
        };
        let Some(source) = conn.maybe(&SessionMessageSource::OF_MESSAGE, [id.to_string()])? else {
            return Ok(None);
        };
        let ordinal = self
            .source_ordinal(&source.owner, source.session_pk, source.pk, at)?
            .ok_or_else(|| StoreError::ReferenceUnavailable {
                reference: polylogue_model::message_reference(&id.to_string()),
                reason: "no reading position".into(),
            })?;
        let (message, blocks) = self.read_source(id, &source, block)?;
        Ok(Some((
            message,
            MessageParse {
                blocks,
                committed: version_commit(conn, source.pk, &source.version_hash)?,
                owner: source.owner,
                ordinal,
                on_active_path: source.on_active_path,
                inherited: false,
            },
        )))
    }

    fn read_source(
        &self,
        id: &MessageId,
        source: &SessionMessageSource,
        block: Option<u64>,
    ) -> Result<(Message, ShownBlocks)> {
        let conn = self.conn()?;
        let mut content = crate::content::Reader::with_resident(Arc::clone(self.resident_groups()));
        let mut message = source.fields(conn, &mut content)?;
        let selection = if let Some(n) = block {
            let (selected, selection) = crate::ordered_blocks::selected_block(
                conn,
                source.pk.0,
                &source.version_hash,
                source.original_blocks.as_deref(),
                n,
                &mut content,
            )?;
            message.blocks = selected.into_iter().collect();
            selection
        } else {
            message.blocks = crate::ordered_blocks::message(conn, source.pk.0, true, &mut content)?;
            crate::ordered_blocks::selection(
                conn,
                source.pk.0,
                &source.version_hash,
                source.original_blocks.as_deref(),
                message.blocks.len(),
                true,
            )?
        };
        // A message read whole shows what its parse left in the stored
        // bytes. Reading a message does not depend on those bytes being at
        // hand (docs/archive.md, text): without them the value keeps its
        // place, which still reads as encrypted reasoning or restated history.
        if let Err(error) =
            self.resolve_stored_blocks(&source.input, source.source_chain, &mut message.blocks)
        {
            crate::log!(
                warning,
                "message {id}: a value left in the stored bytes is not shown: {error}"
            );
        }
        Ok((message, selection))
    }

    /// Display time and model for the selected source version. A different
    /// version under the same name cannot supply its presentation.
    pub fn message_header(
        &self,
        id: &MessageId,
        version: polylogue_model::BlobHash,
    ) -> Result<Option<(polylogue_model::read::TimeValue, Option<String>)>> {
        let conn = self.conn()?;
        let name = id.to_string();
        let key = params![name, version.0.as_slice()];
        let header = match conn.maybe(&ShownHeader::OF_VERSION, key)? {
            Some(header) => Some(header),
            None => conn.maybe(&ShownHeader::OF_STATED_VERSION, key)?,
        };
        Ok(header.map(|header| {
            let Json((at, evidence)) = header.at_time;
            (
                polylogue_model::read::TimeValue { at, evidence },
                header.model,
            )
        }))
    }

    #[cfg(any(test, feature = "fixture"))]
    pub fn message_commit(&self, id: &MessageId) -> Result<Option<u64>> {
        let conn = self.conn()?;
        let id = crate::chain_names::resolved_message(conn, id)?;
        let Some(source) = conn.maybe(&SessionMessageSource::OF_MESSAGE, [id.to_string()])? else {
            return Ok(None);
        };
        version_commit(conn, source.pk, &source.version_hash)
    }

    /// Visit messages in reading order, decoding only the current message's
    /// bodies. Breaking stops before later bodies are loaded. With parents reads
    /// keep inherited message identifiers for ordering and deduplication.
    pub fn visit_messages(
        &self,
        id: &SessionId,
        with_parents: bool,
        mut visit: impl FnMut(Message) -> std::ops::ControlFlow<()>,
    ) -> Result<()> {
        let selected = self.select_messages(id, with_parents)?;
        selected.require_complete()?;
        selected.visit(0, &mut visit).map(drop)
    }

    /// The row of session `id`. A session whose composition is pending
    /// has no rows to read yet, whether or not it has a row.
    pub(crate) fn session_pk(&self, id: &SessionId) -> Result<Option<SessionPk>> {
        let id = id.to_string();
        let conn = self.conn()?;
        conn.value("SELECT pk FROM session WHERE id = ?1", [id])
    }

    fn resident_groups(&self) -> &Arc<crate::content::ResidentGroups> {
        &self
            .started
            .get()
            .expect("opened read connection")
            .latest()
            .files
            .resident
            .groups
    }

    /// Hydrate one selected row. A portable record carries its original
    /// fields and physical ordinal. Other visits use the composed fields.
    fn read_message_row(
        &self,
        row: MessageRow,
        session: &SessionId,
        record_order: Option<u64>,
        structured: bool,
        visibility: Option<&parents::Visibility>,
    ) -> Result<(Message, Option<MessageParse>)> {
        let pk = row.pk;
        let (role, kind) = (row.role, row.prompt_kind);
        let visible = match visibility {
            None => true,
            Some(filter) if filter.prompts && !polylogue_model::is_prompt(role, kind) => false,
            Some(filter) if filter.kinds.is_empty() => false,
            Some(filter) => self
                .conn()?
                .value(
                    &format!(
                        "SELECT EXISTS(SELECT 1 FROM block WHERE message_pk=?1 AND kind IN ({}))",
                        filter.kinds
                    ),
                    [pk],
                )?
                .unwrap_or(false),
        };
        let mut reader = crate::content::Reader::with_resident(Arc::clone(self.resident_groups()));
        let mut blocks = if visible {
            crate::ordered_blocks::message(self.conn()?, pk.0, structured, &mut reader)?
        } else {
            Vec::new()
        };
        // A read of whole values shows what the parse left in the
        // stored bytes.
        if structured {
            self.resolve_stored_blocks(&row.source_input, row.source_chain, &mut blocks)?;
        }
        // Sourced visits emit portable records. The content version
        // identifies its own header, even when placement or fields differ.
        if let Some(ordinal) = record_order {
            let bytes = reader.bytes(
                self.conn()?,
                crate::content::ContentRange {
                    group: row.content_group,
                    start: row.content_start,
                    length: row.content_length,
                },
            )?;
            let (mut original, _) = crate::encoding::read_message_fields(bytes)?;
            let hash = row.version_hash;
            let stored = match (visible, &row.original_blocks) {
                (true, _) => blocks.len(),
                (false, Some(_)) => 0,
                (false, None) => self.conn()?.query_row(
                    "SELECT count(*) FROM block WHERE message_pk=?1",
                    [pk],
                    |row| row.get(0),
                )?,
            };
            original.blocks = blocks;
            let parse = MessageParse {
                owner: session.clone(),
                blocks: crate::ordered_blocks::selection(
                    self.conn()?,
                    pk.0,
                    &hash,
                    row.original_blocks.as_deref(),
                    stored,
                    visible,
                )?,
                committed: version_commit(self.conn()?, pk, &hash)?,
                ordinal,
                on_active_path: row.on_active_path,
                inherited: false,
            };
            return Ok((original, Some(parse)));
        }
        let named = row.id.to_string();
        let unreadable = |what: &str| StoreError::stored(0, format!("message {named} has {what}"));
        let attrs: Option<serde_json::Value> = row
            .attrs_json
            .map(|attrs| serde_json::from_str(&attrs))
            .transpose()
            .map_err(|error| {
                // Parser messages can quote private attributes. Keep only the location.
                crate::log!(
                    error,
                    "invalid message attributes at line {}, column {}",
                    error.line(),
                    error.column()
                );
                unreadable("unparseable attributes")
            })?;
        let Json((at, accuracy)) = row.at_time;
        let message = Message {
            id: row.id,
            session: session.clone(),
            parent: row.parent_id,
            role,
            at,
            at_quality: accuracy.quality,
            at_precision: accuracy.precision,
            at_until: accuracy.until,
            model: row.model,
            prompt_kind: kind,
            blocks,
            usage: Usage {
                input_including_cache: None,
                input: row.input_tokens,
                cached_input: row.cache_read_tokens,
                cache_write: row.cache_write_tokens,
                output: row.output_tokens,
                reasoning: row.reasoning_tokens,
                cache_write_long: row.cache_write_long_tokens,
                service_tier: row.service_tier,
                speed: row.speed,
            },
            stop_reason: row.stop_reason,
            reported_cost_usd: attrs
                .as_ref()
                .and_then(|a| a.get("reported_cost_usd"))
                .and_then(serde_json::Value::as_number)
                .cloned(),
            duration_ms: row.duration_ms,
            attrs: match attrs.as_ref().and_then(|value| value.get("attrs")) {
                None => Default::default(),
                Some(serde_json::Value::Object(map)) => map.clone(),
                Some(_) => return Err(unreadable("unparseable attributes")),
            },
            production: attrs
                .as_ref()
                .and_then(|a| a.get("production"))
                .map(|p| serde_json::from_value(p.clone()))
                .transpose()
                .map_err(|error| {
                    unreadable(&format!(
                        "an unparseable production record ({:?})",
                        error.classify()
                    ))
                })?
                .unwrap_or_default(),
        };
        Ok((message, None))
    }

    fn read_capture_counts(&self) -> Result<CaptureCounts> {
        let conn = self.conn()?;
        // SQLite can count the whole tree without visiting each field.
        // Subtract each non-field as we read it, before grouping reasons.
        let mut fields: u64 = conn.scalar("SELECT count(*) FROM capture_total", [])?;
        let top = conn
            .all(&NamedCount::FIELDS, [])?
            .into_iter()
            .map(|row| (row.name, row.n))
            .collect();
        let mut faults = BTreeMap::new();
        let _flow = conn.each(&NamedCount::FAULTS, [], |row| {
            use std::ops::ControlFlow::Continue;

            fields -= 1;
            let Some((category, item)) = row.name.split_once(':') else {
                return Ok(Continue(()));
            };
            let category = match category {
                "fault" => CaptureFaultCategory::FieldFault,
                "unreadable" => CaptureFaultCategory::UnreadableRecord,
                _ => return Ok(Continue(())),
            };
            if let Some((kind, reason)) = item.split_once(": ") {
                // The query orders by descending count, then name, so the
                // first reason for this kind is its most frequent one.
                faults
                    .entry((category, kind.to_owned()))
                    .or_insert_with(|| (0, reason.to_owned()))
                    .0 += row.n;
            }
            Ok(Continue(()))
        })?;
        let faults = faults
            .into_iter()
            .map(
                |((category, kind), (count, most_common_reason))| CaptureFault {
                    category,
                    kind,
                    count,
                    most_common_reason,
                },
            )
            .collect();
        Ok(CaptureCounts {
            top,
            fields,
            faults,
        })
    }

    /// Totals for `status`.
    pub fn status(&self) -> Result<Status> {
        limit::ReadLimit::set_stage("status counts");
        let c = self.conn()?;
        let count = |sql: &str| -> Result<u64> { c.scalar::<u64>(sql, []) };
        let (messages, tool_calls, transcripts) = self.visible_activity_counts()?;
        let (sessions, sessions_physical, sessions_missing_ancestors) =
            self.session_counts(transcripts)?;
        let capture = self.read_capture_counts()?;
        let (search_pending, search_pending_is_minimum) = search_pending(c, SEARCH_PENDING_BOUND)?;
        let summaries_pending = count("SELECT count(*) FROM main.summary_pending")?;
        let rebuilding = crate::schema::groups::recompute_queued(c, "summary")?;
        let totals = SummaryTotals {
            messages,
            tool_calls,
        };
        Ok(Status {
            // Sessions (as the `sessions` unit lists them) and documents are
            // counted; messages and tool calls
            // are summed from the visible sessions' count summaries, which
            // follow the index by the summary worker.
            sessions,
            sessions_physical,
            sessions_missing_ancestors,
            totals: (!rebuilding && summaries_pending == 0).then_some(totals),
            last_summaries: (!rebuilding && summaries_pending > 0).then_some(totals),
            unapplied_markers: count(&format!(
                "SELECT count(*) FROM ({})",
                crate::annotations::markers::UNAPPLIED
            ))?,
            documents: count("SELECT count(*) FROM main.document")?,
            stored_bytes: count("SELECT coalesce(sum(stored), 0) FROM main.chain_total")?,
            disk_bytes: count(
                "SELECT coalesce(sum(committed_length), 0) FROM inputs.segment_file",
            )?,
            unused: capture.top,
            unused_fields: capture.fields,
            capture_faults: capture.faults,
            search_pending,
            search_pending_is_minimum,
            summaries_pending,
            index_start: crate::index::file::IndexStart::recorded(c)?,
        })
    }

    /// Checks that every blob under a range of a chain is present, without
    /// loading the chain's extents.
    pub fn check_bytes_present(
        &self,
        input: &str,
        chain: i64,
        range: std::ops::Range<u64>,
    ) -> Result<()> {
        crate::staging::require_range(self.conn()?, input, chain, range)
    }

    /// The stored bytes of an input's revision chain, for parsing them
    /// again without the file.
    pub fn stored_chain(
        &self,
        input: &str,
        chain: i64,
        length: u64,
    ) -> Result<crate::blobs::StoredChain> {
        self.asset_read()?.chain(input, chain, 0..length)
    }

    /// Puts back the values a parse of `input`'s chain `chain` left in the
    /// stored bytes (docs/archive.md, content): each block value that reads
    /// as a stored marker is read from the record the marker names.
    pub(crate) fn resolve_stored_blocks(
        &self,
        input: &str,
        chain: i64,
        blocks: &mut [Block],
    ) -> Result<()> {
        let mut records = StoredRecords::default();
        for block in blocks {
            let field = match block {
                Block::Thinking {
                    signature: Some(signature),
                    ..
                } => Some(signature),
                Block::Encrypted { ciphertext } => Some(ciphertext),
                _ => None,
            };
            if let Some(field) = field
                && let Some((start, end, pointer)) = crate::content::stored_at(field)
            {
                let value = records.value(self, input, chain, start, end, pointer)?;
                *field = value
                    .as_str()
                    .ok_or_else(|| {
                        StoreError::stored_data("an opaque source value is not a string")
                    })?
                    .to_owned();
            }
        }
        Ok(())
    }

    /// [`Self::resolve_stored_blocks`] for any JSON value: every string in it
    /// that is a stored marker becomes the value it names.
    pub(crate) fn resolve_stored_value(
        &self,
        input: &str,
        chain: i64,
        value: &mut serde_json::Value,
    ) -> Result<()> {
        let mut records = StoredRecords::default();
        let mut pending = vec![value];
        while let Some(value) = pending.pop() {
            match value {
                serde_json::Value::String(text) => {
                    if let Some((start, end, pointer)) = crate::content::stored_at(text) {
                        let found = records.value(self, input, chain, start, end, pointer)?;
                        *value = found;
                    }
                }
                serde_json::Value::Array(items) => pending.extend(items.iter_mut()),
                serde_json::Value::Object(members) => pending.extend(members.values_mut()),
                _ => {}
            }
        }
        Ok(())
    }

    pub(crate) fn asset_read(&self) -> Result<crate::assets::AssetRead<'_>> {
        Ok(crate::assets::AssetRead {
            conn: self.conn()?,
            archive: self.archive(),
            scope: &self.scope,
            limit: self.limit.as_ref(),
        })
    }

    /// The chain of `input` to read and how many bytes it holds: `chain`, or
    /// the latest one.
    pub fn stored_input(&self, input: &str, chain: Option<i64>) -> Result<Option<(i64, u64)>> {
        let Some(chain) = chain else {
            return Ok(self
                .latest_stored_chain(input)?
                .map(|latest| (latest.chain, latest.length)));
        };
        let length = crate::source::chain_length(self.conn()?, input, chain)?;
        Ok(length.map(|length| (chain, length)))
    }

    /// Reads only the extents a range covers, with their integrity checks.
    pub fn stored_range(
        &self,
        input: &str,
        chain: i64,
        start: u64,
        end: u64,
        store: &crate::blobs::Blobs,
    ) -> Result<Vec<u8>> {
        self.asset_read()?
            .chain(input, chain, start..end)?
            .read_range(store, start, end)
    }

    /// The length of the stored body `hash`, also of one no input names;
    /// `None` when there is none.
    pub fn stored_body(&self, hash: &polylogue_model::BlobHash) -> Result<Option<u64>> {
        self.asset_read()?.stored_body(hash)
    }

    /// Reads a range of the stored body `hash`, with its integrity checks.
    pub fn stored_body_range(
        &self,
        hash: &polylogue_model::BlobHash,
        start: u64,
        end: u64,
    ) -> Result<Vec<u8>> {
        self.blob_reader()?
            .read_range(&hashed_blobs::Hash(hash.0), start, end - start)
    }

    fn current_attachment(
        &self,
        asset: &crate::assets::AssetMatch,
    ) -> Result<crate::assets::AssetSource> {
        let current =
            crate::assets::received_source(self.conn()?, &asset.input, &asset.observation)?
                .ok_or_else(|| polylogue_model::Reason::AttachmentChanged {
                    input: asset.input.clone(),
                })?;
        if current.chain != asset.chain
            || current.length != asset.size
            || current.version != asset.source_version
            || current.blob != asset.blob
        {
            return Err(StoreError::Conflict(
                "the attachment's stored bytes changed; select it again".into(),
            ));
        }
        Ok(current)
    }

    /// Use the byte catalog belonging to this reader's index snapshot.
    pub fn blob_reader(&self) -> Result<crate::blobs::Blobs> {
        self.conn()?;
        self.pool.archive.blobs()
    }

    /// Reads a range of the selected stored attachment in this reader's read.
    pub fn attachment_range(
        &self,
        asset: &crate::assets::AssetMatch,
        range: std::ops::Range<u64>,
    ) -> Result<Vec<u8>> {
        if range.start > range.end || range.end > asset.size {
            return Err(StoreError::stored_data(
                "attachment range is outside the stored bytes",
            ));
        }
        if asset.body_offset.is_some() {
            return crate::assets::browser_file::range(self, asset, range);
        }
        let source = self.current_attachment(asset)?;
        if source.length == 0 {
            return crate::assets::received::read(self, &source);
        }
        let store = self.blob_reader()?;
        self.stored_range(&asset.input, asset.chain, range.start, range.end, &store)
    }

    /// Opens the selected member's complete bytes, which can span extents.
    pub fn attachment_reader(
        &self,
        asset: &crate::assets::AssetMatch,
    ) -> Result<crate::blobs::ChainReader> {
        if asset.body_offset.is_some() {
            return crate::assets::browser_file::open(self, asset);
        }
        let chain = if asset.size == 0 {
            self.attachment_range(asset, 0..0)?;
            crate::blobs::StoredChain::default()
        } else {
            self.current_attachment(asset)?;
            self.stored_chain(&asset.input, asset.chain, asset.size)?
        };
        Ok(chain.reader(std::sync::Arc::new(self.blob_reader()?)))
    }

    /// A current full hash may span several stored blobs. Compute it
    /// by streaming the member's bytes.
    pub fn attachment_hash(
        &self,
        asset: &crate::assets::AssetMatch,
    ) -> Result<polylogue_model::BlobHash> {
        use std::io::Read;
        let mut source = self.attachment_reader(asset)?;
        let mut hasher = blake3::Hasher::new();
        let mut buffer = [0; 64 * 1024];
        let mut length = 0u64;
        loop {
            self.check()?;
            let count = source.read(&mut buffer)?;
            if count == 0 {
                break;
            }
            hasher.update(&buffer[..count]);
            length += count as u64;
        }
        if length != asset.size {
            return Err(StoreError::stored_data(
                "the stored attachment length differs",
            ));
        }
        let hash = polylogue_model::BlobHash(*hasher.finalize().as_bytes());
        if asset.blob.is_none() {
            let expected: Option<Vec<u8>> = self.conn()?.scalar_optional(
                "SELECT body_hash FROM import_member WHERE observation=?1 AND input=?2 AND body_hash IS NOT NULL",
                params![asset.observation,asset.input],
            )?;
            if expected.is_some_and(|expected| expected != hash.0) {
                return Err(StoreError::stored_data(
                    "the received member digest differs",
                ));
            }
        }
        Ok(hash)
    }

    /// The latest committed chain, for callers comparing source bytes.
    pub fn latest_stored_chain(&self, id: &str) -> Result<Option<RevisionPoint>> {
        RevisionPoint::latest(self.conn()?, id)
    }

    /// The input's latest chain and its state in this index.
    pub fn latest_chain(&self, id: &str) -> Result<Option<LatestChain>> {
        let Some(RevisionPoint { chain, length, .. }) = self.latest_stored_chain(id)? else {
            return Ok(None);
        };
        Ok(Some(LatestChain {
            chain,
            stored: length,
            state: self.chain_state(id, chain)?,
        }))
    }
}

/// The record a stored marker names, read once for the markers that name it.
#[derive(Default)]
struct StoredRecords {
    last: Option<((u64, u64), serde_json::Value)>,
}

impl StoredRecords {
    fn value(
        &mut self,
        reader: &Reader<'_>,
        input: &str,
        chain: i64,
        start: u64,
        end: u64,
        pointer: &str,
    ) -> Result<serde_json::Value> {
        if self
            .last
            .as_ref()
            .is_none_or(|(range, _)| *range != (start, end))
        {
            let store = reader.blob_reader()?;
            let bytes = reader.stored_range(input, chain, start, end, &store)?;
            let record: serde_json::Value = serde_json::from_slice(bytes.trim_ascii())?;
            self.last = Some(((start, end), record));
        }
        let (_, record) = self.last.as_ref().expect("just read");
        record.pointer(pointer).cloned().ok_or_else(|| {
            StoreError::stored_data(format!("the stored record holds no value at {pointer}"))
        })
    }
}

/// The rows this module declares statements for, for the every-statement test.
#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<ReadPosition>();
    check.row::<SessionMessageSource>();
    check.row::<ShownHeader>();
    check.row::<MessageRow>();
    check.row::<NamedCount>();
    parents::declared_rows(check);
    session_steps::declared_rows(check);
    trace::declared_rows(check);
    revisions::declared_rows(check);
    tool_outcomes::declared_rows(check);
    captured::declared_rows(check);
    hook_fields::declared_rows(check);
    tool_pairs::declared_rows(check);
}

#[cfg(test)]
pub(crate) mod tests;

#[cfg(test)]
mod capture_counts_tests;

impl Reader<'_> {
    /// Execute against one caller-supplied calendar, restoring any enclosing
    /// query's calendar even when the callback unwinds.
    pub fn with_clock<T>(&self, clock: &query_language::time::Clock, f: impl FnOnce() -> T) -> T {
        self.functions.calendar.with_clock(clock, f)
    }
}

/// The SQL similarity function borrows this reader's existing snapshot.
pub(crate) type VectorSlot = std::rc::Rc<std::cell::RefCell<Option<crate::vectors::Vectors>>>;
