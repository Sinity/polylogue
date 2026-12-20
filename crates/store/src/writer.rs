//! The index writer. It runs on its own thread, owns the only writing
//! connection to `index.db`, and writes what is parsed from stored bytes in
//! large transactions: sessions, messages and their versions, blocks, search
//! entries, tool calls, events and links, together with the parse position
//! they cover. It never writes `inputs.db`, which it reads attached
//! read-only.
//!
//! The index follows the archive: it receives only parses of bytes the
//! archive has already committed. Captured bytes are put
//! ([`crate::bytes`]) and their rows committed by the archive writer
//! ([`crate::archive::writer`]) before their parsed rows reach this writer.
//! A crash between the
//! two leaves the index behind its bytes; each chain stays pending from the
//! state the index stored, and a step planned from any other state is
//! refused (`rows/state.rs`). What follows from
//! archive commits alone (chain progress of stored chains, alternate text)
//! is applied here from what the archive writer hands over with each commit,
//! up to the position kept in the index's `meta` as `archive_position`.
//!
//! **Batches.** One `index.db` transaction holds a batch of independent
//! units: each group of parsed rows, summary write or search update. The
//! first unit begins the transaction and later units join it without a
//! savepoint ([`crate::unit`]). A unit checks the races that refuse it
//! before it changes a row, leaving the batch whole; one refused after
//! rolls the batch back, its neighbours are answered as stale and read
//! again, and its input's next unit gets a batch of its own. Each parse unit
//! writes its statements, checks that the partial parses of one version
//! agree, and withdraws statements missing from its last part before it is
//! accepted. Only accepted units contribute changed names and earliest
//! affected positions. Before commit the writer resolves the final aliases,
//! adds dependent keys and whole sessions, composes each affected message
//! once from the current statements, finishes each affected session once
//! and marks its summaries pending. Nothing crosses the commit on behalf of
//! a later batch.
//!
//! **When a batch commits.** At once for a live capture, the foreground
//! completion or failure of an import, a flush, a waiting reader or a stop.
//! During catch-up also when the last parse for this index returns with no
//! ready work left, after 250 ms with no new group, or when the batch
//! covers 200,000 rows, 512 MB of input, 20 seconds, or the rows that at the
//! previous batch's pages per row would write 256 MiB of log: a commit
//! writes every page the batch changed, so without that bound a batch's log
//! grows to the writer's page cache. A part waiting for memory ends no
//! batch. Export deliveries commit before the next delivery starts.
//!
//! **Attached archive files.** The connection has `inputs.db` and
//! `authored.db` attached, and a transaction that reads an attached file
//! keeps the state it first saw. So nothing reads them inside a batch: what
//! a group needs from `inputs.db` is read on a separate connection, and the
//! index takes in archive commits between batches.
//!
//! **Failure.** A batch that fails to commit is rolled back whole; its
//! waiting callers are told and nothing it wrote is remembered. Its inputs
//! stay pending by their chains' parse positions, which commit with the
//! rows they describe.

use crate::ConnExt as _;
use crate::OptionExt as _;
use crate::archive::index_build::{IndexFiles, ReadyIndex, Selection, same_cut};
pub use crate::archive::writer::HistorySlot;
pub use crate::archive::writer::{CheckedRequest, ParentLifetime, SubmitOutcome};
#[cfg(any(test, feature = "fixture"))]
pub use crate::archive::writer::{DispatchPause, DispatchStage};
use crate::archive::{Archive, bump_counter};
use crate::blobs::{Change, FileFacts, NewBlob};
use crate::source::ArchiveSchema;
use crate::{Result, StoreError};
use polylogue_model::LockExt as _;
use polylogue_model::{
    BlobHash, Block, ErrorReason, Event, Json, Link, Message, Output, RecordCounts, Session,
    SessionId, Timestamp, ToolAction, ToolOutcome,
};
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex, Weak};
use std::thread::JoinHandle;

mod attachments;
mod batch;
pub(crate) mod capture;
pub(crate) mod chain;
mod compose_thread;
mod summary_thread;
pub use summary_thread::SummaryJob;
pub(crate) mod fragment;
mod hook_fields;
pub(crate) mod identity;
mod log_copy;
pub(crate) mod parses;
mod recompute;
mod record;
pub(crate) mod rows;
mod search;
pub(crate) mod session_rows;
pub(crate) mod statements;
pub(crate) use batch::{EventFacts, MessageFacts, PreparedPart};
pub use chain::Replacement;
pub(crate) use recompute::queue_recompute;
pub use recompute::{Again, RecomputeProgress};
pub use record::{WriterRecord, record};
pub(crate) use record::{content_decoded, folded, records_summary};

use crate::archive::writer::Position;
use crate::archive::writer::captured::stored_parse_chain;
use crate::encoding::{PreparedDocument, PreparedMessage, block_text};
use crate::index::file::{AUTHORED_COMMIT, INPUTS_COMMIT, index_position};
pub use batch::{
    ArchiveWriteWork, Batch, CommitResult, ContainerDirectory, DatabaseLog, ImportMember,
    InContainer, InFlight, InputKey, Observation, ParseCheckpoint, ParsePart, PublicationOutcome,
    WriteReport,
};
use capture::ParsedBatch;
pub use capture::Waits;
use search::*;

enum IndexWriterMessage {
    Coverage(
        Box<polylogue_model::capture::FileWalk>,
        SyncSender<Result<()>>,
    ),
    /// Sessions whose live state changed with the clock alone: each gets a
    /// new change counter, so the change feed carries the transition.
    LiveClock(Vec<String>, SyncSender<Result<()>>),
    ReplaceChain(
        InputKey,
        i64,
        u64,
        Box<Replacement>,
        SyncSender<Result<u64>>,
    ),
    Stop,
    /// A commit is available or a reader waits for it. The index can only
    /// take it in between transactions, so close the current batch.
    Follow,
    /// The current parses finished or need a published checkpoint.
    ParsesDrained {
        resumes: bool,
    },
    /// The copy of the index log into the index ended, with what it did,
    /// in this time ([`log_copy`]).
    LogCopied(log_copy::Copied, std::time::Duration),
    /// Parsed rows of stored bytes, answered once committed when a caller
    /// waits for them.
    Batch(capture::ParsedGroup),
    Flush {
        reply: SyncSender<Result<WriteReport>>,
        search: Option<SearchReply>,
        archive_report: Option<Arc<Mutex<WriteReport>>>,
    },
    /// Wait for the summary pass over the sessions marked pending; answered with
    /// the number of sessions summarized. The summary worker runs on its own
    /// after each commit; this only waits for it.
    Summarize(SyncSender<Result<u64>>, Option<SearchReply>),
    FinishSearch(SearchReply),
    /// How many sessions wait for their summaries.
    SummariesPending(SyncSender<Result<u64>>),
    /// A file counts to store in place of the last one.
    Counts(crate::read::FileCounts),
    /// Finished stages' rates to keep for later estimates.
    StageRuns(Vec<crate::activity::StageRun>),
    /// Catch-up has walked every input with nothing pending: the index's
    /// first fill, if it was filling, has finished.
    Filled,
    /// One step of a queued group recompute (docs/architecture.md, the index's table groups).
    Recompute(usize, SyncSender<Result<Option<RecomputeProgress>>>),
    /// Work asked for again by the operator: a group recompute queued, an
    /// origin's chains made pending, or how many of those still wait.
    Again(Again, SyncSender<Result<u64>>),
    /// One step of derived values from the summary worker, answered with
    /// which sessions it applied; `true` when a caller waits to read them,
    /// and the answer then follows their commit.
    SummaryWrite(
        Box<crate::summary::Write>,
        bool,
        SyncSender<Result<crate::summary::Applied>>,
    ),
    /// A round of the composition thread over what is marked now,
    /// answered once its components were applied or discarded.
    ComposeRound(SyncSender<Result<compose_thread::Round>>),
    /// A component the composition thread composed on a read snapshot,
    /// answered once applied (`true`) or discarded because a mark of the
    /// component moved since the snapshot (`false`).
    ComposeWrite(
        Box<session_rows::component::RowSet>,
        SyncSender<Result<bool>>,
    ),
    /// Full-text entries a search thread wrote into its file, whose queue
    /// rows the writer settles; answered with the number settled.
    SearchSettle(
        Box<crate::text_rows::WrittenEntries>,
        SyncSender<Result<u64>>,
    ),
}

/// The two writers of an archive and its byte store. Dropping it stops the
/// archive writer after the writes already accepted, then the index writer
/// after the batches already sent.
pub struct Writer {
    sender: WriterSender,
    archive: Option<crate::archive::writer::ArchiveWriter>,
    index: IndexWriter,
}

/// Owns only the workers for one index. The archive writer owns its
/// queues and remains usable when an index writer stops.
struct IndexWriter {
    queue: Arc<WriterQueue>,
    files: Arc<IndexFiles>,
    handle: Option<JoinHandle<()>>,
}

/// Orders new work against shutdown. Once the stop message is queued,
/// every remaining sender refuses new work rather than acknowledging a
/// message that the receiver will never process.
/// Capture jobs and the index workers share one queue for that index.
struct WriterQueue {
    summary_workers: Mutex<Option<summary_thread::SummaryWorkers>>,
    /// Commit every batch with its composition pending, as a writer lent
    /// workers does, without the composition thread composing it until
    /// asked: tests read statements while their composition is pending.
    #[cfg(any(test, feature = "fixture"))]
    composition_deferred: std::sync::atomic::AtomicBool,
    bulk: Mutex<Option<SyncSender<IndexWriterMessage>>>,
    /// A second sender into the queue that only wakes the writer to follow
    /// the archive. Its lock is held only for one `try_send`, never while a
    /// sender waits for room.
    wake: Arc<Mutex<Option<SyncSender<IndexWriterMessage>>>>,
    location: Archive,
    files: Weak<IndexFiles>,
    commits: Arc<Mutex<crate::completion::CommitEvents>>,
    /// The archive position the index has taken in, for [`WriterSender::followed`].
    published: Arc<WriterPublication>,
    #[cfg(any(test, feature = "fixture"))]
    dispatch: crate::archive::writer::DispatchPauses,
}

/// How far the open writer has followed the archive, and whether it has
/// ended.
#[derive(Default)]
struct WriterPublication {
    progress: Mutex<Option<crossbeam_channel::Sender<()>>>,
    state: Mutex<Publication>,
    changed: std::sync::Condvar,
}

#[derive(Default)]
struct Publication {
    position: Position,
    closed: bool,
}

impl WriterPublication {
    fn wake(&self) {
        if let Some(cue) = self.progress.locked().as_ref() {
            // One cue covers all published progress until the subscriber wakes.
            cue.try_send(()).ok();
        }
    }

    fn publish(&self, position: Position) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let moved = state.position != position;
        state.position = position;
        drop(state);
        self.changed.notify_all();
        if moved {
            self.wake();
        }
    }

    fn close(&self) {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).closed = true;
        self.changed.notify_all();
        self.wake();
    }
}

impl WriterQueue {
    fn files(&self) -> Result<Arc<IndexFiles>> {
        self.files.upgrade().ok_or(StoreError::WriterGone)
    }

    fn read_pool(&self, readers: usize, memory_bytes: u64) -> Result<crate::ReadPool> {
        crate::ReadPool::for_index(&self.location, self.files()?, readers, memory_bytes)
    }

    fn send(&self, message: IndexWriterMessage) -> Result<()> {
        self.bulk
            .lock()
            .map_err(|error| StoreError::internal(format!("index writer queue: {error}")))?
            .as_ref()
            .ok_or(StoreError::WriterGone)?
            .send(message)
            .map_err(|std::sync::mpsc::SendError(..)| StoreError::WriterGone)
    }

    fn ask<T>(
        &self,
        message: impl FnOnce(SyncSender<Result<T>>) -> IndexWriterMessage,
    ) -> Result<T> {
        let (reply, wait) = sync_channel(1);
        self.send(message(reply))?;
        wait.recv()
            .map_err(|std::sync::mpsc::RecvError| StoreError::WriterGone)?
    }

    fn stop(&self) {
        if let Ok(mut wake) = self.wake.lock() {
            wake.take();
        }
        if let Ok(mut accepting) = self.bulk.lock()
            && let Some(sender) = accepting.take()
        {
            // A closed receiver means the index writer has already exited.
            sender.send(IndexWriterMessage::Stop).ok();
        }
    }
}

/// Rows written per transaction before committing; a transaction also
/// commits whenever no batch is waiting.
const ROWS_PER_TRANSACTION: usize = 50_000;

/// Groups waiting for the writer before senders block. A batch's bytes stay
/// counted against the parse pool's limit until the writer accepts or refuses it
/// ([`InFlight`]), so that limit bounds their memory, not this depth. The
/// writer commits every group waiting at the start of its turn together,
/// up to [`ROWS_PER_TRANSACTION`] and [`BYTES_PER_TRANSACTION`]; with four
/// waiting at most, a pass over many small files committed some twenty
/// files per transaction, each transaction rewriting a page of every index
/// it touched.
const QUEUE: usize = 256;

/// Input bytes taken from the queue per turn. The writer releases each
/// unit's payload charge ([`InFlight`]) as it goes.
const BYTES_PER_TRANSACTION: u64 = 128 << 20;

/// What the writer's open batch covers before it commits: rows of parsed
/// groups, their input bytes, and how long its first group has waited. A
/// batch is one index transaction and, past
/// [`crate::archive::LOG_RESTART_BYTES`] of log, one copy of that log into
/// the index ([`crate::archive::copy_and_truncate_log`]), so a page many groups write is
/// written to the log once per batch and copied once per batch.
const BATCH_ROWS: usize = 200_000;
const BATCH_BYTES: u64 = 512 << 20;
const BATCH_AGE: std::time::Duration = std::time::Duration::from_secs(20);

/// After how long of every copy stopping short of the index log's end the
/// writer logs it, and at most how often.
const COPIES_SHORT_LOGGED_AFTER: std::time::Duration = std::time::Duration::from_secs(2);
const COPIES_SHORT_LOGGED_EVERY: std::time::Duration = std::time::Duration::from_secs(60);

/// How long the writer waits for readers still on a wholly copied index log
/// before it truncates it. A reader that outlasts this leaves the log in
/// place, and SQLite then starts it over in place at the next commit once
/// that reader has gone, the rewrite the truncation is there to avoid; the
/// readers it waits for began before the copy ended and are mostly short.
const TRUNCATE_WAIT: std::time::Duration = std::time::Duration::from_millis(250);

/// The log a batch is expected to write before it commits, from its rows
/// and the pages per row the batch before it wrote. A commit writes every
/// page the batch changed that is still in the writer's cache, so without
/// this a batch's log is the writer's page cache (a quarter of the memory
/// budget, gigabytes on a large host): its commit then holds the writer for
/// as long as writing that takes on a busy drive, and the copy after it
/// copies as much. Rows of a large index touch more pages each (its keyed
/// indexes are wide), so the bound is in pages, not rows.
const BATCH_LOG_BYTES: u64 = 256 << 20;

/// How long an open batch waits for the next message before it commits:
/// with nothing arriving, nothing is gained by holding it.
const BATCH_IDLE: std::time::Duration = std::time::Duration::from_millis(250);

/// The writer thread's name; its busy time is read from its activity.
pub(crate) const WRITER_THREAD: &str = "polylogue-writer";

/// Opens one index for writing, with the archive files attached read-only.
fn open_index_writer(archive: &Archive, files: &IndexFiles) -> Result<Connection> {
    let cache_mib = archive.memory_budget().writer_cache_mib();
    let index = archive.open_index_writer_at(files, cache_mib)?;
    // The log is copied between two batches
    // ([`IndexWriterThread::copy_index_log`]).
    index.pragma_update(None, "wal_autocheckpoint", 0)?;
    crate::archive::count_log_frames(&index);
    attach_archive(&index, archive)?;
    crate::activity::statements::busy_timeout(&index, crate::archive::BUSY_TIMEOUT)?;
    Ok(index)
}

/// Attaches the archive files the index follows, read-only.
fn attach_archive(conn: &Connection, archive: &Archive) -> Result<()> {
    crate::source::attach(
        conn,
        &archive.paths,
        &[
            crate::source::ArchiveSchema::Inputs,
            crate::source::ArchiveSchema::Authored,
        ],
    )
}

fn wait_for_commit(
    commits: &crate::archive::writer::ArchiveCommitReader,
    follow: &crate::completion::CommitSubscription,
    stop: &crate::cancellation::Cancellation,
    required: Position,
) -> Result<()> {
    if !commits.position().index_covers(&required) {
        let wake = follow.wake_handle();
        let _cancel: crate::cancellation::CancellationWake = stop.on_cancel(move || {
            // A pending wake is enough for the waiter to observe cancellation.
            wake.try_send(()).ok();
        });
        while !commits.position().index_covers(&required) {
            stop.check()?;
            if let Some(failure) = crate::storage_failure::recorded() {
                return Err(StoreError::StorageFailed(failure));
            }
            if follow.recv_timeout(crate::archive::BUSY_TIMEOUT).is_err()
                && !commits.position().index_covers(&required)
            {
                return Err(StoreError::WriterGone);
            }
        }
    }
    Ok(())
}

/// A read connection to the archive files the index follows.
fn open_archive_reads(archive: &Archive) -> Result<Connection> {
    crate::index::file::archive_sources(&archive.paths)
}

impl Writer {
    /// Starts the writers of `archive`, which the caller has locked, with
    /// its segment log as the byte store.
    pub fn start(archive: &Archive) -> Result<Self> {
        archive.stop().check()?;
        let files = archive.index_files_at(&archive.index_db())?;
        Self::start_on(archive, files)
    }

    /// Starts the ordinary writers with the catalog still private.
    pub fn start_prepared(
        archive: &Archive,
        prepared: crate::archive::index_build::PreparedReplacement,
    ) -> Result<Self> {
        archive.stop().check()?;
        let files = prepared.0;
        if files.path.parent().and_then(std::path::Path::parent)
            != Some(&archive.paths.index_dir().canonicalize()?)
        {
            return Err(StoreError::invalid(
                "the prepared index belongs to another location",
            ));
        }
        Self::start_on(archive, files)
    }

    fn start_on(archive: &Archive, files: Arc<IndexFiles>) -> Result<Self> {
        let commits = crate::completion::CommitEvents::default();
        let archive_writer =
            crate::archive::writer::ArchiveWriter::start(archive, commits.clone())?;
        let archive_sender = archive_writer.sender();
        let index = IndexWriter::start(
            archive,
            files,
            archive_writer.commit_reader(),
            commits,
            false,
        )?;
        let sender = WriterSender {
            index: index.queue.clone(),
            archive_report: Some(Arc::clone(archive_sender.report())),
            archive: archive_sender,
        };
        Ok(Self {
            sender,
            archive: Some(archive_writer),
            index,
        })
    }

    /// Selects this writer's prepared index once it has read the archive
    /// through the same position the writer has committed.
    pub fn publish_prepared(&self, ready: ReadyIndex) -> Result<Selection> {
        self.index
            .queue
            .location
            .select_ready(&self.index.files, ready, None, || {})
    }

    /// A cheap handle the parse pool's threads send through.
    pub fn sender(&self) -> WriterSender {
        self.sender.clone()
    }

    /// The archive position known to have reached synced storage.
    pub fn archive_position(&self) -> crate::archive::writer::Position {
        self.sender.archive.commit_reader().position()
    }

    /// Collects old index files with no outstanding readers.
    pub fn collect_indexes(&self) -> Result<bool> {
        crate::archive::index_build::sweep(&self.index.queue.location)
    }
}

impl WriterSender {
    /// Whether both handles send derived work to the same index writer.
    pub fn same_index(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.index, &other.index)
    }

    /// Once candidate dispatch has stopped, settle only this generation.
    /// A capture still being prepared or queued need not finish. A commit
    /// that wins the publication race requires another pass instead.
    pub fn prepare_selection(
        &self,
        replayed: Position,
        recompute_rows: usize,
    ) -> Result<Option<ReadyIndex>> {
        if let Some(error) = self.flush_index(None, None)?.errors.into_iter().next() {
            return Err(StoreError::Failed(error));
        }
        self.wait_for_composition()?;
        while self.recompute_step(recompute_rows)?.is_some() {}
        self.summarize_index()?;
        if !same_cut(self.archive.committed_position(), replayed)
            || !same_cut(self.followed_position(), replayed)
        {
            return Ok(None);
        }
        self.index
            .location
            .prepare_selection(self.index.files()?, replayed)
    }

    /// Starts a private index writer using the same capture resources,
    /// with half the memory budget so it and the serving writer share the
    /// process allowance.
    pub fn start_replacement(&self) -> Result<Writer> {
        let archive = self
            .index
            .location
            .clone()
            .with_memory_budget(self.index.location.memory_budget().replacement());
        let index = IndexWriter::start(
            &archive,
            archive.prepare_replacement()?,
            self.archive.commit_reader(),
            crate::completion::CommitEvents::default(),
            true,
        )?;
        let sender = WriterSender {
            index: index.queue.clone(),
            archive_report: None,
            ..self.clone()
        };
        Ok(Writer {
            sender,
            archive: None,
            index,
        })
    }
}

impl Writer {
    /// Moves the rebuilt index into this writer without restarting the
    /// archive writers or capture. A replacement that needs more replay
    /// stays private. Once the selector changes, its sender is installed
    /// even if the final directory sync fails.
    pub fn publish_replacement(
        &mut self,
        replacement: &mut Self,
        ready: ReadyIndex,
        parent: Option<&ParentLifetime>,
        on_selected: impl FnOnce(WriterSender),
    ) -> Result<Selection> {
        if self.archive.is_none()
            || replacement.archive.is_some()
            || self.index.queue.location.root != replacement.index.queue.location.root
        {
            return Err(StoreError::internal(
                "the serving writer needs a private replacement",
            ));
        }
        let location = self.index.queue.location.clone();
        location.select_ready(&Arc::clone(&replacement.index.files), ready, parent, || {
            let commits = self.index.queue.commits.locked().clone();
            *replacement.index.queue.commits.locked() = commits.clone();
            std::mem::swap(&mut self.index, &mut replacement.index);
            self.sender.index = self.index.queue.clone();
            replacement.sender.index = replacement.index.queue.clone();
            on_selected(self.sender());
            commits.committed(crate::completion::CommittedParts::CONTENT);
        })
    }
}

/// Read-only secondary indexes deferred until a private replacement index
/// finishes filling. Composition and summary queries still need the
/// event order and kind indexes during the fill.
const DEFERRED_ON_REPLACEMENT: &[&str] = &[
    "message_time",
    "message_period",
    "event_time",
    "event_period",
];

fn defer_read_indexes(index: &Connection) -> Result<Vec<(String, String)>> {
    let mut saved = Vec::new();
    for name in DEFERRED_ON_REPLACEMENT {
        let sql: Option<String> = index.scalar_optional(
            "SELECT sql FROM sqlite_schema WHERE type = 'index' AND name = ?1",
            [name],
        )?;
        if let Some(sql) = sql {
            index.execute_batch(&format!("DROP INDEX IF EXISTS \"{name}\""))?;
            saved.push(((*name).to_owned(), sql));
        }
    }
    Ok(saved)
}

fn create_deferred_indexes(tx: &Connection, saved: &[(String, String)]) -> Result<()> {
    if saved.is_empty() {
        return Ok(());
    }
    let started = std::time::Instant::now();
    for (_, sql) in saved {
        let stmt = if sql.starts_with("CREATE INDEX IF NOT EXISTS ") {
            sql.clone()
        } else {
            sql.replacen("CREATE INDEX ", "CREATE INDEX IF NOT EXISTS ", 1)
        };
        tx.execute_batch(&stmt)?;
    }
    crate::log!(
        info,
        "writer: built {} deferred secondary indexes in {:.3} s",
        saved.len(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

impl IndexWriter {
    fn start(
        archive: &Archive,
        files: Arc<IndexFiles>,
        archive_commits: crate::archive::writer::ArchiveCommitReader,
        commits: crate::completion::CommitEvents,
        is_replacement: bool,
    ) -> Result<Self> {
        let path = &files.path;
        let commits = Arc::new(Mutex::new(commits));
        let mut index = open_index_writer(archive, &files)?;
        let deferred_indexes = if is_replacement {
            defer_read_indexes(&index)?
        } else {
            Vec::new()
        };
        let page_bytes: u64 = index.query_row("PRAGMA main.page_size", [], |row| row.get(0))?;
        // A changed summary version marks every session before the worker's first pass.
        crate::summary::mark_moved_versions(&mut index, &crate::summary::VERSIONS)?;
        // Content groups released while nothing is left marked are freed;
        // what an earlier run left marked is composed by the composition
        // thread once it starts.
        rows::release_composed(&mut index)?;
        let archive_reads = open_archive_reads(archive)?;
        let (tx, rx) = sync_channel::<IndexWriterMessage>(QUEUE);
        let stop = archive.stop().clone();
        let queue = Arc::new(WriterQueue {
            summary_workers: Mutex::default(),
            #[cfg(any(test, feature = "fixture"))]
            composition_deferred: Default::default(),
            wake: Arc::new(Mutex::new(Some(tx.clone()))),
            bulk: Mutex::new(Some(tx)),
            location: archive.clone(),
            files: Arc::downgrade(&files),
            commits: commits.clone(),
            published: Arc::default(),
            #[cfg(any(test, feature = "fixture"))]
            dispatch: Default::default(),
        });
        let follow = {
            let wake = queue.wake.clone();
            archive_commits.subscribe(move || {
                if let Ok(wake) = wake.lock()
                    && let Some(wake) = wake.as_ref()
                {
                    // A full queue already wakes the writer to check the archive position.
                    wake.try_send(IndexWriterMessage::Follow).ok();
                }
            })
        };
        let position = index_position(&index)?;
        queue.published.publish(position);
        if !position.index_covers(&archive_commits.position())
            && let Some(wake) = queue.wake.locked().as_ref()
        {
            // A previously committed position will not send a new wake.
            // An earlier wake also covers this initial position.
            wake.try_send(IndexWriterMessage::Follow).ok();
        }
        let mut inner = IndexWriterThread {
            foreground_summaries: HashSet::new(),
            batch: None,
            isolated: HashSet::new(),
            lost_batch: None,
            deferred_indexes,
            first_serving_batch: !is_replacement
                && !index.exists("SELECT EXISTS(SELECT 1 FROM summary_state)", [])?,
            log_copier: log_copy::LogCopier::start(path.clone(), queue.clone())?,
            page_bytes,
            copying: None,
            copied_bytes: 0,
            log_per_row: 0.0,
            log_limit: archive.index_log_limit(),
            log_held: None,
            log_hold_spent: false,
            copies_short: None,
            copies_short_logged: None,
            follow,
            archive_behind: false,
            published: Arc::clone(&queue.published),
            stop: stop.clone(),
            commits: commits.clone(),
            archive_commits,
            archive_reads,
            index,
            files: Arc::clone(&files),
            report: WriteReport::default(),
            search: Search::start(
                path.clone(),
                queue.clone(),
                stop.child(),
                archive.memory_budget().search_cache_mib(),
            )?,
            summaries: summary_thread::SummaryThread::start(
                Arc::clone(&files),
                queue.clone(),
                stop.child(),
                archive.memory_budget().search_cache_mib(),
            )?,
            composer: compose_thread::ComposeThread::start(
                Arc::clone(&files),
                queue.clone(),
                stop.child(),
                archive.memory_budget().search_cache_mib(),
            )?,
            compositions: Vec::new(),
            queue: queue.clone(),
            location: archive.clone(),
        };

        // Sessions left marked by an earlier run are summarized without a
        // caller asking.
        inner
            .summaries
            .request(summary_thread::SummaryWaiter::Nobody);
        inner.composer.wake();
        let handle = polylogue_model::spawn_named(WRITER_THREAD, move || inner.run(&rx))?;
        Ok(Self {
            queue,
            files,
            handle: Some(handle),
        })
    }

    fn stop(&mut self) {
        self.queue.stop();
        if let Some(handle) = self.handle.take()
            && handle.join().is_err()
        {
            crate::log!(error, "index writer panicked during execution");
        }
    }
}

impl Drop for IndexWriter {
    fn drop(&mut self) {
        self.stop();
    }
}

impl std::ops::Deref for Writer {
    type Target = WriterSender;

    fn deref(&self) -> &Self::Target {
        &self.sender
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        self.stop();
    }
}

impl Writer {
    /// Ends the archive writer after the writes it accepted, then the index
    /// writer after what it was sent, so the index takes in every archive
    /// commit before it stops; later calls fail with [`StoreError::WriterGone`].
    pub fn stop(&mut self) {
        if let Some(mut archive) = self.archive.take() {
            archive.stop();
            self.index.stop();
        } else {
            self.index.stop();
        }
    }
}

/// A clonable sender into the writer, for worker threads.
#[derive(Clone)]
pub struct WriterSender {
    index: Arc<WriterQueue>,
    archive: crate::archive::writer::ArchiveSender,
    archive_report: Option<Arc<Mutex<WriteReport>>>,
}

impl WriterSender {
    /// Register the owning engine's bounded inbox before its initial read.
    /// A cue means to check results and archive progress, never success.
    pub fn wake_catch_up(&self, cue: crossbeam_channel::Sender<()>) {
        *self.index.published.progress.locked() = Some(cue);
    }

    /// Opens a read pool for the same index this sender updates.
    pub fn read_pool(&self, readers: usize, memory_bytes: u64) -> Result<crate::ReadPool> {
        self.index.read_pool(readers, memory_bytes)
    }

    /// The committed rows used when this writer continues a chain.
    pub fn chain_rows(
        &self,
        input: &str,
        chain: i64,
        version: &str,
        cursor: u64,
    ) -> Result<Option<crate::chain_names::ChainRows>> {
        crate::chain_names::ChainRows::open(
            &self.index.location,
            self.index.files()?,
            input,
            chain,
            version,
            cursor,
        )
    }

    /// The archive writer: user writes, restorations and the groups the
    /// archive commits.
    pub fn archive(&self) -> &crate::archive::writer::ArchiveSender {
        &self.archive
    }

    /// The archive position the index has taken in: everything the index
    /// keeps of archive rows committed at or before it (alternate text and
    /// its search entries, chain progress) is in the index.
    pub fn followed_position(&self) -> crate::archive::writer::Position {
        self.index
            .published
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .position
    }

    /// Waits until the index has taken in the archive commit at `position`.
    /// Only the index's own products of archive rows need it; authored rows
    /// are read from the attached archive. Ends with the limit's deadline or
    /// cancellation, the archive's stop request, or the writer's end, each
    /// with the error a read gets.
    pub fn followed(
        &self,
        position: crate::archive::writer::Position,
        limit: Option<&crate::read::limit::ReadLimit>,
    ) -> Result<()> {
        let published = &self.index.published;
        let stop = self.index.location.stop().clone();
        let wake = |published: Arc<WriterPublication>| {
            move || {
                let _state: std::sync::MutexGuard<'_, Publication> = published.state.locked();
                published.changed.notify_all();
            }
        };
        let _stopped: crate::cancellation::CancellationWake =
            stop.on_cancel(wake(Arc::clone(published)));
        let _cancelled: Option<crate::cancellation::CancellationWake> =
            limit.map(|limit| limit.cancellation.on_cancel(wake(Arc::clone(published))));
        let mut state = published.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut asked = false;
        loop {
            // The index takes in inputs.db and authored.db, never queries.db.
            if state.position.inputs >= position.inputs
                && state.position.authored >= position.authored
            {
                return Ok(());
            }
            if let Some(limit) = limit {
                limit.check()?;
            }
            stop.check()?;
            if state.closed {
                return Err(StoreError::WriterGone);
            }
            // The writer commits its open batch for a caller that waits.
            if !std::mem::replace(&mut asked, true)
                && let Ok(wake) = self.index.wake.lock()
                && let Some(wake) = wake.as_ref()
            {
                // A queued message already gets the writer out of its idle wait.
                wake.try_send(IndexWriterMessage::Follow).ok();
            }
            let wait = limit
                .and_then(crate::read::limit::ReadLimit::remaining)
                .unwrap_or(std::time::Duration::from_secs(60));
            state = published
                .changed
                .wait_timeout(state, wait)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }

    pub fn completion_commits(&self) -> crate::completion::CommitSubscription {
        self.index.commits.locked().subscribe()
    }

    /// Changes to content or authored state, which status and scope display.
    pub fn content_and_authored_commits(&self) -> crate::completion::CommitSubscription {
        self.index
            .commits
            .locked()
            .subscribe_to_changes(crate::completion::CommittedParts {
                query_records: false,
                ..crate::completion::CommittedParts::EVERY
            })
    }

    /// Commits changing content or authored state since the writer started; see
    /// [`crate::completion::CommitEvents::made`].
    pub fn commits_made(&self) -> u64 {
        self.index.commits.locked().made()
    }

    /// Subscribe before the caller's first index read; the callback only
    /// queues a wake in its existing inbox.
    pub fn completion_commits_with_wake(
        &self,
        interests: crate::completion::CommittedParts,
        wake: impl Fn() + Send + Sync + 'static,
    ) -> crate::completion::CommitSubscription {
        self.index
            .commits
            .locked()
            .subscribe_with_wake(interests, wake)
    }

    /// Queues a chain's replacement; `reply` answers once it committed.
    pub(crate) fn send_chain(
        &self,
        input: InputKey,
        chain: i64,
        length: u64,
        mut replacement: Replacement,
        reply: SyncSender<Result<u64>>,
    ) -> Result<()> {
        replacement.finish()?;
        replacement.check(&input.id, chain)?;
        // Bytes the parse decoded (inline images) are stored first: the
        // index receives parses of stored bytes only.
        if !replacement.decoded.is_empty() {
            self.archive
                .store_blobs(std::mem::take(&mut replacement.decoded))?;
        }
        if self
            .index
            .send(IndexWriterMessage::ReplaceChain(
                input,
                chain,
                length,
                Box::new(replacement),
                reply,
            ))
            .is_err()
        {
            return Err(StoreError::WriterGone);
        }
        Ok(())
    }

    /// Accepts one completed discovery walk; it is visible once the run
    /// state holds it ([`crate::run_state`]).
    pub fn coverage(&self, coverage: polylogue_model::capture::FileWalk) -> Result<()> {
        self.index
            .ask(|reply| IndexWriterMessage::Coverage(Box::new(coverage), reply))
    }

    /// Puts sessions whose live state changed with the clock alone on the change feed.
    pub fn live_clock(&self, sessions: Vec<String>) -> Result<()> {
        self.index
            .ask(|reply| IndexWriterMessage::LiveClock(sessions, reply))
    }

    /// Waits until the summary worker has summarized the sessions marked
    /// due by the time this request reaches the writer, and the full-text
    /// work queued by then is settled; returns the sessions summarized. The
    /// worker runs on its own after every commit, newest activity first;
    /// this is for a caller that must see the result (`--until-idle`, tests).
    pub fn summarize(&self) -> Result<u64> {
        // A prior send can still be crossing from the archive queue to
        // this index. Do not let the summary and search wait pass it.
        self.archive.flush()?;
        self.summarize_index()
    }

    /// Waits until the composition thread has composed every marked
    /// session. A component whose composition fails stays marked, and
    /// the index with it is refused.
    pub fn wait_for_composition(&self) -> Result<()> {
        // A prior send can still be crossing from the archive queue.
        self.archive.flush()?;
        loop {
            let round = self.index.ask(IndexWriterMessage::ComposeRound)?;
            let pending = crate::index_rows::pending(&self.index.files()?.path)?.composition;
            if pending == 0 {
                return Ok(());
            }
            if round.composed == 0 {
                return Err(StoreError::Failed(polylogue_model::Failure::new(
                    "composition",
                    &StoreError::internal(format_args!(
                        "{pending} sessions stay marked: composing {} of their components failed",
                        round.failed
                    )),
                )));
            }
        }
    }

    fn summarize_index(&self) -> Result<u64> {
        let (search, wait) = sync_channel(1);
        let summarized = self
            .index
            .ask(|reply| IndexWriterMessage::Summarize(reply, Some(search)))?;
        wait.recv()
            .map_err(|std::sync::mpsc::RecvError| StoreError::WriterGone)??;
        Ok(summarized)
    }

    /// Settles full-text work queued when this request reaches the writer.
    pub fn finish_search(&self) -> Result<()> {
        self.archive.flush()?;
        self.index.ask(IndexWriterMessage::FinishSearch)
    }

    /// Sessions waiting in `summary_pending` or `compose_pending`; the
    /// summary and composition threads drain them on their own. The engine
    /// is idle only at 0.
    pub fn summaries_pending(&self) -> Result<u64> {
        self.index.ask(IndexWriterMessage::SummariesPending)
    }

    /// One step of a queued group recompute (docs/architecture.md, the index's table groups), newest first
    /// by `catch_up_order`, covering at most `budget_rows` sessions, texts or
    /// events; `Ok(None)` when nothing is queued.
    pub fn recompute_step(&self, budget_rows: usize) -> Result<Option<RecomputeProgress>> {
        self.index
            .ask(|reply| IndexWriterMessage::Recompute(budget_rows, reply))
    }

    /// Queues work again ([`Again`]); answered with the count it names.
    pub fn again(&self, again: Again) -> Result<u64> {
        self.index
            .ask(|reply| IndexWriterMessage::Again(again, reply))
    }

    /// Waits until earlier batches are committed and their memory charges
    /// are released, then returns what was written since the previous flush.
    /// Outside a first build what it reports is also derived and searchable;
    /// a first build summarize_waits and indexes once, when it ends.
    pub fn flush(&self) -> Result<WriteReport> {
        let (search, wait) = sync_channel(1);
        let mut report = self.flush_at(Some(search))?;
        if let Err(error) = wait
            .recv()
            .map_err(|std::sync::mpsc::RecvError| StoreError::WriterGone)
            .and_then(|result| result)
        {
            report
                .errors
                .push(polylogue_model::Failure::new("search", &error));
        }
        Ok(report)
    }

    /// Commits queued rows; the engine summarize_waits once its round is complete.
    pub fn flush_rows(&self) -> Result<WriteReport> {
        self.flush_at(None)
    }

    /// The archive's queued groups commit first, so a report covers every
    /// write handed over before the flush.
    fn flush_at(&self, search: Option<SearchReply>) -> Result<WriteReport> {
        self.archive.flush()?;
        self.flush_index(search, self.archive_report.clone())
    }

    fn flush_index(
        &self,
        search: Option<SearchReply>,
        archive_report: Option<Arc<Mutex<WriteReport>>>,
    ) -> Result<WriteReport> {
        self.index.ask(|reply| IndexWriterMessage::Flush {
            reply,
            search,
            archive_report,
        })
    }
}

struct IndexWriterThread {
    /// Ends a summary pass or a first build's ending early.
    stop: crate::cancellation::Cancellation,
    commits: Arc<Mutex<crate::completion::CommitEvents>>,
    /// The existing archive writers' committed position.
    archive_commits: crate::archive::writer::ArchiveCommitReader,
    /// Wakes this writer once after archive commits, until it is drained.
    follow: crate::completion::CommitSubscription,
    /// Archive commits are being taken in step by step and some are left
    /// ([`Self::follow_archive`]).
    archive_behind: bool,
    published: Arc<WriterPublication>,
    /// inputs.db and authored.db, read only.
    archive_reads: Connection,
    index: Connection,
    deferred_indexes: Vec<(String, String)>,
    first_serving_batch: bool,
    files: Arc<IndexFiles>,
    report: WriteReport,
    /// The search thread ([`search_thread`]): woken after each commit, and
    /// allowed to write once the index is out of a first build.
    search: Search,
    /// Runs summary passes, sending their values here to be applied.
    summaries: summary_thread::SummaryThread,
    /// Composes marked sessions beside the writer, sending their rows here.
    composer: compose_thread::ComposeThread,
    /// Composed components waiting for the writer to be between
    /// transactions: applied inside a batch, a component could name a
    /// statement the batch withdrew before it is marked.
    compositions: Vec<(
        Box<session_rows::component::RowSet>,
        SyncSender<Result<bool>>,
    )>,
    /// Holds the parse workers lent to this writer, if any.
    queue: Arc<WriterQueue>,
    location: Archive,
    /// Sessions whose current pending summaries serve a foreground write.
    /// Background arrivals keep their live deadline until the final summary
    /// applies. Queue priority belongs to this writer; pending rows remain
    /// the synced record after it stops.
    foreground_summaries: HashSet<i64>,
    /// The index transaction the writer has open across turns.
    batch: Option<OpenBatch>,
    /// Inputs whose unit, refused after changing rows, rolled back a batch
    /// other units had joined. Their next unit starts a batch of its own,
    /// so a unit that always fails takes no other unit down with it.
    isolated: HashSet<String>,
    /// Set when a failed unit lost the open batch: whether because it was
    /// refused (`true`), not because storage or SQLite ended the
    /// transaction.
    lost_batch: Option<bool>,
    /// Copies the index log into the index between batches.
    log_copier: log_copy::LogCopier,
    /// The index's page size.
    page_bytes: u64,
    /// When the copy in progress was asked for. Until it ends, work nobody
    /// waits for is held back, so the log is not written while it is copied.
    copying: Option<std::time::Instant>,
    /// Log size at the last copy, reset when SQLite starts over.
    copied_bytes: u64,
    /// The bytes of log per row the last batch with rows wrote
    /// ([`BATCH_LOG_BYTES`]).
    log_per_row: f64,
    /// When it holds its work back for its log, and since when it has
    /// ([`Self::after_log_copy`]).
    log_limit: crate::archive::IndexLogLimit,
    log_held: Option<std::time::Instant>,
    /// The hold ran out with the log still past its limit: the writer does
    /// not hold again until the log has been truncated.
    log_hold_spent: bool,
    /// Since when every copy has stopped short of the log's end, and when
    /// that was last logged.
    copies_short: Option<std::time::Instant>,
    copies_short_logged: Option<std::time::Instant>,
}

/// What becomes true for others once the index commits, done at once after
/// a transaction of its own and at the batch's commit inside an open batch.
#[derive(Default)]
struct AfterCommit {
    /// Rows readers and followers see changed.
    content: bool,
    /// Rows the search threads and the summary thread work from changed.
    derived_from: bool,
    /// The archive position the index has taken in.
    followed: Option<Position>,
    /// Index transactions of their own this stands for.
    units: u64,
    /// Append batches and message row changes to include in the next flush.
    /// Replacement replies count direct writes. Shared work is counted
    /// once here, after all the units have succeeded or rolled back.
    parse_batches: u64,
    messages: u64,
    /// What a transaction of its own held.
    wrote: record::Wrote,
    /// The time the standalone transaction spent committing.
    commit_time: std::time::Duration,
}

impl AfterCommit {
    fn merge(&mut self, other: Self) {
        self.content |= other.content;
        self.derived_from |= other.derived_from;
        self.followed = other.followed.or(self.followed);
        self.units += other.units;
        self.parse_batches += other.parse_batches;
        self.messages += other.messages;
        if self.wrote == record::Wrote::Other {
            self.wrote = other.wrote;
        }
    }
}

/// A reply owed once the batch commits, told whether it did.
type Owed = Box<dyn FnOnce(Option<&StoreError>) + Send>;

/// The writer's open batch (docs/architecture.md, index commits): one index
/// transaction that takes parsed groups, summary writes and search settles,
/// each as a unit of its own inside it ([`crate::unit::Unit`]).
struct OpenBatch {
    publisher: batch::Publisher,
    /// Present once the first parse hands over its transaction. Successful
    /// units contribute keys, never prepared parts or decoded values.
    pending: Option<rows::Pending>,
    /// Replay can be interrupted unless the batch also carries a live write
    /// or a diagnosis which must survive cancellation.
    cancellable: bool,
    /// Inputs whose parse positions become visible at the outer commit.
    parsed: Vec<crate::read::completeness::ParsedInputs>,
    /// Priority before this transaction, restored if its units roll back.
    foreground_before: HashSet<i64>,
    started: std::time::Instant,
    /// When a group was last written into it.
    written: std::time::Instant,
    rows: usize,
    bytes: u64,
    /// A group nobody waits to read is in it (catch-up): the batch stays
    /// open for more, unless one somebody waits for is in it too.
    unwaited: bool,
    waited_for: bool,
    /// A group in it has a sender that waits for this commit before its
    /// next group ([`capture::Waits::Sender`]). Commit after draining the queue.
    continues: bool,
    after: AfterCommit,
    owed: Vec<Owed>,
}

impl OpenBatch {
    fn new(
        progress: Arc<WriterPublication>,
        foreground_before: HashSet<i64>,
        started: std::time::Instant,
    ) -> Self {
        Self {
            publisher: batch::Publisher {
                receipt: CommitResult::default(),
                progress,
            },
            pending: None,
            cancellable: true,
            parsed: Vec::new(),
            foreground_before,
            started,
            written: started,
            rows: 0,
            bytes: 0,
            unwaited: false,
            waited_for: false,
            continues: false,
            after: AfterCommit::default(),
            owed: Vec::new(),
        }
    }

    /// Whether it covers enough to commit, with each of its rows expected
    /// to write `log_per_row` bytes of log.
    fn full(&self, log_per_row: f64) -> bool {
        self.rows >= BATCH_ROWS
            || self.bytes >= BATCH_BYTES
            || self.rows as f64 * log_per_row >= BATCH_LOG_BYTES as f64
            || self.started.elapsed() >= BATCH_AGE
    }

    /// Whether no group has come for [`BATCH_IDLE`]: messages that bring no
    /// rows do not keep it open.
    fn idle(&self) -> bool {
        self.written.elapsed() >= BATCH_IDLE
    }

    /// How long the writer waits for its next message before committing.
    fn wait(&self) -> std::time::Duration {
        BATCH_IDLE
            .saturating_sub(self.written.elapsed())
            .min(BATCH_AGE.saturating_sub(self.started.elapsed()))
    }
}

impl IndexWriterThread {
    /// Commits the open batch, tells those who wait for it, and starts the
    /// index log over when it has grown.
    fn commit_batch(&mut self, ended: record::Ended) {
        let Some(mut batch) = self.batch.take() else {
            return;
        };
        if let Some(pending) = batch.pending.take() {
            // A writer lent parse workers (an index being built) leaves the
            // composition of a catch-up batch, which neither a reader nor
            // a sender waits for, to the composition thread, which
            // composes on them. Otherwise composition stays
            // in the open transaction, after the marked components the
            // batch reaches. The file count locks protect its publication,
            // which starts only at the outer commit.
            let defer = self.defers_composition();
            let compose = |writer: &mut Self| {
                let mut meter = record::WorkMeter::compose(&writer.index);
                let foreground = pending.finish(
                    &writer.index,
                    &mut meter.messages,
                    &writer.foreground_summaries,
                    defer,
                )?;
                meter.composed();
                writer.foreground_summaries.extend(foreground);
                Ok(meter.messages.written_messages)
            };
            let composed = if batch.cancellable {
                self.until_stopped(compose)
                    .and_then(|done| done.ok_or(StoreError::Stopped))
            } else {
                compose(self)
            };
            match composed {
                // These writes belong to the batch, which can still roll back.
                Ok(messages) => batch.after.messages += messages,
                Err(error) => {
                    self.lose_batch(batch, &error);
                    return;
                }
            }
        } else {
            // Every scheduled replacement was refused or already applied.
            debug_assert!(batch.owed.is_empty() && self.index.is_autocommit());
            return;
        }
        let started = std::time::Instant::now();
        let committed = self.files.counts.commit_parsing(&batch.parsed, || {
            crate::fault::check("write.batch_commit", "")?;
            Ok(self.index.execute_batch("COMMIT")?)
        });
        match committed {
            Ok(()) => {
                batch.publisher.resolve(PublicationOutcome::Visible);
                let pages = record::committed(
                    &self.index,
                    started.elapsed(),
                    if batch.rows > 0 {
                        record::Wrote::Batch
                    } else {
                        batch.after.wrote
                    },
                );
                record::log_left(crate::archive::log_bytes(self.page_bytes));
                if batch.rows > 0 {
                    self.log_per_row = (pages * self.page_bytes) as f64 / batch.rows as f64;
                    record::batch_ended(ended);
                }
                // The archive is followed between batches, in a transaction
                // of its own: inside a batch nothing reads the attached
                // archive files, whose state the batch would then keep for
                // its whole length.
                self.follow_and_report();
                self.committed(batch.after);
                for owed in batch.owed {
                    owed(None);
                }
                self.merge_row_keys();
                self.copy_index_log();
            }
            Err(error) => {
                // A failed COMMIT with no transaction left cannot establish
                // whether the disk contains the accepted units.
                if self.index.is_autocommit() {
                    batch.publisher.resolve(PublicationOutcome::Unknown);
                    self.stop.cancel();
                }
                self.lose_batch(batch, &error);
            }
        }
    }

    /// The open batch is gone without a commit: its transaction is rolled
    /// back, nothing it wrote is remembered, and each caller owed an answer
    /// is told. The inputs it covered are still pending by their stored
    /// parse positions.
    fn lose_batch(&mut self, batch: OpenBatch, error: &StoreError) {
        self.lose_batch_reporting(batch, error, true);
    }

    /// `report`: whether the loss is the writer's failure, or a refused
    /// unit's, which is answered to that unit.
    fn lose_batch_reporting(&mut self, batch: OpenBatch, error: &StoreError, report: bool) {
        if !self.index.is_autocommit() && self.index.execute_batch("ROLLBACK").is_err() {
            batch.publisher.resolve(PublicationOutcome::Unknown);
            self.stop.cancel();
        }
        self.foreground_summaries = batch.foreground_before;
        let failure = polylogue_model::Failure::new("an index batch did not commit", error);
        // A stop interrupts the statement in progress, and the batch with
        // it: that is the stop taking effect, not a failure.
        if report && !self.stop.is_cancelled() {
            self.report.errors.push(failure.clone());
            crate::log!(error, "writer: an index batch did not commit: {error}");
        }
        batch
            .publisher
            .resolve(PublicationOutcome::RolledBack(failure));
        for owed in batch.owed {
            owed(Some(error));
        }
    }

    /// A unit failed. One refused before it changed a row leaves the open
    /// batch whole. One refused after rolled the batch back ([`crate::unit`]):
    /// the units already in it are answered as stale and read again at
    /// once, and the refused unit's input gets a batch of its own next time.
    /// When storage or SQLite ended the transaction (a full disk, an I/O
    /// error, a trigger's `RAISE`), the batch is lost with that error and
    /// reported, as before.
    fn after_failed_unit(&mut self, error: &StoreError, inputs: &[&str]) {
        let unit_rolled_back = crate::unit::take_rolled_back();
        if error.is_refusal() {
            record::unit_refused();
        }
        if self.index.is_autocommit()
            && let Some(batch) = self.batch.take_if(|batch| batch.pending.is_some())
        {
            let refused = unit_rolled_back && error.is_refusal();
            self.lost_batch = Some(refused);
            if refused {
                record::batch_lost();
                self.isolated
                    .extend(inputs.iter().map(|&input| input.to_owned()));
                self.lose_batch_reporting(batch, &error.beside_failed_unit(), false);
            } else {
                self.lose_batch(batch, error);
            }
        }
    }

    /// Records what a committed unit made true: at once after a
    /// transaction of its own, at the batch's commit inside one.
    fn after_commit(&mut self, after: AfterCommit) {
        match &mut self.batch {
            Some(batch) => batch.after.merge(after),
            None => {
                record::committed(&self.index, after.commit_time, after.wrote);
                self.committed(after);
            }
        }
    }

    /// Whether parse workers were lent to this writer: composition then
    /// trails its batches.
    fn queue_lends_workers(&self) -> bool {
        self.queue.summary_workers.locked().is_some()
    }

    /// Ordinary batches compose their changed destinations in the writer.
    /// Fixtures can still exercise recovery of earlier pending marks.
    fn defers_composition(&self) -> bool {
        #[cfg(any(test, feature = "fixture"))]
        {
            self.queue
                .composition_deferred
                .load(std::sync::atomic::Ordering::Relaxed)
        }
        #[cfg(not(any(test, feature = "fixture")))]
        {
            false
        }
    }

    /// Whether the index is filling from empty.
    fn filling(&self) -> bool {
        crate::index::file::IndexStart::recorded(&self.index).is_ok_and(|start| start.is_some())
    }

    /// Whether a session is marked with its composition pending.
    fn composition_pending(&self) -> bool {
        self.index
            .exists("SELECT EXISTS(SELECT 1 FROM compose_pending)", [])
            .unwrap_or(false)
    }

    /// Applies the components composed beside the writer in a transaction
    /// of their own, once no batch is open.
    fn apply_compositions(&mut self) {
        if self.compositions.is_empty() || self.copying.is_some() || !self.index.is_autocommit() {
            return;
        }
        let _doing: crate::activity::ActivityGuard =
            crate::activity::doing("applying composed sessions");
        let composed = std::mem::take(&mut self.compositions);
        let started = std::time::Instant::now();
        let (rows, replies): (Vec<_>, Vec<_>) = composed.into_iter().unzip();
        let result = rows::apply_composed(&mut self.index, rows.into_iter().map(|r| *r).collect());
        match result {
            Ok((applied, messages)) => {
                record::composition_applied(&applied, started.elapsed());
                if applied.iter().any(|&a| a) {
                    self.after_commit(AfterCommit {
                        content: true,
                        derived_from: true,
                        messages,
                        commit_time: started.elapsed(),
                        wrote: record::Wrote::Composition,
                        ..AfterCommit::default()
                    });
                }
                self.copy_index_log();
                for (reply, applied) in replies.into_iter().zip(applied) {
                    // The rows are applied even if the composing worker stopped waiting.
                    reply.send(Ok(applied)).ok();
                }
            }
            Err(error) => {
                crate::log!(error, "writer: applying composed sessions: {error}");
                self.report
                    .errors
                    .push(polylogue_model::Failure::new("composition", &error));
                for reply in replies {
                    // The failure is already in the report. Notify all remaining workers.
                    reply.send(Err(error.for_group_member())).ok();
                }
            }
        }
    }

    fn committed(&mut self, after: AfterCommit) {
        if let Some(followed) = after.followed {
            self.published.publish(followed);
        }
        if after.content {
            self.commits
                .locked()
                .committed(crate::completion::CommittedParts::CONTENT);
        }
        // Readers find the rows this commit added by their keys in what
        // the process holds.
        if let Err(error) = crate::row_keys::take_in_written(&self.index) {
            crate::log!(warning, "writer: reading the rows it added: {error}");
        }
        if after.derived_from || after.content {
            self.search.wake();
        }
        // Marks arise only where composition trails the batches (a writer
        // lent workers); one an earlier run left is composed from the start.
        if after.content && self.queue_lends_workers() && self.composition_pending() {
            self.composer.wake();
        }
        // The summaries of the sessions this commit touched are computed
        // beside the rows, newest activity first, without a caller asking.
        // While the index fills from empty they wait for the fill to end:
        // a long session reaches many batches in no particular order, and
        // folding it after each one rewrites its transcript from an early
        // line every time.
        // Publish the newest committed sessions once so that date-filtered
        // readings work even when an older parse blocks the serving fill.
        let first = after.messages > 0 && std::mem::take(&mut self.first_serving_batch);
        if after.derived_from && (first || !self.filling()) {
            self.summaries
                .request(summary_thread::SummaryWaiter::Nobody);
        }
        self.report.transactions += after.units;
        self.report.batches += after.parse_batches;
        self.report.messages += after.messages;
    }

    /// One step of merging the rows found by their hashes into their key
    /// tables ([`crate::row_keys`]), between two batches.
    fn merge_row_keys(&mut self) -> bool {
        if self.stop.is_cancelled() {
            return false;
        }
        match crate::row_keys::merge_step(&self.index) {
            Ok(under_way) => {
                record::committed(&self.index, std::time::Duration::ZERO, record::Wrote::Other);
                under_way
            }
            Err(error) => {
                crate::log!(warning, "writer: merging hash keys: {error}");
                false
            }
        }
    }

    /// After a copy of the index log: truncates a wholly copied log before
    /// the next write would start it over in place, unless a reader is
    /// still on it; with nothing committed since the copy, only the
    /// truncation is left to do ([`log_copy`]). While the log stays past
    /// its limit ([`crate::archive::IndexLogLimit`]; a reader on an earlier state of
    /// it stopped the copy short, or kept it from being truncated), the
    /// writer goes on holding back the work nobody waits for and copies
    /// again, each copy waiting up to
    /// [`crate::archive::LOG_RESTART_WAIT`] for such readers, so the log
    /// stays under that limit plus one batch and what somebody waits for.
    /// The readers it waits for are the summary folds, search batches and
    /// the composition of one component, which hold their snapshot for
    /// seconds at most and never wait for the writer while they hold it,
    /// and readers' queries. After the
    /// limit's `hold` the writer goes on and says why.
    fn after_log_copy(&mut self, done: log_copy::Copied) {
        if done.busy {
            let since = *self
                .copies_short
                .get_or_insert_with(std::time::Instant::now);
            if since.elapsed() > COPIES_SHORT_LOGGED_AFTER
                && self
                    .copies_short_logged
                    .is_none_or(|at| at.elapsed() > COPIES_SHORT_LOGGED_EVERY)
            {
                crate::log!(
                    info,
                    "writer: a reader on an earlier state of the index log has kept every copy \
                     short of its end for {:.0} s; the log holds {} bytes",
                    since.elapsed().as_secs_f64(),
                    crate::archive::log_bytes(self.page_bytes)
                );
                self.copies_short_logged = Some(std::time::Instant::now());
            }
        } else {
            self.copies_short = None;
        }
        let mut truncated = false;
        if done.whole() && self.index.is_autocommit() && crate::archive::log_bytes(1) == done.log {
            match log_copy::truncate_copied(&self.index, TRUNCATE_WAIT) {
                Ok(true) => truncated = true,
                Ok(false) => record::truncation_refused(),
                Err(error) => crate::log!(warning, "writer: truncating the index log: {error}"),
            }
        }
        let log = crate::archive::log_bytes(self.page_bytes);
        self.copied_bytes = if truncated { 0 } else { log };
        if truncated {
            self.log_hold_spent = false;
        }
        if !truncated
            && !self.log_hold_spent
            && log >= self.log_limit.bytes
            && !self.stop.is_cancelled()
        {
            let since = *self.log_held.get_or_insert_with(std::time::Instant::now);
            if since.elapsed() < self.log_limit.hold {
                if self.log_copier.copy(true) {
                    self.copying = Some(std::time::Instant::now());
                }
                return;
            }
            self.log_hold_spent = true;
            crate::log!(
                warning,
                "writer: the index log holds {log} bytes and a reader kept it from being copied \
                 and truncated for {:.0} s; writing goes on until the log is truncated",
                since.elapsed().as_secs_f64()
            );
        }
        if let Some(since) = self.log_held.take() {
            record::log_held(since.elapsed());
        }
    }

    /// Has the index log copied into the index once it has grown
    /// ([`log_copy`]).
    fn copy_index_log(&mut self) {
        if self.stop.is_cancelled() || self.copying.is_some() {
            return;
        }
        let log = crate::archive::log_bytes(self.page_bytes);
        // A pinned reader may outlast many small commits. Retry after
        // another copy interval of growth, or at the hard limit.
        if log < self.copied_bytes {
            self.copied_bytes = 0;
        }
        let past_limit = log >= self.log_limit.bytes;
        if (log - self.copied_bytes >= self.log_limit.copy_after
            || (past_limit && !self.log_hold_spent))
            && self.log_copier.copy(past_limit)
        {
            self.copying = Some(std::time::Instant::now());
        }
    }

    fn run(&mut self, rx: &Receiver<IndexWriterMessage>) {
        let mut flushes = Vec::new();
        let mut summarize_waits = Vec::new();
        let mut pending_counts = Vec::new();
        let mut counts_cache = Vec::new();
        let mut stage_runs = Vec::new();
        let mut filled = false;
        let mut recomputes = Vec::new();
        let mut agains = Vec::new();
        let mut summary_writes = Vec::new();
        let mut compose_rounds = Vec::new();
        let mut search_writes = Vec::new();
        let mut search_waits = Vec::new();
        let mut coverage = Vec::new();
        let mut live_clock = Vec::new();
        let mut replacements = Vec::new();
        // The logs were truncated since the writer last had work.
        let mut idle_truncated = false;
        // Work nobody waits for, held back while the index log is copied.
        let mut held_back = std::collections::VecDeque::new();
        // A message examined while gathering consecutive replacements.
        let mut next_in_queue = None;
        loop {
            crate::activity::statements::explain_pending(&self.index);
            if self
                .copying
                .is_some_and(|since| since.elapsed() > log_copy::COPY_LIMIT)
            {
                self.copying = None;
            }
            let first = if let Some(first) = next_in_queue.take() {
                first
            } else if self.copying.is_none()
                && let Some(first) = held_back.pop_front()
            {
                first
            } else if self.copying.is_some() {
                // Only the copy's end, or work somebody waits for, is acted on.
                match rx.recv_timeout(BATCH_AGE) {
                    Ok(first) => first,
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                }
            } else if let Some(batch) = &self.batch {
                // An open batch commits once nothing more arrives.
                match rx.recv_timeout(batch.wait()) {
                    Ok(first) => first,
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                        self.commit_batch(record::Ended::Idle);
                        continue;
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                }
            } else if self.archive_behind {
                // Catch up one interval per turn, yielding to queued work.
                match rx.try_recv() {
                    Ok(first) => first,
                    Err(std::sync::mpsc::TryRecvError::Empty) => {
                        self.follow_and_report();
                        continue;
                    }
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => break,
                }
            } else if idle_truncated {
                match rx.recv() {
                    Ok(first) => first,
                    Err(_) => break,
                }
            } else {
                // Idle, the write-ahead logs are truncated once
                // (docs/operations.md, idle and steady-state work).
                match rx.recv_timeout(IDLE_AFTER) {
                    Ok(first) => first,
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                        while self.merge_row_keys() {}
                        idle_truncated = true;
                        self.restart_logs();
                        crate::archive::shrink_memory(&self.index);
                        continue;
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                }
            };
            idle_truncated = false;
            let _busy: crate::timing::TimedStageTimer =
                crate::timing::start_stage(crate::timing::TimedStage::Writer);
            let _doing: crate::activity::ActivityGuard = crate::activity::doing("writing");
            let mut stopping = false;
            // The subscription remembers the commit even if the wake
            // could not enter a full queue. Do not let bulk replay keep
            // a newly stored input invisible until its last parse.
            let mut follow_now = self.follow.try_recv().is_ok();
            let mut parse_end = None;
            let mut group = Vec::new();
            let mut rows = 0;
            let mut bytes = 0;
            let copying = self.copying.is_some();
            let search_waited = self.search.has_waits();
            // The rows this turn may take before the open batch's expected
            // log reaches [`BATCH_LOG_BYTES`]; the first group is taken all
            // the same.
            let turn_rows = if self.log_per_row > 0.0 {
                let batch_rows = self.batch.as_ref().map_or(0, |batch| batch.rows);
                ((BATCH_LOG_BYTES as f64 / self.log_per_row) as usize)
                    .saturating_sub(batch_rows)
                    .min(ROWS_PER_TRANSACTION)
            } else {
                ROWS_PER_TRANSACTION
            };
            let mut copied = None;
            // Nothing more was waiting when the turn's messages were taken.
            let mut drained = false;
            let mut push = |m: IndexWriterMessage,
                            held_back: &mut std::collections::VecDeque<IndexWriterMessage>,
                            group: &mut Vec<capture::ParsedGroup>,
                            rows: &mut usize,
                            bytes: &mut u64| match m {
                ordered @ (IndexWriterMessage::ParsesDrained { .. }
                | IndexWriterMessage::Flush { .. }
                | IndexWriterMessage::Summarize(..)
                | IndexWriterMessage::FinishSearch(..))
                    if copying
                        && held_back.iter().any(|prior| {
                            matches!(
                                prior,
                                IndexWriterMessage::Batch(_) | IndexWriterMessage::ReplaceChain(..)
                            )
                        }) =>
                {
                    held_back.push_back(ordered);
                    false
                }
                IndexWriterMessage::Batch(parsed) if copying && parsed.waits != Waits::Reader => {
                    held_back.push_back(IndexWriterMessage::Batch(parsed));
                    false
                }
                IndexWriterMessage::SummaryWrite(write, false, reply)
                    if copying && !write.is_waited_for() =>
                {
                    let m = IndexWriterMessage::SummaryWrite(write, false, reply);
                    held_back.push_back(m);
                    false
                }
                m @ IndexWriterMessage::SearchSettle(..) if copying && !search_waited => {
                    held_back.push_back(m);
                    false
                }
                IndexWriterMessage::LogCopied(done, time) => {
                    copied = Some((done, time));
                    false
                }
                IndexWriterMessage::Coverage(fact, reply) => {
                    coverage.push((fact, reply));
                    false
                }
                IndexWriterMessage::LiveClock(sessions, reply) => {
                    live_clock.push((sessions, reply));
                    false
                }
                // A chain's replacement waits for the copy of the log like
                // the batches nobody waits for: written meanwhile, it would
                // keep the log from starting over.
                m @ IndexWriterMessage::ReplaceChain(..) if copying => {
                    held_back.push_back(m);
                    false
                }
                IndexWriterMessage::ReplaceChain(input, chain, length, replacement, reply) => {
                    replacements.push((input, chain, length, *replacement, reply));
                    false
                }
                IndexWriterMessage::Stop => {
                    stopping = true;
                    false
                }
                IndexWriterMessage::Follow => {
                    follow_now = true;
                    false
                }
                IndexWriterMessage::ParsesDrained { resumes } => {
                    parse_end = Some(if resumes {
                        record::Ended::Sender
                    } else {
                        record::Ended::NothingComing
                    });
                    false
                }
                IndexWriterMessage::Batch(parsed) => {
                    for b in &parsed.batches {
                        *rows += weight(b);
                        *bytes += input_bytes(b);
                    }
                    group.push(parsed);
                    true
                }
                IndexWriterMessage::Flush {
                    reply,
                    search,
                    archive_report,
                } => {
                    flushes.push((reply, search, archive_report));
                    false
                }

                IndexWriterMessage::Summarize(reply, search) => {
                    summarize_waits.push((reply, search));
                    false
                }
                IndexWriterMessage::FinishSearch(reply) => {
                    search_waits.push(reply);
                    false
                }
                IndexWriterMessage::SummariesPending(reply) => {
                    pending_counts.push(reply);
                    false
                }
                IndexWriterMessage::Counts(counts) => {
                    counts_cache.push(counts);
                    false
                }
                IndexWriterMessage::StageRuns(runs) => {
                    stage_runs.extend(runs);
                    false
                }
                IndexWriterMessage::Filled => {
                    filled = true;
                    false
                }
                IndexWriterMessage::Recompute(budget, reply) => {
                    recomputes.push((budget, reply));
                    false
                }
                IndexWriterMessage::Again(again, reply) => {
                    agains.push((again, reply));
                    false
                }
                IndexWriterMessage::SummaryWrite(write, waited_for, reply) => {
                    summary_writes.push((write, waited_for, reply));
                    false
                }
                IndexWriterMessage::SearchSettle(entries, reply) => {
                    search_writes.push((entries, reply));
                    false
                }
                IndexWriterMessage::ComposeRound(reply) => {
                    // The round must see what this turn commits.
                    compose_rounds.push(reply);
                    false
                }
                // A composed component has released its read snapshot. It
                // can wait for the copy without pinning the log it drains.
                m @ IndexWriterMessage::ComposeWrite(..) if copying => {
                    held_back.push_back(m);
                    false
                }
                IndexWriterMessage::ComposeWrite(component, reply) => {
                    *rows += component.messages.len() + component.events.len() + 1;
                    self.compositions.push((component, reply));
                    true
                }
            };
            let composing = matches!(first, IndexWriterMessage::ComposeWrite(..));
            if push(first, &mut held_back, &mut group, &mut rows, &mut bytes) {
                // Take the rows ready now. The open transaction already
                // combines overlapping work across turns.
                while rows < turn_rows && bytes < BYTES_PER_TRANSACTION {
                    let next = (!copying)
                        .then(|| held_back.pop_front())
                        .flatten()
                        .or_else(|| rx.try_recv().ok());
                    let Some(next) = next else {
                        drained = true;
                        break;
                    };
                    // Adjacent components share a commit and an index log copy.
                    // Keep the next parse or request in its original order.
                    if composing != matches!(next, IndexWriterMessage::ComposeWrite(..)) {
                        next_in_queue = Some(next);
                        break;
                    }
                    if !push(next, &mut held_back, &mut group, &mut rows, &mut bytes) {
                        break;
                    }
                }
            }
            if let Some((done, time)) = copied {
                self.copying = None;
                record::checkpointed(done.frames, time, done.busy);
                self.after_log_copy(done);
            }
            if !group.is_empty() {
                self.write_group(group);
            }
            // A fold reads the unordered step's marks on another connection.
            // Its acknowledgement, like a reader's, needs the outer commit.
            for (mut write, waited_for, reply) in summary_writes.drain(..) {
                let needs_commit = waited_for || write.precedes_folds() || write.is_waited_for();
                let _doing: crate::activity::ActivityGuard =
                    crate::activity::doing("writing session summaries");
                let result = crate::summary::apply(&self.index, &write, &crate::summary::VERSIONS);
                match &result {
                    Ok(applied) => {
                        if !write.precedes_folds() {
                            for (row, applied) in write.session_rows().zip(&applied.accepted) {
                                if *applied {
                                    self.foreground_summaries.remove(&row);
                                }
                            }
                        }
                        if applied.accepted.iter().any(|&applied| applied) {
                            self.after_commit(AfterCommit {
                                content: true,
                                wrote: record::Wrote::Summaries,
                                ..AfterCommit::default()
                            });
                        }
                    }
                    Err(error) => self.after_failed_unit(error, &[]),
                }
                let claims = std::mem::take(&mut write.claims);
                // Counted once the outer transaction holding them commits.
                let finished = match &result {
                    Ok(applied) if write.finishes() => {
                        applied.accepted.iter().filter(|ok| **ok).count() as u64
                    }
                    _ => 0,
                };
                let cache_update = result
                    .as_ref()
                    .ok()
                    .and_then(|applied| applied.end_states(*write));
                let end_states = Arc::clone(&self.summaries.end_states);
                let publish_cache = move |lost: Option<&StoreError>| {
                    if lost.is_none() {
                        record::summaries_finished(finished);
                        if let Some(update) = cache_update {
                            update(&mut end_states.locked());
                        }
                    }
                    drop(claims);
                };
                if result.is_ok()
                    && let Some(batch) = &mut self.batch
                {
                    if needs_commit {
                        batch.waited_for = true;
                        batch.owed.push(Box::new(move |lost| {
                            publish_cache(lost);
                            let result = match lost {
                                Some(error) => Err(error.for_group_member()),
                                None => result,
                            };
                            // The summary is committed or rolled back even if its worker exited.
                            reply.send(result).ok();
                        }));
                        continue;
                    }
                    batch.owed.push(Box::new(publish_cache));
                } else {
                    publish_cache(None);
                }
                // A stopped summary worker no longer needs its answer.
                reply.send(result).ok();
            }
            let search_waited = search_waited
                || !search_waits.is_empty()
                || summarize_waits.iter().any(|(_, search)| search.is_some())
                || flushes.iter().any(|(_, search, _)| search.is_some());
            if search_waited {
                // Earlier settles held back during a log copy must run before
                // settles collected on this turn, keeping each thread's order.
                let mut released = Vec::new();
                let mut i = 0;
                while i < held_back.len() {
                    if matches!(held_back[i], IndexWriterMessage::SearchSettle(..)) {
                        if let Some(IndexWriterMessage::SearchSettle(entries, reply)) =
                            held_back.remove(i)
                        {
                            released.push((entries, reply));
                        }
                    } else {
                        i += 1;
                    }
                }
                if !released.is_empty() {
                    released.append(&mut search_writes);
                    search_writes = released;
                }
            }
            for (entries, reply) in search_writes.drain(..) {
                let _doing: crate::activity::ActivityGuard =
                    crate::activity::doing("settling search entries");
                let result = crate::text_rows::settle_entries(&self.index, &entries);
                // Settled search text is a commit its readers see: status
                // stops saying search text is pending.
                match &result {
                    Ok(applied) if *applied > 0 => {
                        self.after_commit(AfterCommit {
                            content: true,
                            wrote: record::Wrote::SearchSettles,
                            ..AfterCommit::default()
                        });
                    }
                    Ok(_) => {}
                    Err(error) => self.after_failed_unit(error, &[]),
                }
                if search_waited
                    && result.is_ok()
                    && let Some(batch) = &mut self.batch
                {
                    batch.waited_for = true;
                }
                search::answer_settle(result, reply, self.batch.as_mut().map(|b| &mut b.owed));
            }
            // The open batch stays open for more only while it holds
            // catch-up groups and nothing in this turn needs its commit:
            // every message below either waits for committed rows or
            // writes a transaction of its own.
            let waits = follow_now
                || filled
                || !(replacements.is_empty()
                    && agains.is_empty()
                    && recomputes.is_empty()
                    && search_waits.is_empty()
                    && summarize_waits.is_empty()
                    && compose_rounds.is_empty()
                    && coverage.is_empty()
                    && live_clock.is_empty()
                    && flushes.is_empty());
            let ended = self.batch.as_ref().and_then(|batch| {
                use record::Ended;
                if stopping || batch.waited_for {
                    Some(Ended::Reader)
                } else if parse_end.is_some() {
                    parse_end
                } else if waits {
                    Some(Ended::Request)
                } else if !batch.unwaited {
                    Some(Ended::NotHeld)
                } else if batch.continues && drained {
                    Some(Ended::Sender)
                } else if batch.idle() {
                    Some(Ended::Idle)
                } else if batch.full(self.log_per_row) {
                    Some(Ended::Full)
                } else {
                    None
                }
            });
            if let Some(ended) = ended {
                self.commit_batch(ended);
            }
            self.apply_compositions();
            for reply in compose_rounds.drain(..) {
                self.composer.round(reply);
            }
            if follow_now {
                self.follow_and_report();
            }
            if !replacements.is_empty() && !stopping && self.copying.is_none() {
                let mut rows: usize = replacements.iter().map(|(_, _, _, r, _)| r.weight()).sum();
                let mut bytes: u64 = replacements.iter().map(|(_, _, length, _, _)| length).sum();
                let row_limit = if self.log_per_row > 0.0 {
                    BATCH_ROWS.min((BATCH_LOG_BYTES as f64 / self.log_per_row) as usize)
                } else {
                    BATCH_ROWS
                };
                // Only take work already waiting in order. A request or
                // live batch behind these replacements still runs next.
                while rows < row_limit && bytes < BATCH_BYTES {
                    let fits = |message: &IndexWriterMessage| {
                        matches!(message,
                            IndexWriterMessage::ReplaceChain(input, _, length, replacement, _)
                                if rows.saturating_add(replacement.weight()) <= row_limit
                                    && bytes.saturating_add(*length) <= BATCH_BYTES
                                    && !replacements.iter().any(|(queued, ..)| queued.id == input.id))
                    };
                    let next = match held_back.front() {
                        Some(next) if fits(next) => held_back.pop_front(),
                        Some(_) => None,
                        None => rx.try_recv().ok(),
                    };
                    match next {
                        Some(next) if !fits(&next) => {
                            next_in_queue = Some(next);
                            break;
                        }
                        Some(IndexWriterMessage::ReplaceChain(
                            input,
                            chain,
                            length,
                            replacement,
                            reply,
                        )) => {
                            rows += replacement.weight();
                            bytes += length;
                            replacements.push((input, chain, length, *replacement, reply));
                        }
                        Some(_) => unreachable!("only replacements fit in a replacement batch"),
                        None => break,
                    }
                }
            }
            if replacements.len() > 1 {
                // Plan one publication. The first replacement with actual
                // writes starts its transaction, just like an append.
                self.batch = Some(OpenBatch::new(
                    self.published.clone(),
                    self.foreground_summaries.clone(),
                    std::time::Instant::now(),
                ));
            }
            let replaced = !replacements.is_empty();
            for (input, chain, length, replacement, reply) in replacements.drain(..) {
                let _doing: crate::activity::ActivityGuard =
                    crate::activity::doing("replacing a chain's parse");
                let weight = replacement.weight();
                let result = self.replace_chain(input, chain, length, replacement);
                if result.is_ok()
                    && let Some(batch) = &mut self.batch
                    && batch.pending.is_some()
                {
                    batch.rows += weight;
                    batch.bytes += length;
                    batch.owed.push(Box::new(move |lost| {
                        let result = match lost {
                            Some(error) => Err(error.for_group_member()),
                            None => result,
                        };
                        // The deferred response belongs only to the original caller.
                        reply.send(result).ok();
                    }));
                } else {
                    // Losing the caller cannot undo work already applied.
                    reply.send(result).ok();
                }
                if self
                    .batch
                    .as_ref()
                    .is_some_and(|batch| batch.full(self.log_per_row))
                {
                    self.commit_batch(record::Ended::Full);
                }
            }
            if replaced {
                self.commit_batch(record::Ended::Request);
                // Replacement replies, including refusals and no-ops,
                // are now readable by the scheduler.
                self.published.wake();
                self.copy_index_log();
            }
            for (again, reply) in agains.drain(..) {
                // Requeue the work even if the requester disconnected.
                reply.send(self.again(&again)).ok();
            }
            for (budget, reply) in recomputes.drain(..) {
                let _doing: crate::activity::ActivityGuard =
                    crate::activity::doing("recomputing an index group");
                let result = self.recompute_step(budget);
                if let Err(error) = &result {
                    self.after_failed_unit(error, &[]);
                }
                // The unit has already settled independently of the waiter.
                reply.send(result).ok();
            }
            if let Some(counts) = counts_cache.drain(..).next_back()
                && let Err(error) =
                    crate::run_state::record_counts(&self.location.paths.run_state(), &counts)
            {
                crate::log!(warning, "writer: file counts: {error}");
            }
            if !stage_runs.is_empty() {
                let runs = std::mem::take(&mut stage_runs);
                let written = (|| -> Result<()> {
                    let tx = crate::unit::Unit::begin(&self.index)?;
                    capture::write_stage_runs(&tx, &runs)?;
                    tx.commit()
                })();
                if let Err(error) = written {
                    self.after_failed_unit(&error, &[]);
                    crate::log!(warning, "writer: stage runs: {error}");
                }
            }
            if std::mem::take(&mut filled) {
                // The fill's end starts keeping each statement's `apart`,
                // which the fill left unset, and builds any deferred secondary
                // indexes in the same transaction.
                let deferred = std::mem::take(&mut self.deferred_indexes);
                let cleared = (|| -> Result<bool> {
                    let tx = crate::unit::Unit::begin(&self.index)?;
                    let cleared = crate::index::file::clear_start(&tx)?;
                    if cleared {
                        let started = std::time::Instant::now();
                        let apart = session_rows::messages::fill_statements_apart(&tx)?;
                        crate::log!(
                            info,
                            "writer: the filled index marks {apart} statements apart in {:.3} s",
                            started.elapsed().as_secs_f64()
                        );
                    }
                    create_deferred_indexes(&tx, &deferred)?;
                    tx.commit()?;
                    Ok(cleared)
                })();
                match cleared {
                    Ok(true) => {
                        self.commits
                            .locked()
                            .committed(crate::completion::CommittedParts::CONTENT);
                        // Every session marked during the fill folds once now.
                        self.summaries
                            .request(summary_thread::SummaryWaiter::Nobody);
                    }
                    Ok(false) => {}
                    Err(error) => {
                        self.deferred_indexes = deferred;
                        self.after_failed_unit(&error, &[]);
                        crate::log!(warning, "writer: index start: {error}");
                    }
                }
            }
            for reply in pending_counts.drain(..) {
                // The pending count is only for the requesting reader.
                reply
                    .send(
                        self.index
                            .scalar::<i64>(
                                "SELECT (SELECT count(*) FROM summary_pending)
                                                  + (SELECT count(*) FROM compose_pending)",
                                [],
                            )
                            .map(|n| n.max(0) as u64),
                    )
                    .ok();
            }

            for reply in search_waits.drain(..) {
                self.finish_search(reply);
            }
            for (reply, search) in summarize_waits.drain(..) {
                if let Some(search) = search {
                    self.finish_search(search);
                }
                self.request_summary(summary_thread::SummaryWaiter::Summarize(reply));
            }
            for (fact, reply) in coverage.drain(..) {
                // Record the walk even when its caller has disconnected.
                reply.send(self.write_file_walk(*fact)).ok();
            }
            for (sessions, reply) in live_clock.drain(..) {
                // Clock updates survive cancellation of the requesting reader.
                reply.send(self.write_live_clock(&sessions)).ok();
            }
            if !flushes.is_empty()
                && let Err(error) = self.follow_archive_fully()
            {
                self.report.errors.push(polylogue_model::Failure::new(
                    "following the archive",
                    &error,
                ));
            }
            for (reply, search, archive_report) in flushes.drain(..) {
                let mut report = std::mem::take(&mut self.report);
                if let Some(archive_report) = archive_report {
                    merge_report(&mut report, std::mem::take(&mut *archive_report.locked()));
                }
                if let Some(search) = search {
                    self.finish_search(search);
                    self.request_summary(summary_thread::SummaryWaiter::Flush(
                        reply,
                        Box::new(report),
                    ));
                    continue;
                }
                // Only the caller of this flush can receive its report.
                reply.send(Ok(report)).ok();
            }
            if stopping {
                break;
            }
        }
        self.commit_batch(record::Ended::Reader);
        self.log_copier.stop();
        // A summary pass waiting for a write this loop will not apply ends.
        drop(held_back);
        for message in rx.try_iter() {
            drop(message);
        }
        // A composition waiting for its answer ends with the writer.
        self.compositions.clear();
        self.composer.stop();
        self.summaries.stop();
        self.search.stop();
        let closed = self.follow_archive_fully();
        self.published.close();
        if let Err(error) = closed {
            crate::log!(error, "writer: following the archive: {error}");
        }
        let work = record();
        if work.transactions > 0 {
            crate::log!(info, "writer: {}", work.line());
        }
    }

    /// Pin the exact source snapshot used by this unit. The WAL can be
    /// visible before its sync finishes. Wait for the writer's post-sync
    /// notification without holding the snapshot lock or delaying reads.
    fn consult(&self, tx: &Connection, source: &Connection, schema: ArchiveSchema) -> Result<u64> {
        let head = crate::source::commit_number(source, schema)?;
        let required = Position::default().with(schema, head);
        wait_for_commit(&self.archive_commits, &self.follow, &self.stop, required)?;
        crate::archive::commit_identity::advance(tx, source, schema, head)?;
        Ok(head)
    }

    fn follow_and_report(&mut self) {
        if let Err(error) = self.follow_archive() {
            self.report.errors.push(polylogue_model::Failure::new(
                "following the archive",
                &error,
            ));
        }
    }

    /// Apply all previously sent archive commits before answering a flush.
    fn follow_archive_fully(&mut self) -> Result<()> {
        self.follow_archive()?;
        while self.archive_behind {
            self.stop.check()?;
            self.follow_archive()?;
        }
        Ok(())
    }

    /// Takes in, in index transactions of their own, what follows in the
    /// index from archive commits alone: inputs.db commits after the index's
    /// `inputs_commit` (the catch-up order and side files,
    /// [`capture::take_in_inputs`]) and authored.db commits after its
    /// `authored_commit` (alternate text and its search entries). Both
    /// positions advance to the archive's last commits.
    ///
    /// The inputs.db commits are taken in newest first, [`FOLLOW_STEP`]
    /// commits to a transaction, so that from an empty index the newest
    /// inputs are in the catch-up order within seconds and parsed while
    /// older commits are still being taken in. This returns after one step;
    /// the writer comes back while `archive_behind` says commits are left,
    /// and publishes the position once every commit up to it is in.
    fn follow_archive(&mut self) -> Result<()> {
        // Drained before reading the position, so a commit after this point
        // wakes the writer again.
        while self.follow.try_recv().is_ok() {}
        let mut followed = self.archive_commits.position();
        let kept = index_position(&self.index)?;
        let taking = taking_in(&self.index)?;
        if taking.is_none() && kept.inputs >= followed.inputs && kept.authored >= followed.authored
        {
            self.archive_behind = false;
            self.published.publish(followed);
            return Ok(());
        }
        let _doing: crate::activity::ActivityGuard =
            crate::activity::doing("applying archive commits");
        let tx = crate::unit::Unit::begin(&self.index)?;
        // Seals and follow cursors must commit even when the archive write
        // (e.g. a seen mark) has no index projection. Only projection writes
        // advance the content counter and wake content subscribers.
        let mut content = false;
        let mut counter = None;
        // The commits being taken in, newest first: those after
        // `inputs_commit` through `below` are left, those after `below`
        // through `through` are in.
        if taking.is_some() || followed.inputs > kept.inputs {
            followed.inputs = self.consult(&tx, &tx, ArchiveSchema::Inputs)?;
        }
        let (through, below) = taking.unwrap_or((followed.inputs, followed.inputs));
        let mut done = through >= followed.inputs;
        if through > kept.inputs {
            let after = below.saturating_sub(FOLLOW_STEP).max(kept.inputs);
            let before = tx.total_changes();
            capture::take_in_inputs(&tx, after, below, through)?;
            crate::assets::take_in_members(&tx, after, below)?;
            let moved = capture::take_in_revisions(&tx, after, below)?;
            if !moved.is_empty() {
                let number = bump_counter(&tx)?;
                recompute::recompose_inputs(&tx, number, &moved)?;
                counter = Some(number);
            }
            content = tx.total_changes() != before;
            if after > kept.inputs {
                crate::meta_set(&tx, INPUTS_TAKING_IN, format!("{through} {after}"))?;
                done = false;
            } else {
                tx.execute("DELETE FROM meta WHERE key = ?1", [INPUTS_TAKING_IN])?;
                crate::meta_set(&tx, INPUTS_COMMIT, through.to_string())?;
            }
        }
        self.archive_behind = !done;
        if followed.authored > kept.authored {
            followed.authored = self.consult(&tx, &tx, ArchiveSchema::Authored)?;
            let alternates: bool = tx.query_row(
                "SELECT EXISTS(SELECT 1 FROM authored.alternate WHERE commit_number > ?1)",
                [kept.authored as i64],
                |row| row.get(0),
            )?;
            if alternates {
                let before = tx.total_changes();
                crate::alternates::project(&tx)?;
                content |= tx.total_changes() != before;
            }
            crate::meta_set(&tx, AUTHORED_COMMIT, followed.authored.to_string())?;
        }
        if content && counter.is_none() {
            bump_counter(&tx)?;
        }
        tx.commit()?;
        if !done {
            crate::fault::check("index.after_suffix", &self.location.root.to_string_lossy())?;
        }
        self.after_commit(AfterCommit {
            followed: done.then_some(followed),
            // Recomposed sessions wait for their summaries.
            derived_from: counter.is_some(),
            content,
            units: 1,
            wrote: record::Wrote::ArchiveFollowed,
            ..AfterCommit::default()
        });
        Ok(())
    }

    /// Gives the search worker the end of the currently committed queue.
    /// The writer must remain available to apply that worker's batches.
    fn finish_search(&self, reply: SearchReply) {
        let boundary = (|| {
            self.stop.check()?;
            Ok(self.index.prepare_cached(
                "SELECT text_id, role FROM search_pending ORDER BY text_id DESC, role DESC LIMIT 1"
            )?.query_row([], |row| <crate::text_rows::SearchKey>::try_from(row)).optional()?)
        })();
        match boundary {
            Ok(Some(through)) => self.search.finish_through(through, reply),
            Ok(None) => {
                // With no search work, there is nothing to settle after cancellation.
                reply.send(Ok(())).ok();
            }
            Err(error) => {
                // There is no search wait to release if the caller has gone.
                reply.send(Err(error)).ok();
            }
        }
    }

    /// When the writer is idle, starts over every write-ahead log that is
    /// not empty ([`crate::archive::restart_full_log`]); while it works each
    /// thread copies them while it works. A log still in use by a reader is
    /// tried again at the next idle turn.
    fn restart_logs(&mut self) {
        let limit = 0;
        if self.stop.is_cancelled() {
            return;
        }
        let index = &self.index;
        let wait = std::time::Duration::from_millis(100);
        let mut results = vec![crate::archive::restart_full_log(
            index,
            "main",
            &self.files.path,
            limit,
            wait,
        )];
        // The full-text files the writer has attached.
        if crate::search::files::attached(index).unwrap_or(false)
            && let Ok(Some(files)) = crate::search::files::paths(index)
        {
            for (n, path) in files.iter().enumerate() {
                if !self.stop.is_cancelled() {
                    results.push(crate::archive::restart_full_log(
                        index,
                        &crate::search::files::schema(n),
                        path,
                        limit,
                        wait,
                    ));
                }
            }
        }
        // A failed checkpoint loses nothing: the log stays and is copied by
        // a later one.
        for result in results {
            if let Err(error) = result {
                crate::log!(error, "writer: checkpoint: {error}");
            }
        }
    }

    /// Gives each named session a new live change counter.
    fn write_live_clock(&mut self, sessions: &[String]) -> Result<()> {
        if sessions.is_empty() {
            return Ok(());
        }
        let tx = self.index.transaction()?;
        let counter = bump_counter(&tx)?;
        for session in sessions {
            tx.prepare_cached("UPDATE session SET live_commit_number = ?2 WHERE id = ?1")?
                .execute(rusqlite::params![session, counter])?;
        }
        tx.commit()?;
        self.commits
            .locked()
            .committed(crate::completion::CommittedParts::CONTENT);
        self.report.transactions += 1;
        Ok(())
    }

    fn write_file_walk(&mut self, coverage: polylogue_model::capture::FileWalk) -> Result<()> {
        crate::fault::check("write.coverage", &coverage.machine)?;
        coverage
            .validate()
            .map_err(|error| StoreError::Invalid(error.into()))?;
        crate::run_state::record_walk(&self.location.paths.run_state(), &coverage)?;
        self.commits
            .locked()
            .committed(crate::completion::CommittedParts::CONTENT);
        Ok(())
    }

    /// Starts a summary pass on the summary thread, answering `waiting` once
    /// it is done; the writer goes on with other work meanwhile. Here the
    /// writer marks sessions whose derivation version moved. The archive
    /// follower handles alternate text and the search worker handles FTS.
    fn request_summary(&mut self, waiting: summary_thread::SummaryWaiter) {
        let prepared = self
            .until_stopped(|inner| {
                if inner.stop.is_cancelled() {
                    return Err(StoreError::WriterGone);
                }
                inner.follow_archive()?;
                crate::summary::mark_moved_versions(&mut inner.index, &crate::summary::VERSIONS)
            })
            .and_then(|prepared| prepared.ok_or(StoreError::WriterGone));
        match (prepared, waiting) {
            (Ok(()), waiting) => self.summaries.request(waiting),
            (Err(StoreError::WriterGone), summary_thread::SummaryWaiter::Summarize(reply)) => {
                // The writer stopped. The requester may already have stopped too.
                reply.send(Err(StoreError::WriterGone)).ok();
            }
            (Err(e), summary_thread::SummaryWaiter::Summarize(reply)) => {
                // Only the original summary requester consumes this refusal.
                reply
                    .send(Err(StoreError::Failed(polylogue_model::Failure::new(
                        "summary", &e,
                    ))))
                    .ok();
            }
            (Err(e), summary_thread::SummaryWaiter::Flush(reply, mut report)) => {
                report
                    .errors
                    .push(polylogue_model::Failure::new("summary", &e));
                // The report belongs to this flush, whose caller may have cancelled.
                reply.send(Ok(*report)).ok();
            }
            (
                Err(e),
                summary_thread::SummaryWaiter::Nobody | summary_thread::SummaryWaiter::Requested,
            ) => {
                self.report
                    .errors
                    .push(polylogue_model::Failure::new("summary", &e));
            }
        }
    }

    /// Runs `work`, whose statements on the index a stop interrupts: one
    /// index statement or derive transaction over a large archive runs for
    /// minutes. Stopped, its statement and transaction roll back and the
    /// answer is `None`; the work is done again at the next start.
    fn until_stopped<T>(&mut self, work: impl FnOnce(&mut Self) -> Result<T>) -> Result<Option<T>> {
        if self.stop.is_cancelled() {
            return Ok(None);
        }
        let stop = self.stop.clone();
        self.index
            .progress_handler(1_000, Some(move || stop.is_cancelled()))?;
        let result = work(self);
        self.index.progress_handler(0, None::<fn() -> bool>)?;
        match result {
            Ok(value) => Ok(Some(value)),
            Err(StoreError::Stopped) if self.stop.is_cancelled() => Ok(None),
            Err(StoreError::Sqlite(error))
                if self.stop.is_cancelled()
                    && error.sqlite_error_code()
                        == Some(rusqlite::ErrorCode::OperationInterrupted) =>
            {
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    /// Queue neighbours share publication, never commit. Release each
    /// payload before answering its sender or taking the next unit.
    fn write_group(&mut self, group: Vec<capture::ParsedGroup>) {
        let _doing: crate::activity::ActivityGuard = crate::activity::doing("writing parsed rows");
        for mut parsed in group {
            let batches = std::mem::take(&mut parsed.batches);
            let unwaited = parsed.waits != Waits::Reader;
            let continues = parsed.waits == Waits::Sender;
            #[cfg(any(test, feature = "fixture"))]
            let atomic = parsed.atomic;
            #[cfg(any(test, feature = "fixture"))]
            let inputs: Vec<_> = if matches!(&parsed.reply, capture::Reply::Nobody) {
                batches.iter().map(|b| b.source.input.id.clone()).collect()
            } else {
                Vec::new()
            };
            let mut answer = Vec::with_capacity(batches.len());
            if parsed.atomic || batches.len() == 1 {
                self.write(&batches, &parsed, &mut answer);
                drop(batches);
            } else {
                for batch in batches {
                    self.write(std::slice::from_ref(&batch), &parsed, &mut answer);
                }
            }
            if let Some(open) = &mut self.batch {
                open.unwaited |= unwaited;
                open.waited_for |= !unwaited;
                open.continues |= continues;
                open.written = std::time::Instant::now();
            }
            match parsed.reply {
                capture::Reply::Parse { checkpoint, reply } => {
                    let result = answer.pop().expect("one parse unit");
                    let receipt = self
                        .batch
                        .as_ref()
                        .map(|open| open.publisher.receipt.clone());
                    let answer = result.map(|parse| checkpoint.accepted(parse, receipt));
                    if continues
                        && let Ok(next) = &answer
                        && next
                            .receipt()
                            .is_some_and(|receipt| receipt.outcome().is_none())
                        && let Some(open) = &mut self.batch
                    {
                        // The export cursor must be synced before the next delivery.
                        let progress = self.published.clone();
                        open.owed.push(Box::new(move |lost| {
                            // A lost parser will restart from the committed checkpoint.
                            reply
                                .send(match lost {
                                    Some(error) => Err(error.for_group_member()),
                                    None => answer,
                                })
                                .ok();
                            progress.wake();
                        }));
                    } else {
                        // Live appends request an immediate commit, but
                        // their workers only need the accepted checkpoint.
                        // Publish progress below even when the parser has gone away.
                        reply.send(answer).ok();
                        self.published.wake();
                    }
                }
                #[cfg(any(test, feature = "fixture"))]
                capture::Reply::Stored {
                    stored,
                    positions,
                    reply,
                } => {
                    let owed: Owed = Box::new(move |lost| {
                        // Preserve individual refusals. If an atomic unit
                        // loses the batch, stored_answer fails it as a whole.
                        if let Some(error) = lost {
                            for result in &mut answer {
                                if result.is_ok() {
                                    *result = Err(error.for_group_member());
                                }
                            }
                        }
                        // The fixture caller may have exited before this batch committed.
                        reply
                            .send(capture::stored_answer(stored, &positions, answer, atomic))
                            .ok();
                    });
                    match &mut self.batch {
                        Some(open) if !unwaited || continues => open.owed.push(owed),
                        _ => owed(None),
                    }
                }
                #[cfg(any(test, feature = "fixture"))]
                capture::Reply::Nobody => {
                    for (input, answer) in inputs.iter().zip(answer) {
                        match answer {
                            Err(StoreError::Stopped) | Ok(_) => {}
                            Err(error) => self.report.errors.push(polylogue_model::Failure::new(
                                format_args!("input {input}"),
                                &error,
                            )),
                        }
                    }
                }
            }
        }
    }

    /// Accept one atomic unit. Earlier groups already have their result
    /// or an answer waiting on the publisher. Only independent members of
    /// this same reply can still need a rollback reported here.
    fn write(
        &mut self,
        batches: &[ParsedBatch],
        parsed: &capture::ParsedGroup,
        answers: &mut Vec<Result<Option<ParseCommitted>>>,
    ) {
        let start = answers.len();
        self.lost_batch = None;
        let replay = parsed.replay && batches.iter().all(cancellable_catch_up);
        let mut write = |writer: &mut Self| {
            writer.write_uninterrupted(
                batches,
                parsed.waits != Waits::Reader,
                parsed.checkpoint(),
                answers,
            )
        };
        let result = if replay {
            self.until_stopped(write)
                .and_then(|done| done.ok_or(StoreError::Stopped))
        } else {
            write(self)
        };
        match result {
            Ok(()) => {
                if let Some(open) = &mut self.batch {
                    open.cancellable &= replay;
                }
            }
            Err(error) => {
                answers.truncate(start);
                if let Some(refused) = self.lost_batch.take() {
                    for answer in answers.iter_mut().filter(|answer| answer.is_ok()) {
                        *answer = Err(if refused {
                            error.beside_failed_unit()
                        } else {
                            error.for_group_member()
                        });
                    }
                }
                answers.extend((1..batches.len()).map(|_| Err(error.for_group_member())));
                answers.insert(start, Err(error));
            }
        }
    }

    fn write_uninterrupted(
        &mut self,
        batches: &[ParsedBatch],
        unwaited: bool,
        checkpoint: Option<&ParseCheckpoint>,
        answers: &mut Vec<Result<Option<ParseCommitted>>>,
    ) -> Result<()> {
        let mut chains = Vec::with_capacity(batches.len());
        for b in batches {
            if crate::container_members::container_of(&b.source).is_some() {
                return Err(StoreError::Invalid(
                    "a container member is stored with its container's group".into(),
                ));
            }
            crate::fault::check("write.input", &b.source.input.id)?;
            if !matches!(b.source.change, Change::Reparse { .. })
                || b.source.new_blob.is_some()
                || b.source.observation.is_some()
            {
                return Err(StoreError::internal(
                    "the index writer takes parsed rows of bytes the archive has committed",
                ));
            }
            if let (Some(checkpoint), Change::Reparse { chain }) = (checkpoint, &b.source.change) {
                for step in &b.parts {
                    checkpoint.check(
                        self,
                        &b.source.input,
                        *chain,
                        b.source.length,
                        &step.parse_version,
                    )?;
                }
            }
            chains.push(stored_parse_chain(&self.archive_reads, &b.source)?);
        }
        let steps = batches
            .iter()
            .zip(&chains)
            .flat_map(|(b, chain)| b.parts.iter().map(move |step| (b, *chain, step)));
        let mut has_step = false;
        let mut all_applied = true;
        for (b, chain, step) in steps {
            has_step = true;
            if !self.export_applied(&b.source.input.id, chain, b.source.length, step)? {
                all_applied = false;
                break;
            }
        }
        if has_step && all_applied {
            if let Some(checkpoint) = checkpoint {
                checkpoint.check_state(&self.index)?;
                checkpoint.check_source(&self.archive_reads)?;
            }
            answers.extend(batches.iter().map(|_| Ok(None)));
            return Ok(());
        }
        let inputs: Vec<&str> = batches.iter().map(|b| b.source.input.id.as_str()).collect();
        let settling = Settling::of(batches.iter().map(|b| (b, unwaited)));
        let preflight = |tx: &Connection, archive: &Connection| {
            for (b, chain) in batches.iter().zip(&chains) {
                if let Some(checkpoint) = checkpoint {
                    checkpoint.check_source(archive)?;
                    checkpoint.check_state(tx)?;
                }
                rows::preflight(tx, &b.source, *chain, rows::AppendMode::Step, &b.parts)?;
            }
            Ok(())
        };
        let messages = self.commit_parse_rows(
            &inputs,
            None,
            settling,
            preflight,
            |tx, archive, changes, touched| {
                for (b, chain) in batches.iter().zip(&chains) {
                    if let Some(checkpoint) = checkpoint {
                        checkpoint.check_source(archive)?;
                        // An earlier member of this same unit can
                        // have replaced the checkpoint since preflight.
                        checkpoint.check_state(tx)?;
                    }
                    changes.observed(activity_time(tx, archive, &b.source.input.id)?);
                    let mut report = None;
                    for p in &b.parts {
                        let source_commit = crate::source::parse_commit(
                            archive,
                            &b.source.input.id,
                            *chain,
                            p.parsed_upto,
                        )?;
                        let state = rows::write_append(
                            tx,
                            &b.source,
                            p,
                            rows::AppendWrite {
                                chain: *chain,
                                source_commit: &source_commit,
                                inputs: archive,
                                mode: rows::AppendMode::Step,
                                changes,
                            },
                            touched,
                        )?;
                        report = Some(ParseCommitted::of(
                            &state,
                            report.map_or(0, |r: ParseCommitted| r.messages)
                                + p.rows.messages.len() as u64,
                        ));
                    }
                    if let (Some(checkpoint), Some(report)) = (checkpoint, &mut report) {
                        report.incarnation = checkpoint.stamp(tx)?;
                    }
                    answers.push(Ok(report));
                }
                Ok(())
            },
        )?;
        let batch = self
            .batch
            .as_mut()
            .expect("admitted parse has an open batch");
        for accepted in batches {
            batch.rows += weight(accepted);
            batch.bytes += input_bytes(accepted);
        }
        batch.after.parse_batches += batches.len() as u64;
        batch.after.messages += messages;
        Ok(())
    }

    /// Whether `step` is an export delivery the index has already applied
    /// ([`crate::wire_shapes::check_part`]). A unit of such steps needs no write.
    fn export_applied(
        &self,
        input: &str,
        chain: i64,
        length: u64,
        step: &PreparedPart,
    ) -> Result<bool> {
        Ok(step.delivery.is_some()
            && crate::wire_shapes::check_part(&self.index, input, chain, length, step)?.is_none())
    }

    /// Writes parse rows in one index transaction: `write` puts the steps'
    /// rows into their chains' parse rows (given the attached archive and the
    /// transaction's change record). Returns this unit's own message writes.
    /// Shared reductions are counted at the outer commit. `reparsed` names the input of a chain replacement.
    fn commit_parse_rows(
        &mut self,
        inputs: &[&str],
        reparsed: Option<&str>,
        settling: Settling,
        preflight: impl FnOnce(&Connection, &Connection) -> Result<()>,
        write: impl FnOnce(
            &Connection,
            &Connection,
            &crate::change_summary::ChangeSummary,
            &mut parses::ChangedNames,
        ) -> Result<()>,
    ) -> Result<u64> {
        if inputs.iter().any(|&input| self.isolated.remove(input))
            && self
                .batch
                .as_ref()
                .is_some_and(|batch| batch.pending.is_some())
        {
            self.commit_batch(record::Ended::Request);
        }
        match self.write_parse_rows(inputs, reparsed, settling, preflight, write) {
            Ok((messages, commit_time)) => {
                self.after_commit(AfterCommit {
                    content: true,
                    derived_from: true,
                    units: 1,
                    commit_time,
                    ..AfterCommit::default()
                });
                Ok(messages)
            }
            Err(error) => {
                self.after_failed_unit(&error, inputs);
                Err(error)
            }
        }
    }

    /// Writes one unit and returns its message row changes and commit time.
    /// `preflight` reads the index and the archive before the unit changes
    /// a row: the races it refuses leave an open batch whole.
    fn write_parse_rows(
        &mut self,
        inputs: &[&str],
        reparsed: Option<&str>,
        settling: Settling,
        preflight: impl FnOnce(&Connection, &Connection) -> Result<()>,
        write: impl FnOnce(
            &Connection,
            &Connection,
            &crate::change_summary::ChangeSummary,
            &mut parses::ChangedNames,
        ) -> Result<()>,
    ) -> Result<(u64, std::time::Duration)> {
        let scope = self.location.scope_token().ok();
        let mut meter = record::WorkMeter::parse(&self.index);
        let started = std::time::Instant::now();
        let tx = crate::unit::Unit::begin(&self.index)?;
        crate::fault::check("write.catch_up_rows", "")?;
        // The next unit in this batch may already depend on a newer commit.
        // Keep the source pinned only for this unit, even on rollback.
        let archive = self.archive_reads.unchecked_transaction()?;
        preflight(&tx, &archive)?;
        self.consult(&tx, &archive, ArchiveSchema::Inputs)?;
        let previous = crate::read::completeness::parsing_commit(&tx)?;
        let counter = bump_counter(&tx)?;
        let mut unit = rows::Pending {
            names: parses::ChangedNames {
                counter,
                prepared: session_rows::PreparedValues::with_limit(
                    self.location.memory_budget().prepared_bytes(),
                ),
                ..Default::default()
            },
            settling,
            ..Default::default()
        };
        write(&tx, &archive, &unit.changes, &mut unit.names)?;
        crate::fault::check(
            "write.unit_rows",
            inputs.first().copied().unwrap_or_default(),
        )?;
        archive.commit()?;
        unit.finish_chains(&tx)?;
        crate::fault::check("write.index_commit", "")?;
        if let Some(input) = reparsed {
            crate::fault::check("reparse.commit", input)?;
        }
        let parsed = scope.map(|scope| crate::read::completeness::ParsedInputs {
            scope,
            before: previous,
            through: counter,
            inputs: inputs.iter().map(|&input| input.to_owned()).collect(),
        });
        let commit_time = if reparsed.is_none() || self.batch.is_some() {
            tx.release_into_batch()?;
            let batch = self.batch.get_or_insert_with(|| {
                OpenBatch::new(
                    self.published.clone(),
                    self.foreground_summaries.clone(),
                    started,
                )
            });
            if let Some(pending) = &mut batch.pending {
                pending.merge(unit);
            } else {
                batch.pending = Some(unit);
            }
            batch.parsed.extend(parsed);
            std::time::Duration::ZERO
        } else {
            meter.composing();
            let foreground = unit.finish(
                &tx,
                &mut meter.messages,
                &self.foreground_summaries,
                self.defers_composition(),
            )?;
            meter.composed();
            let started = std::time::Instant::now();
            self.files
                .counts
                .commit_parsing(parsed.as_slice(), || tx.commit())?;
            self.foreground_summaries.extend(foreground);
            started.elapsed()
        };
        Ok((meter.messages.written_messages, commit_time))
    }
}

/// The sessions a transaction's chains state, split by whether a caller
/// waits for the rows and whether the parse reached its end
/// ([`crate::summary::settle`]).
#[derive(Default)]
pub(super) struct Settling {
    settled: BTreeSet<String>,
    waiting: BTreeSet<String>,
    background: BTreeSet<String>,
}

impl Settling {
    fn of<'a>(batches: impl Iterator<Item = (&'a ParsedBatch, bool)>) -> Self {
        let mut settling = Self::default();
        for (b, unwaited) in batches {
            let complete = b
                .parts
                .last()
                .is_none_or(|step| step.at_end || step.failure.is_some());
            let into = if unwaited {
                &mut settling.background
            } else if complete {
                &mut settling.settled
            } else {
                &mut settling.waiting
            };
            for step in &b.parts {
                into.extend(step.rows.sessions.iter().map(|s| s.id.to_string()));
                into.extend(
                    step.rows
                        .messages
                        .iter()
                        .map(|(row, _)| row.session().to_string()),
                );
                into.extend(
                    step.rows
                        .events
                        .iter()
                        .filter_map(|(row, _)| row.session.as_ref())
                        .map(ToString::to_string),
                );
            }
        }
        settling
    }
}

/// What one batch's parse committed, for the caller that sent it: how far
/// the chain is parsed now and whether its parse failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseCommitted {
    incarnation: Option<(i64, bool)>,
    pub parsed_length: u64,
    pub state: ParsedState,
    /// The messages the batch's steps stated.
    pub messages: u64,
}

/// Whether a chain's parse stands or failed at its parsed length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParsedState {
    Parsed,
    Failed,
}

impl ParseCommitted {
    fn of(state: &polylogue_model::chain::ChainState, messages: u64) -> Self {
        use polylogue_model::chain::ChainState;
        Self {
            incarnation: None,
            parsed_length: state.parsed_to(),
            state: match state {
                ChainState::Failed { .. } => ParsedState::Failed,
                _ => ParsedState::Parsed,
            },
            messages,
        }
    }
}

#[cfg(any(test, feature = "fixture"))]
/// What the writer acknowledges for one batch of a stored group: where its
/// bytes are stored and, for a batch with parsed rows, what its parse
/// committed.
#[derive(Debug, Clone)]
pub struct Committed {
    pub stored: crate::staging::StoredInput,
    pub parse: Option<ParseCommitted>,
}

/// The activity time of an input, by which its sessions' summaries are
/// ordered: its `catch_up_order` time, or, before catch-up has taken in its
/// observation, the newest file time or reading time inputs.db records.
fn activity_time(index: &Connection, inputs: &Connection, input: &str) -> Result<Option<i64>> {
    let followed: Option<i64> = index
        .prepare_cached("SELECT observed_at FROM catch_up_order WHERE input = ?1")?
        .query_row([input], |row| row.get(0))
        .optional()?
        .flatten();
    if followed.is_some() {
        return Ok(followed);
    }
    // Read outside the index transaction ([`rows::AppendWrite::inputs`]).
    Ok(inputs
        .prepare_cached(&format!(
            "SELECT max({}) FROM inputs.observation WHERE input = ?1",
            capture::ACTIVITY_AT
        ))?
        .query_row([input], |row| row.get(0))?)
}

/// The input bytes a batch was parsed from (or stored, when unparsed).
fn input_bytes(b: &ParsedBatch) -> u64 {
    match (b.parts.first(), b.parts.last()) {
        (Some(first), Some(last)) => last.parsed_upto.saturating_sub(first.start),
        _ => b.source.new_blob.as_ref().map_or(0, |p| p.size),
    }
}

fn weight(b: &ParsedBatch) -> usize {
    1 + b.parts.iter().map(part_weight).sum::<usize>()
}

fn part_weight(part: &PreparedPart) -> usize {
    part.rows.messages.len()
        + part.rows.documents.len()
        + part.rows.events.len()
        + part.rows.links.len()
        + part.rows.copies.len()
}

#[cfg(test)]
mod tests;

/// Whether a batch only parses bytes stored before: no new bytes and no
/// new observation, so its rows can be made again from stored bytes.
#[cfg(any(test, feature = "fixture"))]
fn caught_up_input(batch: &Batch) -> bool {
    matches!(batch.change, Change::Reparse { .. })
        && batch.new_blob.is_none()
        && batch.observation.is_none()
}

/// Whether a stop may drop the batch's rows. Every batch the index writer
/// takes parses stored bytes ([`IndexWriterThread::write_uninterrupted`] refuses any
/// other); failure records still commit so a stop never erases their
/// diagnosis.
fn cancellable_catch_up(batch: &ParsedBatch) -> bool {
    batch.parts.iter().all(|step| step.failure.is_none())
}

/// How many inputs.db commits one step of following the archive takes in.
/// One under test, so every test archive is followed in several steps.
const FOLLOW_STEP: u64 = if cfg!(test) { 1 } else { 10_000 };

/// The index's meta key holding, while inputs.db commits are taken in
/// newest first, `"<through> <below>"`: the commits after `inputs_commit`
/// through `below` are left, those after `below` through `through` are in.
const INPUTS_TAKING_IN: &str = "inputs_taking_in";

/// The commits being taken in newest first, `(through, below)`
/// ([`INPUTS_TAKING_IN`]).
pub(crate) fn taking_in(index: &Connection) -> Result<Option<(u64, u64)>> {
    let Some(value) = crate::meta_get(index, INPUTS_TAKING_IN)? else {
        return Ok(None);
    };
    value
        .split_once(' ')
        .and_then(|(through, below)| Some((through.parse().ok()?, below.parse().ok()?)))
        .map(Some)
        .ok_or_else(|| StoreError::stored_data("the inputs being taken in are not two numbers"))
}

/// How long the writer waits without work before it truncates its logs.
pub(super) const IDLE_AFTER: std::time::Duration = std::time::Duration::from_secs(5);

/// Adds `other`'s figures to `report`.
fn merge_report(report: &mut WriteReport, other: WriteReport) {
    report.batches += other.batches;
    report.messages += other.messages;
    report.transactions += other.transactions;
    report.segment_syncs += other.segment_syncs;
    report.segment_bytes_written += other.segment_bytes_written;
    report.blobs_appended += other.blobs_appended;
    report.blobs_deduplicated += other.blobs_deduplicated;
    report.archive_write.add(other.archive_write);
    report.errors.extend(other.errors);
}
