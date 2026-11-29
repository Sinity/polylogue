//! The index writer. It runs on its own thread, owns the only writing
//! connection to `index.db`, and writes what is parsed from stored bytes in
//! large transactions: sessions, messages and their versions, blocks, search
//! entries, tool calls, events and links, together with the parse position
//! they cover. It never writes `archive.db`, which it reads attached
//! read-only.
//!
//! The index follows the archive: it receives only parses of bytes the
//! archive has already committed. Captured bytes are put
//! ([`crate::bytes`]) and their rows committed by the archive writer
//! ([`crate::archive::writer`]) before their parsed rows reach this writer
//! ([`WriterSender::store_group`] does both in order). A crash between the
//! two leaves the index behind its bytes; each chain stays due from the
//! state the index stored, and a step planned from any other state is
//! refused (`rows/state.rs`). What follows from
//! archive commits alone (chain progress of stored chains, alternate text)
//! is applied here from what the archive writer hands over with each commit,
//! up to the position kept in the index's `meta` as `archive_position`.

use crate::ConnExt as _;
use crate::OptionExt as _;
pub use crate::archive::writer::HistorySlot;
#[cfg(any(test, feature = "fixture"))]
pub use crate::archive::writer::{DispatchPause, DispatchPhase};
pub use crate::archive::writer::{ParentLifetime, Queued, UserSubmission};
use crate::archive::{Archive, bump_counter, open_runtime_writer};
use crate::blobs::{Change, FileFacts, NewBlob};
use crate::{Result, StoreError};
use polylogue_model::{
    BlobHash, Block, ErrorReason, Event, Json, Link, Message, Output, RecordCounts, Session,
    SessionId, Timestamp, ToolAction, ToolOutcome,
};
use rusqlite::{Connection, OptionalExtension, Transaction, TransactionBehavior, params};
use std::collections::HashMap;
use std::sync::mpsc::{Receiver, SyncSender, TryRecvError, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

mod assets;
mod attachments;
mod batch;
mod capture;
pub(crate) mod chain;
mod compose;
mod derive_thread;
mod hook_fields;
pub(crate) mod identity;
mod index_connection;
pub(crate) use readings::{read_message, shown_message};
pub(crate) mod readings;
pub(crate) mod rows;
mod search;
pub(crate) mod shown;
pub use chain::Replacement;

use crate::archive::writer::Position;
use crate::archive::writer::captured::stored_reading_chain;
use crate::encoding::{PreparedDocument, PreparedMessage, block_text, unpack_block};
use crate::index::file::{ARCHIVE_POSITION, Rebuilding, index_generation, index_position};
pub use batch::{
    ArchiveWriteWork, Batch, DatabaseLog, ImportMember, InContainer, InFlight, InputKey,
    Observation, ParsePart, WriteReport,
};
use search::*;

enum Msg {
    Assets(
        Box<crate::export_items::ExportItems>,
        SyncSender<Result<()>>,
    ),
    Coverage(
        Box<polylogue_model::capture::Coverage>,
        SyncSender<Result<()>>,
    ),
    /// Sessions whose live state changed with the clock alone: each gets a
    /// new change counter, so the change feed carries the transition.
    LiveClock(Vec<String>, SyncSender<Result<()>>),
    /// Close the index connection, install the rebuild that is ready and
    /// open the installed index ([`crate::index::rebuild`]).
    Install(SyncSender<Result<()>>),
    ReplaceChain(
        InputKey,
        i64,
        u64,
        Box<Replacement>,
        SyncSender<Result<u64>>,
    ),
    Stop,
    /// The archive committed: what follows from it in the index is applied.
    Wake,
    /// Parsed rows of stored bytes, answered once committed when a caller
    /// waits for them.
    Batch(capture::Parsed),
    Flush(SyncSender<Result<WriteReport>>, Option<SearchReply>),
    /// Run a summary pass over the sessions marked due; answered with the
    /// number of sessions summarized.
    Derive(SyncSender<Result<u64>>, Option<SearchReply>),
    FinishSearch(SearchReply),
    /// Start a summary pass without waiting for it; a caller that asks is
    /// answered whether summaries were behind.
    DeriveInBackground(Option<SyncSender<Result<bool>>>),
    /// One wave of derived values from the derive thread, answered with
    /// which sessions it applied.
    DeriveWrite(
        String,
        Box<crate::summary::Write>,
        SyncSender<Result<Vec<bool>>>,
    ),
    /// One batch of full-text entries from the search thread, answered with
    /// the number written.
    SearchWrite(
        String,
        Box<crate::text_rows::SearchEntries>,
        SyncSender<Result<u64>>,
    ),
}

/// The two writers of an archive and its byte home. Dropping it stops the
/// archive writer after the writes already accepted, then the index writer
/// after the batches already sent.
pub struct Writer {
    sender: WriterSender,
    archive: Option<crate::archive::writer::ArchiveWriter>,
    handle: Option<JoinHandle<()>>,
}

/// Orders new work against shutdown. Once the stop message is queued,
/// every remaining sender refuses new work rather than acknowledging a
/// message that the receiver will never process.
#[derive(Clone)]
struct WriterQueue {
    bulk: Arc<Mutex<Option<SyncSender<Msg>>>>,
    /// A second sender into the queue that only wakes the writer to follow
    /// the archive. Its lock is held only for one `try_send`, never while a
    /// sender waits for room.
    wake: Arc<Mutex<Option<SyncSender<Msg>>>>,
    location: Archive,
    commits: crate::completion::CommitEvents,
    /// The archive writer and the byte home the parsed rows' bytes go to first.
    archive: crate::archive::writer::ArchiveSender,
    bytes: Arc<dyn crate::bytes::Bytes>,
    /// The archive position the index has taken in, for [`WriterSender::followed`].
    published: Arc<Published>,
}

/// The open writer's index generation, how far it has followed the archive,
/// and whether the writer has ended.
#[derive(Default)]
struct Published {
    state: Mutex<Publication>,
    changed: std::sync::Condvar,
}

#[derive(Default)]
struct Publication {
    generation: Option<String>,
    position: u64,
    closed: bool,
}

impl Published {
    fn publish(&self, position: Position) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.position = position.0;
        self.changed.notify_all();
    }

    fn replace(&self, generation: Option<String>, position: Position) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.generation = generation;
        state.position = position.0;
        self.changed.notify_all();
    }

    fn is_generation(&self, generation: &str) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .generation
            .as_deref()
            == Some(generation)
    }

    fn close(&self) {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).closed = true;
        self.changed.notify_all();
    }
}

impl WriterQueue {
    fn send(&self, message: Msg) -> std::result::Result<(), ()> {
        let counted = matches!(&message, Msg::Batch(..));
        if counted {
            crate::timing::queue(crate::timing::Queue::Writer, 1);
        }
        let result = (|| {
            self.bulk
                .lock()
                .map_err(|_| ())?
                .as_ref()
                .ok_or(())?
                .send(message)
                .map_err(|_| ())
        })();
        if result.is_err() && counted {
            crate::timing::queue(crate::timing::Queue::Writer, -1);
        }
        result
    }

    fn ask<T>(&self, message: impl FnOnce(SyncSender<Result<T>>) -> Msg) -> Result<T> {
        let (reply, wait) = sync_channel(1);
        self.send(message(reply))
            .map_err(|_| StoreError::WriterGone)?;
        wait.recv().map_err(|_| StoreError::WriterGone)?
    }

    fn stop(&self) {
        if let Ok(mut wake) = self.wake.lock() {
            wake.take();
        }
        if let Ok(mut accepting) = self.bulk.lock()
            && let Some(sender) = accepting.take()
        {
            let _ = sender.send(Msg::Stop);
        }
    }
}

/// Rows written per transaction before committing; a transaction also
/// commits whenever no batch is waiting.
const ROWS_PER_TRANSACTION: usize = 50_000;

/// Groups waiting for the writer before senders block. A batch's bytes stay
/// counted against the parse pool's limit until its transaction commits
/// ([`InFlight`]), so that limit bounds their memory, not this depth. The
/// writer commits every group waiting at the start of its turn together,
/// up to [`ROWS_PER_TRANSACTION`] and [`BYTES_PER_TRANSACTION`]; with four
/// waiting at most, a pass over many small files committed some twenty
/// files per transaction, each transaction rewriting a page of every index
/// it touched.
const QUEUE: usize = 256;

/// Input bytes a transaction covers before committing. A batch's bytes
/// stay counted against the parse pool's limit until its transaction
/// commits ([`InFlight`]); committing well before that limit lets the pool
/// keep parsing while the writer commits, instead of the two alternating.
const BYTES_PER_TRANSACTION: u64 = 128 << 20;

/// The writer thread's name; its busy time is read from its activity.
pub(crate) const WRITER_THREAD: &str = "polylogue-writer";

/// The writer's index connection: `index.db` with the archive attached
/// read-only, or none while no index this build reads is installed. A
/// rebuild writes its own file ([`crate::index::rebuild`]).
fn open_index_writer(archive: &Archive) -> Result<index_connection::IndexConnection> {
    if !archive.index_files()?.serves() {
        return Ok(index_connection::IndexConnection::Absent(archive.clone()));
    }
    let cache_mib = archive.memory_budget().writer_cache_mib();
    let index = match archive.index_build.take_prepared_index() {
        Some(index) => {
            crate::archive::writer_settings(&index, cache_mib)?;
            index
        }
        None => open_runtime_writer(
            &crate::index::file::Paths::of(&archive.root).index,
            cache_mib,
        )?,
    };
    let uri = format!("file:{}?mode=ro", archive.archive_db().display());
    index.execute("ATTACH DATABASE ?1 AS a", [uri])?;
    crate::source::views(&index)?;
    Ok(index_connection::IndexConnection::Open(index))
}

impl Writer {
    /// Starts the writers of `archive`, which the caller has locked, with
    /// its segment log as the byte home.
    pub fn start(archive: &Archive) -> Result<Self> {
        Self::start_with(archive, Arc::new(crate::bytes::Segments::start(archive)?))
    }

    /// Starts the archive writer and the index writer of `archive` with
    /// `bytes` as its byte home. While no index this build reads is
    /// installed, the index writer has none and refuses index writes with
    /// `index_building`; a rebuild writes its own file
    /// ([`crate::index::rebuild`]).
    pub fn start_with(archive: &Archive, bytes: Arc<dyn crate::bytes::Bytes>) -> Result<Self> {
        let index = open_index_writer(archive)?;
        let serves = matches!(index, index_connection::IndexConnection::Open(_));
        let installed = archive.root.join("index.db");
        let commits = crate::completion::CommitEvents::default();
        let archive_writer =
            crate::archive::writer::ArchiveWriter::start(archive, commits.clone())?;
        let archive_reads = crate::archive::open_read(&archive.archive_db())?;
        let (tx, rx) = sync_channel::<Msg>(QUEUE);
        let stop = archive.stop().clone();
        let queue = WriterQueue {
            wake: Arc::new(Mutex::new(Some(tx.clone()))),
            bulk: Arc::new(Mutex::new(Some(tx))),
            location: archive.clone(),
            commits: commits.clone(),
            archive: archive_writer.sender(),
            bytes,
            published: Arc::default(),
        };
        let follow = {
            let wake = queue.wake.clone();
            commits.subscribe_with_wake(
                crate::completion::Committed {
                    content: true,
                    authored: true,
                    query_records: false,
                },
                move || {
                    if let Ok(wake) = wake.lock()
                        && let Some(wake) = wake.as_ref()
                    {
                        let _ = wake.try_send(Msg::Wake);
                    }
                },
            )
        };
        if let Ok(conn) = index.get() {
            queue
                .published
                .replace(Some(index_generation(conn)?), index_position(conn)?);
        }
        let mut inner = Inner {
            follow,
            published: Arc::clone(&queue.published),
            stop: stop.clone(),
            commits: commits.clone(),
            followed: archive_writer.sender(),
            archive: archive_reads,
            index,
            census: crate::read::completeness::CensusCache::for_archive(&archive.root),
            report: WriteReport::default(),
            // Both read the installed index, once there is one.
            search: Search::start(
                installed.clone(),
                queue.clone(),
                serves,
                stop.child(),
                archive.memory_budget().search_cache_mib(),
            )?,
            derive: derive_thread::DeriveThread::start(
                installed,
                queue.clone(),
                stop.child(),
                archive.memory_budget().search_cache_mib(),
            )?,
            location: archive.clone(),
        };

        let handle = polylogue_model::spawn_named(WRITER_THREAD, move || inner.run(&rx))?;
        Ok(Self {
            sender: WriterSender(queue),
            archive: Some(archive_writer),
            handle: Some(handle),
        })
    }

    /// A cheap handle the parse pool's threads send through.
    pub fn sender(&self) -> WriterSender {
        self.sender.clone()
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
        }
        self.sender.0.stop();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        self.sender.0.bytes.close();
    }
}

/// A clonable sender into the writer, for worker threads.
#[derive(Clone)]
pub struct WriterSender(WriterQueue);

impl WriterSender {
    /// The archive writer: user writes, restorations and the groups the
    /// archive commits.
    pub fn archive(&self) -> &crate::archive::writer::ArchiveSender {
        &self.0.archive
    }

    /// The byte home captured bytes are put into.
    pub fn bytes(&self) -> &Arc<dyn crate::bytes::Bytes> {
        &self.0.bytes
    }

    /// The archive position the index has taken in: everything the index
    /// keeps of archive rows committed at or before it (alternate text and
    /// its search entries, chain progress) is in the index.
    pub fn followed_position(&self) -> crate::archive::writer::Position {
        crate::archive::writer::Position(
            self.0
                .published
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .position,
        )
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
        let published = &self.0.published;
        let stop = self.0.location.stop().clone();
        let wake = |published: Arc<Published>| {
            move || {
                let _state = published.state.lock();
                published.changed.notify_all();
            }
        };
        let _stopped = stop.on_cancel(wake(Arc::clone(published)));
        let _cancelled =
            limit.map(|limit| limit.cancellation.on_cancel(wake(Arc::clone(published))));
        let mut state = published.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if state.position >= position.0 {
                return Ok(());
            }
            if let Some(limit) = limit {
                limit.check()?;
            }
            stop.check()?;
            if state.closed {
                return Err(StoreError::WriterGone);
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
        self.0.commits.subscribe()
    }

    /// Changes to content or authored state, which status and scope display.
    pub fn content_and_authored_commits(&self) -> crate::completion::CommitSubscription {
        self.0
            .commits
            .subscribe_to_changes(crate::completion::Committed {
                query_records: false,
                ..crate::completion::Committed::EVERY
            })
    }

    /// Commits changing content or authored state since the writer started; see
    /// [`crate::completion::CommitEvents::made`].
    pub fn commits_made(&self) -> u64 {
        self.0.commits.made()
    }

    /// Subscribe before the caller's first index read; the callback only
    /// queues a wake in its existing inbox.
    pub fn completion_commits_with_wake(
        &self,
        interests: crate::completion::Committed,
        wake: impl Fn() + Send + Sync + 'static,
    ) -> crate::completion::CommitSubscription {
        self.0.commits.subscribe_with_wake(interests, wake)
    }

    /// Stops the index writer's use of its index for the install of a
    /// ready rebuild, installs it and starts it again on the new
    /// `index.db`. The next commit event retries a failed rename or reopen.
    pub fn install(&self) -> Result<()> {
        self.0.ask(Msg::Install)
    }

    /// Queues a chain's replacement; `reply` answers once it committed.
    pub(crate) fn send_chain(
        &self,
        input: InputKey,
        chain: i64,
        length: u64,
        mut reading: Replacement,
        reply: SyncSender<Result<u64>>,
    ) -> Result<()> {
        reading.finish()?;
        reading.check(&input.id, chain)?;
        // Bytes the reading decoded (inline images) are stored first: the
        // index receives parses of stored bytes only.
        if !reading.decoded.is_empty() {
            for result in self.store_group(std::mem::take(&mut reading.decoded))? {
                result?;
            }
        }
        if self
            .0
            .send(Msg::ReplaceChain(
                input,
                chain,
                length,
                Box::new(reading),
                reply,
            ))
            .is_err()
        {
            return Err(StoreError::WriterGone);
        }
        Ok(())
    }

    /// Accepts one completed discovery walk; it is visible once its index
    /// transaction commits.
    pub fn coverage(&self, coverage: polylogue_model::capture::Coverage) -> Result<()> {
        self.0.ask(|reply| Msg::Coverage(Box::new(coverage), reply))
    }

    /// Puts sessions whose live state changed with the clock alone on the change feed.
    pub fn live_clock(&self, sessions: Vec<String>) -> Result<()> {
        self.0.ask(|reply| Msg::LiveClock(sessions, reply))
    }

    /// Derives changed sessions and settles full-text work queued by the
    /// time the writer starts the derivation.
    pub fn derive(&self) -> Result<u64> {
        let (search, wait) = sync_channel(1);
        let derived = self.0.ask(|reply| Msg::Derive(reply, Some(search)))?;
        wait.recv().map_err(|_| StoreError::WriterGone)??;
        Ok(derived)
    }

    /// Derives changed sessions while full-text upkeep continues independently.
    pub fn derive_summaries(&self) -> Result<u64> {
        self.0.ask(|reply| Msg::Derive(reply, None))
    }

    /// Settles full-text work queued when this request reaches the writer.
    pub fn finish_search(&self) -> Result<()> {
        self.0.ask(Msg::FinishSearch)
    }

    /// Continue pending derivations without waiting for their computation.
    /// Returns whether derived values remain pending at this queue boundary.
    /// This does not finalize a first build; [`Self::derive`] owns that boundary.
    pub fn derive_in_background(&self) -> Result<bool> {
        self.0.ask(|reply| Msg::DeriveInBackground(Some(reply)))
    }

    /// Fold summaries already marked due by committed readings while
    /// parsing and full-text indexing continue on their own workers.
    pub fn derive_committed_summaries(&self) -> Result<()> {
        self.0
            .send(Msg::DeriveInBackground(None))
            .map_err(|_| StoreError::WriterGone)
    }

    /// Installs export associations derived from committed source observations.
    pub fn import_assets(&self, staged: crate::export_items::ExportItems) -> Result<()> {
        self.0.ask(|reply| Msg::Assets(Box::new(staged), reply))
    }

    /// Waits until earlier batches are committed and their memory charges
    /// are released, then returns what was written since the previous flush.
    /// Outside a first build what it reports is also derived and searchable;
    /// a first build derives and indexes once, when it ends.
    pub fn flush(&self) -> Result<WriteReport> {
        let (search, wait) = sync_channel(1);
        let mut report = self.flush_at(Some(search))?;
        if let Err(error) = wait
            .recv()
            .map_err(|_| StoreError::WriterGone)
            .and_then(|result| result)
        {
            report
                .errors
                .push(polylogue_model::Failure::new("search", &error));
        }
        Ok(report)
    }

    /// Commits queued rows; the engine derives once its round is complete.
    pub fn flush_rows(&self) -> Result<WriteReport> {
        self.flush_at(None)
    }

    /// The archive's queued groups commit first, so a report covers every
    /// write handed over before the flush.
    fn flush_at(&self, search: Option<SearchReply>) -> Result<WriteReport> {
        self.0.archive.flush()?;
        self.0.ask(|reply| Msg::Flush(reply, search))
    }
}

struct Inner {
    /// Ends a derive pass or a first build's ending early.
    stop: crate::cancellation::Cancellation,
    commits: crate::completion::CommitEvents,
    /// Hands over what archive commits changed, and their reports.
    followed: crate::archive::writer::ArchiveSender,
    /// Wakes this writer once after archive commits, until it is drained.
    follow: crate::completion::CommitSubscription,
    published: Arc<Published>,
    /// `archive.db`, read only.
    archive: Connection,
    index: index_connection::IndexConnection,
    census: Arc<crate::read::completeness::CensusCache>,
    report: WriteReport,
    /// The search thread ([`search_thread`]): woken after each commit, and
    /// allowed to write once the index is out of a first build.
    search: Search,
    /// Runs derive passes, sending their values here to be applied.
    derive: derive_thread::DeriveThread,
    location: Archive,
}

impl Inner {
    /// Whether the writer has an installed index to write.
    fn serves(&self) -> bool {
        matches!(self.index, index_connection::IndexConnection::Open(_))
    }

    fn run(&mut self, rx: &Receiver<Msg>) {
        let _worker = crate::timing::worker();
        let mut flushes = Vec::new();
        let mut derives = Vec::new();
        let mut background_derives = Vec::new();
        let mut derive_writes = Vec::new();
        let mut search_writes = Vec::new();
        let mut search_fences = Vec::new();
        let mut assets = Vec::new();
        let mut coverage = Vec::new();
        let mut live_clock = Vec::new();
        let mut replacements = Vec::new();
        let mut installs = Vec::new();
        // An archive commit woke the writer and what it handed over may not
        // be applied yet.
        let mut following = false;
        // The logs were truncated since the writer last had work.
        let mut idle_truncated = false;
        loop {
            let first = if following {
                // What archive commits hand over goes into the next batch's
                // transaction when one follows at once, as it does after a
                // capture; otherwise it is applied in a transaction of its own.
                match rx.recv_timeout(FOLLOW_AFTER) {
                    Ok(first) => first,
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                        following = false;
                        if let Err(error) = self.follow_archive() {
                            self.report.errors.push(polylogue_model::Failure::new(
                                "following the archive",
                                &error,
                            ));
                        }
                        continue;
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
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
                        idle_truncated = true;
                        self.restart_full_logs(0);
                        continue;
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                }
            };
            idle_truncated = false;
            let _busy = crate::timing::start_stage(crate::timing::Stage::Writer);
            let _doing = crate::activity::doing("writing");
            self.retry_lost_index();
            let mut stopping = false;
            let mut group = Vec::new();
            let mut rows = 0;
            let mut bytes = 0;
            let mut push = |m: Msg,
                            group: &mut Vec<capture::Parsed>,
                            rows: &mut usize,
                            bytes: &mut u64| match m {
                Msg::Assets(staged, reply) => {
                    assets.push((staged, reply));
                    false
                }
                Msg::Coverage(fact, reply) => {
                    coverage.push((fact, reply));
                    false
                }
                Msg::LiveClock(sessions, reply) => {
                    live_clock.push((sessions, reply));
                    false
                }
                Msg::ReplaceChain(input, chain, length, reading, reply) => {
                    replacements.push((input, chain, length, *reading, reply));
                    false
                }
                Msg::Install(reply) => {
                    installs.push(reply);
                    false
                }
                Msg::Stop => {
                    stopping = true;
                    false
                }
                Msg::Wake => {
                    following = true;
                    false
                }
                Msg::Batch(parsed) => {
                    crate::timing::queue(crate::timing::Queue::Writer, -1);
                    for b in &parsed.batches {
                        *rows += weight(b);
                        *bytes += input_bytes(b);
                    }
                    group.push(parsed);
                    true
                }
                Msg::Flush(reply, search) => {
                    flushes.push((reply, search));
                    false
                }

                Msg::Derive(reply, search) => {
                    derives.push((reply, search));
                    false
                }
                Msg::FinishSearch(reply) => {
                    search_fences.push(reply);
                    false
                }
                Msg::DeriveInBackground(reply) => {
                    background_derives.push(reply);
                    false
                }
                Msg::DeriveWrite(generation, write, reply) => {
                    derive_writes.push((generation, write, reply));
                    false
                }
                Msg::SearchWrite(generation, entries, reply) => {
                    search_writes.push((generation, entries, reply));
                    false
                }
            };
            if push(first, &mut group, &mut rows, &mut bytes) {
                while rows < ROWS_PER_TRANSACTION && bytes < BYTES_PER_TRANSACTION {
                    match rx.try_recv() {
                        Ok(m) => {
                            if !push(m, &mut group, &mut rows, &mut bytes) {
                                break;
                            }
                        }
                        Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
                    }
                }
            }
            if !group.is_empty() {
                crate::timing::time(crate::timing::Stage::Rows, || self.write_group(group));
            }
            for (generation, write, reply) in derive_writes.drain(..) {
                // Computed from the installed index: with none, nothing of
                // it is applied and its sessions stay due.
                if !self.serves() || !self.published.is_generation(&generation) {
                    let _ = reply.send(Ok(vec![false; write.len()]));
                    continue;
                }
                let _doing = crate::activity::doing("writing session summaries");
                let result = self
                    .index
                    .get()
                    .and_then(|index| crate::summary::apply(index, &write));
                if result.is_ok() {
                    self.commits
                        .committed(crate::completion::Committed::CONTENT);
                }
                let _ = reply.send(result);
            }
            for (generation, entries, reply) in search_writes.drain(..) {
                if !self.published.is_generation(&generation) {
                    let _ = reply.send(Ok(0));
                    continue;
                }
                let _doing = crate::activity::doing("writing search entries");
                let result = self
                    .index
                    .get()
                    .and_then(|index| crate::text_rows::apply_entries(index, &entries));
                // Settled search text is a commit its readers see: status
                // stops saying search text is pending.
                if matches!(result, Ok(applied) if applied > 0) {
                    self.commits
                        .committed(crate::completion::Committed::CONTENT);
                }
                let _ = reply.send(result);
            }
            for (input, chain, length, reading, reply) in replacements.drain(..) {
                let _doing = crate::activity::doing("replacing a chain reading");
                let _ = reply.send(crate::timing::time(crate::timing::Stage::Rows, || {
                    self.replace_chain(input, chain, length, reading)
                }));
            }
            for reply in installs.drain(..) {
                let _doing = crate::activity::doing("installing the rebuilt index");
                let _ = reply.send(self.install_build());
            }

            for reply in search_fences.drain(..) {
                self.finish_search(reply);
            }
            for (reply, search) in derives.drain(..) {
                if let Some(search) = search {
                    self.finish_search(search);
                }
                // With no installed index there are no rows to derive from.
                if !self.serves() {
                    let _ = reply.send(Ok(0));
                } else {
                    self.request_derive(derive_thread::Waiting::Derive(reply));
                }
            }
            for (staged, reply) in assets.drain(..) {
                let changes =
                    |inner: &Self| inner.index.get().map_or(0, |index| index.total_changes());
                let before = changes(self);
                let result = self.install_assets(*staged);
                if result.is_ok() && changes(self) != before {
                    self.commits
                        .committed(crate::completion::Committed::CONTENT);
                }
                let _ = reply.send(result);
            }
            for reply in background_derives.drain(..) {
                let pending = self
                    .index
                    .get()
                    .and_then(crate::summary::caught_up)
                    .map(|current| !current);
                let requested = pending.as_ref().is_ok_and(|pending| *pending);
                // A caller with no new reading must not wait for an unrelated
                // computation, including the work preparing that computation.
                match reply {
                    Some(reply) => {
                        let _ = reply.send(pending);
                    }
                    None => {
                        if let Err(error) = pending {
                            self.report
                                .errors
                                .push(polylogue_model::Failure::new("derive", &error));
                        }
                    }
                }
                if requested && self.serves() {
                    self.request_derive(derive_thread::Waiting::Nobody);
                }
            }
            for (fact, reply) in coverage.drain(..) {
                let _ = reply.send(self.write_coverage(*fact));
            }
            for (sessions, reply) in live_clock.drain(..) {
                let _ = reply.send(self.write_live_clock(&sessions));
            }
            if !flushes.is_empty() {
                following = false;
                if let Err(error) = self.follow_archive() {
                    self.report.errors.push(polylogue_model::Failure::new(
                        "following the archive",
                        &error,
                    ));
                }
            }
            for (reply, search) in flushes.drain(..) {
                let mut report = std::mem::take(&mut self.report);
                merge_report(&mut report, self.followed.take_report());
                if let Some(search) = search {
                    self.finish_search(search);
                    if self.serves() {
                        self.request_derive(derive_thread::Waiting::Flush(reply, Box::new(report)));
                        continue;
                    }
                }
                let _ = reply.send(Ok(report));
            }
            self.restart_full_logs(crate::archive::WAL_AUTOCHECKPOINT);

            if stopping {
                break;
            }
        }
        // A derive pass waiting for a write this loop will not apply ends.
        for message in rx.try_iter() {
            drop(message);
        }
        self.derive.stop();
        self.search.stop();
        let closed = self.follow_archive();
        self.published.close();
        if let Err(error) = closed {
            crate::log!(error, "writer: following the archive: {error}");
        }
    }

    /// Applies, in an index transaction of its own, the text of alternates
    /// committed after the index's `archive_position`, which it advances to
    /// the archive's last commit.
    fn follow_archive(&mut self) -> Result<()> {
        // Drained before reading the position, so a commit after this point
        // wakes the writer again.
        while self.follow.try_recv().is_ok() {}
        // With no installed index, a rebuild takes in the archive up to its
        // position, and the installed rebuild follows it from there.
        if matches!(self.index, index_connection::IndexConnection::Absent(_)) {
            return Ok(());
        }
        let followed = self.followed.committed_position();
        let position = followed.0.to_string();
        let kept = crate::meta_get(self.index.get()?, ARCHIVE_POSITION)?;
        if kept.as_deref() == Some(position.as_str()) {
            self.published.publish(followed);
            return Ok(());
        }
        let _doing = crate::activity::doing("applying archive commits");
        let after: i64 = kept.and_then(|kept| kept.parse().ok()).unwrap_or(-1);
        let tx = self
            .index
            .get_mut()?
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let before = tx.total_changes();
        let alternates: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM source_alternate WHERE commit_seq > ?1)",
            [after],
            |row| row.get(0),
        )?;
        if alternates {
            crate::alternates::project(&tx, None)?;
        }
        let changed = tx.total_changes() != before;
        if changed {
            bump_counter(&tx)?;
        }
        crate::meta_set(&tx, ARCHIVE_POSITION, &position)?;
        tx.commit()?;
        self.published.publish(followed);
        if changed {
            self.commits
                .committed(crate::completion::Committed::CONTENT);
            self.report.transactions += 1;
        }
        Ok(())
    }

    /// Gives the search worker the end of the currently committed queue.
    /// The writer must remain available to apply that worker's batches.
    fn finish_search(&self, reply: SearchReply) {
        let boundary = (|| {
            self.stop.check()?;
            if !self.serves() {
                return Ok(None);
            }
            let index = self.index.get()?;
            let through = index.prepare_cached(
                "SELECT text_id, fts_table FROM search_pending ORDER BY text_id DESC, fts_table DESC LIMIT 1"
            )?.query_row([], |row| <crate::text_rows::SearchKey>::try_from(row)).optional()?;
            through
                .map(|key| Ok((index_generation(index)?, key)))
                .transpose()
        })();
        match boundary {
            Ok(Some((generation, through))) => {
                self.search.finish_through(generation, through, reply)
            }
            Ok(None) => {
                let _ = reply.send(Ok(()));
            }
            Err(error) => {
                let _ = reply.send(Err(error));
            }
        }
    }

    /// Between transactions, starts over a write-ahead log grown past `limit`
    /// pages ([`crate::archive::restart_full_log`]); idle, any log that is
    /// not empty (`limit` 0). A log still in use by a reader is tried again
    /// after the next transaction.
    fn restart_full_logs(&mut self, limit: i64) {
        if self.stop.is_cancelled() {
            return;
        }
        // Without an index connection there is no log of its to restart.
        let Ok(index) = self.index.get() else {
            return;
        };
        let wait = std::time::Duration::from_millis(100);
        let mut results = vec![crate::archive::restart_full_log(
            index,
            "main",
            &crate::index::file::Paths::of(&self.location.root).index,
            limit,
            wait,
        )];
        // The full-text files the writer has attached, once a build is installed.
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
        let tx = self.index.get_mut()?.transaction()?;
        let counter = bump_counter(&tx)?;
        for session in sessions {
            tx.prepare_cached("UPDATE session SET live_changed = ?2 WHERE id = ?1")?
                .execute(rusqlite::params![session, counter])?;
        }
        crate::write_lock::commit(tx)?;
        self.commits
            .committed(crate::completion::Committed::CONTENT);
        self.report.transactions += 1;
        Ok(())
    }

    fn write_coverage(&mut self, coverage: polylogue_model::capture::Coverage) -> Result<()> {
        crate::fault::check("write.coverage", &coverage.machine)?;
        coverage
            .validate()
            .map_err(|error| StoreError::Invalid(error.into()))?;
        let tx = self.index.get_mut()?.transaction()?;
        bump_counter(&tx)?;
        crate::coverage::apply(&tx, &coverage)?;
        crate::write_lock::commit(tx)?;
        self.commits
            .committed(crate::completion::Committed::CONTENT);
        self.report.transactions += 1;
        Ok(())
    }

    /// Starts a derive pass on the derive thread, answering `waiting` once
    /// it is done; the writer goes on with other work meanwhile. Here the
    /// writer marks sessions whose derivation version moved. The archive
    /// follower handles alternate text and the search worker handles FTS.
    fn request_derive(&mut self, waiting: derive_thread::Waiting) {
        let prepared = self
            .until_stopped(|inner| {
                if inner.stop.is_cancelled() {
                    return Err(StoreError::WriterGone);
                }
                inner.follow_archive()?;
                crate::summary::mark_moved_versions(inner.index.get_mut()?)
            })
            .and_then(|prepared| prepared.ok_or(StoreError::WriterGone));
        match (prepared, waiting) {
            (Ok(()), waiting) => self.derive.request(waiting),
            (Err(StoreError::WriterGone), derive_thread::Waiting::Derive(reply)) => {
                let _ = reply.send(Err(StoreError::WriterGone));
            }
            (Err(e), derive_thread::Waiting::Derive(reply)) => {
                let _ = reply.send(Err(StoreError::Failed(polylogue_model::Failure::new(
                    "derive", &e,
                ))));
            }
            (Err(e), derive_thread::Waiting::Flush(reply, mut report)) => {
                report
                    .errors
                    .push(polylogue_model::Failure::new("derive", &e));
                let _ = reply.send(Ok(*report));
            }
            (Err(e), derive_thread::Waiting::Session(question)) => {
                question.answer(Err(StoreError::Failed(polylogue_model::Failure::new(
                    "derive", &e,
                ))));
            }
            (Err(e), derive_thread::Waiting::Nobody) => {
                self.report
                    .errors
                    .push(polylogue_model::Failure::new("derive", &e));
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
            .get()?
            .progress_handler(1_000, Some(move || stop.is_cancelled()))?;
        let result = work(self);
        // An install or restart replaced the connection, or left none.
        if let Ok(index) = self.index.get() {
            index.progress_handler(0, None::<fn() -> bool>)?;
        }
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

    /// Closes the writer's connection to the index being replaced, if any,
    /// installs the ready rebuild and opens the installed `index.db`.
    /// Connection-level state (the attached register and its views) is set
    /// up again on the new connection. After rename an error leaves the
    /// installed generation in place, and the next retry reopens it.
    fn install_build(&mut self) -> Result<()> {
        if self.serves() && matches!(self.location.index_files()?.rebuilding, Rebuilding::No) {
            return Ok(());
        }
        let synced = std::time::Instant::now();
        let installed = (|| {
            crate::archive::index_build::install(&self.location, || self.index.close())?;
            let index = open_index_writer(&self.location)?;
            let conn = index.get()?;
            let generation = index_generation(conn)?;
            let position = index_position(conn)?;
            self.location.index_build.writer_reopened(conn)?;
            self.index = index;
            self.published.replace(Some(generation), position);
            Ok(())
        })();
        crate::timing::add(crate::timing::Stage::Sync, synced.elapsed());
        match &installed {
            Ok(()) => {
                self.search.ready();
                self.commits
                    .committed(crate::completion::Committed::CONTENT);
            }
            Err(error) => {
                if !self.serves()
                    && self
                        .location
                        .index_files()
                        .is_ok_and(|files| matches!(files.rebuilding, Rebuilding::No))
                {
                    self.published.replace(None, Position(0));
                }
                self.report_install_failure(error);
            }
        }
        installed
    }

    /// Reports a failed validation, rename or reopen. Before a candidate
    /// passes validation the writer still has its incumbent open.
    fn report_install_failure(&mut self, error: &StoreError) {
        let subject = "installing the rebuilt index";
        let failure = polylogue_model::Failure::new(subject, error);
        if self.location.index_build.install_failed(failure.clone()) {
            crate::log!(error, "writer: {subject}: {error}");
        }
        if !self.serves() {
            self.index = index_connection::IndexConnection::Lost(failure);
        }
    }

    /// Tries again the step that left the writer without an index
    /// connection.
    fn retry_lost_index(&mut self) {
        if self.location.index_build.retry_install() {
            let _ = self.install_build();
        }
    }

    /// Writes a group in one transaction per database. If it fails, each
    /// batch is retried alone, so one bad batch costs only itself.
    fn write_group(&mut self, group: Vec<capture::Parsed>) {
        let _doing = crate::activity::doing("writing parsed rows");
        if group.iter().any(|parsed| parsed.batches.is_empty())
            && let Err(error) = self.follow_archive()
        {
            self.report.errors.push(polylogue_model::Failure::new(
                "following the archive",
                &error,
            ));
        }
        let batches = || group.iter().flat_map(|parsed| &parsed.batches);
        let replay = group.iter().all(|parsed| parsed.replay) && batches().any(cancellable_replay);
        let together = batches().count() > 1 && self.write(batches(), replay).is_ok();
        let mut answers: Vec<Vec<Result<()>>> = Vec::with_capacity(group.len());
        for parsed in &group {
            if parsed.batches.is_empty() {
                answers.push(Vec::new());
            } else if together {
                answers.push(parsed.batches.iter().map(|_| Ok(())).collect());
            } else if parsed.atomic || parsed.batches.len() == 1 {
                let replay = parsed.replay && parsed.batches.iter().all(cancellable_replay);
                let answer = self.write(parsed.batches.iter(), replay);
                answers.push(match answer {
                    Ok(()) => parsed.batches.iter().map(|_| Ok(())).collect(),
                    Err(error) => {
                        let mut answer: Vec<Result<()>> = (1..parsed.batches.len())
                            .map(|_| Err(error.for_group_member()))
                            .collect();
                        answer.insert(0, Err(error));
                        answer
                    }
                });
            } else {
                let answer = parsed
                    .batches
                    .iter()
                    .map(|b| self.write(std::iter::once(b), parsed.replay && cancellable_replay(b)))
                    .collect();
                answers.push(answer);
            }
        }
        for (parsed, answer) in group.into_iter().zip(answers) {
            let capture::Parsed {
                batches,
                atomic,
                reply,
                ..
            } = parsed;
            let inputs: Vec<String> = batches.iter().map(|b| b.input.id.clone()).collect();
            // A reply also observes the release of the batches' memory
            // charges, not only their committed rows.
            drop(batches);
            match reply {
                capture::Reply::Stored {
                    stored,
                    positions,
                    reply,
                } => {
                    let _ = reply.send(capture::stored_answer(stored, &positions, answer, atomic));
                }
                capture::Reply::Nobody => {
                    for (input, answer) in inputs.iter().zip(answer) {
                        match answer {
                            Err(StoreError::Stopped) | Ok(()) => {}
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

    fn write<'a>(
        &mut self,
        batches: impl Iterator<Item = &'a Batch> + Clone,
        replay: bool,
    ) -> Result<()> {
        if replay {
            self.until_stopped(|inner| inner.write_uninterrupted(batches))?
                .ok_or(StoreError::Stopped)
        } else {
            self.write_uninterrupted(batches)
        }
    }

    fn write_uninterrupted<'a>(
        &mut self,
        batches: impl Iterator<Item = &'a Batch> + Clone,
    ) -> Result<()> {
        let mut chains = Vec::new();
        for b in batches.clone() {
            if crate::container_members::container_of(b).is_some() {
                return Err(StoreError::Invalid(
                    "a container member is stored with its container's group".into(),
                ));
            }
            crate::fault::check("write.input", &b.input.id)?;
            if !matches!(b.change, Change::Reparse { .. })
                || b.new_blob.is_some()
                || b.observation.is_some()
            {
                return Err(StoreError::internal(
                    "the index writer takes parsed rows of bytes the archive has committed",
                ));
            }
            chains.push(stored_reading_chain(&self.archive, b)?);
        }
        let indexed = batches.collect::<Vec<_>>();
        let steps = indexed
            .iter()
            .zip(&chains)
            .flat_map(|(b, chain)| b.parse.iter().map(move |step| (b, *chain, step)));
        let mut has_step = false;
        let mut all_applied = true;
        for (b, chain, step) in steps {
            has_step = true;
            if !self.export_applied(&b.input.id, chain, b.length, step)? {
                all_applied = false;
                break;
            }
        }
        if has_step && all_applied {
            return Ok(());
        }
        let inputs: Vec<&str> = indexed.iter().map(|b| b.input.id.as_str()).collect();
        let messages = self.commit_parse_rows(&inputs, None, |tx, _, changes, touched| {
            for (b, chain) in indexed.iter().zip(&chains) {
                for p in &b.parse {
                    let source_commit = crate::source::Source::reading_commit(
                        tx,
                        &b.input.id,
                        *chain,
                        p.parsed_upto,
                    )?;
                    rows::write_step(
                        tx,
                        b,
                        p,
                        rows::StepWrite {
                            chain: *chain,
                            source_commit: &source_commit,
                            replacement: false,
                            changes,
                        },
                        touched,
                    )?;
                }
            }
            Ok(())
        })?;
        self.report.batches += indexed.len() as u64;
        self.report.messages += messages;
        Ok(())
    }

    /// Whether `step` is an export delivery the index has already applied
    /// ([`crate::wire_shapes::admit_export`]): a group of such steps changes
    /// nothing and opens no transaction.
    fn export_applied(
        &self,
        input: &str,
        chain: i64,
        length: u64,
        step: &ParsePart,
    ) -> Result<bool> {
        Ok(step.delivery.is_some()
            && !crate::wire_shapes::admit_export(self.index.get()?, input, chain, length, step)?)
    }

    /// Writes parse rows in one index transaction: `write` puts the steps'
    /// rows into their chains' parse rows (given the attached archive and the
    /// transaction's change record); then the shown rows of what they state
    /// are composed and their sessions marked due. Returns the messages
    /// composed. `reparsed` names the input of a chain replacement.
    fn commit_parse_rows(
        &mut self,
        inputs: &[&str],
        reparsed: Option<&str>,
        write: impl FnOnce(
            &Transaction<'_>,
            &Connection,
            &crate::change_summary::ChangeSummary,
            &mut readings::Touched,
        ) -> Result<()>,
    ) -> Result<u64> {
        let scope = self.location.scope_token().ok();
        let archive = &self.archive;
        let tx = self
            .index
            .get_mut()?
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        crate::fault::check("write.replay_rows", "")?;
        let previous = crate::read::completeness::parsing_commit(&tx)?;
        let counter = bump_counter(&tx)?;
        let changes = crate::change_summary::ChangeSummary::start(&tx)?;
        let mut touched = readings::Touched::default();
        write(&tx, archive, &changes, &mut touched)?;
        let messages = rows::finish(&tx, touched, &changes, counter)?;
        crate::fault::check("write.index_commit", "")?;
        if let Some(input) = reparsed {
            crate::fault::check("reparse.commit", input)?;
        }
        crate::timing::time(crate::timing::Stage::Commit, || tx.commit())?;
        if let Some(scope) = scope {
            self.census
                .parsing_committed(scope, previous, counter, inputs.iter().copied());
        }
        self.commits
            .committed(crate::completion::Committed::CONTENT);
        self.search.wake();
        self.report.transactions += 1;
        Ok(messages)
    }
}

/// The input bytes a batch was parsed from (or stored, when unparsed).
fn input_bytes(b: &Batch) -> u64 {
    match (b.parse.first(), b.parse.last()) {
        (Some(first), Some(last)) => last.parsed_upto.saturating_sub(first.start),
        _ => b.new_blob.as_ref().map_or(0, |p| p.size),
    }
}

fn weight(b: &Batch) -> usize {
    1 + b
        .parse
        .iter()
        .map(|p| {
            p.output.messages.len()
                + p.output.documents.len()
                + p.output.events.len()
                + p.output.links.len()
                + p.output.prefix_copies.len()
                + p.output.prefix_members.len()
        })
        .sum::<usize>()
}

#[cfg(test)]
mod tests;

/// Whether a batch only parses bytes stored before: no new bytes and no
/// new observation, so its rows can be made again from stored bytes.
fn replayed_input(batch: &Batch) -> bool {
    matches!(batch.change, Change::Reparse { .. })
        && batch.new_blob.is_none()
        && batch.observation.is_none()
}

/// Whether a stop may drop the batch's rows. Every batch the index writer
/// takes parses stored bytes ([`Inner::write_uninterrupted`] refuses any
/// other); failure records still commit so a stop never erases their
/// diagnosis.
fn cancellable_replay(batch: &Batch) -> bool {
    batch.parse.iter().all(|step| step.failure.is_none())
}

/// Packs each step's rows and settles its attachment references on the
/// sending thread, before the writer takes the batches: references name only
/// bytes the archive holds (`writer/attachments.rs`).
fn prepare_batches(location: &Archive, batches: &mut [&mut Batch]) -> Result<()> {
    if batches.iter().all(|batch| batch.parse.is_empty()) {
        return Ok(());
    }
    for batch in batches.iter_mut() {
        for step in &mut batch.parse {
            step.prepare();
            step.check_events(&batch.input.id)?;
        }
    }
    let archive = crate::archive::open_read(&location.archive_db())?;
    let pending: HashMap<_, _> = batches
        .iter()
        .flat_map(|batch| batch.new_blob.iter().chain(&batch.blobs))
        .map(|blob| (blob.hash, blob.size))
        .collect();
    for batch in batches.iter_mut() {
        attachments::normalize(batch, &archive, &pending)?;
    }
    Ok(())
}

/// How long what archive commits handed over waits for a batch whose
/// transaction it can join.
const FOLLOW_AFTER: std::time::Duration = std::time::Duration::from_millis(50);

/// How long the writer waits without work before it truncates its logs.
const IDLE_AFTER: std::time::Duration = std::time::Duration::from_secs(5);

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
