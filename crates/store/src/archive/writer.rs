//! The archive writers: one thread per archive file, each with the one
//! connection that writes it (docs/architecture.md, Durability; WRITERS.md).
//! The capture writer commits captured inputs whose bytes are put to
//! `inputs.db` (the byte store records their blob rows itself,
//! [`crate::bytes`]); the authored writer commits user requests, deliveries
//! and the other acts, and restored records, to `authored.db`; the query
//! writer commits query objects, runs and their outcomes to `queries.db`.
//! Each commit raises its own file's commit number; together the three are
//! the archive's [`Position`]. No transaction writes two files.
//!
//! User writes have a queue of their own on the authored writer, and query
//! records one on the query writer, so neither waits for a capture commit.
//! A user write is applied once per request ID; it is never withdrawn once
//! accepted, and waiting for room in the queue is the only wait a caller's
//! deadline or cancellation ends. Delivery records are accepted without
//! waiting for room, and the ones accepted and not yet committed can be read
//! ([`ArchiveSender::pending_deliveries`]).
//!
//! The authored writer prepares authored writes against the index (link
//! hashes, quotes, the private copy a saved query's preflight resolves in)
//! through a read connection it opens for each turn of user writes; it never
//! writes the index. A saved query's objects are written by the query writer
//! before the request that names them. What follows from a commit in the
//! index (chain progress, alternate text) is the index writer's, which follows
//! the archive files by their commit numbers ([`crate::writer`]).
use crate::archive::Archive;
use crate::source::ArchiveSchema;
use crate::staging::StoredInput;
use crate::{Batch, Result, StoreError, WriteReport};
use polylogue_model::LockExt as _;
use polylogue_model::user::{StepWrite, UserOutcome, UserRequest, UserWrite};
use rusqlite::{Connection, OptionalExtension as _};
use std::collections::BTreeMap;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

mod after;
#[cfg(test)]
pub(crate) use after::declared_rows as declared_after_rows;
pub mod agreement;
pub(crate) mod captured;
mod hook_originals;
pub(crate) use hook_originals::hook_version;
pub use hook_originals::{
    HookCarrierSelection, HookCompaction, HookCompactionResult, HookInterpretation, HookOriginal,
};
mod dispatch;
#[cfg(any(test, feature = "fixture"))]
pub(crate) use dispatch::DispatchPauses;
mod query_objects;
mod restore;
mod saved;
mod scoped;
mod user_queue;
pub use after::{ArchiveRow, FollowedRows};
pub use dispatch::ParentLifetime;
#[cfg(any(test, feature = "fixture"))]
pub use dispatch::{DispatchPause, DispatchStage};
pub use query_objects::HistorySlot;

/// The commit numbers of the archive files: every row carries the number of
/// the commit of its own file that wrote it, so rows committed after a
/// position are those whose `commit_number` is larger in that file.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Default,
    serde::Serialize,
    serde::Deserialize,
    schemars::JsonSchema,
)]
pub struct Position {
    pub inputs: u64,
    pub authored: u64,
    pub queries: u64,
}

impl Position {
    /// Whether an index at `self` shows every commit of `other` it takes
    /// in: inputs.db's and authored.db's (it never takes in queries.db).
    /// The derived order compares the parts one after another, which is
    /// not this.
    pub fn index_covers(&self, other: &Self) -> bool {
        self.inputs >= other.inputs && self.authored >= other.authored
    }

    /// The later commit of each file.
    pub fn latest(self, other: Self) -> Self {
        Self {
            inputs: self.inputs.max(other.inputs),
            authored: self.authored.max(other.authored),
            queries: self.queries.max(other.queries),
        }
    }

    /// This position with `schema`'s commit number set to `number`.
    pub(crate) fn with(mut self, schema: ArchiveSchema, number: u64) -> Self {
        match schema {
            ArchiveSchema::Inputs => self.inputs = number,
            ArchiveSchema::Authored => self.authored = number,
            ArchiveSchema::Queries => self.queries = number,
            ArchiveSchema::Vectors => {}
        }
        self
    }
}

/// Blob rows a capture commit writes for bytes the byte store staged.
#[derive(Debug, Clone, Default)]
pub struct Staged {
    pub extents: Vec<hashed_blobs::Extent>,
    pub end: Option<(String, u64)>,
}

/// A group of rows a writer commits in one transaction.
pub enum Group {
    /// The rows of captured inputs: input, revision, extents and
    /// observation, for the capture writer. Their blobs are put already;
    /// `added` names the blobs those puts added, so each batch is told the
    /// bytes it stored. An atomic group (a package, one consistent database
    /// read) commits alone; other groups waiting together commit together.
    Captured {
        batches: Vec<Batch>,
        added: BTreeMap<polylogue_model::BlobHash, u64>,
        /// For each batch that starts a chain, the earlier chain of its input
        /// its bytes begin like, found by the caller before the commit
        /// ([`agreement`]); `None` records none.
        agreements: Vec<Option<agreement::Agreement>>,
        atomic: bool,
        /// Blobs stored durably whose rows this commit writes, with the
        /// segment's committed end ([`crate::bytes::Bytes::stage_all`]): one
        /// `inputs.db` transaction holds the blob rows and the capture rows.
        staged: Staged,
    },
    /// Historical immutable hook inputs, whose whole blobs are already stored.
    RestoredHookOriginals(Vec<HookOriginal>),
    /// A complete original population and the exact carrier records it replaces.
    ReplacedHookCompaction(HookCompaction),
    /// A request recorded by another archive, as its bundle states it, for
    /// the authored writer.
    RestoredRequest(Box<polylogue_model::authored::PreparedRequest>),
    /// An annotation recorded by another archive, as its bundle states it,
    /// for the authored writer.
    RestoredAnnotation {
        fact: Box<polylogue_model::annotation::AnnotationFact>,
        import: Option<polylogue_model::authored::ImportAttribution>,
    },
}

/// What a commit wrote, at its position.
#[derive(Debug)]
pub struct Committed<T> {
    pub position: Position,
    pub outcome: T,
}

/// What a [`Group`] wrote.
#[derive(Debug)]
pub enum Outcome {
    /// Where each captured batch's bytes are, in the order given.
    Stored(Vec<StoredInput>),
    ReplacedHookCompaction(HookCompactionResult),
    Restored(UserOutcome),
}

/// A user request and what the writer checks before committing it.
pub struct CheckedRequest<W = UserWrite> {
    pub request: UserRequest<W>,
    /// The pinned read that selected the request.
    pub scope: Option<crate::ReadScopeToken>,
    /// Trusted catalog context.
    pub preparation: Option<crate::user_writes::PreparationContext>,
    /// The caller's deadline and cancellation.
    pub parent: Option<Arc<ParentLifetime>>,
}

impl<W> CheckedRequest<W> {
    pub fn map_write<T>(self, f: impl FnOnce(W) -> T) -> CheckedRequest<T> {
        CheckedRequest {
            request: self.request.map_write(f),
            scope: self.scope,
            preparation: self.preparation,
            parent: self.parent,
        }
    }
}

impl<W: From<UserWrite>> From<UserRequest> for CheckedRequest<W> {
    fn from(request: UserRequest) -> Self {
        Self {
            request: request.map_write(Into::into),
            scope: None,
            preparation: None,
            parent: None,
        }
    }
}

type WriteOutcome = Result<Committed<crate::user_writes::WriteResult>>;

/// A message on the authored writer's queue (user requests) or the query
/// writer's queue (the rest).
enum UserMsg {
    Request(
        Box<CheckedRequest<StepWrite>>,
        Option<polylogue_model::authored::LineStep>,
        SyncSender<WriteOutcome>,
    ),
    QueryObject(
        Box<polylogue_model::query_objects::QueryObject>,
        Option<Arc<ParentLifetime>>,
        SyncSender<Result<()>>,
    ),
    QueryRun(
        Option<Box<polylogue_model::query_objects::QueryObject>>,
        Box<polylogue_model::query_objects::QueryRun>,
        Option<Arc<ParentLifetime>>,
        SyncSender<Result<()>>,
    ),
    QueryRunOutcome(
        Box<polylogue_model::query_objects::QueryRunOutcome>,
        SyncSender<Result<()>>,
    ),
    History(Box<query_objects::History>, SyncSender<Result<()>>),
    /// A saved query's objects, sent by the authored writer before it
    /// commits the request that names them.
    PreparedObjects(
        Box<query_objects::PreparedObjects>,
        SyncSender<Result<crate::ReadScopeToken>>,
    ),
}

/// Messages waiting in either queue before their senders block.
pub(crate) const USER_QUEUE: usize = 64;

/// Capture groups waiting before their senders block.
const CAPTURE_QUEUE: usize = 256;

type Reply = SyncSender<Result<Committed<Outcome>>>;

enum Capture {
    /// A group, and where its outcome is answered; with nobody waiting, a
    /// failure is reported at the next flush.
    Commit(Box<Group>, Option<Reply>),
    /// Answered once every group sent before it is committed.
    Flush(SyncSender<()>),
    Stop,
}

/// What wakes the authored or the query writer.
enum Signal {
    /// A message is waiting in its queue.
    Wake,
    /// A restored record (authored writer only).
    Restored(Box<Group>, Option<Reply>),
    Stop,
}

struct WriterShared {
    capture: Mutex<Option<SyncSender<Capture>>>,
    /// Wakes the authored writer; the senders of restored records use it too.
    authored: Mutex<Option<SyncSender<Signal>>>,
    queries: Mutex<Option<SyncSender<Signal>>>,
    users: Arc<user_queue::UserQueue>,
    query_queue: Arc<user_queue::UserQueue>,
    location: Archive,
    /// Delivery records accepted and not yet committed, by request ID.
    pending: Mutex<Vec<UserRequest>>,
    report: Arc<Mutex<WriteReport>>,
    /// The commit numbers committed so far, which the index writer follows.
    followed: Arc<Mutex<Position>>,
    commits: crate::completion::CommitEvents,
    #[cfg(any(test, feature = "fixture"))]
    dispatch: dispatch::DispatchPauses,
}

/// Read-only access to the checkpoint and wakeups of the existing archive writers.
pub(crate) struct ArchiveCommitReader {
    position: Arc<Mutex<Position>>,
    events: crate::completion::CommitEvents,
}

impl ArchiveCommitReader {
    pub(crate) fn position(&self) -> Position {
        *self.position.locked()
    }

    pub(crate) fn subscribe(
        &self,
        notify: impl Fn() + Send + Sync + 'static,
    ) -> crate::completion::CommitSubscription {
        self.events.subscribe_with_wake(
            crate::completion::CommittedParts {
                content: true,
                authored: true,
                query_records: false,
            },
            notify,
        )
    }
}

/// A clonable handle to the archive writers.
#[derive(Clone)]
pub struct ArchiveSender(Arc<WriterShared>);

/// The archive writers' threads. Dropping it stops them after the writes
/// already accepted are committed.
pub struct ArchiveWriter {
    sender: ArchiveSender,
    handles: Vec<JoinHandle<()>>,
}

impl std::ops::Deref for ArchiveWriter {
    type Target = ArchiveSender;

    fn deref(&self) -> &ArchiveSender {
        &self.sender
    }
}

/// The writers' thread names.
pub(crate) const CAPTURE_WRITER_THREAD: &str = "polylogue-capture";
pub(crate) const AUTHORED_WRITER_THREAD: &str = "polylogue-authored";
pub(crate) const QUERY_WRITER_THREAD: &str = "polylogue-queries";

impl ArchiveWriter {
    /// Starts the writers on `archive`, which the caller has locked. Each
    /// file and its log are synced first, so what an earlier process
    /// committed is on disk before anything is answered. `commits` is woken
    /// after each commit.
    pub fn start(archive: &Archive, commits: crate::completion::CommitEvents) -> Result<Self> {
        let paths = &archive.paths;
        let open = |schema| -> Result<(Connection, u64)> {
            let conn = crate::archive::open_archive_writer(archive, schema)?;
            crate::write_lock::sync_at_start(paths, schema)?;
            let number = crate::source::commit_number(&conn, schema)?;
            Ok((conn, number))
        };
        let (capture, inputs) = open(ArchiveSchema::Inputs)?;
        let (authored, authored_number) = open(ArchiveSchema::Authored)?;
        let (queries, queries_number) = open(ArchiveSchema::Queries)?;
        // Result bindings name saved rows (`query_objects::validate_result_bindings`).
        crate::source::attach(&queries, paths, &[ArchiveSchema::Authored])?;
        let position = Position {
            inputs,
            authored: authored_number,
            queries: queries_number,
        };
        let (capture_tx, capture_rx) = sync_channel(CAPTURE_QUEUE);
        let (authored_tx, authored_rx) = sync_channel(USER_QUEUE);
        let (queries_tx, queries_rx) = sync_channel(USER_QUEUE);
        let shared = Arc::new(WriterShared {
            capture: Mutex::new(Some(capture_tx)),
            authored: Mutex::new(Some(authored_tx)),
            queries: Mutex::new(Some(queries_tx)),
            users: Arc::default(),
            query_queue: Arc::default(),
            location: archive.clone(),
            pending: Mutex::default(),
            report: Arc::default(),
            followed: Arc::new(Mutex::new(position)),
            commits,
            #[cfg(any(test, feature = "fixture"))]
            dispatch: Default::default(),
        });
        let inner = |conn, schema| WriterThread {
            conn,
            schema,
            shared: Arc::clone(&shared),
            stop: archive.stop().clone(),
        };
        let mut capture = inner(capture, ArchiveSchema::Inputs);
        let mut authored = inner(authored, ArchiveSchema::Authored);
        let mut queries = inner(queries, ArchiveSchema::Queries);
        let handles = vec![
            polylogue_model::spawn_named(CAPTURE_WRITER_THREAD, move || {
                capture.run_capture(&capture_rx)
            })?,
            polylogue_model::spawn_named(AUTHORED_WRITER_THREAD, move || {
                authored.run_queue(&authored_rx, Queue::Authored)
            })?,
            polylogue_model::spawn_named(QUERY_WRITER_THREAD, move || {
                queries.run_queue(&queries_rx, Queue::Queries)
            })?,
        ];
        Ok(Self {
            sender: ArchiveSender(shared),
            handles,
        })
    }

    pub fn sender(&self) -> ArchiveSender {
        self.sender.clone()
    }

    /// Ends the threads after what they were handed; later calls fail with
    /// [`StoreError::WriterGone`].
    pub fn stop(&mut self) {
        self.sender.close();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

impl Drop for ArchiveWriter {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Which of the two message queues a writer serves.
#[derive(Clone, Copy)]
enum Queue {
    Authored,
    Queries,
}

impl ArchiveSender {
    fn send_capture(&self, message: Capture) -> Result<()> {
        self.0
            .capture
            .locked()
            .as_ref()
            .ok_or(StoreError::WriterGone)?
            .send(message)
            .map_err(|_| StoreError::WriterGone)
    }

    fn signal(&self, queue: Queue) -> &Mutex<Option<SyncSender<Signal>>> {
        match queue {
            Queue::Authored => &self.0.authored,
            Queue::Queries => &self.0.queries,
        }
    }

    fn queue(&self, queue: Queue) -> &Arc<user_queue::UserQueue> {
        match queue {
            Queue::Authored => &self.0.users,
            Queue::Queries => &self.0.query_queue,
        }
    }

    /// Wakes a writer that may be waiting. A full signal channel refuses the
    /// wake, and needs none: the writer has signals to take and serves its
    /// queue at each one.
    fn wake(&self, queue: Queue) {
        if let Some(wake) = self.signal(queue).locked().as_ref() {
            let _ = wake.try_send(Signal::Wake);
        }
    }

    fn close(&self) {
        self.0.users.close();
        self.0.query_queue.close();
        if let Some(sender) = self.0.capture.locked().take() {
            let _ = sender.send(Capture::Stop);
        }
        for queue in [Queue::Authored, Queue::Queries] {
            if let Some(sender) = self.signal(queue).locked().take() {
                let _ = sender.send(Signal::Stop);
            }
        }
    }

    fn send_user(&self, queue: Queue, message: UserMsg) -> Result<()> {
        self.queue(queue)
            .push_wait(message)
            .map_err(|_| StoreError::WriterGone)?;
        self.wake(queue);
        Ok(())
    }

    /// Commits `group` and waits for its commit and sync. Capture groups
    /// waiting together commit together.
    pub fn commit(&self, group: Group) -> Result<Committed<Outcome>> {
        self.enqueue(group)?
            .recv()
            .map_err(|_| StoreError::WriterGone)?
    }

    /// Hands `group` over without waiting for its commit.
    pub fn enqueue(&self, group: Group) -> Result<Receiver<Result<Committed<Outcome>>>> {
        let (reply, wait) = sync_channel(1);
        self.route(group, Some(reply))?;
        Ok(wait)
    }

    /// Hands `group` over with nobody waiting for it; a failure is reported
    /// at the next flush.
    pub fn hand_over(&self, group: Group) -> Result<()> {
        self.route(group, None)
    }

    fn route(&self, group: Group, reply: Option<Reply>) -> Result<()> {
        match group {
            Group::Captured { .. }
            | Group::RestoredHookOriginals(_)
            | Group::ReplacedHookCompaction(_) => {
                self.send_capture(Capture::Commit(Box::new(group), reply))
            }
            Group::RestoredRequest(_) | Group::RestoredAnnotation { .. } => self
                .0
                .authored
                .locked()
                .as_ref()
                .ok_or(StoreError::WriterGone)?
                .send(Signal::Restored(Box::new(group), reply))
                .map_err(|_| StoreError::WriterGone),
        }
    }

    /// Waits until every capture group handed over before is committed.
    pub fn flush(&self) -> Result<()> {
        let (reply, wait) = sync_channel(1);
        self.send_capture(Capture::Flush(reply))?;
        wait.recv().map_err(|_| StoreError::WriterGone)
    }

    /// Writes one user request once its request ID, and waits for its
    /// commit. WaitingGroup for room in the queue ends at `limit`'s deadline or
    /// cancellation; once the request is in the queue it is committed, and
    /// this waits for that whatever the limit says. A request ID committed
    /// before answers with the first commit's outcome and writes nothing.
    pub fn submit(
        &self,
        submission: impl Into<CheckedRequest>,
        limit: Option<&crate::read::limit::ReadLimit>,
    ) -> WriteOutcome {
        self.submit_user(submission.into().map_write(StepWrite::Ready), None, limit)
    }

    /// Commits a line step and its exact receipt association together.
    pub fn submit_step(
        &self,
        submission: CheckedRequest<StepWrite>,
        step: polylogue_model::authored::LineStep,
    ) -> WriteOutcome {
        self.submit_user(submission, Some(step), None)
    }

    fn submit_user(
        &self,
        submission: CheckedRequest<StepWrite>,
        step: Option<polylogue_model::authored::LineStep>,
        limit: Option<&crate::read::limit::ReadLimit>,
    ) -> WriteOutcome {
        let slot = self.0.users.reserve(limit)?;
        let (reply, wait) = sync_channel(1);
        slot.push(UserMsg::Request(Box::new(submission), step, reply))?;
        self.wake(Queue::Authored);
        wait.recv().map_err(|_| StoreError::WriterGone)?
    }

    /// [`Self::submit`] with no limit, answering only the outcome.
    pub fn user(&self, submission: impl Into<CheckedRequest>) -> Result<UserOutcome> {
        self.submit(submission, None)
            .map(|committed| committed.outcome.outcome)
    }

    /// Queues a user request without waiting for its commit or for room. A
    /// full queue hands the complete submission back as [`SubmitOutcome::Full`].
    pub fn try_submit(&self, submission: impl Into<CheckedRequest>) -> Result<SubmitOutcome> {
        let (reply, wait) = sync_channel(1);
        match self.0.users.try_push(UserMsg::Request(
            Box::new(submission.into().map_write(StepWrite::Ready)),
            None,
            reply,
        )) {
            Ok(()) => {
                self.wake(Queue::Authored);
                Ok(SubmitOutcome::Committing(wait))
            }
            Err(Some(UserMsg::Request(submission, _, _))) => Ok(SubmitOutcome::Full(Box::new(
                submission.map_write(|write| {
                    let StepWrite::Ready(write) = write else {
                        unreachable!("try_submit queued a concrete request")
                    };
                    write
                }),
            ))),
            Err(_) => Err(StoreError::WriterGone),
        }
    }

    /// Accepts a delivery record (a delivery, advice already delivered, or a
    /// delivery's outcome) without waiting for room, behind the user writes
    /// already accepted. It is among [`Self::pending_deliveries`] until its
    /// commit, whose outcome the receiver gets.
    pub fn accept_delivery(
        &self,
        submission: impl Into<CheckedRequest>,
    ) -> Result<Receiver<WriteOutcome>> {
        let submission = submission.into();
        if !is_delivery(&submission.request.write) {
            return Err(StoreError::Invalid(
                "only delivery records are accepted without a reservation".into(),
            ));
        }
        let (reply, wait) = sync_channel(1);
        let request = submission.request.clone();
        let mut pending = self.0.pending.locked();
        self.0
            .users
            .push_unbounded(UserMsg::Request(
                Box::new(submission.map_write(StepWrite::Ready)),
                None,
                reply,
            ))
            .map_err(|_| StoreError::WriterGone)?;
        pending.push(request);
        drop(pending);
        self.wake(Queue::Authored);
        Ok(wait)
    }

    /// The delivery records accepted and not yet committed, in the order
    /// they were accepted.
    pub fn pending_deliveries(&self) -> Vec<UserRequest> {
        self.0.pending.locked().clone()
    }

    /// A read connection with `authored.db` attached as `authored`.
    fn authored_reads(&self) -> Result<Connection> {
        let conn = Connection::open_in_memory()?;
        crate::source::attach(&conn, &self.0.location.paths, &[ArchiveSchema::Authored])?;
        Ok(conn)
    }

    /// The committed request with this ID and its recorded outcome, if any.
    pub fn committed_for(
        &self,
        request: &str,
    ) -> Result<Option<polylogue_model::authored::PreparedRequest>> {
        crate::authored_records::stored_request(&self.authored_reads()?, request)
    }

    pub(crate) fn commit_reader(&self) -> ArchiveCommitReader {
        ArchiveCommitReader {
            position: Arc::clone(&self.0.followed),
            events: self.0.commits.clone(),
        }
    }

    pub(crate) fn report(&self) -> &Arc<Mutex<WriteReport>> {
        &self.0.report
    }

    /// The commit numbers committed so far, for the index writer to follow.
    pub fn committed_position(&self) -> Position {
        *self.0.followed.locked()
    }

    /// The request accepted under `id`, and the delivery it recorded under
    /// that ID (none when the request recorded something else), with every
    /// event of it committed or still queued for the writer, in the stored
    /// event order: what an act's reply is derived from.
    pub fn accepted_delivery(&self, id: &str) -> Result<Option<AcceptedDelivery>> {
        // Queued events first: one that commits meanwhile is then read
        // committed, never missed.
        let queued: Vec<UserRequest> = self
            .pending_deliveries()
            .into_iter()
            .filter(
                |r| matches!(&r.write, UserWrite::DeliveryEvent { delivery, .. } if delivery == id),
            )
            .collect();
        let conn = self.authored_reads()?;
        let Some(receipt) = crate::authored_records::stored_request(&conn, id)? else {
            return Ok(None);
        };
        let request = receipt.request;
        let known: bool = conn
            .prepare_cached("SELECT 1 FROM authored.delivery WHERE id = ?1")?
            .exists([id])?;
        let delivery = match known
            && matches!(
                request.write,
                UserWrite::Deliver(_) | UserWrite::Delivered(_)
            ) {
            false => None,
            true => {
                let mut record = crate::authored_records::delivery_from(&conn, id)?;
                for r in queued {
                    let UserWrite::DeliveryEvent {
                        outcome,
                        channel,
                        reason,
                        detail,
                        ..
                    } = r.write
                    else {
                        continue;
                    };
                    if record.events.iter().any(|event| event.request == r.id) {
                        continue;
                    }
                    let at = polylogue_model::Timestamp::from_unix_ms(r.at.unix_ms()).ok_or_else(
                        || StoreError::Invalid(format!("event {} has no stored time", r.id)),
                    )?;
                    record
                        .events
                        .push(polylogue_model::authored::DeliveryEvent {
                            request: r.id,
                            at,
                            facts: polylogue_model::authored::DeliveryFacts {
                                outcome,
                                channel,
                                reason,
                                detail,
                            },
                        });
                }
                record
                    .events
                    .sort_by(|a, b| (a.at, &a.request).cmp(&(b.at, &b.request)));
                Some(record)
            }
        };
        Ok(Some(AcceptedDelivery { request, delivery }))
    }

    /// The outcomes committed on a delivery, including those recorded while
    /// the index was unavailable.
    pub fn delivery_events(
        &self,
        id: &str,
    ) -> Result<Vec<polylogue_model::authored::DeliveryEvent>> {
        crate::authored_records::delivery_events_from(&self.authored_reads()?, id, None)
    }

    /// Has the query writer commit a saved query's objects, and waits.
    fn write_prepared_objects(
        &self,
        prepared: query_objects::PreparedObjects,
    ) -> Result<crate::ReadScopeToken> {
        let (reply, wait) = sync_channel(1);
        self.0
            .query_queue
            .push_unbounded(UserMsg::PreparedObjects(Box::new(prepared), reply))
            .map_err(|_| StoreError::WriterGone)?;
        self.wake(Queue::Queries);
        wait.recv().map_err(|_| StoreError::WriterGone)?
    }
}

/// A request an act was accepted under ([`ArchiveSender::accepted_delivery`]).
pub struct AcceptedDelivery {
    pub request: UserRequest,
    pub delivery: Option<polylogue_model::authored::DeliveryRecord>,
}

/// Where [`ArchiveSender::try_submit`] left a request.
pub enum SubmitOutcome {
    /// In the queue; the receiver gets its outcome once committed.
    Committing(Receiver<WriteOutcome>),
    /// The queue was full: the complete submission, handed back.
    Full(Box<CheckedRequest>),
}

fn is_delivery(write: &UserWrite) -> bool {
    matches!(
        write,
        UserWrite::Deliver(_) | UserWrite::Delivered(_) | UserWrite::DeliveryEvent { .. }
    )
}

/// One writer thread: its connection, with its archive file attached as
/// `schema`.
struct WriterThread {
    conn: Connection,
    schema: ArchiveSchema,
    shared: Arc<WriterShared>,
    stop: crate::cancellation::Cancellation,
}

impl Drop for WriterThread {
    fn drop(&mut self) {
        match self.schema {
            ArchiveSchema::Authored => self.shared.users.disconnect(),
            ArchiveSchema::Queries => self.shared.query_queue.disconnect(),
            _ => {}
        }
    }
}

type WaitingGroup = (Box<Group>, Option<Reply>);

impl WriterThread {
    /// The capture writer's loop: every group waiting commits together.
    fn run_capture(&mut self, rx: &Receiver<Capture>) {
        let mut idle = crate::archive::Idle::default();
        while let Some(first) = idle.receive(rx, || self.restart_full_log(0)) {
            let _busy = crate::timing::start_stage(crate::timing::TimedStage::Writer);
            let _doing = crate::activity::doing("writing captured inputs");
            let mut stopping = false;
            let mut groups = Vec::new();
            let mut flushes = Vec::new();
            for message in std::iter::once(first).chain(rx.try_iter()) {
                match message {
                    Capture::Commit(group, reply) => groups.push((group, reply)),
                    Capture::Flush(reply) => flushes.push(reply),
                    Capture::Stop => stopping = true,
                }
            }
            self.commit_groups(groups);
            for reply in flushes {
                let _ = reply.send(());
            }
            self.restart_full_log(crate::archive::WAL_AUTOCHECKPOINT);
            if stopping {
                break;
            }
        }
    }

    /// The authored or query writer's loop: each signal serves the queue;
    /// a restored record commits in its own transaction.
    fn run_queue(&mut self, rx: &Receiver<Signal>, queue: Queue) {
        let mut idle = crate::archive::Idle::default();
        while let Some(signal) = idle.receive(rx, || self.restart_full_log(0)) {
            let _busy = crate::timing::start_stage(crate::timing::TimedStage::Writer);
            let _doing = crate::activity::doing(match queue {
                Queue::Authored => "writing authored records",
                Queue::Queries => "writing query records",
            });
            self.serve_users(queue);
            match signal {
                Signal::Wake => {}
                Signal::Restored(group, reply) => {
                    self.commit_alone(vec![(group, reply)]);
                    self.serve_users(queue);
                }
                Signal::Stop => break,
            }
            self.restart_full_log(crate::archive::WAL_AUTOCHECKPOINT);
        }
        // Writes accepted before the stop commit.
        self.serve_users(queue);
    }

    /// Commits the capture groups that were waiting together: independent
    /// groups share one transaction, retried one group at a time if it fails.
    fn commit_groups(&mut self, groups: Vec<WaitingGroup>) {
        let (together, alone): (Vec<WaitingGroup>, Vec<WaitingGroup>) = groups
            .into_iter()
            .partition(|(group, _)| matches!(**group, Group::Captured { atomic: false, .. }));
        if together.len() > 1 {
            let mut batches = Vec::new();
            let mut added = BTreeMap::new();
            let mut agreements = Vec::new();
            let mut counts = Vec::new();
            let mut staged = Staged::default();
            for (group, _) in &together {
                let Group::Captured {
                    batches: these,
                    added: their,
                    agreements: theirs,
                    staged: their_staged,
                    ..
                } = &**group
                else {
                    unreachable!()
                };
                staged.extents.extend(their_staged.extents.iter().cloned());
                if their_staged.end.is_some() {
                    staged.end.clone_from(&their_staged.end);
                }
                counts.push(these.len());
                batches.extend(these.iter().cloned());
                agreements.extend(
                    theirs
                        .iter()
                        .copied()
                        .chain(std::iter::repeat(None))
                        .take(these.len()),
                );
                added.extend(their.iter().map(|(hash, size)| (*hash, *size)));
            }
            if let Ok(committed) = self.captured(batches, added, agreements, &staged) {
                let mut stored = committed.outcome.into_iter();
                for ((_, reply), count) in together.into_iter().zip(counts) {
                    let outcome = Outcome::Stored(stored.by_ref().take(count).collect());
                    if let Some(reply) = reply {
                        let _ = reply.send(Ok(Committed {
                            position: committed.position,
                            outcome,
                        }));
                    }
                }
                return self.commit_alone(alone);
            }
        }
        self.commit_alone(together);
        self.commit_alone(alone);
    }

    fn commit_alone(&mut self, groups: Vec<WaitingGroup>) {
        for (group, reply) in groups {
            let inputs = match &*group {
                Group::Captured { batches, .. } => batches
                    .iter()
                    .map(|b| b.input.id.as_str())
                    .collect::<Vec<_>>()
                    .join(", "),
                Group::RestoredRequest(prepared) => prepared.request.id.clone(),
                Group::RestoredAnnotation { fact, .. } => fact.id.clone(),
                Group::RestoredHookOriginals(originals) => {
                    format!("{} historical hook originals", originals.len())
                }
                Group::ReplacedHookCompaction(_) => "historical hook compaction".into(),
            };
            let result = match *group {
                Group::Captured {
                    batches,
                    added,
                    agreements,
                    staged,
                    ..
                } => self
                    .captured(batches, added, agreements, &staged)
                    .map(|committed| Committed {
                        position: committed.position,
                        outcome: Outcome::Stored(committed.outcome),
                    }),
                Group::RestoredRequest(prepared) => {
                    self.restore_request(*prepared).map(|committed| Committed {
                        position: committed.position,
                        outcome: Outcome::Restored(committed.outcome),
                    })
                }
                Group::RestoredHookOriginals(originals) => self
                    .restore_hook_originals(originals)
                    .map(|committed| Committed {
                        position: committed.position,
                        outcome: Outcome::Stored(committed.outcome),
                    }),
                Group::ReplacedHookCompaction(replacement) => self
                    .replace_hook_compaction(replacement)
                    .map(|committed| Committed {
                        position: committed.position,
                        outcome: Outcome::ReplacedHookCompaction(committed.outcome),
                    }),
                Group::RestoredAnnotation { fact, import } => self
                    .restore_annotation(*fact, import)
                    .map(|committed| Committed {
                        position: committed.position,
                        outcome: Outcome::Restored(committed.outcome),
                    }),
            };
            match (reply, result) {
                (Some(reply), result) => {
                    let _ = reply.send(result);
                }
                (None, Err(error)) => self.failed(format_args!("input {inputs}"), &error),
                (None, Ok(_)) => {}
            }
        }
    }

    /// The position as it stands, for a request that writes nothing.
    fn position(&self) -> Result<Position> {
        Ok(*self.shared.followed.locked())
    }

    /// An immediate transaction on the writer's connection: the byte store
    /// writes blob rows on a connection of its own, so a transaction that
    /// reads before it writes takes the write lock first.
    fn begin(&self) -> Result<rusqlite::Transaction<'_>> {
        Ok(rusqlite::Transaction::new_unchecked(
            &self.conn,
            rusqlite::TransactionBehavior::Immediate,
        )?)
    }

    /// Raises this writer's file's commit number in `tx`.
    fn bump(&self, tx: &rusqlite::Transaction<'_>) -> Result<i64> {
        crate::archive::bump_file_counter(tx, self.schema).map(|number| number as i64)
    }

    /// Commits `tx`, whose commit number is `number`, and publishes the
    /// position before anything is answered.
    fn commit(
        &self,
        tx: rusqlite::Transaction<'_>,
        number: i64,
        what: crate::completion::CommittedParts,
    ) -> Result<Position> {
        crate::write_lock::commit(tx, &self.shared.location.paths, self.schema)?;
        let position = {
            let mut followed = self.shared.followed.locked();
            *followed = followed.with(self.schema, number as u64);
            *followed
        };
        self.shared.report.locked().transactions += 1;
        self.shared.commits.committed(what);
        Ok(position)
    }

    /// Writes every message waiting in `queue`, each answered once committed.
    fn serve_users(&mut self, queue: Queue) {
        let messages = Arc::clone(match queue {
            Queue::Authored => &self.shared.users,
            Queue::Queries => &self.shared.query_queue,
        });
        // New arrivals wake the next turn; this turn finishes the messages
        // already waiting.
        let waiting = messages.waiting();
        if waiting == 0 {
            return;
        }
        // One read connection to the index for this turn's preparations; a
        // later turn opens the index then installed.
        let mut index = None;
        for _ in 0..waiting {
            let Some(message) = messages.pop() else {
                break;
            };
            match message {
                UserMsg::Request(submission, step, reply) => {
                    let CheckedRequest {
                        request,
                        scope,
                        preparation,
                        parent,
                    } = *submission;
                    let id = request.id.clone();
                    let delivery =
                        matches!(&request.write, StepWrite::Ready(write) if is_delivery(write));
                    let result = self
                        .check_user_parent(&id, parent.as_deref())
                        .and_then(|()| {
                            if index.is_none() {
                                index = Some(self.index_reads()?);
                            }
                            let (index, _) = index.as_ref().expect("opened index reads");
                            self.write_user(
                                index,
                                request,
                                scope.as_ref(),
                                preparation.as_ref(),
                                step.as_ref(),
                            )
                        });
                    if delivery {
                        let mut pending = self.shared.pending.locked();
                        if let Some(at) = pending.iter().position(|known| known.id == id) {
                            pending.remove(at);
                        }
                    }
                    // A queued request nobody waits for still reports its failure.
                    if let Err(std::sync::mpsc::SendError(Err(error))) = reply.send(result) {
                        self.shared
                            .report
                            .locked()
                            .errors
                            .push(polylogue_model::Failure::new(
                                format_args!("user request {}", id),
                                &error,
                            ));
                    }
                }
                UserMsg::QueryObject(object, parent, reply) => {
                    let result = self
                        .check_user_parent(&object.id.to_string(), parent.as_deref())
                        .and_then(|()| self.write_query_object(&object));
                    let _ = reply.send(result);
                }
                UserMsg::QueryRun(object, run, parent, reply) => {
                    if let Err(error) = self.check_user_parent(run.id.as_str(), parent.as_deref()) {
                        let _ = reply.send(Err(error));
                        continue;
                    }
                    let result = self.write_query_run(object.as_deref(), &run, None);
                    if let Err(error) = &result {
                        self.failed(format_args!("query run {}", run.id), error);
                    }
                    let _ = reply.send(result);
                }
                UserMsg::QueryRunOutcome(outcome, reply) => {
                    let result = self.write_query_run_outcome(&outcome);
                    if let Err(error) = &result {
                        self.failed(format_args!("query run outcome {}", outcome.run), error);
                    }
                    let _ = reply.send(result);
                }
                UserMsg::History(history, reply) => {
                    let result = self
                        .check_user_parent(history.run.id.as_str(), None)
                        .and_then(|()| {
                            self.write_query_run(
                                history.object.as_ref(),
                                &history.run,
                                Some(&history.outcome),
                            )
                        });
                    if let Err(error) = &result {
                        self.failed(format_args!("query history {}", history.run.id), error);
                    }
                    let _ = reply.send(result);
                }
                UserMsg::PreparedObjects(prepared, reply) => {
                    let _ = reply.send(self.write_prepared_objects(*prepared));
                }
            }
        }
    }

    fn failed(&self, what: impl std::fmt::Display, error: &StoreError) {
        self.shared
            .report
            .locked()
            .errors
            .push(polylogue_model::Failure::new(what, error));
    }

    /// A read connection to the installed index, with the archive files
    /// attached read-only under their schema names, as the preparation of
    /// authored writes reads them.
    fn index_reads(&self) -> Result<(Connection, Arc<super::index_build::IndexFiles>)> {
        let location = &self.shared.location;
        let files = location.index_files_at(&location.served_index()?)?;
        let index = location.open_index_connection(&files.path)?;
        crate::source::attach(
            &index,
            &location.paths,
            &[
                ArchiveSchema::Inputs,
                ArchiveSchema::Authored,
                ArchiveSchema::Queries,
            ],
        )?;
        Ok((index, files))
    }

    fn write_user(
        &mut self,
        index: &Connection,
        request: UserRequest<StepWrite>,
        scope: Option<&crate::ReadScopeToken>,
        preparation: Option<&crate::user_writes::PreparationContext>,
        step: Option<&polylogue_model::authored::LineStep>,
    ) -> WriteOutcome {
        use crate::authored_records::lines::{self, Step};
        let location = self.shared.location.clone();
        crate::fault::check("write.user", &request.id)?;
        scoped::require_current(&location, scope)?;
        if let Some(step) = step {
            if step.request_id() != request.id
                || matches!(
                    request.write,
                    StepWrite::Ready(UserWrite::ResolveLine { .. })
                )
            {
                return Err(StoreError::Conflict(request.id.clone()));
            }
            match lines::step(&self.conn, step, &request.machine, &request.authorship)? {
                Step::Bound(receipt) => {
                    return crate::user_state::committed(&self.conn, &receipt);
                }
                Step::Historical(_) => return Err(StoreError::Conflict(request.id.clone())),
                Step::Missing => {}
            }
        }
        let UserRequest {
            id,
            machine,
            authorship,
            at,
            write,
        } = request;
        let concrete = |write| UserRequest {
            id,
            machine,
            authorship,
            at,
            write,
        };
        let (request, tx, prepared_scope, reused_page) = match write {
            StepWrite::Ready(write) => {
                let request = concrete(write);
                if step.is_none() {
                    lines::require_independent(&self.conn, &request)?;
                }
                let selected = self.preflight_saved(index, &request, preparation, scope)?;
                (request, self.begin()?, selected, None)
            }
            StepWrite::Append(append) => {
                let step = step.ok_or_else(|| {
                    StoreError::internal("a Page append requires its accepted line")
                })?;
                let tx = self.begin()?;
                let (annotations, reused) =
                    crate::annotations::pages::append(&tx, &step.request_id(), append)?;
                (
                    concrete(UserWrite::Assert { annotations }),
                    tx,
                    None,
                    reused,
                )
            }
        };
        let scope = scope.or(prepared_scope.as_ref());
        scoped::require_current(&location, scope)?;
        let previous: Option<i64> = tx
            .query_row(
                "SELECT commit_number FROM authored.request WHERE id=?1",
                [&request.id],
                |row| row.get(0),
            )
            .optional()?;
        let number = match previous {
            Some(number) => number,
            None => {
                if matches!(request.write, UserWrite::ResolveLine { .. }) {
                    lines::require_clear(&tx, &request)?;
                }
                self.bump(&tx)?
            }
        };
        let outcome = {
            let source_snapshot = rusqlite::Transaction::new_unchecked(
                index,
                rusqlite::TransactionBehavior::Deferred,
            )?;
            crate::user_writes::apply_resolving(
                &tx,
                &source_snapshot,
                &request,
                number,
                crate::user_writes::Preparation {
                    reused_page: reused_page.as_deref(),
                    ..crate::user_writes::Preparation::plain(preparation)
                },
            )?
        };
        scoped::require_current(&location, scope)?;
        if let Some(number) = previous {
            // A retry requires the original write to be visible in the index.
            // Later query-only commits do not advance the index's position.
            tx.rollback()?;
            let position = self.position()?.with(self.schema, number as u64);
            return Ok(Committed { position, outcome });
        }
        if matches!(request.write, UserWrite::MarkSeen { .. }) && outcome.outcome.repeat {
            tx.rollback()?;
            return Ok(Committed {
                position: self.position()?,
                outcome,
            });
        }
        if let Some(step) = step {
            lines::bind(&tx, step, &request.id)?;
        } else if matches!(request.write, UserWrite::ResolveLine { .. }) {
            lines::begin(&tx, &request.id)?;
        }
        let position = self.commit(tx, number, crate::completion::CommittedParts::AUTHORED)?;
        Ok(Committed { position, outcome })
    }

    /// Between turns, starts over a write-ahead log grown past `limit` pages
    /// ([`crate::archive::restart_full_log`]); idle, any log (`limit` 0). A
    /// log still in use by a reader is tried again after the next turn.
    fn restart_full_log(&mut self, limit: i64) {
        if self.stop.is_cancelled() {
            return;
        }
        if let Err(error) = crate::archive::restart_full_log(
            &self.conn,
            self.schema.name(),
            &self.schema.path(&self.shared.location.paths),
            limit,
            std::time::Duration::from_millis(100),
        ) {
            // A failed checkpoint loses nothing: the log stays and is copied
            // by a later one.
            crate::log!(error, "archive writer: checkpoint: {error}");
        }
    }
}

#[cfg(test)]
pub(crate) mod tests;
