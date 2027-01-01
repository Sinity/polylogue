//! The archive writers: one thread per archive file, each with the one
//! connection that writes it (docs/architecture.md, Durability).
//! The inputs writer appends to the segment log and commits its catalog
//! with the captured inputs in `inputs.db`. The authored writer commits requests, deliveries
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
//! hashes, quotes and immutable saved queries)
//! through a read connection it opens for each turn of user writes; it never
//! writes the index. A saved query's objects are written by the query writer
//! before the request that names them. What follows from a commit in the
//! index (chain progress, alternate text) is the index writer's, which follows
//! the archive files by their commit numbers ([`crate::writer`]).
use crate::archive::Archive;
use crate::source::ArchiveSchema;
use crate::staging::PreparedBytes;
use crate::staging::StoredInput;
use crate::user_writes::{MailRequest, Taken};
use crate::{Result, StoreError, WriteReport};
use polylogue_model::LockExt as _;
use polylogue_model::user::{StepWrite, UserOutcome, UserRequest, UserWrite};
use rusqlite::Connection;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

pub(crate) mod captured;
pub use captured::StoredGroup;
mod dispatch;
mod query_objects;
mod restore;
mod saved;
mod scoped;
mod user_queue;
pub use dispatch::ParentLifetime;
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

/// A restoration the owning writer commits on its own.
pub enum Group {
    /// Container entries no stored input carries: refused members and the
    /// directories of a container none of whose members was stored.
    UnstoredMembers(Vec<crate::UnstoredMember>),
    /// Records of a pack whose blobs are stored, in an order in which each
    /// follows those it builds on.
    PackRecords(crate::pack::PackRecords),
    /// Authored records of a pack, for the authored writer.
    PackAuthored(Vec<crate::pack::Record>),
    /// Queries and runs of a pack, for the query writer.
    PackQueries(Vec<crate::pack::Record>),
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
    /// What each record of a [`Group::PackRecords`] became.
    Admitted(Vec<crate::pack::Outcome>),
    /// Where each captured batch's bytes are, in the order given.
    Stored(Vec<StoredInput>),
    Restored(UserOutcome),
    /// Container entries recorded.
    Recorded,
}

/// A user request and what the writer checks before committing it.
pub struct CheckedRequest<W = UserWrite> {
    pub request: UserRequest<W>,
    /// The pinned read that selected the request.
    pub scope: Option<crate::ReadScopeToken>,
    /// Trusted catalog or evidence prepared before the transaction.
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
    Consume(
        Box<UserRequest<MailRequest>>,
        Option<Arc<ParentLifetime>>,
        SyncSender<Result<Taken>>,
    ),
    Request(
        Box<CheckedRequest<StepWrite>>,
        Option<polylogue_model::authored::LineStep>,
        SyncSender<WriteOutcome>,
    ),
    QueryObjects(
        Vec<polylogue_model::query_objects::QueryObject>,
        Option<Arc<ParentLifetime>>,
        SyncSender<Result<()>>,
    ),
    QueryRun(
        Vec<polylogue_model::query_objects::QueryObject>,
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
    PreparedObjects(Box<query_objects::PreparedObjects>, SyncSender<Result<()>>),
}

/// Messages waiting in either queue before their senders block.
pub(crate) const USER_QUEUE: usize = 64;

/// Capture groups waiting before their senders block.
const CAPTURE_QUEUE: usize = 256;

type Reply = SyncSender<Result<Committed<Outcome>>>;

enum Capture {
    Admit(captured::Submission),
    /// Restore previously acquired hook data.
    Commit(Box<Group>, Reply),
    /// Answered once every group sent before it is committed.
    Flush(SyncSender<()>),
    Stop,
}

/// What wakes the authored or the query writer.
enum Signal {
    /// A message is waiting in its queue.
    Wake,
    /// A restored record (authored writer only).
    Restored(Box<Group>, Reply),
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
    /// These writers' own commits, for those who follow the archive.
    archive_commits: crate::completion::CommitEvents,
    /// Every change to what readers see. The index writer announces its
    /// commits here too, so it must not follow the archive by it.
    commits: crate::completion::CommitEvents,
    /// Set when the writers are asked to stop: a thread that ends before
    /// it is a failure ([`crate::writer_exit`]).
    closed: std::sync::atomic::AtomicBool,
}

impl WriterShared {
    /// The error for a writer that no longer takes work: a failed sync, its
    /// recorded failure, the stop the process asked for, or an end nobody
    /// asked for.
    fn gone(&self) -> StoreError {
        if let Some(failure) = crate::storage_failure::recorded() {
            return StoreError::StorageFailed(failure);
        }
        if let Some(failure) = self.location.writer_failure() {
            return StoreError::Failed(failure);
        }
        if self.closed.load(std::sync::atomic::Ordering::Acquire) {
            return StoreError::WriterGone;
        }
        // A writer that ended unasked, answered before its guard records
        // why (a panic unwinding past the reply).
        StoreError::Failed(polylogue_model::Failure::bug(
            "",
            "the archive writer ended without being asked to stop; the daemon stops so that it is started again",
        ))
    }

    /// Holds a writer thread's run, recording an end nobody asked for.
    fn exit_guard(&self, thread: &'static str) -> crate::writer_exit::ExitGuard<'_> {
        crate::writer_exit::ExitGuard {
            exits: &self.location.state.writer_exits,
            thread,
            closed: &self.closed,
        }
    }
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
            crate::snapshot_lock::sync_at_start(paths, schema)?;
            let number = crate::source::commit_number(&conn, schema)?;
            Ok((conn, number))
        };
        let (capture, inputs) = open(ArchiveSchema::Inputs)?;
        let segments = crate::bytes::SegmentHome::start(&capture, paths)?;
        let (authored, authored_number) = open(ArchiveSchema::Authored)?;
        let (queries, queries_number) = open(ArchiveSchema::Queries)?;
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
            archive_commits: crate::completion::CommitEvents::default(),
            commits,
            closed: std::sync::atomic::AtomicBool::new(false),
        });
        let inner = |conn, schema: ArchiveSchema| WriterThread {
            conn,
            schema,
            cache: archive.state.memory.sampled(
                match schema {
                    ArchiveSchema::Inputs => "inputs writer page cache",
                    ArchiveSchema::Authored => "authored writer page cache",
                    ArchiveSchema::Queries => "queries writer page cache",
                    ArchiveSchema::Vectors => "vectors writer page cache",
                },
                crate::memory::ARCHIVE_WRITER_CACHE,
            ),
            shared: Arc::clone(&shared),
            stop: archive.stop().clone(),
        };
        let mut capture = inner(capture, ArchiveSchema::Inputs);
        let mut authored = inner(authored, ArchiveSchema::Authored);
        let mut queries = inner(queries, ArchiveSchema::Queries);
        let handles = vec![
            polylogue_model::spawn_named(CAPTURE_WRITER_THREAD, move || {
                let shared = Arc::clone(&capture.shared);
                let _exit: crate::writer_exit::ExitGuard<'_> =
                    shared.exit_guard(CAPTURE_WRITER_THREAD);
                capture.run_capture(&capture_rx, segments)
            })?,
            polylogue_model::spawn_named(AUTHORED_WRITER_THREAD, move || {
                let shared = Arc::clone(&authored.shared);
                let _exit: crate::writer_exit::ExitGuard<'_> =
                    shared.exit_guard(AUTHORED_WRITER_THREAD);
                authored.run_queue(&authored_rx, Queue::Authored)
            })?,
            polylogue_model::spawn_named(QUERY_WRITER_THREAD, move || {
                let shared = Arc::clone(&queries.shared);
                let _exit: crate::writer_exit::ExitGuard<'_> =
                    shared.exit_guard(QUERY_WRITER_THREAD);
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

    /// Ends the threads after what they were handed; later sends fail with
    /// [`crate::StoreError::WriterGone`], or with the failure that stopped a writer.
    pub fn stop(&mut self) {
        self.sender.close();
        for handle in self.handles.drain(..) {
            if handle.join().is_err() {
                crate::log!(error, "archive writer panicked during execution");
            }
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
    #[cfg(any(test, feature = "fixture"))]
    pub(crate) fn location(&self) -> &Archive {
        &self.0.location
    }

    fn send_capture(&self, message: Capture) -> Result<()> {
        self.0
            .capture
            .locked()
            .as_ref()
            .ok_or_else(|| self.0.gone())?
            .send(message)
            .map_err(|std::sync::mpsc::SendError(..)| self.0.gone())
    }

    /// Store unattached bodies through the same queue as observations.
    pub fn store_blobs(&self, files: Vec<PreparedBytes>) -> Result<()> {
        if files.is_empty() {
            return Ok(());
        }
        for file in &files {
            if file.owner != self.0.location.root {
                return Err(StoreError::invalid(
                    "a prepared blob belongs to another archive",
                ));
            }
            crate::to_i64(file.len(), "blob exceeds archive address space")?;
        }
        let (reply, wait) = sync_channel(1);
        self.send_capture(Capture::Admit(captured::Submission::Blobs(files, reply)))?;
        wait.recv()
            .map_err(|std::sync::mpsc::RecvError| self.0.gone())?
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
            // A stopped writer cannot be woken. A full queue already has a signal.
            wake.try_send(Signal::Wake).ok();
        }
    }

    fn close(&self) {
        self.0
            .closed
            .store(true, std::sync::atomic::Ordering::Release);
        self.0.users.close();
        self.0.query_queue.close();
        if let Some(sender) = self.0.capture.locked().take() {
            // A disconnected capture queue means the writer has already stopped.
            sender.send(Capture::Stop).ok();
        }
        for queue in [Queue::Authored, Queue::Queries] {
            if let Some(sender) = self.signal(queue).locked().take() {
                // A queue whose worker has already exited needs no stop signal.
                sender.send(Signal::Stop).ok();
            }
        }
    }

    fn send_user(&self, queue: Queue, message: UserMsg) -> Result<()> {
        self.queue(queue)
            .push_wait(message)
            .map_err(|error| match error {
                StoreError::WriterGone => self.0.gone(),
                other => other,
            })?;
        self.wake(queue);
        Ok(())
    }

    /// Restore one group and wait for its synced position.
    pub fn commit(&self, group: Group) -> Result<Committed<Outcome>> {
        let (reply, wait) = sync_channel(1);
        match group {
            Group::UnstoredMembers(_) | Group::PackRecords(_) => {
                self.send_capture(Capture::Commit(Box::new(group), reply))
            }
            Group::RestoredRequest(_)
            | Group::RestoredAnnotation { .. }
            | Group::PackAuthored(_) => self.send_restored(Queue::Authored, group, reply),
            Group::PackQueries(_) => self.send_restored(Queue::Queries, group, reply),
        }?;
        wait.recv()
            .map_err(|std::sync::mpsc::RecvError| self.0.gone())?
    }

    fn send_restored(&self, queue: Queue, group: Group, reply: Reply) -> Result<()> {
        self.signal(queue)
            .locked()
            .as_ref()
            .ok_or_else(|| self.0.gone())?
            .send(Signal::Restored(Box::new(group), reply))
            .map_err(|std::sync::mpsc::SendError(..)| self.0.gone())
    }

    /// Records container entries no stored input carries: the refused
    /// members of an import and the directories of a container none of
    /// whose members was stored, so the container's listing is whole.
    pub fn record_unstored_members(&self, members: Vec<crate::UnstoredMember>) -> Result<Position> {
        Ok(self.commit(Group::UnstoredMembers(members))?.position)
    }

    /// Waits until every capture group handed over before is committed.
    pub fn flush(&self) -> Result<()> {
        let (reply, wait) = sync_channel(1);
        self.send_capture(Capture::Flush(reply))?;
        wait.recv()
            .map_err(|std::sync::mpsc::RecvError| self.0.gone())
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

    /// Commits a line step and its exact result association together.
    pub fn submit_step(
        &self,
        submission: CheckedRequest<StepWrite>,
        step: polylogue_model::authored::LineStep,
    ) -> WriteOutcome {
        self.submit_user(submission, Some(step), None)
    }

    pub(crate) fn submit_user(
        &self,
        submission: CheckedRequest<StepWrite>,
        step: Option<polylogue_model::authored::LineStep>,
        limit: Option<&crate::read::limit::ReadLimit>,
    ) -> WriteOutcome {
        self.0.location.write_hold().check()?;
        let slot = self.0.users.reserve(limit)?;
        let (reply, wait) = sync_channel(1);
        slot.push(UserMsg::Request(Box::new(submission), step, reply))?;
        self.wake(Queue::Authored);
        wait.recv()
            .map_err(|std::sync::mpsc::RecvError| self.0.gone())?
    }

    /// [`Self::submit`] with no limit, answering only the outcome.
    pub fn user(&self, submission: impl Into<CheckedRequest>) -> Result<UserOutcome> {
        self.submit(submission, None)
            .map(|committed| committed.outcome.outcome)
    }

    /// Queues a user request without waiting for its commit or for room. A
    /// full queue hands the complete submission back as [`SubmitOutcome::Full`].
    pub fn try_submit(&self, submission: impl Into<CheckedRequest>) -> Result<SubmitOutcome> {
        self.0.location.write_hold().check()?;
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
            Err(_) => Err(self.0.gone()),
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
        self.0.location.write_hold().check()?;
        let submission = submission.into();
        if !is_delivery(&submission.request.write) {
            return Err(StoreError::Internal(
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
            .map_err(|error| match error {
                StoreError::WriterGone => self.0.gone(),
                other => other,
            })?;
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
            events: self.0.archive_commits.clone(),
        }
    }

    pub(crate) fn report(&self) -> &Arc<Mutex<WriteReport>> {
        &self.0.report
    }

    /// The commit numbers committed so far, for the index writer to follow.
    /// Each is published after its commit's sync: a position here is on
    /// disk, while a reader can see a commit before its sync ends.
    pub fn committed_position(&self) -> Position {
        *self.0.followed.locked()
    }

    /// Claim or settle under one authored write lock. No provisional
    /// payload may escape through the reply.
    pub fn consume(
        &self,
        request: UserRequest<MailRequest>,
        parent: Option<Arc<ParentLifetime>>,
    ) -> Result<Taken> {
        self.0.location.write_hold().check()?;
        let (reply, wait) = sync_channel(1);
        self.send_user(
            Queue::Authored,
            UserMsg::Consume(Box::new(request), parent, reply),
        )?;
        wait.recv()
            .map_err(|std::sync::mpsc::RecvError| self.0.gone())?
    }

    pub fn pending_mail(
        &self,
        resumes: bool,
        sessions: Option<&[polylogue_model::SessionId]>,
    ) -> Result<Vec<(String, String)>> {
        crate::user_writes::pending(&self.authored_reads()?, resumes, sessions)
    }

    /// Rebuild the observer on startup from committed local anchors.
    pub fn transcript_watches(&self) -> Result<Vec<crate::user_writes::TranscriptWatch>> {
        let conn = self.authored_reads()?;
        let mut stmt = conn.prepare_cached(
            "SELECT d.recipient_id,d.id,e.channel,e.detail FROM authored.delivery_event e
             JOIN authored.delivery d ON d.id=e.delivery
             WHERE d.execution='live' AND d.recipient_kind='session' AND e.outcome='tracking'
               AND e.channel IN ('hook','inbox')
               AND EXISTS (SELECT 1 FROM authored.delivery_event claim WHERE claim.delivery=d.id
                           AND claim.outcome='unknown' AND claim.channel=e.channel)
               AND NOT EXISTS (SELECT 1 FROM authored.delivery_event newer WHERE newer.delivery=d.id
                           AND newer.outcome='tracking' AND newer.commit_number>e.commit_number)
               AND NOT EXISTS (SELECT 1 FROM authored.delivery_event done WHERE done.delivery=d.id
                                AND done.outcome IN ('closed','in_conversation','not_sent'))
             ORDER BY e.commit_number",
        )?;
        Ok(stmt
            .query_map([], |r| {
                Ok(crate::user_writes::TranscriptWatch {
                    session: r.get(0)?,
                    delivery: r.get(1)?,
                    channel: r.get(2)?,
                    anchor: r.get(3)?,
                })
            })?
            .collect::<rusqlite::Result<_>>()?)
    }

    /// The committed request `id` with the deliveries it made, each with
    /// every event so far. Acts and retries are described by it.
    pub fn accepted_act(&self, id: &str) -> Result<Option<AcceptedAct>> {
        let conn = self.authored_reads()?;
        let Some(receipt) = crate::authored_records::stored_request(&conn, id)? else {
            return Ok(None);
        };
        let deliveries = crate::user_writes::literal_deliveries(&receipt.request)
            .iter()
            .map(|change| crate::authored_records::delivery_from(&conn, &change.delivery.id))
            .collect::<Result<_>>()?;
        Ok(Some(AcceptedAct {
            request: receipt.request,
            deliveries,
        }))
    }

    /// One committed delivery with every event so far.
    pub fn delivery(&self, id: &str) -> Result<Option<polylogue_model::authored::DeliveryRecord>> {
        crate::authored_records::known_delivery(&self.authored_reads()?, id)
    }

    /// The deliveries of the send `id` accepted when its message and each
    /// delivery were requests of their own, `ID-message` or `ID-N-message`
    /// and `ID-N` or `ID-N-M`.
    pub fn separate_deliveries(
        &self,
        id: &str,
    ) -> Result<Vec<polylogue_model::authored::DeliveryRecord>> {
        use crate::row::Rows as _;
        let conn = self.authored_reads()?;
        // `.` follows `-` in byte order.
        let ids = conn.values::<String>(
            "SELECT id FROM authored.delivery WHERE id>?1||'-' AND id<?1||'.'
               AND event='message' AND json_extract(refs_json,'$[0]') LIKE 'annotation:%-message'
             ORDER BY commit_number",
            [id],
        )?;
        ids.iter()
            .map(|id| crate::authored_records::delivery_from(&conn, id))
            .collect()
    }

    /// The outcomes committed on a delivery, including those recorded while
    /// the index was unavailable.
    pub fn delivery_events(
        &self,
        id: &str,
    ) -> Result<Vec<polylogue_model::authored::DeliveryEvent>> {
        crate::authored_records::delivery_events(&self.authored_reads()?, id)
    }

    /// Has the query writer commit a saved query's objects, and waits.
    fn write_prepared_objects(&self, prepared: query_objects::PreparedObjects) -> Result<()> {
        let (reply, wait) = sync_channel(1);
        self.0
            .query_queue
            .push_unbounded(UserMsg::PreparedObjects(Box::new(prepared), reply))
            .map_err(|error| match error {
                StoreError::WriterGone => self.0.gone(),
                other => other,
            })?;
        self.wake(Queue::Queries);
        wait.recv()
            .map_err(|std::sync::mpsc::RecvError| self.0.gone())?
    }
}

/// A request an act was accepted under ([`ArchiveSender::accepted_act`]).
pub struct AcceptedAct {
    pub request: UserRequest,
    pub deliveries: Vec<polylogue_model::authored::DeliveryRecord>,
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
    /// The connection's page cache, its limit and use.
    cache: Arc<crate::memory::Part>,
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

impl WriterThread {
    fn run_capture(&mut self, rx: &Receiver<Capture>, mut segments: crate::bytes::SegmentHome) {
        let mut idle = crate::archive::Idle::default();
        let mut next = None;
        while let Some(first) = next
            .take()
            .or_else(|| idle.receive(rx, || self.restart_full_log(0)))
        {
            let _busy: crate::timing::TimedStageTimer =
                crate::timing::start_stage(crate::timing::TimedStage::Writer);
            let _doing: crate::activity::ActivityGuard =
                crate::activity::doing("writing captured inputs");
            match first {
                Capture::Admit(first) => {
                    let mut bytes = first.size();
                    let mut jobs = vec![first];
                    // Share one sync across queued originals and decoded bodies.
                    // Never wait on a reader or another submission to form a turn.
                    while jobs.len() < CAPTURE_QUEUE
                        && bytes < 64 << 20
                        && !jobs.last().is_some_and(captured::Submission::live)
                    {
                        match rx.try_recv() {
                            Ok(Capture::Admit(job)) => {
                                bytes = bytes.saturating_add(job.size());
                                jobs.push(job);
                            }
                            Ok(other) => {
                                next = Some(other);
                                break;
                            }
                            Err(_) => break,
                        }
                    }
                    if !self.store_group(&mut segments, jobs) {
                        return;
                    }
                }
                Capture::Commit(group, reply) => self.restore(*group, reply),
                Capture::Flush(reply) => {
                    // The flush barrier has passed even if the waiting thread exited.
                    reply.send(()).ok();
                }
                Capture::Stop => {
                    segments.close();
                    return;
                }
            }
            self.restart_full_log(crate::archive::WAL_AUTOCHECKPOINT);
        }
        segments.close();
    }

    /// The authored or query writer's loop: each signal serves the queue;
    /// a restored record commits in its own transaction.
    fn run_queue(&mut self, rx: &Receiver<Signal>, queue: Queue) {
        let mut idle = crate::archive::Idle::default();
        while let Some(signal) = idle.receive(rx, || self.restart_full_log(0)) {
            let _busy: crate::timing::TimedStageTimer =
                crate::timing::start_stage(crate::timing::TimedStage::Writer);
            let _doing: crate::activity::ActivityGuard = crate::activity::doing(match queue {
                Queue::Authored => "writing authored records",
                Queue::Queries => "writing query records",
            });
            self.serve_users(queue);
            match signal {
                Signal::Wake => {}
                Signal::Restored(group, reply) => {
                    self.restore(*group, reply);
                    self.serve_users(queue);
                }
                Signal::Stop => break,
            }
            self.restart_full_log(crate::archive::WAL_AUTOCHECKPOINT);
        }
        // Writes accepted before the stop commit.
        self.serve_users(queue);
    }

    fn restore(&mut self, group: Group, reply: Reply) {
        let result = match group {
            Group::RestoredRequest(prepared) => {
                self.restore_request(*prepared).map(|committed| Committed {
                    position: committed.position,
                    outcome: Outcome::Restored(committed.outcome),
                })
            }
            Group::UnstoredMembers(members) => {
                self.record_unstored(members).map(|position| Committed {
                    position,
                    outcome: Outcome::Recorded,
                })
            }
            Group::PackRecords(records) => {
                self.admit_records(&records).map(|committed| Committed {
                    position: committed.position,
                    outcome: Outcome::Admitted(committed.outcome),
                })
            }
            Group::PackAuthored(records) => {
                self.admit_restored(&records, crate::completion::CommittedParts::AUTHORED)
            }
            Group::PackQueries(records) => {
                self.admit_restored(&records, crate::completion::CommittedParts::QUERY_RECORDS)
            }
            Group::RestoredAnnotation { fact, import } => self
                .restore_annotation(*fact, import)
                .map(|committed| Committed {
                    position: committed.position,
                    outcome: Outcome::Restored(committed.outcome),
                }),
        };
        // A restored group stays committed after the caller disconnects.
        reply.send(result).ok();
    }

    /// Records container entries no stored input carries, in one commit.
    fn record_unstored(&mut self, members: Vec<crate::UnstoredMember>) -> Result<Position> {
        if members.is_empty() {
            return self.position();
        }
        let tx = self.begin()?;
        let seq = self.bump(&tx)?;
        for member in &members {
            self.stop.check()?;
            member.record(&tx, seq)?;
        }
        self.commit_capture(tx, seq)
    }

    /// Admits records of a pack in one commit, and answers what each became.
    /// Records that are all here already make no commit.
    fn admit_records(
        &mut self,
        group: &crate::pack::PackRecords,
    ) -> Result<Committed<Vec<crate::pack::Outcome>>> {
        let blobs = self.shared.location.blobs()?;
        let tx = self.begin()?;
        let seq = self.bump(&tx)?;
        let before = tx.total_changes();
        let outcome = group.admit(&tx, &blobs, seq)?;
        let position = if tx.total_changes() == before {
            tx.rollback()?;
            self.position()?
        } else {
            self.commit_capture(tx, seq)?
        };
        Ok(Committed { position, outcome })
    }

    /// Admits records of a pack into this writer's file in one commit.
    fn admit_restored(
        &self,
        records: &[crate::pack::Record],
        what: crate::completion::CommittedParts,
    ) -> Result<Committed<Outcome>> {
        let mut tx = self.begin()?;
        let number = self.bump(&tx)?;
        let before = tx.total_changes();
        let mut outcomes = Vec::with_capacity(records.len());
        for record in records {
            self.stop.check()?;
            outcomes.push(crate::pack::admit(&mut tx, record, number)?);
        }
        crate::fault::check("pack.restored", self.schema.name())?;
        let position = if tx.total_changes() == before {
            tx.rollback()?;
            self.position()?
        } else {
            self.commit(tx, number, what)?
        };
        Ok(Committed {
            position,
            outcome: Outcome::Admitted(outcomes),
        })
    }

    /// The position as it stands, for a request that writes nothing.
    fn position(&self) -> Result<Position> {
        Ok(*self.shared.followed.locked())
    }

    /// Take the SQLite write lock before reading the head of this file.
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
        crate::snapshot_lock::commit(tx, &self.shared.location.paths, self.schema)?;
        Ok(self.publish(number, what))
    }

    fn commit_selected(
        &self,
        tx: rusqlite::Transaction<'_>,
        number: i64,
        what: crate::completion::CommittedParts,
        selected: &saved::Selection,
    ) -> Result<Position> {
        let archive = &self.shared.location;
        crate::fault::check("write.before_publication", self.schema.name())?;
        crate::snapshot_lock::commit_checked(tx, &archive.paths, self.schema, || {
            selected.check(archive)
        })?;
        Ok(self.publish(number, what))
    }

    fn publish(&self, number: i64, what: crate::completion::CommittedParts) -> Position {
        let position = {
            let mut followed = self.shared.followed.locked();
            *followed = followed.with(self.schema, number as u64);
            *followed
        };
        self.shared.report.locked().transactions += 1;
        self.shared.archive_commits.committed(what);
        self.shared.commits.committed(what);
        position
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
                UserMsg::Consume(request, parent, reply) => {
                    let result = self
                        .check_user_parent(&request.id, parent.as_deref())
                        .and_then(|()| self.consume(*request));
                    // Consuming a request is independent of the lifetime of its caller.
                    reply.send(result).ok();
                }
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
                            self.write_user(
                                &mut index,
                                request,
                                scope.as_ref(),
                                preparation.as_ref(),
                                step.as_ref(),
                            )
                        });
                    if matches!(result, Err(StoreError::ScopeChanged)) {
                        index = None;
                    }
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
                UserMsg::QueryObjects(objects, parent, reply) => {
                    let id = objects.last().map(|object| object.id.to_string());
                    let result = self
                        .check_user_parent(id.as_deref().unwrap_or(""), parent.as_deref())
                        .and_then(|()| self.write_query_objects(&objects));
                    // Object writes are final even when the requester stopped waiting.
                    reply.send(result).ok();
                }
                UserMsg::QueryRun(objects, run, parent, reply) => {
                    if let Err(error) = self.check_user_parent(run.id.as_str(), parent.as_deref()) {
                        // Parent cancellation can also close the reply channel.
                        reply.send(Err(error)).ok();
                        continue;
                    }
                    let result = self.write_query_run(&objects, &run, None);
                    if let Err(error) = &result {
                        self.failed(format_args!("query run {}", run.id), error);
                    }
                    // Any failure was recorded above, even for a cancelled caller.
                    reply.send(result).ok();
                }
                UserMsg::QueryRunOutcome(outcome, reply) => {
                    let result = self.write_query_run_outcome(&outcome);
                    if let Err(error) = &result {
                        self.failed(format_args!("query run outcome {}", outcome.run), error);
                    }
                    // The outcome has already been recorded independently of the waiter.
                    reply.send(result).ok();
                }
                UserMsg::History(history, reply) => {
                    let result = self
                        .check_user_parent(history.run.id.as_str(), None)
                        .and_then(|()| {
                            self.write_query_run(
                                &history.objects,
                                &history.run,
                                Some(&history.outcome),
                            )
                        });
                    if let Err(error) = &result {
                        self.failed(format_args!("query history {}", history.run.id), error);
                    }
                    // A reader can finish before the asynchronous history write.
                    reply.send(result).ok();
                }
                UserMsg::PreparedObjects(prepared, reply) => {
                    // Finish the transfer even if the authored writer has shut down.
                    reply.send(self.write_prepared_objects(*prepared)).ok();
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

    fn consume(&self, request: UserRequest<MailRequest>) -> Result<Taken> {
        use crate::user_writes::Mailbox;
        if matches!(
            request.write.action,
            Mailbox::Mail { .. } | Mailbox::Standing { .. }
        ) && request.authorship.via != polylogue_model::authorship::Channel::Hook
        {
            return Err(StoreError::Invalid(
                "only a hook may take mail or permission".into(),
            ));
        }
        let tx = self.begin()?;
        // The first event owns the hook invocation. A retry must not
        // advance to a different permission or reveal an old body.
        if crate::authored_records::stored_request(&tx, &request.id)?.is_some() {
            return Err(StoreError::Conflict(request.id));
        }
        let taken = request.write.select(&tx)?;
        let mut number = None;
        let facts = request.write.facts();
        for id in &taken.changed {
            for fact in &facts {
                let event = UserRequest {
                    id: if number.is_some() {
                        crate::user_writes::new_request_id()
                    } else {
                        request.id.clone()
                    },
                    machine: request.machine.clone(),
                    authorship: request.authorship.clone(),
                    at: request.at,
                    write: UserWrite::delivery_event(id, fact.clone()),
                };
                number = Some(self.append_event(&tx, &event)?);
            }
        }
        if let Some(number) = number {
            crate::fault::check("write.before_publication", &request.id)?;
            self.commit(tx, number, crate::completion::CommittedParts::AUTHORED)?;
        }
        Ok(taken)
    }

    // Each portable request captures the rows at its own logical position.
    // Publish only the final position, after the entire transaction commits.
    fn append_event(&self, tx: &rusqlite::Transaction<'_>, event: &UserRequest) -> Result<i64> {
        crate::authored_records::lines::require_independent(tx, event)?;
        let number = self.bump(tx)?;
        crate::user_writes::apply_resolving(
            tx,
            tx,
            event,
            number,
            crate::user_writes::Preparation::plain(None),
        )?;
        Ok(number)
    }

    fn write_user(
        &self,
        index: &mut Option<saved::Source>,
        request: UserRequest<StepWrite>,
        scope: Option<&crate::ReadScopeToken>,
        preparation: Option<&crate::user_writes::PreparationContext>,
        step: Option<&polylogue_model::authored::LineStep>,
    ) -> WriteOutcome {
        use crate::authored_records::lines;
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
            if let Some(receipt) =
                lines::step(&self.conn, step, &request.machine, &request.authorship)?
            {
                return crate::user_state::committed(&self.conn, &receipt);
            }
        }
        let UserRequest {
            id,
            machine,
            authorship,
            at,
            write,
        } = request;
        let append_id = match (&write, step) {
            (StepWrite::Append(_), Some(step)) => Some(step.request_id()),
            (StepWrite::Append(_), None)
                if authorship.via == polylogue_model::authorship::Channel::Markup =>
            {
                Some(id.clone())
            }
            _ => None,
        };
        let concrete = |write| UserRequest {
            id,
            machine,
            authorship,
            at,
            write,
        };
        let (request, tx, reused_page) = match write {
            StepWrite::Ready(write) => {
                let request = concrete(write);
                if step.is_none() {
                    lines::require_independent(&self.conn, &request)?;
                }
                (request, self.begin()?, None)
            }
            StepWrite::Append(append) => {
                let append_id = append_id.ok_or_else(|| {
                    StoreError::internal("a Page append requires an accepted line or source marker")
                })?;
                let tx = self.begin()?;
                let (annotations, reused) =
                    crate::annotations::pages::append(&tx, &append_id, append)?;
                (concrete(UserWrite::Assert { annotations }), tx, reused)
            }
        };
        scoped::require_current(&location, scope)?;
        if let Some(known) = crate::authored_records::known_request(&tx, &request)? {
            let mut replay = crate::user_state::committed(&tx, &known)?;
            tx.rollback()?;
            scoped::require_current(&location, scope)?;
            replay.position = self.position()?.with(self.schema, replay.position.authored);
            return Ok(replay);
        }
        if matches!(request.write, UserWrite::ResolveLine { .. }) {
            lines::require_clear(&tx, &request)?;
        }
        let previous = match &request.write {
            UserWrite::Deliver(delivery) if delivery.channel.is_some() => {
                match (&delivery.recipient_id, &delivery.control) {
                    (
                        Some(session),
                        Some(polylogue_model::delivery::Control::Answer {
                            request, standing, ..
                        }),
                    ) => crate::context::earlier_answer(&tx, session, request, *standing)?,
                    _ => None,
                }
            }
            _ => None,
        };
        let mut number = self.bump(&tx)?;
        if index.is_none() {
            *index = Some(saved::Source::open(&location)?);
        }
        let (selected, source) = index
            .as_ref()
            .expect("opened index reads")
            .pin(&location, scope)?;
        crate::fault::check("write.source_pinned", &request.id)?;
        let mut pending = crate::selection::ProvisionalQueries::default();
        let outcome = crate::user_writes::apply_resolving(
            &tx,
            &source,
            &request,
            number,
            crate::user_writes::Preparation {
                reused_page: reused_page.as_deref(),
                submission: preparation.and_then(|context| context.submission.as_ref()),
                saved: preparation.map(|context| {
                    crate::annotations::SavedPreparation::new(&source, &tx, context, &mut pending)
                }),
            },
        )?;
        if let Some(selected) = previous {
            // Never expose a losing standing answer, even briefly.
            let mut refusal = request.clone();
            refusal.id = crate::user_writes::new_request_id();
            refusal.write = UserWrite::delivery_event(
                &request.id,
                polylogue_model::authored::DeliveryFacts::not_sent(
                    polylogue_model::delivery::NotSentReason::AlreadyAnswered {
                        delivery: selected,
                    },
                    None,
                ),
            );
            number = self.append_event(&tx, &refusal)?;
        }
        selected.check(&location)?;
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
        source.rollback()?;
        let objects = pending.into_objects();
        if !objects.is_empty() {
            crate::fault::check("write.before_definitions", &request.id)?;
            ArchiveSender(Arc::clone(&self.shared)).write_prepared_objects(
                query_objects::PreparedObjects {
                    selected: selected.clone(),
                    objects,
                },
            )?;
        }
        let position = self.commit_selected(
            tx,
            number,
            crate::completion::CommittedParts::AUTHORED,
            &selected,
        )?;
        Ok(Committed { position, outcome })
    }

    /// Keep a small, already synced query log across gaps between reads.
    /// Even a tiny checkpoint can wait on unrelated disk traffic, blocking
    /// the next question and its history on their only writer.
    fn restart_full_log(&mut self, limit: i64) {
        if self.stop.is_cancelled() {
            return;
        }
        let path = self.schema.path(&self.shared.location.paths);
        let schema = self.schema.name();
        let wait = std::time::Duration::from_millis(100);
        let result = if limit == 0 && self.schema == ArchiveSchema::Queries {
            super::restart_log_over(&mut self.conn, schema, &path, super::WAL_FILE_LIMIT, wait)
        } else {
            super::restart_full_log(&mut self.conn, schema, &path, limit, wait)
        };
        if let Err(error) = result {
            // A failed checkpoint loses nothing: the log stays and is copied
            // by a later one.
            crate::log!(error, "archive writer: checkpoint: {error}");
        }
        if limit == 0 {
            crate::archive::shrink_memory(&self.conn);
        }
        self.cache.sample_cache(&self.conn);
    }
}

#[cfg(test)]
pub(crate) mod tests;
