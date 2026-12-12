//! Captured bytes reach the index in the one order the two writers need:
//! their blobs are put into the byte store ([`crate::bytes`]), their input,
//! revision, extent and observation rows commit in the archive
//! ([`crate::archive::writer`]), and only then are their parsed rows handed
//! to the index writer, as parses of stored bytes. The first two steps run
//! on the capture thread: a group handed over returns at once, and the
//! groups waiting together, up to [`CAPTURE_BYTES`] of new bytes, share one
//! segment sync and one archive commit. An atomic group is stored alone; a
//! merged group that fails is stored again group by group, so one bad group
//! costs only itself.
use super::*;
use crate::archive::writer::agreement::{self, Agreement};
use crate::archive::writer::{ArchiveSender, Committed as ArchiveCommit, Group, Outcome, Position};
use crate::staging::{PreparedBatch, PreparedBytes, StoredInput};
use std::collections::BTreeMap;
use std::io::Read as _;

/// ParsedGroup rows of bytes the archive has committed, handed to the index
/// writer together. An atomic group's rows commit together or not at all.
/// A group with no rows waits for the index to take in its archive commit.
pub(super) struct ParsedGroup {
    pub batches: Vec<Batch>,
    pub atomic: bool,
    /// Every batch only parses bytes stored before (no capture of new bytes
    /// or a new observation): its rows can be made again from stored bytes,
    /// so a stop may drop them.
    pub replay: bool,
    /// Nobody waits to read its rows at once (catch-up, or a group sent
    /// without a reply): the writer's open batch may stay open after it.
    pub held: bool,
    /// Its sender hands over its next group only after this one commits.
    pub sender_waits: bool,
    pub reply: Reply,
    /// The capture thread that stored the group, told when the index
    /// writer takes the group in ([`CaptureQueue::taken`]).
    pub from_capture: Option<Arc<CaptureQueue>>,
}

impl ParsedGroup {
    /// The index writer has taken the group into a transaction it forms.
    pub(super) fn taken(&mut self) {
        if let Some(capture) = self.from_capture.take() {
            capture.taken();
        }
    }
}

impl Drop for ParsedGroup {
    /// A group dropped before it was taken in (a stop, a writer gone) no
    /// longer keeps the capture thread forming its next commit.
    fn drop(&mut self) {
        self.taken();
    }
}

/// Who waits for a [`ParsedGroup`] group.
pub(super) enum Reply {
    /// Nobody: a failure is reported at the next flush.
    Nobody,
    /// A capture group, answered with where each of its batches is stored:
    /// `stored` for every batch of the group, `positions` naming the batches
    /// whose rows these are.
    Stored {
        stored: Vec<StoredInput>,
        positions: Vec<usize>,
        reply: SyncSender<Vec<Result<Committed>>>,
    },
}

// A package or one consistent database read is one capture group. A pool
// flush may contain several independent file samples.
fn is_atomic_capture_group(items: &[PreparedBatch]) -> bool {
    items.iter().any(|item| {
        crate::container_members::container_of(&item.batch).is_some()
            || item
                .batch
                .observation
                .as_ref()
                .is_some_and(|observation| observation.import.is_some())
            || item
                .batch
                .capture_read
                .as_ref()
                .is_some_and(|capture_read| {
                    capture_read.route == crate::source_read::ReadRoute::ExplicitImport
                        || matches!(
                            capture_read.file_state,
                            Some(crate::source_read::SourceFileState::Database { .. })
                        )
                })
    })
}

impl Batch {
    /// The batch's archive rows without its parsed rows.
    fn archive_rows(&self) -> Self {
        Self {
            input: self.input.clone(),
            change: self.change.clone(),
            observation: self.observation.clone(),
            continues: self.continues,
            new_blob: self.new_blob.clone(),
            blobs: self.blobs.clone(),
            length: self.length,
            parse: Vec::new(),
            release: InFlight::default(),
            capture_read: self.capture_read.clone(),
        }
    }

    /// Whether the batch writes archive rows, beyond naming stored bytes.
    fn stores(&self) -> bool {
        !matches!(self.change, Change::Reparse { .. })
            || self.new_blob.is_some()
            || self.observation.is_some()
    }

    /// This replay needs only the stored chain. Derived attachments or
    /// observations must go through the archive writer first.
    pub(crate) fn replays_stored_bytes(&self) -> bool {
        matches!(self.change, Change::Reparse { .. })
            && self.new_blob.is_none()
            && self.observation.is_none()
            && self.blobs.is_empty()
            && self.capture_read.is_none()
    }

    /// The batch as parsed rows of the stored chain `chain`.
    fn into_parsed(mut self, chain: i64) -> Self {
        self.change = Change::Reparse { chain };
        self.continues = false;
        self.new_blob = None;
        self.observation = None;
        self.blobs.clear();
        self
    }
}

impl WriterSender {
    /// Hands one batch over without waiting for its commit. A batch with
    /// archive rows and parsed rows commits its archive rows first, here; a
    /// failure after the hand-over is reported at the next flush.
    pub fn send(&self, mut batch: Batch) -> Result<()> {
        prepare_batches(&self.index, &mut [&mut batch])?;
        let replay = caught_up_input(&batch);
        if batch.stores() {
            if batch.parse.is_empty() {
                return self.archive.hand_over(Group::Captured {
                    batches: vec![batch],
                    added: Default::default(),
                    agreements: Vec::new(),
                    atomic: false,
                    staged: Default::default(),
                });
            }
            let committed = self.archive.commit(Group::Captured {
                batches: vec![batch.archive_rows()],
                added: Default::default(),
                agreements: Vec::new(),
                atomic: false,
                staged: Default::default(),
            })?;
            let Outcome::Stored(stored) = committed.outcome else {
                return Err(StoreError::internal("a captured group restored a record"));
            };
            let chain = stored
                .first()
                .or_internal("a captured batch was not stored")?
                .chain;
            batch = batch.into_parsed(chain);
        }
        self.index
            .send(IndexWriterMessage::Batch(ParsedGroup {
                batches: vec![batch],
                atomic: false,
                replay,
                held: true,
                sender_waits: false,
                reply: Reply::Nobody,
                from_capture: None,
            }))
            .map_err(|_| StoreError::WriterGone)
    }

    /// Stores a group of batches and their prepared files and waits for
    /// their parsed rows to commit; answers, per batch, where its bytes are
    /// stored and what its parse committed.
    pub fn store_group(&self, group: Vec<PreparedBatch>) -> Result<Vec<Result<Committed>>> {
        self.enqueue(group, false, Waits::Reader)?
            .recv()
            .map_err(|_| StoreError::WriterGone)
    }

    /// Commits original bytes and their observations without waiting for
    /// the index to follow. Only groups without derived rows can use this.
    pub fn admit_group(
        &self,
        group: Vec<PreparedBatch>,
    ) -> Result<ArchiveCommit<Vec<Result<StoredInput>>>> {
        if group.iter().any(|item| !item.batch.parse.is_empty()) {
            return Err(StoreError::internal(
                "archive admission cannot carry parsed rows",
            ));
        }
        if group.is_empty() {
            return Ok(ArchiveCommit {
                position: Position::default(),
                outcome: Vec::new(),
            });
        }
        let (reply, wait) = sync_channel(1);
        self.capture.hand(CaptureJob {
            index: self.index.clone(),
            atomic: is_atomic_capture_group(&group),
            group,
            replay: false,
            live: true,
            reply: CaptureReply::Archive(reply),
        })?;
        wait.recv().map_err(|_| StoreError::WriterGone)
    }

    /// Puts the group's files and commits its archive rows, then hands its
    /// parsed rows to the index writer; the receiver answers once they are
    /// committed, with where each batch is stored. ParsedGroup rows of independent
    /// inputs that are refused together are written again batch by batch, so
    /// one bad batch costs only itself; one capture group (a package, one
    /// consistent database read) succeeds or fails as a whole. `waits` says
    /// who waits for the commit, which decides when the index writer's open
    /// batch commits (docs/architecture.md, index commits).
    pub fn enqueue_group(
        &self,
        group: Vec<PreparedBatch>,
        waits: Waits,
    ) -> Result<Receiver<Vec<Result<Committed>>>> {
        self.enqueue(group, false, waits)
    }

    /// Tells the index writer that its senders have nothing more on the
    /// way: an open batch commits now instead of waiting for more.
    pub fn nothing_coming(&self) {
        if let Ok(wake) = self.index.wake.lock()
            && let Some(wake) = wake.as_ref()
        {
            let _ = wake.try_send(IndexWriterMessage::NothingComing);
        }
    }

    /// As [`Self::enqueue_group`], for a live input's group: the capture
    /// thread closes the commit it is forming when this group arrives, and
    /// the index writer commits its open batch with it, so a live change
    /// waits for at most the groups already taken.
    pub fn enqueue_live_group(
        &self,
        group: Vec<PreparedBatch>,
    ) -> Result<Receiver<Vec<Result<Committed>>>> {
        self.enqueue(group, true, Waits::Reader)
    }

    fn enqueue(
        &self,
        mut group: Vec<PreparedBatch>,
        live: bool,
        waits: Waits,
    ) -> Result<Receiver<Vec<Result<Committed>>>> {
        let mut batches: Vec<_> = group.iter_mut().map(|item| &mut item.batch).collect();
        prepare_batches(&self.index, &mut batches)?;
        let (reply, wait) = sync_channel(1);
        if group.is_empty() {
            let _ = reply.send(Vec::new());
            return Ok(wait);
        }
        let atomic = is_atomic_capture_group(&group);
        let replay = group.iter().all(|item| caught_up_input(&item.batch));
        self.capture.hand(CaptureJob {
            index: self.index.clone(),
            group,
            atomic,
            replay,
            live,
            reply: CaptureReply::Index { waits, reply },
        })?;
        Ok(wait)
    }
}

/// A group handed to the capture thread, with who waits for it.
pub(super) struct CaptureJob {
    index: Arc<WriterQueue>,
    group: Vec<PreparedBatch>,
    atomic: bool,
    replay: bool,
    /// A live input's group: it closes the commit being formed.
    live: bool,
    reply: CaptureReply,
}

enum CaptureReply {
    Archive(SyncSender<ArchiveCommit<Vec<Result<StoredInput>>>>),
    Index {
        waits: Waits,
        reply: SyncSender<Vec<Result<Committed>>>,
    },
}

/// Who waits for a group's rows to commit in the index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Waits {
    /// A caller that reads them at once: the index writer's open batch
    /// commits with the group.
    Reader,
    /// Their sender, which hands over its next group only after this one
    /// commits (an export's deliveries, a database capture's batches): the
    /// batch commits once the writer has taken everything that was waiting.
    Sender,
    /// Nobody (catch-up): they commit with the batch, and the group is
    /// answered once its rows are written into it. A flush waits for the
    /// commit and reports a batch that did not commit.
    Nobody,
}

impl CaptureJob {
    /// The decoded size of the bytes the group puts.
    fn new_bytes(&self) -> u64 {
        self.group
            .iter()
            .flat_map(|item| &item.files)
            .map(PreparedBytes::len)
            .sum()
    }
}

/// New bytes of the groups one capture commit takes together at most.
pub(super) const CAPTURE_BYTES: u64 = 64 << 20;

/// What the capture thread is sent: a group to store, or word that the
/// index writer took in a group it stored.
enum CaptureMessage {
    Job(CaptureJob),
    Taken,
}

/// The capture thread's queue and how many groups it still holds.
#[derive(Default)]
pub(super) struct CaptureQueue {
    sender: Mutex<Option<std::sync::mpsc::Sender<CaptureMessage>>>,
    held: Mutex<usize>,
    /// Groups it stored that the index writer has not taken in yet.
    with_index: Mutex<usize>,
    handed_on: std::sync::Condvar,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl CaptureQueue {
    pub(super) fn start(
        location: &Archive,
        archive: ArchiveSender,
        bytes: Arc<dyn crate::bytes::Bytes>,
    ) -> Result<Arc<Self>> {
        let (sender, receiver) = std::sync::mpsc::channel();
        let capture = Arc::new(Self::default());
        *capture.sender.locked() = Some(sender);
        let writer = CaptureWriter {
            location: location.clone(),
            archive,
            bytes,
            capture: Arc::clone(&capture),
        };
        let thread = polylogue_model::spawn_named("polylogue-capture", move || {
            writer.capture_loop(&receiver);
        })?;
        *capture.thread.locked() = Some(thread);
        Ok(capture)
    }

    fn hand(&self, job: CaptureJob) -> Result<()> {
        let sender = self.sender.locked();
        let sender = sender.as_ref().ok_or(StoreError::WriterGone)?;
        *self.held.locked() += 1;
        sender.send(CaptureMessage::Job(job)).map_err(|failed| {
            *self.held.locked() -= 1;
            drop(failed);
            StoreError::WriterGone
        })
    }

    /// A stored group goes on to the index writer.
    fn handed_to_index(&self) {
        *self.with_index.locked() += 1;
    }

    /// The index writer took in a stored group: the capture thread, which
    /// may be forming its next commit until then, is woken.
    fn taken(&self) {
        let mut with_index = self.with_index.locked();
        *with_index = with_index.saturating_sub(1);
        if *with_index == 0
            && let Some(sender) = self.sender.locked().as_ref()
        {
            let _ = sender.send(CaptureMessage::Taken);
        }
    }

    /// Whether every group it stored has been taken in by the index writer.
    fn index_ready(&self) -> bool {
        *self.with_index.locked() == 0
    }

    fn done(&self, count: usize) {
        let mut held = self.held.locked();
        *held -= count;
        if *held == 0 {
            self.handed_on.notify_all();
        }
    }

    /// Waits until every group handed over so far has gone on to the index
    /// writer (or failed).
    pub(super) fn wait_handed_on(&self) {
        let mut held = self.held.locked();
        while *held > 0 {
            held = polylogue_model::unpoisoned(self.handed_on.wait(held));
        }
    }

    /// Ends the thread after the groups it holds; later groups are refused.
    pub(super) fn stop(&self) {
        drop(self.sender.locked().take());
        if let Some(thread) = self.thread.locked().take() {
            let _ = thread.join();
        }
    }
}

struct CaptureWriter {
    location: Archive,
    archive: ArchiveSender,
    bytes: Arc<dyn crate::bytes::Bytes>,
    capture: Arc<CaptureQueue>,
}

impl CaptureWriter {
    /// Each commit takes every group waiting, up to [`CAPTURE_BYTES`] of
    /// new bytes, and goes on taking groups as they arrive while the index
    /// writer has not yet taken in the groups this thread stored before: the
    /// index could not read the new groups' rows any sooner, so they share
    /// one segment sync and one `inputs.db` commit. A live or atomic group
    /// closes the commit and is stored next, on its own. Each group's bytes
    /// are synced and its rows committed before its parsed rows go on and
    /// before it is answered, as before.
    fn capture_loop(&self, receiver: &std::sync::mpsc::Receiver<CaptureMessage>) {
        let mut next = None;
        let mut archive_reads = None;
        loop {
            let first = match next.take() {
                Some(job) => job,
                None => match receiver.recv() {
                    Ok(CaptureMessage::Job(job)) => job,
                    Ok(CaptureMessage::Taken) => continue,
                    Err(_) => return,
                },
            };
            let mut jobs = vec![first];
            if !jobs[0].atomic && !jobs[0].live {
                let mut bytes = jobs[0].new_bytes();
                let mut take =
                    |message, jobs: &mut Vec<CaptureJob>, next: &mut Option<CaptureJob>| {
                        match message {
                            CaptureMessage::Job(job) if !job.atomic && !job.live => {
                                bytes += job.new_bytes();
                                jobs.push(job);
                                bytes >= CAPTURE_BYTES
                            }
                            CaptureMessage::Job(job) => {
                                *next = Some(job);
                                true
                            }
                            CaptureMessage::Taken => false,
                        }
                    };
                'forming: loop {
                    // Every group waiting now.
                    while let Ok(message) = receiver.try_recv() {
                        if take(message, &mut jobs, &mut next) {
                            break 'forming;
                        }
                    }
                    if self.capture.index_ready() {
                        break;
                    }
                    // The index writer is still busy with earlier groups:
                    // wait for another group or for it to take them in.
                    match receiver.recv() {
                        Ok(message) => {
                            if take(message, &mut jobs, &mut next) {
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
            }
            let count = jobs.len();
            self.store_jobs(jobs, &mut archive_reads);
            self.capture.done(count);
        }
    }

    /// Stores the groups together, then hands each one's parsed rows on. A
    /// failure of the groups together stores each again on its own.
    fn store_jobs(&self, mut jobs: Vec<CaptureJob>, archive_reads: &mut Option<Connection>) {
        if jobs.len() == 1 {
            let job = jobs.pop().expect("one job");
            self.store_job(job, archive_reads);
            return;
        }
        let mut merged: Vec<PreparedBatch> = jobs
            .iter()
            .flat_map(|job| job.group.iter())
            .map(|item| PreparedBatch {
                batch: item.batch.archive_rows(),
                files: item.files.clone(),
            })
            .collect();
        match self.store_rows(&mut merged, false, archive_reads) {
            Ok(committed) => {
                let mut stored = committed.outcome.into_iter();
                for job in jobs {
                    let stored: Vec<StoredInput> = stored.by_ref().take(job.group.len()).collect();
                    self.hand_on(job, committed.position, stored);
                }
            }
            Err(_) => {
                for job in jobs {
                    self.store_job(job, archive_reads);
                }
            }
        }
    }

    fn store_job(&self, mut job: CaptureJob, archive_reads: &mut Option<Connection>) {
        match self.store_rows(&mut job.group, job.atomic, archive_reads) {
            Ok(committed) => self.hand_on(job, committed.position, committed.outcome),
            // A writer that is gone drops the reply: the caller is told the
            // writer is gone, not that its group failed.
            Err(StoreError::WriterGone) => {}
            Err(error) => match job.reply {
                CaptureReply::Archive(reply) => {
                    let _ = reply.send(ArchiveCommit {
                        position: Position::default(),
                        outcome: errors(job.group.len(), error),
                    });
                }
                CaptureReply::Index { reply, .. } => {
                    let _ = reply.send(errors(job.group.len(), error));
                }
            },
        }
    }

    /// Hands a stored group's parsed rows to the index writer.
    fn hand_on(&self, job: CaptureJob, position: Position, stored: Vec<StoredInput>) {
        let (waits, reply) = match job.reply {
            CaptureReply::Archive(reply) => {
                let _ = reply.send(ArchiveCommit {
                    position,
                    outcome: stored.into_iter().map(Ok).collect(),
                });
                return;
            }
            CaptureReply::Index { waits, reply } => (waits, reply),
        };
        let CaptureJob {
            index,
            group,
            atomic,
            replay,
            ..
        } = job;
        let mut parsed = Vec::new();
        let mut positions = Vec::new();
        for (position, (item, stored)) in group.into_iter().zip(&stored).enumerate() {
            // A batch without parsed rows is done with here, which releases it.
            if !item.batch.parse.is_empty() {
                parsed.push(item.batch.into_parsed(stored.chain));
                positions.push(position);
            }
        }
        // A group without parsed rows is answered once the index has taken
        // in what its commit changed (the progress of the chains it stored),
        // as one with parsed rows is once they commit.
        // A writer gone drops the reply: its receiver reports it gone, and
        // the dropped group counts as taken in.
        self.capture.handed_to_index();
        let _ = index.send(IndexWriterMessage::Batch(ParsedGroup {
            batches: parsed,
            atomic,
            replay,
            held: waits != Waits::Reader,
            sender_waits: waits == Waits::Sender,
            reply: Reply::Stored {
                stored,
                positions,
                reply,
            },
            from_capture: Some(Arc::clone(&self.capture)),
        }));
    }

    /// Puts the group's files and commits its archive rows when needed.
    fn store_rows(
        &self,
        group: &mut [PreparedBatch],
        atomic: bool,
        archive_reads: &mut Option<Connection>,
    ) -> Result<ArchiveCommit<Vec<StoredInput>>> {
        if group
            .iter()
            .all(|item| item.files.is_empty() && item.batch.replays_stored_bytes())
        {
            if archive_reads.is_none() {
                *archive_reads = super::open_archive_reads(&self.location).ok();
            }
            let position = self.archive.committed_position();
            if let Some(reads) = archive_reads
                && let Ok(Some(outcome)) = read_replay_receipts(reads, position.inputs, group)
            {
                return self.stored_group(group, ArchiveCommit { position, outcome });
            }
        }
        for item in group.iter() {
            check_files(item, &self.location.root)?;
        }
        let files: Vec<PreparedBytes> = group
            .iter_mut()
            .flat_map(|item| item.files.drain(..))
            .collect();
        // The bytes are synced here; their blob rows commit with the
        // capture rows in one `inputs.db` transaction.
        // Agreements read the new bytes from their encodings: their blob
        // rows are not committed until the capture commit below.
        let encodings: BTreeMap<polylogue_model::BlobHash, PreparedBytes> = files
            .iter()
            .map(|file| (file.hash(), file.clone()))
            .collect();
        let staged = self.bytes.stage_all(files)?;
        staged.put.report(&mut self.archive.report().locked());
        let committed = (|| {
            crate::fault::check("capture.between_put_and_commit", "")?;
            let agreements = self.agreements(group, &encodings, archive_reads)?;
            let rows = crate::archive::writer::Staged {
                extents: staged.extents.clone(),
                end: staged.end.clone(),
            };
            self.archive.commit(Group::Captured {
                batches: group.iter().map(|item| item.batch.archive_rows()).collect(),
                added: Default::default(),
                agreements,
                atomic,
                staged: rows,
            })
        })();
        staged.finish(committed.is_ok())?;
        let committed = committed?;
        let Outcome::Stored(stored) = committed.outcome else {
            return Err(StoreError::internal("a captured group restored a record"));
        };
        self.stored_group(
            group,
            ArchiveCommit {
                position: committed.position,
                outcome: stored,
            },
        )
    }

    /// The source is durable and its parsed rows are about to be handed on.
    fn stored_group(
        &self,
        group: &[PreparedBatch],
        committed: ArchiveCommit<Vec<StoredInput>>,
    ) -> Result<ArchiveCommit<Vec<StoredInput>>> {
        crate::fault::check("capture.after_commit", "")?;
        self.archive.report().locked().batches += group
            .iter()
            .filter(|item| item.batch.parse.is_empty())
            .count() as u64;
        Ok(committed)
    }

    /// For each batch that starts a chain of an input with earlier chains,
    /// the earlier chain its bytes begin like for longest and through which
    /// byte ([`crate::archive::writer::agreement`]). The new bytes are put
    /// already; they are compared here, before the commit, so the archive
    /// writer never reads bytes while user writes wait.
    fn agreements(
        &self,
        group: &[PreparedBatch],
        encodings: &BTreeMap<polylogue_model::BlobHash, PreparedBytes>,
        archive_reads: &mut Option<Connection>,
    ) -> Result<Vec<Option<Agreement>>> {
        let starts: Vec<_> = group
            .iter()
            .enumerate()
            .filter_map(|(position, item)| {
                let b = &item.batch;
                match (
                    &b.new_blob,
                    &b.change,
                    b.continues || b.input.route.is_imported(),
                ) {
                    (Some(blob), Change::First | Change::Rewritten, false) => {
                        Some((position, b.input.id.as_str(), blob))
                    }
                    _ => None,
                }
            })
            .collect();
        let mut agreements = vec![None; group.len()];
        if starts.is_empty() {
            return Ok(agreements);
        }
        if archive_reads.is_none() {
            *archive_reads = Some(super::open_archive_reads(&self.location)?);
        }
        let conn = archive_reads.as_ref().expect("opened archive reads");
        // Most starts have no recorded chain. Look up the latest in one
        // statement for the group before opening any chain histories.
        let mut query = conn.prepare_cached(
            "SELECT (SELECT r.chain FROM inputs.revision r WHERE r.input = chosen.value
                     ORDER BY r.number DESC LIMIT 1)
             FROM json_each(?1) chosen ORDER BY chosen.key",
        )?;
        let inputs: Vec<_> = starts.iter().map(|(_, input, _)| input).collect();
        let latest = query
            .query_map([serde_json::to_string(&inputs)?], |row| row.get(0))?
            .collect::<rusqlite::Result<Vec<Option<i64>>>>()?;
        let mut store = None;
        for ((position, input, new_blob), latest) in starts.into_iter().zip(latest) {
            let Some(latest) = latest else { continue };
            if store.is_none() {
                store = Some(Arc::new(self.location.blobs()?));
            }
            let store = store.as_ref().expect("opened blobs");
            let lengths: BTreeMap<i64, u64> = conn
                .prepare_cached(
                    "SELECT chain, max(length) FROM inputs.revision WHERE input = ?1 GROUP BY chain",
                )?
                .query_map([input], |row| {
                    Ok((row.get(0)?, row.get::<_, i64>(1)?))
                })?
                .map(|row| row.map(|(chain, length)| (chain, length.max(0) as u64)))
                .collect::<rusqlite::Result<_>>()?;
            let catalog = self.location.paths.inputs_db();
            let new_bytes = |mut skip: u64| -> Result<Box<dyn std::io::Read>> {
                let mut reader: Box<dyn std::io::Read> = Box::new(std::io::empty());
                for part in new_blob.parts().filter(|part| part.size > 0) {
                    if skip >= part.size {
                        skip -= part.size;
                        continue;
                    }
                    let mut blob: Box<dyn std::io::Read> = match encodings.get(&part.hash) {
                        Some(encoding) => Box::new(encoding.reader()?),
                        None => Box::new(store.read(&hashed_blobs::Hash(part.hash.0))?),
                    };
                    if skip > 0 {
                        let skipped =
                            std::io::copy(&mut blob.by_ref().take(skip), &mut std::io::sink())?;
                        if skipped != skip {
                            return Err(StoreError::stored_data("prepared byte range missing"));
                        }
                        skip = 0;
                    }
                    reader = Box::new(reader.chain(blob));
                }
                Ok(reader)
            };
            let recorded = agreement::recorded(conn, input)?;
            // Earlier bytes that cannot be read are known to agree on nothing:
            // no agreement is the lower bound that is always true.
            let compared =
                recorded.agreement(Some(latest), new_blob.size, &lengths, |chain, from| {
                    let end = new_blob.size.min(lengths[&chain]);
                    let new = new_bytes(from)?.take(end - from);
                    let stored = crate::blobs::StoredChain::load_on(
                        conn,
                        &catalog,
                        input,
                        chain,
                        from..end,
                    )?;
                    let found = agreement::first_difference(
                        new,
                        stored.reader_from(Arc::clone(store), from)?,
                        from,
                    );
                    stored.release();
                    found
                });
            agreements[position] = Some(match compared {
                Ok(agreement) => agreement,
                Err(StoreError::Stopped) => return Err(StoreError::Stopped),
                Err(_) => Agreement::NONE,
            });
        }
        Ok(agreements)
    }
}

impl WriterSender {
    /// Stores one import's bytes: a batch with an observation and no parsed
    /// rows.
    pub fn store_bytes(&self, file: PreparedBytes, mut batch: Batch) -> Result<StoredInput> {
        if file.owner != self.index.location.root
            || batch.new_blob.is_some()
            || !batch.blobs.is_empty()
            || !batch.parse.is_empty()
            || batch.observation.is_none()
        {
            return Err(StoreError::Invalid(
                "storing bytes takes one private file of this archive and a batch without rows"
                    .into(),
            ));
        }
        batch.new_blob = Some(NewBlob::whole(file.hash(), file.len()));
        self.store_group(vec![PreparedBatch {
            batch,
            files: vec![file],
        }])?
        .pop()
        .or_internal("a stored group answered nothing")?
        .map(|committed| committed.stored)
    }

    /// Stores bytes no input holds as one blob; `file` is the private file
    /// [`crate::Archive::prepare_blob`] wrote for them.
    pub fn store_blob(
        &self,
        new_blob: crate::NewBlob,
        file: Option<PreparedBytes>,
    ) -> Result<BlobHash> {
        let Some(file) = file else {
            let conn = super::open_archive_reads(&self.index.location)?;
            return match crate::blobs::load_extent(&conn, &hashed_blobs::Hash(new_blob.hash.0))? {
                Some(_) => Ok(new_blob.hash),
                None => Err(StoreError::Invalid("new blob has no prepared bytes".into())),
            };
        };
        if file.owner != self.index.location.root
            || file.hash() != new_blob.hash
            || file.len() != new_blob.size
        {
            return Err(StoreError::Invalid(
                "prepared bytes do not match the new blob".into(),
            ));
        }
        let put = self.bytes.put_all(vec![file])?;
        put.report(&mut self.archive.report().locked());
        Ok(new_blob.hash)
    }
}

/// A transaction can be visible in SQLite before the writer syncs its log.
/// Validate every range in one read snapshot covered by the durable position.
fn read_replay_receipts(
    conn: &Connection,
    durable_inputs: u64,
    group: &[PreparedBatch],
) -> Result<Option<Vec<StoredInput>>> {
    let snapshot = conn.unchecked_transaction()?;
    if crate::source::commit_number(&snapshot, crate::source::ArchiveSchema::Inputs)?
        > durable_inputs
    {
        return Ok(None);
    }
    crate::archive::writer::captured::replay_receipts(
        &snapshot,
        group.iter().map(|item| &item.batch),
    )
    .map(Some)
}

/// The activity time an observation or a revision states, as SQL over its
/// row: its file's modification time, else when it was read; never later
/// than when it was read, so a file time in the future is no newer than
/// what is written after the file was seen.
pub(crate) const ACTIVITY_AT: &str = "min(coalesce(file_mtime_ns / 1000000, seen_at), \
     coalesce(seen_at, file_mtime_ns / 1000000))";

/// Takes in what the index keeps of inputs.db commits after `after` through
/// `through`, as of commit `newest` (at least `through`: the commits up to it
/// may be taken in in any order of such ranges, newest first included, and
/// give the same rows) (group `capture_facts`, docs/architecture.md, the
/// index's table groups): each touched input's
/// place in the catch-up order, with its newest activity (the newest
/// message time its parsed export deliveries state; else the file's
/// modification time when the observation has file facts, else the time it
/// was read; never later than the time it was read, so a file time in the
/// future is no newer than what is written after it was seen), and, for an
/// input whose path is a side file of its origin, the
/// file's kind and the session its path names. Upserts only, so taking a
/// commit in again changes nothing.
pub(crate) fn take_in_inputs(tx: &Connection, after: u64, through: u64, newest: u64) -> Result<()> {
    debug_assert!(through <= newest);
    let (after, through, newest) = (after as i64, through as i64, newest as i64);
    tx.prepare_cached(&format!(
        "INSERT INTO catch_up_order(input, format, chain, observed_at)
         SELECT t.input, i.origin,
                coalesce((SELECT r.chain FROM inputs.revision r
                          WHERE r.input = t.input AND r.commit_number <= ?3
                          ORDER BY r.number DESC LIMIT 1), 0),
                coalesce({stated}, max(t.at))
         FROM (SELECT input, {ACTIVITY_AT} AS at FROM inputs.observation
               WHERE commit_number > ?1 AND commit_number <= ?2
               UNION ALL
               SELECT input, {ACTIVITY_AT} FROM inputs.revision
               WHERE commit_number > ?1 AND commit_number <= ?2) t
         JOIN inputs.input i ON i.id = t.input
         WHERE true
         GROUP BY t.input
         ON CONFLICT(input) DO UPDATE SET chain = excluded.chain, format = excluded.format,
             observed_at = CASE WHEN {stated_now} IS NOT NULL THEN excluded.observed_at
                                WHEN excluded.observed_at IS NULL THEN observed_at
                                WHEN observed_at IS NULL THEN excluded.observed_at
                                ELSE max(observed_at, excluded.observed_at) END",
        stated = stated_activity("t.input"),
        stated_now = stated_activity("excluded.input"),
    ))?
    .execute(params![after, through, newest])?;
    // Side files: the newest path each touched input was observed at, as of
    // `newest`. An observation's ID starts with its commit number in
    // fixed-width hex (inputs.sql), so the IDs of commits up to `newest` sort
    // before `newest + 1` in hex. The newest observation of an input in the
    // range is its row with the largest ID there (SQLite takes the other
    // columns from that row); it stands unless the input was observed again
    // after the range, which the input's index entries answer without
    // reading its rows. One pass over the range, never a lookup per
    // observation.
    let observed: Vec<(String, String, Vec<u8>)> = tx
        .prepare_cached(
            "SELECT o.input, i.origin, o.path_bytes, max(o.id) FROM inputs.observation o
             JOIN inputs.input i ON i.id = o.input
             WHERE o.commit_number > ?1 AND o.commit_number <= ?2
             GROUP BY o.input
             HAVING NOT EXISTS (SELECT 1 FROM inputs.observation n
                                WHERE n.input = o.input AND n.id >= printf('%016x', ?2 + 1)
                                  AND n.id < printf('%016x', ?3 + 1))",
        )?
        .query_map(params![after, through, newest], |row| {
            Ok((row.get(0)?, row.get(1)?, row.get(2)?))
        })?
        .collect::<rusqlite::Result<_>>()?;
    let mut side_files_changed = false;
    for (input, origin, path) in observed {
        let path = String::from_utf8_lossy(&path);
        let Some(side) = polylogue_sources::locations::side_file(&origin, &path) else {
            continue;
        };
        let changed = tx
            .prepare_cached(
                "INSERT INTO side_file(input, origin, kind, session_id) VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(input) DO UPDATE SET origin = excluded.origin, kind = excluded.kind,
                 session_id = excluded.session_id
             WHERE side_file.origin <> excluded.origin OR side_file.kind <> excluded.kind
                OR side_file.session_id IS NOT excluded.session_id",
            )?
            .execute(params![
                input,
                // The tool whose file it is: `tool-context` holds every tool's.
                side.tool,
                side.kind.as_str(),
                side.session.as_ref().map(SessionId::to_string),
            ])?;
        side_files_changed |= changed != 0;
    }
    if side_files_changed {
        tx.prepare_cached(
            "INSERT INTO meta(key, value) VALUES (?1, '1')
             ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1",
        )?
        .execute([crate::read::SIDE_FILES_POSITION])?;
    }
    Ok(())
}

/// Sets an input's place in the catch-up order from what its most recent
/// parsed chain states of its activity: the newest message time an
/// export's deliveries state, or, when it states none, the newest time of
/// its file.
pub(crate) fn take_in_stated_activity(
    tx: &Connection,
    inputs: &Connection,
    input: &str,
) -> Result<()> {
    // During parsing the attached files on tx may stay pinned for a whole
    // batch. Only the unit's own snapshot proves the fallback file clock.
    let stated: Option<i64> = tx
        .prepare_cached(&format!("SELECT {}", stated_activity("?1")))?
        .query_row([input], |row| row.get(0))?;
    let at = match stated {
        Some(at) => Some(at),
        None => inputs
            .prepare_cached(&format!(
                "SELECT max(at) FROM (
                SELECT {ACTIVITY_AT} AS at FROM inputs.observation WHERE input = ?1
                UNION ALL
                SELECT {ACTIVITY_AT} FROM inputs.revision WHERE input = ?1)"
            ))?
            .query_row([input], |row| row.get(0))?,
    };
    tx.prepare_cached("UPDATE catch_up_order SET observed_at = ?2 WHERE input = ?1")?
        .execute(params![input, at])?;
    Ok(())
}

/// The activity time the most recent parsed chain of `input` (an SQL
/// expression for its ID) states.
fn stated_activity(input: &str) -> String {
    format!(
        "(SELECT p.stated_activity_at FROM parse_state p JOIN input_key k ON k.pk = p.input_pk
          WHERE k.id = {input} AND p.state = 'parsed'
          ORDER BY coalesce(p.latest_revision, p.chain) DESC LIMIT 1)"
    )
}

/// Takes in how recent each parsed chain is after inputs.db commits `after`
/// through `through` ([`crate::parse_state::take_in_latest_revision`]): a
/// new revision of a chain, an append or a rewrite back to its bytes, makes
/// it its input's latest. Returns the inputs whose parsed chains changed
/// their order by recency; what they state is composed again, as a chain
/// that became more recent than another shows other parses.
pub(crate) fn take_in_revisions(tx: &Connection, after: u64, through: u64) -> Result<Vec<i64>> {
    let chains: Vec<(i64, i64)> = tx
        .prepare_cached(
            "SELECT DISTINCT k.pk, r.chain FROM inputs.revision r JOIN input_key k ON k.id = r.input
             JOIN parse_state p ON p.input_pk = k.pk AND p.chain = r.chain
             WHERE r.commit_number > ?1 AND r.commit_number <= ?2",
        )?
        .query_map(params![after as i64, through as i64], |row| {
            <(i64, i64)>::try_from(row)
        })?
        .collect::<rusqlite::Result<_>>()?;
    // The input's parsed chains, most recent first: composition shows each
    // thing from the most recent chain that states it.
    let current = |input_pk: i64| -> Result<Vec<i64>> {
        Ok(tx
            .prepare_cached(
                "SELECT chain FROM parse_state WHERE input_pk = ?1 AND state = 'parsed'
                 ORDER BY coalesce(latest_revision, chain) DESC, chain DESC",
            )?
            .query_map([input_pk], |row| row.get(0))?
            .collect::<rusqlite::Result<_>>()?)
    };
    let mut before = BTreeMap::new();
    for &(input_pk, _) in &chains {
        if let std::collections::btree_map::Entry::Vacant(entry) = before.entry(input_pk) {
            entry.insert(current(input_pk)?);
        }
    }
    for &(input_pk, chain) in &chains {
        crate::parse_state::take_in_latest_revision(tx, input_pk, chain)?;
    }
    // An append moves its own chain's revision and leaves the chains in
    // their order; only a change of that order shows other parses.
    let mut moved = Vec::new();
    for (input_pk, was) in before {
        if current(input_pk)? != was {
            moved.push(input_pk);
        }
    }
    Ok(moved)
}

impl WriterSender {
    /// Replaces the stored file census with `counts` ([`crate::run_state`]):
    /// replies use it, marked as from the previous run, after a start until
    /// the first new census is in. Sent without waiting; a failure is logged.
    pub fn record_file_census(&self, counts: crate::read::FileCounts) {
        if self.index.send(IndexWriterMessage::Census(counts)).is_err() {
            crate::log!(warning, "writer: file census: the writer has stopped");
        }
    }

    /// Tells the writer that catch-up has walked every input with nothing
    /// pending, so the index's first fill has finished
    /// ([`crate::index::file::clear_start`]). Sent without waiting.
    pub fn index_filled(&self) {
        if self.index.send(IndexWriterMessage::Filled).is_err() {
            crate::log!(warning, "writer: index start: the writer has stopped");
        }
    }

    /// Stores finished stages' rates for later estimates (`stage_run`),
    /// keeping the latest 20 of each stage. Sent without waiting.
    pub fn record_stage_runs(&self, runs: Vec<crate::activity::StageRun>) {
        if runs.is_empty() {
            return;
        }
        if self
            .index
            .send(IndexWriterMessage::StageRuns(runs))
            .is_err()
        {
            crate::log!(warning, "writer: stage runs: the writer has stopped");
        }
    }
}

/// Stores stage runs, keeping the latest 20 of each stage.
pub(super) fn write_stage_runs(tx: &Connection, runs: &[crate::activity::StageRun]) -> Result<()> {
    let mut insert = tx.prepare_cached(
        "INSERT INTO stage_run(name, unit, done, seconds, ended_at) VALUES (?1, ?2, ?3, ?4, ?5)",
    )?;
    for run in runs {
        insert.execute(params![
            run.name,
            polylogue_model::StoredName::as_str(run.unit),
            i64::try_from(run.done).unwrap_or(i64::MAX),
            run.seconds,
            run.ended_at
        ])?;
    }
    drop(insert);
    tx.execute(
        "DELETE FROM stage_run WHERE id IN (
             SELECT id FROM (SELECT id, row_number() OVER (PARTITION BY name ORDER BY ended_at DESC, id DESC) AS n
                             FROM stage_run) WHERE n > 20)",
        [],
    )?;
    Ok(())
}

/// What a batch's private files must satisfy before any of them is put.
fn check_files(item: &PreparedBatch, root: &std::path::Path) -> Result<()> {
    let b = &item.batch;
    let parts = || b.new_blob.iter().chain(&b.blobs).flat_map(NewBlob::parts);
    for new_blob in parts() {
        if !item
            .files
            .iter()
            .any(|file| file.hash() == new_blob.hash && file.len() == new_blob.size)
        {
            return Err(StoreError::Invalid(
                "a file new_blob has no private file".into(),
            ));
        }
    }
    for file in &item.files {
        if file.owner != root {
            return Err(StoreError::Invalid(
                "a private file belongs to another archive".into(),
            ));
        }
        if !parts().any(|new_blob| new_blob.hash == file.hash() && new_blob.size == file.len()) {
            return Err(StoreError::Invalid(
                "a private file belongs to no new_blob of its batch".into(),
            ));
        }
    }
    Ok(())
}

fn errors<T>(count: usize, error: StoreError) -> Vec<Result<T>> {
    if count == 1 {
        return vec![Err(error)];
    }
    (0..count).map(|_| Err(error.for_group_member())).collect()
}

/// The answer for a batch whose bytes are `stored` and whose rows `error`
/// lost: a refusal of the rows' content keeps where the bytes are.
fn rows_refused(stored: &StoredInput, error: StoreError) -> Result<StoredInput> {
    if polylogue_model::HasCause::cause(&error).recurs() {
        return Err(StoreError::RowsRefused {
            stored: stored.clone(),
            reason: error.to_string(),
            cause: polylogue_model::HasCause::cause(&error),
        });
    }
    Err(error)
}

/// Where each batch of a capture group is stored and what its parse
/// committed, given what became of the parsed rows of the batches at
/// `positions`. When the rows of an atomic group fail, every batch of the
/// group answers with the failure.
pub(super) fn stored_answer(
    stored: Vec<StoredInput>,
    positions: &[usize],
    rows: Vec<Result<Option<ParseCommitted>>>,
    atomic: bool,
) -> Vec<Result<Committed>> {
    let failed = rows.iter().position(Result::is_err);
    if atomic && let Some(at) = failed {
        let Some(Err(error)) = rows.into_iter().nth(at) else {
            unreachable!("a failed row")
        };
        if stored.len() == 1 {
            return vec![rows_refused(&stored[0], error).map(|stored| Committed {
                stored,
                parse: None,
            })];
        }
        return stored
            .iter()
            .map(|stored| {
                rows_refused(stored, error.for_group_member()).map(|stored| Committed {
                    stored,
                    parse: None,
                })
            })
            .collect();
    }
    let mut answers: Vec<Option<Result<Option<ParseCommitted>>>> =
        stored.iter().map(|_| None).collect();
    for (position, row) in positions.iter().zip(rows) {
        answers[*position] = Some(row);
    }
    stored
        .into_iter()
        .zip(answers)
        .map(|(stored, row)| match row {
            Some(Err(error)) => rows_refused(&stored, error).map(|stored| Committed {
                stored,
                parse: None,
            }),
            Some(Ok(parse)) => Ok(Committed { stored, parse }),
            None => Ok(Committed {
                stored,
                parse: None,
            }),
        })
        .collect()
}

#[cfg(test)]
mod tests;
