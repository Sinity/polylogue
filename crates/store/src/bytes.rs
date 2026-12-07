//! Where blob bytes are kept, behind two operations: `put` makes encoded
//! bytes durable and known to the archive before it returns, and `open`
//! reads a range of a blob's decoded bytes back. Nothing above this module
//! knows which home answers: every blob row's storage descriptor names the
//! file and range that hold it, so the catalog reader ([`crate::blobs::Blobs`])
//! and the stored-chain reader read either home the same way.
//!
//! The home is [`Segments`], the append-only segment log of the shared
//! `hashed-blobs` container. Its thread takes every put waiting, stores their
//! bytes with one sync, and records their blob rows (and the segment's
//! committed length) in one small `inputs.db` transaction of its own before
//! any of them returns.
//! A blob put before a crash is therefore found by the next put of the same
//! bytes, which stores nothing. This thread writes only the `blob` and
//! `segment` tables; every other archive row is the archive writer's
//! ([`crate::archive::writer`]).
//!
//! A small cache keeps the decoded bytes of blobs put in the last moments
//! once they are first opened, so the reads that follow a capture (the
//! parse, then the next capture's proof of the stored tail) are answered
//! from memory. It fills at the first open, not at the put: a put copies
//! the prepared encoding as it is and never decodes it.
use crate::{Archive, Result, StoreError};
use polylogue_model::{BlobHash, LockExt as _};
use rusqlite::Connection;
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::io::Read;
use std::ops::Range;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::Instant;

mod segments;
pub use segments::Segments;

/// Bytes hashed and encoded off the writers, ready for a home to store.
pub type PreparedBlob = crate::staging::PreparedBytes;

/// Where blob bytes are kept. Nothing above this trait knows which home
/// answers.
pub trait Bytes: Send + Sync {
    /// Stores the encoded blob; durable on this host, and known to the
    /// archive, before it returns. Putting bytes already stored returns their
    /// hash and writes nothing.
    fn put(&self, blob: PreparedBlob) -> Result<BlobHash> {
        let hash = blob.hash();
        self.put_all(vec![blob])?;
        Ok(hash)
    }
    /// Stores several blobs with one sync, as [`Bytes::put`] stores one.
    fn put_all(&self, blobs: Vec<PreparedBlob>) -> Result<PutResult>;
    /// Stores the blobs durably with one sync and leaves their rows to the
    /// caller's own `inputs.db` transaction ([`StagedBlobs`]): the caller
    /// inserts [`StagedBlobs::extents`] and the segment's committed end with
    /// its capture rows, then calls [`StagedBlobs::finish`]. No other put
    /// runs until then, so a later put finds these bytes stored.
    fn stage_all(&self, blobs: Vec<PreparedBlob>) -> Result<StagedBlobs>;
    /// Opens a range of a blob's decoded bytes. A blob put a moment ago may
    /// be answered from memory.
    fn open(&self, hash: &BlobHash, range: Range<u64>) -> Result<Box<dyn Read + Send>>;
    /// Ends the home's thread once the puts handed to it are answered;
    /// later puts fail with [`StoreError::WriterGone`]. Its files are
    /// released, so another writer can open them.
    fn close(&self);
}

/// What one [`Bytes::put_all`] stored.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PutResult {
    /// The blobs this put added to the archive, with their decoded sizes;
    /// blobs it found stored are not named.
    pub added: BTreeMap<BlobHash, u64>,
    /// Syncs of the home this put caused; a sync shared with other puts
    /// waiting at the same time is counted by the first of them only.
    pub syncs: u64,
    pub bytes_written: u64,
    pub appended: u64,
    pub deduplicated: u64,
    pub work: crate::ArchiveWriteWork,
}

impl PutResult {
    /// Adds this put's figures to a writer's report.
    pub fn report(&self, report: &mut crate::WriteReport) {
        report.segment_syncs += self.syncs;
        report.segment_bytes_written += self.bytes_written;
        report.blobs_appended += self.appended;
        report.blobs_deduplicated += self.deduplicated;
        report.archive_write.add(self.work);
    }
}

/// Blobs a home stored durably whose rows the caller commits ([`Bytes::stage_all`]).
pub struct StagedBlobs {
    /// One descriptor for each blob the archive did not hold.
    pub extents: Vec<hashed_blobs::Extent>,
    /// The segment written and its committed length once the rows commit.
    pub end: Option<(String, u64)>,
    /// The store's figures; `added` is left to the caller's insert.
    pub put: PutResult,
    done: Option<Sender<CaptureCommit>>,
}

impl StagedBlobs {
    /// Tells the byte store whether the caller committed the blob rows. On
    /// refusal, wait for the store to commit them before returning.
    pub fn finish(mut self, committed: bool) -> Result<()> {
        let Some(done) = self.done.take() else {
            return Ok(());
        };
        if committed {
            let _ = done.send(CaptureCommit::Committed);
            return Ok(());
        }
        let (reply, wait) = channel();
        done.send(CaptureCommit::Refused(reply))
            .map_err(|_| StoreError::WriterGone)?;
        wait.recv().map_err(|_| StoreError::WriterGone)?
    }
}

enum CaptureCommit {
    Committed,
    Refused(Sender<Result<()>>),
}

/// What a home stored for one group of blobs, before their rows commit.
struct StoredGroup {
    /// One descriptor for each blob, in the order given.
    extents: Vec<hashed_blobs::Extent>,
    /// The segment written and its committed length once these rows commit.
    end: Option<(String, u64)>,
    syncs: u64,
    bytes_written: u64,
    append_seconds: f64,
    sync_wait_seconds: f64,
    /// A token the home needs back once the rows committed.
    acknowledge: Option<hashed_blobs::SyncedGroup>,
}

/// One kind of place blob bytes are kept, driven by [`PutThread`].
trait ByteStore: Send + 'static {
    /// Stores `blobs` durably, opening each prepared encoding only as it
    /// is copied, so a group of any size holds no descriptor per member.
    /// These are distinct hashes that the put thread found absent.
    fn store(&mut self, conn: &Connection, blobs: Vec<PreparedBlob>) -> Result<StoredGroup>;
    /// The rows of `stored` committed.
    fn recorded(&mut self, stored: StoredGroup) -> Result<()>;
    /// A store or its rows failed: the home starts again from what the
    /// archive records.
    fn reset(&mut self);
}

/// Blobs put in the last moments, and the decoded bytes of those opened
/// since, at most [`RECENT_BYTES`] of them.
#[derive(Default)]
struct RecentBlobs {
    put: VecDeque<BlobHash>,
    blobs: VecDeque<(BlobHash, Arc<[u8]>)>,
    bytes: usize,
}

/// How many recent puts are remembered.
const RECENT_PUTS: usize = 4096;
/// The decoded size of the largest blob kept in memory.
const RECENT_BLOB: u64 = 256 << 10;
/// The memory recent blobs may take together.
const RECENT_BYTES: usize = 8 << 20;

impl RecentBlobs {
    fn put(&mut self, hash: BlobHash) {
        self.put.push_back(hash);
        while self.put.len() > RECENT_PUTS {
            self.put.pop_front();
        }
    }

    fn was_put(&self, hash: &BlobHash) -> bool {
        self.put.contains(hash)
    }

    fn keep(&mut self, hash: BlobHash, bytes: Arc<[u8]>) {
        if self.blobs.iter().any(|(known, _)| *known == hash) {
            return;
        }
        self.bytes += bytes.len();
        self.blobs.push_back((hash, bytes));
        while self.bytes > RECENT_BYTES
            && let Some((_, dropped)) = self.blobs.pop_front()
        {
            self.bytes -= dropped.len();
        }
    }

    fn get(&self, hash: &BlobHash) -> Option<Arc<[u8]>> {
        self.blobs
            .iter()
            .find(|(known, _)| known == hash)
            .map(|(_, bytes)| Arc::clone(bytes))
    }
}

struct Request {
    blobs: Vec<PreparedBlob>,
    reply: Reply,
}

/// How a put is answered: with its rows committed by the put thread, or with
/// the stored bytes for the caller to commit.
enum Reply {
    Put(Sender<Result<PutResult>>),
    Stage(Sender<Result<StagedBlobs>>),
}

/// The thread of one home: it takes every put waiting, stores them with one
/// sync and commits their rows before answering any of them.
struct PutThread {
    requests: Mutex<Option<Sender<Request>>>,
    handle: Mutex<Option<std::thread::JoinHandle<()>>>,
    recent: Arc<Mutex<RecentBlobs>>,
    root: std::path::PathBuf,
    catalog: crate::blobs::Blobs,
}

impl PutThread {
    fn start(archive: &Archive, name: &str, home: impl ByteStore) -> Result<Self> {
        let conn =
            crate::archive::open_archive_writer(archive, crate::source::ArchiveSchema::Inputs)?;
        let (tx, rx) = channel();
        let recent = Arc::new(Mutex::new(RecentBlobs::default()));
        let thread_recent = Arc::clone(&recent);
        let paths = archive.paths.clone();
        let handle = polylogue_model::spawn_named(name, move || {
            run(conn, home, &paths, &rx, &thread_recent);
        })?;
        Ok(Self {
            requests: Mutex::new(Some(tx)),
            handle: Mutex::new(Some(handle)),
            recent,
            root: archive.root.clone(),
            catalog: archive.blobs()?,
        })
    }

    fn put_all(&self, blobs: Vec<PreparedBlob>) -> Result<PutResult> {
        if blobs.is_empty() {
            return Ok(PutResult::default());
        }
        for blob in &blobs {
            if blob.owner != self.root {
                return Err(StoreError::Invalid(
                    "a prepared blob belongs to another archive".into(),
                ));
            }
        }
        let (reply, wait) = channel();
        self.requests
            .locked()
            .as_ref()
            .ok_or(StoreError::WriterGone)?
            .send(Request {
                blobs,
                reply: Reply::Put(reply),
            })
            .map_err(|_| StoreError::WriterGone)?;
        wait.recv().map_err(|_| StoreError::WriterGone)?
    }

    fn stage_all(&self, blobs: Vec<PreparedBlob>) -> Result<StagedBlobs> {
        for blob in &blobs {
            if blob.owner != self.root {
                return Err(StoreError::Invalid(
                    "a prepared blob belongs to another archive".into(),
                ));
            }
        }
        let (reply, wait) = channel();
        self.requests
            .locked()
            .as_ref()
            .ok_or(StoreError::WriterGone)?
            .send(Request {
                blobs,
                reply: Reply::Stage(reply),
            })
            .map_err(|_| StoreError::WriterGone)?;
        wait.recv().map_err(|_| StoreError::WriterGone)?
    }

    fn open(&self, hash: &BlobHash, range: Range<u64>) -> Result<Box<dyn Read + Send>> {
        if range.start > range.end {
            return Err(StoreError::Invalid(
                "an empty or reversed byte range".into(),
            ));
        }
        let cached = self.recent.locked().get(hash);
        let cached = match cached {
            Some(bytes) => Some(bytes),
            None if self.recent.locked().was_put(hash) => {
                let extent = self.catalog.extent(&hashed_blobs::Hash(hash.0))?;
                if extent.decoded_len <= RECENT_BLOB {
                    let mut bytes = Vec::new();
                    self.catalog
                        .read(&hashed_blobs::Hash(hash.0))?
                        .read_to_end(&mut bytes)?;
                    let bytes: Arc<[u8]> = bytes.into();
                    self.recent.locked().keep(*hash, Arc::clone(&bytes));
                    Some(bytes)
                } else {
                    None
                }
            }
            None => None,
        };
        if let Some(bytes) = cached {
            let end = usize::try_from(range.end.min(bytes.len() as u64))
                .map_err(|_| StoreError::Invalid("range exceeds address space".into()))?;
            let start = usize::try_from(range.start)
                .map_err(|_| StoreError::Invalid("range exceeds address space".into()))?
                .min(end);
            return Ok(Box::new(std::io::Cursor::new(bytes[start..end].to_vec())));
        }
        let mut reader = self.catalog.read(&hashed_blobs::Hash(hash.0))?;
        std::io::Seek::seek(&mut reader, std::io::SeekFrom::Start(range.start))?;
        Ok(Box::new(reader.take(range.end - range.start)))
    }

    fn stop(&self) {
        self.requests.locked().take();
        if let Some(handle) = self.handle.locked().take() {
            let _ = handle.join();
        }
    }
}

impl Drop for PutThread {
    fn drop(&mut self) {
        self.stop();
    }
}

fn run(
    mut conn: Connection,
    mut home: impl ByteStore,
    paths: &crate::paths::HomePaths,
    requests: &Receiver<Request>,
    recent: &Mutex<RecentBlobs>,
) {
    let mut next = None;
    loop {
        let first = match next.take() {
            Some(request) => request,
            None => match requests.recv() {
                Ok(request) => request,
                Err(_) => return,
            },
        };
        if matches!(first.reply, Reply::Stage(_)) {
            stage(&mut conn, &mut home, paths, first, recent);
            continue;
        }
        let mut waiting = vec![first];
        // Puts waiting together share one sync; a staged put goes alone.
        for request in requests.try_iter() {
            if matches!(request.reply, Reply::Stage(_)) {
                next = Some(request);
                break;
            }
            waiting.push(request);
        }
        let _busy = crate::timing::start_stage(crate::timing::TimedStage::Writer);
        let answers: Vec<Result<PutResult>> = match put_group(&mut conn, &mut home, paths, &waiting)
        {
            Ok(answers) => {
                let mut recent = recent.locked();
                for answer in &answers {
                    for hash in answer.added.keys() {
                        recent.put(*hash);
                    }
                }
                answers.into_iter().map(Ok).collect()
            }
            Err(error) => {
                home.reset();
                let mut answers: Vec<Result<PutResult>> = (1..waiting.len())
                    .map(|_| Err(error.for_group_member()))
                    .collect();
                answers.insert(0, Err(error));
                answers
            }
        };
        // A put releases its staged encodings before it answers.
        for (Request { blobs, reply }, mut answer) in waiting.into_iter().zip(answers) {
            if let Ok(put) = &mut answer {
                for blob in &blobs {
                    blob.record_preparation(&mut put.work);
                }
            }
            drop(blobs);
            if let Reply::Put(reply) = reply {
                let _ = reply.send(answer);
            }
        }
    }
}

/// Stores one staged put's new blobs with one sync and answers with their
/// extents, then waits for the caller's transaction before taking the next
/// put. If the caller's transaction did not commit the rows (its capture rows
/// were refused, or it failed), this thread commits the blob rows on their
/// own, as a put does: durable bytes stay catalogued, and the segment's
/// committed end stays the one `inputs.db` records.
fn stage(
    conn: &mut Connection,
    home: &mut impl ByteStore,
    paths: &crate::paths::HomePaths,
    request: Request,
    recent: &Mutex<RecentBlobs>,
) {
    let Request { blobs, reply } = request;
    let Reply::Stage(reply) = reply else {
        return;
    };
    let mut put = PutResult::default();
    let mut prepared = Vec::new();
    let mut seen = HashSet::new();
    let lookup = Instant::now();
    for blob in &blobs {
        blob.record_preparation(&mut put.work);
        let hash = blob.hash();
        if !seen.insert(hash) {
            put.deduplicated += 1;
            continue;
        }
        put.work.blob_catalog_lookups += 1;
        match crate::blobs::load_extent(conn, &hashed_blobs::Hash(hash.0)) {
            Ok(Some(_)) => put.deduplicated += 1,
            Ok(None) => prepared.push(blob.clone()),
            Err(error) => {
                let _ = reply.send(Err(error));
                return;
            }
        }
    }
    put.work.blob_dedup_seconds = lookup.elapsed().as_secs_f64();
    drop(blobs);
    if prepared.is_empty() {
        let _ = reply.send(Ok(StagedBlobs {
            extents: Vec::new(),
            end: None,
            put,
            done: None,
        }));
        return;
    }
    let stored = match home.store(conn, prepared) {
        Ok(stored) => stored,
        Err(error) => {
            home.reset();
            let _ = reply.send(Err(error));
            return;
        }
    };
    put.syncs = stored.syncs;
    put.bytes_written = stored.bytes_written;
    put.appended = stored.extents.len() as u64;
    put.work.blob_append_seconds = stored.append_seconds;
    put.work.blob_sync_wait_seconds = stored.sync_wait_seconds;
    // The rows commit once, in the caller's transaction.
    put.work.blob_catalog_commits = 1;
    let (done, committed) = channel();
    let staged = StagedBlobs {
        extents: stored.extents.clone(),
        end: stored.end.clone(),
        put,
        done: Some(done),
    };
    let hashes: Vec<BlobHash> = stored
        .extents
        .iter()
        .map(|extent| BlobHash(extent.hash.0))
        .collect();
    if reply.send(Ok(staged)).is_err() {
        home.reset();
        return;
    }
    let (recorded, reply) = match committed.recv() {
        Ok(CaptureCommit::Committed) => (Ok(()), None),
        Ok(CaptureCommit::Refused(reply)) => (commit_rows(conn, paths, &stored), Some(reply)),
        Err(_) => (commit_rows(conn, paths, &stored), None),
    };
    let recorded = recorded.and_then(|()| home.recorded(stored));
    if recorded.is_ok() {
        let mut recent = recent.locked();
        for hash in hashes {
            recent.put(hash);
        }
    } else {
        home.reset();
    }
    if let Some(reply) = reply {
        let _ = reply.send(recorded);
    }
}

/// Commits stored blobs' rows and the segment's committed end on their own.
fn commit_rows(
    conn: &mut Connection,
    paths: &crate::paths::HomePaths,
    stored: &StoredGroup,
) -> Result<()> {
    let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    for extent in &stored.extents {
        crate::blobs::insert_extent(&tx, extent)?;
    }
    if let Some((segment, end)) = &stored.end {
        crate::blobs::record_committed_end(&tx, segment, *end)?;
    }
    crate::write_lock::commit(tx, paths, crate::source::ArchiveSchema::Inputs)
}

/// Stores every blob of `waiting` with one sync and commits their rows. A
/// blob the archive holds already is not stored again, and a put of only
/// such blobs writes and syncs nothing.
fn put_group(
    conn: &mut Connection,
    home: &mut impl ByteStore,
    paths: &crate::paths::HomePaths,
    waiting: &[Request],
) -> Result<Vec<PutResult>> {
    let mut answers: Vec<PutResult> = vec![PutResult::default(); waiting.len()];
    let lookup = Instant::now();
    let mut prepared = Vec::new();
    let mut owners = Vec::new();
    let mut seen = HashSet::new();
    for (n, request) in waiting.iter().enumerate() {
        for blob in &request.blobs {
            let hash = blob.hash();
            if !seen.insert(hash) {
                answers[n].deduplicated += 1;
                continue;
            }
            answers[n].work.blob_catalog_lookups += 1;
            if crate::blobs::load_extent(conn, &hashed_blobs::Hash(hash.0))?.is_some() {
                answers[n].deduplicated += 1;
                continue;
            }
            prepared.push(blob.clone());
            owners.push(n);
        }
    }
    answers[0].work.blob_dedup_seconds = lookup.elapsed().as_secs_f64();
    if prepared.is_empty() {
        return Ok(answers);
    }
    let stored = home.store(conn, prepared)?;
    let committing = Instant::now();
    let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    let first_owner = owners[0];
    answers[first_owner].syncs = stored.syncs;
    answers[first_owner].bytes_written = stored.bytes_written;
    answers[first_owner].work.blob_append_seconds = stored.append_seconds;
    answers[first_owner].work.blob_sync_wait_seconds = stored.sync_wait_seconds;
    for (extent, owner) in stored.extents.iter().zip(owners) {
        let answer = &mut answers[owner];
        if crate::blobs::insert_extent(&tx, extent)? {
            answer
                .added
                .insert(BlobHash(extent.hash.0), extent.decoded_len);
            answer.appended += 1;
        } else {
            answer.deduplicated += 1;
        }
    }
    if let Some((segment, end)) = &stored.end {
        crate::blobs::record_committed_end(&tx, segment, *end)?;
    }
    crate::fault::check("bytes.rows", "")?;
    crate::write_lock::commit(tx, paths, crate::source::ArchiveSchema::Inputs)?;
    answers[first_owner].work.blob_catalog_commits = 1;
    answers[first_owner].work.blob_catalog_commit_seconds = committing.elapsed().as_secs_f64();
    home.recorded(stored)?;
    Ok(answers)
}

#[cfg(test)]
mod tests;
