//! A first build's full-text files, filled while it composes
//! (docs/search.md: Index maintenance).
//!
//! The writer's build connection reports each text a block or document
//! block it inserts holds, and for which index, through a temporary trigger.
//! A coordinator thread keeps the first report of each, reads the texts on a
//! read connection to the build file, folds them, and hands them to one
//! thread per full-text file, which alone writes that file. Membership only
//! grows while a build composes, so the entries follow it closely; what a
//! removed block or an uncommitted text left out of step is settled once
//! composition ends and the writer has set every text's membership from the
//! blocks: the coordinator compares the membership with the entries it
//! wrote and adds and removes the difference. From then on the index's
//! triggers queue every change for upkeep, which applies a change the
//! settling already made as the same entry.

use super::{folded_text, groups, write_entry};
use crate::archive::build_progress::{RebuildMeasurements, SearchMeasurements};
use crate::cancellation::{Cancellation, CancellationWake};
use crate::row::{Row as _, Rows as _, row};
use crate::search::files::{FILES, file_of};
use crate::sorted_runs::{Merger, Sorter};
use crate::{Result, StoreError};
use crossbeam_channel::{Receiver, Select, Sender, TryRecvError, bounded, unbounded};
use polylogue_model::LockExt as _;
use rusqlite::{Connection, OpenFlags};
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

row! {
    /// One text and its full-text indexes, in content group order.
    #[derive(Eq, PartialOrd, Ord)]
    struct Place {
        group_id: i64,
        id: i64,
        start: i64,
        length: i64,
        bits: i64,
    }
    statements {
        const REPORTED = "SELECT group_id, id, start, length, ?2 AS bits FROM text WHERE id = ?1";
        const MEMBERS = "SELECT group_id, id, start, length, indexed AS bits FROM text WHERE id > ?1 ORDER BY id LIMIT ?2";
    }
}

enum MissingTexts {
    InMemory(Vec<Place>),
    Spilled {
        dir: tempfile::TempDir,
        sorter: Sorter,
        bytes: Vec<u8>,
    },
}

impl MissingTexts {
    fn push(
        &mut self,
        place: Place,
        dir: &Path,
        memory: usize,
        measurements: &RebuildMeasurements,
    ) -> Result<()> {
        match self {
            Self::InMemory(places) => {
                places.push(place);
                if places.len() <= FETCH_TEXTS {
                    return Ok(());
                }
                std::fs::create_dir_all(dir)?;
                let dir = tempfile::tempdir_in(dir)?;
                let mut sorter = Sorter::new(dir.path(), "search-places".into(), memory)
                    .measuring(measurements.runs.clone());
                let mut bytes = Vec::new();
                for place in places.drain(..) {
                    place.spill(&mut sorter, &mut bytes)?;
                }
                *self = Self::Spilled { dir, sorter, bytes };
            }
            Self::Spilled { sorter, bytes, .. } => place.spill(sorter, bytes)?,
        }
        Ok(())
    }

    fn write(self, coordinator: &mut Coordinator, work: &Receiver<Work>) -> Result<()> {
        let memory = coordinator.held.memory / 4;
        match self {
            Self::InMemory(mut places) => {
                places.sort_unstable();
                coordinator.write_places(places.into_iter().map(Ok), work, memory)
            }
            Self::Spilled { dir, sorter, .. } => {
                let mut sorted = Merger::open_with_io(
                    sorter.finish()?,
                    dir.path(),
                    memory,
                    Some(coordinator.held.measurements.runs.clone()),
                )?;
                let places = std::iter::from_fn(|| match sorted.next() {
                    Ok(None) => None,
                    Ok(Some((_, mut bytes))) => Some(Place::from_bytes(&mut bytes)),
                    Err(error) => Some(Err(error.into())),
                });
                coordinator.write_places(places, work, memory)
            }
        }
    }
}

impl Place {
    fn spill(&self, sorter: &mut Sorter, bytes: &mut Vec<u8>) -> Result<()> {
        bytes.clear();
        self.to_bytes(bytes);
        sorter.push(&self.group_id.to_be_bytes(), bytes)?;
        Ok(())
    }
}

/// Reports the writer's trigger gathers before handing them over.
const REPORTS: usize = 4096;
/// Texts read and folded together: their groups are each decoded once.
const FETCH_TEXTS: usize = 8192;
/// How long one read transaction on the build file runs at most. In the
/// build file's rollback journal a reader's lock holds off the writer's
/// commit, which waits only its busy timeout; a slow disk makes any count
/// of rows take arbitrarily long, so a read ends by time.
const READ_TIME: Duration = Duration::from_millis(100);
/// Groups read and decoded together.
const READ_GROUPS: usize = 64;
/// Text keys one settling transaction reads.
const SETTLE_ROWS: i64 = 8192;
/// Batches of entries waiting for each file's thread.
const FILE_QUEUE: usize = 8;
/// A file's thread commits after this many entries or this long.
const COMMIT_ENTRIES: usize = 25_000;
const COMMIT_TIME: Duration = Duration::from_secs(2);

const FOLLOW: &str = "
CREATE TEMP TRIGGER search_fill_block AFTER INSERT ON main.block
WHEN NEW.text_id IS NOT NULL BEGIN
  SELECT pl_search_fill(NEW.text_id, iif(NEW.kind IN ('tool_result','tool_call'), 2, 1));
END;
CREATE TEMP TRIGGER search_fill_document AFTER INSERT ON main.document_block
WHEN NEW.text_id IS NOT NULL BEGIN
  SELECT pl_search_fill(NEW.text_id, 1);
END;";

const UNFOLLOW: &str = "DROP TRIGGER IF EXISTS temp.search_fill_block;
DROP TRIGGER IF EXISTS temp.search_fill_document;";

/// What the coordinator is told.
enum Work {
    /// Texts blocks were inserted holding, with the index bit of each.
    Members(Vec<(i64, u8)>),
    /// Composition has ended and every text's membership is set: settle.
    Settle(PathBuf),
    /// A queued batch released memory, or the build was stopped.
    Wake,
}

fn wake_on_stop(stop: &Cancellation, work: &Sender<Work>) -> CancellationWake {
    let wake = work.clone();
    stop.on_cancel(move || {
        let _ = wake.send(Work::Wake);
    })
}

/// What a file's thread writes.
enum Entry {
    /// The text's entry in each index of `bits`, holding `folded`.
    Write { id: i64, bits: u8, folded: String },
    /// Its entry in the index `bit` leaves.
    Remove { id: i64, bit: u8 },
}

/// The bytes a batch of entries holds.
fn batch_bytes(batch: &[Entry]) -> usize {
    batch
        .iter()
        .map(|entry| match entry {
            Entry::Write { folded, .. } => folded.len() + 32,
            Entry::Remove { .. } => 32,
        })
        .sum()
}

/// What the fill holds of texts at once, at most: the texts read and
/// folded ahead of their files' threads, split between those waiting for a
/// thread and the next ones being read (a text longer than that is held
/// alone).
struct Held {
    measurements: Arc<RebuildMeasurements>,
    queued: Arc<AtomicUsize>,
    memory: usize,
}

/// A file's in-flight batch holds its bytes until it is written or dropped.
struct Queued {
    entries: Vec<Entry>,
    bytes: usize,
    held: Arc<AtomicUsize>,
    wake: Sender<Work>,
}

impl Drop for Queued {
    fn drop(&mut self) {
        drop(std::mem::take(&mut self.entries));
        self.held.fetch_sub(self.bytes, Ordering::AcqRel);
        let _ = self.wake.send(Work::Wake);
    }
}

/// The reports of the writer's trigger, gathered.
struct Feed {
    reports: Vec<(i64, u8)>,
    work: Option<Sender<Work>>,
}

impl Feed {
    fn hand_over(&mut self) {
        if let Some(work) = &self.work
            && !self.reports.is_empty()
        {
            // A coordinator that has stopped reports its error at `wait`.
            let _ = work.send(Work::Members(std::mem::take(&mut self.reports)));
        }
    }
}

/// The fill of a build's full-text files, from the build's start until its
/// entries are complete.
pub(crate) struct SearchFill {
    feed: Arc<Mutex<Feed>>,
    work: Option<Sender<Work>>,
    done: Receiver<Result<()>>,
    stop: Cancellation,
    _wake: CancellationWake,
    coordinator: Option<JoinHandle<()>>,
}

impl SearchFill {
    /// Starts filling the full-text files of the build file `index` (the
    /// writer's connection to it), following the blocks it inserts, holding
    /// at most about `memory` bytes of texts at once.
    pub(crate) fn start(
        index: &Connection,
        memory: usize,
        parent: &Cancellation,
        measurements: Arc<RebuildMeasurements>,
    ) -> Result<Self> {
        let stop = parent.child();
        let (files, entered) = measurements
            .search
            .storage_io(|| read_files(index, None, &stop, &measurements.search))?;
        Self::start_on(index, memory, stop, files, entered, measurements)
    }

    /// Keeps committed entries from the exact sealed load. Later keys can
    /// belong to different texts after a rollback or snapshot restore.
    pub(crate) fn resume(
        index: &mut Connection,
        memory: usize,
        parent: &Cancellation,
        text_through: i64,
        measurements: Arc<RebuildMeasurements>,
    ) -> Result<Self> {
        let stop = parent.child();
        let files = measurements
            .search
            .storage_io(|| read_files(index, Some(text_through), &stop, &measurements.search));
        match files {
            Ok((files, entered)) => {
                Self::start_on(index, memory, stop, files, entered, measurements)
            }
            Err(error) if crate::index::file::invalid_index_data(&error) => {
                crate::log!(info, "index: replacing saved full-text files: {error}");
                crate::search::files::replace_build(index)?;
                Self::start(index, memory, parent, measurements)
            }
            Err(error) => Err(error),
        }
    }

    fn start_on(
        index: &Connection,
        memory: usize,
        stop: Cancellation,
        files: Vec<Connection>,
        entered: [Keys; 2],
        measurements: Arc<RebuildMeasurements>,
    ) -> Result<Self> {
        let build = index
            .path()
            .filter(|path| !path.is_empty())
            .map(std::path::PathBuf::from)
            .ok_or_else(|| StoreError::Invalid("a build file has no path".into()))?;
        // Read-write only so SQLite may recover the build file's journal,
        // as the build's other readers may; it writes nothing.
        let reader = Connection::open_with_flags(
            &build,
            OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        reader.pragma_update(None, "query_only", true)?;
        crate::activity::trace_statements(&reader, crate::activity::Connection::Reader);
        // The writer's transactions, an index creation among them, hold the
        // build file for as long as they run.
        reader.busy_timeout(Duration::from_secs(3600))?;
        let cancelled = stop.clone();
        crate::cancellation::interrupt_on(&reader, move || cancelled.check())?;
        let (work, work_rx) = unbounded();
        let (done_tx, done) = bounded(1);
        let wake = wake_on_stop(&stop, &work);
        let coordinator = {
            let stop = stop.clone();
            let wake = work.clone();
            polylogue_model::spawn_named("polylogue-search-fill", move || {
                let held = Held {
                    measurements,
                    queued: Arc::new(AtomicUsize::new(0)),
                    memory,
                };
                let _ = done_tx.send(coordinate(
                    reader, files, entered, &work_rx, wake, stop, held,
                ));
            })?
        };
        let feed = Arc::new(Mutex::new(Feed {
            reports: Vec::with_capacity(REPORTS),
            work: Some(work.clone()),
        }));
        let reports = Arc::clone(&feed);
        index.create_scalar_function(
            "pl_search_fill",
            2,
            rusqlite::functions::FunctionFlags::SQLITE_UTF8,
            move |ctx| {
                let id: i64 = ctx.get(0)?;
                let bit: u8 = ctx.get(1)?;
                let mut feed = reports.locked();
                // A fill that ended keeps no reports.
                if feed.work.is_none() {
                    return Ok(None::<i64>);
                }
                feed.reports.push((id, bit));
                if feed.reports.len() >= REPORTS {
                    feed.hand_over();
                }
                Ok(None::<i64>)
            },
        )?;
        // An earlier start on this connection that ended without settling
        // left its triggers.
        index.execute_batch(UNFOLLOW)?;
        index.execute_batch(FOLLOW)?;
        Ok(Self {
            feed,
            work: Some(work),
            done,
            stop,
            _wake: wake,
            coordinator: Some(coordinator),
        })
    }

    /// Stops following the writer and settles the entries against every
    /// text's membership, which the writer has committed. The fill then
    /// ends on its own ([`SearchFill::wait`]).
    pub(crate) fn settle(&mut self, index: &Connection, scratch: PathBuf) -> Result<()> {
        index.execute_batch(UNFOLLOW)?;
        {
            let mut feed = self.feed.locked();
            feed.hand_over();
            feed.work = None;
        }
        if let Some(work) = self.work.take() {
            let _ = work.send(Work::Settle(scratch));
        }
        Ok(())
    }

    /// Waits for the fill to end and the files to close.
    pub(crate) fn wait(&mut self) -> Result<()> {
        let result = self.done.recv().unwrap_or_else(|_| {
            Err(StoreError::internal(
                "the full-text fill ended without an answer",
            ))
        });
        if let Some(coordinator) = self.coordinator.take() {
            let _ = coordinator.join();
        }
        result
    }
}

/// The durable FTS sizes also name the postings that committed. Read the
/// keys and drop only those that can name different texts after recovery.
fn read_files(
    index: &Connection,
    through: Option<i64>,
    stop: &Cancellation,
    metrics: &SearchMeasurements,
) -> Result<(Vec<Connection>, [Keys; 2])> {
    let checking = Instant::now();
    let mut files = crate::search::files::build_files(index, stop, through.is_some())?;
    let mut entered = [Keys::default(), Keys::default()];
    let mut kept = [0; 2];
    for (n, file) in files.iter_mut().enumerate() {
        for (bit, table) in [(0, "text_fts"), (1, "output_fts")] {
            let mut select = file.prepare_cached(&format!(
                "SELECT id FROM {table}_docsize WHERE id BETWEEN 1 AND ?1"
            ))?;
            let mut rows = select.query([through.unwrap_or(i64::MAX)])?;
            while let Some(row) = rows.next()? {
                let id = row.get(0)?;
                if file_of(id) != n {
                    return Err(StoreError::stored_data(
                        "a full-text posting is in the wrong file",
                    ));
                }
                entered[bit].insert(id);
                kept[bit] += 1;
            }
            drop(rows);
            drop(select);
            if let Some(through) = through {
                let sql =
                    format!("SELECT id FROM {table}_docsize WHERE id > ?1 ORDER BY id LIMIT ?2");
                loop {
                    stop.check()?;
                    let later: Vec<i64> = file.values(&sql, [through, SETTLE_ROWS])?;
                    if later.is_empty() {
                        break;
                    }
                    let removed = later.len() as u64;
                    let tx = file.transaction()?;
                    for id in later {
                        write_entry(&tx, "main", table, id, None)?;
                    }
                    metrics.commit.time(|| tx.commit())?;
                    metrics
                        .postings_removed
                        .fetch_add(removed, Ordering::Relaxed);
                }
            }
        }
    }
    if through.is_some() {
        metrics
            .retained_postings
            .store(kept[0] + kept[1], Ordering::Relaxed);
        crate::log!(
            info,
            "index: checked saved full-text files in {:.1} s, retained {} prose and {} tool-output postings",
            checking.elapsed().as_secs_f64(),
            kept[0],
            kept[1]
        );
    }
    Ok((files, entered))
}

impl Drop for SearchFill {
    fn drop(&mut self) {
        self.stop.cancel();
        self.feed.locked().work = None;
        self.work = None;
        if let Some(coordinator) = self.coordinator.take() {
            let _ = coordinator.join();
        }
    }
}

/// Keys as bits, one per text key.
#[derive(Default)]
struct Keys(Vec<u64>);

impl Keys {
    /// Adds `id`; false when it was there.
    fn insert(&mut self, id: i64) -> bool {
        let Ok(id) = usize::try_from(id) else {
            return false;
        };
        let (word, bit) = (id / 64, 1u64 << (id % 64));
        if self.0.len() <= word {
            self.0.resize(word + 1, 0);
        }
        let added = self.0[word] & bit == 0;
        self.0[word] |= bit;
        added
    }

    fn contains(&self, id: i64) -> bool {
        usize::try_from(id).is_ok_and(|id| {
            self.0
                .get(id / 64)
                .is_some_and(|word| word & (1u64 << (id % 64)) != 0)
        })
    }

    fn remove(&mut self, id: i64) {
        if let Ok(id) = usize::try_from(id)
            && let Some(word) = self.0.get_mut(id / 64)
        {
            *word &= !(1u64 << (id % 64));
        }
    }

    fn iter(&self) -> impl Iterator<Item = i64> + '_ {
        self.0.iter().enumerate().flat_map(|(at, &word)| {
            let mut left = word;
            std::iter::from_fn(move || {
                (left != 0).then(|| {
                    let bit = left.trailing_zeros() as usize;
                    left &= left - 1;
                    (at * 64 + bit) as i64
                })
            })
        })
    }
}

/// The coordinator: the files' threads run under it, and it answers with
/// the first error among them and itself.
fn coordinate(
    reader: Connection,
    files: Vec<Connection>,
    entered: [Keys; 2],
    work: &Receiver<Work>,
    wake: Sender<Work>,
    stop: Cancellation,
    held: Held,
) -> Result<()> {
    let measurements = held.measurements.clone();
    let mut senders = Vec::with_capacity(files.len());
    let mut threads = Vec::with_capacity(files.len());
    for (n, file) in files.into_iter().enumerate() {
        let (sender, batches) = bounded(FILE_QUEUE);
        senders.push(sender);
        threads.push(polylogue_model::spawn_named(
            format!("polylogue-search-file-{n}"),
            {
                let stop = stop.clone();
                let measurements = measurements.clone();
                move || {
                    measurements
                        .search
                        .storage_io(|| fill_file(file, &batches, &stop, &measurements.search))
                }
            },
        )?);
    }
    let mut coordinator = Coordinator {
        held,
        reader,
        entered,
        files: senders,
        wake,
        stop,
        wanted: Vec::new(),
        settle: None,
    };
    let result = measurements.search.storage_io(|| coordinator.run(work));
    // The files' threads commit and end once their queues close.
    drop(coordinator);
    let mut outcome = result;
    for thread in threads {
        let ended = thread
            .join()
            .unwrap_or_else(|_| Err(StoreError::internal("a full-text file's thread panicked")));
        if outcome.is_ok() {
            outcome = ended;
        }
    }
    outcome
}

struct Coordinator {
    held: Held,
    reader: Connection,
    /// The (text, index) entries handed to the files' threads.
    entered: [Keys; 2],
    files: Vec<Sender<Queued>>,
    wake: Sender<Work>,
    stop: Cancellation,
    /// Entries newly reported, still to read.
    wanted: Vec<(i64, u8)>,
    /// The writer asked to settle.
    settle: Option<PathBuf>,
}

impl Coordinator {
    fn run(&mut self, work: &Receiver<Work>) -> Result<()> {
        loop {
            self.stop.check()?;
            if let Some(scratch) = self.settle.take() {
                return self.settle_entries(work, &scratch);
            }
            let next = if self.wanted.is_empty() {
                match work.recv() {
                    Ok(next) => next,
                    // The build ended without settling: its files are not used.
                    Err(_) => return Ok(()),
                }
            } else {
                match work.try_recv() {
                    Ok(next) => next,
                    Err(TryRecvError::Empty) => {
                        self.fetch(work)?;
                        continue;
                    }
                    Err(TryRecvError::Disconnected) => return Ok(()),
                }
            };
            self.take(next);
            if self.wanted.len() >= FETCH_TEXTS {
                self.fetch(work)?;
            }
        }
    }

    fn take(&mut self, work: Work) {
        match work {
            Work::Members(reports) => {
                for (id, bit) in reports {
                    if (bit == 1 || bit == 2) && self.entered[usize::from(bit - 1)].insert(id) {
                        self.wanted.push((id, bit));
                    }
                }
            }
            Work::Settle(scratch) => self.settle = Some(scratch),
            Work::Wake => {}
        }
    }

    /// Hands `batch` to file `n`'s thread. While it is full, the writer's
    /// reports are taken in, so they never wait on a file.
    fn send(&mut self, n: usize, batch: Vec<Entry>, work: &Receiver<Work>) -> Result<()> {
        // Half of what the fill may hold waits for the files' threads.
        let bytes = batch_bytes(&batch);
        loop {
            self.stop.check()?;
            let queued = self.held.queued.load(Ordering::Acquire);
            if queued == 0 || queued.saturating_add(bytes) <= self.held.memory / 2 {
                break;
            }
            let next = self
                .held
                .measurements
                .search
                .queue
                .time(|| work.recv())
                .map_err(|_| StoreError::WriterGone)?;
            self.take(next);
        }
        self.held.queued.fetch_add(bytes, Ordering::AcqRel);
        let batch = Queued {
            entries: batch,
            bytes,
            held: Arc::clone(&self.held.queued),
            wake: self.wake.clone(),
        };
        loop {
            self.stop.check()?;
            let next = {
                let mut select = Select::new();
                let file = &self.files[n];
                let send = select.send(file);
                select.recv(work);
                let operation = if file.is_full() {
                    self.held.measurements.search.queue.time(|| select.select())
                } else {
                    select.select()
                };
                if operation.index() == send {
                    return operation
                        .send(file, batch)
                        .map_err(|_| StoreError::internal("a full-text file's thread stopped"));
                }
                operation.recv(work).map_err(|_| StoreError::WriterGone)?
            };
            self.take(next);
        }
    }

    /// Reads, folds and hands over every wanted entry.
    fn fetch(&mut self, work: &Receiver<Work>) -> Result<()> {
        let _doing = crate::activity::doing("reading texts for the search index");
        while !self.wanted.is_empty() {
            self.stop.check()?;
            crate::activity::progressed();
            let started = Instant::now();
            let take = self.wanted.len().min(FETCH_TEXTS);
            let mut wanted: Vec<(i64, u8)> = self.wanted.drain(..take).collect();
            wanted.sort_unstable();
            // Each text once, with the indexes it enters.
            let mut texts: Vec<(i64, u8)> = Vec::with_capacity(wanted.len());
            for (id, bit) in wanted {
                match texts.last_mut() {
                    Some((last, bits)) if *last == id => *bits |= bit,
                    _ => texts.push((id, bit)),
                }
            }
            // Where each text is: (group, start, length, id, bits).
            let mut places = Vec::with_capacity(texts.len());
            let mut next = 0;
            while next < texts.len() {
                let read = Instant::now();
                let tx = self.reader.unchecked_transaction()?;
                while next < texts.len() && read.elapsed() < READ_TIME {
                    let (id, bits) = texts[next];
                    next += 1;
                    match tx.maybe(&Place::REPORTED, [id, i64::from(bits)])? {
                        Some(place) => places.push(place),
                        // Not committed yet, or removed: settling decides.
                        None => {
                            for bit in [1u8, 2] {
                                if bits & bit != 0 {
                                    self.entered[usize::from(bit - 1)].remove(id);
                                }
                            }
                        }
                    }
                }
                tx.finish()?;
            }
            places.sort_unstable();
            self.write_places(places.into_iter().map(Ok), work, self.held.memory / 2)?;
            crate::timing::add(crate::timing::Stage::SearchIndex, started.elapsed());
        }
        Ok(())
    }

    /// Reads and folds a stream already ordered by group. A group can span
    /// read windows, so keep its decoded bytes until the stream moves on.
    fn write_places(
        &mut self,
        mut places: impl Iterator<Item = Result<Place>>,
        work: &Receiver<Work>,
        memory: usize,
    ) -> Result<()> {
        let mut batches: Vec<Vec<Entry>> = (0..FILES).map(|_| Vec::new()).collect();
        let mut folded_bytes = 0;
        let mut group = None;
        let mut decoded = None;
        let mut page = Vec::new();
        let mut groups = Vec::new();
        loop {
            self.stop.check()?;
            let mut last = group;
            for place in places.by_ref().take(FETCH_TEXTS) {
                let place = place?;
                if last != Some(place.group_id) {
                    last = Some(place.group_id);
                    groups.push(place.group_id);
                }
                page.push(place);
                if groups.len() == READ_GROUPS {
                    break;
                }
            }
            if page.is_empty() {
                break;
            }
            crate::activity::progressed();
            let mut bodies = Vec::with_capacity(groups.len());
            let mut requests = 0;
            let mut decoded_groups = 0;
            let mut compressed_bytes = 0;
            while bodies.len() < groups.len() {
                let read = Instant::now();
                let tx = self.reader.unchecked_transaction()?;
                while bodies.len() < groups.len() && read.elapsed() < READ_TIME {
                    let id = groups[bodies.len()];
                    requests += 1;
                    let body: Option<Vec<u8>> =
                        tx.value("SELECT body FROM content_group WHERE id = ?1", [id])?;
                    if body.is_none()
                        && tx
                            .value::<i64>("SELECT 1 FROM text WHERE group_id = ?1 LIMIT 1", [id])?
                            .is_some()
                    {
                        return Err(StoreError::stored(0, "a text row has no group"));
                    }
                    // A group whose texts left after the location read is gone.
                    bodies.push(body);
                }
                tx.finish()?;
            }
            let mut bodies = bodies.into_iter();
            for Place {
                group_id,
                id,
                start,
                length,
                bits,
            } in page.drain(..)
            {
                if group != Some(group_id) {
                    group = Some(group_id);
                    decoded = bodies
                        .next()
                        .expect("the group was read")
                        .as_deref()
                        .map(|body| {
                            let data = groups::decode(body)?;
                            decoded_groups += 1;
                            compressed_bytes += body.len() as u64;
                            Ok::<_, StoreError>(data)
                        })
                        .transpose()?;
                }
                if let Some(body) = &decoded {
                    #[cfg(feature = "faults")]
                    crate::fault::check("search.build.fold_text", &id.to_string())?;
                    let (folded, _) = folded_text(groups::slice_decoded(body, start, length)?);
                    folded_bytes += folded.len() + 32;
                    batches[file_of(id)].push(Entry::Write {
                        id,
                        bits: bits as u8,
                        folded,
                    });
                } else {
                    // The next report or settlement can still find this key
                    // if its first read preceded the writer's commit.
                    for bit in [1u8, 2] {
                        if bits as u8 & bit != 0 {
                            self.entered[usize::from(bit - 1)].remove(id);
                        }
                    }
                }
                if folded_bytes >= memory {
                    self.send_batches(&mut batches, work)?;
                    folded_bytes = 0;
                }
            }
            let metrics = &self.held.measurements.search;
            metrics
                .group_requests
                .fetch_add(requests, Ordering::Relaxed);
            metrics
                .groups_decoded
                .fetch_add(decoded_groups, Ordering::Relaxed);
            metrics
                .compressed_bytes
                .fetch_add(compressed_bytes, Ordering::Relaxed);
            groups.clear();
        }
        self.send_batches(&mut batches, work)
    }

    fn send_batches(&mut self, batches: &mut [Vec<Entry>], work: &Receiver<Work>) -> Result<()> {
        for (n, batch) in batches.iter_mut().enumerate() {
            if !batch.is_empty() {
                self.send(n, std::mem::take(batch), work)?;
            }
        }
        Ok(())
    }

    /// Brings the entries to every text's committed membership.
    fn settle_entries(&mut self, work: &Receiver<Work>, scratch: &Path) -> Result<()> {
        let _doing = crate::activity::doing("settling the search index");
        let started = Instant::now();
        // The reports still waiting to be read never reached the files.
        let mut gone = std::mem::take(&mut self.entered);
        for (id, bit) in self.wanted.drain(..) {
            gone[usize::from(bit - 1)].remove(id);
        }
        let mut missing = MissingTexts::InMemory(Vec::new());
        let mut after = 0;
        let memory = self.held.memory / 4;
        // Read membership and positions together in text key order, beside
        // the writer's next work. Its later changes are queued for upkeep.
        loop {
            self.stop.check()?;
            crate::activity::progressed();
            let read = Instant::now();
            let tx = self.reader.unchecked_transaction()?;
            let mut rows = Vec::new();
            let _ = tx.each(&Place::MEMBERS, [after, SETTLE_ROWS], |row| {
                rows.push(row);
                Ok(if read.elapsed() >= READ_TIME {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                })
            })?;
            tx.finish()?;
            if rows.is_empty() {
                break;
            }
            for mut place in rows {
                let id = place.id;
                after = id;
                place.bits &= 3;
                for (n, gone) in gone.iter_mut().enumerate() {
                    let bit = 1 << n;
                    if place.bits & bit != 0 && gone.contains(id) {
                        gone.remove(id);
                        place.bits &= !bit;
                    }
                }
                if place.bits != 0 {
                    missing.push(place, scratch, memory, &self.held.measurements)?;
                }
            }
        }
        let entries = gone
            .iter()
            .enumerate()
            .flat_map(|(n, gone)| gone.iter().map(move |id| (id, n as u8 + 1)));
        let mut batches: Vec<Vec<Entry>> = (0..FILES).map(|_| Vec::new()).collect();
        for (count, (id, bit)) in entries.enumerate() {
            batches[file_of(id)].push(Entry::Remove { id, bit });
            if (count + 1).is_multiple_of(FETCH_TEXTS) {
                self.send_batches(&mut batches, work)?;
            }
        }
        self.send_batches(&mut batches, work)?;
        let result = missing.write(self, work);
        crate::timing::add(crate::timing::Stage::SearchIndex, started.elapsed());
        result
    }
}

/// A full-text file's thread: writes each batch it is handed, committing
/// every [`COMMIT_ENTRIES`] entries or [`COMMIT_TIME`].
fn fill_file(
    file: Connection,
    batches: &Receiver<Queued>,
    stop: &Cancellation,
    metrics: &SearchMeasurements,
) -> Result<()> {
    file.execute_batch("BEGIN")?;
    let mut entries = 0usize;
    let (mut written, mut removed) = (0, 0);
    let mut since = Instant::now();
    while let Ok(mut batch) = batches.recv() {
        stop.check()?;
        let _doing = crate::activity::doing("writing search entries");
        let started = Instant::now();
        // Visit the shard's rowid pages in order within each bounded batch.
        batch.entries.sort_unstable_by_key(|entry| match entry {
            Entry::Write { id, .. } | Entry::Remove { id, .. } => *id,
        });
        for entry in &batch.entries {
            match entry {
                Entry::Write { id, bits, folded } => {
                    for (bit, table) in [(1u8, "text_fts"), (2, "output_fts")] {
                        if bits & bit != 0 {
                            write_entry(&file, "main", table, *id, Some(folded))?;
                            written += 1;
                        }
                    }
                }
                Entry::Remove { id, bit } => {
                    let table = if *bit == 1 { "text_fts" } else { "output_fts" };
                    write_entry(&file, "main", table, *id, None)?;
                    removed += 1;
                }
            }
        }
        entries += batch.entries.len();
        drop(batch);
        if entries >= COMMIT_ENTRIES || since.elapsed() >= COMMIT_TIME {
            commit_file(&file, written, removed, metrics)?;
            file.execute_batch("BEGIN")?;
            (entries, written, removed) = (0, 0, 0);
            since = Instant::now();
        }
        crate::timing::add(crate::timing::Stage::SearchIndex, started.elapsed());
    }
    commit_file(&file, written, removed, metrics)?;
    Ok(())
}

fn commit_file(
    file: &Connection,
    written: u64,
    removed: u64,
    metrics: &SearchMeasurements,
) -> Result<()> {
    if written + removed > 0 {
        crate::fault::check(
            "search.build.before_commit",
            file.path()
                .and_then(|path| std::path::Path::new(path).file_name())
                .and_then(std::ffi::OsStr::to_str)
                .unwrap_or_default(),
        )?;
        metrics.commit.time(|| file.execute_batch("COMMIT"))?;
        metrics
            .postings_written
            .fetch_add(written, Ordering::Relaxed);
        metrics
            .postings_removed
            .fetch_add(removed, Ordering::Relaxed);
    } else {
        file.execute_batch("COMMIT")?;
    }
    Ok(())
}

/// The rows this module declares statements for, for the every-statement test.
#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<Place>();
}

#[cfg(test)]
#[test]
fn stopping_wakes_search_fill_even_while_a_file_holds_its_batch() {
    for held in [0, 32] {
        let parent = Cancellation::default();
        let stop = parent.child();
        let (wake, work) = unbounded();
        let _wake = wake_on_stop(&stop, &wake);
        let (file, _blocked) = bounded(0);
        let (result, done) = bounded(1);
        std::thread::scope(|scope| {
            scope.spawn(move || {
                let mut coordinator = Coordinator {
                    held: Held {
                        measurements: Default::default(),
                        queued: Arc::new(AtomicUsize::new(held)),
                        memory: 64,
                    },
                    reader: Connection::open_in_memory().unwrap(),
                    entered: Default::default(),
                    files: vec![file],
                    wake,
                    stop,
                    wanted: Vec::new(),
                    settle: None,
                };
                let entry = Entry::Remove { id: 1, bit: 1 };
                result
                    .send(coordinator.send(0, vec![entry], &work))
                    .unwrap();
            });
            parent.cancel();
            assert!(matches!(
                done.recv_timeout(Duration::from_secs(10)).unwrap(),
                Err(StoreError::ReadCancelled)
            ));
        });
    }
}
