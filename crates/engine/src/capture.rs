//! Capture: what the watched locations hold, committed to the archive.
//! Capture finds files (a walk of every source, or the paths the watcher
//! names), compares each with the archive's last observation of its
//! location, and commits what differs: new bytes, an append, a rewrite, a
//! file seen back or gone. It writes no index row, and it tells catch-up
//! nothing: the archive's commit is the fact catch-up reads. Repository
//! lookups use the directories named by the selected index's sessions.
//!
//! The comparison needs the archive's last facts for every location at
//! each walk, so capture keeps them in memory, loaded once
//! ([`Location`]): a copy of archive rows that the writer's answers keep
//! current, read again whenever a write it relied on is not confirmed.

use crate::collect::{self, FoundFile, Listing};
use crate::databases::Databases;
use crate::file_capture::{
    CapturedFile, EndOnly, FileCapture, FileOutcome, FileWork, Framing, LONG_READ_BYTES, Named,
};
use crate::parse::input_key;
use crate::pool::{Kind, Pool, Rank, Task};
use crate::retry::Retries;
use crate::run::Phases;
use crate::{Config, EngineError, LoopMsg, Report, compressed, read, repo_lookup, watch};
use polylogue_model::Failure;
use polylogue_sources::{ORIGINS, OriginSpec};
use polylogue_store::read::RevisionPoint;
use polylogue_store::staging::{Op, Store};
use polylogue_store::{
    Archive, FileFacts, KnownInput, Observation, ReadPool, WriterSender, activity,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::os::unix::ffi::OsStringExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, TryRecvError};
use std::time::{Duration, Instant};

/// Every source is walked again at this interval, in case the watcher
/// missed an event.
pub(crate) const WALK_EVERY: Duration = Duration::from_secs(5 * 60);
/// Found files are compared with the archive in slices of about this long,
/// so the loop answers between them.
const COMPARE_FOR: Duration = Duration::from_millis(50);

/// A long file is compared whole again once it has grown by this part of
/// what was last compared, so all its comparisons read a multiple of its
/// length and not its square.
const COMPARED_GROWTH: u64 = 16;
/// The same for one its provider names. Its whole comparison also checks
/// every stored blob, and its files are the longest.
const PROVIDER_COMPARED_GROWTH: u64 = 4;

const COMPARE_IDLE: Duration = Duration::from_secs(5 * 60);
const ROLLOUT_LIMIT: Duration = Duration::from_secs(60 * 60);

/// Only a continuously growing Codex rollout may defer its first timer.
/// All other long files keep the original five-minute deadline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ComparisonDeadline {
    due: Instant,
    limit: Instant,
}

impl ComparisonDeadline {
    fn first(at: Instant, rollout: bool) -> Self {
        let due = at + COMPARE_IDLE;
        Self {
            due,
            limit: if rollout { at + ROLLOUT_LIMIT } else { due },
        }
    }

    fn appended(&mut self, at: Instant) {
        // Replies are collected before the timer queue is drained. An
        // append at or after expiry cannot withdraw an owed comparison.
        if at < self.due {
            self.due = self.limit.min(at + COMPARE_IDLE);
        }
    }
}

const SOURCE_WALK: &str = "source walk";

/// Where the walk of every source stands. Listing the files takes long where
/// there are many or the disk is busy, so a thread of its own does it: the
/// loop goes on storing and parsing what the watcher names.
enum Walk {
    None,
    /// The thread gives what it found when it ends.
    Listing(Receiver<Listing>),
    Listed(Listing),
    /// The found files are compared with the archive. A location that is not
    /// among these paths is checked for having gone.
    Comparing(Comparison),
    /// The locations the walk did not find, still to be looked at. There can
    /// be many: every file below a folder that has since become a link is
    /// there and listed under its other path only.
    Unseen(Vec<PathBuf>),
}

#[derive(Default)]
struct Comparison {
    seen: HashSet<PathBuf>,
    matching: Vec<FoundFile>,
}

impl Walk {
    /// Whether what the walk listed is still being compared.
    fn compares(&self) -> bool {
        matches!(self, Self::Comparing(_) | Self::Unseen(_))
    }
}

/// Where the archive's facts about the watched files stand. Reading those of
/// every file takes long in a large archive, so a thread of its own does it.
/// Until it ends, the facts of a file that is looked at are read by its path.
enum Known {
    Wanted,
    Loading(Receiver<polylogue_store::Result<Vec<KnownInput>>>),
    Loaded,
}

/// A proof belongs to one location, including its input and chain. Only
/// files with a provisional suffix need storage for a clock.
#[derive(Default)]
pub(crate) enum PrefixProof {
    #[default]
    Unknown,
    Whole(u64),
    Provisional(u64, Box<ComparisonDeadline>),
    Due,
}

impl PrefixProof {
    fn through(&self) -> Option<u64> {
        match self {
            Self::Unknown | Self::Due => None,
            Self::Whole(n) | Self::Provisional(n, _) => Some(*n),
        }
    }

    fn deadline(&self) -> Option<ComparisonDeadline> {
        match self {
            Self::Provisional(_, check) => Some(**check),
            _ => None,
        }
    }
}

/// The archive's last facts about one watched location.
pub(crate) struct Location {
    pub(crate) input_id: String,
    pub(crate) origin: &'static OriginSpec,
    /// The file's facts at the last observation; `None` once seen gone.
    pub(crate) facts: Option<FileFacts>,
    /// The chain the location's bytes are stored in, and how many.
    pub(crate) chain: Option<i64>,
    pub(crate) stored: u64,
    pub(crate) comparison: PrefixProof,
    /// The facts a read failed at: the file is tried again only when its
    /// bytes change or the daemon restarts.
    pub(crate) unread: Option<FileFacts>,
}

impl Location {
    pub(crate) fn new(input_id: String, origin: &'static OriginSpec) -> Self {
        Self {
            input_id,
            origin,
            facts: None,
            chain: None,
            stored: 0,
            comparison: PrefixProof::Unknown,
            unread: None,
        }
    }

    /// The prefix a provisional append may rely on until the next whole
    /// comparison. Round growth up to the first byte reaching the limit.
    fn provisional(&self, size: u64, growth: u64) -> Option<EndOnly> {
        let compared = self.comparison.through()?;
        (size > LONG_READ_BYTES && size.saturating_sub(compared) < compared.div_ceil(growth))
            .then_some(EndOnly {
                chain: self.chain?,
                compared: Some(compared),
            })
    }

    /// Whether the file found with the facts `now` is the one last seen, and
    /// longer.
    fn grown(&self, now: FileFacts) -> bool {
        self.facts.is_some_and(|last| {
            (last.device, last.inode) == (now.device, now.inode) && last.size < now.size
        })
    }

    pub(crate) fn never_read(&self) -> bool {
        self.facts.is_none() && self.unread.is_none() && self.stored == 0 && self.chain.is_none()
    }
}

/// A file to compare with the archive's facts.
struct Found {
    file: FoundFile,
    /// It changed, or was read before: it goes ahead of files never read.
    ahead: bool,
}

/// A capture as the pool's work.
fn task(file: FileCapture, rank: Rank, captured: crossbeam_channel::Sender<Captured>) -> Task {
    let (input, path) = (file.input.id.clone(), file.path.clone());
    let told = captured.clone();
    Task {
        kind: kind(&file),
        rank,
        long: file.one_long_part(),
        keeps: false,
        doing: ("storing a source file", path.display().to_string()),
        work: Box::new(FileWork::giving(file, move |stored| {
            // A stopped loop reads stored files from the archive on its next walk.
            captured.send(Captured::File(Box::new(stored))).ok();
        })),
        lost: Box::new(move |panic| {
            // Only the capture loop consumes cuts. Its shutdown ends the task.
            told.send(Captured::Lost { input, path, panic }).ok();
        }),
    }
}

/// How a capture shares the workers.
fn kind(file: &FileCapture) -> Kind {
    if file.holds_worker() {
        Kind::Long
    } else {
        Kind::Other
    }
}

/// Files at several places can share an input. Each has its own bytes and
/// observation, even when what is read of them agrees.
#[derive(Clone, PartialEq, Eq, Hash)]
struct CaptureKey {
    input: String,
    path: PathBuf,
}

struct Waiting {
    capture: FileCapture,
    recheck: bool,
}

#[derive(Default)]
struct WaitingCaptures {
    by_key: HashMap<CaptureKey, Waiting>,
    /// Order within each class is discovery order. The queues only order
    /// work; the plans and changes seen while waiting live in `by_key`.
    changed: VecDeque<CaptureKey>,
    new: VecDeque<CaptureKey>,
}

impl WaitingCaptures {
    fn push(&mut self, key: CaptureKey, capture: FileCapture) -> bool {
        use std::collections::hash_map::Entry;
        match self.by_key.entry(key) {
            Entry::Occupied(mut waiting) => {
                waiting.get_mut().recheck = true;
                false
            }
            Entry::Vacant(waiting) => {
                let order = if capture.at_once {
                    &mut self.changed
                } else {
                    &mut self.new
                };
                order.push_back(waiting.key().clone());
                waiting.insert(Waiting {
                    capture,
                    recheck: false,
                });
                true
            }
        }
    }
}

pub(crate) struct RunningCapture {
    path: PathBuf,
    recheck: bool,
}

/// What a failure of capture is about.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum About {
    /// A file, by its path: a path need not be text.
    File(PathBuf),
    /// A step, by its name.
    Step(String),
}

impl From<&str> for About {
    fn from(step: &str) -> Self {
        Self::Step(step.to_owned())
    }
}

impl From<&String> for About {
    fn from(step: &String) -> Self {
        Self::Step(step.clone())
    }
}

impl From<&Path> for About {
    fn from(path: &Path) -> Self {
        Self::File(path.to_path_buf())
    }
}

impl From<&PathBuf> for About {
    fn from(path: &PathBuf) -> Self {
        Self::File(path.clone())
    }
}

impl From<PathBuf> for About {
    fn from(path: PathBuf) -> Self {
        Self::File(path)
    }
}

/// What a worker's capture did.
enum Captured {
    File(Box<CapturedFile>),
    /// The capture of `input` at `path` ended without saying what it did:
    /// ending it panicked, with the message.
    Lost {
        input: String,
        path: PathBuf,
        panic: String,
    },
}

/// A look at a location that brought no bytes, handed to the archive.
struct Sighting {
    path: PathBuf,
    input: String,
    /// The location's facts before the look, and those it took.
    before: Option<FileFacts>,
    facts: Option<FileFacts>,
    answer: Receiver<polylogue_store::archive::writer::StoredGroup>,
}

pub(crate) struct Capture {
    pub(crate) config: Config,
    pub(crate) archive: Archive,
    pub(crate) blobs: Arc<polylogue_store::blobs::Blobs>,
    pub(crate) writer: WriterSender,
    /// Reads of the archive's facts, through the serving index's files.
    pub(crate) reads: Arc<ReadPool>,
    pub(crate) locations: BTreeMap<PathBuf, Location>,
    known: Known,
    pub(crate) watcher: Option<watch::Roots>,
    pub(crate) wake: Option<crossbeam_channel::Sender<LoopMsg>>,
    /// Paths to compare with the archive: the watcher named them.
    changed: BTreeSet<PathBuf>,
    /// Sources that moved while they were read, and when they are looked
    /// at again.
    again: Option<(Instant, BTreeSet<PathBuf>)>,
    walk_wanted: bool,
    last_walk: Option<Instant>,
    /// Sparse wake list only. A replacement at the same path inherits no timer.
    to_compare: BTreeSet<PathBuf>,
    /// Files found and not yet compared with the archive.
    found: VecDeque<Found>,
    walk: Walk,
    /// The walk in `status` and the log, and its running part.
    walk_stage: Option<[activity::StageHandle; 2]>,
    /// The paths looked at since the walk began to list: what it says of
    /// them may be older.
    looked: BTreeSet<PathBuf>,
    /// How many captures of files never read have been handed to the
    /// pool: they are stored in that order.
    dispatched: u64,
    /// The roots the last look at each found unreadable.
    pub(crate) unreadable: BTreeSet<PathBuf>,
    /// The roots the last walk did not find. A file found under one asks for
    /// another walk, so what is recorded of the root is what is there.
    absent: Vec<PathBuf>,
    /// Captures of files that changed, ahead of those of files never read.
    waiting: WaitingCaptures,
    /// Inputs a capture is in flight for, one at a time each.
    pub(crate) in_flight: HashMap<String, RunningCapture>,
    captured: (
        crossbeam_channel::Sender<Captured>,
        crossbeam_channel::Receiver<Captured>,
    ),
    /// Looks that brought no bytes and wait for the archive's answer.
    sightings: Vec<Sighting>,
    /// The files and steps that fail, by path or by name.
    pub(crate) retries: Retries<About>,
    /// Referenced local files read again by later scans.
    pub(crate) references: crate::local_files::Waiting,
    pub(crate) databases: BTreeMap<PathBuf, &'static OriginSpec>,
    pub(crate) captures: Databases,
    pub(crate) capture_checked: Option<Instant>,
    /// The collectors and the repository lookups.
    /// Told when a step beside the loop has ended, as when a task has.
    answered: crossbeam_channel::Sender<()>,
    pub(crate) background: crate::collectors::Background,
    pub(crate) collected_at: Option<Instant>,
    /// What the last lookups read of each repository.
    repositories: Arc<std::sync::Mutex<repo_lookup::Cache>>,
}

/// Reads what the archive knows of every watched file.
const SOURCE_STATE: &str = "source state";
/// How many of the files stored last a start looks at before the walk.
const RECENT_FILES: usize = 64;
const LISTING: &str = "listing files";

fn walk_stage(part: &'static str) -> [activity::StageHandle; 2] {
    let whole = activity::StageHandle::start_recurring(polylogue_model::missing::stages::CHECKING);
    let part = whole.child(part);
    [whole, part]
}

fn path_of(bytes: Vec<u8>) -> PathBuf {
    std::ffi::OsString::from_vec(bytes).into()
}

fn known_path(known: &KnownInput) -> PathBuf {
    path_of(known.path_bytes.clone())
}

/// The step that writes them ([`repo_lookup`]).
pub(crate) const REPOSITORY_LOOKUPS: &str = "repository lookups";

impl Capture {
    pub(crate) fn new(
        config: Config,
        archive: Archive,
        blobs: Arc<polylogue_store::blobs::Blobs>,
        writer: WriterSender,
        reads: Arc<ReadPool>,
        answered: crossbeam_channel::Sender<()>,
    ) -> Self {
        Self {
            answered,
            config,
            archive,
            blobs,
            writer,
            reads,
            locations: BTreeMap::new(),
            known: Known::Wanted,
            watcher: None,
            wake: None,
            changed: BTreeSet::new(),
            again: None,
            walk_wanted: true,
            last_walk: None,
            to_compare: BTreeSet::new(),
            found: VecDeque::new(),
            walk: Walk::None,
            walk_stage: None,
            looked: BTreeSet::new(),
            waiting: WaitingCaptures::default(),
            in_flight: HashMap::new(),
            unreadable: BTreeSet::new(),
            absent: Vec::new(),
            dispatched: 0,
            captured: crossbeam_channel::unbounded(),
            sightings: Vec::new(),
            retries: Retries::default(),
            references: Default::default(),
            databases: BTreeMap::new(),
            captures: Databases::default(),
            capture_checked: None,
            background: Default::default(),
            collected_at: None,
            repositories: Default::default(),
        }
    }

    /// Refresh generation-bound reads and coverage. Database comparisons
    /// and in-flight captures belong to the archive across an index switch.
    pub(crate) fn serve(&mut self, writer: WriterSender, reads: Arc<ReadPool>) {
        if let Some(watcher) = &self.watcher {
            watcher.growth.serve(Arc::clone(&reads));
        }
        self.writer = writer;
        self.reads = reads;
        // Lookups still running keep the results they began with.
        self.repositories = Default::default();
        self.walk_wanted = true;
    }

    /// The archive's facts are read again before the next comparison: a
    /// write this copy relied on was not confirmed.
    pub(crate) fn reload(&mut self) {
        self.known = Known::Wanted;
        self.locations.clear();
        self.to_compare.clear();
        if self.walk.compares() {
            // A walk compares with the facts of every file: another one does.
            self.walk = Walk::None;
            self.walk_stage = None;
            self.found.clear();
            self.walk_wanted = true;
        }
    }

    fn loaded(&self) -> bool {
        matches!(self.known, Known::Loaded)
    }

    /// Queue verified live checkout files without walking their directories.
    pub(crate) fn instructions(&mut self, paths: std::collections::BTreeSet<PathBuf>) {
        let origin = polylogue_sources::origin::by_name(polylogue_sources::origin::TOOL_CONTEXT)
            .expect("context origin");
        for path in paths {
            if origin.native_document(&path).is_some()
                && !self.found.iter().any(|found| found.file.path == path)
            {
                self.found.push_back(Found {
                    file: FoundFile { path, origin },
                    ahead: true,
                });
            }
        }
    }

    /// Walks every source at the next step.
    pub(crate) fn walk(&mut self) {
        self.walk_wanted = true;
    }

    /// Looks again now at the sources that moved while they were read.
    pub(crate) fn again_now(&mut self) {
        if let Some((_, paths)) = self.again.take() {
            self.changed.extend(paths);
        }
    }

    /// `about` (a file, a step) failed: `status` shows it until it works
    /// again.
    pub(crate) fn failed(
        &mut self,
        about: impl Into<About>,
        failure: Failure,
        report: &mut Report,
    ) {
        report.errors.push(failure.clone());
        self.retries.failed(about.into(), failure, None);
    }

    /// `about` works, or needs nothing any more.
    pub(crate) fn works(&mut self, about: impl Into<About>) {
        // Do not copy each walked path to clear an empty retry list.
        if self.retries.keys().next().is_some() {
            self.retries.ended(&about.into());
        }
    }

    /// A failure ends when its cause is gone. A step's ends when the step
    /// next works; a file's when a capture of it works, and here: when the
    /// file is no longer there. It is gone, or what is at its path now is
    /// a directory or a link, which no capture reads. That holds whatever
    /// the file's origin, and whether or not anything of it was ever
    /// stored. Every look at the sources ends such failures. A file that
    /// is back later is looked at as new: what was remembered of its
    /// unread state goes with the failure. A file that is still there and
    /// cannot be read keeps its failure.
    fn end_failures_of_files_no_longer_there(&mut self) {
        let ended: Vec<About> = self
            .retries
            .keys()
            .filter(|about| {
                let About::File(path) = about else {
                    return false;
                };
                match path.symlink_metadata() {
                    Ok(there) => !there.is_file(),
                    Err(error) => error.kind() == std::io::ErrorKind::NotFound,
                }
            })
            .cloned()
            .collect();
        for about in ended {
            if let About::File(path) = &about
                && let Some(location) = self.locations.get_mut(path)
            {
                location.unread = None;
            }
            self.retries.ended(&about);
        }
    }

    /// Whether nothing is found, queued or running. Sources waiting to be
    /// looked at again later do not count ([`Self::waits`]).
    pub(crate) fn quiet(&self) -> bool {
        self.loaded()
            && !self.walk_wanted
            && self.changed.is_empty()
            && self.found.is_empty()
            && matches!(self.walk, Walk::None)
            && self.waiting.by_key.is_empty()
            && self.in_flight.is_empty()
            && self.sightings.is_empty()
            && !self.captures.pending()
            && !self.watcher.as_ref().is_some_and(watch::Roots::has_changes)
    }

    /// Whether a source waits to be looked at again.
    pub(crate) fn waits(&self) -> bool {
        self.again.is_some()
    }

    /// When capture next has something to look at with no event.
    pub(crate) fn wakes_at(&self) -> Option<Instant> {
        let walk = self
            .last_walk
            .filter(|_| matches!(self.walk, Walk::None))
            .map(|at| at + WALK_EVERY);
        let again = self.again.as_ref().map(|(at, _)| *at);
        let retries = self.retries.next();
        let watch = self.watcher.as_ref().and_then(|roots| roots.missing.next());
        let to_compare = self
            .to_compare
            .iter()
            .filter_map(|path| self.locations.get(path)?.comparison.deadline())
            .map(|check| check.due)
            .min();
        let databases = (!self.databases.is_empty())
            .then(|| self.capture_checked.map(|at| at + self.config.live_every))
            .flatten();
        [walk, again, retries, watch, to_compare, databases]
            .into_iter()
            .flatten()
            .min()
    }

    pub(crate) fn location_id(&self, path: &Path) -> String {
        crate::location_id(&self.config.machine, path)
    }

    /// Finds what changed, compares it with the archive and hands captures
    /// to free workers. Never waits for a worker.
    /// True when found files are left to compare: the next step is wanted
    /// at once.
    pub(crate) fn step(
        &mut self,
        pool: &Pool,
        report: &mut Report,
        phases: &mut Phases,
    ) -> Result<bool, EngineError> {
        self.take_results(report);
        self.load(report)?;
        let mut retry_watch = false;
        // A file whose read failed for a cause that may pass is looked at
        // again when its time has come.
        for about in self.retries.due(Instant::now()) {
            match about {
                About::File(path) => {
                    self.changed.insert(path);
                }
                About::Step(step) => retry_watch |= step == "source watch",
            }
        }
        self.take_watched(report, retry_watch);
        if self
            .again
            .as_ref()
            .is_some_and(|(at, _)| Instant::now() >= *at)
        {
            self.again_now();
        }
        self.compare_due_files();
        self.collect(report);
        self.look(report, phases)?;
        self.compare(report, phases)?;
        self.dispatch(pool)?;
        Ok(!self.found.is_empty() || self.walk.compares())
    }

    /// Queue files whose whole comparison is due, even without a watch event.
    fn compare_due_files(&mut self) {
        let now = Instant::now();
        self.to_compare.retain(|path| {
            let Some(known) = self.locations.get_mut(path) else {
                return false;
            };
            let Some(check) = known.comparison.deadline() else {
                return false;
            };
            if check.due > now {
                return true;
            }
            known.comparison = PrefixProof::Due;
            self.changed.insert(path.clone());
            false
        });
    }

    /// Takes the captures that ended and starts nothing: capture is held
    /// while a new index is selected, so the archive stands still for it.
    pub(crate) fn take_results(&mut self, report: &mut Report) {
        self.take_sightings(report);
        for (step, failures) in self.background.ended() {
            if failures.is_empty() {
                self.works(&step);
            }
            for failure in failures {
                self.failed(&step, failure, report);
            }
            if step == SOURCE_WALK
                && let Walk::Listing(listed) = &self.walk
            {
                // A walk that panicked or was stopped gives nothing.
                self.walk = listed.try_recv().map_or(Walk::None, Walk::Listed);
                if matches!(self.walk, Walk::None) {
                    self.walk_stage = None;
                }
            }
        }
        while let Ok(captured) = self.captured.1.try_recv() {
            match captured {
                Captured::File(file) => self.stored_file(*file, report),
                Captured::Lost { input, path, panic } => {
                    self.ended(&input);
                    let failure = Failure::bug(
                        path.display(),
                        format!("storing the file panicked: {panic}"),
                    );
                    self.failed(path, failure, report);
                }
            }
        }
        // A tool-database read that ended is taken too: while capture is
        // held nothing else would, and it would count as running for ever.
        self.take_database_results(report);
    }

    /// The loop ended: nothing is watched, and a tool-database read ends.
    pub(crate) fn stopped(&mut self) {
        self.watcher = None;
        self.wake = None;
        self.captures = Databases::default();
    }

    /// Begins to read what the archive knows of the watched files, and takes
    /// it once it is read.
    fn load(&mut self, report: &mut Report) -> Result<(), EngineError> {
        let known = match &self.known {
            Known::Loaded => return Ok(()),
            Known::Wanted => return self.begin_load(report),
            Known::Loading(read) => match read.try_recv() {
                Ok(known) => known,
                Err(TryRecvError::Empty) => return Ok(()),
                Err(TryRecvError::Disconnected) => {
                    self.known = Known::Wanted;
                    return Err(EngineError::internal(
                        "reading the source state ended early",
                    ));
                }
            },
        };
        self.known = Known::Wanted;
        for known in known? {
            // What a look has read or stored meanwhile is newer.
            if !self.locations.contains_key(&known_path(&known)) {
                self.take_known(known);
            }
        }
        self.known = Known::Loaded;
        Ok(())
    }

    fn begin_load(&mut self, report: &mut Report) -> Result<(), EngineError> {
        // A read begun before the state was wanted again ends first.
        if self.background.running(SOURCE_STATE) {
            return Ok(());
        }
        // A session still running may have written to its file while no daemon
        // looked, and may write nothing more: of the files stored last, those
        // that differ go before the walk.
        let recent = self
            .reads
            .reader()?
            .recent_watched_paths(&self.config.machine, RECENT_FILES)?;
        for path in recent.into_iter().map(path_of) {
            self.know(&path)?;
            let found = std::fs::metadata(&path).ok().map(|m| FileFacts::of(&m));
            if self
                .locations
                .get(&path)
                .is_some_and(|known| known.facts != found)
            {
                self.changed.insert(path);
            }
        }
        let (reads, machine) = (Arc::clone(&self.reads), self.config.machine.clone());
        let stop = self.archive.stop().clone();
        let (give, read) = std::sync::mpsc::channel();
        self.start(
            SOURCE_STATE,
            move |_| {
                let known = polylogue_store::cancellation::under(&stop, || {
                    reads.background_reader()?.resume_watched_inputs(&machine)
                });
                // A loop that has ended or wants it read again takes none.
                give.send(known).ok();
                Vec::new()
            },
            report,
        );
        if self.background.running(SOURCE_STATE) {
            self.known = Known::Loading(read);
            if self.walk_wanted && self.walk_stage.is_none() {
                self.walk_stage = Some(walk_stage("loading source state"));
            }
        }
        Ok(())
    }

    /// Reads what the archive knows of the file at `path`, unless it is known
    /// or every file's facts are.
    pub(crate) fn know(&mut self, path: &Path) -> Result<(), EngineError> {
        if self.loaded() || self.locations.contains_key(path) {
            return Ok(());
        }
        let known = self
            .reads
            .reader()?
            .known_watched_input_at(&self.config.machine, path.as_os_str().as_encoded_bytes())?;
        if let Some(known) = known {
            self.take_known(known);
        }
        Ok(())
    }

    fn take_known(&mut self, known: KnownInput) {
        let Some(origin) = ORIGINS.iter().find(|origin| origin.name == known.format) else {
            return;
        };
        // An earlier run can have stopped before a whole comparison. A
        // file found shorter since was compared whole for that.
        let due = known.end_only && known.facts.is_some_and(|facts| facts.size >= known.stored);
        self.locations.insert(
            known_path(&known),
            Location {
                facts: known.facts,
                chain: known.chain,
                stored: known.stored,
                comparison: if due {
                    PrefixProof::Due
                } else {
                    PrefixProof::Unknown
                },
                ..Location::new(known.input_id, origin)
            },
        );
    }

    /// Moves what the watcher saw into the paths to look at.
    fn take_watched(&mut self, report: &mut Report, retry_watch: bool) {
        let due = matches!(self.walk, Walk::None)
            && self
                .last_walk
                .is_some_and(|walk| walk.elapsed() >= WALK_EVERY);
        self.walk_wanted |= due;
        let Some(watcher) = self.watcher.as_mut() else {
            return;
        };
        let mut changes = watcher.take();
        let mut errors = changes.errors;
        let refreshed = retry_watch
            || due
            || changes.full
            || !changes.paths.is_empty()
            || watcher
                .missing
                .next()
                .is_some_and(|at| at <= Instant::now());
        if refreshed {
            match watcher.refresh(&self.config, self.archive.stop(), &mut changes.paths) {
                Ok(true) => {}
                // The directories to watch were still changing: the walk
                // finds what no watch reported.
                Ok(false) => self.walk_wanted = true,
                Err(error) => {
                    errors.push(Failure::new("source watch", &EngineError::from(error)));
                }
            }
        }
        // Installing a watch can fail on an unreadable root. Its next
        // metadata event then comes from a parent watch, or from the
        // recovered path, without the active-root flag. Only a new walk
        // can replace the published coverage and clear the walk failure.
        // A directory on the way to an unreadable path that appears can
        // bring that path with it.
        self.walk_wanted |= changes.full
            || changes.paths.iter().any(|path| {
                self.unreadable
                    .iter()
                    .any(|unreadable| unreadable.starts_with(path))
            });
        if let Some(failures) = watcher.watch_changes.take() {
            report.errors.extend(failures);
            // Clear stale failures on restart and publish changes without
            // advancing the last discovery time. A first walk still in
            // progress publishes the new state itself.
            let update = self.archive.source_walks().and_then(|walks| {
                if let Some(mut walk) = walks
                    .into_iter()
                    .find(|walk| walk.machine == self.config.machine)
                    && watcher.coverage(&mut walk.roots)
                {
                    self.writer.coverage(walk)?;
                }
                Ok(())
            });
            if let Err(error) = update {
                self.failed(
                    "capture coverage",
                    Failure::new("capture coverage", &error),
                    report,
                );
            }
        }
        if refreshed && errors.is_empty() {
            self.works("source watch");
        }
        for error in errors {
            report.errors.push(error.clone());
            self.retries.failed(
                "source watch".into(),
                error,
                Some(Instant::now() + crate::retry::RETRY_AFTER),
            );
        }
        self.changed.extend(
            changes
                .paths
                .into_iter()
                .map(|path| collect::database_path(&self.config, &path).unwrap_or(path)),
        );
    }

    /// Runs each origin's collector and the repository lookups, at most
    /// once a minute and with every walk.
    fn collect(&mut self, report: &mut Report) {
        if !self.begins_walk()
            && self
                .collected_at
                .is_some_and(|at| at.elapsed() < Duration::from_secs(60))
        {
            return;
        }
        self.collected_at = Some(Instant::now());
        for origin in ORIGINS {
            let Some(collector) = crate::collectors::of(origin.name) else {
                continue;
            };
            let spool = self.config.root(origin.root).join(
                origin
                    .spool_dir()
                    .expect("an origin with a collector has a spool"),
            );
            let paths = crate::collectors::CollectorPaths {
                home: self.config.roots.home.clone(),
                state: self.config.state_dir(),
                spool,
            };
            let archive = self.collector_archive();
            self.start(
                &format!("{} collector", origin.name),
                move |stop| collector.run(origin.name, &paths, &archive, stop),
                report,
            );
        }
        let reads = Arc::clone(&self.reads);
        let cache = Arc::clone(&self.repositories);
        let dir = self
            .config
            .spool_dir(polylogue_sources::repo_lookup::ORIGIN);
        let read_at =
            polylogue_model::Timestamp::from_unix_ms(self.config.clock.now().as_millisecond())
                .map(|t| t.to_string())
                .unwrap_or_default();
        self.start(
            REPOSITORY_LOOKUPS,
            move |_| {
                let failed = repo_lookup::refresh_named(&reads, &dir, &cache, &read_at).err();
                let subject = format!("{REPOSITORY_LOOKUPS} in {}", dir.display());
                failed
                    .map(|error| Failure::new(&subject, &EngineError::from(error)))
                    .into_iter()
                    .collect()
            },
            report,
        );
    }

    /// Starts a step that may wait for something outside the archive; what
    /// it says is taken when it ends ([`Self::take_results`]).
    pub(crate) fn start(
        &mut self,
        step: &str,
        work: impl FnOnce(&std::sync::atomic::AtomicBool) -> Vec<Failure> + Send + 'static,
        report: &mut Report,
    ) {
        if let Err(error) = self.background.start(step, self.answered.clone(), work) {
            let failure = Failure::new(step, &EngineError::Io(error));
            self.failed(step, failure, report);
        }
    }

    /// Whether the next look begins a walk: one ends before the next.
    fn begins_walk(&self) -> bool {
        self.loaded() && self.walk_wanted && matches!(self.walk, Walk::None)
    }

    /// Finds the files to compare: those at the paths that changed, then
    /// every file under every source once a walk has listed them. A file
    /// written now waits for no walk.
    fn look(&mut self, report: &mut Report, phases: &mut Phases) -> Result<(), EngineError> {
        if self.begins_walk() {
            self.list_sources(report);
        }
        let idle = self.changed.is_empty();
        if !idle {
            phases.enter("finding source files");
            let (found, unreadable) = collect::scan_paths(&self.config, &self.changed);
            self.take_changed(found, unreadable, report)?;
        }
        if self.loaded()
            && matches!(self.walk, Walk::Listed(_))
            && let Walk::Listed(scan) = std::mem::replace(&mut self.walk, Walk::None)
        {
            phases.enter("finding source files");
            self.take_walk(scan, report)?;
        } else if idle && !self.walk.compares() {
            self.capture_databases(&[], false, report)?;
        }
        Ok(())
    }

    /// Begins a walk.
    fn list_sources(&mut self, report: &mut Report) {
        self.walk_wanted = false;
        self.last_walk = Some(Instant::now());
        self.looked.clear();
        let config = self.config.clone();
        let known: collect::KnownFiles = self
            .locations
            .iter()
            .filter_map(|(path, at)| Some((path.clone(), (at.origin.name, at.facts?))))
            .collect();
        let (give, listed) = std::sync::mpsc::channel();
        self.start(
            SOURCE_WALK,
            move |stop| {
                let Some(mut listing) = collect::scan_with_known(&config, &known, stop) else {
                    return Vec::new();
                };
                let errors = std::mem::take(&mut listing.scan.errors);
                // A loop that has ended takes no walk.
                give.send(listing).ok();
                errors
            },
            report,
        );
        if self.background.running(SOURCE_WALK) {
            self.walk = Walk::Listing(listed);
            match &mut self.walk_stage {
                Some([whole, part]) => *part = whole.child(LISTING),
                none => *none = Some(walk_stage(LISTING)),
            }
        }
    }

    /// Takes the files a walk listed.
    fn take_walk(&mut self, listing: Listing, report: &mut Report) -> Result<(), EngineError> {
        let Listing { mut scan, matching } = listing;
        if let Some(watcher) = &self.watcher {
            watcher.coverage(&mut scan.roots);
        }
        for root in &mut scan.roots {
            let area = PathBuf::from(std::ffi::OsString::from_vec(root.path_bytes.clone()));
            let below =
                |about: &&About| matches!(about, About::File(path) if path.starts_with(&area));
            root.unstored = self.retries.keys().filter(below).count() as u64;
        }
        self.last_walk = Some(Instant::now());
        self.absent = scan
            .roots
            .iter()
            .filter(|root| root.status == polylogue_model::capture::Accessibility::Absent)
            .map(|root| std::ffi::OsString::from_vec(root.path_bytes.clone()).into())
            .collect();
        // Another walk settles what a later look may have found otherwise.
        self.walk_wanted |= self.looked.iter().any(|path| {
            scan.unreadable.contains(path) || self.absent.iter().any(|root| path.starts_with(root))
        });
        // Coverage reports the walk; a refused report is the walk's
        // failure and its files are still read.
        let observed_at =
            polylogue_model::Timestamp::from_unix_ms(self.config.clock.now().as_millisecond())
                .ok_or_else(|| EngineError::internal("capture observation time is out of range"))?;
        match self.writer.coverage(polylogue_model::capture::FileWalk {
            version: 1,
            machine: self.config.machine.clone(),
            observed_at,
            roots: scan.roots,
        }) {
            Ok(()) => self.works("capture coverage"),
            Err(error) => self.failed(
                "capture coverage",
                Failure::new("capture coverage", &error),
                report,
            ),
        }
        self.end_failures_of_files_no_longer_there();
        // A root stays unreadable until a look at it finds it readable.
        self.unreadable = scan.unreadable.into_iter().collect();
        report.unreadable_roots = self.unreadable.iter().cloned().collect();
        self.capture_databases(&scan.found, true, report)?;
        let (found, mut seen) = self.in_order(scan.found, false);
        seen.reserve(matching.len());
        self.found.extend(found);
        self.walk = Walk::Comparing(Comparison { seen, matching });
        if let Some([whole, part]) = &mut self.walk_stage {
            *part = whole.child("comparing them with the archive");
        }
        Ok(())
    }

    /// Takes the files at the paths that changed, ahead of what a walk still
    /// has to compare.
    fn take_changed(
        &mut self,
        found: Vec<FoundFile>,
        unreadable: Vec<PathBuf>,
        report: &mut Report,
    ) -> Result<(), EngineError> {
        let changed = std::mem::take(&mut self.changed);
        for path in found.iter().map(|file| &file.path).chain(&changed) {
            self.know(path)?;
        }
        if matches!(self.walk, Walk::Listing(_) | Walk::Listed(_)) {
            self.looked.extend(changed.iter().cloned());
        }
        self.end_failures_of_files_no_longer_there();
        self.walk_wanted |= found
            .iter()
            .any(|file| self.absent.iter().any(|root| file.path.starts_with(root)));
        for path in &changed {
            self.unreadable.remove(path);
        }
        self.unreadable.extend(unreadable);
        report.unreadable_roots = self.unreadable.iter().cloned().collect();
        self.capture_databases(&found, false, report)?;
        let (mut ahead, seen) = self.in_order(found, true);
        ahead.append(&mut self.found);
        self.found = ahead;
        self.gone(&changed, &seen)
    }

    /// The files to compare in their order, and the paths of all of them.
    /// `named` are those the watcher names.
    fn in_order(
        &self,
        mut found: Vec<FoundFile>,
        named: bool,
    ) -> (VecDeque<Found>, HashSet<PathBuf>) {
        found.retain(|file| !file.origin.is_row_dump(&file.path));
        // Both discovery paths return these files in path order.
        found.dedup_by(|a, b| a.path == b.path);
        let seen: HashSet<PathBuf> = found.iter().map(|file| file.path.clone()).collect();
        // A watched file that changed goes ahead of files never read, and
        // those are read newest first, whatever tool wrote them.
        let (new, known): (Vec<_>, Vec<_>) = found.into_iter().partition(|file| {
            self.locations
                .get(&file.path)
                .is_none_or(Location::never_read)
        });
        let now_ns = self.config.clock.now().as_nanosecond();
        let mut new: Vec<_> = new
            .into_iter()
            .map(|file| {
                // A file time in the future is no newer than now: such a
                // file goes after one written now, and they keep their
                // order among themselves.
                let modified = std::fs::metadata(&file.path)
                    .map(|meta| FileFacts::of(&meta).mtime_ns)
                    .unwrap_or(i128::MIN);
                ((modified.min(now_ns), modified <= now_ns, modified), file)
            })
            .collect();
        new.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.path.cmp(&b.1.path)));
        // A file the watcher names is written now: its capture commits at
        // once and goes ahead, as a known file's does.
        let found = known
            .into_iter()
            .map(|file| (file, true))
            .chain(new.into_iter().map(|(_, file)| (file, named)))
            .map(|(file, ahead)| Found { file, ahead })
            .collect();
        (found, seen)
    }

    /// Records the watched locations under `changed` whose file is gone.
    fn gone(
        &mut self,
        changed: &BTreeSet<PathBuf>,
        seen: &HashSet<PathBuf>,
    ) -> Result<(), EngineError> {
        use std::ops::Bound::{Included, Unbounded};
        let unseen: Vec<PathBuf> = changed
            .iter()
            .flat_map(|changed| {
                self.locations
                    .range::<Path, _>((Included(changed.as_path()), Unbounded))
                    .map(|(path, _)| path)
                    .take_while(move |path| path.starts_with(changed))
            })
            .filter(|path| !seen.contains(*path))
            .cloned()
            .collect();
        for path in unseen {
            self.observe_gone(&path)?;
        }
        // Files below a folder that went are known once all are.
        self.walk_wanted |= !self.loaded()
            && changed
                .iter()
                .any(|path| !seen.contains(path) && !self.locations.contains_key(path));
        Ok(())
    }

    /// Records that the file at a watched location is gone, if it is.
    fn observe_gone(&mut self, path: &Path) -> Result<(), EngineError> {
        activity::progressed();
        let location = &self.locations[path];
        if location.facts.is_none() || !self.is_gone(path, location)? {
            return Ok(());
        }
        polylogue_store::fault::check("source.gone", &path.to_string_lossy())?;
        // Looked at again after the read: bytes stored since are not judged
        // gone.
        let head = self
            .reads
            .reader()?
            .latest_stored_chain(&location.input_id)?;
        if let Some(over) = head
            && self.is_gone(path, location)?
        {
            self.sighted(path, Op::Gone { over }, None)?;
        }
        Ok(())
    }

    fn is_gone(&self, path: &Path, location: &Location) -> Result<bool, EngineError> {
        Ok(path.try_exists().is_ok_and(|exists| !exists)
            || (location.origin.native_documents
                && path.is_symlink()
                && collect::instruction_target(&self.config, path)?.is_none()))
    }

    /// Compares found files with the archive's facts and queues a capture for
    /// each that differs, then looks whether the files a walk did not find
    /// are gone; for about [`COMPARE_FOR`].
    fn compare(&mut self, report: &mut Report, phases: &mut Phases) -> Result<(), EngineError> {
        self.compare_for(COMPARE_FOR, report, phases)
    }

    fn compare_for(
        &mut self,
        slice: Duration,
        report: &mut Report,
        phases: &mut Phases,
    ) -> Result<(), EngineError> {
        if self.found.is_empty() && !self.walk.compares() {
            return Ok(());
        }
        phases.enter("comparing source files");
        let started = Instant::now();
        loop {
            // Watched paths and known changes go first. Check the files
            // that matched during listing before starting never-read ones.
            let (file, ahead, matching) = if self.found.front().is_none_or(|f| !f.ahead)
                && let Walk::Comparing(comparison) = &mut self.walk
                && let Some(file) = comparison.matching.pop()
            {
                (file, true, true)
            } else if let Some(Found { file, ahead }) = self.found.pop_front() {
                (file, ahead, false)
            } else {
                break;
            };
            activity::progressed();
            // The file may have changed, disappeared or become an alias
            // since listing, including when the watcher missed that change.
            // One fresh lstat gives both the kind and a regular file's facts.
            let meta = std::fs::symlink_metadata(&file.path).and_then(|meta| {
                if meta.is_symlink() {
                    std::fs::metadata(&file.path).map(|target| (target, true))
                } else {
                    Ok((meta, false))
                }
            });
            if let Ok((meta, alias)) = meta {
                report.inputs_seen += 1;
                self.know(&file.path)?;
                let now = FileFacts::of(&meta);
                let capture = if alias {
                    self.compare_file(&file, now, ahead, report)?
                } else {
                    self.compare_regular(&file, now, ahead, report)?
                };
                if let Some(capture) = capture {
                    report.inputs_changed += u64::from(self.queue(capture));
                }
                if matching && let Walk::Comparing(comparison) = &mut self.walk {
                    comparison.seen.insert(file.path);
                }
            } else if let Walk::Comparing(comparison) = &mut self.walk {
                // It went after it was listed: the walk's end looks whether
                // it is gone.
                comparison.seen.remove(&file.path);
            }
            if started.elapsed() >= slice {
                return Ok(());
            }
        }
        if let Walk::Comparing(Comparison { seen, .. }) = &self.walk {
            let unseen = self
                .locations
                .iter()
                .filter(|(path, location)| location.facts.is_some() && !seen.contains(*path))
                .map(|(path, _)| path.clone())
                .collect();
            self.walk = Walk::Unseen(unseen);
        }
        while let Walk::Unseen(unseen) = &mut self.walk {
            let Some(path) = unseen.pop() else {
                self.walk = Walk::None;
                self.walk_stage = None;
                report.full_scans += 1;
                break;
            };
            self.observe_gone(&path)?;
            if started.elapsed() >= slice {
                break;
            }
        }
        Ok(())
    }

    fn queue(&mut self, capture: FileCapture) -> bool {
        let key = CaptureKey {
            input: capture.input.id.clone(),
            path: capture.path.clone(),
        };
        if let Some(running) = self.in_flight.get_mut(&key.input)
            && key.path == running.path
        {
            // What the archive holds of it is about to change: it is looked
            // at again once its capture has ended.
            running.recheck = true;
            false
        } else {
            self.waiting.push(key, capture)
        }
    }

    /// The capture a found file needs: none when its facts are those the
    /// archive has it stored with.
    pub(crate) fn compare_file(
        &mut self,
        file: &FoundFile,
        now: FileFacts,
        at_once: bool,
        report: &mut Report,
    ) -> Result<Option<FileCapture>, EngineError> {
        if file.path.is_symlink() {
            let Some(target) = collect::instruction_target(&self.config, &file.path)? else {
                return Ok(None);
            };
            // Only the independently admitted target supplies bytes. The link
            // itself is evidence of a second path when its file facts agree.
            let input = self.location_id(&target);
            if self
                .locations
                .get(&file.path)
                .is_some_and(|known| known.input_id == input && known.facts == Some(now))
            {
                return Ok(None);
            }
            let point = self.watched_alias(&input, file.origin, &file.path, now)?;
            let mut location = Location::new(input, file.origin);
            if let Some(point) = &point {
                location.stored = point.length;
                location.chain = Some(point.chain);
            }
            self.locations.insert(file.path.clone(), location);
            if let Some(point) = point {
                self.observe(&file.path, now, point)?;
            } else {
                self.changed.insert(target);
            }
            return Ok(None);
        }
        self.compare_regular(file, now, at_once, report)
    }

    fn compare_regular(
        &mut self,
        file: &FoundFile,
        now: FileFacts,
        at_once: bool,
        report: &mut Report,
    ) -> Result<Option<FileCapture>, EngineError> {
        if file.origin.native_document(&file.path).is_some()
            && self
                .locations
                .get(&file.path)
                .is_some_and(|known| known.input_id != self.location_id(&file.path))
        {
            // The observed alias was replaced with a regular file.
            self.locations.insert(
                file.path.clone(),
                Location::new(self.location_id(&file.path), file.origin),
            );
        }
        let provider = compressed::provider_id(file);
        if let Some(id) = provider {
            let compressed = compressed::is_compressed(file);
            let named = Named::Provider(id);
            if let Some(known) = self.locations.get(&file.path) {
                if known.unread == Some(now) {
                    return Ok(None);
                }
                if known.facts == Some(now) && !matches!(known.comparison, PrefixProof::Due) {
                    self.works(file.path.as_path());
                    return Ok(None);
                }
                // The worker checks the header on the same sample as the tail,
                // before consulting the archive. Route a candidate append by its
                // old ID so discovery need not open and parse that header too.
                if !compressed
                    && known.grown(now)
                    && let Some(end) = known.provisional(now.size, PROVIDER_COMPARED_GROWTH)
                {
                    return Ok(Some(self.capture_of(
                        file,
                        now,
                        at_once,
                        known.input_id.clone(),
                        named,
                        Some(end),
                    )));
                }
            }
            let recorded = read::Source::open(&file.path, now, compressed, None)
                .and_then(|source| (id.read)(&mut source.stream()?));
            let input = match recorded.map_err(EngineError::from) {
                Ok(recorded) => compressed::rollout_input(
                    recorded,
                    &self.config.machine,
                    &file.path,
                    compressed,
                ),
                Err(error) if error.source_changed() => {
                    self.look_again(file.path.clone());
                    return Ok(None);
                }
                Err(error) => {
                    let failure = Failure::new(file.path.display(), &error).doing("capture");
                    self.failed(file.path.as_path(), failure, report);
                    return Ok(None);
                }
            };
            // One whose first record is incomplete is looked at again when
            // it grows.
            let Some(input) = input else {
                self.works(file.path.as_path());
                return Ok(None);
            };
            return Ok(Some(
                self.capture_of(file, now, at_once, input, named, None),
            ));
        }
        let known = self.locations.get(&file.path);
        if let Some(known) = known {
            // Bytes the archive holds are catch-up's to parse. An earlier
            // capture can have stored only part of the file.
            if known.facts == Some(now)
                && known.stored >= now.size
                && !matches!(known.comparison, PrefixProof::Due)
            {
                self.works(file.path.as_path());
                return Ok(None);
            }
            if known.unread == Some(now) {
                return Ok(None);
            }
        }
        // A description vouches for particular bytes, not a path. A changed
        // record or description has to agree with its partner again.
        if (known.is_none() || file.origin.described_files.is_some()) && !collect::recognize(file) {
            return Ok(None);
        }
        if known.is_none() {
            let id = self.location_id(&file.path);
            self.locations
                .insert(file.path.clone(), Location::new(id, file.origin));
        }
        let known = &self.locations[&file.path];
        let grown = known.grown(now) || known.facts == Some(now);
        if !grown && !self.in_flight.contains_key(&known.input_id) {
            // The same file seen at another spelling of its path.
            let alias = self.watched_alias(&known.input_id, known.origin, &file.path, now)?;
            if let Some(point) = alias
                && self.location_id(&file.path) == known.input_id
            {
                let known = self
                    .locations
                    .get_mut(&file.path)
                    .expect("a tracked location");
                known.comparison = PrefixProof::Unknown;
                known.stored = point.length;
                known.chain = Some(point.chain);
                self.observe(&file.path, now, point)?;
                self.works(file.path.as_path());
                return Ok(None);
            }
        }
        let known = &self.locations[&file.path];
        let origin = known.origin;
        let own =
            origin.owned_append_only && file.path.starts_with(self.config.spool_dir(origin.name));
        let document = origin.native_document(&file.path).is_some();
        let named = Named::Location {
            seen: known.facts.is_some(),
            document,
        };
        let end_only = if !grown || document {
            None
        } else if own {
            known.chain.map(|chain| EndOnly {
                chain,
                compared: None,
            })
        } else {
            known.provisional(now.size, COMPARED_GROWTH)
        };
        let input = known.input_id.clone();
        Ok(Some(
            self.capture_of(file, now, at_once, input, named, end_only),
        ))
    }

    fn capture_of(
        &self,
        file: &FoundFile,
        now: FileFacts,
        at_once: bool,
        input: String,
        named: Named,
        end_only: Option<EndOnly>,
    ) -> FileCapture {
        // A stored location keeps the origin its input was stored under.
        let origin = match (named, self.locations.get(&file.path)) {
            (Named::Location { .. }, Some(known)) => known.origin,
            _ => compressed::read_as(file.origin),
        };
        FileCapture {
            path: file.path.clone(),
            input: input_key(input, origin, false),
            origin,
            named,
            end_only,
            compressed: compressed::is_compressed(file),
            facts: now,
            at_once,
            observation: self.config.observation(&file.path, Some(now)),
            held: self
                .locations
                .get(&file.path)
                .map_or(0, |known| known.stored),
            chunk: self.config.chunk,
            framing: match named {
                Named::Provider(_) => Framing::Stream,
                Named::Location { .. } => Framing::of(origin, &file.path),
            },
            references: crate::local_files::ReferenceCapture::of(
                origin,
                &self.config,
                &self.references,
            ),
        }
    }

    /// The source at `path` moved while it was read: it is looked at again
    /// after `live_every`.
    pub(crate) fn look_again(&mut self, path: PathBuf) {
        let (_, paths) = self
            .again
            .get_or_insert_with(|| (Instant::now() + self.config.live_every, BTreeSet::new()));
        paths.insert(path);
    }

    /// The input's newest revision, when the same file was seen at another
    /// spelling of `path` with the facts it has now.
    fn watched_alias(
        &self,
        input: &str,
        origin: &OriginSpec,
        path: &Path,
        now: FileFacts,
    ) -> Result<Option<RevisionPoint>, EngineError> {
        Ok(self.reads.reader()?.unchanged_watched_alias(
            input,
            origin.name,
            &self.config.machine,
            path.as_os_str().as_encoded_bytes(),
            now,
        )?)
    }

    /// Records the path and facts of a file found holding a stored revision.
    fn observe(
        &mut self,
        path: &Path,
        now: FileFacts,
        point: RevisionPoint,
    ) -> Result<(), EngineError> {
        let seen = Op::Seen {
            over: point,
            point,
            compared: false,
        };
        self.sighted(path, seen, Some(now))?;
        self.locations
            .get_mut(path)
            .expect("a tracked location")
            .unread = None;
        self.refresh_instruction_aliases(path, now);
        Ok(())
    }

    /// Queues a look at `path` that brings no bytes and takes its facts; the
    /// archive's answer is taken later ([`Self::take_sightings`]).
    fn sighted(
        &mut self,
        path: &Path,
        op: Op,
        facts: Option<FileFacts>,
    ) -> Result<(), EngineError> {
        let seen = self.config.observation(path, facts);
        let known = self.locations.get_mut(path).expect("a tracked location");
        let input = input_key(known.input_id.clone(), known.origin, false);
        let step = Store::new(input, op, Some(seen));
        let answer = self
            .writer
            .archive()
            .enqueue_originals(vec![vec![step]], false)?;
        self.sightings.push(Sighting {
            path: path.to_path_buf(),
            input: known.input_id.clone(),
            before: known.facts,
            facts,
            answer,
        });
        known.facts = facts;
        Ok(())
    }

    /// Takes the archive's answers to the looks that brought no bytes. The
    /// location of a refused one is known as before it, so the next look at
    /// the file compares it again. One made against a revision that is no
    /// longer the newest is no failure.
    fn take_sightings(&mut self, report: &mut Report) {
        for sighting in std::mem::take(&mut self.sightings) {
            let answer = match sighting.answer.try_recv() {
                Err(TryRecvError::Empty) => {
                    self.sightings.push(sighting);
                    continue;
                }
                Err(TryRecvError::Disconnected) => Err(polylogue_store::StoreError::WriterGone),
                Ok(group) => group.one(),
            };
            let Sighting {
                path,
                input,
                before,
                facts,
                ..
            } = sighting;
            let error = match answer {
                Ok(_) => {
                    self.works(path);
                    continue;
                }
                Err(error) => EngineError::from(error),
            };
            if let Some(known) = self.locations.get_mut(&path)
                && known.input_id == input
                && known.facts == facts
            {
                known.facts = before;
            }
            if error.source_changed() {
                self.look_again(path);
                continue;
            }
            let failure = Failure::new(path.display(), &error).doing("record a look at a file");
            report.errors.push(failure.clone());
            let after = Instant::now() + crate::retry::RETRY_AFTER;
            self.retries.failed(path.into(), failure, Some(after));
        }
    }

    fn refresh_instruction_aliases(&mut self, path: &Path, facts: FileFacts) {
        let known = &self.locations[path];
        if !known.origin.native_documents
            || path.is_symlink()
            || !(known.origin.side_file).is_some_and(|classify| {
                classify(path).is_some_and(|file| {
                    file.kind == polylogue_sources::locations::SideKind::Instructions
                })
            })
        {
            return;
        }
        self.changed.extend(
            self.locations
                .iter()
                .filter(|(other, location)| {
                    other.as_path() != path
                        && location.input_id == known.input_id
                        && location.facts != Some(facts)
                })
                .map(|(other, _)| other.clone()),
        );
    }

    /// Hands queued captures to the pool, one per input, while a worker
    /// will reach them soon: those of changed files with the rank that
    /// goes before everything, those of files never read in the order
    /// they were found ([`Rank`]).
    fn dispatch(&mut self, pool: &Pool) -> Result<(), EngineError> {
        let captured = self.captured.0.clone();
        self.dispatch_with(
            |kind, rank| pool.has_room(kind, rank),
            |capture, rank| pool.submit(task(capture, rank, captured.clone())),
        )
    }

    fn dispatch_with(
        &mut self,
        mut has_room: impl FnMut(Kind, Rank) -> Result<bool, EngineError>,
        mut submit: impl FnMut(FileCapture, Rank),
    ) -> Result<(), EngineError> {
        for changed in [true, false] {
            let queue = if changed {
                &mut self.waiting.changed
            } else {
                &mut self.waiting.new
            };
            // The queue is in the order of storing, and the pool ranks a
            // capture by when it was handed over: none is handed over past
            // one the pool does not let in now.
            while let Some(at) = queue
                .iter()
                .position(|key| !self.in_flight.contains_key(&key.input))
            {
                let rank = if changed {
                    Rank::Changed
                } else {
                    Rank::New(self.dispatched)
                };
                if !has_room(kind(&self.waiting.by_key[&queue[at]].capture), rank)? {
                    break;
                }
                let key = queue.remove(at).expect("a queued capture");
                let Waiting { capture, recheck } =
                    self.waiting.by_key.remove(&key).expect("a queued capture");
                self.in_flight.insert(
                    key.input,
                    RunningCapture {
                        path: capture.path.clone(),
                        recheck,
                    },
                );
                self.dispatched += 1;
                submit(capture, rank);
            }
        }
        Ok(())
    }

    /// The capture of `input` ended: its path is looked at again when it
    /// was found changed meanwhile.
    pub(crate) fn ended(&mut self, input: &str) {
        if let Some(RunningCapture {
            path,
            recheck: true,
        }) = self.in_flight.remove(input)
        {
            self.changed.insert(path);
        }
    }

    /// A file's capture ended: the location takes what the archive now
    /// holds of its input.
    pub(crate) fn stored_file(&mut self, captured: CapturedFile, report: &mut Report) {
        let CapturedFile {
            file,
            read,
            stored,
            times,
            reached,
            provisional_at,
            result,
            ..
        } = captured;
        self.ended(&file.input.id);
        // The facts taken here are newer than those being read.
        if let Err(error) = self.know(&file.path) {
            report
                .errors
                .push(Failure::new(file.path.display(), &error).doing("capture"));
            self.reload();
        }
        report.bytes_read += read + times.prefix_bytes;
        report.bytes_stored += stored;
        report.file_capture.add(times);
        if times.prefix_bytes != 0 {
            *report
                .prefix_bytes_by_origin
                .entry(file.origin.name.to_owned())
                .or_default() += times.prefix_bytes;
        }
        let result = match result {
            Ok(FileOutcome::Redirect(input)) => {
                // Nothing was read from or written to the old chain. Keep
                // its comparison debt and serialize on the actual input.
                if let Some(input) = input {
                    let mut file = file;
                    file.input.id = input;
                    file.end_only = None;
                    self.queue(file);
                } else {
                    self.works(file.path);
                }
                return;
            }
            Ok(FileOutcome::Stored(())) => Ok(()),
            Err(error) => Err(error),
        };
        // A file named by its provider's ID is known at its place once the
        // archive holds it there.
        if result.is_ok()
            && matches!(file.named, Named::Provider(_))
            && self
                .locations
                .get(&file.path)
                .is_none_or(|known| known.input_id != file.input.id)
        {
            let location = Location::new(file.input.id.clone(), file.origin);
            self.locations.insert(file.path.clone(), location);
        }
        let mut known = self
            .locations
            .get_mut(&file.path)
            .filter(|known| known.input_id == file.input.id);
        if let (Some(known), Some(reached)) = (&mut known, reached) {
            if let Some(watcher) = &self.watcher {
                let length = if file.compressed {
                    file.facts.size
                } else {
                    reached.length
                };
                watcher
                    .growth
                    .committed(&file.path, length, self.config.clock.now().into());
            }
            if let Some(EndOnly {
                compared: Some(through),
                chain,
            }) = file.end_only
            {
                // A reply may arrive after expiry or after the location was
                // reloaded. It cannot grant a new proof of the old prefix.
                if known.chain != Some(chain)
                    || reached.chain != chain
                    || known.comparison.through() != Some(through)
                {
                    known.comparison = PrefixProof::Due;
                    self.changed.insert(file.path.clone());
                } else {
                    let rollout = matches!(file.named, Named::Provider(_))
                        && file.origin.name == "codex"
                        && !file.compressed;
                    let append =
                        provisional_at.filter(|_| rollout && reached.length > known.stored);
                    if let PrefixProof::Provisional(_, check) = &mut known.comparison {
                        if let Some(at) = append {
                            check.appended(at);
                        }
                    } else {
                        let at = append.unwrap_or_else(Instant::now);
                        known.comparison = PrefixProof::Provisional(
                            through,
                            Box::new(ComparisonDeadline::first(at, rollout)),
                        );
                        self.to_compare.insert(file.path.clone());
                    }
                }
            } else {
                known.comparison = PrefixProof::Whole(reached.length);
                self.to_compare.remove(&file.path);
            }
            known.stored = reached.length;
            known.chain = Some(reached.chain);
        }
        let error = match result {
            Ok(()) => {
                if let Some(known) = known {
                    known.unread = None;
                    known.facts = Some(file.facts);
                }
                self.refresh_instruction_aliases(&file.path, file.facts);
                self.works(file.path);
                return;
            }
            Err(error) if matches!(error, EngineError::Stopped) || error.source_changed() => {
                return self.look_again(file.path);
            }
            Err(error) => error,
        };
        let failure = Failure::new(file.path.display(), &error).doing("capture");
        report.errors.push(failure.clone());
        // Whether another attempt at the unchanged file can succeed.
        let passing = match &error {
            // Damage to stored bytes, and a defect (the capture panicked),
            // stay as they are.
            EngineError::Store(error) => !matches!(
                polylogue_model::HasCause::cause(error),
                polylogue_model::Cause::Bug | polylogue_model::Cause::StoredData
            ),
            EngineError::Io(error) => error.kind() != std::io::ErrorKind::PermissionDenied,
            _ => false,
        };
        let mut after = None;
        if !passing {
            // It waits for the file to change.
            if let Some(known) = known {
                known.unread = Some(file.facts);
            }
        } else if matches!(error, EngineError::Store(_)) {
            self.look_again(file.path.clone());
        } else {
            // Too many open files, a full disk, a mount that answers again.
            after = Some(Instant::now() + crate::retry::RETRY_AFTER);
        }
        self.retries.failed(file.path.into(), failure, after);
    }
}

impl Config {
    pub(crate) fn observation(&self, path: &Path, facts: Option<FileFacts>) -> Observation {
        observation(&self.machine, &self.host, &self.clock, path, facts)
    }
}

/// This host's observation of the file at `path`, now.
pub(crate) fn observation(
    machine: &str,
    host: &str,
    clock: &polylogue_model::WallClock,
    path: &Path,
    facts: Option<FileFacts>,
) -> Observation {
    Observation {
        machine: machine.into(),
        host: host.into(),
        path: path.display().to_string(),
        path_bytes: path.as_os_str().as_encoded_bytes().to_vec(),
        facts,
        seen_at_ms: clock.now().as_millisecond(),
        import: None,
        container: None,
        database: None,
    }
}

#[cfg(test)]
mod tests;
