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

use crate::collect::{self, FoundFile};
use crate::databases::Databases;
use crate::file_capture::{CapturedFile, FileCapture, Framing};
use crate::parse::input_key;
use crate::pool::{Kind, Pool, Rank, Task};
use crate::retry::Retries;
use crate::run::Phases;
use crate::{Config, EngineError, LoopMsg, Report, compressed, read, repo_lookup, watch};
use polylogue_model::Failure;
use polylogue_sources::{ORIGINS, OriginSpec};
use polylogue_store::{
    Archive, Batch, Change, FileFacts, InFlight, KnownInput, Observation, ReadPool, WriterSender,
    activity,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Every source is walked again at this interval, in case the watcher
/// missed an event.
pub(crate) const WALK_EVERY: Duration = Duration::from_secs(5 * 60);
/// Found files are compared with the archive in slices of about this long,
/// so the loop answers between them.
const COMPARE_FOR: Duration = Duration::from_millis(50);
/// While capture is quiet, one file whose growth was compared only at its
/// tail is compared whole with its stored bytes at this interval.
pub(crate) const SWEEP_EVERY: Duration = Duration::from_secs(30);
/// The stored bytes, ending where the stored prefix ends, that growth of a
/// file already compared whole in this run is compared with.
pub(crate) const APPEND_TAIL_BYTES: u64 = 4096;

/// A file this run of the daemon compared whole with its stored bytes, or
/// stored itself: growth of that same file is compared only at the end of
/// the stored prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Verified {
    pub(crate) device: u64,
    pub(crate) inode: u64,
    /// When the whole stored prefix was last compared or stored.
    pub(crate) at: Instant,
    /// Whether growth since then was compared only at its tail: the sweep
    /// compares the whole file again.
    pub(crate) tail_only: bool,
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
    /// The facts a read failed at: the file is tried again only when its
    /// bytes change or the daemon restarts.
    pub(crate) unread: Option<FileFacts>,
    /// Whether this run compared or stored the whole stored prefix of the
    /// file now at the path; never carried across a restart.
    pub(crate) verified: Option<Verified>,
}

impl Location {
    pub(crate) fn new(input_id: String, origin: &'static OriginSpec) -> Self {
        Self {
            input_id,
            origin,
            facts: None,
            chain: None,
            stored: 0,
            unread: None,
            verified: None,
        }
    }

    /// Records that the whole stored prefix now matches the file with
    /// `facts`.
    pub(crate) fn verified(&mut self, facts: FileFacts) {
        self.verified = Some(Verified {
            device: facts.device,
            inode: facts.inode,
            at: Instant::now(),
            tail_only: false,
        });
    }

    /// Whether growth to `now` can be compared at the tail alone: the same
    /// file on the same device, compared whole or stored in this run, that
    /// only grew from the facts last seen with times that did not go back.
    fn grows_verified(&self, now: FileFacts) -> bool {
        let (Some(verified), Some(last)) = (self.verified, self.facts) else {
            return false;
        };
        verified.device == now.device
            && verified.inode == now.inode
            && last.device == now.device
            && last.inode == now.inode
            && now.size >= last.size
            && now.size > self.stored
            && now.mtime_ns >= last.mtime_ns
            && now.ctime_ns >= last.ctime_ns
    }

    pub(crate) fn never_read(&self) -> bool {
        self.facts.is_none() && self.unread.is_none() && self.stored == 0 && self.chain.is_none()
    }
}

/// A capture compared and waiting for a worker.
enum Queued {
    File(Box<FileCapture>),
    Rollout(Box<compressed::RolloutCapture>),
}

impl Queued {
    fn input(&self) -> &str {
        match self {
            Self::File(file) => &file.input.id,
            Self::Rollout(rollout) => &rollout.input,
        }
    }

    fn path(&self) -> &Path {
        match self {
            Self::File(file) => &file.path,
            Self::Rollout(rollout) => &rollout.path,
        }
    }

    fn key(&self) -> CaptureKey {
        CaptureKey {
            input: self.input().to_owned(),
            rollout_path: match self {
                Self::File(_) => None,
                Self::Rollout(rollout) => Some(rollout.path.clone()),
            },
        }
    }

    /// How the capture shares the workers.
    fn kind(&self) -> Kind {
        match self {
            Self::File(file) if !file.holds_worker() => Kind::Other,
            Self::File(_) | Self::Rollout(_) => Kind::Long,
        }
    }

    fn task(self, rank: Rank, captured: crossbeam_channel::Sender<Captured>) -> Task {
        let doing = |what, path: &Path| (what, path.display().to_string());
        let kind = self.kind();
        let cut = {
            let (captured, input, path) = (
                captured.clone(),
                self.input().to_owned(),
                self.path().to_path_buf(),
            );
            move |panic: Option<String>| {
                let _ = captured.send(Captured::Cut { input, path, panic });
            }
        };
        match self {
            Self::File(file) => Task {
                kind,
                rank,
                long: file.one_long_part(),
                keeps: false,
                doing: doing("storing a source file", &file.path),
                work: Box::new(crate::file_capture::FileWork::giving(
                    *file,
                    move |stored| {
                        let _ = captured.send(Captured::File(Box::new(stored)));
                    },
                )),
                lost: Box::new(move |panic| cut(Some(panic))),
            },
            Self::Rollout(rollout) => Task {
                kind,
                rank,
                long: true,
                keeps: false,
                doing: doing("storing a captured rollout", &rollout.path),
                work: Box::new(RolloutWork {
                    queued: Instant::now(),
                    rollout: Some(rollout),
                    stored: None,
                    captured,
                    cut: Some(Box::new(cut.clone())),
                }),
                lost: Box::new(move |panic| cut(Some(panic))),
            },
        }
    }
}

/// Rollouts can share an input across physical copies. Each copy has its
/// own bytes and observation, even when its decoded records agree.
#[derive(Clone, PartialEq, Eq, Hash)]
struct CaptureKey {
    input: String,
    rollout_path: Option<PathBuf>,
}

struct Waiting {
    capture: Queued,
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
    fn push(&mut self, key: CaptureKey, capture: Queued, ahead: bool) -> bool {
        use std::collections::hash_map::Entry;
        match self.by_key.entry(key) {
            Entry::Occupied(mut waiting) => {
                waiting.get_mut().recheck = true;
                false
            }
            Entry::Vacant(waiting) => {
                let order = if ahead {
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

/// A rollout's capture as the pool's work: one part, which cannot be
/// interrupted.
struct RolloutWork {
    queued: Instant,
    rollout: Option<Box<compressed::RolloutCapture>>,
    stored: Option<Box<compressed::CapturedRollout>>,
    captured: crossbeam_channel::Sender<Captured>,
    /// Tells capture that the rollout was not stored: a stop came first,
    /// or storing it panicked, with the message.
    cut: Option<Box<dyn FnOnce(Option<String>) + Send>>,
}

impl crate::pool::Work<crate::pool::Context> for RolloutWork {
    fn bytes(&self) -> u64 {
        0
    }

    fn part(&mut self, context: &crate::pool::Context, _: &crate::pool::Hand<'_>) -> bool {
        if let Some(rollout) = self.rollout.take() {
            let waited = self.queued.elapsed().as_secs_f64();
            let mut stored = rollout.run(context);
            stored.times.worker_queue_seconds = waited;
            self.stored = Some(Box::new(stored));
        }
        false
    }

    fn end(mut self: Box<Self>, cut: Option<crate::pool::Cut>) -> crate::pool::Reply {
        let captured = self.captured.clone();
        match self.stored.take() {
            Some(mut stored) => Box::new(move || {
                stored.answered();
                let _ = captured.send(Captured::Rollout(stored));
            }),
            None => {
                let tell = self.cut.take();
                let panic = match cut {
                    Some(crate::pool::Cut::Panicked(panic)) => Some(panic),
                    _ => None,
                };
                Box::new(move || {
                    if let Some(tell) = tell {
                        tell(panic);
                    }
                })
            }
        }
    }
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
    Rollout(Box<compressed::CapturedRollout>),
    /// The capture of `input` at `path` ended without storing: a stop
    /// came first, or it panicked, with the message.
    Cut {
        input: String,
        path: PathBuf,
        panic: Option<String>,
    },
}

pub(crate) struct Capture {
    pub(crate) config: Config,
    pub(crate) archive: Archive,
    pub(crate) blobs: Arc<polylogue_store::blobs::Blobs>,
    pub(crate) writer: WriterSender,
    /// Reads of the archive's facts, through the serving index's files.
    pub(crate) reads: Arc<ReadPool>,
    pub(crate) locations: BTreeMap<PathBuf, Location>,
    loaded: bool,
    pub(crate) watcher: Option<watch::Roots>,
    pub(crate) wake: Option<crossbeam_channel::Sender<LoopMsg>>,
    /// Paths to compare with the archive: the watcher named them.
    changed: BTreeSet<PathBuf>,
    /// Sources that moved while they were read, and when they are looked
    /// at again.
    again: Option<(Instant, BTreeSet<PathBuf>)>,
    walk_wanted: bool,
    last_walk: Option<Instant>,
    /// Files found and not yet compared with the archive.
    found: VecDeque<(FoundFile, bool)>,
    /// The paths the walk in progress found: a location it did not find is
    /// checked for having gone.
    walked: Option<HashSet<PathBuf>>,
    /// How many captures of files never read have been handed to the
    /// pool: they are stored in that order.
    dispatched: u64,
    /// The roots the last look at each found unreadable.
    pub(crate) unreadable: BTreeSet<PathBuf>,
    /// Captures of files that changed, ahead of those of files never read.
    waiting: WaitingCaptures,
    /// Inputs a capture is in flight for, one at a time each.
    pub(crate) in_flight: HashMap<String, RunningCapture>,
    captured: (
        crossbeam_channel::Sender<Captured>,
        crossbeam_channel::Receiver<Captured>,
    ),
    /// The files and steps that fail, by path or by name.
    pub(crate) retries: Retries<About>,
    pub(crate) databases: BTreeMap<PathBuf, &'static OriginSpec>,
    pub(crate) captures: Databases,
    pub(crate) capture_checked: Option<Instant>,
    collectors: crate::collectors::Collectors,
    pub(crate) collected_at: Option<Instant>,
    pub(crate) lookups: repo_lookup::Background,
    pub(crate) lookups_at: Option<Instant>,
    /// When the last quiet-time comparison of a whole file was made.
    swept_at: Option<Instant>,
}

impl Capture {
    pub(crate) fn new(
        config: Config,
        archive: Archive,
        blobs: Arc<polylogue_store::blobs::Blobs>,
        writer: WriterSender,
        reads: Arc<ReadPool>,
    ) -> Self {
        Self {
            config,
            archive,
            blobs,
            writer,
            reads,
            locations: BTreeMap::new(),
            loaded: false,
            watcher: None,
            wake: None,
            changed: BTreeSet::new(),
            again: None,
            walk_wanted: true,
            last_walk: None,
            found: VecDeque::new(),
            walked: None,
            waiting: WaitingCaptures::default(),
            in_flight: HashMap::new(),
            unreadable: BTreeSet::new(),
            dispatched: 0,
            captured: crossbeam_channel::unbounded(),
            retries: Retries::default(),
            databases: BTreeMap::new(),
            captures: Databases::default(),
            capture_checked: None,
            collectors: Default::default(),
            collected_at: None,
            lookups: Default::default(),
            lookups_at: None,
            swept_at: None,
        }
    }

    /// Refresh generation-bound reads and coverage. Database comparisons
    /// and in-flight captures belong to the archive across an index switch.
    pub(crate) fn serve(&mut self, writer: WriterSender, reads: Arc<ReadPool>) {
        self.writer = writer;
        self.reads = reads;
        self.lookups.forget();
        self.lookups_at = None;
        self.walk_wanted = true;
    }

    /// The archive's facts are read again before the next comparison: a
    /// write this copy relied on was not confirmed.
    pub(crate) fn reload(&mut self) {
        self.loaded = false;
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
        self.retries.ended(&about.into());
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
        !self.walk_wanted
            && self.changed.is_empty()
            && self.found.is_empty()
            && self.walked.is_none()
            && self.waiting.by_key.is_empty()
            && self.in_flight.is_empty()
            && !self.captures.pending()
            && !self.watcher.as_ref().is_some_and(watch::Roots::has_changes)
    }

    /// Whether a source waits to be looked at again.
    pub(crate) fn waits(&self) -> bool {
        self.again.is_some()
    }

    /// When capture next has something to look at with no event.
    pub(crate) fn wakes_at(&self) -> Option<Instant> {
        let walk = self.last_walk.map(|at| at + WALK_EVERY);
        let again = self.again.as_ref().map(|(at, _)| *at);
        let retries = self.retries.next();
        let databases = (!self.databases.is_empty())
            .then(|| self.capture_checked.map(|at| at + self.config.live_every))
            .flatten();
        let sweep = (self.quiet() && self.sweep_next().is_some()).then(|| {
            self.swept_at
                .map_or_else(Instant::now, |at| at + SWEEP_EVERY)
        });
        [walk, again, retries, databases, sweep]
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
        self.load(phases)?;
        self.take_watched(report);
        // A file whose read failed for a cause that may pass is looked at
        // again when its time has come.
        for about in self.retries.due(Instant::now()) {
            if let About::File(path) = about {
                self.changed.insert(path);
            }
        }
        if self
            .again
            .as_ref()
            .is_some_and(|(at, _)| Instant::now() >= *at)
        {
            self.again_now();
        }
        self.collect(report);
        self.look(report, phases)?;
        self.compare(report, phases)?;
        if self.quiet() && self.swept_at.is_none_or(|at| at.elapsed() >= SWEEP_EVERY) {
            self.sweep(report)?;
        }
        self.dispatch(pool)?;
        Ok(!self.found.is_empty() || self.walked.is_some())
    }

    /// Takes the captures that ended and starts nothing: capture is held
    /// while a new index is selected, so the archive stands still for it.
    pub(crate) fn take_results(&mut self, report: &mut Report) {
        while let Ok(captured) = self.captured.1.try_recv() {
            match captured {
                Captured::File(file) => self.stored_file(*file, report),
                Captured::Rollout(rollout) => self.stored_rollout(*rollout, report),
                Captured::Cut { input, path, panic } => {
                    self.ended(&input);
                    if let Some(panic) = panic {
                        let failure = Failure::bug(
                            path.display(),
                            format!("storing the file panicked: {panic}"),
                        );
                        self.failed(path, failure, report);
                    }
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

    pub(crate) fn load(&mut self, phases: &mut Phases) -> Result<(), EngineError> {
        if self.loaded {
            return Ok(());
        }
        phases.enter("loading source state");
        let known: Vec<KnownInput> = self
            .reads
            .reader()?
            .known_watched_inputs(&self.config.machine)?;
        for location in self.locations.values_mut() {
            *location = Location::new(std::mem::take(&mut location.input_id), location.origin);
        }
        for mut known in known {
            use std::os::unix::ffi::OsStringExt;
            let path = PathBuf::from(std::ffi::OsString::from_vec(std::mem::take(
                &mut known.path_bytes,
            )));
            let Some(origin) = ORIGINS.iter().find(|origin| origin.name == known.format) else {
                continue;
            };
            let location = self
                .locations
                .entry(path)
                .or_insert_with(|| Location::new(known.input_id.clone(), origin));
            *location = Location {
                facts: known.facts,
                chain: known.chain,
                stored: known.stored,
                ..Location::new(known.input_id, origin)
            };
        }
        self.loaded = true;
        Ok(())
    }

    /// Moves what the watcher saw into the paths to look at.
    fn take_watched(&mut self, report: &mut Report) {
        let due = self
            .last_walk
            .is_some_and(|walk| walk.elapsed() >= WALK_EVERY);
        self.walk_wanted |= due;
        let Some(watcher) = self.watcher.as_mut() else {
            return;
        };
        let changes = watcher.take();
        self.walk_wanted |= changes.full;
        let mut errors = changes.errors;
        let refreshed = due || changes.full || !changes.paths.is_empty();
        if refreshed {
            match watcher.refresh(&self.config, self.archive.stop()) {
                Ok(true) => {}
                // The directories to watch were still changing: the walk
                // finds what no watch reported.
                Ok(false) => self.walk_wanted = true,
                Err(error) => {
                    errors.push(Failure::new("source watch", &EngineError::from(error)));
                    self.walk_wanted = true;
                }
            }
        }
        if refreshed && errors.is_empty() {
            self.works("source watch");
        }
        for error in errors {
            self.failed("source watch", error, report);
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
        if !self.walk_wanted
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
            let _doing = activity::doing_on("running a collector", origin.name);
            let spool = self.config.root(origin.root).join(
                origin
                    .spool_dir()
                    .expect("an origin with a collector has a spool"),
            );
            let state = self.config.state_dir();
            let paths = crate::collectors::CollectorPaths {
                home: &self.config.home,
                state: &state,
                spool: &spool,
            };
            let archive = self.collector_archive();
            let step = format!("{} collector", origin.name);
            let errors = self.collectors.run(origin.name, collector, &paths, archive);
            if errors.is_empty() {
                self.works(&step);
            }
            for error in errors {
                self.failed(&step, error, report);
            }
        }
        match self.refresh_lookups() {
            Ok(()) => self.works("repository lookups"),
            Err(error) => self.failed("repository lookups", error, report),
        }
    }

    /// Starts writing the repository lookups for the working directories
    /// the index holds, at most once a minute, on their own thread
    /// ([`repo_lookup::Background`]); a later look collects what it writes.
    fn refresh_lookups(&mut self) -> Result<(), Failure> {
        if self
            .lookups_at
            .is_some_and(|at| at.elapsed() < Duration::from_secs(60))
            || self.lookups.running()
        {
            return Ok(());
        }
        let dir = self
            .config
            .spool_dir(polylogue_sources::repo_lookup::ORIGIN);
        let read_at =
            polylogue_model::Timestamp::from_unix_ms(self.config.clock.now().as_millisecond())
                .map(|t| t.to_string())
                .unwrap_or_default();
        let started = self
            .lookups
            .start(Arc::clone(&self.reads), dir.clone(), read_at);
        if !matches!(started, Ok(false)) {
            self.lookups_at = Some(Instant::now());
        }
        started.map(|_| ()).map_err(|e| {
            Failure::new(
                format_args!("repository lookups in {}", dir.display()),
                &EngineError::from(e),
            )
        })
    }

    /// Finds the files to compare: every file under every source when a
    /// walk is due, else the files at the paths that changed.
    fn look(&mut self, report: &mut Report, phases: &mut Phases) -> Result<(), EngineError> {
        // One walk's files are compared before the next walk is made. The
        // paths the watcher names meanwhile are looked at all the same,
        // ahead of what the walk found: a file written now does not wait
        // for a walk of every source to be compared.
        let walking = self.walked.is_some();
        if walking && self.changed.is_empty() {
            return Ok(());
        }
        let walk = !walking && std::mem::take(&mut self.walk_wanted);
        let (mut found, unreadable) = if walk {
            phases.enter("finding source files");
            let scan = collect::scan_with_known(&self.config, &self.locations);
            self.last_walk = Some(Instant::now());
            self.changed.clear();
            // Coverage reports the walk; a refused report is the walk's
            // failure and its files are still read.
            let observed_at =
                polylogue_model::Timestamp::from_unix_ms(self.config.clock.now().as_millisecond())
                    .ok_or_else(|| {
                        EngineError::internal("capture observation time is out of range")
                    })?;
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
            if scan.errors.is_empty() {
                self.works("source walk");
            }
            for error in scan.errors {
                self.failed("source walk", error, report);
            }
            (scan.found, scan.unreadable)
        } else if !self.changed.is_empty() {
            phases.enter("finding source files");
            collect::scan_paths(&self.config, &self.changed)
        } else {
            self.capture_databases(&[], false, report)?;
            return Ok(());
        };
        let changed = std::mem::take(&mut self.changed);
        self.end_failures_of_files_no_longer_there();
        // A root stays unreadable until a look at it finds it readable.
        if walk {
            self.unreadable = unreadable.into_iter().collect();
        } else {
            for path in &changed {
                self.unreadable.remove(path);
            }
            self.unreadable.extend(unreadable);
        }
        report.unreadable_roots = self.unreadable.iter().cloned().collect();
        self.capture_databases(&found, walk, report)?;
        found.retain(|file| !file.origin.is_row_dump(&file.path));
        found.sort_by(|a, b| a.path.cmp(&b.path));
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
            .chain(new.into_iter().map(|(_, file)| (file, !walk)));
        if walk {
            self.found.extend(found);
            self.walked = Some(seen);
        } else {
            // Ahead of what a walk in progress still has to compare.
            let mut ahead: VecDeque<_> = found.collect();
            ahead.append(&mut self.found);
            self.found = ahead;
            self.gone(&changed, &seen)?;
        }
        Ok(())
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
        self.observe_gone(unseen)
    }

    fn observe_gone(&mut self, unseen: Vec<PathBuf>) -> Result<(), EngineError> {
        for path in unseen {
            activity::progressed();
            let gone = path.try_exists().is_ok_and(|exists| !exists);
            let location = &self.locations[&path];
            if location.facts.is_some() && gone {
                let mut batch = batch(
                    input_key(location.input_id.clone(), location.origin, false),
                    Change::Disappeared,
                    location.stored,
                );
                batch.observation = Some(self.config.observation(&path, None));
                self.writer.archive().observe(batch)?;
                self.locations.get_mut(&path).expect("known").facts = None;
            }
        }
        Ok(())
    }

    /// Compares found files with the archive's facts, for about
    /// [`COMPARE_FOR`], and queues a capture for each that differs.
    fn compare(&mut self, report: &mut Report, phases: &mut Phases) -> Result<(), EngineError> {
        if self.found.is_empty() && self.walked.is_none() {
            return Ok(());
        }
        phases.enter("comparing source files");
        let started = Instant::now();
        while let Some((file, ahead)) = self.found.pop_front() {
            activity::progressed();
            if let Ok(meta) = std::fs::metadata(&file.path) {
                report.inputs_seen += 1;
                let capture = self.compare_file(&file, FileFacts::of(&meta), ahead, report)?;
                if let Some(capture) = capture {
                    self.queue(capture, ahead, report);
                }
            }
            if started.elapsed() >= COMPARE_FOR {
                return Ok(());
            }
        }
        if let Some(seen) = self.walked.take() {
            report.full_scans += 1;
            let unseen = self
                .locations
                .keys()
                .filter(|path| !seen.contains(*path))
                .cloned()
                .collect();
            self.observe_gone(unseen)?;
        }
        Ok(())
    }

    fn queue(&mut self, capture: Queued, ahead: bool, report: &mut Report) {
        let key = capture.key();
        if let Some(running) = self.in_flight.get_mut(&key.input)
            && key
                .rollout_path
                .as_ref()
                .is_none_or(|path| *path == running.path)
        {
            running.recheck = true;
        } else if self.waiting.push(key, capture, ahead) {
            report.inputs_changed += 1;
        }
    }

    fn compare_file(
        &mut self,
        file: &FoundFile,
        now: FileFacts,
        at_once: bool,
        report: &mut Report,
    ) -> Result<Option<Queued>, EngineError> {
        let failing = file.path.as_path();
        if compressed::is_rollout(file) {
            return Ok(match self.rollout_step(file, now) {
                Ok(compressed::RolloutStep::Unchanged) => {
                    self.works(failing);
                    None
                }
                Ok(compressed::RolloutStep::Capture(capture)) => Some(Queued::Rollout(capture)),
                Err(error) => {
                    self.failed(
                        failing,
                        Failure::new(file.path.display(), &error).doing("capture"),
                        report,
                    );
                    None
                }
            });
        }
        if !self.locations.contains_key(&file.path) {
            if !collect::recognize(file) {
                return Ok(None);
            }
            let id = self.location_id(&file.path);
            self.locations
                .insert(file.path.clone(), Location::new(id, file.origin));
        }
        let known = &self.locations[&file.path];
        if let Some(running) = self.in_flight.get_mut(&known.input_id) {
            // What the archive holds of it is about to change: it is
            // compared with that once its capture has ended.
            running.recheck = true;
            return Ok(None);
        }
        // Bytes the archive holds are catch-up's to parse.
        if known.facts == Some(now) && known.stored >= now.size {
            self.works(failing);
            return Ok(None);
        }
        let mut times = crate::CaptureTimes::default();
        let compared = self.compare_with_archive(&file.path, now, &mut times);
        report.bytes_read += times.prefix_bytes;
        report.file_capture.add(times);
        match compared {
            Ok(Some(mut capture)) => {
                capture.at_once |= at_once;
                Ok(Some(Queued::File(Box::new(capture))))
            }
            Ok(None) => {
                if self.locations[&file.path].unread.is_none() {
                    self.works(failing);
                }
                Ok(None)
            }
            Err(error) if error.source_changed() => {
                self.look_again(file.path.clone());
                Ok(None)
            }
            // A file that cannot be read while it is compared (gone, or
            // replaced meanwhile) is that file's failure; a store failure
            // is the loop's.
            Err(error @ EngineError::Io(_)) => {
                self.failed(
                    failing,
                    Failure::new(file.path.display(), &error).doing("compare"),
                    report,
                );
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    /// The file whose growth was compared only at its tail longest ago.
    fn sweep_next(&self) -> Option<&Path> {
        self.locations
            .iter()
            .filter(|(_, known)| known.verified.is_some_and(|v| v.tail_only))
            .min_by_key(|(_, known)| known.verified.map(|v| v.at))
            .map(|(path, _)| path.as_path())
    }

    /// Compares one file whose growth was compared only at its tail whole
    /// with its stored bytes. One that differs is captured again as a
    /// rewrite; one that changed since is compared when it is next seen.
    pub(crate) fn sweep(&mut self, report: &mut Report) -> Result<(), EngineError> {
        self.swept_at = Some(Instant::now());
        let Some(path) = self.sweep_next().map(Path::to_path_buf) else {
            return Ok(());
        };
        let known = &self.locations[&path];
        let (Some(facts), Some(chain)) = (known.facts, known.chain) else {
            self.locations.get_mut(&path).expect("tracked").verified = None;
            return Ok(());
        };
        if self.in_flight.contains_key(&known.input_id)
            || std::fs::metadata(&path)
                .map(|meta| FileFacts::of(&meta))
                .ok()
                != Some(facts)
        {
            // It is being captured or has changed: the comparison it gets
            // then decides.
            return Ok(());
        }
        let reader = self.reads.reader()?;
        let prefix = reader.stored_chain(&known.input_id, chain, known.stored)?;
        let expected_head = reader.latest_stored_chain(&known.input_id)?.map(|head| {
            polylogue_store::read::RevisionPoint {
                number: head.revision,
                chain: head.chain,
                length: head.stored,
            }
        });
        drop(reader);
        let mut times = crate::CaptureTimes::default();
        let intact = read::stored_prefix_intact(
            &path,
            facts,
            prefix,
            &self.blobs,
            &self.archive.staging_dir(),
            &mut times,
        );
        report.bytes_read += times.prefix_bytes;
        report.file_capture.add(times);
        let known = self.locations.get_mut(&path).expect("tracked");
        match intact {
            Ok((true, _)) => known.verified(facts),
            Ok((false, _)) => {
                // The stored prefix no longer matches the file: it is
                // stored whole again as a rewrite.
                known.verified = None;
                let origin = known.origin;
                let observation = self.config.observation(&path, Some(facts));
                let context = self.source_read_context(&path, origin.name);
                let capture = self.file_capture(
                    &path,
                    facts,
                    Change::Rewritten,
                    observation,
                    context,
                    expected_head,
                    None,
                );
                self.queue(Queued::File(Box::new(capture)), false, report);
            }
            Err(error) if read::changed(&error) => {}
            Err(error) => {
                self.failed(
                    path.as_path(),
                    Failure::new(path.display(), &EngineError::Io(error)).doing("compare"),
                    report,
                );
            }
        }
        Ok(())
    }

    /// The source at `path` moved while it was read: it is looked at again
    /// after `live_every`.
    pub(crate) fn look_again(&mut self, path: PathBuf) {
        let (_, paths) = self
            .again
            .get_or_insert_with(|| (Instant::now() + self.config.live_every, BTreeSet::new()));
        paths.insert(path);
    }

    /// The chain a file holds fewer bytes of, each equal to the stored byte
    /// at its place: its input's current chain when it is longer than the
    /// file and begins with the file's bytes (an empty file included).
    fn shorter_prefix(
        &mut self,
        path: &Path,
        now: FileFacts,
        times: &mut crate::CaptureTimes,
    ) -> Result<Option<i64>, EngineError> {
        let known = &self.locations[path];
        let reader = self.reads.reader()?;
        let Some(progress) = reader.latest_stored_chain(&known.input_id)? else {
            return Ok(None);
        };
        if progress.stored <= now.size || progress.stored < known.stored {
            return Ok(None);
        }
        // A store failure is not evidence the prefix changed; capturing a
        // whole new chain on it would duplicate the stored bytes.
        let prefix = reader.stored_chain(&known.input_id, progress.chain, now.size)?;
        drop(reader);
        let (intact, _) = read::stored_prefix_intact(
            path,
            now,
            prefix,
            &self.blobs,
            &self.archive.staging_dir(),
            times,
        )?;
        Ok(intact.then_some(progress.chain))
    }

    /// Records the path and facts of a file found holding bytes the archive
    /// already has: a stored revision, or a prefix of its chain.
    fn observe(
        &mut self,
        path: &Path,
        now: FileFacts,
        change: Change,
        length: u64,
    ) -> Result<Option<FileCapture>, EngineError> {
        let known = &self.locations[path];
        let mut batch = batch(
            input_key(known.input_id.clone(), known.origin, false),
            change,
            length,
        );
        batch.observation = Some(self.config.observation(path, Some(now)));
        self.writer.archive().observe(batch)?;
        let known = self.locations.get_mut(path).expect("a tracked location");
        known.facts = Some(now);
        known.unread = None;
        Ok(None)
    }

    /// Compares an observed file with the archive's last revision of its
    /// input: the capture that commits the difference, or `None` when an
    /// observation alone records it.
    pub(crate) fn compare_with_archive(
        &mut self,
        path: &Path,
        now: FileFacts,
        times: &mut crate::CaptureTimes,
    ) -> Result<Option<FileCapture>, EngineError> {
        let known = self.locations.get_mut(path).expect("a tracked location");
        if known.unread == Some(now) {
            return Ok(None);
        }
        let mut change = polylogue_store::blobs::classify(known.facts, Some(now));
        if change == Change::Unchanged && known.stored < now.size {
            // An earlier capture stored only part of the file.
            change = Change::Appended { from: known.stored };
        }
        if matches!(change, Change::Unchanged | Change::Disappeared) {
            if change == Change::Unchanged {
                known.facts = Some(now);
            }
            return Ok(None);
        }
        let origin = known.origin;
        let context = self.source_read_context(path, origin.name);
        let unchanged = matches!(change, Change::First | Change::Rewritten);
        let alias = if unchanged
            && matches!(
                origin.input_identity,
                polylogue_sources::InputIdentity::Location
            ) {
            let known = &self.locations[path];
            self.reads
                .reader()?
                .unchanged_watched_alias(&known.input_id, &context.source, now)?
        } else {
            None
        };
        if let Some(point) = alias
            && self.location_id(path) == self.locations[path].input_id
        {
            let known = self.locations.get_mut(path).expect("a tracked location");
            known.stored = point.length;
            known.chain = Some(point.chain);
            return self.observe(
                path,
                now,
                Change::Observed {
                    revision: point.number,
                    chain: point.chain,
                },
                point.length,
            );
        }
        let observation = self.config.observation(path, Some(now));
        let grown = matches!(change, Change::Appended { .. });
        if unchanged && let Some(chain) = self.shorter_prefix(path, now, times)? {
            return self.observe(path, now, Change::Shorter { chain }, now.size);
        }
        let owned_append = grown
            && origin.owned_append_only
            && path.starts_with(self.config.spool_dir(origin.name));
        let known = self.locations.get_mut(path).expect("a tracked location");
        let verified_growth = grown && known.grows_verified(now);
        if !grown {
            known.verified = None;
        }
        let reader = self.reads.reader()?;
        let latest = reader.latest_stored_chain(&known.input_id)?;
        let expected_head = latest.map(|head| polylogue_store::read::RevisionPoint {
            number: head.revision,
            chain: head.chain,
            length: head.stored,
        });
        let progress = latest.filter(|progress| {
            // A chain behind this copy's length cannot prove the bytes
            // the capture would reuse.
            progress.stored > 0 && progress.stored <= now.size && progress.stored >= known.stored
        });
        // Growth of Polylogue's own append-only spool, or of a file this
        // run compared whole, is compared at the end of the stored prefix
        // alone; for the latter only while the stored chain is still the
        // one compared. The sweep compares the whole prefix later.
        let tail_only = progress.as_ref().is_some_and(|progress| {
            owned_append
                || (verified_growth
                    && known.chain == Some(progress.chain)
                    && known.stored == progress.stored)
        });
        let owned_tail = if tail_only {
            progress.as_ref().and_then(|progress| {
                let tail = progress.stored.min(APPEND_TAIL_BYTES);
                reader
                    .stored_range(
                        &known.input_id,
                        progress.chain,
                        progress.stored - tail,
                        progress.stored,
                        &self.blobs,
                    )
                    .ok()
            })
        } else {
            None
        };
        let prefix = if owned_tail.is_none() {
            progress.as_ref().and_then(|progress| {
                reader
                    .stored_chain(&known.input_id, progress.chain, progress.stored)
                    .ok()
            })
        } else {
            None
        };
        drop(reader);
        let staging = self.archive.staging_dir();
        let (matches, frozen, whole) = match (progress.as_ref(), owned_tail, prefix) {
            (Some(progress), Some(tail), _) => {
                let (matches, frozen) =
                    read::stored_tail_intact(path, now, progress.stored, &tail, &staging, times)?;
                (matches, frozen, false)
            }
            (_, _, Some(prefix)) => {
                let (matches, frozen) =
                    read::stored_prefix_intact(path, now, prefix, &self.blobs, &staging, times)?;
                (matches, frozen, true)
            }
            _ => (false, None, false),
        };
        if !matches {
            known.verified = None;
        } else if whole {
            known.verified(now);
        } else {
            let verified = known.verified.get_or_insert(Verified {
                device: now.device,
                inode: now.inode,
                at: Instant::now(),
                tail_only: true,
            });
            verified.tail_only = true;
        }
        if let Some(progress) = progress
            && matches
        {
            known.stored = progress.stored;
            known.chain = Some(progress.chain);
            if progress.stored == now.size {
                return self.observe(
                    path,
                    now,
                    Change::Observed {
                        revision: progress.revision,
                        chain: progress.chain,
                    },
                    progress.stored,
                );
            }
            change = Change::Appended {
                from: progress.stored,
            };
        } else if grown {
            // An empty chain has no prefix to compare; its first bytes
            // extend it as long as the empty chain is already recorded.
            change = if known.stored == 0
                && latest.is_some_and(|head| head.stored == 0 && Some(head.chain) == known.chain)
            {
                Change::Appended { from: 0 }
            } else {
                Change::Rewritten
            };
        }
        Ok(Some(self.file_capture(
            path,
            now,
            change,
            observation,
            context,
            expected_head,
            frozen,
        )))
    }

    #[allow(clippy::too_many_arguments)]
    fn file_capture(
        &self,
        path: &Path,
        now: FileFacts,
        change: Change,
        observation: Observation,
        context: crate::source_read::SourceReadContext,
        expected_head: Option<polylogue_store::read::RevisionPoint>,
        frozen: Option<read::FrozenFile>,
    ) -> FileCapture {
        let known = &self.locations[path];
        // A file that grew is being written now: its capture commits at
        // once.
        let (stored, at_once, chain) = match &change {
            Change::First | Change::Rewritten => (0, false, None),
            Change::Appended { .. } => (known.stored, true, known.chain),
            _ => unreachable!("a file with new bytes is first, rewritten or appended"),
        };
        FileCapture {
            path: path.to_path_buf(),
            input: input_key(known.input_id.clone(), known.origin, false),
            change,
            observation,
            facts: now,
            stored,
            chain,
            expected_head,
            at_once,
            chunk: self.config.chunk,
            frozen,
            framing: Framing::of(known.origin, path),
            context,
            references: crate::local_files::ReferenceCapture::of(known.origin, &self.config),
            collected: Default::default(),
        }
    }

    /// Hands queued captures to the pool, one per input, while a worker
    /// will reach them soon: those of changed files with the rank that
    /// goes before everything, those of files never read in the order
    /// they were found ([`Rank`]).
    fn dispatch(&mut self, pool: &Pool) -> Result<(), EngineError> {
        let captured = self.captured.0.clone();
        self.dispatch_with(
            |kind, rank| pool.has_room(kind, rank),
            |capture, rank| pool.submit(capture.task(rank, captured.clone())),
        )
    }

    fn dispatch_with(
        &mut self,
        mut has_room: impl FnMut(Kind, Rank) -> Result<bool, EngineError>,
        mut submit: impl FnMut(Queued, Rank),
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
                if !has_room(self.waiting.by_key[&queue[at]].capture.kind(), rank)? {
                    break;
                }
                let key = queue.remove(at).expect("a queued capture");
                let Waiting { capture, recheck } =
                    self.waiting.by_key.remove(&key).expect("a queued capture");
                self.in_flight.insert(
                    key.input,
                    RunningCapture {
                        path: capture.path().to_path_buf(),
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

    /// Queues a capture a test compared itself.
    #[cfg(test)]
    pub(crate) fn queue_file(&mut self, file: FileCapture) {
        self.queue(Queued::File(Box::new(file)), false, &mut Report::default());
    }

    /// A file's capture ended: the location takes what the writer
    /// committed.
    fn stored_file(&mut self, captured: CapturedFile, report: &mut Report) {
        let CapturedFile {
            file: work,
            read,
            stored,
            times,
            result,
            ..
        } = captured;
        self.ended(&work.input.id);
        report.bytes_read += read + times.prefix_bytes + work.collected.read;
        report.bytes_stored += stored + work.collected.stored;
        report.file_capture.add(times);
        let failing = work.path.clone();
        let known = self
            .locations
            .get_mut(&work.path)
            .expect("a captured file is tracked");
        if let Some(chain) = work.chain {
            known.stored = work.stored;
            known.chain = Some(chain);
        }
        match result {
            Ok(()) => {
                known.unread = None;
                known.facts = Some(work.facts);
                // Bytes stored from the start of the file were read from it
                // now; an append keeps what the comparison established.
                if matches!(
                    work.change,
                    Change::First | Change::Rewritten | Change::Appended { from: 0 }
                ) {
                    known.verified(work.facts);
                }
                self.works(&failing);
            }
            Err(error) if matches!(error, EngineError::Stopped) || error.source_changed() => {
                self.look_again(work.path);
            }
            Err(error) => {
                let failure = Failure::new(work.path.display(), &error).doing("capture");
                report.errors.push(failure.clone());
                let denied = matches!(&error, EngineError::Io(io)
                    if io.kind() == std::io::ErrorKind::PermissionDenied);
                let defect = matches!(
                    &error,
                    EngineError::Store(polylogue_store::StoreError::Internal(_))
                );
                if matches!(error, EngineError::Store(_)) && !defect {
                    // The archive's refusal can pass with the source
                    // unchanged. A defect (the capture panicked) does not:
                    // it is recorded below and waits for the file to
                    // change.
                    self.look_again(work.path.clone());
                    self.retries.failed(failing.into(), failure, None);
                } else if matches!(error, EngineError::Io(_)) && !denied {
                    // A read that failed for a cause that may pass (too
                    // many open files, a full disk, a mount that answers
                    // again) is tried again after a while, the file
                    // unchanged or not.
                    self.retries.failed(
                        failing.into(),
                        failure,
                        Some(Instant::now() + crate::retry::RETRY_AFTER),
                    );
                } else {
                    // A file that may not be read waits for the file to
                    // change.
                    known.unread = Some(work.facts);
                    self.retries.failed(failing.into(), failure, None);
                }
            }
        }
    }
}

/// A batch for `input` that carries no observation, bytes or rows: callers
/// set the fields they carry.
pub(crate) fn batch(input: polylogue_store::InputKey, change: Change, length: u64) -> Batch {
    Batch {
        input,
        change,
        observation: None,
        continues: false,
        new_blob: None,
        blobs: Vec::new(),
        length,
        parse: Vec::new(),
        capture_read: None,
        release: InFlight::default(),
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
