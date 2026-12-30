//! How files reach an archive: the order they are written in, each whole or
//! in appends cut at any byte, and what happens between and during the
//! steps: a new engine on the same archive, the index deleted and built
//! again, a store interrupted at a commit, a file that grows, is cut back
//! or is written again while its parse is under way, a parse that gives
//! its worker up over a file that changes, an append during a re-parse or
//! while a new index is built, a file cut back, written again or gone, a
//! failure that passes, a new parser version, a new index built beside the
//! serving one, and an export whose parse stops between two deliveries.
//!
//! Every schedule of the same files must give the same stored view
//! (docs/architecture.md, One path).

use crate::authored::{self, Authored, LeftArchive};
use crate::{ClaudeHome, File, claude_user, delete_index};
use polylogue_engine::{Engine, Lifetime, LoopMsg, SharedLoopStatus};
use polylogue_model::LockExt as _;
use polylogue_store::ArchiveLock;
use polylogue_store::fault::{self, Action};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// How many times a task gave its worker up during the steps that hold a
/// parse, in this process.
pub static GAVE_WAY: AtomicUsize = AtomicUsize::new(0);

pub const WHOLE_FILES: u64 = 64 << 20;

/// The directory, under the home, of files that reach the archive through
/// `import` and are watched by nothing.
pub const EXPORTS: &str = "exports";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Schedule {
    /// The most one part of a parse reads.
    pub chunk: u64,
    pub steps: Vec<ScheduleStep>,
}

/// Where a store is interrupted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Interruption {
    /// Bytes are stored and their archive commit is not made.
    BeforeArchive,
    /// The archive committed and nothing was told of it.
    AfterArchive,
    /// The index's commit of parsed rows fails.
    Index,
}

impl Interruption {
    fn point(self) -> &'static str {
        match self {
            Self::BeforeArchive => "capture.between_put_and_commit",
            Self::AfterArchive => "capture.after_commit",
            Self::Index => "write.index_commit",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScheduleStep {
    /// Appends the file's bytes from where the last write ended up to `end`.
    Write { file: usize, end: usize },
    /// Runs the engine until nothing is pending.
    Store,
    /// Drops the engine and starts another on the same archive.
    Restart,
    /// Drops the engine, deletes the index and stores again, building it
    /// from the stored bytes.
    Rebuild,
    /// A store that fails at `at`, after which the process is gone: a new
    /// engine starts on what the archive and the index hold.
    Interrupted { at: Interruption },
    /// A store during which the file grows to `end` while its parse is
    /// under way (or just after, when it had nothing to parse).
    WriteDuringParse { file: usize, end: usize },
    /// A store with one worker during which the file grows to `end` while
    /// the second part of its parse is held. The parse then gives its
    /// worker up to the capture of the append and goes on over a file that
    /// changed between two of its parts.
    GivesWay { file: usize, end: usize },
    /// A store during which the file is cut back to `end` bytes while its
    /// parse is under way.
    TruncateDuringParse { file: usize, end: usize },
    /// A store during which the file is deleted and written again as a
    /// new file while its parse is under way.
    RecreateDuringParse { file: usize },
    /// Marks every stored parse as made by an older parser version, then
    /// stores; the file grows to `end` while it is parsed again.
    WriteDuringReparse { file: usize, end: usize },
    /// Builds a new index beside the serving one; the file grows to `end`
    /// while a chain is parsed into the new index.
    WriteDuringNewIndex { file: usize, end: usize },
    /// A store with one worker that is stopped while the second part of
    /// the file's parse is held and the file has grown to `end`: tasks set
    /// aside or waiting are ended there, and a new engine goes on.
    StopsDuringParse { file: usize, end: usize },
    /// The file may not be read for one store, which says so, and may be
    /// read again for the next, which must leave nothing failing.
    Unreadable { file: usize },
    /// Gives the file a modification time far in the future.
    FutureTime { file: usize },
    /// Gives the file a modification time so many days before now.
    Aged { file: usize, days: u64 },
    /// Drops the engine, deletes the index and has the loop fill it, with a
    /// backlog that a second index is built for. While that one is held
    /// complete and not yet serving, a file grows and a reader opens the
    /// session `opens`: the serving index shows both. A reader opened
    /// before the exchange answers the same after it.
    FillHeld {
        write: Option<(usize, usize)>,
        opens: Option<&'static str>,
    },
    /// The same fill in a child process that is killed at `point`. The next
    /// step starts from what it left on disk.
    FillKilledAt { point: &'static str, skip: u32 },
    /// Goes on with such a fill until the index is complete.
    Fill,
    /// Builds a new index during which one parse fails as a busy database
    /// does: the index serves, and the chain is parsed by a later store.
    NewIndexFailsOnce,
    /// A store whose first parse fails as a busy database does; the next
    /// store tries it again.
    FailsOnce,
    /// Cuts the file back to `end` bytes; later writes append from there.
    Truncate { file: usize, end: usize },
    /// Deletes the file and writes the bytes it held as a new file.
    Recreate { file: usize },
    /// Saves the file's bytes over what its path holds, as an editor saves
    /// an earlier file of the same path with other contents.
    Rewrite { file: usize },
    /// Deletes a file that is complete and stored.
    Remove { file: usize },
    /// Replaces a complete Codex rollout with its compressed form, where
    /// Codex puts the sessions it archives.
    Compress { file: usize },
    /// Marks every stored parse as made by an older parser version.
    OlderParser,
    /// Builds a new index beside the serving one while what was written
    /// since the last store is captured and parsed, and installs it.
    NewIndex,
    /// Imports an export. With `interrupted`, its parse fails after its
    /// first delivery and the process is gone.
    Import { file: usize, interrupted: bool },
    /// Commits `rows` more rows to a tool's database, which capture reads
    /// as rows on its own worker.
    Database { rows: u8 },
    /// A store that fails when it reaches the declared fault point `point`
    /// for the time after the first `skip`, after which the process is gone.
    FailsAt { point: &'static str, skip: u32 },
    /// A store in a child process that is killed at `point`. The next step
    /// starts from what it left on disk.
    KilledAt { point: &'static str, skip: u32 },
    /// As [`KilledAt`](ScheduleStep::KilledAt), building a new index beside
    /// the serving one.
    NewIndexKilledAt { point: &'static str, skip: u32 },
    /// Imports a file in a child process that is killed at `point`. It counts
    /// as not imported: a later step or the end of the delivery asks again.
    ImportKilledAt {
        file: usize,
        point: &'static str,
        skip: u32,
    },
    /// Nothing happens: so many sessions with a transcript are shown.
    Shows { sessions: usize },
    /// Sessions known only by events at this point.
    Waiting { sessions: usize },
    /// Store two synthetic query answers and their purchase receipts.
    SeedVectors,
    /// Check exact answers by key and that each purchase appears once.
    CheckVectors,
    /// A store held at `point` while a file grows to an end.
    HeldAt {
        point: &'static str,
        skip: u32,
        write: Option<(usize, usize)>,
    },
    /// Writes one of the case's authored records into the archive.
    Author { record: usize },
    /// Exports what was authored and goes on in an empty archive. The files
    /// stay, and the archive that was left may not be read again.
    LeaveArchive,
    /// Imports what was exported when the archive was left. With `stops`
    /// the import ends at a declared fault point, and must be asked again.
    BringAuthored { stops: Option<(Stop, &'static str)> },
    /// From here on the home is reached by another path to it, so every
    /// file is seen at a place it was not seen at before.
    OtherSpelling,
    /// Writes pack `pack` of the archive as it is, beside the engine. With
    /// `since` it holds what that pack and those under it do not.
    Pack {
        pack: usize,
        since: Option<usize>,
        stops: Option<(Stop, &'static str)>,
    },
    /// Imports pack `pack`; once it is here, a further import of it must add
    /// nothing. With `stops` the import must be asked again.
    ImportPack {
        pack: usize,
        stops: Option<(Stop, &'static str)>,
    },
    /// Imports a pack whose predecessor is not here, which must be refused.
    PackRefused { pack: usize },
}

/// How work ends at a fault point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    Fails,
    Killed,
}

/// The declared fault point of this name.
pub fn declared_point(name: &str) -> Option<&'static str> {
    fault::DECLARED_POINTS
        .iter()
        .find(|point| **point == name)
        .copied()
}

/// What a check is doing, for the message of a failure.
#[derive(Debug, Default, Clone)]
pub(crate) struct Progress {
    pub quiet: bool,
    /// How the files are delivered, as the debug form of a schedule.
    pub how: String,
    pub step: String,
}

static PROGRESS: Mutex<Progress> = Mutex::new(Progress {
    quiet: false,
    how: String::new(),
    step: String::new(),
});

/// The last delivery and step begun in this process.
pub(crate) fn progress() -> Progress {
    PROGRESS.locked().clone()
}

/// Keeps the steps of a delivery out of standard error, for a runner that
/// names the last one itself.
pub(crate) fn set_quiet(quiet: bool) {
    PROGRESS.locked().quiet = quiet;
}

/// Begins a delivery. Shown with a failed answer: the way it was delivered.
pub(crate) fn begin_delivery(how: &str) {
    let mut progress = PROGRESS.locked();
    progress.how = how.to_owned();
    progress.step = String::new();
    if !progress.quiet {
        eprintln!("{how}");
    }
}

/// Begins a step. Shown with a failure: the step a delivery stopped at.
pub(crate) fn begin_step(step: String) {
    let mut progress = PROGRESS.locked();
    if !progress.quiet {
        eprintln!("{step}");
    }
    progress.step = step;
}

/// Set for the child process of a [`ScheduleStep::KilledAt`] store: the home,
/// the archive, the part size, the point and how often it passes first.
const STORE_CHILD: &str = "POLYLOGUE_TESTKIT_STORE_CHILD";

/// The arguments with which this executable runs [`store_child`].
static CHILD_ARGUMENTS: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Names the arguments with which this executable runs [`store_child`]: a
/// test binary names an ignored test that calls it.
pub fn store_children_run_as(arguments: &[&str]) {
    *CHILD_ARGUMENTS.locked() = arguments.iter().map(ToString::to_string).collect();
}

/// The child's side of [`ScheduleStep::KilledAt`]: stores until the point
/// stops the process for its parent to kill.
pub fn store_child() -> ! {
    let request = std::env::var(STORE_CHILD).expect("run by a KilledAt step");
    let request: serde_json::Value = serde_json::from_str(&request).expect("the parent's request");
    let text = |key: &str| request[key].as_str().expect(key);
    let root = std::path::PathBuf::from(text("root"));
    // Inside the parent's directory, which is removed though this process
    // is killed.
    let within = root.parent().expect("a directory holds the archive");
    let mut home = ClaudeHome::in_directory(tempfile::tempdir_in(within).expect("a directory"));
    home.home = text("home").into();
    home.root = root;
    let point = declared_point(text("point")).expect("a declared point");
    let mut delivery = Delivery {
        home: &home,
        files: &[],
        chunk: request["chunk"].as_u64().expect("chunk"),
        written: Vec::new(),
        imported: Vec::new(),
        engine: None,
        broken: None,
        authored: &[],
        authored_written: Vec::new(),
        left: None,
        packs: Vec::new(),
        spelled: request["spelled"].as_str().map(PathBuf::from),
    };
    delivery.engine();
    let skip = request["skip"].as_u64().expect("skip") as u32;
    fault::arm(point, "", Action::StopProcess, skip, 1);
    if let Some(export) = request["import"].as_str() {
        delivery.engine().import(&[export.into()]).ok();
    } else if let Some(pack) = request["pack"].as_str() {
        let since = request["since"].as_array().into_iter().flatten();
        let since = since.map(|path| path.as_str().expect("a path").into());
        write_pack(delivery.engine(), pack.as_ref(), since.collect()).ok();
    } else if request["fill"] == true {
        delivery.engine = None;
        run(&mut delivery.filling_engine().0, Run::Loop);
    } else if request["new_index"] == true {
        run(delivery.engine(), Run::NewIndex);
    } else {
        delivery.engine().run_until_idle().ok();
    }
    // The parent kills the process before this.
    std::process::exit(NOT_REACHED)
}

/// Writes a pack of the engine's archive beside it, with fixed facts about
/// who wrote it and when.
fn write_pack(engine: &Engine, path: &Path, since: Vec<PathBuf>) -> polylogue_store::Result<()> {
    let selection = polylogue_store::pack::Selection {
        since,
        ..Default::default()
    };
    let archive = &engine.archive;
    archive
        .export_pack(path, &selection, "test", 1_790_000_000_000, &|| Ok(()))
        .map(drop)
}

/// The child's exit status when its store never reached the point.
const NOT_REACHED: i32 = 88;

impl Schedule {
    /// Every file written whole, in order, then stored once; exports
    /// imported whole. A file saved again with other contents is stored
    /// before each save.
    pub fn whole(files: &[File]) -> Self {
        let mut steps = Vec::new();
        for (file, f) in files.iter().enumerate().filter(|(_, f)| !is_export(f)) {
            if saved_before(files, file) {
                steps.extend([ScheduleStep::Store, ScheduleStep::Rewrite { file }]);
            } else {
                steps.push(ScheduleStep::Write {
                    file,
                    end: f.bytes.len(),
                });
            }
        }
        steps.push(ScheduleStep::Store);
        steps.extend(imports(files));
        Self {
            chunk: WHOLE_FILES,
            steps,
        }
    }

    /// Each file's contents in turn, each stored and read `chunk` bytes at a
    /// time; then the files go and the index is built again from the stored
    /// bytes, as small parts.
    pub fn one_by_one(files: &[File], chunk: u64) -> Self {
        let mut steps = Vec::new();
        for (file, f) in files.iter().enumerate() {
            if is_export(f) {
                steps.push(ScheduleStep::Import {
                    file,
                    interrupted: false,
                });
            } else {
                steps.extend([ScheduleStep::Rewrite { file }, ScheduleStep::Store]);
            }
        }
        for (file, f) in files.iter().enumerate() {
            let saved_again = files[file + 1..].iter().any(|g| g.path == f.path);
            if !is_export(f) && !saved_again {
                steps.push(ScheduleStep::Remove { file });
            }
        }
        steps.push(ScheduleStep::Rebuild);
        Self { chunk, steps }
    }

    /// The files in reverse order, each file's first contents (but a
    /// document's) in two pieces, each stored, with a new engine after the
    /// first piece; a file's later contents are saved in their order, each
    /// stored.
    pub fn in_pieces(files: &[File]) -> Self {
        let mut steps: Vec<ScheduleStep> = imports(files).rev().collect();
        let mut restarted = false;
        for (file, f) in files.iter().enumerate().rev() {
            if is_export(f) || saved_before(files, file) {
                continue;
            }
            let end = f.bytes.len();
            let half = end / 2;
            for end in (!is_document(f)).then_some(half).into_iter().chain([end]) {
                steps.extend([ScheduleStep::Write { file, end }, ScheduleStep::Store]);
                // Between two pieces, so that a parse goes on from the state
                // it left in the archive.
                if end == half && !restarted {
                    steps.push(ScheduleStep::Restart);
                    restarted = true;
                }
            }
            for (later, g) in files.iter().enumerate().skip(file + 1) {
                if g.path == f.path {
                    steps.extend([ScheduleStep::Rewrite { file: later }, ScheduleStep::Store]);
                }
            }
        }
        Self {
            chunk: WHOLE_FILES,
            steps,
        }
    }

    /// Whether every contents of every file is stored whole and nothing
    /// else is, so that the archive holds the same revisions of each input
    /// as after [`Schedule::whole`].
    pub fn stores_whole_contents(&self, files: &[File]) -> bool {
        self.steps.iter().all(|step| match *step {
            ScheduleStep::Write { file, end } => end == files[file].bytes.len(),
            ScheduleStep::Rewrite { .. }
            | ScheduleStep::Store
            | ScheduleStep::Restart
            | ScheduleStep::Rebuild
            | ScheduleStep::FailsOnce
            | ScheduleStep::Remove { .. }
            | ScheduleStep::Author { .. }
            | ScheduleStep::LeaveArchive
            | ScheduleStep::SeedVectors
            | ScheduleStep::CheckVectors
            | ScheduleStep::Shows { .. }
            | ScheduleStep::Waiting { .. }
            | ScheduleStep::BringAuthored { .. }
            | ScheduleStep::PackRefused { .. }
            | ScheduleStep::Import {
                interrupted: false, ..
            } => true,
            _ => false,
        })
    }
}

/// Whether an earlier entry of `files` is an earlier contents of `file`.
fn saved_before(files: &[File], file: usize) -> bool {
    files[..file].iter().any(|f| f.path == files[file].path)
}

fn imports(files: &[File]) -> impl DoubleEndedIterator<Item = ScheduleStep> + '_ {
    files
        .iter()
        .enumerate()
        .filter(|(_, f)| is_export(f))
        .map(|(file, _)| ScheduleStep::Import {
            file,
            interrupted: false,
        })
}

/// Whether `file` reaches the archive through `import`.
pub fn is_export(file: &File) -> bool {
    file.path.starts_with(EXPORTS)
}

/// Documents and browser fetch outcomes are published whole. A browser
/// capture log, unlike an individual JSON document, grows by appends.
pub fn is_document(file: &File) -> bool {
    let capture = Path::new(".local/state/polylogue/browser-capture");
    file.path.starts_with(".gemini")
        || file.path.starts_with(capture)
            && (file.bytes.first() == Some(&b'{')
                || file
                    .bytes
                    .starts_with(polylogue_model::capture_log::FILE_MAGIC))
}

/// A Gemini CLI chat of one prompt, which is a document.
pub fn gemini_document(name: &str) -> File {
    File {
        path: Path::new(".gemini/tmp/project/chats").join(format!("session-{name}.json")),
        bytes: serde_json::to_vec(&serde_json::json!({
            "sessionId": name, "projectHash": "abc",
            "startTime": "2026-03-14T18:01:43Z", "lastUpdated": "2026-03-14T18:01:43Z",
            "messages": [{"id": format!("{name}-1"), "timestamp": "2026-03-14T18:01:43Z",
                "type": "user", "content": [{"text": "a prompt in a document"}]}],
        }))
        .expect("a document"),
    }
}

/// Whether `file` is a Codex rollout.
pub fn is_rollout(file: &File) -> bool {
    file.path.starts_with(".codex")
}

/// A delivery under way: the home, the engine on its archive, and how much
/// of each file has been written.
struct Delivery<'a> {
    home: &'a ClaudeHome,
    files: &'a [File],
    chunk: u64,
    written: Vec<usize>,
    imported: Vec<bool>,
    engine: Option<(Engine, ArchiveLock)>,
    /// A file whose parse always fails, as a malformed one's does.
    broken: Option<&'a str>,
    authored: &'a [Authored],
    authored_written: Vec<bool>,
    /// The archive that was left, and whether what was authored there is
    /// here by now.
    left: Option<(LeftArchive, bool)>,
    packs: Vec<PackFile>,
    /// Another path to the home, once files are looked for through it.
    spelled: Option<PathBuf>,
}

/// A pack that was written, the packs it builds on, and whether it was
/// imported whole into the archive that is written now.
struct PackFile {
    path: PathBuf,
    since: Vec<PathBuf>,
    imported: bool,
}

impl Delivery<'_> {
    fn engine(&mut self) -> &mut Engine {
        if self.engine.is_none() {
            self.engine = Some(self.engine_of(None));
        }
        &mut self.engine.as_mut().expect("an engine").0
    }

    /// An engine on the home's archive, with `workers` when given. With
    /// small parts the workers may hold two parts' bytes at once, so
    /// parses wait for room and tasks are taken only when their part fits.
    fn engine_of(&self, workers: Option<usize>) -> (Engine, ArchiveLock) {
        let mut config = self.home.config(self.chunk);
        if let Some(spelled) = &self.spelled {
            config.roots = polylogue_engine::Roots::new(spelled.clone());
        }
        if self.chunk < WHOLE_FILES {
            config.bytes_in_flight = 2 * self.chunk;
        }
        if let Some(workers) = workers {
            config.workers = workers;
        }
        let (archive, lock) =
            polylogue_store::Archive::open_or_create(&self.home.root).expect("the archive");
        (Engine::new(config, archive).expect("an engine"), lock)
    }

    /// Ends every armed fault but the broken file's.
    fn disarm(&self) {
        fault::clear();
        if let Some(broken) = self.broken {
            fault::arm("parse", broken, Action::Panic, 0, u32::MAX);
        }
    }

    /// A store that must leave nothing failing but the broken file.
    fn store(&mut self) -> polylogue_engine::Report {
        let broken = self.broken;
        let report = self.engine().run_until_idle().expect("a store");
        assert!(
            report
                .errors
                .iter()
                .all(|error| broken.is_some_and(|broken| error.to_string().contains(broken))),
            "{report:?}"
        );
        report
    }

    fn append(&mut self, file: usize, end: usize) {
        let f = &self.files[file];
        let path = path_of(self.home, f);
        std::fs::create_dir_all(path.parent().expect("a source directory")).unwrap();
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .unwrap()
            .write_all(&f.bytes[self.written[file]..end])
            .unwrap();
        self.written[file] = end;
    }

    fn step(&mut self, step: ScheduleStep) {
        match step {
            ScheduleStep::Write { file, end } => self.append(file, end),
            ScheduleStep::Store => {
                self.store();
            }
            ScheduleStep::Restart => {
                self.engine = None;
            }
            ScheduleStep::Rebuild => {
                self.engine = None;
                delete_index(&self.home.root);
                self.store();
            }
            ScheduleStep::Interrupted { at } => {
                fault::arm(at.point(), "", Action::Fail, 0, 1);
                // Whatever the store reports, the process is gone after it.
                self.engine().run_until_idle().ok();
                self.engine = None;
                self.disarm();
            }
            ScheduleStep::WriteDuringParse { file, end } => {
                let name = self.name(file);
                self.while_held(Run::Store, &name, 0, |delivery| delivery.append(file, end));
            }
            ScheduleStep::GivesWay { file, end } => {
                // One worker, so the capture of the append waits for it.
                self.engine = None;
                self.engine = Some(self.engine_of(Some(1)));
                fault::arm("pool.give_way", "", Action::Record, 0, u32::MAX);
                let name = self.name(file);
                self.while_held(Run::Store, &name, 1, |delivery| {
                    delivery.append(file, end);
                    // The watcher has the append before the held part
                    // goes on.
                    std::thread::sleep(Duration::from_millis(150));
                });
                self.engine = None;
            }
            ScheduleStep::TruncateDuringParse { file, end } => {
                let name = self.name(file);
                self.while_held(Run::Store, &name, 0, |delivery| {
                    delivery.truncate(file, end)
                });
            }
            ScheduleStep::RecreateDuringParse { file } => {
                let name = self.name(file);
                self.while_held(Run::Store, &name, 0, |delivery| delivery.recreate(file));
            }
            ScheduleStep::WriteDuringReparse { file, end } => {
                self.older_parser();
                let name = self.name(file);
                self.while_held(Run::Store, &name, 0, |delivery| delivery.append(file, end));
            }
            ScheduleStep::WriteDuringNewIndex { file, end } => {
                self.while_held(Run::NewIndex, "", 0, |delivery| delivery.append(file, end));
            }
            ScheduleStep::StopsDuringParse { file, end } => {
                self.engine = None;
                self.engine = Some(self.engine_of(Some(1)));
                let stop = self.engine().archive.stop().clone();
                let name = self.name(file);
                self.while_held(Run::UntilStopped, &name, 1, |delivery| {
                    delivery.append(file, end);
                    std::thread::sleep(Duration::from_millis(50));
                    stop.cancel();
                });
                // The stopped engine's archive is opened again.
                self.engine = None;
            }
            ScheduleStep::Unreadable { file } => {
                use std::os::unix::fs::PermissionsExt;
                let path = path_of(self.home, &self.files[file]);
                if path.exists() {
                    let mode = |mode| {
                        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode))
                            .unwrap();
                    };
                    mode(0o000);
                    // Whatever it reports is about the file that cannot be
                    // read.
                    let _ = self.engine().run_until_idle().expect("a store");
                    mode(0o644);
                    self.store();
                }
            }
            ScheduleStep::FutureTime { file } => {
                let path = path_of(self.home, &self.files[file]);
                if let Ok(open) = std::fs::File::options().write(true).open(path) {
                    let future =
                        std::time::SystemTime::now() + Duration::from_secs(70 * 365 * 86_400);
                    open.set_modified(future).unwrap();
                }
            }
            ScheduleStep::Aged { file, days } => {
                let path = path_of(self.home, &self.files[file]);
                let open = std::fs::File::options().write(true).open(path).unwrap();
                let now = self.home.config(self.chunk).clock.now_ms() as u64;
                let at = Duration::from_millis(now) - Duration::from_secs(days * 86_400);
                open.set_modified(std::time::UNIX_EPOCH + at).unwrap();
            }
            ScheduleStep::FillHeld { write, opens } => self.fill_held(write, opens),
            ScheduleStep::FillKilledAt { point, skip } => {
                self.engine = None;
                delete_index(&self.home.root);
                self.killed_at(point, skip, serde_json::json!({"fill": true}));
            }
            ScheduleStep::Fill => {
                self.engine = None;
                let (mut engine, lock) = self.filling_engine();
                let errors = run(&mut engine, Run::Loop);
                assert!(only(&errors, self.broken), "{errors:?}");
                self.engine = Some((engine, lock));
            }
            ScheduleStep::NewIndexFailsOnce => {
                fault::arm("parse", "", Action::Fail, 0, 1);
                // The failure is shown while it lasts; the index serves.
                let _ = run(self.engine(), Run::NewIndex);
                self.disarm();
            }
            ScheduleStep::FailsOnce => {
                fault::arm("parse", "", Action::Fail, 0, 1);
                self.engine()
                    .run_until_idle()
                    .expect("a store with one failed parse");
                self.disarm();
            }
            ScheduleStep::Truncate { file, end } => self.truncate(file, end),
            ScheduleStep::Recreate { file } => self.recreate(file),
            ScheduleStep::Rewrite { file } => {
                let f = &self.files[file];
                let path = path_of(self.home, f);
                std::fs::create_dir_all(path.parent().expect("a source directory")).unwrap();
                std::fs::write(path, &f.bytes).unwrap();
                self.written[file] = f.bytes.len();
            }
            ScheduleStep::Remove { file } => {
                self.complete(file);
                std::fs::remove_file(path_of(self.home, &self.files[file])).unwrap();
            }
            ScheduleStep::Compress { file } => {
                self.complete(file);
                let f = &self.files[file];
                let plain = path_of(self.home, f);
                let archived = self.home.home.join(".codex/archived_sessions");
                std::fs::create_dir_all(&archived).unwrap();
                let mut name = plain.file_name().expect("a file name").to_owned();
                name.push(".zst");
                std::fs::write(
                    archived.join(name),
                    zstd::stream::encode_all(f.bytes.as_slice(), 1).unwrap(),
                )
                .unwrap();
                std::fs::remove_file(plain).unwrap();
            }
            ScheduleStep::OlderParser => self.older_parser(),
            ScheduleStep::NewIndex => {
                let broken = self.broken;
                let errors = run(self.engine(), Run::NewIndex);
                assert!(only(&errors, broken), "{errors:?}");
            }
            ScheduleStep::Import { file, interrupted } => self.import(file, interrupted),
            ScheduleStep::FailsAt { point, skip } => {
                fault::arm(point, "", Action::Fail, skip, 1);
                self.engine().run_until_idle().ok();
                self.engine = None;
                assert!(
                    !fault::recorded(point).is_empty(),
                    "the store never reached {point}"
                );
                self.disarm();
            }
            ScheduleStep::KilledAt { point, skip } => {
                self.killed_at(point, skip, serde_json::json!({}));
            }
            ScheduleStep::NewIndexKilledAt { point, skip } => {
                self.killed_at(point, skip, serde_json::json!({"new_index": true}));
                authored::defect_after_a_killed_index(self.home);
            }
            ScheduleStep::ImportKilledAt { file, point, skip } => {
                let path = self.place_export(file);
                self.killed_at(point, skip, serde_json::json!({"import": path}));
            }
            ScheduleStep::SeedVectors => authored::seed_vectors(self.engine()),
            ScheduleStep::CheckVectors => authored::check_vectors(self.engine()),
            ScheduleStep::Waiting { sessions } => {
                let waiting = self
                    .home
                    .count("SELECT count(*) AS n FROM session WHERE has_transcript = 0");
                assert_eq!(
                    waiting, sessions as i64,
                    "sessions still without transcripts"
                );
            }
            ScheduleStep::Shows { sessions } => {
                let shown = self
                    .home
                    .count("SELECT count(*) AS n FROM session WHERE has_transcript = 1");
                assert_eq!(shown, sessions as i64, "sessions shown at this step");
            }
            ScheduleStep::Author { record } => self.author(record),
            ScheduleStep::LeaveArchive => {
                self.store();
                assert!(self.left.is_none(), "one archive is left in a delivery");
                let home = self.home;
                authored::defect_before_leaving(home, self.engine());
                self.engine = None;
                self.left = Some((LeftArchive::leave(home), false));
            }
            ScheduleStep::BringAuthored { stops } => self.bring_authored(stops),
            ScheduleStep::OtherSpelling => {
                self.engine = None;
                let spelled = self.home.root.with_extension("home");
                std::os::unix::fs::symlink(&self.home.home, &spelled).expect("link the home");
                self.spelled = Some(spelled);
            }
            ScheduleStep::Pack { pack, since, stops } => self.pack(pack, since, stops),
            ScheduleStep::ImportPack { pack, stops } => self.import_pack(pack, stops),
            ScheduleStep::PackRefused { pack } => {
                let path = self.packs[pack].path.clone();
                let home = self.home;
                authored::refuse_pack(home, self.engine(), &path);
            }
            ScheduleStep::HeldAt { point, skip, write } => {
                self.engine();
                let mut reached = false;
                self.while_held_at(point, Run::Store, "", skip, |delivery| {
                    reached = fault::held();
                    if let Some((file, end)) = write {
                        delivery.append(file, end);
                    }
                });
                assert!(reached, "the store never reached {point}");
            }
            ScheduleStep::Database { rows } => {
                let path = self.home.home.join(".codex/state_5.sqlite");
                std::fs::create_dir_all(path.parent().expect("the tool's directory")).unwrap();
                let conn = rusqlite::Connection::open(path).unwrap();
                conn.execute_batch(
                    "CREATE TABLE IF NOT EXISTS kept(id INTEGER PRIMARY KEY, body TEXT)",
                )
                .unwrap();
                for _ in 0..rows {
                    conn.execute(
                        "INSERT INTO kept(body) SELECT printf('row %d', count(*) + 1) FROM kept",
                        [],
                    )
                    .unwrap();
                }
            }
        }
    }

    /// An engine with one worker for which any backlog is a large one.
    fn filling_engine(&self) -> (Engine, ArchiveLock) {
        let (mut engine, lock) = self.engine_of(Some(1));
        engine.config.replace_above = 1;
        (engine, lock)
    }

    fn fill_held(&mut self, write: Option<(usize, usize)>, opens: Option<&'static str>) {
        const SOON: Duration = Duration::from_secs(20);
        self.engine = None;
        delete_index(&self.home.root);
        fault::arm("index.new.finished", "", Action::Hold, 0, 1);
        let (mut engine, lock) = self.filling_engine();
        let (inbox, messages) = crossbeam_channel::unbounded();
        let tx = inbox.clone();
        let running = std::thread::spawn(move || {
            let errors = run_loop(&mut engine, tx, messages);
            (engine, errors)
        });
        while !fault::wait_held_within(Duration::from_millis(5)) && !running.is_finished() {}
        assert!(fault::held(), "no second index was built");
        // The hold ends whatever fails below, or the loop never does.
        let release = fault::ReleaseOnDrop;
        let home = self.home;
        let shown = |session: &str| {
            let id = polylogue_model::SessionId::parse(session).expect("a session ID");
            home.read(|reader| reader.messages(&id, false)).len()
        };
        let soon = |what: &str, shown: &dyn Fn() -> bool| {
            let until = std::time::Instant::now() + SOON;
            while !shown() {
                assert!(
                    std::time::Instant::now() < until,
                    "{what} is not shown while the second index waits"
                );
                std::thread::sleep(Duration::from_millis(20));
            }
        };
        if let Some((file, end)) = write {
            let stored = || home.count("SELECT count(*) AS n FROM message");
            let before = stored();
            self.append(file, end);
            soon("what arrived", &|| stored() > before);
        }
        if let Some(session) = opens {
            assert_eq!(shown(session), 0, "{session} is not in the index yet");
            let id = polylogue_model::SessionId::parse(session).expect("a session ID");
            let files = home.read(|reader| polylogue_engine::want::missing(reader, [&id]));
            let wants = polylogue_engine::want::Wants::default();
            let want = wants.ask(files.into_keys().collect(), |message| {
                inbox.send(message).expect("the loop runs");
            });
            soon(session, &|| shown(session) > 0);
            // The files are wanted for as long as somebody asks.
            drop(want);
        }
        let (errors, engine) = {
            let reads = home.reads();
            let reader = reads.reader().expect("a reader");
            let sessions = || {
                reader
                    .query("SELECT count(*) AS n FROM session", &[])
                    .expect("an open reader answers")
            };
            let before = sessions();
            drop(release);
            let (engine, errors) = running.join().expect("the engine's thread");
            assert_eq!(sessions(), before, "an open reader's answer changed");
            (errors, engine)
        };
        self.disarm();
        assert!(only(&errors, self.broken), "{errors:?}");
        self.engine = Some((engine, lock));
    }

    /// A file a step takes away is whole and stored first.
    fn complete(&mut self, file: usize) {
        assert_eq!(
            self.written[file],
            self.files[file].bytes.len(),
            "a file is taken away only when it is complete"
        );
        self.store();
    }

    fn name(&self, file: usize) -> String {
        self.files[file]
            .path
            .file_name()
            .expect("a file name")
            .to_string_lossy()
            .into_owned()
    }

    fn truncate(&mut self, file: usize, end: usize) {
        let path = path_of(self.home, &self.files[file]);
        if let Ok(open) = std::fs::OpenOptions::new().write(true).open(path) {
            let end = end.min(self.written[file]);
            open.set_len(end as u64).unwrap();
            self.written[file] = end;
        }
    }

    fn recreate(&mut self, file: usize) {
        let path = path_of(self.home, &self.files[file]);
        if path.exists() {
            std::fs::remove_file(&path).unwrap();
            std::fs::write(&path, &self.files[file].bytes[..self.written[file]]).unwrap();
        }
    }

    fn older_parser(&mut self) {
        for origin in ["claude-code", "codex", "chatgpt"] {
            polylogue_store::fixture::older_parse(&self.engine().archive, origin)
                .expect("mark the parses older");
        }
    }

    /// Runs the engine on another thread with the parse of `subject` held
    /// at its part after the first `skip`, does `meanwhile` while it is
    /// held (or once the run has ended, when it had no such part), and
    /// lets it go on to the end of the run.
    fn while_held(
        &mut self,
        how: Run,
        subject: &str,
        skip: u32,
        meanwhile: impl FnOnce(&mut Self),
    ) {
        self.while_held_at("parse", how, subject, skip, meanwhile);
    }

    fn while_held_at(
        &mut self,
        point: &str,
        how: Run,
        subject: &str,
        skip: u32,
        meanwhile: impl FnOnce(&mut Self),
    ) {
        fault::arm(point, subject, Action::Hold, skip, 1);
        let broken = self.broken;
        self.engine();
        let (mut engine, lock) = self.engine.take().expect("an engine");
        let running = std::thread::spawn(move || {
            let errors = run(&mut engine, how);
            (engine, errors)
        });
        while !fault::wait_held_within(Duration::from_millis(5)) && !running.is_finished() {}
        meanwhile(self);
        fault::release();
        let (engine, errors) = running.join().expect("the engine's thread");
        GAVE_WAY.fetch_add(fault::recorded("pool.give_way").len(), Ordering::Relaxed);
        // Only now: a hold cleared before its thread woke holds on.
        self.disarm();
        assert!(only(&errors, broken), "{errors:?}");
        self.engine = Some((engine, lock));
    }

    fn author(&mut self, record: usize) {
        self.engine();
        let engine = &self.engine.as_ref().expect("an engine").0;
        self.authored[record].write(engine, record);
        self.authored_written[record] = true;
    }

    fn bring_authored(&mut self, stops: Option<(Stop, &'static str)>) {
        let (left, brought) = self.left.as_mut().expect("an archive was left");
        let export = left.export.clone();
        *brought = stops.is_none();
        match stops {
            None => {
                self.engine();
                let engine = &mut self.engine.as_mut().expect("an engine").0;
                authored::bring(self.home, engine, &export);
                let (left, _) = self.left.as_ref().expect("an archive was left");
                authored::defect_after_bringing(
                    engine,
                    left,
                    self.authored,
                    &self.authored_written,
                );
            }
            Some(stop) => self.import_stopped(&export, stop),
        }
    }

    /// Begins to import `path` and is stopped at a fault point.
    fn import_stopped(&mut self, path: &Path, (stop, point): (Stop, &'static str)) {
        if stop == Stop::Killed {
            return self.killed_at(point, 0, serde_json::json!({"import": path}));
        }
        fault::arm(point, "", Action::Fail, 0, 1);
        self.engine().import(&[path.to_owned()]).ok();
        self.engine = None;
        assert!(
            !fault::recorded(point).is_empty(),
            "the import never reached {point}"
        );
        self.disarm();
    }

    fn pack(&mut self, pack: usize, since: Option<usize>, stops: Option<(Stop, &'static str)>) {
        assert!(self.left.is_none(), "packs are written before leaving");
        if pack == self.packs.len() {
            let path = self.home.root.with_extension(format!("{pack}.pack"));
            let since = since.map_or_else(Vec::new, |since| {
                let base = &self.packs[since];
                [&base.since[..], std::slice::from_ref(&base.path)].concat()
            });
            self.packs.push(PackFile {
                path,
                since,
                imported: false,
            });
        }
        let (path, since) = (
            self.packs[pack].path.clone(),
            self.packs[pack].since.clone(),
        );
        match stops {
            None => write_pack(self.engine(), &path, since).expect("write a pack"),
            Some((stop, point)) => {
                if stop == Stop::Killed {
                    self.killed_at(point, 0, serde_json::json!({"pack": path, "since": since}));
                } else {
                    fault::arm(point, "", Action::Fail, 0, 1);
                    write_pack(self.engine(), &path, since).expect_err("a stopped export");
                    self.disarm();
                }
                assert!(!path.exists(), "a pack stopped at {point} has its name");
            }
        }
    }

    fn import_pack(&mut self, pack: usize, stops: Option<(Stop, &'static str)>) {
        assert!(self.left.is_some(), "a pack is imported after leaving");
        let path = self.packs[pack].path.clone();
        if let Some(stop) = stops {
            return self.import_stopped(&path, stop);
        }
        let home = self.home;
        let again = self.packs[pack].imported;
        authored::bring_pack(home, self.engine(), &path, again);
        self.packs[pack].imported = true;
        if !again && self.packs.iter().all(|pack| pack.imported) {
            let engine = &self.engine.as_ref().expect("an engine").0;
            let (left, brought) = self.left.as_mut().expect("an archive was left");
            *brought = true;
            authored::defect_after_bringing(engine, left, self.authored, &self.authored_written);
        }
    }

    /// Runs a store in a child process and kills it at `point`. `instead`
    /// asks for other work: `import` of a file, or a `new_index`.
    #[allow(unsafe_code)]
    fn killed_at(&mut self, point: &str, skip: u32, instead: serde_json::Value) {
        use std::os::unix::process::ExitStatusExt as _;
        self.engine = None;
        let arguments = CHILD_ARGUMENTS.locked().clone();
        assert!(
            !arguments.is_empty(),
            "this executable names no store child (store_children_run_as)"
        );
        let mut request = instead;
        request["home"] = serde_json::json!(self.home.home);
        request["root"] = serde_json::json!(self.home.root);
        request["spelled"] = serde_json::json!(self.spelled);
        request["chunk"] = self.chunk.into();
        request["point"] = point.into();
        request["skip"] = skip.into();
        let mut child = polylogue_sandbox::die_with_parent(
            std::process::Command::new(std::env::current_exe().expect("this executable"))
                .args(arguments)
                .env(STORE_CHILD, request.to_string())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null()),
        )
        .spawn()
        .expect("start the store child");
        let mut status = 0;
        let pid = child.id() as libc::pid_t;
        // SAFETY: waits for this process's own child and writes its status.
        let waited = unsafe { libc::waitpid(pid, &raw mut status, libc::WUNTRACED) };
        assert_eq!(waited, pid, "wait for the store child");
        assert!(
            !(libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == NOT_REACHED),
            "the store never reached {point}"
        );
        assert!(
            libc::WIFSTOPPED(status),
            "the store child ended before {point}: status {status}"
        );
        child.kill().expect("kill the store child");
        let ended = child.wait().expect("reap the store child");
        assert_eq!(ended.signal(), Some(libc::SIGKILL));
    }

    /// The path of an export, which is written there when it is not yet.
    fn place_export(&mut self, file: usize) -> PathBuf {
        let f = &self.files[file];
        let path = path_of(self.home, f);
        if self.written[file] == 0 {
            std::fs::create_dir_all(path.parent().expect("an export directory")).unwrap();
            std::fs::write(&path, &f.bytes).unwrap();
            self.written[file] = f.bytes.len();
        }
        path
    }

    fn import(&mut self, file: usize, interrupted: bool) {
        let path = self.place_export(file);
        if interrupted {
            fault::arm("export.delivery", "", Action::Fail, 1, 1);
            // Model process loss before the caller observes success or failure.
            self.engine().import(&[path]).ok();
            self.engine = None;
            self.disarm();
        } else {
            let report = self.engine().import(&[path]).expect("an import");
            assert!(report.work.errors.is_empty(), "{report:?}");
        }
        self.imported[file] = true;
    }
}

/// What a step runs the engine for.
#[derive(Clone, Copy)]
enum Run {
    /// Until nothing is pending.
    Store,
    /// Until nothing is pending or a stop is requested.
    UntilStopped,
    /// Until a new index, built beside the serving one, serves.
    NewIndex,
    /// The daemon's loop, until it is idle.
    Loop,
}

/// Runs `engine` and gives what failed.
fn run(engine: &mut Engine, how: Run) -> Vec<polylogue_model::Failure> {
    match how {
        Run::Store => engine.run_until_idle().expect("a store").errors,
        Run::UntilStopped => engine
            .run_until_idle()
            .map(|report| report.errors)
            .unwrap_or_default(),
        Run::Loop => {
            let (tx, rx) = crossbeam_channel::unbounded();
            run_loop(engine, tx, rx)
        }
        Run::NewIndex => {
            let (tx, rx) = crossbeam_channel::unbounded();
            let status = Arc::new(SharedLoopStatus::default());
            let (reply, answer) = std::sync::mpsc::sync_channel(1);
            tx.send(LoopMsg::NewIndex {
                parent: None,
                reply,
            })
            .expect("the loop's inbox");
            let summary = engine
                .run(tx, rx, &status, Lifetime::UntilIdle, || {})
                .expect("the loop");
            answer
                .try_recv()
                .expect("the new index was answered")
                .expect("the new index serves");
            summary.work.errors
        }
    }
}

/// The daemon's loop on this inbox, until it is idle.
fn run_loop(
    engine: &mut Engine,
    tx: crossbeam_channel::Sender<LoopMsg>,
    rx: crossbeam_channel::Receiver<LoopMsg>,
) -> Vec<polylogue_model::Failure> {
    let status = Arc::new(SharedLoopStatus::default());
    engine
        .run(tx, rx, &status, Lifetime::UntilIdle, || {})
        .expect("the loop")
        .work
        .errors
}

/// Whether nothing failed but the broken file.
fn only(errors: &[polylogue_model::Failure], broken: Option<&str>) -> bool {
    errors
        .iter()
        .all(|error| broken.is_some_and(|broken| error.to_string().contains(broken)))
}

/// Writes `files` into the home and stores them as `schedule` says, ending
/// with a store. Every file must be complete by the end. Returns the
/// engine, for a caller that runs it again.
pub fn deliver(home: &ClaudeHome, files: &[File], schedule: &Schedule) -> (Engine, ArchiveLock) {
    deliver_beside(home, files, schedule, None)
}

/// [`deliver`], with a watched file named `broken` whose parse always
/// fails: the others' view is the same with it and without.
pub fn deliver_beside(
    home: &ClaudeHome,
    files: &[File],
    schedule: &Schedule,
    broken: Option<&str>,
) -> (Engine, ArchiveLock) {
    deliver_all(home, files, &[], schedule, broken)
}

/// [`deliver_beside`], with records written into the archive itself: at
/// their step, or when the files are complete.
pub(crate) fn deliver_all(
    home: &ClaudeHome,
    files: &[File],
    authored: &[Authored],
    schedule: &Schedule,
    broken: Option<&str>,
) -> (Engine, ArchiveLock) {
    {
        let mut delivery = Delivery {
            home,
            files,
            chunk: schedule.chunk,
            written: vec![0; files.len()],
            imported: vec![false; files.len()],
            engine: None,
            broken,
            authored,
            authored_written: vec![false; authored.len()],
            left: None,
            packs: Vec::new(),
            spelled: None,
        };
        delivery.disarm();
        if let Some(broken) = broken {
            home.append(
                broken,
                &claude_user("broken-1", "broken", "a line its parser fails on"),
            );
        }
        for step in &schedule.steps {
            begin_step(format!("{step:?}"));
            delivery.step(*step);
        }
        for (file, f) in files.iter().enumerate() {
            assert_eq!(
                delivery.written[file],
                f.bytes.len(),
                "{} is incomplete",
                f.path.display()
            );
            if is_export(f) && !delivery.imported[file] {
                delivery.import(file, false);
            }
        }
        for record in 0..authored.len() {
            if !delivery.authored_written[record] {
                delivery.author(record);
            }
        }
        if let Some((left, brought)) = &delivery.left {
            assert!(brought, "what was authored was left behind");
            left.assert_unopened();
        }
        // A failure that passed is tried again by this store.
        delivery.store();
        // A changed tool database waits for two observations of the same
        // file facts. Its last commit can be the last step of the schedule.
        if schedule
            .steps
            .iter()
            .any(|step| matches!(step, ScheduleStep::Database { .. }))
        {
            delivery.store();
        }
        fault::clear();
        delivery.engine();
        let (engine, lock) = delivery.engine.take().expect("an engine");
        if !delivery.packs.is_empty() {
            authored::assert_whole(home, &engine);
        }
        (engine, lock)
    }
}

/// Where `file` lies in `home`.
pub fn path_of(home: &ClaudeHome, file: &File) -> PathBuf {
    home.home.join(&file.path)
}

/// A ChatGPT export of `count` one-message conversations, for
/// `exports/<name>`.
pub fn chatgpt_export(name: &str, count: usize) -> File {
    let conversations: Vec<_> = (0..count)
        .map(|n| {
            let id = format!("m{n}");
            serde_json::json!({
                "id": format!("conversation-{n}"),
                "create_time": 1_700_000_000 + n as u64,
                "current_node": id,
                "mapping": {id.clone(): {"id": id, "parent": null, "children": [],
                    "message": {"id": id, "author": {"role": "user"},
                        "content": {"content_type": "text", "parts": [format!("export text {n} ").repeat(20)]},
                        "create_time": 1_700_000_000 + n as u64}}}
            })
        })
        .collect();
    File {
        path: Path::new(EXPORTS).join(name),
        bytes: serde_json::to_vec(&conversations).expect("an export"),
    }
}

/// A later ChatGPT export of the same `count` conversations, for
/// `exports/<name>`: each restates its message and now ends at a reply to
/// it. The second prompt has changed. The first was branched into a conversation of its own that
/// restates that message beside the conversation it came from (a joint
/// export's shared node).
pub fn newer_chatgpt_export(name: &str, count: usize) -> File {
    let conversation = |id: String, n: usize, reply: &str| {
        let m = format!("m{n}");
        serde_json::json!({
            "id": id,
            "create_time": 1_700_000_000 + n as u64,
            "update_time": 1_700_100_000 + n as u64,
            "current_node": reply,
            "mapping": {
                m.clone(): {"id": m, "parent": null, "children": [reply],
                    "message": {"id": m, "author": {"role": "user"},
                        "content": {"content_type": "text", "parts": [if n == 1 { "revised prompt".to_owned() } else { format!("export text {n} ").repeat(20) }]},
                        "create_time": 1_700_000_000 + n as u64}},
                reply: {"id": reply, "parent": m, "children": [],
                    "message": {"id": reply, "author": {"role": "assistant"},
                        "content": {"content_type": "text", "parts": [format!("reply {reply}")]},
                        "create_time": 1_700_000_500 + n as u64}}}
        })
    };
    let mut conversations: Vec<_> = (0..count)
        .map(|n| conversation(format!("conversation-{n}"), n, &format!("a{n}")))
        .collect();
    // The branch lists the result before its call. A back edge in the
    // children must neither loop nor emit the call twice.
    use serde_json::json;
    let mut branch = conversation("conversation-0-branch".into(), 0, "b0");
    let nodes = &mut branch["mapping"];
    nodes["m0"]["children"] = json!(["run"]);
    nodes["b0"]["parent"] = json!("output");
    nodes["b0"]["message"]["content"] = json!({"content_type":"multimodal_text","parts":[
        "reply b0", {"content_type":"image_asset_pointer","asset_pointer":format!("file-service://file-{count}")}]});
    nodes["output"] = json!({"id":"output","parent":"run","children":["b0","run"],
        "message":{"id":"output","author":{"role":"tool","name":"python"},
            "create_time":1_700_000_300,"content":{"content_type":"execution_output","text":count.to_string()}}});
    nodes["run"] = json!({"id":"run","parent":"m0","children":["output"],
        "message":{"id":"run","author":{"role":"assistant"},"recipient":"python",
            "create_time":1_700_000_200,"content":{"content_type":"code","language":"python","text":format!("print({count})")}}});
    conversations.push(branch);
    File {
        path: Path::new(EXPORTS).join(name),
        bytes: serde_json::to_vec(&conversations).expect("an export"),
    }
}

/// A Claude.ai export of `count` two-message conversations, for
/// `exports/<name>`.
pub fn claude_ai_export(name: &str, count: usize) -> File {
    let conversations: Vec<_> = (0..count)
        .map(|n| {
            serde_json::json!({
                "uuid": format!("claude-conversation-{n}"),
                "name": format!("conversation {n}"),
                "created_at": "2026-01-01T00:00:00Z",
                "updated_at": "2026-01-01T00:00:01Z",
                "chat_messages": [
                    {"uuid": format!("claude-{n}-q"), "sender": "human",
                        "text": format!("question {n}"), "created_at": "2026-01-01T00:00:00Z"},
                    {"uuid": format!("claude-{n}-a"), "sender": "assistant",
                        "text": format!("answer {n}"), "created_at": "2026-01-01T00:00:01Z"}]
            })
        })
        .collect();
    File {
        path: Path::new(EXPORTS).join(name),
        bytes: serde_json::to_vec(&conversations).expect("an export"),
    }
}

/// Runs the engine until nothing is pending and reports a failure where it
/// happened.
pub fn store_pass(engine: &mut Engine) -> polylogue_engine::Report {
    let report = engine.run_until_idle().expect("a store");
    assert!(report.errors.is_empty(), "{report:?}");
    report
}
