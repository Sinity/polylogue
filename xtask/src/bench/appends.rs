//! `bench trace` records how live files grow; `bench appends` replays that
//! record against a converged sample and times observed file changes.
//!
//! A trace holds sizes and times only, never content: one JSON line per
//! change of a file under a home, `{"t": seconds, "path": PATH_UNDER_HOME,
//! "from": OLD_SIZE, "to": NEW_SIZE, "replaced": BOOL}`. Replay takes the
//! bytes from the sample's own copy of each file, so a traced file must be
//! in the sample (`bench sample --trace`) and at least as long as the trace
//! made it. Each traced file starts cut to its size when the trace began;
//! the daemon converges on that, then the changes are applied at their
//! recorded times (divided by `--speed`). Completion requires the index to
//! cover a matching archive observation for each path's final write.
//!
//! With `--base` the trace is replayed on a full-size settled base instead
//! of a sample converged for the run: the serving path's cost at the size
//! the archive really has. A base is a run directory `bench appends
//! --settle-only` kept: the archive it converged with the traced files cut
//! to their sizes when the trace began, and its home. The archive names
//! each file by its path, so the base's home is used where it lies (its
//! traced files cut again before each run) and its archive is cloned by
//! reflink for each run; the sample still gives the appended bytes.
use super::cold::{self, Run};
use super::results::{self, Figures, Results};
use super::sample::Sample;
use super::unit::{Accounting, Limits, Wrapper};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    io::{Read, Seek, SeekFrom, Write},
    os::unix::fs::MetadataExt,
    path::{Path, PathBuf},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

pub const TRACE_SCHEMA: &str = "polylogue-bench-appends/1";

#[derive(Debug, Clone, clap::Args)]
pub struct TraceArgs {
    /// The home whose files are watched.
    pub home: PathBuf,
    /// The trace file to write; it must not exist.
    #[arg(long)]
    pub out: PathBuf,
    /// How long to record.
    #[arg(long)]
    pub seconds: u64,
}

#[derive(Debug, Clone, clap::Args)]
pub struct AppendsArgs {
    #[arg(long)]
    pub sample: PathBuf,
    #[arg(long)]
    pub binary: Option<PathBuf>,
    #[arg(long)]
    pub trace: PathBuf,
    /// Replay this many times faster than recorded.
    #[arg(long, default_value_t = 1.0)]
    pub speed: f64,
    #[arg(long, default_value_t = 25)]
    pub poll_milliseconds: u64,
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// Place the run's private index below this existing directory.
    #[arg(long)]
    pub index_root: Option<PathBuf>,
    #[arg(long)]
    pub memory_max: Option<String>,
    #[arg(long)]
    pub cpus: Option<String>,
    #[command(flatten)]
    pub priority: super::unit::Priority,
    /// How long the daemon may take to converge before the replay.
    #[arg(long, default_value_t = 86_400)]
    pub timeout_seconds: u64,
    #[arg(long)]
    pub keep_archive: bool,
    /// Replay on this base, a run directory `--settle-only` kept, instead
    /// of converging the sample first. Its archive is cloned by reflink
    /// (refused where the filesystem cannot clone); its home is used in
    /// place, so one run at a time uses a base.
    #[arg(long, conflicts_with_all = ["index_root", "settle_only"])]
    pub base: Option<PathBuf>,
    /// Converge on the sample with the traced files cut, keep the run
    /// directory as a base for `--base`, and replay nothing.
    #[arg(long)]
    pub settle_only: bool,
    /// Reads (a listing, a session read and a search, in turn) per minute
    /// during the replay, timed as reads under load; 0 for none.
    #[arg(long, default_value_t = 0)]
    pub reads_per_minute: u32,
}

/// One recorded change of a file.
#[derive(Debug, Clone, PartialEq)]
pub struct Event {
    pub t: f64,
    pub path: String,
    pub from: u64,
    pub to: u64,
    pub replaced: bool,
}

impl Event {
    fn to_json(&self) -> Value {
        json!({"t": self.t, "path": self.path, "from": self.from, "to": self.to, "replaced": self.replaced})
    }
}

pub fn read_trace(path: &Path) -> Result<Vec<Event>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut events = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let value: Value = serde_json::from_str(line).map_err(|e| format!("{line}: {e}"))?;
        if value.get("trace").is_some() {
            if value["trace"] != TRACE_SCHEMA {
                return Err(format!("{} is not a {TRACE_SCHEMA} trace", path.display()));
            }
            continue;
        }
        let bad = || format!("a trace line that does not read: {line}");
        let path = value["path"].as_str().ok_or_else(bad)?;
        if path.starts_with('/') || path.split('/').any(|p| p == "..") {
            return Err(format!("a trace path outside its home: {path}"));
        }
        events.push(Event {
            t: value["t"].as_f64().ok_or_else(bad)?,
            path: path.to_owned(),
            from: value["from"].as_u64().ok_or_else(bad)?,
            to: value["to"].as_u64().ok_or_else(bad)?,
            replaced: value["replaced"].as_bool().unwrap_or(false),
        });
    }
    events.sort_by(|a, b| a.t.total_cmp(&b.t));
    Ok(events)
}

fn walk(dir: &Path, home: &Path, sizes: &mut BTreeMap<String, (u64, u64)>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        match entry.file_type() {
            Ok(kind) if kind.is_dir() => walk(&path, home, sizes),
            Ok(kind) if kind.is_file() => {
                if let (Ok(meta), Ok(rel)) = (entry.metadata(), path.strip_prefix(home)) {
                    sizes.insert(rel.to_string_lossy().into_owned(), (meta.len(), meta.ino()));
                }
            }
            _ => {}
        }
    }
}

/// Records every size change of a file under `home` for `seconds`.
pub fn record(args: &TraceArgs) -> Result<Value, String> {
    use notify::Watcher as _;
    let home = fs::canonicalize(&args.home).map_err(|e| format!("{}: {e}", args.home.display()))?;
    let mut sizes = BTreeMap::new();
    walk(&home, &home, &mut sizes);
    let mut out = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args.out)
        .map_err(|e| format!("{}: {e}", args.out.display()))?;
    writeln!(
        out,
        "{}",
        json!({"trace": TRACE_SCHEMA, "started_unix": super::unix_now(), "files": sizes.len()})
    )
    .map_err(|e| e.to_string())?;
    let (tx, rx) = std::sync::mpsc::channel();
    let mut watcher = notify::recommended_watcher(tx).map_err(|e| e.to_string())?;
    watcher
        .watch(&home, notify::RecursiveMode::Recursive)
        .map_err(|e| e.to_string())?;
    let started = Instant::now();
    let limit = Duration::from_secs(args.seconds);
    let mut events = 0u64;
    while let Some(left) = limit.checked_sub(started.elapsed()) {
        let Ok(Ok(event)) = rx.recv_timeout(left) else {
            continue;
        };
        if event.kind.is_access() || event.kind.is_remove() {
            continue;
        }
        for path in event.paths {
            let Ok(meta) = fs::metadata(&path) else {
                continue;
            };
            let Ok(rel) = path.strip_prefix(&home) else {
                continue;
            };
            if !meta.is_file() {
                continue;
            }
            let rel = rel.to_string_lossy().into_owned();
            let now = (meta.len(), meta.ino());
            let before = sizes.insert(rel.clone(), now);
            if before == Some(now) {
                continue;
            }
            let (from, inode) = before.unwrap_or((0, now.1));
            let change = Event {
                t: started.elapsed().as_secs_f64(),
                path: rel,
                from,
                to: now.0,
                replaced: inode != now.1 || now.0 < from,
            };
            writeln!(out, "{}", change.to_json()).map_err(|e| e.to_string())?;
            events += 1;
        }
    }
    Ok(json!({"trace": args.out, "events": events, "files_watched": sizes.len()}))
}

/// The traced files' sizes at the start, the events the sample can replay,
/// and how many it cannot (a file missing or shorter than the trace).
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    pub start_sizes: BTreeMap<String, u64>,
    pub events: Vec<Event>,
    pub left_out: usize,
}

/// `sizes` are the sample's entries by path under the sample directory.
pub fn plan(events: &[Event], sizes: &BTreeMap<String, u64>) -> Plan {
    let mut plan = Plan {
        start_sizes: BTreeMap::new(),
        events: Vec::new(),
        left_out: 0,
    };
    for event in events {
        match sizes.get(&format!("home/{}", event.path)) {
            Some(full) if *full >= event.to.max(event.from) => {
                plan.start_sizes
                    .entry(event.path.clone())
                    .or_insert(event.from);
                plan.events.push(event.clone());
            }
            _ => plan.left_out += 1,
        }
    }
    plan
}

/// Applies one change to `target` from the full copy `source`: an append
/// when the file is at `from` and grows in place, else the first `to`
/// bytes written beside it and renamed over it, as a tool replacing a file
/// does. Returns the bytes written.
pub fn apply(source: &Path, target: &Path, event: &Event) -> Result<u64, String> {
    let current = fs::metadata(target).map(|m| m.len()).unwrap_or(0);
    let mut input = fs::File::open(source).map_err(|e| format!("{}: {e}", source.display()))?;
    if !event.replaced && current == event.from && event.to >= event.from {
        let mut bytes = vec![0; (event.to - event.from) as usize];
        input
            .seek(SeekFrom::Start(event.from))
            .and_then(|_| input.read_exact(&mut bytes))
            .map_err(|e| format!("{}: {e}", source.display()))?;
        fs::OpenOptions::new()
            .append(true)
            .open(target)
            .and_then(|mut file| file.write_all(&bytes))
            .map_err(|e| format!("{}: {e}", target.display()))?;
        return Ok(bytes.len() as u64);
    }
    let mut bytes = vec![0; event.to as usize];
    input
        .read_exact(&mut bytes)
        .map_err(|e| format!("{}: {e}", source.display()))?;
    let beside = target.with_extension("bench-replace");
    fs::write(&beside, &bytes)
        .and_then(|_| fs::rename(&beside, target))
        .map_err(|e| format!("{}: {e}", target.display()))?;
    Ok(bytes.len() as u64)
}

fn inputs(status: &Value) -> Option<u64> {
    let position = &status["index"]["installed"]["position"];
    position.as_u64().or_else(|| position["inputs"].as_u64())
}

/// The index of a run's archive, read beside the daemon, with its inputs.db.
fn open_index(archive: &Path) -> Result<rusqlite::Connection, String> {
    let index = super::archive_sample::read_only(&archive.join("index/index.db"))?;
    let inputs = archive.join("archive/inputs.db");
    index
        .execute(
            "ATTACH ?1 AS inputs",
            [inputs.to_str().ok_or("the archive's path is not UTF-8")?],
        )
        .map_err(|e| format!("{}: {e}", inputs.display()))?;
    Ok(index)
}

/// The last inputs.db commit through which the index has read every byte.
/// The index itself says so, not `status`: the daemon reads its status anew
/// at most about once a second, and a status taken while a later append is
/// being read is not caught up, so its replies date an append by when they
/// were made. A file whose reading failed or that no parser reads holds
/// nothing back.
pub(super) fn read_through(index: &rusqlite::Connection) -> rusqlite::Result<u64> {
    index
        .prepare_cached(
            "SELECT min(
               (SELECT CAST(value AS INTEGER) FROM main.meta WHERE key = 'inputs_commit'),
               coalesce(
                 (SELECT min(e.commit_number) - 1
                  FROM main.stored_chain c INDEXED BY stored_chain_unread
                  JOIN inputs.extent e ON e.input = c.input AND e.chain = c.chain
                  WHERE c.seen_to < c.stored AND e.chain_offset + e.length > c.seen_to
                    AND c.reads = 1 AND c.refused = 0 AND c.failure = ''),
                 9223372036854775807))",
        )?
        .query_row([], |row| row.get(0))
}

/// The file identity recorded in inputs.db. A rename can replace a file
/// without changing its length, and different paths can grow together.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct FileState {
    inode: i64,
    length: i64,
    ctime_ns: i64,
}

#[derive(Default)]
pub(super) struct Delivery {
    pending: BTreeMap<(Vec<u8>, FileState), f64>,
    latest: BTreeMap<Vec<u8>, FileState>,
    pub(super) delays: Vec<f64>,
    through: u64,
    complete_at: Option<f64>,
}

impl Delivery {
    pub(super) fn new(status: &Value) -> Result<Self, String> {
        Ok(Self {
            through: inputs(status).ok_or("missing initial index input position")?,
            ..Self::default()
        })
    }

    pub(super) fn written(&mut self, path: &Path, seconds: f64) -> Result<(), String> {
        let meta = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let path = path.as_os_str().as_encoded_bytes().to_vec();
        let state = FileState {
            inode: meta.ino() as i64,
            length: meta.len() as i64,
            ctime_ns: meta.ctime() * 1_000_000_000 + meta.ctime_nsec(),
        };
        self.latest.insert(path.clone(), state);
        self.pending.insert((path, state), seconds);
        Ok(())
    }

    pub(super) fn remaining(&self) -> usize {
        self.latest.len()
    }

    /// Examine each newly indexed capture once: an observation, or, for a
    /// file that grew where it was last observed, only its new revision.
    /// An intermediate write that discovery skipped contributes no invented
    /// latency sample.
    pub(super) fn observe(
        &mut self,
        db: &rusqlite::Connection,
        through: u64,
        seconds: f64,
    ) -> rusqlite::Result<()> {
        if through <= self.through {
            return Ok(());
        }
        let mut query = db.prepare_cached(
            "SELECT path_bytes, file_inode, file_length, file_ctime_ns FROM observation
             WHERE commit_number > ?1 AND commit_number <= ?2 AND length IS NOT NULL
               AND file_inode IS NOT NULL AND file_length IS NOT NULL AND file_ctime_ns IS NOT NULL
             UNION
             SELECT o.path_bytes, o.file_inode, r.length, r.file_ctime_ns
             FROM revision r JOIN observation o ON o.id =
               (SELECT max(id) FROM observation WHERE input = r.input AND commit_number <= r.commit_number)
             WHERE r.commit_number > ?1 AND r.commit_number <= ?2 AND r.kind = 'appended'
               AND o.file_inode IS NOT NULL AND r.file_ctime_ns IS NOT NULL",
        )?;
        let mut rows = query.query([self.through, through])?;
        while let Some(row) = rows.next()? {
            let path: Vec<u8> = row.get(0)?;
            let state = FileState {
                inode: row.get(1)?,
                length: row.get(2)?,
                ctime_ns: row.get(3)?,
            };
            let key = (path, state);
            if let Some(&written) = self.pending.get(&key)
                && seconds >= written
            {
                self.pending.remove(&key);
                self.delays.push(seconds - written);
                if self.latest.get(&key.0) == Some(&state) {
                    self.latest.remove(&key.0);
                    if self.latest.is_empty() {
                        self.complete_at = Some(seconds);
                    }
                }
            }
        }
        self.through = through;
        Ok(())
    }
}

/// A base's archive and home: the directories `--settle-only` kept.
pub fn base_parts(base: &Path) -> Result<(PathBuf, PathBuf), String> {
    let (archive, home) = (base.join("archive"), base.join("home"));
    if !archive.is_dir() || !home.is_dir() {
        return Err(format!(
            "{} is not a base: it needs the archive/ and home/ a `bench appends --settle-only` run keeps",
            base.display()
        ));
    }
    Ok((archive, home))
}

/// Cuts each traced file to its size when the trace began, in place: a
/// base's file keeps its inode, as its archive recorded it.
pub fn cut_to_start(home: &Path, plan: &Plan) -> Result<(), String> {
    for (path, size) in &plan.start_sizes {
        let file = home.join(path);
        fs::OpenOptions::new()
            .write(true)
            .open(&file)
            .and_then(|f| f.set_len(*size))
            .map_err(|e| format!("{}: {e}", file.display()))?;
    }
    Ok(())
}

/// The index writer's work between two `status --details` replies
/// (`counters.writer`), and each figure per message composed.
pub fn writer_figures(figures: &mut Figures, before: &Value, after: &Value) {
    let gained = |name: &str| {
        let count = |status: &Value| status["counters"]["writer"][name].as_u64();
        Some(count(after)?.checked_sub(count(before)?)? as f64)
    };
    let messages = gained("messages");
    figures.work("writer.messages", messages);
    for name in ["statements", "vm_steps", "pages_written"] {
        let gained = gained(name);
        figures.work(format!("writer.{name}"), gained);
        figures.work(
            format!("writer.{name}_per_message"),
            gained
                .zip(messages.filter(|m| *m > 0.0))
                .map(|(n, m)| n / m),
        );
    }
}

/// The extents of a file, as `filefrag` counts them; none without it.
fn extents(file: &Path) -> Option<u64> {
    let output = std::process::Command::new("filefrag")
        .arg(file)
        .output()
        .ok()
        .filter(|output| output.status.success())?;
    let text = String::from_utf8_lossy(&output.stdout);
    let (_, tail) = text.trim().rsplit_once(": ")?;
    tail.split_whitespace().next()?.parse().ok()
}

pub fn run(
    args: &AppendsArgs,
    binary: &Path,
    wrapper: Wrapper,
    out: Option<&Path>,
) -> Result<PathBuf, String> {
    if !(args.speed.is_finite() && args.speed > 0.0) {
        return Err("--speed must be a positive number".into());
    }
    let base = args.base.as_deref().map(base_parts).transpose()?;
    let sample = Sample::load(&args.sample)?;
    let plan = plan(&read_trace(&args.trace)?, &sample.sizes);
    if plan.events.is_empty() {
        return Err(format!(
            "none of the trace's {} changes can be replayed on this sample; draw it with --trace",
            plan.left_out
        ));
    }
    let out = out
        .map(Path::to_owned)
        .or_else(|| args.out.clone())
        .unwrap_or_else(|| args.sample.join("runs"));
    let limits = Limits {
        inherited: false,
        memory_max: args.memory_max.clone(),
        cpus: args.cpus.clone(),
        priority: args.priority.clone(),
    };
    let mut run = Run::prepare(
        "appends",
        base.is_none().then_some(&sample),
        false,
        args.keep_archive || args.settle_only,
        &out,
        binary,
        limits,
        wrapper,
    )?;
    results::begin(&run.out, &run.id)?;
    let mut clone_seconds = None;
    if let Some((archive, home)) = &base {
        let cloning = Instant::now();
        cold::clone_archive(archive, &run.archive)?;
        clone_seconds = Some(cloning.elapsed().as_secs_f64());
        run.use_home(home)?;
    }
    let external_index = args
        .index_root
        .as_ref()
        .map(|root| cold::place_index(&run.archive, root, &run.id))
        .transpose()?;
    cut_to_start(&run.home, &plan)?;
    let binary_json = results::binary(&run.client.binary, true)?;
    let started = Instant::now();
    let unit = run.launch(&[])?;
    let (first, ready_seconds) = run.wait_ready(&unit, started, Duration::from_secs(600))?;
    let pid = first["pid"].as_u64().map(|p| p as u32);
    let mut after = None;
    let (converged_seconds, before_append) = loop {
        let status = run.client.wait_status(Duration::from_secs(10), after);
        if let Ok(status) = status {
            if cold::caught_up(&status) {
                break (started.elapsed().as_secs_f64(), status);
            }
            after = status["changes"].as_u64();
        }
        if !unit.running() || started.elapsed().as_secs() > args.timeout_seconds {
            unit.finish(pid, Duration::from_secs(600));
            return Err("the daemon did not converge on the sample before the replay".into());
        }
    };
    if args.settle_only {
        unit.finish(pid, Duration::from_secs(600));
        let mut figures = Figures::default();
        figures.time("initial_converged_seconds", Some(converged_seconds));
        cold::counter_figures(&mut figures, &before_append);
        let results = Results {
            workload: "appends",
            run: run.id.clone(),
            binary: binary_json,
            sample: sample.to_json(),
            conditions: run.conditions(json!({
                "trace_blake3": devkit::bench::hash_file(&args.trace).map_err(|e| e.to_string())?,
                "settle_only": true, "index_root": args.index_root,
            })),
            outcome: "settled".into(),
            quiet: None,
            figures,
            detail: json!({"base": run.retained_path(), "changes_held_back": plan.events.len()}),
        };
        let path = results.write(&run.out)?;
        run.finish(external_index)?;
        return Ok(path);
    }
    // The load's dirty pages are written back before the counters are
    // read: a page the load dirtied and the kernel writes during the replay
    // would be counted as an append's I/O.
    written_back();
    let before: Accounting = unit.accounting();
    let mut delivery = Delivery::new(&before_append)?;
    let db = super::archive_sample::read_only(&run.archive.join("archive/inputs.db"))?;
    let (send, polls) = mpsc::channel();
    let mut sent = delivery.through;
    let (stop, stopped) = mpsc::channel::<()>();
    let interval = Duration::from_millis(args.poll_milliseconds);
    let poller = {
        let index = open_index(&run.archive)?;
        thread::spawn(move || {
            let mut failure = None;
            loop {
                match read_through(&index) {
                    Ok(position) if position > sent => {
                        if send
                            .send((position, started.elapsed().as_secs_f64()))
                            .is_err()
                        {
                            break;
                        }
                        sent = position;
                    }
                    Ok(_) => {}
                    // A busy moment passes; a lasting failure is reported
                    // with the appends it left untimed.
                    Err(error) => failure = Some(error.to_string()),
                }
                if !matches!(
                    stopped.recv_timeout(interval),
                    Err(mpsc::RecvTimeoutError::Timeout)
                ) {
                    break;
                }
            }
            failure
        })
    };
    let (finish_reads, until) = mpsc::channel();
    let reader = (args.reads_per_minute > 0).then(|| {
        let (client, per_minute) = (run.client.clone(), args.reads_per_minute);
        thread::spawn(move || cold::read_load(client, per_minute, until))
    });
    let replay_started = Instant::now();
    let mut first_write = None;
    let mut appended = 0u64;
    let mut lag: f64 = 0.0;
    for event in &plan.events {
        let due = Duration::from_secs_f64(event.t / args.speed);
        if let Some(wait) = due.checked_sub(replay_started.elapsed()) {
            thread::sleep(wait);
        }
        lag = lag.max(replay_started.elapsed().as_secs_f64() - due.as_secs_f64());
        let target = run.home.join(&event.path);
        first_write.get_or_insert_with(|| started.elapsed().as_secs_f64());
        appended += apply(&sample.dir.join("home").join(&event.path), &target, event)?;
        delivery.written(&target, started.elapsed().as_secs_f64())?;
    }
    let replay_seconds = replay_started.elapsed().as_secs_f64();
    let waited = Instant::now();
    // Consume the polls after replay to keep database reads off the write schedule.
    while delivery.remaining() > 0 {
        let Some(left) = Duration::from_secs(120).checked_sub(waited.elapsed()) else {
            break;
        };
        match polls.recv_timeout(left.min(Duration::from_secs(1))) {
            Ok((position, seconds)) => delivery
                .observe(&db, position, seconds)
                .map_err(|e| e.to_string())?,
            Err(mpsc::RecvTimeoutError::Timeout) if unit.running() => continue,
            Err(_) => break,
        }
    }
    drop(stop);
    drop(db);
    let exited = !unit.running();
    drop(finish_reads);
    let timings = reader
        .map(|reader| reader.join())
        .transpose()
        .map_err(|panic| format!("read load panicked: {panic:?}"))?
        .unwrap_or_default();
    // Sample both boundaries on the same replay. A second replay would
    // change cache state and the timing of background writeback.
    let unflushed = unit.accounting().since(before);
    let flush_started = Instant::now();
    written_back();
    let flush_seconds = flush_started.elapsed().as_secs_f64();
    let during = unit.accounting().since(before);
    let polling = poller.join();
    // A waiting request is answered from a status that shows the last
    // commit; one that does not wait can be answered from an earlier one.
    let after_append = if delivery.remaining() == 0 && !exited {
        run.client.wait_status(Duration::from_secs(10), None).ok()
    } else {
        run.client.status()
    }
    .unwrap_or_default();
    let index_extents = extents(&run.archive.join("index/index.db"));
    unit.finish(pid, Duration::from_secs(600));
    let failure =
        polling.map_err(|panic| format!("the thread reading the index panicked: {panic:?}"))?;
    if delivery.remaining() > 0
        && !exited
        && let Some(failure) = failure
    {
        return Err(format!("reading the run's index: {failure}"));
    }
    let seen = &delivery.delays;
    let mut figures = Figures::default();
    let per_appended = |bytes: Option<u64>| bytes.map(|b| b as f64 / appended.max(1) as f64);
    figures.work(
        "written_bytes_before_flush",
        unflushed.written_bytes.map(|b| b as f64),
    );
    figures.work(
        "written_per_appended_byte_before_flush",
        per_appended(unflushed.written_bytes),
    );
    figures.time("flush_seconds", Some(flush_seconds));
    figures.work("cpu_seconds", during.cpu_seconds);
    figures.work("read_bytes", during.read_bytes.map(|b| b as f64));
    figures.work("written_bytes", during.written_bytes.map(|b| b as f64));
    figures.work("read_per_appended_byte", per_appended(during.read_bytes));
    figures.work(
        "written_per_appended_byte",
        per_appended(during.written_bytes),
    );
    figures.work("memory_peak_bytes", during.memory_peak.map(|b| b as f64));
    let messages_before = before_append["store"]["messages"].as_f64();
    let messages_after = after_append["store"]["messages"].as_f64();
    figures.work("messages_before", messages_before);
    figures.work("messages_after", messages_after);
    // Net visible message growth over the replay through confirmed catch-up.
    figures.work(
        "messages_per_second",
        messages_before
            .zip(messages_after)
            .zip(first_write.zip(delivery.complete_at))
            .filter(|&(_, (start, end))| !exited && end > start)
            .map(|((before, after), (start, end))| (after - before) / (end - start)),
    );
    let counters_before: BTreeMap<_, _> = cold::product_counters(&before_append["since_start"])
        .into_iter()
        .collect();
    for (name, value) in cold::product_counters(&after_append["since_start"]) {
        let before = counters_before.get(&name).copied().unwrap_or_default();
        if value >= before {
            figures.work(format!("product.{name}"), Some(value - before));
        }
    }
    writer_figures(&mut figures, &before_append, &after_append);
    cold::counter_figures(&mut figures, &after_append);
    let reads = cold::read_figures(&mut figures, &timings);
    let (p50, p95, max) = results::percentiles(seen)
        .map_or((None, None, None), |(a, b, c)| (Some(a), Some(b), Some(c)));
    figures.time("append_to_indexed.p50_seconds", p50);
    figures.time("append_to_indexed.p95_seconds", p95);
    figures.time("append_to_indexed.max_seconds", max);
    figures.time("clone_seconds", clone_seconds);
    figures.time("ready_seconds", Some(ready_seconds));
    figures.time("initial_converged_seconds", Some(converged_seconds));
    figures.time("wall_seconds", Some(replay_seconds));
    figures.time(
        "replay_to_indexed_seconds",
        delivery
            .complete_at
            .map(|end| end - replay_started.duration_since(started).as_secs_f64()),
    );
    let answers = if !exited && delivery.complete_at.is_some() {
        let file = run.out.join(format!("{}.answers", run.id));
        super::answers::write(&run.archive.join("index/index.db"), &file)?
    } else {
        Value::Null
    };
    let results = Results {
        workload: "appends",
        run: run.id.clone(),
        binary: binary_json,
        sample: sample.to_json(),
        conditions: run.conditions(json!({
            "trace_blake3": devkit::bench::hash_file(&args.trace).map_err(|e| e.to_string())?,
            "speed": args.speed, "poll_milliseconds": args.poll_milliseconds, "indexed_by": "index",
            "index_root": args.index_root, "reads_per_minute": args.reads_per_minute,
            "base": args.base, "archive_cloned": base.is_some(),
            "index_extents_at_end": index_extents,
        })),
        outcome: if exited {
            "daemon_exited"
        } else if delivery.complete_at.is_some() {
            "completed"
        } else {
            "timeout"
        }
        .into(),
        // Not measured for this workload yet: its times count as under load.
        quiet: None,
        figures,
        detail: json!({
            "run_directory": run.retained_path(), "changes_replayed": plan.events.len(),
            "changes_left_out": plan.left_out, "writes_observed": seen.len(),
            "unconfirmed_final_paths": delivery.remaining(),
            "unobserved_intermediate_writes": plan.events.len() - seen.len() - delivery.remaining(),
            "answers": answers,
            "appended_bytes": appended, "most_behind_schedule_seconds": lag,
            "reads": reads,
            "exports": "not imported: this workload measures watched files",
        }),
    };
    let path = results.write(&run.out)?;
    run.finish(external_index)?;
    Ok(path)
}

/// Waits until every dirty page on the machine is written to its device.
#[allow(unsafe_code)]
fn written_back() {
    // SAFETY: `sync` takes no arguments and touches no memory of this
    // process; on Linux it returns once the writeback has completed.
    unsafe { libc::sync() };
}
