//! `bench trace` records how live files grow; `bench appends` replays that
//! record against a converged sample and times each write until the daemon
//! has read it.
//!
//! A trace holds sizes and times only, never content: one JSON line per
//! change of a file under a home, `{"t": seconds, "path": PATH_UNDER_HOME,
//! "from": OLD_SIZE, "to": NEW_SIZE, "replaced": BOOL}`. Replay takes the
//! bytes from the sample's own copy of each file, so a traced file must be
//! in the sample (`bench sample --trace`) and at least as long as the trace
//! made it. Each traced file starts cut to its size when the trace began;
//! the daemon converges on that, then the changes are applied at their
//! recorded times (divided by `--speed`). A write counts as read at the
//! first status poll after it that shows the daemon caught up at a later
//! index position than it had before the write.
use super::cold::{self, Run};
use super::daemon::{Accounting, Limits, Wrapper};
use super::results::{self, Figures, Results};
use super::sample::Sample;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    io::{Read, Seek, SeekFrom, Write},
    os::unix::fs::MetadataExt,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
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
    #[arg(long, default_value_t = 250)]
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
    pub priority: super::daemon::Priority,
    /// How long the daemon may take to converge before the replay.
    #[arg(long, default_value_t = 86_400)]
    pub timeout_seconds: u64,
    #[arg(long)]
    pub keep_archive: bool,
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

/// The daemon's index position and change count, which grow as it commits.
pub type Marker = (u64, u64);

pub fn marker(status: &Value) -> Marker {
    (
        {
            // A number, or per stream (`inputs`, `authored`, `queries`).
            let position = &status["index"]["installed"]["position"];
            position
                .as_u64()
                .or_else(|| position["inputs"].as_u64())
                .unwrap_or(0)
        },
        status["changes"].as_u64().unwrap_or(0),
    )
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Poll {
    pub seconds: f64,
    pub marker: Marker,
    pub caught_up: bool,
}

/// For each write (when, and the marker before it), the seconds until a
/// poll showed the daemon caught up past that marker.
pub fn readable_after(writes: &[(f64, Marker)], polls: &[Poll]) -> Vec<Option<f64>> {
    writes
        .iter()
        .map(|(written, before)| {
            polls
                .iter()
                .find(|p| {
                    p.seconds > *written
                        && p.caught_up
                        && (p.marker.0 > before.0 || p.marker.1 > before.1)
                })
                .map(|p| p.seconds - written)
        })
        .collect()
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
        memory_max: args.memory_max.clone(),
        cpus: args.cpus.clone(),
        priority: args.priority.clone(),
        read_only: Vec::new(),
    };
    let mut run = Run::prepare(
        "appends",
        Some(&sample),
        false,
        &out,
        binary,
        limits,
        wrapper,
    )?;
    let external_index = args
        .index_root
        .as_ref()
        .map(|root| cold::place_index(&run.archive, root, &run.id))
        .transpose()?;
    for (path, size) in &plan.start_sizes {
        let file = run.home.join(path);
        fs::OpenOptions::new()
            .write(true)
            .open(&file)
            .and_then(|f| f.set_len(*size))
            .map_err(|e| format!("{}: {e}", file.display()))?;
    }
    let binary_json = results::binary(&run.client.binary, true)?;
    let started = Instant::now();
    let unit = run.launch(&[])?;
    let (first, _) = run.wait_ready(&unit, started, Duration::from_secs(600))?;
    let pid = first["pid"].as_u64().map(|p| p as u32);
    let mut settled = 0;
    let mut walked = false;
    let (converged_seconds, before_append) = loop {
        thread::sleep(Duration::from_secs(2));
        let status = run.client.status();
        if let Some(status) = &status {
            walked |= cold::walked([status]);
        }
        settled = if status
            .as_ref()
            .is_some_and(|status| cold::Judged { status, walked }.converged())
        {
            settled + 1
        } else {
            0
        };
        if settled >= 2
            && let Some(status) = status
        {
            break (started.elapsed().as_secs_f64(), status);
        }
        if !unit.running() || started.elapsed().as_secs() > args.timeout_seconds {
            unit.finish(pid, Duration::from_secs(60));
            return Err("the daemon did not converge on the sample before the replay".into());
        }
    };
    // The load's dirty pages are written back before the counters are
    // read: a page the load dirtied and the kernel writes during the replay
    // would be counted as an append's I/O.
    written_back();
    let before: Accounting = unit.accounting();
    let initial_marker = marker(&before_append);
    let stop = Arc::new(AtomicBool::new(false));
    let polls = Arc::new(Mutex::new(Vec::<Poll>::new()));
    let poller = {
        let (client, stop, polls) = (run.client.clone(), stop.clone(), polls.clone());
        let interval = Duration::from_millis(args.poll_milliseconds);
        thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                if let Some(status) = client.status() {
                    let poll = Poll {
                        seconds: started.elapsed().as_secs_f64(),
                        marker: marker(&status),
                        caught_up: status["caught_up"] == true,
                    };
                    polls.lock().expect("polls").push(poll);
                }
                thread::sleep(interval);
            }
        })
    };
    let replay_started = Instant::now();
    let mut writes = Vec::new();
    let mut appended = 0u64;
    let mut lag: f64 = 0.0;
    for event in &plan.events {
        let due = Duration::from_secs_f64(event.t / args.speed);
        if let Some(wait) = due.checked_sub(replay_started.elapsed()) {
            thread::sleep(wait);
        }
        lag = lag.max(replay_started.elapsed().as_secs_f64() - due.as_secs_f64());
        let last = polls
            .lock()
            .expect("polls")
            .last()
            .map_or(initial_marker, |p| p.marker);
        let written = started.elapsed().as_secs_f64();
        appended += apply(
            &sample.dir.join("home").join(&event.path),
            &run.home.join(&event.path),
            event,
        )?;
        writes.push((written, last));
    }
    let replay_seconds = replay_started.elapsed().as_secs_f64();
    let waited = Instant::now();
    while waited.elapsed() < Duration::from_secs(120)
        && readable_after(&writes, &polls.lock().expect("polls"))
            .iter()
            .any(Option::is_none)
    {
        thread::sleep(Duration::from_millis(args.poll_milliseconds));
    }
    // What the replay dirtied is written back too, so it is counted here.
    written_back();
    let during = unit.accounting().since(before);
    stop.store(true, Ordering::Relaxed);
    let _ = poller.join();
    let after_append = run.client.status().unwrap_or_default();
    unit.finish(pid, Duration::from_secs(600));
    let delays = readable_after(&writes, &polls.lock().expect("polls"));
    let seen: Vec<f64> = delays.iter().flatten().copied().collect();
    let mut figures = Figures::default();
    let per_appended = |bytes: Option<u64>| bytes.map(|b| b as f64 / appended.max(1) as f64);
    figures.work("cpu_seconds", during.cpu_seconds);
    figures.work("read_bytes", during.read_bytes.map(|b| b as f64));
    figures.work("written_bytes", during.written_bytes.map(|b| b as f64));
    figures.work("read_per_appended_byte", per_appended(during.read_bytes));
    figures.work(
        "written_per_appended_byte",
        per_appended(during.written_bytes),
    );
    figures.work("memory_peak_bytes", during.memory_peak.map(|b| b as f64));
    figures.work(
        "messages_before",
        before_append["store"]["messages"].as_f64(),
    );
    figures.work("messages_after", after_append["store"]["messages"].as_f64());
    let counters_before: BTreeMap<_, _> = cold::product_counters(&before_append["since_start"])
        .into_iter()
        .collect();
    for (name, value) in cold::product_counters(&after_append["since_start"]) {
        let before = counters_before.get(&name).copied().unwrap_or_default();
        if value >= before {
            figures.work(format!("product.{name}"), Some(value - before));
        }
    }
    let (p50, p95, max) = results::percentiles(&seen)
        .map_or((None, None, None), |(a, b, c)| (Some(a), Some(b), Some(c)));
    figures.time("append_to_readable.p50_seconds", p50);
    figures.time("append_to_readable.p95_seconds", p95);
    figures.time("append_to_readable.max_seconds", max);
    figures.time("initial_converged_seconds", Some(converged_seconds));
    figures.time("wall_seconds", Some(replay_seconds));
    let results = Results {
        workload: "appends",
        run: run.id.clone(),
        binary: binary_json,
        sample: sample.to_json(),
        conditions: run.conditions(json!({
            "trace_blake3": devkit::bench::hash_file(&args.trace).map_err(|e| e.to_string())?,
            "speed": args.speed, "poll_milliseconds": args.poll_milliseconds,
            "index_root": args.index_root,
        })),
        outcome: if seen.len() == delays.len() {
            "completed"
        } else {
            "timeout"
        }
        .into(),
        // Not measured for this workload yet: its times count as under load.
        quiet: None,
        figures,
        detail: json!({
            "run_directory": run.dir, "changes_replayed": plan.events.len(),
            "changes_left_out": plan.left_out, "never_read": delays.len() - seen.len(),
            "appended_bytes": appended, "most_behind_schedule_seconds": lag,
            "exports": "not imported: this workload measures watched files",
        }),
    };
    let path = results.write(&run.out)?;
    if args.keep_archive {
        run.keep_archive(external_index);
    }
    Ok(path)
}

/// Waits until every dirty page on the machine is written to its device.
#[allow(unsafe_code)]
fn written_back() {
    // SAFETY: `sync` takes no arguments and touches no memory of this
    // process; on Linux it returns once the writeback has completed.
    unsafe { libc::sync() };
}
