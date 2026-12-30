//! `bench profile`: a workload run once under a profiler. The profiler is
//! checked before anything runs, so a run that cannot be profiled writes
//! nothing. Under perf, each daemon's `perf.data-N` is folded after the
//! run into `perf.folded-N` (one line per distinct stack, outermost frame
//! first, led by the kind of thread that ran it, then its sample count),
//! and `perf-hot.json` gives each kind of thread its share of the samples
//! and its hottest frames. The daemon's threads are named for the stage
//! they run (`polylogue-parse-3` is a parse worker), so the kinds of thread
//! are its phases.
//!
//! With `--blocked`, perf also records every switch off a CPU
//! (`profile/blocked.rs`): `perf.blocked-N` holds the microseconds each
//! stack waited and `perf-blocked.json` each kind of thread's waits beside
//! its CPU samples. Heaptrack's recordings are folded into the allocations,
//! the heap at its peak and what was left at the end. Before either
//! records the workload, it must find what a small planted program does.
//! `bench profile-diff` (`profile/diff.rs`) compares two runs' stacks.

mod blocked;
pub mod diff;

use super::*;
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::process::Stdio;
use std::time::Duration;

/// Frames listed per kind of thread in `perf-hot.json`.
const HOTTEST: usize = 20;

/// Why `tool` cannot record here, or `None` when it can. `on_path` finds
/// a program; `paranoid` is `kernel.perf_event_paranoid` when readable.
pub fn unavailable(
    tool: ProfileTool,
    blocked: bool,
    on_path: impl Fn(&str) -> Option<PathBuf>,
    paranoid: Option<&str>,
) -> Option<String> {
    let (program, most_paranoid) = match tool {
        // A switch happens in the kernel, whose events need a lower level.
        ProfileTool::Perf if blocked => ("perf", 1),
        ProfileTool::Perf => ("perf", 2),
        ProfileTool::Samply => ("samply", 1),
        // Heaptrack intercepts the allocator and asks the kernel nothing.
        ProfileTool::Heaptrack => ("heaptrack", i32::MAX),
    };
    if blocked && tool != ProfileTool::Perf {
        return Some("--blocked needs --tool perf".into());
    }
    if on_path(program).is_none() {
        return Some(format!(
            "{program} is not on PATH; the development shell provides it (docs/development.md#profiling)"
        ));
    }
    let level = paranoid.and_then(|text| text.trim().parse::<i32>().ok());
    match level {
        Some(level) if level > most_paranoid => Some(format!(
            "kernel.perf_event_paranoid is {level}; {program} records a process it starts at {most_paranoid} or lower"
        )),
        _ => None,
    }
}

/// Runs `workload` once under `tool` and reports it, after refusing a
/// tool that cannot record.
pub fn run(
    tool: ProfileTool,
    blocked: bool,
    workload: &Workload,
    on_path: impl Fn(&str) -> Option<PathBuf>,
    paranoid: Option<&str>,
) -> Result<(), String> {
    if let Some(reason) = unavailable(tool, blocked, on_path, paranoid) {
        return Err(format!("cannot profile: {reason}"));
    }
    let wrapper = match tool {
        ProfileTool::Samply => unit::Wrapper::Samply,
        ProfileTool::Perf => unit::Wrapper::PerfRecord { blocked },
        ProfileTool::Heaptrack => unit::Wrapper::Heaptrack,
    };
    if tool == ProfileTool::Heaptrack
        && let Some(binary) = workload.binary()
        && own_allocator(binary)?
    {
        return Err(format!(
            "{} has its own allocator, which heaptrack does not see; build it with --no-default-features (docs/development.md#profiling)",
            binary.display()
        ));
    }
    if blocked || tool == ProfileTool::Heaptrack {
        check_recorder(&wrapper).map_err(|e| format!("the profiler fails its own check: {e}"))?;
    }
    let results = workload.run(None, Some(wrapper), None)?;
    report(&results)?;
    let dir = results.with_extension("");
    match tool {
        ProfileTool::Perf if blocked => print(&fold_blocked(&dir)?),
        ProfileTool::Perf => print(&fold_run(&dir)?),
        ProfileTool::Heaptrack => print(&fold_heap(&dir)?),
        ProfileTool::Samply => {}
    }
    Ok(())
}

/// Whether the program at `path` contains mimalloc, by its messages' prefix.
fn own_allocator(path: &Path) -> Result<bool, String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mark = b"mimalloc: ";
    Ok(bytes.windows(mark.len()).any(|part| part == mark))
}

/// How long one thread of [`planted`] sleeps in all.
const PLANTED_SLEEP: Duration = Duration::from_millis(500);
/// The blocks [`hold`] keeps, and the bytes of each.
const PLANTED_BLOCKS: (usize, usize) = (2_000, 1_000);

/// A program whose profile is known: one thread sleeps, one computes, and
/// the main thread holds memory meanwhile.
pub fn planted() {
    let held = hold();
    let named = |name: &str| std::thread::Builder::new().name(name.into());
    std::thread::scope(|scope| {
        named("polylogue-sleep")
            .spawn_scoped(scope, || {
                for _ in 0..5 {
                    std::thread::sleep(PLANTED_SLEEP / 5);
                }
            })
            .expect("a thread starts");
        named("polylogue-spin")
            .spawn_scoped(scope, || {
                let mut n = 1u64;
                for i in 0..2_000_000_000u64 {
                    // The clock is read rarely, and only of this thread.
                    if i % 1_000_000 == 0 && thread_cpu() > Duration::from_millis(300) {
                        break;
                    }
                    n = std::hint::black_box(n.wrapping_mul(31).wrapping_add(i));
                }
            })
            .expect("a thread starts");
    });
    drop(std::hint::black_box(held));
}

#[inline(never)]
fn hold() -> Vec<Vec<u8>> {
    let (blocks, bytes) = PLANTED_BLOCKS;
    (0..blocks)
        .map(|_| std::hint::black_box(vec![1; bytes]))
        .collect()
}

/// The CPU time of the calling thread.
#[allow(unsafe_code)]
fn thread_cpu() -> Duration {
    let mut time = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: the call writes one timespec, which outlives it.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut time) };
    Duration::new(time.tv_sec as u64, time.tv_nsec as u32)
}

/// Records the planted program as a daemon is recorded, and fails unless
/// the recording shows what it does.
fn check_recorder(wrapper: &unit::Wrapper) -> Result<(), String> {
    let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
    let mut command = wrapper.prefix(dir.path(), 0).into_iter();
    let recorder = command.next().ok_or("no recorder")?;
    let out = Command::new(recorder)
        .args(command)
        .arg(env::current_exe().map_err(|e| e.to_string())?)
        .args(["bench", "planted"])
        .output()
        .map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).trim().to_owned());
    }
    if *wrapper != unit::Wrapper::Heaptrack {
        return read_blocked(&dir.path().join("perf.data-0"))?.check_planted();
    }
    let report = fold_heap(dir.path())?;
    let (blocks, bytes) = PLANTED_BLOCKS;
    let held = |file: &str| -> Result<u64, String> {
        let text = fs::read_to_string(dir.path().join(file)).map_err(|e| e.to_string())?;
        let ours = text.lines().filter(|line| line.contains("::hold"));
        Ok(ours
            .filter_map(|line| line.rsplit_once(' ')?.1.parse::<u64>().ok())
            .sum())
    };
    let (calls, peak) = (held("heap.allocations-0")?, held("heap.peak-0")?);
    if calls < blocks as u64 || peak < (blocks * bytes) as u64 {
        return Err(format!(
            "{blocks} planted blocks of {bytes} bytes show as {calls} calls and {peak} bytes ({report})"
        ));
    }
    Ok(())
}

/// The files `PREFIX-N` of a run directory, by N.
fn segments(dir: &Path, prefix: &str) -> Result<Vec<(usize, PathBuf)>, String> {
    let mut found: Vec<(usize, PathBuf)> = fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            let rest = path.file_name()?.to_str()?.strip_prefix(prefix)?;
            // Heaptrack ends its files with their compression.
            let segment = rest.split('.').next()?.parse().ok()?;
            Some((segment, path))
        })
        .collect();
    found.sort();
    if found.is_empty() {
        return Err(format!("{} holds no {prefix}N", dir.display()));
    }
    Ok(found)
}

fn write_json(path: &Path, value: &Value) -> Result<(), String> {
    let text = serde_json::to_vec_pretty(value).map_err(|e| e.to_string())?;
    fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
}

fn read_blocked(data: &Path) -> Result<blocked::Recording, String> {
    let options = [
        "--ns",
        "--show-switch-events",
        "--show-lost-events",
        "-F",
        "comm,tid,time,event,ip,sym",
    ];
    script(data, &options, |lines| blocked::read(lines))?
}

/// Folds a run's recordings with switches: CPU samples as without them, and
/// the waits.
fn fold_blocked(dir: &Path) -> Result<Value, String> {
    let mut all = blocked::Recording::default();
    for (segment, data) in segments(dir, "perf.data-")? {
        let recording = read_blocked(&data)?;
        write_folded(&dir.join(format!("perf.folded-{segment}")), &recording.cpu)?;
        write_folded(
            &dir.join(format!("perf.blocked-{segment}")),
            &recording.blocked,
        )?;
        all.merge(recording);
    }
    write_json(&dir.join("perf-hot.json"), &hottest(&all.cpu, HOTTEST))?;
    let report = all.report();
    write_json(&dir.join("perf-blocked.json"), &report)?;
    Ok(report)
}

/// Folds a run's heaptrack recordings: `heap.allocations-N` counts calls,
/// `heap.peak-N` and `heap.leaked-N` bytes.
fn fold_heap(dir: &Path) -> Result<Value, String> {
    let mut totals = serde_json::Map::new();
    for (segment, data) in segments(dir, "heaptrack.data-")? {
        for cost in ["allocations", "peak", "leaked"] {
            let raw = tempfile::NamedTempFile::new().map_err(|e| e.to_string())?;
            let out = Command::new("heaptrack_print")
                .arg("-f")
                .arg(&data)
                .args(["--flamegraph-cost-type", cost, "-F"])
                .arg(raw.path())
                .stdin(Stdio::null())
                .output()
                .map_err(|e| format!("heaptrack_print: {e}"))?;
            if !out.status.success() {
                return Err(String::from_utf8_lossy(&out.stderr).trim().to_owned());
            }
            let text = fs::read_to_string(raw.path()).map_err(|e| e.to_string())?;
            let mut stacks = BTreeMap::new();
            for line in text.lines() {
                let (stack, count) = line
                    .rsplit_once(' ')
                    .and_then(|(stack, count)| Some((stack, count.parse::<u64>().ok()?)))
                    .ok_or_else(|| format!("heaptrack_print gave {line:?}"))?;
                // Heaptrack does not say which thread allocated.
                let stack = format!("process;{}", stack.trim_end_matches(';'));
                *stacks.entry(stack).or_insert(0) += count;
            }
            let total: u64 = stacks.values().sum();
            if cost == "allocations" && total == 0 {
                return Err(format!(
                    "{} counts no allocation; the program has its own allocator",
                    data.display()
                ));
            }
            write_folded(&dir.join(format!("heap.{cost}-{segment}")), &stacks)?;
            totals.insert(format!("{cost}-{segment}"), json!(total));
        }
    }
    Ok(Value::Object(totals))
}

/// Folds every `perf.data-N` in a run directory beside it and writes
/// `perf-hot.json`, which it returns.
fn fold_run(dir: &Path) -> Result<Value, String> {
    let recorded = segments(dir, "perf.data-")?;
    let mut all = BTreeMap::new();
    let mut folded_files = Vec::new();
    for (segment, data) in &recorded {
        let stacks = script(data, &["-F", "comm,tid,ip,sym"], |lines| fold(lines))?;
        let path = dir.join(format!("perf.folded-{segment}"));
        write_folded(&path, &stacks)?;
        folded_files.push(path);
        for (stack, count) in stacks {
            *all.entry(stack).or_insert(0) += count;
        }
    }
    let mut hot = hottest(&all, HOTTEST);
    hot["folded"] = json!(folded_files);
    let path = dir.join("perf-hot.json");
    write_json(&path, &hot)?;
    hot["path"] = json!(path);
    Ok(hot)
}

/// What `read` makes of one `perf.data`, from the lines `perf script` prints
/// with `options`, as it prints them.
fn script<T>(
    data: &Path,
    options: &[&str],
    read: impl FnOnce(&mut dyn Iterator<Item = String>) -> T,
) -> Result<T, String> {
    let mut child = Command::new("perf")
        .args(["script", "--no-inline"])
        .args(options)
        .arg("-i")
        .arg(data)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("perf script: {e}"))?;
    let stdout = child.stdout.take().expect("piped above");
    let stderr = child.stderr.take().expect("piped above");
    // Drained beside the output, so neither pipe fills while the other is read.
    let errors = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut BufReader::new(stderr), &mut bytes)?;
        Ok::<_, std::io::Error>(bytes)
    });
    let mut read_error = None;
    let mut lines = BufReader::new(stdout).lines().map_while(|line| match line {
        Ok(line) => Some(line),
        Err(error) => {
            read_error = Some(error);
            None
        }
    });
    let found = read(&mut lines);
    // A reader that stopped early must not leave perf waiting for it.
    lines.by_ref().for_each(drop);
    drop(lines);
    let status = child.wait().map_err(|e| e.to_string())?;
    let Ok(errors) = errors.join() else {
        return Err("perf stderr reader panicked".into());
    };
    let errors = errors.map_err(|error| format!("perf stderr: {error}"))?;
    if let Some(error) = read_error {
        return Err(format!("perf stdout: {error}"));
    }
    if !status.success() {
        return Err(format!(
            "perf script -i {} exited with {status}: {}",
            data.display(),
            String::from_utf8_lossy(&errors).trim()
        ));
    }
    Ok(found)
}

fn write_folded(path: &Path, stacks: &BTreeMap<String, u64>) -> Result<(), String> {
    let mut lines: Vec<(&String, &u64)> = stacks.iter().collect();
    lines.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    let file = fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = std::io::BufWriter::new(file);
    for (stack, count) in lines {
        writeln!(out, "{stack} {count}").map_err(|e| format!("{}: {e}", path.display()))?;
    }
    out.flush().map_err(|e| format!("{}: {e}", path.display()))
}

/// The kind of a daemon thread from its name as perf records it (the
/// kernel keeps 15 bytes): `polylogue-parse-3` and `polylogue-parse` are
/// `parse`, the main thread `polylogue` is `main`.
pub fn thread_kind(comm: &str) -> String {
    if comm == "polylogue" {
        return "main".into();
    }
    let name = comm.strip_prefix("polylogue-").unwrap_or(comm);
    let kind = name
        .rsplit_once('-')
        .filter(|(_, n)| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()))
        .map_or(name, |(kind, _)| kind);
    kind.to_owned()
}

/// The function a frame's line (`ADDRESS SYMBOL`) names.
fn symbol(line: &str) -> String {
    line.trim()
        .split_once(char::is_whitespace)
        .map(|(_, symbol)| symbol.trim())
        .filter(|symbol| !symbol.is_empty())
        .unwrap_or("[unknown]")
        .replace(';', ",")
}

/// Folds `perf script -F comm,tid,ip,sym` output: each sample is a line
/// `COMM TID` followed by its frames, innermost first, one per line
/// beginning with a tab (`ADDRESS SYMBOL`), and a blank line. Each sample
/// becomes `KIND;OUTERMOST;...;INNERMOST`, counted. A `;` inside a symbol
/// (`[u8; 4]`) is written as `,`.
pub fn fold(lines: impl IntoIterator<Item = String>) -> BTreeMap<String, u64> {
    let mut stacks = BTreeMap::new();
    let mut kind: Option<String> = None;
    let mut frames: Vec<String> = Vec::new();
    let mut finish = |kind: &mut Option<String>, frames: &mut Vec<String>| {
        if let Some(kind) = kind.take() {
            let mut stack = kind;
            for frame in frames.iter().rev() {
                stack.push(';');
                stack.push_str(frame);
            }
            *stacks.entry(stack).or_insert(0) += 1;
        }
        frames.clear();
    };
    for line in lines {
        if line.trim().is_empty() {
            finish(&mut kind, &mut frames);
        } else if line.starts_with('\t') {
            frames.push(symbol(&line));
        } else {
            finish(&mut kind, &mut frames);
            let header = line.trim();
            // The thread ID ends the header; the name may hold spaces.
            let comm = header
                .rsplit_once(char::is_whitespace)
                .map_or(header, |(comm, _)| comm.trim());
            kind = Some(thread_kind(comm));
        }
    }
    finish(&mut kind, &mut frames);
    stacks
}

/// Each kind of thread's samples, their share of all samples, and its
/// `top` hottest frames: by self samples (the innermost frame) and by
/// total samples (anywhere on the stack, once per sample).
pub fn hottest(stacks: &BTreeMap<String, u64>, top: usize) -> Value {
    json!({
        "samples": stacks.values().sum::<u64>(),
        "thread_kinds": ranked_kinds(stacks, top, "samples"),
    })
}

/// The kinds of thread in `stacks`, whose counts are in `unit`.
fn ranked_kinds(stacks: &BTreeMap<String, u64>, top: usize, unit: &str) -> Vec<Value> {
    #[derive(Default)]
    struct Kind {
        samples: u64,
        own: BTreeMap<String, u64>,
        total: BTreeMap<String, u64>,
    }
    let mut kinds: BTreeMap<&str, Kind> = BTreeMap::new();
    let mut all = 0;
    for (stack, count) in stacks {
        let mut parts = stack.split(';');
        let Some(name) = parts.next() else { continue };
        let frames: Vec<&str> = parts.collect();
        let kind = kinds.entry(name).or_default();
        kind.samples += count;
        all += count;
        if let Some(leaf) = frames.last() {
            *kind.own.entry((*leaf).to_owned()).or_insert(0) += count;
        }
        let mut seen = std::collections::BTreeSet::new();
        for frame in frames {
            if seen.insert(frame) {
                *kind.total.entry(frame.to_owned()).or_insert(0) += count;
            }
        }
    }
    let ranked = |frames: &BTreeMap<String, u64>, samples: u64| -> Vec<Value> {
        let mut frames: Vec<(&String, &u64)> = frames.iter().collect();
        frames.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
        frames
            .into_iter()
            .take(top)
            .map(|(frame, count)| {
                json!({"frame": frame, unit: count,
                       "share": *count as f64 / samples.max(1) as f64})
            })
            .collect()
    };
    let mut by_kind: Vec<(&str, &Kind)> = kinds.iter().map(|(n, k)| (*n, k)).collect();
    by_kind.sort_by(|a, b| b.1.samples.cmp(&a.1.samples).then(a.0.cmp(b.0)));
    by_kind
        .into_iter()
        .map(|(name, kind)| {
            json!({
                "kind": name,
                unit: kind.samples,
                "share": kind.samples as f64 / all.max(1) as f64,
                "self": ranked(&kind.own, kind.samples),
                "total": ranked(&kind.total, kind.samples),
            })
        })
        .collect()
}

/// Whole-device counters for devices charged to this unit. Differences in
/// read/write milliseconds divided by completed requests give host latency
/// over the sample interval. The unit's own bytes remain in io.stat.
pub(super) fn device_stats(io: &str, sys: &Path) -> BTreeMap<String, Value> {
    io.lines()
        .filter_map(|row| {
            let device = row.split_whitespace().next()?;
            let (major, minor) = device.split_once(':')?;
            let device = format!(
                "{}:{}",
                major.parse::<u32>().ok()?,
                minor.parse::<u32>().ok()?
            );
            // A device can disappear, or not be exposed in this namespace.
            let stats = fs::read_to_string(sys.join(&device).join("stat"))
                .ok()
                .and_then(|line| {
                    let fields = line
                        .split_whitespace()
                        .map(str::parse::<u64>)
                        .collect::<Result<Vec<_>, _>>()
                        .ok()?;
                    let [
                        reads,
                        _,
                        _,
                        read_ms,
                        writes,
                        _,
                        _,
                        write_ms,
                        _,
                        busy_ms,
                        weighted_ms,
                        ..,
                    ] = fields.as_slice()
                    else {
                        return None;
                    };
                    Some(json!({
                        "reads": reads, "read_ms": read_ms, "writes": writes,
                        "write_ms": write_ms, "busy_ms": busy_ms, "weighted_ms": weighted_ms
                    }))
                });
            Some((device, stats.unwrap_or(Value::Null)))
        })
        .collect()
}

pub(super) fn profile_process(
    status: &Value,
    dir: &Path,
    seconds: f64,
    segment: usize,
) -> Result<f64, String> {
    let pid = status["pid"].as_u64().ok_or("status without daemon pid")?;
    let root = PathBuf::from(format!("/proc/{pid}"));
    let stat = |name: &str| fs::read_to_string(root.join(name)).map_err(|e| format!("{name}: {e}"));
    let mut tasks = Vec::new();
    for task in fs::read_dir(root.join("task")).map_err(|e| e.to_string())? {
        let path = task.map_err(|e| e.to_string())?.path();
        let read = |name| fs::read_to_string(path.join(name));
        let sample = || -> std::io::Result<Value> {
            Ok(json!({"tid":path.file_name().and_then(|id|id.to_str()),
                "scheduler":read("schedstat")?.trim(),
                "wait_channel":read("wchan")?.trim(),
                "name":read("comm")?.trim()}))
        };
        match sample() {
            Ok(task) => tasks.push(task),
            // A worker can exit between listing the task and reading it.
            Err(error)
                if error.kind() == std::io::ErrorKind::NotFound
                    || error.raw_os_error() == Some(libc::ESRCH) =>
            {
                continue;
            }
            Err(error) => return Err(format!("{}: {error}", path.display())),
        }
    }
    if tasks.is_empty() {
        return Err("no scheduler samples".into());
    }
    let memory = stat("status")?;
    let peak = memory
        .lines()
        .find_map(|line| {
            line.strip_prefix("VmHWM:")?
                .split_whitespace()
                .next()?
                .parse::<f64>()
                .ok()
        })
        .ok_or("missing peak RSS")?
        * 1024.;
    let group = stat("cgroup")?;
    let group = group
        .lines()
        .find_map(|s| s.strip_prefix("0::/"))
        .ok_or("missing process cgroup")?;
    let cg = Path::new("/sys/fs/cgroup").join(group);
    let read_stat = |key: &str| fs::read_to_string(cg.join(key)).map_err(|e| format!("{key}: {e}"));
    let io = read_stat("io.stat")?;
    let devices = device_stats(&io, Path::new("/sys/dev/block"));
    let sample = json!({"seconds":seconds,"threads":tasks,"peak_rss":peak,
        "pid":pid,"segment":segment,"host_devices":devices,
        "unit_memory":read_stat("memory.stat")?,"unit_peak":read_stat("memory.peak")?,
        "unit_io":io,"unit_cpu":read_stat("cpu.stat")?,
        "memory":stat("smaps_rollup")?,"io":stat("io")?,"cpu":stat("stat")?});
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("resources.jsonl"))
        .map_err(|e| e.to_string())?;
    writeln!(file, "{sample}").map_err(|e| e.to_string())?;
    Ok(peak)
}
