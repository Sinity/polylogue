//! `bench profile`: a workload run once under a profiler. The profiler is
//! checked before anything runs, so a run that cannot be profiled writes
//! nothing. Under perf, each daemon's `perf.data-N` is folded after the
//! run into `perf.folded-N` (one line per distinct stack, outermost frame
//! first, led by the kind of thread that ran it, then its sample count),
//! and `perf-hot.json` gives each kind of thread its share of the samples
//! and its hottest frames. The daemon's threads are named for the stage
//! they run (`polylogue-parse-3` is a parse worker), so the kinds of thread
//! are its phases.

use super::*;
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::process::Stdio;

/// Frames listed per kind of thread in `perf-hot.json`.
const HOTTEST: usize = 20;

/// Why `tool` cannot record here, or `None` when it can. `on_path` finds
/// a program; `paranoid` is `kernel.perf_event_paranoid` when readable.
pub fn unavailable(
    tool: ProfileTool,
    on_path: impl Fn(&str) -> Option<PathBuf>,
    paranoid: Option<&str>,
) -> Option<String> {
    let (program, most_paranoid) = match tool {
        ProfileTool::Perf => ("perf", 2),
        ProfileTool::Samply => ("samply", 1),
    };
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
    workload: &Workload,
    on_path: impl Fn(&str) -> Option<PathBuf>,
    paranoid: Option<&str>,
) -> Result<(), String> {
    if let Some(reason) = unavailable(tool, on_path, paranoid) {
        return Err(format!("cannot profile: {reason}"));
    }
    let wrapper = match tool {
        ProfileTool::Samply => daemon::Wrapper::Samply,
        ProfileTool::Perf => daemon::Wrapper::PerfRecord,
    };
    let results = workload.run(None, Some(wrapper), None)?;
    report(&results)?;
    if tool == ProfileTool::Perf {
        let hot = fold_run(&results.with_extension(""))?;
        print(&hot);
    }
    Ok(())
}

/// Folds every `perf.data-N` in a run directory beside it and writes
/// `perf-hot.json`, which it returns.
fn fold_run(dir: &Path) -> Result<Value, String> {
    let mut recorded: Vec<(usize, PathBuf)> = fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            let segment = path
                .file_name()?
                .to_str()?
                .strip_prefix("perf.data-")?
                .parse()
                .ok()?;
            Some((segment, path))
        })
        .collect();
    recorded.sort();
    if recorded.is_empty() {
        return Err(format!("{} holds no perf.data-N", dir.display()));
    }
    let mut all = BTreeMap::new();
    let mut folded_files = Vec::new();
    for (segment, data) in &recorded {
        let stacks = script(data)?;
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
    fs::write(
        &path,
        serde_json::to_vec_pretty(&hot).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("{}: {e}", path.display()))?;
    hot["path"] = json!(path);
    Ok(hot)
}

/// The folded stacks of one `perf.data`, read from `perf script` as it
/// prints them.
fn script(data: &Path) -> Result<BTreeMap<String, u64>, String> {
    let mut child = Command::new("perf")
        .args(["script", "--no-inline", "-F", "comm,tid,ip,sym", "-i"])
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
    let stacks = fold(BufReader::new(stdout).lines().map_while(|line| match line {
        Ok(line) => Some(line),
        Err(error) => {
            read_error = Some(error);
            None
        }
    }));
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
    Ok(stacks)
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
            let frame = line.trim();
            let symbol = frame
                .split_once(char::is_whitespace)
                .map(|(_, symbol)| symbol.trim())
                .filter(|symbol| !symbol.is_empty())
                .unwrap_or("[unknown]");
            frames.push(symbol.replace(';', ","));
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
                json!({"frame": frame, "samples": count,
                       "share": *count as f64 / samples.max(1) as f64})
            })
            .collect()
    };
    let mut by_kind: Vec<(&str, &Kind)> = kinds.iter().map(|(n, k)| (*n, k)).collect();
    by_kind.sort_by(|a, b| b.1.samples.cmp(&a.1.samples).then(a.0.cmp(b.0)));
    json!({
        "samples": all,
        "thread_kinds": by_kind.into_iter().map(|(name, kind)| json!({
            "kind": name,
            "samples": kind.samples,
            "share": kind.samples as f64 / all.max(1) as f64,
            "self": ranked(&kind.own, kind.samples),
            "total": ranked(&kind.total, kind.samples),
        })).collect::<Vec<_>>(),
    })
}

pub(super) fn profile_process(status: &Value, dir: &Path, seconds: f64) -> Result<f64, String> {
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
    let sample = json!({"seconds":seconds,"threads":tasks,"peak_rss":peak,
        "unit_memory":read_stat("memory.stat")?,"unit_peak":read_stat("memory.peak")?,
        "unit_io":read_stat("io.stat")?,"unit_cpu":read_stat("cpu.stat")?,
        "memory":stat("smaps_rollup")?,"io":stat("io")?,"cpu":stat("stat")?});
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("resources.jsonl"))
        .map_err(|e| e.to_string())?;
    writeln!(file, "{sample}").map_err(|e| e.to_string())?;
    Ok(peak)
}
