//! Pair disposable copies of one lab cut. A timed window never qualifies a release.
use super::{cold, daemon, profile};
use serde_json::{Value, json};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::ExitCode,
    time::Instant,
};

#[derive(Debug, clap::Args)]
pub struct Pair {
    #[arg(long)]
    binary: Option<PathBuf>,
    /// Private report directory inside the lab.
    #[arg(long, default_value = "/tmp/reindex")]
    out: PathBuf,
    /// Deployed executable. Both builds see independent copies of the same cut.
    #[arg(long, default_value = "/run/current-system/sw/bin/polylogue")]
    deployed: PathBuf,
    /// Lab population root. A rehearsal must name the same archive it rebuilds.
    #[arg(long)]
    sample: Option<PathBuf>,
    /// Archive root on the lab snapshot.
    #[arg(long, default_value = "/lab/data/polylogue")]
    archive: PathBuf,
}
#[derive(Debug, clap::Args)]
pub struct Pulse {
    #[command(flatten)]
    pair: Pair,
}
#[derive(Debug, clap::Args)]
pub struct Lap {
    #[command(flatten)]
    pair: Pair,
    /// Smaller archive to rebuild through settlement.
    #[arg(long)]
    slice: PathBuf,
    #[arg(long)]
    initial: u64,
}
#[derive(Debug, clap::Args)]
pub struct Full {
    #[command(flatten)]
    pair: Pair,
    /// Independently counted visible messages on this cut.
    #[arg(long,value_parser=clap::value_parser!(u64).range(1..))]
    expected_messages: Option<u64>,
}

fn read(path: &Path) -> Result<Value, String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

fn profile_process(status: &Value, dir: &Path, seconds: f64) -> Result<f64, String> {
    let pid = status["pid"]
        .as_u64()
        .ok_or("heartbeat without daemon pid")?;
    let root = PathBuf::from(format!("/proc/{pid}"));
    let stat = |name: &str| fs::read_to_string(root.join(name)).map_err(|e| format!("{name}: {e}"));
    let mut tasks = Vec::new();
    for task in fs::read_dir(root.join("task")).map_err(|e| e.to_string())? {
        let path = task.map_err(|e| e.to_string())?.path();
        let Ok(sched) = fs::read_to_string(path.join("schedstat")) else {
            continue;
        };
        tasks.push(json!({"tid":path.file_name(),"scheduler":sched.trim(),
            "wait_channel":fs::read_to_string(path.join("wchan")).ok(),
            "name":fs::read_to_string(path.join("comm")).ok()}));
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
        .ok_or("missing lab cgroup")?;
    let cg = Path::new("/sys/fs/cgroup").join(group);
    let read_stat = |key: &str| fs::read_to_string(cg.join(key)).map_err(|e| format!("{key}: {e}"));
    let sample = json!({"seconds":seconds,"threads":tasks,"peak_rss":peak,
        "lab_memory":read_stat("memory.stat")?,"lab_peak":read_stat("memory.peak")?,
        "lab_io":read_stat("io.stat")?,"lab_cpu":read_stat("cpu.stat")?,
        "memory":stat("smaps_rollup")?,"io":stat("io")?,"cpu":stat("stat")?});
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("resources.jsonl"))
        .map_err(|e| e.to_string())?;
    writeln!(file, "{sample}").map_err(|e| e.to_string())?;
    Ok(peak)
}

fn writer_cost(status: &Value) -> Option<String> {
    fn rows(v: &Value) -> impl Iterator<Item = &Value> {
        v.as_array().into_iter().flatten()
    }
    let mut check = 0_f64;
    let mut lock = None;
    for row in rows(&status["slow_statements"])
        .chain(rows(&status["threads"]).flat_map(|t| rows(&t["statements"])))
    {
        if row["connection"] != "writer" {
            continue;
        }
        let Some(sql) = row["sql"].as_str() else {
            continue;
        };
        let sql = sql.to_ascii_lowercase();
        let time = row["seconds"].as_f64().unwrap_or_default();
        // SQLite traces both the table-valued SELECT and its inner PRAGMA.
        // The same scan can also appear in both status sections.
        if sql.contains("pragma_foreign_key_check") || sql.trim() == "pragma foreign_key_check" {
            check = check.max(time);
        }
        if sql.contains("update main.meta set value = value") {
            lock = Some(lock.unwrap_or(0.) + time);
        }
    }
    let lock = lock.map_or_else(|| "unobserved".into(), |s| format!("{s:.2}s"));
    (check >= 1.)
        .then(|| format!("whole-index foreign_key_check {check:.2}s, writer lock wait {lock}"))
}

#[derive(Debug)]
struct Run {
    rate: f64,
    messages: u64,
    seconds: f64,
    peak: f64,
    ledger: Option<Value>,
    dir: PathBuf,
}
#[derive(Clone, Copy)]
enum Work {
    Fresh,
    Upgrade,
}
struct Window<'a> {
    archive: &'a Path,
    work: Work,
    initial: u64,
    window: Option<u64>,
    limit: u64,
    profile: bool,
}
impl Pair {
    fn run(&self, w: &Window<'_>, base: Option<&Run>) -> Result<Run, String> {
        if self
            .sample
            .as_ref()
            .is_some_and(|sample| sample != &self.archive)
        {
            return Err("lab sample and archive must name the same root".into());
        }
        let candidate = base.is_some();
        let binary = if candidate {
            self.binary.as_ref().ok_or("supply --binary in a lab")?
        } else {
            &self.deployed
        };
        let cold = cold::ColdArgs {
            sample: w.archive.to_owned(),
            population: false,
            binary: Some(binary.clone()),
            out: Some(self.out.clone()),
            index_root: None,
            memory_max: None,
            cpus: None,
            priority: daemon::Priority::default(),
            poll_seconds: 2,
            reads_per_minute: if w.limit >= 90 { 12 } else { 0 },
            timeout_seconds: w.limit,
            keep_archive: w.profile && candidate,
        };
        let fresh = cold::ReindexArgs {
            archive: w.archive.into(),
            index: vec!["index".into(), "index.db*".into(), "search-*".into()],
            in_place: false,
            at: vec![],
            cold: cold.clone(),
        };
        let upgrade = cold::ReparseArgs {
            archive: w.archive.into(),
            origins: vec![],
            upgrade: true,
            in_place: false,
            cold: cold.clone(),
        };
        let start = match w.work {
            Work::Fresh => cold::Start::StoredRecord(&fresh),
            Work::Upgrade => cold::Start::ParsedAgain(&upgrade),
        };
        let profiling = candidate && w.profile;
        let wrapper = if profiling {
            daemon::Wrapper::PerfRecord
        } else {
            daemon::Wrapper::Plain
        };

        let mut last = 0;
        let mut peak = 0f64;
        let mut check = None;
        let mut monitor = |o: &cold::Observation, dir: &Path| {
            let status = o.status.as_ref().ok_or("missing status")?;
            peak = peak.max(profile_process(status, dir, o.seconds)?);
            let Some(visible) = status["store"]["messages"].as_u64() else {
                return if status["caught_up"] == true {
                    Err("settled without message count".into())
                } else {
                    Ok(false)
                };
            };
            last = match w.work {
                Work::Fresh => visible,
                Work::Upgrade => visible.saturating_sub(w.initial),
            };
            if let Some(reason) = writer_cost(status) {
                if candidate {
                    return Err(reason);
                }
                check = Some(reason);
            }
            if let Some(before) = base
                && o.seconds >= 10.
                && (last as f64) * 3. < before.rate * o.seconds
            {
                return Err(format!(
                    "rate below one third of deployed {:.1} messages/s",
                    before.rate
                ));
            }
            Ok(w.window.is_some_and(|s| o.seconds >= s as f64))
        };
        let result =
            cold::run_monitored(&cold, &[], start, binary, wrapper, None, Some(&mut monitor))?;
        let report = read(&result)?;
        if w.window.is_none() {
            let status = &report["detail"]["final_status"];
            for field in ["composition_pending", "search_pending", "summaries_pending"] {
                if status["store"][field] != 0 {
                    return Err(format!("unsettled or unknown {field}"));
                }
            }
        }
        let dir = result.with_extension("");
        let number = |key: &str| {
            report["figures"][key]["value"]
                .as_f64()
                .ok_or_else(|| format!("missing {key}"))
        };
        let seconds = number("elapsed_seconds")?;

        if let Some(reason) = check {
            eprintln!("deployed: {reason}");
        }
        if profiling {
            profile::fold_run(&dir)?;
        }
        let ledger = dir.join("writer.json");
        let ledger = if ledger.exists() {
            Some(read(&ledger)?)
        } else {
            None
        };
        if let Some(ledger) = &ledger {
            for row in ledger["statements"]
                .as_array()
                .into_iter()
                .flatten()
                .take(5)
            {
                eprintln!(
                    "writer steps={} elapsed_us={} sql={}",
                    row["vm_steps"], row["elapsed_us"], row["sql"]
                );
            }
        }
        if candidate && ledger.is_none() {
            return Err("missing candidate writer ledger".into());
        }
        if last == 0 || seconds <= 0. {
            return Err(format!("no measured message progress in {}", dir.display()));
        }
        if w.window.is_none() && report["outcome"] != "completed" {
            return Err("incomplete rebuild".into());
        }
        Ok(Run {
            rate: last as f64 / seconds,
            messages: last,
            seconds,
            peak,
            ledger,
            dir,
        })
    }
}

fn compare(base: &Run, current: &Run) -> Result<(), String> {
    if current.rate < 0.5 * base.rate {
        return Err(format!(
            "candidate {:.1} below half deployed {:.1} messages/s",
            current.rate, base.rate
        ));
    }
    let Some(after) = &current.ledger else {
        return Err("missing statement census".into());
    };
    if after["vm_steps"].as_u64().unwrap_or_default() == 0 {
        return Err("no writer steps recorded".into());
    }
    let Some(before) = &base.ledger else {
        eprintln!("deployed build lacks ledger; statement ratios unavailable");
        return Ok(());
    };
    let plans = |ledger: &Value| {
        ledger["statements"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|s| (s["sql"].to_string(), s["plan"].clone()))
            .collect::<std::collections::BTreeMap<_, _>>()
    };
    let old = plans(before);
    let new = plans(after);
    let changed = old
        .keys()
        .chain(new.keys())
        .filter(|k| old.get(*k) != new.get(*k))
        .collect::<std::collections::BTreeSet<_>>();
    fs::write(
        current.dir.join("changed-plans.json"),
        json!(changed).to_string(),
    )
    .map_err(|e| e.to_string())?;
    for field in ["vm_steps", "full_scan_steps", "busy_retries"] {
        let per_message = |ledger: &Value, n: u64| {
            ledger[field]
                .as_f64()
                .map(|v| v / n as f64)
                .ok_or_else(|| format!("missing {field}"))
        };
        let a = per_message(before, base.messages)?;
        let b = per_message(after, current.messages)?;
        if b > 1.5 * a {
            return Err(format!("{field} per message {b:.3} exceeds 1.5 × {a:.3}"));
        }
    }
    Ok(())
}

fn paired(pair: &Pair, window: Window<'_>) -> Result<Run, String> {
    let base = pair.run(
        &Window {
            window: if window.profile {
                Some(30)
            } else {
                window.window
            },
            limit: if window.profile { 60 } else { window.limit },
            profile: false,
            ..window
        },
        None,
    )?;
    let candidate = pair.run(&window, Some(&base))?;
    eprintln!(
        "deployed {:.1}s {:.1} msg/s peak {:.0} MiB, candidate {:.1}s {:.1} msg/s peak {:.0} MiB, reports {} {}",
        base.seconds,
        base.rate,
        base.peak / 1048576.,
        candidate.seconds,
        candidate.rate,
        candidate.peak / 1048576.,
        base.dir.display(),
        candidate.dir.display()
    );
    if window.window.is_none() && !window.profile && base.messages != candidate.messages {
        return Err("slice populations differ".into());
    }
    compare(&base, &candidate)?;
    Ok(candidate)
}

fn verdict(name: &str, run: impl FnOnce() -> Result<Run, String>) -> ExitCode {
    let started = Instant::now();
    let result = run();
    let duration = started.elapsed().as_secs_f64();
    match result {
        Ok(r) => {
            println!(
                "VERDICT {name} PASS {duration:.1}s candidate {:.1} msg/s peak {:.0} MiB {}",
                r.rate,
                r.peak / 1048576.,
                r.dir.display()
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!(
                "VERDICT {name} FAIL {duration:.1}s {}",
                e.replace('\n', " ")
            );
            ExitCode::FAILURE
        }
    }
}
pub fn pulse(a: Pulse) -> ExitCode {
    verdict("pulse", || {
        let pair = &a.pair;
        // A fresh index can be too small to expose a scan in the first
        // seconds. Resume the actual lab cut before timing fresh copies.
        let binary = pair.binary.as_deref().ok_or("missing --binary")?;
        let resumed = resume(pair, binary, 15)?;
        if let Some(reason) = writer_cost(&resumed) {
            return Err(reason);
        }
        let fresh = paired(
            pair,
            Window {
                archive: &pair.archive,
                work: Work::Fresh,
                initial: 0,
                window: Some(20),
                limit: 30,
                profile: false,
            },
        )?;
        scale::run(pair)?;
        Ok(fresh)
    })
}
pub fn lap(a: Lap) -> ExitCode {
    verdict("lap", || {
        let slice = paired(
            &a.pair,
            Window {
                archive: &a.slice,
                work: Work::Fresh,
                initial: 0,
                window: None,
                limit: 600,
                profile: false,
            },
        )?;
        paired(
            &a.pair,
            Window {
                archive: &a.pair.archive,
                work: Work::Upgrade,
                initial: a.initial,
                window: Some(60),
                limit: 90,
                profile: false,
            },
        )?;
        Ok(slice)
    })
}
/// With no prebuilt candidate, the nightly caller starts outside the lab.
fn nightly(a: &Full) -> Result<ExitCode, String> {
    let binary = crate::development::release_binary(&super::checkout()?)?;
    let mut cmd = std::process::Command::new("labd");
    cmd.args(["run", "polylogue", "--"])
        .arg(std::env::current_exe().map_err(|e| e.to_string())?)
        .args(["bench", "full", "--binary"])
        .arg(binary)
        .arg("--deployed")
        .arg(&a.pair.deployed)
        .arg("--archive")
        .arg(&a.pair.archive)
        .arg("--out")
        .arg(&a.pair.out);
    if let Some(sample) = &a.pair.sample {
        cmd.arg("--sample").arg(sample);
    }
    if let Some(n) = a.expected_messages {
        cmd.arg("--expected-messages").arg(n.to_string());
    }
    let status = cmd.status().map_err(|e| format!("labd: {e}"))?;
    Ok(if status.success() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

/// A nightly cut has no operator-supplied count. Let the deployed daemon
/// settle the existing index on a separate copy of the same frozen archive.
fn reference(pair: &Pair) -> Result<u64, String> {
    let status = resume(pair, &pair.deployed, 120)?;
    if status["caught_up"] != true {
        return Err("deployed reference has not settled, supply an independent count".into());
    }
    status["store"]["messages"]
        .as_u64()
        .filter(|n| *n > 0)
        .ok_or_else(|| "missing reference count".into())
}

fn resume(pair: &Pair, binary: &Path, seconds: u64) -> Result<Value, String> {
    let root = tempfile::tempdir().map_err(|e| e.to_string())?;
    let dir = root.path();
    let archive = dir.join("archive");
    cold::copy_archive(&pair.archive, &archive, None)?;
    let mut environment = daemon::environment(dir, &dir.join("home"), &dir.join("state"))?;
    let _runtime = daemon::short_runtime(&mut environment)?;
    let client = daemon::Client {
        binary: binary.into(),
        archive,
        environment,
    };
    let server = daemon::Served::start(
        &client,
        &["--no-sources"],
        &dir.join("reference.log"),
        std::time::Duration::from_secs(60),
    )?;
    let status = client.wait_status(std::time::Duration::from_secs(seconds), None)?;
    server.stop()?;
    Ok(status)
}

pub fn full(a: Full) -> ExitCode {
    if a.pair.binary.is_none() {
        return nightly(&a).unwrap_or_else(|e| {
            eprintln!("VERDICT full FAIL {e}");
            ExitCode::FAILURE
        });
    }
    verdict("full", || {
        let expected = match a.expected_messages {
            Some(n) => n,
            None => reference(&a.pair)?,
        };
        let result = paired(
            &a.pair,
            Window {
                archive: &a.pair.archive,
                work: Work::Fresh,
                initial: 0,
                window: None,
                limit: 3600,
                profile: true,
            },
        )?;
        if result.messages != expected {
            return Err(format!(
                "expected {} visible messages, saw {}",
                expected, result.messages
            ));
        }
        Ok(result)
    })
}

mod scale;
#[cfg(test)]
mod tests;
