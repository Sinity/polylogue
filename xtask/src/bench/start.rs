//! `bench start`: the daemon opening an existing archive, to its first
//! status answer and its first read. Each run reflinks the archive into the
//! run directory, so its files start with no cached pages, and starts the
//! daemon twice on that copy with no sources: the first start is cold, the
//! second warm. The daemon's own opening steps (`opening: STEP took N s`
//! in its log) are copied into the results.
use super::cold::{self, Run};
use super::daemon::{self, Client, Limits, Wrapper};
use super::results::{self, Figures, Results};
use serde_json::json;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    thread,
    time::{Duration, Instant},
};

#[derive(Debug, Clone, clap::Args)]
pub struct StartArgs {
    /// An archive directory, for example one kept by `bench cold
    /// --keep-archive`. It is copied, never opened in place.
    #[arg(long)]
    pub archive: PathBuf,
    #[arg(long)]
    pub binary: Option<PathBuf>,
    /// Where the run directory and results file go.
    #[arg(long)]
    pub out: PathBuf,
    #[arg(long)]
    pub memory_max: Option<String>,
    #[arg(long)]
    pub cpus: Option<String>,
}

pub fn run(
    args: &StartArgs,
    binary: &Path,
    wrapper: Wrapper,
    out: Option<&Path>,
) -> Result<PathBuf, String> {
    let out = std::path::absolute(out.unwrap_or(&args.out)).map_err(|e| e.to_string())?;
    if !args.archive.join("index.db").exists() {
        return Err(format!("{} holds no archive", args.archive.display()));
    }
    let id = super::run_id("start");
    let dir = out.join(&id);
    let home = dir.join("home");
    fs::create_dir_all(&home).map_err(|e| format!("{}: {e}", home.display()))?;
    let archive = dir.join("archive");
    let copied = Command::new("cp")
        .args(["-a", "--reflink=always"])
        .arg(&args.archive)
        .arg(&archive)
        .output()
        .map_err(|e| e.to_string())?;
    if !copied.status.success() {
        return Err(format!(
            "reflink copy of {} failed (--out must be on the archive's filesystem): {}",
            args.archive.display(),
            String::from_utf8_lossy(&copied.stderr).trim()
        ));
    }
    daemon::check_socket_path(&archive)?;
    let environment = daemon::environment(&dir, &home)?;
    let binary = std::path::absolute(binary).map_err(|e| e.to_string())?;
    let archive_bytes = cold::dir_size(&archive);
    let mut run = Run {
        log: dir.join("daemon.log"),
        client: Client {
            binary: binary.clone(),
            archive: archive.clone(),
            environment,
        },
        id,
        dir,
        out,
        home,
        archive,
        limits: Limits {
            memory_max: args.memory_max.clone(),
            cpus: args.cpus.clone(),
        },
        wrapper,
        segments: 0,
    };
    let mut figures = Figures::default();
    let mut detail = serde_json::Map::new();
    for phase in ["cold", "warm"] {
        let mark = daemon::log_length(&run.log);
        let segment = run.segments;
        let started = Instant::now();
        let unit = run.launch(&["--no-sources"])?;
        let (status, first_status) = run.wait_ready(&unit, started, Duration::from_secs(600))?;
        let first_read = loop {
            if run
                .client
                .request(&["sessions", "--page-size", "1", "--deadline", "5000"])
                .answered()
            {
                break started.elapsed().as_secs_f64();
            }
            if started.elapsed() > Duration::from_secs(600) {
                return Err("the daemon answered status but no read within 600 s".into());
            }
            thread::sleep(Duration::from_millis(50));
        };
        let accounting = unit.finish(
            status["pid"].as_u64().map(|p| p as u32),
            Duration::from_secs(300),
        );
        figures.work(format!("{phase}.cpu_seconds"), accounting.cpu_seconds);
        figures.work(
            format!("{phase}.instructions"),
            fs::read_to_string(run.dir.join(format!("perf-stat.csv-{segment}")))
                .ok()
                .and_then(|text| daemon::perf_instructions(&text)),
        );
        figures.work(
            format!("{phase}.read_bytes"),
            accounting.read_bytes.map(|b| b as f64),
        );
        figures.work(
            format!("{phase}.memory_peak_bytes"),
            accounting.memory_peak.map(|b| b as f64),
        );
        figures.time(format!("{phase}.first_status_seconds"), Some(first_status));
        figures.time(format!("{phase}.first_read_seconds"), Some(first_read));
        let steps = daemon::opening_steps(&daemon::log_after(&run.log, mark));
        for (step, seconds) in &steps {
            figures.time(format!("{phase}.opening.{step}"), Some(*seconds));
        }
        detail.insert(phase.into(), json!({"opening_steps": steps}));
    }
    let results = Results {
        workload: "start",
        run: run.id.clone(),
        binary: results::binary(&binary, true)?,
        sample: json!({"archive": args.archive, "archive_bytes": archive_bytes}),
        conditions: run.conditions(json!({})),
        outcome: "completed".into(),
        figures,
        detail: serde_json::Value::Object(detail),
    };
    let path = results.write(&run.out)?;
    run.clean(false);
    Ok(path)
}
