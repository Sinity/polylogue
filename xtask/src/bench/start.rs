//! `bench start`: the daemon opening an existing archive, to its first
//! status answer and its first read. Each run reflinks the archive into the
//! run directory, so its files start with no cached pages, and starts the
//! daemon twice on that copy with no sources: the first start is cold, the
//! second warm. The daemon's own opening steps (`opening: STEP took N s`
//! in its log) are copied into the results.
use super::cold::{self, Run};
use super::results::{self, Figures, Results};
use super::unit::{self, Limits, Wrapper};
use serde_json::json;
use std::{
    fs,
    path::{Path, PathBuf},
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
    /// Where the results and requested profiles go.
    #[arg(long)]
    pub out: PathBuf,
    /// Place the private copy of the index below this existing directory.
    #[arg(long)]
    pub index_root: Option<PathBuf>,
    #[arg(long)]
    pub memory_max: Option<String>,
    #[arg(long)]
    pub cpus: Option<String>,
    #[command(flatten)]
    pub priority: super::unit::Priority,
}

pub fn run(
    args: &StartArgs,
    binary: &Path,
    wrapper: Wrapper,
    out: Option<&Path>,
) -> Result<PathBuf, String> {
    if !args.archive.join("index/index.db").exists() {
        return Err(format!("{} holds no archive", args.archive.display()));
    }
    let limits = Limits {
        inherited: false,
        memory_max: args.memory_max.clone(),
        cpus: args.cpus.clone(),
        priority: args.priority.clone(),
    };
    let mut run = Run::prepare(
        "start",
        None,
        false,
        false,
        out.unwrap_or(&args.out),
        binary,
        limits,
        wrapper,
    )?;
    let external_index = cold::copy_archive(
        &args.archive,
        &run.archive,
        args.index_root
            .as_deref()
            .map(|root| (root, run.id.as_str())),
    )?;
    let archive_bytes: u64 = cold::entry_sizes(&run.archive).values().sum();
    let mut figures = Figures::default();
    let mut detail = serde_json::Map::new();
    for phase in ["cold", "warm"] {
        let segment = run.segments;
        let started = Instant::now();
        let unit = run.launch(&["--no-sources"])?;
        let mark = unit.log_start;
        let (status, first_status) = run.wait_ready(&unit, started, Duration::from_secs(600))?;
        let first_read = loop {
            if run
                .client
                .request(&["sessions", "--page-size", "1", "--deadline", "5000"])
                .answered()
            {
                break started.elapsed().as_secs_f64();
            }
            if !unit.running() {
                return Err(format!(
                    "the daemon exited before its first read: {}",
                    unit::log_after(&run.log, 0)
                ));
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
                .and_then(|text| unit::perf_instructions(&text)),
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
        let steps = unit::opening_stages(&unit::log_after(&run.log, mark));
        for (step, seconds) in &steps {
            figures.time(format!("{phase}.opening.{step}"), Some(*seconds));
        }
        detail.insert(phase.into(), json!({"opening_steps": steps}));
    }
    let results = Results {
        workload: "start",
        run: run.id.clone(),
        binary: results::binary(&run.client.binary, true)?,
        sample: json!({"archive": args.archive, "archive_bytes": archive_bytes}),
        conditions: run.conditions(json!({"index_root": args.index_root})),
        outcome: "completed".into(),
        // Not measured for this workload yet: its times count as under load.
        quiet: None,
        figures,
        detail: serde_json::Value::Object(detail),
    };
    let path = results.write(&run.out)?;
    run.finish(external_index)?;
    Ok(path)
}
