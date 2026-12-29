//! The results file every workload writes: one JSON document per run in the
//! schema `polylogue-bench-result/1`, described in docs/testing.md. Later
//! runs are compared against it with `bench compare`.
use serde_json::{Map, Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

pub const SCHEMA: &str = "polylogue-bench-result/1";

/// Whether a figure counts work the build did (comparable across hosts) or
/// time it took (depends on the host and its load).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    Work,
    Time,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Work => "work",
            Kind::Time => "time",
        }
    }

    fn parse(text: &str) -> Option<Self> {
        match text {
            "work" => Some(Kind::Work),
            "time" => Some(Kind::Time),
            _ => None,
        }
    }
}

/// One run's figures, in the order they were added.
#[derive(Debug, Default, Clone)]
pub struct Figures(pub Vec<(String, Kind, Option<f64>)>);

impl Figures {
    /// Add the counters that can be differenced between two readings.
    /// Memory high water belongs to the unit, never to an idle interval.
    pub fn phase(&mut self, prefix: &str, usage: super::unit::Accounting) {
        self.work(format!("{prefix}cpu_seconds"), usage.cpu_seconds);
        self.work(
            format!("{prefix}read_bytes"),
            usage.read_bytes.map(|n| n as f64),
        );
        self.work(
            format!("{prefix}written_bytes"),
            usage.written_bytes.map(|n| n as f64),
        );
    }

    pub fn work(&mut self, name: impl Into<String>, value: Option<f64>) {
        self.0.push((name.into(), Kind::Work, value));
    }

    pub fn time(&mut self, name: impl Into<String>, value: Option<f64>) {
        self.0.push((name.into(), Kind::Time, value));
    }

    pub fn get(&self, name: &str) -> Option<f64> {
        self.0
            .iter()
            .find(|(n, _, _)| n == name)
            .and_then(|(_, _, v)| *v)
    }

    fn to_json(&self) -> Value {
        let mut map = Map::new();
        for (name, kind, value) in &self.0 {
            let value = value.filter(|v| v.is_finite());
            map.insert(name.clone(), json!({"kind": kind.name(), "value": value}));
        }
        Value::Object(map)
    }
}

/// What a workload hands over to be written.
pub struct Results {
    pub workload: &'static str,
    pub run: String,
    pub binary: Value,
    pub sample: Value,
    pub conditions: Value,
    /// `completed`, or what ended the run early (`timeout`,
    /// `daemon_exited`, `failed`).
    pub outcome: String,
    /// Whether nothing else used the machine beyond the rule in
    /// `unit::quiet`; `None` when not measured. Times count only from a
    /// quiet run.
    pub quiet: Option<bool>,
    pub figures: Figures,
    pub detail: Value,
}

impl Results {
    pub fn to_json(&self) -> Value {
        json!({
            "schema": SCHEMA,
            "workload": self.workload,
            "run": self.run,
            "finished_unix": super::unix_now(),
            "binary": self.binary,
            "sample": self.sample,
            "conditions": self.conditions,
            "outcome": self.outcome,
            "quiet": self.quiet,
            "figures": self.figures.to_json(),
            "detail": self.detail,
        })
    }

    /// Writes `<dir>/<run>.json`; an existing file is never replaced.
    pub fn write(&self, dir: &Path) -> Result<PathBuf, String> {
        fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let path = dir.join(format!("{}.json", self.run));
        let text = serde_json::to_vec_pretty(&self.to_json()).map_err(|e| e.to_string())?;
        // The file takes its name whole, so a stopped run leaves no part.
        let mut file = tempfile::NamedTempFile::new_in(dir).map_err(|e| e.to_string())?;
        std::io::Write::write_all(&mut file, &text)
            .map_err(|e| e.to_string())
            .and_then(|()| {
                file.persist_noclobber(&path)
                    .map_err(|e| e.error.to_string())
            })
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let begun = begun(dir, &self.run);
        if begun.exists() {
            fs::remove_file(&begun).map_err(|e| format!("{}: {e}", begun.display()))?;
        }
        Ok(path)
    }
}

/// What marks a run that has begun and has no results file yet.
fn begun(dir: &Path, run: &str) -> PathBuf {
    dir.join(format!("{run}.{BEGUN}"))
}

/// The extension of that mark.
pub const BEGUN: &str = "unfinished";

/// Marks `run` as begun. Its results file takes the mark away, so a run that
/// was killed cannot be passed over in its directory.
pub fn begin(dir: &Path, run: &str) -> Result<(), String> {
    let begun = begun(dir, run);
    fs::write(&begun, "").map_err(|e| format!("{}: {e}", begun.display()))
}

/// A results file as `bench compare` reads it.
#[derive(Debug, Clone)]
pub struct BenchResults {
    pub final_status: Value,
    pub reads: Value,
    /// What `answers::write` recorded.
    pub answers: Value,
    pub path: PathBuf,
    pub workload: String,
    pub binary_hash: Option<String>,
    pub sample: Value,
    pub conditions: Value,
    pub outcome: String,
    pub quiet: Option<bool>,
    pub figures: Figures,
}

pub fn read(path: &Path) -> Result<BenchResults, String> {
    let text = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let value: Value =
        serde_json::from_slice(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    if value["schema"] != SCHEMA {
        return Err(format!("{} is not a {SCHEMA} file", path.display()));
    }
    let mut figures = Figures::default();
    if let Some(map) = value["figures"].as_object() {
        for (name, figure) in map {
            let kind = figure["kind"]
                .as_str()
                .and_then(Kind::parse)
                .ok_or_else(|| format!("{}: figure {name} has no kind", path.display()))?;
            figures
                .0
                .push((name.clone(), kind, figure["value"].as_f64()));
        }
    }
    let detail = &value["detail"];
    let mut outcome = value["outcome"].as_str().unwrap_or_default().to_owned();
    // Older reader runs recorded mismatches only in the shared comparison.
    if value["workload"] == "readers"
        && detail["differences"]
            .as_array()
            .is_some_and(|items| !items.is_empty())
    {
        outcome = "failed".into();
    }
    let reads = &detail["reads"];
    // A class with no answers has failures but no percentile figures.
    if let Some(failed) = reads["failed"].as_object() {
        for class in failed.keys() {
            if reads["answered"][class].as_u64().unwrap_or(0) == 0 {
                for stat in ["p50", "p95", "max"] {
                    figures.time(format!("read.{class}.{stat}_seconds"), None);
                }
            }
        }
    }
    Ok(BenchResults {
        reads: json!({"answered": reads["answered"], "failed": reads["failed"]}),
        final_status: value["detail"]["final_status"].clone(),
        answers: value["detail"]["answers"].clone(),
        path: path.to_owned(),
        binary_hash: value["binary"]["blake3"].as_str().map(str::to_owned),
        workload: value["workload"].as_str().unwrap_or_default().to_owned(),
        sample: value["sample"].clone(),
        conditions: value["conditions"].clone(),
        outcome,
        quiet: value["quiet"].as_bool(),
        figures,
    })
}

/// The executable a run measured: its path, BLAKE3 and, when asked, what
/// it says its version is.
pub fn binary(path: &Path, ask_version: bool) -> Result<Value, String> {
    let blake3 = devkit::bench::hash_file(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let version = ask_version
        .then(|| Command::new(path).arg("--version").output().ok())
        .flatten()
        .filter(|out| out.status.success())
        .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_owned());
    Ok(json!({"path": path, "blake3": blake3, "version": version}))
}

/// The p50, p95 and largest of `values`, by the nearest-rank rule.
pub fn percentiles(values: &[f64]) -> Option<(f64, f64, f64)> {
    let mut sorted: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return None;
    }
    sorted.sort_by(f64::total_cmp);
    let rank =
        |p: f64| sorted[((p * sorted.len() as f64).ceil() as usize).clamp(1, sorted.len()) - 1];
    Some((rank(0.5), rank(0.95), sorted[sorted.len() - 1]))
}
