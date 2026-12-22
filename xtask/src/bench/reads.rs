//! Command line, MCP and browser reads of two builds over the same offline
//! archives, asked by `workload.mjs` and written as one results file per
//! build.

use super::results::{Figures, Results};
use super::*;

pub(super) fn run(
    manifest: &Path,
    builds: &[String],
    browser: &Path,
    out: &Path,
    repetitions: u32,
) -> Result<(), String> {
    let builds: Vec<(String, PathBuf)> = builds
        .iter()
        .map(|build| labelled(build))
        .collect::<Result<_, _>>()?;
    let run = run_id("reads");
    let dir = std::path::absolute(out.join(&run)).map_err(|e| e.to_string())?;
    fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let manifest =
        fs::canonicalize(manifest).map_err(|e| format!("{}: {e}", manifest.display()))?;
    let load = devkit::bench::LoadMonitor::start()?;
    let status = Command::new("node")
        .arg(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/src/bench/workload.mjs"
        ))
        .arg(&manifest)
        .arg(&dir)
        .arg(browser)
        .arg(repetitions.to_string())
        .args(
            builds
                .iter()
                .map(|(label, path)| format!("{label}={}", path.display())),
        )
        .status()
        .map_err(|e| format!("node: {e}"))?;
    let load = load.finish()?.to_json();
    let report = dir.join("result.json");
    let measured: Value = serde_json::from_slice(&fs::read(&report).map_err(|e| e.to_string())?)
        .map_err(|e| format!("{}: {e}", report.display()))?;
    for (label, binary) in &builds {
        let arms: Vec<&Value> = measured["results"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|arm| arm["build"] == **label)
            .collect();
        let results = Results {
            workload: "reads",
            run: run.clone(),
            binary: results::binary(binary, true)?,
            sample: json!({
                "manifest": manifest,
                "blake3": devkit::bench::hash_file(&manifest).map_err(|e| e.to_string())?,
            }),
            conditions: json!({"repetitions": repetitions, "browser": browser}),
            outcome: if status.success() {
                "completed"
            } else {
                "failed"
            }
            .into(),
            // The clients and the daemon are part of the load measured here.
            quiet: None,
            figures: figures(&arms),
            detail: json!({"arms": arms, "failures": measured["failures"], "load": load}),
        };
        println!("{}", results.write(&dir.join(label))?.display());
    }
    fs::remove_file(&report).map_err(|e| format!("{}: {e}", report.display()))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!(
            "a request failed or gave an unexpected answer ({status}); see {}",
            dir.display()
        ))
    }
}

/// Each client's start and its warm requests, named by archive, client and
/// scenario.
fn figures(arms: &[&Value]) -> Figures {
    let mut figures = Figures::default();
    for arm in arms {
        let name = |key: &str| arm[key].as_str().unwrap_or_default().to_owned();
        let client = format!("{}.{}", name("corpus"), name("surface"));
        figures.time(format!("{client}.startup_ms"), arm["startupMs"].as_f64());
        for case in arm["cases"].as_array().into_iter().flatten() {
            let scenario = case["name"].as_str().unwrap_or_default();
            for (figure, key) in [("warm_p50_ms", "warmP50Ms"), ("warm_p95_ms", "warmP95Ms")] {
                figures.time(format!("{client}.{scenario}.{figure}"), case[key].as_f64());
            }
        }
    }
    figures
}

#[cfg(test)]
mod tests;
