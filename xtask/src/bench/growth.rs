//! `bench growth`: the families the crates check in their tests
//! (`polylogue_growth`), at larger sizes, with a results file for each.

use super::results::{Figures, Results};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, clap::Args)]
pub struct GrowthArgs {
    /// Families whose test names contain one of these; all without any.
    pub tests: Vec<String>,
    /// The largest size. Sizes start at 10 and grow tenfold up to it.
    #[arg(long, default_value_t = 10_000, value_parser = clap::value_parser!(u64).range(100..))]
    pub largest: u64,
    /// Directory for the run's results.
    #[arg(long)]
    pub out: PathBuf,
}

/// Where families are: the test targets that name `polylogue-growth`.
const TARGETS: &[&str] = &[
    "-p",
    "polylogue",
    "-p",
    "polylogue-engine",
    "-p",
    "polylogue-model",
    "-p",
    "polylogue-render",
    "-p",
    "polylogue-sources",
    "-p",
    "polylogue-store",
    "--lib",
    "--test",
    "formats",
];

/// The tests of a run, as a nextest expression.
fn selection(tests: &[String]) -> String {
    let families = "test(/(^|::)growth::/)";
    if tests.is_empty() {
        return families.into();
    }
    let named: Vec<_> = tests.iter().map(|name| format!("test({name})")).collect();
    format!("{families} & ({})", named.join(" + "))
}

pub fn run(args: &GrowthArgs) -> Result<Value, String> {
    let dir = std::path::absolute(&args.out)
        .map_err(|e| e.to_string())?
        .join(super::run_id("growth"));
    let kept = dir.join("families");
    std::fs::create_dir_all(&kept).map_err(|e| format!("{}: {e}", kept.display()))?;
    // One at a time: a family's times are its own.
    let status = Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
        .args([
            "nextest",
            "run",
            "--locked",
            "--no-fail-fast",
            "--test-threads=1",
        ])
        .args(TARGETS)
        .args(["-E", &selection(&args.tests)])
        .env(polylogue_growth::OUT, &kept)
        .env(polylogue_growth::LARGEST, args.largest.to_string())
        .status()
        .map_err(|e| format!("cargo nextest: {e}"))?;
    let families = collect(&kept, &dir, args.largest)?;
    let report = json!({"results": dir, "families": families});
    let failed = families
        .iter()
        .any(|family| family["outcome"] != "completed");
    if status.success() && !failed && !families.is_empty() {
        return Ok(report);
    }
    super::print(&report);
    Err(if families.is_empty() {
        "no family wrote its figures".into()
    } else {
        "a family failed or is missing; see the tests above".into()
    })
}

/// Turns what each family wrote into a results file, and says how each
/// ended.
fn collect(kept: &Path, dir: &Path, largest: u64) -> Result<Vec<Value>, String> {
    let mut paths: Vec<_> = std::fs::read_dir(kept)
        .map_err(|e| format!("{}: {e}", kept.display()))?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|x| x == "json"))
        .collect();
    paths.sort();
    let mut binaries = std::collections::BTreeMap::new();
    let sizes = polylogue_growth::sizes_to(largest);
    paths
        .iter()
        .map(|path| {
            let text = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let family: Value =
                serde_json::from_slice(&text).map_err(|e| format!("{}: {e}", path.display()))?;
            let executable = family["executable"]
                .as_str()
                .ok_or("missing test executable")?;
            let binary = match binaries.entry(executable.to_owned()) {
                std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::btree_map::Entry::Vacant(entry) => {
                    entry.insert(super::results::binary(Path::new(executable), false)?)
                }
            };
            let results = results(&family, &sizes, binary)?;
            results.write(dir)?;
            Ok(
                json!({"family": family["family"], "outcome": results.outcome,
                      "costs": family["costs"], "problems": family["problems"]}),
            )
        })
        .collect()
}

fn results(family: &Value, sizes: &[u64], binary: &Value) -> Result<Results, String> {
    let name = family["family"].as_str().ok_or("a family has no name")?;
    let samples = family["samples"]
        .as_array()
        .ok_or("a family has no samples")?;
    let mut figures = Figures::default();

    for sample in samples {
        let size = &sample["size"];

        for (cost, count) in sample["costs"].as_object().into_iter().flatten() {
            figures.work(format!("{cost}.{size}"), count.as_f64());
        }
        figures.time(format!("seconds.{size}"), sample["seconds"].as_f64());
    }
    let clean = |list: &Value| list.as_array().is_some_and(Vec::is_empty);
    let controls = &family["controls"];
    let rejected = controls["rejected"]
        .as_array()
        .ok_or("missing control results")?;
    let names: Vec<_> = rejected.iter().map(|row| &row["name"]).collect();
    let answers: Vec<_> = samples.iter().map(|sample| &sample["answers"]).collect();
    let measures = family["costs"]
        .as_array()
        .ok_or("missing cost declarations")?;
    let declared: Vec<_> = measures.iter().map(|row| &row["cost"]).collect();
    let labelled = |v: &Value| v.as_str().is_some_and(|s| !s.trim().is_empty());
    let completed = clean(&family["problems"])
        && clean(&controls["accepted"])
        && !names.is_empty()
        && controls["expected"] == json!(names)
        && rejected
            .iter()
            .all(|row| labelled(&row["name"]) && labelled(&row["why"]))
        && !declared.is_empty()
        && sizes.len() >= 2
        && samples.len() == sizes.len()
        && samples.iter().zip(sizes).all(|(sample, &size)| {
            sample["size"].as_u64() == Some(size)
                && sample["seconds"]
                    .as_f64()
                    .is_some_and(|seconds| seconds >= 0.)
                && sample["answers"].as_u64().is_some_and(|n| n > 0)
                && sample["costs"].as_object().is_some_and(|counts| {
                    counts.values().all(Value::is_u64)
                        && declared
                            .iter()
                            .all(|cost| cost.as_str().is_some_and(|key| counts.contains_key(key)))
                })
        });
    Ok(Results {
        workload: "growth",
        run: name.to_owned(),
        binary: binary.clone(),
        sample: json!({"family": name, "size": family["size"], "sizes": sizes, "answers": answers}),
        conditions: json!({"profile": "test", "controls": names, "measures": declared,
                           "not_measured": family["not_measured"]}),
        outcome: if completed { "completed" } else { "failed" }.into(),
        quiet: None,
        figures,
        detail: family.clone(),
    })
}

#[cfg(test)]
mod tests;
