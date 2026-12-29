//! `bench compare A B` and the comparison `bench pair` ends with.
//!
//! A and B are results files or directories of them. Two directories with
//! the same number of runs are paired in name order (a pair's runs are
//! named in the order they ran), and each figure is reported as the median
//! of the per-pair ratios B/A with a distribution-free interval for that
//! median from the order statistics of the ratios. With six pairs the
//! interval [smallest, largest] covers the median with probability 96.9%;
//! with five or fewer no interval reaches 95%, and the coverage reached is
//! stated. Work figures come first, then times; times are compared only
//! when every run was quiet (nothing else used the machine, by the rule in
//! `unit::quiet`).
use super::results::{self, BenchResults, Kind};
use serde_json::{Value, json};
use std::{fs, path::Path};

/// The runs at `path`: one results file, or every `*.json` in a directory
/// in name order.
pub fn load_set(path: &Path) -> Result<Vec<BenchResults>, String> {
    if path.is_file() {
        return Ok(vec![results::read(path)?]);
    }
    let mut files: Vec<_> = fs::read_dir(path)
        .map_err(|e| format!("{}: {e}", path.display()))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("{}: {e}", path.display()))?
        .into_iter()
        .map(|e| e.path())
        .collect();
    if let Some(begun) = files
        .iter()
        .find(|p| p.extension().is_some_and(|x| x == results::BEGUN))
    {
        return Err(format!("{} is a run without a result", begun.display()));
    }
    files.retain(|p| p.extension().is_some_and(|x| x == "json") && p.is_file());
    files.sort();
    if files.is_empty() {
        return Err(format!("{} holds no results files", path.display()));
    }
    files.iter().map(|p| results::read(p)).collect()
}

pub fn median(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    let n = values.len();
    Some(if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    })
}

/// An interval for the median of `sorted` from its order statistics: the
/// k-th smallest and k-th largest values for the largest k whose coverage
/// is at least 95%, or k = 1 when none is. Returns (low, high, coverage).
pub fn median_interval(sorted: &[f64]) -> Option<(f64, f64, f64)> {
    let n = sorted.len();
    if n < 2 {
        return None;
    }
    // P(X <= j) for X ~ Binomial(n, 1/2).
    let cdf = |j: usize| {
        let mut term = 0.5f64.powi(n as i32);
        let mut sum = 0.0;
        for i in 0..=j {
            if i > 0 {
                term = term * (n - i + 1) as f64 / i as f64;
            }
            sum += term;
        }
        sum
    };
    let mut k = 1;
    while k < n / 2 + 1 && 1.0 - 2.0 * cdf(k) >= 0.95 {
        k += 1;
    }
    Some((sorted[k - 1], sorted[n - k], 1.0 - 2.0 * cdf(k - 1)))
}

fn same(a: &[BenchResults], b: &[BenchResults]) -> Result<(), String> {
    let first = &a[0];
    if first.workload == "growth" {
        for side in [a, b] {
            let hash = side[0]
                .binary_hash
                .as_deref()
                .ok_or("missing growth test binary")?;
            if side
                .iter()
                .any(|run| run.binary_hash.as_deref() != Some(hash))
            {
                return Err("growth replicates on one side came from different builds".into());
            }
        }
    }
    for run in a.iter().chain(b) {
        if run.workload != first.workload {
            return Err(format!(
                "{} is a {} run, not {}",
                run.path.display(),
                run.workload,
                first.workload
            ));
        }
        if run.sample != first.sample {
            return Err(format!("{} measured another sample", run.path.display()));
        }
        if run.conditions != first.conditions {
            return Err(format!("{} ran under other conditions", run.path.display()));
        }
        let matched_window = run.outcome == "window"
            && first.outcome == "window"
            && first.conditions["window_seconds"]
                .as_u64()
                .is_some_and(|n| n > 0);
        if !matched_window && (run.outcome != "completed" || run.outcome != first.outcome) {
            return Err(format!("{} ended with {}", run.path.display(), run.outcome));
        }
    }
    if first.conditions["wrapper"]
        .as_str()
        .is_some_and(|w| w == "samply" || w == "perf-record")
    {
        return Err("profiled runs are not timed runs; compare unprofiled ones".into());
    }
    Ok(())
}

/// Latencies describe answered requests only. Keep the denominator and
/// missing runs beside each statistic, even when neither side answered.
fn read_counts(side: &[BenchResults], class: &str, omitted: usize) -> Value {
    let count = |key: &str| {
        side.iter()
            .filter_map(|run| run.reads[key][class].as_u64())
            .sum::<u64>()
    };
    let answered = count("answered");
    let failed = count("failed");
    json!({"attempted": answered + failed, "answered": answered,
           "failed": failed, "omitted_runs": omitted})
}

pub fn compare(a: &[BenchResults], b: &[BenchResults]) -> Result<Value, String> {
    if a.is_empty() || b.is_empty() {
        return Err("each side needs at least one run".into());
    }
    same(a, b)?;
    let paired = a.len() == b.len();
    if paired && let Some(window) = a[0].conditions["window_seconds"].as_u64() {
        for (before, after) in a.iter().zip(b) {
            check_resume(&before.final_status, &after.final_status, window as f64)?;
        }
    }
    let all_quiet = a.iter().chain(b).all(|run| run.quiet == Some(true));
    let mut names: Vec<(Kind, String)> = a
        .iter()
        .chain(b)
        .flat_map(|run| {
            run.figures
                .0
                .iter()
                .map(|(name, kind, _)| (*kind, name.clone()))
        })
        .collect();
    names.sort();
    names.dedup();
    let figures: Vec<Value> = names
        .iter()
        .map(|(kind, name)| {
            let values = |side: &[BenchResults]| {
                side.iter().map(|r| r.figures.get(name)).collect::<Vec<_>>()
            };
            let (va, vb) = (values(a), values(b));
            let mut ma: Vec<f64> = va.iter().flatten().copied().collect();
            let mut mb: Vec<f64> = vb.iter().flatten().copied().collect();
            let mut ratios: Vec<f64> = if paired {
                va.iter()
                    .zip(&vb)
                    .filter_map(|(x, y)| Some((x.filter(|x| *x != 0.0)?, (*y)?)))
                    .map(|(x, y)| y / x)
                    .collect()
            } else {
                Vec::new()
            };
            let ratio = median(&mut ratios);
            let interval = median_interval(&ratios);
            let reads = name.strip_prefix("read.").and_then(|tail| tail.rsplit_once('.'))
                .map(|(class, _)| [
                    read_counts(a, class, a.len() - ma.len()),
                    read_counts(b, class, b.len() - mb.len()),
                ]);
            let incomplete = reads.as_ref().is_some_and(|counts| {
                counts.iter().any(|side| side["failed"] != 0 || side["answered"] == 0)
                    || ratios.len() != a.len() || !paired
            });
            let verdict = match (ratio, interval) {
                // Times hold only from runs made alone.
                _ if *kind == Kind::Time && !all_quiet => "time under load: not compared",
                _ if incomplete => "answered requests only: incomplete coverage",
                (None, _) => "not comparable",
                (Some(_), None) => "one pair: no interval",
                (Some(_), Some((low, _, _))) if low > 1.0 => "B higher",
                (Some(_), Some((_, high, _))) if high < 1.0 => "B lower",
                _ => "no difference shown",
            };
            let mut row = json!({
                "figure": name, "kind": if *kind == Kind::Work { "work" } else { "time" },
                "a_median": median(&mut ma), "b_median": median(&mut mb),
                "ratio_median": ratio, "ratio_low": interval.map(|i| i.0),
                "ratio_high": interval.map(|i| i.1), "coverage": interval.map(|i| i.2),
                "pairs": ratios.len(), "verdict": verdict,
            });
            if let Some([a, b]) = reads {
                row["reads"] = json!({"a": a, "b": b, "omitted_pairs": paired.then(|| va.len() - ratios.len())});
            }
            row
        })
        .collect();
    Ok(json!({
        "workload": a[0].workload,
        "a": a.iter().map(|r| &r.path).collect::<Vec<_>>(),
        "b": b.iter().map(|r| &r.path).collect::<Vec<_>>(),
        "paired": paired,
        "figures": figures,
    }))
}

/// Each completed slow statement took at least one second. Select a
/// single expensive statement, since nested SQLite calls overlap.
pub(super) fn slow_writer(status: &Value) -> Option<(f64, &str)> {
    status["slow_statements"]
        .as_array()?
        .iter()
        .filter(|row| row["connection"] == "writer")
        .filter_map(|row| {
            let count = row["count"].as_u64()?;
            let lower_bound = count.saturating_sub(1) as f64 + row["longest_seconds"].as_f64()?;
            Some((lower_bound, row["sql"].as_str()?))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0).then_with(|| b.1.len().cmp(&a.1.len())))
}

pub(super) fn check_resume(before: &Value, after: &Value, window: f64) -> Result<(), String> {
    let deployed = slow_writer(before).map_or(0., |(seconds, _)| seconds);
    if let Some((seconds, sql)) = slow_writer(after) {
        eprintln!("writer spent at least {seconds:.2}s in {sql}");
        if seconds >= window / 3. && seconds > 1.5 * deployed {
            return Err(format!(
                "writer spent at least {seconds:.2}s in {sql}, deployed maximum lower bound {deployed:.2}s"
            ));
        }
    }
    Ok(())
}
