//! `bench profile-diff`: what two profiled runs spent, by function.
use super::{Path, Value, fs, json, results};
use serde_json::Map;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

/// The folded stacks a profiled run leaves, with the unit of their counts.
const MEASURES: [(&str, &str, &str); 5] = [
    ("cpu", "perf.folded-", "samples"),
    ("blocked", "perf.blocked-", "microseconds"),
    ("allocations", "heap.allocations-", "calls"),
    ("heap_at_peak", "heap.peak-", "bytes"),
    ("heap_at_end", "heap.leaked-", "bytes"),
];

type Stacks = BTreeMap<String, u64>;

/// A run's stacks for one measure, every daemon's together.
fn stacks(run: &Path, prefix: &str) -> Result<Option<Stacks>, String> {
    let error = |e: std::io::Error| format!("{}: {e}", run.display());
    let mut found = None;
    for entry in fs::read_dir(run).map_err(error)? {
        let entry = entry.map_err(error)?;
        if !entry.file_name().to_string_lossy().starts_with(prefix) {
            continue;
        }
        let stacks: &mut Stacks = found.get_or_insert_default();
        for line in fs::read_to_string(entry.path()).map_err(error)?.lines() {
            let (stack, count) = line
                .rsplit_once(' ')
                .and_then(|(stack, count)| Some((stack, count.parse::<u64>().ok()?)))
                .ok_or_else(|| format!("{}: {line:?} is no stack", entry.path().display()))?;
            *stacks.entry(stack.to_owned()).or_default() += count;
        }
    }
    Ok(found)
}

/// A frame's name without the hash the compiler ends it with, so that two
/// builds name one function alike.
fn plain(frame: &str) -> &str {
    match frame.rsplit_once("::h") {
        Some((name, hash)) if hash.len() == 16 && hash.chars().all(|c| c.is_ascii_hexdigit()) => {
            name
        }
        _ => frame,
    }
}

/// Each function's count, by kind of thread: with what it calls, and of its
/// own.
type Functions = BTreeMap<(String, String), (u64, u64)>;

fn functions(stacks: &Stacks) -> Functions {
    let mut found = Functions::new();
    for (stack, count) in stacks {
        let mut frames = stack.split(';').filter(|frame| !frame.is_empty());
        let Some(kind) = frames.next() else { continue };
        let frames: Vec<&str> = frames.map(plain).collect();
        let mut add = |frame: &str, own: bool| {
            let entry = found
                .entry((kind.to_owned(), frame.to_owned()))
                .or_default();
            *(if own { &mut entry.1 } else { &mut entry.0 }) += count;
        };
        for frame in frames.iter().copied().collect::<BTreeSet<_>>() {
            add(frame, false);
        }
        if let Some(leaf) = frames.last() {
            add(leaf, true);
        }
    }
    found
}

/// The share of `stacks` that pass through a named function of the product.
fn named(stacks: &Stacks) -> f64 {
    let all: u64 = stacks.values().sum();
    let ours: u64 = stacks
        .iter()
        .filter(|(stack, _)| stack.contains("polylogue_"))
        .map(|(_, count)| count)
        .sum();
    ours as f64 / all.max(1) as f64
}

fn by_kind(stacks: &Stacks) -> BTreeMap<String, u64> {
    let mut kinds = BTreeMap::new();
    for (stack, count) in stacks {
        let kind = stack.split(';').next().unwrap_or_default();
        *kinds.entry(kind.to_owned()).or_default() += count;
    }
    kinds
}

fn compare(measure: &str, unit: &str, a: &Stacks, b: &Stacks, top: usize) -> Result<Value, String> {
    let shares = [named(a), named(b)];
    for (side, share) in ["first", "second"].into_iter().zip(shares) {
        if share == 0. {
            return Err(format!(
                "the {side} run's {measure} stacks name no function of the product; profile a build with symbols and frame pointers (docs/development.md#profiling)"
            ));
        }
    }
    let (x, y) = (functions(a), functions(b));
    let mut rows: Vec<_> = x
        .keys()
        .chain(y.keys())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(|key| {
            let zero = (0, 0);
            let (p, q) = (*x.get(key).unwrap_or(&zero), *y.get(key).unwrap_or(&zero));
            (q.0 as i64 - p.0 as i64, key, p, q)
        })
        .filter(|(difference, ..)| *difference != 0)
        .collect();
    // Of callers with one difference, the innermost says the most: it has
    // the largest change of its own.
    rows.sort_by_key(|(difference, key, p, q)| {
        let own = q.1 as i64 - p.1 as i64;
        (Reverse(difference.abs()), Reverse(own.abs()), *key)
    });
    let show = |more: bool| -> Vec<Value> {
        rows.iter()
            .filter(|(difference, ..)| (*difference > 0) == more)
            .take(top)
            .map(|(difference, (kind, frame), p, q)| {
                json!({"kind": kind, "frame": frame, "difference": difference,
                       "before": p.0, "after": q.0, "own_before": p.1, "own_after": q.1})
            })
            .collect()
    };
    let (p, q) = (by_kind(a), by_kind(b));
    let kinds: Map<String, Value> = p
        .keys()
        .chain(q.keys())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(|kind| {
            (
                kind.clone(),
                json!({"before": p.get(kind), "after": q.get(kind)}),
            )
        })
        .collect();
    Ok(
        json!({"unit": unit, "named_share": shares, "thread_kinds": kinds,
              "more": show(true), "less": show(false)}),
    )
}

/// Compares the profiles in two run directories.
pub fn run(before: &Path, after: &Path, top: usize) -> Result<Value, String> {
    let [a, b] = [before, after].map(|dir| {
        // The results file lies beside the run directory under its name.
        let name = dir.file_name().unwrap_or_default().to_string_lossy();
        results::read(&dir.with_file_name(format!("{name}.json")))
    });
    let (a, b) = (a?, b?);
    for (what, same) in [
        ("workload", a.workload == b.workload),
        ("sample", a.sample == b.sample),
        ("conditions", a.conditions == b.conditions),
        ("outcome", a.outcome == b.outcome),
    ] {
        if !same {
            return Err(format!("the two runs differ in their {what}"));
        }
    }
    let mut measures = Map::new();
    let mut one_side = Vec::new();
    for (name, prefix, unit) in MEASURES {
        match (stacks(before, prefix)?, stacks(after, prefix)?) {
            (Some(x), Some(y)) => {
                measures.insert(name.into(), compare(name, unit, &x, &y, top)?);
            }
            (None, None) => {}
            _ => one_side.push(name),
        }
    }
    if measures.is_empty() {
        return Err("the two runs hold no stacks of the same kind; make them with `bench profile --tool perf` or `--tool heaptrack`".into());
    }
    Ok(
        json!({"before": a.path, "after": b.path, "measures": measures,
              "in_one_run_only": one_side}),
    )
}

#[cfg(test)]
mod tests;
