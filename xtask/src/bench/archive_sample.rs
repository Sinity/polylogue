//! `bench census` and `bench slice`: a representative part of a real
//! archive, drawn from a read-only snapshot and checked against the whole.
//!
//! `bench census` reads a settled index of an archive and the archive's
//! `inputs.db` (both read-only) into `census.db` and summarises them in
//! `census.json`. `bench slice` draws units from a census (see `draw.rs`),
//! checks that the draw's distributions match the population's, and only
//! then copies the drawn inputs out of a snapshot of that archive into a
//! new archive home with no index (see `copy.rs`), with a manifest that
//! `bench reindex` and `bench reparse` verify. `bench census --against`
//! measures the same distributions on the index a run built from the
//! slice, the check that what the daemon made of it matches.
//! `bench fit` makes a profile that can leave the machine out of a census
//! (see `fit.rs`).
mod census;
mod copy;
pub(super) mod distribution;
mod draw;
mod fit;
mod steps;

use census::Census;
pub(super) use copy::read_only;
pub(super) use fit::{FOLDED, FitArgs, run as fit};
use rusqlite::{Connection, params};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};
pub(super) use steps::STEPS;

pub const SCHEMA: &str = "polylogue-bench-slice/1";

#[derive(Debug, Clone, clap::Args)]
pub struct CensusArgs {
    /// A settled index: an archive home, its `index` directory, or the
    /// `index.db` file. Opened read-only.
    #[arg(long)]
    pub index: PathBuf,
    /// The archive directory of the same archive (its `inputs.db` is read).
    #[arg(long)]
    pub archive: PathBuf,
    /// Directory for `census.db` and `census.json`; it must not hold a census.
    #[arg(long)]
    pub out: PathBuf,
    /// A population census to compare this one with: the census of an
    /// index built from a slice, whose weights the slice's `selection.db`
    /// gives.
    #[arg(long, requires = "slice")]
    pub against: Option<PathBuf>,
    /// The slice the index was built from.
    #[arg(long)]
    pub slice: Option<PathBuf>,
}

#[derive(Debug, Clone, clap::Args)]
pub struct SliceArgs {
    /// A `bench census` directory of the archive.
    #[arg(long)]
    pub census: PathBuf,
    /// The archive directory to copy from: a read-only snapshot of the
    /// archive the census describes (or a reflink copy of one), never a
    /// live archive.
    #[arg(long)]
    pub archive: PathBuf,
    /// Each stratum's share of its bytes taken, besides the tail.
    #[arg(long, default_value_t = 0.05)]
    pub fraction: f64,
    /// The largest units (by messages) always taken.
    #[arg(long, default_value_t = 1)]
    pub tail: usize,
    /// An input stating rows of more sessions than this joins only the unit
    /// holding most of its statements.
    #[arg(long, default_value_t = 5)]
    pub hub: usize,
    /// The first seed tried.
    #[arg(long, default_value_t = 1)]
    pub seed: u64,
    /// Seeds tried in turn until a draw passes every check.
    #[arg(long, default_value_t = 50)]
    pub attempts: u64,
    #[arg(long)]
    pub out: PathBuf,
    /// The slice's directory name (default: FRACTION-seedSEED).
    #[arg(long)]
    pub name: Option<String>,
    /// Report the first seed's check without copying anything.
    #[arg(long)]
    pub check_only: bool,
}

fn write_json(path: &Path, value: &Value) -> Result<(), String> {
    fs::write(
        path,
        serde_json::to_vec_pretty(value).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("{}: {e}", path.display()))
}

pub fn census(args: &CensusArgs) -> Result<Value, String> {
    let read = census::read(&args.index, &args.archive.join("inputs.db"))?;
    read.write(&args.out)?;
    let hub = match &args.slice {
        Some(slice) => slice_manifest(slice)?["hub"]
            .as_u64()
            .ok_or("a slice manifest without its hub")? as usize,
        None => DEFAULT_HUB,
    };
    let summary = census::summary(&read, hub);
    write_json(&args.out.join("census.json"), &summary)?;
    let Some(population_dir) = &args.against else {
        return Ok(json!({"census": args.out, "totals": summary["totals"]}));
    };
    let slice = args.slice.as_deref().ok_or("--against needs --slice")?;
    let population = Census::load(population_dir)?;
    let population_units = draw::Units::of(&population, hub);
    let all = draw::Selection::everything(&population, &population_units);
    // The slice's own index: every session and input it holds, each standing
    // for what the draw weighted it by, in components as this index
    // connects them.
    let weights = selection_weights(slice)?;
    let units = draw::Units::of(&read, hub);
    let mut selection = draw::Selection::everything(&read, &units);
    // Sessions the draw did not take appear where a drawn input (a hub)
    // states some of their rows. They are work the slice's runs do, counted
    // apart; the distributions compare the drawn sessions.
    let mut not_drawn = (0usize, 0u64);
    for (&s, weight) in selection.sessions.iter_mut() {
        match weights.sessions.get(&read.sessions[s].id) {
            Some(w) => *weight = *w,
            None => {
                *weight = 0.0;
                not_drawn.0 += 1;
                not_drawn.1 += read.sessions[s].messages;
            }
        }
    }
    let drawn_missing = weights
        .sessions
        .keys()
        .filter(|id| !read.sessions.iter().any(|s| &s.id == *id))
        .count();
    for (&i, weight) in selection.inputs.iter_mut() {
        *weight = weights
            .inputs
            .get(&read.inputs[i].id)
            .copied()
            .unwrap_or(1.0);
    }
    for (u, weight) in selection.units.iter_mut() {
        let unit = &units.list[*u];
        *weight = unit
            .sessions
            .iter()
            .find_map(|&s| weights.sessions.get(&read.sessions[s].id))
            .or_else(|| {
                unit.inputs
                    .iter()
                    .find_map(|&i| weights.inputs.get(&read.inputs[i].id))
            })
            .copied()
            .unwrap_or(0.0);
    }
    let split = &population_units.split;
    let measured = draw::distributions(&population, &population_units, &all, split)
        .compare(&draw::distributions(&read, &units, &selection, split));
    let byproduct = json!({"sessions": not_drawn.0, "messages": not_drawn.1});
    let report = json!({"measured": measured, "sessions_not_in_draw": byproduct,
                        "drawn_sessions_absent": drawn_missing});
    write_json(&args.out.join("comparison.json"), &report)?;
    Ok(
        json!({"census": args.out, "pass": measured["pass"], "failing": measured["failing"],
              "sessions_not_in_draw": byproduct, "drawn_sessions_absent": drawn_missing,
              "sample_actual": measured["sample_actual"],
              "completeness": measured["completeness"]}),
    )
}

/// The hub threshold a census summary uses when no slice names one.
const DEFAULT_HUB: usize = 5;

fn slice_manifest(slice: &Path) -> Result<Value, String> {
    let path = slice.join("manifest.json");
    serde_json::from_slice(&fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?)
        .map_err(|e| format!("{}: {e}", path.display()))
}

pub fn slice(args: &SliceArgs) -> Result<Value, String> {
    if !(args.fraction > 0.0 && args.fraction <= 1.0) {
        return Err("--fraction is a share in (0, 1]".into());
    }
    let census = Census::load(&args.census)?;
    let units = draw::Units::of(&census, args.hub);
    let all = draw::Selection::everything(&census, &units);
    let population = draw::distributions(&census, &units, &all, &units.split);
    // A draw is a few seconds; take the first seed from --seed on whose
    // draw passes every check.
    let mut tried = Vec::new();
    let mut found = None;
    for seed in args.seed..args.seed.saturating_add(args.attempts) {
        let selection = draw::draw(&units, args.fraction, args.tail, seed);
        let check = population.compare(&draw::distributions(
            &census,
            &units,
            &selection,
            &units.split,
        ));
        tried.push(json!({"seed": seed, "failing": check["failing"]}));
        if check["pass"] == true || args.check_only {
            found = Some((selection, check));
            break;
        }
    }
    let Some((selection, check)) = found else {
        return Err(format!(
            "no draw with seeds {}..{} matches the population: {}",
            args.seed,
            args.seed + args.attempts,
            json!(tried)
        ));
    };
    let name = args
        .name
        .clone()
        .unwrap_or_else(|| format!("{}-seed{}", args.fraction, selection.seed));
    let summary = json!({
        "seed": selection.seed, "seeds_tried": tried,
        "units": units.list.len(), "units_taken": selection.units.len(),
        "inputs_taken": selection.inputs.len(), "sessions_taken": selection.sessions.len(),
        "pass": check["pass"], "failing": check["failing"],
        "population": check["population"], "sample_actual": check["sample_actual"],
        "completeness": check["completeness"],
    });
    if args.check_only {
        return Ok(json!({"check": check, "summary": summary}));
    }
    let dir = args.out.join(&name);
    if dir.exists() {
        return Err(format!(
            "{} exists; a slice is drawn once into a new directory",
            dir.display()
        ));
    }
    fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let kept = selection
        .inputs
        .keys()
        .map(|&i| census.inputs[i].id.clone())
        .collect();
    // `store` is an archive home without an index, as `bench reindex
    // --archive` and the daemon take one.
    let archive = dir.join("store").join("archive");
    fs::create_dir(dir.join("store")).map_err(|e| format!("{}: {e}", dir.display()))?;
    let copied = copy::archive(&args.archive, &kept, &archive)?;
    let verified = copy::verify(&archive)?;
    write_selection(&dir.join("selection.db"), &census, &units, &selection)?;
    let mut entries = Vec::new();
    for file in files(&archive)? {
        let rel = file
            .strip_prefix(&dir)
            .map_err(|e| e.to_string())?
            .to_string_lossy()
            .into_owned();
        let (bytes, blake3) = super::sample::size_and_hash(&file)?;
        entries.push(json!({"rel": rel, "part": "archive", "bytes": bytes, "blake3": blake3}));
    }
    let hash = super::sample::manifest_hash(&entries);
    let manifest = json!({
        "schema": SCHEMA, "name": name, "fraction": args.fraction, "tail": args.tail, "hub": args.hub,
        "seed": selection.seed, "census": fs::canonicalize(&args.census).map_err(|e| e.to_string())?,
        "source_archive": fs::canonicalize(&args.archive).map_err(|e| e.to_string())?,
        "copied": copied, "blobs_verified": verified, "summary": summary,
        "manifest_hash": hash, "check": check, "entries": entries,
    });
    write_json(&dir.join("manifest.json"), &manifest)?;
    Ok(json!({"slice": dir, "manifest_hash": hash, "copied": copied, "summary": summary}))
}

fn files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_owned()];
    while let Some(d) = stack.pop() {
        for entry in fs::read_dir(&d).map_err(|e| format!("{}: {e}", d.display()))? {
            let path = entry.map_err(|e| e.to_string())?.path();
            if path.is_dir() {
                stack.push(path);
            } else {
                out.push(path);
            }
        }
    }
    out.sort();
    Ok(out)
}

fn write_selection(
    path: &Path,
    census: &Census,
    units: &draw::Units,
    selection: &draw::Selection,
) -> Result<(), String> {
    let error = |e: rusqlite::Error| e.to_string();
    let mut conn = Connection::open(path).map_err(error)?;
    let tx = conn.transaction().map_err(error)?;
    tx.execute_batch(
        "CREATE TABLE input(id TEXT PRIMARY KEY, weight REAL NOT NULL, unit INT NOT NULL);
         CREATE TABLE session(id TEXT PRIMARY KEY, weight REAL NOT NULL, unit INT NOT NULL);",
    )
    .map_err(error)?;
    {
        let mut insert = tx
            .prepare("INSERT INTO input VALUES (?1, ?2, ?3)")
            .map_err(error)?;
        for (&i, weight) in &selection.inputs {
            insert
                .execute(params![
                    census.inputs[i].id,
                    weight,
                    units.of_input[i] as i64
                ])
                .map_err(error)?;
        }
        let mut insert = tx
            .prepare("INSERT INTO session VALUES (?1, ?2, ?3)")
            .map_err(error)?;
        for (&s, weight) in &selection.sessions {
            insert
                .execute(params![
                    census.sessions[s].id,
                    weight,
                    units.of_session[s] as i64
                ])
                .map_err(error)?;
        }
    }
    tx.commit().map_err(error)
}

/// The weights a slice's draw gave, by ID.
struct Weights {
    inputs: std::collections::HashMap<String, f64>,
    sessions: std::collections::HashMap<String, f64>,
}

fn selection_weights(slice: &Path) -> Result<Weights, String> {
    let conn = copy::read_only(&slice.join("selection.db"))?;
    let read = |table: &str| -> Result<std::collections::HashMap<String, f64>, String> {
        conn.prepare(&format!("SELECT id, weight FROM {table}"))
            .map_err(|e| e.to_string())?
            .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?)))
            .map_err(|e| e.to_string())?
            .collect::<rusqlite::Result<_>>()
            .map_err(|e| e.to_string())
    };
    Ok(Weights {
        inputs: read("input")?,
        sessions: read("session")?,
    })
}

#[cfg(test)]
mod tests;
