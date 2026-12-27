//! `bench sample --size 1G|5G|20G --seed N`: a deterministic draw from an
//! inventory, copied into a directory with the population's layout and
//! written down in a manifest with its hash.
//!
//! A sample has four parts, each entry marked with its part:
//! - **body**: groups not otherwise taken, stratified by origin and format era:
//!   without message counts those under 64 MiB, with them those fitting an
//!   eighth of the size.
//!   Each stratum gets its share of bytes; inside it, groups are split by
//!   size into ten bands of equal count, each band gets its share of the
//!   stratum's bytes, and takes the shortest prefix of its groups in seeded
//!   order that reaches that share. Larger sizes take longer prefixes of the
//!   same order, so with one seed the 1G body lies inside the 5G body, which
//!   lies inside the 20G body.
//! - **tail**: the longest sessions (over 10,000 messages) and groups of
//!   64 MiB and over, at most three per origin, each fitting an eighth of
//!   the size. Where an index counted messages, a tail session counts
//!   against its own stratum's share (origin, session-length band, year),
//!   so the bands follow the population; a session larger than its
//!   stratum's whole share is taken alone and named in the report's
//!   `over_share`. Without counts, the tail takes the share large groups
//!   have in the population, at most a quarter of the size.
//! - **export**: per provider, its exports and import items oldest first
//!   while they fit in 15% of the size, and all of them in 30%, providers
//!   with the smallest items first; overlapping snapshots of one provider
//!   appear together and a folder of many small inputs gets in.
//! - **traced**: groups holding a file named in an append trace (`--trace`),
//!   so `bench appends` can replay it.
use super::inventory::{self, Group, Row};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    process::Command,
};

pub const SCHEMA: &str = "polylogue-bench-sample/1";
/// Without message counts, groups at least this large are the tail, never
/// the body.
pub const TAIL_MIN: u64 = 64 << 20;
/// A tail group is at most this fraction of the sample's size.
const TAIL_DIVISOR: u64 = 8;
const TAIL_PER_ORIGIN: usize = 3;
/// Each provider's exports take at most this share of the sample's size.
const EXPORT_SHARE: f64 = 0.15;
/// All exports and import items together take at most this share.
const EXPORTS_MAX: f64 = 0.30;
/// The tail takes at most this share, whatever share large or long groups
/// have in the population.
const TAIL_MAX: f64 = 0.25;
const BANDS: usize = 10;

/// `1G`, `5G`, `20G`, `500M`, `64K` (decimal units) as bytes.
pub fn parse_size(text: &str) -> Result<u64, String> {
    let (number, unit) = text.split_at(
        text.find(|c: char| !c.is_ascii_digit())
            .unwrap_or(text.len()),
    );
    let number: u64 = number
        .parse()
        .map_err(|e| format!("{text:?} is not a size such as 5G: {e}"))?;
    let factor = match unit {
        "G" | "GB" => 1_000_000_000,
        "M" | "MB" => 1_000_000,
        "K" | "KB" => 1_000,
        _ => return Err(format!("{text:?} is not a size such as 5G, 500M or 64K")),
    };
    number
        .checked_mul(factor)
        .filter(|n| *n > 0)
        .ok_or_else(|| format!("{text:?} is not a usable size"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Part {
    Body,
    Tail,
    Export,
    Traced,
}

impl Part {
    pub fn name(self) -> &'static str {
        match self {
            Part::Body => "body",
            Part::Tail => "tail",
            Part::Export => "export",
            Part::Traced => "traced",
        }
    }
}

fn rank(seed: u64, key: &str) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&seed.to_le_bytes());
    hasher.update(key.as_bytes());
    *hasher.finalize().as_bytes()
}

/// A tail candidate: a session over 10,000 messages, or a group of
/// 64 MiB and over.
fn long_or_large(group: &Group) -> bool {
    group.messages.is_some_and(|m| m > 10_000) || group.bytes >= TAIL_MIN
}

/// The body's group keys for `target` bytes.
pub fn body(groups: &[&Group], target: u64, seed: u64) -> Vec<String> {
    body_quotas(groups, &shares(groups, target), &BTreeSet::new(), seed)
}

/// Each stratum's share of `target`, by its bytes among `groups`.
pub fn shares(groups: &[&Group], target: u64) -> BTreeMap<String, u64> {
    let total: u64 = groups.iter().map(|g| g.bytes).sum();
    let mut bytes: BTreeMap<String, u64> = BTreeMap::new();
    for group in groups {
        *bytes.entry(group.stratum()).or_default() += group.bytes;
    }
    bytes
        .into_iter()
        .map(|(stratum, b)| {
            let share = if total == 0 {
                0
            } else {
                (u128::from(target) * u128::from(b) / u128::from(total)) as u64
            };
            (stratum, share)
        })
        .collect()
}

/// The body's group keys: each stratum's groups split into ten size bands
/// of equal count, each band taking the shortest seeded prefix that reaches
/// its part of the stratum's quota. A stratum not in `touched` that would
/// take nothing takes its smallest band's first group, so every stratum is
/// exercised by the same group at every size.
pub fn body_quotas(
    groups: &[&Group],
    quotas: &BTreeMap<String, u64>,
    touched: &BTreeSet<String>,
    seed: u64,
) -> Vec<String> {
    let mut strata: BTreeMap<String, Vec<&Group>> = BTreeMap::new();
    for group in groups {
        strata.entry(group.stratum()).or_default().push(group);
    }
    let mut chosen = Vec::new();
    for (stratum, members) in strata.iter_mut() {
        let share = quotas.get(stratum).copied().unwrap_or(0);
        members.sort_by(|a, b| a.bytes.cmp(&b.bytes).then_with(|| a.key.cmp(&b.key)));
        let stratum_bytes: u64 = members.iter().map(|g| g.bytes).sum();
        let per_band = members.len().div_ceil(BANDS.min(members.len()));
        let mut taken = Vec::new();
        let mut first_of_smallest = None;
        // What a band leaves of its share carries to the next (bands run
        // from small groups to large), so skipping keeps the total.
        let mut carried = 0u64;
        for band in members.chunks(per_band) {
            let band_bytes: u64 = band.iter().map(|g| g.bytes).sum();
            let quota = (u128::from(share) * u128::from(band_bytes)
                / u128::from(stratum_bytes.max(1))) as u64
                + carried;
            let mut order: Vec<&&Group> = band.iter().collect();
            order.sort_by_key(|g| rank(seed, &g.key));
            first_of_smallest.get_or_insert_with(|| order[0].key.clone());
            // A band whose share is under half its smallest group takes
            // nothing yet and passes the share on, which keeps the
            // overshoot within half a group per band.
            let smallest = band.iter().map(|g| g.bytes).min().unwrap_or(0);
            if quota.saturating_mul(2) < smallest {
                carried = quota;
                continue;
            }
            let mut got = 0u64;
            for group in order {
                if got >= quota {
                    break;
                }
                got += group.bytes;
                taken.push(group.key.clone());
            }
            carried = quota.saturating_sub(got);
        }
        if taken.is_empty() && !touched.contains(stratum) {
            taken.extend(first_of_smallest);
        }
        chosen.extend(taken);
    }
    chosen
}

/// What a draw chose: each group key or export path with its part, and
/// the large groups left out.
#[derive(Debug, Clone, PartialEq)]
pub struct Draw {
    pub chosen: Vec<(Part, String)>,
    pub tail_left_out: Vec<(String, u64)>,
    /// Tail groups larger than their stratum's whole share: (stratum,
    /// group, bytes, share). One such session is all its band gets.
    pub over_share: Vec<(String, String, u64, u64)>,
}

/// Exports and import items: per provider oldest first within 15% of the
/// size and all within 30%, providers with the smallest items first.
fn pick_exports(rows: &[Row], target: u64) -> Vec<&Row> {
    let mut exports: Vec<&Row> = rows.iter().filter(|r| r.export).collect();
    let mut smallest: BTreeMap<&Option<String>, u64> = BTreeMap::new();
    for export in &exports {
        let entry = smallest.entry(&export.provider).or_insert(u64::MAX);
        *entry = (*entry).min(export.bytes);
    }
    exports.sort_by(|a, b| {
        (smallest[&a.provider], &a.provider, a.modified_unix, &a.rel).cmp(&(
            smallest[&b.provider],
            &b.provider,
            b.modified_unix,
            &b.rel,
        ))
    });
    let budget = (target as f64 * EXPORT_SHARE) as u64;
    let mut all_left = (target as f64 * EXPORTS_MAX) as u64;
    let mut spent: BTreeMap<&Option<String>, u64> = BTreeMap::new();
    let mut picked = Vec::new();
    for export in exports {
        let spent = spent.entry(&export.provider).or_default();
        if *spent + export.bytes <= budget && export.bytes <= all_left {
            *spent += export.bytes;
            all_left -= export.bytes;
            picked.push(export);
        }
    }
    picked
}

/// Takes a tail group, spending its stratum's share.
fn take_tail(
    group: &Group,
    left: &mut BTreeMap<String, u64>,
    chosen: &mut Vec<(Part, String)>,
    touched: &mut BTreeSet<String>,
    taken_tail: &mut BTreeSet<String>,
) {
    let stratum = group.stratum();
    let share = left.entry(stratum.clone()).or_default();
    *share = share.saturating_sub(group.bytes);
    touched.insert(stratum);
    taken_tail.insert(group.key.clone());
    chosen.push((Part::Tail, group.key.clone()));
}

/// The traced groups, taken first, and their bytes.
fn take_traced(groups: &[Group], traced: &BTreeSet<String>) -> (Vec<(Part, String)>, u64) {
    let taken: Vec<&Group> = groups.iter().filter(|g| traced.contains(&g.key)).collect();
    let used = taken.iter().map(|g| g.bytes).sum();
    let chosen = taken
        .into_iter()
        .map(|g| (Part::Traced, g.key.clone()))
        .collect();
    (chosen, used)
}

/// Tail candidates as one queue per origin, longest sessions first where
/// messages are counted, then largest; queues ordered by their heads.
fn tail_queues<'a>(candidates: impl Iterator<Item = &'a Group>) -> Vec<Vec<&'a Group>> {
    fn longest_first(a: &Group, b: &Group) -> std::cmp::Ordering {
        (b.messages, b.bytes)
            .cmp(&(a.messages, a.bytes))
            .then_with(|| a.key.cmp(&b.key))
    }
    let mut by_origin: BTreeMap<&str, Vec<&Group>> = BTreeMap::new();
    for group in candidates {
        by_origin.entry(&group.origin).or_default().push(group);
    }
    let mut queues: Vec<Vec<&Group>> = by_origin
        .into_values()
        .map(|mut members| {
            members.sort_by(|a, b| longest_first(a, b));
            members
        })
        .collect();
    queues.sort_by(|a, b| longest_first(a[0], b[0]));
    queues
}

/// The draw where an index counted messages: the tail's longest sessions
/// count against their own stratum's share (origin, session-length band,
/// year), so each band's share of the sample follows the population's;
/// a tail session larger than its stratum's whole share is taken alone
/// and reported in `over_share`.
fn draw_by_length(
    groups: &[Group],
    rows: &[Row],
    target: u64,
    seed: u64,
    traced: &BTreeSet<String>,
) -> Draw {
    let (mut chosen, mut used) = take_traced(groups, traced);
    for export in pick_exports(rows, target) {
        used += export.bytes;
        chosen.push((Part::Export, export.rel.clone()));
    }
    let pool: Vec<&Group> = groups.iter().filter(|g| !traced.contains(&g.key)).collect();
    let mut left = shares(&pool, target.saturating_sub(used));
    let fits = |g: &Group| g.bytes <= target / TAIL_DIVISOR;
    let queues = tail_queues(pool.iter().copied().filter(|g| long_or_large(g) && fits(g)));
    let mut taken_tail: BTreeSet<String> = BTreeSet::new();
    let mut touched: BTreeSet<String> = BTreeSet::new();
    let mut over_share = Vec::new();
    // Longest first, each within half a group of what its stratum has left.
    for _ in 0..TAIL_PER_ORIGIN {
        for queue in &queues {
            let found = queue.iter().find(|g| {
                !taken_tail.contains(&g.key)
                    && left
                        .get(&g.stratum())
                        .copied()
                        .unwrap_or(0)
                        .saturating_mul(2)
                        >= g.bytes
            });
            if let Some(group) = found {
                take_tail(group, &mut left, &mut chosen, &mut touched, &mut taken_tail);
            }
        }
    }
    // An origin with sessions over 10,000 messages none of which fits its
    // share still gets one: its smallest such session, named as over its
    // share, rather than a sample without the longest band.
    for queue in &queues {
        let long: Vec<&&Group> = queue
            .iter()
            .filter(|g| g.messages.is_some_and(|m| m > 10_000))
            .collect();
        if long.is_empty() || long.iter().any(|g| taken_tail.contains(&g.key)) {
            continue;
        }
        let smallest = long
            .iter()
            .min_by(|a, b| a.bytes.cmp(&b.bytes).then_with(|| a.key.cmp(&b.key)))
            .expect("not empty");
        let stratum = smallest.stratum();
        let share = left.get(&stratum).copied().unwrap_or(0);
        over_share.push((stratum, smallest.key.clone(), smallest.bytes, share));
        take_tail(
            smallest,
            &mut left,
            &mut chosen,
            &mut touched,
            &mut taken_tail,
        );
    }
    let tail_left_out: Vec<(String, u64)> = pool
        .iter()
        .filter(|g| long_or_large(g) && !taken_tail.contains(&g.key))
        .map(|g| (g.key.clone(), g.bytes))
        .collect();
    let body_groups: Vec<&Group> = pool
        .into_iter()
        .filter(|g| !taken_tail.contains(&g.key) && fits(g))
        .collect();
    chosen.extend(
        body_quotas(&body_groups, &left, &touched, seed)
            .into_iter()
            .map(|key| (Part::Body, key)),
    );
    Draw {
        chosen,
        tail_left_out,
        over_share,
    }
}

pub fn draw(rows: &[Row], target: u64, seed: u64, traced: &BTreeSet<String>) -> Draw {
    let groups = inventory::groups(rows);
    if groups.iter().any(|g| g.messages.is_some()) {
        return draw_by_length(&groups, rows, target, seed, traced);
    }
    let (mut chosen, mut used) = take_traced(&groups, traced);
    // The tail takes the share of the size that large groups have in the
    // population, filled round by round: each origin's next largest group
    // that fits an eighth of the size, at most three per origin.
    let queues = tail_queues(
        groups
            .iter()
            .filter(|g| long_or_large(g) && !traced.contains(&g.key)),
    );
    let watched: u64 = groups.iter().map(|g| g.bytes).sum();
    let large_bytes: u64 = queues.iter().flatten().map(|g| g.bytes).sum();
    let mut budget = ((u128::from(target) * u128::from(large_bytes) / u128::from(watched.max(1)))
        as u64)
        .min((target as f64 * TAIL_MAX) as u64);
    let mut taken_tail: BTreeSet<&str> = BTreeSet::new();
    for _ in 0..TAIL_PER_ORIGIN {
        for queue in &queues {
            if let Some(group) = queue.iter().find(|g| {
                !taken_tail.contains(g.key.as_str())
                    && g.bytes <= target / TAIL_DIVISOR
                    && g.bytes <= budget
            }) {
                taken_tail.insert(&group.key);
                chosen.push((Part::Tail, group.key.clone()));
                used += group.bytes;
                budget -= group.bytes;
            }
        }
    }
    let tail_left_out: Vec<(String, u64)> = queues
        .iter()
        .flatten()
        .filter(|g| !taken_tail.contains(g.key.as_str()))
        .map(|g| (g.key.clone(), g.bytes))
        .collect();
    for export in pick_exports(rows, target) {
        used += export.bytes;
        chosen.push((Part::Export, export.rel.clone()));
    }
    // Without message counts the body draws from everything not taken
    // otherwise under the tail's size.
    let body_groups: Vec<&Group> = groups
        .iter()
        .filter(|g| !traced.contains(&g.key) && !taken_tail.contains(g.key.as_str()))
        .filter(|g| g.bytes < TAIL_MIN)
        .collect();
    chosen.extend(
        body(&body_groups, target.saturating_sub(used), seed)
            .into_iter()
            .map(|key| (Part::Body, key)),
    );
    Draw {
        chosen,
        tail_left_out,
        over_share: Vec::new(),
    }
}

/// The groups holding the files an append trace names (paths under home).
pub fn traced_groups(trace: &Path) -> Result<BTreeSet<String>, String> {
    Ok(super::appends::read_trace(trace)?
        .iter()
        .map(|event| inventory::group_of(&format!("home/{}", event.path)))
        .collect())
}

/// Copies one input: a database through SQLite's online backup, so a copy
/// holds committed rows in their own pages; any other file as a reflink
/// where the filesystem allows, with its times.
fn copy_input(source: &Path, destination: &Path, database: bool) -> Result<(), String> {
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    // Only a file that is SQLite is copied through its backup (a listing
    // may mark an origin's JSON files as databases too).
    let sqlite = database && {
        let mut magic = [0u8; 16];
        fs::File::open(source)
            .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut magic))
            .is_ok_and(|_| &magic == b"SQLite format 3\0")
    };
    let output = if sqlite {
        let target = destination.to_string_lossy().replace('\'', "''");
        Command::new("sqlite3")
            .arg("-readonly")
            .arg(source)
            .arg(format!(".backup '{target}'"))
            .output()
    } else {
        Command::new("cp")
            .args(["-R", "--reflink=auto", "--preserve=timestamps"])
            .arg(source)
            .arg(destination)
            .output()
    }
    .map_err(|e| e.to_string())?;
    if !output.status.success() {
        return Err(format!(
            "copy {}: {}",
            source.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(())
}

/// Where a population entry lies in a sample: at its own path, or for an
/// import item named by absolute path, in its own directory under
/// `imports/`. Format recognition can depend on the original basename.
pub fn copy_path(rel: &str) -> String {
    match rel.strip_prefix('/') {
        None => rel.to_owned(),
        Some(_) => {
            let name = Path::new(rel)
                .file_name()
                .map_or_else(|| "item".into(), |n| n.to_string_lossy().into_owned());
            format!(
                "imports/{}/{name}",
                &blake3::hash(rel.as_bytes()).to_hex()[..12]
            )
        }
    }
}

/// A copy's size and BLAKE3; for a directory, the total size of its files
/// and the hash of their paths, sizes and hashes in path order.
pub fn size_and_hash(path: &Path) -> Result<(u64, String), String> {
    if !path.is_dir() {
        let bytes = fs::metadata(path)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .len();
        return Ok((
            bytes,
            devkit::bench::hash_file(path).map_err(|e| e.to_string())?,
        ));
    }
    fn walk(dir: &Path, base: &Path, out: &mut Vec<(String, u64, String)>) -> Result<(), String> {
        for entry in fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
            let path = entry.map_err(|e| e.to_string())?.path();
            if path.is_dir() {
                walk(&path, base, out)?;
            } else {
                let rel = path
                    .strip_prefix(base)
                    .expect("under the base")
                    .to_string_lossy()
                    .into_owned();
                let bytes = fs::metadata(&path).map_err(|e| e.to_string())?.len();
                out.push((
                    rel,
                    bytes,
                    devkit::bench::hash_file(&path).map_err(|e| e.to_string())?,
                ));
            }
        }
        Ok(())
    }
    let mut files = Vec::new();
    walk(path, path, &mut files)?;
    files.sort();
    let mut hasher = blake3::Hasher::new();
    for (rel, bytes, hash) in &files {
        hasher.update(format!("{rel}\t{bytes}\t{hash}\n").as_bytes());
    }
    Ok((
        files.iter().map(|f| f.1).sum(),
        hasher.finalize().to_hex().to_string(),
    ))
}

/// The manifest's hash: over each entry's path, part, size and BLAKE3.
pub fn manifest_hash(entries: &[Value]) -> String {
    let mut lines: Vec<String> = entries
        .iter()
        .map(|e| {
            format!(
                "{}\t{}\t{}\t{}\n",
                e["rel"].as_str().unwrap_or_default(),
                e["part"].as_str().unwrap_or_default(),
                e["bytes"],
                e["blake3"].as_str().unwrap_or_default()
            )
        })
        .collect();
    lines.sort();
    blake3::hash(lines.concat().as_bytes()).to_hex().to_string()
}

/// Draws and copies a sample into `out/name`, which must not exist.
pub fn create(
    inventory_dir: &Path,
    target: u64,
    seed: u64,
    out: &Path,
    name: &str,
    trace: Option<&Path>,
) -> Result<Value, String> {
    let inventory = inventory::read(inventory_dir)?;
    let dir = out.join(name);
    if dir.exists() {
        return Err(format!(
            "{} exists; a sample is drawn once into a new directory",
            dir.display()
        ));
    }
    let traced = match trace {
        Some(trace) => traced_groups(trace)?,
        None => BTreeSet::new(),
    };
    let drawn = draw(&inventory.rows, target, seed, &traced);
    let part_of: BTreeMap<&str, Part> = drawn
        .chosen
        .iter()
        .map(|(part, key)| (key.as_str(), *part))
        .collect();
    let mut vanished = Vec::new();
    let mut entries = Vec::new();
    for row in &inventory.rows {
        let Some(part) = part_of.get(row.group.as_str()) else {
            continue;
        };
        let rel = copy_path(&row.rel);
        let destination = dir.join(&rel);
        let source = inventory.root.join(&row.rel);
        // A live population changes: a file gone since the inventory is
        // left out and counted.
        if !source.exists() {
            vanished.push(row.rel.clone());
            continue;
        }
        copy_input(&source, &destination, row.database)?;
        let (bytes, blake3) = size_and_hash(&destination)?;
        entries.push(json!({
            "rel": rel, "source": row.rel, "part": part.name(), "import_origin": row.import_origin, "group": row.group, "origin": row.origin,
            "era": row.era, "bytes": bytes, "population_bytes": row.bytes,
            "blake3": blake3, "database": row.database,
        }));
    }
    let hash = manifest_hash(&entries);
    let report = report(&inventory.rows, &entries, &drawn);
    let manifest = json!({
        "schema": SCHEMA, "name": name, "target_bytes": target, "seed": seed,
        "inventory_blake3": inventory.blake3, "population_root": inventory.root,
        "manifest_hash": hash, "report": report, "vanished_since_inventory": vanished, "entries": entries,
    });
    let path = dir.join("manifest.json");
    fs::write(
        &path,
        serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(json!({"sample": dir, "manifest_hash": hash, "report": manifest["report"]}))
}

/// Per part and per stratum, the sample against the population.
fn report(rows: &[Row], entries: &[Value], drawn: &Draw) -> Value {
    let mut parts: BTreeMap<&str, (u64, u64)> = BTreeMap::new();
    for entry in entries {
        let totals = parts
            .entry(entry["part"].as_str().unwrap_or_default())
            .or_default();
        totals.0 += 1;
        totals.1 += entry["bytes"].as_u64().unwrap_or(0);
    }
    let body_population: Vec<&Row> = rows.iter().filter(|r| !r.export).collect();
    let mut strata: BTreeMap<String, [u64; 2]> = BTreeMap::new();
    for row in &body_population {
        strata
            .entry(format!("{}@{}", row.origin, row.era))
            .or_default()[0] += row.bytes;
    }
    for entry in entries.iter().filter(|e| e["part"] != "export") {
        let key = format!(
            "{}@{}",
            entry["origin"].as_str().unwrap_or_default(),
            entry["era"].as_str().unwrap_or_default()
        );
        strata.entry(key).or_default()[1] += entry["bytes"].as_u64().unwrap_or(0);
    }
    let population_total: u64 = strata.values().map(|v| v[0]).sum::<u64>().max(1);
    let sample_total: u64 = strata.values().map(|v| v[1]).sum::<u64>().max(1);
    let mut bands: BTreeMap<&str, [u64; 4]> = BTreeMap::new();
    for row in &body_population {
        let band = bands.entry(inventory::size_band(row.bytes)).or_default();
        band[0] += 1;
        band[1] += row.bytes;
    }
    for entry in entries.iter().filter(|e| e["part"] != "export") {
        let bytes = entry["bytes"].as_u64().unwrap_or(0);
        let band = bands.entry(inventory::size_band(bytes)).or_default();
        band[2] += 1;
        band[3] += bytes;
    }
    json!({
        "parts": parts.into_iter().map(|(k, (files, bytes))| (k.to_owned(), json!({"files": files, "bytes": bytes}))).collect::<serde_json::Map<_, _>>(),
        "strata": strata.into_iter().map(|(k, [population, sample])| json!({
            "stratum": k, "population_bytes": population, "sample_bytes": sample,
            "population_share": population as f64 / population_total as f64,
            "sample_share": sample as f64 / sample_total as f64,
        })).collect::<Vec<_>>(),
        "size_bands": bands.into_iter().map(|(k, [pf, pb, sf, sb])| (k.to_owned(), json!({
            "population": {"files": pf, "bytes": pb}, "sample": {"files": sf, "bytes": sb},
        }))).collect::<serde_json::Map<_, _>>(),
        "session_length": session_length(rows, entries),
        "over_share": drawn.over_share.iter().map(|(stratum, group, bytes, share)| json!({
            "stratum": stratum, "group": group, "bytes": bytes, "share": share,
            "note": "one session larger than its stratum's whole share: the stratum is over-weighted by it",
        })).collect::<Vec<_>>(),
        "large_groups_left_out": drawn.tail_left_out.iter().map(|(k, b)| json!({"group": k, "bytes": b})).collect::<Vec<_>>(),
    })
}

/// Per origin and session-length band, the share of messages in the
/// population and in the sample (groups whose messages an index counted).
fn session_length(rows: &[Row], entries: &[Value]) -> Value {
    let chosen: BTreeSet<&str> = entries.iter().filter_map(|e| e["group"].as_str()).collect();
    let mut table: BTreeMap<(String, &'static str), [u64; 2]> = BTreeMap::new();
    for group in inventory::groups(rows) {
        let Some(messages) = group.messages.filter(|m| *m > 0) else {
            continue;
        };
        let cell = table
            .entry((group.origin.clone(), inventory::length_band(messages)))
            .or_default();
        cell[0] += messages;
        if chosen.contains(group.key.as_str()) {
            cell[1] += messages;
        }
    }
    let totals = table
        .values()
        .fold([0u64; 2], |a, c| [a[0] + c[0], a[1] + c[1]]);
    table
        .into_iter()
        .map(|((origin, band), [population, sample])| {
            json!({"origin": origin, "band": band,
                   "population_messages": population, "sample_messages": sample,
                   "population_share": population as f64 / totals[0].max(1) as f64,
                   "sample_share": sample as f64 / totals[1].max(1) as f64})
        })
        .collect()
}

/// A drawn sample as a workload reads it.
#[derive(Debug, Clone)]
pub struct Sample {
    pub dir: PathBuf,
    pub name: String,
    pub manifest_hash: String,
    pub files: usize,
    pub bytes: u64,
    /// Paths of the exports, under the sample directory.
    pub exports: Vec<String>,
    /// The origin an export is imported as, where its import names one.
    pub export_origins: BTreeMap<String, String>,
    /// Files and bytes from the source tree, before decoding or import.
    watched: BTreeMap<String, (u64, u64)>,
    /// Every entry's path and size.
    pub sizes: BTreeMap<String, u64>,
}

impl Sample {
    /// Stored replay has no home or exports. Identify the snapshot by its
    /// own archive metadata and report the stored population from status.
    pub(super) fn stored(dir: &Path) -> Result<Self, String> {
        // The archive identity stays the same across captures. Bind a
        // comparison to the input catalog and its committed log as well.
        let mut digest = blake3::Hasher::new();
        for name in ["archive.json", "inputs.db", "inputs.db-wal"] {
            let file = dir.join("archive").join(name);
            if name == "inputs.db-wal" && !file.try_exists().map_err(|e| e.to_string())? {
                continue;
            }
            digest.update(name.as_bytes());
            digest.update(
                devkit::bench::hash_file(&file)
                    .map_err(|e| e.to_string())?
                    .as_bytes(),
            );
        }
        let hash = digest.finalize().to_hex().to_string();
        Ok(Self {
            dir: dir.into(),
            name: "stored archive".into(),
            manifest_hash: hash,
            files: 0,
            bytes: 0,
            exports: Vec::new(),
            export_origins: BTreeMap::new(),
            watched: BTreeMap::new(),
            sizes: BTreeMap::new(),
        })
    }

    /// A whole `bench inventory` population, read where it lies: every row,
    /// no draw and no caps. Its files are not copied or hashed; files that
    /// change during a run are what a live population does.
    pub fn population(dir: &Path) -> Result<Sample, String> {
        let inventory = super::inventory::read(dir)?;
        let mut sizes = BTreeMap::new();
        let mut exports = Vec::new();
        let mut export_origins = BTreeMap::new();
        let mut watched = BTreeMap::<String, (u64, u64)>::new();
        for row in &inventory.rows {
            if row.export {
                exports.push(row.rel.clone());
                if let Some(origin) = &row.import_origin {
                    export_origins.insert(row.rel.clone(), origin.clone());
                }
            } else if row.rel.starts_with("home/") {
                let totals = watched.entry(row.origin.clone()).or_default();
                totals.0 += 1;
                totals.1 += row.bytes;
            }
            sizes.insert(row.rel.clone(), row.bytes);
        }
        Ok(Sample {
            dir: inventory.root,
            name: "population".into(),
            manifest_hash: inventory.blake3,
            files: sizes.len(),
            bytes: sizes.values().sum(),
            exports,
            export_origins,
            watched,
            sizes,
        })
    }

    /// Checks that the sample still contains the bytes recorded in its manifest.
    pub fn load(dir: &Path) -> Result<Sample, String> {
        let path = dir.join("manifest.json");
        let manifest: Value = serde_json::from_slice(
            &fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?,
        )
        .map_err(|e| format!("{}: {e}", path.display()))?;
        if manifest["schema"] != SCHEMA && manifest["schema"] != super::archive_sample::SCHEMA {
            return Err(format!("{} is not a {SCHEMA} manifest", path.display()));
        }
        let entries = manifest["entries"]
            .as_array()
            .ok_or("a manifest without entries")?;
        if manifest["manifest_hash"] != manifest_hash(entries) {
            return Err(format!(
                "{}: manifest hash does not match its entries",
                path.display()
            ));
        }
        let mut sizes = BTreeMap::new();
        let mut exports = Vec::new();
        let mut export_origins = BTreeMap::new();
        let mut watched = BTreeMap::<String, (u64, u64)>::new();
        for entry in entries {
            let rel = entry["rel"]
                .as_str()
                .ok_or("an entry without rel")?
                .to_owned();
            let bytes = entry["bytes"].as_u64().ok_or("an entry without bytes")?;
            let hash = entry["blake3"]
                .as_str()
                .ok_or("an entry without a BLAKE3 hash")?;
            let copy = dir.join(&rel);
            let (actual_bytes, actual_hash) = size_and_hash(&copy)?;
            if actual_bytes != bytes || actual_hash != hash {
                return Err(format!(
                    "{} is not the copy the manifest names; draw the sample again",
                    copy.display()
                ));
            }
            if entry["part"] == "export" {
                exports.push(rel.clone());
                if let Some(origin) = entry["import_origin"].as_str() {
                    export_origins.insert(rel.clone(), origin.to_owned());
                }
            } else if rel.starts_with("home/") {
                let origin = entry["origin"]
                    .as_str()
                    .ok_or("a watched file without an origin")?;
                let totals = watched.entry(origin.to_owned()).or_default();
                totals.0 += 1;
                totals.1 += bytes;
            }
            sizes.insert(rel, bytes);
        }
        Ok(Sample {
            dir: dir.to_owned(),
            name: manifest["name"].as_str().unwrap_or_default().to_owned(),
            manifest_hash: manifest["manifest_hash"]
                .as_str()
                .unwrap_or_default()
                .to_owned(),
            files: sizes.len(),
            bytes: sizes.values().sum(),
            exports,
            export_origins,
            watched,
            sizes,
        })
    }

    /// The last complete walk must account for at least the sample's watched
    /// files and source bytes per origin. The daemon may also create inputs.
    /// These totals detect omissions, not the identity of individual files.
    pub fn source_gaps(&self, status: &Value) -> Vec<Value> {
        fn rows(value: &Value) -> &[Value] {
            value.as_array().map_or(&[], Vec::as_slice)
        }
        let mut found = BTreeMap::<_, (u64, u64)>::new();
        for entry in rows(&status["sources"]["walks"]["machines"])
            .iter()
            .flat_map(|machine| rows(&machine["roots"]))
            .flat_map(|root| rows(&root["entries"]))
            .filter(|entry| entry["class"] == "collected")
        {
            if let Some(origin) = entry["origin"].as_str() {
                let (files, bytes) = found.entry(origin).or_default();
                *files += entry["files"].as_u64().unwrap_or_default();
                *bytes += entry["bytes"].as_u64().unwrap_or_default();
            }
        }
        let mut gaps = Vec::new();
        for (origin, &(files, bytes)) in &self.watched {
            let (seen, size) = found.get(origin.as_str()).copied().unwrap_or_default();
            if seen < files || size < bytes {
                gaps.push(json!({"origin": origin, "files": files, "bytes": bytes,
                                "collected_files": seen, "collected_bytes": size}));
            }
        }
        gaps
    }

    pub fn to_json(&self) -> Value {
        json!({"name": self.name, "manifest_hash": self.manifest_hash,
               "files": self.files, "bytes": self.bytes, "exports": self.exports.len()})
    }
}
