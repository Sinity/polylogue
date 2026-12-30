//! `bench fit`: a census's aggregates as a profile that can leave the
//! machine, and how well a profile describes sessions it was not made from.
//!
//! A profile has the census's own form (`polylogue-bench-census/1`), so
//! `bench synth` generates from it. It keeps a figure only where at least
//! `MIN_UNITS` independent units (families of sessions, `draw.rs`) support
//! it: a table ends at the largest value that many units reach, a category
//! fewer of them have joins `folded`, and an origin or a table with fewer
//! units is left out. Numbers have two significant digits. Half-years, the
//! only calendar fact of a census, are left out.
//!
//! The units are split by a seeded order; the profile is made from one part
//! and compared with the other. Values inside one unit depend on each other,
//! so every test counts units, not values, and a test too weak to notice a
//! difference of `BLIND` answers `too_few`, never `matches`. A comparison in
//! which no measure could be judged is `no_result`, and fails like one that
//! found a difference.
use super::census::Census;
use super::distribution::{Weighted, ks_distance, ks_limit};
use super::draw::{self, Distributions, Selection, Units};
use crate::bench::synth::Quantiles;
use serde_json::{Map, Value, json};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fs,
    path::{Path, PathBuf},
};

/// Units behind every figure of a profile.
pub const MIN_UNITS: usize = 5;
/// A test whose critical distance exceeds this says nothing.
const BLIND: f64 = 0.25;
/// Distances below this are no difference worth reporting, however many
/// units there are.
const FLOOR: f64 = 0.05;
/// Where categories with too little support go.
pub const FOLDED: &str = "folded";

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum SourceKind {
    /// A dataset its publisher licenses for this use.
    Public,
    /// Generated sessions.
    Synthetic,
    /// Sessions of one's own; keep the profile with them.
    Private,
}

#[derive(Debug, Clone, clap::Args)]
pub struct FitArgs {
    /// A `bench census` directory.
    #[arg(long)]
    pub census: PathBuf,
    /// The profile to write; it must not exist.
    #[arg(
        long,
        required_unless_present = "against",
        conflicts_with = "against",
        requires = "kind"
    )]
    pub out: Option<PathBuf>,
    /// Compare the census with this profile instead of making one. Fails
    /// when a measure differs or none could be judged.
    #[arg(long)]
    pub against: Option<PathBuf>,
    /// Where the census's sessions come from.
    #[arg(long, value_enum)]
    pub kind: Option<SourceKind>,
    /// The dataset's public name.
    #[arg(long, required_if_eq("kind", "public"))]
    pub dataset: Option<String>,
    /// The dataset's revision.
    #[arg(long, required_if_eq("kind", "public"))]
    pub revision: Option<String>,
    /// The dataset's license.
    #[arg(long, required_if_eq("kind", "public"))]
    pub license: Option<String>,
    /// The share of units kept out of the profile to judge it by.
    #[arg(long, default_value_t = 0.3)]
    pub holdout: f64,
    /// Which units are held out.
    #[arg(long, default_value_t = 1)]
    pub seed: u64,
}

/// Two significant digits.
pub fn round2(value: f64) -> f64 {
    if value == 0.0 || !value.is_finite() {
        return 0.0;
    }
    let scale = 10f64.powi(value.abs().log10().floor() as i32 - 1);
    if scale >= 1.0 {
        (value / scale).round() * scale
    } else {
        // Dividing by a whole power keeps the shortest decimal form.
        let inverse = scale.recip().round();
        (value * inverse).round() / inverse
    }
}

/// Every unit in one of two parts, by a seeded order of the units' keys.
fn split(units: &Units, holdout: f64, seed: u64) -> [Selection; 2] {
    let mut order: Vec<usize> = (0..units.list.len()).collect();
    order.sort_by_cached_key(|&u| draw::rank(seed, &units.list[u].key));
    let held = (holdout * order.len() as f64).round() as usize;
    let part = |units_taken: &[usize]| Selection {
        sessions: units_taken
            .iter()
            .flat_map(|&u| units.list[u].sessions.iter().map(|&s| (s, 1.0)))
            .collect(),
        inputs: units_taken
            .iter()
            .flat_map(|&u| units.list[u].inputs.iter().map(|&i| (i, 1.0)))
            .collect(),
        units: units_taken.iter().map(|&u| (u, 1.0)).collect(),
        seed,
    };
    [part(&order[held..]), part(&order[..held])]
}

/// The range of values at least `MIN_UNITS` units reach from each side.
fn supported(values: &Weighted) -> Option<(f64, f64)> {
    let mut of_unit: HashMap<usize, (f64, f64)> = HashMap::new();
    for (v, w, unit) in &values.0 {
        if *w > 0.0 {
            let range = of_unit.entry(*unit).or_insert((*v, *v));
            range.0 = range.0.min(*v);
            range.1 = range.1.max(*v);
        }
    }
    let nth = |mut ends: Vec<f64>, largest: bool| {
        ends.sort_by(f64::total_cmp);
        if largest {
            ends.reverse();
        }
        ends.get(MIN_UNITS - 1).copied()
    };
    let low = nth(of_unit.values().map(|r| r.0).collect(), false)?;
    let high = nth(of_unit.values().map(|r| r.1).collect(), true)?;
    Some((low.min(high), low.max(high)))
}

/// A selection's distributions as a profile.
fn profile(d: &Distributions) -> Value {
    // Only counted: a rare origin's name is itself a rare fact.
    let mut left_out = 0;
    let mut distributions = Map::new();
    let mut sums: BTreeMap<&str, (f64, f64)> = BTreeMap::new();
    for (name, values) in &d.numeric {
        let Some((low, high)) = supported(values) else {
            left_out += 1;
            continue;
        };
        let capped = Weighted(
            values
                .0
                .iter()
                .map(|(v, w, u)| (v.clamp(low, high), *w, *u))
                .collect(),
        );
        let count: f64 = capped.0.iter().map(|(_, w, _)| w).sum();
        let sum: f64 = capped.0.iter().map(|(v, w, _)| v * w).sum();
        sums.insert(name, (count, sum));
        let quantiles: Vec<Value> = capped
            .quantiles(&draw::knots())
            .into_iter()
            .map(|(q, v)| json!([q, round2(v)]))
            .collect();
        distributions.insert(
            name.clone(),
            json!({"count": round2(count), "sum": round2(sum),
                   "units": round2(capped.effective_size()), "quantiles": quantiles}),
        );
    }
    let mut shares = Map::new();
    let mut share_units = Map::new();
    for (name, categories) in &d.shares {
        if name == "era.messages" || name.starts_with("origin.") {
            continue;
        }
        let total: f64 = categories.values().sum();
        let mut kept: BTreeMap<&str, f64> = BTreeMap::new();
        for (category, value) in categories {
            let units = d
                .support
                .get(&(name.clone(), category.clone()))
                .map_or(0, HashSet::len);
            let category = if units >= MIN_UNITS { category } else { FOLDED };
            *kept.entry(category).or_default() += value / total;
        }
        if total <= 0.0 || kept.keys().all(|k| *k == FOLDED) {
            left_out += 1;
            continue;
        }
        let kept: BTreeMap<&str, f64> = kept.into_iter().map(|(k, v)| (k, round2(v))).collect();
        shares.insert(name.clone(), json!(kept));
        share_units.insert(
            name.clone(),
            json!(round2(draw::effective(d.share_units.get(name)))),
        );
    }
    // The totals are sums of the capped tables, so one huge session cannot
    // be read back from them.
    let fields = [
        ("messages", "session.messages"),
        ("tool_calls", "session.tool_calls"),
        ("events", "session.events"),
        ("logical_bytes", "input.logical_bytes"),
    ];
    let mut origins = Map::new();
    let mut totals: BTreeMap<&str, f64> = BTreeMap::new();
    let names: BTreeSet<&str> = sums
        .keys()
        .filter_map(|name| name.split_once(':').map(|(origin, _)| origin))
        .collect();
    for origin in names {
        let of = |name: &str| sums.get(format!("{origin}:{name}").as_str()).copied();
        let mut figures = BTreeMap::from([
            ("sessions", of("session.messages").map_or(0.0, |s| s.0)),
            ("inputs", of("input.logical_bytes").map_or(0.0, |s| s.0)),
        ]);
        for (field, name) in fields {
            figures.insert(field, of(name).map_or(0.0, |s| s.1));
        }
        for (field, value) in &mut figures {
            *value = round2(*value);
            *totals.entry(field).or_default() += *value;
        }
        origins.insert(origin.to_owned(), json!(figures));
    }
    json!({
        "schema": super::census::SCHEMA, "totals": totals, "origins": origins,
        "distributions": distributions, "shares": shares, "share_units": share_units,
        "folding": {"min_units": MIN_UNITS, "significant_digits": 2, "measures_left_out": left_out},
    })
}

/// A profile's table as evenly spaced draws, the way the generator reads it.
fn drawn_from(table: &Quantiles) -> Weighted {
    const POINTS: usize = 10_000;
    Weighted::unclustered((0..POINTS).map(|i| {
        let v = table.at((i as f64 + 0.5) / POINTS as f64);
        (round2(v), 1.0)
    }))
}

/// The Kolmogorov-Smirnov test's critical value at a level.
fn critical(level: f64) -> f64 {
    ((2.0 / level).ln() / 2.0).sqrt()
}

fn verdict(distance: f64, limit: f64) -> &'static str {
    // Few units can still show a large difference, but not agreement.
    if distance > limit.max(FLOOR) {
        "differs"
    } else if limit > BLIND {
        "too_few"
    } else {
        "matches"
    }
}

/// The table holding one value for each session of an origin.
const SESSIONS: &str = ":session.messages";

/// How sessions divide among the origins both sides have. An origin only one
/// side has is named by `origins`: the generator does not write them all.
fn origin_mix(
    profile: &Value,
    sessions: &Distributions,
    limit: impl Fn(f64, f64) -> f64,
) -> Option<Value> {
    // Per origin: sessions and units of the profile, then of the census.
    let mut both: BTreeMap<&str, [f64; 4]> = BTreeMap::new();
    for (name, table) in profile["distributions"].as_object()? {
        if let (Some(origin), Some(found)) =
            (name.strip_suffix(SESSIONS), sessions.numeric.get(name))
        {
            let own: f64 = found.0.iter().map(|(_, w, _)| w).sum();
            let figures = [
                table["count"].as_f64()?,
                table["units"].as_f64()?,
                own,
                found.effective_size(),
            ];
            both.insert(origin, figures);
        }
    }
    if both.len() < 2 {
        return None;
    }
    let sum = |i: usize| both.values().map(|f| f[i]).sum::<f64>();
    let totals = [sum(0), sum(1), sum(2), sum(3)];
    let gap = |f: &[f64; 4]| f[0] / totals[0] - f[2] / totals[2];
    let distance = both.values().map(|f| gap(f).abs()).sum::<f64>() / 2.0;
    let limit = limit(totals[3], totals[1]);
    let widest = both
        .iter()
        .max_by(|a, b| gap(a.1).abs().total_cmp(&gap(b.1).abs()))
        .map(|(o, f)| json!([o, round2(f[0] / totals[0]), round2(f[2] / totals[2])]));
    Some(json!({
        "measure": "origin.sessions", "verdict": verdict(distance, limit),
        "distance": round2(distance), "limit": round2(limit),
        "units": [totals[1], round2(totals[3])], "widest": widest,
    }))
}

/// The origins both sides have, and those only one has.
fn origins(rows: &[Value]) -> Value {
    let mut of: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for row in rows {
        let name = row["measure"]
            .as_str()
            .and_then(|m| m.strip_suffix(SESSIONS));
        if let (Some(origin), Some(verdict)) = (name, row["verdict"].as_str()) {
            let side = match verdict {
                "absent" => "only_in_profile",
                "not_in_profile" => "only_in_census",
                _ => "compared",
            };
            of.entry(side).or_default().insert(origin);
        }
    }
    json!(of)
}

/// Whether the rows show agreement, a difference or neither. Sessions of
/// unlike tools can have the same kinds and compression, so only a measure of
/// one origin shows agreement.
fn outcome(rows: &[Value]) -> &'static str {
    let of_origin = |r: &Value| r["measure"].as_str().is_some_and(|m| m.contains(':'));
    if rows.iter().any(|r| r["verdict"] == "differs") {
        "differs"
    } else if rows
        .iter()
        .any(|r| r["verdict"] == "matches" && of_origin(r))
    {
        "agrees"
    } else {
        "no_result"
    }
}

/// Every per-origin measure, and those of the whole population a profile
/// states, of `sessions` against a profile.
fn compare(profile: &Value, sessions: &Distributions) -> Result<Vec<Value>, String> {
    let compared = |name: &str| {
        (name.contains(':') && !name.contains("_by_"))
            || matches!(
                name,
                "link.kind"
                    | "session.kind"
                    | "session.children"
                    | "component.messages"
                    | "input.compression"
            )
    };
    let measures = ["distributions", "shares"]
        .iter()
        .filter_map(|part| profile[part].as_object())
        .flat_map(|part| part.keys())
        .filter(|name| compared(name))
        .count();
    // One chance in a hundred that a report of sessions like the profile's
    // names any difference, not one for each measure.
    let limit =
        |a: f64, b: f64| ks_limit(a, b) * critical(0.01 / measures.max(1) as f64) / critical(0.01);
    let mut rows: Vec<Value> = origin_mix(profile, sessions, limit).into_iter().collect();
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    for (name, table) in profile["distributions"].as_object().into_iter().flatten() {
        if !compared(name) {
            continue;
        }
        seen.insert(name);
        let expected = Quantiles::parse(table).map_err(|e| format!("{name}: {e}"))?;
        let units = table["units"].as_f64().ok_or(
            "not a profile: write one with `bench fit --census DIR --kind KIND --out FILE`",
        )?;
        let Some(values) = sessions.numeric.get(name) else {
            rows.push(json!({"measure": name, "verdict": "absent"}));
            continue;
        };
        // A sample outside a constant profile's range must still be
        // distinguishable. Cap only the quantiles we disclose, never
        // the observations used to test the distribution.
        let found = Weighted(
            values
                .0
                .iter()
                .map(|(v, w, u)| (round2(*v), *w, *u))
                .collect(),
        );
        let distance = ks_distance(&drawn_from(&expected), &found);
        let limit = limit(found.effective_size(), units);
        let bounds = supported(values);
        let ends = |q: f64| {
            let value = bounds
                .and_then(|(low, high)| found.quantile(q).map(|v| round2(v.clamp(low, high))));
            json!([round2(expected.at(q)), value])
        };
        rows.push(json!({
            "measure": name, "verdict": verdict(distance, limit), "distance": round2(distance),
            "limit": round2(limit), "units": [units, round2(found.effective_size())],
            "p50": ends(0.5), "p99": ends(0.99),
        }));
    }
    for (name, expected) in profile["shares"].as_object().into_iter().flatten() {
        if !compared(name) {
            continue;
        }
        seen.insert(name);
        let Some(found) = sessions.shares.get(name) else {
            rows.push(json!({"measure": name, "verdict": "absent"}));
            continue;
        };
        let total: f64 = found.values().sum();
        let share = |c: &str| expected[c].as_f64().unwrap_or(0.0);
        // Categories the profile folded are compared as one.
        let mut mine: BTreeMap<&str, f64> = BTreeMap::new();
        for (category, value) in found {
            let category = if expected.get(category).is_some() {
                category
            } else {
                FOLDED
            };
            *mine.entry(category).or_default() += value / total;
        }
        let keys: BTreeSet<&str> = expected
            .as_object()
            .into_iter()
            .flat_map(|e| e.keys().map(String::as_str))
            .chain(mine.keys().copied())
            .collect();
        let gap = |c: &str| share(c) - mine.get(c).copied().unwrap_or(0.0);
        let distance = keys.iter().map(|c| gap(c).abs()).sum::<f64>() / 2.0;
        let units = profile["share_units"][name].as_f64().ok_or(
            "not a profile: write one with `bench fit --census DIR --kind KIND --out FILE`",
        )?;
        let own = draw::effective(sessions.share_units.get(name));
        let limit = limit(own, units);
        let widest = keys
            .iter()
            .max_by(|a, b| gap(a).abs().total_cmp(&gap(b).abs()));
        rows.push(json!({
            "measure": name, "verdict": verdict(distance, limit), "distance": round2(distance),
            "limit": round2(limit), "units": [units, round2(own)],
            "widest": widest.map(|c| json!([c, share(c), round2(mine.get(c).copied().unwrap_or(0.0))])),
        }));
    }
    for name in sessions.numeric.keys().chain(sessions.shares.keys()) {
        if compared(name) && !seen.contains(name.as_str()) {
            rows.push(json!({"measure": name, "verdict": "not_in_profile"}));
        }
    }
    Ok(rows)
}

/// What a population generated from a profile can be asked, and the
/// measures each answer rests on.
const QUESTIONS: &[(&str, &[&str])] = &[
    (
        "session sizes",
        &[
            "session.messages",
            "session.tool_calls",
            "session.text_bytes",
        ],
    ),
    (
        "order of prompts, responses, calls and compactions",
        &[
            "step.kind",
            "step.after_prompt",
            "step.after_response",
            "step.after_call",
        ],
    ),
    ("sessions per family", &["component.sessions"]),
    ("length of runs of calls", &["step.call_run"]),
    (
        "idle time between steps",
        &[
            "step.gap_ms.prompt",
            "step.gap_ms.response",
            "step.gap_ms.call",
            "step.gap_ms.output",
        ],
    ),
    (
        "sizes of prompts, responses and call inputs",
        &[
            "step.text_bytes.prompt",
            "step.text_bytes.response",
            "step.text_bytes.call",
            "step.input_bytes",
        ],
    ),
    ("sizes of tool outputs", &["step.output_bytes"]),
    ("sizes of files", &["input.logical_bytes"]),
    ("failed and unanswered calls", &["call.outcome"]),
];
/// What the generator does not model, whatever the profile says.
const NEVER: &[&str] = &[
    "search relevance, vocabulary, compression and shared text: the words come from a fixed list",
    "Claude Code web, subagent, MCP and sandbox calls and Codex non-shell calls are represented by shell commands",
    "TraceLab provider mix, token counts, omitted character lengths and the contents behind reasoning markers",
    "how one step's size depends on the step before it",
    "sessions running at the same time, and times of day or year",
    "resume links: a generated resume copies its parent's records without naming the parent",
    "media, rewritten and growing files: use `bench case`",
    "the largest sessions: a profile ends where fewer than five units reach; use `bench case tail`",
];

/// For each origin and question, whether the profile was shown to hold.
fn answers(rows: &[Value]) -> Value {
    let by_name: HashMap<&str, &str> = rows
        .iter()
        .filter_map(|r| Some((r["measure"].as_str()?, r["verdict"].as_str()?)))
        .collect();
    let origins: BTreeSet<&str> = by_name
        .keys()
        .filter_map(|n| n.strip_suffix(":session.messages"))
        .collect();
    let mut answers = Map::new();
    for origin in origins {
        let of: Map<String, Value> = QUESTIONS
            .iter()
            .map(|(question, measures)| {
                let verdicts: Vec<Option<&str>> = measures
                    .iter()
                    .map(|m| by_name.get(format!("{origin}:{m}").as_str()).copied())
                    .collect();
                let answer = if verdicts.contains(&Some("differs")) {
                    "no"
                } else if verdicts.iter().all(|v| *v == Some("matches")) {
                    "yes"
                } else {
                    "unknown"
                };
                ((*question).to_owned(), json!(answer))
            })
            .collect();
        answers.insert(origin.to_owned(), of.into());
    }
    json!(answers)
}

/// The verdicts with each measure's distance, the answers they give, and
/// the full rows of what does not match.
fn report(rows: &[Value]) -> Value {
    let mut verdicts: BTreeMap<&str, BTreeMap<&str, &Value>> = BTreeMap::new();
    for row in rows {
        if let (Some(v), Some(m)) = (row["verdict"].as_str(), row["measure"].as_str()) {
            verdicts.entry(v).or_default().insert(m, &row["distance"]);
        }
    }
    let differing: Vec<&Value> = rows.iter().filter(|r| r["verdict"] == "differs").collect();
    json!({"outcome": outcome(rows), "origins": origins(rows), "verdicts": verdicts,
           "answers": answers(rows), "differing": differing})
}

/// Makes a profile or compares with one. The second value names the
/// measures that differ from the profile given with `--against`.
pub fn run(args: &FitArgs) -> Result<(Value, Vec<String>), String> {
    if !(args.holdout > 0.0 && args.holdout < 1.0) {
        return Err("--holdout is a share between 0 and 1, both excluded".into());
    }
    let census = Census::load(&args.census)?;
    let units = Units::families(&census, super::DEFAULT_HUB);
    let measured = |selection: &Selection| {
        draw::distributions(&census, &units, selection, &units.split)
            .with_steps(&census, &units, selection)
    };
    if let Some(path) = &args.against {
        let text = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let profile: Value =
            serde_json::from_slice(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        if profile["schema"] != super::census::SCHEMA {
            return Err(format!(
                "{} is not a profile; write one with `bench fit --census DIR --kind KIND --out FILE`",
                path.display()
            ));
        }
        let all = Selection::everything(&census, &units);
        let rows =
            compare(&profile, &measured(&all)).map_err(|e| format!("{}: {e}", path.display()))?;
        let differing = rows
            .iter()
            .filter(|r| r["verdict"] == "differs")
            .filter_map(|r| r["measure"].as_str().map(str::to_owned))
            .collect();
        return Ok((report(&rows), differing));
    }
    let (Some(out), Some(kind)) = (&args.out, args.kind) else {
        return Err("--out FILE with --kind, or --against PROFILE".into());
    };
    let [fitted, held] = split(&units, args.holdout, args.seed);
    let mut profile = profile(&measured(&fitted));
    if profile["origins"].as_object().is_none_or(Map::is_empty) {
        return Err(format!(
            "no origin has {MIN_UNITS} independent session families in the {} fitted; \
             nothing can be published from this census. Import more independent sessions \
             and take `bench census` again",
            fitted.units.len()
        ));
    }
    let mut rows = compare(&profile, &measured(&held))?;
    rows.retain(|row| row["verdict"] != "not_in_profile");
    let holdout = report(&rows);
    profile["provenance"] = json!({
        "kind": format!("{kind:?}").to_lowercase(), "dataset": args.dataset,
        "revision": args.revision, "license": args.license,
        "seed": args.seed, "holdout": args.holdout,
        "generator": concat!("xtask ", env!("CARGO_PKG_VERSION")),
    });
    profile["held_out"] = json!({"answers": holdout["answers"], "measures": rows});
    profile["not_modelled"] = json!(NEVER);
    write_new(out, &profile)?;
    Ok((
        json!({"profile": out, "units": {"fitted": fitted.units.len(), "held_out": held.units.len()},
               "origins": profile["origins"], "measures_left_out": profile["folding"]["measures_left_out"],
               "verdicts": holdout["verdicts"], "answers": holdout["answers"],
               "differing": holdout["differing"]}),
        Vec::new(),
    ))
}

fn write_new(path: &Path, value: &Value) -> Result<(), String> {
    use std::io::Write as _;
    let text = serde_json::to_vec_pretty(value).map_err(|e| e.to_string())?;
    fs::File::create_new(path)
        .and_then(|mut file| file.write_all(&text))
        .map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests;
