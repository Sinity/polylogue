//! Drawing a representative set of inputs from a census.
//!
//! A *unit* is what the draw takes or leaves whole. Sessions join one unit
//! when an input states messages of both (a resume or a subagent copying
//! history), when a resume or continuation link joins them, and when one
//! spawned or forked the other, unless the parent has more than
//! `ORCHESTRATOR` such children that are units of their own: such an
//! orchestrator would make one unit of thousands of sessions, so its
//! children are drawn apart from it. Each input joins the unit of the
//! sessions whose messages it states; an input stating messages of more
//! than `hub` sessions, or only events, or rows of several units joins the
//! unit holding most of its statements, and its statements of other units'
//! sessions are what the report counts as missing or extra. An input
//! stating nothing is a unit of its own. Members of one container are drawn
//! apart: one export package can be larger than a whole slice.
//!
//! The `tail` largest units by messages are always taken, since the work
//! of the largest connected component bounds memory and time in ways a
//! proportional draw would mostly miss. Every other unit is drawn with
//! probability `fraction` by systematic sampling within its origin: the
//! origin's units in order of size band (powers of two of their bytes,
//! then of their messages) and in a seeded order inside a band, one taken
//! from every 1/fraction consecutive ones from a seeded start. Each unit is equally likely to be taken and stands for
//! 1/fraction units (the tail for itself), and the largest units of each
//! origin are spread over the slice as evenly as its share allows.
use super::census::Census;
use super::distribution::{Weighted, compare_numeric, compare_shares};
use super::steps;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};

/// A parent with more spawned children than this, each a unit of its own,
/// is drawn apart from them.
pub const ORCHESTRATOR: usize = 20;
/// A unit holding more than this share of a slice's expected sessions is
/// taken whole.
const CLUSTER: f64 = 0.1;
/// Shares of sessions and messages differ by at most this much.
const TV_COUNTS: f64 = 0.05;
/// Shares of bytes differ by at most this much: single inputs of several
/// GB make byte shares of a few-percent slice coarse.
const TV_BYTES: f64 = 0.10;

/// What a draw took: each session's and input's weight, by index into the
/// census.
#[derive(Debug, Clone, Default)]
pub struct Selection {
    pub sessions: BTreeMap<usize, f64>,
    pub inputs: BTreeMap<usize, f64>,
    /// Each unit taken and its weight.
    pub units: Vec<(usize, f64)>,
    pub seed: u64,
}

impl Selection {
    pub fn everything(census: &Census, units: &Units) -> Self {
        Self {
            sessions: (0..census.sessions.len()).map(|i| (i, 1.0)).collect(),
            inputs: (0..census.inputs.len()).map(|i| (i, 1.0)).collect(),
            units: (0..units.list.len()).map(|u| (u, 1.0)).collect(),
            seed: 0,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Unit {
    pub inputs: Vec<usize>,
    pub sessions: Vec<usize>,
    pub bytes: u64,
    pub messages: u64,
    pub origin: String,
    pub key: String,
}

pub struct Units {
    pub list: Vec<Unit>,
    /// Sessions below a parent drawn apart from its children (an
    /// orchestrator): their lineage depth in a slice depends on whether the
    /// parent was drawn too.
    pub split: std::collections::HashSet<String>,
    pub of_session: Vec<usize>,
    pub of_input: Vec<usize>,
}

struct Find(Vec<usize>);
impl Find {
    fn root(&mut self, mut x: usize) -> usize {
        while self.0[x] != x {
            self.0[x] = self.0[self.0[x]];
            x = self.0[x];
        }
        x
    }
    fn join(&mut self, a: usize, b: usize) {
        let (a, b) = (self.root(a), self.root(b));
        if a != b {
            self.0[a.max(b)] = a.min(b);
        }
    }
}

impl Units {
    /// What a slice copies whole.
    pub fn of(census: &Census, hub: usize) -> Self {
        Self::connected(census, hub, true)
    }

    /// Sessions whose values depend on each other. One file stating many
    /// unrelated sessions, such as a dataset's single JSONL, has to be
    /// copied whole but does not make its sessions one observation.
    pub fn families(census: &Census, hub: usize) -> Self {
        Self::connected(census, hub, false)
    }

    fn connected(census: &Census, hub: usize, with_hub: bool) -> Self {
        let session_index: HashMap<&str, usize> = census
            .sessions
            .iter()
            .enumerate()
            .map(|(i, s)| (s.id.as_str(), i))
            .collect();
        let input_index: HashMap<&str, usize> = census
            .inputs
            .iter()
            .enumerate()
            .map(|(i, x)| (x.id.as_str(), i))
            .collect();
        let n = census.sessions.len();
        let node = |input: usize| n + input;
        let mut find = Find((0..n + census.inputs.len()).collect());
        // Per input: the sessions it states messages of, and all its
        // statements per session.
        let mut messages_of: Vec<Vec<usize>> = vec![Vec::new(); census.inputs.len()];
        let mut statements_of: Vec<Vec<(usize, u64)>> = vec![Vec::new(); census.inputs.len()];
        for edge in &census.edges {
            let (Some(&i), Some(&s)) = (
                input_index.get(edge.input.as_str()),
                session_index.get(edge.session.as_str()),
            ) else {
                continue;
            };
            if edge.messages > 0 {
                messages_of[i].push(s);
            }
            statements_of[i].push((s, edge.messages + edge.events));
        }
        let joins = |sessions: &Vec<usize>| !sessions.is_empty() && sessions.len() <= hub;
        for (i, sessions) in messages_of.iter().enumerate() {
            if joins(sessions) {
                for &s in sessions {
                    find.join(node(i), s);
                }
            }
        }
        let mut spawns = Vec::new();
        for link in &census.links {
            let (Some(&a), Some(&b)) = (
                session_index.get(link.parent.as_str()),
                session_index.get(link.child.as_str()),
            ) else {
                continue;
            };
            if matches!(link.kind.as_str(), "spawn" | "fork") {
                spawns.push((a, b));
            } else {
                find.join(a, b);
            }
        }
        let mut separate_children: HashMap<usize, usize> = HashMap::new();
        for &(a, b) in &spawns {
            if find.root(a) != find.root(b) {
                *separate_children.entry(a).or_default() += 1;
            }
        }
        let mut below: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut split_roots = Vec::new();
        for &(a, b) in &spawns {
            below.entry(a).or_default().push(b);
            if separate_children.get(&a).copied().unwrap_or(0) <= ORCHESTRATOR {
                find.join(a, b);
            } else {
                split_roots.push(b);
            }
        }
        let mut split = std::collections::HashSet::new();
        while let Some(s) = split_roots.pop() {
            if split.insert(census.sessions[s].id.clone()) {
                split_roots.extend(below.get(&s).into_iter().flatten().copied());
            }
        }
        // A session whose rows only hubs state comes with the hub stating
        // most of them, since nothing else can bring it into a slice.
        let mut joined = vec![false; n];
        let mut best_hub: Vec<Option<(u64, usize)>> = vec![None; n];
        for (i, statements) in statements_of.iter().enumerate() {
            let hub_input = !joins(&messages_of[i]);
            for &(s, count) in statements {
                if !hub_input && messages_of[i].contains(&s) {
                    joined[s] = true;
                } else if hub_input && best_hub[s].is_none_or(|(c, _)| count > c) {
                    best_hub[s] = Some((count, i));
                }
            }
        }
        for s in 0..n {
            if let (true, false, Some((_, i))) = (with_hub, joined[s], best_hub[s]) {
                find.join(node(i), s);
            }
        }
        for (i, statements) in statements_of.iter().enumerate() {
            if joins(&messages_of[i]) || statements.is_empty() {
                continue;
            }
            let mut per_root: BTreeMap<usize, u64> = BTreeMap::new();
            for &(s, count) in statements {
                *per_root.entry(find.root(s)).or_default() += count;
            }
            if let Some((&root, _)) = per_root
                .iter()
                .max_by_key(|(root, count)| (**count, std::cmp::Reverse(**root)))
            {
                find.join(node(i), root);
            }
        }
        let mut index_of_root: HashMap<usize, usize> = HashMap::new();
        let mut list: Vec<Unit> = Vec::new();
        let mut origin_bytes: Vec<BTreeMap<&str, u64>> = Vec::new();
        let mut unit_of =
            |root: usize, list: &mut Vec<Unit>, origin_bytes: &mut Vec<BTreeMap<&str, u64>>| {
                *index_of_root.entry(root).or_insert_with(|| {
                    list.push(Unit::default());
                    origin_bytes.push(BTreeMap::new());
                    list.len() - 1
                })
            };
        let mut of_session = vec![0; n];
        let mut of_input = vec![0; census.inputs.len()];
        for (s, session) in census.sessions.iter().enumerate() {
            let u = unit_of(find.root(s), &mut list, &mut origin_bytes);
            list[u].sessions.push(s);
            list[u].messages += session.messages;
            of_session[s] = u;
        }
        for (i, input) in census.inputs.iter().enumerate() {
            let u = unit_of(find.root(node(i)), &mut list, &mut origin_bytes);
            list[u].inputs.push(i);
            list[u].bytes += input.logical_bytes;
            *origin_bytes[u].entry(input.origin.as_str()).or_default() +=
                input.logical_bytes.max(1);
            of_input[i] = u;
        }
        for (u, unit) in list.iter_mut().enumerate() {
            unit.origin = origin_bytes[u]
                .iter()
                .max_by_key(|(_, b)| **b)
                .map(|(o, _)| o.to_string())
                .or_else(|| {
                    unit.sessions
                        .first()
                        .map(|&s| census.sessions[s].origin.clone())
                })
                .unwrap_or_default();
            // An input's ID follows the path it was stored from, so the
            // same sessions at another path would be drawn otherwise.
            let sessions = unit.sessions.iter();
            let inputs = unit.inputs.iter();
            unit.key = sessions
                .map(|&s| census.sessions[s].id.as_str())
                .min()
                .or_else(|| inputs.map(|&i| census.inputs[i].id.as_str()).min())
                .unwrap_or_default()
                .to_owned();
        }
        Units {
            list,
            split,
            of_session,
            of_input,
        }
    }
}

pub(super) fn rank(seed: u64, key: &str) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&seed.to_le_bytes());
    hasher.update(key.as_bytes());
    *hasher.finalize().as_bytes()
}

pub fn draw(units: &Units, fraction: f64, tail: usize, seed: u64) -> Selection {
    let mut order: Vec<usize> = (0..units.list.len()).collect();
    order.sort_by(|&a, &b| {
        let (a, b) = (&units.list[a], &units.list[b]);
        b.messages.cmp(&a.messages).then_with(|| a.key.cmp(&b.key))
    });
    // The largest units by messages are taken whole for themselves, and so
    // is any unit holding more than `CLUSTER` of the sessions a slice
    // expects: drawn at `fraction` it would stand alone for a tenth of the
    // archive's sessions, or be missing with them.
    let sessions: usize = units.list.iter().map(|u| u.sessions.len()).sum();
    let whole =
        |u: usize| units.list[u].sessions.len() as f64 > CLUSTER * fraction * sessions as f64;
    let certain: Vec<usize> = order
        .iter()
        .enumerate()
        .filter(|&(rank, &u)| rank < tail || whole(u))
        .map(|(_, &u)| u)
        .collect();
    let mut taken: Vec<(usize, f64)> = certain.iter().map(|&u| (u, 1.0)).collect();
    // Within each origin, units in order of size, ties in seeded order;
    // one taken from every 1/fraction consecutive units from a seeded start.
    let mut by_origin: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for &u in order.iter().filter(|u| !certain.contains(u)) {
        by_origin
            .entry(units.list[u].origin.as_str())
            .or_default()
            .push(u);
    }
    for (origin, members) in by_origin.iter_mut() {
        // Size bands, largest first; inside a band a seeded order, so no
        // regularity of the archive lines up with the sampling step.
        let band = |u: &Unit| {
            (
                64 - u.bytes.leading_zeros(),
                64 - u.messages.leading_zeros(),
            )
        };
        members.sort_by(|&a, &b| {
            let (ua, ub) = (&units.list[a], &units.list[b]);
            band(ub)
                .cmp(&band(ua))
                .then_with(|| rank(seed, &ua.key).cmp(&rank(seed, &ub.key)))
        });
        let start = rank(seed, origin);
        let uniform =
            u64::from_le_bytes(start[..8].try_into().expect("eight bytes")) as f64 / 2f64.powi(64);
        let step = 1.0 / fraction;
        let mut position = uniform * step;
        while (position as usize) < members.len() {
            taken.push((members[position as usize], step));
            position += step;
        }
    }
    let mut selection = Selection {
        seed,
        ..Selection::default()
    };
    for (u, weight) in taken {
        let unit = &units.list[u];
        selection
            .inputs
            .extend(unit.inputs.iter().map(|&i| (i, weight)));
        selection
            .sessions
            .extend(unit.sessions.iter().map(|&s| (s, weight)));
        selection.units.push((u, weight));
    }
    selection
}

/// The distributions of a selection's sessions, inputs and units, weighted
/// by what each stands for, and the statements its sessions lack or its
/// inputs bring of sessions it does not hold.
pub struct Distributions {
    pub(super) numeric: BTreeMap<String, Weighted>,
    pub(super) shares: BTreeMap<String, BTreeMap<String, f64>>,
    /// Per share, the weight each unit contributes to it.
    pub(super) share_units: BTreeMap<String, HashMap<usize, (f64, f64)>>,
    /// Per share and category, the units that have it.
    pub(super) support: BTreeMap<(String, String), HashSet<usize>>,
    totals: Value,
    actual: Value,
    completeness: Value,
}

/// The probabilities a census tabulates, in order.
pub(super) fn knots() -> Vec<f64> {
    let mut knots: Vec<f64> = (0..=100).map(|q| f64::from(q) / 100.0).collect();
    knots.extend([0.999, 0.9999]);
    knots.sort_by(f64::total_cmp);
    knots
}

/// The per-origin forms are reported for these.
fn per_origin(name: &str) -> bool {
    matches!(
        name,
        "session.messages"
            | "session.tool_calls"
            | "session.text_bytes"
            | "session.events"
            | "input.logical_bytes"
    )
}

pub fn distributions(
    census: &Census,
    units: &Units,
    selection: &Selection,
    split: &std::collections::HashSet<String>,
) -> Distributions {
    let mut numeric: BTreeMap<String, Weighted> = BTreeMap::new();
    let mut shares: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
    let mut share_units: BTreeMap<String, HashMap<usize, (f64, f64)>> = BTreeMap::new();
    let mut support: BTreeMap<(String, String), HashSet<usize>> = BTreeMap::new();
    let mut share = |name: &str, category: &str, value: f64, weight: f64, unit: usize| {
        support
            .entry((name.into(), category.into()))
            .or_default()
            .insert(unit);
        *shares
            .entry(name.into())
            .or_default()
            .entry(category.into())
            .or_default() += value;
        let entry = share_units
            .entry(name.into())
            .or_default()
            .entry(unit)
            .or_default();
        entry.0 += value;
        entry.1 = weight;
    };
    let mut put = |name: &str, origin: &str, value: f64, weight: f64, cluster: usize| {
        numeric
            .entry(name.to_owned())
            .or_default()
            .0
            .push((value, weight, cluster));
        if per_origin(name) {
            numeric
                .entry(format!("{origin}:{name}"))
                .or_default()
                .0
                .push((value, weight, cluster));
        }
    };
    let session_index: HashMap<&str, usize> = census
        .sessions
        .iter()
        .enumerate()
        .map(|(i, s)| (s.id.as_str(), i))
        .collect();
    let input_index: HashMap<&str, usize> = census
        .inputs
        .iter()
        .enumerate()
        .map(|(i, x)| (x.id.as_str(), i))
        .collect();
    let (mut wanted, mut missing, mut stated_statements, mut extra) = (0u64, 0u64, 0u64, 0u64);
    for edge in &census.edges {
        let n = edge.messages + edge.events;
        let has_input = input_index
            .get(edge.input.as_str())
            .is_some_and(|i| selection.inputs.contains_key(i));
        let has_session = session_index
            .get(edge.session.as_str())
            .is_some_and(|s| selection.sessions.contains_key(s));
        if has_session {
            wanted += n;
            if !has_input {
                missing += n;
            }
        }
        if has_input {
            stated_statements += n;
            if !has_session {
                extra += n;
            }
        }
    }
    let mut children: HashMap<usize, u64> = HashMap::new();
    for link in &census.links {
        let (Some(&a), Some(&b)) = (
            session_index.get(link.parent.as_str()),
            session_index.get(link.child.as_str()),
        ) else {
            continue;
        };
        // A link is counted with its child, which stands for its weight
        // of links whether or not the parent was drawn with it.
        if let Some(&w) = selection.sessions.get(&b) {
            share("link.kind", &link.kind, w, w, units.of_session[b]);
            if selection.sessions.contains_key(&a) {
                *children.entry(a).or_default() += 1;
            }
        }
    }
    // A session no input states rows of (an empty listing entry) is in the
    // index but no slice can bring it; both sides leave it out.
    let stated: std::collections::HashSet<&str> =
        census.edges.iter().map(|e| e.session.as_str()).collect();
    let mut unstated = 0u64;
    let mut split_depths = 0u64;
    let mut totals = [0.0f64; 6];
    let mut actual = [0u64; 6];
    for (&s, &w) in &selection.sessions {
        let session = &census.sessions[s];
        if !stated.contains(session.id.as_str()) {
            unstated += 1;
            continue;
        }
        let c = units.of_session[s];
        let o = session.origin.as_str();
        let m = session.messages as f64;
        totals[0] += w;
        totals[1] += w * m;
        totals[2] += w * session.tool_calls as f64;
        totals[3] += w * session.events as f64;
        actual[0] += 1;
        actual[1] += session.messages;
        actual[2] += session.tool_calls;
        actual[3] += session.events;
        put("session.messages", o, m, w, c);
        put("session.messages_by_message", o, m, w * m, c);
        put("session.tool_calls", o, session.tool_calls as f64, w, c);
        put("session.text_bytes", o, session.text_bytes as f64, w, c);
        put(
            "session.text_bytes_by_byte",
            o,
            session.text_bytes as f64,
            w * session.text_bytes as f64,
            c,
        );
        put("session.attachments", o, session.attachments as f64, w, c);
        put("session.events", o, session.events as f64, w, c);
        put("session.compactions", o, session.compactions as f64, w, c);
        match session.depth {
            Some(_) if split.contains(&session.id) => split_depths += 1,
            Some(depth) => put("session.lineage_depth", o, depth as f64, w, c),
            None => {}
        }
        if let Some(&n) = children.get(&s) {
            put("session.children", o, n as f64, w, c);
        }
        if session.messages > 0 {
            put(
                "session.tool_calls_per_message",
                o,
                session.tool_calls as f64 / m,
                w * m,
                c,
            );
        }
        let era = session
            .started_at
            .map(|ms| {
                super::super::inventory::era(super::super::inventory::year_month(
                    (ms.max(0) / 1000) as u64,
                ))
            })
            .unwrap_or_else(|| "unknown".into());
        for (name, value) in [("origin.sessions", w), ("origin.messages", w * m)] {
            share(name, &session.origin, value, w, c);
        }
        share("session.kind", &session.kind, w, w, c);
        share("era.messages", &era, w * m, w, c);
    }
    for (&i, &w) in &selection.inputs {
        let input = &census.inputs[i];
        let c = units.of_input[i];
        let b = input.logical_bytes as f64;
        totals[4] += w;
        totals[5] += w * b;
        actual[4] += 1;
        actual[5] += input.logical_bytes;
        put("input.logical_bytes", &input.origin, b, w, c);
        put("input.logical_bytes_by_byte", &input.origin, b, w * b, c);
        put(
            "input.revisions",
            &input.origin,
            input.revisions as f64,
            w,
            c,
        );
        put("input.chains", &input.origin, input.chains as f64, w, c);
        share("origin.logical_bytes", &input.origin, w * b, w, c);
        share(
            "input.compression",
            if input.compressed { "zstd" } else { "none" },
            w * b,
            w,
            c,
        );
    }
    for &(u, w) in &selection.units {
        let m = units.list[u].messages as f64;
        put("component.messages", "", m, w, u);
        put("component.messages_by_message", "", m, w * m, u);
    }
    let names = [
        "sessions",
        "messages",
        "tool_calls",
        "events",
        "inputs",
        "logical_bytes",
    ];
    let object = |values: &[f64]| -> Value {
        names
            .iter()
            .zip(values)
            .map(|(n, v)| (n.to_string(), json!(v)))
            .collect::<serde_json::Map<_, _>>()
            .into()
    };
    Distributions {
        numeric,
        shares,
        share_units,
        support,
        totals: object(&totals),
        actual: object(&actual.map(|v| v as f64)),
        completeness: json!({
            "statements_of_its_sessions": wanted,
            "missing_from_its_inputs": missing,
            "missing_share": missing as f64 / wanted.max(1) as f64,
            "statements_of_its_inputs": stated_statements,
            "of_sessions_it_lacks": extra,
            "extra_share": extra as f64 / stated_statements.max(1) as f64,
            "sessions_without_statements": unstated,
            "sessions_below_orchestrators": split_depths,
        }),
    }
}

/// Kish's effective number of units behind a share; units taken for
/// themselves alone are left out where others stand for more.
pub(super) fn effective(units: Option<&HashMap<usize, (f64, f64)>>) -> f64 {
    let units: Vec<(f64, f64)> = units
        .into_iter()
        .flat_map(|u| u.values().copied())
        .collect();
    let drawn = units.iter().any(|(_, w)| *w > 1.0);
    super::distribution::effective(
        units
            .iter()
            .filter(|(_, w)| !drawn || *w > 1.0)
            .map(|(total, _)| *total),
    )
}

impl Distributions {
    /// Adds what happens inside the selection's sessions and how many a
    /// unit has, per origin. A
    /// slice's draw is judged without these, so they are added only where a
    /// census is summarised or fitted.
    pub fn with_steps(mut self, census: &Census, units: &Units, selection: &Selection) -> Self {
        for (&s, &w) in &selection.sessions {
            let session = &census.sessions[s];
            let unit = units.of_session[s];
            let mut per_session: BTreeMap<&str, Weighted> = BTreeMap::new();
            for &(m, value, n) in &session.steps {
                let (measure, categories) = steps::MEASURES[usize::from(m)];
                let name = format!("{}:{measure}", session.origin);
                let weight = w * f64::from(n);
                if categories.is_empty() {
                    let v = steps::representative(value);
                    self.numeric
                        .entry(name)
                        .or_default()
                        .0
                        .push((v, weight, unit));
                    if let Some(step) = measure.strip_prefix("step.") {
                        per_session
                            .entry(step)
                            .or_default()
                            .0
                            .push((v, f64::from(n), unit));
                    }
                    continue;
                }
                let category = categories[usize::from(value)].to_owned();
                self.support
                    .entry((name.clone(), category.clone()))
                    .or_default()
                    .insert(unit);
                let entry = self
                    .share_units
                    .entry(name.clone())
                    .or_default()
                    .entry(unit)
                    .or_default();
                entry.0 += weight;
                entry.1 = w;
                *self
                    .shares
                    .entry(name)
                    .or_default()
                    .entry(category)
                    .or_default() += weight;
            }
            // One vote per session with an observation. Keep its family
            // for the effective count, even when many sessions share it.
            for (step, values) in per_session {
                if let Some(median) = values.quantile(0.5) {
                    self.numeric
                        .entry(format!("{}:session.median.{step}", session.origin))
                        .or_default()
                        .0
                        .push((median, w, unit));
                }
            }
        }
        for &(u, w) in &selection.units {
            let mut per_origin: BTreeMap<&str, u64> = BTreeMap::new();
            for &s in &units.list[u].sessions {
                *per_origin.entry(&census.sessions[s].origin).or_default() += 1;
            }
            for (origin, sessions) in per_origin {
                self.numeric
                    .entry(format!("{origin}:component.sessions"))
                    .or_default()
                    .0
                    .push((sessions as f64, w, u));
            }
        }
        self
    }

    /// `census.json`'s form: totals, per-origin totals and quantiles.
    pub fn to_json(&self) -> Value {
        let numeric: serde_json::Map<String, Value> = self
            .numeric
            .iter()
            .map(|(name, values)| {
                let sum: f64 = values.0.iter().map(|(v, w, _)| v * w).sum();
                let count: f64 = values.0.iter().map(|(_, w, _)| w).sum();
                let quantiles: Vec<Value> = values
                    .quantiles(&knots())
                    .into_iter()
                    .map(|(q, v)| json!([q, v]))
                    .collect();
                (
                    name.clone(),
                    json!({"count": count, "sum": sum, "quantiles": quantiles}),
                )
            })
            .collect();
        let mut origins: BTreeMap<String, serde_json::Map<String, Value>> = BTreeMap::new();
        for (share, field) in [
            ("origin.sessions", "sessions"),
            ("origin.messages", "messages"),
            ("origin.logical_bytes", "logical_bytes"),
        ] {
            for (origin, value) in self.shares.get(share).into_iter().flatten() {
                origins
                    .entry(origin.clone())
                    .or_default()
                    .insert(field.into(), json!(value));
            }
        }
        json!({"totals": self.totals, "origins": origins, "distributions": numeric,
               "shares": self.shares})
    }

    /// Every distribution of `sample` against this population's.
    pub fn compare(&self, sample: &Distributions) -> Value {
        let empty = Weighted::default();
        let mut checks = Vec::new();
        for (name, population) in &self.numeric {
            // Per-origin forms are judged only where the sample holds
            // enough independent units to say anything.
            let sample_values = sample.numeric.get(name).unwrap_or(&empty);
            let judged = !name.contains(':') || sample_values.effective_size() >= 30.0;
            let mut check = compare_numeric(name, population, sample_values);
            check["judged"] = json!(judged);
            checks.push(check);
        }
        let none = BTreeMap::new();
        for (name, population) in &self.shares {
            let floor = if matches!(name.as_str(), "origin.logical_bytes" | "input.compression") {
                TV_BYTES
            } else {
                TV_COUNTS
            };
            // A share carried by few units varies more than its items
            // suggest: the limit is the critical distance for the effective
            // numbers of units behind the share, at least the floor.
            let units = |d: &Distributions| effective(d.share_units.get(name));
            let population_units = self.share_units.get(name).map_or(0, HashMap::len) as f64;
            let limit = floor.max(super::distribution::ks_limit(
                units(sample),
                population_units,
            ));
            let mut check = compare_shares(
                name,
                population,
                sample.shares.get(name).unwrap_or(&none),
                limit,
            );
            check["effective_units"] =
                json!({"population": population_units, "sample": units(sample)});
            check["judged"] = json!(true);
            checks.push(check);
        }
        let failing: Vec<&str> = checks
            .iter()
            .filter(|c| c["judged"] == true && c["pass"] == false)
            .filter_map(|c| c["name"].as_str())
            .collect();
        json!({
            "pass": failing.is_empty(), "failing": failing,
            "population": self.totals, "sample_weighted": sample.totals, "sample_actual": sample.actual,
            "completeness": sample.completeness, "checks": checks,
        })
    }
}
