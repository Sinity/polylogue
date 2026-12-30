//! `bench synth`: a synthetic population shaped like a census of a real
//! index, written as a source sample (`polylogue-bench-sample/1`) that the
//! workloads read like a drawn one.
//!
//! The census (`polylogue-bench-census/1`) holds only aggregates: totals per
//! origin, quantile tables of per-session, per-component and per-input
//! figures, and category shares. Each generated session draws its counts by
//! inverse-CDF interpolation of the origin's table (log-linear between knots
//! with positive values, so heavy tails stay heavy; the top knot is the
//! census's largest). One uniform per session drives most of its figures, so
//! long sessions also have more calls, text and events, while each figure's
//! own distribution stays the table's.
//!
//! Claude Code, Codex and ChatGPT sessions and hook spool events are
//! written with neutral generated text. TraceLab rounds omit text. Every
//! other origin of the census is listed in the manifest's `not_generated`
//! with what it would have contributed, and the manifest's `calibration`
//! puts the quantiles of what was drawn beside the census's. Where the
//! census has the steps of an origin's sessions, their order, timing and
//! sizes follow it (`sequence.rs`).
use super::{
    inventory,
    sample::{self, Part},
};
use serde_json::{Map, Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

mod chatgpt;
mod claude_code;
mod codex;
mod hooks;
mod sequence;
pub(crate) mod text;
mod tracelab;

pub const CENSUS_SCHEMA: &str = "polylogue-bench-census/1";
/// The origin hook spool events are indexed under. Its lines attach events
/// to other origins' sessions and make none of their own.
pub const HOOK_SPOOL: &str = "hook-spool";
/// The chance that one of a session's figures uses the session's own
/// uniform rather than a fresh one. Either way each figure's marginal
/// distribution is the census's.
const COUPLING: f64 = 0.8;
/// Generated sessions start in this window: 2025-01-01T00:00:00Z and the
/// 540 days after it.
const WINDOW_START_MS: i64 = 1_735_689_600_000;
const WINDOW_MS: u64 = 540 * 86_400_000;
/// Approximate encoded bytes a message adds besides its text, used with the
/// census's logical bytes to size tool outputs.
const CLAUDE_MESSAGE_OVERHEAD: u64 = 700;
const CODEX_MESSAGE_OVERHEAD: u64 = 250;
/// The chance a child's parent is its component's root rather than the
/// latest session that can have children.
const ROOT_PARENT: f64 = 0.97;

#[derive(Debug, Clone, clap::Args)]
pub struct SynthArgs {
    /// A census (`polylogue-bench-census/1`) of the index to imitate.
    #[arg(long)]
    pub census: PathBuf,
    /// Sessions as a fraction of the census's (1 is the census's size).
    #[arg(
        long,
        required_unless_present = "sessions",
        conflicts_with = "sessions"
    )]
    pub scale: Option<f64>,
    /// Sessions across all of the census's origins; each origin keeps its
    /// share.
    #[arg(long)]
    pub sessions: Option<u64>,
    #[arg(long, default_value_t = 1)]
    pub seed: u64,
    /// The population is written to OUT/NAME, which must not exist.
    #[arg(long)]
    pub out: PathBuf,
    /// The population's directory name (default: synth-seedSEED-SESSIONS).
    #[arg(long)]
    pub name: Option<String>,
    /// Give one session every figure at the census's largest value, in the
    /// origin whose longest session is longest.
    #[arg(long)]
    pub keep_largest: bool,
    /// Refuse to write more logical bytes than this.
    #[arg(long, default_value = "20G", value_parser = sample::parse_size)]
    pub max_bytes: u64,
}

/// An origin's or the census's totals.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Figures {
    pub sessions: u64,
    pub messages: u64,
    pub tool_calls: u64,
    pub events: u64,
    pub inputs: u64,
    pub logical_bytes: u64,
}

impl Figures {
    fn parse(value: &Value) -> Self {
        // Counts may be written as integers or as whole floats.
        let n = |key: &str| whole(&value[key]);
        Self {
            sessions: n("sessions"),
            messages: n("messages"),
            tool_calls: n("tool_calls"),
            events: n("events"),
            inputs: n("inputs"),
            logical_bytes: n("logical_bytes"),
        }
    }
}

fn whole(value: &Value) -> u64 {
    value
        .as_u64()
        .or_else(|| {
            value
                .as_f64()
                .filter(|f| *f >= 0.0)
                .map(|f| f.round() as u64)
        })
        .unwrap_or(0)
}

/// A quantile table: `(probability, value)` knots in probability order, the
/// last being the largest value.
#[derive(Debug, Clone, PartialEq)]
pub struct Quantiles {
    pub count: u64,
    pub sum: f64,
    pub knots: Vec<(f64, f64)>,
}

impl Quantiles {
    /// The value at probability `u`: between two positive knots on a
    /// logarithmic scale, otherwise linearly.
    pub fn at(&self, u: f64) -> f64 {
        let knots = &self.knots;
        let Some(&(first, _)) = knots.first() else {
            return 0.0;
        };
        let last = knots[knots.len() - 1].0;
        let u = u.clamp(first, last);
        let i = knots.partition_point(|(p, _)| *p <= u).saturating_sub(1);
        let Some(&(p1, v1)) = knots.get(i + 1) else {
            return knots[i].1;
        };
        let (p0, v0) = knots[i];
        if p1 <= p0 {
            return v1;
        }
        let t = (u - p0) / (p1 - p0);
        if v0 == v1 {
            v0
        } else if v0 > 0.0 && v1 > 0.0 {
            (v0.ln() + t * (v1.ln() - v0.ln())).exp()
        } else {
            v0 + t * (v1 - v0)
        }
    }

    /// A whole count drawn at `u`.
    pub fn count_at(&self, u: f64) -> u64 {
        (self.at(u) + 0.5).floor().max(0.0) as u64
    }

    pub fn max(&self) -> f64 {
        self.knots.last().map_or(0.0, |k| k.1)
    }

    pub fn parse(value: &Value) -> Result<Self, String> {
        let knots = value["quantiles"]
            .as_array()
            .ok_or("a distribution without quantiles")?
            .iter()
            .map(|knot| match knot.as_array().map(Vec::as_slice) {
                Some([p, v]) => Ok((
                    p.as_f64().ok_or("a quantile's probability")?,
                    v.as_f64().ok_or("a quantile's value")?,
                )),
                _ => Err("a quantile is [probability, value]"),
            })
            .collect::<Result<Vec<_>, _>>()?;
        if knots.windows(2).any(|w| w[1].0 < w[0].0 || w[1].1 < w[0].1) {
            return Err("quantiles must not decrease".into());
        }
        Ok(Self {
            count: whole(&value["count"]),
            sum: value["sum"].as_f64().unwrap_or(0.0),
            knots,
        })
    }

    /// The quantiles of `values` at the probabilities of `like`, or at the
    /// census's usual ones.
    fn of(values: &mut [u64], like: Option<&Quantiles>) -> Value {
        values.sort_unstable();
        let probabilities: Vec<f64> = match like {
            Some(q) => q.knots.iter().map(|k| k.0).collect(),
            None => vec![
                0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999, 0.9999, 1.0,
            ],
        };
        let quantiles: Vec<Value> = probabilities
            .iter()
            .map(|p| match values.len() {
                0 => json!([p, null]),
                n => {
                    let rank = ((p * n as f64).ceil() as usize).clamp(1, n);
                    json!([p, values[rank - 1]])
                }
            })
            .collect();
        json!({"count": values.len(), "sum": values.iter().sum::<u64>(), "quantiles": quantiles})
    }
}

/// A census as the generator reads it.
#[derive(Debug, Clone)]
pub struct Census {
    pub totals: Figures,
    pub origins: BTreeMap<String, Figures>,
    pub distributions: BTreeMap<String, Quantiles>,
    pub shares: BTreeMap<String, BTreeMap<String, f64>>,
    raw_distributions: Map<String, Value>,
}

impl Census {
    pub fn parse(value: &Value) -> Result<Self, String> {
        if value["schema"] != CENSUS_SCHEMA {
            return Err(format!("not a {CENSUS_SCHEMA} census"));
        }
        let origins = value["origins"]
            .as_object()
            .ok_or("a census without origins")?
            .iter()
            .map(|(k, v)| (k.clone(), Figures::parse(v)))
            .collect();
        let raw_distributions = value["distributions"]
            .as_object()
            .cloned()
            .unwrap_or_default();
        let distributions = raw_distributions
            .iter()
            .map(|(k, v)| {
                Ok((
                    k.clone(),
                    Quantiles::parse(v).map_err(|e| format!("{k}: {e}"))?,
                ))
            })
            .collect::<Result<_, String>>()?;
        let shares = value["shares"]
            .as_object()
            .map(|shares| {
                shares
                    .iter()
                    .map(|(name, weights)| {
                        let weights = weights
                            .as_object()
                            .map(|w| {
                                w.iter()
                                    .filter_map(|(k, v)| Some((k.clone(), v.as_f64()?)))
                                    .collect()
                            })
                            .unwrap_or_default();
                        (name.clone(), weights)
                    })
                    .collect()
            })
            .unwrap_or_default();
        let totals = Figures::parse(&value["totals"]);
        if totals.sessions == 0 {
            return Err("a census without sessions".into());
        }
        Ok(Self {
            totals,
            origins,
            distributions,
            shares,
            raw_distributions,
        })
    }

    pub fn read(path: &Path) -> Result<(Self, String), String> {
        let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let value: Value =
            serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        let census = Self::parse(&value).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok((census, blake3::hash(&bytes).to_hex().to_string()))
    }

    /// The origin's own table, else the census-wide one.
    pub fn distribution(&self, origin: &str, name: &str) -> Option<&Quantiles> {
        self.distributions
            .get(&format!("{origin}:{name}"))
            .or_else(|| self.distributions.get(name))
    }

    fn origin(&self, origin: Origin) -> Figures {
        self.origins.get(origin.name()).copied().unwrap_or_default()
    }
}

/// The origins the generator writes sessions for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Origin {
    ClaudeCode,
    Codex,
    ChatGpt,
    TraceLab,
}

impl Origin {
    pub const ALL: [Origin; 4] = [
        Origin::ClaudeCode,
        Origin::Codex,
        Origin::ChatGpt,
        Origin::TraceLab,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Origin::ClaudeCode => "claude-code",
            Origin::Codex => "codex",
            Origin::ChatGpt => "chatgpt",
            Origin::TraceLab => "tracelab",
        }
    }
}

/// How a session came about.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// A session started by a person.
    Main,
    /// A Claude Code subagent in `<session>/subagents/agent-<id>.jsonl`.
    Subagent,
    /// A Claude Code session whose file starts with a copy of its parent's.
    Resume,
    /// A Codex thread forked from its parent (`forked_from_id`).
    Fork,
    /// A Codex thread spawned by its parent (`parent_thread_id`).
    Spawn,
}

impl Kind {
    /// The session kind the census's `session.kind` share names.
    pub fn session_kind(self) -> &'static str {
        match self {
            Kind::Subagent | Kind::Spawn => "subagent",
            Kind::Main | Kind::Resume | Kind::Fork => "main",
        }
    }
}

/// One session to write, with the figures drawn for it.
#[derive(Debug, Clone, PartialEq)]
pub struct Session {
    /// The native ID: a file stem, thread or conversation ID.
    pub native: String,
    pub kind: Kind,
    /// The parent's index in its component; `None` for the root.
    pub parent: Option<usize>,
    /// The census link kind this child was drawn as.
    pub link: Option<String>,
    /// Own messages, not counting a copied prefix.
    pub messages: u64,
    pub tool_calls: u64,
    /// Bytes of text and thinking blocks.
    pub text_bytes: u64,
    pub compactions: u64,
    /// Hook spool events for the session.
    pub events: u64,
    pub start_ms: i64,
}

/// Sessions connected by lineage, the root first and every parent before
/// its children.
#[derive(Debug, Clone, PartialEq)]
pub struct Component {
    pub origin: Origin,
    pub sessions: Vec<Session>,
}

impl Component {
    fn depth(&self, mut index: usize) -> u64 {
        let mut depth = 0;
        while let Some(parent) = self.sessions[index].parent {
            depth += 1;
            index = parent;
        }
        depth
    }
}

/// What to generate.
#[derive(Debug, Clone)]
pub struct Plan {
    pub seed: u64,
    pub scale: f64,
    pub components: Vec<Component>,
    /// Mean bytes of a tool output, per origin, from the census's logical
    /// bytes less its text and message overhead.
    pub tool_output_mean: BTreeMap<Origin, u64>,
    /// The chance a Codex rollout is written compressed, so compressed
    /// bytes take the census's `input.compression` share.
    pub codex_zstd: f64,
    /// The order, timing and sizes of steps, per origin the census has
    /// them for.
    pub sequences: BTreeMap<Origin, sequence::Sequence>,
}

impl Plan {
    fn steps(&self, origin: Origin) -> sequence::Steps<'_> {
        sequence::Steps(self.sequences.get(&origin))
    }
}

/// A seeded generator: SplitMix64 from a BLAKE3 of the seed and a stream
/// name, so each stream is independent of the order others are used in.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64, stream: &str) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&seed.to_le_bytes());
        hasher.update(stream.as_bytes());
        let hash = hasher.finalize();
        Self(u64::from_le_bytes(
            hash.as_bytes()[..8].try_into().expect("eight bytes"),
        ))
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn below(&mut self, n: u64) -> u64 {
        if n == 0 { 0 } else { self.next_u64() % n }
    }

    /// An index drawn by weight; the first when all weights are zero.
    pub fn pick(&mut self, weights: &[f64]) -> usize {
        let total: f64 = weights.iter().sum();
        if total <= 0.0 {
            return 0;
        }
        let mut at = self.unit() * total;
        for (i, w) in weights.iter().enumerate() {
            if at < *w {
                return i;
            }
            at -= w;
        }
        weights.len() - 1
    }

    pub fn hex(&mut self, digits: usize) -> String {
        let mut out = String::with_capacity(digits + 16);
        while out.len() < digits {
            out.push_str(&format!("{:016x}", self.next_u64()));
        }
        out.truncate(digits);
        out
    }

    /// A UUID of the given version, in its usual text form.
    pub fn uuid(&mut self, version: char) -> String {
        let h = self.hex(32);
        format!(
            "{}-{}-{version}{}-8{}-{}",
            &h[..8],
            &h[8..12],
            &h[13..16],
            &h[17..20],
            &h[20..]
        )
    }
}

/// The plan for `sessions` sessions across the census's origins.
pub fn plan(census: &Census, sessions: u64, seed: u64, keep_largest: bool) -> Plan {
    let scale = sessions as f64 / census.totals.sessions as f64;
    let largest_in = keep_largest
        .then(|| {
            Origin::ALL
                .into_iter()
                .filter(|o| census.origin(*o).sessions > 0)
                .max_by(|a, b| {
                    let top = |o: &Origin| {
                        census
                            .distribution(o.name(), "session.messages")
                            .map_or(0.0, Quantiles::max)
                    };
                    top(a).total_cmp(&top(b)).then(b.cmp(a))
                })
        })
        .flatten();
    let links: Vec<(String, f64)> = census
        .shares
        .get("link.kind")
        .map(|s| {
            s.iter()
                .filter(|(kind, _)| *kind != super::archive_sample::FOLDED)
                .map(|(k, v)| (k.clone(), *v))
                .collect::<Vec<_>>()
        })
        .filter(|links| !links.is_empty())
        .unwrap_or_else(|| vec![("spawn".into(), 1.0), ("resume".into(), 1.0)]);
    let sequences: BTreeMap<Origin, sequence::Sequence> = Origin::ALL
        .into_iter()
        .filter_map(|o| Some((o, sequence::Sequence::of(census, o)?)))
        .collect();
    let mut components = Vec::new();
    for origin in Origin::ALL {
        let figures = census.origin(origin);
        if figures.sessions == 0 {
            continue;
        }
        let target = ((scale * figures.sessions as f64).round() as u64).max(1);
        let mut rng = Rng::new(seed, &format!("plan/{}", origin.name()));
        let mut made = 0;
        let mut force = largest_in == Some(origin);
        let steps = sequence::Steps(sequences.get(&origin));
        while made < target {
            let size = match origin {
                Origin::ChatGpt | Origin::TraceLab => 1,
                _ => component_size(census, origin, &mut rng).min(target - made),
            };
            components.push(component(
                census, origin, &steps, size, &links, &mut rng, force,
            ));
            force = false;
            made += size;
        }
    }
    let codex = census.origin(Origin::Codex).logical_bytes;
    let compression = census.shares.get("input.compression");
    let zstd = compression
        .and_then(|s| s.get("zstd"))
        .copied()
        .unwrap_or(0.0);
    let all: f64 = compression.map_or(0.0, |s| s.values().sum());
    let codex_zstd = if codex == 0 || all <= 0.0 {
        0.0
    } else {
        (zstd / all * census.totals.logical_bytes as f64 / codex as f64).clamp(0.0, 1.0)
    };
    let tool_output_mean = Origin::ALL
        .into_iter()
        .map(|origin| {
            let f = census.origin(origin);
            // Only the origin's own table sums the origin's figures; a total
            // the origin summary leaves out comes from that table's sum.
            let own_sum = |name: &str| {
                census
                    .distributions
                    .get(&format!("{}:{name}", origin.name()))
                    .map_or(0, |q| q.sum.round() as u64)
            };
            let or_sum = |total: u64, name: &str| if total > 0 { total } else { own_sum(name) };
            let text = own_sum("session.text_bytes");
            let overhead = match origin {
                Origin::ClaudeCode => CLAUDE_MESSAGE_OVERHEAD,
                _ => CODEX_MESSAGE_OVERHEAD,
            } * or_sum(f.messages, "session.messages");
            let rest = f.logical_bytes.saturating_sub(text + overhead);
            let mean = match or_sum(f.tool_calls, "session.tool_calls") {
                0 => 64,
                calls => rest / calls,
            };
            (origin, mean.clamp(16, 1 << 20))
        })
        .collect();
    Plan {
        seed,
        scale,
        components,
        tool_output_mean,
        codex_zstd,
        sequences,
    }
}

/// Sessions in one component: from the census's `component.sessions` table
/// when it has one, else a root that is a parent with the chance the census's
/// parents have among its roots, with children drawn from `session.children`.
fn component_size(census: &Census, origin: Origin, rng: &mut Rng) -> u64 {
    if let Some(sizes) = census.distribution(origin.name(), "component.sessions") {
        return sizes.count_at(rng.unit()).max(1);
    }
    let Some(children) = census.distribution(origin.name(), "session.children") else {
        return 1;
    };
    let roots = (census.totals.sessions as f64 - children.sum).max(1.0);
    let parent_chance = (children.count as f64 / roots).min(1.0);
    if rng.unit() < parent_chance {
        1 + children.count_at(rng.unit()).max(1)
    } else {
        1
    }
}

fn component(
    census: &Census,
    origin: Origin,
    steps: &sequence::Steps<'_>,
    size: u64,
    links: &[(String, f64)],
    rng: &mut Rng,
    largest: bool,
) -> Component {
    let weights: Vec<f64> = links.iter().map(|l| l.1).collect();
    let mut sessions: Vec<Session> = Vec::new();
    for index in 0..size as usize {
        let (kind, link, parent) = if index == 0 {
            (Kind::Main, None, None)
        } else {
            let link = links[rng.pick(&weights)].0.clone();
            let kind = match (origin, link.as_str()) {
                (Origin::ClaudeCode, "spawn") => Kind::Subagent,
                (Origin::ClaudeCode, _) => Kind::Resume,
                (_, "spawn") => Kind::Spawn,
                _ => Kind::Fork,
            };
            // A Claude Code subagent or resume continues a session a person
            // started or resumed, not a subagent.
            let eligible: Vec<usize> = (0..index)
                .filter(|i| origin != Origin::ClaudeCode || sessions[*i].kind != Kind::Subagent)
                .collect();
            // Nearly all children belong to the root; a few continue a
            // later session, which makes deeper lineage.
            let parent = if rng.unit() < ROOT_PARENT {
                eligible[0]
            } else {
                eligible[eligible.len() - 1]
            };
            (kind, Some(link), Some(parent))
        };
        let start_ms = match parent {
            None => WINDOW_START_MS + rng.below(WINDOW_MS) as i64,
            Some(p) => sessions[p].start_ms + 60_000 + rng.below(3 * 86_400_000) as i64,
        };
        let native = match (origin, kind) {
            (Origin::ClaudeCode, Kind::Subagent) => format!("agent-a{}", rng.hex(16)),
            (Origin::Codex, _) => rng.uuid('7'),
            _ => rng.uuid('4'),
        };
        let mut session = Session {
            native,
            kind,
            parent,
            link,
            messages: 0,
            tool_calls: 0,
            text_bytes: 0,
            compactions: 0,
            events: 0,
            start_ms,
        };
        draw(
            census,
            origin,
            steps,
            rng,
            largest && index == 0,
            &mut session,
        );
        sessions.push(session);
    }
    Component { origin, sessions }
}

/// Draws a session's figures and makes them writable in its origin's form.
fn draw(
    census: &Census,
    origin: Origin,
    steps: &sequence::Steps<'_>,
    rng: &mut Rng,
    largest: bool,
    s: &mut Session,
) {
    let base = rng.unit();
    // How messages divide into calls and prose is what the steps say, so
    // with steps a session has the calls of its place among sessions.
    let coupled =
        |name: &str| steps.0.is_some() && matches!(name, "session.messages" | "session.tool_calls");
    let mut figure = |name: &str| -> u64 {
        let u = if largest {
            1.0
        } else if coupled(name) || rng.unit() < COUPLING {
            base
        } else {
            rng.unit()
        };
        census
            .distribution(origin.name(), name)
            .map_or(0, |q| q.count_at(u))
    };
    s.messages = figure("session.messages").max(1);
    s.tool_calls = figure("session.tool_calls");
    s.text_bytes = figure("session.text_bytes");
    s.compactions = figure("session.compactions");
    s.events = figure("session.events");
    match origin {
        // A prompt opens the file; each compaction is one message; each
        // round of calls is a response and its results.
        Origin::ClaudeCode => {
            s.compactions = s.compactions.min(s.messages - 1);
            let rounds = s.tool_calls.min((s.messages - 1 - s.compactions) / 2);
            if rounds == 0 {
                s.tool_calls = 0;
            }
        }
        // A call and its output are two items after the opening prompt.
        Origin::Codex => s.tool_calls = s.tool_calls.min((s.messages - 1) / 2),
        Origin::TraceLab => {
            // Reserve a prompt and a calling assistant. Each tool has its own result.
            s.tool_calls = s.tool_calls.min(s.messages.saturating_sub(2));
            s.events = 0;
            s.compactions = 0;
            return;
        }
        Origin::ChatGpt => {
            s.tool_calls = 0;
            s.compactions = 0;
            s.events = 0;
        }
    }
    // A profile's table ends where few sessions reach: the ones at its end
    // hold that much text or more, as much as their steps call for.
    let ends = census
        .distribution(origin.name(), "session.text_bytes")
        .map_or(0.0, Quantiles::max);
    if let Some(sequence) = steps.0
        && s.text_bytes as f64 >= ends
    {
        let calling = steps.calling(s.tool_calls, s.messages / 2);
        let texts = s.messages.saturating_sub(s.compactions + 2 * calling);
        s.text_bytes = s.text_bytes.max(sequence.expected_text(texts, calling));
    }
}

/// `YYYY-MM-DD`, hours, minutes, seconds and milliseconds of a Unix time.
pub(crate) fn civil(ms: i64) -> ((i64, u32, u32), u32, u32, u32, u32) {
    let days = ms.div_euclid(86_400_000);
    let of_day = ms.rem_euclid(86_400_000);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = yoe + era * 400 + i64::from(month <= 2);
    (
        (year, month, day),
        (of_day / 3_600_000) as u32,
        (of_day / 60_000 % 60) as u32,
        (of_day / 1000 % 60) as u32,
        (of_day % 1000) as u32,
    )
}

/// RFC 3339 in UTC with milliseconds.
pub(crate) fn timestamp(ms: i64) -> String {
    let ((y, mo, d), h, mi, s, milli) = civil(ms);
    format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}.{milli:03}Z")
}

fn era(ms: i64) -> String {
    let ((y, m, _), ..) = civil(ms);
    inventory::era((y as u32, m))
}

/// The written files and what they hold.
pub(crate) struct Out {
    dir: PathBuf,
    entries: Vec<Value>,
    /// Logical (uncompressed) bytes of each input, by census origin.
    inputs: BTreeMap<String, Vec<u64>>,
    /// Logical bytes written compressed and plain.
    compression: BTreeMap<&'static str, u64>,
    /// Messages planned but not written, because no result answers a call.
    unanswered: BTreeMap<&'static str, u64>,
    /// Logical bytes it may still write.
    left: u64,
}

/// Where an input belongs.
pub(crate) struct Input<'a> {
    /// The census origin its contents count toward.
    pub origin: &'a str,
    /// The origin a source walk reports the file under.
    pub walked: &'a str,
    pub at_ms: i64,
    pub part: Part,
}

impl Out {
    pub(crate) fn new(dir: &Path, limit: u64) -> Self {
        Self {
            dir: dir.to_owned(),
            entries: Vec::new(),
            inputs: BTreeMap::new(),
            compression: BTreeMap::new(),
            unanswered: BTreeMap::new(),
            left: limit,
        }
    }

    fn unanswered(&mut self, origin: Origin, messages: u64) {
        *self.unanswered.entry(origin.name()).or_default() += messages;
    }

    /// Takes `bytes` of what may still be written.
    pub(crate) fn take(&mut self, bytes: u64) -> Result<(), String> {
        self.left = self.left.checked_sub(bytes).ok_or(
            "the population is larger than --max-bytes; give a larger limit or a smaller size",
        )?;
        Ok(())
    }

    /// Writes `bytes` to `rel` under the population, zstd-compressed when
    /// `compress`, and records it.
    pub(crate) fn put(
        &mut self,
        rel: &str,
        bytes: &[u8],
        compress: bool,
        input: Input<'_>,
    ) -> Result<(), String> {
        self.take(bytes.len() as u64)?;
        let path = self.path(rel)?;
        let written = if compress {
            zstd::encode_all(bytes, 3).map_err(|e| format!("{}: {e}", path.display()))?
        } else {
            bytes.to_vec()
        };
        fs::write(&path, written).map_err(|e| format!("{}: {e}", path.display()))?;
        self.record(rel, bytes.len() as u64, compress, input)
    }

    /// The path for `rel`, its directory created.
    pub(crate) fn path(&self, rel: &str) -> Result<PathBuf, String> {
        let path = self.dir.join(rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        Ok(path)
    }

    /// Records a file already written at `rel`.
    pub(crate) fn record(
        &mut self,
        rel: &str,
        logical: u64,
        compressed: bool,
        input: Input<'_>,
    ) -> Result<(), String> {
        let (bytes, blake3) = sample::size_and_hash(&self.dir.join(rel))?;
        let group = match input.part {
            Part::Export => rel.to_owned(),
            _ => inventory::group_of(rel),
        };
        self.entries.push(json!({
            "rel": rel, "part": input.part.name(), "import_origin": null, "group": group,
            "origin": input.walked, "era": era(input.at_ms), "bytes": bytes, "blake3": blake3,
            "database": false, "logical_bytes": logical,
        }));
        self.inputs
            .entry(input.origin.to_owned())
            .or_default()
            .push(logical);
        *self
            .compression
            .entry(if compressed { "zstd" } else { "none" })
            .or_default() += logical;
        Ok(())
    }
}

/// Generates a population into `OUT/NAME` and returns what it wrote. A
/// population that cannot be finished leaves nothing behind.
pub fn run(args: &SynthArgs) -> Result<Value, String> {
    let (census, census_blake3) = Census::read(&args.census)?;
    let sessions = match (args.sessions, args.scale) {
        (Some(n), None) => n,
        (None, Some(f)) if f > 0.0 && f.is_finite() => {
            (f * census.totals.sessions as f64).round() as u64
        }
        _ => return Err("give --sessions N or a positive --scale F".into()),
    };
    if sessions == 0 {
        return Err("no sessions to generate".into());
    }
    let seed = args.seed;
    let name = args
        .name
        .clone()
        .unwrap_or_else(|| format!("synth-seed{seed}-{sessions}"));
    let plan = plan(&census, sessions, seed, args.keep_largest);
    if plan.components.is_empty() {
        return Err("the census has no sessions from a supported origin".into());
    }
    into_new_dir(&args.out.join(&name), args.max_bytes, |written| {
        write(&plan, written)?;
        Ok(json!({
            "name": name, "seed": seed,
            "generator": {"command": "bench synth", "census_schema": CENSUS_SCHEMA,
                          "version": env!("CARGO_PKG_VERSION"),
                          "census_blake3": census_blake3, "sessions": sessions, "scale": plan.scale,
                          "keep_largest": args.keep_largest,
                          "step_sequences": plan.sequences.keys().map(|o| o.name()).collect::<Vec<_>>(),
                          "tool_output_mean_bytes":
                              plan.tool_output_mean.iter().map(|(o, m)| (o.name().to_owned(), json!(m))).collect::<Map<_, _>>(),
                          "codex_zstd_chance": plan.codex_zstd},
            "generated": generated(&census, &plan, written),
            "not_generated": not_generated(&census, plan.scale, written),
            "calibration": calibration(&census, &plan, written),
        }))
    })
}

/// Fills the new directory `dir` with `fill`, whose value becomes the
/// manifest beside the files it wrote; removes the directory if it fails.
pub(crate) fn into_new_dir(
    dir: &Path,
    max_bytes: u64,
    fill: impl FnOnce(&mut Out) -> Result<Value, String>,
) -> Result<Value, String> {
    let failed = |e: std::io::Error| format!("{}: {e}", dir.display());
    if let Some(parent) = dir.parent() {
        fs::create_dir_all(parent).map_err(failed)?;
    }
    fs::create_dir(dir).map_err(|e| match e.kind() {
        std::io::ErrorKind::AlreadyExists => format!(
            "{} exists; a population is generated once into a new directory",
            dir.display()
        ),
        _ => failed(e),
    })?;
    let result = (|| {
        fs::create_dir(dir.join("home")).map_err(failed)?;
        let mut written = Out::new(dir, max_bytes);
        let mut manifest = fill(&mut written)?;
        manifest["schema"] = json!(sample::SCHEMA);
        manifest["target_bytes"] = json!(
            written
                .entries
                .iter()
                .filter_map(|e| e["bytes"].as_u64())
                .sum::<u64>()
        );
        manifest["manifest_hash"] = json!(sample::manifest_hash(&written.entries));
        manifest["entries"] = json!(written.entries);
        let text = serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?;
        fs::write(dir.join("manifest.json"), text).map_err(failed)?;
        let mut report = json!({"sample": dir});
        for key in [
            "manifest_hash",
            "target_bytes",
            "generated",
            "not_generated",
            "case",
        ] {
            if let Some(value) = manifest.get(key) {
                report[key] = value.clone();
            }
        }
        Ok(report)
    })();
    if result.is_err() {
        fs::remove_dir_all(dir).map_err(failed)?;
    }
    result
}

fn write(plan: &Plan, written: &mut Out) -> Result<(), String> {
    let mut pids = 0u64;
    for component in &plan.components {
        match component.origin {
            Origin::ClaudeCode => claude_code::write(plan, component, written)?,
            Origin::Codex => codex::write(plan, component, written)?,
            Origin::ChatGpt | Origin::TraceLab => continue,
        }
        for session in &component.sessions {
            hooks::write(plan, component.origin, session, &mut pids, written)?;
        }
    }
    tracelab::write(plan, written)?;
    let chats: Vec<&Component> = plan
        .components
        .iter()
        .filter(|c| c.origin == Origin::ChatGpt)
        .collect();
    if !chats.is_empty() {
        chatgpt::write(plan, &chats, written)?;
    }
    Ok(())
}

/// Per census origin: what was generated beside the census's figures at
/// this scale.
fn generated(census: &Census, plan: &Plan, out: &Out) -> Value {
    let mut figures: BTreeMap<&str, Figures> = BTreeMap::new();
    let mut kinds: BTreeMap<&str, BTreeMap<&str, u64>> = BTreeMap::new();
    for component in &plan.components {
        let name = component.origin.name();
        for s in &component.sessions {
            let f = figures.entry(name).or_default();
            f.sessions += 1;
            f.messages += s.messages;
            f.tool_calls += s.tool_calls;
            f.events += s.events;
            *kinds
                .entry(name)
                .or_default()
                .entry(s.kind.session_kind())
                .or_default() += 1;
        }
    }
    for (origin, missing) in &out.unanswered {
        if let Some(f) = figures.get_mut(origin) {
            f.messages -= missing;
        }
    }
    for (origin, inputs) in &out.inputs {
        let f = figures.entry(origin.as_str()).or_default();
        f.inputs += inputs.len() as u64;
        f.logical_bytes += inputs.iter().sum::<u64>();
    }
    figures
        .into_iter()
        .map(|(origin, f)| {
            let at_scale = census.origins.get(origin).copied().unwrap_or_default();
            let scaled = |n: u64| (n as f64 * plan.scale).round() as u64;
            (
                origin.to_owned(),
                json!({
                    "sessions": f.sessions, "messages": f.messages, "tool_calls": f.tool_calls,
                    "events": f.events, "inputs": f.inputs, "logical_bytes": f.logical_bytes,
                    "kinds": kinds.get(origin),
                    "census_at_scale": {
                        "sessions": scaled(at_scale.sessions), "messages": scaled(at_scale.messages),
                        "tool_calls": scaled(at_scale.tool_calls), "events": scaled(at_scale.events),
                        "inputs": scaled(at_scale.inputs), "logical_bytes": scaled(at_scale.logical_bytes),
                    },
                }),
            )
        })
        .collect::<Map<_, _>>()
        .into()
}

/// The census's origins this generator does not write, with what they
/// would have held at this scale.
fn not_generated(census: &Census, scale: f64, out: &Out) -> Value {
    census
        .origins
        .iter()
        .filter(|(origin, _)| {
            !Origin::ALL.iter().any(|o| o.name() == *origin) && !out.inputs.contains_key(*origin)
        })
        .map(|(origin, f)| {
            let scaled = |n: u64| (n as f64 * scale).round() as u64;
            (
                origin.clone(),
                json!({"sessions": scaled(f.sessions), "messages": scaled(f.messages),
                       "logical_bytes": scaled(f.logical_bytes),
                       "census": {"sessions": f.sessions, "messages": f.messages,
                                  "logical_bytes": f.logical_bytes}}),
            )
        })
        .collect::<Map<_, _>>()
        .into()
}

/// Every distribution the census or the generator names, the census's
/// table beside the quantiles of what was drawn, and the shares.
fn calibration(census: &Census, plan: &Plan, out: &Out) -> Value {
    let mut drawn: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    let mut put = |origin: &str, name: &str, value: u64| {
        drawn.entry(name.to_owned()).or_default().push(value);
        drawn
            .entry(format!("{origin}:{name}"))
            .or_default()
            .push(value);
    };
    let mut kinds: BTreeMap<&str, u64> = BTreeMap::new();
    let mut links: BTreeMap<&str, u64> = BTreeMap::new();
    let mut origins: BTreeMap<&str, u64> = BTreeMap::new();
    for component in &plan.components {
        let origin = component.origin.name();
        let mut children = vec![0u64; component.sessions.len()];
        for (i, s) in component.sessions.iter().enumerate() {
            put(origin, "session.messages", s.messages);
            put(origin, "session.tool_calls", s.tool_calls);
            put(origin, "session.text_bytes", s.text_bytes);
            put(origin, "session.attachments", 0);
            put(origin, "session.events", s.events);
            put(origin, "session.compactions", s.compactions);
            put(origin, "session.lineage_depth", component.depth(i));
            if let Some(p) = s.parent {
                children[p] += 1;
            }
            *kinds.entry(s.kind.session_kind()).or_default() += 1;
            if let Some(link) = &s.link {
                *links.entry(link.as_str()).or_default() += 1;
            }
            *origins.entry(origin).or_default() += 1;
        }
        for n in children.into_iter().filter(|n| *n > 0) {
            put(origin, "session.children", n);
        }
        put(
            origin,
            "component.sessions",
            component.sessions.len() as u64,
        );
        put(
            origin,
            "component.messages",
            component.sessions.iter().map(|s| s.messages).sum(),
        );
    }
    for (origin, inputs) in &out.inputs {
        for bytes in inputs {
            put(origin, "input.logical_bytes", *bytes);
            put(origin, "input.revisions", 1);
        }
    }
    let mut names: Vec<String> = census.raw_distributions.keys().cloned().collect();
    names.extend(drawn.keys().cloned());
    names.sort();
    names.dedup();
    let distributions: Map<String, Value> = names
        .into_iter()
        .map(|name| {
            let like = census.distributions.get(&name);
            let summary = match drawn.get_mut(&name) {
                Some(values) => Quantiles::of(values, like),
                None => Value::Null,
            };
            let census_value = census.raw_distributions.get(&name).cloned();
            (name, json!({"census": census_value, "drawn": summary}))
        })
        .collect();
    let checks = checks(census, &drawn);
    let failing: Vec<&str> = checks
        .iter()
        .filter(|c| c["judged"] == true && c["pass"] == false)
        .filter_map(|c| c["name"].as_str())
        .collect();
    let share = |name: &str, counts: &BTreeMap<&str, u64>| json!({"census": census.shares.get(name), "drawn": counts});
    json!({
        "pass": failing.is_empty(),
        "failing": failing,
        "checks": checks,
        "distributions": distributions,
        "shares": {
            "session.kind": share("session.kind", &kinds),
            "link.kind": share("link.kind", &links),
            "origin.sessions": share("origin.sessions", &origins),
            "input.compression": json!({"census": census.shares.get("input.compression"),
                                        "drawn": out.compression}),
        },
        "not_drawn": {
            "session.attachments": "no attachments are generated; drawn values are zero",
            "input.revisions": "every input is written once",
            "step, call, message and media measures":
                "compare them with `bench fit --against` on a census of the population's index",
        },
    })
}

/// Each drawn distribution against the census's table, by the slices' rule
/// (the two-sample Kolmogorov-Smirnov distance against its 1% critical
/// value): the table stands for the census's items by its quantile function
/// at evenly spaced probabilities. Forms the generator does not draw, and
/// per-origin forms with fewer than 30 draws, are reported, not judged.
fn checks(census: &Census, drawn: &BTreeMap<String, Vec<u64>>) -> Vec<Value> {
    use super::archive_sample::distribution::{Weighted, ks_distance, ks_limit};
    const POINTS: usize = 20_000;
    let mut checks = Vec::new();
    for (name, values) in drawn {
        let Some(table) = census.distributions.get(name) else {
            continue;
        };
        let count = census
            .raw_distributions
            .get(name)
            .and_then(|d| d["count"].as_f64())
            .unwrap_or(POINTS as f64);
        let reference = Weighted::unclustered(
            (0..POINTS).map(|i| (table.at((i as f64 + 0.5) / POINTS as f64), 1.0)),
        );
        let sample = Weighted::unclustered(values.iter().map(|v| (*v as f64, 1.0)));
        let d = ks_distance(&reference, &sample);
        let limit = ks_limit(values.len() as f64, count);
        let not_drawn = name.ends_with("session.attachments") || name.ends_with("input.revisions");
        let judged = !not_drawn && (!name.contains(':') || values.len() >= 30);
        checks.push(
            json!({"name": name, "ks": d, "ks_limit": limit, "pass": d <= limit,
                           "drawn": values.len(), "judged": judged}),
        );
    }
    checks
}

#[cfg(test)]
mod tests;
