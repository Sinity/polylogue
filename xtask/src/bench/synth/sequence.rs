//! The order, timing and sizes of a session's steps.
//!
//! A census measured with steps (`archive_sample/steps.rs`) or a profile
//! fitted from one gives, per origin, how often each step follows another
//! and tables of gaps and sizes. A session's own totals are drawn first, so
//! its steps are ordered by drawing from what is left of each kind, a kind
//! being as much likelier after the last step as the census shows it to be.
//! Without those measures every order is equally likely, prompts and
//! responses take turns, and gaps and output sizes come from fixed ranges.
use super::{Census, Origin, Quantiles, Rng, text};
use crate::bench::archive_sample::STEPS;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    Prompt,
    Response,
    /// Calls and the outputs that answer them.
    Call,
    Compaction,
}

const ALL: [Step; 4] = [Step::Prompt, Step::Response, Step::Call, Step::Compaction];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// The census says nothing about outcomes.
    Unstated,
    Ok,
    Error,
    /// No result ever arrives.
    Unanswered,
}

/// What a census says about the steps of one origin.
#[derive(Debug, Clone)]
pub struct Sequence {
    /// Each kind's share of all steps.
    kinds: [f64; 4],
    /// `lift[a][b]`: how much likelier `b` is after `a` than anywhere.
    lift: [[f64; 4]; 4],
    outcomes: BTreeMap<String, f64>,
    actions: BTreeMap<String, f64>,
    short_share: f64,
    tables: BTreeMap<&'static str, Quantiles>,
}

const TABLES: [&str; 10] = [
    "step.gap_ms.prompt",
    "step.gap_ms.response",
    "step.gap_ms.call",
    "step.gap_ms.output",
    "step.text_bytes.prompt",
    "step.text_bytes.response",
    "step.text_bytes.call",
    "step.input_bytes",
    "step.output_bytes",
    "step.calls",
];

impl Sequence {
    /// The origin's own measures; `None` where the census has no steps.
    pub fn of(census: &Census, origin: Origin) -> Option<Self> {
        let share = |name: &str| census.shares.get(&format!("{}:{name}", origin.name()));
        let row = |name: &str| -> Option<[f64; 4]> {
            let row = share(name)?;
            let known: [f64; 4] = STEPS.map(|s| row.get(s).copied().unwrap_or(0.0));
            let sum: f64 = known.iter().sum();
            (sum > 0.0).then(|| known.map(|v| v / sum))
        };
        let kinds = row("step.kind")?;
        let mut lift = [[1.0; 4]; 4];
        for (a, name) in STEPS.iter().enumerate() {
            if let Some(next) = row(&format!("step.after_{name}")) {
                for b in 0..4 {
                    // A rare step never seen here stays possible: a
                    // session's own totals may leave nothing else.
                    lift[a][b] = if kinds[b] > 0.0 {
                        (next[b] / kinds[b]).max(1e-3)
                    } else {
                        1.0
                    };
                }
            }
        }
        // The size table covers all actions. Reserve its lower end for
        // records whose length the format already fixes. Otherwise each
        // adjustable call draws short records a second time.
        let actions = share("call.action").cloned().unwrap_or_default();
        let short = |action: &str| match origin {
            Origin::TraceLab => action != "shell",
            Origin::ClaudeCode => matches!(action, "file_read" | "search"),
            _ => false,
        };
        let total: f64 = actions.values().sum();
        let fixed: f64 = actions
            .iter()
            .filter(|(k, _)| short(k))
            .map(|(_, v)| v)
            .sum();
        Some(Self {
            kinds,
            lift,
            outcomes: share("call.outcome").cloned().unwrap_or_default(),
            actions,
            short_share: if total > 0.0 { fixed / total } else { 0.0 },
            tables: TABLES
                .into_iter()
                .filter_map(|name| {
                    let table = census
                        .distributions
                        .get(&format!("{}:{name}", origin.name()))?;
                    Some((name, table.clone()))
                })
                .collect(),
        })
    }

    /// The prose a session's steps hold on average, given how many are
    /// `texts` (prompts and responses) and how many are `calling`.
    pub fn expected_text(&self, texts: u64, calling: u64) -> u64 {
        let mean = |name| self.mean(name).unwrap_or(0.0);
        let [prompt, response, ..] = self.kinds;
        let spoken = (prompt * mean("step.text_bytes.prompt")
            + response * mean("step.text_bytes.response"))
            / (prompt + response).max(f64::MIN_POSITIVE);
        (texts as f64 * spoken + calling as f64 * mean("step.text_bytes.call")) as u64
    }

    fn mean(&self, name: &str) -> Option<f64> {
        let table = self.tables.get(name).filter(|t| t.count > 0)?;
        Some(table.sum / table.count as f64)
    }
}

/// Bytes of a stored call without its text.
const CALL_RECORD: usize = 170;

/// Draws of one origin's steps, from its sequence when the census has one.
#[derive(Clone, Copy)]
pub struct Steps<'a>(pub Option<&'a Sequence>);

impl<'a> Steps<'a> {
    fn draw(&self, rng: &mut Rng, name: &str) -> Option<u64> {
        let table = self.0?.tables.get(name)?;
        Some(table.count_at(rng.unit()))
    }

    /// Steps that call tools in a session of `calls` calls, at most `most`.
    pub fn calling(&self, calls: u64, most: u64) -> u64 {
        let per_step = self.0.and_then(|s| s.mean("step.calls")).unwrap_or(1.0);
        ((calls as f64 / per_step.max(1.0)).ceil() as u64).min(most)
    }

    /// The steps of a session in order, the opening prompt first: `texts`
    /// prompts and responses with it, `calling` steps that call tools and
    /// `compactions`.
    pub fn order(&self, rng: &mut Rng, texts: u64, calling: u64, compactions: u64) -> Vec<Step> {
        let Some(sequence) = self.0 else {
            return shuffled(rng, texts, calling, compactions);
        };
        let [prompt, response, ..] = sequence.kinds;
        let share = if prompt + response > 0.0 {
            prompt / (prompt + response)
        } else {
            0.5
        };
        let prompts = ((texts as f64 * share + rng.unit()) as u64).clamp(1, texts);
        let mut left = [prompts - 1, texts - prompts, calling, compactions];
        let mut last = 0;
        let mut steps = vec![Step::Prompt];
        for _ in 0..left.iter().sum() {
            let weights: [f64; 4] =
                std::array::from_fn(|b| left[b] as f64 * sequence.lift[last][b]);
            last = rng.pick(&weights);
            left[last] -= 1;
            steps.push(ALL[last]);
        }
        steps
    }

    /// Divides a session's text among its steps, in the proportions the
    /// census's steps have.
    pub fn texts(&self, rng: &mut Rng, total: u64, steps: &[Step]) -> Vec<u64> {
        let weights: Vec<f64> = steps
            .iter()
            .map(|step| {
                let table = match step {
                    Step::Prompt => "step.text_bytes.prompt",
                    Step::Response | Step::Compaction => "step.text_bytes.response",
                    Step::Call => "step.text_bytes.call",
                };
                self.draw(rng, table)
                    .map_or_else(|| text::exponential(rng), |bytes| bytes as f64)
            })
            .collect();
        text::split(total, &weights)
    }

    /// Milliseconds before a step, `below` bounding the range used without
    /// a census's table.
    pub fn gap(&self, rng: &mut Rng, step: Step, below: u64) -> i64 {
        let table = match step {
            Step::Prompt => "step.gap_ms.prompt",
            Step::Response => "step.gap_ms.response",
            Step::Call => "step.gap_ms.call",
            Step::Compaction => "",
        };
        self.draw(rng, table)
            .unwrap_or_else(|| 2_000 + rng.below(below)) as i64
    }

    /// Milliseconds a call took.
    pub fn duration(&self, rng: &mut Rng, below: u64) -> i64 {
        self.draw(rng, "step.gap_ms.output")
            .unwrap_or_else(|| 500 + rng.below(below)) as i64
    }

    pub fn output_bytes(&self, rng: &mut Rng, mean: u64) -> usize {
        self.draw(rng, "step.output_bytes")
            .map_or_else(|| text::output_size(rng, mean), |bytes| bytes as usize)
    }

    /// Bytes of the indexed input as counted by the census.
    pub fn input_bytes(&self, rng: &mut Rng) -> usize {
        let Some(sequence) = self.0 else { return 0 };
        let Some(table) = sequence.tables.get("step.input_bytes") else {
            return 0;
        };
        let q = sequence.short_share + (1.0 - sequence.short_share) * rng.unit();
        table.count_at(q) as usize
    }

    /// Bytes left for a command after the ID, tool and field names.
    pub fn command_bytes(&self, rng: &mut Rng) -> usize {
        self.input_bytes(rng).saturating_sub(CALL_RECORD)
    }

    /// What a call does; a shell command where the census does not say.
    pub fn action(&self, rng: &mut Rng) -> &'a str {
        let Some(actions) = self.0.map(|s| &s.actions).filter(|a| !a.is_empty()) else {
            return "shell";
        };
        let weights: Vec<f64> = actions.values().copied().collect();
        actions
            .keys()
            .nth(rng.pick(&weights))
            .map_or("shell", String::as_str)
    }

    pub fn outcome(&self, rng: &mut Rng) -> Outcome {
        let Some(outcomes) = self.0.map(|s| &s.outcomes).filter(|o| !o.is_empty()) else {
            return Outcome::Unstated;
        };
        let weights: Vec<f64> = outcomes.values().copied().collect();
        match outcomes.keys().nth(rng.pick(&weights)).map(String::as_str) {
            Some("error") => Outcome::Error,
            Some("no_result") => Outcome::Unanswered,
            Some("ok") => Outcome::Ok,
            _ => Outcome::Unstated,
        }
    }
}

fn shuffled(rng: &mut Rng, texts: u64, calling: u64, compactions: u64) -> Vec<Step> {
    let mut steps: Vec<Step> = std::iter::repeat_n(Step::Call, calling as usize)
        .chain(std::iter::repeat_n(Step::Compaction, compactions as usize))
        .chain(std::iter::repeat_n(Step::Prompt, texts as usize - 1))
        .collect();
    for i in (1..steps.len()).rev() {
        steps.swap(i, rng.below(i as u64 + 1) as usize);
    }
    steps.insert(0, Step::Prompt);
    // Texts take turns; after calls or a compaction the model speaks.
    let mut answered = true;
    for step in &mut steps {
        if *step == Step::Prompt {
            answered = !answered;
            if answered {
                *step = Step::Response;
            }
        } else {
            answered = false;
        }
    }
    steps
}
