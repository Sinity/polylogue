//! The figures of one series and what is wrong with them.

use super::{ALLOWANCE, Fails, Family, Growth, INSTRUCTIONS, MORE};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fmt::Display;
use std::io::Write;
use std::path::Path;

/// One size's figures.
#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    pub size: u64,
    pub costs: BTreeMap<&'static str, u64>,
    pub seconds: Option<f64>,
    /// How many answers were compared.
    pub answers: u64,
    pub wrong: Option<String>,
    pub failed: Option<String>,
}

/// Why a series does not count as a result.
#[derive(Debug, Clone, PartialEq)]
pub enum Problem {
    /// The run of this size panicked.
    Failed {
        size: u64,
        why: String,
    },
    WrongAnswer {
        size: u64,
        what: String,
    },
    /// No answer was compared at this size.
    NoAnswer {
        size: u64,
    },
    /// The series has no sample of this size.
    NoSample {
        size: u64,
    },
    /// The sample of this size does not state this cost, or states zero for
    /// one that grows.
    NoCost {
        size: u64,
        cost: &'static str,
    },
    /// This host does not count the cost, and the family cannot be judged
    /// without it.
    NotMeasured {
        cost: &'static str,
    },
    /// Between the two largest sizes the cost grew with this exponent.
    Grows {
        cost: &'static str,
        exponent: f64,
        limit: f64,
    },
}

impl Display for Problem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Problem::Failed { size, why } => write!(f, "size {size} failed: {why}"),
            Problem::WrongAnswer { size, what } => write!(f, "size {size} {what}"),
            Problem::NoAnswer { size } => write!(f, "size {size} compared no answer"),
            Problem::NoSample { size } => write!(f, "size {size} is missing"),
            Problem::NoCost { size, cost } => write!(f, "size {size} does not state {cost}"),
            Problem::NotMeasured { cost } => {
                write!(f, "not measured: this host does not count {cost}")
            }
            Problem::Grows {
                cost,
                exponent,
                limit,
            } => write!(
                f,
                "{cost} grows with exponent {exponent:.2}, above {limit:.2}"
            ),
        }
    }
}

/// A series and its problems.
#[derive(Debug, Clone)]
pub struct Report {
    pub family: String,
    pub size: String,
    pub samples: Vec<Sample>,
    pub problems: Vec<Problem>,
    costs: Vec<(&'static str, Growth)>,
    /// Costs of the family that this host does not count.
    not_measured: Vec<&'static str>,
}

impl Report {
    pub(crate) fn new(family: &Family<'_>, sizes: &[u64], samples: Vec<Sample>) -> Self {
        // A host that counts no instructions leaves them out everywhere.
        let counts_instructions = samples
            .iter()
            .any(|sample| sample.costs.contains_key(INSTRUCTIONS));
        let (costs, left): (Vec<_>, Vec<_>) = family
            .costs
            .iter()
            .copied()
            .partition(|(cost, _)| *cost != INSTRUCTIONS || counts_instructions);
        let not_measured = left.into_iter().map(|(cost, _)| cost).collect();
        let mut problems = Vec::new();
        for &size in sizes {
            let Some(sample) = samples.iter().find(|sample| sample.size == size) else {
                problems.push(Problem::NoSample { size });
                continue;
            };
            if let Some(why) = &sample.failed {
                let why = why.clone();
                problems.push(Problem::Failed { size, why });
                continue;
            }
            if let Some(what) = &sample.wrong {
                let what = what.clone();
                problems.push(Problem::WrongAnswer { size, what });
            } else if sample.answers == 0 {
                problems.push(Problem::NoAnswer { size });
            }
            for &(cost, growth) in &costs {
                let stated = sample.costs.get(cost);
                if stated.is_none_or(|count| *count == 0 && growth == Growth::Linear) {
                    problems.push(Problem::NoCost { size, cost });
                }
            }
        }
        for &(cost, growth) in &costs {
            let limit = growth.exponent() + ALLOWANCE;
            // A count that is missing says nothing about growth.
            let missing = |problem: &Problem| matches!(problem, Problem::NoCost { cost: c, .. } if *c == cost);
            if problems.iter().any(missing) {
                continue;
            }
            // The largest sizes say the most: a fixed part hides in them.
            if let Some(exponent) = last_exponent(&samples, cost)
                && exponent > limit
            {
                problems.push(Problem::Grows {
                    cost,
                    exponent,
                    limit,
                });
            }
        }
        Self {
            family: family.name.to_owned(),
            size: family.size.to_owned(),
            samples,
            problems,
            costs,
            not_measured,
        }
    }

    pub(crate) fn not_measured(&self, cost: &str) -> bool {
        self.not_measured.contains(&cost)
    }

    /// Makes the lack of `cost` a problem.
    pub(crate) fn require(&mut self, cost: &'static str) {
        if self.not_measured(cost) {
            self.problems.push(Problem::NotMeasured { cost });
        }
    }

    /// The reason this variant is rejected, when it is the one named.
    /// `operation` is the series of the real one.
    pub(crate) fn rejected_for(&self, fails: Fails, operation: &Report) -> Option<String> {
        // An interrupted or unmeasured control proves nothing, even when
        // another size had the intended defect.
        if self
            .problems
            .iter()
            .any(|problem| !matches!(problem, Problem::Grows { .. } | Problem::WrongAnswer { .. }))
        {
            return None;
        }
        match fails {
            Fails::Grows(named) => self.problems.iter().find_map(|problem| {
                let grows = matches!(problem, Problem::Grows { cost, .. } if *cost == named);
                grows.then(|| problem.to_string())
            }),
            Fails::Answers => self.problems.iter().find_map(|problem| {
                matches!(problem, Problem::WrongAnswer { .. }).then(|| problem.to_string())
            }),
            Fails::CostsMore(cost) => {
                let samples = self.samples.iter().zip(&operation.samples);
                samples.into_iter().find_map(|(variant, real)| {
                    let ratio = *variant.costs.get(cost)? as f64 / *real.costs.get(cost)? as f64;
                    (ratio > MORE).then(|| {
                        let size = variant.size;
                        format!("{cost} at size {size} is {ratio:.2} times the operation's")
                    })
                })
            }
        }
    }

    pub fn to_json(&self) -> Value {
        let samples: Vec<Value> = self
            .samples
            .iter()
            .map(|sample| {
                json!({"size": sample.size, "costs": sample.costs, "seconds": sample.seconds,
                       "answers": sample.answers})
            })
            .collect();
        let costs: Vec<Value> = self
            .costs
            .iter()
            .map(|&(cost, growth)| {
                json!({"cost": cost, "expected_exponent": growth.exponent(),
                       "exponent": last_exponent(&self.samples, cost),
                       "curve": self.samples.windows(2).map(|pair| last_exponent(pair, cost)).collect::<Vec<_>>()})
            })
            .collect();
        json!({
            "family": self.family, "size": self.size, "samples": samples, "costs": costs,
            "not_measured": self.not_measured,
            "problems": self.problems.iter().map(ToString::to_string).collect::<Vec<_>>(),
        })
    }

    /// Publish a complete series once. Reusing a family name must fail
    /// even when the two measurements come from different test processes.
    pub(crate) fn write(
        &self,
        dir: &Path,
        expected: &[&str],
        rejected: &[(String, String)],
        accepted: &[String],
    ) -> std::io::Result<()> {
        let mut value = self.to_json();
        value["executable"] = json!(std::env::current_exe().expect("growth test executable"));
        value["controls"] = json!({
            "expected": expected,
            "rejected": rejected.iter().map(|(name, why)| json!({"name": name, "why": why})).collect::<Vec<_>>(),
            "accepted": accepted,
        });
        let path = dir.join(format!("{}.json", self.family));
        let mut file = tempfile::NamedTempFile::new_in(dir)?;
        file.write_all(value.to_string().as_bytes())?;
        file.persist_noclobber(path).map_err(|e| e.error)?;
        Ok(())
    }
}

/// The exponent of `cost` between the two largest sizes. A cost that comes
/// from nothing counts as one from a single unit.
fn last_exponent(samples: &[Sample], cost: &str) -> Option<f64> {
    let [.., before, last] = samples else {
        return None;
    };
    let count = |sample: &Sample| sample.costs.get(cost).map(|count| (*count).max(1) as f64);
    let growth = count(last)? / count(before)?;
    Some(growth.ln() / (last.size as f64 / before.size as f64).ln())
}

impl Display for Report {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} by {}", self.family, self.size)?;
        for sample in &self.samples {
            write!(f, "\n  {:>7}", sample.size)?;
            for (cost, count) in &sample.costs {
                write!(f, "  {cost} {count}")?;
            }
            if let Some(seconds) = sample.seconds {
                write!(f, "  {:.3} ms", seconds * 1000.0)?;
            }
        }
        for cost in &self.not_measured {
            write!(f, "\n  {cost}: not measured on this host")?;
        }
        for problem in &self.problems {
            write!(f, "\n  {problem}")?;
        }
        Ok(())
    }
}
