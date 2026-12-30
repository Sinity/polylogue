//! A family measures one operation at a series of sizes. At each size it
//! compares the operation's answer with one computed another way and counts
//! what the operation did. A cost that grows faster than the family says is
//! a failure, and so is a size without an answer or without a cost.
//!
//! Each family also names slow or wrong variants of the operation, which it
//! must reject: a check that lets them pass shows nothing.
//!
//! A family is an ordinary test in the module `growth` of the crate that
//! owns the operation. In the suite it takes the small sizes.
//! `cargo xtask bench growth` runs it at the large ones and keeps the
//! figures (docs/testing.md).
//!
//! Only counts are judged. Time depends on the host and is reported.
//!
//! A family that only [`INSTRUCTIONS`] can judge stands in the module
//! `growth::by_instructions`. On a host that does not count them it fails as
//! not measured, so a run there leaves that module out by name.

mod counters;
mod report;
#[cfg(test)]
mod tests;

pub use counters::{Allocations, Counted, count, counts_instructions, held, peak};
pub use report::{Problem, Report, Sample};

use std::collections::BTreeMap;
use std::fmt::Debug;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;

/// How a cost may grow with the size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Growth {
    /// Not at all, or as the depth of a tree does.
    Constant,
    /// In proportion, or as a sort does.
    Linear,
}

impl Growth {
    fn exponent(self) -> f64 {
        match self {
            Growth::Constant => 0.0,
            Growth::Linear => 1.0,
        }
    }
}

/// How far above its exponent a cost may measure. Between two sizes ten
/// times apart it allows a factor of 1.8, which a logarithm stays within.
pub const ALLOWANCE: f64 = 0.25;

/// What makes a cost of one variant more than another's at the same size.
pub const MORE: f64 = 1.15;

/// The user instructions of the measured part. Not every host counts them:
/// a family that can names a second cost, which its controls fail by.
pub const INSTRUCTIONS: &str = "instructions";
/// Bytes the measured part allocated, in a binary with [`Allocations`].
pub const ALLOCATED: &str = "allocated_bytes";

/// One operation, and how each cost of it may grow.
#[derive(Debug, Clone, Copy)]
pub struct Family<'a> {
    pub name: &'a str,
    /// What the size counts.
    pub size: &'a str,
    pub costs: &'a [(&'static str, Growth)],
}

/// A variant the family must reject.
pub struct Control<'a> {
    /// What is wrong with it.
    pub name: &'a str,
    pub fails: Fails,
    pub run: &'a dyn Fn(u64, &mut Work),
}

/// The reason for which a control is rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fails {
    /// This cost grows faster than the family says.
    Grows(&'static str),
    /// This cost is more than the operation's at one of the sizes.
    CostsMore(&'static str),
    /// Its answer is wrong.
    Answers,
}

impl Fails {
    /// The cost that rejects it.
    fn by(self) -> Option<&'static str> {
        match self {
            Fails::Grows(cost) | Fails::CostsMore(cost) => Some(cost),
            Fails::Answers => None,
        }
    }
}

/// What a run of one size records.
#[derive(Debug, Default)]
pub struct Work {
    costs: BTreeMap<&'static str, u64>,
    seconds: Option<f64>,
    answers: u64,
    wrong: Option<String>,
}

impl Work {
    /// Runs the operation itself. What comes before and after it (making
    /// the input, checking the answer) is not counted. A second call adds
    /// to the first.
    pub fn measure<T>(&mut self, operation: impl FnOnce() -> T) -> T {
        let (value, counted) = count(operation);
        *self.seconds.get_or_insert(0.0) += counted.seconds;
        if let Some(instructions) = counted.instructions {
            self.count(INSTRUCTIONS, instructions);
        }
        if let Some(bytes) = counted.allocated_bytes {
            self.count(ALLOCATED, bytes);
        }
        value
    }

    /// Adds to a cost the operation reports itself.
    pub fn count(&mut self, cost: &'static str, amount: u64) {
        *self.costs.entry(cost).or_default() += amount;
    }

    /// Compares the operation's answer with one computed another way.
    pub fn answer<A: Debug + PartialEq<B>, B: Debug>(&mut self, given: &A, expected: &B) {
        self.answers += 1;
        if given != expected && self.wrong.is_none() {
            let short = |text: String| text.chars().take(400).collect::<String>();
            self.wrong = Some(format!(
                "gives {}, not {}",
                short(format!("{given:?}")),
                short(format!("{expected:?}"))
            ));
        }
    }
}

/// The sizes of the suite.
pub const SMALL: &[u64] = &[10, 100, 1_000];

/// Set by `cargo xtask bench growth`: where each family writes its figures,
/// and the largest size it takes.
pub const OUT: &str = "POLYLOGUE_GROWTH_OUT";
pub const LARGEST: &str = "POLYLOGUE_GROWTH_LARGEST";

/// The sizes of this run: each ten times the one before, then the largest.
pub fn sizes() -> Vec<u64> {
    let largest = std::env::var(LARGEST)
        .ok()
        .map(|text| text.parse::<u64>().expect("a size"));
    match largest {
        None => SMALL.to_vec(),
        Some(largest) => sizes_to(largest),
    }
}

/// The complete series requested by the driver, including a non-decade endpoint.
pub fn sizes_to(largest: u64) -> Vec<u64> {
    std::iter::successors(Some(10), |size: &u64| size.checked_mul(10))
        .take_while(|size| *size < largest)
        .chain([largest])
        .collect()
}

impl Family<'_> {
    /// Whether nothing but the instructions shows that the operation, or a
    /// control, takes too much.
    fn needs_instructions(&self, controls: &[Control<'_>]) -> bool {
        self.costs.iter().all(|(cost, _)| *cost == INSTRUCTIONS)
            || controls
                .iter()
                .any(|control| control.fails.by() == Some(INSTRUCTIONS))
    }

    /// Runs one variant at each size.
    pub fn measure(&self, sizes: &[u64], run: impl Fn(u64, &mut Work)) -> Report {
        let samples = sizes
            .iter()
            .map(|&size| {
                let mut work = Work::default();
                let ended = catch_unwind(AssertUnwindSafe(|| run(size, &mut work)));
                Sample {
                    size,
                    costs: work.costs,
                    seconds: work.seconds,
                    answers: work.answers,
                    wrong: work.wrong,
                    failed: ended.err().map(|panic| {
                        let text = panic.downcast_ref::<String>().cloned();
                        text.or_else(|| panic.downcast_ref::<&str>().map(ToString::to_string))
                            .unwrap_or_else(|| "a panic without a message".into())
                    }),
                }
            })
            .collect();
        Report::new(self, sizes, samples)
    }

    // Controls need the small baseline even when the requested series ends
    // earlier. Measure each size once so a retry cannot hide a bad answer.
    fn series(&self, sizes: &[u64], run: &dyn Fn(u64, &mut Work)) -> (Report, Report) {
        let small = self.measure(SMALL, run);
        let extra: Vec<_> = sizes
            .iter()
            .copied()
            .filter(|n| !SMALL.contains(n))
            .collect();
        let mut samples: Vec<_> = small
            .samples
            .iter()
            .filter(|s| sizes.contains(&s.size))
            .cloned()
            .collect();
        samples.extend(self.measure(&extra, run).samples);
        let mut report = Report::new(self, sizes, samples);
        for problem in &small.problems {
            if !report.problems.contains(problem) {
                report.problems.push(problem.clone());
            }
        }
        (small, report)
    }

    /// Checks the operation at the sizes of this run and that each control
    /// is rejected for its own reason. The controls take the small sizes.
    ///
    /// # Panics
    ///
    /// When the operation has a problem or a control has none.
    pub fn check(&self, run: impl Fn(u64, &mut Work), controls: &[Control<'_>]) {
        assert!(!controls.is_empty(), "{} has no control", self.name);
        let (small, mut report) = self.series(&sizes(), &run);
        let by_instructions = self.needs_instructions(controls);
        if let Some(test) = std::thread::current().name()
            && test.contains("growth::")
        {
            assert_eq!(
                test.contains("growth::by_instructions::"),
                by_instructions,
                "{}: the module says whether only {INSTRUCTIONS} judge a family",
                self.name
            );
        }
        if by_instructions {
            report.require(INSTRUCTIONS);
        }
        let mut rejected = Vec::new();
        let mut accepted = Vec::new();
        for control in controls {
            if control.fails.by() == Some(INSTRUCTIONS) && small.not_measured(INSTRUCTIONS) {
                continue;
            }
            let variant = self.measure(SMALL, control.run);
            match variant.rejected_for(control.fails, &small) {
                Some(reason) => rejected.push((control.name.to_owned(), reason)),
                None => accepted.push(format!(
                    "{}: expected {:?}, found {:?}",
                    control.name, control.fails, variant.problems
                )),
            }
        }
        if let Some(out) = std::env::var_os(OUT) {
            let expected: Vec<_> = controls.iter().map(|control| control.name).collect();
            report
                .write(&PathBuf::from(out), &expected, &rejected, &accepted)
                .unwrap_or_else(|e| panic!("cannot write growth figures for {}: {e}", self.name));
        }
        println!("{report}");
        for (name, reason) in &rejected {
            println!("  rejected: {name}: {reason}");
        }
        assert!(report.problems.is_empty(), "{report}");
        assert!(
            accepted.is_empty(),
            "{} accepts what it must reject\n{}",
            self.name,
            accepted.join("\n")
        );
    }
}
