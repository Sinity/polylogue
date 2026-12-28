//! What the statements of a background thread cost since it started.
use super::{Arc, Duration, RECORD, StatementCounters, THREADS, Weak};
use polylogue_model::LockExt as _;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Statement texts kept apart per thread. A rule's own query can hold
/// literals, so there is no other bound on how many a thread runs.
const TEXTS: usize = 256;
/// Statements shown per thread.
const SHOWN: usize = 16;

/// One background thread's statements since it started.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct KeptStatements {
    pub thread: String,
    /// Runs, SQLite steps and time of all its statements.
    pub runs: u64,
    pub steps: u64,
    pub elapsed_us: u64,
    /// The costliest, most steps first.
    pub statements: Vec<KeptStatement>,
    /// Statements that are counted above and not listed.
    pub statements_left_out: u64,
}

/// A statement without its literals and values.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct KeptStatement {
    pub sql: String,
    pub runs: u64,
    pub steps: u64,
    pub scan_steps: u64,
    pub elapsed_us: u64,
}

impl KeptStatement {
    fn merge(&mut self, other: &Self) {
        self.runs += other.runs;
        self.steps += other.steps;
        self.scan_steps += other.scan_steps;
        self.elapsed_us += other.elapsed_us;
    }
}

#[derive(Default)]
pub(super) struct Kept {
    total: KeptStatement,
    by_text: HashMap<Arc<str>, KeptStatement>,
}

impl Kept {
    /// Counts one run. Once [`TEXTS`] are kept, a further text is counted
    /// in the total alone.
    pub(super) fn add(&mut self, sql: &Arc<str>, work: StatementCounters, elapsed: Duration) {
        let run = KeptStatement {
            sql: String::new(),
            runs: 1,
            steps: u64::from(work.vm_steps),
            scan_steps: u64::from(work.full_scan_steps),
            elapsed_us: elapsed.as_micros() as u64,
        };
        self.total.merge(&run);
        if let Some(kept) = self.by_text.get_mut(sql) {
            kept.merge(&run);
        } else if self.by_text.len() < TEXTS {
            self.by_text.insert(Arc::clone(sql), run);
        }
    }

    fn shown(&self, thread: String) -> KeptStatements {
        let mut by_shape: HashMap<String, KeptStatement> = HashMap::new();
        for (sql, cost) in &self.by_text {
            let shape = polylogue_model::sql_text::normalized(sql);
            by_shape.entry(shape).or_default().merge(cost);
        }
        let mut statements: Vec<_> = by_shape
            .into_iter()
            .map(|(sql, cost)| KeptStatement { sql, ..cost })
            .collect();
        statements.sort_by(|a, b| b.steps.cmp(&a.steps).then_with(|| a.sql.cmp(&b.sql)));
        let left_out = statements.split_off(statements.len().min(SHOWN));
        KeptStatements {
            thread,
            runs: self.total.runs,
            steps: self.total.steps,
            elapsed_us: self.total.elapsed_us,
            statements,
            statements_left_out: left_out.len() as u64,
        }
    }
}

/// Keeps what each statement the current thread runs from here on costs.
pub fn keep_statements() {
    RECORD.with(|record| {
        record.state.locked().kept.get_or_insert_default();
    });
}

/// Whether the current thread keeps them.
pub(crate) fn keeps_statements() -> bool {
    RECORD
        .try_with(|record| record.state.locked().kept.is_some())
        .unwrap_or(false)
}

/// The statements of every running thread that keeps them, by thread name.
pub fn kept_statements() -> Vec<KeptStatements> {
    let records: Vec<_> = THREADS.locked().iter().filter_map(Weak::upgrade).collect();
    let mut threads: Vec<_> = records
        .iter()
        .filter_map(|record| {
            let state = record.state.locked();
            Some(state.kept.as_ref()?.shown(record.name.clone()))
        })
        .collect();
    threads.sort_by(|a, b| a.thread.cmp(&b.thread));
    threads
}

#[cfg(test)]
mod tests;
