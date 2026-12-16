//! Read current authored comparisons and rubric answers at the query cut.
use super::{Reader, Result, Selection, StoreError};
use polylogue_model::{
    Reference,
    annotation::{
        AnnotationFact,
        values::{Comparison, Verdict},
    },
};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

#[cfg(test)]
mod tests;

// The independent N(0, 4) prior is on log strength, not on win rate.
const PRECISION: f64 = 0.25;

#[derive(Default)]
struct Sample {
    counts: BTreeMap<Reference, Counts>,
    games: BTreeMap<(Reference, Reference), u64>,
}
#[derive(Default, Clone, Serialize)]
struct Counts {
    abstain: u64,
    incomparable: u64,
    insufficient_evidence: u64,
    wins: f64,
}
#[derive(Serialize)]
pub struct Rank {
    reference: Reference,
    rank: Option<usize>,
    strength: Option<f64>,
    interval: Option<[f64; 2]>,
    comparisons: u64,
    win_rate: Option<f64>,
    #[serde(flatten)]
    counts: Counts,
}
#[derive(Serialize)]
pub struct Pair {
    pub references: [Reference; 2],
    comparisons: u64,
}
#[derive(Serialize)]
pub struct Group {
    rows: Vec<Rank>,
    pub uncertain: Vec<Pair>,
}
#[derive(Serialize)]
pub struct Ranking {
    pub dimension: String,
    pub groups: Vec<Group>,
    prior_log_strength_variance: f64,
}

fn ordered(a: &Reference, b: &Reference) -> (Reference, Reference) {
    if a < b {
        (a.clone(), b.clone())
    } else {
        (b.clone(), a.clone())
    }
}

impl Sample {
    fn add(&mut self, items: &[Reference], choice: &Verdict) {
        for item in items {
            let counts = self.counts.entry(item.clone()).or_default();
            match choice {
                Verdict::Abstain => counts.abstain += 1,
                Verdict::Incomparable => counts.incomparable += 1,
                Verdict::InsufficientEvidence => counts.insufficient_evidence += 1,
                _ => {}
            }
        }
        let mut game = |left: &Reference, right: &Reference, score: f64| {
            *self.games.entry(ordered(left, right)).or_default() += 1;
            self.counts.entry(left.clone()).or_default().wins += score;
            self.counts.entry(right.clone()).or_default().wins += 1.0 - score;
        };
        match choice {
            Verdict::Prefer(winner) => {
                for item in items.iter().filter(|item| *item != winner) {
                    game(winner, item, 1.0)
                }
            }
            Verdict::Tie | Verdict::Ranking(_) => {
                let (rows, score) = match choice {
                    Verdict::Ranking(order) => (order.as_slice(), 1.0),
                    _ => (items, 0.5),
                };
                for (i, left) in rows.iter().enumerate() {
                    for right in &rows[i + 1..] {
                        game(left, right, score);
                    }
                }
            }
            _ => {}
        }
    }

    fn fit(&self, check: &dyn Fn() -> Result<()>) -> Result<Vec<Group>> {
        let keys: Vec<_> = self.counts.keys().collect();
        let indices: BTreeMap<_, _> = keys.iter().enumerate().map(|(i, &key)| (key, i)).collect();
        let mut adjacent = vec![vec![]; keys.len()];
        for ((left, right), &n) in &self.games {
            let (a, b) = (indices[left], indices[right]);
            adjacent[a].push((b, n));
            adjacent[b].push((a, n));
        }
        let mut seen = BTreeSet::new();
        let mut groups = vec![];
        let mut logs = vec![0.0_f64; keys.len()];
        for start in 0..keys.len() {
            if !seen.insert(start) {
                continue;
            }
            let mut members = vec![start];
            let mut next = 0;
            while let Some(&i) = members.get(next) {
                next += 1;
                for &(j, _) in &adjacent[i] {
                    if seen.insert(j) {
                        members.push(j);
                    }
                }
            }
            // Cyclic coordinate updates use the logistic curvature bound
            // n/4, so each step increases the penalized log likelihood.
            loop {
                check()?;
                let mut residual = 0.0_f64;
                for &i in &members {
                    let mut gradient = self.counts[keys[i]].wins - PRECISION * logs[i];
                    let mut bound = PRECISION;
                    for &(j, n) in &adjacent[i] {
                        gradient -= n as f64 / (1.0 + (logs[j] - logs[i]).exp());
                        bound += n as f64 / 4.0;
                    }
                    residual = residual.max(gradient.abs() / bound);
                    logs[i] += gradient / bound;
                }
                if residual < 1e-10 {
                    break;
                }
            }
            members.sort_by(|&i, &j| logs[j].total_cmp(&logs[i]).then(i.cmp(&j)));
            let mut rows = vec![];
            for (rank, &i) in members.iter().enumerate() {
                let comparisons = adjacent[i].iter().map(|&(_, n)| n).sum::<u64>();
                let count = &self.counts[keys[i]];
                // Marginal Laplace variance bounded above by retaining
                // only edges incident to this row (a star), then eliminating
                // its neighbours. Extra edges only increase precision.
                let mut precision = PRECISION;
                for &(j, n) in &adjacent[i] {
                    let p = 1.0 / (1.0 + (logs[j] - logs[i]).exp());
                    let weight = n as f64 * p * (1.0 - p);
                    precision += weight * PRECISION / (weight + PRECISION);
                }
                let radius = 1.96 / precision.sqrt();
                rows.push(Rank {
                    reference: keys[i].clone(),
                    rank: (comparisons > 0).then_some(rank + 1),
                    strength: (comparisons > 0).then(|| logs[i].exp()),
                    interval: (comparisons > 0)
                        .then(|| [(logs[i] - radius).exp(), (logs[i] + radius).exp()]),
                    comparisons,
                    win_rate: (comparisons > 0).then(|| count.wins / comparisons as f64),
                    counts: count.clone(),
                });
            }
            let mut uncertain = vec![];
            for neighbours in rows.windows(2) {
                let (a, b) = (&neighbours[0], &neighbours[1]);
                if let (Some(left), Some(right)) = (a.interval, b.interval)
                    && left[0] <= right[1]
                {
                    uncertain.push(Pair {
                        references: [a.reference.clone(), b.reference.clone()],
                        comparisons: self
                            .games
                            .get(&ordered(&a.reference, &b.reference))
                            .copied()
                            .unwrap_or_default(),
                    });
                }
            }
            uncertain.sort_by_key(|pair| pair.comparisons);
            groups.push(Group { rows, uncertain });
        }
        Ok(groups)
    }
}

fn selected(
    reader: &Reader<'_>,
    selection: &Selection<'_>,
    kind: &str,
    mut visit: impl FnMut(AnnotationFact) -> Result<()>,
) -> Result<()> {
    let (condition, mut params) = selection.member_condition("a.rowid")?;
    params.push(kind.to_owned().into());
    let conn = reader.conn()?;
    let mut statement=conn.prepare_cached(&format!("SELECT a.id FROM authored.annotation a JOIN authored.revision_standing s ON s.kind='annotation' AND s.id=a.id AND s.state='current' WHERE ({condition}) AND a.kind=?{} ORDER BY a.id",params.len()))?;
    let mut rows = statement.query(rusqlite::params_from_iter(params))?;
    while let Some(row) = rows.next()? {
        reader.check()?;
        let id: String = row.get(0)?;
        let note = crate::annotations::get(conn, &id)?
            .ok_or_else(|| StoreError::stored_data(format!("missing annotation {id}")))?;
        visit(note.fact)?;
    }
    Ok(())
}

pub fn ranking(reader: &Reader<'_>, selection: &Selection<'_>) -> Result<Vec<Ranking>> {
    let mut dimensions = BTreeMap::<String, Sample>::new();
    selected(reader, selection, "comparison", |note| {
        let comparison: Comparison = serde_json::from_value(note.value.clone().unwrap_or_default())
            .map_err(StoreError::stored_data)?;
        let rows: Vec<_> = note.about().cloned().collect();
        dimensions
            .entry(
                note.key
                    .ok_or_else(|| StoreError::stored_data("comparison lacks a dimension"))?,
            )
            .or_default()
            .add(&rows, &comparison.verdict);
        Ok(())
    })?;
    dimensions
        .into_iter()
        .map(|(dimension, sample)| {
            Ok(Ranking {
                dimension,
                groups: sample.fit(&|| reader.check())?,
                prior_log_strength_variance: 1.0 / PRECISION,
            })
        })
        .collect()
}

#[derive(Default, Serialize)]
pub struct Agreement {
    overall: AgreementCounts,
    fields: BTreeMap<String, AgreementCounts>,
    judge: String,
}
#[derive(Default, Serialize)]
struct AgreementCounts {
    compared: u64,
    agreeing: u64,
    agreement: Option<f64>,
    excluded: u64,
    incompatible: u64,
    conflicting: u64,
}
#[derive(Clone, Copy)]
enum Outcome {
    Agrees,
    Disagrees,
    Excluded,
    Incompatible,
    Conflict,
}

impl AgreementCounts {
    fn add(&mut self, answer: Outcome) {
        match answer {
            Outcome::Agrees | Outcome::Disagrees => {
                self.compared += 1;
                self.agreeing += u64::from(matches!(answer, Outcome::Agrees));
                self.agreement = Some(self.agreeing as f64 / self.compared as f64);
            }
            Outcome::Excluded => self.excluded += 1,
            Outcome::Incompatible => self.incompatible += 1,
            Outcome::Conflict => self.conflicting += 1,
        }
    }
}

fn rubric(reader: &Reader<'_>, fact: &AnnotationFact) -> Result<Reference> {
    crate::annotations::rubric_of(
        reader.conn()?,
        fact.links.iter().map(|link| (link.role, &link.reference)),
    )?
    .ok_or_else(|| StoreError::stored_data("rubric answer has no rubric revision"))
}

type ReferenceValues = BTreeMap<(Reference, String), Vec<(Reference, String, serde_json::Value)>>;
#[derive(Default)]
struct Judge {
    decisions: BTreeMap<String, BTreeMap<Reference, BTreeSet<String>>>,
    values: ReferenceValues,
}

impl Judge {
    fn read(reader: &Reader<'_>, author: &polylogue_model::Author) -> Result<Self> {
        let mut judge = Self::default();
        let all = Selection::default();
        selected(reader, &all, "judgment", |fact| {
            if &fact.author == author
                && let Some(key) = &fact.key
            {
                for target in fact.about() {
                    if let Reference::Annotation(revision) = target {
                        judge
                            .decisions
                            .entry(revision.root.clone())
                            .or_default()
                            .entry(target.clone())
                            .or_default()
                            .insert(key.clone());
                    }
                }
            }
            Ok(())
        })?;
        selected(reader, &all, "rubric_value", |fact| {
            if &fact.author == author
                && let Some(key) = &fact.key
            {
                let definition = rubric(reader, &fact)?;
                let value = answer(&fact)?;
                for row in fact.about() {
                    judge
                        .values
                        .entry((row.clone(), key.clone()))
                        .or_default()
                        .push((definition.clone(), fact.id.clone(), value.clone()));
                }
            }
            Ok(())
        })?;
        Ok(judge)
    }

    fn compare(&self, reader: &Reader<'_>, fact: &AnnotationFact, key: &str) -> Result<Outcome> {
        if key == "abstain" {
            return Ok(Outcome::Excluded);
        }
        let mut incompatible = false;
        let mut answers = BTreeSet::new();
        if let Some(revisions) = self.decisions.get(&fact.root) {
            if let Some(keys) = revisions.get(&fact.reference()) {
                if keys.len() > 1 {
                    return Ok(Outcome::Conflict);
                }
                if keys.contains("deferred") {
                    return Ok(Outcome::Excluded);
                }
                if keys.contains("accepted") {
                    answers.insert(true);
                }
                if keys.contains("rejected") {
                    answers.insert(false);
                }
            } else {
                incompatible = true;
            }
        }
        let definition = rubric(reader, fact)?;
        let observed = answer(fact)?;
        let mut prior = None;
        for row in fact.about() {
            if let Some(values) = self.values.get(&(row.clone(), key.to_owned())) {
                for (other, id, value) in values {
                    if id == &fact.id {
                        continue;
                    }
                    if other != &definition {
                        incompatible = true;
                        continue;
                    }
                    if prior.replace(value).is_some_and(|earlier| earlier != value) {
                        return Ok(Outcome::Conflict);
                    }
                    answers.insert(value == &observed);
                }
            }
        }
        Ok(match answers.len() {
            0 if incompatible => Outcome::Incompatible,
            0 => Outcome::Excluded,
            1 if answers.contains(&true) => Outcome::Agrees,
            1 => Outcome::Disagrees,
            _ => Outcome::Conflict,
        })
    }
}
fn answer(fact: &AnnotationFact) -> Result<serde_json::Value> {
    fact.value
        .as_ref()
        .and_then(|value| value.get("value"))
        .cloned()
        .ok_or_else(|| StoreError::stored_data("missing rubric field value"))
}

pub fn agreement(reader: &Reader<'_>, selection: &Selection<'_>, judge: &str) -> Result<Agreement> {
    let author = if judge.is_empty() {
        polylogue_model::Author::Operator
    } else {
        polylogue_model::Author::parse(judge).map_err(|error| StoreError::Selection {
            code: polylogue_model::Code::BadValue,
            message: error.to_string(),
        })?
    };
    let reference = Judge::read(reader, &author)?;
    let mut result = Agreement {
        judge: author.to_string(),
        ..Default::default()
    };
    selected(reader, selection, "rubric_value", |fact| {
        let key = fact
            .key
            .as_deref()
            .ok_or_else(|| StoreError::stored_data("missing rubric field"))?;
        let outcome = reference.compare(reader, &fact, key)?;
        result.overall.add(outcome);
        result.fields.entry(key.into()).or_default().add(outcome);
        Ok(())
    })?;
    Ok(result)
}
