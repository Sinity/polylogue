//! Exact words in one flat AND or OR. Positions, prefixes, nested boolean
//! scores and minimum-match briefs still use the phrase evaluator.
use super::*;
use std::collections::HashSet;
use std::sync::Arc;

/// One fast field across the segments of the pinned searcher.
type Columns = Vec<Column<i64>>;

#[derive(Clone)]
pub(in crate::search::prose) struct Stream {
    all: bool,
    postings: Vec<Vec<SegmentPostings>>,
    weights: Vec<f64>,
    average: f64,
    segment: usize,
    filters: Vec<(Columns, Test)>,
    sets: Vec<(Columns, Arc<HashSet<i64>>)>,
    lengths: Columns,
}

impl Stream {
    pub(in crate::search::prose) fn open(
        snapshot: &Snapshot,
        expression: Option<&str>,
        conditions: &[Condition],
        sets: &mut Vec<(&'static str, HashSet<i64>)>,
        ranked: bool,
    ) -> Result<Option<Self>> {
        let Some(text) = expression.filter(|s| !s.contains(" OF ")) else {
            return Ok(None);
        };
        let (expr, phrases) = parse(text)?;
        let all = match expr {
            Expression::Phrase(_) => true,
            Expression::All(ref parts) | Expression::Any(ref parts)
                if parts.iter().all(|p| matches!(p, Expression::Phrase(_))) =>
            {
                matches!(expr, Expression::All(_))
            }
            _ => return Ok(None),
        };
        if phrases.is_empty()
            || phrases
                .iter()
                .any(|p| p.words.len() != 1 || p.prefix || p.needs_text())
        {
            return Ok(None);
        }
        let segments = snapshot.searcher.segment_readers();
        let body = snapshot
            .searcher
            .schema()
            .get_field("body")
            .map_err(failed)?;
        let terms: Vec<_> = phrases
            .iter()
            .map(|p| Term::from_field_text(body, &p.words[0]))
            .collect();
        let mut postings = Vec::with_capacity(segments.len());
        let mut df = vec![0i64; terms.len()];
        for segment in segments {
            let index = segment.inverted_index(body).map_err(failed)?;
            let mut lists = Vec::with_capacity(terms.len());
            for (term, count) in terms.iter().zip(&mut df) {
                let list = index
                    .read_postings(term, IndexRecordOption::WithFreqs)?
                    .unwrap_or_else(SegmentPostings::empty);
                if ranked {
                    *count +=
                        i64::from(segment.alive_bitset().map_or_else(
                            || list.doc_freq(),
                            |mask| list.doc_freq_given_deletes(mask),
                        ));
                }
                lists.push(list);
            }
            postings.push(lists);
        }
        let columns = |name: &str| {
            segments
                .iter()
                .map(|s| column(s, name))
                .collect::<Result<Vec<_>>>()
        };
        let (weights, average, lengths) = if ranked {
            let (entries, words) = snapshot.statistics.of(snapshot)?;
            (
                df.into_iter()
                    .map(|hits| idf(entries as i64, hits))
                    .collect(),
                words as f64 / entries as f64,
                columns("length")?,
            )
        } else {
            (vec![], 0., vec![])
        };
        let filters = conditions
            .iter()
            .map(|c| Ok((columns(c.column)?, c.test)))
            .collect::<Result<_>>()?;
        let sets = sets
            .drain(..)
            .map(|(name, values)| Ok((columns(name)?, Arc::new(values))))
            .collect::<Result<_>>()?;
        Ok(Some(Self {
            all,
            postings,
            weights,
            average,
            segment: 0,
            filters,
            sets,
            lengths,
        }))
    }

    pub(in crate::search::prose) fn advance(
        &mut self,
        snapshot: &Snapshot,
    ) -> Result<Option<Match>> {
        let mut skipped = 0u32;
        while let Some(lists) = self.postings.get_mut(self.segment) {
            let i = self.segment;
            let segment = snapshot.searcher.segment_reader(i as u32);
            loop {
                skipped += 1;
                if skipped.is_multiple_of(1024) {
                    crate::cancellation::check_current()?;
                }
                let mut doc = lists[0].doc();
                if self.all {
                    // Advance the shortest prefix of lagging lists to the
                    // furthest candidate, retaining expression order for BM25.
                    let mut aligned = true;
                    for p in &mut lists[1..] {
                        if doc == TERMINATED {
                            break;
                        }
                        if p.doc() < doc {
                            p.seek(doc);
                        }
                        if p.doc() > doc {
                            doc = p.doc();
                            aligned = false;
                        }
                    }
                    if doc == TERMINATED {
                        break;
                    }
                    if !aligned {
                        lists[0].seek(doc);
                        continue;
                    }
                } else {
                    for p in &lists[1..] {
                        doc = doc.min(p.doc());
                    }
                    if doc == TERMINATED {
                        break;
                    }
                }
                let keep = !segment.is_deleted(doc)
                    && self
                        .filters
                        .iter()
                        .all(|(cols, t)| cols[i].first(doc).is_some_and(|v| t.holds(v)))
                    && self
                        .sets
                        .iter()
                        .all(|(cols, set)| cols[i].first(doc).is_some_and(|v| set.contains(&v)));
                let length = (keep && !self.weights.is_empty())
                    .then(|| self.lengths[i].first(doc).unwrap_or(0) as f64);
                let mut score = 0.;
                for (n, p) in lists.iter_mut().enumerate() {
                    if p.doc() == doc {
                        if let Some(len) = length {
                            score += contribution(
                                self.weights[n],
                                f64::from(p.term_freq()),
                                len,
                                self.average,
                            );
                        }
                        p.advance();
                    }
                }
                if keep {
                    return Ok(Some(Match {
                        segment: i as u32,
                        doc,
                        rank: -score,
                    }));
                }
            }
            self.segment += 1;
        }
        Ok(None)
    }
}
