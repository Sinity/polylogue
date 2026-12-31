//! Which entries match an expression, and their relevance.
//!
//! The expression is what [`polylogue_query::search::SnippetTerms::fts`]
//! writes: quoted phrases, a `*` after one whose last word is a prefix, AND,
//! OR and parentheses. Relevance is FTS5's `bm25()` over the phrases of the
//! expression, as tool output is ranked ([`crate::search::rank`]). Its
//! statistics count the entries present and nothing else, so a search does
//! not depend on what was removed or on how the entries lie in segments.

use super::{Snapshot, failed, indexed};
use crate::search::rank::{contribution, idf};
use crate::{Result, StoreError};
use polylogue_model::LockExt as _;
use std::collections::HashMap;
use std::sync::Mutex;
use tantivy::columnar::Column;
use tantivy::index::{InvertedIndexReader, SegmentId};
use tantivy::postings::{Postings as _, SegmentPostings};
use tantivy::schema::IndexRecordOption;
use tantivy::{DocId, DocSet as _, SegmentReader, TERMINATED, Term};

#[derive(Debug, Clone, PartialEq)]
pub(super) enum Expression {
    /// The phrase at this place in the expression's list.
    Phrase(usize),
    All(Vec<Expression>),
    Any(Vec<Expression>),
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct Phrase {
    pub words: Vec<String>,
    pub prefix: bool,
}

impl Phrase {
    // The first character omitted from the dictionary can take four
    // bytes. Even an exact key three bytes short of the limit can alias
    // a longer word. A prefix that fits is already conclusive.
    fn needs_text(&self) -> bool {
        self.words.iter().enumerate().any(|(i, word)| {
            if self.prefix && i + 1 == self.words.len() {
                word.len() > super::LONGEST_WORD
            } else {
                word.len() > super::LONGEST_WORD - 4
            }
        })
    }

    fn frequency(&self, text: &str) -> u32 {
        let words = polylogue_model::text::tokens(text);
        (0..words.len())
            .filter(|&at| crate::search::phrase_at(text, &words, at, &self.words, self.prefix))
            .count() as u32
    }
}

/// Full-text expressions also describe output hits. FTS5, like the prose
/// dictionary, can only establish candidacy for a truncated word.
pub(in crate::search) struct FullWords(Expression, Vec<Phrase>);

impl FullWords {
    pub(in crate::search) fn new(expression: &str) -> Result<Self> {
        let (tree, phrases) = parse(expression)?;
        Ok(Self(tree, phrases))
    }

    pub(in crate::search) fn matches(&self, text: &str) -> bool {
        let words = polylogue_model::text::tokens(text);
        self.0.test(&|i| {
            let phrase = &self.1[i];
            (0..words.len())
                .any(|at| crate::search::phrase_at(text, &words, at, &phrase.words, phrase.prefix))
        })
    }
}

/// Reads an expression and lists its phrases in the order written.
pub(super) fn parse(text: &str) -> Result<(Expression, Vec<Phrase>)> {
    let mut parser = Parser {
        rest: text,
        phrases: vec![],
    };
    let expression = parser.any()?;
    if !parser.rest.trim_start().is_empty() {
        return Err(parser.refused());
    }
    Ok((expression, parser.phrases))
}

struct Parser<'a> {
    rest: &'a str,
    phrases: Vec<Phrase>,
}

impl Parser<'_> {
    fn refused(&self) -> StoreError {
        StoreError::Invalid("a prose search has an unreadable match expression".into())
    }

    fn take(&mut self, token: &str) -> bool {
        let rest = self.rest.trim_start();
        match rest.strip_prefix(token) {
            Some(after) => {
                self.rest = after;
                true
            }
            None => false,
        }
    }

    fn any(&mut self) -> Result<Expression> {
        let mut parts = vec![self.all()?];
        while self.take("OR ") {
            parts.push(self.all()?);
        }
        Ok(joined(parts, Expression::Any))
    }

    fn all(&mut self) -> Result<Expression> {
        let mut parts = vec![self.one()?];
        while self.take("AND ") {
            parts.push(self.one()?);
        }
        Ok(joined(parts, Expression::All))
    }

    fn one(&mut self) -> Result<Expression> {
        if self.take("(") {
            let inner = query_language::depth::deeper(|| self.any())?;
            return if self.take(")") {
                Ok(inner)
            } else {
                Err(self.refused())
            };
        }
        if !self.take("\"") {
            return Err(self.refused());
        }
        let Some((phrase, after)) = self.rest.split_once('"') else {
            return Err(self.refused());
        };
        self.rest = after;
        let words: Vec<_> = polylogue_model::text::tokens(phrase)
            .into_iter()
            .map(|(start, end)| polylogue_model::text::key(&phrase[start..end]))
            .collect();
        if words.is_empty() {
            return Err(self.refused());
        }
        let prefix = self.rest.starts_with('*') && self.take("*");
        self.phrases.push(Phrase { words, prefix });
        Ok(Expression::Phrase(self.phrases.len() - 1))
    }
}

fn joined(mut parts: Vec<Expression>, many: fn(Vec<Expression>) -> Expression) -> Expression {
    if parts.len() == 1 {
        parts.pop().expect("one part")
    } else {
        many(parts)
    }
}

/// Merges with deletions can estimate Tantivy's token total. Keep the
/// exact length sum of each immutable segment across changes to its live set.
#[derive(Debug, Default)]
pub(super) struct Statistics(Mutex<HashMap<SegmentId, Lengths>>);

#[derive(Debug, Clone, Copy)]
struct Lengths {
    all: u64,
    deleted: u32,
    live: u64,
}

impl Statistics {
    fn of(&self, snapshot: &Snapshot) -> Result<(u64, u64)> {
        let mut known = self.0.locked();
        let mut kept = HashMap::new();
        let mut total = (0, 0);
        for segment in snapshot.searcher.segment_readers() {
            let key = segment.segment_id();
            let deleted = segment.num_deleted_docs();
            let counted = match known.get(&key) {
                Some(previous) if previous.deleted == deleted => *previous,
                previous => {
                    let lengths = column(segment, "length")?;
                    let length = |doc| lengths.first(doc).unwrap_or(0) as u64;
                    let all = previous.map_or_else(
                        || (0..segment.max_doc()).map(length).sum(),
                        |prior| prior.all,
                    );
                    let removed = segment.alive_bitset().map_or(0, |mask| {
                        (0..segment.max_doc())
                            .filter(|&doc| mask.is_deleted(doc))
                            .map(length)
                            .sum::<u64>()
                    });
                    Lengths {
                        all,
                        deleted,
                        live: all - removed,
                    }
                }
            };
            kept.insert(key, counted);
            total.0 += u64::from(segment.num_docs());
            total.1 += counted.live;
        }
        *known = kept;
        Ok(total)
    }
}

mod stream;
pub(super) use stream::Stream;

pub(super) fn column(segment: &SegmentReader, name: &str) -> Result<Column<i64>> {
    segment.fast_fields().i64(name).map_err(failed)
}

/// The columns searches filter by, as they are tested against an entry.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Condition {
    pub column: &'static str,
    pub test: Test,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Test {
    Equal(i64),
    Less(i64),
    AtMost(i64),
    More(i64),
    AtLeast(i64),
}

impl Test {
    fn holds(self, value: i64) -> bool {
        match self {
            Self::Equal(x) => value == x,
            Self::Less(x) => value < x,
            Self::AtMost(x) => value <= x,
            Self::More(x) => value > x,
            Self::AtLeast(x) => value >= x,
        }
    }
}

/// An entry that matches: its segment, its place there, and its relevance
/// (lower first; 0 when none was asked for).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Match {
    pub segment: u32,
    pub doc: DocId,
    pub rank: f64,
}

/// The entries matching `expression`, or all for `None`, and every
/// condition. The statistics that rank them are those of all entries, whatever the conditions.
pub(super) fn find(
    snapshot: &Snapshot,
    expression: Option<&str>,
    conditions: &[Condition],
    ranked: bool,
    read: impl Fn(i64, i64, i64) -> Result<Option<String>>,
) -> Result<Vec<Match>> {
    // Search briefs specify how many distinct phrases of a flat OR
    // must match. Read each posting list once, even for long questions.
    let (minimum, expression) = match expression.and_then(|s| s.split_once(" OF ")) {
        Some((n, rest)) if let Ok(minimum) = n.parse::<usize>() => (minimum, Some(rest)),
        _ => (1, expression),
    };
    let (expression, phrases) = match expression.map(parse).transpose()? {
        Some((expression, phrases)) => (Some(expression), phrases),
        None => (None, vec![]),
    };
    // Each phrase's entries in each segment, with how often it occurs.
    let segments = snapshot.searcher.segment_readers();
    let body = snapshot
        .searcher
        .schema()
        .get_field("body")
        .map_err(failed)?;
    let mut held: Vec<Vec<Vec<(DocId, u32)>>> = Vec::with_capacity(segments.len());
    let mut holding = vec![0u64; phrases.len()];
    for segment in segments {
        let index = segment.inverted_index(body).map_err(failed)?;
        let mut of_segment = Vec::with_capacity(phrases.len());
        for (phrase, holding) in phrases.iter().zip(&mut holding) {
            let mut found = occurrences(&index, body, phrase)?;
            if let Some(alive) = segment.alive_bitset() {
                found.retain(|(doc, _)| alive.is_alive(*doc));
            }
            if !found.is_empty() && phrase.needs_text() {
                let kind = column(segment, "kind")?;
                let message = column(segment, "message")?;
                let block = column(segment, "block")?;
                for (doc, count) in &mut found {
                    let field = |c: &Column<i64>| {
                        c.first(*doc)
                            .ok_or_else(|| StoreError::stored_data("missing prose owner"))
                    };
                    let text = read(field(&kind)?, field(&message)?, field(&block)?)?;
                    *count = text.as_deref().map_or(0, |text| phrase.frequency(text));
                }
                found.retain(|(_, count)| *count != 0);
            }
            *holding += found.len() as u64;
            of_segment.push(found);
        }
        held.push(of_segment);
    }
    let weights = if ranked {
        let (entries, words) = snapshot.statistics.of(snapshot)?;
        Some((
            holding
                .iter()
                .map(|&hits| idf(entries as i64, hits as i64))
                .collect::<Vec<_>>(),
            words as f64 / entries as f64,
        ))
    } else {
        None
    };
    // A relaxed submission match must retain a word with letters when
    // the question has one. Count those first, then let numbers add to
    // those matches. Keep the written order for scoring.
    let has_letters = |i: usize| {
        phrases[i]
            .words
            .iter()
            .any(|w| w.chars().any(char::is_alphabetic))
    };
    let (lettered, numeric): (Vec<_>, Vec<_>) = (0..phrases.len())
        .filter(|_| minimum > 1)
        .partition(|&i| has_letters(i));
    let mut matches = Vec::new();
    for (ordinal, (segment, held)) in segments.iter().zip(&mut held).enumerate() {
        let mut docs = match &expression {
            Some(_) if minimum > 1 => {
                let mut counts = vec![0u32; segment.max_doc() as usize];
                let mut found = Vec::new();
                for (at, &i) in lettered.iter().chain(&numeric).enumerate() {
                    let requires_word = !lettered.is_empty() && at >= lettered.len();
                    for &(doc, _) in &held[i] {
                        let count = &mut counts[doc as usize];
                        if requires_word && *count == 0 {
                            continue;
                        }
                        *count += 1;
                        if *count as usize == minimum {
                            found.push(doc);
                        }
                    }
                }
                found.sort_unstable();
                found
            }
            Some(expression) => matching(expression, held, true),
            None => segment.doc_ids_alive().collect(),
        };
        for condition in conditions {
            if docs.is_empty() {
                break;
            }
            let values = column(segment, condition.column)?;
            docs.retain(|&doc| {
                values
                    .first(doc)
                    .is_some_and(|value| condition.test.holds(value))
            });
        }
        if docs.is_empty() {
            continue;
        }
        let lengths = weights
            .is_some()
            .then(|| column(segment, "length"))
            .transpose()?;
        let mut at = vec![0usize; phrases.len()];
        for doc in docs {
            let rank = match (&weights, &lengths) {
                (Some((idf, average)), Some(lengths)) => {
                    let length = lengths.first(doc).unwrap_or(0) as f64;
                    let mut score = 0.0;
                    for ((found, at), idf) in held.iter().zip(&mut at).zip(idf) {
                        *at += found[*at..].partition_point(|(other, _)| *other < doc);
                        let frequency = match found.get(*at) {
                            Some((other, count)) if *other == doc => f64::from(*count),
                            _ => 0.0,
                        };
                        score += contribution(*idf, frequency, length, *average);
                    }
                    -score
                }
                _ => 0.0,
            };
            matches.push(Match {
                segment: ordinal as u32,
                doc,
                rank,
            });
        }
    }
    Ok(matches)
}

impl Snapshot {
    /// The actual fields and positional postings of each live entry,
    /// for index comparisons only.
    pub(crate) fn entries(
        &self,
        mut each: impl FnMut([Option<i64>; 9], crate::index_rows::Postings) -> Result<()>,
    ) -> Result<()> {
        use crate::index_rows::{Postings, term_key};
        let body = self.searcher.schema().get_field("body").map_err(failed)?;
        let mut positions = Vec::new();
        for segment in self.searcher.segment_readers() {
            let index = segment.inverted_index(body).map_err(failed)?;
            let mut stream = index.terms().stream()?;
            let mut words = vec![Postings::default(); segment.max_doc() as usize];
            while let Some((term, info)) = stream.next() {
                let key = term_key(term);
                let mut list = index
                    .read_postings_from_terminfo(info, IndexRecordOption::WithFreqsAndPositions)?;
                while list.doc() != TERMINATED {
                    if !segment.is_deleted(list.doc()) {
                        list.positions(&mut positions);
                        for &position in &positions {
                            words[list.doc() as usize].push(key, position);
                        }
                    }
                    list.advance();
                }
            }
            let columns = super::COLUMNS
                .into_iter()
                .map(|name| column(segment, name))
                .collect::<Result<Vec<_>>>()?;
            for doc in segment.doc_ids_alive() {
                each(
                    std::array::from_fn(|i| columns[i].first(doc)),
                    words[doc as usize],
                )?;
            }
        }
        Ok(())
    }
}

impl Expression {
    fn test(&self, present: &impl Fn(usize) -> bool) -> bool {
        query_language::depth::deeper(|| match self {
            Self::Phrase(i) => present(*i),
            Self::All(parts) => parts.iter().all(|p| p.test(present)),
            Self::Any(parts) => parts.iter().any(|p| p.test(present)),
        })
    }

    fn phrases(&self, into: &mut Vec<usize>) {
        query_language::depth::deeper(|| match self {
            Self::Phrase(at) => into.push(*at),
            Self::All(parts) | Self::Any(parts) => {
                parts.iter().for_each(|part| part.phrases(into));
            }
        });
    }
}

/// The entries holding what `expression` asks for, in order. Of a phrase in
/// an AND, `held` keeps only the entries the whole AND matches: elsewhere it
/// adds nothing to an entry's relevance. For the `whole` expression the
/// entries returned say so.
fn matching(expression: &Expression, held: &mut [Vec<(DocId, u32)>], whole: bool) -> Vec<DocId> {
    query_language::depth::deeper(|| match expression {
        Expression::Phrase(at) => held[*at].iter().map(|(doc, _)| *doc).collect(),
        Expression::All(parts) => {
            let mut found: Vec<_> = parts
                .iter()
                .map(|part| matching(part, held, false))
                .collect();
            found.sort_by_key(Vec::len);
            let mut parts = found.into_iter();
            let mut docs = parts.next().unwrap_or_default();
            for part in parts {
                let mut at = 0;
                docs.retain(|doc| {
                    at += part[at..].partition_point(|other| other < doc);
                    part.get(at) == Some(doc)
                });
            }
            if !whole {
                let mut phrases = vec![];
                expression.phrases(&mut phrases);
                for phrase in phrases {
                    held[phrase].retain(|(doc, _)| docs.binary_search(doc).is_ok());
                }
            }
            docs
        }
        Expression::Any(parts) => {
            let mut docs: Vec<_> = parts
                .iter()
                .flat_map(|part| matching(part, held, false))
                .collect();
            docs.sort_unstable();
            docs.dedup();
            docs
        }
    })
}

/// The entries of a segment holding `phrase` and how often, removed entries
/// included, in order.
fn occurrences(
    index: &InvertedIndexReader,
    body: tantivy::schema::Field,
    phrase: &Phrase,
) -> Result<Vec<(DocId, u32)>> {
    let single = phrase.words.len() == 1;
    let option = if single {
        IndexRecordOption::WithFreqs
    } else {
        IndexRecordOption::WithFreqsAndPositions
    };
    let postings =
        |word: &str| index.read_postings(&Term::from_field_text(body, indexed(word)), option);
    let (last, before) = phrase.words.split_last().expect("a phrase has a word");
    let last = indexed(last);
    let mut lasts = Vec::new();
    if phrase.prefix {
        let mut terms = index.terms().range().ge(last.as_bytes()).into_stream()?;
        while terms.advance() {
            if !terms.key().starts_with(last.as_bytes()) {
                break;
            }
            lasts.push(index.read_postings_from_terminfo(terms.value(), option)?);
        }
    } else {
        lasts.extend(postings(last)?);
    }
    let mut found = Vec::new();
    if single {
        for mut list in lasts {
            while list.doc() != TERMINATED {
                found.push((list.doc(), list.term_freq()));
                list.advance();
            }
        }
        if phrase.prefix {
            found = summed(found);
        }
        return Ok(found);
    }
    let mut lists = Vec::with_capacity(before.len());
    for word in before {
        match postings(word)? {
            Some(list) => lists.push(list),
            None => return Ok(found),
        }
    }
    // Where the last word must stand in each entry holding the others.
    let places = places(&mut lists);
    let mut positions = Vec::new();
    for mut list in lasts {
        for (doc, wanted) in &places {
            if list.doc() < *doc && list.seek(*doc) == TERMINATED {
                break;
            }
            if list.doc() == *doc {
                list.positions(&mut positions);
                let count = common(wanted, &positions).len() as u32;
                if count > 0 {
                    found.push((*doc, count));
                }
            }
        }
    }
    Ok(if phrase.prefix { summed(found) } else { found })
}

/// The entries in which the words of `lists` follow one another, with the
/// positions after each such run.
fn places(lists: &mut [SegmentPostings]) -> Vec<(DocId, Vec<u32>)> {
    let mut found = Vec::new();
    let mut positions = Vec::new();
    'entries: loop {
        let mut doc = lists[0].doc();
        // Every list stands at one entry, or the first moves on.
        let mut at = 1;
        while at < lists.len() {
            if doc == TERMINATED {
                return found;
            }
            let other = if lists[at].doc() < doc {
                lists[at].seek(doc)
            } else {
                lists[at].doc()
            };
            if other == doc {
                at += 1;
            } else if other == TERMINATED {
                return found;
            } else {
                doc = lists[0].seek(other);
                at = 1;
            }
        }
        if doc == TERMINATED {
            return found;
        }
        let mut next: Option<Vec<u32>> = None;
        for list in lists.iter_mut() {
            list.positions(&mut positions);
            let standing = match next {
                None => std::mem::take(&mut positions),
                Some(wanted) => common(&wanted, &positions),
            };
            if standing.is_empty() {
                lists[0].advance();
                continue 'entries;
            }
            next = Some(standing.into_iter().map(|place| place + 1).collect());
        }
        found.push((doc, next.expect("a phrase has a first word")));
        lists[0].advance();
    }
}

/// The numbers in both ordered lists.
fn common(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut at = 0;
    a.iter()
        .copied()
        .filter(|x| {
            at += b[at..].partition_point(|other| other < x);
            b.get(at) == Some(x)
        })
        .collect()
}

/// One count for each entry, over the words a prefix stands for.
fn summed(mut found: Vec<(DocId, u32)>) -> Vec<(DocId, u32)> {
    found.sort_unstable_by_key(|(doc, _)| *doc);
    found.dedup_by(|next, kept| {
        let same = next.0 == kept.0;
        if same {
            kept.1 += next.1;
        }
        same
    });
    found
}
