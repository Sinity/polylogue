//! Full-text search over prose ([`prose`]) and tool output (`output_fts`),
//! and trigram search over commands and paths. Every search runs through
//! the query language (`polylogue_query`), which applies the units'
//! visibility rules; this module splits words as the indexes do, writes the
//! statements that search them, and cuts a query result's snippet. The
//! prose index is beside the index database, and so are the several files
//! that hold tool output ([`files`]), ranked with the statistics of all of
//! them ([`rank`]). The search threads write entries shortly after their
//! rows commit (`prose_pending`, `output_pending`), and a flush writes
//! every waiting entry before it returns; a recomputed search group queues
//! everything again ([`files::refill`]).
//!
//! The indexes hold no text: a hit is a block, or for tool output a
//! `text.id`, and its snippet is selected and cut from stored text.
//! Text is folded the same way when
//! indexed and when searched ([`polylogue_model::text`]): the tokenizer
//! folds case and accents, and letters with a stroke are folded first, so
//! `lodz` finds `Łódź`.

use crate::{Reader, Result, StoreError};
pub(crate) mod publication;
use polylogue_model::text::{key, tokens};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SearchDriver {
    Index,
    Scope,
    Recency,
}

/// The words of `text` as the index splits them: runs of letters and
/// digits, lowercased, letters with a stroke folded as the index folds
/// them. Punctuation in pasted paths and identifiers splits words instead
/// of failing the query.
pub fn words(text: &str) -> Vec<String> {
    polylogue_model::text::fold(text)
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect()
}

/// Words around the first match in a query result's snippet.
const WINDOW: usize = 12;

/// The most characters a snippet carries, its ellipses included, whatever
/// the words' length.
const MAX_CHARS: usize = 400;

/// A query result's snippet: about 12 words around the first match, with
/// the matches' character ranges.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Snippet {
    /// The cut text, with `…` where it was cut.
    pub text: String,
    /// Character (code point) ranges of the matches within `text`.
    pub marks: Vec<(usize, usize)>,
    /// The session and message the text came from (a subagent's, when a
    /// session matched through one).
    pub session: String,
    pub message: String,
    /// Which block of the message, as its reference counts them.
    #[serde(skip)]
    pub block: u64,
    /// Recorded source kind, independent of whether the result folds sessions.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub via: Option<&'static str>,
}

/// Where a query result's hit is looked for.
#[derive(Debug, Clone, Copy)]
pub enum HitScope {
    /// A session and its subagent tree: own, active-path prose.
    Session(i64),
    Message(i64),
}

pub use polylogue_query::search::SnippetIndex;

/// The positive bound search terms whose first matching index supplies a snippet.
#[derive(Debug, Clone)]
pub struct SnippetQuery<'a> {
    pub index: SnippetIndex,
    pub terms: &'a [polylogue_query::search::SnippetTerms],
}

impl SnippetQuery<'_> {
    pub(crate) fn fts(&self) -> Option<String> {
        let expressions = self
            .terms
            .iter()
            .filter_map(|term| term.fts(self.index))
            .collect::<Vec<_>>();
        (!expressions.is_empty()).then(|| expressions.join(" AND "))
    }

    fn words(&self) -> Vec<&str> {
        let mut words = Vec::new();
        for term in self.terms {
            term.words(self.index, &mut words);
        }
        words
    }
}

pub(crate) mod files;
mod hits;
pub(crate) mod prose;
mod rank;

/// The full-text table of tool output in each file.
pub(crate) const OUTPUT_TABLE: &str = "output_fts";

/// A statement of the prose entries of `kind` matching the expression bound
/// at `expression`, as `(block, message, session, at, own)` and, when
/// `ranked`, their relevance `rank`, lower first. `narrowed` adds
/// conditions on `prose_hit`; `limit` keeps the best that many, ties by
/// block.
///
/// An entry whose owner waits in the queue counts only while its text is the
/// one it was written from and the rows still say what it says, so a hit
/// never names a row that is gone or a text it no longer has.
pub(crate) fn prose_hits(
    kind: prose::Kind,
    expression: &str,
    narrowed: &str,
    ranked: bool,
    limit: Option<&str>,
) -> String {
    let rank = if ranked {
        ",prose_hit.rank AS rank"
    } else {
        ""
    };
    let current = match kind {
        prose::Kind::Document => {
            // A document's changed text keeps its place, so nothing here
            // tells an old entry from the current one.
            "prose_hit.message*2+1 NOT IN (SELECT owner FROM main.prose_pending)".to_owned()
        }
        _ => format!(
            "(prose_hit.block*2 NOT IN (SELECT owner FROM main.prose_pending) \
             OR EXISTS(SELECT 1 FROM main.prose_pending q JOIN block pb ON pb.pk=prose_hit.block \
               JOIN message pm ON pm.pk=pb.message_pk \
               WHERE q.owner=prose_hit.block*2 AND NOT q.replaced AND pm.pk=prose_hit.message \
               AND pm.session_pk=prose_hit.session AND pm.at IS prose_hit.at \
               AND pm.at_until IS prose_hit.at_until \
               AND ({})=prose_hit.own AND {}=prose_hit.eligible))",
            crate::session_sql::own_messages("pm", None),
            prose::queue::eligible("pm")
        ),
    };
    let limit = limit.map_or_else(String::new, |limit| {
        format!(" ORDER BY prose_hit.rank,prose_hit.block LIMIT {limit}")
    });
    format!(
        "SELECT prose_hit.block,prose_hit.message,prose_hit.session,prose_hit.at,prose_hit.own{rank} \
         FROM {}({expression}) AS prose_hit WHERE prose_hit.kind={} AND {current}{narrowed}{limit}",
        prose::table::NAME,
        kind as i64
    )
}

/// The summed statistics of every file for the expression bound at
/// `expression`, as the CTE `search_stats` ([`rank`]).
fn statistics(expression: &str) -> String {
    let table = OUTPUT_TABLE;
    let files = (0..files::FILES)
        .map(|n| {
            format!(
                "SELECT pl_search_stats(f.{table},t.entries,t.tokens) AS s \
                 FROM {file}.{table} f CROSS JOIN {file}.totals t ON t.name='{table}' \
                 WHERE f.{table} MATCH '(' || {expression} || ') OR \"' || char(57344) || '\"' AND f.rowid=0",
                file = files::schema(n)
            )
        })
        .collect::<Vec<_>>()
        .join(" UNION ALL ");
    format!("search_stats AS MATERIALIZED (SELECT pl_search_total(s) AS s FROM ({files}))")
}

/// FTS5 caps a token at 32 KiB. Bound the folded size conservatively:
/// ASCII never grows and a unicode61 simple fold emits at most four
/// bytes for a non-ASCII character of at least two bytes.
fn output_check(parameter: &str, fts: &str) -> String {
    let limit = prose::LONGEST_WORD;
    if fts.len() >= limit / 2
        && fts
            .split_whitespace()
            .any(|word| word.len() >= limit || (word.len() >= limit / 2 && !word.is_ascii()))
    {
        format!(" AND pl_output_matches({parameter}, f.rowid)")
    } else {
        String::new()
    }
}

/// A statement of `(text_id, rank)` for the tool output matching the
/// expression bound at `expression`, ranked over every file as over one;
/// lower ranks first. `texts` names a relation of `text_id`s that bounds
/// the texts looked up; `limit` keeps the best that many, ties by key.
pub(crate) fn ranked_texts(
    expression: &str,
    fts: &str,
    texts: Option<&str>,
    limit: Option<&str>,
) -> String {
    let table = OUTPUT_TABLE;
    let check = output_check(expression, fts);
    let arms = (0..files::FILES)
        .map(|n| {
            let file = files::schema(n);
            let rank = format!("{RANK}(f.{table},(SELECT s FROM search_stats))", RANK = rank::NAME);
            match texts {
                Some(texts) => format!(
                    "SELECT t.text_id,{rank} AS rank FROM {texts} t \
                     CROSS JOIN {file}.{table} f ON f.rowid=t.text_id WHERE f.{table} MATCH {expression}{check}"
                ),
                None => format!(
                    "SELECT f.rowid AS text_id,{rank} AS rank FROM {file}.{table} f \
                     WHERE f.{table} MATCH {expression} AND f.rowid>0{check}"
                ),
            }
        })
        .collect::<Vec<_>>()
        .join(" UNION ALL ");
    let limit = limit.map_or_else(String::new, |limit| {
        format!(" ORDER BY rank,text_id LIMIT {limit}")
    });
    format!(
        "WITH {} SELECT text_id,rank FROM ({arms}){limit}",
        statistics(expression)
    )
}

/// A statement of the `text_id`s of the tool output matching the expression
/// bound at `expression`, unranked, in no order.
pub(crate) fn matching_texts(expression: &str, fts: &str) -> String {
    let table = OUTPUT_TABLE;
    let check = output_check(expression, fts);
    (0..files::FILES)
        .map(|n| {
            format!(
                "SELECT f.rowid AS text_id FROM {}.{table} f WHERE f.{table} MATCH {expression} AND f.rowid>0{check}",
                files::schema(n)
            )
        })
        .collect::<Vec<_>>()
        .join(" UNION ALL ")
}

/// A statement of one row for each entry of `index` holding the word that
/// the SQL value `word` gives.
#[cfg(test)]
pub(crate) fn matching_rows(index: SnippetIndex, word: &str) -> String {
    match index {
        SnippetIndex::Prose => [prose::Kind::Text, prose::Kind::Document]
            .map(|kind| prose_hits(kind, &format!("'\"' || {word} || '\"'"), "", false, None))
            .join(" UNION ALL "),
        SnippetIndex::Output => matching_texts(word, word),
    }
}

/// The best hit of each `group` in `source`, which has `rank`, `at`,
/// `message` (a row key) and `block`. The same source wins query ranking and
/// snippet selection. Equal hits go by message ID, which outlives an index
/// rebuild, and only those read it.
pub(crate) fn best_source(source: &str, group: &str) -> String {
    format!(
        "SELECT * FROM (SELECT *,row_number() OVER(PARTITION BY {group} \
           ORDER BY (SELECT id FROM message WHERE pk=message_key),block) AS choice \
         FROM (SELECT *,message AS message_key,rank() OVER(PARTITION BY {group} ORDER BY rank,at DESC) AS place \
           FROM {source}) WHERE place=1) WHERE choice=1"
    )
}

#[derive(Clone)]
struct Hit {
    /// Which of the queries found it.
    query: usize,
    block: i64,
    session_pk: i64,
    session: String,
    message: String,
    subagent: bool,
}

impl Reader<'_> {
    /// Cut the chosen source blocks around the raw FTS matches. The queries
    /// are tried in order for each scope; the first that finds text cuts it.
    pub fn snippets(
        &self,
        queries: &[SnippetQuery<'_>],
        scopes: &[HitScope],
    ) -> Result<Vec<Option<Snippet>>> {
        let hits = self.snippet_hits(queries, scopes)?;
        self.cut_snippets(queries, hits)
    }

    /// Cut sources already chosen by the query's identical ranked expression.
    pub(crate) fn snippets_from_blocks(
        &self,
        query: &SnippetQuery<'_>,
        blocks: &[i64],
    ) -> Result<Vec<Option<Snippet>>> {
        let wanted = serde_json::to_string(blocks)?;
        let conn = self.conn()?;
        let mut statement = conn.prepare_cached(
            "SELECT b.pk,m.session_pk,s.id,m.id,s.kind='subagent' FROM json_each(?1) wanted \
             CROSS JOIN block b ON b.pk=wanted.value CROSS JOIN message m ON m.pk=b.message_pk \
             CROSS JOIN session s ON s.pk=m.session_pk",
        )?;
        let selected = statement
            .query_map([wanted], |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    Hit {
                        query: 0,
                        block: row.get(0)?,
                        session_pk: row.get(1)?,
                        session: row.get(2)?,
                        message: row.get(3)?,
                        subagent: row.get(4)?,
                    },
                ))
            })?
            .collect::<std::result::Result<HashMap<_, _>, _>>()?;
        let hits = blocks
            .iter()
            .map(|block| {
                selected
                    .get(block)
                    .cloned()
                    .map(Some)
                    .ok_or_else(|| StoreError::internal("selected hit block is unavailable"))
            })
            .collect::<Result<Vec<_>>>()?;
        self.cut_snippets(std::slice::from_ref(query), hits)
    }

    fn cut_snippets(
        &self,
        queries: &[SnippetQuery<'_>],
        hits: Vec<Option<Hit>>,
    ) -> Result<Vec<Option<Snippet>>> {
        let words = queries.iter().map(SnippetQuery::words).collect::<Vec<_>>();
        let mut sessions: BTreeMap<i64, HashMap<(i64, usize), Vec<usize>>> = BTreeMap::new();
        for (index, hit) in hits.iter().enumerate() {
            if let Some(hit) = hit {
                sessions
                    .entry(hit.session_pk)
                    .or_default()
                    .entry((hit.block, hit.query))
                    .or_default()
                    .push(index);
            }
        }
        let mut snippets = vec![None; hits.len()];
        for (_, pending) in sessions {
            for ((block_pk, query), indices) in pending {
                let block = crate::ordered_blocks::one(self.conn()?, block_pk)?;
                let ordinal = self
                    .conn()?
                    .prepare_cached(
                        "SELECT coalesce(source_position,CAST(position AS TEXT)) FROM block WHERE pk=?1",
                    )?
                    .query_row([block_pk], |row| row.get::<_, String>(0))?
                    .parse::<u64>()
                    .map_err(|error| StoreError::stored_data(format!("hit block: {error}")))?;
                let text = match &block {
                    polylogue_model::Block::Text { text } => text.as_str(),
                    polylogue_model::Block::ToolResult {
                        output: Some(text), ..
                    } => text.as_str(),
                    polylogue_model::Block::ToolCall {
                        written_text: Some(text),
                        ..
                    } => text.as_str(),
                    _ => {
                        return Err(StoreError::internal(
                            "selected snippet block has no matching source text",
                        ));
                    }
                };
                let (mut text, mut marks) = cut(text, &words[query]);
                if marks.is_empty()
                    && let polylogue_model::Block::ToolResult {
                        output: Some(part), ..
                    } = &block
                    && let Some(whole) = self.whole_output(block_pk, part)?
                {
                    (text, marks) = cut(&whole, &words[query]);
                }
                for index in indices {
                    let hit = hits[index].as_ref().expect("chosen hit index");
                    snippets[index] = Some(Snippet {
                        text: text.clone(),
                        marks: marks.clone(),
                        session: hit.session.clone(),
                        message: hit.message.clone(),
                        block: ordinal,
                        via: hit.subagent.then_some("subagent"),
                    });
                }
            }
        }
        Ok(snippets)
    }
}

/// Compare full token keys for both snippet marks and ambiguous index hits.
fn phrase_at(
    text: &str,
    words: &[(usize, usize)],
    at: usize,
    phrase: &[String],
    prefix: bool,
) -> bool {
    let n = phrase.len();
    at + n <= words.len()
        && phrase.iter().enumerate().all(|(i, wanted)| {
            let (s, e) = words[at + i];
            let found = key(&text[s..e]);
            if prefix && i + 1 == n {
                found.starts_with(wanted.as_str())
            } else {
                found == *wanted
            }
        })
}

/// `text` cut to [`WINDOW`] words around the first match of one of `terms`,
/// and the character ranges of the matched words in the cut. A term of
/// several words is a phrase, matched where its words follow one another,
/// as the index matches it; a term ending in `*` matches its last word as a
/// prefix. The cut is at most [`MAX_CHARS`] characters, its ellipses
/// included.
pub fn cut(text: &str, terms: &[impl AsRef<str>]) -> (String, Vec<(usize, usize)>) {
    // Each term's words, as the index compares them.
    let phrases: Vec<(Vec<String>, bool)> = terms
        .iter()
        .filter_map(|term| {
            let term = term.as_ref();
            let prefix = term.ends_with('*');
            let term = term.trim_end_matches('*');
            let words: Vec<String> = tokens(term)
                .into_iter()
                .map(|(s, e)| key(&term[s..e]))
                .collect();
            (!words.is_empty()).then_some((words, prefix))
        })
        .collect();
    let words = tokens(text);
    if words.is_empty() {
        return (text.chars().take(80).collect(), vec![]);
    }
    // How many words a phrase match starting at word `at` covers, if any.
    let match_at = |at: usize| {
        phrases.iter().find_map(|(phrase, prefix)| {
            let n = phrase.len();
            let hit = phrase_at(text, &words, at, phrase, *prefix);
            hit.then_some(n)
        })
    };
    let first = (0..words.len())
        .find(|&at| match_at(at).is_some())
        .unwrap_or(0);
    let mut start = first.saturating_sub(WINDOW / 3);
    let mut end = (start + WINDOW).min(words.len());
    // A word is a run of letters and digits, so one of tool output can be a
    // whole encoded file: drop the words farthest from the match until the
    // cut and both ellipses fit, and cut a single over-long word itself.
    let length = |start: usize, end: usize| text[words[start].0..words[end - 1].1].chars().count();
    while end - start > 1 && length(start, end) > MAX_CHARS - 2 {
        if end - 1 > first {
            end -= 1;
        } else {
            start += 1;
        }
    }
    let from = words[start].0;
    let mut to = words[end - 1].1;
    let lead = usize::from(start > 0);
    let more = end < words.len();
    let mut clipped = false;
    if text[from..to].chars().count() > MAX_CHARS - lead - usize::from(more)
        && let Some((bytes, _)) = text[from..to].char_indices().nth(MAX_CHARS - lead - 1)
    {
        to = from + bytes;
        clipped = true;
    }
    let mut out = String::new();
    if lead > 0 {
        out.push('…');
    }
    out.push_str(&text[from..to]);
    if clipped || more {
        out.push('…');
    }
    // The words of every phrase match that reaches into the cut.
    let longest = phrases
        .iter()
        .map(|(phrase, _)| phrase.len())
        .max()
        .unwrap_or(1);
    let mut matched = vec![false; end - start];
    for at in start.saturating_sub(longest - 1)..end {
        if let Some(n) = match_at(at) {
            for word in at.max(start)..(at + n).min(end) {
                matched[word - start] = true;
            }
        }
    }
    let cut = &text[from..to];
    let chars = |bytes: usize| cut[..bytes].chars().count() + lead;
    let marks = (start..end)
        .filter(|&word| matched[word - start] && words[word].0 < to)
        .map(|word| {
            let (s, e) = words[word];
            (chars(s - from), chars(e.min(to) - from))
        })
        .collect();
    (out, marks)
}

/// The full-text expression for "holds every three-character sequence of
/// `value`", for the trigram index on tool calls, which keeps no positions:
/// a row that matches holds the sequences somewhere, in either field, and
/// the caller tests the field's text for the value itself. The index holds
/// comparison keys, so the value is folded to its key first. `None` when
/// that is shorter than a sequence, or holds a NUL, where a query ends.
pub(crate) fn holds_every_sequence(value: &str) -> Option<String> {
    let characters: Vec<char> = polylogue_model::text::key(value).chars().collect();
    if characters.len() < 3 || characters.contains(&'\0') {
        return None;
    }
    let mut sequences: Vec<String> = characters
        .windows(3)
        .map(|three| {
            let three: String = three.iter().collect();
            format!("\"{}\"", three.replace('"', "\"\""))
        })
        .collect();
    sequences.sort();
    sequences.dedup();
    Some(sequences.join(" AND "))
}

#[cfg(test)]
mod tests;
