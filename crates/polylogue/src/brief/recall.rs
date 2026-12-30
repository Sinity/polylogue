//! The brief of a search as text an agent can answer from: which hits come
//! first, which passage of each is shown, and the forms an entry grows
//! through as the brief is fitted.
//!
//! Order: what people submitted comes before what agents wrote about it;
//! within each, a message holding more of the distinct query words comes
//! before one holding fewer, then the search's fused order. A later message
//! that repeats an earlier one's matching passage word for word is counted
//! on the earlier one instead of shown.

use super::fit::{self, Shown, datamarked};
use polylogue_model::Timestamp;
use polylogue_model::text::{key, tokens};
use polylogue_store::{Neighbour, Passage, Reader, StoreError};
use std::fmt::Write as _;
use std::rc::Rc;

/// Bytes of a message's passage in an entry admitted on its short form.
const SHORT_PASSAGE: usize = 480;
/// Bytes of a passage once the admitted entries have room to grow.
const PASSAGE: usize = 1_600;
/// How far what a person submitted grows once every entry has its passage
/// and its neighbouring turns: their words are the scarce text, and the
/// statement asked about is often not where the query's words are densest,
/// so most prompts end up shown whole.
const PERSONS_PASSAGE: usize = 8_000;
/// Bytes of each neighbouring turn.
const NEIGHBOUR: usize = 480;
/// The fewest words in a row two messages must share around a matching
/// passage for the later one to count as repeating it: two messages that
/// share the query's words alone are not repetitions.
const QUOTE_WORDS: usize = 6;

pub(super) const PROMPT_BEFORE_A_HIT: &str = "the prompt before a hit";

/// One message the search found, with what the brief read of it.
pub(super) struct Candidate {
    pub passage: Rc<Passage>,
    /// The lists that rank it.
    pub found_in: Vec<&'static str>,
    /// The search's snippet, for a hit whose match is not in its prose.
    pub snippet: Option<String>,
    /// The turn before it and the turn after, as far as they were read.
    pub before: Option<Rc<Passage>>,
    pub after: Option<Rc<Passage>>,
}

/// A candidate placed in the brief.
pub(super) struct Entry {
    pub candidate: Candidate,
    /// Shared by the surviving entries of the same session.
    pub title: Option<std::sync::Arc<str>>,
    /// The distinct query words its text holds, in the query's order.
    holds: Vec<String>,
    /// Later messages that repeat its matching passage, oldest first.
    repeated_in: Vec<String>,
    /// The bytes of its text that hold the most query words.
    focus: (usize, usize),
}

impl Entry {
    fn by_a_person(&self) -> bool {
        self.candidate.passage.written_by == "human"
    }
}

/// A text's words as the index compares them, each with its bytes.
fn keyed(text: &str) -> Vec<(String, usize, usize)> {
    tokens(text)
        .into_iter()
        .map(|(start, end)| (key(&text[start..end]), start, end))
        .collect()
}

/// All matched words in query order, and the earliest stretch within the
/// byte limit holding the most distinct matches, if any.
fn densest(
    words: &[(String, usize, usize)],
    query: &[String],
    limit: usize,
) -> (Vec<String>, Option<(usize, usize)>) {
    let hits: Vec<(usize, usize)> = words
        .iter()
        .enumerate()
        .filter_map(|(at, (word, _, _))| Some((at, query.iter().position(|q| q == word)?)))
        .collect();
    let mut present = vec![false; query.len()];
    let mut counts = vec![0usize; query.len()];
    let mut distinct = 0;
    let mut best: Option<(usize, usize, usize)> = None;
    let mut first = 0;
    for (last, &(at, word)) in hits.iter().enumerate() {
        present[word] = true;
        counts[word] += 1;
        if counts[word] == 1 {
            distinct += 1;
        }
        // Keep a single oversized token as the focus. The renderer
        // cuts its text to the passage budget.
        while first < last && words[at].2 - words[hits[first].0].1 > limit {
            let leaving = hits[first].1;
            counts[leaving] -= 1;
            if counts[leaving] == 0 {
                distinct -= 1;
            }
            first += 1;
        }
        if best.is_none_or(|(most, _, _)| distinct > most) {
            best = Some((distinct, hits[first].0, hits[last].0));
        }
    }
    let holds = query
        .iter()
        .zip(present)
        .filter(|(_, seen)| *seen)
        .map(|(word, _)| word.clone())
        .collect();
    (holds, best.map(|(_, from, to)| (from, to)))
}

/// A message's words with the stretch that holds the most query words.
struct Words {
    keys: Vec<String>,
    /// The first and last word of the densest stretch.
    dense: Option<(usize, usize)>,
}

impl Words {
    /// Whether `self` repeats `earlier`'s matching passage: it holds that
    /// stretch word for word, and the words the two share around it run to
    /// [`QUOTE_WORDS`] at least.
    fn repeats(&self, earlier: &Words) -> bool {
        let Some((from, to)) = earlier.dense else {
            return false;
        };
        let stretch = &earlier.keys[from..=to];
        self.keys
            .windows(stretch.len())
            .enumerate()
            .any(|(at, window)| {
                if window != stretch {
                    return false;
                }
                if stretch.len() >= QUOTE_WORDS {
                    return true;
                }
                let before = self.keys[..at]
                    .iter()
                    .rev()
                    .zip(earlier.keys[..from].iter().rev())
                    .take_while(|(a, b)| a == b)
                    .count();
                let after = self.keys[at + stretch.len()..]
                    .iter()
                    .zip(&earlier.keys[to + 1..])
                    .take_while(|(a, b)| a == b)
                    .count();
                before + stretch.len() + after >= QUOTE_WORDS
            })
    }
}

/// Places the candidates: see the module's order. `query` holds the words
/// as the index compares them.
pub(super) fn place(query: &[String], candidates: Vec<Candidate>) -> Vec<Entry> {
    let enough = if query.len() >= 3 { 2 } else { 1 };
    struct Read {
        entry: Entry,
        order: usize,
        words: Words,
    }
    let mut read: Vec<Read> = candidates
        .into_iter()
        .enumerate()
        .filter_map(|(order, candidate)| {
            let text = &candidate.passage.text;
            let words = keyed(text);
            let (holds, dense) = densest(&words, query, PASSAGE);
            // The preceding prompt is context for its reply. It also earns
            // an entry of its own only when enough distinct words match.
            if candidate.found_in == [PROMPT_BEFORE_A_HIT] && holds.len() < enough {
                return None;
            }
            let focus = dense.map_or((0, 0), |(from, to)| (words[from].1, words[to].2));
            let keys: Vec<String> = words.into_iter().map(|(word, _, _)| word).collect();
            Some(Read {
                entry: Entry {
                    candidate,
                    title: None,
                    holds,
                    repeated_in: Vec::new(),
                    focus,
                },
                order,
                words: Words { keys, dense },
            })
        })
        .collect();
    // The earliest statement of a passage keeps it; an undated message
    // counts as later than every dated one.
    read.sort_by_key(|r| {
        (
            r.entry.candidate.passage.at.is_none(),
            r.entry.candidate.passage.at,
            r.order,
        )
    });
    let mut kept: Vec<Read> = Vec::new();
    for later in read {
        // What a person submitted stays, whatever it quotes: their own
        // words may follow the quotation.
        let earlier = if later.entry.by_a_person() {
            None
        } else {
            kept.iter_mut()
                .find(|earlier| later.words.repeats(&earlier.words))
        };
        match earlier {
            Some(earlier) => earlier
                .entry
                .repeated_in
                .push(later.entry.candidate.passage.message.clone()),
            None => kept.push(later),
        }
    }
    kept.sort_by_key(|r| {
        (
            !r.entry.by_a_person(),
            std::cmp::Reverse(r.entry.holds.len()),
            r.order,
        )
    });
    kept.into_iter().map(|r| r.entry).collect()
}

/// `text[from..to]` moved outward to character boundaries, and to line or
/// word boundaries where one is near.
fn cut(text: &str, from: usize, to: usize) -> (usize, usize) {
    let mut from = from.min(text.len());
    while !text.is_char_boundary(from) {
        from -= 1;
    }
    let mut to = to.min(text.len());
    while !text.is_char_boundary(to) {
        to += 1;
    }
    if from > 0 {
        let lead = &text[..from];
        let near = lead.len().saturating_sub(80);
        let near = (near..=lead.len())
            .find(|at| lead.is_char_boundary(*at))
            .unwrap_or(lead.len());
        if let Some(at) = lead[near..].rfind('\n').or_else(|| lead[near..].rfind(' ')) {
            from = near + at + 1;
        }
    }
    if to < text.len() {
        let tail = &text[to..];
        let near = (0..=tail.len().min(80))
            .rev()
            .find(|at| tail.is_char_boundary(*at))
            .unwrap_or(0);
        if let Some(at) = tail[..near].find('\n').or_else(|| tail[..near].find(' ')) {
            to += at;
        }
    }
    (from, to)
}

/// The part of `text` around `focus` that fits `limit` bytes: all of it
/// when it fits, else the focus with what precedes and follows it.
fn around(text: &str, focus: (usize, usize), limit: usize) -> (usize, usize) {
    if text.len() <= limit {
        return (0, text.len());
    }
    let span = focus.1.saturating_sub(focus.0).min(limit);
    let lead = (limit - span) / 3;
    let from = focus.0.saturating_sub(lead);
    let to = (from + limit).min(text.len());
    let from = to.saturating_sub(limit).min(from);
    cut(text, from, to)
}

fn written_by(passage: &Passage) -> &str {
    match passage.written_by.as_str() {
        "human" => "a person",
        "model" => "a model",
        "harness" => "the harness",
        "tool" => "a tool",
        _ => "an unknown writer",
    }
}

fn time(at: Option<Timestamp>, zone: &jiff::tz::TimeZone) -> String {
    at.map(|at| polylogue_model::local_minute(at, zone))
        .unwrap_or_else(|| "unknown time".into())
}

/// How much of an entry is shown, from its shortest form to its longest.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Form {
    Short,
    Passage,
    Neighbours,
    /// For what a person submitted: the longer passage, with neighbours.
    Longer,
    Whole,
}

/// A note can occur under several sessions. Its evidence is read once;
/// each occurrence grows independently in the space available to it.
#[derive(Clone)]
pub(super) struct Note(pub Rc<fit::Item<'static>>);

impl fit::Entry for Note {
    fn form(&mut self, level: usize) -> Result<Option<Shown>, StoreError> {
        Ok(Some(self.0.shown(level)))
    }
}

/// Placement has already put people first. Fit that prefix, session notes,
/// then the remaining hits. Only admitted hits can request neighbouring turns.
pub(super) fn sections<'a>(
    fit: &mut fit::Fitter<'a>,
    brief: &super::BriefContext<'a, '_>,
    words: usize,
    entries: Vec<Entry>,
    notes: Vec<Note>,
    pull: &str,
) {
    let people = entries.partition_point(Entry::by_a_person);
    let mut hits = entries.into_iter().map(|entry| Hit {
        entry,
        reader: brief.reader,
        words,
        zone: brief.context.clock.day.zone(),
    });
    let heading = format!("What people submitted ({people}), including any quoted text:\n");
    fit.section(
        &heading,
        hits.by_ref().take(people),
        "messages people wrote",
        pull,
    );
    fit.section(
        "Notes on these sessions:",
        notes,
        "notes on these sessions",
        pull,
    );
    let heading = format!("What agents and tools wrote about it ({}):\n", hits.len());
    fit.section(&heading, hits, "messages agents and tools wrote", pull);
}

/// An entry with what its longer forms need.
struct Hit<'a> {
    entry: Entry,
    reader: &'a Reader<'a>,
    /// How many distinct words the query has.
    words: usize,
    zone: &'a jiff::tz::TimeZone,
}

impl fit::Entry for Hit<'_> {
    /// The turns around the message are read only once the entry grows to
    /// show them.
    fn form(&mut self, level: usize) -> Result<Option<Shown>, StoreError> {
        let Some(form) = [
            Form::Short,
            Form::Passage,
            Form::Neighbours,
            Form::Longer,
            Form::Whole,
        ]
        .get(level)
        .copied() else {
            return Ok(None);
        };
        let c = &mut self.entry.candidate;
        if form == Form::Neighbours {
            let message = &c.passage.message;
            if c.before.is_none() {
                c.before = self
                    .reader
                    .neighbouring_passage(message, Neighbour::Before)?;
            }
            c.after = self
                .reader
                .neighbouring_passage(message, Neighbour::After)?;
        }
        Ok(Some(render(&self.entry, form, self.words, self.zone)))
    }
}

fn neighbour(out: &mut String, label: &str, passage: &Passage) {
    let (from, to) = around(&passage.text, (0, 0), NEIGHBOUR);
    writeln!(
        out,
        "  {label}, written by {}, message:{}{}:",
        written_by(passage),
        passage.message,
        if to < passage.text.len() {
            format!(" (its first {to} of {} bytes)", passage.text.len())
        } else {
            String::new()
        }
    )
    .expect("writing to a String");
    out.push_str(&datamarked(&passage.text[from..to], "  "));
}

fn render(entry: &Entry, shown: Form, words: usize, zone: &jiff::tz::TimeZone) -> Shown {
    let c = &entry.candidate;
    let p = &c.passage;
    let mut refs = vec![
        format!("session:{}", p.session),
        format!("message:{}", p.message),
    ];
    let mut out = format!(
        "message:{}  {}  written by {}  in session:{}",
        p.message,
        time(p.at, zone),
        written_by(p),
        p.session
    );
    if let Some(title) = &entry.title {
        write!(out, " ({title})").expect("writing to a String");
    }
    out.push('\n');
    writeln!(
        out,
        "  holds {} of the {words} words{}; found in {}",
        entry.holds.len(),
        if entry.holds.is_empty() {
            String::new()
        } else {
            format!(" ({})", entry.holds.join(", "))
        },
        c.found_in.join(", ")
    )
    .expect("writing to a String");
    if shown >= Form::Neighbours
        && let Some(before) = &c.before
    {
        refs.push(format!("message:{}", before.message));
        neighbour(
            &mut out,
            if before.written_by == "human" && !entry.by_a_person() {
                "the prompt before it"
            } else {
                "the turn before it"
            },
            before,
        );
    }
    // A hit whose words are not in its prose (tool output) shows the
    // search's own snippet.
    let whole = match (&c.snippet, entry.holds.is_empty()) {
        (Some(snippet), true) => {
            writeln!(out, "  the matching part of its output:").expect("writing to a String");
            out.push_str(&datamarked(snippet, "  "));
            false
        }
        _ => {
            let limit = match shown {
                Form::Short => SHORT_PASSAGE,
                Form::Whole => usize::MAX,
                Form::Longer if entry.by_a_person() => PERSONS_PASSAGE,
                // A short response can follow a long quotation. Finish
                // compact submissions before growing any large quotation
                // to the longer form, which may take the remaining budget.
                _ if entry.by_a_person() && p.text.len() <= 2 * PASSAGE => p.text.len(),
                _ => PASSAGE,
            };
            let (from, to) = around(&p.text, entry.focus, limit);
            let whole = from == 0 && to == p.text.len();
            if whole {
                writeln!(out, "  the message:").expect("writing to a String");
            } else {
                writeln!(
                    out,
                    "  the message, bytes {from} to {to} of {}:",
                    p.text.len()
                )
                .expect("writing to a String");
            }
            out.push_str(&datamarked(&p.text[from..to], "  "));
            whole
        }
    };
    if shown >= Form::Neighbours
        && let Some(after) = &c.after
    {
        refs.push(format!("message:{}", after.message));
        neighbour(&mut out, "the turn after it", after);
    }
    if !entry.repeated_in.is_empty() {
        writeln!(
            out,
            "  its matching passage is repeated in {} later message{}: {}",
            entry.repeated_in.len(),
            if entry.repeated_in.len() == 1 {
                ""
            } else {
                "s"
            },
            entry
                .repeated_in
                .iter()
                .map(|m| format!("message:{m}"))
                .collect::<Vec<_>>()
                .join(" ")
        )
        .expect("writing to a String");
    }
    out.push('\n');
    Shown {
        text: out,
        refs,
        // A whole message can still grow to include the neighbouring turns.
        whole: whole && shown >= Form::Neighbours,
        failed: false,
    }
}

#[cfg(test)]
mod tests;
