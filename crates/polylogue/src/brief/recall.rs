//! The brief of a search as text an agent can answer from: which hits come
//! first, which passage of each is shown, and how the passages are fitted
//! and rendered. No reads happen here; the caller supplies the messages.
//!
//! Order: what people submitted comes before what agents wrote about it;
//! within each, a message holding more of the distinct query words comes
//! before one holding fewer, then the search's fused order. A later message
//! that repeats an earlier one's matching passage word for word is counted
//! on the earlier one instead of shown.

use polylogue_model::Timestamp;
use polylogue_model::text::{key, tokens};
use polylogue_model::user::LeftOut;
use polylogue_store::Passage;
use std::fmt::Write as _;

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

/// One message the search found, with what the brief read of it.
pub(super) struct Candidate {
    pub passage: Passage,
    /// The session's title, when it has one.
    pub title: Option<String>,
    /// The lists that rank it.
    pub found_in: Vec<&'static str>,
    /// The search's snippet, for a hit whose match is not in its prose.
    pub snippet: Option<String>,
    /// The turn before it and the turn after, as far as they were read.
    pub before: Option<Passage>,
    pub after: Option<Passage>,
}

/// A candidate placed in the brief.
pub(super) struct Entry {
    pub candidate: Candidate,
    /// The distinct query words its text holds, in the query's order.
    pub holds: Vec<String>,
    /// Later messages that repeat its matching passage, oldest first.
    pub repeated_in: Vec<String>,
    /// The bytes of its text that hold the most query words.
    focus: (usize, usize),
}

impl Entry {
    pub fn by_a_person(&self) -> bool {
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

/// The stretch of `words` (by index) no longer than `limit` bytes that
/// holds the most distinct query words, the earliest such; `None` when the
/// text holds none of them.
fn densest(
    words: &[(String, usize, usize)],
    query: &[String],
    limit: usize,
) -> Option<(usize, usize)> {
    let hits: Vec<(usize, usize)> = words
        .iter()
        .enumerate()
        .filter_map(|(at, (word, _, _))| Some((at, query.iter().position(|q| q == word)?)))
        .collect();
    let mut counts = vec![0usize; query.len()];
    let mut distinct = 0;
    let mut best: Option<(usize, usize, usize)> = None;
    let mut first = 0;
    for (last, &(at, word)) in hits.iter().enumerate() {
        counts[word] += 1;
        if counts[word] == 1 {
            distinct += 1;
        }
        while words[at].2 - words[hits[first].0].1 > limit {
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
    best.map(|(_, from, to)| (from, to))
}

/// `words` joined as one string in which a whole-word match is a substring
/// match.
fn joined<'a>(words: impl Iterator<Item = &'a String>) -> String {
    let mut out = String::from(" ");
    for word in words {
        out.push_str(word);
        out.push(' ');
    }
    out
}

/// A message's words with the stretch that holds the most query words.
struct Words {
    keys: Vec<String>,
    whole: String,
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
        if !self.whole.contains(&joined(stretch.iter())) {
            return false;
        }
        (0..self.keys.len().saturating_sub(stretch.len() - 1))
            .filter(|at| self.keys[*at..*at + stretch.len()] == *stretch)
            .any(|at| {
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
    let query: Vec<String> = query.iter().map(|word| key(word)).collect();
    struct Read {
        entry: Entry,
        order: usize,
        words: Words,
    }
    let mut read: Vec<Read> = candidates
        .into_iter()
        .enumerate()
        .map(|(order, candidate)| {
            let text = &candidate.passage.text;
            let words = keyed(text);
            let holds: Vec<String> = query
                .iter()
                .filter(|q| words.iter().any(|(word, _, _)| word == *q))
                .cloned()
                .collect();
            let dense = densest(&words, &query, PASSAGE);
            let focus = dense.map_or((0, 0), |(from, to)| (words[from].1, words[to].2));
            let keys: Vec<String> = words.into_iter().map(|(word, _, _)| word).collect();
            Read {
                entry: Entry {
                    candidate,
                    holds,
                    repeated_in: Vec::new(),
                    focus,
                },
                order,
                words: Words {
                    whole: joined(keys.iter()),
                    keys,
                    dense,
                },
            }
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

/// Transcript text as data: every line marked, and what would read as a
/// chat role or a control tag at the start of a line broken up.
pub(super) fn datamarked(text: &str, indent: &str) -> String {
    const ROLES: [&str; 5] = ["human", "assistant", "system", "user", "developer"];
    let mut out = String::new();
    for line in text.lines() {
        let line = line.trim_end_matches('\r');
        let lead = line.trim_start();
        let role = ROLES.iter().find(|role| {
            lead.get(..role.len())
                .is_some_and(|start| start.eq_ignore_ascii_case(role))
                && lead[role.len()..].starts_with(':')
        });
        let _ = write!(out, "{indent}┃ ");
        match role {
            Some(role) => {
                let at = line.len() - lead.len() + role.len();
                let _ = write!(out, "{}\\{}", &line[..at], &line[at..]);
            }
            None => out.push_str(line),
        }
        out.push('\n');
    }
    out.replace("<|", "<\\|")
        .replace("<system", "<\\system")
        .replace("</system", "<\\/system")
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

/// How much of an entry is shown.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Shown {
    Short,
    Passage,
    Neighbours,
    /// For what a person submitted: the longer passage, with neighbours.
    Longer,
    Whole,
}

fn neighbour(out: &mut String, label: &str, passage: &Passage) {
    let (from, to) = around(&passage.text, (0, 0), NEIGHBOUR);
    let _ = writeln!(
        out,
        "  {label}, written by {}, message:{}{}:",
        written_by(passage),
        passage.message,
        if to < passage.text.len() {
            format!(" (its first {to} of {} bytes)", passage.text.len())
        } else {
            String::new()
        }
    );
    out.push_str(&datamarked(&passage.text[from..to], "  "));
}

fn render(entry: &Entry, shown: Shown, words: usize, zone: &jiff::tz::TimeZone) -> (String, bool) {
    let c = &entry.candidate;
    let p = &c.passage;
    let mut out = format!(
        "message:{}  {}  written by {}  in session:{}",
        p.message,
        time(p.at, zone),
        written_by(p),
        p.session
    );
    if let Some(title) = &c.title {
        let _ = write!(out, " ({title})");
    }
    out.push('\n');
    let _ = writeln!(
        out,
        "  holds {} of the {words} words{}; found in {}",
        entry.holds.len(),
        if entry.holds.is_empty() {
            String::new()
        } else {
            format!(" ({})", entry.holds.join(", "))
        },
        c.found_in.join(", ")
    );
    if shown != Shown::Short
        && shown != Shown::Passage
        && let Some(before) = &c.before
    {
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
            let _ = writeln!(out, "  the matching part of its output:");
            out.push_str(&datamarked(snippet, "  "));
            false
        }
        _ => {
            let limit = match shown {
                Shown::Short => SHORT_PASSAGE,
                Shown::Whole => usize::MAX,
                Shown::Longer if entry.by_a_person() => PERSONS_PASSAGE,
                _ => PASSAGE,
            };
            let (from, to) = around(&p.text, entry.focus, limit);
            let whole = from == 0 && to == p.text.len();
            if whole {
                let _ = writeln!(out, "  the message:");
            } else {
                let _ = writeln!(
                    out,
                    "  the message, bytes {from} to {to} of {}:",
                    p.text.len()
                );
            }
            out.push_str(&datamarked(&p.text[from..to], "  "));
            whole
        }
    };
    if shown != Shown::Short
        && shown != Shown::Passage
        && let Some(after) = &c.after
    {
        neighbour(&mut out, "the turn after it", after);
    }
    if !entry.repeated_in.is_empty() {
        let _ = writeln!(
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
        );
    }
    out.push('\n');
    (out, whole)
}

/// The fitted text of a recall brief's entries, the references it shows in
/// order, and what it left out.
pub(super) struct Fitted {
    pub text: String,
    pub refs: Vec<String>,
    pub left_out: Vec<LeftOut>,
}

/// Fits `entries`, already in order, with any `notes` between what people
/// wrote and what agents wrote, into `room` bytes. Entries are admitted on
/// their short form, in order, into half the room, so a long first message
/// cannot crowd out the rest; then each grows to its passage, then to its
/// neighbouring turns, then what people wrote to a longer passage, then
/// each to its whole text, in order; what that leaves admits further
/// entries on their short form. The list of what was left out comes last
/// and is counted in `room`.
pub(super) fn fit(
    entries: &[Entry],
    notes: &str,
    words: usize,
    room: usize,
    budget: u64,
    pull: &str,
    zone: &jiff::tz::TimeZone,
) -> Option<Fitted> {
    let people = entries.iter().filter(|e| e.by_a_person()).count();
    let headings = [
        format!("\nWhat people wrote ({people}):\n\n"),
        format!(
            "\nWhat agents and tools wrote about it ({}):\n\n",
            entries.len() - people
        ),
    ];
    let map = |whole: usize, shortened: usize, omitted: usize| {
        format!(
            "\nEntry map (whole / shortened / omitted):\n- matching messages: {whole} whole / {shortened} shortened / {omitted} omitted; expand: `{pull}`\n"
        )
    };
    // The map is reserved at its longest.
    let reserved = map(entries.len(), entries.len(), entries.len()).len()
        + headings[0].len()
        + headings[1].len()
        + notes.len();
    let mut available = room.checked_sub(reserved)?;
    // Half the room admits entries on their short form, in order, so the
    // list is wide; the other half lets the first of them grow, so the
    // brief has passages to answer from. What growth leaves admits further
    // entries.
    let mut shown: Vec<Option<(Shown, String, bool)>> = vec![None; entries.len()];
    let admit =
        |shown: &mut [Option<(Shown, String, bool)>], available: &mut usize, keep: usize| {
            for (entry, slot) in entries.iter().zip(shown.iter_mut()) {
                if slot.is_some() {
                    continue;
                }
                let (text, whole) = render(entry, Shown::Short, words, zone);
                if text.len() + keep > *available {
                    break;
                }
                *available -= text.len();
                *slot = Some((Shown::Short, text, whole));
            }
        };
    let half = available / 2;
    admit(&mut shown, &mut available, half);
    if shown.iter().all(Option::is_none) {
        admit(&mut shown, &mut available, 0);
    }
    if !entries.is_empty() && shown.iter().all(Option::is_none) {
        return None;
    }
    for level in [
        Shown::Passage,
        Shown::Neighbours,
        Shown::Longer,
        Shown::Whole,
    ] {
        for (entry, slot) in entries.iter().zip(&mut shown) {
            let Some((at, text, whole)) = slot else {
                continue;
            };
            let (grown, grown_whole) = render(entry, level, words, zone);
            if grown.len() <= text.len() + available {
                available = available + text.len() - grown.len();
                (*at, *text, *whole) = (level, grown, grown_whole);
            }
        }
    }
    admit(&mut shown, &mut available, 0);
    let mut out = String::new();
    let mut refs = Vec::new();
    let mut push_ref = |r: String| {
        if !refs.contains(&r) {
            refs.push(r);
        }
    };
    let (mut whole, mut shortened, mut omitted) = (0, 0, 0);
    let mut section = None;
    for (entry, slot) in entries.iter().zip(shown) {
        let Some((level, text, is_whole)) = slot else {
            omitted += 1;
            continue;
        };
        let of = usize::from(!entry.by_a_person());
        if section != Some(of) {
            // Notes stand between what people wrote and the discussion.
            if of == 1 {
                out.push_str(notes);
            }
            out.push_str(&headings[of]);
            section = Some(of);
        }
        out.push_str(&text);
        if is_whole {
            whole += 1;
        } else {
            shortened += 1;
        }
        let c = &entry.candidate;
        push_ref(format!("session:{}", c.passage.session));
        push_ref(format!("message:{}", c.passage.message));
        if level != Shown::Short && level != Shown::Passage {
            for near in [&c.before, &c.after].into_iter().flatten() {
                push_ref(format!("message:{}", near.message));
            }
        }
    }
    if section != Some(1) {
        out.push_str(notes);
    }
    out.push_str(&map(whole, shortened, omitted));
    let mut left_out = Vec::new();
    if omitted > 0 {
        left_out.push(LeftOut {
            item: format!("{omitted} matching messages"),
            reason: format!("budget {budget} tokens; expand: {pull}"),
        });
    }
    if shortened > 0 {
        left_out.push(LeftOut {
            item: format!("{shortened} shortened matching messages"),
            reason: format!("passages cut for budget {budget} tokens; expand: {pull}"),
        });
    }
    Some(Fitted {
        text: out,
        refs,
        left_out,
    })
}

#[cfg(test)]
mod tests;
