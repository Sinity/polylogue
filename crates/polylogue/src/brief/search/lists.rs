//! The ranked lists of a search brief: each read by itself for its best
//! hits, then ranked together.

use super::Hit;
use crate::brief::BriefContext;
use crate::daemon::query::annotations;
use crate::protocol::ProductCode as _;
use polylogue_model::SessionId;
use polylogue_store::StoreError;
use polylogue_store::read::limit::ReadLimit;
use query_language::fusion::K as FUSION_K;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Instant;

/// How many of its best hits each list gives to the ranking. A list is read
/// for these alone, so a common word costs one ranking of its hits and
/// never the rows of all of them.
pub(in crate::brief) const BEST_OF_EACH: usize = 100;

pub(in crate::brief) const PROSE: &str = "prose";
pub(in crate::brief) const OUTPUT: &str = "output";
/// The lists of messages that hold all of a search brief's words but one.
pub(in crate::brief) const ONE_WORD_SHORT: &str = "prose, one word short";
/// The lists of messages a person submitted: with every word, and with all
/// but one.
pub(in crate::brief) const PEOPLE: &str = "what people wrote";
pub(in crate::brief) const PEOPLE_ONE_WORD_SHORT: &str = "what people wrote, one word short";

/// One ranked list of messages.
pub(in crate::brief) struct List {
    /// What `found_in` calls it.
    pub name: &'static str,
    /// Holds only the hits in the sessions of the caller's directory.
    pub in_directory: bool,
    query: String,
}

impl List {
    pub fn query(&self) -> &str {
        &self.query
    }

    /// What the brief calls a list it had no time for.
    pub fn what(&self) -> &'static str {
        match (self.name, self.in_directory) {
            (PROSE, true) => "prose of this directory's sessions",
            (OUTPUT, false) => "tool output",
            (OUTPUT, true) => "tool output of this directory's sessions",
            (name, _) => name,
        }
    }
}

/// `NOT` conditions every query of a search brief has.
pub(in crate::brief) fn excluded(sessions: &[SessionId]) -> String {
    let mut excluded = String::from("NOT written_by:harness");
    for session in sessions {
        write!(
            excluded,
            " NOT session:{}",
            annotations::quoted(&session.to_string())
        )
        .expect("writing to a String");
    }
    excluded
}

/// The lists that search for `words`: messages with every word in prose and
/// with every word in tool output. With three words or more, the messages
/// holding all but one of them in prose are further lists, one per word left
/// out: a message holding more of the words is in more lists and ranks
/// higher, and a message that misses one word of the question is still
/// found. With three or four words the messages a person submitted that hold
/// every word are a list of their own, and with four so are those holding
/// all but one. With `directory`, the hits of the first two in its sessions
/// are lists of their own, which rank them once more.
///
/// Tool output comes last: it holds common words most often, and a brief
/// that runs out of time then has the lists of what was written.
pub(in crate::brief) fn lists(
    words: &[String],
    directory: Option<&str>,
    excluded: &str,
) -> Vec<List> {
    if words.is_empty() {
        return Vec::new();
    }
    let quoted = |prefix: &str, words: &mut dyn Iterator<Item = &String>| {
        words
            .map(|w| format!("{prefix}{}", annotations::quoted(w)))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let every_word = |name, prefix| {
        let terms = quoted(prefix, &mut words.iter());
        let inside = directory.map(|dir| List {
            name,
            in_directory: true,
            query: format!(
                "messages where {excluded} cwd:{} {terms}",
                annotations::quoted(dir)
            ),
        });
        [
            Some(List {
                name,
                in_directory: false,
                query: format!("messages where {excluded} {terms}"),
            }),
            inside,
        ]
        .into_iter()
        .flatten()
    };
    let mut lists: Vec<List> = every_word(PROSE, "").collect();
    let mut add = |name, condition: &str, terms: String| {
        lists.push(List {
            name,
            in_directory: false,
            query: format!("messages where {excluded} {condition}{terms}"),
        });
    };
    if words.len() >= 3 {
        // What people submitted is searched once more by itself: an agent
        // restating a person outranks the person's own, shorter message.
        // A conjunction of two common words filtered by writer reads every
        // message that holds both, so these lists keep three words or more.
        if words.len() <= 4 {
            add(PEOPLE, "written_by:human ", quoted("", &mut words.iter()));
        }
        let letters = words
            .iter()
            .filter(|w| w.chars().any(char::is_alphabetic))
            .count();
        for left_out in 0..words.len() {
            // Dropping the question's only word with letters can turn a
            // date or decimal on its own into a reason to skip similarity.
            if letters == 1 && words[left_out].chars().any(char::is_alphabetic) {
                continue;
            }
            let rest = quoted(
                "",
                &mut words
                    .iter()
                    .enumerate()
                    .filter(|(at, _)| *at != left_out)
                    .map(|(_, word)| word),
            );
            if words.len() == 4 {
                add(PEOPLE_ONE_WORD_SHORT, "written_by:human ", rest.clone());
            }
            add(ONE_WORD_SHORT, "", rest);
        }
    }
    lists.extend(every_word(OUTPUT, "output:"));
    lists
}

/// A message the lists found and its places in them.
struct Placed {
    hit: Hit,
    at: Option<jiff::Timestamp>,
    places: Vec<usize>,
}

#[cfg(test)]
thread_local! {
    static STOP_BEFORE: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
}

/// Lets this thread's time for searching end when it comes to a list.
#[cfg(test)]
pub(in crate::brief) fn stop_before(what: Option<&'static str>) {
    STOP_BEFORE.with(|stop| stop.set(what));
}

/// The best hits of the lists read so far.
#[derive(Default)]
pub(in crate::brief) struct Ranking {
    found: HashMap<String, Placed>,
    /// How many lists were read to their end, in their order.
    pub finished: usize,
    /// Some list has more hits than were read of it.
    pub cut: bool,
}

impl Ranking {
    /// Reads `lists` in order until `until`. Gives the ones there was no
    /// time for.
    pub fn read<'l>(
        &mut self,
        brief: &BriefContext<'_, '_>,
        lists: &'l [List],
        until: Option<Instant>,
    ) -> Result<&'l [List], StoreError> {
        for (n, list) in lists.iter().enumerate() {
            #[cfg(test)]
            let until = STOP_BEFORE
                .with(|stop| stop.get().filter(|what| *what == list.what()))
                .map(|_| Instant::now())
                .or(until);
            let rows = in_time(until, || {
                ReadLimit::timed(list.what(), || best(brief, &list.query))
            })?;
            let Some((rows, more)) = rows else {
                return Ok(&lists[n..]);
            };
            self.cut |= more;
            self.add(list.name, rows);
            self.finished += 1;
        }
        Ok(&[])
    }

    fn add(&mut self, name: &'static str, rows: Vec<Row>) {
        for (place, row) in (1..).zip(rows) {
            let placed = self
                .found
                .entry(row.message.clone())
                .or_insert_with(|| Placed {
                    hit: Hit {
                        session: row.session,
                        message: row.message,
                        found_in: Vec::new(),
                    },
                    at: row.at,
                    places: Vec::new(),
                });
            if !placed.hit.found_in.contains(&name) {
                placed.hit.found_in.push(name);
            }
            placed.places.push(place);
        }
    }

    /// Every message found, best first: by reciprocal rank fusion, as
    /// `union` ranks; equal ones by the newest, then by ID.
    pub fn ranked(self) -> Vec<Hit> {
        let mut ranked: Vec<(f64, Placed)> = self
            .found
            .into_values()
            .map(|mut placed| {
                // Added in one order, equal places give equal sums.
                placed.places.sort_unstable();
                let score = placed
                    .places
                    .iter()
                    .map(|place| 1.0 / (FUSION_K + place) as f64)
                    .sum();
                (score, placed)
            })
            .collect();
        ranked.sort_by(|(a, x), (b, y)| {
            b.total_cmp(a)
                .then_with(|| y.at.cmp(&x.at))
                .then_with(|| x.hit.message.cmp(&y.hit.message))
        });
        ranked.into_iter().map(|(_, placed)| placed.hit).collect()
    }
}

/// Runs `work` in the time left for searching; `None` when that ran out.
pub(in crate::brief) fn in_time<T>(
    until: Option<Instant>,
    work: impl FnOnce() -> Result<T, StoreError>,
) -> Result<Option<T>, StoreError> {
    match (ReadLimit::current(), until) {
        (Some(limit), Some(at)) => limit.until(at, || {
            limit.check()?;
            work()
        }),
        _ => work().map(Some),
    }
}

struct Row {
    session: String,
    message: String,
    at: Option<jiff::Timestamp>,
}

/// The best hits of one list, and whether it has more.
fn best(brief: &BriefContext<'_, '_>, query: &str) -> Result<(Vec<Row>, bool), StoreError> {
    let answer = crate::daemon::query::recall_page(
        brief.reader,
        crate::daemon::query::QueryRequest {
            page_size: Some(BEST_OF_EACH as u64),
            ..crate::daemon::query::QueryRequest::new(query, Arc::clone(brief.context))
        },
    )
    .map_err(|failure| failed(query, &failure))?
    .value
    .into_rows()
    .map_err(|failure| failed(query, &failure))?;
    let rows = answer
        .rows
        .iter()
        .filter_map(|row| {
            let text = |name: &str| row.get(name)?.as_str();
            Some(Row {
                session: text("session")?.to_owned(),
                message: text("id")?.to_owned(),
                at: text("at").and_then(|at| at.parse().ok()),
            })
        })
        .collect();
    Ok((rows, answer.next.is_some()))
}

/// A search brief query's failure keeps the code it failed with.
pub(in crate::brief) fn failed(query: &str, failure: &command_surface::Failure) -> StoreError {
    match failure.product_code() {
        Some(polylogue_model::Code::DeadlineExceeded) => StoreError::ReadDeadlineExceeded,
        code => StoreError::Selection {
            code: code.unwrap_or(polylogue_model::Code::Internal),
            message: format!("search brief query {query:?}: {}", failure.message),
        },
    }
}
