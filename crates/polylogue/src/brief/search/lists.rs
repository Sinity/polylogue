//! The ranked lists of a search brief. A complete list also supplies
//! its directory and human subsets in the same score and tie order.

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
    pub directory: Option<String>,
    /// Index in the whole search of the list with these same words and
    /// no restriction on the directory or human authorship.
    base: usize,
    query: String,
}

impl List {
    pub fn query(&self) -> &str {
        &self.query
    }

    /// What the brief calls a list it had no time for.
    pub fn what(&self) -> &'static str {
        match (self.name, self.directory.is_some()) {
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
    let mut lists = Vec::new();
    let mut group = |name: &'static str,
                     terms: String,
                     directory: Option<&str>,
                     people: Option<&'static str>| {
        // Keep the search order, including a person's submissions before
        // the general list for an omitted word. The cursor names a prefix.
        let first = name == ONE_WORD_SHORT && people.is_some();
        let base = lists.len() + usize::from(first);
        let all = List {
            name,
            base,
            directory: None,
            query: format!("messages where {excluded} {terms}"),
        };
        let human = people.map(|name| List {
            name,
            base,
            directory: None,
            query: format!("messages where {excluded} written_by:human {terms}"),
        });
        if first {
            lists.extend(human);
            lists.push(all);
        } else {
            lists.push(all);
            lists.extend(directory.map(|dir| List {
                name,
                base,
                directory: Some(dir.to_owned()),
                query: format!(
                    "messages where {excluded} cwd:{} {terms}",
                    annotations::quoted(dir)
                ),
            }));
            lists.extend(human);
        }
    };
    group(
        PROSE,
        quoted("", &mut words.iter()),
        directory,
        (3..=4).contains(&words.len()).then_some(PEOPLE),
    );
    if words.len() >= 3 {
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
            group(
                ONE_WORD_SHORT,
                rest,
                None,
                (words.len() == 4).then_some(PEOPLE_ONE_WORD_SHORT),
            );
        }
    }
    group(
        OUTPUT,
        quoted("output:", &mut words.iter()),
        directory,
        None,
    );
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
        let start = self.finished;
        for group in lists.chunk_by(|a, b| a.base == b.base) {
            // A continuation can stop before the unrestricted list.
            // In that case run only the query its first page read.
            let base = group[0].base.checked_sub(start).and_then(|i| lists.get(i));
            let mut ranked: Option<Page> = None;
            for list in group {
                #[cfg(test)]
                let until = STOP_BEFORE
                    .with(|stop| stop.get().filter(|what| *what == list.what()))
                    .map(|_| Instant::now())
                    .or(until);
                let done = in_time(until, || {
                    ReadLimit::timed(list.what(), || {
                        self.read_list(brief, list, base, &mut ranked)
                    })
                })?;
                if done.is_none() {
                    return Ok(&lists[self.finished - start..]);
                }
                self.finished += 1;
            }
        }
        Ok(&[])
    }

    /// BM25 uses whole-index statistics. Restricting the complete order
    /// leaves scores and ties alone. A prefix could miss every local or
    /// human hit, so it can never supply another list.
    fn read_list(
        &mut self,
        brief: &BriefContext<'_, '_>,
        list: &List,
        base: Option<&List>,
        ranked: &mut Option<Page>,
    ) -> Result<(), StoreError> {
        if let Some(base) = base {
            if ranked.is_none() {
                *ranked = Some(best(brief, &base.query)?);
            }
            let page = ranked.as_ref().expect("ranked this group");
            if self.finished == list.base {
                self.cut |= page.more;
                self.add(list.name, &page.rows);
                return Ok(());
            }
            if page.complete {
                match &list.directory {
                    // `here` names the invocation's worktrees, not a literal path.
                    Some(dir) if dir.eq_ignore_ascii_case("here") => {}
                    Some(dir) => {
                        let sessions: Vec<_> =
                            page.rows.iter().map(|row| row.session.as_str()).collect();
                        let inside = brief.reader.sessions_recorded_under(dir, &sessions)?;
                        self.add(
                            list.name,
                            page.rows.iter().filter(|row| inside.contains(&row.session)),
                        );
                        return Ok(());
                    }
                    None => {
                        self.add(list.name, page.rows.iter().filter(|row| row.human));
                        return Ok(());
                    }
                }
            }
        }
        let page = best(brief, &list.query)?;
        self.cut |= page.more;
        self.add(list.name, &page.rows);
        Ok(())
    }

    fn add<'a>(&mut self, name: &'static str, rows: impl IntoIterator<Item = &'a Row>) {
        for (place, row) in (1..).zip(rows) {
            let placed = self
                .found
                .entry(row.message.clone())
                .or_insert_with(|| Placed {
                    hit: Hit {
                        session: row.session.clone(),
                        message: row.message.clone(),
                        output_block: None,
                        found_in: Vec::new(),
                    },
                    at: row.at,
                    places: Vec::new(),
                });
            if name == OUTPUT {
                placed.hit.output_block = row.output_block;
            }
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
    output_block: Option<polylogue_store::query::execute::OutputBlock>,
    human: bool,
    session: String,
    message: String,
    at: Option<jiff::Timestamp>,
}

struct Page {
    rows: Vec<Row>,
    more: bool,
    complete: bool,
}

/// The best hits of one list, and whether it has more.
fn best(brief: &BriefContext<'_, '_>, query: &str) -> Result<Page, StoreError> {
    use crate::daemon::query::{QueryRequest, execution_options, unread_output};
    // These are fixed word lists. Keep their native hit blocks on this
    // snapshot rather than serializing a listing and rediscovering the hits.
    let ask = QueryRequest {
        page_size: Some(BEST_OF_EACH as u64),
        fields: &[
            "id".into(),
            "session".into(),
            "at".into(),
            "written_by".into(),
        ],
        ..QueryRequest::new(query, Arc::clone(brief.context))
    };
    let options = execution_options(brief.reader, &ask, 0).map_err(|f| failed(query, &f))?;
    let selection = brief.reader.prepare_query_selection(query, &options)?;
    let program = selection.program();
    let mut answer = brief.reader.query_page(program, None)?;
    let blocks = answer.output_blocks(program);
    let mut rows = Vec::with_capacity(answer.rows.len());
    for (row, output_block) in answer.rows.iter_mut().zip(blocks) {
        polylogue_store::query::execute::present(program, row)?;
        if let (Some(session), Some(message)) = (row["session"].as_str(), row["id"].as_str()) {
            rows.push(Row {
                output_block,
                human: row["written_by"] == "human",
                session: session.to_owned(),
                message: message.to_owned(),
                at: row["at"].as_str().and_then(|at| at.parse().ok()),
            });
        }
    }
    Ok(Page {
        more: answer.more,
        complete: !answer.more
            && program.incomplete.is_empty()
            && rows.len() == answer.rows.len()
            && (!rows.is_empty()
                || unread_output(brief.reader, program)
                    .map_err(|f| failed(query, &f))?
                    .is_none()),
        rows,
    })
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
