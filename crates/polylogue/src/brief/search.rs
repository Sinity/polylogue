//! The brief of a search: what is already known that bears on a text.

use super::directory::scope_dirs;
use super::fit::{Fitter, Item};
use super::notes::{note_item, unjudged_other_annotations};
use super::{
    BriefContext, PreparedBrief, SEARCH_PAGE, SearchSummary, brief_command, delivered, first_line,
    recall,
};
use crate::daemon::query::annotations;
use crate::protocol::ProductCode as _;
use polylogue_model::{DeliveryEvent, Reference, SessionId};
use polylogue_store::read::limit::ReadLimit;
use polylogue_store::{Neighbour, Reader, StoreError};
use serde_json::Value;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

/// One message a search brief found.
pub(in crate::brief) struct Hit {
    session: String,
    pub message: String,
    /// The lists that rank it, by name.
    found_in: Vec<&'static str>,
}

pub(super) mod lists;
use lists::{
    BEST_OF_EACH, ONE_WORD_SHORT, OUTPUT, PEOPLE, PEOPLE_ONE_WORD_SHORT, PROSE, Ranking, in_time,
};

/// The prompt a person submitted before a hit an agent wrote, found by
/// reading back from the hit.
const PROMPT_BEFORE_A_HIT: &str = "the prompt before a hit";

/// What a search found, before any of it is read or fitted.
struct Collected {
    words: Vec<String>,
    /// Similarity could rank the text.
    can_rank: bool,
    /// Similarity ranked these hits, rather than their words.
    similarity: bool,
    similarity_failed: Option<String>,
    /// Submissions missing up to two words were searched for separately.
    wider: bool,
    /// A cursor asked for this page.
    later_page: bool,
    /// Hits in the directory's sessions were ranked once more.
    in_directory: bool,
    hits: Vec<Hit>,
    /// The lists that were searched, by name.
    indexes: Vec<&'static str>,
    /// Some list has more hits than the best that were ranked.
    cut: bool,
    /// What the deadline left no time to search.
    late: Vec<&'static str>,
    next: Option<String>,
}

/// The brief of the search `text_in`: collects the messages that bear on it,
/// reads their passages and the notes on their sessions, then fits all of it
/// to `budget`.
pub(super) fn recall_brief(
    brief: &BriefContext<'_, '_>,
    text_in: &str,
    cwd: Option<&Path>,
    for_session: Option<&SessionId>,
    cursor: Option<&str>,
    budget: u64,
) -> Result<PreparedBrief, StoreError> {
    let BriefContext {
        reader, context, ..
    } = *brief;
    let caller = context
        .invocation()
        .calling_session()
        .and_then(|id| SessionId::parse(id).ok());
    let recipient = for_session.or(caller.as_ref());
    let directory = cwd.and_then(|c| scope_dirs(c).pop());
    let found = collect(brief, text_in, directory.as_deref(), recipient, cursor)?;
    let entries = recall::place(
        &found.words,
        ReadLimit::timed("passages", || passages(reader, &found))?,
    );
    let search_summary = found.summary();
    let mut closing = found.closing(&search_summary);
    let sessions = sessions_of(&entries);
    let notes = session_notes(reader, &sessions, context)?;
    if !sessions.is_empty() {
        let unjudged = unjudged_other_annotations(reader, &sessions, context)?;
        if unjudged != 0 {
            writeln!(
                closing,
                "{unjudged} agent annotations on these sessions have no operator judgment."
            )
            .expect("writing to a String");
        }
    }
    let words = found.words.len();
    let pull = format!(
        "{} --budget none",
        brief_command(text_in.trim(), cwd, recipient)
    );
    let (people, agents): (Vec<_>, Vec<_>) = entries
        .into_iter()
        .map(|entry| recall::Hit {
            entry,
            reader,
            words,
            zone: context.clock.day.zone(),
        })
        .partition(|hit| hit.entry.by_a_person());
    let mut opening = found.opening(text_in, brief.delivery_id);
    if found.hits.is_empty()
        && let Some(unread) =
            crate::daemon::query::outputs_not_read(reader.unread_outputs(None)?, false)
    {
        writeln!(opening, "{unread}.").expect("writing to a String");
    }
    let mut fit = Fitter::new(budget, opening);
    for &what in &found.late {
        fit.missed(what);
    }
    let heading = format!(
        "What people submitted ({}), including any quoted text:\n",
        people.len()
    );
    fit.section(&heading, people, "messages people wrote", &pull);
    fit.section(
        "Notes on these sessions:",
        notes,
        "notes on these sessions",
        &pull,
    );
    let heading = format!("What agents and tools wrote about it ({}):\n", agents.len());
    fit.section(&heading, agents, "messages agents and tools wrote", &pull);
    Ok(PreparedBrief {
        search_summary: Some(search_summary),
        next: found.next,
        ..fit.finish(DeliveryEvent::SearchBrief, &closing)?
    })
}

/// Searches for `text_in`: by its words, else by similarity.
fn collect(
    brief: &BriefContext<'_, '_>,
    text_in: &str,
    directory: Option<&str>,
    recipient: Option<&SessionId>,
    cursor: Option<&str>,
) -> Result<Collected, StoreError> {
    let BriefContext { reader, near, .. } = *brief;
    let mut seen_words = std::collections::BTreeSet::new();
    let words: Vec<String> = polylogue_model::text::tokens(text_in)
        .into_iter()
        .map(|(start, end)| polylogue_model::text::key(&text_in[start..end]))
        .filter(|word| seen_words.insert(word.clone()))
        .collect();
    let text = text_in.trim();
    let excluded_sessions = recipient
        .map(|session| reader.logical_sessions(session))
        .transpose()?
        .unwrap_or_default();
    // Similarity reads from the best vectors by itself, and only when no
    // word is found. Each continuation stays with the search that began it.
    let semantic_cursor = cursor.and_then(|c| c.strip_prefix("semantic-"));
    let can_rank = near.is_some() && !text.is_empty();
    let excluded = lists::excluded(&excluded_sessions);
    let every = lists::lists(&words, directory, &excluded);
    let by_words = semantic_cursor.is_none() && !every.is_empty();
    let place = cursor
        .filter(|_| semantic_cursor.is_none())
        .map(|cursor| WordCursor::parse(cursor, &every, reader))
        .transpose()?;
    // What was found is still to be read when the lists stop.
    let until = ReadLimit::current()
        .and_then(|limit| limit.deadline())
        .and_then(|deadline| {
            let left = deadline.saturating_duration_since(Instant::now());
            deadline.checked_sub(crate::daemon::service::answer_reserve(left))
        });
    let mut ranking = Ranking::default();
    let mut late: Vec<&'static str> = Vec::new();
    // What people and agents wrote first, then tool output.
    let written = every.partition_point(|list| list.name != OUTPUT);
    if by_words && place.is_none() {
        let missed = ranking.read(brief, &every[..written], until)?;
        late.extend(missed.iter().map(lists::List::what));
    }
    // Longer questions often have two words supplied by the asker
    // rather than the source. Rank submissions separately, reading each
    // posting list once instead of fusing every pair of omissions.
    let mut wider = cursor.is_none() && words.len() >= 5;
    let mut submissions = Vec::new();
    if wider {
        match in_time(until, || {
            ReadLimit::timed(NEARLY, || {
                reader.matching_prompts(&words, words.len() - 2, &excluded_sessions, 8)
            })
        })? {
            Some(found) => submissions = found,
            None => {
                late.push(NEARLY);
                wider = false;
            }
        }
    }
    // A field name is often the only part of a question present in
    // the original submission. Keep its words adjacent in this list.
    let folded = polylogue_model::text::key(text);
    let mut seen_names = std::collections::BTreeSet::new();
    let identifiers = folded
        .split(|c: char| !c.is_alphanumeric() && !matches!(c, '_' | '-' | '.'))
        .filter_map(|s| {
            let parts = polylogue_model::text::tokens(s);
            (parts.len() >= 2 && s.chars().any(char::is_alphabetic)).then(|| {
                parts
                    .into_iter()
                    .map(|(a, b)| &s[a..b])
                    .collect::<Vec<_>>()
                    .join(" ")
            })
        })
        .filter(|name| seen_names.insert(name.clone()))
        .collect::<Vec<_>>();
    let mut named = Vec::new();
    if cursor.is_none() && words.len() >= 3 && !identifiers.is_empty() {
        match in_time(until, || {
            ReadLimit::timed(NAMED, || {
                reader.matching_prompts(&identifiers, 1, &excluded_sessions, SEARCH_PAGE as usize)
            })
        })? {
            Some(found) => named = found,
            None => late.push(NAMED),
        }
    }
    let mut page: Vec<Hit> = Vec::new();
    let mut indexes: Vec<&'static str> = Vec::new();
    let mut next = None;
    let mut cut = false;
    if by_words {
        match &place {
            None => {
                let rest: &[lists::List] = if ranking.finished == written {
                    &every[written..]
                } else {
                    // The time ended before them.
                    late.extend(every[written..].iter().map(lists::List::what));
                    &[]
                };
                let missed = ranking.read(brief, rest, until)?;
                late.extend(missed.iter().map(lists::List::what));
                if ranking.finished == 0 {
                    return Err(StoreError::ReadDeadlineExceeded);
                }
            }
            // A page goes on in the order of the lists the first page had.
            Some(place) => {
                let missed = ranking.read(brief, &every[..place.lists], until)?;
                if !missed.is_empty() {
                    return Err(StoreError::ReadDeadlineExceeded);
                }
            }
        }
        for list in &every[..ranking.finished] {
            if !indexes.contains(&list.name) {
                indexes.push(list.name);
            }
        }
        cut = ranking.cut;
        let finished = ranking.finished;
        let from = place.as_ref().map_or(0, |place| place.from);
        let to = from + SEARCH_PAGE as usize;
        let ranked = ranking.ranked();
        if ranked.len() > to {
            next = Some(WordCursor::new(to, finished, &every, reader)?.to_string());
        }
        page = ranked
            .into_iter()
            .skip(from)
            .take(SEARCH_PAGE as usize)
            .collect();
    }
    let nothing = page.is_empty() && submissions.is_empty() && named.is_empty() && late.is_empty();
    let mut similarity = false;
    let mut similarity_failed = None;
    if semantic_cursor.is_some() || (can_rank && cursor.is_none() && nothing) {
        match similar(brief, text, &excluded, semantic_cursor) {
            Ok(found) => {
                similarity = true;
                (page, next, similarity_failed) = found;
                indexes = vec![SEMANTIC];
            }
            // The provider could not embed the text: the words still search.
            Err(StoreError::Selection {
                code: polylogue_model::Code::Embed,
                message,
            }) if cursor.is_none() => {
                similarity = false;
                similarity_failed = Some(message);
            }
            Err(error) => return Err(error),
        }
    }
    for (hits, source) in [(submissions, NEARLY), (named, NAMED)] {
        for (session, message) in hits {
            if !page.iter().any(|h| h.message == message) {
                page.push(Hit {
                    session,
                    message,
                    found_in: vec![source],
                });
            }
        }
    }
    Ok(Collected {
        can_rank,
        similarity,
        similarity_failed,
        wider,
        later_page: cursor.is_some(),
        in_directory: directory.is_some(),
        hits: page,
        indexes,
        cut,
        late,
        next,
        words,
    })
}

/// The submissions searched for separately on the first page.
const NEARLY: &str = "submission missing at most two words";
const NAMED: &str = "submission matching an identifier phrase";
const SEMANTIC: &str = "semantic";

/// Where the next page of a word search starts. The lists rank a text over
/// the whole archive, so a page goes on only over the search text and the
/// lists its first page read.
struct WordCursor {
    /// How many hits the pages before it gave.
    from: usize,
    /// How many lists were ranked, in their order.
    lists: usize,
    /// Of the lists' queries and the search text they read.
    identity: String,
}

impl WordCursor {
    fn new(
        from: usize,
        lists: usize,
        every: &[lists::List],
        reader: &Reader<'_>,
    ) -> Result<Self, StoreError> {
        let mut digest = blake3::Hasher::new();
        for list in every {
            digest.update(list.query().as_bytes());
            digest.update(&[0]);
        }
        let position = serde_json::to_vec(&reader.search_position()?)?;
        digest.update(&position);
        Ok(Self {
            from,
            lists,
            identity: digest.finalize().to_hex()[..16].to_owned(),
        })
    }

    fn parse(cursor: &str, every: &[lists::List], reader: &Reader<'_>) -> Result<Self, StoreError> {
        let refused = |code, message: &str| StoreError::Selection {
            code,
            message: message.to_owned(),
        };
        let mut parts = cursor.strip_prefix("words-").unwrap_or("").split('-');
        let (Some(from), Some(lists), Some(identity), None) = (
            parts.next().and_then(|n| n.parse::<usize>().ok()),
            parts
                .next()
                .and_then(|n| n.parse::<usize>().ok())
                .filter(|n| (1..=every.len()).contains(n)),
            parts.next(),
            parts.next(),
        ) else {
            return Err(refused(
                polylogue_model::Code::BadValue,
                "this cursor belongs to no page of this search",
            ));
        };
        let expected = Self::new(from, lists, every, reader)?;
        if expected.identity != identity {
            return Err(refused(
                polylogue_model::Code::StaleCursor,
                "the search or the text it reads changed; run the search again without its cursor",
            ));
        }
        Ok(expected)
    }
}

impl std::fmt::Display for WordCursor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "words-{}-{}-{}", self.from, self.lists, self.identity)
    }
}

/// A page of the messages most similar to the text, the cursor of the next
/// one and why the ranking is incomplete.
type Similar = (Vec<Hit>, Option<String>, Option<String>);

fn similar(
    brief: &BriefContext<'_, '_>,
    text: &str,
    excluded: &str,
    cursor: Option<&str>,
) -> Result<Similar, StoreError> {
    let query = format!(
        "messages where {excluded} similar:{}",
        annotations::quoted(text)
    );
    let answer = ReadLimit::timed(SEMANTIC, || {
        crate::daemon::query::recall_page(
            brief.reader,
            crate::daemon::query::QueryRequest {
                cursor,
                page_size: Some(SEARCH_PAGE),
                embeddings: true,
                ranking_identity: brief.ranking_identity.map(str::to_owned),
                near: brief.near,
                ..crate::daemon::query::QueryRequest::new(&query, Arc::clone(brief.context))
            },
        )
    })
    .map_err(|failure| {
        if failure.is(polylogue_model::Code::Embed) {
            StoreError::Selection {
                code: polylogue_model::Code::Embed,
                message: failure.error.message,
            }
        } else {
            lists::failed(&query, &failure)
        }
    })?
    .value
    .into_rows()
    .map_err(|failure| lists::failed(&query, &failure))?;
    let incomplete = (!answer.incomplete.is_empty()).then(|| answer.incomplete.join(" "));
    let mut hits = Vec::new();
    for row in &answer.rows {
        // Messages with no vector come last, unranked: the hits have ended.
        if row.get("rank").is_none_or(Value::is_null) {
            return Ok((hits, None, incomplete));
        }
        let text = |name: &str| row.get(name).and_then(Value::as_str);
        if let (Some(session), Some(message)) = (text("session"), text("id")) {
            hits.push(Hit {
                session: session.to_owned(),
                message: message.to_owned(),
                found_in: vec![SEMANTIC],
            });
        }
    }
    let next = answer.next.map(|cursor| format!("semantic-{cursor}"));
    Ok((hits, next, incomplete))
}

impl Collected {
    /// What the brief says before its entries.
    fn opening(&self, text_in: &str, delivery_id: Option<&str>) -> String {
        let mut out = first_line("recall", delivery_id);
        writeln!(
            out,
            "Polylogue recall for {:?}{}",
            text_in.trim(),
            delivered(delivery_id)
        )
        .expect("writing to a String");
        if self.later_page {
            writeln!(out, "A later page of hits.").expect("writing to a String");
        }
        if let Some(reason) = &self.similarity_failed {
            writeln!(out, "Similarity unavailable ({reason}).").expect("writing to a String");
        }
        if self.similarity && !self.words.is_empty() && !self.hits.is_empty() {
            writeln!(out, "No word hits. Showing related messages by similarity.")
                .expect("writing to a String");
        } else if !self.similarity && self.can_rank {
            writeln!(
                out,
                "Word hits only. Use similar: to search for related wording."
            )
            .expect("writing to a String");
        }
        if self.wider {
            writeln!(
            out,
            "First page includes up to eight separately ranked submissions missing at most two words."
        )
        .expect("writing to a String");
        }
        if self.hits.is_empty() && !self.late.is_empty() {
            writeln!(
                out,
                "No hit in what was searched before the deadline. The search is unfinished."
            )
            .expect("writing to a String");
        } else if self.hits.is_empty() {
            writeln!(
                out,
                "No stored message matches{}.",
                if self.words.is_empty() {
                    String::new()
                } else if self.words.len() >= 3 {
                    format!(" all, or all but one, of: {}", self.words.join(", "))
                } else {
                    format!(" all of: {}", self.words.join(", "))
                }
            )
            .expect("writing to a String");
            if !self.similarity && self.similarity_failed.is_none() {
                writeln!(
                    out,
                    "semantic search is off, so related work under other wording may exist"
                )
                .expect("writing to a String");
            }
        }

        out
    }

    fn summary(&self) -> SearchSummary {
        let mut sessions: Vec<&str> = Vec::new();
        for hit in &self.hits {
            if !sessions.contains(&hit.session.as_str()) {
                sessions.push(&hit.session);
            }
        }
        SearchSummary {
            words: self.words.clone(),
            indexes: self.indexes.iter().map(|i| (*i).to_owned()).collect(),
            hits: self.hits.len(),
            sessions: sessions.len(),
            more: self.next.is_some(),
        }
    }

    /// How the entries were found, said after them.
    fn closing(&self, search_summary: &SearchSummary) -> String {
        let mut closing = String::new();
        if search_summary.indexes.is_empty() {
            writeln!(
                closing,
                "\nNo search ran: the text has no words to look for."
            )
            .expect("writing to a String");
        } else {
            writeln!(
            closing,
            "\nHow this was found: {}{}{}; \
         {} hits in {} sessions{}. Before each hit an agent wrote, the last prompt a person \
         submitted was read and is listed when it holds the words. Order: what people wrote, \
         then what agents and tools wrote; within each, more of the distinct words first.",
            search_summary
                .indexes
                .iter()
                .map(|i| match i.as_str() {
                    PROSE => "every word in prose",
                    OUTPUT => "every word in tool output",
                    ONE_WORD_SHORT => "all but one of the words in prose",
                    PEOPLE => "every word in what people wrote",
                    PEOPLE_ONE_WORD_SHORT => "all but one of the words in what people wrote",
                    _ => "similarity to the whole text",
                })
                .collect::<Vec<_>>()
                .join(", "),
            if self.similarity {
                ""
            } else if self.in_directory && !search_summary.words.is_empty() {
                ", ranked together by reciprocal rank fusion with the hits in this directory's sessions ranked once more"
            } else {
                ", ranked together by reciprocal rank fusion"
            },
            if self.cut {
                format!(", ranked among the best {BEST_OF_EACH} of each list")
            } else {
                String::new()
            },
            search_summary.hits,
            search_summary.sessions,
            // The runnable next call already carries the cursor. Its
            // encoded query can consume a small brief's entire budget.
            if self.next.is_some() { ", with more on the next page" } else { "" }
        )
        .expect("writing to a String");
        }
        closing
    }
}

/// The messages found, and before each one an agent wrote the prompt a
/// person submitted last: the statement an agent discusses is usually the
/// prompt it answers, and full text cannot search by writer.
fn passages(reader: &Reader<'_>, found: &Collected) -> Result<Vec<recall::Candidate>, StoreError> {
    let (words, page) = (&found.words, &found.hits);
    let mut titles: Vec<(String, Option<String>)> = Vec::new();
    let mut title = |session: &str| -> Result<Option<String>, StoreError> {
        if let Some((_, title)) = titles.iter().find(|(id, _)| id == session) {
            return Ok(title.clone());
        }
        let title = match SessionId::parse(session) {
            Ok(id) => reader.display_title(&id)?,
            Err(_) => None,
        };
        titles.push((session.to_owned(), title.clone()));
        Ok(title)
    };
    let query_keys: Vec<String> = words
        .iter()
        .map(|word| polylogue_model::text::key(word))
        .collect();
    let held = |text: &str| {
        let mut held = vec![false; query_keys.len()];
        for (start, end) in polylogue_model::text::tokens(text) {
            let word = polylogue_model::text::key(&text[start..end]);
            if let Some(at) = query_keys.iter().position(|q| *q == word) {
                held[at] = true;
            }
        }
        held.into_iter().filter(|h| *h).count()
    };
    let enough = if words.len() >= 3 { 2 } else { 1 };
    let mut candidates: Vec<recall::Candidate> = Vec::new();
    let mut prompts: Vec<recall::Candidate> = Vec::new();
    let output: Vec<_> = page
        .iter()
        .filter(|h| h.found_in.contains(&"output"))
        .map(|h| h.message.as_str())
        .collect();
    let mut snippets = reader.output_snippets(words, &output)?;
    for h in page {
        let Some(passage) = reader.passage(&h.message)? else {
            continue;
        };
        let mut before = None;
        if passage.written_by != "human"
            && let Some(prompt) =
                reader.neighbouring_passage(&h.message, Neighbour::PromptBefore)?
        {
            let known = page.iter().any(|h| h.message == prompt.message)
                || prompts.iter().any(|c| c.passage.message == prompt.message);
            if !known && held(&prompt.text) >= enough {
                prompts.push(recall::Candidate {
                    title: title(&prompt.session)?,
                    passage: prompt.clone(),
                    found_in: vec![PROMPT_BEFORE_A_HIT],
                    snippet: None,
                    before: None,
                    after: None,
                });
            }
            before = Some(prompt);
        }
        candidates.push(recall::Candidate {
            title: title(&passage.session)?,
            passage,
            found_in: h.found_in.clone(),
            snippet: snippets.remove(&h.message),
            before,
            after: None,
        });
    }
    candidates.extend(prompts);
    Ok(candidates)
}

/// The sessions of `entries`, each once, in their order.
fn sessions_of(entries: &[recall::Entry]) -> Vec<Reference> {
    let mut sessions = Vec::new();
    for entry in entries {
        if let Ok(id) = SessionId::parse(&entry.candidate.passage.session) {
            let session = Reference::Session(id);
            if !sessions.contains(&session) {
                sessions.push(session);
            }
        }
    }
    sessions
}

/// Notes on the sessions found, session by session, with their author and
/// judgment. One selection reads those on all of them, and one more which
/// agents' notes were accepted: trust is never inferred from authorship.
fn session_notes(
    reader: &Reader<'_>,
    sessions: &[Reference],
    context: &Arc<polylogue_reading::operation::Context>,
) -> Result<Vec<Item<'static>>, StoreError> {
    if sessions.is_empty() {
        return Ok(Vec::new());
    }
    let about = annotations::about(sessions);
    let found = annotations::list(reader, &about, context)?;
    let accepted = if found.iter().any(|note| note.fact.author.is_agent()) {
        annotations::ids(
            reader,
            &format!("{about} agent:true judged:accepted"),
            context,
        )?
    } else {
        Vec::new()
    };
    let mut notes = Vec::new();
    for session in sessions {
        for note in &found {
            if !note.fact.about().any(|reference| reference == session) {
                continue;
            }
            let judged = accepted
                .iter()
                .any(|r| r.revision.as_ref() == Some(&note.fact.id));
            notes.push(note_item(reader, note, judged, context)?);
        }
    }
    Ok(notes)
}
