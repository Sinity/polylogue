//! The brief of a search: what is already known that bears on a text.

use super::directory::scope_dirs;
use super::fit::Fitter;
use super::notes::{note_item, unjudged_other_annotations};
use super::{
    BriefContext, PreparedBrief, SEARCH_PAGE, SearchSummary, brief_command, delivered, first_line,
    recall,
};
use crate::daemon::query::annotations;
use crate::protocol::ProductCode as _;
use polylogue_model::{DeliveryEvent, Reference, SessionId};
use polylogue_store::StoreError;
use serde_json::Value;
use std::fmt::Write as _;
use std::path::Path;

/// One message a search brief found.
struct Hit {
    session: String,
    message: String,
    /// The lists that rank it, by name.
    found_in: Vec<&'static str>,
}

/// A search brief's query: messages with every word in prose, every word in
/// tool output, ranked together by reciprocal rank fusion. With three
/// words or more, the messages holding all but one of them in prose are
/// further lists, one per word left out: a message holding more of the
/// words is in more lists and fuses higher, and a message that misses one
/// word of the question is still found. With three or four words the
/// messages a person submitted that hold every word are a list of their
/// own, and with four so are those holding all but one. With
/// `directory`, the word hits in
/// sessions there rank once more, each word list in a list of its own. A
/// directory list holds hits only: ranking every message of the directory
/// would read the directory's whole history to place a handful of rows.
/// Also the name of each list, in `found_in`'s numbering.
fn search_query(
    words: &[String],
    text: &str,
    similarity: bool,
    directory: Option<&str>,
    excluded_sessions: &[SessionId],
) -> Option<(String, Vec<&'static str>)> {
    let quoted = |prefix: &str, words: &mut dyn Iterator<Item = &String>| {
        words
            .map(|w| format!("{prefix}{}", annotations::quoted(w)))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let mut excluded = String::from("NOT written_by:harness");
    for session in excluded_sessions {
        write!(
            excluded,
            " NOT session:{}",
            annotations::quoted(&session.to_string())
        )
        .expect("writing to a String");
    }
    if similarity {
        return Some((
            format!(
                "messages where {excluded} similar:{}",
                annotations::quoted(text)
            ),
            vec!["semantic"],
        ));
    }
    let mut lists: Vec<(&'static str, String)> = Vec::new();
    let mut word_terms = Vec::new();
    if !words.is_empty() {
        for (name, prefix) in [("prose", ""), ("output", "output:")] {
            let terms = quoted(prefix, &mut words.iter());
            lists.push((name, format!("messages where {excluded} {terms}")));
            word_terms.push(terms);
        }
    }
    if words.len() >= 3 {
        // What people submitted is searched once more by itself: an agent
        // restating a person outranks the person's own, shorter message.
        // A conjunction of two common words filtered by writer reads every
        // message that holds both, so these lists keep three words or more.
        if words.len() <= 4 {
            lists.push((
                PEOPLE,
                format!(
                    "messages where {excluded} written_by:human {}",
                    quoted("", &mut words.iter())
                ),
            ));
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
            let rest = || {
                words
                    .iter()
                    .enumerate()
                    .filter(move |(at, _)| *at != left_out)
                    .map(|(_, word)| word)
            };
            lists.push((
                ONE_WORD_SHORT,
                format!("messages where {excluded} {}", quoted("", &mut rest())),
            ));
            if words.len() == 4 {
                lists.push((
                    PEOPLE_ONE_WORD_SHORT,
                    format!(
                        "messages where {excluded} written_by:human {}",
                        quoted("", &mut rest())
                    ),
                ));
            }
        }
    }
    let ((_, first), rest) = lists.split_first()?;
    let mut query = first.clone();
    for (_, other) in rest {
        query.push_str(&format!(" | union ({other})"));
    }
    if let Some(dir) = directory {
        for terms in &word_terms {
            query.push_str(&format!(
                " | fuse (messages where {excluded} cwd:{} {terms})",
                annotations::quoted(dir)
            ));
        }
    }
    Some((query, lists.iter().map(|(name, _)| *name).collect()))
}

/// The lists of messages that hold all of a search brief's words but one.
const ONE_WORD_SHORT: &str = "prose, one word short";
/// The lists of messages a person submitted: with every word, and with all
/// but one.
const PEOPLE: &str = "what people wrote";
const PEOPLE_ONE_WORD_SHORT: &str = "what people wrote, one word short";
/// The prompt a person submitted before a hit an agent wrote, found by
/// reading back from the hit.
const PROMPT_BEFORE_A_HIT: &str = "the prompt before a hit";

pub(super) fn recall_brief(
    brief: &BriefContext<'_, '_>,
    text_in: &str,
    cwd: Option<&Path>,
    for_session: Option<&SessionId>,
    cursor: Option<&str>,
    budget: u64,
) -> Result<PreparedBrief, StoreError> {
    use polylogue_store::Neighbour;
    let BriefContext {
        reader,
        delivery_id,
        context,
        ranking_identity,
        near,
        ..
    } = *brief;
    let mut seen_words = std::collections::BTreeSet::new();
    let words: Vec<String> = polylogue_model::text::tokens(text_in)
        .into_iter()
        .map(|(start, end)| polylogue_model::text::key(&text_in[start..end]))
        .filter(|word| seen_words.insert(word.clone()))
        .collect();
    let text = text_in.trim();
    let directory = cwd.and_then(|c| scope_dirs(c).pop());
    let caller = context
        .invocation()
        .calling_session()
        .and_then(|id| SessionId::parse(id).ok());
    let recipient = for_session.or(caller.as_ref());
    let excluded_sessions = recipient
        .map(|session| reader.logical_sessions(session))
        .transpose()?
        .unwrap_or_default();
    // A union with similar: ranks the entire archive before returning
    // even the first word hit. On its own, similarity can instead read
    // from the best vectors. Continue each query with its own cursor.
    let semantic_cursor = cursor.and_then(|c| c.strip_prefix("semantic-"));
    let can_rank = near.is_some() && !text.is_empty();
    let mut similarity = semantic_cursor.is_some() || (words.is_empty() && can_rank);
    let cursor = semantic_cursor.or(cursor);
    // Longer questions often have two words supplied by the asker
    // rather than the source. Rank submissions separately, reading each
    // posting list once instead of fusing every pair of omissions.
    let wider = cursor.is_none() && words.len() >= 5;
    let submissions = if wider {
        reader.matching_prompts(&words, words.len() - 2, &excluded_sessions, 8)?
    } else {
        Vec::new()
    };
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
    let named = if cursor.is_none() && words.len() >= 3 && !identifiers.is_empty() {
        reader.matching_prompts(&identifiers, 1, &excluded_sessions, SEARCH_PAGE as usize)?
    } else {
        Vec::new()
    };
    let mut lexical = None;
    let mut similarity_failed = None;
    let found = loop {
        let Some((query, indexes)) = search_query(
            &words,
            text,
            similarity,
            directory.as_deref(),
            &excluded_sessions,
        ) else {
            break None;
        };
        let answer = crate::daemon::query::recall_page(
            reader,
            crate::daemon::query::QueryRequest {
                cursor,
                page_size: Some(SEARCH_PAGE),
                embeddings: similarity,
                ranking_identity: similarity
                    .then(|| ranking_identity.map(str::to_owned))
                    .flatten(),
                near: if similarity { near } else { None },
                ..crate::daemon::query::QueryRequest::new(&query, std::sync::Arc::clone(context))
            },
        );
        match answer {
            Ok(page) => {
                let rows = page
                    .value
                    .into_rows()
                    .map_err(|f| search_failure(&query, &f))?;
                if !similarity
                    && cursor.is_none()
                    && rows.rows.is_empty()
                    && submissions.is_empty()
                    && named.is_empty()
                    && can_rank
                {
                    lexical = Some((rows, indexes));
                    similarity = true;
                    continue;
                }
                break Some((rows, indexes));
            }
            // The provider could not embed the text: the words still search.
            Err(f) if similarity && cursor.is_none() && f.is(polylogue_model::Code::Embed) => {
                similarity_failed = Some(f.error.message);
                break lexical;
            }
            Err(f) => return Err(search_failure(&query, &f)),
        }
    };
    let mut page: Vec<Hit> = Vec::new();
    let mut indexes: Vec<&'static str> = Vec::new();
    let mut next = None;
    if let Some((answer, names)) = found {
        if similarity && !answer.incomplete.is_empty() {
            similarity_failed = Some(answer.incomplete.join(" "));
        }
        let mut exhausted = false;
        for row in &answer.rows {
            let field = |name: &str| row.get(name).unwrap_or(&Value::Null);
            // Without fusion one list ranks every row it ranks at all.
            let mut found_in: Vec<&'static str> = match row.get("found_in") {
                Some(lists) => lists
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|n| names.get(n.as_u64()? as usize - 1).copied())
                    .collect(),
                None if field("rank").is_null() => vec![],
                None => vec![names[0]],
            };
            let mut named = Vec::new();
            found_in.retain(|name| {
                let new = !named.contains(name);
                named.push(*name);
                new
            });
            // Rows no list ranks (messages with no vector and no word)
            // come last: the hits have ended.
            if found_in.is_empty() {
                exhausted = true;
                break;
            }
            let (Some(session), Some(message)) = (field("session").as_str(), field("id").as_str())
            else {
                continue;
            };
            page.push(Hit {
                session: session.to_owned(),
                message: message.to_owned(),
                found_in,
            });
        }
        if !exhausted {
            next = answer.next.map(|c| {
                if similarity {
                    format!("semantic-{c}")
                } else {
                    c
                }
            });
        }
        for name in names {
            if !indexes.contains(&name) {
                indexes.push(name);
            }
        }
    }
    for (hits, source) in [
        (submissions, "submission missing at most two words"),
        (named, "submission matching an identifier phrase"),
    ] {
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
    let mut sessions: Vec<String> = Vec::new();
    for h in &page {
        if !sessions.contains(&h.session) {
            sessions.push(h.session.clone());
        }
    }

    let mut out = first_line("recall", delivery_id);
    writeln!(
        out,
        "Polylogue recall for {:?}{}",
        text_in.trim(),
        delivered(delivery_id)
    )
    .expect("writing to a String");
    if cursor.is_some() {
        writeln!(out, "A later page of hits.").expect("writing to a String");
    }
    if let Some(reason) = &similarity_failed {
        writeln!(out, "Similarity unavailable ({reason}).").expect("writing to a String");
    }
    if similarity && !words.is_empty() && !page.is_empty() {
        writeln!(out, "No word hits. Showing related messages by similarity.")
            .expect("writing to a String");
    } else if !similarity && can_rank {
        writeln!(
            out,
            "Word hits only. Use similar: to search for related wording."
        )
        .expect("writing to a String");
    }
    if wider {
        writeln!(
            out,
            "First page includes up to eight separately ranked submissions missing at most two words."
        )
        .expect("writing to a String");
    }
    if page.is_empty() {
        writeln!(
            out,
            "No stored message matches{}.",
            if words.is_empty() {
                String::new()
            } else if words.len() >= 3 {
                format!(" all, or all but one, of: {}", words.join(", "))
            } else {
                format!(" all of: {}", words.join(", "))
            }
        )
        .expect("writing to a String");
        if !similarity && similarity_failed.is_none() {
            writeln!(
                out,
                "semantic search is off, so related work under other wording may exist"
            )
            .expect("writing to a String");
        }
    }

    // The messages found, and before each one an agent wrote the prompt a
    // person submitted last: the statement an agent discusses is usually
    // the prompt it answers, and full text cannot search by writer.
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
    let mut snippets = reader.output_snippets(&words, &output)?;
    for h in &page {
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
    let entries = recall::place(&words, candidates);

    let search_summary = SearchSummary {
        words: words.clone(),
        indexes: indexes.iter().map(|i| (*i).to_owned()).collect(),
        hits: page.len(),
        sessions: sessions.len(),
        more: next.is_some(),
    };
    let brief_command = brief_command(text, cwd, recipient);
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
            "\nHow this was found: {}{}; \
         {} hits in {} sessions{}. Before each hit an agent wrote, the last prompt a person \
         submitted was read and is listed when it holds the words. Order: what people wrote, \
         then what agents and tools wrote; within each, more of the distinct words first.",
            search_summary
                .indexes
                .iter()
                .map(|i| match i.as_str() {
                    "prose" => "every word in prose",
                    "output" => "every word in tool output",
                    ONE_WORD_SHORT => "all but one of the words in prose",
                    PEOPLE => "every word in what people wrote",
                    PEOPLE_ONE_WORD_SHORT => "all but one of the words in what people wrote",
                    _ => "similarity to the whole text",
                })
                .collect::<Vec<_>>()
                .join(", "),
            if similarity {
                ""
            } else if directory.is_some() && !search_summary.words.is_empty() {
                ", ranked together by reciprocal rank fusion with the hits in this directory's sessions ranked once more"
            } else {
                ", ranked together by reciprocal rank fusion"
            },
            search_summary.hits,
            search_summary.sessions,
            // The runnable next call already carries the cursor. Its
            // encoded query can consume a small brief's entire budget.
            if next.is_some() { ", with more on the next page" } else { "" }
        )
        .expect("writing to a String");
    }
    // Notes on the sessions found, with their author and judgment: read the
    // accepted subset once per session, never infer trust from authorship.
    let mut notes = Vec::new();
    let mut noted: Vec<Reference> = Vec::new();
    for entry in &entries {
        let Ok(id) = SessionId::parse(&entry.candidate.passage.session) else {
            continue;
        };
        let session = Reference::Session(id);
        if noted.contains(&session) {
            continue;
        }
        let about = annotations::about(std::slice::from_ref(&session));
        noted.push(session);
        let session_notes = annotations::list(reader, &about, context)?;
        let accepted = if session_notes.iter().any(|n| n.fact.author.is_agent()) {
            annotations::ids(
                reader,
                &format!("{about} agent:true judged:accepted"),
                context,
            )?
        } else {
            Vec::new()
        };
        for note in session_notes {
            let judged = accepted
                .iter()
                .any(|r| r.revision.as_ref() == Some(&note.fact.id));
            notes.push(note_item(reader, &note, judged, context)?);
        }
    }
    if !noted.is_empty() {
        let unjudged = unjudged_other_annotations(reader, &noted, context)?;
        if unjudged != 0 {
            writeln!(
                closing,
                "{unjudged} agent annotations on these sessions have no operator judgment."
            )
            .expect("writing to a String");
        }
    }
    let pull = format!("{brief_command} --budget none");
    let (people, agents): (Vec<_>, Vec<_>) = entries
        .into_iter()
        .map(|entry| recall::Hit {
            entry,
            reader,
            words: words.len(),
            zone: context.clock.day.zone(),
        })
        .partition(|hit| hit.entry.by_a_person());
    let mut fit = Fitter::new(budget, out);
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
        next,
        ..fit.finish(DeliveryEvent::SearchBrief, &closing)?
    })
}

/// A search brief query's failure keeps the code it failed with.
fn search_failure(query: &str, failure: &command_surface::Failure) -> StoreError {
    StoreError::Selection {
        code: failure
            .product_code()
            .unwrap_or(polylogue_model::Code::Internal),
        message: format!("search brief query {query:?}: {}", failure.message),
    }
}
