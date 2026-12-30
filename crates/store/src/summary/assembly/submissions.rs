//! Which prompt of a cloud session each message is that was sent to it
//! ([`polylogue_model::cloud::Submission`]).
//!
//! That a message was sent does not show that the session got it. A prompt
//! in a record of the session shows it, and then the session shows the
//! message once, as that record has it. A record can also lack a message,
//! or hold it inside a longer prompt. So each prompt is at most one
//! submission's, equal texts go first, and a submission that no prompt is
//! stays a message of the session that says how it is known.
//!
//! A submission can name the turn it began, and the receipt of that turn
//! can say what the provider calls it. Then it is a prompt of that turn or
//! none.

use super::super::duplicates::Mark;
use super::lists::Item;
use super::{Assembly, Row};
use crate::Result;
use polylogue_model::cloud::{self, Submission};
use polylogue_model::{Block, Json};
use rusqlite::{Connection, OptionalExtension as _};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Why a submission is not shown beside the prompt that is it.
const HELD: &str = "a record of the session holds the message that was sent";
/// Why it is not shown when the prompt holds more than it.
pub(crate) const HELD_WITHIN: &str =
    "a record of the session holds the message that was sent, within a longer one";

/// How much later than the session the sender's clock can put a message, in
/// milliseconds.
const CLOCKS: i64 = 120_000;

/// A message sent to the session.
struct Sent {
    pk: i64,
    at: Option<i64>,
    launched: bool,
    text: String,
    /// The prompts of the turn it began, when that turn is known.
    turn: Option<Vec<usize>>,
}

/// A prompt some record of the session holds.
struct Prompt {
    pk: i64,
    at: Option<i64>,
    text: String,
}

impl Prompt {
    /// Whether the session can have got the message here. One it began with
    /// is before all others, whatever the clocks say.
    fn can_be(&self, sent: &Sent) -> bool {
        let in_time = match (sent.at, self.at) {
            (Some(sent), Some(got)) => sent <= got.saturating_add(CLOCKS),
            _ => true,
        };
        sent.launched || in_time
    }
}

/// A teleported transcript can state both the queued prompt and the
/// ordinary user record that consumed it. Require a unique direct child,
/// the same timestamp and identical plain text. Repeated sends stay apart.
pub(super) fn queued(
    conn: &Connection,
    session_pk: i64,
    rows: &HashMap<Item, Row>,
    marks: &mut HashMap<i64, Mark>,
) -> Result<()> {
    let mut pairs = conn.prepare_cached(
        "SELECT q.pk, min(m.pk) FROM message q JOIN message m
           ON m.session_pk=q.session_pk AND m.parent_id=q.id AND m.at=q.at
         WHERE q.session_pk=?1 AND q.role='user' AND m.role='user'
           AND json_extract(q.attrs_json, '$.attrs.queued_command')=1
           AND json_extract(m.attrs_json, '$.attrs.remoteSourced')=1
           AND json_extract(m.attrs_json, '$.attrs.queued_command') IS NULL
           AND m.written_by IN ('human','model','unknown')
         GROUP BY q.pk HAVING count(*)=1",
    )?;
    for pair in pairs.query_map([session_pk], |r| {
        Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?))
    })? {
        let (queued, direct) = pair?;
        if marks.contains_key(&queued) || marks.contains_key(&direct) {
            continue;
        }
        let blocks = crate::ordered_blocks::of_message(conn, queued, false)?;
        if matches!(blocks.as_slice(), [Block::Text{text}] if !text.is_empty())
            && blocks == crate::ordered_blocks::of_message(conn, direct, false)?
        {
            marks.insert(
                queued,
                (
                    rows[&Item::Message(direct)].id.clone(),
                    "the following user record holds the queued prompt",
                ),
            );
        }
    }
    Ok(())
}

/// The submissions among the rows of a session, the earliest first.
pub(super) fn of(rows: &HashMap<Item, Row>) -> Vec<i64> {
    let mut found: Vec<_> = rows
        .iter()
        .filter_map(|(item, row)| match item {
            Item::Message(pk) if cloud::is_submission(&row.id) => Some((row.at, &row.id, *pk)),
            _ => None,
        })
        .collect();
    found.sort_unstable();
    found.into_iter().map(|(.., pk)| pk).collect()
}

/// The submissions a record of the session holds, each with that record's
/// prompt.
pub(super) fn marks(
    conn: &Connection,
    assembly: &Assembly,
    submissions: &[i64],
) -> Result<HashMap<i64, Mark>> {
    let row = |pk| &assembly.rows[&Item::Message(pk)];
    let mut sent = Vec::with_capacity(submissions.len());
    let mut turns = Vec::new();
    for &pk in submissions {
        let text = text(conn, pk)?;
        // A record without its text can be any prompt.
        if !text.is_empty() {
            let kept = kept(conn, pk)?;
            if let Some(turn) = &kept.turn_id {
                turns.push((sent.len(), turn.clone()));
            }
            sent.push(Sent {
                pk,
                at: row(pk).at,
                launched: kept.launched(),
                text,
                turn: None,
            });
        }
    }
    if sent.is_empty() {
        return Ok(HashMap::new());
    }
    let listed: HashMap<_, _> = assembly
        .places()
        .map(|(_, pk, order)| (pk, order))
        .collect();
    let place = |pk| (listed.get(&pk).unwrap_or(&row(pk).order), &row(pk).id);
    let mut prompts = prompts(conn, assembly)?;
    prompts.sort_by_key(|prompt| place(prompt.pk));
    if !turns.is_empty()
        && let Some(receipts) = crate::cloud::receipts(conn, assembly.session_pk)?
    {
        for (n, turn) in turns {
            let turn = receipts.turns.iter().find(|known| known.id == turn);
            if let Some(known) = turn.and_then(|turn| turn.provider_ref.as_ref()) {
                let named = crate::cloud::named(conn, assembly.session_pk, known)?;
                sent[n].turn = Some(prompts_of(&named, &prompts, &place));
            }
        }
    }
    let held = held(&sent, &prompts).into_iter().zip(&sent);
    Ok(held
        .filter_map(|(held, sent)| {
            let (prompt, why) = held?;
            Some((sent.pk, (row(prompts[prompt].pk).id.clone(), why)))
        })
        .collect())
}

/// For each message sent, the prompt that is it and how that shows. Both
/// lists are in their order.
fn held(sent: &[Sent], prompts: &[Prompt]) -> Vec<Option<(usize, &'static str)>> {
    let mut held = vec![None; sent.len()];
    let mut taken = HashSet::new();
    for (sent, held) in sent.iter().zip(&mut held) {
        let Some(turn) = &sent.turn else { continue };
        let of_turn = |text: &dyn Fn(&str) -> bool| {
            let mut free = turn.iter().filter(|n| !taken.contains(*n));
            free.find(|n| text(&prompts[**n].text)).copied()
        };
        *held = match of_turn(&|text| text == sent.text) {
            Some(prompt) => Some((prompt, HELD)),
            None => of_turn(&|text| holds(text, &sent.text)).map(|prompt| (prompt, HELD_WITHIN)),
        };
        taken.extend(held.map(|(prompt, _)| prompt));
    }
    let mut alike = BTreeMap::<&str, (Vec<usize>, Vec<usize>)>::new();
    for (n, sent) in sent.iter().enumerate() {
        if sent.turn.is_none() {
            alike.entry(&sent.text).or_default().0.push(n);
        }
    }
    for (n, prompt) in prompts.iter().enumerate() {
        if !taken.contains(&n)
            && let Some((_, equal)) = alike.get_mut(prompt.text.as_str())
        {
            equal.push(n);
        }
    }
    for (submissions, equal) in alike.into_values() {
        for (n, prompt) in paired(sent, prompts, submissions, equal) {
            taken.insert(prompt);
            held[n] = Some((prompt, HELD));
        }
    }
    for (sent, held) in sent.iter().zip(&mut held) {
        if held.is_some() || sent.turn.is_some() {
            continue;
        }
        let mut holding = (0..prompts.len()).filter(|&n| {
            !taken.contains(&n) && prompts[n].can_be(sent) && holds(&prompts[n].text, &sent.text)
        });
        if let (Some(prompt), None) = (holding.next(), holding.next()) {
            taken.insert(prompt);
            *held = Some((prompt, HELD_WITHIN));
        }
    }
    held
}

/// Pairs the messages sent with one text and the prompts that have it.
fn paired(
    sent: &[Sent],
    prompts: &[Prompt],
    submissions: Vec<usize>,
    mut equal: Vec<usize>,
) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    let (launches, follow_ups): (Vec<_>, Vec<_>) =
        submissions.into_iter().partition(|&n| sent[n].launched);
    let mut launches = launches.into_iter();
    // The session begins with what launched it.
    if equal.first() == Some(&0)
        && let Some(launch) = launches.next()
    {
        pairs.push((launch, equal.remove(0)));
    }
    // From the last one back, each takes the next prompt after it. So the
    // one that is left when a record lacks a prompt is one that no prompt
    // follows, and a prompt the session got in another way much later is
    // nobody's.
    let (mut got, mut of) = (Vec::new(), Vec::new());
    for n in follow_ups.into_iter().rev() {
        let next = equal.iter().position(|&at| prompts[at].can_be(&sent[n]));
        if let Some(next) = next {
            got.push(equal.remove(next));
            of.push(n);
        }
    }
    // The session got them in the order in which they were sent.
    got.sort_unstable();
    of.sort_unstable();
    pairs.extend(of.into_iter().zip(got));
    // Where a record lacks the beginning, or holds something before it.
    pairs.extend(launches.zip(equal));
    pairs
}

/// What the session was told: neither what the harness wrote, a summary of
/// its own among it, nor a submission.
fn prompts(conn: &Connection, assembly: &Assembly) -> Result<Vec<Prompt>> {
    let mut statement = conn.prepare_cached(
        "SELECT pk FROM message
         WHERE session_pk = ?1 AND role = 'user' AND written_by IN ('human', 'model', 'unknown')",
    )?;
    let found = statement
        .query_map([assembly.session_pk], |row| row.get::<_, i64>(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let row = |pk| &assembly.rows[&Item::Message(pk)];
    found
        .into_iter()
        .filter(|&pk| !cloud::is_submission(&row(pk).id) && !assembly.marks.contains_key(&pk))
        .map(|pk| {
            Ok(Prompt {
                pk,
                at: row(pk).at,
                text: text(conn, pk)?,
            })
        })
        .collect()
}

/// The prompts of a turn of which the provider names the messages `named`:
/// those among them, or else the last one before them.
fn prompts_of<K: Ord>(
    named: &HashSet<i64>,
    prompts: &[Prompt],
    place: &dyn Fn(i64) -> K,
) -> Vec<usize> {
    let own: Vec<usize> = (0..prompts.len())
        .filter(|&n| named.contains(&prompts[n].pk))
        .collect();
    let Some(first) = named.iter().map(|&pk| place(pk)).min() else {
        return own;
    };
    match own.is_empty() {
        true => {
            let before = |prompt: &Prompt| place(prompt.pk) < first;
            prompts.iter().rposition(before).into_iter().collect()
        }
        false => own,
    }
}

/// The text of a message, without the space around it.
fn text(conn: &Connection, pk: i64) -> Result<String> {
    let blocks = crate::ordered_blocks::of_message(conn, pk, false)?;
    let texts: Vec<&str> = blocks
        .iter()
        .filter_map(|block| match block {
            Block::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    Ok(texts.join("\n").trim().to_owned())
}

pub(super) fn kept(conn: &Connection, pk: i64) -> Result<Submission> {
    let kept: Option<String> = conn
        .prepare_cached(
            "SELECT json_extract(attrs_json, '$.attrs.submission') FROM message WHERE pk = ?1",
        )?
        .query_row([pk], |row| row.get(0))
        .optional()?
        .flatten();
    let kept = kept.and_then(|text| serde_json::from_str::<Json>(&text).ok());
    Ok(kept.as_ref().and_then(Submission::read).unwrap_or_default())
}

/// Whether `prompt` holds the whole of `sent`, as words of its own.
fn holds(prompt: &str, sent: &str) -> bool {
    let joined = |left: Option<char>, right: Option<char>| {
        let word = |c: Option<char>| c.is_some_and(char::is_alphanumeric);
        word(left) && word(right)
    };
    prompt.match_indices(sent).any(|(start, _)| {
        let end = start + sent.len();
        !joined(prompt[..start].chars().next_back(), sent.chars().next())
            && !joined(sent.chars().next_back(), prompt[end..].chars().next())
    })
}

#[cfg(test)]
mod tests;
