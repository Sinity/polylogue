//! Turns a session holds twice under different message IDs, because two
//! inputs describe the same conversation without a shared turn ID: Gemini
//! turns from a browser capture and from the Takeout activity export, or
//! from a capture read through the page's data calls and one read from the
//! page text. Both stay stored; the session shows each such turn once, from
//! the input that records more of it, and the other input's messages name
//! the shown message (`duplicate_of`) and why (`duplicate_reason`).
//!
//! Fidelity, highest first: the provider's own record of the session (a live
//! file), a capture through the page's data calls (exact times, Markdown,
//! thinking, model and provider IDs), the export (times and line breaks), a
//! capture of the page text (neither). Each capture's turns pair with the
//! shown turns of each higher class, the highest first; the export's turns
//! pair only with a data-call capture's.
//!
//! A Gemini turn is a prompt and the replies after it, in one input's order. Two
//! turns are the same only when all of these hold: the prompt's text, with
//! whitespace runs read as one space, occurs once in each input; the
//! paired prompts keep the same order in both inputs; and the turns have
//! the same roles after the prompt. A repeated prompt ("continue") or a
//! turn whose shape differs stays shown from both inputs. The result
//! depends only on the stored rows, never on which input arrived first.
//! Hermes' snapshot has no shared ID for a plain text message. Only unique,
//! identical message content in the same order pairs with the state database.
//! What the records retrieved of a cloud session repeat is found with the
//! order of that session ([`super::assembly`]).

mod responses;

use super::assembly::Assembly;
use crate::{ConnExt as _, Result};
use polylogue_model::{Block, SessionId, cloud};
use rusqlite::{Connection, params};
use std::collections::HashMap;

/// The format of browser captures (`input_key.origin`).
pub(crate) const CAPTURE: &str = "browser-capture";
/// The route of a capture's message read from the page text.
const PAGE_TEXT: &str = "page_text";
/// The route of an export's message.
const EXPORT: &str = "export";
const HERMES_SNAPSHOT: &str = "hermes-snapshot";
const CLOUD_SNAPSHOT: &str = polylogue_sources::cloud_snapshot::ORIGIN;
const HERMES_DATABASE: &str = "hermes";

/// Why the export's message is shown over a page-text capture's.
const EXPORT_OVER_PAGE_TEXT: &str =
    "the export records the turn's time and line breaks; the page capture has neither";
/// Why a data-call capture's message is shown over the export's.
const DATA_OVER_EXPORT: &str = "the capture through the page's data records the turn's exact time, Markdown and thinking; the export does not";
/// Why a data-call capture's message is shown over a page-text capture's.
const DATA_OVER_PAGE_TEXT: &str = "the capture through the page's data records the turn's time, Markdown and thinking; the page text has none of them";
/// Why another route's message is shown over a capture's.
const RECORD_OVER_CAPTURE: &str = "the source's own record holds the turn; the capture repeats it";
const HERMES_REASON: &str = "the Hermes state database records the same message";

/// Where a turn was read from, highest fidelity first.
#[derive(Clone, Copy, PartialEq)]
enum Class {
    Record,
    Data,
    Export,
    PageText,
}

/// Lower class, higher class, and why the higher one is shown; the
/// highest shown class pairs first.
const PAIRINGS: [(Class, Class, &str); 5] = [
    (Class::Data, Class::Record, RECORD_OVER_CAPTURE),
    (Class::PageText, Class::Record, RECORD_OVER_CAPTURE),
    (Class::Export, Class::Data, DATA_OVER_EXPORT),
    (Class::PageText, Class::Data, DATA_OVER_PAGE_TEXT),
    (Class::PageText, Class::Export, EXPORT_OVER_PAGE_TEXT),
];

struct Turn {
    prompt_pk: i64,
    prompt_id: String,
    key: String,
    replies: Vec<Reply>,
}

struct Reply {
    pk: i64,
    id: String,
    role: String,
}

/// A repeated message's shown message and why that one is shown.
pub(super) type Mark = (String, &'static str);
/// A message, and its new mark (`None`: shown).
pub(super) type Change = (i64, Option<Mark>);

/// The formats whose inputs can repeat what another input of their session
/// holds without a shared ID. Which of them state a session is one look at
/// its few inputs, not at its messages.
#[derive(Default)]
struct Repeating {
    capture: bool,
    hermes_snapshot: bool,
    cloud_snapshot: bool,
}

impl Repeating {
    fn of(conn: &Connection, session_pk: i64) -> Result<Self> {
        // CROSS JOIN keeps the session's inputs the outer loop; the planner
        // would otherwise scan every input of the format.
        // The session's stated IDs include the copies shown as it, whose
        // parses name the copy.
        let mut statement = conn.prepare_cached(
            "SELECT DISTINCT r.origin FROM session_name x
             CROSS JOIN session_parse p ON p.session_id = x.stated_id
             CROSS JOIN input_key r ON r.pk = p.input_pk
             WHERE x.session_pk = ?1 AND r.origin IN (?2, ?3, ?4)",
        )?;
        let mut rows = statement.query(params![
            session_pk,
            CAPTURE,
            HERMES_SNAPSHOT,
            CLOUD_SNAPSHOT
        ])?;
        let mut found = Self::default();
        while let Some(row) = rows.next()? {
            match row.get::<_, String>(0)?.as_str() {
                CAPTURE => found.capture = true,
                HERMES_SNAPSHOT => found.hermes_snapshot = true,
                _ => found.cloud_snapshot = true,
            }
        }
        Ok(found)
    }
}

/// A parent transcript can repeat a subagent response in progress
/// records. Skip the message walk when only one chain states the child.
fn response_parts(conn: &Connection, session_pk: i64) -> Result<HashMap<i64, Mark>> {
    // The projected session kind is published after these marks. Use the
    // current statements, including on the first write and during rebuild.
    let (id, claude): (String, bool) = conn
        .prepare_cached("SELECT id, origin = 'claude-code' FROM session WHERE pk = ?1")?
        .query_row([session_pk], |row| <(_, _)>::try_from(row))?;
    if claude
        && conn.exists(
            "SELECT EXISTS(SELECT 1 FROM session_parse WHERE session_id=?1 LIMIT 1 OFFSET 1)
               AND EXISTS(SELECT 1 FROM session_parse WHERE session_id=?1
                          AND json_extract(session_json, '$.kind')='subagent')",
            [&id],
        )?
    {
        return responses::parts(conn, session_pk, Some(&id));
    }
    let id = SessionId::parse(&id).ok();
    let provider = id.as_ref().and_then(cloud::Provider::of);
    if provider.is_some_and(|(provider, _)| provider == cloud::Provider::Claude) {
        return responses::parts(conn, session_pk, None);
    }
    Ok(HashMap::new())
}

/// The session's messages whose repeat mark changes, each with its new one,
/// and the order of a session whose records list its messages.
pub(super) fn compute(
    conn: &Connection,
    session_pk: i64,
) -> Result<(Vec<Change>, Option<Assembly>)> {
    let marked: HashMap<i64, (String, Option<String>)> = conn
        .prepare_cached(
            "SELECT pk, duplicate_of, duplicate_reason FROM message INDEXED BY message_duplicate WHERE session_pk = ?1 AND duplicate_of IS NOT NULL",
        )?
        .query_map([session_pk], |r| Ok((r.get(0)?, (r.get(1)?, r.get(2)?))))?
        .collect::<rusqlite::Result<_>>()?;
    let formats = Repeating::of(conn, session_pk)?;
    let mut wanted = HashMap::new();
    let mut assembly = None;
    if formats.cloud_snapshot {
        assembly = Assembly::of(conn, session_pk)?;
        wanted.extend(assembly.iter_mut().flat_map(Assembly::take_marks));
    }
    wanted.extend(response_parts(conn, session_pk)?);
    if formats.hermes_snapshot {
        let pairs = hermes(conn, session_pk)?.into_iter();
        wanted.extend(pairs.map(|(pk, of)| (pk, (of, HERMES_REASON))));
    } else if formats.capture {
        wanted.extend(captured(conn, session_pk)?);
    }
    let mut changed: Vec<Change> = marked
        .keys()
        .filter(|pk| !wanted.contains_key(pk))
        .map(|pk| (*pk, None))
        .collect();
    changed.extend(
        wanted
            .into_iter()
            .filter(|(pk, (of, why))| {
                marked
                    .get(pk)
                    .is_none_or(|(was, reason)| was != of || reason.as_deref() != Some(why))
            })
            .map(|(pk, mark)| (pk, Some(mark))),
    );
    changed.sort_unstable();
    Ok((changed, assembly))
}

pub(super) fn apply(tx: &Connection, marks: &[Change]) -> Result<()> {
    let mut mark = tx.prepare_cached(
        "UPDATE message SET duplicate_of = ?2, duplicate_reason = ?3 WHERE pk = ?1",
    )?;
    for (pk, of) in marks {
        let (of, why) = of.as_ref().map(|(of, why)| (of.as_str(), *why)).unzip();
        mark.execute(params![pk, of, why])?;
    }
    Ok(())
}

/// The turns of a session with a capture that another input repeats, each
/// message with the one it repeats.
fn captured(conn: &Connection, session_pk: i64) -> Result<HashMap<i64, Mark>> {
    let mut wanted = HashMap::new();
    let messages = conn
        .prepare_cached(
            "SELECT pk, id, role FROM message WHERE session_pk = ?1 ORDER BY session_order, id",
        )?
        .query_map([session_pk], |r| <(i64, String, String)>::try_from(r))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let mut candidates = conn.prepare_cached(
        "SELECT count(*), coalesce(sum(r.origin = ?2 AND s.route != ?3), 0),
                coalesce(sum(r.origin = ?2 AND s.route = ?3), 0),
                coalesce(sum(r.origin != ?2 AND s.route = ?4), 0)
         FROM message_parse s JOIN input_key r ON r.pk = s.input_pk WHERE s.message_pk = ?1",
    )?;
    // Turns of each class, in `Class` order.
    let mut turns: [Vec<Turn>; 4] = Default::default();
    // A message several classes already share ends the turn it would extend.
    let mut open: [Option<usize>; 4] = [None; 4];
    for (pk, id, role) in messages {
        let (sources, data, page, export): (i64, i64, i64, i64) = candidates
            .query_row(params![pk, CAPTURE, PAGE_TEXT, EXPORT], |r| {
                <(i64, i64, i64, i64)>::try_from(r)
            })?;
        // A message no parse states is not a turn of any class.
        if sources == 0 {
            continue;
        }
        let class = match (data, page) {
            (0, 0) if export == sources => Class::Export,
            (0, 0) => Class::Record,
            (n, 0) if n == sources => Class::Data,
            (0, n) if n == sources => Class::PageText,
            _ => {
                open = [None; 4];
                continue;
            }
        };
        let slot = class as usize;
        let list = &mut turns[slot];
        if role == "user" {
            list.push(Turn {
                key: prompt_key(conn, pk)?,
                prompt_pk: pk,
                prompt_id: id,
                replies: Vec::new(),
            });
            open[slot] = Some(list.len() - 1);
        } else if let Some(turn) = open[slot] {
            list[turn].replies.push(Reply { pk, id, role });
        }
    }
    for (lower, higher, why) in PAIRINGS {
        // Only turns still shown take part: a turn already repeating a
        // higher class is not shown, and its own repeat names that one.
        let shown = |class: Class| -> Vec<&Turn> {
            turns[class as usize]
                .iter()
                .filter(|t| !wanted.contains_key(&t.prompt_pk))
                .collect()
        };
        let (low, high) = (shown(lower), shown(higher));
        let mut marks = Vec::new();
        for (l, h) in paired(&low, &high) {
            let (l, h) = (low[l], high[h]);
            let same_shape = l.replies.len() == h.replies.len()
                && l.replies
                    .iter()
                    .zip(&h.replies)
                    .all(|(a, b)| a.role == b.role);
            if !same_shape {
                continue;
            }
            marks.push((l.prompt_pk, (h.prompt_id.clone(), why)));
            for (a, b) in l.replies.iter().zip(&h.replies) {
                marks.push((a.pk, (b.id.clone(), why)));
            }
        }
        wanted.extend(marks);
    }
    Ok(wanted)
}

#[derive(PartialEq, Eq, Hash)]
struct TextMessage {
    role: String,
    pieces: Vec<(&'static str, i64)>,
}

struct DuplicateCandidate {
    pk: i64,
    id: String,
    text: Option<TextMessage>,
}

fn hermes(conn: &Connection, session_pk: i64) -> Result<HashMap<i64, String>> {
    let database: bool = conn.query_row(
        "SELECT EXISTS (SELECT 1 FROM session_name x CROSS JOIN session_parse p ON p.session_id = x.stated_id
                        CROSS JOIN input_key r ON r.pk = p.input_pk
                        WHERE x.session_pk = ?1 AND r.origin = ?2)",
        params![session_pk, HERMES_DATABASE],
        |r| r.get(0),
    )?;
    if !database {
        return Ok(HashMap::new());
    }
    let mut statement = conn.prepare_cached(
        "SELECT m.pk,m.id,m.role,r.origin=?2,
                CASE b.kind WHEN 'text' THEN 1 WHEN 'thinking' THEN 2 END,b.text_id
         FROM message m
         CROSS JOIN message_parse s ON s.pk=m.statement_pk
         CROSS JOIN input_key r ON r.pk=s.input_pk
         LEFT JOIN block b ON b.message_pk=m.pk
         WHERE m.session_pk=?1 AND r.origin IN (?2, ?3)
           AND (r.origin=?3 OR (s.message_id=m.id AND s.id_kind='content'))
         ORDER BY m.session_order,m.id,b.position",
    )?;
    let mut rows = statement.query(params![session_pk, HERMES_SNAPSHOT, HERMES_DATABASE])?;
    let mut snapshot = Vec::<DuplicateCandidate>::new();
    let mut database = Vec::<DuplicateCandidate>::new();
    while let Some(row) = rows.next()? {
        let pk = row.get(0)?;
        let messages = if row.get::<_, bool>(3)? {
            &mut snapshot
        } else {
            &mut database
        };
        if messages.last().is_none_or(|message| message.pk != pk) {
            messages.push(DuplicateCandidate {
                pk,
                id: row.get(1)?,
                text: Some(TextMessage {
                    role: row.get(2)?,
                    pieces: Vec::new(),
                }),
            });
        }
        let message = messages.last_mut().unwrap();
        let kind: Option<u8> = row.get(4)?;
        let text_id: Option<i64> = row.get(5)?;
        let kind = match kind {
            Some(1) => Some("text"),
            Some(2) => Some("thinking"),
            _ => None,
        };
        match (&mut message.text, kind.zip(text_id)) {
            (Some(text), Some(piece)) => text.pieces.push(piece),
            (_, None) => message.text = None,
            (None, Some(_)) => {}
        }
    }
    Ok(hermes_pairs(&snapshot, &database)
        .into_iter()
        .map(|(s, d)| (snapshot[s].pk, database[d].id.clone()))
        .collect())
}

fn hermes_pairs(
    snapshot: &[DuplicateCandidate],
    database: &[DuplicateCandidate],
) -> Vec<(usize, usize)> {
    fn once(candidates: &[DuplicateCandidate]) -> HashMap<&TextMessage, Option<usize>> {
        let mut seen = HashMap::new();
        for (index, text) in candidates
            .iter()
            .enumerate()
            .filter_map(|(index, candidate)| Some((index, candidate.text.as_ref()?)))
        {
            seen.entry(text)
                .and_modify(|i| *i = None)
                .or_insert(Some(index));
        }
        seen
    }
    let database = once(database);
    let mut pairs: Vec<_> = once(snapshot)
        .into_iter()
        .filter_map(|(text, index)| Some((index?, database.get(text).copied().flatten()?)))
        .collect();
    pairs.sort_unstable();
    longest_increasing(&pairs)
}

/// The prompt's text blocks, whitespace runs read as one space.
fn prompt_key(conn: &Connection, message_pk: i64) -> Result<String> {
    let mut text = String::new();
    for block in crate::ordered_blocks::of_message(conn, message_pk, false)? {
        if let Block::Text { text: part } = &block {
            text.push(' ');
            text.push_str(part);
        }
    }
    Ok(text.split_whitespace().collect::<Vec<_>>().join(" "))
}

/// Turns of two classes whose prompt text occurs once in each input,
/// keeping the longest set of pairs in the same order in both.
fn paired(captured: &[&Turn], exported: &[&Turn]) -> Vec<(usize, usize)> {
    fn once<'a>(turns: &[&'a Turn]) -> HashMap<&'a str, Option<usize>> {
        let mut seen: HashMap<&str, Option<usize>> = HashMap::new();
        for (i, turn) in turns.iter().enumerate() {
            if turn.key.is_empty() {
                continue;
            }
            seen.entry(&turn.key)
                .and_modify(|at| *at = None)
                .or_insert(Some(i));
        }
        seen
    }
    let in_export = once(exported);
    let mut matches: Vec<(usize, usize)> = once(captured)
        .into_iter()
        .filter_map(|(key, c)| Some((c?, in_export.get(key).copied().flatten()?)))
        .collect();
    matches.sort_unstable();
    longest_increasing(&matches)
}

/// The longest run of `pairs` (sorted by the first index) whose second
/// index also increases; where runs tie, the earlier export turn.
fn longest_increasing(pairs: &[(usize, usize)]) -> Vec<(usize, usize)> {
    // tails[k]: the index in `pairs` ending the best run of length k + 1.
    let mut tails: Vec<usize> = Vec::new();
    let mut before: Vec<Option<usize>> = vec![None; pairs.len()];
    for (i, pair) in pairs.iter().enumerate() {
        let k = tails.partition_point(|&t| pairs[t].1 < pair.1);
        before[i] = k.checked_sub(1).map(|k| tails[k]);
        if k == tails.len() {
            tails.push(i);
        } else {
            tails[k] = i;
        }
    }
    let mut run = Vec::new();
    let mut at = tails.last().copied();
    while let Some(i) = at {
        run.push(pairs[i]);
        at = before[i];
    }
    run.reverse();
    run
}

#[cfg(test)]
mod tests;
