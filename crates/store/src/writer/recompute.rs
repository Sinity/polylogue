//! Group recomputes (layout/GROUPS.md): the open path drops a group whose
//! rule moved, recreates it empty and leaves its name in the index's meta
//! `recompute_queue`; the index writer refills it here, a step at a time,
//! while the index serves. Each step commits on its own and records where it
//! stands, so a stop loses at most one step and the next start continues.
use super::*;
use crate::schema::groups::{SESSION_RECOMPUTE_DONE, SESSION_RECORD_RECOMPUTE_CURSOR};
use std::collections::BTreeSet;

/// The queue the open path leaves: group names, in group order.
const QUEUE_KEY: &str = crate::schema::groups::RECOMPUTE_QUEUE;
/// Where the group at the head of the queue stands: a JSON value owned by
/// that group's step.
const CURSOR_KEY: &str = "recompute_cursor";

/// How far one group's recompute has come.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecomputeProgress {
    pub group: String,
    pub done: u64,
    pub total: Option<u64>,
}

/// Appends `group` to the recompute queue unless it waits there already.
/// The caller holds the index's transaction.
pub(crate) fn queue_recompute(conn: &Connection, group: &str) -> Result<()> {
    let mut queue: Vec<String> = match crate::meta_get(conn, QUEUE_KEY)? {
        Some(json) => serde_json::from_str(&json)?,
        None => Vec::new(),
    };
    if !queue.iter().any(|queued| queued == group) {
        queue.push(group.to_owned());
        crate::meta_set(conn, QUEUE_KEY, serde_json::to_string(&queue)?)?;
    }
    Ok(())
}

/// Work the operator asks for again (`polylogue dev recompute`, `dev reparse`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Again {
    /// Queue a recompute of this table group, as the open path does when its
    /// rule moves; answered with 0. Its steps run as [`Writer::recompute_step`].
    Group(String),
    /// Make every chain of this origin pending: catch-up parses them again,
    /// newest first. Answered with how many chains.
    Origin(String),
    /// How many chains of this origin still wait for that parse.
    OriginWaiting(String),
}

/// The chains made pending by [`Again::Origin`]: no parser version is empty.
const AGAIN: &str = "";

impl IndexWriterThread {
    pub(super) fn again(&mut self, again: &Again) -> Result<u64> {
        let of_origin = "input_pk IN (SELECT pk FROM input_key WHERE origin = ?1)";
        if let Again::OriginWaiting(origin) = again {
            return Ok(self.index.query_row(
                &format!(
                    "SELECT count(*) FROM parse_state WHERE parser_version = ?2 AND {of_origin}"
                ),
                params![origin, AGAIN],
                |row| row.get::<_, i64>(0),
            )? as u64);
        }
        let tx = self
            .index
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let count = match again {
            Again::Group(group) => {
                queue_recompute(&tx, group)?;
                0
            }
            Again::Origin(origin) => tx.execute(
                &format!("UPDATE parse_state SET parser_version = ?2 WHERE {of_origin}"),
                params![origin, AGAIN],
            )? as u64,
            Again::OriginWaiting(_) => unreachable!("answered above"),
        };
        tx.commit()?;
        self.commits
            .locked()
            .committed(crate::completion::CommittedParts::CONTENT);
        Ok(count)
    }

    /// One step of the group at the head of `recompute_queue`; `None` when
    /// the queue is empty.
    pub(super) fn recompute_step(&mut self, budget: usize) -> Result<Option<RecomputeProgress>> {
        let queue: Vec<String> = match crate::meta_get(&self.index, QUEUE_KEY)? {
            Some(json) => serde_json::from_str(&json)?,
            None => Vec::new(),
        };
        let Some(group) = queue.first().cloned() else {
            return Ok(None);
        };
        let budget = budget.max(1);
        let tx = self
            .index
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let counter = bump_counter(&tx)?;
        let cursor: Option<String> = crate::meta_get(&tx, CURSOR_KEY)?;
        let (finished, progress) = match group.as_str() {
            "session" => recompose_session_group(&tx, counter, budget)?,
            "summary" => (true, mark_every_session(&tx, None)?),
            "live" => (true, replay_live(&tx)?),
            "capture_facts" => retake_capture_facts(&tx, cursor.as_deref(), budget)?,
            "search" => (true, crate::search::files::refill(&tx)?),
            // `parse` recomputes by itself: with `parse_state` empty every
            // chain is pending, and catch-up parses it again.
            _ => (true, 0),
        };
        if finished {
            crate::meta_set(&tx, QUEUE_KEY, serde_json::to_string(&queue[1..])?)?;
            tx.execute("DELETE FROM meta WHERE key = ?1", [CURSOR_KEY])?;
        }
        tx.commit()?;
        self.commits
            .locked()
            .committed(crate::completion::CommittedParts::CONTENT);
        self.search.wake();
        self.derive.request(derive_thread::DeriveWaiter::Nobody);
        self.report.transactions += 1;
        Ok(Some(RecomputeProgress {
            group,
            done: progress,
            total: None,
        }))
    }
}

/// After the sessions, replay records that do not need a session to exist.
/// Store the last key with each commit so an interrupted pass can resume.
#[derive(serde::Deserialize, serde::Serialize)]
enum DetachedRecords {
    Documents(String),
    Events(i64),
    Links(Vec<u8>),
}

fn recompose_session_group(tx: &Connection, counter: i64, budget: usize) -> Result<(bool, u64)> {
    let (mut part, done) = match crate::meta_get(tx, SESSION_RECORD_RECOMPUTE_CURSOR)? {
        Some(cursor) => serde_json::from_str::<(DetachedRecords, u64)>(&cursor)?,
        None => {
            let (finished, done) = recompose_sessions(tx, counter, budget)?;
            if !finished {
                return Ok((false, done));
            }
            (DetachedRecords::Documents(String::new()), done)
        }
    };
    let mut touched = parses::ChangedNames::default();
    loop {
        let (next, following) = match &part {
            DetachedRecords::Documents(after) => {
                let documents = tx
                    .prepare_cached("SELECT DISTINCT document_id FROM document_parse WHERE document_id>?1 ORDER BY document_id LIMIT ?2")?
                    .query_map(params![after, budget as i64], |row| row.get::<_, String>(0))?
                    .collect::<rusqlite::Result<BTreeSet<_>>>()?;
                let next = documents.last().cloned().map(DetachedRecords::Documents);
                touched.documents = documents;
                (next, Some(DetachedRecords::Events(0)))
            }
            DetachedRecords::Events(after) => {
                let events = tx
                    .prepare_cached("SELECT pk,event_id FROM event_parse WHERE pk>?1 AND session_id IS NULL ORDER BY pk LIMIT ?2")?
                    .query_map(params![after, budget as i64], |row| <(i64, String)>::try_from(row))?
                    .collect::<rusqlite::Result<Vec<_>>>()?;
                let next = events.last().map(|(pk, _)| DetachedRecords::Events(*pk));
                touched.events = events.into_iter().map(|(_, id)| (None, id)).collect();
                (next, Some(DetachedRecords::Links(Vec::new())))
            }
            DetachedRecords::Links(after) => {
                let links = tx
                    .prepare_cached("SELECT DISTINCT statement FROM link_parse WHERE statement>?1 ORDER BY statement LIMIT ?2")?
                    .query_map(params![after, budget as i64], |row| row.get::<_, Vec<u8>>(0))?
                    .collect::<rusqlite::Result<BTreeSet<_>>>()?;
                let next = links.last().cloned().map(DetachedRecords::Links);
                touched.links = links;
                (next, None)
            }
        };
        if let Some(next) = next {
            let done = done
                + (touched.documents.len() + touched.events.len() + touched.links.len()) as u64;
            let changes = crate::change_summary::ChangeSummary::start(tx)?;
            session_rows::compose(
                &session_rows::Context {
                    tx,
                    counter,
                    changes: &changes,
                },
                touched,
            )?;
            rows::finish_summaries(tx, &changes, counter)?;
            crate::meta_set(
                tx,
                SESSION_RECORD_RECOMPUTE_CURSOR,
                serde_json::to_string(&(next, done))?,
            )?;
            return Ok((false, done));
        }
        let Some(following) = following else {
            tx.execute(
                "DELETE FROM meta WHERE key=?1",
                [SESSION_RECORD_RECOMPUTE_CURSOR],
            )?;
            return Ok((true, done));
        };
        part = following;
    }
}

/// Freeze the work order at the first step. A later capture can change an
/// input's activity without changing its parse. Parse changes still compose
/// their touched rows through the ordinary writer.
fn recompose_sessions(tx: &Connection, counter: i64, budget: usize) -> Result<(bool, u64)> {
    let done = match crate::meta_get(tx, SESSION_RECOMPUTE_DONE)? {
        Some(text) => text
            .parse::<u64>()
            .map_err(|_| StoreError::stored_data("the session recompute count is not a number"))?,
        None => {
            tx.execute(
                "INSERT INTO session_recompute(observed_at, session_id)
                 SELECT max(coalesce(o.observed_at, -1)), p.session_id
                 FROM (
                   SELECT input_pk,session_id FROM session_parse
                   UNION SELECT input_pk,session_id FROM message_parse
                   UNION SELECT input_pk,session_id FROM event_parse WHERE session_id IS NOT NULL
                 ) p JOIN input_key k ON k.pk=p.input_pk
                 LEFT JOIN catch_up_order o ON o.input=k.id
                 GROUP BY p.session_id",
                [],
            )?;
            0
        }
    };
    let pending: Vec<(i64, String)> = tx
        .prepare_cached(
            "SELECT observed_at, session_id FROM session_recompute
             ORDER BY observed_at DESC, session_id DESC LIMIT ?1",
        )?
        .query_map([budget as i64], |row| <(_, _)>::try_from(row))?
        .collect::<rusqlite::Result<_>>()?;
    let done = done + pending.len() as u64;
    if let Some((last_at, last_id)) = pending.last() {
        tx.execute(
            "DELETE FROM session_recompute WHERE (observed_at, session_id) >= (?1, ?2)",
            params![last_at, last_id],
        )?;
        recompose_whole(tx, counter, pending.into_iter().map(|(_, id)| id).collect())?;
    }
    let more: bool = tx.query_row("SELECT EXISTS(SELECT 1 FROM session_recompute)", [], |r| {
        r.get(0)
    })?;
    if more {
        crate::meta_set(tx, SESSION_RECOMPUTE_DONE, done.to_string())?;
    } else {
        tx.execute("DELETE FROM meta WHERE key = ?1", [SESSION_RECOMPUTE_DONE])?;
    }
    Ok((!more, done))
}

/// Composes whole, from the parses present, every session the inputs
/// `input_pks` state, by the code that composes touched sessions; their
/// summaries start again from their first rows.
pub(crate) fn recompose_inputs(tx: &Connection, counter: i64, input_pks: &[i64]) -> Result<()> {
    let mut sessions = BTreeSet::new();
    for pk in input_pks {
        for session in tx
            .prepare_cached("SELECT DISTINCT session_id FROM session_parse WHERE input_pk = ?1")?
            .query_map([pk], |row| row.get::<_, String>(0))?
        {
            sessions.insert(session?);
        }
    }
    recompose_whole(tx, counter, sessions)
}

fn recompose_whole(tx: &Connection, counter: i64, sessions: BTreeSet<String>) -> Result<()> {
    let names: Vec<String> = sessions.iter().cloned().collect();
    let changes = crate::change_summary::ChangeSummary::start(tx)?;
    session_rows::compose(
        &session_rows::Context {
            tx,
            counter,
            changes: &changes,
        },
        parses::ChangedNames {
            whole: sessions,
            ..Default::default()
        },
    )?;
    for session in &names {
        if let Some(pk) = tx
            .prepare_cached("SELECT pk FROM session WHERE id = ?1")?
            .query_row([session], |row| row.get::<_, i64>(0))
            .optional()?
        {
            changes.whole_session(pk);
        }
    }
    rows::finish_summaries(tx, &changes, counter)
}

/// Marks every session (or those `only` names) pending from its first row, newest
/// activity first; returns how many.
fn mark_every_session(tx: &Connection, only: Option<&str>) -> Result<u64> {
    let filter = only.unwrap_or("true");
    let marked = tx.execute(
        &format!(
            "INSERT INTO summary_pending(session_pk, from_order, observed_at)
             SELECT pk, X'', last_active_at FROM session WHERE {filter}
             ON CONFLICT(session_pk) DO UPDATE SET from_order = X'', marked = marked + 1"
        ),
        [],
    )?;
    Ok(marked as u64)
}

/// The live group: the live facts of every session that had some are
/// cleared and the session's folds run again from its first row, which
/// replays its live events (`summary/live.rs`) into the recreated tables.
fn replay_live(tx: &Connection) -> Result<u64> {
    let marked = mark_every_session(
        tx,
        Some("live_last_at IS NOT NULL OR live_facts IS NOT NULL"),
    )?;
    tx.execute(
        "UPDATE session SET live_facts = NULL, live_last_at = NULL
         WHERE live_last_at IS NOT NULL OR live_facts IS NOT NULL",
        [],
    )?;
    Ok(marked)
}

/// The capture facts group: inputs.db taken in again from its first commit,
/// a page of commits per step, for these tables only.
fn retake_capture_facts(
    tx: &Connection,
    cursor: Option<&str>,
    budget: usize,
) -> Result<(bool, u64)> {
    let after: u64 = cursor
        .map(str::parse)
        .transpose()
        .map_err(|_| StoreError::stored_data("the capture facts recompute cursor is not a number"))?
        .unwrap_or(0);
    let kept = index_position(tx)?.inputs;
    let through = kept.min(after.saturating_add(budget as u64));
    super::capture::take_in_inputs(tx, after, through)?;
    crate::meta_set(tx, CURSOR_KEY, through.to_string())?;
    Ok((through >= kept, through))
}
