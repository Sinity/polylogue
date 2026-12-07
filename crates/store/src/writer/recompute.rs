//! Group recomputes (docs/architecture.md, the index's table groups): the open path drops a group whose
//! rule moved, recreates it empty and leaves its name in the index's meta
//! `recompute_queue`; the index writer refills it here, a step at a time,
//! while the index serves. Each step commits on its own and records where it
//! stands, so a stop loses at most one step and the next start continues.
use super::*;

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
        bump_counter(&tx)?;
        let cursor: Option<String> = crate::meta_get(&tx, CURSOR_KEY)?;
        let (finished, progress) = match group.as_str() {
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

/// Composes again, from the parses present, everything the inputs
/// `input_pks` state, by the code that composes touched names: the sessions
/// their chains name in a session's facts, a message, an event or a link,
/// each whole, and the documents and the events about an input that belong
/// to no session. The sessions' summaries start again from their first
/// rows.
pub(crate) fn recompose_inputs(tx: &Connection, counter: i64, input_pks: &[i64]) -> Result<()> {
    let mut touched = parses::ChangedNames::default();
    for pk in input_pks {
        for sql in [
            "SELECT session_id FROM session_parse WHERE input_pk = ?1",
            "SELECT DISTINCT session_id FROM message_parse WHERE input_pk = ?1",
            "SELECT DISTINCT session_id FROM event_parse
             WHERE input_pk = ?1 AND session_id IS NOT NULL",
            "SELECT parent_id FROM link_parse WHERE input_pk = ?1",
            "SELECT child_id FROM link_parse WHERE input_pk = ?1",
        ] {
            for session in tx
                .prepare_cached(sql)?
                .query_map([pk], |row| row.get::<_, String>(0))?
            {
                touched.whole.insert(session?);
            }
        }
        for document in tx
            .prepare_cached("SELECT DISTINCT document_id FROM document_parse WHERE input_pk = ?1")?
            .query_map([pk], |row| row.get::<_, String>(0))?
        {
            touched.documents.insert(document?);
        }
        for event in tx
            .prepare_cached(
                "SELECT DISTINCT event_id FROM event_parse
                 WHERE input_pk = ?1 AND session_id IS NULL",
            )?
            .query_map([pk], |row| row.get::<_, String>(0))?
        {
            touched.events.entry(event?).or_default();
        }
    }
    let names: Vec<String> = touched.whole.iter().cloned().collect();
    let changes = crate::change_summary::ChangeSummary::start(tx)?;
    session_rows::compose(
        &session_rows::Context {
            tx,
            counter,
            changes: &changes,
        },
        touched,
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
