//! Group recomputes (layout/GROUPS.md): the open path drops a group whose
//! rule moved, recreates it empty and leaves its name in the index's meta
//! `recompute_queue`; the index writer refills it here, a step at a time,
//! while the index serves. Each step commits on its own and records where it
//! stands, so a stop loses at most one step and the next start continues.
use super::*;

/// The queue the open path leaves: group names, in group order.
const QUEUE_KEY: &str = "recompute_queue";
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

/// The next input of the newest-first order, by `(activity, input ID)`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct InputCursor {
    observed_at: i64,
    input: String,
    done: u64,
}

impl Inner {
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
            "session" => recompose_sessions(&tx, counter, cursor.as_deref(), budget)?,
            "summary" => (true, mark_every_session(&tx, None)?),
            "live" => (true, replay_live(&tx)?),
            "capture_facts" => retake_capture_facts(&tx, cursor.as_deref(), budget)?,
            "search" => (true, refill_search(&tx)?),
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
            .committed(crate::completion::Committed::CONTENT);
        self.search.wake();
        self.derive.request(derive_thread::Waiting::Nobody);
        self.report.transactions += 1;
        Ok(Some(RecomputeProgress {
            group,
            done: progress,
            total: None,
        }))
    }
}

/// The next page of inputs in the newest-first order after `cursor`.
fn next_inputs(
    tx: &Transaction<'_>,
    cursor: Option<&InputCursor>,
    budget: usize,
) -> Result<Vec<(i64, String, i64)>> {
    let (at, input) = cursor.map_or((i64::MAX, String::new()), |c| {
        (c.observed_at, c.input.clone())
    });
    let first = cursor.is_none();
    Ok(tx
        .prepare_cached(
            "SELECT k.pk, k.id, coalesce(o.observed_at, -1) AS at FROM input_key k
             LEFT JOIN catch_up_order o ON o.input = k.id
             WHERE ?4 OR (coalesce(o.observed_at, -1), k.id) < (?1, ?2)
             ORDER BY at DESC, k.id DESC LIMIT ?3",
        )?
        .query_map(params![at, input, budget as i64, first], |row| {
            <(i64, String, i64)>::try_from(row)
        })?
        .collect::<rusqlite::Result<_>>()?)
}

/// "Recompose every session": the sessions the next page of inputs states,
/// newest first, composed whole from the parses present, by the code that
/// composes touched sessions.
fn recompose_sessions(
    tx: &Transaction<'_>,
    counter: i64,
    cursor: Option<&str>,
    budget: usize,
) -> Result<(bool, u64)> {
    let cursor: Option<InputCursor> = cursor.map(serde_json::from_str).transpose()?;
    let inputs = next_inputs(tx, cursor.as_ref(), budget)?;
    let Some((_, last_input, last_at)) = inputs.last().cloned() else {
        return Ok((true, cursor.map_or(0, |c| c.done)));
    };
    let mut touched = readings::Touched::default();
    for (pk, _, _) in &inputs {
        for session in tx
            .prepare_cached("SELECT DISTINCT session_id FROM session_parse WHERE input_pk = ?1")?
            .query_map([pk], |row| row.get::<_, String>(0))?
        {
            touched.whole.insert(session?);
        }
    }
    let sessions: Vec<String> = touched.whole.iter().cloned().collect();
    let changes = crate::change_summary::ChangeSummary::start(tx)?;
    shown::compose(
        &shown::Context {
            tx,
            counter,
            changes: &changes,
        },
        touched,
    )?;
    // A recomposed session's summaries start again from its first row.
    for session in &sessions {
        if let Some(pk) = tx
            .prepare_cached("SELECT pk FROM session WHERE id = ?1")?
            .query_row([session], |row| row.get::<_, i64>(0))
            .optional()?
        {
            changes.whole_session(pk);
        }
    }
    rows::finish_summaries(tx, &changes, counter)?;
    let done = cursor.map_or(0, |c| c.done) + inputs.len() as u64;
    crate::meta_set(
        tx,
        CURSOR_KEY,
        serde_json::to_string(&InputCursor {
            observed_at: last_at,
            input: last_input,
            done,
        })?,
    )?;
    Ok((inputs.len() < budget, done))
}

/// Marks every session (or those `only` names) due from its first row, newest
/// activity first; returns how many.
fn mark_every_session(tx: &Transaction<'_>, only: Option<&str>) -> Result<u64> {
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
fn replay_live(tx: &Transaction<'_>) -> Result<u64> {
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
    tx: &Transaction<'_>,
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

/// The search group: every text the shown blocks hold is queued for its
/// full-text file again, the trigram index is rebuilt from `tool_call`, and
/// the alternate search is refilled from authored.db.
fn refill_search(tx: &Transaction<'_>) -> Result<u64> {
    shown::mark_searched_texts(tx)?;
    let queued = tx.execute(
        "INSERT OR IGNORE INTO search_pending(text_id, fts_table)
         SELECT id, 1 FROM text WHERE indexed & 1 <> 0
         UNION ALL SELECT id, 2 FROM text WHERE indexed & 2 <> 0",
        [],
    )?;
    tx.execute(
        "INSERT INTO tool_call_trigram(tool_call_trigram) VALUES('rebuild')",
        [],
    )?;
    tx.execute("DELETE FROM alternate_indexed", [])?;
    crate::alternates::project(tx)?;
    Ok(queued as u64)
}
