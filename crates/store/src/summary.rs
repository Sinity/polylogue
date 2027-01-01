//! Composition publishes transcript lines and their message marks in the
//! transaction that changed the rows. The affected key also marks delayed
//! summaries pending. Only that mark accumulates across transactions.
//!
//! The summary thread takes pending sessions in bounded rounds, after
//! settling ([`settle`], [`QUIET_FOR`]) or on request ([`ask`]). A rule
//! change queues every session. Ordered summaries resume before the first
//! affected row ([`ordered`]), after any changed row values commit. The
//! writer accepts results only under the same [`Token`] the worker read.
//!
//! The writer normalizes shell commands with each call. Only a change to
//! that rule requires recomputing stored row values here ([`Kind::Row`]).

use crate::ConnExt as _;
use crate::{Result, StoreError};
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::Arc;

mod active_path;
pub(crate) mod ask;
pub(crate) mod assembly;
pub(crate) mod counts;
pub(crate) mod duplicates;
mod event_order;
#[cfg(any(test, feature = "fixture"))]
pub(crate) mod figures;
mod lineage;
pub(crate) mod lines;
pub(crate) mod links;
mod live;
pub(crate) mod ordered;
pub(crate) mod owners;
pub(crate) mod parallel;
pub(crate) mod session;
pub(crate) mod span;
mod suffix;
mod title;
mod tokens;
mod tool_calls;
pub(crate) mod triage;
pub(crate) mod unread_fill;
pub(crate) mod values;
pub(crate) mod work;

pub(crate) use active_path::{
    PathChange, is_marker as is_path_marker, read_elsewhere as path_read_elsewhere,
};
pub(crate) use ordered::Key;
#[cfg(any(test, feature = "fixture"))]
pub use ordered::rows_summarized;

/// Sessions taken per round, so one of the writer's summary transactions
/// stays short.
const SESSIONS_PER_ROUND: usize = 200;

/// One declared summary.
#[derive(Clone, Copy)]
struct Summary {
    /// Its key in `summary_state`; stable across versions.
    name: &'static str,
    /// Bumped when the rules change; every session is computed again.
    version: Version,
    kind: Kind,
}

/// The kinds of session summary (docs/measures.md, The declaration).
#[derive(Clone, Copy)]
enum Kind {
    /// Computed with each row by the writer, replayed only on a rule change.
    Row(fn(&Connection, i64, &mut Output) -> Result<()>),
    /// Computed when explicit ancestry changes or the rule moves.
    Lineage(fn(&Connection, i64, &mut Output) -> Result<()>),
    /// An ordered summary ([`ordered`]), resumed from saved state.
    Ordered,
    /// Computed from the ordered summaries and the session's records, every
    /// time the ordered summaries run.
    AfterOrdered(fn(&Connection, i64, &mut Output, &ordered::MessageChange) -> Result<()>),
}

/// Rule versions stay readable; no summary reads the price catalog (costs
/// are priced on read, [`crate::cost`]); the ordered summaries share one
/// digest of their declarations ([`ordered::version`]).
#[derive(Clone, Copy)]
pub(crate) enum Version {
    Rules(i64),
    Ordered,
}

impl Version {
    fn resolve(self) -> String {
        match self {
            Self::Rules(n) => n.to_string(),
            Self::Ordered => ordered::version(),
        }
    }
}

/// Row values and summaries in application order. The ordered summaries resume,
/// run and publish together, so they are one entry with one stamp.
const ALL: &[Summary] = &[
    tool_calls::COMMAND_NORM,
    lineage::SUMMARY,
    Summary {
        name: ordered::NAME,
        version: Version::Ordered,
        kind: Kind::Ordered,
    },
    counts::TOOL_COUNTS,
    session::SUMMARY,
    triage::SUMMARY,
    tokens::SUMMARY,
];

/// The stamp in `summary_state` that says whether the session summary
/// `name` is current: an ordered summary's is the one they share.
pub(crate) fn publication(name: &str) -> &str {
    if ordered::DECLARED.iter().any(|&(member, _)| member == name) {
        ordered::NAME
    } else {
        name
    }
}

/// What meta `summary_versions` records: every stamp, and for diagnostics
/// each rule and the checkpoint codec the ordered stamp covers.
fn recorded(current: &Versions) -> BTreeMap<String, String> {
    current
        .iter()
        .map(|(name, version)| ((*name).to_owned(), version.clone()))
        .chain(
            ordered::DECLARED
                .iter()
                .map(|(name, version)| (format!("{}/{name}", ordered::NAME), version.to_string())),
        )
        .chain([(
            format!("{}/codec", ordered::NAME),
            ordered::CODEC_VERSION.to_string(),
        )])
        .collect()
}

/// What one session's summaries computed in one step: the rows the writer
/// writes for them, and only those.
#[derive(Default)]
pub(crate) struct Output {
    pub lineage: Option<polylogue_model::read::SessionLineage>,
    pub command_norm: Vec<(i64, Option<String>)>,
    pub counts: Option<counts::Projection>,
    pub inputs: Option<session::Spans>,
    /// The intervals the span fold emitted, from this ordinal on.
    pub interval_first: usize,
    pub check_links: Vec<(usize, Option<String>)>,
    pub intervals: Vec<polylogue_model::read::Interval>,
    /// When rows from this key on can change earlier intervals, the
    /// first changed ordinal and the suffix from a whole replay. Keep the
    /// emitted rows above for a rejected fold's earlier checkpoint.
    pub whole_intervals: Option<(Key, usize, Vec<polylogue_model::read::Interval>)>,
    pub span: Option<std::sync::Arc<crate::measure::time::Timing>>,
    pub previous_span: Option<std::sync::Arc<crate::measure::time::Timing>>,
    pub values: Option<values::Value>,
    pub title: Option<Option<String>>,
    pub links: Option<links::CallLinks>,
    pub live: live::LiveSummaryOutput,
    pub session: Option<Box<session::SessionSummaryFacts>>,
    pub work: Option<work::Found>,
    pub triage: Option<triage::Facts>,
    pub tokens: Option<tokens::Rows>,
}

pub(crate) type Versions = BTreeMap<&'static str, String>;

/// Every declared summary and row value with its current version.
pub(crate) static VERSIONS: std::sync::LazyLock<Versions> = std::sync::LazyLock::new(|| {
    ALL.iter()
        .map(|rule| (rule.name, rule.version.resolve()))
        .collect()
});

#[cfg(test)]
fn builtin_versions() -> Versions {
    VERSIONS.clone()
}

/// Whether the session summary `name` of the session `pk` is current, by
/// the rule every reader uses ([`crate::session_sql::current`]).
pub(crate) fn is_current(conn: &Connection, name: &str, pk: i64) -> Result<bool> {
    Ok(conn
        .prepare_cached(&format!(
            "SELECT {} FROM session s WHERE s.pk = ?1",
            crate::session_sql::current("s", publication(name))
        ))?
        .query_row([pk], |row| row.get(0))
        .optional()?
        .unwrap_or(false))
}

/// Marks `session_pk` pending from `from`, the earliest row key a change
/// reached ([`Key::past_every_row`] when none did), at `observed_at`, the
/// activity time of the newest chain whose change marked it: a mark already
/// there keeps the earlier key and the later activity time, and the summary
/// worker takes sessions newest first by it.
pub(crate) fn mark(
    conn: &Connection,
    session_pk: i64,
    from: &Key,
    observed_at: Option<i64>,
) -> Result<()> {
    conn.prepare_cached(
        "INSERT INTO summary_pending(session_pk, from_order, observed_at) VALUES (?1, ?2, ?3)
         ON CONFLICT(session_pk) DO UPDATE SET from_order = min(from_order, excluded.from_order),
           observed_at = CASE WHEN excluded.observed_at IS NULL THEN observed_at
                              WHEN observed_at IS NULL THEN excluded.observed_at
                              ELSE max(observed_at, excluded.observed_at) END,
           marked = marked + 1
         RETURNING marked",
    )?
    .query_row(params![session_pk, from.0, observed_at], |r| r.get::<_, i64>(0))
    .and_then(|marked| {
        // The pending row already carries the first change. No fold can
        // ask for marks after a counter smaller than zero. An edit past
        // the last row still needs a witness to distinguish it from a
        // version-only refresh (session_sql::VERSION_ONLY).
        if marked == 0 && *from != Key::past_every_row() {
            return Ok(0);
        }
        conn.prepare_cached(
            "INSERT OR REPLACE INTO summary_mark(session_pk, marked, from_order) VALUES (?1, ?2, ?3)",
        )?
        .execute(params![session_pk, marked, from.0])
    })?;
    Ok(())
}

/// How long background changes to a session settle before it is summarized.
/// Each background write starts this quiet interval again, including a
/// complete one-event file. A live chain still being parsed waits at most
/// this long; a live completion or a reader's request does not wait.
pub(crate) const QUIET_FOR: std::time::Duration = std::time::Duration::from_secs(2);

/// Records when marked sessions are ready to summarize. Background changes
/// wait for a quiet interval across input boundaries. Foreground priority
/// lasts until that pending summary applies, including across later
/// background writes. Resolve stated names before comparing priorities so
/// aliases of one session share its deadline. Return the foreground rows
/// to remember only after this unit commits.
pub(crate) fn settle(
    conn: &Connection,
    settled: &BTreeSet<String>,
    waiting: &BTreeSet<String>,
    background: &BTreeSet<String>,
    foreground: &HashSet<i64>,
) -> Result<BTreeSet<i64>> {
    let mut named = conn.prepare_cached(
        "SELECT n.session_pk FROM session_name n
         JOIN summary_pending p ON p.session_pk = n.session_pk
         WHERE n.stated_id = ?1",
    )?;
    let mut resolve = |ids: &BTreeSet<String>| -> Result<BTreeSet<i64>> {
        let mut rows = BTreeSet::new();
        for id in ids {
            for row in named.query_map([id], |row| row.get::<_, i64>(0))? {
                rows.insert(row?);
            }
        }
        Ok(rows)
    };
    let settled = resolve(settled)?;
    let waiting = resolve(waiting)?;
    let background = resolve(background)?;
    let now = polylogue_model::Timestamp::from(jiff::Timestamp::now()).unix_ms();
    for row in background {
        if !foreground.contains(&row) && !settled.contains(&row) && !waiting.contains(&row) {
            conn.prepare_cached(
                "UPDATE summary_pending SET waiting_since = ?2 WHERE session_pk = ?1",
            )?
            .execute(params![row, now])?;
        }
    }
    for row in &settled {
        conn.prepare_cached(
            "UPDATE summary_pending SET waiting_since = NULL WHERE session_pk = ?1",
        )?
        .execute([row])?;
    }
    for row in &waiting {
        // Once ready, a foreground summary stays ready. Otherwise its
        // first waiting time survives every later input in this cycle.
        if !foreground.contains(row) && !settled.contains(row) {
            conn.prepare_cached(
                "UPDATE summary_pending SET waiting_since = coalesce(waiting_since, ?2)
                 WHERE session_pk = ?1",
            )?
            .execute(params![row, now])?;
        }
    }
    Ok(settled.union(&waiting).copied().collect())
}

/// Whether a session waits for background changes or an unfinished live chain.
pub(crate) fn any_waiting(conn: &Connection) -> Result<bool> {
    conn.exists(
        "SELECT EXISTS(SELECT 1 FROM summary_pending WHERE waiting_since IS NOT NULL)",
        [],
    )
}

/// Resolve marks against the final composed rows, then lay out this
/// transaction's affected suffix. The delayed folds also read those marks
/// and can depend on an earlier call whose result changed visibility.
pub(crate) fn publish_transcript(
    tx: &Connection,
    pk: i64,
    mut from: Key,
    check_duplicates: bool,
    path: Option<PathChange>,
    projected: &mut lines::ProjectedEntries,
    mut lower_fold: impl FnMut(i64, Key),
) -> Result<()> {
    let duplicates = if check_duplicates || from.is_start() {
        let (marks, moved) = mark_repeats(tx, pk)?;
        from = moved.into_iter().fold(from, Ord::min);
        marks
    } else {
        Vec::new()
    };
    let active_path = if from.is_start() {
        active_path::publish(tx, pk)?
    } else if let Some(change) = path {
        change.publish(tx, pk)?
    } else {
        Vec::new()
    };
    if !duplicates.is_empty() || !active_path.is_empty() {
        let mut key = tx.prepare_cached(
            "SELECT m.session_order, m.id, p.session_order, p.id FROM message m
             LEFT JOIN message p ON p.id = m.parent_id AND p.session_pk = m.session_pk
             WHERE m.pk = ?1",
        )?;
        let mut call = tx.prepare_cached(
            "SELECT t.session_pk, m.session_order, m.id
             FROM tool_call t INDEXED BY tool_call_result
             CROSS JOIN block b ON b.pk = t.call_block_pk
             CROSS JOIN message m ON m.pk = b.message_pk
             WHERE t.result_message_id = ?1",
        )?;
        let marked = duplicates
            .iter()
            .map(|(pk, _)| (*pk, true))
            .chain(active_path.iter().map(|(pk, _)| (*pk, false)));
        for (message, repeat) in marked {
            type Keys = (Vec<u8>, String, Option<Vec<u8>>, Option<String>);
            if let Some((order, id, parent_order, parent)) = key
                .query_row([message], |r| <Keys>::try_from(r))
                .optional()?
            {
                from = from.min(Key::message(&order, &id));
                // A repeated reply changes whether its parent is a branch point.
                if repeat && let (Some(order), Some(id)) = (parent_order, parent) {
                    from = from.min(Key::message(&order, &id));
                }
                // A copied call can read a result in its origin session, even
                // when the origin itself is being published from the start.
                for row in call.query_map([id], |r| <(i64, Vec<u8>, String)>::try_from(r))? {
                    let (session, order, id) = row?;
                    lower_fold(session, Key::message(&order, &id));
                }
            }
        }
    }
    lines::publish(tx, pk, &from, projected)?;
    lower_fold(pk, from);
    Ok(())
}

/// Computes the marks a session's transcript and folds read
/// (`duplicate_of`, `on_active_path`) from its composed rows alone.
fn publish_marks(tx: &Connection, pk: i64) -> Result<()> {
    mark_repeats(tx, pk)?;
    active_path::publish(tx, pk)?;
    Ok(())
}

/// Marks the session's repeated messages, orders those that several lists of
/// it give, and places the events that name a message now moved, hidden or
/// shown. Returns the marks that changed and the old and new keys of the
/// messages and events that moved.
fn mark_repeats(tx: &Connection, pk: i64) -> Result<(Vec<duplicates::Change>, Vec<Key>)> {
    let (marks, assembly) = duplicates::compute(tx, pk)?;
    duplicates::apply(tx, &marks)?;
    let mut moved = Vec::new();
    for (message, _) in &marks {
        event_order::place_following(tx, *message, &mut moved)?;
    }
    if let Some(assembly) = assembly {
        assembly.place(tx, &mut moved)?;
    }
    Ok((marks, moved))
}

/// Marks every session pending from the start for the convergence tests.
#[cfg(test)]
pub(crate) fn mark_every_session(conn: &Connection) -> Result<()> {
    conn.execute(
        "INSERT INTO summary_pending(session_pk, from_order) SELECT pk, X'' FROM session WHERE true
         ON CONFLICT(session_pk) DO UPDATE SET from_order = X'', marked = marked + 1",
        [],
    )?;
    Ok(())
}

/// Computes every due session's summaries on `index` alone, reading and
/// writing through the one connection; returns the number of sessions
/// done. The writer's summary worker runs the same pass with its own read
/// connection and the writer's [`apply`]; this one serves tests.
#[cfg(test)]
pub(crate) fn run(index: &mut Connection) -> Result<u64> {
    let versions = &*VERSIONS;
    mark_moved_versions(index, versions)?;
    let pass = Pass::new(versions);
    let index: &Connection = index;
    pass.run(
        index,
        &mut |write| apply(index, &write, versions),
        &|| false,
        true,
        &mut || Ok(()),
    )
}

/// One summary pass: the resolved declarations, and the sessions pending taken
/// a round at a time.
pub(crate) struct Pass<'a> {
    versions: &'a Versions,
    /// The summary thread's in-memory end states, which folds resume from.
    end_states: Option<std::sync::Arc<std::sync::Mutex<ordered::EndStates>>>,
    fold_workers: Option<parallel::FoldWorkers>,
    owners: Option<Arc<owners::SessionOwners>>,
    work_kib: u64,
}

/// Whether the session `pk` was never computed under one of the stamps `?1`,
/// as SQL; a pending session that was has only new lines to take in.
pub(crate) fn behind(pk: &str) -> String {
    format!(
        "EXISTS(SELECT 1 FROM json_each(?1) v WHERE NOT EXISTS(
             SELECT 1 FROM main.summary_state d
             WHERE d.session_pk = {pk} AND d.name = v.key AND d.version = v.value))"
    )
}

/// Marks every session not computed under every current stamp pending when
/// the owner's summary versions have moved, in the transaction that records
/// the new versions.
pub(crate) fn mark_moved_versions(index: &mut Connection, current: &Versions) -> Result<()> {
    let stored: Option<String> = crate::meta_get(index, "summary_versions")?;
    let stored: BTreeMap<String, String> = match stored {
        Some(json) => serde_json::from_str(&json)?,
        None => BTreeMap::new(),
    };
    let recorded = recorded(current);
    let moved: Vec<_> = recorded
        .iter()
        .filter_map(|(name, version)| {
            let previous = stored.get(name).map(String::as_str);
            let version = version.as_str();
            (previous != Some(version)).then_some((name, previous, version))
        })
        .collect();
    if !moved.is_empty() {
        let started = std::time::Instant::now();
        let tx = index.transaction_with_behavior(TransactionBehavior::Immediate)?;
        values::retain_exact(&tx, current)?;
        // A session is behind when one of its stamps is not the current
        // one; a session already computed under every current stamp stays
        // as it is.
        let stamps = serde_json::to_string(current)?;
        // A conflict preserves the existing mark and its earlier restart
        // point. Count just those conflicts before inserting, while the
        // pending set is still small, instead of checking every stamp twice.
        let existing: usize = tx.scalar(
            &format!(
                "SELECT count(*) FROM summary_pending p WHERE {}",
                behind("p.session_pk")
            ),
            [&stamps],
        )?;
        let queued = tx.execute(
            &format!(
                "INSERT INTO summary_pending(session_pk, from_order, observed_at)
                 SELECT s.pk, X'FF', s.last_active_at FROM session s WHERE {}
                 ON CONFLICT(session_pk) DO NOTHING",
                behind("s.pk")
            ),
            [&stamps],
        )?;
        let sessions = existing + queued;
        crate::meta_set(&tx, "summary_versions", serde_json::to_string(&recorded)?)?;
        tx.commit()?;
        if sessions > 0 {
            let seconds = started.elapsed().as_secs_f64();
            let changes = moved
                .iter()
                .map(|(name, before, after)| {
                    format!("{name} {} -> {after}", before.unwrap_or("unset"))
                })
                .collect::<Vec<_>>()
                .join(", ");
            crate::log!(
                info,
                "summaries: rule changes ({changes}) made {sessions} sessions pending ({queued} newly queued) in {seconds:.3}s"
            );
        }
    }
    Ok(())
}

impl<'a> Pass<'a> {
    pub(crate) fn for_archive(archive: &'a crate::Archive) -> Self {
        Self::new(&VERSIONS).with_work_kib(archive.summary_work_kib())
    }

    pub(crate) fn new(versions: &'a Versions) -> Self {
        Self {
            versions,
            end_states: None,
            fold_workers: None,
            owners: None,
            work_kib: crate::memory::SUMMARY_WORK >> 10,
        }
    }

    pub(crate) fn with_work_kib(mut self, work_kib: u64) -> Self {
        self.work_kib = work_kib;
        self
    }

    pub(crate) fn with_owners(mut self, owners: Arc<owners::SessionOwners>) -> Self {
        self.owners = Some(owners);
        self
    }

    pub(crate) fn with_fold_workers(mut self, workers: Option<parallel::FoldWorkers>) -> Self {
        self.fold_workers = workers;
        self
    }

    pub(crate) fn with_end_states(
        mut self,
        end_states: std::sync::Arc<std::sync::Mutex<ordered::EndStates>>,
    ) -> Self {
        self.end_states = Some(end_states);
        self
    }

    /// Computes rounds of due sessions until none is left below the last
    /// round, reading through `read` and writing each step through `write`;
    /// returns the sessions done. Sessions are taken newest activity first,
    /// once each, so one whose rows change while it is computed stays pending
    /// for the next pass instead of being retried here.
    /// Sessions whose background changes are still
    /// settling, or whose live chain is unfinished ([`settle`]), wait for
    /// [`QUIET_FOR`] unless `waiting` says to take them too (a caller
    /// that waits for every summary).
    pub(crate) fn run(
        &self,
        read: &Connection,
        write: &mut dyn FnMut(Write) -> Result<Applied>,
        stopping: &dyn Fn() -> bool,
        waiting: bool,
        between_batches: &mut dyn FnMut() -> Result<()>,
    ) -> Result<u64> {
        let mut done = 0;
        let mut progress = Progress {
            below: (i64::MAX, i64::MAX),
            settled_before: if waiting {
                i64::MAX
            } else {
                polylogue_model::Timestamp::from(jiff::Timestamp::now()).unix_ms()
                    - QUIET_FOR.as_millis() as i64
            },
            whole: FromStartCount::default(),
        };
        between_batches()?;
        if let Some(workers) = &self.fold_workers {
            done += parallel::Rolling::new(self, workers).run(
                read,
                write,
                stopping,
                waiting,
                between_batches,
                &mut progress,
            )?;
        } else {
            while let Some(mut pending) = self.next_page(read, &mut progress)? {
                while !pending.is_empty() {
                    let batch = self.commit_batch(read, &mut pending, waiting, stopping)?;
                    done += self.compute(read, write, batch, stopping, &mut progress.whole)?;
                    between_batches()?;
                }
            }
        }
        let whole = progress.whole;
        if whole.sessions > 0 {
            crate::log!(
                info,
                "summaries: {} sessions folded from their first row, {} rows read",
                whole.sessions,
                whole.rows
            );
        }
        Ok(done)
    }

    /// Replies as each requested session finishes. A session already
    /// current returns false.
    pub(crate) fn answer(
        &self,
        read: &Connection,
        write: &mut dyn FnMut(Write) -> Result<Applied>,
        stopping: &dyn Fn() -> bool,
        asked: Vec<ask::SummaryRequest>,
        mut defer: Option<&mut dyn FnMut(Vec<ask::SummaryRequest>)>,
    ) -> Result<()> {
        let mut positions = std::collections::HashMap::new();
        let mut sessions: Vec<(polylogue_model::SessionId, Vec<ask::SummaryRequest>)> = Vec::new();
        for request in asked {
            let position = positions.entry(request.session.clone()).or_insert_with(|| {
                let position = sessions.len();
                sessions.push((request.session.clone(), Vec::new()));
                position
            });
            sessions[*position].1.push(request);
        }
        let mut first_error = None;
        for (session, mut requests) in sessions {
            if !requests.iter().any(ask::SummaryRequest::is_waited_for) {
                continue;
            }
            let result: Result<bool> = (|| {
                let snapshot = read.unchecked_transaction()?;
                let _open: crate::timing::OpenRead = crate::timing::OpenRead::begin();
                let pk: Option<i64> = snapshot.scalar_optional(
                    "SELECT s.pk FROM session s JOIN summary_pending d ON d.session_pk=s.pk WHERE s.id=?1",
                    [session.to_string()],
                )?;
                let Some(pk) = pk else { return Ok(false) };
                let claim = if let Some(owners) = &self.owners {
                    let Some(claim) = owners.claim(pk, &mut requests) else {
                        return Ok(true);
                    };
                    Some(claim)
                } else {
                    None
                };
                // Only a foreground request can still be deferred by size.
                let allowance = if defer.is_some() {
                    Allowance::Shared(self.work_kib)
                } else {
                    Allowance::Whole(self.work_kib)
                };
                let Some(prepared) = Prepared::read(&snapshot, pk, allowance, self.versions)?
                else {
                    return Ok(false);
                };
                drop(snapshot);
                if prepared.kib > self.work_kib
                    && let Some(defer) = defer.as_deref_mut()
                {
                    drop(claim);
                    defer(std::mem::take(&mut requests));
                    return Ok(true);
                }
                let mut batch = Batch::default();
                batch.push(prepared, claim);
                self.compute(read, write, batch, stopping, &mut FromStartCount::default())?;
                Ok(true)
            })();
            for request in requests {
                request.answer(match &result {
                    Ok(pending) => Ok(*pending),
                    Err(StoreError::WriterGone) => Err(StoreError::WriterGone),
                    Err(e) => Err(StoreError::Failed(polylogue_model::Failure::new(
                        "summary", e,
                    ))),
                });
            }
            first_error = first_error.or(result.err());
        }
        first_error.map_or(Ok(()), Err)
    }

    /// Finds the next page of due sessions, before admitting any of them.
    fn next_page(
        &self,
        read: &Connection,
        progress: &mut Progress,
    ) -> Result<Option<VecDeque<i64>>> {
        // Newest activity first, so the sessions a person is working in now
        // are summarized before old ones a catch-up reached.
        let page: Vec<(i64, i64)> = read
            .prepare_cached(
                "SELECT session_pk, coalesce(observed_at, -1) AS at FROM summary_pending
                 WHERE (coalesce(observed_at, -1), session_pk) < (?1, ?2)
                   AND (waiting_since IS NULL OR waiting_since <= ?4 OR waiting_since > ?5)
                 ORDER BY at DESC, session_pk DESC LIMIT ?3",
            )?
            .query_map(
                params![
                    progress.below.0,
                    progress.below.1,
                    SESSIONS_PER_ROUND as i64,
                    progress.settled_before,
                    // A wall-clock rollback must not strand earlier work. Use
                    // the page's current time so new marks still get quiet time.
                    jiff::Timestamp::now().as_millisecond()
                ],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )?
            .collect::<rusqlite::Result<_>>()?;
        let Some(&(last, at)) = page.last() else {
            return Ok(None);
        };
        progress.below = (at, last);
        Ok(Some(page.into_iter().map(|(pk, _)| pk).collect()))
    }

    /// Reserve each session before either step can materialize its results.
    /// Work over the allowance takes a batch by itself.
    fn commit_batch(
        &self,
        read: &Connection,
        pending: &mut VecDeque<i64>,
        waiting: bool,
        stopping: &dyn Fn() -> bool,
    ) -> Result<Batch> {
        let mut batch = Batch::default();
        while let Some(&pk) = pending.front() {
            if stopping() {
                return Err(StoreError::WriterGone);
            }
            let allowance = if batch.sessions.is_empty() && pending.len() == 1 {
                Allowance::Whole(self.work_kib)
            } else {
                Allowance::Shared(self.work_kib)
            };
            let Some(prepared) = Prepared::at(read, pk, allowance, self.versions)? else {
                pending.pop_front();
                continue;
            };
            if batch.kib > 0 && batch.kib + prepared.kib > self.work_kib {
                break;
            }
            let claim = if let Some(owners) = &self.owners {
                match owners.claim(pk, &mut Vec::new()) {
                    Some(claim) => Some(claim),
                    None if waiting && batch.kib > 0 => break,
                    None if waiting => {
                        // The owner folds it: its charge is read again.
                        owners.wait(pk);
                        continue;
                    }
                    None => {
                        pending.pop_front();
                        continue;
                    }
                }
            } else {
                None
            };
            pending.pop_front();
            batch.push(prepared, claim);
            if batch.kib >= self.work_kib {
                break;
            }
        }
        Ok(batch)
    }

    /// Computes `due` through both steps; returns the sessions applied.
    fn compute(
        &self,
        read: &Connection,
        write: &mut dyn FnMut(Write) -> Result<Applied>,
        batch: Batch,
        stopping: &dyn Fn() -> bool,
        whole: &mut FromStartCount,
    ) -> Result<u64> {
        let (folds, mut second) = self.begin(read, write, batch.sessions, stopping)?;
        for fold in folds {
            if stopping() {
                return Err(StoreError::WriterGone);
            }
            finish_fold(
                fold.run(read, self.end_states.as_deref())?,
                whole,
                &mut second,
            );
        }
        write_folds(write, second, batch.claims)
    }

    /// Computes what precedes the sessions' folds and publishes the row
    /// values the folds read. Returns the folds left, and the writes of
    /// sessions that are gone.
    fn begin(
        &self,
        read: &Connection,
        write: &mut dyn FnMut(Write) -> Result<Applied>,
        sessions: Vec<Prepared>,
        stopping: &dyn Fn() -> bool,
    ) -> Result<(Vec<Fold>, Vec<SessionWrite>)> {
        // A rule change can require publishing new row values before folding.
        let mut taken = Vec::new();
        let mut first = Vec::new();
        // Sessions gone since they were marked: their marks are cleared.
        let mut second = Vec::new();
        for Prepared {
            pk,
            token: estimated,
            tools_only,
            ..
        } in sessions
        {
            if stopping() {
                return Err(crate::StoreError::WriterGone);
            }
            let tx = read.unchecked_transaction()?;
            let open = crate::timing::OpenRead::begin();
            let snapshot = &tx;
            let Some((token, pending)) = Token::read(snapshot, pk)? else {
                continue;
            };
            if token != estimated {
                // A different cut can have grown past its reservation.
                continue;
            }
            if token.changed.is_none() {
                second.push(SessionWrite {
                    pk,
                    token,
                    stamps: Vec::new(),
                    output: Output::default(),
                    restart: None,
                    folded: None,
                    transcript: None,
                });
                continue;
            }
            let doing = crate::activity::doing_on("summarizing", session_id(snapshot, pk)?);
            if tools_only {
                // The charge and the stamps were read under this token.
                // Lend this work just like a fold, keeping the same claim,
                // memory reservation and check at publication.
                taken.push(Fold {
                    pk,
                    token,
                    resume_at: token.summary,
                    stamps: vec![counts::TOOL_COUNTS.name],
                    marked: pending.from.clone(),
                    from: pending.from,
                    lineage: None,
                    needs_write: false,
                    tools_only: true,
                });
                continue;
            }
            let stored = stored_versions(snapshot, pk)?;
            // The token guards the rows and the last publication. A stamp
            // records only a rule version, so an ordinary append changes none.
            let mut output = Output::default();
            let mut before = Vec::new();
            let mut stamps = Vec::new();
            let mut folds_moved = false;
            for rule in ALL {
                let moved = stored.get(rule.name) != self.versions.get(rule.name);
                match rule.kind {
                    Kind::Row(compute) | Kind::Lineage(compute) => {
                        if moved || (pending.lineage && matches!(rule.kind, Kind::Lineage(_))) {
                            compute(snapshot, pk, &mut output)?;
                        }
                        if moved {
                            before.push(rule.name);
                        }
                    }
                    Kind::Ordered | Kind::AfterOrdered(_) if moved => {
                        folds_moved |= matches!(rule.kind, Kind::Ordered);
                        stamps.push(rule.name);
                    }
                    _ => {}
                }
            }
            let mut from = pending.from.clone();
            // Fold rules and command normalization can invalidate checkpoints.
            if folds_moved || !output.command_norm.is_empty() {
                from = Key::start();
            }
            let restart = (from < pending.from).then(|| from.clone());
            drop(tx);
            drop(open);
            drop(doing);
            // A version stamp or a lineage row is not an input to the fold.
            // Publish them with its result when there is no earlier row
            // write to make.
            let needs_write = !output.command_norm.is_empty();
            let lineage = if needs_write {
                first.push(SessionWrite {
                    pk,
                    token,
                    stamps: before,
                    output,
                    restart,
                    folded: None,
                    transcript: None,
                });
                None
            } else {
                stamps.extend(before);
                output.lineage
            };
            taken.push(Fold {
                pk,
                token,
                resume_at: token.summary,
                stamps,
                marked: pending.from,
                from,
                lineage,
                needs_write,
                tools_only: false,
            });
        }
        if !first.is_empty() {
            let applied = write(Write {
                sessions: first,
                claims: Vec::new(),
                finish: false,
            })?;
            let mut accepted = applied.accepted.into_iter();
            taken.retain_mut(|fold| {
                if !fold.needs_write {
                    return true;
                }
                // The fold must see exactly the row value write it follows.
                fold.token.summary = applied.commit;
                accepted.next().expect("one answer per write")
            });
        }
        Ok((taken, second))
    }
}

fn stored_versions(snapshot: &Connection, pk: i64) -> Result<HashMap<String, String>> {
    Ok(snapshot
        .prepare_cached("SELECT name, version FROM summary_state WHERE session_pk = ?1")?
        .query_map([pk], |row| <(_, _)>::try_from(row))?
        .collect::<rusqlite::Result<_>>()?)
}

/// A session alone can always run, even over budget. Reserve the entire
/// allowance for it without opening every event and block to measure it.
#[derive(Clone, Copy)]
enum Allowance {
    Whole(u64),
    Shared(u64),
}

/// The memory charge and the cut it covers.
struct Prepared {
    pk: i64,
    token: Token,
    kib: u64,
    tools_only: bool,
}

impl Prepared {
    fn at(
        read: &Connection,
        pk: i64,
        allowance: Allowance,
        versions: &Versions,
    ) -> Result<Option<Self>> {
        let snapshot = read.unchecked_transaction()?;
        let _open: crate::timing::OpenRead = crate::timing::OpenRead::begin();
        Self::read(&snapshot, pk, allowance, versions)
    }

    fn read(
        snapshot: &Connection,
        pk: i64,
        allowance: Allowance,
        versions: &Versions,
    ) -> Result<Option<Self>> {
        let Some((token, pending)) = Token::read(snapshot, pk)? else {
            return Ok(None);
        };
        // A release adding grouped calls needs only the already shown calls.
        // A real edit can also start past the last row, but has a summary_mark.
        // A missing transcript or any other moved stamp needs the usual fold.
        let tools_only = token.summary.is_some()
            && token.marked == 0
            && pending.from == Key::past_every_row()
            && !pending.lineage
            && snapshot.exists(
                &format!(
                    "SELECT EXISTS(SELECT 1 FROM summary_pending dd JOIN transcript_state t
                    ON t.session_pk=dd.session_pk WHERE dd.session_pk=?1 AND {})",
                    crate::session_sql::VERSION_ONLY
                ),
                [pk],
            )?
            && {
                let stored = stored_versions(snapshot, pk)?;
                versions.iter().all(|(&name, value)| {
                    (stored.get(name) != Some(value)) == (name == counts::TOOL_COUNTS.name)
                })
            };
        let kib = match allowance {
            Allowance::Whole(kib) => kib,
            Allowance::Shared(kib) if tools_only => owners::calls_kib(snapshot, pk, kib)?.max(1),
            Allowance::Shared(kib) => owners::estimate_kib(snapshot, pk, kib)?,
        };
        Ok(Some(Self {
            pk,
            token,
            kib,
            tools_only,
        }))
    }
}

#[derive(Default)]
struct Batch {
    kib: u64,
    sessions: Vec<Prepared>,
    claims: Vec<owners::Claim>,
}

impl Batch {
    fn push(&mut self, prepared: Prepared, claim: Option<owners::Claim>) {
        self.kib += prepared.kib;
        self.sessions.push(prepared);
        self.claims.extend(claim);
    }
}

/// The cut and derivations to carry into a session fold.
#[derive(Clone)]
struct Fold {
    pk: i64,
    token: Token,
    /// The published summary the fold started from, before its own row value changes.
    resume_at: Option<i64>,
    stamps: Vec<&'static str>,
    marked: Key,
    from: Key,
    lineage: Option<polylogue_model::read::SessionLineage>,
    needs_write: bool,
    tools_only: bool,
}

impl Fold {
    fn run(
        self,
        read: &Connection,
        end_states: Option<&std::sync::Mutex<ordered::EndStates>>,
    ) -> Result<Option<(SessionWrite, u64)>> {
        let tx = read.unchecked_transaction()?;
        let open = crate::timing::OpenRead::begin();
        let snapshot = &tx;
        let Self {
            pk,
            token,
            resume_at,
            stamps,
            marked,
            from,
            lineage,
            tools_only,
            ..
        } = self;
        if Token::read(snapshot, pk)?.map(|(t, _)| t) != Some(token) {
            // Its rows changed since its row values were read: it stays pending.
            return Ok(None);
        }
        if tools_only {
            let output = Output {
                counts: Some(counts::refresh_tools(snapshot, pk)?),
                ..Output::default()
            };
            return Ok(Some((
                SessionWrite {
                    pk,
                    token,
                    stamps,
                    output,
                    restart: None,
                    folded: None,
                    transcript: None,
                },
                0,
            )));
        }
        let id = session_id(snapshot, pk)?;
        let unpublished = lines::state(snapshot, pk)?.is_none() && !unread_fill::running(snapshot)?;
        let doing = crate::activity::doing_on("folding session summaries", id.clone());
        let run = ordered::OrderedSummaryDriver {
            conn: snapshot,
            end_states,
        }
        .resume(pk, &from, resume_at, unpublished.then_some(id.as_str()))?;
        // These outputs belong to the same summary publication as the
        // replayed intervals. The worker keeps the session claim through
        // commit. A changed token rejects the write and neither shortcut
        // is used to publish stale outputs. A rejection may still use the
        // upper bound on the unchanged process rows.
        let replace_processes =
            !run.processes_intact && live::processes_after(snapshot, pk, &run.after)?;
        drop(doing);
        let from_start = if run.after.is_start() { run.read } else { 0 };
        let mut output = run.output;
        output.lineage = lineage;
        for summary in ALL.iter() {
            if let Kind::AfterOrdered(compute) = summary.kind {
                let messages = if stamps.contains(&summary.name) {
                    &ordered::MessageChange::Replay
                } else {
                    &run.messages
                };
                compute(snapshot, pk, &mut output, messages)?;
            }
        }
        if run.read >= ordered::EVERY {
            crate::log!(
                info,
                "summaries of {id}: pending from {}, folds start at {}; folds {}, {} of {} rows read",
                marked.row(),
                from.row(),
                run.began,
                run.read,
                run.rows
            );
        }
        drop(tx);
        drop(open);
        Ok(Some((
            SessionWrite {
                pk,
                token,
                stamps,
                output,
                restart: None,
                folded: Some(Folded {
                    replace_processes,
                    after: run.after,
                    kept: run.kept,
                    end: run.end,
                }),
                transcript: run.transcript,
            },
            from_start,
        )))
    }
}

fn finish_fold(
    result: Option<(SessionWrite, u64)>,
    whole: &mut FromStartCount,
    output: &mut Vec<SessionWrite>,
) {
    if let Some((session, from_start)) = result {
        if from_start > 0 {
            whole.sessions += 1;
            whole.rows += from_start;
        }
        output.push(session);
    }
}

fn write_folds(
    write: &mut dyn FnMut(Write) -> Result<Applied>,
    output: Vec<SessionWrite>,
    claims: Vec<owners::Claim>,
) -> Result<u64> {
    if output.is_empty() {
        return Ok(0);
    }
    let applied = write(Write {
        sessions: output,
        claims,
        finish: true,
    })?;
    Ok(applied.accepted.into_iter().filter(|ok| *ok).count() as u64)
}

/// A session's ID, for what the worker says it is doing.
fn session_id(conn: &Connection, pk: i64) -> Result<String> {
    Ok(conn
        .prepare_cached("SELECT id FROM session WHERE pk = ?1")?
        .query_row([pk], |r| r.get(0))
        .optional()?
        .unwrap_or_else(|| format!("session {pk}")))
}

/// The sessions a pass folded from their first row, and the rows that
/// read: the costly part of a pass, which its log line reports.
#[derive(Default)]
struct FromStartCount {
    sessions: u64,
    rows: u64,
}

/// Where one run over the pending sessions stands: the newest (activity, session)
/// it has not reached yet, the waiting time before which a session waiting
/// for its chain is taken anyway, and what it folded from the first row.
struct Progress {
    below: (i64, i64),
    settled_before: i64,
    whole: FromStartCount,
}

/// Why a session is pending (`summary_pending`).
struct SummaryPending {
    from: Key,
    lineage: bool,
}

/// What a session's summaries were computed from: the change counter of
/// its own rows (`session.changed`; `None` once the session is gone) and the
/// count of markings of it (`summary_pending.marked`), which moves with
/// every cause. The last summary commit distinguishes a new pending mark
/// from an earlier one and waits overlapping row value writes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Token {
    changed: Option<i64>,
    marked: i64,
    summary: Option<i64>,
}

impl Token {
    /// The session's token now, with why it is pending; `None` when it is not
    /// due.
    fn read(conn: &Connection, pk: i64) -> Result<Option<(Self, SummaryPending)>> {
        let pending = conn
            .prepare_cached(
                "SELECT marked, from_order, lineage FROM summary_pending WHERE session_pk = ?1",
            )?
            .query_row([pk], |r| {
                Ok((
                    r.get(0)?,
                    SummaryPending {
                        from: Key(r.get(1)?),
                        lineage: r.get(2)?,
                    },
                ))
            })
            .optional()?;
        let Some((marked, pending)) = pending else {
            return Ok(None);
        };
        let (changed, summary) = conn
            .prepare_cached(
                "SELECT commit_number, summary_commit_number FROM session WHERE pk = ?1",
            )?
            .query_row([pk], |r| Ok((Some(r.get(0)?), r.get(1)?)))
            .optional()?
            .unwrap_or_default();
        Ok(Some((
            Self {
                changed,
                marked,
                summary,
            },
            pending,
        )))
    }
}

/// One step of one round: what the summary worker computed, for the writer
/// to apply ([`apply`]).
pub(crate) struct Write {
    sessions: Vec<SessionWrite>,
    pub(crate) claims: Vec<owners::Claim>,
    /// The round's last step: an applied session's mark is cleared.
    finish: bool,
}

impl Write {
    pub(crate) fn is_waited_for(&self) -> bool {
        self.claims.iter().any(owners::Claim::is_waited_for)
    }

    /// The fold reads this step's row values from a separate connection.
    pub(crate) fn precedes_folds(&self) -> bool {
        !self.finish
    }

    /// The session row of each session written, in the order [`apply`]
    /// answers for them.
    pub(crate) fn session_rows(&self) -> impl Iterator<Item = i64> + '_ {
        self.sessions.iter().map(|session| session.pk)
    }
}

struct SessionWrite {
    pk: i64,
    token: Token,
    /// New or changed rule versions published by this step.
    stamps: Vec<&'static str>,
    output: Output,
    /// An earlier row reached by the row value changes.
    restart: Option<Key>,
    /// Where the folds started and the states they kept, when they ran.
    folded: Option<Folded>,
    /// The session's whole transcript, when its rows were composed by a
    /// fill that published none ([`unread_fill`]).
    transcript: Option<lines::Lines>,
}

struct Folded {
    replace_processes: bool,
    after: Key,
    kept: Vec<ordered::ResumeState>,
    end: Option<u64>,
}

pub(crate) struct Applied {
    pub(crate) accepted: Vec<bool>,
    commit: Option<i64>,
}

/// Applies one step in one transaction of `index`: each session's outputs
/// and summary versions, only while its token is the one its inputs were
/// read under. Returns, per session, whether it was applied; one that was
/// not keeps its mark and its earlier values.
pub(crate) fn apply(index: &Connection, write: &Write, versions: &Versions) -> Result<Applied> {
    crate::fault::check("summary.before_apply", "")?;
    let tx = crate::unit::Unit::begin(index)?;
    let applied = apply_in(&tx, write, versions)?;
    tx.commit()?;
    Ok(applied)
}

impl Write {
    /// The round's last step: an applied session's pending mark is cleared.
    pub(crate) fn finishes(&self) -> bool {
        self.finish
    }
}

/// End states become eligible only when the writer commits these outputs.
impl Applied {
    pub(crate) fn end_states(
        &self,
        write: Write,
    ) -> Option<impl FnOnce(&mut ordered::EndStates) + use<>> {
        let states: Vec<_> = write
            .sessions
            .into_iter()
            .zip(&self.accepted)
            .filter_map(|(session, &accepted)| {
                let folded = session.folded?;
                let candidate = folded.end?;
                let (commit, retry) = if accepted {
                    (self.commit?, None)
                } else {
                    // The claim covers the commit. Rejection leaves the
                    // pending key no later than every intervening change
                    // (including when keep_before_recent advances it).
                    // A new summary commit ends this proof.
                    if session.restart.is_some() {
                        return None;
                    }
                    // A replay compared this prefix with stored rows.
                    // keep_before_recent may still write streaming rows
                    // or resolve earlier links. Never carry their pages.
                    let out = &session.output;
                    let verified = match &out.whole_intervals {
                        Some((_, first, _))
                            if out.intervals.is_empty() && out.check_links.is_empty() =>
                        {
                            *first
                        }
                        _ => 0,
                    };
                    (
                        session.token.summary?,
                        Some((verified, !folded.replace_processes)),
                    )
                };
                Some((session.pk, candidate, commit, retry))
            })
            .collect();
        if states.is_empty() {
            return None;
        }
        Some(move |cache: &mut ordered::EndStates| {
            for (pk, candidate, commit, retry) in states {
                if let Some((verified, intact)) = retry {
                    cache.retry(pk, candidate, commit, verified, intact);
                } else {
                    cache.publish(pk, candidate, commit);
                }
            }
        })
    }
}

fn apply_in(tx: &Connection, write: &Write, versions: &Versions) -> Result<Applied> {
    let mut applied = Vec::with_capacity(write.sessions.len());
    let mut activity = BTreeSet::new();
    let mut commit = None;
    let mut state = tx.prepare_cached(
        "INSERT INTO summary_state(name, session_pk, version) VALUES (?1, ?2, ?3)
         ON CONFLICT(name, session_pk) DO UPDATE SET version = excluded.version",
    )?;
    for session in &write.sessions {
        let current = Token::read(tx, session.pk)?.map(|(token, _)| token);
        if current != Some(session.token) {
            // A new publication can restart the mark counter. Neither
            // its marks nor its process rows belong to this fold.
            if current.is_some_and(|now| now.summary == session.token.summary) {
                keep_before_recent(tx, session)?;
            }
            applied.push(false);
            continue;
        }
        // The final step removes all marks together with the pending row.
        if !write.finish {
            forget_marks(tx, session)?;
        }
        let counter = match commit {
            Some(counter) => counter,
            None => *commit.insert(crate::archive::bump_counter(tx)?),
        };
        // Activity or a stored root changing moves the logical activity of
        // the session and of its roots before and after.
        let moves_activity = session.output.lineage.is_some() || session.output.session.is_some();
        let root_before = if moves_activity {
            crate::lineage::stored_root(tx, session.pk)?
        } else {
            None
        };
        if let Some(transcript) = &session.transcript {
            lines::apply(tx, session.pk, transcript)?;
        }
        apply_output(tx, session.pk, &session.output)?;
        if moves_activity {
            activity.insert(session.pk);
            activity.extend(root_before);
            activity.extend(crate::lineage::stored_root(tx, session.pk)?);
        }
        if let Some(restart) = &session.restart {
            // A retry still has to reach these rows once their new values are stored.
            tx.prepare_cached(
                "UPDATE summary_pending SET from_order = min(from_order, ?2) WHERE session_pk = ?1",
            )?
            .execute(params![session.pk, restart.0])?;
        }
        if let Some(folded) = &session.folded {
            live::apply(
                tx,
                session.pk,
                &folded.after,
                folded.replace_processes,
                &session.output.live,
                counter,
            )?;
            if let Some(found) = &session.output.links {
                links::apply(tx, session.pk, &folded.after, found)?;
            }
            if let Some(found) = &session.output.work {
                work::apply_spans(tx, session.pk, &folded.after, None, found)?;
                work::apply_places(tx, session.pk, found)?;
            }
            ordered::keep(tx, session.pk, &folded.after, &folded.kept)?;
            if let Some((from, _, _)) = &session.output.whole_intervals {
                // The stored intervals are no longer those these states emitted.
                tx.prepare_cached(
                    "DELETE FROM summary_resume WHERE session_pk = ?1 AND after < ?2",
                )?
                .execute(params![session.pk, from.0])?;
            }
        }
        for &name in &session.stamps {
            state.execute(params![name, session.pk, versions[name]])?;
        }
        if session.token.changed.is_some() {
            // Fence both steps and distinguish a new pending cycle from one
            // that completed. Its own rows did not change.
            tx.prepare_cached("UPDATE session SET summary_commit_number = ?2 WHERE pk = ?1")?
                .execute(params![session.pk, counter])?;
        }
        if write.finish {
            tx.prepare_cached("DELETE FROM summary_pending WHERE session_pk = ?1")?
                .execute([session.pk])?;
            tx.prepare_cached("DELETE FROM summary_mark WHERE session_pk = ?1")?
                .execute([session.pk])?;
        }
        applied.push(true);
    }
    // Tokens and folds never read logical activity. Refresh each affected
    // family once, using the final lineage and timestamps in this transaction.
    for pk in activity {
        crate::lineage::refresh_logical_activity(tx, pk)?;
    }
    Ok(Applied {
        commit,
        accepted: applied,
    })
}

/// A fold its session's rows outran: its outputs are stale, but the states
/// it kept before every row changed since it was taken still hold. Keeping
/// them, and leaving the session pending from the earliest such change, lets
/// the next fold resume there; without them a session appended to faster
/// than it folds from its first row would fold from its first row for ever.
/// A fold that a version change sent back to the first row keeps nothing.
fn keep_before_recent(tx: &Connection, session: &SessionWrite) -> Result<()> {
    let Some(folded) = session
        .folded
        .as_ref()
        .filter(|_| session.restart.is_none())
    else {
        return Ok(());
    };
    // The earliest key marked after the fold was taken.
    let recent: Option<Vec<u8>> = tx
        .prepare_cached(
            "SELECT min(from_order) FROM summary_mark WHERE session_pk = ?1 AND marked > ?2",
        )?
        .query_row(params![session.pk, session.token.marked], |r| r.get(0))?;
    forget_marks(tx, session)?;
    let Some(recent) = recent.map(Key) else {
        return Ok(());
    };
    // Aggregate values resume from the checkpoint. Live intervals, process
    // lines and links do not: only the rows the next fold reads can write
    // them. It must reach both newly emitted rows and old rows to remove.
    let before = session
        .output
        .live
        .first_row()
        .into_iter()
        .chain(
            session
                .output
                .links
                .as_ref()
                .and_then(links::CallLinks::first_row),
        )
        .fold(&recent, std::cmp::min);
    if folded
        .kept
        .first()
        .is_none_or(|state| &state.after >= before)
    {
        return Ok(());
    }
    let stored: Option<Vec<u8>> = tx
        .prepare_cached(
            "SELECT min(key) FROM (
            SELECT min(closed) AS key FROM live_interval WHERE session_pk = ?1 AND closed > ?2
            UNION ALL SELECT min(opened) FROM live_process WHERE ?3 AND session_pk = ?1 AND opened > ?2
            UNION ALL SELECT min(ended) FROM live_process WHERE ?3 AND session_pk = ?1 AND ended > ?2
            UNION ALL SELECT min(row_key) FROM commit_link
                WHERE session_pk = ?1 AND evidence = 'commit-output' AND row_key > ?2
            UNION ALL SELECT min(row_key) FROM pull_request_link
                WHERE session_pk = ?1 AND evidence = 'gh-output' AND row_key > ?2
            UNION ALL SELECT min(row_key) FROM issue_link WHERE session_pk = ?1 AND row_key > ?2
            UNION ALL SELECT min(row_key) FROM session_url WHERE session_pk = ?1 AND row_key > ?2
        )",
        )?
        .query_row(params![session.pk, folded.after.0, folded.replace_processes], |r| r.get(0))?;
    let stored = stored.map(Key);
    let before = stored.as_ref().map_or(before, |key| before.min(key));
    let count = folded.kept.partition_point(|state| &state.after < before);
    if count == 0 {
        return Ok(());
    }
    ordered::keep(tx, session.pk, &folded.after, &folded.kept[..count])?;
    if let Some(found) = &session.output.work {
        // Almost every row can change where work happened, so the spans up to
        // the state the next fold resumes from are written now. That fold
        // replaces them from the first response its state leaves open.
        let resumes = &folded.kept[count - 1].after;
        work::apply_spans(tx, session.pk, &folded.after, Some(resumes), found)?;
    }
    if session.output.span.is_some() {
        // Nearly every message has an interval, so they too are written now:
        // the next fold emits only those after the state it resumes from.
        let emitted = folded.kept[count - 1].intervals()?;
        let output = &session.output;
        let rows = emitted
            .count
            .checked_sub(output.interval_first)
            .and_then(|rows| output.intervals.get(..rows))
            .ok_or_else(|| {
                StoreError::Internal("a kept state counts intervals its fold did not emit".into())
            })?;
        let links: Vec<_> = output
            .check_links
            .iter()
            .filter(|(ordinal, _)| *ordinal < emitted.count && !emitted.open.contains(ordinal))
            .cloned()
            .collect();
        crate::measure::time::put_intervals(tx, session.pk, output.interval_first, rows, &links)?;
    }
    // Every tool call of a live session gives a counter row. Were they to
    // hold the state back like the rows above, a busy session would keep
    // folding the same rows again.
    let resumes = &folded.kept[count - 1].after;
    live::apply_usage(
        tx,
        session.pk,
        &folded.after,
        Some(resumes),
        &session.output.live,
    )?;
    tx.prepare_cached(
        "UPDATE summary_pending SET from_order = max(from_order, ?2) WHERE session_pk = ?1",
    )?
    .execute(params![session.pk, before.0])?;
    Ok(())
}

/// Drops the marks a summary write took: later writes compare only newer ones.
fn forget_marks(tx: &Connection, session: &SessionWrite) -> Result<()> {
    tx.prepare_cached("DELETE FROM summary_mark WHERE session_pk = ?1 AND marked <= ?2")?
        .execute(params![session.pk, session.token.marked])?;
    Ok(())
}

/// Writes one session's outputs.
fn apply_output(tx: &Connection, pk: i64, output: &Output) -> Result<()> {
    if let Some(value) = &output.lineage {
        lineage::apply(tx, pk, value)?;
    }
    tool_calls::apply_command_norm(tx, &output.command_norm)?;
    if let Some(value) = &output.counts {
        counts::apply(tx, pk, value)?;
    }
    if let Some(span) = &output.span {
        crate::measure::time::write(tx, pk, span, output.previous_span.as_deref())?;
        let (first, intervals, links) = match &output.whole_intervals {
            Some((_, first, changed)) => (*first, changed, &[][..]),
            None => (
                output.interval_first,
                &output.intervals,
                &output.check_links[..],
            ),
        };
        crate::measure::time::write_intervals(tx, pk, first, intervals, links)?;
    }
    if let Some(value) = &output.values {
        values::apply(tx, pk, value)?;
    }
    if let Some(title) = &output.title {
        title::apply(tx, pk, title.as_deref())?;
    }
    if let Some(facts) = &output.session {
        session::apply(tx, pk, facts)?;
    }
    if let Some(facts) = &output.triage {
        triage::apply(tx, pk, facts)?;
    }
    if let Some(rows) = &output.tokens {
        tokens::apply(tx, pk, rows)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
