//! Session summaries: every value of one session that is not a column of
//! one of its rows, each a declared, versioned summary computed from the
//! session's rows (docs/measures.md, Session summaries).
//!
//! The code that composes a session's rows marks it pending in the same
//! transaction (`summary_pending`, [`mark`]), with the earliest row key its
//! changes reached; a summary whose version moved marks every session. The
//! summary thread finds sessions through the marks alone, a bounded number
//! per round, so its cost follows the sessions that changed.
//!
//! The page's three rules, as the code keeps them. A session is summarized
//! when its rows stop changing ([`settle`], [`QUIET_FOR`]) or when someone
//! waits for it ([`ask`], a caller of [`Pass::run`] that takes every
//! session). For each session the unordered summaries run first, in one
//! step whose marked rows can move where the ordered summaries start. Those
//! rows are committed before the fold reads them. If the inputs are already
//! right, versions and lineage can commit with the fold. The ordered
//! summaries resume from the nearest saved state before the
//! earliest change ([`ordered`]), followed by the session's own columns and
//! its transcript lines ([`lines`]). The writer only applies the resulting
//! [`Write`]s ([`apply`]), and only while the session's [`Token`] is the one
//! its inputs were read under, so a value computed from rows that changed
//! meanwhile is never stored and the session stays pending.
//!
//! A row value (a message's cost, a shell call's normalized command) is
//! not a summary: the writer writes it with its row by the same function,
//! and it is computed here only when its version moves ([`RowValue`]).

use crate::ConnExt as _;
use crate::{Result, StoreError};
use polylogue_model::Catalog;
use rusqlite::{Connection, OptionalExtension, Transaction, TransactionBehavior, params};
use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::sync::Arc;

mod active_path;
pub(crate) mod admission;
pub(crate) mod ask;
pub(crate) mod cost;
pub(crate) mod counts;
mod duplicates;
mod lineage;
pub(crate) mod lines;
pub(crate) mod links;
mod live;
pub(crate) mod ordered;
pub(crate) mod parallel;
mod repository;
pub(crate) mod session;
pub(crate) mod span;
mod title;
mod tool_calls;
mod tool_failures;
pub(crate) mod values;

pub(crate) use active_path::{is_marker as is_path_marker, read_elsewhere as path_read_elsewhere};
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
    /// Computed from what it reads of the session, before the ordered
    /// summaries, when its cause is marked: it marks rows of the session
    /// (duplicates, the active path), which moves where the ordered
    /// summaries start, or it has a cause of its own (lineage).
    Unordered {
        compute: fn(&Connection, i64, &mut Output) -> Result<()>,
        cause: Cause,
    },
    /// An ordered summary ([`ordered`]), resumed from saved state.
    Ordered,
    /// Reads the rows the unordered summaries marked, in no order.
    AfterUnordered(fn(&Connection, i64, &mut Output) -> Result<()>),
    /// Computed from the ordered summaries and the session's records, every
    /// time the ordered summaries run.
    AfterOrdered(fn(&Connection, i64, &mut Output) -> Result<()>),
    /// The transcript lines ([`lines`]), from the last line the earliest
    /// change can reach.
    Lines,
}

/// What makes an unordered summary run, besides its version moving.
#[derive(Clone, Copy)]
enum Cause {
    /// A change from the session's first row (`summary_pending.from_order`
    /// at the start), or its stored state cleared when what it read changed
    /// ([`invalidate_marks`]).
    WholeSession,
    /// Its explicit ancestry changed (`summary_pending.lineage`).
    Lineage,
}

/// A value of one row (a message's cost, a shell call's normalized
/// command): not a session summary, since the writer writes it with its row
/// by the same function; it is computed here, for a session's rows, only
/// when its version moves.
#[derive(Clone, Copy)]
struct RowValue {
    /// Its key in `summary_state`; stable across versions.
    name: &'static str,
    version: Version,
    compute: fn(&Connection, i64, &Catalog, &mut Output) -> Result<()>,
}

/// Every row value.
const ROW_VALUES: &[RowValue] = &[tool_calls::COMMAND_NORM, cost::ROW_VALUE];

/// The name and version of every summary in [`ALL`], then of every row
/// value: the places the pass's resolved versions and a session's computed
/// derivations refer to.
fn declared() -> impl Iterator<Item = (&'static str, Version)> {
    ALL.iter()
        .map(|summary| (summary.name, summary.version))
        .chain(ROW_VALUES.iter().map(|row| (row.name, row.version)))
}

fn after_unordered(place: usize) -> bool {
    ALL.get(place)
        .is_some_and(|summary| matches!(summary.kind, Kind::AfterUnordered(_)))
}

fn name_of(place: usize) -> &'static str {
    declared().nth(place).expect("a declared place").0
}

/// Rule versions stay readable; catalog-derived rows also name the complete
/// catalog content.
#[derive(Clone, Copy)]
enum Version {
    Rules(i64),
    Catalog(i64),
}

impl Version {
    fn resolve(self, catalog: &Catalog, hash: &str) -> String {
        match self {
            Self::Rules(n) => n.to_string(),
            Self::Catalog(n) => {
                serde_json::json!(["catalog", n, catalog.version, hash]).to_string()
            }
        }
    }
}

/// Every summary, in the order its outputs are applied: the unordered ones,
/// the ordered ones as [`ordered::DECLARED`] lists them, then those that
/// follow from them.
static ALL: std::sync::LazyLock<Vec<Summary>> = std::sync::LazyLock::new(|| {
    let ordered = ordered::DECLARED.iter().map(|&(name, version)| Summary {
        name,
        version: Version::Rules(version),
        kind: Kind::Ordered,
    });
    [
        lineage::SUMMARY,
        duplicates::SUMMARY,
        active_path::SUMMARY,
        tool_failures::SUMMARY,
    ]
    .into_iter()
    .chain(ordered)
    .chain([
        session::SUMMARY,
        repository::SUMMARY,
        Summary {
            name: lines::NAME,
            version: Version::Rules(lines::VERSION),
            kind: Kind::Lines,
        },
    ])
    .collect()
});

/// What one session's summaries computed in one step: the rows the writer
/// writes for them, and only those.
#[derive(Default)]
pub(crate) struct Output {
    pub lineage: Option<polylogue_model::read::SessionLineage>,
    /// Messages whose repeat mark changes, with the message each repeats.
    pub duplicates: Vec<(i64, Option<String>)>,
    /// Messages whose place on the active path changes.
    pub active_path: Vec<(i64, Option<i64>)>,
    /// What the active path read outside the session's rows, when the path
    /// was walked.
    pub active_path_elsewhere: Option<Vec<active_path::ReadElsewhere>>,
    pub command_norm: Vec<(i64, Option<String>)>,
    pub cost: Vec<(i64, Option<i64>)>,
    pub counts: Option<counts::Value>,
    pub tool_failures: Option<Option<String>>,
    pub inputs: Option<session::Spans>,
    pub span: Option<
        Box<(
            crate::measure::time::Span,
            Vec<crate::measure::time::PartyTime>,
        )>,
    >,
    pub values: Option<values::Value>,
    pub title: Option<Option<String>>,
    pub links: Option<links::CallLinks>,
    pub live: live::LiveSummaryOutput,
    pub session: Option<Box<session::SessionSummaryFacts>>,
    pub repository: Option<(Option<String>, Option<String>)>,
    pub lines: Option<lines::Lines>,
}

pub(crate) type Versions = BTreeMap<&'static str, String>;

pub(crate) fn versions(catalog: &Catalog, hash: &str) -> Versions {
    declared()
        .map(|(name, version)| (name, version.resolve(catalog, hash)))
        .collect()
}

#[cfg(test)]
fn builtin_versions() -> Versions {
    let catalog = Catalog::builtin();
    versions(catalog, &catalog.hash())
}

/// Whether the session summary `name` of the session `pk` is current, by
/// the rule every reader uses ([`crate::session_sql::current`]).
pub(crate) fn is_current(conn: &Connection, name: &str, pk: i64) -> Result<bool> {
    Ok(conn
        .prepare_cached(&format!(
            "SELECT {} FROM session s WHERE s.pk = ?1",
            crate::session_sql::current("s", name)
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
           marked = marked + 1",
    )?
    .execute(params![session_pk, from.0, observed_at])?;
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

/// Marks row summaries stale without advancing any fold's restart key.
/// The writer records this with the due mark in the same transaction.
pub(crate) fn invalidate_marks(
    conn: &Connection,
    session_pk: i64,
    duplicates: bool,
    active_path: bool,
) -> Result<()> {
    conn.prepare_cached("DELETE FROM summary_state WHERE session_pk=?1 AND (name=?2 OR name=?3)")?
        .execute(params![
            session_pk,
            duplicates.then_some(duplicates::SUMMARY.name),
            active_path.then_some(active_path::SUMMARY.name),
        ])?;
    Ok(())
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
    run_with_catalog(index, Catalog::builtin())
}

#[cfg(test)]
pub(crate) fn run_with_catalog(index: &mut Connection, catalog: &Catalog) -> Result<u64> {
    let versions = versions(catalog, &catalog.hash());
    mark_moved_versions(index, &versions)?;
    let pass = Pass::new(catalog, &versions);
    let index: &Connection = index;
    pass.run(
        index,
        &mut |write| apply(index, &write, &versions),
        &|| false,
        true,
        &mut || Ok(()),
    )
}

/// One summary pass: the resolved declarations, and the sessions pending taken
/// a round at a time.
pub(crate) struct Pass<'a> {
    catalog: &'a Catalog,
    versions: &'a Versions,
    /// The summary thread's in-memory end states, which folds resume from.
    end_states: Option<std::sync::Arc<std::sync::Mutex<ordered::EndStates>>>,
    fold_workers: Option<parallel::FoldWorkers>,
    admission: Option<Arc<admission::Admission>>,
    work_kib: u64,
}

/// Marks every session pending when the owner's summary versions have moved.
pub(crate) fn mark_moved_versions(index: &mut Connection, current: &Versions) -> Result<()> {
    let stored: Option<String> = crate::meta_get(index, "summary_versions")?;
    let stored: BTreeMap<String, String> = match stored {
        Some(json) => serde_json::from_str(&json)?,
        None => BTreeMap::new(),
    };
    let moved: Vec<_> = current
        .iter()
        .filter_map(|(&name, version)| {
            let previous = stored.get(name).map(String::as_str);
            let version = version.as_str();
            (previous != Some(version)).then_some((name, previous, version))
        })
        .collect();
    if !moved.is_empty() {
        let started = std::time::Instant::now();
        let tx = index.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let queued = tx.execute(
            "INSERT INTO summary_pending(session_pk, from_order, observed_at)
             SELECT pk, X'FF', last_active_at FROM session WHERE true
             ON CONFLICT(session_pk) DO NOTHING",
            [],
        )?;
        // The insert reports only new marks. The whole population is pending
        // under the new rules, including already marked sessions.
        let sessions: u64 = tx.scalar("SELECT count(*) FROM session", [])?;
        crate::meta_set(&tx, "summary_versions", serde_json::to_string(current)?)?;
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
        Self::new(archive.price_catalog(), &archive.state.prices.versions)
            .with_work_kib(archive.memory_budget().summary_work_kib())
    }

    pub(crate) fn new(catalog: &'a Catalog, versions: &'a Versions) -> Self {
        Self {
            catalog,
            versions,
            end_states: None,
            fold_workers: None,
            admission: None,
            work_kib: crate::archive::MemoryBudget::default().summary_work_kib(),
        }
    }

    pub(crate) fn with_work_kib(mut self, work_kib: u64) -> Self {
        self.work_kib = work_kib;
        self
    }

    pub(crate) fn with_admission(mut self, admission: Arc<admission::Admission>) -> Self {
        self.admission = Some(admission);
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
        while let Some(mut pending) = self.next_page(read, &mut progress)? {
            while !pending.is_empty() {
                let batch = self.admit_batch(read, &mut pending, waiting, stopping)?;
                done += self.compute(read, write, batch, stopping, &mut progress.whole)?;
                between_batches()?;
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
                let pk: Option<i64> = snapshot.scalar_optional(
                    "SELECT s.pk FROM session s JOIN summary_pending d ON d.session_pk=s.pk WHERE s.id=?1",
                    [session.to_string()],
                )?;
                let Some(pk) = pk else { return Ok(false) };
                let claim = if let Some(admission) = &self.admission {
                    let Some(claim) = admission.claim(pk, &mut requests) else {
                        return Ok(true);
                    };
                    Some(claim)
                } else {
                    None
                };
                let Some(prepared) = Prepared::read(&snapshot, pk, self.work_kib)? else {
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
                   AND (waiting_since IS NULL OR waiting_since <= ?4)
                 ORDER BY at DESC, session_pk DESC LIMIT ?3",
            )?
            .query_map(
                params![
                    progress.below.0,
                    progress.below.1,
                    SESSIONS_PER_ROUND as i64,
                    progress.settled_before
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
    fn admit_batch(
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
            let snapshot = read.unchecked_transaction()?;
            let prepared = Prepared::read(&snapshot, pk, self.work_kib)?;
            drop(snapshot);
            let Some(prepared) = prepared else {
                pending.pop_front();
                continue;
            };
            if batch.kib > 0 && batch.kib + prepared.kib > self.work_kib {
                break;
            }
            let claim = if let Some(admission) = &self.admission {
                match admission.claim(pk, &mut Vec::new()) {
                    Some(claim) => Some(claim),
                    None if waiting && batch.kib > 0 => break,
                    None if waiting => {
                        admission.wait(pk);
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
        // The unordered step: summaries that mark rows or have their own causes.
        let mut taken = Vec::new();
        let mut first = Vec::new();
        // Sessions gone since they were marked: their marks are cleared.
        let mut second = Vec::new();
        for Prepared {
            pk,
            token: estimated,
            ..
        } in batch.sessions
        {
            if stopping() {
                return Err(crate::StoreError::WriterGone);
            }
            let tx = self.snapshot(read)?;
            let snapshot = tx.as_deref().unwrap_or(read);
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
                    computed: Vec::new(),
                    output: Output::default(),
                    restart: None,
                    folded: None,
                });
                continue;
            }
            let doing = crate::activity::doing_on("summarizing", session_id(snapshot, pk)?);
            let (mut stale, folds_moved, lines_moved) = self.stale(snapshot, pk, &pending)?;
            let mut output = Output::default();
            let mut computed = Vec::new();
            for &i in &stale {
                match ALL.get(i).map(|summary| summary.kind) {
                    None => (ROW_VALUES[i - ALL.len()].compute)(
                        snapshot,
                        pk,
                        self.catalog,
                        &mut output,
                    )?,
                    Some(Kind::Unordered { compute, .. }) => compute(snapshot, pk, &mut output)?,
                    Some(
                        Kind::Ordered
                        | Kind::AfterUnordered(_)
                        | Kind::AfterOrdered(_)
                        | Kind::Lines,
                    ) => continue,
                }
                computed.push(i);
            }
            // The folds and lines can depend on marks on earlier rows.
            let mut from = pending.from.clone();
            if !from.is_start() && (!output.duplicates.is_empty() || !output.active_path.is_empty())
            {
                let mut key = snapshot.prepare_cached(
                    "SELECT m.session_order, m.id, p.session_order, p.id FROM message m
                     LEFT JOIN message p ON p.id = m.parent_id AND p.session_pk = m.session_pk
                     WHERE m.pk = ?1",
                )?;
                let mut call = snapshot.prepare_cached(
                    "SELECT m.session_order, m.id
                     FROM tool_call t INDEXED BY tool_call_result
                     CROSS JOIN block b ON b.pk = t.call_block_pk
                     CROSS JOIN message m ON m.pk = b.message_pk
                     WHERE t.result_message_id = ?1 AND t.session_pk = ?2
                     ORDER BY m.session_order, m.id LIMIT 1",
                )?;
                let mut event = snapshot.prepare_cached(
                    "SELECT session_order, id
                     FROM event WHERE after_message_id = ?1 AND session_pk = ?2
                     ORDER BY session_order, id LIMIT 1",
                )?;
                let marked = output
                    .duplicates
                    .iter()
                    .map(|(pk, _)| (*pk, true))
                    .chain(output.active_path.iter().map(|(pk, _)| (*pk, false)));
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
                        // A hidden or revealed anchor changes where its events go.
                        if repeat
                            && let Some((order, id)) = event
                                .query_row(params![id, pk], |r| <(Vec<u8>, String)>::try_from(r))
                                .optional()?
                        {
                            from = from.min(Key::event(&order, &id));
                        }
                        // A call's fold reads whether its result is on the active path.
                        if let Some((order, id)) = call
                            .query_row(params![id, pk], |r| <(Vec<u8>, String)>::try_from(r))
                            .optional()?
                        {
                            from = from.min(Key::message(&order, &id));
                        }
                    }
                }
            }
            let lines_from = from.clone();
            // Fold rules and command normalization can invalidate checkpoints.
            // Layout starts where the visible rows or the transcript rules changed.
            if folds_moved || !output.command_norm.is_empty() {
                from = Key::start();
            }
            let restart = (from < pending.from).then(|| from.clone());
            drop(tx);
            drop(doing);
            // A version stamp or a lineage row is not an input to the fold.
            // Publish them with its result when there is no earlier row
            // write to make. Repricing still publishes changed prices and
            // their version together, before the fold.
            let needs_write = !output.duplicates.is_empty()
                || !output.active_path.is_empty()
                || output.active_path_elsewhere.is_some()
                || !output.command_norm.is_empty()
                || !output.cost.is_empty();
            let lineage = if needs_write {
                stale.retain(|i| !computed.contains(i));
                first.push(SessionWrite {
                    pk,
                    token,
                    computed,
                    output,
                    restart,
                    folded: None,
                });
                None
            } else {
                output.lineage
            };
            taken.push(Fold {
                pk,
                token,
                resume_at: token.summary,
                stale,
                marked: pending.from,
                from,
                lines_from,
                lines_moved,
                lineage,
                needs_write,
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
                // The fold must see exactly the unordered write it follows.
                fold.token.summary = applied.commit;
                accepted.next().expect("one answer per write")
            });
        }
        let folds = taken.into_iter();
        if let Some(workers) = &self.fold_workers
            && folds.len() > 1
        {
            workers.finish(self, read, stopping, whole, folds, &mut second)?;
        } else {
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
        }
        write_folds(write, second, batch.claims)
    }

    /// Each session is read in a pinned snapshot.
    fn snapshot<'c>(&self, read: &'c Connection) -> Result<Option<Transaction<'c>>> {
        Ok(Some(read.unchecked_transaction()?))
    }

    /// The summaries the session needs: every fold and what follows from
    /// them; those that mark rows on a complete recomputation; each one a
    /// marked cause asks for; and each one whose stored version is not its
    /// current one. Also whether a fold's version moved, which starts every
    /// fold from the first row, and whether the lines' version moved, which
    /// writes the lines from the first row.
    fn stale(
        &self,
        read: &Connection,
        pk: i64,
        pending: &SummaryPending,
    ) -> Result<(Vec<usize>, bool, bool)> {
        let mut stored = std::collections::HashMap::new();
        let mut statement =
            read.prepare_cached("SELECT name, version FROM summary_state WHERE session_pk = ?1")?;
        for row in statement.query_map([pk], |r| <(String, String)>::try_from(r))? {
            let (name, version) = row?;
            stored.insert(name, version);
        }
        let moved = |i: usize| stored.get(name_of(i)) != self.versions.get(name_of(i));
        let folds_moved = (0..ALL.len()).any(|i| matches!(ALL[i].kind, Kind::Ordered) && moved(i));
        let lines_moved = (0..ALL.len()).any(|i| matches!(ALL[i].kind, Kind::Lines) && moved(i));
        // Row values participate too. A changed normalized command can
        // invalidate an ordered checkpoint in the same upgrade as a
        // change to the per-tool failure counts.
        let mut changed = (0..ALL.len() + ROW_VALUES.len())
            .filter(|&i| moved(i))
            .peekable();
        let after_unordered_only = pending.from == Key::past_every_row()
            && !pending.lineage
            && !pending.repo_lookup
            && changed.peek().is_some()
            && changed.all(after_unordered);
        let stale = (0..ALL.len() + ROW_VALUES.len())
            .filter(|&i| {
                moved(i)
                    || match ALL.get(i).map(|summary| summary.kind) {
                        None => false,
                        Some(Kind::Unordered {
                            cause: Cause::WholeSession,
                            ..
                        }) => pending.from.is_start(),
                        Some(Kind::Unordered {
                            cause: Cause::Lineage,
                            ..
                        }) => pending.lineage,
                        Some(Kind::AfterUnordered(_)) => true,
                        Some(Kind::Ordered | Kind::AfterOrdered(_) | Kind::Lines) => {
                            !after_unordered_only
                        }
                    }
            })
            .collect();
        Ok((stale, folds_moved, lines_moved))
    }
}

/// The memory charge and the cut it covers.
struct Prepared {
    pk: i64,
    token: Token,
    kib: u64,
}

impl Prepared {
    fn read(snapshot: &Connection, pk: i64, work_kib: u64) -> Result<Option<Self>> {
        let Some((token, _)) = Token::read(snapshot, pk)? else {
            return Ok(None);
        };
        let kib = admission::estimate_kib(snapshot, pk, work_kib)?;
        Ok(Some(Self { pk, token, kib }))
    }
}

#[derive(Default)]
struct Batch {
    kib: u64,
    sessions: Vec<Prepared>,
    claims: Vec<admission::Claim>,
}

impl Batch {
    fn push(&mut self, prepared: Prepared, claim: Option<admission::Claim>) {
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
    /// The published summary the fold started from, before its own row marks.
    resume_at: Option<i64>,
    stale: Vec<usize>,
    marked: Key,
    from: Key,
    lines_from: Key,
    lines_moved: bool,
    lineage: Option<polylogue_model::read::SessionLineage>,
    needs_write: bool,
}

impl Fold {
    fn run(
        self,
        read: &Connection,
        end_states: Option<&std::sync::Mutex<ordered::EndStates>>,
    ) -> Result<Option<(SessionWrite, u64)>> {
        let tx = read.unchecked_transaction()?;
        let snapshot = &tx;
        let Self {
            pk,
            token,
            resume_at,
            stale,
            marked,
            from,
            lines_from,
            lines_moved,
            lineage,
            ..
        } = self;
        if Token::read(snapshot, pk)?.map(|(t, _)| t) != Some(token) {
            // Its rows changed since its unordered step: it stays pending.
            return Ok(None);
        }
        let id = session_id(snapshot, pk)?;
        if stale.iter().copied().all(after_unordered) {
            let mut output = Output::default();
            compute_after_unordered(snapshot, pk, &stale, &mut output)?;
            return Ok(Some((
                SessionWrite {
                    pk,
                    token,
                    computed: stale,
                    output,
                    restart: None,
                    folded: None,
                },
                0,
            )));
        }
        let doing =
            crate::activity::doing_on("folding session summaries and transcript", id.clone());
        let run = ordered::OrderedSummaryDriver {
            conn: snapshot,
            end_states,
        }
        .session_with_layout(pk, &from, Some((&lines_from, lines_moved)), resume_at)?;
        crate::writer::folded(run.read);
        drop(doing);
        let from_start = if run.after.is_start() { run.read } else { 0 };
        let mut output = run.output;
        output.lineage = lineage;
        compute_after_unordered(snapshot, pk, &stale, &mut output)?;
        for summary in ALL.iter() {
            if let Kind::AfterOrdered(compute) = summary.kind {
                compute(snapshot, pk, &mut output)?;
            }
        }
        let lines = output.lines.as_ref().expect("requested transcript layout");
        if run.read >= ordered::EVERY || lines.read >= ordered::EVERY {
            crate::log!(
                info,
                "summaries of {id}: pending from {}, folds start at {}; folds {}, {} of {} rows \
                     read; lines from line {} of {}, {} units read",
                marked.row(),
                from.row(),
                run.began,
                run.read,
                run.rows,
                lines.start,
                lines.before,
                lines.read
            );
        }
        drop(tx);
        Ok(Some((
            SessionWrite {
                pk,
                token,
                computed: stale,
                output,
                restart: None,
                folded: Some(Folded {
                    after: run.after,
                    kept: run.kept,
                    end: run.end,
                }),
            },
            from_start,
        )))
    }
}

fn compute_after_unordered(
    conn: &Connection,
    pk: i64,
    stale: &[usize],
    output: &mut Output,
) -> Result<()> {
    for &i in stale {
        if let Some(Kind::AfterUnordered(compute)) = ALL.get(i).map(|summary| summary.kind) {
            compute(conn, pk, output)?;
        }
    }
    Ok(())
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
    claims: Vec<admission::Claim>,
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
    repo_lookup: bool,
}

/// What a session's summaries were computed from: the change counter of
/// its own rows (`session.changed`; `None` once the session is gone) and the
/// count of markings of it (`summary_pending.marked`), which moves with
/// every cause. The last summary commit distinguishes a new pending mark
/// from an earlier one and fences overlapping unordered writes.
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
                "SELECT marked, from_order, lineage, repo_lookup FROM summary_pending WHERE session_pk = ?1",
            )?
            .query_row([pk], |r| {
                Ok((
                    r.get(0)?,
                    SummaryPending {
                        from: Key(r.get(1)?),
                        lineage: r.get(2)?,
                        repo_lookup: r.get(3)?,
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
    pub(crate) claims: Vec<admission::Claim>,
    /// The round's last step: an applied session's mark is cleared.
    finish: bool,
}

impl Write {
    pub(crate) fn is_waited_for(&self) -> bool {
        self.claims.iter().any(admission::Claim::is_waited_for)
    }

    /// The fold reads this step's marks from a separate connection.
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
    /// The summaries and row values computed, as places in [`declared`].
    computed: Vec<usize>,
    output: Output,
    /// An earlier row reached by the unordered step's marks.
    restart: Option<Key>,
    /// Where the folds started and the states they kept, when they ran.
    folded: Option<Folded>,
}

struct Folded {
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
    let tx = crate::unit::Unit::begin(index)?;
    let applied = apply_in(&tx, write, versions)?;
    tx.commit()?;
    Ok(applied)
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
                if !accepted {
                    return None;
                }
                Some((session.pk, session.folded?.end?))
            })
            .collect();
        let commit = self.commit?;
        if states.is_empty() {
            return None;
        }
        Some(move |cache: &mut ordered::EndStates| {
            for (pk, candidate) in states {
                cache.publish(pk, candidate, commit);
            }
        })
    }
}

fn apply_in(tx: &Connection, write: &Write, versions: &Versions) -> Result<Applied> {
    let mut applied = Vec::with_capacity(write.sessions.len());
    let mut commit = None;
    let mut state = tx.prepare_cached(
        "INSERT INTO summary_state(name, session_pk, version) VALUES (?1, ?2, ?3)
         ON CONFLICT(name, session_pk) DO UPDATE SET version = excluded.version",
    )?;
    for session in &write.sessions {
        if Token::read(tx, session.pk)?.map(|(token, _)| token) != Some(session.token)
            || !session
                .output
                .active_path_elsewhere
                .as_deref()
                .map_or(Ok(true), |read| active_path::still_as_read(tx, read))?
        {
            applied.push(false);
            continue;
        }
        let counter = match commit {
            Some(counter) => counter,
            None => *commit.insert(crate::archive::bump_counter(tx)?),
        };
        apply_output(tx, session.pk, &session.output, counter)?;
        if let Some(restart) = &session.restart {
            // A retry still has to reach these rows once their marks are stored.
            tx.prepare_cached(
                "UPDATE summary_pending SET from_order = min(from_order, ?2) WHERE session_pk = ?1",
            )?
            .execute(params![session.pk, restart.0])?;
        }
        if let Some(folded) = &session.folded {
            live::apply(tx, session.pk, &folded.after, &session.output.live, counter)?;
            if let Some(found) = &session.output.links {
                links::apply(tx, session.pk, &folded.after, found)?;
            }
            ordered::keep(tx, session.pk, &folded.after, &folded.kept)?;
        }
        for &i in &session.computed {
            state.execute(params![name_of(i), session.pk, versions[name_of(i)]])?;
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
        }
        applied.push(true);
    }
    Ok(Applied {
        commit,
        accepted: applied,
    })
}

/// Writes one session's outputs.
fn apply_output(tx: &Connection, pk: i64, output: &Output, counter: i64) -> Result<()> {
    if let Some(value) = &output.lineage {
        lineage::apply(tx, pk, value)?;
    }
    duplicates::apply(tx, &output.duplicates)?;
    active_path::apply(
        tx,
        pk,
        &output.active_path,
        output.active_path_elsewhere.as_deref(),
    )?;
    tool_calls::apply_command_norm(tx, &output.command_norm)?;
    cost::apply(tx, &output.cost)?;
    if let Some(value) = &output.counts {
        counts::apply(tx, pk, value)?;
    }
    if let Some(value) = &output.tool_failures {
        tool_failures::apply(tx, pk, value.as_deref())?;
    }
    if let Some(span) = &output.span {
        crate::measure::time::write(tx, pk, &span.0, &span.1)?;
    }
    if let Some(value) = &output.values {
        values::apply(tx, pk, value, counter)?;
    }
    if let Some(title) = &output.title {
        title::apply(tx, pk, title.as_deref())?;
    }
    if let Some(facts) = &output.session {
        session::apply(tx, pk, facts)?;
    }
    if let Some((repo, root)) = &output.repository {
        repository::apply(tx, pk, repo, root)?;
    }
    if let Some(lines) = &output.lines {
        lines::apply(tx, pk, lines)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
