//! The repository comparison depends on every member of each rolling
//! window. One pool (one price catalog) keeps the last comparison. Share
//! its winners only after checking every input against the pinned read.

use super::limit::ReadLimit;
use super::{scope::ReadScopeToken, snapshot_cache::SnapshotCache};
use crate::{ConnExt as _, Result, cancellation::check_current, places, session_sql};
use polylogue_model::LockExt as _;
use rusqlite::Connection;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Condvar, Mutex};

#[derive(Default)]
pub(crate) struct Cache {
    inputs: SnapshotCache<Arc<Inputs>>,
    gate: Arc<Gate>,
}

#[derive(Default)]
struct Gate {
    computing: Mutex<bool>,
    ready: Condvar,
}

struct Computing<'a>(&'a Gate);
impl Drop for Computing<'_> {
    fn drop(&mut self) {
        *self.0.computing.locked() = false;
        self.0.ready.notify_one();
    }
}

struct Inputs {
    winners: Option<Arc<HashSet<i64>>>,
    commit: i64,
    places: Option<String>,
    sessions: HashMap<i64, Member>,
    pending: HashMap<i64, Pending>,
    remaining: Vec<i64>,
    checkouts: Arc<places::attribution::Checkouts>,
}

#[derive(PartialEq, Eq)]
struct Pending {
    rows_unchanged: bool,
    uses_start: bool,
}

#[derive(Clone)]
struct Member {
    repositories: Arc<[String]>,
    at: i64,
    cost: Option<i64>,
    wall: Option<i64>,
}

impl Cache {
    // A cold comparison can visit every session. Do not have a second
    // reader repeat that work or allocate a second population in parallel.
    fn acquire(&self, scope: &ReadScopeToken) -> Result<Computing<'_>> {
        let gate = &self.gate;
        {
            let mut busy = gate.computing.locked();
            if !*busy {
                *busy = true;
                return Ok(Computing(gate));
            }
        }
        let wake: Arc<super::scope::ResetWake> = {
            let gate = Arc::clone(gate);
            Arc::new(move || {
                let _guard: std::sync::MutexGuard<'_, bool> = gate.computing.locked();
                gate.ready.notify_all();
            })
        };
        scope.on_reset(&wake);
        let limit = ReadLimit::current();
        let _stop: Option<crate::cancellation::CancellationWake> =
            crate::cancellation::thread_stop().map(|stop| {
                stop.on_cancel({
                    let wake = Arc::clone(&wake);
                    move || wake()
                })
            });
        let _cancel: Option<crate::cancellation::CancellationWake> = limit.as_ref().map(|limit| {
            limit.cancellation.on_cancel({
                let wake = Arc::clone(&wake);
                move || wake()
            })
        });
        let mut busy = gate.computing.locked();
        while *busy {
            scope.check()?;
            check_current()?;
            busy = match limit.as_ref().and_then(ReadLimit::remaining) {
                Some(left) => polylogue_model::unpoisoned(gate.ready.wait_timeout(busy, left)).0,
                None => polylogue_model::unpoisoned(gate.ready.wait(busy)),
            };
        }
        *busy = true;
        Ok(Computing(gate))
    }

    pub(crate) fn compare(
        &self,
        conn: &Connection,
        scope: &ReadScopeToken,
    ) -> Result<Arc<HashSet<i64>>> {
        let _turn =
            ReadLimit::during_stage("waiting for repository comparison", || self.acquire(scope))?;
        scope.check()?;
        check_current()?;
        let instance: String =
            conn.scalar("SELECT value FROM main.meta WHERE key='index_instance'", [])?;
        let commit: i64 = conn.scalar(
            "SELECT coalesce((SELECT cast(value AS INTEGER) FROM main.meta WHERE key='commit_number'),0)",
            [],
        )?;
        let places = crate::meta_get(conn, places::REVISION)?;
        let mut previous = self.inputs.with(scope, &instance, |held| {
            held.filter(|old| old.commit <= commit && old.places == places)
                .map(|old| Arc::clone(old))
        });
        // A deletion names the vanished ID, not its former integer key.
        // Fall back to the full population in that case, as for a changed
        // checkout history, which can reattribute any directory.
        if let Some(old) = &previous
            && conn.exists(
                "SELECT EXISTS(SELECT 1 FROM vanished_session WHERE commit_number>?1)",
                [old.commit],
            )?
        {
            previous = None;
        }
        // A rejected fold can still save partial work spans without
        // advancing the session commit. Only the existence of a start
        // span affects attribution. Accepted folds (including duplicate
        // marks) advance summary_commit_number, row edits commit_number.
        let mut pending = HashMap::new();
        let mut statement = conn.prepare_cached(&format!(
            "SELECT dd.session_pk, {}, EXISTS(
                SELECT 1 FROM work_span w WHERE w.session_pk=dd.session_pk AND w.basis='start')
             FROM summary_pending dd",
            session_sql::ROWS_UNCHANGED
        ))?;
        let mut rows = statement.query([])?;
        while let Some(row) = rows.next()? {
            pending.insert(
                row.get(0)?,
                Pending {
                    rows_unchanged: row.get(1)?,
                    uses_start: row.get(2)?,
                },
            );
        }
        let (sessions, checkouts, mut remaining) = if let Some(old) = previous {
            let mut keys = old.remaining.clone();
            for (pk, state) in &pending {
                if old.pending.get(pk) != Some(state) {
                    keys.push(*pk);
                }
            }
            keys.extend(old.pending.keys().filter(|pk| !pending.contains_key(pk)));
            let mut changed = conn.prepare_cached(
                "SELECT pk FROM session WHERE commit_number>?1
                 UNION ALL SELECT pk FROM session WHERE summary_commit_number>?1",
            )?;
            for pk in changed.query_map([old.commit], |row| row.get::<_, i64>(0))? {
                keys.push(pk?);
            }
            if keys.is_empty()
                && let Some(found) = &old.winners
            {
                return Ok(Arc::clone(found));
            }
            (old.sessions.clone(), Arc::clone(&old.checkouts), keys)
        } else {
            let mut active =
                conn.prepare_cached("SELECT pk FROM session WHERE last_active_at IS NOT NULL")?;
            let keys = active
                .query_map([], |row| row.get(0))?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            (
                HashMap::new(),
                Arc::new(places::attribution::Checkouts::read(conn)?),
                keys,
            )
        };
        remaining.sort_unstable_by(|a, b| b.cmp(a));
        remaining.dedup();
        let mut inputs = Inputs {
            winners: None,
            commit,
            places,
            sessions,
            pending,
            remaining,
            checkouts,
        };
        // A deadline may interrupt even the first comparison. Keep only
        // complete per-session inputs. Never rank an incomplete population.
        let result = inputs.refresh(conn).and_then(|()| {
            ReadLimit::during_stage("ranking repository peers", || winners(&inputs.sessions))
                .map(Arc::new)
        });
        inputs.winners = result.as_ref().ok().cloned();
        scope.check()?;
        let inputs = Arc::new(inputs);
        self.inputs
            .store(scope.clone(), instance, Arc::clone(&inputs), |old| {
                old.commit > commit
                    || (old.commit == commit && old.remaining.len() < inputs.remaining.len())
            });
        result
    }
}

impl Inputs {
    fn refresh(&mut self, conn: &Connection) -> Result<()> {
        let sql = format!(
            "SELECT o.last_active_at, {}, {} FROM session o
             WHERE o.pk=?1 AND o.last_active_at IS NOT NULL",
            session_sql::own_cost("o"),
            session_sql::span("o", "wall_ms")
        );
        let mut figures = conn.prepare_cached(&sql)?;
        while !self.remaining.is_empty() {
            // Bound the membership work lost to interruption. Price in
            // session order, retiring a key only after its whole read.
            let start = self.remaining.len().saturating_sub(256);
            let mut repositories = ReadLimit::during_stage("attributing repository work", || {
                places::attribution::worked_repositories(
                    conn,
                    &self.checkouts,
                    &self.remaining[start..],
                )
            })?;
            ReadLimit::during_stage("pricing repository peers", || -> Result<()> {
                while self.remaining.len() > start {
                    let pk = self.remaining[self.remaining.len() - 1];
                    self.sessions.remove(&pk);
                    if let Some(repositories) = repositories.remove(&pk) {
                        let mut rows = figures.query([pk])?;
                        if let Some(row) = rows.next()? {
                            self.sessions.insert(
                                pk,
                                Member {
                                    repositories: repositories.into(),
                                    at: row.get(0)?,
                                    cost: row.get(1)?,
                                    wall: row.get(2)?,
                                },
                            );
                        }
                    }
                    self.remaining.pop();
                }
                Ok(())
            })?;
        }
        Ok(())
    }
}

/// A session in several repositories qualifies in any of them. At one
/// instant all members see the same preceding window, including its left
/// endpoint and excluding every tie at its right endpoint.
fn winners(sessions: &HashMap<i64, Member>) -> Result<HashSet<i64>> {
    let mut groups = HashMap::<&str, Vec<(i64, &Member)>>::new();
    for (&pk, member) in sessions {
        for repository in member.repositories.iter() {
            groups.entry(repository).or_default().push((pk, member));
        }
    }
    let mut found = HashSet::new();
    for rows in groups.values_mut() {
        check_current()?;
        rows.sort_unstable_by_key(|(_, member)| member.at);
        let mut cost = Window::default();
        let mut wall = Window::default();
        let (mut start, mut end) = (0, 0);
        for (index, &(pk, member)) in rows.iter().enumerate() {
            if index.is_multiple_of(1024) {
                check_current()?;
            }
            while end < index && rows[end].1.at < member.at {
                cost.add(rows[end].1.cost);
                wall.add(rows[end].1.wall);
                end += 1;
            }
            let since = member.at.saturating_sub(30 * 86_400_000);
            while start < end && rows[start].1.at < since {
                cost.remove(rows[start].1.cost);
                wall.remove(rows[start].1.wall);
                start += 1;
            }
            if cost.outlier(member.cost) || wall.outlier(member.wall) {
                found.insert(pk);
            }
        }
    }
    Ok(found)
}

#[derive(Default)]
struct Window {
    // The lower half holds the extra value when the population is odd.
    lower: Half,
    upper: Half,
}

#[derive(Default)]
struct Half {
    counts: std::collections::BTreeMap<i64, usize>,
    len: usize,
}

impl Half {
    fn add(&mut self, value: i64) {
        *self.counts.entry(value).or_default() += 1;
        self.len += 1;
    }

    fn remove(&mut self, value: i64) {
        let count = self
            .counts
            .get_mut(&value)
            .expect("value entered this half");
        *count -= 1;
        if *count == 0 {
            self.counts.remove(&value);
        }
        self.len -= 1;
    }

    fn last(&self) -> Option<i64> {
        self.counts.keys().next_back().copied()
    }

    fn first(&self) -> i64 {
        *self.counts.keys().next().expect("nonempty upper half")
    }
}

impl Window {
    fn half(&mut self, value: i64) -> &mut Half {
        if self.lower.last().is_none_or(|last| value <= last) {
            &mut self.lower
        } else {
            &mut self.upper
        }
    }

    fn balance(&mut self) {
        if self.lower.len > self.upper.len + 1 {
            let value = self.lower.last().expect("nonempty lower half");
            self.lower.remove(value);
            self.upper.add(value);
        } else if self.lower.len < self.upper.len {
            let value = self.upper.first();
            self.upper.remove(value);
            self.lower.add(value);
        }
    }

    fn add(&mut self, value: Option<i64>) {
        if let Some(value) = value {
            self.half(value).add(value);
            self.balance();
        }
    }

    fn remove(&mut self, value: Option<i64>) {
        if let Some(value) = value {
            self.half(value).remove(value);
            self.balance();
        }
    }

    fn median(&self) -> Option<f64> {
        let lower = self.lower.last()?;
        let upper = if self.lower.len == self.upper.len {
            self.upper.first()
        } else {
            lower
        };
        Some((i128::from(lower) + i128::from(upper)) as f64 / 2.0)
    }

    fn outlier(&self, value: Option<i64>) -> bool {
        value
            .zip(self.median())
            .is_some_and(|(value, median)| median > 0.0 && value as f64 >= 3.0 * median)
    }
}

#[cfg(test)]
mod tests;
