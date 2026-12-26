//! The repository comparison depends on every member of each rolling
//! window. Reuse only its inputs, in one pool (one price catalog). The
//! winners belong to one read and never follow a connection to another.

use super::{scope::ReadScopeToken, snapshot_cache::SnapshotCache};
use crate::{ConnExt as _, Result, cancellation::check_current, places, session_sql};
use rusqlite::Connection;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

#[derive(Default)]
pub(crate) struct Cache(SnapshotCache<Arc<Inputs>>);

struct Inputs {
    commit: i64,
    places: Option<String>,
    sessions: HashMap<i64, Member>,
    replay: HashSet<i64>,
}

#[derive(Clone)]
struct Member {
    repositories: Arc<[String]>,
    at: i64,
    cost: Option<i64>,
    wall: Option<i64>,
}

impl Cache {
    pub(crate) fn compare(
        &self,
        conn: &Connection,
        scope: &ReadScopeToken,
    ) -> Result<HashSet<i64>> {
        let instance: String =
            conn.scalar("SELECT value FROM main.meta WHERE key='index_instance'", [])?;
        let commit: i64 = conn.scalar(
            "SELECT coalesce((SELECT cast(value AS INTEGER) FROM main.meta WHERE key='commit_number'),0)",
            [],
        )?;
        let places = crate::meta_get(conn, places::REVISION)?;
        let mut previous = self.0.with(scope, &instance, |held| {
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
        // A replay of unchanged rows withholds the wall time. Refresh on
        // entry and exit, even if the mark itself did not advance a commit.
        // Other pending sessions can gain partial work spans between reads.
        let mut replay = HashSet::new();
        let mut changed = Vec::new();
        let mut pending = conn.prepare_cached(&format!(
            "SELECT dd.session_pk, {} FROM summary_pending dd",
            session_sql::VERSION_ONLY
        ))?;
        let mut rows = pending.query([])?;
        while let Some(row) = rows.next()? {
            let pk = row.get(0)?;
            if row.get::<_, bool>(1)? {
                replay.insert(pk);
            } else {
                changed.push(pk);
            }
        }
        let changed = if let Some(old) = &previous {
            changed.extend(replay.symmetric_difference(&old.replay).copied());
            let mut statement = conn.prepare_cached(
                "SELECT pk FROM session WHERE commit_number>?1
                 UNION ALL SELECT pk FROM session WHERE summary_commit_number>?1",
            )?;
            for pk in statement.query_map([old.commit], |row| row.get::<_, i64>(0))? {
                changed.push(pk?);
            }
            changed.sort_unstable();
            changed.dedup();
            Some(changed)
        } else {
            None
        };
        if let Some(old) = &previous
            && changed.as_deref() == Some(&[])
        {
            return winners(&old.sessions);
        }
        let mut sessions = previous.map(|old| old.sessions.clone()).unwrap_or_default();
        if let Some(keys) = &changed {
            for pk in keys {
                sessions.remove(pk);
            }
        }
        let repositories = places::attribution::worked_repositories(conn, changed.as_deref())?;
        let sql = format!(
            "SELECT o.last_active_at, {}, {} FROM session o
             WHERE o.pk=?1 AND o.last_active_at IS NOT NULL",
            session_sql::own_cost("o"),
            session_sql::span("o", "wall_ms")
        );
        let mut figures = conn.prepare_cached(&sql)?;
        for (pk, repositories) in repositories {
            let mut rows = figures.query([pk])?;
            if let Some(row) = rows.next()? {
                sessions.insert(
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
        let found = winners(&sessions)?;
        scope.check()?;
        self.0.store(
            scope.clone(),
            instance,
            Arc::new(Inputs {
                commit,
                places,
                sessions,
                replay,
            }),
            |old| old.commit > commit,
        );
        Ok(found)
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
