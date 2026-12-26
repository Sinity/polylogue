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
        let changed = if let Some(old) = &previous {
            // Pending rows can have partial work spans and price their
            // messages directly. Keep reading them until publication
            // advances summary_commit_number, even without a new message.
            Some(
                conn.prepare_cached(
                    "SELECT pk FROM session WHERE commit_number>?1
                     UNION SELECT pk FROM session WHERE summary_commit_number>?1
                     UNION SELECT session_pk FROM summary_pending",
                )?
                .query_map([old.commit], |row| row.get::<_, i64>(0))?
                .collect::<rusqlite::Result<Vec<_>>>()?,
            )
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
            crate::measure::cost_of("o.pk"),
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
struct Window(Vec<i64>);

impl Window {
    fn add(&mut self, value: Option<i64>) {
        if let Some(value) = value {
            self.0
                .insert(self.0.partition_point(|other| *other < value), value);
        }
    }

    fn remove(&mut self, value: Option<i64>) {
        if let Some(value) = value {
            let at = self
                .0
                .binary_search(&value)
                .expect("value entered this window");
            self.0.remove(at);
        }
    }

    fn outlier(&self, value: Option<i64>) -> bool {
        let n = self.0.len();
        let (Some(value), Some(&upper)) = (value, self.0.get(n / 2)) else {
            return false;
        };
        let lower = self.0[(n - 1) / 2];
        let median = (i128::from(lower) + i128::from(upper)) as f64 / 2.0;
        median > 0.0 && value as f64 >= 3.0 * median
    }
}
