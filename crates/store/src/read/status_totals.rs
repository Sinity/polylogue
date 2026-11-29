//! Message and tool-call totals follow the same session change feed as the
//! scope index. Hidden notes are read separately from the pinned snapshot.

use super::Reader;
use crate::{Result, StoreError};
use rusqlite::Connection;
use std::collections::{BTreeSet, HashMap};
use std::sync::LazyLock;

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Counts(u64, u64, u64);

/// Every session's totals at the index write counter `index`.
pub(super) struct CachedTotals {
    index: i64,
    rows: HashMap<String, Counts>,
    all: Counts,
    roots: BTreeSet<String>,
}

impl CachedTotals {
    fn replace(&mut self, id: String, new: Counts, running_root: bool) {
        if running_root {
            self.roots.insert(id.clone());
        } else {
            self.roots.remove(&id);
        }
        let old = self.rows.remove(&id).unwrap_or_default();
        self.all = Counts(
            self.all.0 - old.0 + new.0,
            self.all.1 - old.1 + new.1,
            self.all.2 - old.2 + new.2,
        );
        if new != Counts::default() {
            self.rows.insert(id, new);
        }
    }
}

fn recount(conn: &Connection) -> Result<Counts> {
    Ok(conn
        .prepare_cached("SELECT coalesce(sum(message_count),0),coalesce(sum(tool_call_count),0),coalesce(sum(has_transcript),0) FROM main.session")?
        .query_row([], |row| Ok(Counts(row.get(0)?, row.get(1)?, row.get(2)?)))?)
}

impl Reader<'_> {
    /// Open roots at the exact snapshot whose totals the status read warmed.
    pub(crate) fn status_roots(&self) -> Result<Option<Vec<String>>> {
        let position = self.change_position()?;
        Ok(self
            .pool
            .activity_counts
            .with(&self.scope_token(), &position.index_instance, |held| {
                held.filter(|held| held.index == position.index)
                    .map(|held| held.roots.iter().cloned().collect())
            }))
    }

    pub(super) fn visible_activity_counts(&self) -> Result<(u64, u64, u64)> {
        let conn = self.conn()?;
        let all = self.activity_counts(conn)?;
        static HIDDEN: LazyLock<String> = LazyLock::new(|| {
            let hidden = crate::query::fields::hidden_session_ids();
            format!(
                "WITH hidden(id) AS ({hidden})
                 SELECT coalesce(sum(message_count),0),coalesce(sum(tool_call_count),0)
                 FROM (SELECT DISTINCT id FROM hidden) h
                 CROSS JOIN main.session s ON s.id=h.id"
            )
        });
        let hidden = conn
            .prepare_cached(&HIDDEN)?
            .query_row([], |row| <(u64, u64)>::try_from(row))?;
        let difference = |all: u64, hidden: u64| {
            all.checked_sub(hidden)
                .ok_or_else(|| StoreError::internal("hidden activity exceeds all activity"))
        };
        self.check()?;
        Ok((
            difference(all.0, hidden.0)?,
            difference(all.1, hidden.1)?,
            all.2,
        ))
    }

    fn activity_counts(&self, conn: &Connection) -> Result<Counts> {
        if self.pool.reads_build() {
            return recount(conn);
        }
        let position = self.change_position()?;
        let scope = self.scope_token();
        let cache = &self.pool.activity_counts;
        let after = match cache.with(&scope, &position.index_instance, |held| {
            held.map(|held| (held.index, held.all))
        }) {
            Some((index, all)) if index == position.index => return Ok(all),
            Some((index, _)) if index > position.index => return recount(conn),
            Some((index, _)) => Some(index),
            None => None,
        };
        let mut statement;
        let mut rows = if let Some(after) = after {
            static DELTA: LazyLock<String> = LazyLock::new(|| {
                format!(
                "WITH changed(id) AS (
                  SELECT id FROM main.session INDEXED BY session_changed WHERE changed > ?1
                  UNION ALL SELECT id FROM main.session INDEXED BY session_summary_changed WHERE summary_changed > ?1
                  UNION ALL SELECT id FROM main.session INDEXED BY session_live_changed WHERE live_changed > ?1
                  UNION ALL SELECT session_id FROM main.removed_session INDEXED BY removed_session_changed WHERE changed > ?1
                ) SELECT c.id,coalesce(s.message_count,0),coalesce(s.tool_call_count,0),coalesce(s.has_transcript,0),{}
                  FROM (SELECT DISTINCT id FROM changed) c LEFT JOIN main.session s ON s.id=c.id", crate::session_sql::live_root("s"),
            )
            });
            statement = conn.prepare_cached(&DELTA)?;
            statement.query([after])?
        } else {
            static ALL: LazyLock<String> = LazyLock::new(|| {
                format!(
                    "SELECT id,message_count,tool_call_count,has_transcript,{} FROM main.session s",
                    crate::session_sql::live_root("s"),
                )
            });
            statement = conn.prepare_cached(&ALL)?;
            statement.query([])?
        };
        let mut updates = Vec::new();
        while let Some(row) = rows.next()? {
            updates.push((
                row.get(0)?,
                Counts(row.get(1)?, row.get(2)?, row.get(3)?),
                row.get(4)?,
            ));
        }
        self.check()?;
        if after.is_none() {
            let mut candidate = CachedTotals {
                index: position.index,
                rows: HashMap::with_capacity(updates.len()),
                all: Counts::default(),
                roots: BTreeSet::new(),
            };
            for (id, counts, root) in updates {
                candidate.replace(id, counts, root);
            }
            self.check()?;
            let all = candidate.all;
            let index = position.index;
            cache.store(scope, position.index_instance, candidate, |held| {
                held.index >= index
            });
            return Ok(all);
        }
        let advanced = cache.with(&scope, &position.index_instance, |held| {
            let current = held?;
            if current.index == position.index {
                return Some(Ok(current.all));
            }
            if Some(current.index) != after {
                // A concurrent reader advanced the cache. Its totals may name
                // different rows than this pinned reader.
                return None;
            }
            if let Err(error) = self.check() {
                return Some(Err(error));
            }
            for (id, counts, root) in updates {
                current.replace(id, counts, root);
            }
            current.index = position.index;
            Some(Ok(current.all))
        });
        match advanced {
            Some(counts) => counts,
            None => recount(conn),
        }
    }
}

#[cfg(test)]
mod tests;
