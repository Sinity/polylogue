//! Message and tool-call totals follow the same session change feed as the
//! scope index. Hidden notes are read separately from the pinned snapshot.

use super::{Reader, scope::ReadScopeToken};
use crate::{ConnExt as _, Result, StoreError};
use polylogue_model::{ChangePosition, LockExt as _};
use rusqlite::Connection;
use std::collections::{BTreeSet, HashMap};
use std::sync::LazyLock;

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Counts(u64, u64, u64);

pub(super) struct CachedTotals {
    scope: ReadScopeToken,
    position: ChangePosition,
    rows: HashMap<String, Counts>,
    all: Counts,
    roots: BTreeSet<String>,
}

impl CachedTotals {
    fn same_index(&self, scope: &ReadScopeToken, position: &ChangePosition) -> bool {
        self.scope.same(scope) && self.position.index_instance == position.index_instance
    }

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
        let scope = self.scope_token();
        let held = self.pool.activity_counts.locked();
        Ok(held
            .as_ref()
            .filter(|held| {
                held.same_index(&scope, &position) && held.position.index == position.index
            })
            .map(|held| held.roots.iter().cloned().collect()))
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
        let after = {
            let held = cache.locked();
            match held
                .as_ref()
                .filter(|held| held.same_index(&scope, &position))
            {
                Some(held) if held.position.index == position.index => return Ok(held.all),
                Some(held) if held.position.index > position.index => {
                    drop(held);
                    return recount(conn);
                }
                Some(held) => Some(held.position.index),
                None => None,
            }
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
                scope: scope.clone(),
                position: position.clone(),
                rows: HashMap::with_capacity(updates.len()),
                all: Counts::default(),
                roots: BTreeSet::new(),
            };
            for (id, counts, root) in updates {
                candidate.replace(id, counts, root);
            }
            let mut held = cache.locked();
            self.check()?;
            if !held.as_ref().is_some_and(|held| {
                held.same_index(&scope, &position) && held.position.index >= position.index
            }) {
                let all = candidate.all;
                *held = Some(candidate);
                return Ok(all);
            }
            return Ok(candidate.all);
        }
        let mut held = cache.locked();
        let Some(current) = held
            .as_mut()
            .filter(|held| held.same_index(&scope, &position))
        else {
            drop(held);
            return recount(conn);
        };
        if current.position.index == position.index {
            return Ok(current.all);
        }
        if Some(current.position.index) != after {
            // A concurrent reader advanced the cache. Its totals may name
            // different rows than this pinned reader.
            drop(held);
            return recount(conn);
        }
        self.check()?;
        for (id, counts, root) in updates {
            current.replace(id, counts, root);
        }
        current.position = position;
        Ok(current.all)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::writer::{WriterArchive, bash, prose, sid};
    use polylogue_model::{IdKind, MessageRow, Output, Session, SessionKind};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn exercise(sessions: u32) -> usize {
        let mut archive = WriterArchive::new();
        let now = 24 * 60 * 60_000;
        let mut output = Output::default();
        for n in 0..sessions {
            let id = format!("status-{n}");
            output
                .sessions
                .push(Session::new(sid(&id), SessionKind::Main));
            let message = prose(&id, 0, 1000, "stored prompt").pop().unwrap();
            output.messages.push(MessageRow {
                response: None,
                page_text: false,
                id_kind: IdKind::Native,
                offset: u64::from(n),
                end: u64::from(n) + 1,
                message,
            });
        }
        archive.write_output(
            "status-input",
            "claude-code",
            "/p/status",
            output,
            u64::from(sessions),
        );
        archive.writer.derive().unwrap();
        let pool = crate::ReadPool::open(&archive.archive).unwrap();
        let old = pool.reader().unwrap();
        let cold = old.running_candidates(now).unwrap().at(now);
        assert_eq!(
            old.visible_activity_counts().unwrap(),
            (sessions.into(), 0, sessions.into())
        );
        assert_eq!(old.running_candidates(now).unwrap().at(now), cold);

        // Use a new input for this session, as a separately observed `.jsonl` would.
        archive.write("status-0", bash("status-0", 1, now, "true", true, ""));
        let new = pool.reader().unwrap();
        let conn = new.conn().unwrap();
        let ticks = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&ticks);
        conn.progress_handler(
            1,
            Some(move || {
                observed.fetch_add(1, Ordering::Relaxed);
                false
            }),
        )
        .unwrap();
        let totals = new.visible_activity_counts().unwrap();
        let running = new.running_candidates(now).unwrap().at(now);
        conn.progress_handler(0, None::<fn() -> bool>).unwrap();
        let all = recount(conn).unwrap();
        assert_eq!(totals, (all.0, all.1, all.2));
        assert_eq!(totals, (u64::from(sessions) + 2, 1, sessions.into()));
        assert_eq!(running.len(), 1);
        assert_eq!(
            old.visible_activity_counts().unwrap(),
            (sessions.into(), 0, sessions.into())
        );
        ticks.load(Ordering::Relaxed)
    }

    #[test]
    fn hot_status_totals_and_recent_activity_follow_changed_sessions() {
        let small = exercise(12);
        let large = exercise(1_200);
        assert!(
            large <= small + 100,
            "SQLite steps: small {small}, large {large}"
        );
    }
}
