//! Message and tool-call totals follow the same session change feed as the
//! map of sessions by directory. Hidden notes are read separately from the pinned snapshot.

use super::Reader;
use crate::{Result, StoreError};
use rusqlite::Connection;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::LazyLock;

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Counts(u64, u64, u64);

/// A transcript's contribution to the per-origin count and newest activity.
/// Sessions may have equal times, or no recorded time.
struct Transcript {
    origin: String,
    active: Option<i64>,
    pk: i64,
}

/// Every session's totals at the index commit number `index`.
pub(super) struct SessionTotalsAt {
    index: i64,
    rows: HashMap<String, (Counts, Option<Transcript>)>,
    by_origin: BTreeMap<String, BTreeSet<(Option<i64>, i64)>>,
    all: Counts,
    roots: BTreeSet<String>,
}

impl SessionTotalsAt {
    fn replace(
        &mut self,
        id: String,
        new: Counts,
        running_root: bool,
        transcript: Option<Transcript>,
    ) {
        if running_root {
            self.roots.insert(id.clone());
        } else {
            self.roots.remove(&id);
        }
        let (old, previous) = self.rows.remove(&id).unwrap_or_default();
        if let Some(previous) = previous
            && let Some(sessions) = self.by_origin.get_mut(&previous.origin)
        {
            sessions.remove(&(previous.active, previous.pk));
            if sessions.is_empty() {
                self.by_origin.remove(&previous.origin);
            }
        }
        self.all = Counts(
            self.all.0 - old.0 + new.0,
            self.all.1 - old.1 + new.1,
            self.all.2 - old.2 + new.2,
        );
        if new != Counts::default() {
            if let Some(row) = &transcript {
                self.by_origin
                    .entry(row.origin.clone())
                    .or_default()
                    .insert((row.active, row.pk));
            }
            self.rows.insert(id, (new, transcript));
        }
    }

    fn origins(&self) -> Vec<OriginSessions> {
        self.by_origin
            .iter()
            .map(|(origin, sessions)| OriginSessions {
                origin: origin.clone(),
                sessions: sessions.len() as u64,
                newest_active: sessions
                    .last()
                    .and_then(|(at, _)| *at)
                    .and_then(polylogue_model::Timestamp::from_unix_ms),
            })
            .collect()
    }
}

fn recount(conn: &Connection) -> Result<Counts> {
    Ok(conn
        .prepare_cached("SELECT coalesce(sum(message_count),0),coalesce(sum(tool_call_count),0),coalesce(sum(has_transcript),0) FROM main.session")?
        .query_row([], |row| Ok(Counts(row.get(0)?, row.get(1)?, row.get(2)?)))?)
}

impl Reader<'_> {
    /// Open roots follow the same changed sessions as the totals. Either
    /// the live worker or status may be first to observe a commit.
    pub(crate) fn status_roots(&self) -> Result<Option<Vec<String>>> {
        let position = self.read_position()?;
        if self.refresh_activity(self.conn()?, &position)?.is_none() {
            return Ok(None);
        }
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
        let all = match self.refresh_activity(conn, &self.read_position()?)? {
            Some(counts) => counts,
            None => recount(conn)?,
        };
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

    /// None means another reader advanced past this snapshot. Each
    /// caller can read just its own answer from the pinned transaction.
    fn refresh_activity(
        &self,
        conn: &Connection,
        position: &polylogue_model::ReadPosition,
    ) -> Result<Option<Counts>> {
        let scope = self.scope_token();
        let cache = &self.pool.activity_counts;
        let after = match cache.with(&scope, &position.index_instance, |held| {
            held.map(|held| (held.index, held.all))
        }) {
            Some((index, all)) if index == position.index => return Ok(Some(all)),
            Some((index, _)) if index > position.index => return Ok(None),
            Some((index, _)) => Some(index),
            None => None,
        };
        let mut statement;
        let mut rows = if let Some(after) = after {
            static DELTA: LazyLock<String> = LazyLock::new(|| {
                format!(
                "WITH changed(id) AS (
                  SELECT id FROM main.session INDEXED BY session_commit_number WHERE commit_number > ?1
                  UNION ALL SELECT id FROM main.session INDEXED BY session_summary_commit_number WHERE summary_commit_number > ?1
                  UNION ALL SELECT id FROM main.session INDEXED BY session_live_commit_number WHERE live_commit_number > ?1
                  UNION ALL SELECT session_id FROM main.vanished_session INDEXED BY vanished_session_commit_number WHERE commit_number > ?1
                ) SELECT c.id,coalesce(s.message_count,0),coalesce(s.tool_call_count,0),coalesce(s.has_transcript,0),{},s.origin,s.last_active_at,s.pk
                  FROM (SELECT DISTINCT id FROM changed) c LEFT JOIN main.session s ON s.id=c.id", crate::session_sql::live_root("s"),
            )
            });
            statement = conn.prepare_cached(&DELTA)?;
            statement.query([after])?
        } else {
            static ALL: LazyLock<String> = LazyLock::new(|| {
                format!(
                    "SELECT id,message_count,tool_call_count,has_transcript,{},s.origin,s.last_active_at,s.pk FROM main.session s",
                    crate::session_sql::live_root("s"),
                )
            });
            statement = conn.prepare_cached(&ALL)?;
            statement.query([])?
        };
        let mut updates = Vec::new();
        while let Some(row) = rows.next()? {
            let counts = Counts(row.get(1)?, row.get(2)?, row.get(3)?);
            let transcript = if counts.2 == 0 {
                None
            } else {
                Some(Transcript {
                    origin: row.get(5)?,
                    active: row.get(6)?,
                    pk: row.get(7)?,
                })
            };
            updates.push((row.get(0)?, counts, row.get(4)?, transcript));
        }
        self.check()?;
        if after.is_none() {
            let mut candidate = SessionTotalsAt {
                index: position.index,
                rows: HashMap::with_capacity(updates.len()),
                all: Counts::default(),
                roots: BTreeSet::new(),
                by_origin: BTreeMap::new(),
            };
            for (id, counts, root, transcript) in updates {
                candidate.replace(id, counts, root, transcript);
            }
            self.check()?;
            let all = candidate.all;
            let index = position.index;
            cache.store(scope, position.index_instance.clone(), candidate, |held| {
                held.index >= index
            });
            return Ok(Some(all));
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
            for (id, counts, root, transcript) in updates {
                current.replace(id, counts, root, transcript);
            }
            current.index = position.index;
            Some(Ok(current.all))
        });
        advanced.transpose()
    }
}

#[cfg(test)]
mod tests;

/// Side files of one origin and kind, and how many of them are linked to
/// the session their path names (index table `side_file`).
#[derive(
    Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize, schemars::JsonSchema,
)]
pub struct SideFiles {
    pub origin: String,
    /// A plain word for what they are: `tool outputs`, `file history`.
    pub kind: String,
    pub count: u64,
    /// Of `count`, those linked to a session.
    pub in_sessions: u64,
}

/// One origin's sessions and its newest activity, for status.
#[derive(
    Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize, schemars::JsonSchema,
)]
pub struct OriginSessions {
    pub origin: String,
    pub sessions: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub newest_active: Option<polylogue_model::Timestamp>,
}

impl Reader<'_> {
    /// Side files by origin and kind, with the count linked to sessions.
    pub fn side_files(&self) -> Result<Vec<SideFiles>> {
        self.pool
            .side_files
            .at_position(self, super::SIDE_FILES_POSITION, || self.read_side_files())
    }

    fn read_side_files(&self) -> Result<Vec<SideFiles>> {
        let conn = self.conn()?;
        let mut statement = conn.prepare_cached(
            "SELECT origin, kind, count(*), count(session_id) FROM main.side_file
             GROUP BY origin, kind ORDER BY origin, count(*) DESC, kind",
        )?;
        let rows = statement.query_map([], |row| {
            Ok(SideFiles {
                origin: row.get(0)?,
                kind: row.get(1)?,
                count: u64::try_from(row.get::<_, i64>(2)?).unwrap_or(0),
                in_sessions: u64::try_from(row.get::<_, i64>(3)?).unwrap_or(0),
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// The side files linked to one session, by kind and count; what a
    /// session's read lists beside its transcript.
    pub fn session_side_files(&self, session_id: &str) -> Result<Vec<(String, u64)>> {
        let conn = self.conn()?;
        let mut statement = conn.prepare_cached(
            "SELECT kind, count(*) FROM main.side_file WHERE session_id = ?1
             GROUP BY kind ORDER BY count(*) DESC, kind",
        )?;
        let rows = statement.query_map([session_id], |row| {
            Ok((
                row.get(0)?,
                u64::try_from(row.get::<_, i64>(1)?).unwrap_or(0),
            ))
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Each origin's sessions with a transcript and its newest activity.
    pub fn origin_sessions(&self) -> Result<Vec<OriginSessions>> {
        let position = self.read_position()?;
        if let Some(origins) =
            self.pool
                .activity_counts
                .with(&self.scope_token(), &position.index_instance, |held| {
                    held.filter(|held| held.index == position.index)
                        .map(|held| held.origins())
                })
        {
            return Ok(origins);
        }
        let conn = self.conn()?;
        let mut statement = conn.prepare_cached(
            "SELECT origin, count(*), max(last_active_at) FROM main.session
             WHERE has_transcript <> 0 GROUP BY origin ORDER BY origin",
        )?;
        let rows = statement.query_map([], |row| {
            Ok(OriginSessions {
                origin: row.get(0)?,
                sessions: u64::try_from(row.get::<_, i64>(1)?).unwrap_or(0),
                newest_active: row
                    .get::<_, Option<i64>>(2)?
                    .and_then(polylogue_model::Timestamp::from_unix_ms),
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// The last 20 finished runs of each stage, newest first, for estimates.
    pub fn stage_runs(&self) -> Result<Vec<crate::activity::StageRun>> {
        let conn = self.conn()?;
        let mut statement = conn.prepare_cached(
            "SELECT name, unit, done, seconds, ended_at FROM (
                 SELECT *, row_number() OVER (PARTITION BY name ORDER BY ended_at DESC) AS n
                 FROM main.stage_run)
             WHERE n <= 20 ORDER BY name, ended_at DESC",
        )?;
        let rows = statement.query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, i64>(2)?,
                row.get::<_, f64>(3)?,
                row.get::<_, i64>(4)?,
            ))
        })?;
        let mut runs = Vec::new();
        for row in rows {
            let (name, unit, done, seconds, ended_at) = row?;
            let unit = crate::activity::Unit::from_name(&unit).ok_or_else(|| {
                StoreError::stored_data(format!("stage_run holds an unknown unit {unit:?}"))
            })?;
            runs.push(crate::activity::StageRun {
                name,
                unit,
                done: u64::try_from(done).unwrap_or(0),
                seconds,
                ended_at,
            });
        }
        Ok(runs)
    }
}
