//! Session counts and authored visibility at the reader's pinned position.

use super::Reader;
use crate::{Result, StoreError};
use std::sync::LazyLock;

impl Reader<'_> {
    pub(super) fn visible_activity_counts(&self) -> Result<(u64, u64, u64)> {
        let conn = self.conn()?;
        let (messages, tools, transcripts) = conn
            .prepare_cached(
                "SELECT coalesce(sum(messages),0), coalesce(sum(tool_calls),0), coalesce(sum(transcripts),0)
                 FROM main.session_totals",
            )?
            .query_row([], |row| <(u64, u64, u64)>::try_from(row))?;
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
            difference(messages, hidden.0)?,
            difference(tools, hidden.1)?,
            transcripts,
        ))
    }
}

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
        let conn = self.conn()?;
        let mut statement = conn.prepare_cached(
            "SELECT t.origin, t.transcripts,
                    (SELECT max(s.last_active_at) FROM main.session s INDEXED BY session_origin_activity
                      WHERE s.origin = t.origin AND s.has_transcript = 1)
               FROM main.session_totals t WHERE t.transcripts > 0 ORDER BY t.origin",
        )?;
        let rows = statement.query_map([], |row| {
            Ok(OriginSessions {
                origin: row.get(0)?,
                sessions: row.get(1)?,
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

#[cfg(test)]
mod tests;
