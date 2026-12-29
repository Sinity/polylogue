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
/// the session their path names (index table `side_file_totals`).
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

impl Reader<'_> {
    /// Side files by origin and kind, with the count linked to sessions.
    pub fn side_files(&self) -> Result<Vec<SideFiles>> {
        let conn = self.conn()?;
        let mut statement = conn.prepare_cached(
            "SELECT origin, kind, files, in_sessions FROM main.side_file_totals
             ORDER BY origin, files DESC, kind",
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
}

#[cfg(test)]
mod tests;
