//! One relation for status and the sources unit. The input and transcript
//! facts belong to the pinned index. A root names its own observation time.
use super::Reader;
use crate::Result;
use polylogue_model::Timestamp;
use polylogue_model::capture::{Classification, FileWalk};
use rusqlite::{Connection, functions::FunctionFlags};
use std::collections::BTreeSet;

#[derive(
    Debug, Default, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize, schemars::JsonSchema,
)]
pub struct OriginSessions {
    pub origin: String,
    pub sessions: u64,
    pub state: String,
    pub reason: Option<String>,
    pub files: u64,
    pub bytes: u64,
    /// Files whose last parse failed or that could not be stored.
    pub failed: u64,
    pub unrecognized: u64,
    pub newest: Option<Timestamp>,
    pub newest_active: Option<Timestamp>,
}

fn roots(walks: &[FileWalk]) -> String {
    let mut rows = Vec::new();
    for walk in walks {
        for root in &walk.roots {
            let origins: BTreeSet<_> = root
                .origins
                .iter()
                .chain(
                    root.entries
                        .iter()
                        .filter_map(|entry| entry.origin.as_ref()),
                )
                .collect();
            let unmatched: Vec<_> = root
                .entries
                .iter()
                .filter(|entry| entry.class == Classification::Unrecognized)
                .collect();
            for name in origins {
                rows.push(serde_json::json!({
                    "name": name, "machine": walk.machine,
                    "path": String::from_utf8_lossy(&root.path_bytes),
                    "at": walk.observed_at, "at_ms": walk.observed_at.unix_ms(),
                    "status": root.status, "unstored": root.unstored,
                    "watch": root.watch_errors,
                    "unrecognized": unmatched.iter().map(|e| e.files).sum::<u64>(),
                    "patterns": unmatched,
                }));
            }
        }
    }
    serde_json::Value::Array(rows).to_string()
}

pub(super) fn register(conn: &Connection, paths: crate::paths::HomePaths) -> Result<()> {
    conn.create_scalar_function(
        "pl_source_roots",
        0,
        FunctionFlags::SQLITE_UTF8,
        move |_| {
            paths
                .source_walks()
                .map(|walks| roots(&walks))
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))
        },
    )?;
    Ok(())
}

pub(crate) fn rows(walks: &str) -> String {
    include_str!("sources.sql").replace("{walks}", walks)
}

/// Roots are walked every five minutes. Three walks missed say that nothing
/// looks any more, whatever the last one found.
pub(crate) fn reason(now: &str) -> String {
    format!("iif({{r}}.walked < {now} - 900000, 'not_walked', {{r}}.reason)")
}

pub(crate) fn state(now: &str) -> String {
    format!(
        "CASE {} WHEN 'not_walked' THEN 'stalled'
        WHEN 'not_present' THEN 'unavailable' WHEN 'unreadable' THEN 'unavailable'
        ELSE CASE WHEN {{r}}.reason IS NOT NULL THEN 'degraded'
                  WHEN {{r}}.newest > {now} - 3600000 THEN 'capturing'
                  ELSE 'quiet' END END",
        reason(now)
    )
}

impl Reader<'_> {
    /// Physical coverage, including archived transcripts hidden from listings.
    pub fn sources(&self, walks: &[FileWalk], now: i64) -> Result<Vec<OriginSessions>> {
        let sql = format!(
            "SELECT name, sessions, {}, {}, files, bytes, unrecognized,
                           newest, newest_active, failed FROM ({}) r ORDER BY name",
            state("?2").replace("{r}", "r"),
            reason("?2").replace("{r}", "r"),
            rows("?1")
        );
        let conn = self.conn()?;
        let mut stmt = conn.prepare_cached(&sql)?;
        let result = stmt
            .query_map(rusqlite::params![roots(walks), now], |r| {
                Ok(OriginSessions {
                    origin: r.get(0)?,
                    sessions: r.get(1)?,
                    state: r.get(2)?,
                    reason: r.get(3)?,
                    files: r.get(4)?,
                    bytes: r.get(5)?,
                    unrecognized: r.get(6)?,
                    newest: r
                        .get::<_, Option<i64>>(7)?
                        .and_then(Timestamp::from_unix_ms),
                    newest_active: r
                        .get::<_, Option<i64>>(8)?
                        .and_then(Timestamp::from_unix_ms),
                    failed: r.get(9)?,
                })
            })?
            .collect::<rusqlite::Result<_>>()?;
        self.check()?;
        Ok(result)
    }
}

#[cfg(test)]
mod tests;
