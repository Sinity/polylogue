//! Checks that failed in a checkout with no later pass, from devkit's run
//! history (`runs`, its declared interface for other programs), opened
//! read-only. The brief never writes to it and never runs devkit.

use rusqlite::{Connection, OpenFlags, params};
use std::path::Path;

/// One command and its arguments that failed in a checkout since its last
/// pass there (or ever).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FailingCheck {
    pub checkout: String,
    pub command: String,
    pub args: String,
    /// Failed runs after the last pass.
    pub failures: u64,
    pub latest_run: i64,
    pub latest_at_ms: i64,
    pub failure: Option<String>,
}

/// The failing checks of `checkouts`, latest failure first. A missing
/// history file has none; an unreadable one is an error the brief reports.
pub(crate) fn failing(history: &Path, checkouts: &[String]) -> rusqlite::Result<Vec<FailingCheck>> {
    if !history.exists() {
        return Ok(Vec::new());
    }
    let conn = Connection::open_with_flags(
        history,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    let mut statement = conn.prepare(
        "SELECT g.checkout, g.command, g.args, g.failures, g.latest, g.latest_at,
                (SELECT f.failure FROM runs f WHERE f.id = g.latest)
         FROM (SELECT r.checkout, r.command, r.args, count(*) AS failures,
                      max(r.id) AS latest, max(r.started_ms) AS latest_at
               FROM runs r
               WHERE r.checkout IN (SELECT value FROM json_each(?1)) AND r.status = 'failed'
                 AND r.id > coalesce((SELECT max(p.id) FROM runs p
                       WHERE p.project = r.project AND p.checkout = r.checkout
                         AND p.command = r.command AND p.args = r.args AND p.status = 'passed'), 0)
               GROUP BY r.checkout, r.command, r.args) g
         ORDER BY g.latest DESC",
    )?;
    let checkouts = serde_json::to_string(checkouts).expect("paths serialize");
    statement
        .query_map(params![checkouts], |r| {
            Ok(FailingCheck {
                checkout: r.get(0)?,
                command: r.get(1)?,
                args: r.get(2)?,
                failures: r.get::<_, i64>(3)? as u64,
                latest_run: r.get(4)?,
                latest_at_ms: r.get(5)?,
                failure: r.get(6)?,
            })
        })?
        .collect()
}

#[cfg(test)]
mod tests;
