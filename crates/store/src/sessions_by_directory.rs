//! Directory context at the caller's pinned archive and index positions.
//! Recent work, repositories and claims use the last cwd. A live peer may
//! have worked here at any point, even if its latest cwd is elsewhere.

use crate::row::Columns;
use crate::{Reader, Result};
use polylogue_model::{SessionId, SessionKind, Timestamp};
use rusqlite::params;
use serde::Serialize;
use std::collections::BTreeSet;

/// A session that worked in or below a directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NearbySession {
    pub id: SessionId,
    pub kind: SessionKind,
    pub title: Option<String>,
    pub started: Option<Timestamp>,
    pub last_activity: Option<Timestamp>,
    /// Its shown messages, unknown while the count is pending or obsolete.
    pub messages: Option<u64>,
    pub cwd: Option<String>,
}

/// Metadata for a brief entry. Summaries are expanded only after commit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopeSession {
    pub session: NearbySession,
    live: polylogue_model::live::LiveFacts,
    /// The other sessions of its logical session, by kind
    /// ([`Reader::logical_members`]); filled by [`Reader::sessions_under`].
    pub members: Vec<(String, u64)>,
    /// The sibling worktree it worked in, named by its caller.
    pub worktree: Option<String>,
}

impl ScopeSession {
    /// When its latest hook event happened, Unix ms.
    pub fn last_event_at(&self) -> Option<i64> {
        self.live.last_at
    }

    /// The wait the common live model shows at this instant, including
    /// harness status and process observations that outrank an earlier hook.
    pub fn waiting_on_at(&self, now: i64) -> Option<&'static str> {
        polylogue_model::live::view(
            Some(&self.live),
            self.session.last_activity.map(|at| at.unix_ms()),
            now,
        )
        .waiting_on
        .map(|waiting| waiting.as_str())
    }

    /// A tool call started and has not finished.
    pub fn open_tool_call(&self) -> bool {
        self.live.open_call.is_some()
    }

    /// Files structured edit tools changed and no commit has closed.
    pub fn edited_files(&self) -> usize {
        self.live.edited_files.len()
    }

    /// The harness's in-progress todo item.
    pub fn todo(&self) -> Option<&str> {
        self.live.todo.as_deref()
    }

    /// The Bead or job its latest open claim holds.
    pub fn task(&self) -> Option<&str> {
        self.live.task.as_deref()
    }
}

/// A session working, waiting or idle now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopedLiveSession {
    pub session: ScopeSession,
    /// `waiting`, `working` or `idle`.
    pub state: polylogue_model::live::LiveState,
}

/// A Bead whose latest claim under a directory is still open.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct OpenBead {
    pub id: String,
    pub session: String,
    /// When the claiming session was last active; the claim's own time is not stored.
    pub last_active: Option<Timestamp>,
}

// Disjoint roots keep UNION ALL exact even for the root directory, where
// the descendant range already contains the exact spelling.
fn bounds(dirs: &[String]) -> Result<String> {
    let mut ranges: Vec<_> = dirs
        .iter()
        .map(|dir| crate::session_sql::directory_bounds(dir))
        .collect();
    ranges.sort_unstable();
    let mut roots: Vec<[String; 3]> = Vec::new();
    for range in ranges {
        if !roots.iter().any(|[exact, first, end]| {
            range[0] == *exact || (range[0] >= *first && range[0] < *end)
        }) {
            roots.push(range);
        }
    }
    Ok(serde_json::to_string(&roots)?)
}

const ROOTS: &str = "roots(exact,first,end) AS (
    SELECT value ->> 0, value ->> 1, value ->> 2 FROM json_each(?1)
)";
const LATEST: &str = "latest(pk) AS (
    SELECT s.pk FROM roots CROSS JOIN session s INDEXED BY session_cwd
     WHERE exact <> first AND s.cwd = exact AND s.kind='main' AND s.has_transcript=1
    UNION ALL
    SELECT s.pk FROM roots CROSS JOIN session s INDEXED BY session_cwd
     WHERE s.cwd >= first AND s.cwd < end AND s.kind='main' AND s.has_transcript=1
)";
const ORDER: &str = "last_active_at DESC, origin, id";

fn columns() -> String {
    format!(
        "s.id, {}, s.started_at, s.last_active_at, {}, s.cwd, s.live_facts",
        crate::session_sql::display_title("s"),
        crate::session_sql::current_count("s", "message_count")
    )
}

fn metadata(r: &rusqlite::Row<'_>) -> Result<ScopeSession> {
    Ok(ScopeSession {
        session: NearbySession {
            id: r.id(0)?,
            kind: SessionKind::Main,
            title: r.get(1)?,
            started: r.optional_time_ms(2)?,
            last_activity: r.optional_time_ms(3)?,
            messages: r.get(4)?,
            cwd: r.get(5)?,
        },
        live: r
            .get::<_, Option<String>>(6)?
            .map(|json| serde_json::from_str(&json))
            .transpose()?
            .unwrap_or_default(),
        members: Vec::new(),
        worktree: None,
    })
}

impl Reader<'_> {
    /// Only a full page proves that a bounded global walk found the scoped
    /// prefix. Sparse and absent directories fall back to cwd index ranges.
    pub fn recent_ids(&self, dirs: &[String], limit: usize) -> Result<Vec<SessionId>> {
        let conn = self.conn()?;
        let roots = bounds(dirs)?;
        let prefix = format!(
            "WITH {ROOTS}, recent AS MATERIALIZED (
            SELECT id,origin,last_active_at,cwd FROM session INDEXED BY session_directory_recency
            WHERE kind='main' AND has_transcript=1 AND cwd IS NOT NULL
            ORDER BY {ORDER} LIMIT 128)
            SELECT id FROM recent WHERE EXISTS (
              SELECT 1 FROM roots WHERE cwd=exact OR (cwd>=first AND cwd<end))
            ORDER BY {ORDER} LIMIT ?2"
        );
        let fallback = format!(
            "WITH {ROOTS}, {LATEST}
            SELECT id FROM latest CROSS JOIN session s ON s.pk=latest.pk
            ORDER BY {ORDER} LIMIT ?2"
        );
        let read = |sql: &str| -> Result<Vec<SessionId>> {
            let mut stmt = conn.prepare_cached(sql)?;
            let rows = stmt.query_map(params![roots, limit], |row| row.id(0))?;
            Ok(rows.collect::<rusqlite::Result<_>>()?)
        };
        if limit <= 128 {
            let ids = read(&prefix)?;
            if ids.len() == limit {
                return Ok(ids);
            }
        }
        read(&fallback)
    }

    /// Recent work here as logical sessions, newest logical activity first:
    /// each main session that worked here, and the logical session of any
    /// subagent, fork, continuation or resume that worked here, listed once
    /// under its root even when the root's own directory is elsewhere. The
    /// excluded session and its root's activity bound apply to the root.
    pub fn sessions_under(
        &self,
        dirs: &[String],
        exclude: Option<&str>,
        after: Option<Timestamp>,
    ) -> Result<Vec<ScopeSession>> {
        let mut stmt = self.conn()?.prepare_cached(&format!(
            "WITH {ROOTS}, {LATEST}, members(pk) AS (
                SELECT m.pk FROM roots CROSS JOIN session m INDEXED BY session_cwd
                 WHERE exact <> first AND m.cwd = exact AND m.kind<>'main'
                UNION ALL
                SELECT m.pk FROM roots CROSS JOIN session m INDEXED BY session_cwd
                 WHERE m.cwd >= first AND m.cwd < end AND m.kind<>'main'
            ), grouped(pk) AS (
                SELECT DISTINCT coalesce(
                  (SELECT r.pk FROM session_lineage l CROSS JOIN session r ON r.id=l.root
                    WHERE l.session_pk=c.pk AND r.has_transcript=1), c.pk)
                FROM (SELECT pk FROM latest UNION SELECT pk FROM members) c
            )
            SELECT {} FROM grouped CROSS JOIN session s ON s.pk=grouped.pk
            WHERE s.kind='main' AND s.id IS NOT ?2
              AND (?3 IS NULL OR coalesce(s.logical_active_at, s.last_active_at) > ?3)
            ORDER BY coalesce(s.logical_active_at, s.last_active_at) DESC, origin, id",
            columns()
        ))?;
        let mut rows = stmt.query(params![
            bounds(dirs)?,
            exclude,
            after.map(|at| at.unix_ms())
        ])?;
        let mut sessions = Vec::new();
        while let Some(row) = rows.next()? {
            self.check()?;
            sessions.push(metadata(row)?);
        }
        drop(rows);
        let roots: Vec<SessionId> = sessions.iter().map(|s| s.session.id.clone()).collect();
        let mut members = self.logical_members(&roots)?;
        for s in &mut sessions {
            s.members = members
                .remove(&s.session.id.to_string())
                .unwrap_or_default();
        }
        Ok(sessions)
    }

    /// The other sessions of each given logical root, counted by kind in
    /// stored-name order (`main` counts its forks, continuations and resumes).
    pub fn logical_members(
        &self,
        roots: &[SessionId],
    ) -> Result<std::collections::BTreeMap<String, Vec<(String, u64)>>> {
        let mut stmt = self.conn()?.prepare_cached(
            "SELECT l.root, s.kind, count(*) FROM session_lineage l INDEXED BY session_lineage_root
               CROSS JOIN session s ON s.pk=l.session_pk
             WHERE l.root IN (SELECT value FROM json_each(?1)) AND s.id<>l.root
             GROUP BY l.root, s.kind ORDER BY l.root, s.kind",
        )?;
        let ids: Vec<String> = roots.iter().map(ToString::to_string).collect();
        let mut members = std::collections::BTreeMap::<String, Vec<(String, u64)>>::new();
        let mut rows = stmt.query([serde_json::to_string(&ids)?])?;
        while let Some(row) = rows.next()? {
            members
                .entry(row.get(0)?)
                .or_default()
                .push((row.get(1)?, row.get::<_, i64>(2)? as u64));
        }
        Ok(members)
    }

    pub fn count_under(&self, dirs: &[String]) -> Result<usize> {
        Ok(self
            .conn()?
            .prepare_cached(&format!(
                "WITH {ROOTS}, {LATEST} SELECT count(*) FROM latest"
            ))?
            .query_row([bounds(dirs)?], |row| row.get(0))?)
    }

    /// Check only a repository named by an advisory. A basename isn't evidence.
    pub fn repo_under(&self, dir: &str, repo: &str) -> Result<bool> {
        let [exact, first, end] = crate::session_sql::directory_bounds(dir);
        Ok(self.conn()?.prepare_cached("SELECT EXISTS(
            SELECT 1 FROM session INDEXED BY session_repo WHERE repo=?1 AND kind='main' AND has_transcript=1
              AND (cwd=?2 OR (cwd>=?3 AND cwd<?4)))")?
            .query_row(params![repo,exact,first,end], |row| row.get(0))?)
    }

    /// Repository names in order of their most recent session.
    pub fn repos_under(&self, dirs: &[String]) -> Result<Vec<String>> {
        let mut stmt = self.conn()?.prepare_cached(&format!(
            "WITH {ROOTS}, {LATEST}
            SELECT repo FROM latest CROSS JOIN session s ON s.pk=latest.pk
            WHERE repo IS NOT NULL ORDER BY {ORDER}"
        ))?;
        let mut seen = BTreeSet::new();
        let mut repos = Vec::new();
        for repo in stmt.query_map([bounds(dirs)?], |row| row.get::<_, String>(0))? {
            let repo = repo?;
            if seen.insert(repo.clone()) {
                repos.push(repo);
            }
        }
        Ok(repos)
    }

    /// Claims do not expire with inactivity. Keep the newest claimant per task.
    pub fn open_beads(&self, dirs: &[String]) -> Result<Vec<OpenBead>> {
        let mut stmt = self.conn()?.prepare_cached(&format!(
            "WITH {ROOTS}, {LATEST}
            SELECT json_extract(live_facts,'$.task'),id,last_active_at
            FROM latest CROSS JOIN session s ON s.pk=latest.pk
            WHERE json_extract(live_facts,'$.task') IS NOT NULL ORDER BY {ORDER}"
        ))?;
        let mut rows = stmt.query([bounds(dirs)?])?;
        let mut seen = BTreeSet::new();
        let mut claims = Vec::new();
        while let Some(row) = rows.next()? {
            let id: String = row.get(0)?;
            if seen.insert(id.clone()) {
                claims.push(OpenBead {
                    id,
                    session: row.get(1)?,
                    last_active: row.optional_time_ms(2)?,
                });
            }
        }
        Ok(claims)
    }

    pub fn live_under(
        &self,
        dirs: &[String],
        exclude: Option<&str>,
        now: i64,
    ) -> Result<Vec<ScopedLiveSession>> {
        // An unvisited directory must not initialize archive-wide live
        // state on a cold pool. Include historical cwd in this proof too.
        let ranges = bounds(dirs)?;
        let recorded: bool = self.conn()?.prepare_cached(&format!(
            "WITH {ROOTS} SELECT EXISTS(
                SELECT 1 FROM roots CROSS JOIN session_directory d WHERE d.cwd=exact
                UNION ALL
                SELECT 1 FROM roots CROSS JOIN session_directory d WHERE d.cwd>=first AND d.cwd<end)"
        ))?.query_row([&ranges], |row| row.get(0))?;
        if !recorded {
            return Ok(Vec::new());
        }
        let candidates = self.running_candidates(now)?;
        let active = candidates.active_ids(now);
        if active.is_empty() {
            return Ok(Vec::new());
        }
        let mut stmt = self.conn()?.prepare_cached(&format!("WITH {ROOTS}
            SELECT {} FROM json_each(?2) c CROSS JOIN session s ON s.id=c.value
            WHERE s.kind='main' AND s.has_transcript=1 AND s.id IS NOT ?3 AND NOT {}
              AND EXISTS (SELECT 1 FROM session_directory d INDEXED BY session_directory_session
                CROSS JOIN roots WHERE d.session_pk=s.pk AND (d.cwd=exact OR (d.cwd>=first AND d.cwd<end)))",
            columns(),crate::query::fields::hidden("s")))?;
        let mut rows = stmt.query(params![ranges, serde_json::to_string(&active)?, exclude])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            let session = metadata(row)?;
            let state = polylogue_model::live::view(
                Some(&session.live),
                session.session.last_activity.map(|t| t.unix_ms()),
                now,
            )
            .state;
            out.push(ScopedLiveSession { session, state });
        }
        out.sort_by(|a, b| {
            a.state
                .rank()
                .cmp(&b.state.rank())
                .then(b.session.last_event_at().cmp(&a.session.last_event_at()))
                .then_with(|| a.session.session.id.cmp(&b.session.session.id))
        });
        Ok(out)
    }
}

#[cfg(test)]
mod tests;
