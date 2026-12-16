//! Repository lookups are stored as records; which sessions they attribute
//! is the `repository` derivation's job. A changed lookup marks the sessions
//! at or under its directory due for that derivation alone; their own rows
//! did not change.

use crate::Result;
use polylogue_model::RepoLookup;
use rusqlite::{Connection, OptionalExtension, params};

/// The statement that stands for each directory in the JSON array the SQL
/// expression `directories` gives (`path, remote, root_commits`): an input's
/// is the one its most recent chain stating the directory makes, and between
/// inputs the one whose ID sorts first stands. The directories are filtered
/// before the statements are ranked, so the lookup seeks `repository_path`.
pub(crate) fn shown(directories: &str) -> String {
    format!(
        "SELECT path, remote, root_commits FROM (
           SELECT r.path, r.remote, r.root_commits,
                  row_number() OVER (
                    PARTITION BY r.path ORDER BY k.id,
                      coalesce((SELECT p.latest_revision FROM parse_state p
                                WHERE p.input_pk = r.input_pk AND p.chain = r.chain), r.chain) DESC
                  ) AS place
           FROM repository r INDEXED BY repository_path JOIN input_key k ON k.pk = r.input_pk
           WHERE r.path IN (SELECT value FROM json_each({directories})))
         WHERE place = 1"
    )
}

impl crate::Reader<'_> {
    /// Recorded repository identities at these exact worktree roots.
    pub fn repository_roots_at_paths(&self, paths: &[String]) -> Result<Vec<String>> {
        let mut statement = self.conn()?.prepare_cached(&format!(
            "SELECT root_commits FROM ({}) ORDER BY path",
            shown("?1")
        ))?;
        let keys: Vec<&str> = paths
            .iter()
            .map(|path| crate::session_sql::directory_key(path))
            .collect();
        let mut rows = statement.query([serde_json::to_string(&keys)?])?;
        let mut roots = std::collections::BTreeSet::new();
        while let Some(row) = rows.next()? {
            let encoded: String = row.get(0)?;
            let mut recorded: Vec<String> = serde_json::from_str(&encoded)?;
            recorded.sort();
            if let Some(first) = recorded.into_iter().next() {
                roots.insert(first);
            }
        }
        self.check()?;
        Ok(roots.into_iter().collect())
    }
}

/// Stores a chain's lookup of a directory; when it differs from the one
/// the chain stated before, marks every session at or under the directory
/// due for its repository.
pub(crate) fn upsert_lookup(
    tx: &Connection,
    lookup: &RepoLookup,
    input_pk: i64,
    chain: i64,
) -> Result<()> {
    // Stored sorted, so the derivation's first root is the identity the reader names.
    let mut sorted = lookup.root_commits.clone();
    sorted.sort();
    let roots = serde_json::to_string(&sorted)?;
    let path = crate::session_sql::directory_key(&lookup.path);
    let previous: Option<(Option<String>, String)> = tx
        .prepare_cached(
            "SELECT remote, root_commits FROM repository
             WHERE input_pk = ?1 AND chain = ?2 AND path = ?3",
        )?
        .query_row(params![input_pk, chain, path], |r| <(_, _)>::try_from(r))
        .optional()?;
    tx.prepare_cached(
        "INSERT INTO repository(path, remote, root_commits, input_pk, chain) VALUES (?1, ?2, ?3, ?4, ?5)
         ON CONFLICT(input_pk, chain, path) DO UPDATE SET remote = excluded.remote,
             root_commits = excluded.root_commits",
    )?
    .execute(params![path, lookup.remote, roots, input_pk, chain])?;
    if previous != Some((lookup.remote.clone(), roots)) {
        mark_sessions_under(tx, path)?;
    }
    Ok(())
}

/// Marks every session at or under the directory `path` due for its
/// repository: a statement of which repository the directory is was made,
/// changed or removed, or another chain's now stands.
pub(crate) fn mark_sessions_under(tx: &Connection, path: &str) -> Result<()> {
    // `cwd` under the directory sorts between `<path>/` and `<path>0`
    // ('0' follows '/'), so the session index serves the range. A
    // session's `cwd` is written by its first summary, so a session
    // still waiting for it may lie under the directory too: its mark is
    // moved as well, so a summary computed before this lookup was stored
    // is refused and computed again.
    tx.prepare_cached(
        "INSERT INTO summary_pending(session_pk, from_order)
         SELECT pk, X'FF' FROM session
         WHERE cwd = ?1 OR (cwd >= ?1 || '/' AND cwd < ?1 || '0')
         UNION
         SELECT s.pk, X'FF' FROM summary_pending d JOIN session s ON s.pk = d.session_pk
         WHERE s.cwd IS NULL
         ON CONFLICT(session_pk) DO UPDATE SET marked = marked + 1",
    )?
    .execute([path])?;
    Ok(())
}
