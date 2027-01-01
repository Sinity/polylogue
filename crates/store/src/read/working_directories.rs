//! The directories the index's sessions worked in, for the repository
//! lookups capture writes.

use super::*;

impl Reader<'_> {
    /// Which of these sessions match `cwd:`? Seek by session, checking
    /// every recorded directory, including earlier working directories.
    pub fn sessions_recorded_under(
        &self,
        directory: &str,
        sessions: &[&str],
    ) -> Result<HashSet<String>> {
        if sessions.is_empty() {
            return Ok(HashSet::new());
        }
        let ids: Vec<String> = self.conn()?.values(
            "SELECT s.id FROM json_each(?1) i CROSS JOIN session s ON s.id = i.value
             WHERE EXISTS (SELECT 1 FROM session_directory d
                 WHERE d.session_pk = s.pk AND pl_query_under(d.cwd, ?2))",
            params![serde_json::to_string(sessions)?, directory],
        )?;
        Ok(ids.into_iter().collect())
    }

    /// Every working directory a session names, its last one and the
    /// earlier ones it lists, and every directory its calls ran in or
    /// changed files in.
    pub fn session_working_directories(
        &self,
    ) -> Result<std::collections::BTreeSet<std::path::PathBuf>> {
        let conn = self.conn()?;
        // Adjacent sessions often name the same cwd. DISTINCT skips those
        // repeats in key order. Let the result set merge in calls: UNION
        // would build another tree and can scan even mention-only places.
        let mut statement = conn.prepare_cached(
            "SELECT DISTINCT cwd FROM session_directory
             UNION ALL SELECT directory FROM session_place WHERE calls > 0",
        )?;
        let directories = statement
            .query_map([], |row| Ok(row.get::<_, String>(0)?.into()))?
            .collect::<rusqlite::Result<_>>()?;
        Ok(directories)
    }
}

#[cfg(test)]
mod tests;
