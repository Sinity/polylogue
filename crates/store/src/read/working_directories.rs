//! The directories the index's sessions worked in, for the repository
//! lookups capture writes.

use super::*;

impl Reader<'_> {
    /// Every working directory a session names, its last one and the
    /// earlier ones it lists, and every directory its calls ran in or
    /// changed files in.
    pub fn session_working_directories(
        &self,
    ) -> Result<std::collections::BTreeSet<std::path::PathBuf>> {
        let conn = self.conn()?;
        // The directory table is ordered by directory and holds nothing else;
        // the sessions' own rows are spread over the whole index.
        let mut statement = conn.prepare_cached(
            "SELECT cwd FROM session_directory
             UNION SELECT directory FROM session_place WHERE calls > 0",
        )?;
        let directories = statement
            .query_map([], |row| Ok(row.get::<_, String>(0)?.into()))?
            .collect::<rusqlite::Result<_>>()?;
        Ok(directories)
    }
}

#[cfg(test)]
mod tests;
