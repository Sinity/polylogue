//! The working directories the index's sessions name, for the repository
//! lookups capture writes.

use super::*;

impl Reader<'_> {
    /// Every working directory a session names: its last one and the
    /// earlier ones it lists.
    pub fn session_working_directories(
        &self,
    ) -> Result<std::collections::BTreeSet<std::path::PathBuf>> {
        let conn = self.conn()?;
        // The directory table is ordered by directory and holds nothing else;
        // the sessions' own rows are spread over the whole index.
        let mut statement = conn.prepare_cached("SELECT DISTINCT cwd FROM session_directory")?;
        let directories = statement
            .query_map([], |row| Ok(row.get::<_, String>(0)?.into()))?
            .collect::<rusqlite::Result<_>>()?;
        Ok(directories)
    }
}

#[cfg(test)]
mod tests;
