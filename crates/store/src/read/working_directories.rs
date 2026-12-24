//! The directories the index's sessions worked in, for the repository
//! lookups capture writes.

use super::*;

impl Reader<'_> {
    /// Every working directory a session names, its last one and the
    /// earlier ones it lists, and every directory its calls ran in or
    /// changed files in. A list that does not decode is left out.
    pub fn session_working_directories(
        &self,
    ) -> Result<std::collections::BTreeSet<std::path::PathBuf>> {
        let conn = self.conn()?;
        let mut statement = conn
            .prepare_cached("SELECT DISTINCT cwd, cwd_json FROM session WHERE cwd IS NOT NULL")?;
        let mut rows = statement.query([])?;
        let mut directories = std::collections::BTreeSet::new();
        while let Some(row) = rows.next()? {
            let cwd: Option<String> = row.get(0)?;
            let listed: Option<String> = row.get(1)?;
            directories.extend(cwd.map(std::path::PathBuf::from));
            if let Some(list) = listed
                .as_deref()
                .and_then(|list| serde_json::from_str::<Vec<String>>(list).ok())
            {
                directories.extend(list.into_iter().map(std::path::PathBuf::from));
            }
        }
        let mut worked =
            conn.prepare_cached("SELECT DISTINCT directory FROM session_place WHERE calls > 0")?;
        for directory in worked.query_map([], |row| row.get::<_, String>(0))? {
            directories.insert(directory?.into());
        }
        Ok(directories)
    }
}

#[cfg(test)]
mod tests;
