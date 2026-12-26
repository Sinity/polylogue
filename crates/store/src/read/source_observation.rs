//! Fixture reads of the original observation at a source location.
use super::Reader;
use crate::Result;
use rusqlite::{OptionalExtension, params};

impl Reader<'_> {
    /// The last observation of an origin's file at this exact path: its
    /// input, its ID and the machine's name then.
    #[cfg(any(test, feature = "fixture"))]
    pub fn last_source_observation(
        &self,
        origin: &str,
        machine: &str,
        path: &std::path::Path,
    ) -> Result<Option<(String, String, Option<String>)>> {
        let found = self
            .conn()?
            .query_row(
                "SELECT o.input, o.id, o.host FROM inputs.observation o
                 JOIN inputs.input i ON i.id = o.input
                 WHERE i.origin = ?1 AND o.machine = ?2 AND o.path_bytes = ?3
                 ORDER BY o.id DESC LIMIT 1",
                params![origin, machine, path.as_os_str().as_encoded_bytes()],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .optional()?;
        Ok(found)
    }
}
