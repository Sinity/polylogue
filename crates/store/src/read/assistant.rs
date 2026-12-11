use crate::archive::writer::{Committed, Position};
use crate::staging::StoredInput;
use crate::{Archive, Result};
use rusqlite::OptionalExtension;

impl Archive {
    /// Looks up immutable native admission directly in inputs.db. The
    /// serving index may not have followed this commit yet.
    pub fn assistant_event(&self, input: &str) -> Result<Option<Committed<StoredInput>>> {
        let scope = self.scope_token()?;
        let conn = crate::archive::open_read(&self.paths().inputs_db())?;
        let stored = conn
            .prepare_cached(
                "SELECT r.chain, r.length, r.commit_number
             FROM revision r JOIN input i ON i.id=r.input
             WHERE r.input=?1 AND i.origin=?2 AND r.number=1",
            )?
            .query_row(
                rusqlite::params![input, polylogue_sources::assistant::ORIGIN],
                |row| {
                    Ok(Committed {
                        position: Position {
                            inputs: row.get(2)?,
                            ..Position::default()
                        },
                        outcome: StoredInput {
                            input: input.to_owned(),
                            chain: row.get(0)?,
                            length: row.get(1)?,
                            already_stored: true,
                            bytes_written: 0,
                        },
                    })
                },
            )
            .optional()?;
        scope.check()?;
        Ok(stored)
    }
}
