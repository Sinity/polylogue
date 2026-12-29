use crate::{Archive, Result};
use rusqlite::{OptionalExtension, params};

/// An accepted JSON line in one recorded assistant session's append chain.
pub struct AssistantFrame {
    pub chain: i64,
    pub start: u64,
    pub end: u64,
    pub bytes: Vec<u8>,
    pub commit: u64,
}

impl Archive {
    /// The event is exactly the range its revision added, independent of
    /// how the encoder cut it. A retry or predecessor check reads only that
    /// range and does not have to wait for the serving index to catch up.
    pub fn assistant_event(
        &self,
        machine: &str,
        input: &str,
        event: &str,
        blobs: &crate::blobs::Blobs,
    ) -> Result<Option<AssistantFrame>> {
        let scope = self.scope_token()?;
        let conn = crate::archive::open_read(&self.paths().inputs_db())?;
        let frame = conn.query_row(
            "SELECT r.chain, coalesce((SELECT prev.length FROM revision prev
                 WHERE prev.input=r.input AND prev.chain=r.chain AND prev.number<r.number ORDER BY prev.number DESC LIMIT 1),0),
                 r.length, o.commit_number
             FROM observation o JOIN input i ON i.id=o.input
             JOIN revision r ON r.input=o.input AND r.number=o.revision
             WHERE o.machine=?1 AND o.path_bytes=?2 AND o.input=?3 AND i.origin=?4",
            params![machine, event.as_bytes(), input, polylogue_sources::assistant::ORIGIN],
            |row| <(i64,u64,u64,u64)>::try_from(row),
        ).optional()?;
        let Some((chain, start, end, commit)) = frame else {
            return Ok(None);
        };
        let bytes = self
            .open_chain(input, chain, end)?
            .read_range(blobs, start, end)?;
        scope.check()?;
        Ok(Some(AssistantFrame {
            chain,
            start,
            end,
            bytes,
            commit,
        }))
    }
}
