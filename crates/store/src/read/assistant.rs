use crate::{Archive, Result};
use polylogue_model::BlobHash;
use rusqlite::{Connection, OptionalExtension, params};

/// An accepted JSON line in one recorded assistant session's append chain.
pub struct AssistantFrame {
    pub chain: i64,
    pub start: u64,
    pub end: u64,
    pub hash: BlobHash,
    pub commit: u64,
}

impl Archive {
    /// Looks up the exact event observation even if the serving index has
    /// not followed the commit. Its revision owns one prepared extent.
    pub fn assistant_event(
        &self,
        machine: &str,
        input: &str,
        event: &str,
    ) -> Result<Option<AssistantFrame>> {
        let scope = self.scope_token()?;
        let conn = crate::archive::open_read(&self.paths().inputs_db())?;
        let frame = conn
            .prepare_cached(
                "SELECT r.chain, e.chain_offset, r.length, e.blob, o.commit_number
             FROM observation o JOIN input i ON i.id=o.input
             JOIN revision r ON r.input=o.input AND r.number=o.revision
             LEFT JOIN revision prev ON prev.input=r.input AND prev.number=r.number-1
             JOIN extent e ON e.input=r.input AND e.chain=r.chain
                          AND e.chain_offset=coalesce(prev.length,0)
             WHERE o.machine=?1 AND o.path_bytes=?2 AND o.input=?3 AND i.origin=?4
               AND e.length=r.length-e.chain_offset AND e.blob_offset=0",
            )?
            .query_row(
                params![
                    machine,
                    event.as_bytes(),
                    input,
                    polylogue_sources::assistant::ORIGIN
                ],
                |row| {
                    Ok((
                        row.get(0)?,
                        row.get(1)?,
                        row.get(2)?,
                        row.get::<_, Vec<u8>>(3)?,
                        row.get(4)?,
                    ))
                },
            )
            .optional()?;
        scope.check()?;
        frame
            .map(|(chain, start, end, hash, commit)| {
                Ok(AssistantFrame {
                    chain,
                    start,
                    end,
                    hash: crate::encoding::source_version(&hash)?,
                    commit,
                })
            })
            .transpose()
    }

    /// The latest committed append point of the producer's only input.
    pub fn assistant_head(&self, input: &str) -> Result<Option<super::RevisionPoint>> {
        let scope = self.scope_token()?;
        let conn = crate::archive::open_read(&self.paths().inputs_db())?;
        let head = conn
            .query_row(
                "SELECT r.number,r.chain,r.length FROM revision r JOIN input i ON i.id=r.input
             WHERE r.input=?1 AND i.origin=?2 ORDER BY r.number DESC LIMIT 1",
                params![input, polylogue_sources::assistant::ORIGIN],
                |row| {
                    Ok(super::RevisionPoint {
                        number: row.get(0)?,
                        chain: row.get(1)?,
                        length: row.get(2)?,
                    })
                },
            )
            .optional()?;
        scope.check()?;
        Ok(head)
    }

    /// Reads the frame's whole extent without opening or verifying the
    /// session's prefix. The blob reader verifies its encoding and hash.
    pub fn assistant_frame_bytes(
        &self,
        frame: &AssistantFrame,
        blobs: &crate::blobs::Blobs,
    ) -> Result<Vec<u8>> {
        let scope = self.scope_token()?;
        let conn = Connection::open_in_memory()?;
        crate::source::attach_readonly(
            &conn,
            &self.paths().inputs_db(),
            crate::source::ArchiveSchema::Inputs,
        )?;
        let bytes = crate::blobs::read(&conn, blobs, &frame.hash)?;
        if bytes.len() as u64 != frame.end - frame.start {
            return Err(crate::StoreError::stored_data(
                "assistant frame length differs from the archive extent",
            ));
        }
        scope.check()?;
        Ok(bytes)
    }
}
