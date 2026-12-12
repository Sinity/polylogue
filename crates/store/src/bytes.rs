//! The inputs writer checks the catalog once per distinct prepared body,
//! then appends the missing encodings in arrival order. Its transaction
//! records the synced group alongside the observations naming those bytes.
use crate::staging::PreparedBytes;
use crate::{Result, StoreError, WriteReport};
use rusqlite::Connection;
use std::collections::HashSet;
use std::time::Instant;

mod segments;
pub(crate) use segments::SegmentHome;

impl SegmentHome {
    pub(crate) fn append<'a>(
        &mut self,
        conn: &Connection,
        files: impl Iterator<Item = &'a PreparedBytes>,
        report: &mut WriteReport,
    ) -> Result<Option<hashed_blobs::SyncedGroup>> {
        let lookup = Instant::now();
        let mut prepared = Vec::new();
        let mut seen = HashSet::new();
        let work = &mut report.archive_write;
        for file in files {
            file.record_preparation(work);
            let hash = file.hash();
            if !seen.insert(hash) {
                report.blobs_deduplicated += 1;
                continue;
            }
            work.blob_catalog_lookups += 1;
            if let Some(extent) = crate::blobs::load_extent(conn, &hashed_blobs::Hash(hash.0))? {
                if extent.decoded_len != file.len() || extent.hash.0 != hash.0 {
                    return Err(StoreError::BlobCorrupt(hash));
                }
                report.blobs_deduplicated += 1;
            } else {
                prepared.push(file);
            }
        }
        if !seen.is_empty() {
            work.blob_dedup_seconds = lookup.elapsed().as_secs_f64();
        }
        if prepared.is_empty() {
            return Ok(None);
        }
        self.store(conn, prepared, report).map(Some)
    }
}

#[cfg(test)]
mod tests;
