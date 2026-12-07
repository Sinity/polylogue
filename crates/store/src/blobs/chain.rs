//! A stored chain: one chain's bytes, read through its extent list as it was
//! when the chain was loaded.
use super::{BlobHash, Blobs, Result};
use crate::StoreError;
use crate::{OptionExt as _, ResultExt as _};
use rusqlite::Connection;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

mod extents;
#[cfg(test)]
pub(crate) use extents::declared_rows;
mod reader;
pub use extents::CHAIN_CACHE_KIB;
use extents::ExtentList;
pub use reader::ChainReader;
use reader::Cursor;

/// One extent of a stored chain's bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChainExtent {
    pub offset: u64,
    pub length: u64,
    /// The BLAKE3 hash of exactly these bytes, when they are stored as one
    /// whole blob.
    pub blob: Option<BlobHash>,
    /// The segment file under the blob store's root that holds the bytes.
    pub segment: String,
}

#[derive(Debug, Clone, Default)]
pub struct StoredChain {
    pub length: u64,
    extents: Option<Arc<ExtentList>>,
    single: Option<BlobHash>,
}

impl crate::Archive {
    /// Opens a committed chain for parsing. Its extents live in the archive;
    /// this read does not need an index or its full-text files.
    pub fn stored_chain(&self, input: &str, chain: i64, length: u64) -> Result<StoredChain> {
        let scope = self.scope_token()?;
        self.stop().check()?;
        let stop = self.stop().clone();
        let limit = crate::read::limit::ReadLimit::current();
        if let Some(limit) = &limit {
            limit.bind_scope(scope.clone())?;
        }
        let catalog = self.paths.inputs_db();
        let conn = crate::timing::time(crate::timing::TimedStage::BlobCatalog, || {
            extents::open(&catalog)
        })?;
        let read_scope = scope.clone();
        crate::cancellation::interrupt_on(&conn, move || {
            stop.check()?;
            read_scope.check()?;
            limit
                .as_ref()
                .map_or(Ok(()), crate::read::limit::ReadLimit::count_and_check)
        })?;
        conn.execute_batch("BEGIN")?;
        let range = 0..length;
        crate::staging::require_range(&conn, input, chain, range.clone())?;
        let stored = StoredChain::load_on(&conn, &catalog, input, chain, range)?;
        self.stop().check()?;
        scope.check()?;
        Ok(stored)
    }
}

impl StoredChain {
    /// Checks the mapping on the caller's snapshot when it already has one.
    /// `conn` has `inputs.db` attached as `inputs`.
    pub(crate) fn load_on(
        conn: &Connection,
        catalog: &Path,
        input: &str,
        chain: i64,
        range: Range<u64>,
    ) -> Result<Self> {
        let Range { start, end: length } = range;
        if start > length || length > i64::MAX as u64 {
            return Err(StoreError::stored_data("invalid stored range"));
        }
        let (extents, single) = ExtentList::capture(conn, catalog, input, chain, start..length)?;
        Ok(Self {
            length,
            extents: Some(Arc::new(extents)),
            single,
        })
    }

    pub fn reader(&self, store: Arc<Blobs>) -> ChainReader {
        ChainReader::new(self.clone(), store)
    }

    /// Streams the suffix of a stored chain without reading its prefix.
    pub fn reader_from(&self, store: Arc<Blobs>, start: u64) -> Result<ChainReader> {
        if start > self.length {
            return Err(StoreError::stored_data("invalid stored range"));
        }
        Ok(ChainReader::at(self.clone(), store, start))
    }

    /// Ends the chain's read transaction until its next extent lookup. A
    /// reader calls this before it waits for anything other than bytes.
    pub fn release(&self) {
        if let Some(extents) = &self.extents {
            extents.release();
        }
    }

    /// The chain's extents in order, each with the hash that proves its
    /// bytes when it is stored as one whole blob. A reader that holds
    /// other bytes (a source file) can verify such an extent by hashing
    /// them, with no read of the stored bytes.
    pub fn extents(&self) -> Result<Vec<ChainExtent>> {
        let Some(list) = &self.extents else {
            return Ok(Vec::new());
        };
        let extents = list.extents()?;
        // The listing is one statement: nothing holds the snapshot open.
        list.release();
        Ok(extents)
    }

    /// A complete single file can use the blob store's sequential reader directly.
    pub fn single_file_blob(&self) -> Option<BlobHash> {
        self.single
    }

    /// The checked extent mapping for this loaded range. Equal keys at the
    /// same length name the same blob ranges, even on distinct chains.
    pub fn extent_fingerprint(&self) -> Option<[u8; 32]> {
        self.extents.as_ref().map(|extents| extents.fingerprint())
    }

    /// Read a range-sized result; missing or corrupt selected bytes are errors.
    pub fn read_range(&self, store: &crate::blobs::Blobs, start: u64, end: u64) -> Result<Vec<u8>> {
        let end = end.min(self.length);
        let length = end.checked_sub(start).or_stored("invalid stored range")?;
        let length = usize::try_from(length).or_stored("stored range exceeds address space")?;
        let mut out = Vec::new();
        out.try_reserve_exact(length)
            .map_err(|e| StoreError::internal(format!("allocate stored range: {e}")))?;
        out.resize(length, 0);
        let mut cursor = Cursor::range(start, end);
        let mut at = 0;
        while at < out.len() {
            let n = cursor.read(&mut out[at..], self.extents.as_deref(), store)?;
            if n == 0 {
                return Err(StoreError::stored_data("stored byte range missing"));
            }
            at += n;
        }
        Ok(out)
    }

    /// Where this chain's bytes and `other`'s first differ, comparing from
    /// `from` (bytes before it are known to be alike); the shorter length
    /// when one chain's bytes begin the other's.
    pub fn shared_prefix(
        &self,
        other: &StoredChain,
        store: &crate::blobs::Blobs,
        from: u64,
    ) -> Result<u64> {
        let end = self.length.min(other.length);
        if from >= end {
            return Ok(end);
        }
        let (mut mine, mut theirs) = (Cursor::range(from, end), Cursor::range(from, end));
        let (mut a, mut b) = (vec![0; 1 << 20], vec![0; 1 << 20]);
        let mut at = from;
        while at < end {
            let want = a.len().min(usize::try_from(end - at).unwrap_or(usize::MAX));
            fill(&mut mine, &mut a[..want], self.extents.as_deref(), store)?;
            fill(&mut theirs, &mut b[..want], other.extents.as_deref(), store)?;
            if let Some(differs) = a[..want].iter().zip(&b[..want]).position(|(x, y)| x != y) {
                // An abandoned range keeps no read transaction open.
                self.release();
                other.release();
                return Ok(at + differs as u64);
            }
            at += want as u64;
        }
        Ok(end)
    }
}

/// Reads exactly `out.len()` bytes of the range `cursor` reads.
fn fill(
    cursor: &mut Cursor,
    out: &mut [u8],
    extents: Option<&ExtentList>,
    store: &crate::blobs::Blobs,
) -> Result<()> {
    let mut at = 0;
    while at < out.len() {
        let n = cursor.read(&mut out[at..], extents, store)?;
        if n == 0 {
            return Err(StoreError::stored_data("stored byte range missing"));
        }
        at += n;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
