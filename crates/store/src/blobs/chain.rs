//! A stored chain: one chain's bytes, read through its extent list as it was
//! when the chain was loaded.
use super::{BlobHash, Blobs, Result};
use crate::StoreError;
use crate::{OptionExt as _, ResultExt as _};
use rusqlite::Connection;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

pub(crate) use reader::TransactionChain;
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
    storage: hashed_blobs::Extent,
}

impl ChainExtent {
    /// The same immutable encoded range, including its catalog hashes.
    pub fn same_encoding(&self, other: &Self) -> bool {
        self.storage == other.storage
    }
    pub fn segment(&self) -> &str {
        &self.storage.segment
    }
    pub fn stored_end(&self) -> u64 {
        self.storage.end()
    }
}

impl Blobs {
    /// Check a sequence of immutable whole blobs without decoding them.
    /// The catalog names both the plain bytes and their stored encoding.
    /// Retain only the last segment, even for a highly fragmented input.
    pub fn check_encoded(&self) -> impl FnMut(&ChainExtent) -> Result<u64> + '_ {
        use std::fs::File;
        use std::os::unix::fs::FileExt as _;
        let mut opened: Option<(String, File)> = None;
        let mut bytes = vec![0; 64 << 10];
        move |extent| {
            let stored = &extent.storage;
            if opened
                .as_ref()
                .is_none_or(|(name, _)| name != &stored.segment)
            {
                let file = File::open(self.root().join(&stored.segment))?;
                opened = Some((stored.segment.clone(), file));
            }
            let file = &opened.as_ref().expect("opened segment").1;
            let mut hash = blake3::Hasher::new();
            let mut at = stored.offset;
            while at < stored.end() {
                crate::cancellation::check_current()?;
                let n = (stored.end() - at).min(bytes.len() as u64) as usize;
                file.read_exact_at(&mut bytes[..n], at)?;
                hash.update(&bytes[..n]);
                at += n as u64;
            }
            if hash.finalize().as_bytes() != &stored.encoded_hash.0 {
                return Err(StoreError::BlobCorrupt(BlobHash(stored.hash.0)));
            }
            Ok(stored.len)
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct StoredChain {
    pub length: u64,
    extents: Option<Arc<ExtentList>>,
    single: Option<BlobHash>,
}

impl crate::Archive {
    /// Load a committed chain without holding a snapshot while it waits
    /// to be read. No index or full-text files are needed.
    pub fn stored_chain(&self, input: &str, chain: i64, length: u64) -> Result<StoredChain> {
        let stored = self.open_chain(input, chain, length)?;
        stored.release();
        Ok(stored)
    }

    /// For an immediate read, use the transaction that checked the mapping.
    /// Read to the end or release before waiting or setting the chain aside.
    pub fn open_chain(&self, input: &str, chain: i64, length: u64) -> Result<StoredChain> {
        self.open_chain_range(input, chain, 0..length)
    }

    /// Check only the mapping needed by a reader resuming at a known byte.
    pub fn open_chain_range(
        &self,
        input: &str,
        chain: i64,
        range: Range<u64>,
    ) -> Result<StoredChain> {
        self.chain_snapshot(|conn, catalog| {
            crate::staging::require_range(&conn, input, chain, range.clone())?;
            StoredChain::open_on(conn, catalog, input, chain, range)
        })
    }

    /// Select the latest revision and start reading it on the same archive
    /// snapshot, without holding an index reader during a prefix comparison.
    pub fn open_latest_chain(
        &self,
        input: &str,
    ) -> Result<Option<(crate::read::RevisionPoint, StoredChain)>> {
        self.open_latest_tail(input, u64::MAX)
    }

    /// A comparison needs the entire listing immediately. Collect it during
    /// validation, on the snapshot that selected the revision.
    pub fn open_latest_comparison(
        &self,
        input: &str,
    ) -> Result<Option<(crate::read::RevisionPoint, StoredChain)>> {
        self.latest_chain(input, u64::MAX, Some(Vec::new()))
    }

    /// The last `bytes` of the latest revision, selected and checked together.
    pub fn open_latest_tail(
        &self,
        input: &str,
        bytes: u64,
    ) -> Result<Option<(crate::read::RevisionPoint, StoredChain)>> {
        self.latest_chain(input, bytes, None)
    }

    fn latest_chain(
        &self,
        input: &str,
        bytes: u64,
        mut listing: Option<Vec<ChainExtent>>,
    ) -> Result<Option<(crate::read::RevisionPoint, StoredChain)>> {
        self.chain_snapshot(|conn, catalog| {
            let Some(latest) = crate::read::RevisionPoint::latest(&conn, input)? else {
                return Ok(None);
            };
            let range = latest.length.saturating_sub(bytes)..latest.length;
            let stored =
                StoredChain::capture(&conn, catalog, input, latest.chain, range, listing.as_mut())?;
            stored.begin_read(conn, listing);
            Ok(Some((latest, stored)))
        })
    }

    /// The latest revision of `input`, if the archive holds one.
    pub fn latest_revision(&self, input: &str) -> Result<Option<crate::read::RevisionPoint>> {
        self.chain_snapshot(|conn, _| crate::read::RevisionPoint::latest(&conn, input))
    }

    fn chain_snapshot<T>(&self, read: impl FnOnce(Connection, &Path) -> Result<T>) -> Result<T> {
        let scope = self.scope_token()?;
        self.stop().check()?;
        let stop = self.stop().clone();
        let limit = crate::read::limit::ReadLimit::current();
        if let Some(limit) = &limit {
            limit.bind_scope(scope.clone())?;
        }
        let catalog = self.paths.inputs_db();
        let mut conn = crate::timing::time(crate::timing::TimedStage::BlobCatalog, || {
            extents::open(&catalog)
        })?;
        let read_scope = scope.clone();
        crate::cancellation::interrupt_on(&mut conn, move || {
            stop.check()?;
            read_scope.check()?;
            limit
                .as_ref()
                .map_or(Ok(()), crate::read::limit::ReadLimit::count_and_check)
        })?;
        conn.execute_batch("BEGIN")?;
        let result = read(conn, &catalog)?;
        self.stop().check()?;
        scope.check()?;
        Ok(result)
    }
}

impl StoredChain {
    fn open_on(
        conn: Connection,
        catalog: &Path,
        input: &str,
        chain: i64,
        range: Range<u64>,
    ) -> Result<Self> {
        let stored = Self::load_on(&conn, catalog, input, chain, range)?;
        stored.begin_read(conn, None);
        Ok(stored)
    }

    fn begin_read(&self, conn: Connection, listing: Option<Vec<ChainExtent>>) {
        self.extents
            .as_ref()
            .expect("just loaded")
            .begin_read(conn, listing);
    }

    /// Include earlier bytes if a tail comparison needs a longer record
    /// or turns into a whole comparison. Keep the original tail checked.
    pub fn covering_from(&self, start: u64) -> Result<Self> {
        if let Some(extents) = &self.extents
            && let Some(wider) = extents.widen(start)?
        {
            return Ok(wider);
        }
        Ok(self.clone())
    }

    /// Checks the mapping on the caller's snapshot when it already has one.
    /// `conn` has `inputs.db` attached as `inputs`.
    pub(crate) fn checked_on(
        conn: &Connection,
        catalog: &Path,
        input: &str,
        chain: i64,
        range: Range<u64>,
    ) -> Result<Self> {
        crate::staging::require_range(conn, input, chain, range.clone())?;
        Self::load_on(conn, catalog, input, chain, range)
    }

    pub(crate) fn load_on(
        conn: &Connection,
        catalog: &Path,
        input: &str,
        chain: i64,
        range: Range<u64>,
    ) -> Result<Self> {
        Self::capture(conn, catalog, input, chain, range, None)
    }

    fn capture(
        conn: &Connection,
        catalog: &Path,
        input: &str,
        chain: i64,
        range: Range<u64>,
        listing: Option<&mut Vec<ChainExtent>>,
    ) -> Result<Self> {
        let Range { start, end: length } = range;
        if start > length || length > i64::MAX as u64 {
            return Err(StoreError::stored_data("invalid stored range"));
        }
        let (extents, single) =
            ExtentList::capture(conn, catalog, input, chain, start..length, listing)?;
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
        list.extents()
    }

    /// A complete single file can use the blob store's sequential reader directly.
    pub fn single_file_blob(&self) -> Option<BlobHash> {
        self.single
    }

    /// Read a range-sized result; missing or corrupt selected bytes are errors.
    pub fn read_range(&self, store: &Blobs, start: u64, end: u64) -> Result<Vec<u8>> {
        self.ranges(store).read(start, end)
    }

    /// Read several windows in one operation. Drop before waiting.
    pub fn ranges<'a>(&'a self, store: &'a Blobs) -> ChainRanges<'a> {
        ChainRanges { chain: self, store }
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

/// A scan that may move backwards. A window boundary need not end
/// the checked snapshot, but leaving the scan always does.
pub struct ChainRanges<'a> {
    chain: &'a StoredChain,
    store: &'a Blobs,
}

impl Drop for ChainRanges<'_> {
    fn drop(&mut self) {
        self.chain.release();
    }
}

impl ChainRanges<'_> {
    pub fn read(&self, start: u64, end: u64) -> Result<Vec<u8>> {
        let end = end.min(self.chain.length);
        let length = end.checked_sub(start).or_stored("invalid stored range")?;
        let length = usize::try_from(length).or_stored("stored range exceeds address space")?;
        let mut out = Vec::new();
        out.try_reserve_exact(length)
            .map_err(|e| StoreError::internal(format!("allocate stored range: {e}")))?;
        out.resize(length, 0);
        let mut cursor = Cursor::range(start, end);
        let mut at = 0;
        while at < out.len() {
            let n = cursor.read_open(&mut out[at..], self.chain.extents.as_deref(), self.store)?;
            if n == 0 {
                return Err(StoreError::stored_data("stored byte range missing"));
            }
            at += n;
        }
        Ok(out)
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
