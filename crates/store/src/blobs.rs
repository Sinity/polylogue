//! Inputs and chains over immutable shared segment extents.

use crate::Result;
use polylogue_model::BlobHash;
use std::fs::Metadata;
use std::os::unix::fs::MetadataExt;

#[cfg(any(test, feature = "fixture"))]
mod reader;
#[cfg(not(any(test, feature = "fixture")))]
pub use hashed_blobs::BlobReader;
#[cfg(any(test, feature = "fixture"))]
pub use reader::BlobReader;

mod chain;
#[cfg(test)]
pub(crate) use chain::declared_rows;
pub use chain::{CHAIN_CACHE_KIB, ChainExtent, ChainRanges, ChainReader, StoredChain};

pub(crate) use chain::TransactionChain;
mod segments;
pub use segments::Blobs;
pub(crate) use segments::{insert_extent, load_extent, record_committed_end};

/// zstd level for stored bytes: about 300 MB/s per core.
pub const LEVEL: i32 = 3;

/// What one look at a file found. Equal facts mean nothing is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FileFacts {
    pub device: u64,
    pub inode: u64,
    pub size: u64,
    pub mtime_ns: i128,
    pub ctime_ns: i128,
}

impl FileFacts {
    /// Whether the inode, size and times agree across a possible remount.
    /// This is a discovery hint, since a device change can also mean a
    /// different filesystem at the same path.
    pub fn unchanged_as(&self, other: &Self) -> bool {
        self.inode == other.inode
            && self.size == other.size
            && self.mtime_ns == other.mtime_ns
            && self.ctime_ns == other.ctime_ns
    }

    pub fn of(meta: &Metadata) -> Self {
        let ns = |s: i64, n: i64| i128::from(s) * 1_000_000_000 + i128::from(n);
        Self {
            device: meta.dev(),
            inode: meta.ino(),
            size: meta.size(),
            mtime_ns: ns(meta.mtime(), meta.mtime_nsec()),
            ctime_ns: ns(meta.ctime(), meta.ctime_nsec()),
        }
    }
}

/// Read a committed blob with the shared frame checks.
pub fn read(archive: &rusqlite::Connection, store: &Blobs, hash: &BlobHash) -> Result<Vec<u8>> {
    let extent = load_extent(archive, &hashed_blobs::Hash(hash.0))?
        .ok_or_else(|| crate::StoreError::NotFound(format!("blob {hash}")))?;
    Ok(hashed_blobs::Reader::new(store.root()).read(&[extent], None)?)
}

#[cfg(test)]
mod tests;
