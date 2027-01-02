//! Product hash lookup over immutable extents in the shared segment container.
use crate::ResultExt as _;
use crate::row::Rows as _;
use crate::{Result, StoreError};
use polylogue_model::BlobHash;
use rusqlite::{Connection, OpenFlags};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// The catalog belongs to Polylogue; the shared reader only knows extents.
pub struct Blobs {
    root: PathBuf,
    catalog: PathBuf,
    connection: Mutex<Option<Connection>>,
    #[cfg(any(test, feature = "fixture"))]
    bytes_read: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

impl std::fmt::Debug for Blobs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Blobs")
            .field("root", &self.root)
            .field("catalog", &self.catalog)
            .finish_non_exhaustive()
    }
}

impl Blobs {
    pub(crate) fn new(root: PathBuf, catalog: PathBuf) -> Self {
        Self {
            root,
            catalog,
            connection: Mutex::new(None),
            #[cfg(any(test, feature = "fixture"))]
            bytes_read: Default::default(),
        }
    }

    /// Decoded segment bytes delivered by this catalog's readers in a fixture.
    #[cfg(any(test, feature = "fixture"))]
    pub fn bytes_read(&self) -> u64 {
        self.bytes_read.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn count_bytes(&self, reader: hashed_blobs::BlobReader) -> super::BlobReader {
        #[cfg(any(test, feature = "fixture"))]
        {
            super::BlobReader::new(reader, self.bytes_read.clone())
        }
        #[cfg(not(any(test, feature = "fixture")))]
        {
            reader
        }
    }

    #[cfg(test)]
    pub(super) fn catalog_open(&self) -> bool {
        self.connection.lock().unwrap().is_some()
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The archive's current manifest, when the original needed conversion.
    pub fn bundle_manifest(&self, input: &str, chain: i64) -> Result<Option<Vec<u8>>> {
        let conn = open_catalog(&self.catalog)?;
        Ok(conn.query_row(
            "SELECT bundle_manifest FROM inputs.chain WHERE input=?1 AND number=?2",
            rusqlite::params![input, chain],
            |row| row.get(0),
        )?)
    }

    pub fn extent(&self, hash: &hashed_blobs::Hash) -> Result<hashed_blobs::Extent> {
        let _timing: crate::timing::TimedStageTimer =
            crate::timing::start_stage(crate::timing::TimedStage::BlobCatalog);
        let mut slot = self
            .connection
            .lock()
            .or_internal("blob catalog lock poisoned")?;
        if slot.is_none() {
            *slot = Some(open_catalog(&self.catalog)?);
        }
        load_extent(slot.as_ref().expect("opened catalog"), hash)?
            .ok_or_else(|| StoreError::NotFound(format!("blob {}", BlobHash(hash.0))))
    }

    pub fn read(&self, hash: &hashed_blobs::Hash) -> Result<super::BlobReader> {
        let extent = self.extent(hash)?;
        Ok(self.count_bytes(hashed_blobs::Reader::new(&self.root).open(&[extent], None)?))
    }

    pub fn read_range(
        &self,
        hash: &hashed_blobs::Hash,
        offset: u64,
        length: u64,
    ) -> Result<Vec<u8>> {
        let extent = self.extent(hash)?;
        Ok(hashed_blobs::Reader::new(&self.root).read_range(&[extent], offset, length, None)?)
    }

    /// Check each committed extent without changing stored bytes.
    #[cfg(test)]
    pub fn scan(&self) -> Result<Vec<hashed_blobs::Mismatch>> {
        let conn = open_catalog(&self.catalog)?;
        let mut statement = conn.prepare("SELECT location FROM inputs.blob ORDER BY hash")?;
        let mut rows = statement.query([])?;
        let reader = hashed_blobs::Reader::new(&self.root);
        let mut mismatches = Vec::new();
        while let Some(row) = rows.next()? {
            let bytes: Vec<u8> = row.get(0)?;
            let extent = hashed_blobs::Extent::decode(&bytes)?;
            mismatches.extend(reader.scan(&[extent]));
        }
        Ok(mismatches)
    }

    pub fn read_plain(
        &self,
        hash: &hashed_blobs::Hash,
        expected: u64,
        check: impl FnMut() -> hashed_blobs::Result<()> + Send + 'static,
    ) -> Result<super::BlobReader> {
        self.read_plain_extent(self.extent(hash)?, hash, expected, check)
    }

    pub(super) fn read_plain_extent(
        &self,
        extent: hashed_blobs::Extent,
        hash: &hashed_blobs::Hash,
        expected: u64,
        check: impl FnMut() -> hashed_blobs::Result<()> + Send + 'static,
    ) -> Result<super::BlobReader> {
        if &extent.hash != hash
            || extent.kind != hashed_blobs::Kind::Plain
            || extent.decoded_len != expected
        {
            return Err(StoreError::BlobCorrupt(BlobHash(hash.0)));
        }
        Ok(
            self.count_bytes(hashed_blobs::Reader::new(&self.root).open_checked(
                &[extent],
                None,
                check,
            )?),
        )
    }

    pub fn verify_plain<E: From<StoreError>>(
        &self,
        hash: &hashed_blobs::Hash,
        expected: u64,
        mut visit: impl FnMut(&[u8]) -> std::result::Result<(), E>,
    ) -> std::result::Result<hashed_blobs::VerificationStats, E> {
        use std::io::Read;
        let mut reader = self.read_plain(hash, expected, || Ok(()))?;
        let mut digest = blake3::Hasher::new();
        let mut buffer = vec![0; 64 << 10];
        loop {
            let count = reader.read(&mut buffer).map_err(StoreError::from)?;
            if count == 0 {
                break;
            }
            digest.update(&buffer[..count]);
            visit(&buffer[..count])?;
        }
        if digest.finalize().as_bytes() != &hash.0 {
            return Err(StoreError::BlobCorrupt(BlobHash(hash.0)).into());
        }
        Ok(reader.stats())
    }
}

/// A read-only connection with the catalog (`inputs.db`) attached as `inputs`.
fn open_catalog(catalog: &Path) -> Result<Connection> {
    let conn = Connection::open_with_flags(
        ":memory:",
        OpenFlags::SQLITE_OPEN_READ_WRITE
            | OpenFlags::SQLITE_OPEN_NO_MUTEX
            | OpenFlags::SQLITE_OPEN_URI,
    )?;
    crate::source::attach_readonly(&conn, catalog, crate::source::ArchiveSchema::Inputs)?;
    Ok(conn)
}

/// The extent descriptor of a blob, from `inputs.blob` on a connection
/// with `inputs.db` attached.
pub(crate) fn load_extent(
    conn: &Connection,
    hash: &hashed_blobs::Hash,
) -> Result<Option<hashed_blobs::Extent>> {
    let bytes: Option<Vec<u8>> = conn.value(
        "SELECT location FROM inputs.blob WHERE hash=?1",
        [hash.0.as_slice()],
    )?;
    bytes
        .map(|bytes| hashed_blobs::Extent::decode(&bytes).map_err(StoreError::from))
        .transpose()
}

/// Catalogs an extent, or checks the already recorded extent for the hash.
pub(crate) fn insert_extent(conn: &Connection, extent: &hashed_blobs::Extent) -> Result<bool> {
    let inserted = conn.execute(
        "INSERT INTO inputs.blob(hash,length,stored_length,location) VALUES (?1,?2,?3,?4)
         ON CONFLICT(hash) DO NOTHING",
        rusqlite::params![
            extent.hash.0.as_slice(),
            extent.decoded_len as i64,
            extent.len as i64,
            extent.encode()
        ],
    )? > 0;
    if !inserted
        && !load_extent(conn, &extent.hash)?
            .is_some_and(|old| old.decoded_len == extent.decoded_len)
    {
        return Err(StoreError::BlobCorrupt(BlobHash(extent.hash.0)));
    }
    Ok(inserted)
}

/// Records how far the segment `segment` is committed, in the transaction
/// that stores the extents written up to `length`; a new segment's row first
/// appears here. The committed length only grows: the segment is cut back to
/// it when a writer opens, so an earlier length recorded over a later one
/// would cut off bytes committed rows name.
pub(crate) fn record_committed_end(conn: &Connection, segment: &str, length: u64) -> Result<()> {
    let length = crate::to_i64(length, "segment exceeds archive address space")?;
    let kept: i64 = conn.query_row(
        "INSERT INTO inputs.segment_file(name,committed_length) VALUES (?1,?2)
         ON CONFLICT(name) DO UPDATE SET committed_length=max(committed_length,excluded.committed_length)
         RETURNING committed_length",
        rusqlite::params![segment, length],
        |row| row.get(0),
    )?;
    if kept != length {
        return Err(crate::StoreError::internal(format!(
            "the segment's committed length would move back from {kept} to {length}"
        )));
    }
    Ok(())
}
