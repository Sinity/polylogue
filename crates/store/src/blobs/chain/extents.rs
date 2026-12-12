use super::*;
use crate::read::limit::ReadLimit;
use crate::row::{Rows as _, row};
use polylogue_model::LockExt;
use rusqlite::{OpenFlags, params};
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::sync::Mutex;

/// The page cache of one chain's handle. A chain looks its extents up by
/// primary key, a few pages per read; [`CHAIN_CACHE_KIB`] is counted in the
/// loop's reader memory once per parse worker and once per client slot.
pub const CHAIN_CACHE_KIB: u64 = 256;

/// A chain's extent list, read where it is stored through the chain's own
/// read-only handle. The handle holds a read transaction only while the
/// chain's bytes are being read: it starts at load for an immediate read
/// or at the first extent lookup for a detached chain, and
/// closes when a read reaches its end or the reader is about to wait
/// ([`ExtentList::release`]), so a loaded chain that is not being read never
/// pins the write-ahead log. Every transaction first checks that the extents
/// covering the chain's range are the ones checked at load, so a read never
/// joins bytes from two versions of the list.
#[derive(Debug)]
pub(super) struct ExtentList {
    conn: Mutex<Option<Connection>>,
    catalog: PathBuf,
    input: String,
    chain: i64,
    start: u64,
    length: u64,
    loaded: blake3::Hash,
}

pub(super) struct Extent {
    pub offset: u64,
    pub length: u64,
    pub hash: hashed_blobs::Hash,
    pub blob_offset: u64,
    pub size: u64,
    pub storage: hashed_blobs::Extent,
}

row! {
    struct ExtentRow {
        offset: u64,
        length: u64,
        blob: [u8; 32],
        blob_offset: u64,
        size: u64,
        storage: Option<Vec<u8>>,
    }
    statements {
        const AT = "SELECT e.chain_offset AS offset,e.length,e.blob,e.blob_offset,b.length AS size,
                b.location AS storage
            FROM inputs.extent e JOIN inputs.blob b ON b.hash=e.blob
            WHERE e.input=?1 AND e.chain=?2 AND e.chain_offset<=?3
            ORDER BY e.chain_offset DESC LIMIT 1";
        const STORED = "SELECT e.chain_offset AS offset,e.length,e.blob,e.blob_offset,b.length AS size,
                b.location AS storage
            FROM inputs.extent e JOIN inputs.blob b ON b.hash=e.blob
            WHERE e.input=?1 AND e.chain=?2 AND e.chain_offset<?3 AND e.chain_offset+e.length>?4
            ORDER BY e.chain_offset";
        const RANGE = "SELECT e.chain_offset AS offset,e.length,e.blob,e.blob_offset,b.length AS size,
                NULL AS storage
            FROM inputs.extent e JOIN inputs.blob b ON b.hash=e.blob
            WHERE e.input=?1 AND e.chain=?2 AND e.chain_offset<?3 AND e.chain_offset+e.length>?4
            ORDER BY e.chain_offset";
    }
}

/// What one pass over the extents covering a range found.
struct ExtentCheck {
    rows: blake3::Hash,
    single: Option<BlobHash>,
}

impl ExtentList {
    pub(super) fn fingerprint(&self) -> [u8; 32] {
        *self.loaded.as_bytes()
    }

    /// Checks the extents covering the range once: bounds within their
    /// blobs and no overlaps, so a read never selects a different source by
    /// its position. The loaded view retains neither the caller's handle
    /// nor its snapshot.
    pub fn capture(
        conn: &Connection,
        catalog: &Path,
        input: &str,
        chain: i64,
        range: Range<u64>,
    ) -> Result<(Self, Option<BlobHash>)> {
        let _timing = crate::timing::start_stage(crate::timing::TimedStage::BlobCatalog);
        let Range { start, end: length } = range;
        let checked = check(conn, input, chain, start, length, None)?;
        Ok((
            Self {
                conn: Mutex::new(None),
                catalog: catalog.to_path_buf(),
                input: input.to_owned(),
                chain,
                start,
                length,
                loaded: checked.rows,
            },
            checked.single,
        ))
    }

    /// Keep the very snapshot used for capture through the first read.
    pub(super) fn begin_read(&self, conn: Connection) {
        *self.conn.locked() = Some(conn);
    }

    #[cfg(test)]
    pub(super) fn connection(&self) -> std::sync::MutexGuard<'_, Option<Connection>> {
        self.conn.lock().unwrap()
    }

    /// Ends the read transaction, if one is open, and closes the handle with
    /// its page cache and descriptors. The next lookup opens a new one.
    pub fn release(&self) {
        let mut conn = self.conn.locked();
        if let Some(conn) = conn.take() {
            let _ = conn.execute_batch("COMMIT");
        }
    }

    /// Every extent covering the loaded range, in order, cut to the
    /// range's end.
    pub fn extents(&self) -> Result<Vec<super::ChainExtent>> {
        let _timing = crate::timing::start_stage(crate::timing::TimedStage::BlobCatalog);
        let mut extents = Vec::new();
        // A listing needs the descriptors as well as the fingerprint.
        // Collect both from the same rows before exposing the list.
        let mut handle = self
            .conn
            .lock()
            .map_err(|_| crate::StoreError::internal("stored extents lock poisoned"))?;
        let conn = match handle.take() {
            Some(conn) => conn,
            None => open(&self.catalog)?,
        };
        self.recheck(&conn, Some(&mut extents))?;
        Ok(extents)
    }

    /// The extent holding byte `at`.
    pub fn select(&self, at: u64) -> Result<Extent> {
        let _timing = crate::timing::start_stage(crate::timing::TimedStage::BlobCatalog);
        let mut conn = self
            .conn
            .lock()
            .map_err(|_| crate::StoreError::internal("stored extents lock poisoned"))?;
        if conn.is_none() {
            *conn = Some(self.reopen()?);
        }
        let conn = conn.as_ref().expect("opened above");
        let row = conn
            .maybe(&ExtentRow::AT, params![self.input, self.chain, at as i64])?
            .ok_or_else(|| crate::StoreError::stored_data("stored extent missing"))?;
        let extent = Extent {
            offset: row.offset,
            length: row.length,
            hash: hashed_blobs::Hash(row.blob),
            blob_offset: row.blob_offset,
            size: row.size,
            storage: hashed_blobs::Extent::decode(
                &row.storage.or_stored("missing blob storage descriptor")?,
            )?,
        };
        if extent
            .offset
            .checked_add(extent.length)
            .is_none_or(|end| end <= at)
        {
            return Err(crate::StoreError::stored_data("stored extent gap"));
        }
        Ok(extent)
    }

    /// A handle inside a new read transaction whose extents are the ones
    /// checked at load.
    fn reopen(&self) -> Result<Connection> {
        let conn = open(&self.catalog)?;
        conn.execute_batch("BEGIN")?;
        self.recheck(&conn, None)?;
        Ok(conn)
    }

    fn recheck(&self, conn: &Connection, listing: Option<&mut Vec<ChainExtent>>) -> Result<()> {
        let checked = check(
            conn,
            &self.input,
            self.chain,
            self.start,
            self.length,
            listing,
        )?;
        if checked.rows != self.loaded {
            return Err(crate::StoreError::internal(
                "stored extents changed since the chain was loaded",
            ));
        }
        Ok(())
    }
}

/// A read-only handle with `inputs.db` attached as `inputs`, under the
/// reading request's limit when there is one.
pub(super) fn open(catalog: &Path) -> Result<Connection> {
    let conn = Connection::open_with_flags(
        ":memory:",
        OpenFlags::SQLITE_OPEN_READ_WRITE
            | OpenFlags::SQLITE_OPEN_NO_MUTEX
            | OpenFlags::SQLITE_OPEN_URI,
    )?;
    crate::source::attach_readonly(&conn, catalog, crate::source::ArchiveSchema::Inputs)?;
    conn.busy_timeout(std::time::Duration::from_secs(30))?;
    conn.execute_batch(&format!(
        "PRAGMA inputs.cache_size=-{CHAIN_CACHE_KIB}; PRAGMA mmap_size=0"
    ))?;
    ReadLimit::observe_current(&conn)?;
    Ok(conn)
}

/// Checks the extents covering `start..length` and hashes their rows.
fn check(
    conn: &Connection,
    input: &str,
    chain: i64,
    start: u64,
    length: u64,
    mut listing: Option<&mut Vec<ChainExtent>>,
) -> Result<ExtentCheck> {
    let statement = if listing.is_some() {
        &ExtentRow::STORED
    } else {
        &ExtentRow::RANGE
    };
    let mut digest = blake3::Hasher::new();
    let mut single = None;
    let mut count = 0u64;
    let mut previous_end = None;
    let _ = conn.each(
        statement,
        params![input, chain, length as i64, start as i64],
        |ExtentRow {
             offset,
             length: len,
             blob,
             blob_offset,
             size,
             storage,
         }| {
            if len == 0
                || offset.checked_add(len).is_none()
                || blob_offset.checked_add(len).is_none_or(|end| end > size)
                || previous_end.is_some_and(|end| offset < end)
            {
                return Err(crate::StoreError::stored_data(
                    "invalid stored extent bounds",
                ));
            }
            if let Some(extents) = &mut listing {
                let storage = hashed_blobs::Extent::decode(
                    &storage.or_stored("missing blob storage descriptor")?,
                )?;
                let within = len.min(length - offset);
                extents.push(ChainExtent {
                    offset,
                    length: within,
                    blob: (blob_offset == 0 && len == size && within == len)
                        .then_some(BlobHash(blob)),
                    segment: storage.segment,
                });
            }
            previous_end = Some(offset + len);
            for value in [offset, len, blob_offset, size] {
                digest.update(&value.to_le_bytes());
            }
            digest.update(&blob);
            count += 1;
            single =
                (count == 1 && offset == 0 && len == length && size == length && blob_offset == 0)
                    .then_some(BlobHash(blob));
            Ok(ControlFlow::Continue(()))
        },
    )?;
    Ok(ExtentCheck {
        rows: digest.finalize(),
        single,
    })
}

#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<ExtentRow>();
}
