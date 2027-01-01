use super::*;
use crate::read::limit::ReadLimit;
use crate::row::{Rows as _, row};
use polylogue_model::LockExt;
use rusqlite::{OpenFlags, params};
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::sync::Mutex;

/// Budget for one chain's catalog pages and prefetched extent descriptors.
pub const CHAIN_CACHE_KIB: u64 = CATALOG_CACHE_KIB + 128;
// The hash index and the extent walk share this cache. Keeping the hot
// leaves of both avoids fetching the same pages throughout a long scan.
const CATALOG_CACHE_KIB: u64 = 2 * 1024;
const BATCH: i64 = 128;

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
    snapshot: Mutex<Option<Snapshot>>,
    catalog: PathBuf,
    input: String,
    chain: i64,
    start: u64,
    length: u64,
    loaded: blake3::Hash,
}

#[derive(Debug)]
pub(super) struct Snapshot {
    pub(super) conn: Connection,
    page: Vec<ExtentRow>,
    listing: Option<Vec<ChainExtent>>,
}

impl Snapshot {
    fn new(conn: Connection) -> Self {
        Self {
            conn,
            page: Vec::new(),
            listing: None,
        }
    }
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
        const PAGE = "SELECT e.chain_offset AS offset,e.length,e.blob,e.blob_offset,b.length AS size,
                b.location AS storage
            FROM inputs.extent e JOIN inputs.blob b ON b.hash=e.blob
            WHERE e.input=?1 AND e.chain=?2 AND e.chain_offset<?4
              AND e.chain_offset>=coalesce((
                SELECT a.chain_offset FROM inputs.extent a JOIN inputs.blob b ON b.hash=a.blob
                WHERE a.input=?1 AND a.chain=?2 AND a.chain_offset<=?3
                ORDER BY a.chain_offset DESC LIMIT 1
              ), ?3)
            ORDER BY e.chain_offset LIMIT ?5";
        const RANGE = "SELECT e.chain_offset AS offset,e.length,e.blob,e.blob_offset,b.length AS size,
                CASE WHEN ?5 THEN b.location END AS storage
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
        listing: Option<&mut Vec<ChainExtent>>,
    ) -> Result<(Self, Option<BlobHash>)> {
        let _timing: crate::timing::TimedStageTimer =
            crate::timing::start_stage(crate::timing::TimedStage::BlobCatalog);
        let Range { start, end: length } = range;
        let checked = check(conn, input, chain, start, length, listing)?;
        Ok((
            Self {
                snapshot: Mutex::new(None),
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
    pub(super) fn begin_read(&self, conn: Connection, listing: Option<Vec<ChainExtent>>) {
        *self.snapshot.locked() = Some(Snapshot {
            listing,
            ..Snapshot::new(conn)
        });
    }

    #[cfg(test)]
    pub(super) fn connection(&self) -> std::sync::MutexGuard<'_, Option<Snapshot>> {
        self.snapshot.lock().unwrap()
    }

    /// Closes the snapshot and discards the rows read on it.
    pub fn release(&self) {
        self.snapshot.locked().take();
    }

    /// Every extent covering the loaded range, in order, cut to the
    /// range's end.
    pub fn extents(&self) -> Result<Vec<super::ChainExtent>> {
        let _timing: crate::timing::TimedStageTimer =
            crate::timing::start_stage(crate::timing::TimedStage::BlobCatalog);
        let mut extents = Vec::new();
        let mut slot =
            crate::ResultExt::or_internal(self.snapshot.lock(), "stored extents lock poisoned")?;
        let conn = match slot.take() {
            Some(Snapshot {
                listing: Some(checked),
                ..
            }) => return Ok(checked),
            Some(snapshot) => snapshot.conn,
            None => open(&self.catalog)?,
        };
        self.recheck(&conn, Some(&mut extents))?;
        Ok(extents)
    }

    pub(super) fn widen(&self, start: u64) -> Result<Option<StoredChain>> {
        if start >= self.start {
            return Ok(None);
        }
        let conn = match self.snapshot.locked().take() {
            Some(snapshot) => snapshot.conn,
            None => self.reopen()?,
        };
        StoredChain::open_on(
            conn,
            &self.catalog,
            &self.input,
            self.chain,
            start..self.length,
        )
        .map(Some)
    }

    /// The extent holding byte `at`. A forward reader consumes the page
    /// before the next query. A window starting elsewhere seeks a new page.
    pub fn select(&self, at: u64, end: u64) -> Result<Extent> {
        if at < self.start || end > self.length {
            return Err(StoreError::stored_data("read outside checked extent range"));
        }
        let mut slot =
            crate::ResultExt::or_internal(self.snapshot.lock(), "stored extents lock poisoned")?;
        if let Some(snapshot) = slot.as_ref()
            && let Some(row) = predecessor(&snapshot.page, at)
            && row.covers(at)
        {
            return row.extent();
        }
        let _timing: crate::timing::TimedStageTimer =
            crate::timing::start_stage(crate::timing::TimedStage::BlobCatalog);
        if slot.is_none() {
            *slot = Some(Snapshot::new(self.reopen()?));
        }
        let snapshot = slot.as_mut().expect("opened above");
        snapshot.page.clear();
        let _flow = snapshot.conn.each(
            &ExtentRow::PAGE,
            params![self.input, self.chain, at as i64, end as i64, BATCH],
            |row| {
                snapshot.page.push(row);
                Ok(ControlFlow::Continue(()))
            },
        )?;
        let row = predecessor(&snapshot.page, at).or_stored("stored extent missing")?;
        if !row.covers(at) {
            return Err(StoreError::stored_data("stored extent gap"));
        }
        row.extent()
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

fn predecessor(page: &[ExtentRow], at: u64) -> Option<&ExtentRow> {
    let after = page.partition_point(|row| row.offset <= at);
    page.get(after.checked_sub(1)?)
}

impl ExtentRow {
    fn covers(&self, at: u64) -> bool {
        self.offset
            .checked_add(self.length)
            .is_some_and(|end| end > at)
    }

    fn extent(&self) -> Result<Extent> {
        Ok(Extent {
            offset: self.offset,
            length: self.length,
            hash: hashed_blobs::Hash(self.blob),
            blob_offset: self.blob_offset,
            size: self.size,
            storage: hashed_blobs::Extent::decode(
                self.storage
                    .as_deref()
                    .or_stored("missing blob storage descriptor")?,
            )?,
        })
    }
}

/// A read-only handle with `inputs.db` attached as `inputs`, under the
/// reading request's limit when there is one.
pub(super) fn open(catalog: &Path) -> Result<Connection> {
    let mut conn = Connection::open_with_flags(
        ":memory:",
        OpenFlags::SQLITE_OPEN_READ_WRITE
            | OpenFlags::SQLITE_OPEN_NO_MUTEX
            | OpenFlags::SQLITE_OPEN_URI,
    )?;
    crate::source::attach_readonly(&conn, catalog, crate::source::ArchiveSchema::Inputs)?;
    conn.busy_timeout(std::time::Duration::from_secs(30))?;
    conn.execute_batch(&format!(
        "PRAGMA inputs.cache_size=-{CATALOG_CACHE_KIB}; PRAGMA mmap_size=0"
    ))?;
    ReadLimit::observe_current(&mut conn)?;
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
    let mut digest = blake3::Hasher::new();
    let mut single = None;
    let mut count = 0u64;
    let mut previous_end = None;
    let _flow = conn.each(
        &ExtentRow::RANGE,
        params![input, chain, length as i64, start as i64, listing.is_some()],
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
                if storage.hash.0 != blob || storage.decoded_len != size {
                    return Err(StoreError::stored_data(
                        "blob descriptor differs from its catalog entry",
                    ));
                }
                let within = len.min(length - offset);
                extents.push(ChainExtent {
                    offset,
                    length: within,
                    blob: (blob_offset == 0 && len == size && within == len)
                        .then_some(BlobHash(blob)),
                    storage,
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
