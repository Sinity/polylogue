use super::*;
use std::io::{Read, Seek, SeekFrom};

pub struct ChainReader {
    cursor: Cursor,
    chain: StoredChain,
    store: Arc<Blobs>,
}
impl ChainReader {
    pub(super) fn new(chain: StoredChain, store: Arc<Blobs>) -> Self {
        Self::at(chain, store, 0)
    }

    pub(super) fn at(chain: StoredChain, store: Arc<Blobs>, start: u64) -> Self {
        let cursor = Cursor::range(start, chain.length);
        Self {
            chain,
            store,
            cursor,
        }
    }

    /// Ends the chain's read transaction before a wait; see
    /// [`StoredChain::release`].
    pub fn release(&self) {
        self.chain.release();
    }
}
impl Read for ChainReader {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        self.cursor
            .read(out, self.chain.extents.as_deref(), self.store.as_ref())
            .map_err(std::io::Error::other)
    }
}
pub(super) struct Cursor {
    position: u64,
    end: u64,
    current: Option<super::super::BlobReader>,
    left: u64,
}
impl Cursor {
    pub fn range(position: u64, end: u64) -> Self {
        Self {
            position,
            end,
            current: None,
            left: 0,
        }
    }
    /// Reads the next bytes. The chain's read transaction ends when the
    /// range is read to its end or a read fails.
    pub fn read(
        &mut self,
        out: &mut [u8],
        extents: Option<&ExtentList>,
        store: &Blobs,
    ) -> Result<usize> {
        let read = self.read_open(out, extents, store);
        if (read.is_err() || self.position == self.end)
            && let Some(extents) = extents
        {
            extents.release();
        }
        read
    }
    pub(super) fn read_open(
        &mut self,
        out: &mut [u8],
        extents: Option<&ExtentList>,
        store: &Blobs,
    ) -> Result<usize> {
        self.read_with(out, store, |position, end| {
            extents
                .or_stored("stored byte range missing")?
                .select(position, end)
        })
    }

    fn read_with(
        &mut self,
        out: &mut [u8],
        store: &Blobs,
        select: impl FnOnce(u64, u64) -> Result<extents::Extent>,
    ) -> Result<usize> {
        // A read under a request or a stop request returns at least every
        // 64 KiB to check it.
        let observed = crate::read::limit::ReadLimit::current().is_some()
            || crate::cancellation::thread_stop().is_some();
        crate::cancellation::check_current()?;
        if out.is_empty() || self.position == self.end {
            return Ok(0);
        }
        if self.left == 0 {
            let extent = select(self.position, self.end)?;
            let mut reader =
                store.read_plain_extent(extent.storage, &extent.hash, extent.size, || Ok(()))?;
            reader.seek(SeekFrom::Start(
                extent.blob_offset + self.position - extent.offset,
            ))?;
            self.left =
                (extent.offset + extent.length - self.position).min(self.end - self.position);
            self.current = Some(reader);
        }
        let want = out.len().min(self.left.try_into().unwrap_or(usize::MAX));
        let want = if observed { want.min(65536) } else { want };
        let count = self
            .current
            .as_mut()
            .expect("opened extent")
            .read(&mut out[..want])?;
        if count == 0 {
            return Err(StoreError::stored_data(
                "stored blob ends before its byte range",
            ));
        }
        self.left -= count as u64;
        self.position += count as u64;
        Ok(count)
    }
}

/// Sequential access to a whole chain inside the transaction establishing
/// its mapping. A separate read snapshot cannot see those rows yet.
pub(crate) struct TransactionChain<'a> {
    rows: rusqlite::Rows<'a>,
    blobs: &'a Blobs,
    cursor: Cursor,
}

impl<'a> TransactionChain<'a> {
    pub(crate) fn new(rows: rusqlite::Rows<'a>, blobs: &'a Blobs, length: u64) -> Self {
        Self {
            rows,
            blobs,
            cursor: Cursor::range(0, length),
        }
    }
}

impl Read for TransactionChain<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.cursor
            .read_with(buf, self.blobs, |position, end| {
                let row = self.rows.next()?.or_stored("missing stored extent")?;
                let offset = row.get(0)?;
                let length = row.get(1)?;
                let blob_offset: u64 = row.get(3)?;
                let size = row.get(4)?;
                if offset != position
                    || length == 0
                    || length > end - position
                    || blob_offset
                        .checked_add(length)
                        .is_none_or(|stop| stop > size)
                {
                    return Err(StoreError::stored_data("invalid stored extent bounds"));
                }
                Ok(extents::Extent {
                    offset,
                    length,
                    hash: hashed_blobs::Hash(row.get(2)?),
                    blob_offset,
                    size,
                    storage: hashed_blobs::Extent::decode(row.get::<_, Vec<u8>>(5)?.as_slice())?,
                })
            })
            .map_err(std::io::Error::other)
    }
}
