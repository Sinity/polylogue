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
        // A read under a request or a stop request returns at least every
        // 64 KiB to check it.
        let observed = crate::read::limit::ReadLimit::current().is_some()
            || crate::cancellation::thread_stop().is_some();
        crate::cancellation::check_current()?;
        if out.is_empty() || self.position == self.end {
            return Ok(0);
        }
        if self.left == 0 {
            let extent = extents
                .or_stored("stored byte range missing")?
                .select(self.position, self.end)?;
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
