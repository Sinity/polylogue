//! One fixed-width key and upper-bound record per stored vector.
//! Exact components stay in the reader's snapshot of vectors.db.

use super::bounds;
use crate::{Result, StoreError};
use std::io::Write;

const HASH_BYTES: usize = 32;
const KEY: usize = 8 + 1 + HASH_BYTES;

fn stride(dims: usize) -> usize {
    KEY + if dims <= bounds::MAX_DIMS {
        12 + dims
    } else {
        0
    }
}

pub(super) fn length(count: usize, dims: usize) -> Option<usize> {
    count.checked_mul(stride(dims))
}

pub(super) struct Record<'a> {
    pub id: i64,
    pub hash: &'a [u8],
    pub bound: &'a [u8],
}

pub(super) fn read(bytes: &[u8], number: usize, dims: usize) -> Record<'_> {
    let width = stride(dims);
    let key = &bytes[number * width..][..width];
    let len = usize::from(key[8]).min(HASH_BYTES);
    Record {
        id: i64::from_le_bytes(key[..8].try_into().expect("8 bytes")),
        hash: &key[9..9 + len],
        bound: &key[KEY..],
    }
}

pub(super) fn write(out: &mut impl Write, id: i64, hash: &[u8], bytes: &[u8]) -> Result<()> {
    if hash.len() > HASH_BYTES {
        return Err(StoreError::stored_data(format!(
            "a stored vector names its text by {} bytes, more than a hash has",
            hash.len()
        )));
    }
    let dims = bytes.len() / 4;
    let mut record = Vec::with_capacity(stride(dims));
    record.extend(id.to_le_bytes());
    record.push(hash.len() as u8);
    record.extend(hash);
    record.resize(KEY, 0);
    if dims <= bounds::MAX_DIMS {
        bounds::write(&super::floats(bytes), &mut record);
    }
    out.write_all(&record)?;
    Ok(())
}
