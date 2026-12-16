//! Reading input bytes. Unchanged file facts mean
//! nothing is read. A changed file only extends its chain after the whole
//! stored prefix has been compared.

mod growing;

use crate::CaptureTimes;
pub(crate) use growing::FrozenFile;
use growing::GrowingFile;
use polylogue_store::blobs::{Blobs, ChainExtent, StoredChain};
use polylogue_store::{FileFacts, StoreError, source_read::FileSnapshot};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

/// Reads in 64 KiB parts, checking the thread's stop request and request
/// limit before each ([`polylogue_store::cancellation::check_current`]).
fn read_exact_checked(reader: &mut impl Read, bytes: &mut [u8]) -> io::Result<()> {
    for part in bytes.chunks_mut(65536) {
        polylogue_store::cancellation::check_current().map_err(io::Error::other)?;
        reader.read_exact(part)?;
    }
    Ok(())
}

/// Reads from the file version that was compared. A changed descriptor or
/// path invalidates that comparison, including when the file grew.
pub(crate) fn read_source_range(
    path: &Path,
    start: u64,
    end: u64,
    expected: Option<FileFacts>,
) -> io::Result<(Vec<u8>, polylogue_store::source_read::FileSnapshot)> {
    let mut file = open_source(path)?;
    let metadata = file.metadata()?;
    let facts = FileFacts::of(&metadata);
    if expected.is_some_and(|expected| facts != expected) {
        return Err(source_changed("source file changed before reading"));
    }
    let observed = file_snapshot(&metadata)?;
    file.seek(SeekFrom::Start(start))?;
    let mut bytes = vec![0; (end - start) as usize];
    let result = read_exact_checked(&mut file, &mut bytes);
    polylogue_store::fault::check("read.source_range", &path.to_string_lossy())
        .map_err(io::Error::other)?;
    check_source(&file, path, facts)?;
    result?;
    Ok((bytes, observed))
}

pub(crate) fn check_source(file: &File, path: &Path, expected: FileFacts) -> io::Result<()> {
    let at_path = std::fs::metadata(path);
    if FileFacts::of(&file.metadata()?) != expected
        || at_path
            .as_ref()
            .is_err_and(|e| e.kind() == io::ErrorKind::NotFound)
        || FileFacts::of(&at_path?) != expected
    {
        return Err(source_changed("source file changed during reading"));
    }
    Ok(())
}

fn source_changed(reason: &'static str) -> io::Error {
    io::Error::other(polylogue_store::StoreError::SourceChanged(reason))
}

/// Opens a source file that was found or compared earlier. One gone since
/// (removed, or removed and being written again) is a changed source,
/// looked at again, not a failure to read it.
pub(crate) fn open_source(path: &Path) -> io::Result<File> {
    File::open(path).map_err(|error| {
        if error.kind() == io::ErrorKind::NotFound {
            source_changed("source file disappeared before reading")
        } else {
            error
        }
    })
}

/// Compare the opened file with exactly the archived prefix of `length`
/// bytes, as `compare` does. An unreadable archived prefix cannot establish
/// continuity. Refuse a moving source before returning either comparison
/// result.
pub(crate) fn prefix_matches(
    file: &mut File,
    path: &Path,
    expected: FileFacts,
    length: u64,
    compare: impl FnOnce(&mut File) -> io::Result<bool>,
) -> io::Result<bool> {
    if FileFacts::of(&file.metadata()?) != expected || length > expected.size {
        return Err(source_changed(
            "source file changed before comparing its prefix",
        ));
    }
    let result = compare(file);
    check_source(file, path, expected)?;
    result
}

pub(crate) enum Prefix {
    Matches {
        after_newline: u64,
    },
    Shorter(u64),
    Different,
    /// An ordinary file can be stored whole again. Rollouts report the
    /// archive failure instead of treating it as a different revision.
    Unavailable(StoreError),
}

/// Compare from the start of a plain or decoded stream, leaving any suffix
/// unread. Each complete blob is named by the hash of exactly these bytes.
/// Only a slice needs the corresponding stored bytes, including when EOF
/// reveals a shorter copy after we've already hashed part of a large blob.
pub(crate) fn compare_stream(
    source: &mut impl Read,
    chain: &StoredChain,
    blobs: &Arc<Blobs>,
    work: &mut CaptureTimes,
    mut check_whole: impl FnMut(&ChainExtent) -> polylogue_store::Result<u64>,
) -> io::Result<Prefix> {
    let extents = chain.extents().map_err(io::Error::other)?;
    let mut bytes = vec![0; 1 << 16];
    let mut at = 0;
    let mut after_newline = 0;
    for extent in &extents {
        if extent.offset != at {
            return Ok(Prefix::Unavailable(StoreError::stored_data(
                "stored extent gap",
            )));
        }
        let mut hash = blake3::Hasher::new();
        let mut part = source.take(extent.length);
        while part.limit() > 0 {
            polylogue_store::cancellation::check_current().map_err(io::Error::other)?;
            let n = match part.read(&mut bytes) {
                Ok(0) => break,
                Ok(n) => n,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error),
            };
            work.prefix_bytes += n as u64;
            hash.update(&bytes[..n]);
            if let Some(last) = bytes[..n].iter().rposition(|&byte| byte == b'\n') {
                after_newline = at + last as u64 + 1;
            }
            at += n as u64;
        }
        polylogue_store::cancellation::check_current().map_err(io::Error::other)?;
        let held = at - extent.offset;
        if held == 0 {
            return Ok(Prefix::Shorter(at));
        }
        let expected = match extent.blob {
            Some(blob) if held == extent.length => {
                match check_whole(extent) {
                    Ok(n) => work.prefix_encoded_bytes += n,
                    Err(error) => {
                        polylogue_store::cancellation::check_current().map_err(io::Error::other)?;
                        return Ok(Prefix::Unavailable(error));
                    }
                }
                blob.0
            }
            _ => {
                let mut prior = chain
                    .reader_from(Arc::clone(blobs), extent.offset)
                    .map_err(io::Error::other)?
                    .take(held);
                let mut stored = blake3::Hasher::new();
                let copied = io::copy(&mut prior, &mut stored);
                work.prefix_stored_bytes += held - prior.limit();
                polylogue_store::cancellation::check_current().map_err(io::Error::other)?;
                if let Err(error) = copied {
                    return Ok(Prefix::Unavailable(error.into()));
                }
                if prior.limit() != 0 {
                    return Ok(Prefix::Unavailable(StoreError::stored_data(
                        "short stored extent",
                    )));
                }
                *stored.finalize().as_bytes()
            }
        };
        if *hash.finalize().as_bytes() != expected {
            return Ok(Prefix::Different);
        }
        if held < extent.length {
            return Ok(Prefix::Shorter(at));
        }
    }
    if at != chain.length {
        return Ok(Prefix::Unavailable(StoreError::stored_data(
            "incomplete stored chain",
        )));
    }
    Ok(Prefix::Matches { after_newline })
}

fn compare_stored(
    file: &mut File,
    chain: &StoredChain,
    blobs: &Arc<Blobs>,
    work: &mut CaptureTimes,
) -> io::Result<bool> {
    file.rewind()?;
    let mut lengths = std::collections::HashMap::new();
    let present = |extent: &ChainExtent| {
        if !lengths.contains_key(extent.segment()) {
            let meta = blobs.root().join(extent.segment()).metadata()?;
            if !meta.is_file() {
                return Err(StoreError::stored_data("invalid blob segment"));
            }
            lengths.insert(extent.segment().to_owned(), meta.len());
        }
        if lengths[extent.segment()] < extent.stored_end() {
            return Err(StoreError::stored_data("truncated blob segment"));
        }
        Ok(0)
    };
    match compare_stream(file, chain, blobs, work, present)? {
        Prefix::Matches { .. } => Ok(true),
        Prefix::Different | Prefix::Unavailable(_) => Ok(false),
        Prefix::Shorter(_) => Err(io::ErrorKind::UnexpectedEof.into()),
    }
}

pub(crate) fn compare_prefix(
    file: &mut File,
    mut length: u64,
    mut prior: impl Read,
    mut observed: impl FnMut(u64),
) -> io::Result<bool> {
    file.rewind()?;
    let mut current = [0; 65536];
    let mut previous = [0; 65536];
    while length > 0 {
        let size = length.min(current.len() as u64) as usize;
        read_exact_checked(file, &mut current[..size])?;
        observed(size as u64);
        let available = prior.read_exact(&mut previous[..size]).is_ok();
        polylogue_store::cancellation::check_current().map_err(io::Error::other)?;
        if !available || current[..size] != previous[..size] {
            return Ok(false);
        }
        length -= size as u64;
    }
    Ok(true)
}

pub(crate) fn stored_prefix_intact(
    path: &Path,
    expected: FileFacts,
    chain: StoredChain,
    blobs: &Arc<Blobs>,
    staging: &Path,
    work: &mut CaptureTimes,
) -> io::Result<(bool, Option<FrozenFile>)> {
    let _doing: polylogue_store::activity::ActivityGuard = polylogue_store::activity::doing_on(
        "comparing a source prefix",
        path.display().to_string(),
    );
    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::PermissionDenied => return Ok((false, None)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return Err(source_changed(
                "source file disappeared before comparing its prefix",
            ));
        }
        Err(error) => return Err(error),
    };
    let started = Instant::now();
    let compare = prefix_matches(&mut file, path, expected, chain.length, |file| {
        compare_stored(file, &chain, blobs, work)
    });
    work.prefix_seconds += started.elapsed().as_secs_f64();
    match compare {
        Ok(equal) => Ok((equal, None)),
        Err(error) if changed(&error) => {
            let Some(mut source) = GrowingFile::open(path, expected, staging)? else {
                return Err(error);
            };
            let started = Instant::now();
            let compared = compare_stored(&mut source.file, &chain, blobs, work);
            work.prefix_seconds += started.elapsed().as_secs_f64();
            let snapshot = source.finish(path)?;
            Ok((compared?, snapshot))
        }
        Err(error) => Err(error),
    }
}

/// Trailing window verified on same-inode appends to Polylogue's own
/// append-only spool files.
pub(crate) const OWNED_APPEND_TAIL_BYTES: u64 = 4096;

fn compare_tail(file: &mut File, offset: u64, expected_tail: &[u8]) -> io::Result<bool> {
    file.seek(SeekFrom::Start(offset))?;
    let mut actual = vec![0u8; expected_tail.len()];
    read_exact_checked(file, &mut actual)?;
    Ok(actual == expected_tail)
}

/// Verifies continuity for a live owned append-only spool file by checking
/// only the trailing window of the stored prefix at its exact offset.
/// External transcripts and imported files never call this; they always use
/// [`stored_prefix_intact`].
pub(crate) fn stored_tail_intact(
    path: &Path,
    expected: FileFacts,
    stored_length: u64,
    tail: &[u8],
    staging: &Path,
    work: &mut CaptureTimes,
) -> io::Result<(bool, Option<FrozenFile>)> {
    let _doing: polylogue_store::activity::ActivityGuard =
        polylogue_store::activity::doing_on("comparing a spool tail", path.display().to_string());
    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::PermissionDenied => return Ok((false, None)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return Err(source_changed(
                "source file disappeared before comparing its tail",
            ));
        }
        Err(error) => return Err(error),
    };
    let tail_len = tail.len() as u64;
    let offset = stored_length.saturating_sub(tail_len);
    let started = Instant::now();
    let compare = (|| {
        if FileFacts::of(&file.metadata()?) != expected || stored_length > expected.size {
            return Err(source_changed(
                "source file changed before comparing its tail",
            ));
        }
        let equal = compare_tail(&mut file, offset, tail)?;
        work.prefix_bytes += tail_len;
        check_source(&file, path, expected)?;
        Ok(equal)
    })();
    work.prefix_seconds += started.elapsed().as_secs_f64();
    match compare {
        Ok(equal) => Ok((equal, None)),
        Err(error) if changed(&error) => {
            let Some(mut source) = GrowingFile::open(path, expected, staging)? else {
                return Err(error);
            };
            let started = Instant::now();
            let compared = compare_tail(&mut source.file, offset, tail);
            work.prefix_bytes += tail_len;
            work.prefix_seconds += started.elapsed().as_secs_f64();
            let snapshot = source.finish(path)?;
            Ok((compared?, snapshot))
        }
        Err(error) => Err(error),
    }
}

pub(crate) fn changed(error: &io::Error) -> bool {
    error.get_ref().is_some_and(|error| {
        matches!(
            error.downcast_ref::<polylogue_store::StoreError>(),
            Some(polylogue_store::StoreError::SourceChanged(_))
        )
    })
}

pub(crate) fn freeze_after_growth(
    path: &Path,
    expected: FileFacts,
    staging: &Path,
) -> io::Result<Option<FrozenFile>> {
    match GrowingFile::open(path, expected, staging)? {
        Some(source) => source.finish(path),
        None => Ok(None),
    }
}

pub(crate) struct RangeAfterGrowth {
    pub(crate) data: Vec<u8>,
    pub(crate) observed: FileSnapshot,
    pub(crate) snapshot: Option<FrozenFile>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn read_after_growth<R: Read>(
    path: &Path,
    expected: FileFacts,
    range: std::ops::Range<u64>,
    committed: u64,
    chain: impl FnOnce() -> io::Result<R>,
    staging: &Path,
    work: &mut CaptureTimes,
) -> io::Result<Option<RangeAfterGrowth>> {
    let Some(mut source) = GrowingFile::open(path, expected, staging)? else {
        return Ok(None);
    };
    if committed > 0 {
        let _doing: polylogue_store::activity::ActivityGuard = polylogue_store::activity::doing_on(
            "comparing a source prefix",
            path.display().to_string(),
        );
        let prior = chain()?;
        let started = Instant::now();
        let intact = compare_prefix(&mut source.file, committed, prior, |size| {
            work.prefix_bytes += size;
        });
        work.prefix_seconds += started.elapsed().as_secs_f64();
        if !intact? {
            return Ok(None);
        }
    }
    let observed = source.observed.clone();
    let data = source.read_range(range.start, range.end);
    let snapshot = source.finish(path)?;
    let data = data?;
    Ok(Some(RangeAfterGrowth {
        data,
        observed,
        snapshot,
    }))
}

/// One imported blob, verified once and decoded forward. Only an incomplete
/// record spans parts; consuming a prefix releases that buffer.
pub struct ImportedBlobReader {
    reader: Decoder,
    start: u64,
    pending: Vec<u8>,
}

impl std::fmt::Debug for ImportedBlobReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Imported")
            .field("start", &self.start)
            .finish_non_exhaustive()
    }
}

enum Decoder {
    /// Stored bytes not read yet: nothing is opened before the first read.
    Unopened(
        Box<(
            polylogue_store::blobs::StoredChain,
            std::sync::Arc<polylogue_store::blobs::Blobs>,
            u64,
        )>,
    ),
    Plain(Box<polylogue_store::blobs::BlobReader>),
    Chain(Box<polylogue_store::blobs::ChainReader>),
}

impl Read for Decoder {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if let Self::Unopened(stored) = self {
            let (chain, store, start) = &**stored;
            *self = match chain.single_file_blob().filter(|_| *start == 0) {
                Some(hash) => Self::Plain(Box::new(
                    store
                        .read_plain(&hashed_blobs::Hash(hash.0), chain.length, || Ok(()))
                        .map_err(io::Error::other)?,
                )),
                None => Self::Chain(Box::new(
                    chain
                        .reader_from(std::sync::Arc::clone(store), *start)
                        .map_err(io::Error::other)?,
                )),
            };
        }
        match self {
            Self::Unopened(_) => unreachable!("opened above"),
            Self::Plain(reader) => reader.read(out),
            Self::Chain(reader) => reader.read(out),
        }
    }
}

impl ImportedBlobReader {
    /// A chain's stored bytes from `start` on, opened when they are first
    /// read and decoded forward once.
    pub fn from_chain(
        chain: polylogue_store::blobs::StoredChain,
        store: std::sync::Arc<polylogue_store::blobs::Blobs>,
        start: u64,
    ) -> Self {
        Self {
            reader: Decoder::Unopened(Box::new((chain, store, start))),
            start,
            pending: Vec::new(),
        }
    }

    /// The next parser range, borrowed until the caller consumes its prefix.
    pub fn read_range(&mut self, start: u64, end: u64) -> io::Result<&[u8]> {
        if start != self.start || end < start {
            return Err(io::Error::other(polylogue_store::StoreError::internal(
                "import ranges must advance in parser order",
            )));
        }
        let length = (end - start) as usize;
        if length <= self.pending.len() {
            return Ok(&self.pending[..length]);
        }
        let previous = self.pending.len();
        self.pending.resize(length, 0);
        let read = self.reader.read_exact(&mut self.pending[previous..]);
        // The chain holds no read transaction between two parts.
        if let Decoder::Chain(chain) = &self.reader {
            chain.release();
        }
        read?;
        Ok(&self.pending)
    }

    pub fn consume(&mut self, upto: u64) {
        let consumed = (upto - self.start) as usize;
        if consumed > 0 {
            // Keep only the incomplete suffix, not the allocation of a
            // consumed chunk.
            self.pending = self.pending.split_off(consumed);
        }
        self.start = upto;
    }
}

/// The identity and times of an opened provider file, recorded with the
/// capture read that read it.
pub(crate) fn file_snapshot(
    metadata: &std::fs::Metadata,
) -> std::io::Result<polylogue_store::source_read::FileSnapshot> {
    use polylogue_store::source_read::{FileSnapshot, FileTime};
    use std::os::unix::fs::MetadataExt;
    let time = |seconds, nanos: i64| -> std::io::Result<FileTime> {
        let nanos = u32::try_from(nanos)
            .ok()
            .filter(|nanos| *nanos < 1_000_000_000)
            .ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "provider file has invalid timestamp nanoseconds",
                )
            })?;
        Ok(FileTime { seconds, nanos })
    };
    Ok(FileSnapshot {
        device: metadata.dev(),
        inode: metadata.ino(),
        size: metadata.size(),
        modified: time(metadata.mtime(), metadata.mtime_nsec())?,
        changed: time(metadata.ctime(), metadata.ctime_nsec())?,
    })
}

#[cfg(test)]
mod tests;
