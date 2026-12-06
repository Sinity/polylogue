//! Reading input bytes. Unchanged file facts mean
//! nothing is read. A changed file only extends its chain after the whole
//! stored prefix has been compared.

mod growing;

use crate::FileCaptureWork;
pub(crate) use growing::FrozenFile;
use growing::GrowingFile;
use polylogue_store::{FileFacts, source_read::FileSnapshot};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Instant;

/// Bytes `[start, end)` of a file. A file that shrank below `end` since it
/// was looked at is an error; the next pass sees it as rewritten.
pub fn read_range(path: &Path, start: u64, end: u64) -> io::Result<Vec<u8>> {
    let mut f = File::open(path)?;
    f.seek(SeekFrom::Start(start))?;
    let mut buf = vec![0u8; (end - start) as usize];
    read_exact_checked(&mut f, &mut buf)?;
    Ok(buf)
}

/// Reads in 64 KiB parts, checking the thread's stop request and request
/// limit before each ([`polylogue_store::cancellation::check_current`]).
fn read_exact_checked(reader: &mut impl Read, bytes: &mut [u8]) -> io::Result<()> {
    for part in bytes.chunks_mut(65536) {
        polylogue_store::cancellation::check_current().map_err(io::Error::other)?;
        reader.read_exact(part)?;
    }
    Ok(())
}

/// Reads from the file version the plan compared. A changed descriptor or
/// path invalidates that comparison, including when the file grew.
pub(crate) fn read_source_range(
    path: &Path,
    start: u64,
    end: u64,
    expected: Option<FileFacts>,
) -> io::Result<(Vec<u8>, polylogue_store::source_read::FileSnapshot)> {
    let mut file = File::open(path)?;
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

/// Compare the opened file with exactly the archived prefix. An unreadable
/// archived prefix cannot establish continuity. Refuse a moving source
/// before returning either comparison result.
pub(crate) fn prefix_matches(
    file: &mut File,
    path: &Path,
    expected: FileFacts,
    length: u64,
    prior: impl Read,
    observed: impl FnMut(u64),
) -> io::Result<bool> {
    if FileFacts::of(&file.metadata()?) != expected || length > expected.size {
        return Err(source_changed(
            "source file changed before comparing its prefix",
        ));
    }
    let result = compare_prefix(file, length, prior, observed);
    check_source(file, path, expected)?;
    result
}

fn compare_prefix(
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
    chain: polylogue_store::blobs::StoredChain,
    blobs: &std::sync::Arc<polylogue_store::blobs::Blobs>,
    staging: &Path,
    work: &mut FileCaptureWork,
) -> io::Result<(bool, Option<FrozenFile>)> {
    let _doing = polylogue_store::activity::doing_on(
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
    let compare = prefix_matches(
        &mut file,
        path,
        expected,
        chain.length,
        chain.reader(std::sync::Arc::clone(blobs)),
        |size| work.prefix_bytes += size,
    );
    work.prefix_seconds += started.elapsed().as_secs_f64();
    match compare {
        Ok(equal) => Ok((equal, None)),
        Err(error) if changed(&error) => {
            let Some(mut source) = GrowingFile::open(path, expected, staging)? else {
                return Err(error);
            };
            let started = Instant::now();
            let compared = compare_prefix(
                &mut source.file,
                chain.length,
                chain.reader(std::sync::Arc::clone(blobs)),
                |size| work.prefix_bytes += size,
            );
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
    work: &mut FileCaptureWork,
) -> io::Result<(bool, Option<FrozenFile>)> {
    let _doing =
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

fn changed(error: &io::Error) -> bool {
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
    work: &mut FileCaptureWork,
) -> io::Result<Option<RangeAfterGrowth>> {
    let Some(mut source) = GrowingFile::open(path, expected, staging)? else {
        return Ok(None);
    };
    if committed > 0 {
        let _doing = polylogue_store::activity::doing_on(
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
/// record overlaps parser jobs; consuming a prefix releases that buffer.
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
    /// Stored bytes not read yet. A pass plans every input it parses again
    /// before it reads any, so a plan opens no file until its first job.
    Unopened(
        Box<(
            polylogue_store::blobs::StoredChain,
            std::sync::Arc<polylogue_store::blobs::Blobs>,
        )>,
    ),
    Plain(Box<polylogue_store::blobs::BlobReader>),
    Chain(Box<polylogue_store::blobs::ChainReader>),
}

impl Read for Decoder {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if let Self::Unopened(stored) = self {
            let (chain, store) = &**stored;
            *self = match chain.single_file_blob() {
                Some(hash) => Self::Plain(Box::new(
                    store
                        .read_plain(&hashed_blobs::Hash(hash.0), chain.length, || Ok(()))
                        .map_err(io::Error::other)?,
                )),
                None => Self::Chain(Box::new(chain.reader(std::sync::Arc::clone(store)))),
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
    /// A chain's stored bytes, opened when they are first read.
    pub fn from_chain(
        chain: polylogue_store::blobs::StoredChain,
        store: std::sync::Arc<polylogue_store::blobs::Blobs>,
    ) -> Self {
        Self {
            reader: Decoder::Unopened(Box::new((chain, store))),
            start: 0,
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
        // The next range is read by a later job: the chain holds no read
        // transaction while that job waits in the pool.
        if let Decoder::Chain(chain) = &self.reader {
            chain.release();
        }
        read?;
        Ok(&self.pending)
    }

    pub fn consume(&mut self, upto: u64) {
        let consumed = (upto - self.start) as usize;
        if consumed > 0 {
            // Plans can outlive their jobs' byte reservations. Keep only the
            // incomplete suffix, not the allocation of a consumed chunk.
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
