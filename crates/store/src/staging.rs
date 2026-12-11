//! Input bytes are encoded once, off the writer thread; the writer appends
//! that encoding to its segment. An encoding is held in memory, up to
//! [`MEMORY_ENCODING`] each and [`MEMORY_ENCODINGS`] together; a larger one,
//! or one past that total, is kept in one staged file, so memory stays
//! bounded.
use crate::{Result, StoreError};
use polylogue_model::BlobHash;
use rusqlite::Connection;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// One pool batch and the private encodings its new blobs were written to.
pub struct PreparedBatch {
    pub batch: crate::Batch,
    pub files: Vec<PreparedBytes>,
}

/// The largest encoding held in memory rather than in a staged file.
pub const MEMORY_ENCODING: u64 = 64 << 20;

/// The encodings held in memory at once in this process, at most: past it,
/// a new encoding moves to a staged file, so a container of many members
/// prepared before its first commit never holds them all in memory.
pub const MEMORY_ENCODINGS: u64 = 256 << 20;

/// Bytes of encodings held in memory now.
static HELD_IN_MEMORY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Bytes of encodings held in staged files now.
static HELD_STAGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The encoded bytes prepared and not yet released in this process, in
/// memory and in staged files together: what scratch holds now.
pub fn held_bytes() -> u64 {
    HELD_IN_MEMORY.load(Ordering::Relaxed) + HELD_STAGED.load(Ordering::Relaxed)
}

/// One private encoding and the descriptor produced by its encoder. It holds
/// no file descriptor: an in-memory encoding is copied into an anonymous
/// file only while it is read or appended, and a staged one is opened
/// by its name then, so a group of any size holds no descriptor per member.
#[derive(Clone)]
pub struct PreparedBytes {
    pub(crate) owner: std::path::PathBuf,
    descriptor: hashed_blobs::EncodedBlob,
    temporary: Arc<StagedEncoding>,
}

struct StagedEncoding {
    held: Held,
    preparation: Duration,
    reported: AtomicBool,
}

impl Drop for StagedEncoding {
    fn drop(&mut self) {
        match &self.held {
            Held::Memory(bytes) => {
                HELD_IN_MEMORY.fetch_sub(bytes.len() as u64, Ordering::Relaxed);
            }
            Held::Staged(_, length) => {
                HELD_STAGED.fetch_sub(*length, Ordering::Relaxed);
            }
        }
    }
}

/// Where an encoding waits for its append.
enum Held {
    Memory(Arc<[u8]>),
    /// A staged file and its length.
    Staged(tempfile::TempPath, u64),
}

impl Held {
    /// A file holding the encoding, positioned at its start.
    fn file(&self, archive: &Path) -> std::io::Result<std::fs::File> {
        match self {
            Self::Memory(bytes) => {
                use std::io::{Seek as _, Write as _};
                let mut file = encoding_file(archive)?;
                file.write_all(bytes)?;
                file.rewind()?;
                Ok(file)
            }
            Self::Staged(path, _) => std::fs::File::open(path),
        }
    }
}

/// Linux can give the encoder a seekable descriptor backed by memory.
#[cfg(target_os = "linux")]
fn encoding_file(_archive: &Path) -> std::io::Result<std::fs::File> {
    let fd = rustix::fs::memfd_create("polylogue-encoding", rustix::fs::MemfdFlags::CLOEXEC)?;
    Ok(std::fs::File::from(fd))
}

/// Use the archive's scratch directory and unlink before writing any bytes.
#[cfg(not(target_os = "linux"))]
fn encoding_file(archive: &Path) -> std::io::Result<std::fs::File> {
    let directory = crate::paths::HomePaths::of(archive).staging_dir();
    let (file, path) = tempfile::NamedTempFile::new_in(directory)?.into_parts();
    path.close()?;
    Ok(file)
}

impl PreparedBytes {
    pub fn hash(&self) -> BlobHash {
        BlobHash(self.descriptor.hash.0)
    }
    pub fn len(&self) -> u64 {
        self.descriptor.decoded_len
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn reader(&self) -> Result<hashed_blobs::BlobReader> {
        Ok(self.descriptor.open(
            self.temporary.held.file(&self.owner)?,
            None,
            hashed_blobs::ReadLimits::default(),
        )?)
    }
    /// The encoded bytes, for tests that damage them.
    #[cfg(test)]
    pub(crate) fn encoding(&self) -> Vec<u8> {
        use std::io::Read as _;
        let mut bytes = Vec::new();
        self.temporary
            .held
            .file(&self.owner)
            .unwrap()
            .read_to_end(&mut bytes)
            .unwrap();
        bytes
    }
    /// Replaces the encoded bytes, for tests that damage them.
    #[cfg(test)]
    pub(crate) fn replace_encoding(&mut self, bytes: &[u8]) {
        HELD_IN_MEMORY.fetch_add(bytes.len() as u64, Ordering::Relaxed);
        self.temporary = Arc::new(StagedEncoding {
            held: Held::Memory(bytes.into()),
            preparation: self.temporary.preparation,
            reported: AtomicBool::new(false),
        });
    }
    /// Aliases may be held by a parser that also reads the staged encoding.
    pub(crate) fn record_preparation(&self, work: &mut crate::ArchiveWriteWork) {
        if !self.temporary.reported.swap(true, Ordering::Relaxed) {
            work.blobs_prepared += 1;
            work.decoded_bytes_prepared += self.len();
            let seconds = self.temporary.preparation.as_secs_f64();
            work.blob_preparation_seconds += seconds;
            work.longest_blob_preparation_seconds =
                work.longest_blob_preparation_seconds.max(seconds);
        }
    }
    /// The encoding to append, reopened from its staged name: prepared files
    /// stay closed until their append, so a group of any size holds no
    /// descriptor per member. Its preparation computed the descriptor, so
    /// only the length is checked here; the append checks the encoded digest
    /// while it copies, and refuses a changed file.
    pub(crate) fn into_prepared(self) -> hashed_blobs::Result<hashed_blobs::Prepared> {
        hashed_blobs::Prepared::from_own_encoding(
            self.temporary
                .held
                .file(&self.owner)
                .map_err(hashed_blobs::Error::Io)?,
            self.descriptor,
        )
    }
}

impl crate::Archive {
    /// Prepare frames off the writer thread. A group append makes the
    /// bytes durable in the archive.
    pub fn prepare_blob(&self, bytes: &[u8]) -> Result<(crate::NewBlob, Option<PreparedBytes>)> {
        let prepared = self.prepare_bytes(bytes)?;
        Ok((
            crate::NewBlob::whole(prepared.hash(), prepared.len()),
            Some(prepared),
        ))
    }

    /// Prepare bytes an input's source rewrites whole as content-defined
    /// chunks (the shared chunker's default sizes), so a revision that changes
    /// one place stores only the chunks around it: the segment writer skips
    /// chunks the archive holds. Every chunk
    /// is prepared, held or not, so the bytes never depend on a chunk that is
    /// removed before they are stored. Bytes that are one chunk are one blob.
    pub fn prepare_chunked(
        &self,
        reader: impl std::io::Read,
    ) -> Result<(crate::NewBlob, Vec<PreparedBytes>)> {
        let chunker = hashed_blobs::Chunker::plain(hashed_blobs::ChunkSizes::default());
        let mut whole = blake3::Hasher::new();
        let mut size = 0u64;
        let mut chunks = Vec::new();
        let mut files: Vec<PreparedBytes> = Vec::new();
        let mut prepared = std::collections::HashSet::new();
        for chunk in chunker.chunks(reader) {
            let chunk = chunk?;
            whole.update(&chunk);
            size += chunk.len() as u64;
            let hash = BlobHash::of(&chunk);
            if prepared.insert(hash) {
                files.push(self.prepare_bytes(chunk.as_slice())?);
            }
            chunks.push(crate::Chunk {
                hash,
                size: chunk.len() as u64,
            });
        }
        let hash = BlobHash(*whole.finalize().as_bytes());
        if chunks.len() == 1 {
            chunks.clear();
        }
        Ok((crate::NewBlob { hash, size, chunks }, files))
    }

    /// Encode a one-shot stream once, then inspect it through the seekable
    /// decoder. No plaintext scratch file is created.
    pub fn prepare_stream<T>(
        &self,
        reader: impl std::io::Read,
        inspect: impl FnOnce(&mut hashed_blobs::BlobReader) -> Result<T>,
    ) -> Result<(PreparedBytes, T)> {
        let prepared = self.prepare_bytes(reader)?;
        let facts = inspect(&mut prepared.reader()?)?;
        Ok((prepared, facts))
    }

    /// Encodes bytes for the writer to append.
    pub fn prepare_bytes(&self, mut reader: impl std::io::Read) -> Result<PreparedBytes> {
        self.prepare_write(|output| {
            std::io::copy(&mut reader, output)?;
            Ok(())
        })
        .map(|(prepared, ())| prepared)
    }

    /// Stream generated bytes directly into the shared encoding.
    /// An encoding larger than [`MEMORY_ENCODING`] moves to one staged file.
    /// A refusal drops it before anything stores it.
    pub fn prepare_write<T>(
        &self,
        write: impl FnOnce(&mut dyn std::io::Write) -> Result<T>,
    ) -> Result<(PreparedBytes, T)> {
        use std::io::{Read as _, Seek as _};
        let started = Instant::now();
        let directory = self.staging_dir();
        let mut spool = encoding_file(&self.root)?;
        let mut encoded = hashed_blobs::Preparation::new(&directory)?
            .plain_writer(spool.try_clone()?, crate::blobs::LEVEL)?;
        let value = write(&mut encoded)?;
        let descriptor = encoded.finish()?.descriptor();
        spool.rewind()?;
        let in_memory = descriptor.stored_len <= MEMORY_ENCODING
            && HELD_IN_MEMORY
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |held| {
                    (held + descriptor.stored_len <= MEMORY_ENCODINGS)
                        .then_some(held + descriptor.stored_len)
                })
                .is_ok();
        let held = if in_memory {
            let mut bytes = Vec::with_capacity(usize::try_from(descriptor.stored_len).unwrap_or(0));
            if let Err(error) = spool.read_to_end(&mut bytes) {
                HELD_IN_MEMORY.fetch_sub(descriptor.stored_len, Ordering::Relaxed);
                return Err(error.into());
            }
            Held::Memory(bytes.into())
        } else {
            let mut staged = tempfile::NamedTempFile::new_in(&directory)?;
            std::io::copy(&mut spool, staged.as_file_mut())?;
            HELD_STAGED.fetch_add(descriptor.stored_len, Ordering::Relaxed);
            Held::Staged(staged.into_temp_path(), descriptor.stored_len)
        };
        Ok((
            PreparedBytes {
                owner: self.root.clone(),
                descriptor,
                temporary: Arc::new(StagedEncoding {
                    held,
                    preparation: started.elapsed(),
                    reported: AtomicBool::new(false),
                }),
            },
            value,
        ))
    }
}

/// Where a stored batch's bytes are: its input and revision chain.
#[derive(Debug, Clone)]
pub struct StoredInput {
    pub input: String,
    pub chain: i64,
    pub length: u64,
    pub already_stored: bool,
    /// Bytes of this step's blobs that the write added to the archive:
    /// blobs it already held, or another step of the group added, count
    /// nothing.
    pub bytes_written: u64,
}

/// All catalogued extents are on disk. Missing source ranges are detected
/// while constructing a stored chain; no blob can be partly installed.
pub(crate) fn require_range(
    conn: &Connection,
    input: &str,
    chain: i64,
    range: std::ops::Range<u64>,
) -> Result<()> {
    if range.start > range.end {
        return Err(StoreError::stored_data("invalid stored range"));
    }
    let length = crate::source::chain_length(conn, input, chain)?;
    if length.is_none_or(|length| range.end > length) {
        return Err(StoreError::NotFound(format!(
            "stored input {input} chain {chain} range {}..{}",
            range.start, range.end
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
