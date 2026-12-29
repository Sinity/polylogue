//! Input bytes are encoded once, off the writer thread; the writer appends
//! that encoding to its segment. An encoding is held in memory, up to
//! [`MEMORY_ENCODING`] each and [`MEMORY_ENCODINGS`] together; a larger one,
//! or one past that total, is kept in one staged file, so memory stays
//! bounded. Bytes whose caller expects more than [`MEMORY_ENCODING`] are
//! encoded straight into their staged file, and the segment writer places
//! that file's blocks in the segment by reference where the file system
//! shares extents, so a large original is written once.
use crate::read::RevisionPoint;
use crate::{InFlight, InputKey, Observation, OptionExt as _, Result, StoreError};
use polylogue_model::BlobHash;
use rusqlite::Connection;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// The bytes one step brings, as the blobs that hold them in order. A
/// repeated chunk is there at each of its places and shares one encoding.
#[derive(Clone, Default)]
pub struct PreparedBody {
    parts: Vec<PreparedBytes>,
    /// The hash of the bytes together, where it was taken of them.
    whole: Option<BlobHash>,
}

impl From<PreparedBytes> for PreparedBody {
    fn from(whole: PreparedBytes) -> Self {
        Self {
            whole: Some(whole.hash()),
            parts: vec![whole],
        }
    }
}

impl PreparedBody {
    pub(crate) fn push(&mut self, next: PreparedBytes) {
        self.whole = self.parts.is_empty().then(|| next.hash());
        self.parts.push(next);
    }

    /// Join successive batches of a database snapshot without flattening
    /// their extents or treating the last batch's digest as the whole.
    pub fn extend(&mut self, next: PreparedBody) {
        if self.parts.is_empty() {
            *self = next;
        } else if !next.parts.is_empty() {
            self.whole = None;
            self.parts.extend(next.parts);
        }
    }

    /// The hash of the bytes together, when it is known.
    pub(crate) fn whole(&self) -> Option<BlobHash> {
        self.whole
    }

    pub fn len(&self) -> u64 {
        self.parts.iter().map(PreparedBytes::len).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(crate) fn parts(&self) -> &[PreparedBytes] {
        &self.parts
    }

    /// Read the exact staged bytes for reference discovery before commit.
    /// A record may span many chunks. Only one encoding is open at a time.
    pub fn reader(&self) -> impl std::io::Read + '_ {
        BodyReader {
            parts: self.parts.iter(),
            current: None,
        }
    }

    /// Whether `stored`, as long as this, holds the same bytes. One blob is
    /// open at a time, so a body of any size is compared.
    pub(crate) fn equals(&self, mut stored: impl std::io::Read) -> Result<bool> {
        for part in &self.parts {
            if !same_bytes(part.reader()?, &mut stored, part.len())? {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

struct BodyReader<'a> {
    parts: std::slice::Iter<'a, PreparedBytes>,
    current: Option<hashed_blobs::BlobReader>,
}

impl std::io::Read for BodyReader<'_> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        loop {
            if let Some(reader) = &mut self.current {
                let read = reader.read(out)?;
                if read != 0 {
                    return Ok(read);
                }
            }
            let Some(part) = self.parts.next() else {
                return Ok(0);
            };
            self.current = Some(part.reader().map_err(std::io::Error::other)?);
        }
    }
}

/// Whether both readers go on with the same `length` bytes.
fn same_bytes(
    mut a: impl std::io::Read,
    mut b: impl std::io::Read,
    mut length: u64,
) -> Result<bool> {
    let (mut left, mut right) = (vec![0; 64 << 10], vec![0; 64 << 10]);
    while length > 0 {
        let next = length.min(left.len() as u64) as usize;
        a.read_exact(&mut left[..next])?;
        b.read_exact(&mut right[..next])?;
        if left[..next] != right[..next] {
            return Ok(false);
        }
        length -= next as u64;
    }
    Ok(true)
}

/// One step of one input for the archive: what happened to its bytes and
/// the look that found it.
pub struct Store {
    pub input: InputKey,
    pub op: Op,
    pub seen: Option<Observation>,
    /// Releases the producer's memory charge after commit or refusal, or
    /// when dropped unsent.
    pub release: InFlight,
}

/// What a step does to its input. Every step names the newest revision the
/// input was compared with, and is refused when that is no longer the newest:
/// the latest observation says what a location holds now, so a look made
/// before that revision must not be recorded after it.
pub enum Op {
    /// Bytes after the end of the newest revision. Without an observation
    /// they are a later range of the read that stored it, and it grows.
    /// `end_only` is given when no more than the end of the stored bytes was
    /// compared with the file: how many of them were the last time all were.
    Append {
        to: RevisionPoint,
        body: PreparedBody,
        end_only: Option<u64>,
    },
    /// Everything the input holds. An import is named by its bytes, so one
    /// stored before is only seen again, whatever `over` says. `first` says
    /// that the location was not there when last looked at, or never seen.
    Replace {
        over: Option<RevisionPoint>,
        first: bool,
        body: PreparedBody,
    },
    /// Found holding exactly the stored revision `point`, the newest or an
    /// earlier one. `compared` says that every byte was read and agreed;
    /// otherwise the file's facts say so.
    Seen {
        over: RevisionPoint,
        point: RevisionPoint,
        compared: bool,
    },
    /// Found holding only the first `length` bytes of the newest revision.
    Prefix { over: RevisionPoint, length: u64 },
    /// Gone from its location.
    Gone { over: RevisionPoint },
}

impl Op {
    pub(crate) fn body(&self) -> Option<&PreparedBody> {
        match self {
            Self::Append { body, .. } | Self::Replace { body, .. } => Some(body),
            Self::Seen { .. } | Self::Prefix { .. } | Self::Gone { .. } => None,
        }
    }
}

impl Store {
    pub fn new(input: InputKey, op: Op, seen: Option<Observation>) -> Self {
        Self {
            input,
            op,
            seen,
            release: InFlight::default(),
        }
    }

    pub(crate) fn files(&self) -> &[PreparedBytes] {
        self.op.body().map_or(&[], |body| &body.parts)
    }

    /// What must hold before any of its bytes reach a segment.
    pub(crate) fn check(&self, root: &Path) -> Result<()> {
        if self.input.id.is_empty() {
            return Err(StoreError::invalid("stored bytes need an input"));
        }
        let Some(body) = self.op.body() else {
            return self
                .seen
                .is_some()
                .then_some(())
                .or_invalid("a step without bytes needs its observation");
        };
        if body.parts.iter().any(|part| part.owner != root) {
            return Err(StoreError::invalid(
                "a private file belongs to another archive",
            ));
        }
        if self.input.route.is_imported()
            && !(matches!(self.op, Op::Replace { .. })
                && body
                    .whole()
                    .is_some_and(|whole| self.input.id == whole.to_string()))
        {
            return Err(StoreError::invalid(
                "an import must be named by its complete bytes",
            ));
        }
        Ok(())
    }
}

/// Hashes what is read through it.
struct HashingReader<'a, R> {
    reader: R,
    hash: &'a mut blake3::Hasher,
}

impl<R: std::io::Read> std::io::Read for HashingReader<'_, R> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        let read = self.reader.read(out)?;
        self.hash.update(&out[..read]);
        Ok(read)
    }
}

/// The longest import kept as one blob, in bytes.
pub const IMPORT_WHOLE: u64 = 64 << 10;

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
    Memory(Vec<u8>),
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
    /// Takes an encoding another archive wrote from `source` at `offset`. It
    /// is copied first and the copy is checked whole, encoded and decoded.
    pub(crate) fn adopt(
        paths: &crate::paths::HomePaths,
        descriptor: hashed_blobs::EncodedBlob,
        source: &std::fs::File,
        offset: u64,
    ) -> Result<Self> {
        use std::os::unix::fs::FileExt as _;
        let started = Instant::now();
        let limits = hashed_blobs::ReadLimits::default();
        let stored = descriptor.stored_len;
        let held = if stored <= MEMORY_ENCODING {
            let mut bytes = vec![0; stored as usize];
            source.read_exact_at(&mut bytes, offset)?;
            HELD_IN_MEMORY.fetch_add(stored, Ordering::Relaxed);
            Held::Memory(bytes)
        } else {
            let mut staged = tempfile::NamedTempFile::new_in(paths.staging_dir())?;
            let mut bytes = vec![0; 1 << 20];
            let mut at = 0;
            while at < stored {
                let part = (stored - at).min(bytes.len() as u64) as usize;
                source.read_exact_at(&mut bytes[..part], offset + at)?;
                std::io::Write::write_all(&mut staged, &bytes[..part])?;
                at += part as u64;
            }
            HELD_STAGED.fetch_add(stored, Ordering::Relaxed);
            Held::Staged(staged.into_temp_path(), stored)
        };
        // Owns the encoding from here, so a refusal releases it.
        let prepared = Self::new(paths, descriptor, held, started);
        let file = prepared
            .temporary
            .held
            .file(&prepared.owner)
            .map_err(hashed_blobs::Error::Io)?;
        // Frames past the budget are refused here, before any is decoded.
        prepared.descriptor.open(file.try_clone()?, None, limits)?;
        hashed_blobs::Prepared::from_encoded(file, prepared.descriptor.clone(), None, limits)
            .map_err(|error| match error {
                hashed_blobs::Error::Refused(_) => StoreError::BlobCorrupt(prepared.hash()),
                error => error.into(),
            })?;
        Ok(prepared)
    }

    fn new(
        paths: &crate::paths::HomePaths,
        descriptor: hashed_blobs::EncodedBlob,
        held: Held,
        started: Instant,
    ) -> Self {
        Self {
            owner: paths.home().to_path_buf(),
            descriptor,
            temporary: Arc::new(StagedEncoding {
                held,
                preparation: started.elapsed(),
                reported: AtomicBool::new(false),
            }),
        }
    }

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
    pub(crate) fn prepared(&self) -> hashed_blobs::Result<hashed_blobs::Prepared> {
        hashed_blobs::Prepared::from_own_encoding(
            self.temporary
                .held
                .file(&self.owner)
                .map_err(hashed_blobs::Error::Io)?,
            self.descriptor.clone(),
        )
    }
}

impl crate::Archive {
    /// Start a new chunk sequence at each capture boundary. Never reopen
    /// the previous revision's tail. A known short suffix needs no scan.
    pub fn prepare_append(
        &self,
        reader: impl std::io::Read,
        length: Option<u64>,
    ) -> Result<PreparedBody> {
        if length.is_some_and(|n| n <= hashed_blobs::ChunkSizes::default().max() as u64) {
            return self.prepare_bytes(reader).map(PreparedBody::from);
        }
        self.prepare_chunked(reader)
    }

    /// Prepare each distinct content-defined chunk once per body. The
    /// segment writer skips chunks the archive already holds. Preparing
    /// them here keeps the staged body readable before the writer commits.
    pub fn prepare_chunked(&self, reader: impl std::io::Read) -> Result<PreparedBody> {
        let chunker = hashed_blobs::Chunker::plain(hashed_blobs::ChunkSizes::default());
        let mut prepared = std::collections::HashMap::<BlobHash, PreparedBytes>::new();
        let mut body = PreparedBody::default();
        // The chunker emits one chunk even for an empty stream: an empty
        // document keeps its encoded frame, though it has no extent.
        for chunk in chunker.chunks(reader) {
            let chunk = chunk?;
            let hash = BlobHash::of(&chunk);
            let part = match prepared.get(&hash) {
                Some(part) => part.clone(),
                None => self.prepare_bytes(chunk.as_slice())?,
            };
            prepared.insert(hash, part.clone());
            body.push(part);
        }
        Ok(body)
    }

    /// The bytes of an import, which names its input by the hash of them
    /// together. Above [`IMPORT_WHOLE`] they are cut like a captured
    /// document, so an export holding much of an earlier one, or of a
    /// capture, shares its chunks.
    pub fn prepare_import(&self, whole: PreparedBytes) -> Result<PreparedBody> {
        if whole.len() <= IMPORT_WHOLE {
            return Ok(whole.into());
        }
        let mut hash = blake3::Hasher::new();
        let reader = std::io::BufReader::new(whole.reader()?);
        let mut body = self.prepare_chunked(HashingReader {
            reader,
            hash: &mut hash,
        })?;
        if hash.finalize().as_bytes() != &whole.hash().0 {
            return Err(StoreError::BlobCorrupt(whole.hash()));
        }
        body.whole = Some(whole.hash());
        Ok(body)
    }

    /// Encodes bytes for the writer to append.
    pub fn prepare_bytes(&self, reader: impl std::io::Read) -> Result<PreparedBytes> {
        self.prepare_expected(reader, 0)
    }

    /// Encodes bytes of which the caller expects `expected` (a file's
    /// size, a member's declared length), so a large body is encoded
    /// straight into its staged file ([`prepare_write`]).
    pub fn prepare_expected(
        &self,
        mut reader: impl std::io::Read,
        expected: u64,
    ) -> Result<PreparedBytes> {
        prepare_write(self.paths(), expected, |output| {
            std::io::copy(&mut reader, output)?;
            Ok(())
        })
        .map(|(prepared, ())| prepared)
    }
}

/// Stream generated bytes directly into the shared encoding. When the
/// caller expects more than [`MEMORY_ENCODING`] bytes the encoding is
/// written straight into its staged file; otherwise it is encoded in
/// memory and moves to one staged file only if it turns out larger, or
/// past [`MEMORY_ENCODINGS`]. A refusal drops it before anything stores it.
pub fn prepare_write<T>(
    paths: &crate::paths::HomePaths,
    expected: u64,
    write: impl FnOnce(&mut dyn std::io::Write) -> Result<T>,
) -> Result<(PreparedBytes, T)> {
    use std::io::{Read as _, Seek as _};
    let started = Instant::now();
    let directory = paths.staging_dir();
    let preparation = hashed_blobs::Preparation::new(&directory)?;
    if expected > MEMORY_ENCODING {
        let staged = tempfile::NamedTempFile::new_in(&directory)?;
        let mut encoded =
            preparation.plain_writer(staged.as_file().try_clone()?, crate::blobs::LEVEL)?;
        let value = write(&mut encoded)?;
        crate::fault::check("staging.before_finish", "")?;
        let descriptor = encoded.finish()?.descriptor();
        HELD_STAGED.fetch_add(descriptor.stored_len, Ordering::Relaxed);
        let held = Held::Staged(staged.into_temp_path(), descriptor.stored_len);
        return Ok((PreparedBytes::new(paths, descriptor, held, started), value));
    }
    let mut spool = encoding_file(paths.home())?;
    let mut encoded = preparation.plain_writer(spool.try_clone()?, crate::blobs::LEVEL)?;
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
        Held::Memory(bytes)
    } else {
        let mut staged = tempfile::NamedTempFile::new_in(&directory)?;
        std::io::copy(&mut spool, staged.as_file_mut())?;
        HELD_STAGED.fetch_add(descriptor.stored_len, Ordering::Relaxed);
        Held::Staged(staged.into_temp_path(), descriptor.stored_len)
    };
    Ok((PreparedBytes::new(paths, descriptor, held, started), value))
}

/// Where a stored batch's bytes are: its input and revision chain.
#[derive(Debug, Clone)]
pub struct StoredInput {
    pub input: String,
    /// The revision the step stored or names; for one that names none, the
    /// newest.
    pub revision: i64,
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
