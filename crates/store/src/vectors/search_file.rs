//! The compact search form of one embedding space as a file beside the
//! index (`index/vectors/<space>.search`), so a daemon start reads half a
//! kilobyte a vector instead of every stored f32 value. It is derived from
//! `vectors.db` and only ever follows it: a missing, torn or foreign file is
//! read as absent and written again from the store.
//!
//! The file is a header and fixed-size records in `vector` row order. The
//! header names the store state the records describe (the last row and the
//! keys' revision) and carries a checksum of itself; it is written after
//! the records it counts are synced, so a crash leaves records the header
//! does not count, which the next append overwrites.
//!
//! A loaded set maps the file and reads its records' values there. The
//! records a header counts never change in place: an append writes after
//! them, and any other change writes a new file and renames it.

use super::Space;
use super::search::{HASH_BYTES, LoadedVectors, Record};
use crate::Result;
use crate::archive::Archive;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::Arc;

const MAGIC: &[u8; 8] = b"PLGVEC01";
const HEADER_BYTES: usize = 8 + 32 + 4 + 4 + 8 + 8 + 8 + 32;

/// What a search file holds.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Held {
    /// Values in each stored vector, and in each record.
    dims: u32,
    search_dims: u32,
    records: u64,
    /// The `vector` row of the last record.
    through: i64,
    revision: i64,
}

/// One space's search file. The daemon is its only writer.
pub struct SearchFile {
    path: PathBuf,
    /// The archive and space the file belongs to.
    identity: [u8; 32],
    held: Option<Held>,
}

fn record_bytes(search_dims: usize) -> usize {
    8 + 1 + HASH_BYTES + 4 + search_dims
}

impl SearchFile {
    /// The file of `space` in `archive`, whose identity is `archive_id`
    /// ([`super::Vectors::archive_id`]); nothing is read yet.
    pub fn of(archive: &Archive, archive_id: &str, space: &Space) -> Self {
        let name = blake3::hash(space.name.as_bytes()).to_hex();
        let mut identity = blake3::Hasher::new();
        identity.update(archive_id.as_bytes());
        identity.update(&[0]);
        identity.update(space.name.as_bytes());
        Self {
            path: archive
                .paths
                .search_vectors(&format!("{}.search", &name.as_str()[..16])),
            identity: *identity.finalize().as_bytes(),
            held: None,
        }
    }

    fn header(&self, held: &Held) -> [u8; HEADER_BYTES] {
        let mut out = [0u8; HEADER_BYTES];
        let mut at = 0;
        let mut put = |bytes: &[u8]| {
            out[at..at + bytes.len()].copy_from_slice(bytes);
            at += bytes.len();
        };
        put(MAGIC);
        put(&self.identity);
        put(&held.dims.to_le_bytes());
        put(&held.search_dims.to_le_bytes());
        put(&held.records.to_le_bytes());
        put(&held.through.to_le_bytes());
        put(&held.revision.to_le_bytes());
        let sum = blake3::hash(&out[..HEADER_BYTES - 32]);
        out[HEADER_BYTES - 32..].copy_from_slice(sum.as_bytes());
        out
    }

    /// The header's content when it is this file's and whole.
    fn parse(&self, header: &[u8; HEADER_BYTES]) -> Option<Held> {
        let body = &header[..HEADER_BYTES - 32];
        if &body[..8] != MAGIC
            || body[8..40] != self.identity
            || blake3::hash(body).as_bytes() != &header[HEADER_BYTES - 32..]
        {
            return None;
        }
        let u32_at = |at: usize| u32::from_le_bytes(body[at..at + 4].try_into().expect("4 bytes"));
        let i64_at = |at: usize| i64::from_le_bytes(body[at..at + 8].try_into().expect("8 bytes"));
        let held = Held {
            dims: u32_at(40),
            search_dims: u32_at(44),
            records: i64_at(48) as u64,
            through: i64_at(56),
            revision: i64_at(64),
        };
        (held.search_dims == held.dims.min(super::SEARCH_DIMS as u32)).then_some(held)
    }

    /// The set the file holds, or `None` when there is no whole file of
    /// this space. A file whose records end early is read as absent.
    pub fn read(&mut self, space: &Space) -> Result<Option<LoadedVectors>> {
        self.held = None;
        let file = match File::open(&self.path) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        // SAFETY: the daemon is the file's only writer, and it never cuts
        // the file short nor changes the records mapped here.
        #[allow(unsafe_code)]
        let map = Arc::new(unsafe { memmap2::Mmap::map(&file) }?);
        let Some(held) = map
            .first_chunk::<HEADER_BYTES>()
            .and_then(|header| self.parse(header))
        else {
            return Ok(None);
        };
        let search_dims = held.search_dims as usize;
        let size = record_bytes(search_dims);
        if (map.len() as u64) < HEADER_BYTES as u64 + held.records * size as u64 {
            return Ok(None);
        }
        let mut extension = LoadedVectors::empty(space)
            .extended(held.revision)
            .expect("an empty set is whole");
        extension.set_dims(held.dims as usize);
        let mut last = 0;
        for number in 0..held.records as usize {
            let start = HEADER_BYTES + number * size;
            let record = &map[start..start + size];
            let id = i64::from_le_bytes(record[..8].try_into().expect("8 bytes"));
            let hash_len = usize::from(record[8]);
            // Records are in row order; anything else is not this format.
            if hash_len > HASH_BYTES || id <= last {
                return Ok(None);
            }
            last = id;
            let scale = f32::from_le_bytes(
                record[9 + HASH_BYTES..13 + HASH_BYTES]
                    .try_into()
                    .expect("4 bytes"),
            );
            let record = Record {
                id,
                hash: &record[9..9 + hash_len],
                scale,
                values: &record[13 + HASH_BYTES..],
            };
            extension.push_mapped(&record, &map, start + 13 + HASH_BYTES, size)?;
        }
        if last != held.through {
            return Ok(None);
        }
        let mut set = extension.finish();
        set.extends = None;
        self.held = Some(held);
        Ok(Some(set))
    }

    /// Brings the file to `set`: appends the records after those it holds
    /// when `set` extended exactly that state, and writes the whole file
    /// otherwise. A set no newer than the file changes nothing, unless it
    /// was read whole from the store because the file's set did not agree
    /// with it (a `vectors.db` put back from an older copy): the store is
    /// what the file follows.
    pub fn save(&mut self, set: &LoadedVectors) -> Result<()> {
        let now = Held {
            dims: set.dims as u32,
            search_dims: set.search_dims() as u32,
            records: set.vectors() as u64,
            through: set.through(),
            revision: set.revision,
        };
        if self
            .held
            .is_some_and(|held| held == now || (!set.reread && held.revision > now.revision))
        {
            return Ok(());
        }
        let appends = self.held.filter(|held| {
            !set.reread
                && set.extends == Some((held.revision, held.records as usize))
                && held.dims == now.dims
                && (held.records == 0 || set.id(held.records as usize - 1) == held.through)
        });
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)?;
        }
        let size = record_bytes(set.search_dims());
        let write = |file: File, from: usize| -> Result<File> {
            let mut out = BufWriter::with_capacity(1 << 20, file);
            for number in from..set.vectors() {
                let record = set.record(number);
                let mut hash = [0u8; HASH_BYTES];
                hash[..record.hash.len()].copy_from_slice(record.hash);
                out.write_all(&record.id.to_le_bytes())?;
                out.write_all(&[record.hash.len() as u8])?;
                out.write_all(&hash)?;
                out.write_all(&record.scale.to_le_bytes())?;
                out.write_all(record.values)?;
            }
            let file = out.into_inner().map_err(|error| error.into_error())?;
            // The header counts only records that reached the disk.
            file.sync_data()?;
            Ok(file)
        };
        match appends {
            Some(held) => {
                let mut file = OpenOptions::new().write(true).open(&self.path)?;
                file.seek(SeekFrom::Start(
                    HEADER_BYTES as u64 + held.records * size as u64,
                ))?;
                let mut file = write(file, held.records as usize)?;
                file.seek(SeekFrom::Start(0))?;
                file.write_all(&self.header(&now))?;
            }
            None => {
                self.held = None;
                let staged = self.path.with_extension("search.new");
                let mut file = File::create(&staged)?;
                file.write_all(&self.header(&now))?;
                write(file, 0)?;
                fs::rename(&staged, &self.path)?;
            }
        }
        self.held = Some(now);
        Ok(())
    }
}
