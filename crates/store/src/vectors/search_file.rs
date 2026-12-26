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
//! A loaded set maps the file and reads its records there. The records a
//! header counts never change in place: an append writes after them, and
//! any other change writes a new file and renames it.
//!
//! A refused text raises the revision without adding a row, so each refusal
//! has the next load read every stored vector of the space again and write
//! the whole file, although no vector changed.

use super::search::{LoadedVectors, Records, SEARCH_DIMS, record_bytes};
use super::{Space, Vectors};
use crate::archive::Archive;
use crate::{Result, StoreError};
use std::fs::{self, File};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::Arc;

const MAGIC: &[u8; 8] = b"PLGVEC01";
const HEADER_BYTES: usize = 8 + 32 + 4 + 4 + 8 + 8 + 8 + 32;

/// One space's search file. The daemon is its only writer.
pub struct SearchFile {
    path: PathBuf,
    space: Space,
    /// The archive and space the file belongs to.
    identity: [u8; 32],
}

impl SearchFile {
    /// The file of `space` in `archive`, whose identity is `archive_id`
    /// ([`Vectors::archive_id`]); nothing is read yet.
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
            space: space.clone(),
            identity: *identity.finalize().as_bytes(),
        }
    }

    /// The header of a file holding `set`.
    fn header(&self, set: &LoadedVectors) -> Vec<u8> {
        let mut out = [
            &MAGIC[..],
            &self.identity,
            &(set.dims as u32).to_le_bytes(),
            &(set.dims.min(SEARCH_DIMS) as u32).to_le_bytes(),
            &(set.vectors() as u64).to_le_bytes(),
            &set.through().to_le_bytes(),
            &set.revision.to_le_bytes(),
        ]
        .concat();
        let sum = blake3::hash(&out);
        out.extend(sum.as_bytes());
        out
    }

    /// The set the file holds, or `None` when there is no whole file of
    /// this space.
    fn read(&self) -> Option<LoadedVectors> {
        let map = map(&File::open(&self.path).ok()?).ok()?;
        let header = *map.first_chunk::<HEADER_BYTES>()?;
        let number =
            |at: usize| i64::from_le_bytes(header[at..at + 8].try_into().expect("8 bytes"));
        let dims = u32::from_le_bytes(header[40..44].try_into().expect("4 bytes")) as usize;
        let count = usize::try_from(number(48)).ok()?;
        let records = Records::File(HEADER_BYTES, map);
        let set = LoadedVectors::new(&self.space, number(64), dims, records, count, None).ok()?;
        // Its checksum, archive, space and last row must all be this set's.
        (self.header(&set) == header).then_some(set)
    }

    /// The space's vectors in `store`'s snapshot: `held`, or else what the
    /// file holds, with the rows stored since, which are appended to the
    /// file. Each changed row raises the revision by one, so rows as many as
    /// the revision moved are the only change; after any other the snapshot
    /// is read whole into a new file. A file that cannot be written costs
    /// this process the memory and the next start a longer read.
    pub fn bring(
        &self,
        store: &Vectors,
        held: Option<Arc<LoadedVectors>>,
    ) -> Result<Arc<LoadedVectors>> {
        let _read = store.read_transaction()?;
        let revision = store.revision(&self.space)?;
        let base = held.or_else(|| self.read().map(Arc::new));
        if let Some(base) = base.filter(|base| base.revision <= revision) {
            if base.revision == revision {
                return Ok(base);
            }
            if let Some(set) = self.build(store, revision, Some(&base))? {
                return Ok(Arc::new(set));
            }
        }
        let whole = self.build(store, revision, None)?;
        Ok(Arc::new(whole.expect("every row is all that changed")))
    }

    /// The set of `base`'s records and those of the rows stored since, or of
    /// every row without a base. `None` when the rows since are not all that
    /// changed. The records are written as they are read: after those of a
    /// `base` in the file, or else to a new file put in place once whole. A
    /// build that ends early leaves the file holding what it held.
    fn build(
        &self,
        store: &Vectors,
        revision: i64,
        base: Option<&LoadedVectors>,
    ) -> Result<Option<LoadedVectors>> {
        let (through, dims, vectors) = base.map_or((0, 0, 0), |base| {
            (base.through(), base.dims, base.vectors())
        });
        let held = base.map_or(&[][..], |base| {
            &base.records.bytes()[..vectors * record_bytes(dims)]
        });
        let appends = base.is_some_and(|base| matches!(base.records, Records::File(..)));
        let all = |later: usize| {
            base.is_none_or(|base| i64::try_from(later).ok() == revision.checked_sub(base.revision))
        };
        let set = |dims, later: usize, records| {
            LoadedVectors::new(&self.space, revision, dims, records, vectors + later, base)
        };
        let staged = self.path.with_extension("search.new");
        let in_file = || -> Result<Option<LoadedVectors>> {
            fs::create_dir_all(self.path.parent().expect("a file in the index"))?;
            let mut file = File::options()
                .read(true)
                .write(true)
                .create(!appends)
                .truncate(!appends)
                .open(if appends { &self.path } else { &staged })?;
            if !appends {
                file.write_all(&[0; HEADER_BYTES])?;
                file.write_all(held)?;
            }
            file.seek(SeekFrom::Start((HEADER_BYTES + held.len()) as u64))?;
            let mut out = BufWriter::with_capacity(1 << 20, file);
            let (dims, later) = store.write_records(&self.space, through, dims, &mut out)?;
            if !all(later) {
                return Ok(None);
            }
            let mut file = out.into_inner().map_err(|error| error.into_error())?;
            // The header counts only records that reached the disk.
            file.sync_data()?;
            let set = set(dims, later, Records::File(HEADER_BYTES, map(&file)?))?;
            file.rewind()?;
            file.write_all(&self.header(&set))?;
            if !appends {
                fs::rename(&staged, &self.path)?;
            }
            Ok(Some(set))
        };
        let built = in_file();
        if !appends && !matches!(built, Ok(Some(_))) {
            // What an early end leaves of a new file only takes space.
            fs::remove_file(&staged).ok();
        }
        let Err(StoreError::Io(error)) = built else {
            return built;
        };
        crate::log!(warning, "saving the vector search file: {error}");
        let mut records = held.to_vec();
        let (dims, later) = store.write_records(&self.space, through, dims, &mut records)?;
        if !all(later) {
            return Ok(None);
        }
        set(dims, later, Records::Memory(records)).map(Some)
    }
}

fn map(file: &File) -> std::io::Result<memmap2::Mmap> {
    // SAFETY: the daemon is the file's only writer, and it never cuts the
    // file short nor changes the records mapped here.
    #[allow(unsafe_code)]
    unsafe {
        memmap2::Mmap::map(file)
    }
}
