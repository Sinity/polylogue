//! Lays a pack out: blobs as they come, records gathered into groups.

use super::container::{
    Exporter, FOOT, Group, GroupKind, HEAD, MANIFEST_LIMIT, Manifest, Omission, Pack, Place,
    RECORD_LIMIT,
};
use super::records::{CatalogBlob, Record};
use super::{Cut, malformed};
use crate::{Result, StoreError};
use polylogue_model::BlobHash;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// A group ends before it holds this many bytes, unless one record is longer.
const GROUP_BYTES: usize = 1 << 20;
const LEVEL: i32 = 3;

/// Writes one pack beside its final name, which it takes when it is whole
/// and synced.
#[derive(Debug)]
pub struct PackWriter {
    file: tempfile::NamedTempFile,
    path: PathBuf,
    scratch: PathBuf,
    end: u64,
    open: BTreeMap<GroupKind, (Vec<u8>, u64)>,
    groups: Vec<Group>,
    counts: BTreeMap<String, u64>,
    cut: BTreeMap<String, (i64, i64)>,
    witnessed: bool,
    external: bool,
}

impl PackWriter {
    /// `scratch` is a directory for files that are gone when this ends.
    pub fn create(path: &Path, scratch: &Path) -> Result<Self> {
        let directory = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty());
        let mut file = tempfile::Builder::new()
            .prefix(".pack-")
            .tempfile_in(directory.unwrap_or(Path::new(".")))?;
        file.write_all(&HEAD)?;
        Ok(Self {
            file,
            path: path.to_owned(),
            scratch: scratch.to_owned(),
            end: HEAD.len() as u64,
            open: BTreeMap::new(),
            groups: Vec::new(),
            counts: BTreeMap::new(),
            cut: BTreeMap::new(),
            witnessed: false,
            external: false,
        })
    }

    /// Records so far, by kind.
    pub fn counts(&self) -> &BTreeMap<String, u64> {
        &self.counts
    }

    /// Adds one record. A record's blobs can be added before or after it.
    pub fn record(&mut self, record: &Record) -> Result<()> {
        let kind = record.group();
        self.external |= matches!(record, Record::External(original) if original.required);
        let entry = match record {
            Record::Entry(entry) => Some(entry),
            Record::Conflict(conflict) => match &*conflict.record {
                Record::Entry(entry) => Some(entry),
                _ => None,
            },
            _ => None,
        };
        if let Some(entry) = entry {
            self.witnessed |= entry.commit.is_some() || entry.basis.is_some();
            let (first, last) = self
                .cut
                .entry(entry.recorder.clone())
                .or_insert((entry.sequence, entry.sequence));
            *first = entry.sequence.min(*first);
            *last = entry.sequence.max(*last);
        }
        let line = canonical_json::canonical_json(record)
            .map_err(|error| malformed(record.identity(), error))?;
        if line.len() as u64 >= RECORD_LIMIT {
            return Err(StoreError::Conflict(format!(
                "{} takes {} bytes, more than a record of a pack can",
                record.identity(),
                line.len()
            )));
        }
        if self
            .open
            .get(&kind)
            .is_some_and(|(lines, _)| lines.len() + line.len() >= GROUP_BYTES)
        {
            self.close(kind)?;
        }
        let (lines, records) = self.open.entry(kind).or_default();
        lines.extend(line);
        lines.push(b'\n');
        *records += 1;
        *self.counts.entry(record.kind().into()).or_default() += 1;
        Ok(())
    }

    /// Adds a blob's bytes, encoded here.
    pub fn blob(&mut self, bytes: impl Read) -> Result<BlobHash> {
        let (hash, place) = self.encode(bytes)?;
        self.catalog(hash, place)?;
        Ok(hash)
    }

    /// Adds a blob as an archive's segment holds it. A blob is added once.
    pub(super) fn stored(&mut self, extent: &hashed_blobs::Extent, segment: &File) -> Result<()> {
        use std::os::unix::fs::FileExt as _;
        let hash = BlobHash(extent.hash.0);
        if extent.kind != hashed_blobs::Kind::Plain {
            return Err(StoreError::internal(format!("blob {hash} is sealed")));
        }
        let place = Place {
            offset: self.end,
            stored: extent.len,
            length: extent.decoded_len,
            index: BlobHash(extent.index_hash.0),
            encoded: BlobHash(extent.encoded_hash.0),
        };
        let mut digest = blake3::Hasher::new();
        let mut buffer = vec![0; (1 << 20).min(extent.len as usize)];
        let mut at = 0;
        while at < extent.len {
            let part = (extent.len - at).min(buffer.len() as u64) as usize;
            segment.read_exact_at(&mut buffer[..part], extent.offset + at)?;
            digest.update(&buffer[..part]);
            self.file.write_all(&buffer[..part])?;
            at += part as u64;
        }
        if digest.finalize().as_bytes() != &extent.encoded_hash.0 {
            return Err(StoreError::BlobCorrupt(hash));
        }
        self.end += extent.len;
        self.catalog(hash, place)
    }

    fn catalog(&mut self, blob: BlobHash, place: Place) -> Result<()> {
        self.record(&Record::Blob(CatalogBlob {
            blob,
            offset: place.offset,
            stored: place.stored,
            length: place.length,
            index: place.index,
            encoded: place.encoded,
        }))
    }

    fn encode(&mut self, bytes: impl Read) -> Result<(BlobHash, Place)> {
        let prepared =
            hashed_blobs::Preparation::new(&self.scratch)?
                .plain_checked(bytes, LEVEL, || Ok::<_, hashed_blobs::Error>(()))?;
        let descriptor = prepared.descriptor();
        let place = Place {
            offset: self.end,
            stored: descriptor.stored_len,
            length: descriptor.decoded_len,
            index: BlobHash(descriptor.index_hash.0),
            encoded: BlobHash(descriptor.encoded_hash.0),
        };
        let mut encoded = prepared.into_file();
        std::io::Seek::rewind(&mut encoded)?;
        let copied = std::io::copy(&mut encoded, &mut self.file)?;
        if copied != place.stored {
            return Err(StoreError::internal("an encoding has another length"));
        }
        self.end += copied;
        Ok((BlobHash(descriptor.hash.0), place))
    }

    fn close(&mut self, kind: GroupKind) -> Result<()> {
        let Some((lines, records)) = self.open.remove(&kind) else {
            return Ok(());
        };
        let (hash, place) = self.encode(lines.as_slice())?;
        self.groups.push(Group {
            kind,
            records,
            offset: place.offset,
            stored: place.stored,
            length: place.length,
            hash,
            index: place.index,
            encoded: place.encoded,
        });
        Ok(())
    }

    /// Writes manifest and foot, and gives the synced file its name, which
    /// must be free. Answers the pack's ID and size.
    pub fn finish(
        mut self,
        exporter: Exporter,
        mut requires: Vec<BlobHash>,
        omissions: Vec<Omission>,
    ) -> Result<(BlobHash, u64)> {
        while let Some((kind, _)) = self.open.first_key_value() {
            self.close(*kind)?;
        }
        requires.sort_unstable_by_key(|id| id.0);
        requires.dedup();
        let cut = std::mem::take(&mut self.cut);
        let manifest = Manifest {
            format: "polylogue-pack".into(),
            version: 1,
            features: [
                (self.witnessed, super::ENTRY_COMMIT),
                (self.external, super::EXTERNAL_REVISION),
            ]
            .into_iter()
            .filter(|(needed, _)| *needed)
            .map(|(_, feature)| feature.to_owned())
            .collect(),
            exporter,
            cut: if cut.is_empty() {
                Cut::new()
            } else {
                Cut::from([(GroupKind::Inputs, cut)])
            },
            requires,
            groups: std::mem::take(&mut self.groups),
            counts: std::mem::take(&mut self.counts),
            omissions,
        };
        let manifest = canonical_json::canonical_json(&manifest)
            .map_err(|error| malformed("manifest", error))?;
        if manifest.len() as u64 > MANIFEST_LIMIT {
            return Err(StoreError::Conflict(
                "the selection is too large for one pack; export it in parts".into(),
            ));
        }
        let (id, place) = self.encode(manifest.as_slice())?;
        self.file.write_all(&FOOT)?;
        for number in [place.offset, place.stored, place.length] {
            self.file.write_all(&number.to_le_bytes())?;
        }
        for hash in [id, place.index, place.encoded] {
            self.file.write_all(&hash.0)?;
        }
        self.file.as_file().sync_all()?;
        // What was written is what a reader finds.
        if Pack::open(self.file.path())?.id != id {
            return Err(StoreError::internal("the pack does not read back"));
        }
        crate::fault::check("pack.sealed", "")?;
        let size = self.file.as_file().metadata()?.len();
        let directory = self.path.parent().filter(|p| !p.as_os_str().is_empty());
        let directory = directory.unwrap_or(Path::new(".")).to_owned();
        self.file
            .persist_noclobber(&self.path)
            .map_err(|error| StoreError::IoAt {
                path: self.path.clone(),
                source: error.error,
            })?;
        File::open(directory)?.sync_all()?;
        Ok((id, size))
    }
}
