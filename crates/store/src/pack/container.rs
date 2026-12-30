//! The file itself: head, encodings, manifest and foot.

use super::{Outcome, malformed, refuse};
use crate::Result;
use polylogue_model::BlobHash;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::collections::BTreeMap;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::Path;

/// A zstd skippable frame of eight bytes: the name and the version.
pub(super) const HEAD: [u8; 16] = *b"\x50\x2a\x4d\x18\x08\0\0\0PLPACK\0\x01";
/// The start of the foot, a zstd skippable frame of 128 bytes.
pub(super) const FOOT: [u8; 16] = *b"\x50\x2a\x4d\x18\x80\0\0\0PLPACKFT";
pub(super) const FOOT_LENGTH: u64 = 136;
pub(super) const MANIFEST_LIMIT: u64 = 16 << 20;
/// The longest record, with its newline.
pub(super) const RECORD_LIMIT: u64 = (64 << 20) + 1;

/// Where one encoding is in the file, and its hashes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Place {
    pub offset: u64,
    pub stored: u64,
    pub length: u64,
    pub index: BlobHash,
    pub encoded: BlobHash,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GroupKind {
    Inputs,
    Authored,
    Queries,
    Vectors,
    /// Where each byte blob of this file is.
    Catalog,
}

impl GroupKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Inputs => "inputs",
            Self::Authored => "authored",
            Self::Queries => "queries",
            Self::Vectors => "vectors",
            Self::Catalog => "catalog",
        }
    }
}

/// One encoding that holds whole records, one JSON object per line.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Group {
    pub kind: GroupKind,
    pub records: u64,
    pub offset: u64,
    pub stored: u64,
    pub length: u64,
    pub hash: BlobHash,
    pub index: BlobHash,
    pub encoded: BlobHash,
}

impl Group {
    pub fn place(&self) -> Place {
        Place {
            offset: self.offset,
            stored: self.stored,
            length: self.length,
            index: self.index,
            encoded: self.encoded,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Exporter {
    /// The ID of the archive that wrote the pack.
    pub archive: String,
    pub build: String,
    /// Unix ms.
    pub at: i64,
}

/// Evidence the exporter knew of and left out.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Omission {
    pub what: String,
    pub count: u64,
    pub reason: String,
}

impl std::fmt::Display for Omission {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}: {}", self.count, self.what, self.reason)
    }
}

/// By log and recorder, the first and last sequence number carried.
pub type Cut = BTreeMap<GroupKind, BTreeMap<String, (i64, i64)>>;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub format: String,
    pub version: u32,
    /// Names a reader must know to read the pack.
    pub features: Vec<String>,
    pub exporter: Exporter,
    pub cut: Cut,
    /// The packs whose bytes or entries this one builds on.
    pub requires: Vec<BlobHash>,
    pub groups: Vec<Group>,
    /// Records by kind.
    pub counts: BTreeMap<String, u64>,
    pub omissions: Vec<Omission>,
}

/// What decides whether this build reads a manifest at all, so a pack from a
/// later build is refused by what it needs, not by a field it adds.
#[derive(Deserialize)]
struct Needs {
    format: String,
    version: u32,
    features: Vec<String>,
}

/// One open pack whose frame and manifest are whole.
#[derive(Debug)]
pub struct Pack {
    file: File,
    length: u64,
    manifest_place: Place,
    pub manifest: Manifest,
    /// The hash of the manifest's bytes.
    pub id: BlobHash,
}

impl Pack {
    /// Checks head, foot and manifest. Nothing else is read.
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(|source| crate::StoreError::IoAt {
            path: path.to_owned(),
            source,
        })?;
        let length = file.metadata()?.len();
        let head_length = HEAD.len() as u64;
        let foot_at = length
            .checked_sub(FOOT_LENGTH)
            .filter(|at| *at >= head_length)
            .ok_or_else(|| malformed("file", "it is shorter than a head and a foot"))?;
        let mut head = [0; HEAD.len()];
        file.read_exact_at(&mut head, 0)?;
        if head != HEAD {
            return Err(malformed(
                "head",
                if head[..15] == HEAD[..15] {
                    format!("version {}, where this build reads version 1", head[15])
                } else {
                    "it does not start as a pack does".into()
                },
            ));
        }
        let mut foot = [0; FOOT_LENGTH as usize];
        file.read_exact_at(&mut foot, foot_at)?;
        let (start, fields) = foot.split_at(FOOT.len());
        if start != FOOT {
            return Err(malformed("foot", "the file does not end as a pack does"));
        }
        let (numbers, hashes) = fields.split_at(24);
        let number =
            |at: usize| u64::from_le_bytes(numbers[at * 8..][..8].try_into().expect("eight bytes"));
        let hash = |at: usize| {
            BlobHash(
                hashes[at * 32..][..32]
                    .try_into()
                    .expect("thirty-two bytes"),
            )
        };
        let place = Place {
            offset: number(0),
            stored: number(1),
            length: number(2),
            index: hash(1),
            encoded: hash(2),
        };
        if place.offset.checked_add(place.stored) != Some(foot_at) {
            return Err(malformed("foot", "the manifest does not end at the foot"));
        }
        let id = hash(0);
        let bytes = read(&file, foot_at, place, id, MANIFEST_LIMIT, "manifest")?;
        let needs: Needs =
            serde_json::from_slice(&bytes).map_err(|error| malformed("manifest", error))?;
        if needs.format != "polylogue-pack" || needs.version != 1 {
            return Err(malformed(
                "manifest",
                format!("it is {} version {}", needs.format, needs.version),
            ));
        }
        if let Some(feature) = needs
            .features
            .iter()
            .find(|f| !matches!(f.as_str(), super::ENTRY_COMMIT | super::EXTERNAL_REVISION))
        {
            return Err(malformed(
                "manifest",
                format!("it needs the feature {feature:?}, which this build does not know"),
            ));
        }
        let manifest = canonical(&bytes, "manifest")?;
        Ok(Self {
            file,
            length,
            manifest_place: place,
            manifest,
            id,
        })
    }

    /// The bytes of one record group, checked against its hash.
    pub(super) fn group(&self, group: &Group, name: &str) -> Result<Vec<u8>> {
        read(
            &self.file,
            self.manifest_place.offset,
            group.place(),
            group.hash,
            RECORD_LIMIT,
            name,
        )
    }

    /// The parts of the file no group or blob states: head, manifest, foot.
    pub(super) fn frame(&self) -> [(u64, u64); 3] {
        let manifest = self.manifest_place;
        [
            (0, HEAD.len() as u64),
            (manifest.offset, manifest.stored),
            (self.length - FOOT_LENGTH, FOOT_LENGTH),
        ]
    }

    /// The manifest as a blob of its own, named by the pack's ID.
    pub(super) fn manifest_blob(&self) -> super::CatalogBlob {
        let place = self.manifest_place;
        super::CatalogBlob {
            blob: self.id,
            offset: place.offset,
            stored: place.stored,
            length: place.length,
            index: place.index,
            encoded: place.encoded,
        }
    }

    pub(super) fn file(&self) -> &File {
        &self.file
    }
}

/// The directory the open file is found in by its descriptor. Through it the
/// shared reader opens the file that was checked, even if another has taken
/// its path since.
const OPEN_FILES: &str = "/proc/self/fd";

fn extent(file: &File, hash: BlobHash, place: Place) -> hashed_blobs::Extent {
    hashed_blobs::Extent {
        segment: file.as_raw_fd().to_string(),
        offset: place.offset,
        len: place.stored,
        decoded_len: place.length,
        hash: hashed_blobs::Hash(hash.0),
        kind: hashed_blobs::Kind::Plain,
        index_hash: hashed_blobs::Hash(place.index.0),
        encoded_hash: hashed_blobs::Hash(place.encoded.0),
    }
}

/// One whole encoding that must end by `end` and decode to at most `limit`
/// bytes named by `hash`. Lengths are checked before anything is allocated.
fn read(
    file: &File,
    end: u64,
    place: Place,
    hash: BlobHash,
    limit: u64,
    name: &str,
) -> Result<Vec<u8>> {
    within(place, end, name)?;
    if place.length > limit {
        return Err(malformed(
            name,
            format!("{} decoded bytes, where {limit} are allowed", place.length),
        ));
    }
    let bytes = hashed_blobs::Reader::new(OPEN_FILES)
        .read(&[extent(file, hash, place)], None)
        .map_err(|error| encoding_error(error, name))?;
    if BlobHash::of(&bytes) != hash {
        return Err(refuse(
            Outcome::Corrupt,
            name,
            "its bytes have another hash",
        ));
    }
    Ok(bytes)
}

/// The bytes of a blob that holds nothing but the values of vectors.
pub(super) fn values(pack: &Pack, blob: &super::CatalogBlob) -> Result<Vec<u8>> {
    let name = format!("blob {}", blob.blob);
    let end = pack.manifest_place.offset;
    let bytes = read(
        &pack.file,
        end,
        blob.place(),
        blob.blob,
        RECORD_LIMIT,
        &name,
    )?;
    let (values, rest) = bytes.as_chunks::<4>();
    if !rest.is_empty() || values.iter().any(|v| !f32::from_le_bytes(*v).is_finite()) {
        return Err(malformed(
            name,
            "it holds something else than finite numbers",
        ));
    }
    Ok(bytes)
}

/// Refuses an encoding that starts in the head or ends after `end`.
pub(super) fn within(place: Place, end: u64, name: &str) -> Result<()> {
    let stop = place.offset.checked_add(place.stored);
    if place.offset < HEAD.len() as u64 || stop.is_none_or(|stop| stop > end) {
        return Err(malformed(name, "it lies outside the pack's blobs"));
    }
    Ok(())
}

pub(super) fn encoding_error(error: hashed_blobs::Error, name: &str) -> crate::StoreError {
    match error {
        // The segment name in the shared error is this process's descriptor.
        hashed_blobs::Error::Corrupt { what, .. } => refuse(Outcome::Corrupt, name, what),
        hashed_blobs::Error::Refused(what) => malformed(name, what),
        error => error.into(),
    }
}

/// Reads one JSON value, which must be written the one way a pack writes it:
/// every field present, absent facts as null, no unknown field, sorted.
pub(super) fn canonical<T: DeserializeOwned + Serialize>(bytes: &[u8], name: &str) -> Result<T> {
    let value: T = serde_json::from_slice(bytes).map_err(|error| malformed(name, error))?;
    let again = canonical_json::canonical_json(&value).map_err(|error| malformed(name, error))?;
    if again != bytes {
        return Err(malformed(name, "it is not in canonical form"));
    }
    Ok(value)
}
