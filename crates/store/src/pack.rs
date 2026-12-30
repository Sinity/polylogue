//! Packs: archive evidence as one portable file (docs/archive.md: Packs).
//!
//! A pack holds stored encodings laid end to end, a manifest and a foot. The
//! unit of evidence is an entry, named by the archive that recorded it and
//! its sequence number there, so importing is a union of entries: neither
//! the order of packs, nor repetition, nor how entries are divided among
//! packs changes what an archive holds afterwards.

const ENTRY_COMMIT: &str = "entry-commit";
const EXTERNAL_REVISION: &str = "external-revision";

mod authored;
mod container;
mod export;
mod graph;
mod import;
mod records;
mod rows;
pub(crate) mod vectors;
mod writer;

pub(crate) use authored::admit;
pub use container::{Cut, Exporter, Group, GroupKind, Manifest, Omission, Pack, Place};
pub(crate) use export::visit_queries;
pub use export::{Exported, Selection, export_stopped};
pub use graph::Contents;
pub use import::{Imported, PackRecords};
pub use records::{
    Annotation, Body, CatalogBlob, Conflict, Container, Entry, EntryId, Extent, External,
    InputName, Made, Member, Order, PlaceSeen, ProviderCall, Query, QueryVector, Record, Request,
    Run, Step, StepBytes, Vector, VectorFailure,
};
pub(crate) use rows::{held_as_original, readable, resolved};
pub use writer::PackWriter;

/// The manifest retained at admission, addressed by the pack ID.
pub(crate) fn manifest(
    conn: &rusqlite::Connection,
    blobs: &crate::blobs::Blobs,
    id: polylogue_model::BlobHash,
) -> crate::Result<Manifest> {
    container::canonical(&crate::blobs::read(conn, blobs, &id)?, "manifest")
}

/// Whether the file at `path` starts as a pack does. A damaged pack still
/// does, and its import says what is wrong with it. Only a regular file is
/// opened: a pipe would wait for its writer.
pub fn is_pack(path: &std::path::Path) -> bool {
    use std::io::Read as _;
    if !path.metadata().is_ok_and(|found| found.is_file()) {
        return false;
    }
    // All but the version, which the import checks.
    let mut head = [0; container::HEAD.len() - 1];
    std::fs::File::open(path)
        .and_then(|mut file| file.read_exact(&mut head))
        .is_ok_and(|()| container::HEAD.starts_with(&head))
}

/// What importing makes of one record, or of a pack it refuses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Outcome {
    /// New here.
    Accepted,
    /// Already here, and equal.
    Repeated,
    /// Its identity is already here with another record; both are kept.
    Conflicting,
    /// It names a target that is not here yet; it is kept.
    Unresolved,
    /// A required pack or blob is not here.
    Missing,
    /// It breaks the pack format.
    Malformed,
    /// Its bytes do not match their hash.
    Corrupt,
}

impl Outcome {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Accepted => "accepted",
            Self::Repeated => "repeated",
            Self::Conflicting => "conflicting",
            Self::Unresolved => "unresolved",
            Self::Missing => "missing",
            Self::Malformed => "malformed",
            Self::Corrupt => "corrupt",
        }
    }
}

/// Why a whole pack was refused. Nothing that names its bytes was admitted.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("the pack is {}: {place}: {what}", .outcome.as_str())]
pub struct Refusal {
    /// `Missing`, `Malformed` or `Corrupt`.
    pub outcome: Outcome,
    /// The part of the pack at fault.
    pub place: String,
    pub what: String,
}

fn refuse(outcome: Outcome, place: impl ToString, what: impl ToString) -> crate::StoreError {
    crate::StoreError::Pack(Refusal {
        outcome,
        place: place.to_string(),
        what: what.to_string(),
    })
}

fn malformed(place: impl ToString, what: impl ToString) -> crate::StoreError {
    refuse(Outcome::Malformed, place, what)
}

#[cfg(test)]
pub(crate) use rows::declared_rows;
#[cfg(test)]
pub(crate) use vectors::declared_rows as declared_vector_rows;
#[cfg(test)]
mod tests;
