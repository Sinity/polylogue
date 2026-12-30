//! Admits a pack: its blobs first, then the records that name them.

use super::container::{GroupKind, encoding_error};
use super::graph::Contents;
use super::records::{CatalogBlob, Conflict, Extent, Record};
use super::rows::Admission;
use super::vectors::Values;
use super::{Outcome, Pack, refuse};
use crate::archive::writer::{ArchiveSender, Group};
use crate::blobs::Blobs;
use crate::staging::PreparedBytes;
use crate::vectors::Vectors;
use crate::{Archive, Result, StoreError};
use polylogue_model::BlobHash;
use rusqlite::{Connection, params};
use std::collections::BTreeMap;
use std::path::Path;

/// Encoded bytes copied before one sync, at most, unless one blob is longer.
const COPY_BYTES: u64 = 64 << 20;
const COPY_BLOBS: usize = 1024;
/// Records admitted in one commit, at most.
const ADMIT_RECORDS: usize = 1024;
/// The page cache of the connection that stores vectors.
const VECTORS_CACHE_KIB: i64 = 1024;
/// Conflicting records a report names.
const NAMED: usize = 20;

/// Records of one pack to admit in one commit.
#[derive(Debug)]
pub struct PackRecords {
    pack: BlobHash,
    records: Vec<Record>,
    /// Whether these are the pack's last records.
    last: bool,
}

impl PackRecords {
    pub(crate) fn admit(
        &self,
        tx: &Connection,
        blobs: &Blobs,
        commit_number: i64,
    ) -> Result<Vec<Outcome>> {
        let id = &self.pack.0[..];
        super::rows::own_entries_stay_apart(tx)?;
        // A pack is named from its first commit on, so one that was stopped
        // is known to be incomplete.
        tx.execute(
            "INSERT INTO inputs.pack(id, complete, commit_number) VALUES (?1, 0, ?2)
             ON CONFLICT DO NOTHING",
            params![id, commit_number],
        )?;
        let admission = Admission {
            tx,
            blobs,
            pack: self.pack,
            commit_number,
            disputed: Default::default(),
        };
        let outcomes = self
            .records
            .iter()
            .map(|record| admission.admit(record))
            .collect::<Result<_>>()?;
        if self.last {
            tx.execute(
                "UPDATE inputs.pack SET complete = 1 WHERE id = ?1 AND complete = 0",
                [id],
            )?;
        }
        crate::fault::check("pack.records", "")?;
        Ok(outcomes)
    }
}

/// What importing one pack did.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Imported {
    /// Records by outcome; they sum to the pack's records.
    pub outcomes: BTreeMap<Outcome, u64>,
    /// The first of the conflicting records.
    pub conflicts: Vec<String>,
}

/// Hands a pack's records to the writers of their files, in batches, and
/// counts what became of them.
struct Admitting<'a> {
    archive: &'a Archive,
    writer: &'a ArchiveSender,
    check: &'a dyn Fn() -> Result<()>,
    contents: &'a Contents,
    /// Opened for the first record it takes.
    vectors: Option<Vectors>,
    values: Values,
    /// Records of one file, not yet admitted.
    waiting: Vec<Record>,
    /// Records other files hold with other content. inputs.db keeps them.
    disputed: Vec<Record>,
    report: Imported,
}

impl Admitting<'_> {
    fn add(&mut self, record: Record) -> Result<()> {
        (self.check)()?;
        if self.waiting.len() == ADMIT_RECORDS
            || self
                .waiting
                .first()
                .is_some_and(|first| first.group() != record.group())
        {
            self.flush()?;
        }
        self.waiting.push(record);
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        let records = std::mem::take(&mut self.waiting);
        let Some(kind) = records.first().map(Record::group) else {
            return Ok(());
        };
        let outcomes = match kind {
            GroupKind::Inputs => self.commit(Group::PackRecords(PackRecords {
                pack: self.contents.pack.id,
                records: records.clone(),
                last: false,
            }))?,
            GroupKind::Queries => self.commit(Group::PackQueries(records.clone()))?,
            GroupKind::Authored => self.commit(Group::PackAuthored(records.clone()))?,
            GroupKind::Vectors => self.vectors(&records)?,
            GroupKind::Catalog => return Err(StoreError::internal("a catalog is not admitted")),
        };
        for (record, outcome) in records.into_iter().zip(outcomes) {
            *self.report.outcomes.entry(outcome).or_default() += 1;
            if outcome != Outcome::Conflicting {
                continue;
            }
            if self.report.conflicts.len() < NAMED {
                self.report.conflicts.push(name(&record));
            }
            if kind != GroupKind::Inputs {
                self.disputed.push(record);
            }
        }
        Ok(())
    }

    fn commit(&self, group: Group) -> Result<Vec<Outcome>> {
        match self.writer.commit(group)?.outcome {
            crate::archive::writer::Outcome::Admitted(outcomes) => Ok(outcomes),
            _ => Err(StoreError::internal("a pack's records were not admitted")),
        }
    }

    fn vectors(&mut self, records: &[Record]) -> Result<Vec<Outcome>> {
        let given = records
            .iter()
            .map(|record| {
                let values = match record {
                    Record::Vector(vector) => Some(vector.values),
                    Record::QueryVector(vector) => Some(vector.values),
                    _ => None,
                };
                let values = values
                    .map(|range| self.values.of(self.contents, range))
                    .transpose()?;
                Ok((record.clone(), values))
            })
            .collect::<Result<Vec<_>>>()?;
        let vectors = match &mut self.vectors {
            Some(vectors) => vectors,
            none => none.insert(Vectors::writer(self.archive, VECTORS_CACHE_KIB)?),
        };
        super::vectors::admit(vectors, &given)
    }

    /// Keeps the disputed records, and marks the pack complete with the last.
    fn finish(mut self) -> Result<Imported> {
        self.flush()?;
        let mut records = Vec::new();
        let mut values = Vec::new();
        for mut record in std::mem::take(&mut self.disputed) {
            if let Record::Vector(super::Vector { values: range, .. })
            | Record::QueryVector(super::QueryVector { values: range, .. }) = &mut record
            {
                // Kept in a blob of their own, so that the same purchase is
                // the same record whichever pack brought it.
                let bytes = self.values.of(self.contents, *range)?;
                *range = Extent(BlobHash::of(&bytes), 0, range.2);
                values.push(self.archive.prepare_bytes(bytes.as_slice())?);
            }
            records.push(Record::Conflict(Conflict {
                record: Box::new(record),
            }));
        }
        self.writer.store_blobs(values)?;
        let mut records = records.into_iter().peekable();
        loop {
            let part: Vec<_> = records.by_ref().take(ADMIT_RECORDS).collect();
            let last = records.peek().is_none();
            self.commit(Group::PackRecords(PackRecords {
                pack: self.contents.pack.id,
                records: part,
                last,
            }))?;
            if last {
                return Ok(self.report);
            }
        }
    }
}

impl Archive {
    /// Imports the pack at `path`. Nothing it states is admitted unless all
    /// of it is whole. Interrupted, a true part of it is here, and importing
    /// it again completes that.
    ///
    /// `check` answers an error when the caller no longer wants it.
    pub fn import_pack(
        &self,
        writer: &ArchiveSender,
        path: &Path,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<(Pack, Imported)> {
        let check = &|| {
            self.stop().check()?;
            check()
        };
        let contents = Contents::check(self, path)?;
        contents.blobs(false, |blob| {
            check()?;
            super::container::values(&contents.pack, &blob).map(drop)
        })?;
        self.copy_blobs(writer, &contents, check)?;
        crate::fault::check("pack.blobs_stored", "")?;
        let mut admitting = Admitting {
            archive: self,
            writer,
            check,
            contents: &contents,
            vectors: None,
            values: Values::default(),
            waiting: Vec::new(),
            disputed: Vec::new(),
            report: Imported::default(),
        };
        contents.records(|record| admitting.add(record))?;
        let report = admitting.finish()?;
        Ok((contents.pack, report))
    }

    /// Stores the blobs of the pack this archive does not hold, and its
    /// manifest. Each is copied as it is encoded, and checked whole.
    fn copy_blobs(
        &self,
        writer: &ArchiveSender,
        contents: &Contents,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<()> {
        let room =
            rustix::fs::statvfs(self.paths().segments_dir()).map_err(std::io::Error::from)?;
        let needed = contents.stored_bytes()?;
        if room.f_bavail.saturating_mul(room.f_frsize) < needed {
            return Err(StoreError::Io(std::io::Error::new(
                std::io::ErrorKind::StorageFull,
                format!("the pack's blobs take {needed} bytes, more than the disk has free"),
            )));
        }
        let blobs = self.blobs()?;
        let (mut waiting, mut bytes) = (Vec::new(), 0);
        let mut copy = |blob: CatalogBlob| {
            check()?;
            let name = hashed_blobs::Hash(blob.blob.0);
            match blobs.extent(&name) {
                Ok(held) if held.decoded_len == blob.length => return Ok(()),
                Ok(_) => return Err(StoreError::BlobCorrupt(blob.blob)),
                Err(StoreError::NotFound(_)) => {}
                Err(error) => return Err(error),
            }
            let prepared = PreparedBytes::adopt(
                self.paths(),
                hashed_blobs::EncodedBlob {
                    hash: name,
                    decoded_len: blob.length,
                    stored_len: blob.stored,
                    kind: hashed_blobs::Kind::Plain,
                    index_hash: hashed_blobs::Hash(blob.index.0),
                    encoded_hash: hashed_blobs::Hash(blob.encoded.0),
                },
                contents.pack.file(),
                blob.offset,
            )
            .map_err(|error| not_whole(error, blob.blob))?;
            bytes += blob.stored;
            waiting.push(prepared);
            if bytes >= COPY_BYTES || waiting.len() >= COPY_BLOBS {
                bytes = 0;
                writer.store_blobs(std::mem::take(&mut waiting))?;
                crate::fault::check("pack.blobs", "")?;
            }
            Ok(())
        };
        contents.blobs(true, &mut copy)?;
        copy(contents.pack.manifest_blob())?;
        writer.store_blobs(waiting)
    }
}

/// A blob that does not match its catalog record, as a refusal of the pack.
fn not_whole(error: StoreError, blob: BlobHash) -> StoreError {
    let name = format!("blob {blob}");
    match error {
        StoreError::BlobCorrupt(_) => refuse(
            Outcome::Corrupt,
            name,
            "its bytes do not match their hashes",
        ),
        StoreError::Blobs(error) => encoding_error(error, &name),
        error => error,
    }
}

fn name(record: &Record) -> String {
    match record {
        Record::Entry(entry) => format!(
            "{} (input {}){}",
            entry.id(),
            entry.input.id,
            if entry.commit.is_none() {
                ". No originating commit. Pack again from the source archive with this release"
            } else {
                ""
            }
        ),
        record => format!("{} {}", record.kind(), record.identity()),
    }
}
