//! Readmit the immutable originals of the historical hook compaction.
//! Local commit numbers drive catch-up. The predecessor's observation IDs
//! retain its commit and ordinal, including the position of acquisition.

use super::*;
use crate::ConnExt as _;
use crate::input_rows::{
    Extent, InputRows, ObservationEffect, ObservationRow, Revision, RevisionKind,
};
use polylogue_model::BlobHash;
use rusqlite::params;
use std::collections::BTreeSet;

const ORIGIN: &str = polylogue_sources::hook_spool::ORIGIN;

/// One historical hook import whose input ID is the digest of its whole body.
/// The original had one imported revision and one extent over that body.
#[derive(Debug)]
pub struct HookOriginal {
    pub hash: BlobHash,
    pub original_commit: u64,
    pub revision: Revision,
    pub observations: Vec<ObservationRow>,
}

impl ArchiveSender {
    /// Reattaches an atomic group of verified, already-stored original bodies.
    /// An exact retry has no effect. An occupied identity with different
    /// evidence refuses the group, leaving its contents untouched.
    pub fn restore_hook_originals(
        &self,
        originals: Vec<HookOriginal>,
    ) -> Result<Committed<Vec<StoredInput>>> {
        let committed = self.commit(Group::RestoredHookOriginals(originals))?;
        let Outcome::Stored(outcome) = committed.outcome else {
            return Err(StoreError::internal(
                "restoring original inputs returned authored rows",
            ));
        };
        Ok(Committed {
            position: committed.position,
            outcome,
        })
    }
}

impl WriterThread {
    pub(super) fn restore_hook_originals(
        &mut self,
        originals: Vec<HookOriginal>,
    ) -> Result<Committed<Vec<StoredInput>>> {
        let blobs = self.shared.location.blobs()?;
        let mut seen = BTreeSet::new();
        let mut stored = Vec::with_capacity(originals.len());
        for original in &originals {
            self.stop.check()?;
            let input = original.hash.to_string();
            original.validate()?;
            if !seen.insert(original.hash) {
                return Err(StoreError::Conflict(input));
            }
            let already_stored = original.already_stored(&self.conn, &input)?;
            let length = original.revision.length as u64;
            if !already_stored {
                blobs.verify_plain::<StoreError>(
                    &hashed_blobs::Hash(original.hash.0),
                    length,
                    |_| self.stop.check(),
                )?;
            }
            stored.push(StoredInput {
                input,
                chain: 1,
                length,
                already_stored,
                bytes_written: 0,
            });
        }
        if stored.iter().all(|input| input.already_stored) {
            return Ok(Committed {
                position: self.position()?,
                outcome: stored,
            });
        }
        let tx = self.begin()?;
        let captured = self.bump(&tx)?;
        let published = if originals
            .iter()
            .zip(&stored)
            .any(|(original, input)| !input.already_stored && original.has_later_sightings())
        {
            // Preserve the revision's source cutoff. Later sightings belong
            // after it, but the entire remapping becomes durable together.
            self.bump(&tx)?
        } else {
            captured
        };
        for (original, input) in originals.into_iter().zip(&stored) {
            if !input.already_stored {
                original.insert(&tx, captured, published, &input.input)?;
            }
        }
        let position = self.commit_capture(tx, published)?;
        Ok(Committed {
            position,
            outcome: stored,
        })
    }
}

impl HookOriginal {
    /// Checks the shape of the original mapping independently of a target archive.
    pub fn validate(&self) -> Result<()> {
        let input = self.hash.to_string();
        let revision = &self.revision;
        let invalid = || StoreError::Invalid(format!("invalid historical hook import {input}"));
        if self.original_commit == 0
            || revision.number != 1
            || revision.chain != 1
            || revision.length <= 0
            || revision.produced != RevisionKind::Imported
        {
            return Err(invalid());
        }
        let mut first = None;
        let mut sighting_ids = BTreeSet::new();
        for observation in &self.observations {
            let id = &observation.id;
            let Some((commit, ordinal)) = observation_position(id, &input) else {
                return Err(invalid());
            };
            let expected = ObservationEffect::Stored {
                produced: RevisionKind::Imported,
                revision: 1,
                length: revision.length as u64,
            };
            if observation.seen != expected
                || observation.machine.is_empty()
                || observation.path_bytes.is_empty()
                || observation.host.is_some()
                || observation.container.is_some()
                || !sighting_ids.insert(id)
            {
                return Err(invalid());
            }
            first = Some(first.map_or((commit, ordinal), |at: (u64, u64)| {
                at.min((commit, ordinal))
            }));
        }
        if first.map(|(commit, _)| commit) != Some(self.original_commit) {
            return Err(invalid());
        }
        Ok(())
    }

    fn already_stored(&self, conn: &Connection, input: &str) -> Result<bool> {
        let Some(origin) =
            conn.scalar_optional::<String>("SELECT origin FROM inputs.input WHERE id=?1", [input])?
        else {
            return Ok(false);
        };
        let revision = &self.revision;
        let same: bool = conn.scalar(
            "SELECT
                (SELECT count(*) FROM inputs.revision WHERE input=?1)=1
                AND (SELECT count(*) FROM inputs.extent WHERE input=?1)=1
                AND EXISTS(SELECT 1 FROM inputs.revision r
                    JOIN inputs.chain c ON c.input=r.input AND c.number=r.chain
                    JOIN inputs.extent e ON e.input=r.input AND e.chain=r.chain
                    WHERE r.input=?1 AND r.kind='imported' AND r.number=1 AND r.chain=1
                      AND r.length=?2 AND r.seen_at IS ?3
                      AND r.file_mtime_ns IS ?4 AND r.file_ctime_ns IS ?5
                      AND c.agrees_with_chain IS NULL AND c.agrees_through=0
                      AND e.chain_offset=0 AND e.blob_offset=0 AND e.length=?2 AND e.blob=?6)",
            params![
                input,
                revision.length,
                revision.seen_at,
                revision.mtime_ns,
                revision.ctime_ns,
                &self.hash.0[..]
            ],
        )?;
        if origin != ORIGIN || !same {
            return Err(StoreError::Conflict(input.into()));
        }
        let captured = self.capture_prefix();
        for observation in &self.observations {
            let same: bool = conn.scalar(
                "SELECT EXISTS(SELECT 1 FROM inputs.observation WHERE id=?1 AND input=?2
                    AND machine=?3 AND kind='imported' AND revision=1 AND chain IS NULL AND length=?4
                    AND file_device IS ?5 AND file_inode IS ?6 AND file_length IS ?7
                    AND file_mtime_ns IS ?8 AND file_ctime_ns IS ?9
                    AND polylogue_version=?10 AND seen_at=?11 AND details_json IS ?12
                    AND path_bytes=?13 AND host IS NULL
                    AND (commit_number <= (SELECT commit_number FROM inputs.revision
                                          WHERE input=?2 AND number=1)) = ?14)",
                params![observation.id, input, observation.machine, revision.length,
                    observation.device, observation.inode, observation.size, observation.mtime_ns,
                    observation.ctime_ns, observation.polylogue_version, observation.seen_at,
                    observation.details_json, observation.path_bytes,
                    observation.id.starts_with(&captured)],
            )?;
            if !same {
                return Err(StoreError::Conflict(observation.id.clone()));
            }
        }
        Ok(true)
    }

    fn capture_prefix(&self) -> String {
        format!("{:016x}-", self.original_commit)
    }

    fn has_later_sightings(&self) -> bool {
        let captured = self.capture_prefix();
        self.observations
            .iter()
            .any(|observation| !observation.id.starts_with(&captured))
    }

    fn insert(mut self, tx: &Connection, captured: i64, published: i64, input: &str) -> Result<()> {
        let prefix = self.capture_prefix();
        let first = self
            .observations
            .iter()
            .position(|row| row.id.starts_with(&prefix))
            .ok_or_else(|| {
                StoreError::internal("validated hook original has no capture sighting")
            })?;
        self.observations.swap(0, first);
        let length = self.revision.length;
        let mut rows = InputRows {
            input: input.into(),
            origin: ORIGIN.into(),
            capture_read: None,
            revision: Some(self.revision),
            chain: Some(agreement::Agreement::NONE),
            extents: vec![Extent {
                chain: 1,
                offset: 0,
                length,
                blob: self.hash,
                blob_offset: 0,
            }],
            observation: None,
        };
        for observation in self.observations {
            let seq = if observation.id.starts_with(&prefix) {
                captured
            } else {
                published
            };
            rows.observation = Some(observation);
            rows.insert_historical(tx, seq)?;
            rows.revision = None;
            rows.chain = None;
            rows.extents.clear();
        }
        Ok(())
    }
}

/// Observation IDs are fixed-width commit and ordinal, followed by UUID
/// and input. Retaining them also keeps same-commit sightings ordered.
fn observation_position(id: &str, input: &str) -> Option<(u64, u64)> {
    let (commit, rest) = id.split_at_checked(16)?;
    let (ordinal, rest) = rest.strip_prefix('-')?.split_at_checked(16)?;
    let (uuid, rest) = rest.strip_prefix('-')?.split_at_checked(36)?;
    if rest.strip_prefix('-')? != input
        || uuid::Uuid::parse_str(uuid).is_err()
        || commit
            .bytes()
            .chain(ordinal.bytes())
            .any(|byte| byte.is_ascii_uppercase())
    {
        return None;
    }
    let commit = u64::from_str_radix(commit, 16).ok()?;
    let ordinal = u64::from_str_radix(ordinal, 16).ok()?;
    (commit > 0 && ordinal > 0).then_some((commit, ordinal))
}
