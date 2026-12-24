//! One commit turn appends new bodies, syncs once and commits their
//! catalog entries with the accepted source units in a single transaction.

use super::*;
use crate::ConnExt as _;
use crate::OptionExt as _;
use crate::blobs::Change;
use crate::bytes::SegmentHome;
use crate::input_rows::{
    Extent, InputRows, ObservationEffect, ObservationRow, Revision, RevisionKind,
};
use crate::row::{Rows as _, row};
use crate::staging::PreparedBatch;
use crate::{ImportMember, NewBlob};
use agreement::Agreement;
use polylogue_model::BlobHash;
use rusqlite::{Transaction, params};
use std::collections::{BTreeMap, HashSet};
use std::io::Read as _;
use std::time::Instant;

mod imports;

row! {
    struct RevisionLength {
        chain: i64,
        length: i64,
    }
    statements {
        const LATEST = "SELECT chain, length FROM inputs.revision WHERE input = ?1
            ORDER BY number DESC LIMIT 1";
    }
}

row! {
    struct RevisionExists {
        present: bool,
    }
    statements {
        const OF_LENGTH = "SELECT EXISTS(SELECT 1 FROM inputs.revision
            WHERE input=?1 AND chain=?2 AND length>=?3) AS present";
    }
}

row! {
    struct LatestRevision {
        number: i64,
        chain: i64,
        length: i64,
        produced: String,
    }
    statements {
        const OF_INPUT = "SELECT number, chain, length, kind AS produced FROM inputs.revision
            WHERE input = ?1 ORDER BY number DESC LIMIT 1";
    }
}

/// The synced archive position and one answer per original, in submission order.
pub type StoredGroup = Committed<Vec<Result<StoredInput>>>;

impl ArchiveSender {
    /// Store one indivisible source unit. No derived writer participates.
    pub fn commit_group(&self, group: Vec<PreparedBatch>) -> Result<StoredGroup> {
        self.commit_groups(vec![group])
    }

    /// Share a commit without sharing the fate of independent source units.
    pub fn commit_groups(&self, units: Vec<Vec<PreparedBatch>>) -> Result<StoredGroup> {
        self.enqueue_originals(units, true)?
            .recv()
            .map_err(|std::sync::mpsc::RecvError| self.0.gone())
    }

    /// Queue a path-only observation. A refusal is reported at the next flush.
    pub fn observe(&self, batch: Batch) -> Result<()> {
        if batch.observation.is_none()
            || batch.new_blob.is_some()
            || !batch.blobs.is_empty()
            || !batch.parse.is_empty()
        {
            return Err(StoreError::invalid(
                "an observation cannot carry bytes or parsed rows",
            ));
        }
        self.send_capture(Capture::Admit(Submission::Originals {
            units: vec![vec![PreparedBatch::new(batch, Vec::new())]],
            live: false,
            reply: None,
        }))
    }

    /// Queue originals without occupying a worker while they commit.
    /// A live change closes the current turn at its own position.
    pub fn enqueue_originals(
        &self,
        mut units: Vec<Vec<PreparedBatch>>,
        live: bool,
    ) -> Result<Receiver<StoredGroup>> {
        units.retain(|unit| !unit.is_empty());
        if units
            .iter()
            .flatten()
            .any(|item| !item.batch().parse.is_empty())
        {
            return Err(StoreError::internal(
                "an archive commit cannot carry parsed rows",
            ));
        }
        let (reply, wait) = sync_channel(1);
        if units.is_empty() {
            reply
                .send(Committed {
                    position: self.committed_position(),
                    outcome: Vec::new(),
                })
                .expect("the local receiver has not yet been returned");
        } else {
            self.send_capture(Capture::Admit(Submission::Originals {
                units,
                live,
                reply: Some(reply),
            }))?;
        }
        Ok(wait)
    }
}

pub(super) enum Submission {
    Originals {
        units: Vec<Vec<PreparedBatch>>,
        live: bool,
        reply: Option<SyncSender<StoredGroup>>,
    },
    Blobs(Vec<PreparedBytes>, SyncSender<Result<()>>),
}

impl Submission {
    pub(super) fn live(&self) -> bool {
        matches!(self, Self::Originals { live: true, .. })
    }

    pub(super) fn size(&self) -> u64 {
        match self {
            Self::Blobs(files, _) => files.iter().map(PreparedBytes::len).sum(),
            Self::Originals { units, .. } => units
                .iter()
                .flatten()
                .flat_map(PreparedBatch::files)
                .map(PreparedBytes::len)
                .sum(),
        }
    }
}

fn errors(count: usize, error: StoreError) -> Vec<Result<StoredInput>> {
    let mut errors: Vec<_> = (1..count).map(|_| Err(error.for_group_member())).collect();
    errors.insert(0, Err(error));
    errors
}

/// The files of a malformed preparation never reach the segment. A valid
/// preparation can still encounter a conflicting head or a refused source
/// inside the transaction. Its synced bytes then remain in the catalog.
struct Unit<'a> {
    items: &'a mut [PreparedBatch],
    agreements: Result<Vec<Option<Agreement>>>,
}

impl WriterThread {
    pub(super) fn store_group(&self, home: &mut SegmentHome, mut jobs: Vec<Submission>) -> bool {
        let result = self.store(home, &mut jobs);
        let mut running = true;
        let (position, mut receipts, mut failure) = match result {
            Ok(commit) => (commit.position, commit.outcome.into_iter(), None),
            Err(error) => {
                // Never reuse append state across an interrupted store. A
                // failed disk or unknown SQL outcome ends this writer.
                home.reset();
                running = !matches!(
                    error,
                    StoreError::Sqlite(_)
                        | StoreError::StorageFailed(_)
                        | StoreError::StoredValue { .. }
                        | StoreError::BlobCorrupt(_)
                        | StoreError::Blobs(hashed_blobs::Error::Io(_))
                );
                // The daemon is woken to stop and be started again before
                // anyone hears of the failure. A failed sync stops it for
                // the boot instead, which the record leaves alone.
                if !running {
                    self.shared.location.state.writer_exits.record(
                        super::CAPTURE_WRITER_THREAD,
                        polylogue_model::Failure::of(&error),
                    );
                }
                (Position::default(), Vec::new().into_iter(), Some(error))
            }
        };
        let count = jobs.len();
        for (n, job) in jobs.into_iter().enumerate() {
            let error = if n + 1 == count {
                failure.take()
            } else {
                failure.as_ref().map(StoreError::for_group_member)
            };
            match job {
                Submission::Blobs(files, reply) => {
                    drop(files);
                    // An abandoned upload needs no acknowledgement after the files are released.
                    reply.send(error.map_or(Ok(()), Err)).ok();
                }
                Submission::Originals { units, reply, .. } => {
                    let count = units.iter().map(Vec::len).sum();
                    let stored = match error {
                        Some(error) => errors(count, error),
                        None => receipts.by_ref().take(count).collect(),
                    };
                    // Release encodings and memory charges before the result.
                    drop(units);
                    if let Some(reply) = reply {
                        // Capture commits survive the submission thread exiting.
                        reply
                            .send(Committed {
                                position,
                                outcome: stored,
                            })
                            .ok();
                    } else {
                        for result in stored {
                            if let Err(error) = result {
                                self.shared.report.locked().errors.push(
                                    polylogue_model::Failure::new("storing observation", &error),
                                );
                            }
                        }
                    }
                }
            }
        }
        running
    }

    fn store(
        &self,
        home: &mut SegmentHome,
        jobs: &mut [Submission],
    ) -> Result<Committed<Vec<Result<StoredInput>>>> {
        let mut units = Vec::new();
        let mut standalone = Vec::new();
        for job in jobs {
            match job {
                Submission::Originals {
                    units: submitted, ..
                } => {
                    for items in submitted {
                        let agreements = match items
                            .iter()
                            .try_for_each(|item| item.validate(&self.shared.location.root))
                        {
                            Ok(()) => Ok(self.agreements(items)?),
                            Err(error) => Err(error),
                        };
                        units.push(Unit { items, agreements });
                    }
                }
                Submission::Blobs(files, _) => standalone.extend(files.iter()),
            }
        }
        let mut work = WriteReport::default();
        let files = units
            .iter()
            .filter(|unit| unit.agreements.is_ok())
            .flat_map(|unit| unit.items.iter().flat_map(PreparedBatch::files))
            .chain(standalone);
        let synced = home.append(&self.conn, files, &mut work)?;
        let has_sources = !units.is_empty();
        if has_sources {
            crate::fault::check("capture.between_put_and_commit", "")?;
        }
        let commit = if synced.is_some() || has_sources {
            self.write_units(home, synced.as_ref(), units, &mut work)?
        } else {
            Committed {
                position: self.position()?,
                outcome: Vec::new(),
            }
        };
        {
            let mut report = self.shared.report.locked();
            report.batches += work.batches;
            report.segment_syncs += work.segment_syncs;
            report.segment_bytes_written += work.segment_bytes_written;
            report.blobs_appended += work.blobs_appended;
            report.blobs_deduplicated += work.blobs_deduplicated;
            report.archive_write.add(work.archive_write);
        }
        if let Some(synced) = synced {
            home.recorded(synced)?;
        }
        if has_sources {
            crate::fault::check("capture.after_commit", "")?;
        }
        Ok(commit)
    }

    fn write_units(
        &self,
        home: &SegmentHome,
        synced: Option<&hashed_blobs::SyncedGroup>,
        units: Vec<Unit<'_>>,
        work: &mut WriteReport,
    ) -> Result<Committed<Vec<Result<StoredInput>>>> {
        let committing = Instant::now();
        let tx = self.begin()?;
        let seq = crate::source::commit_number(&tx, self.schema)?
            .checked_add(1)
            .or_internal("inputs commit number exhausted")?;
        let seq = crate::to_i64(seq, "inputs commit number exhausted")?;
        let mut added = HashSet::new();
        if let Some(synced) = synced {
            home.catalog(&tx, synced)?;
            added.extend(synced.extents.iter().map(|e| BlobHash(e.hash.0)));
        }
        let mut outcome = Vec::new();
        let mut ordinal = 0;
        let mut captured = false;
        for Unit { items, agreements } in units {
            let agreements = match agreements {
                Ok(agreements) => agreements,
                Err(error) => {
                    outcome.extend(errors(items.len(), error));
                    continue;
                }
            };
            // Immediate foreign keys: the catalog, revision, and nested
            // container all precede their references. A failed unit cannot
            // leave a constraint for an unrelated unit to discover at COMMIT.
            tx.execute_batch("SAVEPOINT source")?;
            let mut next = ordinal;
            let mut changed = false;
            let result = items
                .iter_mut()
                .zip(agreements)
                .map(|(item, agreement)| {
                    let (stored, wrote) = store_item(&tx, item, seq, &mut next, agreement)?;
                    changed |= wrote;
                    Ok(stored)
                })
                .collect::<Result<Vec<_>>>()
                .map_err(|error| match error {
                    // An explicit row rejection belongs to this source.
                    // Other SQL failures invalidate the whole transaction.
                    StoreError::Sqlite(rusqlite::Error::SqliteFailure(code, Some(reason)))
                        if code.extended_code == rusqlite::ffi::SQLITE_CONSTRAINT_TRIGGER =>
                    {
                        StoreError::Conflict(reason)
                    }
                    other => other,
                });
            match result {
                Ok(stored) => {
                    tx.execute_batch("RELEASE source")?;
                    ordinal = next;
                    captured |= changed;
                    for (item, mut stored) in items.iter().zip(stored) {
                        stored.bytes_written = item
                            .files()
                            .iter()
                            .filter(|file| added.remove(&file.hash()))
                            .map(PreparedBytes::len)
                            .sum();
                        work.batches += 1;
                        outcome.push(Ok(stored));
                    }
                }
                Err(
                    error @ (StoreError::Invalid(_)
                    | StoreError::Conflict(_)
                    | StoreError::Refused(_)
                    | StoreError::SourceChanged(_)
                    | StoreError::Internal(_)
                    | StoreError::NotFound(_)),
                ) => {
                    tx.execute_batch("ROLLBACK TO source; RELEASE source")?;
                    outcome.extend(errors(items.len(), error));
                }
                Err(error) => return Err(error),
            }
        }
        if !captured && synced.is_none() {
            tx.rollback()?;
            return Ok(Committed {
                position: self.position()?,
                outcome,
            });
        }
        // Even a catalog-only change belongs to the history an index may
        // have consulted. The capture count advances only for source facts.
        let number = self.bump(&tx)?;
        debug_assert_eq!(seq, number);
        let position = if captured {
            self.commit_capture(tx, number)?
        } else {
            self.commit(tx, number, crate::completion::CommittedParts::CONTENT)?
        };
        let seconds = committing.elapsed().as_secs_f64();
        if captured {
            work.archive_write.capture_commits = 1;
            work.archive_write.capture_commit_seconds = seconds;
        }
        if synced.is_some() {
            work.archive_write.blob_catalog_commits = 1;
            work.archive_write.blob_catalog_commit_seconds = seconds;
        }
        Ok(Committed { position, outcome })
    }

    pub(super) fn commit_capture(&self, tx: Transaction<'_>, seq: i64) -> Result<Position> {
        crate::fault::check("write.archive_commit", "")?;
        // Counting chains by state reads these input facts, independently of later
        // commits that only add history or authored records.
        tx.execute(
            "INSERT INTO inputs.meta(key,value) VALUES ('capture_commit',?1)
             ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            [seq.to_string()],
        )?;
        self.commit(tx, seq, crate::completion::CommittedParts::CONTENT)
    }
}

/// Validates the entire group before looking up any chain, as capture does.
#[cfg(any(test, feature = "fixture"))]
pub(crate) fn replay_results<'a>(
    conn: &Connection,
    batches: impl Iterator<Item = &'a Batch> + Clone,
) -> Result<Vec<StoredInput>> {
    for batch in batches.clone() {
        check(conn, batch)?;
    }
    batches
        .map(|batch| {
            Ok(StoredInput {
                input: batch.input.id.clone(),
                chain: batch.stored_chain(conn)?,
                revision: None,
                length: batch.length,
                already_stored: true,
                bytes_written: 0,
            })
        })
        .collect()
}

/// What a batch must satisfy before any of its rows are written.
fn check(conn: &Connection, b: &Batch) -> Result<()> {
    if b.input.id.is_empty() {
        return Err(StoreError::Invalid("stored bytes need an input".into()));
    }
    crate::to_i64(b.length, "input exceeds archive address space")?;
    check_import_format(
        conn,
        &b.input.id,
        b.observation.as_ref().and_then(|o| o.import.as_ref()),
    )?;
    if b.new_blob.as_ref().is_some_and(|new_blob| {
        new_blob
            .parts()
            .try_fold(0u64, |sum, part| sum.checked_add(part.size))
            != Some(new_blob.size)
    }) {
        return Err(StoreError::Invalid(
            "the chunks of new bytes do not add up to their length".into(),
        ));
    }
    if b.input.route.is_imported()
        && let Some(new_blob) = &b.new_blob
        && (b.input.id != new_blob.hash.to_string() || new_blob.size != b.length || b.continues)
    {
        return Err(StoreError::Invalid(
            "an import must be named by its complete bytes".into(),
        ));
    }
    Ok(())
}

fn store_item(
    tx: &Transaction<'_>,
    item: &mut PreparedBatch,
    seq: i64,
    ordinal: &mut u64,
    agreement: Option<Agreement>,
) -> Result<(StoredInput, bool)> {
    let b = item.batch();
    check(tx, b)?;
    if matches!(b.change, Change::Reparse { .. }) {
        return Ok((
            StoredInput {
                input: b.input.id.clone(),
                revision: None,
                chain: b.stored_chain(tx)?,
                length: b.length,
                already_stored: true,
                bytes_written: 0,
            },
            false,
        ));
    }
    let latest = tx.maybe(&LatestRevision::OF_INPUT, [&b.input.id])?;
    if (item.expects_missing() && latest.is_some())
        || item.expected_head().is_some_and(|expected| {
            latest
                .as_ref()
                .map(|r| (r.number, r.chain, r.length as u64))
                != Some(expected)
        })
    {
        return Err(StoreError::SourceChanged(
            "the stored head changed before the commit",
        ));
    }
    let mut repeated = false;
    if b.input.route.is_imported()
        && let Some(blob) = &b.new_blob
        && let Some(known) = &latest
    {
        // An empty import still owns an encoded empty frame. A non-empty
        // import must be exactly one whole blob, including its offset.
        let same: bool = tx.scalar(
            "SELECT EXISTS(SELECT 1 FROM inputs.blob WHERE hash=?3 AND length=?4)
                AND (SELECT CASE WHEN ?4 = 0 THEN count(*) = 0
                     ELSE count(*) = 1 AND min(chain_offset)=0 AND min(blob_offset)=0
                        AND min(length)=?4 AND min(blob)=?3 END
                     FROM inputs.extent WHERE input=?1 AND chain=?2)",
            params![b.input.id, known.chain, &blob.hash.0[..], b.length as i64],
        )?;
        if known.length != b.length as i64 || !same {
            return Err(StoreError::Conflict(
                "an import named by its bytes holds other bytes".into(),
            ));
        }
        repeated = imports::repeated(tx, b)?;
        let b = item.batch_mut();
        b.change = Change::Unchanged;
        b.new_blob = None;
        if repeated {
            b.observation = None;
        }
    }
    let b = item.batch_mut();
    let latest = latest
        .map(|row| {
            RevisionKind::from_name(&row.produced)
                .map(|kind| (row.number, row.chain, row.length, kind))
                .ok_or_else(|| {
                    StoreError::stored(3, format!("revision produced {:?}", row.produced))
                })
        })
        .transpose()?;
    let (chain, mut rows) = input_rows_at(tx, b, latest, agreement)?;
    let chain = chain.or_invalid("stored bytes produced no chain")?;
    if let (Some(read), Some(blob)) = (&mut rows.capture_read, &mut b.new_blob) {
        read.chunks = std::mem::take(&mut blob.chunks);
    }
    if rows
        .revision
        .as_ref()
        .is_some_and(|r| r.chain == r.number && r.produced.starts_chain())
    {
        rows.chain = Some(agreement.unwrap_or(Agreement::NONE));
    }
    let revision = rows
        .revision
        .as_ref()
        .map(|r| r.number)
        .or_else(|| rows.observation.as_ref().and_then(|o| o.seen.revision()))
        .or_else(|| repeated.then(|| latest.unwrap().0));
    let changed = rows.revision.is_some() || rows.observation.is_some();
    if changed {
        if let Some(observation) = &mut rows.observation {
            *ordinal += 1;
            observation.id = observation_id(seq, *ordinal, &b.input.id);
        }
        rows.insert(tx, seq)?;
        crate::fault::check("import.rows", &b.input.id)?;
    }
    Ok((
        StoredInput {
            input: b.input.id.clone(),
            revision,
            chain,
            length: b.length,
            already_stored: matches!(
                b.change,
                Change::Unchanged | Change::Observed { .. } | Change::Shorter { .. }
            ),
            bytes_written: 0,
        },
        changed,
    ))
}

// A chain only grows. Seek the latest revision first so replay of
// a long append history does not revisit that history for every parsed chunk.
// Older chains keep their original existence check, including sparse inputs.
pub(crate) fn stored_parse_chain(
    conn: &Connection,
    batch: &crate::writer::ParsedChain,
) -> Result<i64> {
    let chain = batch.chain;
    let length = crate::to_i64(batch.length, "input exceeds archive address space")?;
    let latest = conn.maybe(&RevisionLength::LATEST, [&batch.input.id])?;
    let stored = match latest {
        Some(latest) if latest.chain == chain => latest.length >= length,
        Some(_) => {
            conn.one(
                &RevisionExists::OF_LENGTH,
                params![batch.input.id, chain, length],
            )?
            .present
        }
        None => false,
    };
    if !stored {
        return Err(StoreError::Invalid(
            "a reparse must name stored bytes".into(),
        ));
    }
    Ok(chain)
}

impl Batch {
    pub(crate) fn parsed_chain(&self) -> Result<crate::writer::ParsedChain> {
        let Change::Reparse { chain } = self.change else {
            return Err(StoreError::Invalid(
                "a stored parse must name its chain".into(),
            ));
        };
        Ok(crate::writer::ParsedChain {
            input: self.input.clone(),
            chain,
            length: self.length,
        })
    }

    fn stored_chain(&self, conn: &Connection) -> Result<i64> {
        stored_parse_chain(conn, &self.parsed_chain()?)
    }
}

/// What one step of an input adds to the archive, from the input's latest
/// revision and the step's change.
/// Returns it with the revision chain the step's records are in.
fn input_rows_at(
    tx: &Connection,
    b: &Batch,
    latest: Option<(i64, i64, i64, RevisionKind)>,
    agreement: Option<super::agreement::Agreement>,
) -> Result<(Option<i64>, InputRows)> {
    let next = latest.as_ref().map_or(1, |l| l.0 + 1);
    let mut rows = InputRows {
        capture_read: b.capture_read.clone(),
        input: b.input.id.clone(),
        origin: b.input.format.clone(),
        revision: None,
        chain: None,
        extents: Vec::new(),
        observation: None,
    };
    if let Change::Observed {
        revision: number,
        chain,
    } = b.change
    {
        if b.continues
            || b.new_blob.is_some()
            || b.blobs.iter().any(|blob| {
                !b.capture_read.as_ref().is_some_and(|capture_read| {
                    capture_read.hash == blob.hash
                        && capture_read.range.length().ok() == Some(blob.size)
                })
            })
            || b.observation.is_none()
        {
            return Err(StoreError::Invalid(
                "a recorded revision observation cannot create source extents".into(),
            ));
        }
        let length = b.length as i64;
        let exact: bool = tx.scalar("SELECT EXISTS(SELECT 1 FROM inputs.revision WHERE input=?1 AND number=?2 AND chain=?3 AND length=?4)",params![b.input.id,number,chain,length])?;
        if !exact {
            return Err(StoreError::Invalid(
                "observed revision point is not stored".into(),
            ));
        }
        let seen = ObservationEffect::Back {
            revision: number,
            length: b.length,
        };
        rows.observation = observation(b, seen)?;
        return Ok((Some(chain), rows));
    }
    if let Change::Shorter { chain } = b.change {
        // The capture proved every byte the file holds equal to the stored
        // byte at its place; the chain must hold more than that.
        if b.continues || b.new_blob.is_some() || !b.blobs.is_empty() || b.observation.is_none() {
            return Err(StoreError::Invalid(
                "a file seen holding a prefix of its chain stores no bytes or rows".into(),
            ));
        }
        let length = b.length as i64;
        let longer: bool = tx.scalar("SELECT EXISTS(SELECT 1 FROM inputs.revision WHERE input=?1 AND chain=?2 AND length>?3)",params![b.input.id,chain,length])?;
        if !longer {
            return Err(StoreError::Invalid(
                "a file seen holding a prefix names a chain no longer than it".into(),
            ));
        }
        rows.observation = observation(
            b,
            ObservationEffect::Prefix {
                chain,
                length: b.length,
            },
        )?;
        return Ok((Some(chain), rows));
    }
    let revision = |number, produced, chain| Revision {
        number,
        produced,
        chain,
        length: b.length as i64,
        seen_at: b.observation.as_ref().map(|o| o.seen_at_ms),
        mtime_ns: b
            .observation
            .as_ref()
            .and_then(|o| o.facts)
            .map(|f| f.mtime_ns as i64),
        ctime_ns: b
            .observation
            .as_ref()
            .and_then(|o| o.facts)
            .map(|f| f.ctime_ns as i64),
    };
    // Where the step's new bytes go: the end of its chain as stored, so they
    // never land on a stored extent. `None` when they are stored already.
    let (number, chain, offset) = match (&b.change, b.continues, latest) {
        (Change::Disappeared, _, latest) => {
            rows.observation = observation(b, ObservationEffect::Deleted)?;
            return Ok((latest.map(|l| l.1), rows));
        }
        (_, true, None) => {
            return Err(StoreError::invalid(
                "a continuation needs a stored revision",
            ));
        }
        (_, true, Some((number, chain, length, produced))) => {
            never_shorter(b, length)?;
            rows.revision = Some(revision(number, produced, chain));
            (number, chain, Some(length as u64))
        }
        (Change::Unchanged, _, Some((number, chain, length, _))) => {
            if b.new_blob.is_some() || (!b.blobs.is_empty() && b.capture_read.is_none()) {
                return Err(StoreError::Invalid(
                    "an unchanged step adds no bytes".into(),
                ));
            }
            if b.length != length as u64 {
                return Err(StoreError::invalid(
                    "an unchanged step must name the stored length",
                ));
            }
            (number, chain, None)
        }
        (Change::Appended { from }, false, Some((_, chain, length, _))) => {
            never_shorter(b, length)?;
            let mut offset = Some(length as u64);
            if let Some(blob) = &b.new_blob
                && *from != length as u64
            {
                // A repeated committed append may name the extent it stored,
                // and then adds nothing; stale source state must not grow a
                // prefix over later bytes.
                let retry = b.length == length as u64
                    && tx.scalar::<bool>(
                        "SELECT EXISTS(SELECT 1 FROM inputs.extent WHERE input=?1 AND chain=?2
                         AND chain_offset=?3 AND length=?4 AND blob=?5 AND blob_offset=0)",
                        params![
                            b.input.id,
                            chain,
                            *from as i64,
                            blob.size as i64,
                            &blob.hash.0[..]
                        ],
                    )?;
                if !retry {
                    return Err(StoreError::Invalid(
                        "an append must start at the stored length".into(),
                    ));
                }
                offset = None;
            }
            rows.revision = Some(revision(next, RevisionKind::Appended, chain));
            (next, chain, offset)
        }
        (change, _, latest) => {
            let produced = match (change, b.input.route.is_imported()) {
                (_, true) => RevisionKind::Imported,
                (Change::First, _) => RevisionKind::First,
                _ => RevisionKind::Rewritten,
            };
            // A new location is a first observation, even when this input
            // already has a chain containing the exact bytes.
            if latest.is_some()
                && matches!(change, Change::First | Change::Rewritten)
                && !b.input.route.is_imported()
                && let Some(earlier) = same_as_earlier_chain(tx, b, agreement)?
            {
                rows.revision = Some(revision(next, produced, earlier));
                (next, earlier, None)
            } else {
                rows.revision = Some(revision(next, produced, next));
                (next, next, Some(0))
            }
        }
    };
    if let (Some(new_blob), Some(offset)) = (&b.new_blob, offset) {
        if offset.checked_add(new_blob.size) != Some(b.length) {
            return Err(StoreError::invalid(
                "the new bytes must reach the declared input end",
            ));
        }
        rows.extents = extents(new_blob, chain, offset);
    }
    if let Some(o) = &b.observation
        && !b.continues
    {
        let length = b.length;
        let stored = |produced| ObservationEffect::Stored {
            produced,
            revision: number,
            length,
        };
        let seen = match &b.change {
            Change::First | Change::Unchanged if b.input.route.is_imported() => {
                stored(RevisionKind::Imported)
            }
            Change::First => stored(RevisionKind::First),
            Change::Appended { .. } => stored(RevisionKind::Appended),
            Change::Rewritten => stored(RevisionKind::Rewritten),
            Change::Unchanged => ObservationEffect::Back {
                revision: number,
                length,
            },
            Change::Reparse { .. }
            | Change::Observed { .. }
            | Change::Shorter { .. }
            | Change::Disappeared => {
                unreachable!()
            }
        };
        // Only a plain, unmoved file's revision carries all the append
        // facts. A container's encoded hash and length and a database's
        // log facts travel with the observation.
        let revision_only = matches!(b.change, Change::Appended { .. })
            && o.database.is_none()
            && o.container.is_none()
            && last_location(tx, &b.input.id)?.is_some_and(|last| {
                last.machine == o.machine
                    && last.path_bytes == o.path_bytes
                    && last.class != crate::input_rows::ObservationClass::Deleted.as_str()
                    && o.facts.is_some_and(|f| {
                        last.device == Some(f.device as i64) && last.inode == Some(f.inode as i64)
                    })
            });
        if !revision_only {
            rows.observation = observation(b, seen)?;
        }
    }
    Ok((Some(chain), rows))
}

/// The earlier chain of the step's input whose bytes are exactly the step's:
/// its agreement with the new bytes reaches their end and its latest
/// revision is as long as they are.
fn same_as_earlier_chain(
    tx: &Connection,
    b: &Batch,
    agreement: Option<super::agreement::Agreement>,
) -> Result<Option<i64>> {
    // Empty inputs share no positive prefix, so the agreement forest has
    // no edge for them. Length alone establishes equality in this case.
    if b.length == 0 {
        return tx.scalar_optional(
            &format!(
                "SELECT number FROM inputs.chain c WHERE input=?1 AND {}=0
                 ORDER BY number DESC LIMIT 1",
                crate::source::chain_length_sql("c.input", "c.number")
            ),
            [&b.input.id],
        );
    }
    let Some(super::agreement::Agreement {
        begins_like: Some(chain),
        agrees_to,
    }) = agreement
    else {
        return Ok(None);
    };
    if agrees_to < b.length {
        return Ok(None);
    }
    let length = crate::source::chain_length(tx, &b.input.id, chain)?;
    Ok((length == Some(b.length)).then_some(chain))
}

/// A chain only grows: a step that continues or appends to it reaches at
/// least the chain's stored length, so every earlier revision keeps the bytes
/// it was stored with.
fn never_shorter(b: &Batch, stored: i64) -> Result<()> {
    if (b.length as i64) < stored {
        return Err(StoreError::Invalid(
            "a step cannot make its revision chain shorter".into(),
        ));
    }
    Ok(())
}

/// Where new bytes sit in their chain from `offset` on: one extent per blob
/// that holds them. The blob is committed even for an empty capture read;
/// extents describe covered source bytes, so empty
/// bytes have none.
pub(crate) fn extents(new_blob: &NewBlob, chain: i64, offset: u64) -> Vec<Extent> {
    let mut offset = offset as i64;
    new_blob
        .parts()
        .filter(|part| part.size > 0)
        .map(|part| {
            let extent = Extent {
                chain,
                offset,
                length: part.size as i64,
                blob: part.hash,
                blob_offset: 0,
            };
            offset += part.size as i64;
            extent
        })
        .collect()
}

/// New IDs sort by insertion: the commit number, then the observation's
/// place among those of its commit, both in fixed-width hex. A UUID
/// distinguishes independent archives with equal local counters.
fn observation_id(seq: i64, ordinal: u64, input: &str) -> String {
    format!("{seq:016x}-{ordinal:016x}-{}-{input}", uuid::Uuid::now_v7())
}

pub(crate) fn check_import_format(
    tx: &Connection,
    input: &str,
    member: Option<&ImportMember>,
) -> Result<()> {
    let Some(format) = member
        .and_then(|member| member.format.as_deref())
        .filter(|format| *format != "export-file")
    else {
        return Ok(());
    };
    let competing: bool = tx.scalar("SELECT EXISTS(SELECT 1 FROM inputs.input WHERE id=?1 AND origin NOT IN ('export-file',?2))
        OR EXISTS(SELECT 1 FROM inputs.observation WHERE input=?1 AND kind='imported' AND json_valid(details_json)
            AND json_type(details_json,'$.import_format')='text' AND json_extract(details_json,'$.import_format') NOT IN ('export-file',?2))",
        params![input,format])?;
    if competing {
        return Err(StoreError::Conflict(
            "this import was already parsed as another origin; changing its format is unsupported"
                .into(),
        ));
    }
    Ok(())
}

row! {
    /// Where and as what file the input was last observed.
    struct LastLocation {
        machine: String,
        path_bytes: Vec<u8>,
        class: String,
        device: Option<i64>,
        inode: Option<i64>,
    }
    statements {
        const OF_INPUT = "SELECT machine, path_bytes, kind AS class, file_device AS device,
            file_inode AS inode FROM inputs.observation
            WHERE input = ?1 ORDER BY commit_number DESC, id DESC LIMIT 1";
    }
}

fn last_location(tx: &Connection, input: &str) -> Result<Option<LastLocation>> {
    tx.maybe(&LastLocation::OF_INPUT, [input])
}

/// The observation a step records, checked against what the archive
/// already holds for the input.
fn observation(b: &Batch, seen: ObservationEffect) -> Result<Option<ObservationRow>> {
    let Some(o) = &b.observation else {
        return Ok(None);
    };

    let container = o
        .container
        .as_ref()
        .map(crate::container_members::check_shape)
        .transpose()?;
    let f = o.facts;
    Ok(Some(ObservationRow {
        id: String::new(),
        machine: o.machine.clone(),
        host: Some(o.host.clone()),
        path_bytes: o.path_bytes.clone(),
        seen,
        device: f.map(|f| f.device as i64),
        inode: f.map(|f| f.inode as i64),
        size: f.map(|f| f.size as i64),
        mtime_ns: f.map(|f| f.mtime_ns as i64),
        ctime_ns: f.map(|f| f.ctime_ns as i64),
        polylogue_version: env!("CARGO_PKG_VERSION").to_owned(),
        seen_at: o.seen_at_ms,
        details_json: match (&o.import, &o.database) {
            _ if b.input.route.is_imported() || o.import.is_some() => imports::details(b)?,
            (None, None)
                if let Some(c) = &container
                    && c.format == "zstd" =>
            {
                Some(
                    serde_json::json!({"encoded": [c.container.to_string(), c.position]})
                        .to_string(),
                )
            }
            (None, Some(log)) => Some(serde_json::to_string(
                &serde_json::json!({"database_wal": log.wal.map(crate::tool_databases::facts_json)}),
            )?),
            _ => None,
        },
        container,
    }))
}

#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<RevisionLength>();
    check.row::<RevisionExists>();
    check.row::<LatestRevision>();
    check.row::<LastLocation>();
}

/// Agreement can span an arbitrarily large chunked document. Open only
/// the encoding currently being compared, including on repeated chunks.
struct PreparedReader<'a, I> {
    parts: I,
    encodings: &'a BTreeMap<BlobHash, &'a PreparedBytes>,
    skip: u64,
    current: Option<hashed_blobs::BlobReader>,
}

impl<I: Iterator<Item = crate::Chunk>> std::io::Read for PreparedReader<'_, I> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        use std::io::Seek as _;
        loop {
            if let Some(reader) = &mut self.current {
                let n = reader.read(out)?;
                if n != 0 || out.is_empty() {
                    return Ok(n);
                }
                self.current = None;
            }
            let Some(part) = self.parts.next() else {
                return Ok(0);
            };
            if self.skip >= part.size {
                self.skip -= part.size;
                continue;
            }
            let file = self
                .encodings
                .get(&part.hash)
                .ok_or_else(|| std::io::Error::other("prepared chunk missing"))?;
            let mut reader = file.reader().map_err(std::io::Error::other)?;
            if self.skip != 0 {
                reader.seek(std::io::SeekFrom::Start(self.skip))?;
                self.skip = 0;
            }
            self.current = Some(reader);
        }
    }
}

impl WriterThread {
    /// For each batch that starts a chain of an input with earlier chains,
    /// the earlier chain its bytes begin like for longest and through which
    /// byte. Compare prepared encodings against this writer’s current head.
    fn agreements(&self, group: &[PreparedBatch]) -> Result<Vec<Option<Agreement>>> {
        let starts: Vec<_> = group
            .iter()
            .enumerate()
            .filter_map(|(position, item)| {
                let b = item.batch();
                if item.expects_missing() {
                    return None;
                }
                match (
                    &b.new_blob,
                    &b.change,
                    b.continues || b.input.route.is_imported(),
                ) {
                    (Some(blob), Change::First | Change::Rewritten, false) => {
                        Some((position, b.input.id.as_str(), blob))
                    }
                    _ => None,
                }
            })
            .collect();
        let mut agreements = vec![None; group.len()];
        if starts.is_empty() {
            return Ok(agreements);
        }
        let conn = &self.conn;
        // Most starts have no recorded chain. Look up the latest in one
        // statement for the group before opening any chain histories.
        let mut query = conn.prepare_cached(
            "SELECT (SELECT r.chain FROM inputs.revision r WHERE r.input = chosen.value
                     ORDER BY r.number DESC LIMIT 1)
             FROM json_each(?1) chosen ORDER BY chosen.key",
        )?;
        let inputs: Vec<_> = starts.iter().map(|(_, input, _)| input).collect();
        let latest = query
            .query_map([serde_json::to_string(&inputs)?], |row| row.get(0))?
            .collect::<rusqlite::Result<Vec<Option<i64>>>>()?;
        let mut store = None;
        for ((position, input, new_blob), latest) in starts.into_iter().zip(latest) {
            let Some(latest) = latest else { continue };
            if store.is_none() {
                store = Some(Arc::new(self.shared.location.blobs()?));
            }
            let store = store.as_ref().expect("opened blobs");
            let lengths: BTreeMap<i64, u64> = conn
                .prepare_cached(&format!(
                    "SELECT number, {} FROM inputs.chain c WHERE input = ?1",
                    crate::source::chain_length_sql("c.input", "c.number")
                ))?
                .query_map([input], |row| Ok((row.get(0)?, row.get::<_, i64>(1)?)))?
                .map(|row| row.map(|(chain, length)| (chain, length.max(0) as u64)))
                .collect::<rusqlite::Result<_>>()?;
            let catalog = self.shared.location.paths.inputs_db();
            let encodings: BTreeMap<_, _> = group[position]
                .files()
                .iter()
                .map(|f| (f.hash(), f))
                .collect();
            let recorded = agreement::recorded(conn, input)?;
            // Earlier bytes that cannot be read are known to agree on nothing:
            // no agreement is the lower bound that is always true.
            let compare = |chain: i64, from: u64| {
                let end = new_blob.size.min(lengths[&chain]);
                let new = PreparedReader {
                    parts: new_blob.parts(),
                    encodings: &encodings,
                    skip: from,
                    current: None,
                }
                .take(end - from);
                let stored =
                    crate::blobs::StoredChain::load_on(conn, &catalog, input, chain, from..end)?;
                let found = agreement::first_difference(
                    new,
                    stored.reader_from(Arc::clone(store), from)?,
                    from,
                );
                stored.release();
                found
            };
            let compared = recorded
                .agreement(Some(latest), new_blob.size, &lengths, compare)
                .and_then(|prefix| {
                    // New chains keep the newest longest prefix. A full read can
                    // instead reuse a complete earlier chain hidden by a tie.
                    if matches!(
                        group[position].batch().change,
                        Change::First | Change::Rewritten
                    ) && prefix.agrees_to == new_blob.size
                        && prefix
                            .begins_like
                            .is_some_and(|peer| lengths[&peer] > new_blob.size)
                    {
                        for (&chain, &length) in lengths.iter().rev() {
                            if length != new_blob.size {
                                continue;
                            }
                            let compared = match compare(chain, 0) {
                                Ok(bytes) => bytes,
                                Err(StoreError::Stopped) => return Err(StoreError::Stopped),
                                Err(error) => {
                                    crate::log!(
                                        warning,
                                        "capture: checking rewrite against chain {chain}: {error}"
                                    );
                                    continue;
                                }
                            };
                            if compared == length {
                                return Ok(Agreement {
                                    begins_like: Some(chain),
                                    agrees_to: length,
                                });
                            }
                        }
                    }
                    Ok(prefix)
                });
            agreements[position] = Some(match compared {
                Ok(agreement) => agreement,
                Err(StoreError::Stopped) => return Err(StoreError::Stopped),
                Err(error) => {
                    crate::log!(warning, "capture: comparing earlier chain bytes: {error}");
                    Agreement::NONE
                }
            });
        }
        Ok(agreements)
    }
}
