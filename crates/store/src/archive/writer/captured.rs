//! One commit turn appends new bodies, syncs once and commits their
//! catalog entries with the accepted source units in a single transaction.

use super::*;
use crate::ConnExt as _;
use crate::OptionExt as _;
use crate::blobs::StoredChain;
use crate::bytes::SegmentHome;
use crate::input_rows::{self, Found, ObservationClass, RevisionKind};
use crate::read::RevisionPoint;
use crate::row::{Rows as _, row};
use crate::staging::{Op, PreparedBody, Store};
use crate::{ImportMember, Observation};
use polylogue_model::BlobHash;
use rusqlite::{Transaction, params};
use std::collections::HashSet;
use std::time::Instant;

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

/// The synced archive position and one answer per original, in submission order.
pub type StoredGroup = Committed<Vec<Result<StoredInput>>>;

impl StoredGroup {
    /// The answer for a group of one step.
    pub fn one(mut self) -> Result<Committed<StoredInput>> {
        let stored = self.outcome.pop().expect("every step is answered")?;
        Ok(Committed {
            position: self.position,
            outcome: stored,
        })
    }
}

impl ArchiveSender {
    /// Store one indivisible source unit. No derived writer participates.
    pub fn commit_group(&self, unit: Vec<Store>) -> Result<StoredGroup> {
        self.commit_groups(vec![unit])
    }

    /// Share a commit without sharing the fate of independent source units.
    pub fn commit_groups(&self, units: Vec<Vec<Store>>) -> Result<StoredGroup> {
        self.enqueue_originals(units, true)?
            .recv()
            .map_err(|std::sync::mpsc::RecvError| self.0.gone())
    }

    /// Queue a step that brings no bytes. A refusal is reported at the next
    /// flush.
    pub fn observe(&self, step: Store) -> Result<()> {
        self.send_capture(Capture::Admit(Submission::Originals {
            units: vec![vec![step]],
            live: false,
            reply: None,
        }))
    }

    /// Queue originals without occupying a worker while they commit.
    /// A live change closes the current turn at its own position.
    pub fn enqueue_originals(
        &self,
        mut units: Vec<Vec<Store>>,
        live: bool,
    ) -> Result<Receiver<StoredGroup>> {
        units.retain(|unit| !unit.is_empty());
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
        units: Vec<Vec<Store>>,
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
                .flat_map(Store::files)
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

/// The files of a malformed step never reach the segment. A valid step can
/// still encounter a conflicting head or a refused source inside the
/// transaction. Its synced bytes then remain in the catalog.
struct Unit<'a> {
    items: &'a [Store],
    /// For each item, the earlier chain that holds exactly its bytes.
    same: Result<Vec<Option<i64>>>,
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
                        let root = &self.shared.location.root;
                        let same = match items.iter().try_for_each(|item| item.check(root)) {
                            Ok(()) => Ok(items
                                .iter()
                                .map(|item| self.earlier_chain(item))
                                .collect::<Result<_>>()?),
                            Err(error) => Err(error),
                        };
                        units.push(Unit { items, same });
                    }
                }
                Submission::Blobs(files, _) => standalone.extend(files.iter()),
            }
        }
        let mut work = WriteReport::default();
        let files = units
            .iter()
            .filter(|unit| unit.same.is_ok())
            .flat_map(|unit| unit.items.iter().flat_map(Store::files))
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
        for Unit { items, same } in units {
            let same = match same {
                Ok(same) => same,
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
                .iter()
                .zip(same)
                .map(|(item, same)| {
                    let (stored, wrote) = store_item(&tx, item, seq, &mut next, same)?;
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

/// Writes one step's rows. `same` is the earlier chain that holds exactly
/// the bytes of a replacement. Answers where the input's bytes are, and
/// whether any row was written.
fn store_item(
    tx: &Transaction<'_>,
    item: &Store,
    seq: i64,
    ordinal: &mut u64,
    same: Option<i64>,
) -> Result<(StoredInput, bool)> {
    let input = item.input.id.as_str();
    let seen = item.seen.as_ref();
    let imported = item.input.route.is_imported();
    check_import_format(tx, input, seen.and_then(|o| o.import.as_ref()))?;
    let latest = RevisionPoint::latest(tx, input)?;
    let next = latest.map_or(1, |latest| latest.number + 1);
    // A new revision, the chain its extents go to with their place in it,
    // and what the observation says.
    let mut new = None;
    let mut bytes = None;
    let (point, found) = match &item.op {
        Op::Append { to, body } => {
            newest_is(latest, Some(*to))?;
            let point = RevisionPoint {
                number: seen.map_or(to.number, |_| next),
                chain: to.chain,
                length: to
                    .length
                    .checked_add(body.len())
                    .or_invalid("input exceeds archive address space")?,
            };
            new = Some(RevisionKind::Appended);
            bytes = Some((to.length, body));
            let unmoved = match seen {
                Some(o) => only_grew(tx, input, o)?,
                None => true,
            };
            let found = Found::Stored(RevisionKind::Appended, point);
            (point, (!unmoved).then_some(found))
        }
        Op::Replace { body, .. } if imported && latest.is_some() => {
            let known = latest.expect("matched");
            holds_import(tx, input, known, body)?;
            let found = Found::Stored(RevisionKind::Imported, known);
            (known, Some(found))
        }
        Op::Replace { over, body } => {
            // It was compared before this transaction, in which an earlier
            // unit may have made that chain longer.
            let same = match same {
                Some(chain) => (crate::source::chain_length(tx, input, chain)? == Some(body.len()))
                    .then_some(chain),
                None => None,
            };
            let kind = if imported {
                RevisionKind::Imported
            } else {
                newest_is(latest, *over)?;
                match latest {
                    None => RevisionKind::First,
                    Some(_) => RevisionKind::Rewritten,
                }
            };
            let point = RevisionPoint {
                number: next,
                chain: same.unwrap_or(next),
                length: body.len(),
            };
            new = Some(kind);
            bytes = same.is_none().then_some((0, body));
            (point, Some(Found::Stored(kind, point)))
        }
        Op::Seen(point) => {
            let stored: bool = tx.scalar(
                "SELECT EXISTS(SELECT 1 FROM inputs.revision
                 WHERE input=?1 AND number=?2 AND chain=?3 AND length=?4)",
                params![input, point.number, point.chain, point.length as i64],
            )?;
            if !stored {
                return Err(StoreError::invalid("observed revision point is not stored"));
            }
            (*point, Some(Found::Back(*point)))
        }
        Op::Prefix { chain, length } => {
            let point = RevisionPoint {
                number: latest.map_or(0, |latest| latest.number),
                chain: *chain,
                length: *length,
            };
            let (chain, length) = (*chain, *length);
            (point, Some(Found::Prefix { chain, length }))
        }
        Op::Gone => (
            latest.or_invalid("an input never stored cannot be gone")?,
            Some(Found::Deleted),
        ),
    };
    if let Some(kind) = new {
        input_rows::input(tx, input, &item.input.format)?;
        input_rows::revision(tx, input, kind, point, seen, seq)?;
        if kind != RevisionKind::Appended && point.chain == point.number {
            input_rows::chain(tx, input, point.number, seq)?;
        }
        if let Some((offset, body)) = bytes {
            input_rows::extents(tx, input, point.chain, offset, body.parts(), seq)?;
        }
    }
    let mut changed = new.is_some();
    if let (Some(o), Some(found)) = (seen, found) {
        let details = details(o)?;
        let details = details.as_deref();
        if changed || !imported || !imported_before(tx, input, o, point.length, details)? {
            changed = true;
            *ordinal += 1;
            let id = observation_id(seq, *ordinal, input);
            input_rows::observation(tx, input, &id, o, &found, details, seq)?;
        }
    }
    if changed {
        crate::fault::check("import.rows", input)?;
    }
    Ok((
        StoredInput {
            input: input.to_owned(),
            revision: point.number,
            chain: point.chain,
            length: point.length,
            already_stored: new.is_none(),
            bytes_written: 0,
        },
        changed,
    ))
}

/// A step's bytes were compared with `expected`; they say nothing of a
/// revision stored since.
fn newest_is(latest: Option<RevisionPoint>, expected: Option<RevisionPoint>) -> Result<()> {
    if latest == expected {
        return Ok(());
    }
    Err(StoreError::SourceChanged(
        "the stored head changed before the commit",
    ))
}

/// The input an import is named by holds exactly the import's bytes. An
/// empty one still owns an encoded empty frame.
fn holds_import(
    tx: &Connection,
    input: &str,
    known: RevisionPoint,
    body: &PreparedBody,
) -> Result<()> {
    let [whole] = body.parts() else {
        return Err(StoreError::internal("an import is one blob"));
    };
    let hash = &whole.hash().0[..];
    let same: bool = tx.scalar(
        "SELECT EXISTS(SELECT 1 FROM inputs.blob WHERE hash=?3 AND length=?4)
            AND (SELECT CASE WHEN ?4 = 0 THEN count(*) = 0
                 ELSE count(*) = 1 AND min(chain_offset)=0 AND min(blob_offset)=0
                    AND min(length)=?4 AND min(blob)=?3 END
                 FROM inputs.extent WHERE input=?1 AND chain=?2)",
        params![input, known.chain, hash, body.len() as i64],
    )?;
    if known.length != body.len() || !same {
        return Err(StoreError::Conflict(
            "an import named by its bytes holds other bytes".into(),
        ));
    }
    Ok(())
}

/// Whether an append is of a plain file still where the input was last
/// observed, so its revision carries every fact. A container's encoded hash
/// and a database's log facts travel with the observation.
fn only_grew(tx: &Connection, input: &str, o: &Observation) -> Result<bool> {
    Ok(o.database.is_none()
        && o.container.is_none()
        && last_location(tx, input)?.is_some_and(|last| {
            last.machine == o.machine
                && last.path_bytes == o.path_bytes
                && last.class != ObservationClass::Deleted.as_str()
                && o.facts.is_some_and(|f| {
                    last.device == Some(f.device as i64) && last.inode == Some(f.inode as i64)
                })
        }))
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

/// What an observation keeps beside its columns: for an import, the member
/// it was read as and its place in its containers; else the encoding or the
/// database log the bytes were read from.
fn details(o: &Observation) -> Result<Option<String>> {
    let details = if let Some(member) = &o.import {
        let mut details = serde_json::json!({"import_container": positions(o), "import": member});
        if let Some(format) = &member.format {
            details["import_format"] = format.clone().into();
        }
        details
    } else if let Some(log) = &o.database {
        serde_json::json!({"database_wal": log.wal.map(crate::tool_databases::facts_json)})
    } else if let Some(c) = o.container.as_ref().filter(|c| c.format == "zstd") {
        serde_json::json!({"encoded": [c.container.to_string(), c.position]})
    } else {
        return Ok(None);
    };
    Ok(Some(serde_json::to_string(&details)?))
}

/// Positions in the containers around a member, from the submitted one in.
fn positions(o: &Observation) -> Vec<(String, u64)> {
    let mut positions = Vec::new();
    let mut place = o.container.as_ref();
    while let Some(member) = place {
        positions.push((member.container.to_string(), member.position));
        place = member.within.as_deref();
    }
    positions.reverse();
    positions
}

/// Whether the archive holds this very sighting of an import: the same
/// member at the same place of the same file. An observation without its
/// container's positions keeps its own identity: shared bytes or a unique
/// name cannot prove a missing position.
fn imported_before(
    tx: &Connection,
    input: &str,
    o: &Observation,
    length: u64,
    details: Option<&str>,
) -> Result<bool> {
    tx.scalar(
        "SELECT EXISTS(SELECT 1 FROM inputs.observation o
         WHERE o.input=?1 AND o.machine=?2 AND o.path_bytes=?3
           AND o.kind='imported' AND o.length=?4
           AND o.file_inode IS ?5 AND o.file_mtime_ns IS ?6
           AND o.revision=(SELECT max(number) FROM inputs.revision WHERE input=?1)
           AND json_extract(o.details_json,'$.import_container') IS json_extract(?7,'$.import_container')
           AND json_extract(o.details_json,'$.import') IS json_extract(?7,'$.import')
           AND json_extract(o.details_json,'$.import_format') IS json_extract(?7,'$.import_format'))",
        params![
            input,
            o.machine,
            o.path_bytes,
            length as i64,
            o.facts.map(|f| f.inode as i64),
            o.facts.map(|f| f.mtime_ns as i64),
            details,
        ],
    )
}

#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<RevisionLength>();
    check.row::<RevisionExists>();
    check.row::<LastLocation>();
}

impl WriterThread {
    /// The newest earlier chain of the input that holds exactly the bytes of
    /// a replacement, found by comparing them with every chain as long. One
    /// whose bytes cannot be read is known to equal nothing.
    fn earlier_chain(&self, item: &Store) -> Result<Option<i64>> {
        let Op::Replace {
            over: Some(_),
            body,
        } = &item.op
        else {
            return Ok(None);
        };
        if item.input.route.is_imported() {
            return Ok(None);
        }
        let (input, length) = (item.input.id.as_str(), body.len());
        let chains: Vec<i64> = self
            .conn
            .prepare_cached(&format!(
                "SELECT number FROM inputs.chain c WHERE input=?1 AND {}=?2 ORDER BY number DESC",
                crate::source::chain_length_sql("c.input", "c.number")
            ))?
            .query_map(params![input, length as i64], |row| row.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        if chains.is_empty() {
            return Ok(None);
        }
        let store = Arc::new(self.shared.location.blobs()?);
        let catalog = self.shared.location.paths.inputs_db();
        for chain in chains {
            let stored = StoredChain::load_on(&self.conn, &catalog, input, chain, 0..length)?;
            let equal = body.equals(stored.reader(Arc::clone(&store)));
            stored.release();
            match equal {
                Ok(true) => return Ok(Some(chain)),
                Ok(false) => {}
                Err(StoreError::Stopped) => return Err(StoreError::Stopped),
                Err(error) => crate::log!(
                    warning,
                    "capture: comparing a rewrite with chain {chain}: {error}"
                ),
            }
        }
        Ok(None)
    }
}
