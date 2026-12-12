//! Producers prepare bytes and parsed rows. The inputs writer admits source
//! units and passes only durable receipts and their parses to the index.
//! An ordinary replay can use a checked, already durable snapshot directly.
use super::*;
use crate::archive::writer::{Committed as ArchiveCommit, Handoff};
use crate::staging::{PreparedBatch, PreparedBytes, StoredInput};
use std::collections::BTreeMap;

/// Prepared callbacks travel with the source batch (and its memory charge).
pub(super) struct ParsedBatch {
    pub source: Batch,
    pub parts: Vec<PreparedPart>,
}

impl ParsedBatch {
    pub(super) fn prepare(
        writer: &WriterSender,
        mut source: Batch,
        decoded: &[PreparedBytes],
    ) -> Result<Self> {
        let mut snapshot = attachments::Snapshot::default();
        snapshot.pending(decoded);
        let parts = prepare_parts(writer, &mut source, &mut snapshot)?;
        Ok(Self { source, parts })
    }
}

fn prepare_parts(
    writer: &WriterSender,
    batch: &mut Batch,
    snapshot: &mut attachments::Snapshot,
) -> Result<Vec<PreparedPart>> {
    std::mem::take(&mut batch.parse)
        .into_iter()
        .map(|part| {
            let part = crate::timing::time(crate::timing::TimedStage::Store, || {
                part.prepare(|hash| snapshot.available(Some(writer), hash))
            })?;
            part.input_events().check(&batch.input.id)?;
            Ok(part)
        })
        .collect()
}

/// ParsedGroup rows of bytes the archive has committed, handed to the index
/// writer together. An atomic group's rows commit together or not at all.
/// A group with no rows waits for the index to take in its archive commit.
pub(super) struct ParsedGroup {
    pub batches: Vec<ParsedBatch>,
    pub atomic: bool,
    /// Every batch only parses bytes stored before (no capture of new bytes
    /// or a new observation): its rows can be made again from stored bytes,
    /// so a stop may drop them.
    pub replay: bool,
    /// Nobody waits to read its rows at once (catch-up, or a group sent
    /// without a reply): the writer's open batch may stay open after it.
    pub held: bool,
    /// Its sender hands over its next group only after this one commits.
    pub sender_waits: bool,
    pub reply: Reply,
    /// Release pressure when the index takes or drops this group.
    pub from_capture: Option<Arc<Handoff>>,
}

impl ParsedGroup {
    pub(super) fn checkpoint(&self) -> Option<&ParseCheckpoint> {
        match &self.reply {
            Reply::Parse { checkpoint, .. } => Some(checkpoint),
            Reply::Nobody | Reply::Stored { .. } => None,
        }
    }

    /// The index writer has taken the group into a transaction it forms.
    pub(super) fn taken(&mut self) {
        if let Some(capture) = self.from_capture.take() {
            capture.taken();
        }
    }
}

impl Drop for ParsedGroup {
    /// A group dropped before it was taken in (a stop, a writer gone) no
    /// longer keeps the inputs writer forming its next commit.
    fn drop(&mut self) {
        self.taken();
    }
}

/// Who waits for a [`ParsedGroup`] group.
pub(super) enum Reply {
    /// Nobody: a failure is reported at the next flush.
    Nobody,
    /// One group of parser callbacks, admitted as a single unit.
    Parse {
        checkpoint: ParseCheckpoint,
        reply: SyncSender<Result<ParseCheckpoint>>,
    },
    /// A capture group, answered with where each of its batches is stored:
    /// `stored` for every batch of the group, `positions` naming the batches
    /// whose rows these are.
    Stored {
        stored: Vec<Result<StoredInput>>,
        positions: Vec<usize>,
        reply: SyncSender<Vec<Result<Committed>>>,
    },
}

// A package or one consistent database read is one capture group. A pool
// flush may contain several independent file samples.
fn is_atomic_capture_group(items: &[PreparedBatch]) -> bool {
    items.iter().any(|item| {
        crate::container_members::container_of(item.batch()).is_some()
            || item
                .batch()
                .observation
                .as_ref()
                .is_some_and(|observation| observation.import.is_some())
            || item
                .batch()
                .capture_read
                .as_ref()
                .is_some_and(|capture_read| {
                    capture_read.route == crate::source_read::ReadRoute::ExplicitImport
                        || matches!(
                            capture_read.file_state,
                            Some(crate::source_read::SourceFileState::Database { .. })
                        )
                })
    })
}

impl Batch {
    /// This replay needs only the stored chain. Derived attachments or
    /// observations must go through the archive writer first.
    pub(crate) fn replays_stored_bytes(&self) -> bool {
        matches!(self.change, Change::Reparse { .. })
            && self.new_blob.is_none()
            && self.observation.is_none()
            && self.blobs.is_empty()
            && self.capture_read.is_none()
    }

    /// The batch as parsed rows of the stored chain `chain`.
    fn into_parsed(mut self, chain: i64) -> Self {
        self.change = Change::Reparse { chain };
        self.continues = false;
        self.new_blob = None;
        self.observation = None;
        self.blobs.clear();
        self
    }
}

impl crate::archive::writer::ArchiveSender {
    /// Commits original bytes and their observations without waiting for
    /// the index to follow. Only groups without derived rows can use this.
    pub fn admit_group(
        &self,
        group: Vec<PreparedBatch>,
    ) -> Result<ArchiveCommit<Vec<Result<StoredInput>>>> {
        self.admit_groups(vec![group])
    }

    /// Admit independent paths in one flush. Each path is indivisible and
    /// its replies occupy its original places even when it is refused.
    pub fn admit_groups(
        &self,
        mut units: Vec<Vec<PreparedBatch>>,
    ) -> Result<ArchiveCommit<Vec<Result<StoredInput>>>> {
        units.retain(|unit| !unit.is_empty());
        if units
            .iter()
            .flatten()
            .any(|item| !item.batch().parse.is_empty() || !item.parts.is_empty())
        {
            return Err(StoreError::internal(
                "archive admission cannot carry parsed rows",
            ));
        }
        if units.is_empty() {
            return Ok(ArchiveCommit {
                position: self.committed_position(),
                outcome: Vec::new(),
            });
        }
        let (reply, wait) = sync_channel(1);
        self.admit(CaptureJob {
            units,
            atomic: true,
            replay: false,
            live: true,
            reply: CaptureReply::Archive(reply),
        })?;
        wait.recv().map_err(|_| StoreError::WriterGone)
    }
}

impl WriterSender {
    /// A failure after handover is reported at the next flush.
    pub fn send(&self, batch: Batch) -> Result<()> {
        if batch.new_blob.is_some() || !batch.blobs.is_empty() {
            return Err(StoreError::invalid("source bytes require a prepared batch"));
        }
        let parsed = ParsedBatch::prepare(self, batch, &[])?;
        if !parsed.source.replays_stored_bytes() {
            let mut item = PreparedBatch::new(parsed.source, Vec::new());
            item.parts = parsed.parts;
            return self.archive.admit(CaptureJob {
                atomic: false,
                live: false,
                replay: caught_up_input(item.batch()),
                units: vec![vec![item]],
                reply: CaptureReply::Nobody {
                    index: self.index.clone(),
                    report: self.archive.report().clone(),
                },
            });
        }
        self.index
            .send(IndexWriterMessage::Batch(ParsedGroup {
                batches: vec![parsed],
                atomic: false,
                replay: true,
                held: true,
                sender_waits: false,
                reply: Reply::Nobody,
                from_capture: None,
            }))
            .map_err(|_| StoreError::WriterGone)
    }

    /// Stores a group of batches and their prepared files and waits for
    /// their parsed rows to commit; answers, per batch, where its bytes are
    /// stored and what its parse committed.
    pub fn store_group(&self, group: Vec<PreparedBatch>) -> Result<Vec<Result<Committed>>> {
        self.enqueue(group, false, Waits::Reader)?
            .recv()
            .map_err(|_| StoreError::WriterGone)
    }

    /// Puts the group's files and commits its archive rows, then hands its
    /// parsed rows to the index writer; the receiver answers once they are
    /// committed, with where each batch is stored. Independent inputs have separate
    /// refusal boundaries; one capture group (a package, one
    /// consistent database read) succeeds or fails as a whole. `waits` says
    /// who waits for the commit, which decides when the index writer's open
    /// batch commits (docs/architecture.md, index commits).
    pub fn enqueue_group(
        &self,
        group: Vec<PreparedBatch>,
        waits: Waits,
    ) -> Result<Receiver<Vec<Result<Committed>>>> {
        self.enqueue(group, false, waits)
    }

    /// Tells the index writer that its senders have nothing more on the
    /// way: an open batch commits now instead of waiting for more.
    pub fn nothing_coming(&self) {
        if let Ok(wake) = self.index.wake.lock()
            && let Some(wake) = wake.as_ref()
        {
            let _ = wake.try_send(IndexWriterMessage::NothingComing);
        }
    }

    /// As [`Self::enqueue_group`], for a live input's group: the inputs
    /// writer closes the commit it is forming when this group arrives, and
    /// the index writer commits its open batch with it, so a live change
    /// waits for at most the groups already taken.
    pub fn enqueue_live_group(
        &self,
        group: Vec<PreparedBatch>,
    ) -> Result<Receiver<Vec<Result<Committed>>>> {
        self.enqueue(group, true, Waits::Reader)
    }

    /// These bytes already belong to the archive. Only attachments
    /// decoded by this parse need admission before its index unit.
    pub fn enqueue_parse(
        &self,
        batch: Batch,
        decoded: Vec<PreparedBytes>,
        waits: Waits,
        checkpoint: ParseCheckpoint,
    ) -> Result<Receiver<Result<ParseCheckpoint>>> {
        if batch.parse.is_empty() || !batch.replays_stored_bytes() {
            return Err(StoreError::internal(
                "a continuation needs a parse of stored bytes",
            ));
        }
        let parsed = ParsedBatch::prepare(self, batch, &decoded)?;
        self.archive.store_blobs(decoded)?;
        let (reply, wait) = sync_channel(1);
        self.index
            .send(IndexWriterMessage::Batch(ParsedGroup {
                batches: vec![parsed],
                atomic: true,
                replay: true,
                held: waits != Waits::Reader,
                sender_waits: waits == Waits::Sender,
                reply: Reply::Parse { checkpoint, reply },
                from_capture: None,
            }))
            .map_err(|_| StoreError::WriterGone)?;
        Ok(wait)
    }

    fn enqueue(
        &self,
        mut group: Vec<PreparedBatch>,
        live: bool,
        waits: Waits,
    ) -> Result<Receiver<Vec<Result<Committed>>>> {
        let mut snapshot = attachments::Snapshot::default();
        snapshot.pending(group.iter().flat_map(PreparedBatch::files));
        for item in &mut group {
            item.parts = prepare_parts(self, item.batch_mut(), &mut snapshot)?;
        }
        drop(snapshot);
        let (reply, wait) = sync_channel(1);
        if group.is_empty() {
            let _ = reply.send(Vec::new());
            return Ok(wait);
        }
        let atomic = is_atomic_capture_group(&group);
        let replay = group.iter().all(|item| caught_up_input(item.batch()));
        let position = self.archive.committed_position();
        let receipts = if group
            .iter()
            .all(|item| item.files().is_empty() && item.batch().replays_stored_bytes())
        {
            let conn = open_archive_reads(&self.index.location)?;
            read_replay_receipts(&conn, position.inputs, &group)?
        } else {
            None
        };
        let job = CaptureJob {
            units: if atomic || receipts.is_some() {
                vec![group]
            } else {
                group.into_iter().map(|item| vec![item]).collect()
            },
            atomic,
            replay,
            live,
            reply: CaptureReply::Index {
                index: self.index.clone(),
                waits,
                reply,
            },
        };
        if let Some(stored) = receipts {
            job.finish(position, stored.into_iter().map(Ok).collect(), None);
        } else {
            self.archive.admit(job)?;
        }
        Ok(wait)
    }
}

pub(crate) struct CaptureJob {
    pub(crate) units: Vec<Vec<PreparedBatch>>,
    pub(crate) atomic: bool,
    pub(crate) live: bool,
    replay: bool,
    reply: CaptureReply,
}

enum CaptureReply {
    Nobody {
        index: Arc<WriterQueue>,
        report: Arc<Mutex<WriteReport>>,
    },
    Archive(SyncSender<ArchiveCommit<Vec<Result<StoredInput>>>>),
    Index {
        index: Arc<WriterQueue>,
        waits: Waits,
        reply: SyncSender<Vec<Result<Committed>>>,
    },
}

/// Who waits for a group's rows to commit in the index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Waits {
    /// A caller that reads them at once: the index writer's open batch
    /// commits with the group.
    Reader,
    /// Their sender, which hands over its next group only after this one
    /// commits (an export's deliveries, a database capture's batches): the
    /// batch commits once the writer has taken everything that was waiting.
    Sender,
    /// Nobody (catch-up): they commit with the batch, and the group is
    /// answered after admission. Catch-up tracks publication on its receipt.
    Nobody,
}

impl CaptureJob {
    pub(crate) fn finish(
        self,
        position: Position,
        stored: Vec<Result<StoredInput>>,
        handoff: Option<&Arc<Handoff>>,
    ) {
        let Self {
            units,
            atomic,
            replay,
            reply,
            ..
        } = self;
        let mut parsed = Vec::new();
        let mut positions = Vec::new();
        // Free the encodings and release each charge exactly once. Only a
        // successful batch with parse work transfers its charge to the index.
        for (at, (mut item, receipt)) in units.into_iter().flatten().zip(&stored).enumerate() {
            if let Ok(receipt) = receipt
                && !item.parts.is_empty()
            {
                let parts = std::mem::take(&mut item.parts);
                parsed.push(ParsedBatch {
                    source: item.into_batch().into_parsed(receipt.chain),
                    parts,
                });
                positions.push(at);
            }
        }
        let (index, waits, reply) = match reply {
            CaptureReply::Archive(reply) => {
                let _ = reply.send(ArchiveCommit {
                    position,
                    outcome: stored,
                });
                return;
            }
            CaptureReply::Nobody { index, report } => {
                for result in stored {
                    if let Err(error) = result {
                        report
                            .locked()
                            .errors
                            .push(polylogue_model::Failure::new("storing input", &error));
                    }
                }
                if parsed.is_empty() {
                    return;
                }
                (index, Waits::Nobody, Reply::Nobody)
            }
            CaptureReply::Index {
                index,
                waits,
                reply,
            } => {
                if stored.iter().all(Result::is_err) {
                    let _ = reply.send(stored_answer(stored, &[], Vec::new(), atomic));
                    return;
                }
                (
                    index,
                    waits,
                    Reply::Stored {
                        stored,
                        positions,
                        reply,
                    },
                )
            }
        };
        let _ = index.send(IndexWriterMessage::Batch(ParsedGroup {
            batches: parsed,
            atomic,
            replay,
            held: waits != Waits::Reader,
            sender_waits: waits == Waits::Sender,
            reply,
            from_capture: handoff.map(Handoff::sent),
        }));
    }
}

impl WriterSender {
    /// Stores one import's bytes: a batch with an observation and no parsed
    /// rows.
    pub fn store_bytes(&self, file: PreparedBytes, batch: Batch) -> Result<StoredInput> {
        if file.owner != self.index.location.root
            || batch.new_blob.is_some()
            || !batch.blobs.is_empty()
            || !batch.parse.is_empty()
            || batch.observation.is_none()
        {
            return Err(StoreError::Invalid(
                "storing bytes takes one private file of this archive and a batch without rows"
                    .into(),
            ));
        }
        self.store_group(vec![PreparedBatch::new(batch, vec![file])])?
            .pop()
            .or_internal("a stored group answered nothing")?
            .map(|committed| committed.stored)
    }

    /// Store an unattached body on this archive's inputs writer.
    pub fn store_blob(&self, file: PreparedBytes) -> Result<BlobHash> {
        let hash = file.hash();
        self.archive.store_blobs(vec![file])?;
        Ok(hash)
    }
}

/// A transaction can be visible in SQLite before the writer syncs its log.
/// Validate every range in one read snapshot covered by the durable position.
fn read_replay_receipts(
    conn: &Connection,
    durable_inputs: u64,
    group: &[PreparedBatch],
) -> Result<Option<Vec<StoredInput>>> {
    let snapshot = conn.unchecked_transaction()?;
    if crate::source::commit_number(&snapshot, crate::source::ArchiveSchema::Inputs)?
        > durable_inputs
    {
        return Ok(None);
    }
    crate::archive::writer::captured::replay_receipts(
        &snapshot,
        group.iter().map(|item| item.batch()),
    )
    .map(Some)
}

/// The activity time an observation or a revision states, as SQL over its
/// row: its file's modification time, else when it was read; never later
/// than when it was read, so a file time in the future is no newer than
/// what is written after the file was seen.
pub(crate) const ACTIVITY_AT: &str = "min(coalesce(file_mtime_ns / 1000000, seen_at), \
     coalesce(seen_at, file_mtime_ns / 1000000))";

/// Takes in what the index keeps of inputs.db commits after `after` through
/// `through`, as of commit `newest` (at least `through`: the commits up to it
/// may be taken in in any order of such ranges, newest first included, and
/// give the same rows) (group `capture_facts`, docs/architecture.md, the
/// index's table groups): each touched input's
/// place in the catch-up order, with its newest activity (the newest
/// message time its parsed export deliveries state; else the file's
/// modification time when the observation has file facts, else the time it
/// was read; never later than the time it was read, so a file time in the
/// future is no newer than what is written after it was seen), and, for an
/// input whose path is a side file of its origin, the
/// file's kind and the session its path names. Upserts only, so taking a
/// commit in again changes nothing.
pub(crate) fn take_in_inputs(tx: &Connection, after: u64, through: u64, newest: u64) -> Result<()> {
    debug_assert!(through <= newest);
    let (after, through, newest) = (after as i64, through as i64, newest as i64);
    tx.prepare_cached(&format!(
        "INSERT INTO catch_up_order(input, format, chain, observed_at)
         SELECT t.input, i.origin,
                coalesce((SELECT r.chain FROM inputs.revision r
                          WHERE r.input = t.input AND r.commit_number <= ?3
                          ORDER BY r.number DESC LIMIT 1), 0),
                coalesce({stated}, max(t.at))
         FROM (SELECT input, {ACTIVITY_AT} AS at FROM inputs.observation
               WHERE commit_number > ?1 AND commit_number <= ?2
               UNION ALL
               SELECT input, {ACTIVITY_AT} FROM inputs.revision
               WHERE commit_number > ?1 AND commit_number <= ?2) t
         JOIN inputs.input i ON i.id = t.input
         WHERE true
         GROUP BY t.input
         ON CONFLICT(input) DO UPDATE SET chain = excluded.chain, format = excluded.format,
             observed_at = CASE WHEN {stated_now} IS NOT NULL THEN excluded.observed_at
                                WHEN excluded.observed_at IS NULL THEN observed_at
                                WHEN observed_at IS NULL THEN excluded.observed_at
                                ELSE max(observed_at, excluded.observed_at) END",
        stated = stated_activity("t.input"),
        stated_now = stated_activity("excluded.input"),
    ))?
    .execute(params![after, through, newest])?;
    // Side files: the newest path each touched input was observed at, as of
    // `newest`. An observation's ID starts with its commit number in
    // fixed-width hex (inputs.sql), so the IDs of commits up to `newest` sort
    // before `newest + 1` in hex. The newest observation of an input in the
    // range is its row with the largest ID there (SQLite takes the other
    // columns from that row); it stands unless the input was observed again
    // after the range, which the input's index entries answer without
    // reading its rows. One pass over the range, never a lookup per
    // observation.
    let observed: Vec<(String, String, Vec<u8>)> = tx
        .prepare_cached(
            "SELECT o.input, i.origin, o.path_bytes, max(o.id) FROM inputs.observation o
             JOIN inputs.input i ON i.id = o.input
             WHERE o.commit_number > ?1 AND o.commit_number <= ?2
             GROUP BY o.input
             HAVING NOT EXISTS (SELECT 1 FROM inputs.observation n
                                WHERE n.input = o.input AND n.id >= printf('%016x', ?2 + 1)
                                  AND n.id < printf('%016x', ?3 + 1))",
        )?
        .query_map(params![after, through, newest], |row| {
            Ok((row.get(0)?, row.get(1)?, row.get(2)?))
        })?
        .collect::<rusqlite::Result<_>>()?;
    let mut side_files_changed = false;
    for (input, origin, path) in observed {
        let path = String::from_utf8_lossy(&path);
        let Some(side) = polylogue_sources::locations::side_file(&origin, &path) else {
            continue;
        };
        let changed = tx
            .prepare_cached(
                "INSERT INTO side_file(input, origin, kind, session_id) VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(input) DO UPDATE SET origin = excluded.origin, kind = excluded.kind,
                 session_id = excluded.session_id
             WHERE side_file.origin <> excluded.origin OR side_file.kind <> excluded.kind
                OR side_file.session_id IS NOT excluded.session_id",
            )?
            .execute(params![
                input,
                // The tool whose file it is: `tool-context` holds every tool's.
                side.tool,
                side.kind.as_str(),
                side.session.as_ref().map(SessionId::to_string),
            ])?;
        side_files_changed |= changed != 0;
    }
    if side_files_changed {
        tx.prepare_cached(
            "INSERT INTO meta(key, value) VALUES (?1, '1')
             ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1",
        )?
        .execute([crate::read::SIDE_FILES_POSITION])?;
    }
    Ok(())
}

/// Sets an input's place in the catch-up order from what its most recent
/// parsed chain states of its activity: the newest message time an
/// export's deliveries state, or, when it states none, the newest time of
/// its file.
pub(crate) fn take_in_stated_activity(
    tx: &Connection,
    inputs: &Connection,
    input: &str,
) -> Result<()> {
    // During parsing the attached files on tx may stay pinned for a whole
    // batch. Only the unit's own snapshot proves the fallback file clock.
    let stated: Option<i64> = tx
        .prepare_cached(&format!("SELECT {}", stated_activity("?1")))?
        .query_row([input], |row| row.get(0))?;
    let at = match stated {
        Some(at) => Some(at),
        None => inputs
            .prepare_cached(&format!(
                "SELECT max(at) FROM (
                SELECT {ACTIVITY_AT} AS at FROM inputs.observation WHERE input = ?1
                UNION ALL
                SELECT {ACTIVITY_AT} FROM inputs.revision WHERE input = ?1)"
            ))?
            .query_row([input], |row| row.get(0))?,
    };
    tx.prepare_cached("UPDATE catch_up_order SET observed_at = ?2 WHERE input = ?1")?
        .execute(params![input, at])?;
    Ok(())
}

/// The activity time the most recent parsed chain of `input` (an SQL
/// expression for its ID) states.
fn stated_activity(input: &str) -> String {
    format!(
        "(SELECT p.stated_activity_at FROM parse_state p JOIN input_key k ON k.pk = p.input_pk
          WHERE k.id = {input} AND p.state = 'parsed'
          ORDER BY coalesce(p.latest_revision, p.chain) DESC LIMIT 1)"
    )
}

/// Takes in how recent each parsed chain is after inputs.db commits `after`
/// through `through` ([`crate::parse_state::take_in_latest_revision`]): a
/// new revision of a chain, an append or a rewrite back to its bytes, makes
/// it its input's latest. Returns the inputs whose parsed chains changed
/// their order by recency; what they state is composed again, as a chain
/// that became more recent than another shows other parses.
pub(crate) fn take_in_revisions(tx: &Connection, after: u64, through: u64) -> Result<Vec<i64>> {
    let chains: Vec<(i64, i64)> = tx
        .prepare_cached(
            "SELECT DISTINCT k.pk, r.chain FROM inputs.revision r JOIN input_key k ON k.id = r.input
             JOIN parse_state p ON p.input_pk = k.pk AND p.chain = r.chain
             WHERE r.commit_number > ?1 AND r.commit_number <= ?2",
        )?
        .query_map(params![after as i64, through as i64], |row| {
            <(i64, i64)>::try_from(row)
        })?
        .collect::<rusqlite::Result<_>>()?;
    // The input's parsed chains, most recent first: composition shows each
    // thing from the most recent chain that states it.
    let current = |input_pk: i64| -> Result<Vec<i64>> {
        Ok(tx
            .prepare_cached(
                "SELECT chain FROM parse_state WHERE input_pk = ?1 AND state = 'parsed'
                 ORDER BY coalesce(latest_revision, chain) DESC, chain DESC",
            )?
            .query_map([input_pk], |row| row.get(0))?
            .collect::<rusqlite::Result<_>>()?)
    };
    let mut before = BTreeMap::new();
    for &(input_pk, _) in &chains {
        if let std::collections::btree_map::Entry::Vacant(entry) = before.entry(input_pk) {
            entry.insert(current(input_pk)?);
        }
    }
    for &(input_pk, chain) in &chains {
        crate::parse_state::take_in_latest_revision(tx, input_pk, chain)?;
    }
    // An append moves its own chain's revision and leaves the chains in
    // their order; only a change of that order shows other parses.
    let mut moved = Vec::new();
    for (input_pk, was) in before {
        if current(input_pk)? != was {
            moved.push(input_pk);
        }
    }
    Ok(moved)
}

impl WriterSender {
    /// Replaces the stored file census with `counts` ([`crate::run_state`]):
    /// replies use it, marked as from the previous run, after a start until
    /// the first new census is in. Sent without waiting; a failure is logged.
    pub fn record_file_census(&self, counts: crate::read::FileCounts) {
        if self.index.send(IndexWriterMessage::Census(counts)).is_err() {
            crate::log!(warning, "writer: file census: the writer has stopped");
        }
    }

    /// Tells the writer that catch-up has walked every input with nothing
    /// pending, so the index's first fill has finished
    /// ([`crate::index::file::clear_start`]). Sent without waiting.
    pub fn index_filled(&self) {
        if self.index.send(IndexWriterMessage::Filled).is_err() {
            crate::log!(warning, "writer: index start: the writer has stopped");
        }
    }

    /// Stores finished stages' rates for later estimates (`stage_run`),
    /// keeping the latest 20 of each stage. Sent without waiting.
    pub fn record_stage_runs(&self, runs: Vec<crate::activity::StageRun>) {
        if runs.is_empty() {
            return;
        }
        if self
            .index
            .send(IndexWriterMessage::StageRuns(runs))
            .is_err()
        {
            crate::log!(warning, "writer: stage runs: the writer has stopped");
        }
    }
}

/// Stores stage runs, keeping the latest 20 of each stage.
pub(super) fn write_stage_runs(tx: &Connection, runs: &[crate::activity::StageRun]) -> Result<()> {
    let mut insert = tx.prepare_cached(
        "INSERT INTO stage_run(name, unit, done, seconds, ended_at) VALUES (?1, ?2, ?3, ?4, ?5)",
    )?;
    for run in runs {
        insert.execute(params![
            run.name,
            polylogue_model::StoredName::as_str(run.unit),
            i64::try_from(run.done).unwrap_or(i64::MAX),
            run.seconds,
            run.ended_at
        ])?;
    }
    drop(insert);
    tx.execute(
        "DELETE FROM stage_run WHERE id IN (
             SELECT id FROM (SELECT id, row_number() OVER (PARTITION BY name ORDER BY ended_at DESC, id DESC) AS n
                             FROM stage_run) WHERE n > 20)",
        [],
    )?;
    Ok(())
}

/// The answer for a batch whose bytes are `stored` and whose rows `error`
/// lost: a refusal of the rows' content keeps where the bytes are.
fn rows_refused(stored: &StoredInput, error: StoreError) -> Result<StoredInput> {
    if polylogue_model::HasCause::cause(&error).recurs() {
        return Err(StoreError::RowsRefused {
            stored: stored.clone(),
            reason: error.to_string(),
            cause: polylogue_model::HasCause::cause(&error),
        });
    }
    Err(error)
}

/// Where each batch of a capture group is stored and what its parse
/// committed, given what became of the parsed rows of the batches at
/// `positions`. When the rows of an atomic group fail, every batch of the
/// group answers with the failure.
pub(super) fn stored_answer(
    stored: Vec<Result<StoredInput>>,
    positions: &[usize],
    rows: Vec<Result<Option<ParseCommitted>>>,
    atomic: bool,
) -> Vec<Result<Committed>> {
    let mut answers: Vec<_> = stored.iter().map(|_| None).collect();
    if atomic && let Some(at) = rows.iter().position(Result::is_err) {
        let error = rows.into_iter().nth(at).unwrap().unwrap_err();
        for answer in answers.iter_mut().skip(1) {
            *answer = Some(Err(error.for_group_member()));
        }
        answers[0] = Some(Err(error));
    } else {
        for (position, row) in positions.iter().zip(rows) {
            answers[*position] = Some(row);
        }
    }
    stored
        .into_iter()
        .zip(answers)
        .map(|(stored, row)| {
            let stored = stored?;
            match row {
                Some(Err(error)) => rows_refused(&stored, error).map(|stored| Committed {
                    stored,
                    parse: None,
                }),
                answer => Ok(Committed {
                    stored,
                    parse: answer.transpose()?.flatten(),
                }),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests;
