//! The index accepts interpretations of already committed chains.
//! Source results and queueing belong to the archive writer.
use super::*;
use crate::staging::PreparedBytes;
#[cfg(any(test, feature = "fixture"))]
use crate::staging::StoredInput;
use std::collections::BTreeMap;

#[cfg(any(test, feature = "fixture"))]
mod fixtures;
#[cfg(test)]
use fixtures::read_replay_results;
#[cfg(any(test, feature = "fixture"))]
pub(super) use fixtures::stored_answer;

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
                part.prepare_with_budget(
                    |hash| snapshot.available(Some(writer), hash),
                    writer.index.location.memory_budget().prepared_bytes(),
                )
            })?;
            part.input_events().check(&batch.input.id)?;
            Ok(part)
        })
        .collect()
}

/// Parsed rows submitted together. A parse may cover several callbacks.
pub(super) struct ParsedGroup {
    pub batches: Vec<ParsedBatch>,
    pub atomic: bool,
    pub replay: bool,
    pub waits: Waits,
    pub reply: Reply,
}

impl ParsedGroup {
    pub(super) fn checkpoint(&self) -> Option<&ParseCheckpoint> {
        match &self.reply {
            Reply::Parse { checkpoint, .. } => Some(checkpoint),
            #[cfg(any(test, feature = "fixture"))]
            Reply::Nobody | Reply::Stored { .. } => None,
        }
    }
}

/// Who waits for a [`ParsedGroup`] group.
pub(super) enum Reply {
    /// Nobody: a failure is reported at the next flush.
    #[cfg(any(test, feature = "fixture"))]
    Nobody,
    /// One group of parser callbacks, accepted as a single unit.
    Parse {
        checkpoint: ParseCheckpoint,
        reply: SyncSender<Result<ParseCheckpoint>>,
    },
    /// A capture group, answered with where each of its batches is stored:
    /// `stored` for every batch of the group, `positions` naming the batches
    /// whose rows these are.
    #[cfg(any(test, feature = "fixture"))]
    Stored {
        stored: Vec<Result<StoredInput>>,
        positions: Vec<usize>,
        reply: SyncSender<Vec<Result<Committed>>>,
    },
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
}

impl WriterSender {
    /// No parse can send another part before publication. A yielded
    /// parser resumes from the committed checkpoint.
    pub fn parses_drained(&self, resumes: bool) {
        if let Ok(wake) = self.index.wake.lock()
            && let Some(wake) = wake.as_ref()
        {
            // The writer also flushes on idle if a full queue deferred this hint.
            wake.try_send(IndexWriterMessage::ParsesDrained { resumes })
                .ok();
        }
    }

    /// These bytes already belong to the archive. Only attachments
    /// decoded by this parse need commit before its index unit.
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
        let input = batch.input.id.clone();
        let parsed = ParsedBatch::prepare(self, batch, &decoded)?;
        self.archive.store_blobs(decoded)?;
        let (reply, wait) = sync_channel(1);
        self.index.send(IndexWriterMessage::Batch(ParsedGroup {
            batches: vec![parsed],
            atomic: true,
            replay: true,
            waits,
            reply: Reply::Parse { checkpoint, reply },
        }))?;
        crate::fault::check("write.enqueued", &input)?;
        Ok(wait)
    }
}

/// Who waits for a group's rows to commit in the index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Waits {
    /// A caller that reads them at once: the index writer's open batch
    /// commits with the group.
    Reader,
    /// Their sender, which hands over its next group only after this one
    /// commits (for example, an export's deliveries): the
    /// batch commits once the writer has taken everything that was waiting.
    Sender,
    /// Nobody (catch-up): they commit with the batch, and the group is
    /// answered after commit. Catch-up tracks publication on its result.
    Nobody,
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
/// file's kind and the session its path names. Taking a commit in
/// again changes nothing.
pub(crate) fn take_in_inputs(tx: &Connection, after: u64, through: u64, newest: u64) -> Result<()> {
    debug_assert!(through <= newest);
    // Group before looking up origins: many revisions and observations can
    // belong to the same input. Use local commit numbers here, since restored
    // hook observations retain their original archive's IDs.
    let origins: Vec<_> = polylogue_sources::origin::ORIGINS
        .iter()
        .filter(|origin| origin.side_file.is_some())
        .map(|origin| origin.name)
        .collect();
    // Finish the order write before changing side_file. A commit can have
    // many more paths than fit in memory, so let SQLite spill the range.
    tx.execute_batch(
        "CREATE TEMP TABLE IF NOT EXISTS input_activity(input TEXT, at INTEGER, last_id TEXT) STRICT;
         DELETE FROM temp.input_activity",
    )?;
    tx.prepare_cached(&format!(
        "INSERT INTO temp.input_activity
         WITH touched AS (
             SELECT input, {ACTIVITY_AT} AS at, id FROM inputs.observation
             WHERE commit_number > ?1 AND commit_number <= ?2
             UNION ALL
             SELECT input, {ACTIVITY_AT}, NULL FROM inputs.revision
             WHERE commit_number > ?1 AND commit_number <= ?2
         )
         SELECT input, max(at), max(id) FROM touched GROUP BY input"
    ))?
    .execute(params![after, through])?;
    tx.prepare_cached(&format!(
        "INSERT INTO catch_up_order(input, format, chain, observed_at)
         SELECT t.input, i.origin,
                coalesce((SELECT r.chain FROM inputs.revision r
                          WHERE r.input = t.input AND r.commit_number <= ?1
                          ORDER BY r.number DESC LIMIT 1), 0),
                coalesce({stated}, t.at)
         FROM temp.input_activity t CROSS JOIN inputs.input i ON i.id = t.input
         WHERE true
         ON CONFLICT(input) DO UPDATE SET chain = excluded.chain, format = excluded.format,
             observed_at = CASE WHEN {stated_now} IS NOT NULL THEN excluded.observed_at
                                WHEN excluded.observed_at IS NULL THEN observed_at
                                WHEN observed_at IS NULL THEN excluded.observed_at
                                ELSE max(observed_at, excluded.observed_at) END",
        stated = stated_activity("t.input"),
        stated_now = stated_activity("excluded.input"),
    ))?
    .execute([newest])?;
    // Only the winning observation can change the side file. Look up its
    // path by primary key, including moves away from recognized locations.
    // Side-file origins use the fixed-width local commit prefix. The
    // observation_input index contains the ID, so checking for a later
    // observation need not fetch any of its potentially large payloads.
    // Restored hooks with foreign prefixes have no side-file rules.
    let mut paths = tx.prepare_cached(
        "SELECT t.input, w.format, o.path_bytes FROM temp.input_activity t
         CROSS JOIN catch_up_order w ON w.input=t.input
         CROSS JOIN inputs.observation o ON o.id=t.last_id
         WHERE t.last_id IS NOT NULL AND w.format IN (SELECT value FROM json_each(?1))
           AND (?2 = ?3 OR NOT EXISTS (
               SELECT 1 FROM inputs.observation n INDEXED BY observation_input
               WHERE n.input = t.input AND n.id >= ?2 AND n.id < ?3))",
    )?;
    let mut rows = paths.query(params![
        serde_json::to_string(&origins)?,
        format!("{:016x}", through + 1),
        format!("{:016x}", newest + 1),
    ])?;
    let mut side_files_changed = false;
    while let Some(row) = rows.next()? {
        let input: String = row.get(0)?;
        let origin: String = row.get(1)?;
        let path: Vec<u8> = row.get(2)?;
        let path = String::from_utf8_lossy(&path);
        let Some(side) = polylogue_sources::locations::side_file(&origin, &path) else {
            side_files_changed |= tx
                .prepare_cached("DELETE FROM side_file WHERE input=?1")?
                .execute([input])?
                != 0;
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
    drop(rows);
    tx.execute("DELETE FROM temp.input_activity", [])?;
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
    /// Replaces the stored file counts with `counts` ([`crate::run_state`]):
    /// replies use it, marked as from the previous run, after a start until
    /// the first new count is in. Sent without waiting; a failure is logged.
    pub fn record_file_counts(&self, counts: crate::read::FileCounts) {
        if self.index.send(IndexWriterMessage::Counts(counts)).is_err() {
            crate::log!(warning, "writer: file counts: the writer has stopped");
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

#[cfg(test)]
mod tests;
