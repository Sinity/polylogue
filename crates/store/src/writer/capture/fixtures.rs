//! Synthetic rows enter the index through the ordinary parsed batch queue.
//! A fixture may prescribe a parse alongside its bytes. Only the originals
//! go to the archive. Bind prepared rows to the actual committed chains here.

use super::*;
use crate::staging::PreparedBatch;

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
    /// The parse this states of stored bytes, going on from `checkpoint`.
    pub fn parsed(self, checkpoint: ParseCheckpoint) -> Parsed {
        Parsed {
            parts: self.parse,
            checkpoint,
            release: self.release,
        }
    }

    /// It names stored bytes and brings none.
    fn replays(&self) -> bool {
        matches!(self.change, Change::Reparse { .. })
            && self.new_blob.is_none()
            && self.observation.is_none()
    }

    /// Bind synthetic parser output to the synced source result.
    pub(crate) fn into_parsed(mut self, stored: &StoredInput) -> Self {
        self.input.id.clone_from(&stored.input);
        self.length = stored.length;
        self.change = Change::Reparse {
            chain: stored.chain,
        };
        self.capture_read = None;
        self.continues = false;
        self.new_blob = None;
        self.observation = None;
        self.blobs.clear();
        self
    }
}

impl WriterSender {
    /// Queue a synthetic parse or observation. Failures after submission
    /// are reported at the next flush.
    pub fn send(&self, mut batch: Batch) -> Result<()> {
        if batch.new_blob.is_some() || !batch.blobs.is_empty() {
            return Err(StoreError::invalid("source bytes require a prepared batch"));
        }
        if batch.replays() {
            let (parts, release) = (
                std::mem::take(&mut batch.parse),
                std::mem::take(&mut batch.release),
            );
            let source = batch.parsed_chain()?;
            return self.index.send(IndexWriterMessage::Batch(ParsedGroup {
                batches: vec![ParsedBatch::prepare(self, source, parts, release, &[])?],
                atomic: false,
                replay: true,
                waits: Waits::Nobody,
                reply: Reply::Nobody,
            }));
        }
        self.stage_readings(
            vec![PreparedBatch::new(batch, Vec::new())],
            Waits::Nobody,
            None,
        )
    }

    /// Stores a group of batches and their prepared files and waits for
    /// their parsed rows to commit; answers, per batch, where its bytes are
    /// stored and what its parse committed.
    pub fn store_group(&self, group: Vec<PreparedBatch>) -> Result<Vec<Result<Committed>>> {
        self.enqueue_group(group, Waits::Reader)?
            .recv()
            .map_err(|std::sync::mpsc::RecvError| StoreError::WriterGone)
    }

    /// Return a receiver for the index outcome once the originals are synced.
    pub fn enqueue_group(
        &self,
        group: Vec<PreparedBatch>,
        waits: Waits,
    ) -> Result<Receiver<Vec<Result<Committed>>>> {
        let (reply, wait) = sync_channel(1);
        self.stage_readings(group, waits, Some(reply))?;
        Ok(wait)
    }

    fn stage_readings(
        &self,
        mut group: Vec<PreparedBatch>,
        waits: Waits,
        reply: Option<SyncSender<Vec<Result<Committed>>>>,
    ) -> Result<()> {
        let atomic = is_atomic_capture_group(&group);
        let replay = group.iter().all(|item| item.batch().replays());
        let mut snapshot = attachments::Snapshot::default();
        snapshot.pending(group.iter().flat_map(PreparedBatch::files));
        let mut readings = Vec::new();
        for (at, item) in group.iter_mut().enumerate() {
            let original = item.batch_mut();
            let parts = std::mem::take(&mut original.parse);
            let parts = prepare_parts(self, &original.input.id, parts, &mut snapshot)?;
            if !parts.is_empty() {
                // The payload and its memory charge stay together up to
                // commit to the index transaction.
                let release = std::mem::take(&mut original.release);
                readings.push((at, original.input.clone(), parts, release));
            }
        }
        drop(snapshot);
        let position = self.archive.committed_position();
        let receipts = if group
            .iter()
            .all(|item| item.files().is_empty() && item.batch().replays())
        {
            let conn = open_archive_reads(&self.index.location)?;
            read_replay_results(&conn, position.inputs, &group)?
        } else {
            None
        };
        let (position, stored) = if let Some(stored) = receipts {
            drop(group);
            (position, stored.into_iter().map(Ok).collect())
        } else {
            let units = if atomic {
                vec![group]
            } else {
                group.into_iter().map(|item| vec![item]).collect()
            };
            let owners = self.archive.commit_groups(units)?;
            (owners.position, owners.outcome)
        };
        let mut positions = Vec::new();
        let mut batches = Vec::new();
        for (at, input, parts, release) in readings {
            if let Ok(receipt) = &stored[at] {
                positions.push(at);
                batches.push(ParsedBatch {
                    source: ParsedChain {
                        input: InputKey {
                            id: receipt.input.clone(),
                            ..input
                        },
                        chain: receipt.chain,
                        length: receipt.length,
                    },
                    parts,
                    _release: release,
                });
            }
        }
        let reply = if let Some(reply) = reply {
            if batches.is_empty() {
                if stored.iter().any(Result::is_ok) {
                    self.followed(position, None)?;
                }
                // There is no queued batch and the fixture caller may have left.
                reply
                    .send(stored_answer(stored, &[], Vec::new(), atomic))
                    .ok();
                return Ok(());
            }
            Reply::Stored {
                stored,
                positions,
                reply,
            }
        } else {
            for error in stored.into_iter().filter_map(Result::err) {
                self.archive
                    .report()
                    .locked()
                    .errors
                    .push(polylogue_model::Failure::new("storing input", &error));
            }
            if batches.is_empty() {
                return Ok(());
            }
            Reply::Nobody
        };
        self.index.send(IndexWriterMessage::Batch(ParsedGroup {
            batches,
            atomic,
            replay,
            waits,
            reply,
        }))
    }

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
/// Validate every range in one read snapshot covered by the synced position.
pub(super) fn read_replay_results(
    conn: &Connection,
    stored_inputs: u64,
    group: &[PreparedBatch],
) -> Result<Option<Vec<StoredInput>>> {
    let snapshot = conn.unchecked_transaction()?;
    if crate::source::commit_number(&snapshot, crate::source::ArchiveSchema::Inputs)?
        > stored_inputs
    {
        return Ok(None);
    }
    crate::archive::writer::captured::replay_results(
        &snapshot,
        group.iter().map(|item| item.batch()),
    )
    .map(Some)
}

/// Where each batch of a capture group is stored and what its parse
/// committed, given what became of the parsed rows of the batches at
/// `positions`. When the rows of an atomic group fail, every batch of the
/// group answers with the failure.
pub(in crate::writer) fn stored_answer(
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
            Ok(Committed {
                stored,
                parse: row.transpose()?.flatten(),
            })
        })
        .collect()
}
