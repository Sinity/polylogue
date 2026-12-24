//! Synthetic rows enter the index through the ordinary parsed batch queue.
//! A fixture may prescribe a parse alongside its bytes. Only the originals
//! go to the archive. Bind prepared rows to the actual committed chains here.

use super::*;
use crate::fixture::changes::{Batch, Change, PreparedBatch};

// A package or one consistent database read is one capture group. A pool
// flush may contain several independent file samples.
fn is_atomic_capture_group(items: &[PreparedBatch]) -> bool {
    items.iter().any(|item| {
        item.batch().observation.as_ref().is_some_and(|seen| {
            seen.import.is_some() || seen.container.is_some() || seen.database.is_some()
        })
    })
}

impl WriterSender {
    /// Queue a synthetic parse or observation. Failures after submission
    /// are reported at the next flush.
    pub fn send(&self, mut batch: Batch) -> Result<()> {
        if let Change::Reparse { chain } = batch.change {
            let (parts, release) = (
                std::mem::take(&mut batch.parse),
                std::mem::take(&mut batch.release),
            );
            let source = ParsedChain {
                input: batch.input,
                chain,
                length: batch.length,
            };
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
        let replays = |item: &PreparedBatch| matches!(item.batch().change, Change::Reparse { .. });
        let replay = group.iter().all(replays);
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
        let (position, stored) = if replay {
            // What a parse decoded is stored before its rows, as with any parse.
            for item in &group {
                self.archive.store_blobs(item.files().to_vec())?;
            }
            let conn = open_archive_reads(&self.index.location)?;
            let stored = group.iter().map(|item| replayed(&conn, item.batch()));
            (position, stored.collect())
        } else {
            let steps = self.archive.steps(group)?;
            let units = if atomic {
                vec![steps]
            } else {
                steps.into_iter().map(|step| vec![step]).collect()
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

/// Where a parse's bytes are stored.
pub(super) fn replayed(conn: &Connection, batch: &Batch) -> Result<StoredInput> {
    let Change::Reparse { chain } = batch.change else {
        return Err(StoreError::invalid(
            "a parse and new bytes are stored apart",
        ));
    };
    let source = ParsedChain {
        input: batch.input.clone(),
        chain,
        length: batch.length,
    };
    Ok(StoredInput {
        chain: stored_parse_chain(conn, &source)?,
        revision: 0,
        input: source.input.id,
        length: source.length,
        already_stored: true,
        bytes_written: 0,
    })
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
