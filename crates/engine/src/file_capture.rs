//! Acquisition of a pinned observation. Its only writes are archive facts.

use crate::{EngineError, FileCaptureWork, pool::Priority, read};
use polylogue_sources::{OriginSpec, Parse};
use polylogue_store::blobs::Blobs;
use polylogue_store::source_read::{RawRange, RawStreamRole};
use polylogue_store::staging::PreparedBatch;
use polylogue_store::{
    Archive, Change, FileFacts, InFlight, InputKey, NewBlob, Observation, WriterSender,
};
use std::io::{Read as _, Seek as _, SeekFrom};
use std::path::PathBuf;
use std::sync::Arc;

pub(crate) struct FileCapture {
    pub path: PathBuf,
    pub origin: &'static OriginSpec,
    pub input: InputKey,
    pub facts: FileFacts,
    pub priority: Priority,
    pub turn: Option<usize>,
    pub change: Change,
    pub observation: Observation,
    pub stored: u64,
    pub chain: Option<i64>,
    pub frozen: Option<read::FrozenFile>,
    pub chunk: u64,
    pub framing: Framing,
}

#[derive(Clone, Copy)]
pub(crate) enum Framing {
    Ranges,
    Document,
    Export,
}

impl Framing {
    pub(crate) fn of(origin: &OriginSpec, path: &std::path::Path) -> Self {
        match (origin.open)(path) {
            Some(Parse::Export(_)) => Self::Export,
            Some(parser) if parser.is_document() => Self::Document,
            _ => Self::Ranges,
        }
    }
}

pub(crate) struct CapturedFile {
    pub work: FileCapture,
    pub from: u64,
    pub read: u64,
    pub stored: u64,
    pub metrics: FileCaptureWork,
    pub result: Result<(), EngineError>,
    reply: Option<CaptureWrite>,
}

struct CaptureWrite {
    through: u64,
    queued: std::time::Instant,
    reply: crate::pool::Answer,
}

impl CaptureWrite {
    fn answer(
        self,
        file: &mut FileCapture,
        stored: &mut u64,
        metrics: &mut FileCaptureWork,
    ) -> Result<(), EngineError> {
        let committed = self
            .reply
            .recv()
            .map_err(|_| polylogue_store::StoreError::WriterGone)?
            .into_iter()
            .next()
            .ok_or_else(|| EngineError::internal("capture answered without a receipt"))??;
        metrics.write_ack_seconds += self.queued.elapsed().as_secs_f64();
        *stored += committed.stored.bytes_written;
        file.stored = self.through;
        file.chain = Some(committed.stored.chain);
        Ok(())
    }
}

impl CapturedFile {
    // The pool already has a thread for writer replies. It owns the final
    // acknowledgment, so the worker can prepare another independent file.
    pub(crate) fn answered(&mut self) {
        if let Some(reply) = self.reply.take() {
            self.result = reply.answer(&mut self.work, &mut self.stored, &mut self.metrics);
        }
    }
}

impl FileCapture {
    /// Charge one range at a time. An export streams directly to staging.
    pub(crate) fn memory(&self) -> u64 {
        match self.framing {
            Framing::Export => 0,
            Framing::Document => self.facts.size - self.stored,
            Framing::Ranges => self.chunk.min(self.facts.size - self.stored),
        }
    }

    /// A stream or a multi-write file may keep a worker occupied even
    /// when a small file could be admitted by the memory budget.
    pub(crate) fn holds_worker(&self) -> bool {
        match self.framing {
            Framing::Export => true,
            Framing::Document => false,
            Framing::Ranges => self.facts.size - self.stored > self.chunk,
        }
    }

    pub(crate) fn run(
        mut self,
        archive: &Archive,
        blobs: &Arc<Blobs>,
        writer: &WriterSender,
        context: crate::source_read::SourceReadContext,
        yielding: &std::sync::atomic::AtomicBool,
        charge: InFlight,
    ) -> CapturedFile {
        let start = std::time::Instant::now();
        let from = self.stored;
        let mut read = 0;
        let mut stored = 0;
        let mut metrics = FileCaptureWork::default();
        let result = self.capture(
            archive,
            blobs,
            writer,
            &context,
            yielding,
            &mut read,
            &mut stored,
            &mut metrics,
            charge,
        );
        metrics.worker_seconds = start.elapsed().as_secs_f64();
        let (result, reply) = match result {
            Ok(reply) => (Ok(()), Some(reply)),
            Err(error) => (Err(error), None),
        };
        CapturedFile {
            work: self,
            from,
            read,
            stored,
            metrics,
            result,
            reply,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn capture(
        &mut self,
        archive: &Archive,
        blobs: &Arc<Blobs>,
        writer: &WriterSender,
        context: &crate::source_read::SourceReadContext,
        yielding: &std::sync::atomic::AtomicBool,
        read: &mut u64,
        stored: &mut u64,
        metrics: &mut FileCaptureWork,
        mut charge: InFlight,
    ) -> Result<CaptureWrite, EngineError> {
        use polylogue_store::timing::{PassStage, time};
        let start = self.stored;
        let total = self.facts.size;
        let mut first = true;
        loop {
            archive.stop().check()?;
            if yielding.load(std::sync::atomic::Ordering::Acquire) {
                return Err(EngineError::Stopped);
            }
            let from = self.stored;
            let end = match self.framing {
                Framing::Document | Framing::Export => total,
                Framing::Ranges => total.min(from.saturating_add(self.chunk)),
            };
            let mut batch = crate::plan::batch(self.input.clone(), self.change.clone(), end);
            batch.continues = !first;
            if first {
                batch.observation = Some(self.observation.clone());
            }
            let (blob, files, record) = if matches!(self.framing, Framing::Export) {
                let mut file = match &self.frozen {
                    Some(snapshot) => snapshot.open()?,
                    None => std::fs::File::open(&self.path)?,
                };
                if self.frozen.is_none() {
                    read::check_source(&file, &self.path, self.facts)?;
                }
                file.seek(SeekFrom::Start(from))?;
                let prepared = time(PassStage::Store, || {
                    archive.prepare_bytes((&mut file).take(end - from))
                })?;
                if self.frozen.is_none() {
                    read::check_source(&file, &self.path, self.facts)?;
                }
                if prepared.len() != end - from {
                    return Err(polylogue_store::StoreError::SourceChanged(
                        "source ended during export capture",
                    )
                    .into());
                }
                *read += prepared.len();
                let blob = NewBlob::whole(prepared.hash(), prepared.len());
                let record = context.finish(RawRange { start: from, end }, prepared.hash());
                (blob, vec![prepared], record)
            } else {
                let started = std::time::Instant::now();
                let (bytes, observed) = self.read_range(archive, blobs, from, end, metrics)?;
                metrics.range_read_seconds += started.elapsed().as_secs_f64();
                *read += bytes.len() as u64;
                let (blob, files) = time(PassStage::Store, || {
                    if matches!(self.framing, Framing::Document)
                        && from == 0
                        && matches!(self.change, Change::First | Change::Rewritten)
                    {
                        archive.prepare_chunked(bytes.as_slice())
                    } else {
                        archive
                            .prepare_blob(&bytes)
                            .map(|(blob, file)| (blob, file.into_iter().collect()))
                    }
                })?;
                let mut record = context.finish_file(
                    RawRange { start: from, end },
                    blob.hash,
                    self.input.clone(),
                    observed,
                    RawStreamRole::ProviderBytes,
                    RawRange { start, end: total },
                );
                record.chunks = blob.chunks.clone();
                (blob, files, record)
            };
            batch.new_blob = Some(blob);
            batch.capture_read = Some(record);
            if end == total {
                batch.release = std::mem::take(&mut charge);
            }
            let group = vec![PreparedBatch { batch, files }];
            let queued = std::time::Instant::now();
            let reply = if self.priority == Priority::Live {
                writer.enqueue_live_group(group)?
            } else {
                use polylogue_store::writer::Waits;
                writer.enqueue_group(
                    group,
                    if end == total {
                        Waits::Nobody
                    } else {
                        Waits::Sender
                    },
                )?
            };
            let pending = CaptureWrite {
                through: end,
                queued,
                reply,
            };
            if end == total {
                return Ok(pending);
            }
            pending.answer(self, stored, metrics)?;
            first = false;
        }
    }

    fn read_range(
        &mut self,
        archive: &Archive,
        blobs: &Arc<Blobs>,
        from: u64,
        end: u64,
        metrics: &mut FileCaptureWork,
    ) -> Result<(Vec<u8>, polylogue_store::source_read::FileSnapshot), EngineError> {
        if let Some(file) = &self.frozen {
            return Ok((file.read(from, end)?, file.observed.clone()));
        }
        match read::read_source_range(&self.path, from, end, Some(self.facts))
            .map_err(EngineError::from)
        {
            Ok(range) => Ok(range),
            Err(error) if error.source_changed() => {
                if from > 0 && self.chain.is_none() {
                    return Err(error);
                }
                let loaded = || {
                    let chain = self.chain.ok_or_else(|| {
                        std::io::Error::other("a continued range has no committed chain")
                    })?;
                    let chain = archive
                        .stored_chain(&self.input.id, chain, from)
                        .map_err(std::io::Error::other)?;
                    Ok(chain.reader(Arc::clone(blobs)))
                };
                let range = read::read_after_growth(
                    &self.path,
                    self.facts,
                    from..end,
                    from,
                    loaded,
                    &archive.staging_dir(),
                    metrics,
                )?;
                let Some(range) = range else {
                    return Err(error);
                };
                self.frozen = range.snapshot;
                Ok((range.data, range.observed))
            }
            Err(error) => Err(error),
        }
    }
}
