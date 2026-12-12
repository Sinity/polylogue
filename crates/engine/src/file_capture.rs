//! Acquisition of a pinned observation. Its only writes are archive facts.

use crate::{CaptureTimes, EngineError, read};
use polylogue_sources::{OriginSpec, Parse};
use polylogue_store::blobs::Blobs;
use polylogue_store::source_read::{RawRange, RawStreamRole};
use polylogue_store::staging::PreparedBody;
use polylogue_store::{Archive, Change, FileFacts, InputKey, Observation};
use std::io::{Read as _, Seek as _, SeekFrom};
use std::path::PathBuf;
use std::sync::Arc;

pub(crate) struct FileCapture {
    pub path: PathBuf,
    pub input: InputKey,
    pub facts: FileFacts,
    /// The file is being written now: its commit is not held for others.
    pub at_once: bool,
    pub change: Change,
    pub observation: Observation,
    pub stored: u64,
    pub chain: Option<i64>,
    /// The point compared before reading, even when a rewrite starts at zero.
    pub expected_head: Option<polylogue_store::read::RevisionPoint>,
    pub frozen: Option<read::FrozenFile>,
    pub chunk: u64,
    pub framing: Framing,
    /// The serving writer, whose archive half commits the bytes.
    pub context: crate::source_read::SourceReadContext,
    /// For an origin whose records name local files: they are collected
    /// from each range before its commit.
    pub references: Option<crate::local_files::ReferenceCapture>,
    /// What collecting them read and stored.
    pub collected: crate::local_files::ReferenceCounts,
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
    pub file: FileCapture,
    pub read: u64,
    pub stored: u64,
    pub times: CaptureTimes,
    pub result: Result<(), EngineError>,
    reply: Option<CaptureWrite>,
}

struct CaptureWrite {
    queued: std::time::Instant,
    reply: Answer,
}

/// The writer's answer to a group handed over: one outcome per batch.
type Answer =
    std::sync::mpsc::Receiver<Vec<polylogue_store::Result<polylogue_store::writer::Committed>>>;

impl CaptureWrite {
    fn answer(
        self,
        file: &mut FileCapture,
        stored: &mut u64,
        times: &mut CaptureTimes,
    ) -> Result<(), EngineError> {
        let committed = self
            .reply
            .recv()
            .map_err(|_| polylogue_store::StoreError::WriterGone)?
            .into_iter()
            .next()
            .ok_or_else(|| EngineError::internal("capture answered without its stored input"))??;
        times.write_ack_seconds += self.queued.elapsed().as_secs_f64();
        *stored += committed.stored.bytes_written;
        file.stored = committed.stored.length;
        file.expected_head = Some(polylogue_store::read::RevisionPoint {
            number: committed
                .stored
                .revision
                .ok_or_else(|| EngineError::internal("file admission did not name a revision"))?,
            chain: committed.stored.chain,
            length: committed.stored.length,
        });
        file.chain = Some(committed.stored.chain);
        Ok(())
    }
}

/// A file's capture as work done in parts: one range at a part.
pub(crate) struct FileWork {
    file: FileCapture,
    began: std::time::Instant,
    from: u64,
    first: bool,
    read: u64,
    stored: u64,
    times: CaptureTimes,
    /// How it ended: the last range's write, or what failed.
    result: Option<Result<CaptureWrite, EngineError>>,
    /// Who is given what it did; none for a test that runs it itself.
    captured: Option<Box<dyn FnOnce(CapturedFile) + Send>>,
}

impl FileWork {
    pub(crate) fn new(file: FileCapture) -> Self {
        Self {
            from: file.stored,
            file,
            began: std::time::Instant::now(),
            first: true,
            read: 0,
            stored: 0,
            times: CaptureTimes::default(),
            result: None,
            captured: None,
        }
    }

    /// The work with `captured` given what it did, after the writer's
    /// answer to its last range.
    pub(crate) fn giving(
        file: FileCapture,
        captured: impl FnOnce(CapturedFile) + Send + 'static,
    ) -> Self {
        Self {
            captured: Some(Box::new(captured)),
            ..Self::new(file)
        }
    }

    pub(crate) fn finish(self, cut: Option<crate::pool::Cut>) -> CapturedFile {
        let result = match (self.result, cut) {
            (Some(result), _) => result,
            (None, Some(crate::pool::Cut::Panicked(message))) => Err(EngineError::internal(
                format!("storing the file panicked: {message}"),
            )),
            (None, _) => Err(EngineError::Stopped),
        };
        let (result, reply) = match result {
            Ok(reply) => (Ok(()), Some(reply)),
            Err(error) => (Err(error), None),
        };
        let mut times = self.times;
        times.worker_seconds = self.began.elapsed().as_secs_f64();
        CapturedFile {
            file: self.file,
            read: self.read,
            stored: self.stored,
            times,
            result,
            reply,
        }
    }
}

impl crate::pool::Work<crate::pool::Context> for FileWork {
    fn bytes(&self) -> u64 {
        self.file.memory()
    }

    fn part(&mut self, context: &crate::pool::Context, hand: &crate::pool::Hand<'_>) -> bool {
        let range = self.file.range(
            context,
            hand,
            self.from,
            self.first,
            &mut self.read,
            &mut self.stored,
            &mut self.times,
        );
        self.first = false;
        match range {
            // The range committed: what is stored stands, and the next is
            // another part.
            Ok(None) => true,
            Ok(Some(last)) => {
                self.result = Some(Ok(last));
                false
            }
            Err(error) => {
                self.result = Some(Err(error));
                false
            }
        }
    }

    fn end(mut self: Box<Self>, cut: Option<crate::pool::Cut>) -> crate::pool::Reply {
        let captured = self.captured.take();
        let mut stored = self.finish(cut);
        Box::new(move || {
            stored.answered();
            if let Some(captured) = captured {
                captured(stored);
            }
        })
    }
}

impl CapturedFile {
    // The pool's reply thread takes the last write's answer, so the worker
    // can prepare another file.
    pub(crate) fn answered(&mut self) {
        if let Some(reply) = self.reply.take() {
            self.result = reply.answer(&mut self.file, &mut self.stored, &mut self.times);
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
    /// Whether it is stored in one part larger than a range: that part
    /// cannot be interrupted.
    pub(crate) fn one_long_part(&self) -> bool {
        !matches!(self.framing, Framing::Ranges) && self.holds_worker()
    }

    pub(crate) fn holds_worker(&self) -> bool {
        match self.framing {
            Framing::Export => true,
            // A document is stored whole, in one part: a large one holds
            // its worker as long as a stream does.
            Framing::Document | Framing::Ranges => self.facts.size - self.stored > self.chunk,
        }
    }

    /// Reads the file from where the archive's copy ends and commits it,
    /// range by range, on the caller's thread.
    #[cfg(test)]
    pub(crate) fn run(
        self,
        context: &crate::pool::Context,
        pool: &Arc<crate::pool::Shared>,
    ) -> CapturedFile {
        use crate::pool::Work as _;
        let mut work = FileWork::new(self);
        let hand = crate::pool::Hand::new(pool, 0);
        while work.part(context, &hand) {}
        work.finish(None)
    }

    /// Reads and commits the file's next range. The last range is handed
    /// over with its bytes counted until the writer is done with it, and
    /// its answer is returned for the reply thread; an earlier one is
    /// answered here, so the next is read from where the archive's copy
    /// then ends.
    #[allow(clippy::too_many_arguments)]
    fn range(
        &mut self,
        context: &crate::pool::Context,
        hand: &crate::pool::Hand<'_>,
        start: u64,
        first: bool,
        read: &mut u64,
        stored: &mut u64,
        times: &mut CaptureTimes,
    ) -> Result<Option<CaptureWrite>, EngineError> {
        use polylogue_store::timing::{TimedStage, time};
        let archive = &context.archive;
        let total = self.facts.size;
        {
            archive.stop().check()?;
            let from = self.stored;
            let end = match self.framing {
                Framing::Document | Framing::Export => total,
                Framing::Ranges => total.min(from.saturating_add(self.chunk)),
            };
            let mut batch = crate::capture::batch(self.input.clone(), self.change.clone(), end);
            batch.continues = !first;
            if first {
                batch.observation = Some(self.observation.clone());
            }
            let (body, record) = if matches!(self.framing, Framing::Export) {
                let mut file = match &self.frozen {
                    Some(snapshot) => snapshot.open()?,
                    None => read::open_source(&self.path)?,
                };
                if self.frozen.is_none() {
                    read::check_source(&file, &self.path, self.facts)?;
                }
                file.seek(SeekFrom::Start(from))?;
                let prepared = time(TimedStage::Store, || {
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
                let record = self
                    .context
                    .finish(RawRange { start: from, end }, prepared.hash());
                (PreparedBody::from(prepared), record)
            } else {
                let started = std::time::Instant::now();
                let (bytes, observed) =
                    self.read_range(archive, &context.blobs, from, end, times)?;
                times.range_read_seconds += started.elapsed().as_secs_f64();
                *read += bytes.len() as u64;
                if let Some(references) = &self.references {
                    references.collect(
                        context,
                        &self.input.id,
                        self.chain,
                        from,
                        bytes.as_slice(),
                        &mut self.collected,
                    )?;
                }
                let body = time(TimedStage::Store, || {
                    if matches!(self.framing, Framing::Document)
                        && from == 0
                        && matches!(self.change, Change::First | Change::Rewritten)
                    {
                        archive.prepare_chunked(bytes.as_slice())
                    } else {
                        archive
                            .prepare_bytes(bytes.as_slice())
                            .map(PreparedBody::from)
                    }
                })?;
                let record = self.context.finish_file(
                    RawRange { start: from, end },
                    body.hash(),
                    self.input.clone(),
                    observed,
                    RawStreamRole::ProviderBytes,
                    RawRange { start, end: total },
                );
                (body, record)
            };
            batch.capture_read = Some(record);
            if end == total {
                batch.release = crate::pool::hold(hand, end - from);
            }
            let item = body.place(batch);
            let group = vec![match self.expected_head {
                Some(head) => item.with_expected_head(head.number, head.chain, head.length),
                None => item.expect_missing(),
            }];
            let queued = std::time::Instant::now();
            // The writer of the index that serves now, not of the one
            // that served when the file was compared.
            let writer = context.writer();
            polylogue_store::fault::check("capture.writer_taken", &self.path.to_string_lossy())?;
            let reply = if self.at_once {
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
            let pending = CaptureWrite { queued, reply };
            if end == total {
                return Ok(Some(pending));
            }
            pending.answer(self, stored, times)?;
            Ok(None)
        }
    }

    fn read_range(
        &mut self,
        archive: &Archive,
        blobs: &Arc<Blobs>,
        from: u64,
        end: u64,
        times: &mut CaptureTimes,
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
                    times,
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
