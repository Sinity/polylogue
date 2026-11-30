//! A whole export, stored, then split into records and ordered before its items are written.
use super::*;
use polylogue_model::batch::{ExportCursor, ExportDelivery, ExportDeliverySource};
use polylogue_model::{BlobHash, Output, RecordCounts};
use polylogue_sources::chain_names::{ChainNames, NoEarlierRows, settle};
use polylogue_sources::export::{self, ExportParser, ExportState};
use polylogue_store::{ParsePart, export_items::ExportItems};

struct CountingReader<F, R> {
    open: F,
    reader: std::io::BufReader<R>,
    count: u64,
    position: u64,
}
impl<F: FnMut() -> R, R: std::io::Read> CountingReader<F, R> {
    fn new(mut open: F) -> Self {
        Self {
            reader: std::io::BufReader::new(open()),
            open,
            count: 0,
            position: 0,
        }
    }
}
impl<F, R: std::io::Read> std::io::Read for CountingReader<F, R> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        let n = self.reader.read(out)?;
        self.count += n as u64;
        self.position += n as u64;
        Ok(n)
    }
}
impl<F, R: std::io::Read> std::io::BufRead for CountingReader<F, R> {
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        std::io::BufRead::fill_buf(&mut self.reader)
    }
    fn consume(&mut self, n: usize) {
        std::io::BufRead::consume(&mut self.reader, n);
        self.count += n as u64;
        self.position += n as u64;
    }
}
impl<F: FnMut() -> R, R: std::io::Read> export::Input for CountingReader<F, R> {
    fn rewind(&mut self) -> std::io::Result<()> {
        self.reader = std::io::BufReader::new((self.open)());
        self.position = 0;
        Ok(())
    }
}

struct ItemWriter<'a>(&'a mut ExportItems);
impl export::ItemSink for ItemWriter<'_> {
    fn push(
        &mut self,
        range: std::ops::Range<u64>,
        key: Vec<u8>,
        source_key: Option<&str>,
        raw: &[u8],
    ) -> Result<(), String> {
        self.0
            .push(range, key, source_key, raw)
            .map_err(|e| e.to_string())
    }
    fn stage_metadata(&mut self, key: &str, rank: &[u8], data: &[u8]) -> Result<(), String> {
        self.0
            .stage_metadata(key, rank, data)
            .map_err(|e| e.to_string())
    }
    fn begin(&mut self) -> Result<(), String> {
        self.0.begin_scan().map_err(|e| e.to_string())
    }
    fn commit(&mut self) -> Result<(), String> {
        self.0.commit_scan().map_err(|e| e.to_string())
    }
    fn rollback(&mut self) -> Result<(), String> {
        self.0.rollback_scan().map_err(|e| e.to_string())
    }
}

/// The scratch store behind an export's cross-item state. A failure here is
/// the import's own I/O, kept apart so it stops the export instead of being
/// mistaken for one unreadable item.
/// The parser's view of the export's scratch items. Its trait carries
/// errors as text, so the first failed read is kept typed beside it: a
/// failed read of the scratch file is never the export's content.
struct StateLookup<'a> {
    items: &'a mut ExportItems,
    failure: Option<polylogue_store::StoreError>,
}
impl StateLookup<'_> {
    fn note<T>(&mut self, result: polylogue_store::Result<T>) -> Result<T, String> {
        result.map_err(|error| {
            let text = error.to_string();
            self.failure.get_or_insert(error);
            text
        })
    }
}
impl ExportState for StateLookup<'_> {
    fn metadata(&mut self, key: &str) -> Result<Option<Vec<u8>>, String> {
        let result = self.items.metadata(key);
        self.note(result)
    }
    fn remember_metadata(&mut self, key: &str, data: &[u8]) -> Result<(), String> {
        let result = self.items.remember_metadata(key, data);
        self.note(result)
    }

    fn claim_native_id(
        &mut self,
        native_id: &str,
        session: &polylogue_model::SessionId,
    ) -> Result<Option<polylogue_model::SessionId>, String> {
        let result = self.items.claim_native_id(native_id, session);
        self.note(result)
    }
    fn last_message(
        &mut self,
        session: &polylogue_model::SessionId,
    ) -> Result<Option<polylogue_model::MessageId>, String> {
        let result = self.items.last_message(session);
        self.note(result)
    }
    fn set_last_message(
        &mut self,
        session: &polylogue_model::SessionId,
        message: &polylogue_model::MessageId,
    ) -> Result<(), String> {
        let result = self.items.set_last_message(session, message);
        self.note(result)
    }
}

/// Stores an export's new file bytes when it has any, then parses the stored
/// export and delivers its items: the whole of an export's work, run as one
/// task on a parse worker so it never holds the loop or other origins.
pub(crate) fn run_export(
    plan: &mut Plan,
    archive: &polylogue_store::Archive,
    blobs: &Arc<polylogue_store::blobs::Blobs>,
    writer: &polylogue_store::WriterSender,
    settings: &pool::ChainSettings,
) -> Result<ExportRead, EngineError> {
    let reads = polylogue_store::ReadPool::with_budget(archive, 1, settings.read_memory)?;
    let (mut bytes_read, mut bytes_stored) = (0, 0);
    if matches!(plan.source, pool::Bytes::File) {
        (bytes_read, bytes_stored) = store_export(plan, archive, writer, &reads)?;
    } else if let pool::Bytes::Unloaded { chain, length, .. } = plan.source {
        plan.source = pool::Bytes::Stored(Arc::new(reads.reader()?.stored_chain(
            &plan.input.id,
            chain,
            length,
        )?));
    }
    let Some(polylogue_sources::Parse::Export(mut parser)) = (plan.origin.open)(&plan.path) else {
        return Err(EngineError::internal(
            "an export task's origin reads no export",
        ));
    };
    let mut read = deliver_export(
        plan,
        &mut *parser,
        archive,
        blobs,
        writer,
        &settings.yielding,
    )?;
    read.bytes_read += bytes_read;
    read.bytes_stored = bytes_stored;
    if read.complete {
        plan.parse_pos = plan.size;
    } else {
        plan.failed = true;
        plan.failure_recorded = true;
    }
    Ok(read)
}

/// Stores the bytes of an export's file past what is stored, and points the
/// plan at the stored chain.
fn store_export(
    plan: &mut Plan,
    archive: &polylogue_store::Archive,
    writer: &polylogue_store::WriterSender,
    reads: &polylogue_store::ReadPool,
) -> Result<(u64, u64), EngineError> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = match &plan.frozen_file {
        Some(snapshot) => snapshot.open()?,
        None => std::fs::File::open(&plan.path)?,
    };
    if let (None, Some(expected)) = (&plan.frozen_file, plan.facts) {
        read::check_source(&file, &plan.path, expected)?;
    }
    file.seek(SeekFrom::Start(plan.stored_upto))?;
    let prepared = archive.prepare_bytes((&mut file).take(plan.size - plan.stored_upto))?;
    if let (None, Some(expected)) = (&plan.frozen_file, plan.facts) {
        read::check_source(&file, &plan.path, expected)?;
    }
    if prepared.len() != plan.size - plan.stored_upto {
        return Err(polylogue_store::StoreError::SourceChanged(
            "source ended during export capture",
        )
        .into());
    }
    let read = prepared.len();
    let mut batch = crate::plan::batch(plan.input.clone(), plan.change.clone(), plan.size);
    batch.capture_read = plan.source_read.take().map(|context| {
        context.finish(
            polylogue_store::source_read::RawRange {
                start: plan.stored_upto,
                end: plan.size,
            },
            prepared.hash(),
        )
    });
    batch.observation = plan.observation.take();
    let stored = writer.store_bytes(prepared, batch)?;
    let chain = reads
        .reader()?
        .stored_chain(&plan.input.id, stored.chain, plan.size)?;
    plan.frozen_file = None;
    plan.source = pool::Bytes::Stored(Arc::new(chain));
    plan.change = Change::Reparse {
        chain: stored.chain,
    };
    plan.parser_chain = Some(stored.chain);
    plan.stored_upto = plan.size;
    plan.storing_started = true;
    plan.parse_pos = 0;
    Ok((read, stored.bytes_written))
}

/// Parses a stored export and delivers its items batch by batch. Items join
/// a batch until it covers `chunk` bytes of the export, the unit a line
/// input is read and committed in; each batch commits, with the export's
/// cursor, before the next is sent, so a commit never holds part of a record
/// and a later parse resumes after the last committed delivery.
pub(crate) fn deliver_export(
    plan: &Plan,
    parser: &mut dyn ExportParser,
    archive: &polylogue_store::Archive,
    blobs: &Arc<polylogue_store::blobs::Blobs>,
    writer: &polylogue_store::WriterSender,
    yielding: &std::sync::atomic::AtomicBool,
) -> Result<ExportRead, EngineError> {
    let stage =
        polylogue_store::activity::StageHandle::start(polylogue_model::missing::stages::IMPORT)
            .unit(polylogue_store::activity::Unit::Bytes);
    stage.subject(plan.path.display().to_string());
    stage.total(plan.size);
    let items = stage
        .child("items")
        .unit(polylogue_store::activity::Unit::Records);
    let mut in_flight = InFlightDelivery(None);
    let mut pending = ExportBatch::default();
    let mut read = parse_export(plan, parser, blobs, |mut item| {
        // A request or an import's deadline stops the export after its last
        // committed batch; the next parse continues from its cursor.
        if yielding.load(std::sync::atomic::Ordering::Acquire) {
            return Err(EngineError::Stopped);
        }
        for blob in std::mem::take(&mut item.output.blobs) {
            let (new_blob, file) = archive.prepare_blob(&blob.bytes)?;
            if new_blob.hash != blob.hash || new_blob.size != blob.size {
                return Err(polylogue_model::ChainFailure::bytes_differ().into());
            }
            pending.files.extend(file);
            pending.blobs.push(new_blob);
        }
        let done = item.done;
        pending.bytes += item.source_bytes();
        stage.add(item.source_bytes());
        items.add(1);
        let (mut parse, cursor) = item.into_parse(plan, blobs)?;
        parse.prepare();
        pending.steps.push(parse);
        if done || pending.bytes >= plan.chunk {
            polylogue_store::fault::check("export.delivery", &plan.input.id)?;
            send_export_batch(plan, std::mem::take(&mut pending), writer, &mut in_flight)?;
        }
        Ok(cursor)
    })?;
    if !pending.steps.is_empty() {
        send_export_batch(plan, pending, writer, &mut in_flight)?;
    }
    if let Some(answer) = in_flight.0.take() {
        committed(answer)?;
    }
    if plan.origin.is_row_dump(&plan.path) {
        read.bytes_read = read.bytes_read.max(plan.size);
    }
    Ok(read)
}

/// Hands one batch of export items to the writer once the batch before it
/// has committed: one batch commits while the next is parsed, and the
/// previous batch's failure is reported before a later delivery, which
/// extends its cursor, is handed over.
fn send_export_batch(
    plan: &Plan,
    pending: ExportBatch,
    writer: &polylogue_store::WriterSender,
    in_flight: &mut InFlightDelivery,
) -> Result<(), EngineError> {
    if let Some(answer) = in_flight.0.take() {
        committed(answer)?;
    }
    let mut batch = crate::plan::batch(plan.input.clone(), plan.change.clone(), plan.size);
    batch.blobs = pending.blobs;
    batch.parse = pending.steps;
    let answer = pool::hand_over(
        writer,
        vec![polylogue_store::staging::PreparedBatch {
            batch,
            files: pending.files,
        }],
        polylogue_store::writer::Waits::Sender,
    )?;
    in_flight.0 = Some(answer);
    Ok(())
}

/// The delivery handed to the writer and not yet answered. However the
/// export ends (a failure, a parser's panic), it waits for that delivery's
/// commit first: the failure recorded after it must not be overwritten by
/// the delivery's later commit of the parse state it carries.
struct InFlightDelivery(Option<pool::Answer>);

impl Drop for InFlightDelivery {
    fn drop(&mut self) {
        if let Some(answer) = self.0.take() {
            let _ = answer.recv();
        }
    }
}

/// Waits for a batch's commit and reports its failure.
fn committed(answer: pool::Answer) -> Result<(), EngineError> {
    for result in answer
        .recv()
        .map_err(|_| polylogue_store::StoreError::WriterGone)?
    {
        result?;
    }
    Ok(())
}

impl Engine {
    /// A watched file's new bytes are stored before it is parsed: an
    /// append extends the chain, a rewrite starts a new one. Parsing then
    /// reads the stored chain.
    pub(crate) fn store_plan(
        &mut self,
        plan: &mut Plan,
        pass: &mut Pass,
    ) -> Result<(), EngineError> {
        use std::io::{Read, Seek, SeekFrom};
        let context = self.source_read_context(
            &plan.path,
            plan.origin.name,
            polylogue_store::source_read::ReadRoute::NativeCapture,
        );
        let mut file = match &plan.frozen_file {
            Some(snapshot) => snapshot.open()?,
            None => std::fs::File::open(&plan.path)?,
        };
        if let (None, Some(expected)) = (&plan.frozen_file, plan.facts) {
            read::check_source(&file, &plan.path, expected)?;
        }
        file.seek(SeekFrom::Start(plan.stored_upto))?;
        let prepared = self
            .archive
            .prepare_bytes((&mut file).take(plan.size - plan.stored_upto))?;
        let bytes = prepared.len();
        pass.bytes_read += bytes;
        if let (None, Some(expected)) = (&plan.frozen_file, plan.facts) {
            read::check_source(&file, &plan.path, expected)?;
        }
        if bytes != plan.size - plan.stored_upto {
            return Err(polylogue_store::StoreError::SourceChanged(
                "source ended during export capture",
            )
            .into());
        }
        let source_read = context.finish(
            polylogue_store::source_read::RawRange {
                start: plan.stored_upto,
                end: plan.size,
            },
            prepared.hash(),
        );
        let mut batch = crate::plan::batch(plan.input.clone(), plan.change.clone(), plan.size);
        batch.observation = Some(
            plan.observation
                .take()
                .unwrap_or_else(|| self.observation(&plan.path, plan.facts)),
        );
        batch.capture_read = Some(source_read);
        self.writer.store_bytes(prepared, batch)?;
        let written = self.flush_writes()?;
        let failure = written.failed();
        pass.record_writes(written);
        if let Some(error) = failure {
            return Err(error.into());
        }
        pass.bytes_stored += bytes;
        let r = self.reads.reader()?;
        let progress = r
            .latest_chain(&plan.input.id)?
            .ok_or_else(|| EngineError::internal("a stored export has no revision"))?;
        let chain = r.stored_chain(&plan.input.id, progress.chain, progress.stored)?;
        if plan.tracked {
            let known = r.known_watched_input_at(
                &self.config.machine,
                plan.path.as_os_str().as_encoded_bytes(),
            )?;
            if let Some(known) = known
                && known.input_id == plan.input.id
                && known.chain == Some(progress.chain)
                && known.stored == plan.size
                && known.facts == plan.facts
                && let Some(state) = self.inputs.get_mut(&plan.path)
                && state.input_id == plan.input.id
            {
                // Stored bytes survive a parse refusal. It is not a parser
                // checkpoint, and cannot replace a newer source position.
                state.facts = known.facts;
                state.stored = known.stored;
                state.chain = known.chain;
            }
        }
        plan.frozen_file = None;
        plan.source = if matches!(
            (plan.origin.open)(&plan.path),
            Some(polylogue_sources::Parse::Export(_))
        ) {
            pool::Bytes::Stored(Arc::new(chain))
        } else {
            pool::Bytes::Import(Arc::new(Mutex::new(read::ImportedBlobReader::from_chain(
                chain,
                Arc::clone(&self.blobs),
            ))))
        };
        plan.change = Change::Reparse {
            chain: progress.chain,
        };
        plan.parser_chain = Some(progress.chain);
        plan.stored_upto = plan.size;
        plan.storing_started = true;
        plan.parse_pos = 0;
        Ok(())
    }
}

/// Export items parsed but not yet queued for the writer.
#[derive(Default)]
struct ExportBatch {
    steps: Vec<ParsePart>,
    blobs: Vec<polylogue_store::NewBlob>,
    files: Vec<polylogue_store::staging::PreparedBytes>,
    /// Bytes of the export the batch's items were read from.
    bytes: u64,
}

pub(crate) struct ExportStep {
    pub(crate) output: Output,
    pub(crate) counts: RecordCounts,
    pub(crate) order_from: u64,
    pub(crate) reset: bool,
    pub(crate) done: bool,
    pub(crate) repeats: bool,
    ordinal: u64,
    source: Option<ExportDeliverySource>,
    previous_prefix: BlobHash,
    /// The scanner declined the container, for this reason.
    refused: Option<String>,
}

impl ExportStep {
    /// Bytes of the stored export this delivery was read from.
    fn source_bytes(&self) -> u64 {
        match self.source {
            Some(ExportDeliverySource::Item { start, end }) => end.saturating_sub(start),
            _ => 0,
        }
    }

    /// Extracted blobs are prepared by the caller before sealing. Delivery
    /// metadata is identical for first parsing and archived replacement.
    /// The completing step of a row dump also commits the comparison of the
    /// whole stored chain, whether the rows were parsed on arrival or again
    /// for a replacement parse.
    pub(crate) fn into_parse(
        self,
        plan: &Plan,
        blobs: &Arc<polylogue_store::blobs::Blobs>,
    ) -> Result<(ParsePart, Option<ExportCursor>), EngineError> {
        let compare: Option<Box<dyn std::io::Read + '_>> =
            if self.done && plan.origin.is_row_dump(&plan.path) {
                let pool::Bytes::Stored(chain) = &plan.source else {
                    return Err(EngineError::internal(
                        "a row dump must be stored before comparison",
                    ));
                };
                Some(Box::new(chain.reader(Arc::clone(blobs))))
            } else {
                None
            };
        self.sealed(plan.size, plan.origin.parse_version(), compare)
    }

    /// The delivery as a parse part with its export cursor, for an export
    /// of `size` bytes; `compare` is a completed row dump's whole bytes.
    /// The census seals deliveries no archive stores this way.
    pub(crate) fn sealed(
        self,
        size: u64,
        parse_version: String,
        compare: Option<Box<dyn std::io::Read + '_>>,
    ) -> Result<(ParsePart, Option<ExportCursor>), EngineError> {
        let mut step = ParsePart::new(
            self.output,
            self.counts,
            0..if self.done { size } else { 0 },
            self.done,
        );
        if let Some(compare) = compare {
            step.compare_reader(std::io::BufReader::new(compare))?;
        }
        step.order_from = Some(self.order_from);
        step.repeats_whole_conversations = self.repeats;
        step.reset = self.reset;
        step.parse_version = parse_version;
        if let Some(reason) = self.refused {
            step.failure = Some(polylogue_model::ChainFailure::refused(reason));
        }
        let cursor = self
            .source
            .map(|source| step.seal_export(self.ordinal, source, self.previous_prefix))
            .transpose()?;
        Ok((step, cursor))
    }
}

pub(crate) struct ExportRead {
    pub(crate) bytes_read: u64,
    pub(crate) complete: bool,
    /// Bytes of the export's file the task added to the archive.
    pub(crate) bytes_stored: u64,
}

pub(crate) fn parse_export(
    plan: &Plan,
    parser: &mut dyn ExportParser,
    blobs: &Arc<polylogue_store::blobs::Blobs>,
    emit: impl FnMut(ExportStep) -> Result<Option<ExportCursor>, EngineError>,
) -> Result<ExportRead, EngineError> {
    let pool::Bytes::Stored(chain) = &plan.source else {
        return Err(EngineError::internal(
            "an export must be stored before it is parsed",
        ));
    };
    let source = ExportSource {
        id: &plan.input.id,
        path: &plan.path,
        size: plan.size,
        stored_length: chain.length,
    };
    parse_export_from(&source, || chain.reader(Arc::clone(blobs)), parser, emit)
}

/// An export's bytes as [`parse_export_from`] reads them: the input it is,
/// its path and size, and how many bytes its source holds (the stored
/// chain's length, or the file's for one no archive stores).
pub(crate) struct ExportSource<'a> {
    pub(crate) id: &'a str,
    pub(crate) path: &'a Path,
    pub(crate) size: u64,
    pub(crate) stored_length: u64,
}

/// The one export parse: scans `source` (opened again by `open` for each
/// rewind) into items, orders them and hands each to `emit` as a delivery,
/// whether the archive stores it or the census only counts it.
pub(crate) fn parse_export_from<R: std::io::Read>(
    source: &ExportSource<'_>,
    open: impl FnMut() -> R,
    parser: &mut dyn ExportParser,
    mut emit: impl FnMut(ExportStep) -> Result<Option<ExportCursor>, EngineError>,
) -> Result<ExportRead, EngineError> {
    let mut scratch = ExportItems::new()?;
    let mut reader = CountingReader::new(open);
    let scanned = parser.scan(source.id, &mut reader, &mut ItemWriter(&mut scratch));
    let refusal = match scanned {
        Err(export::ScanError::Malformed(error)) => Some(error.to_string()),
        Err(error) => {
            // The stored bytes are read through the parser's io::Read, which
            // carries a stop only as text; a scan the stop ended is stopped.
            polylogue_store::cancellation::check_current()?;
            return Err(std::io::Error::other(error).into());
        }
        Ok(_) => {
            use std::io::BufRead;
            // Rewinds count as IO, but only the final logical position can
            // establish that the scanner consumed this immutable container.
            let eof = reader.fill_buf()?.is_empty();
            (source.stored_length != source.size || reader.position != source.stored_length || !eof)
                .then(|| "export scanner returned before the immutable source EOF".to_owned())
        }
    };
    if let Some(error) = refusal {
        let step = export::refused(error.clone(), source.size);
        // A refusal has no complete source range or parser checkpoint.
        // Staged prefix items are not delivered until the entire scan succeeds.
        delivered(
            emit(ExportStep {
                output: step.output,
                counts: step.counts,
                order_from: 0,
                reset: true,
                done: false,
                repeats: false,
                ordinal: 0,
                source: Some(ExportDeliverySource::ContainerHeader),
                previous_prefix: ExportDelivery::seed(),
                refused: Some(error),
            })?,
            0,
        )?;
        return Ok(ExportRead {
            bytes_read: reader.count,
            complete: false,
            bytes_stored: 0,
        });
    }
    let mut next = next_record(&mut scratch)?;
    let mut order_from = 0;
    let mut first = true;
    let mut repeats_whole_conversations = false;
    let mut ordinal = 0;
    let mut item_count = 0u64;
    let mut previous_prefix = ExportDelivery::seed();
    // An export is read whole in one run, so the rows its earlier items
    // settled are all the chain's earlier rows.
    let mut names = ChainNames::new(NoEarlierRows);
    if let Some(mut step) = parser
        .begin(
            source.size,
            next.as_ref().map(|record| record.bytes.as_slice()),
        )
        .map_err(polylogue_model::ChainFailure::malformed)?
    {
        repeats_whole_conversations = step.repeats_whole_conversations;
        names
            .settle(&mut step.output)
            .map_err(|error| polylogue_model::ChainFailure::malformed(error.problem()))?;
        order_from = (step.output.messages.len() as u64).max(1);
        let cursor = delivered(
            emit(ExportStep {
                output: step.output,
                counts: step.counts,
                order_from: 0,
                reset: true,
                done: false,
                repeats: repeats_whole_conversations,
                ordinal,
                source: Some(ExportDeliverySource::ContainerHeader),
                previous_prefix,
                refused: None,
            })?,
            ordinal,
        )?;
        ordinal = cursor.next_ordinal().map_err(EngineError::internal)?;
        previous_prefix = cursor.prefix_hash;
        first = false;
    }
    while let Some(ExportRecord { range, bytes }) = next {
        // A stop ends a long export between items; what was delivered stays.
        polylogue_store::cancellation::check_current()?;
        polylogue_store::fault::check("parse", &source.path.to_string_lossy())?;
        let mut state = StateLookup {
            items: &mut scratch,
            failure: None,
        };
        let parsed = export::parse_item(parser, &bytes, range.clone(), &mut state);
        if let Some(error) = state.failure {
            return Err(error.into());
        }
        // One element the parser cannot read is that element's outcome; the
        // export's other elements still parse. Its bytes stay stored.
        let mut step = parsed.unwrap_or_else(|error| export::unreadable_item(error, range.clone()));
        if repeats_whole_conversations {
            settle(&mut step.output, &mut NoEarlierRows).map(|_| ())
        } else {
            names.settle(&mut step.output)
        }
        .map_err(|error| polylogue_model::ChainFailure::malformed(error.problem()))?;
        let count = step.output.messages.len() as u64;
        let cursor = delivered(
            emit(ExportStep {
                output: step.output,
                counts: step.counts,
                order_from,
                reset: first,
                done: false,
                repeats: repeats_whole_conversations,
                ordinal,
                source: Some(ExportDeliverySource::Item {
                    start: range.start,
                    end: range.end,
                }),
                previous_prefix,
                refused: None,
            })?,
            ordinal,
        )?;
        ordinal = cursor.next_ordinal().map_err(EngineError::internal)?;
        previous_prefix = cursor.prefix_hash;
        item_count = item_count
            .checked_add(1)
            .ok_or_else(|| EngineError::internal("export item count overflow"))?;
        first = false;
        order_from = order_from
            .checked_add(count.max(1))
            .ok_or_else(|| EngineError::internal("export message order overflow"))?;
        next = next_record(&mut scratch)?;
    }
    delivered(
        emit(ExportStep {
            output: Output::default(),
            counts: RecordCounts::default(),
            order_from,
            reset: first,
            done: true,
            repeats: repeats_whole_conversations,
            ordinal,
            source: Some(ExportDeliverySource::Complete {
                length: source.size,
                item_count,
                delivery_count: ordinal,
            }),
            previous_prefix,
            refused: None,
        })?,
        ordinal,
    )?;
    Ok(ExportRead {
        bytes_read: reader.count,
        complete: true,
        bytes_stored: 0,
    })
}

fn delivered(cursor: Option<ExportCursor>, ordinal: u64) -> Result<ExportCursor, EngineError> {
    let cursor = cursor
        .filter(|cursor| cursor.last_ordinal == ordinal)
        .ok_or_else(|| {
            EngineError::internal("export callback did not seal its delivery ordinal")
        })?;
    cursor.validate().map_err(EngineError::internal)?;
    Ok(cursor)
}

struct ExportRecord {
    range: std::ops::Range<u64>,
    bytes: Vec<u8>,
}

fn next_record(scratch: &mut ExportItems) -> Result<Option<ExportRecord>, EngineError> {
    scratch
        .next_item()?
        .map(|mut item| {
            use std::io::Read;
            let mut bytes = Vec::new();
            item.reader.read_to_end(&mut bytes)?;
            Ok(ExportRecord {
                range: item.range,
                bytes,
            })
        })
        .transpose()
}

#[cfg(test)]
mod tests;
