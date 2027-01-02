//! A whole export, stored, then split into records and ordered before its items are written.
use super::*;
use crate::chain_names::settle_step;
use polylogue_model::{Output, RecordCounts};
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

/// Stages original items and keeps the newest activity reported by the scan.
struct ItemWriter<'a> {
    items: &'a mut ExportItems,
    newest: Option<i64>,
}
impl export::ItemSink for ItemWriter<'_> {
    fn push(
        &mut self,
        range: std::ops::Range<u64>,
        order: export::ItemOrder<'_>,
        raw: &[u8],
    ) -> Result<(), String> {
        self.newest = self.newest.max(order.newest_at);
        self.items
            .push(range, order.sort, order.replace, raw)
            .map_err(|e| e.to_string())
    }
    fn stage_metadata(&mut self, key: &str, rank: &[u8], data: &[u8]) -> Result<(), String> {
        self.items
            .stage_metadata(key, rank, data)
            .map_err(|e| e.to_string())
    }
    fn begin(&mut self) -> Result<(), String> {
        self.items.begin_scan().map_err(|e| e.to_string())
    }
    fn commit(&mut self) -> Result<(), String> {
        self.items.commit_scan().map_err(|e| e.to_string())
    }
    fn rollback(&mut self) -> Result<(), String> {
        self.items.rollback_scan().map_err(|e| e.to_string())
    }
}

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

/// One delivery of an export: the container's header, an item or its end.
pub(crate) struct ExportStep {
    pub(crate) output: Output,
    counts: RecordCounts,
    order_from: Option<u64>,
    /// Which delivery this is, counted from 0. The same bytes under the same
    /// parser version always give the same deliveries in the same order.
    pub(crate) number: u64,
    /// The bytes of the stored export this item was read from.
    pub(crate) bytes: u64,
    pub(crate) done: bool,
    repeats: bool,
    /// The scanner declined the container, for this reason.
    refused: Option<String>,
    /// The export's newest activity time, from the whole scan.
    newest: Option<i64>,
}

impl ExportStep {
    pub(crate) fn into_parse(self, due: &crate::parse::Pending) -> ParsePart {
        let end = if self.done { due.stored } else { 0 };
        let mut step = ParsePart::new(self.output, self.counts, 0..end, self.done);
        step.order_from = self.order_from;
        step.repeats_whole_conversations = self.repeats;
        step.reset = self.number == 0;
        step.parse_version = due.origin.parse_version();
        match self.refused {
            Some(reason) => {
                step.failure = Some(polylogue_model::ChainFailure::refused(reason));
            }
            None => {
                step.delivery = Some(self.number);
                step.export_newest_at = self.newest;
            }
        }
        step
    }
}

/// An export's bytes as [`ExportScan`] reads them: the input it is, its
/// path and size, and how many bytes its stored chain holds.
pub(crate) struct ExportSource<'a> {
    pub(crate) id: &'a str,
    pub(crate) path: &'a Path,
    pub(crate) size: u64,
    pub(crate) stored_length: u64,
}

/// The one export parse, as steps: [`Self::begin`] scans the source whole
/// into items and orders them; [`Self::next`] then gives one delivery at a
/// time. What it keeps between two deliveries is the scanned items and the
/// counts the next delivery goes on from, so the parse can wait between any
/// two.
pub(crate) struct ExportScan {
    scratch: ExportItems,
    path: std::path::PathBuf,
    size: u64,
    refusal: Option<String>,
    next: Option<ExportRecord>,
    order_from: Option<u64>,
    repeats_whole_conversations: bool,
    /// The number of the next delivery.
    number: u64,
    began: bool,
    completed: bool,
    read: u64,
    /// The newest activity time the scanned records' headers state, known
    /// before the first delivery and carried by every one.
    newest: Option<i64>,
}

impl ExportScan {
    /// Scans the stored export of `due`.
    pub(crate) fn of(
        due: &crate::parse::Pending,
        chain: &polylogue_store::blobs::StoredChain,
        parser: &mut dyn ExportParser,
        blobs: &Arc<polylogue_store::blobs::Blobs>,
    ) -> Result<Self, EngineError> {
        let source = ExportSource {
            id: &due.input.id,
            path: due.path.as_deref().unwrap_or(Path::new("")),
            size: due.stored,
            stored_length: chain.length,
        };
        let open = || chain.reader(Arc::clone(blobs));
        if due.origin.name == polylogue_sources::polylogue_bundle::ORIGIN
            && let Some(header) = blobs.bundle_manifest(source.id, due.chain)?
        {
            return Self::begin(
                &source,
                open,
                &mut polylogue_sources::polylogue_bundle::with_manifest(header),
            );
        }
        Self::begin(&source, open, parser)
    }

    /// Scans `source` (opened again by `open` for each rewind) into items
    /// and orders them.
    pub(crate) fn begin<R: std::io::Read>(
        source: &ExportSource<'_>,
        open: impl FnMut() -> R,
        parser: &mut dyn ExportParser,
    ) -> Result<Self, EngineError> {
        let mut scratch = ExportItems::new()?;
        let mut reader = CountingReader::new(open);
        let mut writer = ItemWriter {
            items: &mut scratch,
            newest: None,
        };
        let scanned = parser.scan(source.id, &mut reader, &mut writer);
        let newest = writer.newest;
        let refusal = match scanned {
            Err(export::ScanError::Malformed(error)) => Some(error.to_string()),
            Err(error) => {
                // The stored bytes are read through the parser's io::Read,
                // which carries a stop only as text; a scan the stop ended
                // is stopped.
                polylogue_store::cancellation::check_current()?;
                return Err(std::io::Error::other(error).into());
            }
            Ok(_) => {
                use std::io::BufRead;
                // Rewinds count as IO, but only the final logical position
                // can establish that the scanner consumed this immutable
                // container.
                let eof = reader.fill_buf()?.is_empty();
                (source.stored_length != source.size
                    || reader.position != source.stored_length
                    || !eof)
                    .then(|| "export scanner returned before the immutable source EOF".to_owned())
            }
        };
        let next = if refusal.is_some() {
            None
        } else {
            next_record(&mut scratch)?
        };
        Ok(Self {
            scratch,
            path: source.path.to_path_buf(),
            size: source.size,
            refusal,
            next,
            order_from: (!parser.ordered_by_source_offset()).then_some(0),
            repeats_whole_conversations: false,
            number: 0,
            began: false,
            completed: false,
            read: reader.count,
            newest,
        })
    }

    /// The bytes the scan read.
    pub(crate) fn read(&self) -> u64 {
        self.read
    }

    /// The next delivery; none after the one that completes the export,
    /// or after a refused container's one delivery.
    pub(crate) fn next(
        &mut self,
        parser: &mut dyn ExportParser,
    ) -> Result<Option<ExportStep>, EngineError> {
        if self.completed {
            return Ok(None);
        }
        if let Some(error) = self.refusal.take() {
            // A refusal has no complete source range or parser checkpoint.
            // Staged prefix items are not delivered until the entire scan
            // succeeds.
            let step = export::refused(error.clone(), self.size);
            self.completed = true;
            return Ok(Some(ExportStep {
                refused: Some(error),
                ..self.step(step.output, step.counts, 0)
            }));
        }
        if !self.began {
            self.began = true;
            if let Some(mut step) = export::parse_header(
                parser,
                self.size,
                self.next.as_ref().map(|record| record.bytes.as_slice()),
            )
            .map_err(polylogue_model::ChainFailure::malformed)?
            {
                self.repeats_whole_conversations = step.repeats_whole_conversations;
                self.settle(&mut step.output)?;
                return Ok(Some(self.step(step.output, step.counts, 0)));
            }
        }
        let Some(ExportRecord { range, bytes }) = self.next.take() else {
            self.completed = true;
            return Ok(Some(ExportStep {
                done: true,
                ..self.step(Output::default(), RecordCounts::default(), 0)
            }));
        };
        // A stop ends a long export between items; what was delivered
        // stays.
        polylogue_store::cancellation::check_current()?;
        polylogue_store::fault::check("parse", &self.path.to_string_lossy())?;
        let mut state = StateLookup {
            items: &mut self.scratch,
            failure: None,
        };
        let parsed = export::parse_item(parser, &bytes, range.clone(), &mut state);
        if let Some(error) = state.failure {
            return Err(error.into());
        }
        // One element the parser cannot read is that element's outcome; the
        // export's other elements still parse. Its bytes stay stored.
        let mut step = parsed.unwrap_or_else(|error| export::unreadable_item(error, range.clone()));
        self.settle(&mut step.output)?;
        // A delivery's part names no bytes, so its fields name their item's.
        for field in &mut step.counts.unexpected_fields {
            field.last_end.get_or_insert(range.end);
        }
        self.next = next_record(&mut self.scratch)?;
        Ok(Some(self.step(
            step.output,
            step.counts,
            range.end.saturating_sub(range.start),
        )))
    }

    fn settle(&mut self, out: &mut Output) -> Result<(), EngineError> {
        settle_step(out, self.repeats_whole_conversations, |out| {
            self.scratch.settle_names(out)
        })
    }

    /// The next delivery, of `bytes` of the export.
    fn step(&mut self, output: Output, counts: RecordCounts, bytes: u64) -> ExportStep {
        let messages = output.messages.len() as u64;
        let step = ExportStep {
            output,
            counts,
            order_from: self.order_from,
            number: self.number,
            bytes,
            done: false,
            repeats: self.repeats_whole_conversations,
            refused: None,
            newest: self.newest,
        };
        if let Some(position) = &mut self.order_from {
            *position += messages.max(1);
        }
        self.number += 1;
        step
    }
}

/// The export parse of a stored chain, run to its end.
#[cfg(test)]
pub(crate) fn parse_export(
    due: &crate::parse::Pending,
    chain: &polylogue_store::blobs::StoredChain,
    parser: &mut dyn ExportParser,
    blobs: &Arc<polylogue_store::blobs::Blobs>,
    mut emit: impl FnMut(ExportStep) -> Result<(), EngineError>,
) -> Result<u64, EngineError> {
    let mut scan = ExportScan::of(due, chain, parser, blobs)?;
    while let Some(step) = scan.next(parser)? {
        emit(step)?;
    }
    Ok(scan.read())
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
