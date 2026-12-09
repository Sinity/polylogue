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

/// Stages the scanned items, and keeps the newest activity time their
/// headers state ([`ExportParser::newest_time`]).
struct ItemWriter<'a> {
    items: &'a mut ExportItems,
    newest_of: fn(&[u8]) -> Option<i64>,
    newest: Option<i64>,
}
impl export::ItemSink for ItemWriter<'_> {
    fn push(
        &mut self,
        range: std::ops::Range<u64>,
        key: Vec<u8>,
        source_key: Option<&str>,
        raw: &[u8],
    ) -> Result<(), String> {
        if let Some(at) = (self.newest_of)(raw) {
            self.newest = Some(self.newest.map_or(at, |newest| newest.max(at)));
        }
        self.items
            .push(range, key, source_key, raw)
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
    /// The export's newest activity time, from the whole scan.
    newest: Option<i64>,
}

impl ExportStep {
    /// Bytes of the stored export this delivery was read from.
    pub(crate) fn source_bytes(&self) -> u64 {
        match self.source {
            Some(ExportDeliverySource::Item { start, end }) => end.saturating_sub(start),
            _ => 0,
        }
    }

    /// Extracted blobs are prepared by the caller before sealing. Delivery
    /// metadata is identical for a first parse and a re-parse. The
    /// completing step of a row dump also commits the comparison of the
    /// whole stored chain, whether the rows were parsed on arrival or
    /// again.
    pub(crate) fn into_parse(
        self,
        due: &crate::parse::Pending,
        chain: &polylogue_store::blobs::StoredChain,
        blobs: &Arc<polylogue_store::blobs::Blobs>,
    ) -> Result<(ParsePart, Option<ExportCursor>), EngineError> {
        let row_dump = due
            .path
            .as_ref()
            .is_some_and(|path| due.origin.is_row_dump(path));
        let compare: Option<Box<dyn std::io::Read + '_>> = (self.done && row_dump)
            .then(|| Box::new(chain.reader(Arc::clone(blobs))) as Box<dyn std::io::Read>);
        self.sealed(due.stored, due.origin.parse_version(), compare)
    }

    /// The delivery as a parse part with its export cursor, for an export
    /// of `size` bytes; `compare` is a completed row dump's whole bytes.
    fn sealed(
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
        step.export_newest_at = self.newest;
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

/// An export's bytes as [`ExportScan`] reads them: the input it is, its
/// path and size, and how many bytes its stored chain holds.
pub(crate) struct ExportSource<'a> {
    pub(crate) id: &'a str,
    pub(crate) path: &'a Path,
    pub(crate) size: u64,
    pub(crate) stored_length: u64,
}

/// What a delivery handed out changes once it is sealed.
enum Handed {
    Refusal,
    Header { messages: u64 },
    Item { messages: u64 },
    Complete,
}

/// The one export parse, as steps: [`Self::begin`] scans the source whole
/// into items and orders them; [`Self::next`] then gives one delivery at a
/// time, and [`Self::delivered`] takes the cursor it was sealed with. What
/// it keeps between two deliveries is the scanned items and the counts the
/// next delivery goes on from, so the parse can wait between any two.
pub(crate) struct ExportScan {
    scratch: ExportItems,
    path: std::path::PathBuf,
    size: u64,
    refusal: Option<String>,
    next: Option<ExportRecord>,
    order_from: u64,
    first: bool,
    repeats_whole_conversations: bool,
    ordinal: u64,
    item_count: u64,
    previous_prefix: BlobHash,
    // An export is read whole in one run, so the rows its earlier items
    // settled are all the chain's earlier rows.
    names: ChainNames<NoEarlierRows>,
    began: bool,
    completed: bool,
    handed: Option<Handed>,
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
        Self::begin(&source, || chain.reader(Arc::clone(blobs)), parser)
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
            newest_of: parser.newest_time(),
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
            order_from: 0,
            first: true,
            repeats_whole_conversations: false,
            ordinal: 0,
            item_count: 0,
            previous_prefix: ExportDelivery::seed(),
            names: ChainNames::new(NoEarlierRows),
            began: false,
            completed: false,
            handed: None,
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
        if self.handed.is_some() {
            return Err(EngineError::internal(
                "an export delivery was not sealed before the next",
            ));
        }
        if self.completed {
            return Ok(None);
        }
        if let Some(error) = self.refusal.clone() {
            let step = export::refused(error.clone(), self.size);
            // A refusal has no complete source range or parser checkpoint.
            // Staged prefix items are not delivered until the entire scan
            // succeeds.
            self.handed = Some(Handed::Refusal);
            return Ok(Some(ExportStep {
                newest: self.newest,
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
            }));
        }
        if !self.began {
            self.began = true;
            if let Some(mut step) = parser
                .begin(
                    self.size,
                    self.next.as_ref().map(|record| record.bytes.as_slice()),
                )
                .map_err(polylogue_model::ChainFailure::malformed)?
            {
                self.repeats_whole_conversations = step.repeats_whole_conversations;
                self.names
                    .settle(&mut step.output)
                    .map_err(|error| polylogue_model::ChainFailure::malformed(error.problem()))?;
                self.handed = Some(Handed::Header {
                    messages: step.output.messages.len() as u64,
                });
                return Ok(Some(ExportStep {
                    newest: self.newest,
                    output: step.output,
                    counts: step.counts,
                    order_from: 0,
                    reset: true,
                    done: false,
                    repeats: self.repeats_whole_conversations,
                    ordinal: self.ordinal,
                    source: Some(ExportDeliverySource::ContainerHeader),
                    previous_prefix: self.previous_prefix,
                    refused: None,
                }));
            }
        }
        let Some(ExportRecord { range, bytes }) = self.next.take() else {
            self.handed = Some(Handed::Complete);
            return Ok(Some(ExportStep {
                newest: self.newest,
                output: Output::default(),
                counts: RecordCounts::default(),
                order_from: self.order_from,
                reset: self.first,
                done: true,
                repeats: self.repeats_whole_conversations,
                ordinal: self.ordinal,
                source: Some(ExportDeliverySource::Complete {
                    length: self.size,
                    item_count: self.item_count,
                    delivery_count: self.ordinal,
                }),
                previous_prefix: self.previous_prefix,
                refused: None,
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
        if self.repeats_whole_conversations {
            settle(&mut step.output, &mut NoEarlierRows).map(|_| ())
        } else {
            self.names.settle(&mut step.output)
        }
        .map_err(|error| polylogue_model::ChainFailure::malformed(error.problem()))?;
        self.handed = Some(Handed::Item {
            messages: step.output.messages.len() as u64,
        });
        Ok(Some(ExportStep {
            newest: self.newest,
            output: step.output,
            counts: step.counts,
            order_from: self.order_from,
            reset: self.first,
            done: false,
            repeats: self.repeats_whole_conversations,
            ordinal: self.ordinal,
            source: Some(ExportDeliverySource::Item {
                start: range.start,
                end: range.end,
            }),
            previous_prefix: self.previous_prefix,
            refused: None,
        }))
    }

    /// The delivery [`Self::next`] gave was sealed with `cursor`: the
    /// next one goes on from it.
    pub(crate) fn delivered(&mut self, cursor: Option<ExportCursor>) -> Result<(), EngineError> {
        let handed = self
            .handed
            .take()
            .ok_or_else(|| EngineError::internal("no export delivery to seal"))?;
        let ordinal = if matches!(handed, Handed::Refusal) {
            0
        } else {
            self.ordinal
        };
        let cursor = delivered(cursor, ordinal)?;
        match handed {
            Handed::Refusal | Handed::Complete => self.completed = true,
            Handed::Header { messages } => {
                self.order_from = messages.max(1);
                self.ordinal = cursor.next_ordinal().map_err(EngineError::internal)?;
                self.previous_prefix = cursor.prefix_hash;
                self.first = false;
            }
            Handed::Item { messages } => {
                self.ordinal = cursor.next_ordinal().map_err(EngineError::internal)?;
                self.previous_prefix = cursor.prefix_hash;
                self.item_count = self
                    .item_count
                    .checked_add(1)
                    .ok_or_else(|| EngineError::internal("export item count overflow"))?;
                self.first = false;
                self.order_from = self
                    .order_from
                    .checked_add(messages.max(1))
                    .ok_or_else(|| EngineError::internal("export message order overflow"))?;
                self.next = next_record(&mut self.scratch)?;
            }
        }
        Ok(())
    }
}

/// The export parse of a stored chain, run to its end.
#[cfg(test)]
pub(crate) fn parse_export(
    due: &crate::parse::Pending,
    chain: &polylogue_store::blobs::StoredChain,
    parser: &mut dyn ExportParser,
    blobs: &Arc<polylogue_store::blobs::Blobs>,
    mut emit: impl FnMut(ExportStep) -> Result<Option<ExportCursor>, EngineError>,
) -> Result<u64, EngineError> {
    let mut scan = ExportScan::of(due, chain, parser, blobs)?;
    while let Some(step) = scan.next(parser)? {
        let cursor = emit(step)?;
        scan.delivered(cursor)?;
    }
    Ok(scan.read())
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
