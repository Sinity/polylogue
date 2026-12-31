//! Export records and conversation scan state: how a parser splits an export
//! into records, and how each is read.
/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("export-reader", 2);

mod reader;
mod scan;
mod state;

use polylogue_model::Json;
use std::io::{self, BufReader, Read};
use std::ops::Range;

#[derive(Debug, thiserror::Error)]
pub enum ScanError {
    #[error("{}", malformed(.0))]
    Malformed(Malformed),
    #[error("reading export: {0}")]
    Input(serde_json::Error),
    #[error("export callback: {0}")]
    Callback(String),
}

/// What is wrong with a document's JSON.
#[derive(Debug, thiserror::Error)]
#[error("{problem}")]
pub struct Malformed {
    problem: String,
    ends_early: bool,
}

impl From<serde_json::Error> for Malformed {
    fn from(error: serde_json::Error) -> Self {
        Self {
            ends_early: error.is_eof(),
            problem: error.to_string(),
        }
    }
}

impl ScanError {
    pub(crate) fn malformed(problem: impl std::fmt::Display) -> Self {
        Self::Malformed(Malformed {
            problem: problem.to_string(),
            ends_early: false,
        })
    }

    fn ends_early(problem: &str) -> Self {
        Self::Malformed(Malformed {
            problem: problem.to_owned(),
            ends_early: true,
        })
    }

    pub(crate) fn json(error: serde_json::Error) -> Self {
        Self::Malformed(error.into())
    }
}

/// A malformed export, said so a person can act on it: a file that ends
/// inside its JSON was cut short or is still being written.
fn malformed(error: &Malformed) -> String {
    if error.ends_early {
        format!("the file ends inside its JSON (cut short, or still being written): {error}")
    } else {
        format!("malformed export: {error}")
    }
}

#[derive(Default, Debug, Clone, Copy)]
pub struct ScanStats {
    pub elements: u64,
    pub peak_element_bytes: usize,
}

pub use scan::scan;
pub(crate) use scan::{
    FieldShape, first_field, scan_array_or_nested, scan_array_or_object, scan_array_or_values,
    scan_map, scan_nested, scan_nested_unique, scan_objects, scan_path,
};
pub use state::MemoryState;

/// Numeric export times sort in total-float order; unknowns follow
/// known values. Formats with integer or compound keys supply their own bytes.
pub(crate) fn number_order(value: Option<f64>) -> Vec<u8> {
    let Some(value) = value else {
        return vec![1];
    };
    let bits = value.to_bits();
    let bits = if bits >> 63 != 0 {
        !bits
    } else {
        bits ^ (1 << 63)
    };
    let mut key = vec![0];
    key.extend(bits.to_be_bytes());
    key
}

/// Scan-local ordering and activity of one candidate.
#[derive(Default)]
pub struct ItemOrder<'a> {
    /// Order keys compare lexicographically, with source order for ties.
    pub sort: Vec<u8>,
    /// Replaces an earlier entry with this key for last-value maps.
    pub replace: Option<&'a str>,
    /// Provider-stated activity in Unix milliseconds, before replacement or rollback.
    pub newest_at: Option<i64>,
}

/// Stages original record bytes and their byte spans.
pub trait ItemSink {
    fn push(&mut self, range: Range<u64>, order: ItemOrder<'_>, raw: &[u8]) -> Result<(), String>;
    /// Stages a lookup beside the source records in the current scan group.
    /// Of the values for a key, retain the one with the lowest rank.
    fn stage_metadata(&mut self, _key: &str, _rank: &[u8], _data: &[u8]) -> Result<(), String> {
        Err("this export sink cannot stage metadata".into())
    }
    fn begin(&mut self) -> Result<(), String> {
        Err("this export sink cannot begin a scan group".into())
    }
    fn commit(&mut self) -> Result<(), String> {
        Err("this export sink cannot commit a scan group".into())
    }
    fn rollback(&mut self) -> Result<(), String> {
        Err("this export sink cannot roll back a scan group".into())
    }
}

impl<F> ItemSink for F
where
    F: FnMut(Range<u64>, ItemOrder<'_>, &[u8]) -> Result<(), String>,
{
    fn push(&mut self, range: Range<u64>, order: ItemOrder<'_>, raw: &[u8]) -> Result<(), String> {
        self(range, order, raw)
    }
}

/// Visits every original row-dump line, including its delimiter when present.
/// Consumers choose whether to interpret the line or only stage its bytes.
pub(crate) fn scan_row_dump(
    reader: &mut dyn Input,
    mut visit: impl FnMut(Range<u64>, &[u8]) -> Result<(), String>,
) -> Result<ScanStats, ScanError> {
    let mut bytes = Vec::new();
    let mut offset = 0;
    let mut stats = ScanStats::default();
    if reader
        .fill_buf()
        .map_err(|error| ScanError::Input(serde_json::Error::io(error)))?
        .starts_with(crate::document::SQLITE_MAGIC)
    {
        return Err(ScanError::Callback(crate::document::RAW_DATABASE.into()));
    }
    loop {
        bytes.clear();
        let size = reader
            .read_until(b'\n', &mut bytes)
            .map_err(|error| ScanError::Input(serde_json::Error::io(error)))?;
        if size == 0 {
            break;
        }
        stats.elements += 1;
        stats.peak_element_bytes = stats.peak_element_bytes.max(bytes.len());
        visit(offset..offset + size as u64, &bytes).map_err(ScanError::Callback)?;
        offset += size as u64;
    }
    Ok(stats)
}

pub(crate) fn decode_row_dump_line(raw: &[u8]) -> Result<Json, String> {
    serde_json::from_slice(raw).map_err(|error| {
        if error.is_eof() && !raw.ends_with(b"\n") {
            malformed(&error.into())
        } else {
            format!("malformed JSON: {error}")
        }
    })
}

/// A stored input that can reopen from its beginning. Rewinding does not
/// read the provider's file again or change which bytes are parsed.
pub trait Input: std::io::BufRead {
    fn rewind(&mut self) -> io::Result<()>;
}
impl<T: AsRef<[u8]>> Input for std::io::Cursor<T> {
    fn rewind(&mut self) -> io::Result<()> {
        self.set_position(0);
        Ok(())
    }
}
impl<R: Read + std::io::Seek> Input for BufReader<R> {
    fn rewind(&mut self) -> io::Result<()> {
        std::io::Seek::rewind(self)
    }
}

/// What a scan contributes before the first staged item. An empty step
/// can still tell the writer how to interpret the following items.
pub enum Header {
    Absent,
    Present,
    /// Each later item can replace an earlier version of a message.
    RepeatedConversations,
}

/// Splits an export into records, then parses each in staged order.
pub trait ExportParser: Send {
    /// A transcript's original byte ranges already encode reading order.
    /// Other exports use the order established by the scan.
    fn ordered_by_source_offset(&self) -> bool {
        false
    }

    fn scan(
        &mut self,
        input: &str,
        reader: &mut dyn Input,
        item: &mut dyn ItemSink,
    ) -> Result<ScanStats, ScanError>;

    /// Emit file-level facts after validation and ordering. The sink
    /// spans the whole input. `first` is the first surviving staged item.
    fn header(
        &mut self,
        _first: Option<&[u8]>,
        _sink: &mut crate::document::Sink<'_>,
    ) -> Result<Header, String> {
        Ok(Header::Absent)
    }
    fn item(
        &mut self,
        bytes: &[u8],
        sink: &mut crate::document::Sink<'_>,
        first_sessions: &mut dyn ExportState,
    ) -> Result<(), String>;
}

/// Conversation scan state within one export operation. A native ID seen
/// for the first time returns None; a repeated one returns the session that
/// first used it. Previous-message links are
/// stored separately so chronological records can interleave conversations.
pub trait ExportState {
    /// Look up metadata accepted by the scan or remembered during reading.
    fn metadata(&mut self, key: &str) -> Result<Option<Vec<u8>>, String>;
    fn remember_metadata(&mut self, key: &str, data: &[u8]) -> Result<(), String>;
    fn claim_native_id(
        &mut self,
        native: &str,
        session: &polylogue_model::SessionId,
    ) -> Result<Option<polylogue_model::SessionId>, String>;
    fn last_message(
        &mut self,
        session: &polylogue_model::SessionId,
    ) -> Result<Option<polylogue_model::MessageId>, String>;
    fn set_last_message(
        &mut self,
        session: &polylogue_model::SessionId,
        message: &polylogue_model::MessageId,
    ) -> Result<(), String>;
}

/// Session facts precede the items that need them. Only this step
/// spans the entire export, irrespective of how its items were ordered.
pub fn parse_header(
    parser: &mut dyn ExportParser,
    length: u64,
    first: Option<&[u8]>,
) -> Result<Option<crate::parse::ParseStep>, String> {
    let (mut step, header) =
        crate::parse::ParseStep::read(0..length, |sink| parser.header(first, sink))?;
    match header {
        Header::Absent => return Ok(None),
        Header::Present => {}
        Header::RepeatedConversations => step.repeats_whole_conversations = true,
    }
    Ok(Some(step))
}

/// Parses one staged item. `range` is the item's bytes in its input: its
/// rows cite it, and so does the step. Items are delivered in their
/// staged order, not their source order, so the step's end is never a
/// point the input has been read up to.
pub fn parse_item(
    parser: &mut dyn ExportParser,
    bytes: &[u8],
    range: Range<u64>,
    first_sessions: &mut dyn ExportState,
) -> Result<crate::parse::ParseStep, String> {
    let (step, ()) = crate::parse::ParseStep::read(range, |sink| {
        parser.item(bytes, sink, first_sessions)?;
        if let Some(path) = scan::first_repeated_key(bytes) {
            sink.records.repeated_key("export item", &path);
        }
        Ok(())
    })?;
    Ok(step)
}

/// One export element the parser could not read: counted as unreadable,
/// with no rows, over that element's byte range.
pub fn unreadable_item(error: String, range: Range<u64>) -> crate::parse::ParseStep {
    crate::parse::ParseStep::unreadable("export item", error, range)
        .expect("unreadable item counted")
}

/// The whole export is refused as malformed JSON: counted as one unreadable
/// record over `length` bytes, with no rows.
pub fn refused(error: String, length: u64) -> crate::parse::ParseStep {
    crate::parse::ParseStep::unreadable("export", format!("malformed JSON: {error}"), 0..length)
        .expect("refusal counted")
}

#[cfg(test)]
#[path = "export/fixture.rs"]
pub(crate) mod fixture;

#[cfg(test)]
mod tests;
