//! The parser interface. A parser maps one record to rows, keeping between
//! records only what is still open; [`run`] does everything around it:
//! splitting into records, JSON decoding, record counts and their check.
//! The rows a record yields depend on the bytes of its chain up to the end
//! of that record and on nothing else: names that belong to the chain are
//! settled afterwards from its rows ([`crate::chain_names`]).

/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("record-readers", 2);

use crate::Records;
use crate::lines::{self, Record};
use polylogue_model::Json;
pub use polylogue_model::{BackgroundUpdate, DocumentRow, ExtractedBlob, MessageRow, Output};
use polylogue_model::{CountMismatch, RecordCounts, RecordOutcome};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::ops::Range;

pub trait Parser {
    /// The parser state: what a parser carries from one record to the next
    /// and between appends of one input, so an append is parsed without
    /// reading the file again. It holds only what is still open (the
    /// message before this one, the open turn's tool calls), never anything
    /// that grows with the bytes read.
    type ParserState: Default + Clone + Serialize + DeserializeOwned;

    /// The kind name the record counts use for a record (`user`, `progress`).
    fn kind(&self, value: &Json) -> String;

    fn parse_record(
        &self,
        parser_state: &mut Self::ParserState,
        record: Record<'_>,
        value: &Json,
        out: &mut Output,
        records: &mut Records,
    ) -> RecordOutcome;

    /// Called when no complete record remains. Sends anything still open
    /// (a message whose continuation may arrive later) as an upsert, and
    /// keeps it open in the parser state. `finished` says the input will
    /// not grow, so nothing still waiting for a later record will get one.
    fn flush(&self, _parser_state: &mut Self::ParserState, _out: &mut Output, _finished: bool) {}
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ParseStep {
    pub output: Output,
    pub counts: RecordCounts,
    /// Bytes of the input the step covered; the next step starts there.
    pub consumed: u64,
    /// Start of this step within the supplied range. Normal parses start at 0.
    pub start: u64,
    /// Each record repeats whole conversations, so a later record's
    /// version of a message replaces an earlier one in the same chain.
    pub repeats_whole_conversations: bool,
}

impl ParseStep {
    /// A step covering the whole of a `length`-byte input from its start,
    /// whose records do not repeat whole conversations.
    pub fn whole(output: Output, counts: RecordCounts, length: u64) -> Self {
        Self::over(output, counts, 0..length)
    }

    fn over(output: Output, counts: RecordCounts, range: Range<u64>) -> Self {
        Self {
            output,
            counts,
            consumed: range.end,
            start: range.start,
            repeats_whole_conversations: false,
        }
    }

    pub(crate) fn unreadable(
        kind: &str,
        error: String,
        range: Range<u64>,
    ) -> Result<Self, CountMismatch> {
        let mut records = Records::default();
        records.record(kind, &RecordOutcome::unreadable(error));
        Ok(Self::over(Output::default(), records.finish()?, range))
    }

    /// What an item reader's `begin` gives for its whole input: the rows the
    /// input states outside its items and the counts of its records, once
    /// they add up.
    pub(crate) fn begin(
        output: Output,
        records: Records,
        length: u64,
    ) -> Result<Option<Self>, String> {
        let counts = records.finish().map_err(|error| error.to_string())?;
        Ok(Some(Self::whole(output, counts, length)))
    }

    /// The rows and the step cite the same range, including for a staged
    /// export item read out of source order.
    pub(crate) fn read(
        range: Range<u64>,
        mut records: Records,
        read: impl FnOnce(&mut crate::document::Sink<'_>) -> Result<(), String>,
    ) -> Result<Self, String> {
        let mut output = Output::default();
        read(&mut crate::document::Sink::new(
            &mut output,
            &mut records,
            range.clone(),
        ))?;
        let counts = records.finish().map_err(|error| error.to_string())?;
        Ok(Self::over(output, counts, range))
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ParseError {
    #[error("a document must be parsed from its first byte, got offset {0}")]
    NotWhole(u64),
    #[error("exports require the export item reader")]
    Export,
    #[error(transparent)]
    Counts(#[from] CountMismatch),
    #[error("parser state is unreadable: {0}")]
    ParserState(serde_json::Error),
}

impl From<ParseError> for polylogue_model::ChainFailure {
    fn from(error: ParseError) -> Self {
        match error {
            ParseError::Counts(mismatch) => mismatch.into(),
            error => Self::malformed(error.to_string()),
        }
    }
}

/// Parses the complete records in `bytes`, which start at `base` in an input
/// that may still grow, continuing from `parser_state`.
pub fn run<P: Parser>(
    parser: &P,
    parser_state: &mut P::ParserState,
    bytes: &[u8],
    base: u64,
) -> Result<ParseStep, ParseError> {
    run_to(parser, parser_state, bytes, base, false)
}

/// [`run`], where `finished` says the bytes reach the end of an input that
/// will not grow, so its last line is a record even without a newline.
pub(crate) fn run_to<P: Parser>(
    parser: &P,
    parser_state: &mut P::ParserState,
    bytes: &[u8],
    base: u64,
    finished: bool,
) -> Result<ParseStep, ParseError> {
    if base == 0 && bytes.starts_with(crate::document::SQLITE_MAGIC) {
        // A database file is binary; its lines are no records. One record
        // says what it is, and the whole file is consumed.
        let mut sink = Records::lines(1);
        sink.record(
            "?",
            &RecordOutcome::unreadable(crate::document::RAW_DATABASE),
        );
        return Ok(ParseStep::whole(
            Output::default(),
            sink.finish()?,
            bytes.len() as u64,
        ));
    }
    let (records, consumed) = lines::lines(bytes, base, finished);
    let mut output = Output::default();
    let mut sink = Records::lines(records.len() as u64);
    for record in records {
        match serde_json::from_slice::<Json>(record.bytes) {
            Ok(value) => {
                let kind = parser.kind(&value);
                sink.read_to(record.range().1);
                let field_checks = sink.field_checks();
                let event_start = output.events.len();
                let outcome =
                    parser.parse_record(parser_state, record, &value, &mut output, &mut sink);
                // An event that states no range of its own cites its record.
                for row in &mut output.events[event_start..] {
                    row.event.range.get_or_insert(record.range());
                }
                if sink.field_checks() == field_checks {
                    let events = &output.events[event_start..];
                    let root_kept = events.iter().any(|row| row.event.data == value);
                    let payload_kept = value
                        .get("payload")
                        .is_some_and(|payload| events.iter().any(|row| &row.event.data == payload));
                    sink.remaining_fields(&kind, &value, root_kept, payload_kept);
                }
                sink.record(&kind, &outcome);
            }
            Err(e) => sink.record(
                "?",
                &RecordOutcome::unreadable(format!("malformed JSON: {e}")),
            ),
        }
    }
    parser.flush(parser_state, &mut output, finished);
    let counts = sink.finish()?;
    Ok(ParseStep::whole(output, counts, consumed as u64))
}

/// A parser with its parser state stored as JSON, so the engine can drive any
/// origin without knowing its parser state type.
/// `finished` says the bytes reach the end of an input that will not grow.
pub trait IncrementalParser: Send {
    fn step(
        &self,
        parser_state: Option<&Json>,
        bytes: &[u8],
        base: u64,
        finished: bool,
    ) -> Result<(ParseStep, Json), ParseError>;
}

impl<P: Parser + Send> IncrementalParser for P {
    fn step(
        &self,
        parser_state: Option<&Json>,
        bytes: &[u8],
        base: u64,
        finished: bool,
    ) -> Result<(ParseStep, Json), ParseError> {
        let mut state = match parser_state {
            Some(c) => P::ParserState::deserialize(c).map_err(ParseError::ParserState)?,
            None => P::ParserState::default(),
        };
        let step = run_to(self, &mut state, bytes, base, finished)?;
        let parser_state = serde_json::to_value(&state).map_err(ParseError::ParserState)?;
        Ok((step, parser_state))
    }
}

/// A parser for an input read whole: an export, or a
/// capture file the extension rewrites in place. Records are the
/// document's own items (one conversation, one span); the parser frames
/// them and records each outcome in the sink's record counts. `bytes` start
/// after any byte order mark unless [`DocumentParser::strips_byte_order_mark`]
/// says otherwise; the sink is bound to the bytes the document's rows cite.
pub trait DocumentParser {
    fn document(&self, bytes: &[u8], sink: &mut crate::document::Sink<'_>);

    /// Whether the parser is given the document without a leading byte
    /// order mark. A parser of files whose bytes are content rather than
    /// text to decode takes them as stored.
    fn strips_byte_order_mark(&self) -> bool {
        true
    }
}

/// The bytes `parser` is given of a document: after any byte order mark,
/// unless it takes them as stored.
fn without_byte_order_mark<'b, D: DocumentParser + ?Sized>(
    parser: &D,
    bytes: &'b [u8],
) -> &'b [u8] {
    if parser.strips_byte_order_mark() {
        crate::document::after_byte_order_mark(bytes)
    } else {
        bytes
    }
}

/// Parses a complete document. Each step covers the whole input, so there
/// is no parser state: a changed document is parsed again from its first byte.
/// Its rows cite the whole input, byte order mark included.
pub(crate) fn run_document<D: DocumentParser + ?Sized>(
    parser: &D,
    bytes: &[u8],
) -> Result<ParseStep, ParseError> {
    let mut output = Output::default();
    let mut records = Records::default();
    parser.document(
        without_byte_order_mark(parser, bytes),
        &mut crate::document::Sink::new(&mut output, &mut records, 0..bytes.len() as u64),
    );
    Ok(ParseStep::whole(
        output,
        records.finish()?,
        bytes.len() as u64,
    ))
}

/// Parses one capture whose step covers `covered` of the supplied bytes
/// (its frame header too). Every row cites `body`, the capture's own bytes,
/// at `cited` in the input; a capture restates its whole conversation, so a
/// later capture's rows replace an earlier one's.
fn run_capture(
    parser: &dyn DocumentParser,
    body: &[u8],
    cited: Range<u64>,
    covered: Range<u64>,
) -> Result<ParseStep, ParseError> {
    let mut output = Output::default();
    let mut records = Records::default();
    parser.document(
        without_byte_order_mark(parser, body),
        &mut crate::document::Sink::capture(&mut output, &mut records, cited),
    );
    Ok(ParseStep {
        repeats_whole_conversations: true,
        ..ParseStep::over(output, records.finish()?, covered)
    })
}

/// The parser an origin opens for one input. Which variant it is decides
/// how the input's bytes divide into records, so the split and the
/// parser cannot disagree.
pub enum Parse {
    /// One record per line; appends are parsed from where the last step
    /// stopped.
    Lines(Box<dyn IncrementalParser>),
    /// Stored export records, externally ordered and delivered one at a time.
    Export(Box<dyn crate::export::ExportParser>),
    /// One document (or archive) read whole: an export, a capture the
    /// extension rewrites. Any change parses the whole input again.
    Document(Box<dyn DocumentParser + Send>),
    /// Ordered, complete documents in an append-only capture log, one per
    /// frame.
    CaptureLog(Box<dyn DocumentParser + Send>),
}

impl Parse {
    /// Whether ranges are read in order, so a parse can stop at a record's
    /// end and continue from there (lines or capture frames).
    pub fn reads_in_order(&self) -> bool {
        matches!(self, Parse::Lines(_) | Parse::CaptureLog(_))
    }

    pub fn is_document(&self) -> bool {
        matches!(self, Parse::Document(_))
    }

    /// The steps over `bytes`, which start at `base` in an input that may
    /// still grow; `finished` says the bytes reach the end of an input that
    /// will not grow (an import, an export member). A document is given
    /// whole, from its first byte, and has no parser state. A capture log's
    /// range can hold several complete captures: each stays a separate step,
    /// so reading them together keeps every intermediate version.
    pub fn steps(
        &self,
        parser_state: Option<&Json>,
        bytes: &[u8],
        base: u64,
        finished: bool,
    ) -> Result<(Vec<ParseStep>, Json), ParseError> {
        match self {
            Parse::Export(_) => Err(ParseError::Export),
            Parse::Lines(p) => p
                .step(parser_state, bytes, base, finished)
                .map(|(step, parser_state)| (vec![step], parser_state)),
            Parse::CaptureLog(parser) => {
                let rest = parser_state
                    .filter(|state| !state.is_null())
                    .map(|state| serde_json::from_value(state.clone()))
                    .transpose()
                    .map_err(ParseError::ParserState)?;
                let (steps, rest) = capture_steps(&**parser, bytes, base, finished, rest)?;
                let state = match rest {
                    Some(rest) => serde_json::to_value(rest).map_err(ParseError::ParserState)?,
                    None => Json::Null,
                };
                Ok((steps, state))
            }
            Parse::Document(d) => {
                if base != 0 {
                    return Err(ParseError::NotWhole(base));
                }
                Ok((vec![run_document(&**d, bytes)?], Json::Null))
            }
        }
    }
}

/// What follows once a capture log's bytes are no longer read as frames.
/// The parser state carries it, so a later range reads the rest as a read
/// of the whole input would.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum CaptureRest {
    /// An unframed capture was read: whitespace may follow it; anything
    /// else is one unreadable record.
    AfterCapture,
    /// The rest was counted as one unreadable record when the damage was
    /// found; later bytes belong to that record.
    Damaged,
}

/// The captures in `bytes`, one step each. A frame whose bytes fail its
/// digest is counted unreadable and the next frame read; a header that does
/// not decode ends the framing, so the rest is one unreadable record, however
/// the input is divided into ranges; at the end of an input that will not
/// grow, an incomplete last frame is counted unreadable. The captures before
/// any of these stay. An unframed file (an imported capture) is one JSON
/// object, optionally followed by whitespace; other bytes after it are one
/// unreadable record.
fn capture_steps(
    parser: &dyn DocumentParser,
    bytes: &[u8],
    base: u64,
    finished: bool,
    rest: Option<CaptureRest>,
) -> Result<(Vec<ParseStep>, Option<CaptureRest>), ParseError> {
    use polylogue_model::capture_log::{HEADER_LEN, Header, MAGIC};
    match rest {
        Some(CaptureRest::AfterCapture) => {
            let (spaces, damage) = after_capture(bytes)?;
            let mut read = empty_steps()?;
            read[0].consumed = spaces as u64;
            return Ok(match damage {
                Some(damage) if spaces == 0 => (vec![damage], Some(CaptureRest::Damaged)),
                Some(damage) => {
                    read.push(damage);
                    (read, Some(CaptureRest::Damaged))
                }
                None => (read, rest),
            });
        }
        Some(CaptureRest::Damaged) => {
            let mut read = empty_steps()?;
            read[0].consumed = bytes.len() as u64;
            return Ok((read, rest));
        }
        None => {}
    }
    let mut position = 0usize;
    // At the end of an input that will not grow, a capture still being
    // written never completes: it is one unreadable record.
    if base == 0 {
        if MAGIC.starts_with(bytes) && bytes.len() < MAGIC.len() {
            if finished && !bytes.is_empty() {
                let reason = "the capture log ends inside its first line";
                return Ok((vec![unreadable_capture(reason, 0, bytes.len())?], None));
            }
            return Ok((empty_steps()?, None));
        }
        if bytes.starts_with(MAGIC) {
            position = MAGIC.len();
        } else {
            return unframed_capture(parser, bytes, finished);
        }
    }
    let mut steps = Vec::new();
    let start_of = |steps: &Vec<ParseStep>, header_start: usize| {
        if base == 0 && steps.is_empty() {
            0
        } else {
            header_start as u64
        }
    };
    while bytes.len().saturating_sub(position) >= HEADER_LEN {
        let header_start = position;
        let header = match Header::decode(&bytes[position..position + HEADER_LEN]) {
            Ok(header) => header,
            Err(reason) => {
                let start = start_of(&steps, header_start);
                steps.push(unreadable_capture(&reason, start, bytes.len())?);
                return Ok((steps, Some(CaptureRest::Damaged)));
            }
        };
        position += HEADER_LEN;
        let end = usize::try_from(header.length)
            .ok()
            .and_then(|length| position.checked_add(length));
        let Some(end) = end.filter(|end| *end <= bytes.len()) else {
            position = header_start;
            break;
        };
        let start = start_of(&steps, header_start);
        if !header.verifies(&bytes[position..end]) {
            steps.push(unreadable_capture("capture digest mismatch", start, end)?);
            position = end;
            continue;
        }
        steps.push(run_capture(
            parser,
            &bytes[position..end],
            base + position as u64..base + end as u64,
            start..end as u64,
        )?);
        position = end;
    }
    if finished && position < bytes.len() {
        let start = start_of(&steps, position);
        steps.push(unreadable_capture(
            "the capture log ends inside a frame",
            start,
            bytes.len(),
        )?);
    }
    if steps.is_empty() {
        if finished && position == bytes.len() && position > 0 {
            // A log that will not grow and holds its first line alone is
            // read to its end: it holds no capture, and nothing follows.
            let mut read = empty_steps()?;
            read[0].start = base;
            read[0].consumed = position as u64;
            return Ok((read, None));
        }
        return Ok((empty_steps()?, None));
    }
    Ok((steps, None))
}

/// An unframed capture: the JSON object at the start of the input, read once
/// it is complete, then what follows it ([`after_capture`]). A start that is
/// no JSON object is read whole once the input will not grow.
fn unframed_capture(
    parser: &dyn DocumentParser,
    bytes: &[u8],
    finished: bool,
) -> Result<(Vec<ParseStep>, Option<CaptureRest>), ParseError> {
    let body = crate::document::after_byte_order_mark(bytes);
    let bom = bytes.len() - body.len();
    let object = body.iter().find(|b| !b.is_ascii_whitespace()) == Some(&b'{');
    let mut values =
        serde_json::Deserializer::from_slice(body).into_iter::<serde::de::IgnoredAny>();
    let end = match values.next() {
        Some(Ok(_)) if object => bom + values.byte_offset(),
        Some(Err(error)) if error.is_eof() => {
            if finished && !bytes.is_empty() {
                let reason = "the capture ends inside its JSON";
                return Ok((vec![unreadable_capture(reason, 0, bytes.len())?], None));
            }
            return Ok((empty_steps()?, None));
        }
        None => {
            if finished && !bytes.is_empty() {
                let reason = "the capture ends inside its JSON";
                return Ok((vec![unreadable_capture(reason, 0, bytes.len())?], None));
            }
            return Ok((empty_steps()?, None));
        }
        // Malformed, or a value that is no capture: the document reader
        // reports it, and the rest belongs to that record.
        _ => {
            if !object && !finished {
                return Ok((empty_steps()?, None));
            }
            let whole = 0..bytes.len() as u64;
            let step = run_capture(parser, bytes, whole.clone(), whole)?;
            return Ok((vec![step], Some(CaptureRest::Damaged)));
        }
    };
    let capture = 0..end as u64;
    let mut step = run_capture(parser, &bytes[..end], capture.clone(), capture)?;
    let (spaces, damage) = after_capture(&bytes[end..])?;
    step.consumed = (end + spaces) as u64;
    let mut steps = vec![step];
    if let Some(mut damage) = damage {
        damage.start += end as u64;
        damage.consumed += end as u64;
        steps.push(damage);
        return Ok((steps, Some(CaptureRest::Damaged)));
    }
    Ok((steps, Some(CaptureRest::AfterCapture)))
}

/// The bytes after an unframed capture: the whitespace that leads them,
/// which holds no record, and anything else as one unreadable record up to
/// the end of the input (later bytes belong to it).
fn after_capture(bytes: &[u8]) -> Result<(usize, Option<ParseStep>), ParseError> {
    match bytes.iter().position(|b| !b.is_ascii_whitespace()) {
        None => Ok((bytes.len(), None)),
        Some(at) => Ok((
            at,
            Some(unreadable_capture(
                "bytes follow the capture",
                at as u64,
                bytes.len(),
            )?),
        )),
    }
}

/// A step over capture-log bytes that hold no readable capture: one record,
/// counted unreadable with its reason, and no rows.
fn unreadable_capture(reason: &str, start: u64, end: usize) -> Result<ParseStep, ParseError> {
    Ok(ParseStep::unreadable(
        "capture",
        format!("invalid capture log: {reason}"),
        start..end as u64,
    )?)
}

fn empty_steps() -> Result<Vec<ParseStep>, ParseError> {
    Ok(vec![ParseStep::whole(
        Output::default(),
        RecordCounts::default(),
        0,
    )])
}

#[cfg(test)]
mod tests;
