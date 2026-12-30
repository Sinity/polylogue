//! A retrieved record that says in a `schema` key what format it is in.
//!
//! A format this build does not know is no fault of the session or of the
//! file: its bytes are stored, and the session says what is there and that
//! it is not read.

use super::calls::{self, Calls};
use super::history::{self, History};
use super::{Format, Place, submission};
use crate::document::Sink;
use crate::export::{
    ExportParser, ExportState, Input, ItemSink, ScanError, ScanStats, first_field,
    scan_nested_unique,
};
use crate::parse::{Output, ParseStep};
use crate::{RecordOutcome, Records};
use polylogue_model::cloud::{CLOUD_RECORD_EVENT, Provider, RecordFile};
use polylogue_model::{Event, IdKind, Json, JsonExt as _, MessageId, SessionId};

pub(super) const RECORD: &str = "retrieved record";

pub(super) struct Record {
    place: Place,
    /// What the file turned out to be. Its scan finds the format.
    file: RecordFile,
    /// What it says beside its entries.
    wrapper: Json,
    body: Body,
}

enum Body {
    /// Nothing of the file is read ([`RecordFile::unread`]).
    Unread,
    History(History),
    Stream(history::stream::Stream),
    Markdown(Box<super::markdown::Markdown>),
    Calls(Calls),
    /// The wrapper is all of it.
    Submission,
}

impl Record {
    pub(super) fn new(place: Place) -> Self {
        Self {
            file: RecordFile {
                name: place.name.clone(),
                ..RecordFile::default()
            },
            place,
            wrapper: Json::Null,
            body: Body::Unread,
        }
    }

    /// Reads nothing of the file, for the reason `why`.
    fn leave(&mut self, why: String) {
        self.file.unread = Some(why);
        self.body = Body::Unread;
    }
}

impl ExportParser for Record {
    fn scan(
        &mut self,
        _input: &str,
        reader: &mut dyn Input,
        items: &mut dyn ItemSink,
    ) -> Result<ScanStats, ScanError> {
        *self = Self::new(self.place.clone());
        if self.place.format == Format::Export {
            let stats = super::markdown::scan(reader, items)?;
            if stats.elements == 0 {
                self.leave("no Codex conversation sections".to_owned());
            } else {
                self.body = Body::Markdown(Box::default());
            }
            return Ok(stats);
        }
        if self.place.format != Format::Record {
            self.leave("a kind of record this build does not read".to_owned());
            return pass_over(reader);
        }
        self.file.schema = first_field(reader, "schema")?
            .as_ref()
            .and_then(Json::as_str)
            .map(str::to_owned);
        let session = self.place.session.clone();
        if self.file.schema.is_none()
            && first_field(reader, "type")?.as_ref().and_then(Json::as_str)
                == Some("thread.started")
        {
            return match history::stream::Stream::scan(reader, items, &session)? {
                Ok(stats) => {
                    self.body = Body::Stream(Default::default());
                    Ok(stats)
                }
                Err(reason) => {
                    self.leave(reason.to_owned());
                    pass_over(reader)
                }
            };
        }
        let stats = match self.file.schema.as_deref() {
            Some(history::SCHEMA) => {
                let (wrapper, history, stats) = History::scan(session.clone(), reader, items)?;
                (self.wrapper, self.body) = (wrapper, Body::History(history));
                stats
            }
            Some(calls::SCHEMA) => {
                let (wrapper, calls, stats) = Calls::scan(session.clone(), reader, items)?;
                (self.wrapper, self.body) = (wrapper, Body::Calls(calls));
                stats
            }
            Some(submission::SCHEMA) => {
                let (wrapper, stats) = scan_nested_unique(reader, &[], |_, _| Ok(()))?;
                (self.wrapper, self.body) = (wrapper, Body::Submission);
                stats
            }
            schema => {
                self.leave(match schema {
                    Some(_) => "a format this build does not read".to_owned(),
                    None => "it names no format".to_owned(),
                });
                return pass_over(reader);
            }
        };
        self.file.version = self.wrapper.text("version").map(str::to_owned);
        if let Some(why) = misplaced(&self.wrapper, &session) {
            self.leave(why);
        }
        Ok(stats)
    }

    fn begin(&mut self, length: u64, _first: Option<&[u8]>) -> Result<Option<ParseStep>, String> {
        let mut output = Output::default();
        let mut records = Records::default();
        let mut sink = Sink::new(&mut output, &mut records, 0..length);
        let session = &self.place.session;
        super::declare(session, sink.out);
        match &mut self.body {
            Body::Unread | Body::Markdown(_) | Body::Stream(_) => {}
            Body::History(history) => {
                sink.records
                    .fields(RECORD, &self.wrapper, &history::WRAPPER);
                self.file.open_turns = history.begin(&mut sink);
            }
            Body::Calls(_) => sink.records.fields(RECORD, &self.wrapper, &calls::WRAPPER),
            Body::Submission => {
                let outcome = submission::read(session, &self.wrapper, &mut sink)?;
                sink.records.record(submission::SUBMISSION, &outcome);
            }
        }
        sink.push_event(Event::new(
            Some(session.clone()),
            CLOUD_RECORD_EVENT,
            None,
            serde_json::to_value(&self.file).map_err(|error| error.to_string())?,
        ));
        sink.records.record(
            RECORD,
            &match &self.file.unread {
                Some(why) => RecordOutcome::skipped(why.as_str()),
                None => RecordOutcome::Used,
            },
        );
        ParseStep::begin(output, records, length)
    }

    fn item(
        &mut self,
        bytes: &[u8],
        sink: &mut Sink<'_>,
        state: &mut dyn ExportState,
    ) -> Result<(), String> {
        match &mut self.body {
            Body::Stream(stream) => stream.item(&self.place.session, &self.place.name, bytes, sink),
            Body::Markdown(export) => export.section(&self.place.session, bytes, sink),
            Body::History(history) => history.entry(bytes, sink, state),
            Body::Calls(calls) => calls.call(bytes, sink, state),
            Body::Unread | Body::Submission => {
                sink.records.record(
                    "entry of a retrieved record",
                    &RecordOutcome::skipped("the record is not read"),
                );
                Ok(())
            }
        }
    }
}

/// The whole input is taken, and no entry of it.
fn pass_over(reader: &mut dyn Input) -> Result<ScanStats, ScanError> {
    std::io::copy(reader, &mut std::io::sink())
        .map_err(|error| ScanError::Input(serde_json::Error::io(error)))?;
    Ok(ScanStats::default())
}

/// Why nothing is read of a record that says itself whose it is, when that
/// is not `session`. Its description says it is, so neither of the two
/// sessions takes it.
pub(super) fn misplaced(record: &Json, session: &SessionId) -> Option<String> {
    let provider = record.str("provider").and_then(Provider::from_name);
    match provider.and_then(|provider| provider.session(record.str("session_id")?)) {
        Some(own) if own == *session => None,
        Some(other) => Some(format!("it says it is a record of {other}")),
        None => Some("it names no session of the provider".to_owned()),
    }
}

/// The ID of what a record of `session` holds under `name`.
pub(super) fn scoped(session: &SessionId, name: &str) -> Result<MessageId, String> {
    let prefix = IdKind::Scoped
        .session_prefix(session.native().as_str())
        .expect("a scoped ID has a session prefix");
    crate::document::message_id(session.origin().as_str(), &format!("{prefix}{name}"))
        .ok_or_else(|| "a session without an ID".to_owned())
}

/// How many entries before this one had the same `name` in the file.
pub(super) fn earlier(state: &mut dyn ExportState, name: &str) -> Result<u64, String> {
    let earlier = match state.metadata(name)? {
        Some(count) => std::str::from_utf8(&count)
            .ok()
            .and_then(|count| count.parse().ok())
            .ok_or("an unreadable count of equal entries")?,
        None => 0,
    };
    state.remember_metadata(name, (earlier + 1).to_string().as_bytes())?;
    Ok(earlier)
}
