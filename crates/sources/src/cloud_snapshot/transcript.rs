//! A Claude Code transcript that another program retrieved of a session.
//!
//! Claude Code's own parser reads it. This module says whose the file is and
//! what in it was not said in the session: a program retrieves a transcript
//! with a client of its own, which writes its settings and notices beside
//! the records it copied ([`cloud_copy`]). They make no session as long as
//! that client had no turn. Once it had one, its records are a local
//! session's, as they are in the client's own directory.
//!
//! Records that the harness wrote where the session ran are the session's
//! without a mark.
//!
//! [`submission`]s lie in the same directories, since the name of a file
//! tells only which session it is about.

use super::record::misplaced;
use super::{Place, submission};
use crate::claude_code::{self, ClaudeCode, ParserState, cloud_copy};
use crate::document::Sink;
use crate::lines::Record;
use crate::parse::{Output, Parser};
use crate::{RecordOutcome, Records};
use polylogue_model::cloud::{CLOUD_RECORD_EVENT, RecordFile};
use polylogue_model::{Event, Json, JsonExt as _};
use serde::{Deserialize, Serialize};

pub(super) struct Transcript {
    place: Place,
    claude: ClaudeCode,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(super) struct State {
    #[serde(default)]
    claude: ParserState,
    /// What the file is has been stated.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    stated: bool,
    /// The client has had a turn of its own.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    continued: bool,
    /// The session's own name where it ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    remote: Option<String>,
}

impl Transcript {
    pub(super) fn new(place: Place) -> Self {
        let file = claude_code::File::Retrieved {
            session: place.session.clone(),
        };
        Self {
            place,
            claude: ClaudeCode { file },
        }
    }

    /// States the session and what the file is, which its first record
    /// shows.
    fn state(&self, first: &Json, end: u64, out: &mut Output) {
        super::declare(&self.place.session, out);
        let schema = schema(first);
        let file = RecordFile {
            name: self.place.name.clone(),
            schema: schema.map(str::to_owned),
            unread: schema.and_then(|schema| match schema {
                submission::SCHEMA => misplaced(first, &self.place.session),
                _ => Some("a format this build does not read".to_owned()),
            }),
            ..RecordFile::default()
        };
        let mut event = Event::new(
            Some(self.place.session.clone()),
            CLOUD_RECORD_EVENT,
            None,
            serde_json::to_value(&file).expect("what a file is, is JSON"),
        );
        event.range = Some((0, end));
        out.events.push(event.into());
    }

    /// A record that says in a `schema` what it is. A transcript's records
    /// have a type instead.
    fn described(
        &self,
        schema: &str,
        record: Record<'_>,
        v: &Json,
        out: &mut Output,
        records: &mut Records,
    ) -> RecordOutcome {
        if schema != submission::SCHEMA {
            return RecordOutcome::skipped("a format this build does not read");
        }
        if misplaced(v, &self.place.session).is_some() {
            return RecordOutcome::skipped("it says it is about another session");
        }
        let (start, end) = record.range();
        let mut sink = Sink::new(out, records, start..end);
        submission::read(&self.place.session, v, &mut sink)
            .unwrap_or_else(RecordOutcome::unreadable)
    }
}

fn schema(v: &Json) -> Option<&str> {
    v.text("schema").filter(|_| v.get("type").is_none())
}

/// Whether the client had a turn of its own with this record: a prompt, or
/// an answer of the model.
fn is_turn(v: &Json) -> bool {
    cloud_copy::is_prompt(v)
        || v.str("type") == Some("assistant")
            && v.pointer("/message/model").and_then(Json::as_str) != Some("<synthetic>")
}

impl Parser for Transcript {
    type ParserState = State;

    fn kind(&self, v: &Json) -> String {
        match schema(v) {
            Some(submission::SCHEMA) => submission::SUBMISSION.to_owned(),
            Some(_) => super::record::RECORD.to_owned(),
            None => self.claude.kind(v),
        }
    }

    fn parse_record(
        &self,
        state: &mut State,
        record: Record<'_>,
        v: &Json,
        out: &mut Output,
        records: &mut Records,
    ) -> RecordOutcome {
        if !std::mem::replace(&mut state.stated, true) {
            self.state(v, record.range().1, out);
        }
        if let Some(schema) = schema(v) {
            return self.described(schema, record, v, out, records);
        }
        // Teleport can stamp an entire copy with a local branch even
        // though it kept the remote UUIDs. That branch did not send or
        // receive a turn. A fork that actually renamed the record still
        // needs the normal Claude copy mapping.
        if cloud_copy::is_marked(v)
            && let Some(id) = v.text("uuid")
            && v.pointer("/forkedFrom/messageUuid").and_then(Json::as_str) == Some(id)
        {
            let mut copied = v.clone();
            copied
                .as_object_mut()
                .expect("a record with a UUID")
                .remove("forkedFrom");
            return self
                .claude
                .parse_record(&mut state.claude, record, &copied, out, records);
        }
        if !cloud_copy::is_marked(v) {
            if cloud_copy::ran_remotely(v) {
                state.continued = true;
                let own = v
                    .text("sessionId")
                    .filter(|own| state.remote.as_deref() != Some(own));
                if let Some(own) = own {
                    cloud_copy::claim(own, self.place.session.clone(), out);
                    state.remote = Some(own.to_owned());
                }
            }
            state.continued |= is_turn(v);
            if !state.continued {
                // A later turn can follow it, through its parents.
                claude_code::alias_row(record, v, out);
                return RecordOutcome::skipped(
                    "the client that retrieved the file wrote it of itself",
                );
            }
        }
        self.claude
            .parse_record(&mut state.claude, record, v, out, records)
    }

    fn flush(&self, state: &mut State, out: &mut Output, finished: bool) {
        self.claude.flush(&mut state.claude, out, finished);
    }
}

#[cfg(test)]
mod tests;
