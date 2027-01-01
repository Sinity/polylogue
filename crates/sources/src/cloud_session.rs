//! Exchange files of coding sessions that run at a provider: one JSON line
//! for each session and store, which holds everything the program that
//! launched, adopted or followed the session knew when it wrote the line
//! ([`polylogue_model::cloud`]).
//!
//! A line becomes one event that keeps it as written, and all it says beyond
//! which session it is about is read from there. Which line of a store
//! stands, and what several stores say together, does not depend on the file:
//! it can be rewritten, joined to another or imported again. Nothing here
//! makes a message: what was asked and answered is in the transcript, when
//! there is one.

use crate::fields::{ExpectedType as T, Fields, KnownKinds, Rule};
use crate::lines::Record;
use crate::parse::{Output, Parse, Parser};
use crate::time::rfc3339;
use crate::{RecordOutcome, Records};
use polylogue_model::cloud::{CLOUD_SESSION_EVENT, Line, SCHEMA, SCHEMA_NAME, Turn};
use polylogue_model::{
    Event, Json, JsonExt, Link, LinkKind, ReferenceReason, Session, SessionKind, SourceTime,
};
use std::io::BufRead;
use std::path::Path;

pub const ORIGIN: &str = "cloud-session";
/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("cloud-session", 2);

/// Where the launching program writes: a setting of Polylogue's own, by
/// default below its state directory.
pub const ROOT: crate::origin::Root = crate::origin::Root {
    env: Some("POLYLOGUE_CLOUD_SESSIONS_DIR"),
    default: ".local/state/polylogue/cloud/sessions",
};
/// The program names its files `PROVIDER/SESSION_ID/STORE.jsonl`. Each line
/// says what it is about, so nothing is read from a name.
pub(crate) const LOCATIONS: &[&str] = &["**/*.jsonl"];

/// The first JSON object decides, in any version of the schema: a file in one
/// this build does not read is kept for one that does.
pub fn recognize_lines(_path: &Path, input: &mut dyn BufRead) -> std::io::Result<bool> {
    const BROKEN: usize = 64;
    let mut line = Vec::new();
    for _ in 0..BROKEN {
        line.clear();
        if input.read_until(b'\n', &mut line)? == 0 {
            return Ok(false);
        }
        if let Ok(value @ Json::Object(_)) = serde_json::from_slice::<Json>(&line) {
            return Ok(value
                .str("schema")
                .is_some_and(|schema| schema.starts_with(SCHEMA_NAME)));
        }
    }
    Ok(false)
}

pub fn open(_path: &Path) -> Option<Parse> {
    Some(Parse::Lines(Box::new(CloudSessions)))
}

/// Every field is kept in the event. The declaration says which are known,
/// so that one added to the format shows.
static LINE: Fields = Fields::new(
    CLOUD_SESSION_EVENT,
    &[
        ("schema", Rule::Read(T::String)),
        ("provider", Rule::Read(T::String)),
        ("session_id", Rule::Read(T::String)),
        ("store", Rule::Read(T::String)),
        ("revision", Rule::Read(T::Number)),
        ("as_of", Rule::Read(T::String)),
        ("origin", Rule::Read(T::String)),
        ("created", Rule::Read(T::Object)),
        ("created.at", Rule::Read(T::String)),
        ("created.source", Rule::Read(T::String)),
        ("project", Rule::Read(T::String)),
        ("repository", Rule::Read(T::String)),
        ("base", Rule::Read(T::Object)),
        ("base.branch", Rule::Read(T::String)),
        ("base.commit", Rule::Read(T::String)),
        ("turns", Rule::Read(T::Array)),
        ("turns[].id", Rule::Read(T::String)),
        ("turns[].kind", Rule::Read(T::String)),
        ("turns[].submission", Rule::Read(T::String)),
        ("turns[].outcome", Rule::Read(T::String)),
        ("turns[].times", Rule::Read(T::Object)),
        ("turns[].times.requested", Rule::Read(T::Object)),
        ("turns[].times.requested.at", Rule::Read(T::String)),
        ("turns[].times.requested.source", Rule::Read(T::String)),
        ("turns[].times.accepted", Rule::Read(T::Object)),
        ("turns[].times.accepted.at", Rule::Read(T::String)),
        ("turns[].times.accepted.source", Rule::Read(T::String)),
        ("turns[].times.started", Rule::Read(T::Object)),
        ("turns[].times.started.at", Rule::Read(T::String)),
        ("turns[].times.started.source", Rule::Read(T::String)),
        ("turns[].times.ended", Rule::Read(T::Object)),
        ("turns[].times.ended.at", Rule::Read(T::String)),
        ("turns[].times.ended.source", Rule::Read(T::String)),
        ("turns[].model", Rule::Read(T::Object)),
        ("turns[].model.requested", Rule::Read(T::String)),
        ("turns[].model.observed", Rule::Read(T::String)),
        ("turns[].effort", Rule::Read(T::Object)),
        ("turns[].effort.requested", Rule::Read(T::String)),
        ("turns[].effort.observed", Rule::Read(T::String)),
        ("turns[].launched_by", Rule::Read(T::Object)),
        ("turns[].launched_by.harness", Rule::Read(T::String)),
        ("turns[].launched_by.session_id", Rule::Read(T::String)),
        ("turns[].provider_ref", Rule::Read(T::Object)),
        ("turns[].provider_ref.kind", Rule::Read(T::String)),
        ("turns[].provider_ref.id", Rule::Read(T::String)),
        ("turns[].usage", Rule::Read(T::Object)),
        ("turns[].usage.scope", Rule::Read(T::String)),
        ("turns[].usage.counters", Rule::Read(T::Object)),
        ("turns[].usage.counters.*", Rule::Read(T::Number)),
        ("turns[].usage.included_in", Rule::Read(T::Object)),
        ("turns[].usage.included_in.*", Rule::Read(T::String)),
        ("turns[].usage.reported_by", Rule::Read(T::String)),
        ("turns[].amounts", Rule::Read(T::Array)),
        ("turns[].amounts[].kind", Rule::Read(T::String)),
        ("turns[].amounts[].value", Rule::Read(T::String)),
        ("turns[].amounts[].unit", Rule::Read(T::String)),
        ("turns[].amounts[].reported_by", Rule::Read(T::String)),
        ("turns[].gaps", Rule::Read(T::Object)),
        ("turns[].gaps.*", Rule::Read(T::String)),
        ("activity", Rule::Read(T::Object)),
        ("activity.state", Rule::Read(T::String)),
        ("activity.reason", Rule::Read(T::String)),
        ("activity.observed", Rule::Read(T::Object)),
        ("activity.observed.at", Rule::Read(T::String)),
        ("activity.observed.source", Rule::Read(T::String)),
        ("activity.source", Rule::Read(T::String)),
        ("deliveries", Rule::Read(T::Array)),
        ("deliveries[].branch", Rule::Read(T::String)),
        ("deliveries[].claimed_by", Rule::Read(T::String)),
        ("deliveries[].before", Rule::Read(T::String)),
        ("deliveries[].head", Rule::Read(T::String)),
        ("deliveries[].changed", Rule::Read(T::Boolean)),
        ("deliveries[].observed", Rule::Read(T::Object)),
        ("deliveries[].observed.at", Rule::Read(T::String)),
        ("deliveries[].observed.source", Rule::Read(T::String)),
        ("deliveries[].last_change", Rule::Read(T::Object)),
        ("deliveries[].last_change.head", Rule::Read(T::String)),
        ("deliveries[].last_change.observed", Rule::Read(T::Object)),
        (
            "deliveries[].last_change.observed.at",
            Rule::Read(T::String),
        ),
        (
            "deliveries[].last_change.observed.source",
            Rule::Read(T::String),
        ),
        ("deliveries[].pull_request", Rule::Read(T::Object)),
        ("deliveries[].pull_request.number", Rule::Read(T::Number)),
        ("deliveries[].pull_request.state", Rule::Read(T::String)),
        ("deliveries[].checks", Rule::Read(T::Object)),
        ("deliveries[].checks.commit", Rule::Read(T::String)),
        ("deliveries[].checks.state", Rule::Read(T::String)),
        ("deliveries[].checks.observed", Rule::Read(T::Object)),
        ("deliveries[].checks.observed.at", Rule::Read(T::String)),
        ("deliveries[].checks.observed.source", Rule::Read(T::String)),
        ("gaps", Rule::Read(T::Object)),
        ("gaps.*", Rule::Read(T::String)),
    ],
)
.shape(
    &[
        "gaps",
        "turns[].gaps",
        "turns[].usage.counters",
        "turns[].usage.included_in",
    ],
    &[
        KnownKinds {
            path: "origin",
            values: &["launched", "adopted"],
        },
        KnownKinds {
            path: "turns[].kind",
            values: &["task", "follow_up"],
        },
        KnownKinds {
            path: "turns[].submission",
            values: &["accepted", "uncertain"],
        },
        KnownKinds {
            path: "turns[].outcome",
            values: &["completed", "failed"],
        },
        KnownKinds {
            path: "turns[].usage.scope",
            values: polylogue_model::cloud::Scope::NAMES,
        },
        KnownKinds {
            path: "turns[].amounts[].kind",
            values: &["billed", "allowance", "estimate"],
        },
        KnownKinds {
            path: "deliveries[].pull_request.state",
            values: &["open", "closed", "merged"],
        },
        KnownKinds {
            path: "deliveries[].checks.state",
            values: &["passing", "failing", "pending", "none"],
        },
    ],
);

struct CloudSessions;

impl Parser for CloudSessions {
    type ParserState = ();

    fn kind(&self, _: &Json) -> String {
        CLOUD_SESSION_EVENT.into()
    }

    fn parse_record(
        &self,
        _: &mut (),
        record: Record<'_>,
        value: &Json,
        out: &mut Output,
        records: &mut Records,
    ) -> RecordOutcome {
        match value.str("schema") {
            Some(SCHEMA) => {}
            Some(other) if other.starts_with(SCHEMA_NAME) => {
                return RecordOutcome::skipped(
                    "a version of the exchange format this build does not read",
                );
            }
            _ => return RecordOutcome::skipped("a line of another format"),
        }
        records.fields(CLOUD_SESSION_EVENT, value, &LINE);
        let line = match Line::read(value) {
            Ok(line) => line,
            Err(reason) => return RecordOutcome::unreadable(reason),
        };
        // The thread ID has the same creation clock in every receipt and
        // snapshot. An exchange dump's as_of only dates the observation.
        let mut session = Session::new(line.session.clone(), SessionKind::Main);
        session.set_time(polylogue_model::cloud::created(&line.session));
        out.sessions.push(session);
        out.links
            .extend(line.turns.iter().filter_map(|turn| launched(&line, turn)));
        let as_of = value.get("as_of").and_then(rfc3339);
        out.push_event(Event {
            range: Some(record.range()),
            ..Event::new(
                Some(line.session),
                CLOUD_SESSION_EVENT,
                as_of.map(SourceTime::captured),
                value.clone(),
            )
        });
        RecordOutcome::Used
    }
}

/// The link from the local agent session that submitted a turn: it started
/// the session with its task, and sent it a later message.
fn launched(line: &Line, turn: &Turn) -> Option<Link> {
    let by = turn.launched_by.as_ref()?.session()?;
    if by == line.session {
        return None;
    }
    let (kind, reason) = match turn.kind.as_deref()? {
        "task" => (LinkKind::Spawn, None),
        "follow_up" => (LinkKind::Reference, Some(ReferenceReason::Send)),
        _ => return None,
    };
    Some(Link {
        reason,
        ..Link::new(kind, by, line.session.clone(), "turns[].launched_by")
    })
}

#[cfg(test)]
mod tests;
