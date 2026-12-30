//! Native records of coding sessions that run at a provider, retrieved by
//! another program: one file for each retrieval that brought something new,
//! as it was received, with a description beside it
//! ([`polylogue_model::cloud::Snapshot`], docs/capture.md, cloud sessions).
//!
//! `claude/SESSION_ID/NAME.jsonl` is a Claude Code transcript,
//! `codex/SESSION_ID/NAME.jsonl` a record that says in its `schema` what
//! format it is in, and `codex/SESSION_ID/NAME.md` a conversation the Codex
//! client exported. The description of each has its full name and `.json`. It
//! is written last and says whose record the file is, which an export does
//! not say itself. So a file is read once its description agrees with its
//! place and its bytes, and until then it waits where the coverage of the
//! directory shows it.
//!
//! What a file holds is read by the parser of its format. This module reads
//! the description and knows where each kind lies.

mod calls;
mod history;
mod markdown;
mod record;
mod submission;
mod transcript;

use crate::RecordOutcome;
use crate::document::Sink;
use crate::fields::{ExpectedType as T, Fields, KnownKinds, Rule};
use crate::parse::{DocumentParser, Output, Parse};
use crate::time::rfc3339;
use polylogue_model::cloud::{
    CLOUD_SNAPSHOT_EVENT, Extent, Provider, SNAPSHOT_SCHEMA_NAME, Snapshot,
};
use polylogue_model::{Event, Json, JsonExt as _, Session, SessionId, SessionKind, SourceTime};
use std::io::{ErrorKind, Read as _};
use std::path::{Path, PathBuf};

pub const ORIGIN: &str = "cloud-snapshot";
/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("cloud-snapshot", 1);

/// Where the retrieving program writes: a setting of Polylogue's own, by
/// default below its state directory.
pub const ROOT: crate::origin::Root = crate::origin::Root {
    env: Some("POLYLOGUE_CLOUD_SNAPSHOTS_DIR"),
    default: ".local/state/polylogue/cloud/snapshots",
};

/// Each kind of record, and its descriptions.
pub(crate) const LOCATIONS: &[&str] = &[
    "claude/*/*.jsonl",
    "claude/*/*.jsonl.json",
    "codex/*/*.jsonl",
    "codex/*/*.jsonl.json",
    "codex/*/*.md",
    "codex/*/*.md.json",
];

/// What follows a record's full name in the name of its description.
const DESCRIPTION: &str = ".json";

/// How a retrieved record is written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Format {
    /// A Claude Code transcript.
    Transcript,
    /// Lines or one object, which says itself what it is.
    Record,
    /// A conversation as the Codex client exports it.
    Export,
}

/// What the path of a file says it is.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Place {
    session: SessionId,
    format: Format,
    /// The record's file name, which tells it from the session's others.
    name: String,
    /// The file is the record's description.
    describes: bool,
}

impl Place {
    fn of(path: &Path) -> Option<Self> {
        let file = path.file_name()?.to_str()?;
        let (name, describes) = match file.strip_suffix(DESCRIPTION) {
            Some(name) => (name, true),
            None => (file, false),
        };
        let mut directories = path.ancestors().skip(1).map(|at| at.file_name()?.to_str());
        let session = directories.next()??;
        let provider = Provider::from_name(directories.next()??)?;
        let format = match (provider, Path::new(name).extension()?.to_str()?) {
            (Provider::Claude, "jsonl") => Format::Transcript,
            (Provider::Codex, "jsonl") => Format::Record,
            (Provider::Codex, "md") => Format::Export,
            _ => return None,
        };
        Some(Self {
            session: provider.session(session)?,
            format,
            name: name.to_owned(),
            describes,
        })
    }
}

/// The other half of a record and its description, whichever arrives last.
pub(crate) fn described(path: &Path) -> Option<PathBuf> {
    let place = Place::of(path)?;
    Some(if place.describes {
        path.with_file_name(place.name)
    } else {
        path.with_file_name(format!("{}{DESCRIPTION}", place.name))
    })
}

/// Why the record or the description at `path` is not read, or `None` when
/// both are there and agree.
pub(crate) fn withheld(path: &Path) -> std::io::Result<Option<&'static str>> {
    let Some(place) = Place::of(path) else {
        return Ok(Some("its directory names no session of the provider"));
    };
    let record = path.with_file_name(&place.name);
    let description = path.with_file_name(format!("{}{DESCRIPTION}", place.name));
    let description = match std::fs::read(description) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == ErrorKind::NotFound => {
            return Ok(Some("its description has not arrived"));
        }
        Err(error) => return Err(error),
    };
    let Ok(description) = serde_json::from_slice::<Json>(&description) else {
        return Ok(Some("its description is not JSON"));
    };
    let described = match Snapshot::read(&description) {
        Ok(described) => described,
        Err(_) if of_another_version(&description) => {
            return Ok(Some("its description is in a version not read here"));
        }
        Err(_) => return Ok(Some("its description lacks a required field")),
    };
    if described.session != place.session {
        return Ok(Some("its description names another session"));
    }
    let mut file = match std::fs::File::open(record) {
        Ok(file) => file,
        Err(error) if error.kind() == ErrorKind::NotFound => {
            return Ok(Some("the file it describes is not there"));
        }
        Err(error) => return Err(error),
    };
    Ok((digest(&mut file)? != described.digest)
        .then_some("its bytes are not those its description names"))
}

fn of_another_version(description: &Json) -> bool {
    description.str("schema").is_some_and(|schema| {
        schema.starts_with(SNAPSHOT_SCHEMA_NAME)
            && schema != polylogue_model::cloud::SNAPSHOT_SCHEMA
    })
}

fn digest(file: &mut std::fs::File) -> std::io::Result<[u8; 32]> {
    use sha2::Digest as _;
    let mut hash = sha2::Sha256::new();
    let mut buffer = vec![0; 64 << 10];
    loop {
        match file.read(&mut buffer)? {
            0 => return Ok(hash.finalize().into()),
            read => hash.update(&buffer[..read]),
        }
    }
}

pub fn open(path: &Path) -> Option<Parse> {
    let place = Place::of(path)?;
    if place.describes {
        return Some(Parse::Document(Box::new(Description(place))));
    }
    Some(match place.format {
        Format::Transcript => Parse::Lines(Box::new(transcript::Transcript::new(place))),
        Format::Record | Format::Export => Parse::Export(Box::new(record::Record::new(place))),
    })
}

/// Everything a description says is kept in its event. The declaration says
/// which fields are known, so that one added to the format shows.
static DESCRIBED: Fields = Fields::new(
    CLOUD_SNAPSHOT_EVENT,
    &[
        ("schema", Rule::Read(T::String)),
        ("provider", Rule::Read(T::String)),
        ("session_id", Rule::Read(T::String)),
        ("retrieved_at", Rule::Read(T::String)),
        ("digest", Rule::Read(T::String)),
        ("client", Rule::Read(T::Object)),
        ("client.name", Rule::Read(T::String)),
        ("client.version", Rule::Read(T::String)),
        ("method", Rule::Read(T::String)),
        ("completeness", Rule::Read(T::Object)),
        ("completeness.start", Rule::Read(T::String)),
        ("completeness.middle", Rule::Read(T::String)),
        ("completeness.end", Rule::Read(T::String)),
        ("evidence", Rule::Read(T::String)),
        ("running", Rule::Read(T::Boolean)),
        ("disconnected", Rule::Read(T::Boolean)),
        ("turn_id", Rule::Read(T::String)),
        ("base_digest", Rule::Read(T::String)),
    ],
)
.shape(
    &[],
    &[
        KnownKinds {
            path: "completeness.start",
            values: Extent::NAMES,
        },
        KnownKinds {
            path: "completeness.middle",
            values: Extent::NAMES,
        },
        KnownKinds {
            path: "completeness.end",
            values: Extent::NAMES,
        },
    ],
);

struct Description(Place);

impl DocumentParser for Description {
    fn document(&self, bytes: &[u8], sink: &mut Sink<'_>) {
        let outcome = self.read(bytes, sink);
        sink.records.record(CLOUD_SNAPSHOT_EVENT, &outcome);
    }
}

impl Description {
    fn read(&self, bytes: &[u8], sink: &mut Sink<'_>) -> RecordOutcome {
        let description: Json = match serde_json::from_slice(bytes) {
            Ok(description) => description,
            Err(error) => return RecordOutcome::unreadable(error.to_string()),
        };
        if of_another_version(&description) {
            return RecordOutcome::skipped("a version of the description this build does not read");
        }
        sink.records
            .fields(CLOUD_SNAPSHOT_EVENT, &description, &DESCRIBED);
        let snapshot = match Snapshot::read(&description) {
            Ok(snapshot) => snapshot,
            Err(reason) => return RecordOutcome::unreadable(reason),
        };
        let Place { session, name, .. } = &self.0;
        if snapshot.session != *session {
            return RecordOutcome::unreadable("the description names another session");
        }
        declare(session, sink.out);
        sink.push_event(Event::new(
            Some(session.clone()),
            CLOUD_SNAPSHOT_EVENT,
            description
                .get("retrieved_at")
                .and_then(rfc3339)
                .map(SourceTime::captured),
            Snapshot::event_data(name, &description),
        ));
        RecordOutcome::Used
    }
}

/// States the session a record and its description are about.
fn declare(session: &SessionId, out: &mut Output) {
    let mut declared = Session::new(session.clone(), SessionKind::Main);
    declared.set_time(polylogue_model::cloud::created(session));
    out.sessions.push(declared);
}

#[cfg(test)]
mod tests;
