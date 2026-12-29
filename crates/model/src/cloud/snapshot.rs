//! What stands beside a native record of a cloud session that another
//! program retrieved: which session it is, when and how it was retrieved,
//! the digest of its bytes, and what is known to be missing from it.
//!
//! A record is evidence of the moment it was retrieved. A later one can hold
//! more, or less, and none replaces another.

use super::Provider;
use crate::{Json, JsonExt as _, SessionId, Timestamp};
use serde::{Deserialize, Serialize};

/// The schema [`Snapshot`] reads.
pub const SNAPSHOT_SCHEMA: &str = "hosted-snapshot/1";
/// How the name of every version of the schema starts.
pub const SNAPSHOT_SCHEMA_NAME: &str = "hosted-snapshot/";
/// The event kind that holds one description as written.
pub const CLOUD_SNAPSHOT_EVENT: &str = "cloud_snapshot";
/// The event kind that holds one [`RecordFile`].
pub const CLOUD_RECORD_EVENT: &str = "cloud_record";

stored_names! {
    /// What is known of one end, or of the middle, of a retrieved record.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum Extent {
        /// Everything the session holds there is in the record.
        Complete => "complete",
        /// The session holds something there that the record does not.
        Missing => "missing",
        /// Nobody could tell.
        #[default]
        Unknown => "unknown",
    }
}

/// Where a retrieved record is known to be complete.
#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Serialize,
    Deserialize,
    schemars::JsonSchema,
)]
pub struct Completeness {
    pub start: Extent,
    pub middle: Extent,
    pub end: Extent,
}

impl Completeness {
    /// What is known of the record, in words: `completeness unknown`,
    /// `complete`, or each part by what is known of it (`start missing,
    /// middle and end unknown`).
    pub fn describe(self) -> String {
        let parts = [
            ("start", self.start),
            ("middle", self.middle),
            ("end", self.end),
        ];
        let known = |extent| {
            let parts: Vec<&str> = parts
                .iter()
                .filter(|(_, of)| *of == extent)
                .map(|(part, _)| *part)
                .collect();
            let (last, others) = parts.split_last()?;
            let parts = match others {
                [] => (*last).to_owned(),
                others => format!("{} and {last}", others.join(", ")),
            };
            Some(format!("{parts} {}", extent.as_str()))
        };
        if self.start == self.middle && self.middle == self.end {
            match self.end {
                Extent::Complete => return "complete".to_owned(),
                Extent::Unknown => return "completeness unknown".to_owned(),
                Extent::Missing => {}
            }
        }
        [Extent::Missing, Extent::Complete, Extent::Unknown]
            .into_iter()
            .filter_map(known)
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// One description, read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Snapshot {
    pub provider: Provider,
    pub session: SessionId,
    pub retrieved_at: Timestamp,
    /// The SHA-256 of the record's bytes.
    pub digest: [u8; 32],
    pub completeness: Completeness,
    /// What the statement of completeness rests on, in the writer's words.
    pub evidence: Option<String>,
    /// How the record was retrieved, in the writer's words.
    pub method: Option<String>,
    /// The provider's client, with its version, that supplied the record.
    pub client: Option<String>,
    /// Whether the session was still working then, so that the record can
    /// stop inside a turn.
    pub running: Option<bool>,
    /// The client lost its connection during the retrieval. That alone does
    /// not say that the end is missing.
    pub disconnected: Option<bool>,
    /// The turn a stream of items records, by the ID it has in
    /// `hosted-session/1` ([`super::Turn::id`]).
    pub turn: Option<String>,
    /// The digest of the one record this one was made from, whose entries
    /// it refers to by their place.
    pub base_digest: Option<[u8; 32]>,
}

impl Snapshot {
    /// The data of the event that keeps `description`, which stands beside
    /// the record in the file `name`. The name tells the records of one
    /// session apart, and every row read from one carries it.
    pub fn event_data(name: &str, description: &Json) -> Json {
        serde_json::json!({ "name": name, "description": description })
    }

    /// The name of the record and its description, from an event's data.
    pub fn of_event(data: &Json) -> Option<(&str, Self)> {
        let read = Self::read(data.get("description")?).ok()?;
        Some((data.text("name")?, read))
    }

    /// Reads a description of [`SNAPSHOT_SCHEMA`]. Without a session, a time
    /// and a digest it describes nothing; anything else it lacks, or states
    /// in another form, is unknown.
    pub fn read(description: &Json) -> Result<Self, &'static str> {
        if description.str("schema") != Some(SNAPSHOT_SCHEMA) {
            return Err("a description in a version this build does not read");
        }
        let provider = description
            .str("provider")
            .and_then(Provider::from_name)
            .ok_or("an unknown provider")?;
        let session = description
            .str("session_id")
            .and_then(|id| provider.session(id))
            .ok_or("a session ID that is not one of the provider's")?;
        let retrieved_at = description
            .str("retrieved_at")
            .and_then(Timestamp::parse_rfc3339)
            .ok_or("no time of retrieval")?;
        let digest = description
            .str("digest")
            .and_then(sha256)
            .ok_or("no SHA-256 digest")?;
        let text = |key: &str| description.text(key).map(str::to_owned);
        let extent = |part: &str| {
            description
                .get("completeness")
                .and_then(|completeness| completeness.str(part))
                .and_then(Extent::from_name)
                .unwrap_or_default()
        };
        let client = description.get("client").and_then(|client| {
            let name = client.text("name")?;
            Some(match client.text("version") {
                Some(version) => format!("{name} {version}"),
                None => name.to_owned(),
            })
        });
        Ok(Self {
            provider,
            session,
            retrieved_at,
            digest,
            completeness: Completeness {
                start: extent("start"),
                middle: extent("middle"),
                end: extent("end"),
            },
            evidence: text("evidence"),
            method: text("method"),
            client,
            running: description.bool("running"),
            disconnected: description.bool("disconnected"),
            turn: text("turn_id"),
            base_digest: description.str("base_digest").and_then(sha256),
        })
    }
}

/// What the file of a retrieved record turned out to hold. Its rows say what
/// was in it; this says what they cannot: which file they came from, that
/// nothing of a file is read, and which turns went on when it was made.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecordFile {
    /// The file's name. Its description has the same.
    pub name: String,
    /// The format the file says it is in. A transcript that the provider's
    /// own client wrote says it nowhere.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<String>,
    /// The version of the client that supplied it, as the file gives it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// Why nothing of the file is read. It is stored all the same.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unread: Option<String>,
    /// The turns that had not ended when it was retrieved.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub open_turns: Vec<OpenTurn>,
}

/// A turn without a known end.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenTurn {
    pub turn_id: String,
    /// The status the file gives it, `in_progress` for one that went on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
}

impl RecordFile {
    pub fn of_event(data: &Json) -> Option<Self> {
        Self::deserialize(data).ok()
    }

    /// Whether the file is a transcript in the client's own format.
    pub fn is_transcript(&self) -> bool {
        self.schema.is_none() && self.unread.is_none()
    }

    /// Whether the provider was still working when the file was made.
    pub fn is_running(&self) -> bool {
        self.open_turns
            .iter()
            .any(|turn| turn.status.as_deref() == Some(IN_PROGRESS))
    }
}

/// What is known of a cloud session's history from all the records of it
/// together, which is what a reading shows at its head.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Retrieval {
    /// The records that were retrieved, and when.
    pub records: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_at: Option<Timestamp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_at: Option<Timestamp>,
    /// The copies of the session in the client's own files on this machine,
    /// which nobody described.
    #[serde(default)]
    pub copies: u64,
    /// The messages known to have been sent to it.
    #[serde(default)]
    pub submissions: u64,
    /// The state of the session at `last_history_at`, when the last record
    /// was retrieved that holds its history.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_history_at: Option<Timestamp>,
    pub running: bool,
    pub disconnected: bool,
    pub completeness: Completeness,
    /// The records of which nothing is read, each by the format it is in or
    /// by why it is not read.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub not_read: Vec<String>,
}

/// The status of a turn that goes on.
pub const IN_PROGRESS: &str = "in_progress";

/// `sha256:` and 64 hexadecimal digits.
fn sha256(text: &str) -> Option<[u8; 32]> {
    let mut digest = [0; 32];
    hex::decode_to_slice(text.strip_prefix("sha256:")?, &mut digest).ok()?;
    Some(digest)
}
