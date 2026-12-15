//! The browser extension's capture spool: one capture log per conversation
//! (`$XDG_STATE_HOME/polylogue/browser-capture/<provider>/*.json`). Each distinct
//! capture has its own byte range. A file without the log header is read as
//! one capture.
//!
//! A capture carries the provider's own conversation JSON
//! (`raw_provider_payload`) where the provider page exposes it. That JSON
//! is read by the provider's export parser, so a captured conversation and
//! the same conversation in an export get the same IDs and unite. Where
//! there is no provider JSON, the extension's own normalized turns are read
//! instead, under the provider's origin.
//! New observations emit the original slot coordinates for independent file
//! outcomes. Historical inlined bytes and hash references remain readable.

use polylogue_model::JsonExt;
/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("browser-capture", 8);

mod files;

use crate::document::first_byte;
use crate::document::{Sink, first_key, message_id, session_id, time_of};
use crate::fields::ExpectedType as T;
use crate::fields::{Fields, Rule};
use crate::parse::{DocumentParser, MessageRow, Output, Parse};
use crate::{RecordOutcome, Records};
use polylogue_model::capture_log::{HEADER_LEN, Header, MAGIC, Receipt};
use polylogue_model::{
    Attachment, AttachmentDirection, AttachmentFailure, BlobHash, Block, Event, IdKind, Json,
    Message, PromptKind, Role, Session, SessionKind, TitleSource,
};
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

pub const ORIGIN: &str = "browser-capture";

pub(crate) const LOCATIONS: &[&str] = &["polylogue/browser-capture/*/*.json"];

/// A path segment from untrusted text: safe characters only, bounded.
fn safe_token(s: &str) -> String {
    let t: String = s
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '-'
            }
        })
        .collect();
    let t = t.trim_matches(|c| c == '.' || c == '-');
    if t.is_empty() {
        "session".into()
    } else {
        t.chars().take(96).collect()
    }
}

/// Where a provider conversation's capture log lives, relative to the
/// spool. It keeps every distinct capture in order, including captures
/// stored before the loop parsed them.
pub fn capture_log_path(provider: &str, conversation: &str) -> String {
    let hash = blake3::hash(format!("{provider}:{conversation}").as_bytes());
    format!(
        "{}/{}-{}.json",
        safe_token(provider),
        safe_token(conversation),
        &hash.to_hex()[..12]
    )
}

/// Every new producer writes the observation key first. During the log
/// walk a small prefix read suffices even for multi-megabyte captures.
pub fn observation_prefix(id: &str) -> String {
    format!(r#"{{"capture_id":"{id}","#)
}

/// The host creates missing entries, but never follows a provider or file symlink.
pub fn check_spool_entry(path: &Path) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_symlink() => {
            Err(io::Error::other("symlink in the spool"))
        }
        Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
        _ => Ok(()),
    }
}

/// Read exactly one observation from the native host's append-only log.
/// Follow headers from the magic so that an interval inside another frame
/// cannot stand in for an observation. Earlier bodies need no decoding.
pub fn read_frame(spool: &Path, receipt: &Receipt) -> io::Result<Vec<u8>> {
    let invalid = |problem| io::Error::new(io::ErrorKind::InvalidData, problem);
    if receipt.input != capture_log_path(&receipt.provider, &receipt.conversation)
        || receipt.start < (MAGIC.len() + HEADER_LEN) as u64
        || receipt.end <= receipt.start
    {
        return Err(invalid("invalid capture receipt"));
    }
    let path = spool.join(&receipt.input);
    check_spool_entry(path.parent().unwrap_or(spool))?;
    check_spool_entry(&path)?;
    let mut log = File::open(path)?;
    let mut magic = [0; MAGIC.len()];
    if receipt.end > log.metadata()?.len() {
        return Err(invalid("missing capture interval"));
    }
    log.read_exact(&mut magic)?;
    if magic != MAGIC {
        return Err(invalid("invalid capture log"));
    }
    let mut position = MAGIC.len() as u64;
    let header = loop {
        let mut encoded = [0; HEADER_LEN];
        log.read_exact(&mut encoded)?;
        let header = Header::decode(&encoded)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
        let start = position + HEADER_LEN as u64;
        if start == receipt.start {
            break header;
        }
        position = start
            .checked_add(header.length)
            .filter(|end| *end <= receipt.start - HEADER_LEN as u64)
            .ok_or_else(|| invalid("invalid capture boundary"))?;
        log.seek(SeekFrom::Start(position))?;
    };
    if header.length != receipt.end - receipt.start || header.digest != receipt.digest {
        return Err(invalid("capture interval changed"));
    }
    let mut bytes = Vec::new();
    log.take(header.length).read_to_end(&mut bytes)?;
    if !header.verifies(&bytes)
        || !bytes.starts_with(observation_prefix(&receipt.observation_id).as_bytes())
    {
        return Err(invalid("capture identity changed"));
    }
    Ok(bytes)
}

/// The user turn the extension names must occur unambiguously in the
/// provider response from this account and conversation.
pub fn submitted_text(bytes: &[u8], receipt: &Receipt, scope: &str, turn: &str) -> Option<String> {
    let capture: Json = serde_json::from_slice(bytes).ok()?;
    let raw = &capture["raw_provider_payload"];
    if capture["schema_version"] != 2
        || capture["capture_id"] != receipt.observation_id
        || capture["provenance"]["scope"] != scope
        || capture["session"]["provider"] != "chatgpt"
        || capture["session"]["provider_session_id"] != receipt.conversation
        || raw["conversation_id"] != receipt.conversation
    {
        return None;
    }
    let mut matches = raw
        .object("mapping")?
        .values()
        .map(|node| &node["message"])
        .filter(|message| message["id"] == turn);
    let message = matches.next()?;
    if matches.next().is_some() || message["author"]["role"] != "user" {
        return None;
    }
    Some(
        message["content"]
            .array("parts")?
            .iter()
            .filter_map(Json::as_str)
            .collect::<Vec<_>>()
            .join("\n"),
    )
}

const KIND_KEY: &str = "polylogue_capture_kind";

/// Recognizes capture logs and single captures, including ones that start
/// with `schema_version`, without treating an unrelated schema-versioned
/// JSON file as one.
pub fn recognize(path: &Path, head: &crate::document::Head<'_>) -> bool {
    let head = head.bytes;
    path.extension().is_some_and(|e| e == "json")
        && (head.starts_with(polylogue_model::capture_log::MAGIC)
            || (first_byte(head) == Some(b'{')
                && (matches!(first_key(head), Some(KIND_KEY | "capture_id"))
                    || (first_key(head) == Some("schema_version")
                        && head
                            .windows(b"\"polylogue_capture_kind\"".len())
                            .any(|part| part == b"\"polylogue_capture_kind\"")))))
}

pub fn open(path: &Path) -> Option<Parse> {
    path.extension()
        .is_some_and(|e| e == "json")
        .then(|| Parse::CaptureLog(Box::new(Capture)))
}

const fn capture_rules(id: Rule) -> [(&'static str, Rule); 9] {
    [
        (KIND_KEY, Rule::Read(T::String)),
        ("schema_version", Rule::Read(T::Number)),
        ("capture_id", id),
        (
            "source",
            Rule::Excluded("names the capturing program, always the extension"),
        ),
        (
            "provenance",
            Rule::Kept("complete browser capture provenance event"),
        ),
        ("provenance.captured_at", Rule::Read(T::String)),
        (
            "provider_meta",
            Rule::Kept("complete browser capture provider metadata"),
        ),
        ("raw_provider_payload", Rule::Read(T::Object)),
        ("session", Rule::Read(T::Object)),
    ]
}
static CAPTURE_FIELDS: Fields = Fields::new(
    "capture",
    &capture_rules(Rule::Excluded(
        "historical extension key with no parsed representation",
    )),
);
static OBSERVATION_FIELDS: Fields =
    Fields::new("capture_v2", &capture_rules(Rule::Read(T::String)));

static NATIVE_SESSION_FIELDS: Fields = Fields::new(
    "native_session",
    &[
        ("provider", Rule::Read(T::String)),
        ("provider_session_id", Rule::Read(T::String)),
        ("session_kind", Rule::Read(T::String)),
        ("attachments", Rule::Read(T::Array)),
    ],
);
static TURN_SESSION_FIELDS: Fields = Fields::new(
    "turn_session",
    &[
        ("provider", Rule::Read(T::String)),
        ("session_kind", Rule::Read(T::String)),
        ("provider_session_id", Rule::Read(T::String)),
        ("title", Rule::Read(T::String)),
        ("turns", Rule::Read(T::Array)),
        ("attachments", Rule::Read(T::Array)),
    ],
);
static ATTACHMENT_FIELDS: Fields = Fields::new(
    "attachment",
    &[
        ("content_base64", Rule::Read(T::String)),
        ("blob", Rule::Read(T::String)),
        ("size_bytes", Rule::Read(T::Number)),
        ("provider_attachment_id", Rule::Read(T::String)),
        ("message_provider_id", Rule::Read(T::String)),
        ("name", Rule::Read(T::String)),
        ("mime_type", Rule::Read(T::String)),
        ("url", Rule::Read(T::String)),
        ("extracted_content", Rule::Read(T::String)),
        ("not_fetched", Rule::Read(T::Any)),
    ],
);

/// Fields of the extension's normalized turns. Only read when the page
/// exposed no provider JSON.
static TURN_FIELDS: Fields = Fields::new(
    "turn",
    &[
        ("provider_turn_id", Rule::Read(T::String)),
        ("role", Rule::Read(T::String)),
        ("text", Rule::Read(T::String)),
        ("timestamp", Rule::Read(T::StringOrNumber)),
        ("ordinal", Rule::Read(T::Number)),
        ("parent_turn_id", Rule::Read(T::String)),
        ("model", Rule::Read(T::String)),
        ("blocks", Rule::Read(T::Array)),
        ("attachments", Rule::Read(T::Array)),
        (
            "provider_meta",
            Rule::Kept("the adapter's page observations for the turn; no reader yet"),
        ),
        (
            "identity_observation",
            Rule::Kept("how the adapter matched the turn to the page; no reader yet"),
        ),
    ],
);

static TURN_BLOCK_FIELDS: Fields = Fields::new(
    "block",
    &[
        ("type", Rule::Read(T::String)),
        ("text", Rule::Read(T::String)),
        ("name", Rule::Read(T::String)),
        ("mime_type", Rule::Read(T::String)),
        ("url", Rule::Read(T::String)),
    ],
);
static OTHER_BLOCK_FIELDS: Fields = Fields::new(
    "other_block",
    &[(
        "",
        Rule::Kept("the normalized block is kept whole as Other data"),
    )],
);

/// The origin a capture's `session.provider` names: the provider's export
/// origin, so a capture and an export of one conversation unite.
pub(crate) fn origin_of(provider: &str) -> &str {
    crate::origin::by_extension_name(provider).map_or(provider, |o| o.name)
}

/// The session a capture of `provider_session_id` from `provider` lands in.
pub fn session_for(
    provider: &str,
    provider_session_id: &str,
) -> Option<polylogue_model::SessionId> {
    session_id(origin_of(provider), provider_session_id)
}

pub use files::files;

pub struct Capture;

/// The provider's own conversation JSON inside a capture, when the payload
/// has that provider's shape.
#[derive(Clone, Copy)]
enum NativeShape {
    CodexCloud,
    ChatGpt,
    ClaudeAi,
    Gemini,
    Grok,
}

impl NativeShape {
    fn of(origin: &str, raw: &Json) -> Option<Self> {
        match origin {
            "chatgpt" => raw.get("mapping").is_some().then_some(Self::ChatGpt),
            "claude-ai" => raw.get("chat_messages").is_some().then_some(Self::ClaudeAi),
            "grok" => raw.get("responses").is_some().then_some(Self::Grok),
            "gemini-app" => raw
                .get("turns")
                .is_some_and(Json::is_array)
                .then_some(Self::Gemini),
            "codex-cloud" => crate::codex_cloud::task_shape(raw).then_some(Self::CodexCloud),
            _ => None,
        }
    }

    fn origin(self) -> &'static str {
        match self {
            Self::CodexCloud => crate::codex_cloud::ORIGIN,
            Self::ChatGpt => crate::chatgpt::ORIGIN,
            Self::ClaudeAi => crate::claude_ai::ORIGIN,
            Self::Gemini => crate::gemini_app::ORIGIN,
            Self::Grok => crate::grok::ORIGIN,
        }
    }
}

/// The session mode of a provider's temporary chat, which the provider does
/// not keep: the capture may be its only copy.
pub(crate) const TEMPORARY_MODE: &str = "temporary";

impl DocumentParser for Capture {
    fn document(&self, bytes: &[u8], out: &mut Output, records: &mut Records) {
        let mut sink = Sink::new(out, records);
        let capture = match serde_json::from_slice::<Json>(bytes) {
            Ok(v) if v.is_object() => v,
            Ok(_) => {
                return sink
                    .records
                    .record("capture", &RecordOutcome::unreadable("not an object"));
            }
            Err(e) => {
                return sink.records.record(
                    "capture",
                    &RecordOutcome::unreadable(format!("malformed JSON: {e}")),
                );
            }
        };
        // `source` names the capturing program (`browser-extension`); the
        // provider whose conversation it is sits in the session.
        let Some(provider) = capture
            .pointer("/session/provider")
            .and_then(Json::as_str)
            .filter(|p| !p.is_empty())
        else {
            return sink
                .records
                .record("capture", &RecordOutcome::unreadable("no session.provider"));
        };
        let origin = origin_of(provider);
        if polylogue_model::Origin::new(origin).is_err() {
            return sink.records.record(
                "capture",
                &RecordOutcome::unreadable(format!("source {origin:?} is not an origin name")),
            );
        }
        let observation = if capture["schema_version"] == 2 {
            let Some(id) = capture.str("capture_id").filter(|id| !id.is_empty()) else {
                return sink
                    .records
                    .record("capture", &RecordOutcome::unreadable("no observation ID"));
            };
            Some(id)
        } else {
            None
        };
        sink.records.record("capture", &RecordOutcome::Used);

        let raw = capture
            .get("raw_provider_payload")
            .filter(|r| r.as_object().is_some_and(|o| !o.is_empty()));
        let native = raw.and_then(|raw| NativeShape::of(origin, raw));
        let provider_format = native.is_some();
        let header = crate::fields::header(
            &capture,
            if provider_format {
                &["session", "raw_provider_payload"]
            } else {
                &["session"]
            },
        );
        sink.records.fields(
            "capture",
            &header,
            if observation.is_some() {
                &OBSERVATION_FIELDS
            } else {
                &CAPTURE_FIELDS
            },
        );
        if let Some(session) = capture.get("session") {
            let header = crate::fields::header(
                session,
                if provider_format {
                    &["attachments"]
                } else {
                    &["turns", "attachments"]
                },
            );
            sink.records.fields(
                "session",
                &header,
                if provider_format {
                    &NATIVE_SESSION_FIELDS
                } else {
                    &TURN_SESSION_FIELDS
                },
            );
        }
        let first_message = sink.out.messages.len();
        let first_session = sink.out.sessions.len();
        let mut elsewhere = false;
        // What the counts and rows were before the provider's conversation
        // was read, to take it back when it is another conversation.
        let counted = native
            .is_some()
            .then(|| (sink.records.clone(), lengths(sink.out)));
        sink.records
            .set_wire_origin(native.map(NativeShape::origin));
        // An observation names the conversation its receipt acknowledges;
        // provider JSON for another conversation publishes nothing. In a
        // historical capture the collector's ID is only metadata, and the
        // provider JSON names the conversation.
        let declared = observation
            .and(capture.pointer("/session/provider_session_id"))
            .and_then(Json::as_str)
            .and_then(|native| session_id(origin, native));
        // Provider JSON is decoded apart from what this document already
        // holds, so a payload for another conversation leaves no rows.
        let held = native
            .filter(|_| declared.is_some())
            .map(|_| std::mem::take(&mut *sink.out));
        match (native, raw) {
            (Some(NativeShape::CodexCloud), Some(raw)) => {
                let result = serde_json::to_vec(raw)
                    .map_err(|error| error.to_string())
                    .and_then(|bytes| {
                        crate::export::ExportParser::item(
                            &mut crate::codex_cloud::Cloud,
                            &bytes,
                            &mut sink,
                            &mut crate::export::MemoryState::default(),
                        )
                    });
                if let Err(error) = result {
                    sink.records
                        .record("task", &RecordOutcome::unreadable(error));
                }
            }
            (Some(NativeShape::ChatGpt), Some(raw)) => {
                crate::chatgpt::conversation(raw, &mut sink);
            }
            (Some(NativeShape::ClaudeAi), Some(raw)) => {
                crate::claude_ai::conversation(raw, &mut sink);
            }
            (Some(NativeShape::Gemini), Some(raw)) => {
                crate::gemini_app::capture::capture(
                    raw,
                    capture
                        .pointer("/session/provider_session_id")
                        .and_then(Json::as_str),
                    &mut sink,
                );
            }
            (Some(NativeShape::Grok), Some(raw)) => {
                crate::grok::capture(
                    raw,
                    capture.get("session").unwrap_or(&Json::Null),
                    &mut sink,
                );
            }
            _ => match capture.get("session").filter(|s| s.is_object()) {
                Some(session) => match page_elsewhere(&capture, origin, session) {
                    Some(reason) => {
                        elsewhere = true;
                        sink.records
                            .record("session", &RecordOutcome::skipped(reason));
                    }
                    None => turns(origin, session, &mut sink),
                },
                None => sink.records.record(
                    "session",
                    &RecordOutcome::unreadable("neither provider JSON nor turns"),
                ),
            },
        }
        if let Some(held) = held {
            let parsed = std::mem::replace(&mut *sink.out, held);
            if declared
                .as_ref()
                .is_some_and(|declared| parsed.sessions.iter().any(|s| &s.id != declared))
            {
                elsewhere = true;
                sink.records.record(
                    "session",
                    &RecordOutcome::skipped(
                        "the provider payload is not the captured conversation",
                    ),
                );
            } else {
                append(sink.out, parsed);
            }
        }
        sink.records.set_wire_origin(None);
        // The provider's JSON is of another conversation than the capture
        // names (a stale response): none of it, nor the capture's own facts
        // about the conversation it names, is this conversation's.
        if let (Some(shape), Some((records, lengths))) = (native, counted)
            && let Some(declared) = capture
                .pointer("/session/provider_session_id")
                .and_then(Json::as_str)
                .and_then(|id| session_id(shape.origin(), id))
            && let Some(found) = sink.out.sessions[first_session..]
                .iter()
                .find(|s| s.id != declared)
        {
            let reason = format!(
                "the provider's conversation {} is not the captured {declared}",
                found.id
            );
            *sink.records = records;
            truncate(sink.out, lengths);
            return sink
                .records
                .record("conversation", &RecordOutcome::unreadable(reason));
        }
        let session = sink.out.sessions.last().map(|s| s.id.clone()).or_else(|| {
            let native = capture.pointer("/session/provider_session_id")?.as_str()?;
            session_id(origin, native)
        });
        // A temporary chat is one the provider does not keep.
        if capture
            .pointer("/session/session_kind")
            .and_then(Json::as_str)
            == Some(TEMPORARY_MODE)
        {
            for row in &mut sink.out.sessions[first_session..] {
                row.mode = Some(TEMPORARY_MODE.to_owned());
            }
        }
        if let Some(session) = session.filter(|_| !elsewhere) {
            let provenance = capture.get("provenance").cloned().unwrap_or(Json::Null);
            let (at, time_accuracy) = crate::time::parts(
                provenance
                    .get("captured_at")
                    .and_then(time_of)
                    .map(crate::time::SourceTime::captured),
            );
            let data = match observation {
                Some(id) => serde_json::json!({
                    "schema_version": 2,
                    "observation_id": id,
                    "provider": provider,
                    "conversation": capture.pointer("/session/provider_session_id"),
                    "digest": blake3::hash(bytes).to_hex().as_str(),
                    "provenance": provenance,
                    "provider_meta": capture.get("provider_meta"),
                    "slots": files::manifest(&capture, &sink.out.messages[first_message..]),
                }),
                None => serde_json::json!({
                    "schema_version": capture.get("schema_version"),
                    "provenance": provenance,
                    "provider_meta": capture.get("provider_meta"),
                    "attachments": capture.pointer("/session/attachments").and_then(Json::as_array)
                        .into_iter().flatten().map(|a| serde_json::json!({
                            "id": a.get("provider_attachment_id"), "not_fetched": a.get("not_fetched")
                        })).collect::<Vec<_>>(),
                }),
            };
            sink.out.push_event(Event {
                session: Some(session),
                kind: "browser_capture".into(),
                at,
                at_quality: time_accuracy.quality,
                at_precision: time_accuracy.precision,
                at_until: time_accuracy.until,
                after: None,
                range: None,
                data,
            });
        }
        // Only historical producers put attachment outcomes in the session.
        if observation.is_none() {
            attach_files(&capture, origin, first_message, &mut sink);
        }
    }
}

/// Adds a decoded payload's rows after those the document already holds.
fn append(out: &mut Output, parsed: Output) {
    let Output {
        sessions,
        messages,
        documents,
        fragments,
        events,
        links,
        aliases,
        copies,
        background,
        blobs,
        repo_lookups,
    } = parsed;
    out.sessions.extend(sessions);
    out.messages.extend(messages);
    out.documents.extend(documents);
    out.fragments.extend(fragments);
    out.events.extend(events);
    out.links.extend(links);
    out.aliases.extend(aliases);
    out.copies.extend(copies);
    out.background.extend(background);
    out.blobs.extend(blobs);
    out.repo_lookups.extend(repo_lookups);
}

/// Why a capture's normalized turns are not this conversation's: its page
/// (`provenance.source_url`) is not the conversation page the origin declares
/// for its `provider_session_id`, as when an older extension labelled an
/// ordinary social page as a provider chat. `None` when the page is the
/// conversation's own, or the capture names no page.
fn page_elsewhere(capture: &Json, origin: &str, session: &Json) -> Option<String> {
    let url = capture
        .pointer("/provenance/source_url")
        .and_then(Json::as_str)
        .filter(|url| !url.trim().is_empty())?;
    let expected = session
        .str("provider_session_id")
        .filter(|id| !id.is_empty())
        .and_then(|id| session_id(origin, id));
    if expected.is_some() && crate::origin::conversation_session(url) == expected {
        return None;
    }
    let rest = url.split_once("://").map_or(url, |(_, rest)| rest);
    let (host, path) = rest.split_once('/').unwrap_or((rest, ""));
    let segment = path.split(['/', '?', '#']).next().unwrap_or("");
    Some(format!(
        "the captured page {host}/{segment} is not this conversation's page"
    ))
}

/// What a turn's role says: its author, prompt kind and attachment
/// direction; `None` for a role this reader does not know.
fn turn_role(name: &str) -> Option<(Role, Option<PromptKind>, AttachmentDirection)> {
    Some(match name {
        "user" | "human" => (
            Role::User,
            Some(PromptKind::Prose),
            AttachmentDirection::Input,
        ),
        "assistant" | "model" => (Role::Assistant, None, AttachmentDirection::Output),
        "system" => (Role::System, None, AttachmentDirection::Input),
        _ => return None,
    })
}

/// The turn a turn follows, when it names one.
fn stated_turn_parent(turn: &Json) -> Option<&str> {
    turn.str("parent_turn_id").filter(|s| !s.is_empty())
}

/// The extension's normalized turns, for a provider page that exposed no
/// conversation JSON.
fn turns(origin: &str, session: &Json, sink: &mut Sink<'_>) {
    let Some(native) = session.str("provider_session_id").filter(|s| !s.is_empty()) else {
        sink.records.record(
            "session",
            &RecordOutcome::unreadable("no provider_session_id"),
        );
        return;
    };
    let Some(sid) = session_id(origin, native) else {
        sink.records
            .record("session", &RecordOutcome::unreadable("unusable session ID"));
        return;
    };
    let mut facts = Session::new(sid.clone(), SessionKind::Main);
    if let Some(title) = session.str("title").filter(|s| !s.is_empty()) {
        facts.offer_title(title, TitleSource::Generated);
    }
    if let Some(at) = session.get("created_at").and_then(time_of) {
        facts
            .offer_start(at.timestamp(), at.accuracy())
            .expect("decoded source time is valid");
    }
    sink.out.sessions.push(facts);
    sink.records.record("session", &RecordOutcome::Used);
    let mut list: Vec<&Json> = session.array("turns").into_iter().flatten().collect();
    list.sort_by_key(|t| t.i64("ordinal").unwrap_or(i64::MAX));
    let mut refused = crate::document::RefusedMessages::default();
    for turn in &list {
        if turn_role(turn.str("role").unwrap_or("")).is_none()
            && let Some(native) = turn.str("provider_turn_id").filter(|s| !s.is_empty())
        {
            refused.insert(native, stated_turn_parent(turn));
        }
    }
    for (position, turn) in list.into_iter().enumerate() {
        let role_name = turn
            .str("role")
            .filter(|s| !s.is_empty())
            .unwrap_or("?")
            .to_owned();
        let header = crate::fields::header(turn, &["attachments", "blocks"]);
        sink.records.fields("turn", &header, &TURN_FIELDS);
        for block in turn.array("blocks").into_iter().flatten() {
            sink.records.fields(
                "block",
                block,
                if matches!(
                    block.str("type").filter(|s| !s.is_empty()),
                    Some("text" | "markdown" | "thinking" | "reasoning" | "image")
                ) {
                    &TURN_BLOCK_FIELDS
                } else {
                    &OTHER_BLOCK_FIELDS
                },
            );
        }
        let Some((role, prompt_kind, direction)) = turn_role(&role_name) else {
            sink.records.record(
                &role_name,
                &RecordOutcome::unreadable(format!("unknown role {role_name}")),
            );
            continue;
        };
        let mut blocks: Vec<Block> = turn
            .array("blocks")
            .into_iter()
            .flatten()
            .filter_map(|b| turn_block(b, direction))
            .collect();
        if blocks.is_empty()
            && let Some(text) = turn
                .str("text")
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        {
            blocks.push(Block::Text { text });
        }
        for a in turn.array("attachments").into_iter().flatten() {
            sink.records.fields("attachment", a, &ATTACHMENT_FIELDS);
            let stored = attachment_bytes(a, sink);
            blocks.extend(attachment(a, direction, stored));
        }
        // A turn the page shows without an ID is named by its text, so a
        // capture holding only the later turns, or one taken after a turn
        // was edited, names every other turn the same.
        let (id, id_kind) = match turn.str("provider_turn_id").filter(|s| !s.is_empty()) {
            Some(native) => (message_id(origin, native), IdKind::Native),
            None => (
                crate::content_ids::named(
                    &sid,
                    role,
                    &crate::content_ids::text(&blocks),
                    position as u64,
                ),
                IdKind::Content,
            ),
        };
        let Some(id) = id else {
            sink.records
                .record(&role_name, &RecordOutcome::unreadable("unusable turn ID"));
            continue;
        };
        let message = {
            let (at, time_accuracy) = crate::time::parts(turn.get("timestamp").and_then(time_of));
            Message {
                id,
                session: sid.clone(),
                parent: refused
                    .parent(stated_turn_parent(turn))
                    .and_then(|p| message_id(origin, p)),
                role,
                at,
                at_quality: time_accuracy.quality,
                at_precision: time_accuracy.precision,
                at_until: time_accuracy.until,
                model: turn
                    .str("model")
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned),
                prompt_kind,
                blocks,
                usage: Default::default(),
                stop_reason: None,
                reported_cost_usd: None,
                duration_ms: None,
                attrs: crate::fields::attributes(turn, &TURN_FIELDS),
                production: Default::default(),
            }
        };
        let offset = sink.position();
        // The extension's own turns are the page's text (docs/extension.md).
        sink.out.messages.push(MessageRow {
            response: None,
            page_text: true,
            id_kind,
            offset,
            end: offset + 1,
            message,
            attributes: Default::default(),
        });
        sink.records.record(&role_name, &RecordOutcome::Used);
    }
}

/// One block of a normalized turn.
fn turn_block(b: &Json, direction: AttachmentDirection) -> Option<Block> {
    let kind = b.str("type").filter(|s| !s.is_empty()).unwrap_or("");
    Some(match kind {
        "text" | "markdown" => Block::Text {
            text: b.str("text").filter(|s| !s.is_empty()).map(str::to_owned)?,
        },
        "thinking" | "reasoning" => Block::Thinking {
            summary: None,
            text: b.str("text").filter(|s| !s.is_empty()).map(str::to_owned),
            signature: None,
            redacted: false,
        },
        "image" => Block::Image(Attachment {
            name: b.str("name").filter(|s| !s.is_empty()).map(str::to_owned),
            media_type: b
                .str("mime_type")
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
            url: b.str("url").filter(|s| !s.is_empty()).map(str::to_owned),
            direction,
            ..Attachment::default()
        }),
        _ => Block::Other {
            type_name: kind.to_owned(),
            data: b.clone(),
        },
    })
}

/// An attachment the extension observed, as the block holding it, and the
/// text the page extracted from it when it shows one.
fn attachment(a: &Json, direction: AttachmentDirection, bytes: AttachmentBytes) -> Vec<Block> {
    let (stored, failure) = match bytes {
        Ok(stored) => (stored, None),
        Err(failure) => (None, Some(failure)),
    };
    let media_type = a
        .str("mime_type")
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let file = Attachment {
        name: a.str("name").filter(|s| !s.is_empty()).map(str::to_owned),
        size: stored
            .and_then(|(_, size)| size)
            .or_else(|| a.u64("size_bytes")),
        blob: stored.map(|(hash, _)| hash),
        failure,
        url: a.str("url").filter(|s| !s.is_empty()).map(str::to_owned),
        source_id: a
            .str("provider_attachment_id")
            .filter(|s| !s.is_empty())
            .map(str::to_owned),
        direction,
        media_type,
    };
    let mut out = vec![if file
        .media_type
        .as_deref()
        .is_some_and(|m| m.starts_with("image/"))
    {
        Block::Image(file)
    } else {
        Block::File(file)
    }];
    if let Some(text) = a
        .str("extracted_content")
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
    {
        out.push(Block::Other {
            type_name: "attachment_text".into(),
            data: serde_json::json!({ "file_name": a.str("name").filter(|s| !s.is_empty()), "text": text }),
        });
    }
    out
}

type AttachmentBytes = Result<Option<(BlobHash, Option<u64>)>, AttachmentFailure>;

fn attachment_bytes(a: &Json, sink: &mut Sink<'_>) -> AttachmentBytes {
    let inline_failure = match a.get("content_base64").filter(|value| !value.is_null()) {
        Some(data) => match crate::inline_bytes::decode(data.as_str(), &mut sink.out.blobs) {
            Ok((hash, size)) => return Ok(Some((hash, Some(size)))),
            Err(failure) => Some(failure),
        },
        None => None,
    };
    if let Some(value) = a.get("blob").filter(|value| !value.is_null()) {
        if let Some(hash) = value.as_str().and_then(|hash| BlobHash::parse(hash).ok()) {
            return Ok(Some((hash, a.u64("size_bytes"))));
        }
        return Err(inline_failure.unwrap_or(AttachmentFailure::InvalidBlobHash));
    }
    inline_failure.map_or(Ok(None), Err)
}

/// Links the session's attachment list to its messages: stores the bytes
/// the extension inlined (`content_base64`), or takes the hash of bytes an
/// earlier capture stored (`blob`), and points the matching attachment at
/// them, the message by its provider ID, the attachment by its file ID or,
/// failing that, its name. An attachment no block of its message holds yet
/// is added to that message, with or without bytes.
fn attach_files(capture: &Json, origin: &str, first_message: usize, sink: &mut Sink<'_>) {
    for a in capture
        .pointer("/session/attachments")
        .and_then(Json::as_array)
        .into_iter()
        .flatten()
    {
        sink.records.fields("attachment", a, &ATTACHMENT_FIELDS);
        let stored = attachment_bytes(a, sink);
        let file_id = a.str("provider_attachment_id").filter(|s| !s.is_empty());
        let name = a.str("name").filter(|s| !s.is_empty());
        let Some(msg_id) = a
            .str("message_provider_id")
            .filter(|s| !s.is_empty())
            .and_then(|m| message_id(origin, m))
        else {
            continue;
        };
        let Some(row) = sink.out.messages[first_message..]
            .iter_mut()
            .find(|r| r.message.id == msg_id)
        else {
            continue;
        };
        // The receipt names an attachment by its file ID, compared after
        // the provider's pointer scheme; without one, by its name. Bytes go
        // only to the one attachment it names.
        let file_id = file_id.map(provider_file_id);
        let mut named: Vec<&mut Attachment> = row
            .message
            .blocks
            .iter_mut()
            .flat_map(|block| block.attachments_mut())
            .filter(|x| match (x.source_id.as_deref(), file_id) {
                (Some(s), Some(f)) => provider_file_id(s) == f,
                _ => name.is_some() && x.name.as_deref() == name,
            })
            .collect();
        let matched = !named.is_empty();
        if named.len() > 1 {
            sink.records.record(
                "attachment",
                &RecordOutcome::unreadable(format!(
                    "the receipt names {} attachments of its message",
                    named.len()
                )),
            );
            continue;
        }
        if let Some(x) = named.pop().filter(|x| x.blob.is_none()) {
            match stored {
                Ok(Some((hash, size))) => {
                    x.blob = Some(hash);
                    x.size = size.or(x.size);
                    x.failure = None;
                }
                Err(failure) => x.failure = Some(failure),
                Ok(None) => {}
            }
        }
        if !matched {
            let direction = if row.message.role == Role::User {
                AttachmentDirection::Input
            } else {
                AttachmentDirection::Output
            };
            row.message.blocks.extend(attachment(a, direction, stored));
        }
    }
}

/// The number of each kind of row in `out`.
fn lengths(out: &Output) -> [usize; 11] {
    let Output {
        sessions,
        messages,
        documents,
        fragments,
        events,
        links,
        aliases,
        copies,
        background,
        blobs,
        repo_lookups,
    } = out;
    [
        sessions.len(),
        messages.len(),
        documents.len(),
        fragments.len(),
        events.len(),
        links.len(),
        aliases.len(),
        copies.len(),
        background.len(),
        blobs.len(),
        repo_lookups.len(),
    ]
}

/// Drops the rows added to `out` since it had `lengths` rows of each kind.
fn truncate(out: &mut Output, lengths: [usize; 11]) {
    let Output {
        sessions,
        messages,
        documents,
        fragments,
        events,
        links,
        aliases,
        copies,
        background,
        blobs,
        repo_lookups,
    } = out;
    let [s, m, d, f, e, l, a, c, b, x, r] = lengths;
    sessions.truncate(s);
    messages.truncate(m);
    documents.truncate(d);
    fragments.truncate(f);
    events.truncate(e);
    links.truncate(l);
    aliases.truncate(a);
    copies.truncate(c);
    background.truncate(b);
    blobs.truncate(x);
    repo_lookups.truncate(r);
}

/// A provider file ID without the pointer scheme a receipt or export may
/// give it (`file-service://file-1`, `sediment://file-1`).
fn provider_file_id(id: &str) -> &str {
    ["file-service://", "sediment://"]
        .iter()
        .find_map(|scheme| id.strip_prefix(scheme))
        .unwrap_or(id)
}

#[cfg(test)]
mod tests;
