//! Hermes state rows, read from one stored row dump. Session facts
//! and record identities are metadata; message bodies are decoded one at a time.
use polylogue_model::JsonExt;
/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("hermes", 7);

pub mod snapshot;

mod identity;
mod message;
mod observer;
mod outcome;
mod trajectory;
mod verification;

use crate::fields::ExpectedType as T;

use crate::RecordOutcome;
use crate::document::{Sink, message_id, session_id};
use crate::export::{
    ExportParser, ExportState, Header, Input, ItemOrder, ItemSink, ScanError, ScanStats,
    decode_row_dump_line, scan_row_dump,
};
use crate::fields::{Fields, Rule};
use crate::parse::Parse;
use crate::row_dump::{GONE_SKIPPED, Line, key, superseded};
use polylogue_model::{
    DirectoryStatement, Event, Json, Link, LinkKind, MessageId, RepositoryIdentity, Session,
    SessionId, SessionKind, TitleSource,
};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

/// The database and observer formats, in the main home and named profiles.
pub(crate) const LOCATIONS: &[&str] = &[
    "state.db",
    "verification_evidence.db",
    "observability/nemo-relay/atif/*.json",
    "observability/nemo-relay/atof/*.jsonl",
    "profiles/*/state.db",
    "profiles/*/verification_evidence.db",
    "profiles/*/observability/nemo-relay/atif/*.json",
    "profiles/*/observability/nemo-relay/atof/*.jsonl",
];
pub const ORIGIN: &str = "hermes";

/// What a Hermes tool does, by its name.
pub(crate) fn action(tool: &str) -> polylogue_model::ToolAction {
    message::action(Some(tool))
}

/// The ID of a session in the Hermes state database at `state_db`, as its
/// parsed rows name it, for the hook events Hermes sends while it runs.
pub fn session_at(state_db: &Path, native: &str) -> Option<SessionId> {
    let source = serde_json::json!({ "path": state_db });
    let profile = identity::profile(Some(&source)).ok()??;
    session_key(native, &profile)
}

fn session_key(native: &str, profile: &str) -> Option<SessionId> {
    session_id(ORIGIN, &format!("{native}@profile-{profile}"))
}

/// An event whose time is unknown, as every Hermes diagnostic and marker is.
fn unknown_time_event(
    session: SessionId,
    kind: &str,
    after: Option<MessageId>,
    data: Json,
) -> Event {
    Event {
        after,
        ..Event::new(Some(session), kind, None, data)
    }
}

pub fn recognize(path: &Path, head: &crate::document::Head<'_>) -> bool {
    let head = head.bytes;
    if observer::recognize(path, head)
        || verification::recognize(path)
        || trajectory::recognize(path, head)
    {
        return true;
    }
    path.file_name()
        .is_some_and(|name| name == "state.db.jsonl")
        && crate::document::starts_object_lines(head)
}

pub(crate) fn is_database(path: &Path) -> bool {
    path.file_name().is_some_and(|name| {
        matches!(
            name.to_str(),
            Some(
                "state.db"
                    | "state.db.jsonl"
                    | "verification_evidence.db"
                    | "verification_evidence.db.jsonl"
            )
        )
    })
}

pub fn open(path: &Path) -> Option<Parse> {
    if path
        .file_name()
        .is_some_and(|name| name == "state.db.jsonl" || name == "state.db")
    {
        Some(Parse::Export(Box::new(Database::default())))
    } else if verification::recognize(path)
        || path
            .file_name()
            .is_some_and(|name| name == "verification_evidence.db")
    {
        Some(verification::open())
    } else if path.extension().is_some_and(|s| s == "json") {
        Some(trajectory::open(path))
    } else {
        observer::open(path)
    }
}

#[derive(Default)]
struct Database {
    profile: Option<String>,
    refusal: Option<String>,
    unbound: bool,
    rows_seen: bool,
    sessions: BTreeMap<String, HermesSessionFacts>,
    selected: HashMap<String, HermesSelection>,
    superseded: BTreeMap<String, u64>,
    order: HashMap<String, u64>,
}

#[derive(Clone)]
struct HermesSessionFacts {
    model: Option<String>,
    parent: Option<String>,
    branch: Option<LinkKind>,
    end: Option<String>,
    kind: SessionKind,
    system: bool,
    messages: bool,
    leaf: Option<MessageId>,
    activity_known: bool,
}
struct HermesSelection {
    session: Option<String>,
    number: Option<i64>,
    seed: Option<String>,
    id: Option<MessageId>,
    previous: Option<MessageId>,
    active: Option<bool>,
}

static SESSION_FIELDS: Fields = Fields::new(
    "session",
    &[
        ("id", Rule::Read(T::StringOrNumber)),
        ("source", Rule::Read(T::String)),
        ("model", Rule::Read(T::String)),
        ("model_config", Rule::Read(T::StringOrObject)),
        ("parent_session_id", Rule::Read(T::StringOrNumber)),
        ("title", Rule::Read(T::String)),
        ("cwd", Rule::Read(T::String)),
        ("git_branch", Rule::Read(T::String)),
        ("git_remote", Rule::Read(T::String)),
        ("started_at", Rule::Read(T::StringOrNumber)),
        ("ended_at", Rule::Read(T::StringOrNumber)),
        ("end_reason", Rule::Read(T::String)),
        ("system_prompt", Rule::Read(T::String)),
    ],
);

fn text(value: &Json, field: &str) -> Option<String> {
    value.str(field).map(str::to_owned)
}
fn native(value: &Json, field: &str) -> Option<String> {
    text(value, field).filter(|value| !value.is_empty())
}
/// Older state databases use SQLite integers for session keys. Read
/// both ends of a reference in the same spelling, without a float round trip.
fn database_session(row: &Json, field: &str) -> Option<String> {
    native(row, field).or_else(|| row.get(field)?.as_i64().map(|id| id.to_string()))
}

fn decoded(value: &Json, field: &str) -> Option<Json> {
    serde_json::from_str(value.str(field)?).ok()
}

fn model_config(row: &Json) -> Option<Json> {
    let value = row.get("model_config")?;
    if value.is_object() {
        Some(value.clone())
    } else {
        decoded(row, "model_config").filter(Json::is_object)
    }
}

impl Database {
    fn sid(&self, native: &str) -> Option<SessionId> {
        session_key(native, self.profile.as_ref()?)
    }
    fn mid(&self, session: &str, native: &str) -> Option<MessageId> {
        message_id(ORIGIN, &format!("{}:{native}", self.sid(session)?.native()))
    }
    fn bind_profile(&mut self, value: &Json) {
        match identity::profile(value.get("source")) {
            Ok(Some(profile))
                if !self.unbound && self.profile.as_ref().is_none_or(|old| old == &profile) =>
            {
                self.profile = Some(profile)
            }
            Ok(None) if self.profile.is_none() => self.unbound = true,
            _ => self.refusal = Some(
                "Hermes export has conflicting, invalid or historically unbound source bindings"
                    .into(),
            ),
        }
    }
    fn order_messages(&mut self) {
        // Ancestors precede their children. A genuine cycle is kept as a
        // source relationship; the reader reports its parents as incomplete.
        for session in self.sessions.keys() {
            let mut seen = HashSet::new();
            let mut at = Some(session.clone());
            let mut depth = 0;
            while let Some(id) = at {
                if !seen.insert(id.clone()) {
                    break;
                }
                at = self
                    .sessions
                    .get(&id)
                    .and_then(|facts| facts.parent.clone());
                depth += 1;
            }
            self.order.insert(session.clone(), depth);
        }
        let mut rows = self
            .selected
            .iter()
            .filter_map(|(key, row)| Some((row.session.clone()?, row.number?, key.clone())))
            .collect::<Vec<_>>();
        rows.sort();
        let mut occurrences = HashMap::<(String, String), u64>::new();
        let mut previous = HashMap::<String, MessageId>::new();
        for (session, _, key) in rows {
            let Some(seed) = self.selected[&key].seed.clone() else {
                continue;
            };
            let n = occurrences
                .entry((session.clone(), seed.clone()))
                .or_default();
            let suffix = message::occurrence(seed, *n);
            *n += 1;
            let id = self.mid(&session, &suffix);
            let row = self.selected.get_mut(&key).unwrap();
            row.id = id.clone();
            row.previous = previous.get(&session).cloned();
            if let Some(facts) = self.sessions.get_mut(&session) {
                facts.messages = true;
                facts.activity_known &= row.active.is_some();
                if row.active != Some(false) {
                    facts.leaf = id.clone();
                }
            }
            if row.active != Some(false)
                && let Some(id) = id
            {
                previous.insert(session, id);
            }
        }
    }
    fn parent(&self, session: &str) -> Option<(String, LinkKind)> {
        let facts = self.sessions.get(session)?;
        let mut parent = facts.parent.clone()?;
        let kind = facts.branch.or_else(|| {
            self.sessions
                .get(&parent)
                .and_then(|facts| facts.end.as_deref())
                .filter(|end| matches!(*end, "compression" | "compaction"))
                .map(|_| LinkKind::Continuation)
        })?;
        if kind == LinkKind::Continuation {
            let mut seen = HashSet::from([session.to_owned()]);
            while let Some(parent_facts) = self.sessions.get(&parent) {
                if !seen.insert(parent.clone()) || parent_facts.messages || parent_facts.system {
                    break;
                }
                let Some(next) = parent_facts.parent.clone() else {
                    break;
                };
                parent = next;
            }
            // A cycle through compression intermediaries leads back to the
            // session itself; a session is not its own continuation parent.
            if parent == session {
                return None;
            }
        }
        Some((parent, kind))
    }
}

impl ExportParser for Database {
    fn scan(
        &mut self,
        _input: &str,
        reader: &mut dyn Input,
        items: &mut dyn ItemSink,
    ) -> Result<ScanStats, ScanError> {
        *self = Self::default();
        let stats = scan_row_dump(reader, |_, raw| {
            let Ok(value) = serde_json::from_slice(raw) else {
                return Ok(());
            };
            self.rows_seen = true;
            let (table, row) = match Line::of(&value) {
                Ok(Line::Schema { .. }) => {
                    self.bind_profile(&value);
                    return Ok(());
                }
                Ok(Line::Row {
                    table: table @ ("sessions" | "messages"),
                    row,
                }) => (table, row),
                _ => return Ok(()),
            };
            let Some(key) = key(&value) else {
                return Ok(());
            };
            let selected = if table == "sessions" {
                if let Some(id) = database_session(row, "id") {
                    let config = model_config(row).unwrap_or(Json::Null);
                    let source = text(row, "source");
                    self.sessions.insert(
                        id,
                        HermesSessionFacts {
                            model: text(row, "model"),
                            parent: database_session(row, "parent_session_id"),
                            branch: if config
                                .get("_branched_from")
                                .is_some_and(|value| !value.is_null())
                            {
                                Some(LinkKind::Fork)
                            } else if config
                                .get("_delegate_from")
                                .is_some_and(|value| !value.is_null())
                                || source.as_deref() == Some("tool")
                            {
                                Some(LinkKind::Spawn)
                            } else {
                                None
                            },
                            kind: if matches!(source.as_deref(), Some("subagent" | "tool")) {
                                SessionKind::Subagent
                            } else {
                                SessionKind::Main
                            },
                            end: text(row, "end_reason"),
                            system: row.get("system_prompt").is_some_and(Json::is_string),
                            messages: false,
                            leaf: None,
                            activity_known: true,
                        },
                    );
                }
                HermesSelection {
                    session: None,
                    number: None,
                    seed: None,
                    id: None,
                    previous: None,
                    active: None,
                }
            } else {
                HermesSelection {
                    session: database_session(row, "session_id"),
                    number: row.i64("id"),
                    seed: message::seed(row),
                    id: None,
                    previous: None,
                    active: message::active(row),
                }
            };
            if self.selected.insert(key, selected).is_some() {
                *self.superseded.entry(table.into()).or_default() += 1;
            }
            Ok(())
        })?;
        if self.profile.is_none() {
            self.refusal.get_or_insert(
                "Hermes row dump names no profile; original rows stay unbound".into(),
            );
        }
        self.order_messages();
        reader
            .rewind()
            .map_err(|error| ScanError::Input(serde_json::Error::io(error)))?;
        scan_row_dump(reader, |range, raw| {
            let Ok(value) = serde_json::from_slice(raw) else {
                return items.push(
                    range,
                    ItemOrder {
                        sort: vec![3],
                        ..Default::default()
                    },
                    raw,
                );
            };
            let row_key = key(&value);
            let line = Line::of(&value);
            let known = matches!(
                line,
                Ok(Line::Row {
                    table: "sessions" | "messages",
                    ..
                })
            ) && row_key.is_some();
            let mut order = Vec::new();
            let time = |row: &Json, field: &str| {
                row.get(field)
                    .and_then(crate::time::epoch_seconds)
                    .map(crate::time::SourceTime::unix_ms)
            };
            let newest_at = match line {
                Ok(Line::Schema { .. }) => {
                    order.push(0);
                    None
                }
                Ok(Line::Row {
                    table: "sessions",
                    row,
                }) => {
                    order.push(1);
                    let id = database_session(row, "id").unwrap_or_default();
                    order.extend_from_slice(
                        &self.order.get(&id).copied().unwrap_or(0).to_be_bytes(),
                    );
                    order.extend_from_slice(id.as_bytes());
                    time(row, "started_at").max(time(row, "ended_at"))
                }
                Ok(Line::Row {
                    table: "messages",
                    row,
                }) => {
                    order.push(2);
                    let sid = database_session(row, "session_id").unwrap_or_default();
                    order.extend_from_slice(
                        &self.order.get(&sid).copied().unwrap_or(0).to_be_bytes(),
                    );
                    order.extend_from_slice(&(sid.len() as u64).to_be_bytes());
                    order.extend_from_slice(sid.as_bytes());
                    let n = row["id"].as_i64().unwrap_or(i64::MAX);
                    order.extend_from_slice(&(n as u64 ^ (1u64 << 63)).to_be_bytes());
                    time(row, "timestamp")
                }
                _ => {
                    order.push(3);
                    None
                }
            };
            items.push(
                range,
                ItemOrder {
                    sort: order,
                    replace: if known { row_key.as_deref() } else { None },
                    newest_at,
                },
                raw,
            )
        })?;
        Ok(stats)
    }
    fn header(&mut self, _: Option<&[u8]>, sink: &mut Sink<'_>) -> Result<Header, String> {
        superseded(
            sink.records,
            self.superseded
                .iter()
                .map(|(table, count)| (table.as_str(), *count)),
        );
        // A refused dump has no rows that replace earlier versions.
        Ok(if self.refusal.is_none() && self.rows_seen {
            Header::RepeatedConversations
        } else {
            Header::Present
        })
    }
    fn item(
        &mut self,
        bytes: &[u8],
        sink: &mut Sink<'_>,
        _: &mut dyn ExportState,
    ) -> Result<(), String> {
        let value = decode_row_dump_line(bytes)?;
        let kind = value.str("t").unwrap_or("?");
        if let Some(reason) = &self.refusal {
            sink.records.record(kind, &RecordOutcome::skipped(reason));
            return Ok(());
        }
        let (table, row) = match Line::read(&value, sink.records) {
            Err(outcome) => {
                sink.records.record(kind, &outcome);
                return Ok(());
            }
            Ok(Line::Schema { .. }) => {
                sink.records.record("schema", &RecordOutcome::Used);
                return Ok(());
            }
            Ok(Line::Gone { table }) => {
                sink.records
                    .record(table, &RecordOutcome::skipped(GONE_SKIPPED));
                return Ok(());
            }
            Ok(Line::Row { table, row }) => (table, row),
        };
        match table {
            "sessions" => {
                if row.get("model_config").is_some_and(|v| !v.is_null())
                    && model_config(row).is_none()
                {
                    sink.records.field_fault(
                        table,
                        "unreadable model_config, branch information unavailable",
                    );
                }
                let Some(raw) = database_session(row, "id") else {
                    sink.records.record(
                        table,
                        &RecordOutcome::unreadable(
                            "Hermes session ID must be a nonempty string or integer",
                        ),
                    );
                    return Ok(());
                };
                let Some(id) = self.sid(&raw) else {
                    return Err("invalid Hermes session identity".into());
                };
                let facts = self
                    .sessions
                    .get(&raw)
                    .ok_or("missing Hermes session facts")?;
                sink.records.fields("sessions", row, &SESSION_FIELDS);
                let parent = self.parent(&raw);
                if !facts.messages
                    && !facts.system
                    && parent
                        .as_ref()
                        .is_some_and(|(_, kind)| *kind == LinkKind::Continuation)
                {
                    sink.records.record(
                        table,
                        &RecordOutcome::skipped(
                            "empty compression intermediary; parents use its nearest stored source",
                        ),
                    );
                    return Ok(());
                }
                let mut session = Session::new(id.clone(), facts.kind);
                if let Some(title) = text(row, "title").filter(|title| title.trim() != "New chat") {
                    session.offer_title(&title, TitleSource::Generated);
                }
                if let Some(cwd) = text(row, "cwd") {
                    session.offer_cwd(&cwd);
                }
                session.git_branch = text(row, "git_branch");
                let started = row.get("started_at").and_then(crate::time::epoch_seconds);
                if let (Some(cwd), Some(remote)) = (native(row, "cwd"), native(row, "git_remote")) {
                    sink.out.directories.push(DirectoryStatement::inside(
                        &cwd,
                        started.map(|at| at.timestamp()),
                        RepositoryIdentity::of_remote(&remote),
                    ));
                }

                session.set_time(started);
                sink.out.sessions.push(session);
                sink.push_event(unknown_time_event(
                    id.clone(),
                    "session_metadata",
                    None,
                    row.clone(),
                ));
                let mut limits: Vec<String> = Vec::new();
                if facts.messages && (!facts.activity_known || facts.leaf.is_none()) {
                    sink.push_event(unknown_time_event(
                        id.clone(),
                        if facts.activity_known {
                            "active_path_empty"
                        } else {
                            "active_path_unknown"
                        },
                        None,
                        Json::Null,
                    ));
                }
                if row.get("source").is_some_and(|value| {
                    !matches!(value.as_str(), Some("cli" | "subagent" | "tool"))
                }) {
                    limits.push("unrecognized source; default session kind is main".into());
                }
                if row
                    .get("model")
                    .is_some_and(|value| !value.is_null() && !value.is_string())
                {
                    limits.push("model is not text; no model assigned".into());
                }
                for field in ["started_at", "ended_at"] {
                    if row.get(field).is_some_and(|value| {
                        !value.is_null() && crate::time::epoch_seconds(value).is_none()
                    }) {
                        limits.push(format!(
                            "{field} epoch seconds unreadable; time remains unknown"
                        ));
                    }
                }
                if !limits.is_empty() {
                    sink.push_event(unknown_time_event(
                        id.clone(),
                        "hermes_session_diagnostic",
                        None,
                        serde_json::json!({"reason":limits}),
                    ));
                }
                if let Some((parent, kind)) = parent
                    && let Some(parent_id) = self.sid(&parent)
                {
                    // A live fork/spawn parent can have advanced since the child
                    // began. Its present leaf is not a supplied branch point.
                    let branch_point = self
                        .sessions
                        .get(&parent)
                        .filter(|_| kind == LinkKind::Continuation)
                        .and_then(|facts| {
                            facts.leaf.clone().or_else(|| {
                                facts.system.then(|| self.mid(&parent, "system")).flatten()
                            })
                        });
                    sink.out.links.push(Link {
                        branch_point,
                        ..Link::new(
                            kind,
                            parent_id,
                            id.clone(),
                            "Hermes parent_session_id/model_config/end_reason",
                        )
                    });
                }
                if let Some(prompt) = text(row, "system_prompt") {
                    sink.push_message(
                        polylogue_model::IdKind::Native,
                        message::system(
                            self.mid(&raw, "system").ok_or("invalid system identity")?,
                            id.clone(),
                            prompt,
                        ),
                    );
                }
                if let Some(end) = text(row, "end_reason") {
                    sink.push_event(Event {
                        after: facts.leaf.clone(),
                        ..Event::new(
                            Some(id),
                            "session_end",
                            row.get("ended_at").and_then(crate::time::epoch_seconds),
                            serde_json::json!({"end_reason":end}),
                        )
                    });
                }
                sink.records.record(table, &RecordOutcome::Used);
            }
            "messages" => {
                let Some(key) = key(&value) else {
                    sink.records.record(
                        table,
                        &RecordOutcome::unreadable("Hermes message has no row key"),
                    );
                    return Ok(());
                };
                let selected = self
                    .selected
                    .get(&key)
                    .ok_or("missing Hermes message key")?;
                if selected.seed.is_none() {
                    let reason = message::role(row)
                        .err()
                        .unwrap_or_else(|| "Hermes message is not an object".to_owned());
                    sink.records
                        .record(table, &RecordOutcome::unreadable(reason));
                    return Ok(());
                }
                let (Some(raw), Some(id), Some(_)) =
                    (&selected.session, &selected.id, selected.number)
                else {
                    sink.records.record(
                        table,
                        &RecordOutcome::unreadable(
                            "Hermes message needs a string or integer session ID and integer insertion ID",
                        ),
                    );
                    return Ok(());
                };
                let Some(facts) = self.sessions.get(raw) else {
                    sink.records.record(
                        table,
                        &RecordOutcome::skipped("Hermes message has no owning session"),
                    );
                    return Ok(());
                };
                let sid = self.sid(raw).ok_or("invalid message session")?;
                sink.records.fields("messages", row, &message::FIELDS);
                match message::parse(row, id.clone(), sid.clone(), facts.model.clone()) {
                    Ok((mut message, diagnostics)) => {
                        message.parent = selected
                            .previous
                            .clone()
                            .or_else(|| facts.system.then(|| self.mid(raw, "system")).flatten());
                        for (kind, data) in diagnostics {
                            sink.push_event({
                                Event {
                                    after: Some(id.clone()),
                                    ..Event::new(
                                        Some(sid.clone()),
                                        kind,
                                        message.source_time(),
                                        data,
                                    )
                                }
                            });
                        }
                        sink.push_message(polylogue_model::IdKind::Native, message);
                        if facts.activity_known && facts.leaf.as_ref() == Some(id) {
                            sink.push_event(unknown_time_event(
                                sid,
                                "active_leaf",
                                Some(id.clone()),
                                Json::Null,
                            ));
                        }
                        sink.records.record(table, &RecordOutcome::Used);
                    }
                    Err(reason) => sink
                        .records
                        .record(table, &RecordOutcome::unreadable(reason)),
                }
            }
            "schema_version" => sink.records.record(table, &RecordOutcome::Used),
            _ => {
                sink.records.unknown_table(table, table, row);
                sink.records.record(
                    table,
                    &RecordOutcome::skipped("Hermes auxiliary row stays in the stored input"),
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
