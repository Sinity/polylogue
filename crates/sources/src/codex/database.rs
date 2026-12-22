//! Codex SQLite databases, parsed from their stored row-dump records.
//! Lines are a schema line, row lines `{t, k, r}` and gone lines
//! `{t, k, gone}`.
//!
//! What becomes rows: thread names, kinds and settings (`threads`), spawn
//! edges (`thread_spawn_edges`), goals (`thread_goals`) and memories
//! (`stage1_outputs`). History contributes independent thread membership.
//! The rollout remains the source of conversation content.

use polylogue_model::JsonExt;
/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("codex-database", 3);

use super::session_id;
use crate::fields::{ExpectedType as T, Fields, Rule};
use crate::lines::{NoState, Record};
use crate::parse::{Output, Parse, Parser};
use crate::row_dump::{GONE_SKIPPED, Line};
use crate::time;
use crate::{RecordOutcome, Records};
use polylogue_model::{Event, Json, Link, LinkKind, Session, SessionKind, TitleSource};
use std::path::Path;

/// The databases captured, by file name prefix (`state_5.sqlite`). Codex's
/// diagnostic log databases are not captured.
const DATABASES: &[&str] = &["state_", "goals_", "memories_", "queue_", "thread_history_"];

/// Codex's SQLite home: `sqlite_home` in `$CODEX_HOME/config.toml`, then
/// `$CODEX_SQLITE_HOME`, then `$CODEX_HOME` (Codex's `config_toml.rs`).
pub const ROOT: crate::origin::Root = crate::origin::Root {
    env: Some("CODEX_SQLITE_HOME"),
    default: ".codex",
};

pub(crate) const SQLITE_HOME: crate::origin::RootSetting = crate::origin::RootSetting {
    root: ROOT,
    file_root: super::ROOT,
    file: "config.toml",
    key: "sqlite_home",
    otherwise: super::ROOT,
};

pub(crate) const LOCATIONS: &[&str] = &[
    "state_*.sqlite",
    "thread_history_*.sqlite",
    "goals_*.sqlite",
    "memories_*.sqlite",
    "queue_*.sqlite",
];

const HISTORY: &[&str] = &["thread_items", "thread_history_projection_state"];

pub(crate) fn rows(path: &Path) -> crate::origin::DatabaseRows {
    use crate::origin::DatabaseRows;
    if database(path).is_some_and(|name| name.starts_with("thread_history_")) {
        DatabaseRows::Membership {
            tables: HISTORY,
            column: "thread_id",
        }
    } else {
        DatabaseRows::All
    }
}

/// The database a file is, or the database its row dump is of.
fn database(path: &Path) -> Option<&str> {
    let name = path.file_name()?.to_str()?;
    let db = name.strip_suffix(".jsonl").unwrap_or(name);
    let stem = db.strip_suffix(".sqlite")?;
    DATABASES
        .iter()
        .any(|p| stem.starts_with(p) && stem[p.len()..].bytes().all(|b| b.is_ascii_digit()))
        .then_some(db)
}

/// Recognizes a row dump file; the database itself is never parsed.
pub fn recognize(path: &Path, head: &crate::document::Head<'_>) -> bool {
    let head = head.bytes;
    path.extension().is_some_and(|e| e == "jsonl")
        && database(path).is_some()
        && crate::document::starts_object_lines(head)
}

/// Whether `path` is a database this origin exports.
pub(crate) fn is_database(path: &Path) -> bool {
    path.extension().is_some_and(|e| e == "sqlite") && database(path).is_some()
}

pub fn is_row_dump(path: &Path) -> bool {
    is_database(path) || recognize(path, &crate::document::Head::new(b"{"))
}

pub fn open(path: &Path) -> Option<Parse> {
    is_row_dump(path).then(|| Parse::Lines(Box::new(Database)))
}

pub(crate) struct Database;

fn row_session(row: &Json, field: &str) -> Option<polylogue_model::SessionId> {
    row.text(field).and_then(session_id)
}

static THREAD_FIELDS: Fields = Fields::new(
    "thread",
    &[
        ("id", Rule::Read(T::String)),
        ("name", Rule::Read(T::String)),
        ("title", Rule::Read(T::String)),
        ("first_user_message", Rule::Read(T::String)),
        ("agent_nickname", Rule::Read(T::String)),
        ("cwd", Rule::Read(T::String)),
        ("git_branch", Rule::Read(T::String)),
        ("cli_version", Rule::Read(T::String)),
        ("thread_source", Rule::Read(T::String)),
        ("source", Rule::Read(T::String)),
        ("created_at_ms", Rule::Read(T::Number)),
        ("created_at", Rule::Read(T::Number)),
        ("git_sha", Rule::Read(T::String)),
        // The thread's own record of how it ran, kept as its `thread_facts`
        // event: a thread known only from this table has them nowhere else.
        ("model", Rule::Read(T::String)),
        ("reasoning_effort", Rule::Read(T::String)),
        ("tokens_used", Rule::Read(T::Number)),
        ("agent_role", Rule::Read(T::String)),
        ("agent_path", Rule::Read(T::String)),
        ("rollout_path", Rule::Read(T::String)),
        ("archived", Rule::Read(T::Number)),
    ],
);

/// The thread columns kept in its `thread_facts` event.
const THREAD_FACTS: [&str; 8] = [
    "model",
    "reasoning_effort",
    "tokens_used",
    "agent_role",
    "agent_path",
    "agent_nickname",
    "rollout_path",
    "archived",
];
static EDGE_FIELDS: Fields = Fields::new(
    "spawn_edge",
    &[
        ("parent_thread_id", Rule::Read(T::String)),
        ("child_thread_id", Rule::Read(T::String)),
    ],
);
static EVENT_FIELDS: Fields = Fields::new(
    "thread_event",
    &[("", Rule::Kept("complete captured row in the event data"))],
);

impl Parser for Database {
    type ParserState = NoState;

    fn kind(&self, v: &Json) -> String {
        if v.get("schema").is_some() {
            return "schema".into();
        }
        let t = v.text("t").unwrap_or("?");
        if v.get("gone").is_some() {
            format!("{t}/gone")
        } else {
            t.to_owned()
        }
    }

    fn parse_record(
        &self,
        _: &mut NoState,
        record: Record<'_>,
        v: &Json,
        out: &mut Output,
        records: &mut Records,
    ) -> RecordOutcome {
        let (table, row) = match Line::read(v, records) {
            Err(outcome) => return outcome,
            Ok(Line::Schema { .. }) => return RecordOutcome::Used,
            Ok(Line::Gone { .. }) => return RecordOutcome::skipped(GONE_SKIPPED),
            Ok(Line::Row { table, row }) => (table, row),
        };
        match table {
            "threads" => {
                records.fields("threads", row, &THREAD_FIELDS);
                let Some(id) = row_session(row, "id") else {
                    return RecordOutcome::unreadable("thread row without an ID");
                };
                let kind = if row.text("thread_source") == Some("subagent")
                    || row
                        .text("source")
                        .is_some_and(|s| s.contains("\"subagent\""))
                {
                    SessionKind::Subagent
                } else {
                    SessionKind::Main
                };
                let mut s = Session::new(id, kind);
                if let Some(name) = row.text("name") {
                    s.offer_title(name, TitleSource::Generated);
                }
                // Codex fills `title` with the whole first prompt until a
                // thread is named; that copy is not a title, and the derived
                // title is its first line.
                if let Some(title) = row
                    .text("title")
                    .filter(|title| Some(*title) != row.text("first_user_message"))
                {
                    s.offer_title(title, TitleSource::Summary);
                }
                if let Some(nick) = row.text("agent_nickname") {
                    s.offer_title(nick, TitleSource::AgentName);
                }
                if let Some(cwd) = row.text("cwd") {
                    s.offer_cwd(cwd);
                }
                if let Some(b) = row.text("git_branch") {
                    s.git_branch = Some(b.to_owned());
                }
                if let Some(v) = row.text("cli_version") {
                    s.tool_version = Some(v.to_owned());
                }
                if let Some(sha) = row.text("git_sha") {
                    s.git_commit = Some(sha.to_owned());
                }
                let mut facts: serde_json::Map<String, Json> = THREAD_FACTS
                    .iter()
                    .filter_map(|name| {
                        let value = row.get(*name).filter(|v| !v.is_null())?;
                        let value = match (*name, value) {
                            // SQLite stores the flag as an integer.
                            ("archived", Json::Number(n)) => Json::Bool(n.as_i64() != Some(0)),
                            _ => value.clone(),
                        };
                        Some(((*name).to_owned(), value))
                    })
                    .collect();
                // A catalog entry is independent evidence even without optional facts.
                facts.insert("thread_id".into(), row["id"].clone());
                {
                    out.push_event(Event {
                        range: Some(record.range()),
                        ..Event::new(
                            Some(s.id.clone()),
                            "thread_facts",
                            None,
                            Json::Object(facts),
                        )
                    });
                }
                if let Some(at) = row
                    .get("created_at_ms")
                    .and_then(time::epoch_millis)
                    .or_else(|| row.get("created_at").and_then(time::epoch_seconds))
                {
                    s.offer_start(at);
                }
                out.sessions.push(s);
                RecordOutcome::Used
            }
            "thread_spawn_edges" => {
                records.fields("thread_spawn_edges", row, &EDGE_FIELDS);
                let (Some(parent), Some(child)) = (
                    row_session(row, "parent_thread_id"),
                    row_session(row, "child_thread_id"),
                ) else {
                    return RecordOutcome::unreadable("spawn edge without both threads");
                };
                out.links.push(Link::new(
                    LinkKind::Spawn,
                    parent,
                    child,
                    "thread_spawn_edges",
                ));
                RecordOutcome::Used
            }
            "thread_goals" | "stage1_outputs" => {
                records.fields(table, row, &EVENT_FIELDS);
                let Some(session) = row_session(row, "thread_id") else {
                    return RecordOutcome::unreadable("row without a thread ID");
                };
                let (kind, at) = if table == "thread_goals" {
                    (
                        "goal",
                        row.get("updated_at_ms").and_then(time::epoch_millis),
                    )
                } else {
                    (
                        "memory",
                        row.get("generated_at").and_then(time::epoch_seconds),
                    )
                };
                out.push_event(Event {
                    range: Some(record.range()),
                    ..Event::new(Some(session), kind, at, row.clone())
                });
                RecordOutcome::Used
            }
            name if HISTORY.contains(&name) => {
                let Some(session) = row_session(row, "thread_id") else {
                    return RecordOutcome::unreadable("history row without a thread ID");
                };
                out.push_event(Event {
                    range: Some(record.range()),
                    ..Event::new(
                        Some(session),
                        "thread_history",
                        None,
                        serde_json::json!({"table":name,"thread_id":row["thread_id"]}),
                    )
                });
                RecordOutcome::Used
            }
            "thread_turns" | "thread_realtime_items" => RecordOutcome::skipped(
                "derived from the rollout, which is parsed; kept in the stored row dump",
            ),
            _ => {
                records.unknown_table(table, table, row);
                RecordOutcome::skipped("kept in the stored row dump; not indexed")
            }
        }
    }
}

#[cfg(test)]
mod tests;
