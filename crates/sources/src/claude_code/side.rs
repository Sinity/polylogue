//! Claude Code's side files: what the tool keeps beside its transcripts.
//! Each file is read whole and becomes events on the session its path or
//! fields name, citing the file's bytes, which the blob store keeps as the
//! input. Files that name no session (plans, project memory) are stored
//! and accounted with the reason; sessions name their plan by `slug`
//! (a `plan` event from the transcript).

use polylogue_model::JsonExt;
/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart =
    crate::origin::ParserPart::new("claude-code-side-files", 3);

use super::session_id;
use crate::document::Sink;
use crate::lines::Record;
use crate::parse::{DocumentParser, Output, Parse, Parser};
use crate::time;
use crate::{RecordOutcome, Records};
use polylogue_model::{Event, Json, Link, LinkKind, Session, SessionKind, TitleSource};
use std::path::Path;

/// Every side file layout, relative to the tool's directory.
pub(crate) const SIDE_LOCATIONS: &[&str] = &[
    "todos/*.json",
    "tasks/*/*.json",
    "projects/*/*/subagents/agent-*.meta.json",
    "projects/*/*/subagents/workflows/*/agent-*.meta.json",
    "jobs/*/state.json",
    "jobs/*/timeline.jsonl",
    "file-history/*/*",
    "projects/*/*/tool-results/*",
    "plans/*.md",
    "projects/*/memory/*",
];

pub(crate) const HISTORY_LOCATIONS: &[&str] = &["history.jsonl"];

/// Which side file a path is, from its place in the tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SideFileKind {
    /// `todos/<session>.json` or `todos/<session>-agent-<agent>.json`.
    Todos {
        session: String,
        agent: Option<String>,
    },
    /// `tasks/<session>/<n>.json`: one task of the task list.
    Task { session: String },
    /// A subagent's `agent-<id>.meta.json`: its type, description and
    /// the call that spawned it; `session` is the directory above
    /// `subagents`, the spawning session unless `parentAgentId` names one.
    Meta {
        stem: String,
        session: Option<String>,
    },
    /// `jobs/<short>/state.json`: a background session's job.
    JobState,
    /// `jobs/<short>/timeline.jsonl`: the job's state changes.
    JobTimeline,
    /// `file-history/<session>/<hash>@v<n>`: a file's content before an edit.
    FileSnapshot { session: String, name: String },
    /// `projects/<project>/<session>/tool-results/<ref>`: a tool output too
    /// large for the transcript, named by its call or background task.
    ToolResult { session: String, name: String },
    /// `plans/<slug>.md`.
    Plan,
    /// `projects/<project>/memory/<file>`.
    Memory,
}

impl SideFileKind {
    pub fn from_path(path: &Path) -> Option<Self> {
        let name = path.file_name()?.to_str()?;
        let dirs: Vec<&str> = path
            .ancestors()
            .skip(1)
            .filter_map(|p| p.file_name()?.to_str())
            .take(4)
            .collect();
        let dir = |i: usize| dirs.get(i).copied();
        if let Some(at) = dirs
            .iter()
            .position(|d| *d == "subagents")
            .filter(|_| name.starts_with("agent-"))
        {
            return Some(SideFileKind::Meta {
                stem: name.strip_suffix(".meta.json")?.to_owned(),
                session: dir(at + 1).map(str::to_owned),
            });
        }
        match (dir(0), dir(1)) {
            (Some("todos"), _) => {
                let stem = name.strip_suffix(".json")?;
                Some(match stem.split_once("-agent-") {
                    Some((session, agent)) if agent != session => SideFileKind::Todos {
                        session: session.to_owned(),
                        agent: Some(agent.to_owned()),
                    },
                    Some((session, _)) => SideFileKind::Todos {
                        session: session.to_owned(),
                        agent: None,
                    },
                    None => SideFileKind::Todos {
                        session: stem.to_owned(),
                        agent: None,
                    },
                })
            }
            (Some(session), Some("tasks")) if name.ends_with(".json") => Some(SideFileKind::Task {
                session: session.to_owned(),
            }),
            (Some(_), Some("jobs")) if name == "state.json" => Some(SideFileKind::JobState),
            (Some(_), Some("jobs")) if name == "timeline.jsonl" => Some(SideFileKind::JobTimeline),
            (Some(session), Some("file-history")) => Some(SideFileKind::FileSnapshot {
                session: session.to_owned(),
                name: name.to_owned(),
            }),
            (Some("tool-results"), Some(session)) => Some(SideFileKind::ToolResult {
                session: session.to_owned(),
                name: name.to_owned(),
            }),
            (Some("plans"), _) if name.ends_with(".md") => Some(SideFileKind::Plan),
            (Some("memory"), Some(_)) if dir(2) == Some("projects") => Some(SideFileKind::Memory),
            _ => None,
        }
    }
}

pub(crate) fn recognize_side(path: &Path, _head: &crate::document::Head<'_>) -> bool {
    SideFileKind::from_path(path).is_some()
}

pub(crate) fn open_side(path: &Path) -> Option<Parse> {
    SideFileKind::from_path(path).map(|side| Parse::Document(Box::new(SideFile { side })))
}

fn is_history_file(path: &Path) -> bool {
    path.file_name().is_some_and(|n| n == "history.jsonl")
}

pub(crate) fn recognize_history(path: &Path, head: &crate::document::Head<'_>) -> bool {
    let head = head.bytes;
    is_history_file(path) && crate::document::starts_object_lines(head)
}

pub(crate) fn open_history(path: &Path) -> Option<Parse> {
    is_history_file(path).then(|| Parse::Lines(Box::new(History)))
}

struct SideFile {
    side: SideFileKind,
}

/// One event on `session` citing the whole file.
fn file_event(
    session: &str,
    kind: &str,
    data: Json,
    len: usize,
    out: &mut Output,
) -> RecordOutcome {
    let Some(session) = session_id(session) else {
        return RecordOutcome::unreadable("session ID in the path is empty");
    };
    out.push_event({
        let (at, time_accuracy) = crate::time::parts(None);
        Event {
            session: Some(session),
            kind: kind.to_owned(),
            at,
            at_quality: time_accuracy.quality,
            at_precision: time_accuracy.precision,
            at_until: time_accuracy.until,
            after: None,
            range: Some((0, len as u64)),
            data,
        }
    });
    RecordOutcome::Used
}

fn json(bytes: &[u8]) -> Result<Json, RecordOutcome> {
    serde_json::from_slice(crate::document::after_byte_order_mark(bytes))
        .map_err(|e| RecordOutcome::unreadable(format!("malformed JSON: {e}")))
}

impl DocumentParser for SideFile {
    /// Each event cites the whole file and snapshots report its size, so the
    /// parser sees every stored byte; its JSON kinds skip the mark to decode.
    fn strips_byte_order_mark(&self) -> bool {
        false
    }

    fn document(&self, bytes: &[u8], sink: &mut Sink<'_>) {
        let len = bytes.len();
        let (kind, outcome) = match &self.side {
            SideFileKind::Todos { session, agent } => (
                "todos",
                match json(bytes) {
                    // The list belongs to the agent that kept it: the
                    // subagent's own session when one did.
                    Ok(v) => {
                        let todo_session = agent
                            .as_deref()
                            .map(|a| format!("agent-{a}"))
                            .unwrap_or_else(|| session.clone());
                        file_event(&todo_session, "todo_list", v, len, sink.out)
                    }
                    Err(d) => d,
                },
            ),
            SideFileKind::Task { session } => (
                "task",
                match json(bytes) {
                    Ok(v) => file_event(session, "task", v, len, sink.out),
                    Err(d) => d,
                },
            ),
            // Type and description only, as an event: the transcript owns
            // the session's kind and title, so a meta file read before or
            // after it never changes them.
            SideFileKind::Meta { stem, session } => (
                "subagent_meta",
                match json(bytes) {
                    Ok(v) => {
                        spawn_link(stem, session.as_deref(), &v, sink.out);
                        file_event(stem, "subagent_meta", v, len, sink.out)
                    }
                    Err(d) => d,
                },
            ),
            SideFileKind::JobState => ("job_state", job_state(bytes, len, sink.out)),
            SideFileKind::JobTimeline => (
                "job_timeline",
                RecordOutcome::skipped(
                    "a job's state changes; its state.json names the session, the bytes stay stored",
                ),
            ),
            SideFileKind::FileSnapshot { session, name } => {
                let (hash, version) = name.split_once("@v").unwrap_or((name, ""));
                let data = serde_json::json!({
                    "backup": name, "path_hash": hash, "version": version, "size": len,
                });
                (
                    "file_snapshot",
                    file_event(session, "file_snapshot", data, len, sink.out),
                )
            }
            SideFileKind::ToolResult { session, name } => {
                // The file is named by the tool call (`toolu_…`, `call_…`)
                // or the background task (`b…`) whose output it holds. A
                // result names it by path (`persistedOutputPath`).
                let reference = name.rsplit_once('.').map_or(name.as_str(), |(s, _)| s);
                let call = (reference.starts_with("toolu_") || reference.starts_with("call_"))
                    .then_some(reference);
                let data = serde_json::json!({
                    "file": name, "ref": reference, "call_id": call, "size": len,
                });
                (
                    "tool_output_file",
                    file_event(session, "tool_output_file", data, len, sink.out),
                )
            }
            SideFileKind::Plan => (
                "plan",
                RecordOutcome::skipped(
                    "a plan names no session; sessions name their plan by slug (plan event)",
                ),
            ),
            SideFileKind::Memory => (
                "memory",
                RecordOutcome::skipped(
                    "project memory belongs to the project directory, not a session",
                ),
            ),
        };
        sink.records.record(kind, &outcome);
    }
}

/// A background job: the session it ran as, how it was named, where it
/// ran and which session it resumed.
fn job_state(bytes: &[u8], len: usize, out: &mut Output) -> RecordOutcome {
    let v = match json(bytes) {
        Ok(v) => v,
        Err(d) => return d,
    };
    let Some(sid) = v
        .str("sessionId")
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
    else {
        return RecordOutcome::unreadable("job state without a sessionId");
    };
    let sid = sid.as_str();
    let Some(id) = session_id(sid) else {
        return RecordOutcome::unreadable("session ID is not valid");
    };
    let mut s = Session::new(id.clone(), SessionKind::Main);
    s.mode = Some("bg".to_owned());
    if let Some(name) = v.str("name") {
        let source = match v.str("nameSource") {
            Some("user") => TitleSource::Custom,
            _ => TitleSource::Generated,
        };
        s.offer_title(name, source);
    }
    if let Some(cwd) = v.str("cwd") {
        s.offer_cwd(cwd);
    }
    if let Some(at) = v.get("createdAt").and_then(time::rfc3339) {
        s.offer_start(at.timestamp(), at.accuracy())
            .expect("decoded source time is valid");
    }
    if let Some(version) = v.str("cliVersion") {
        s.tool_version = Some(version.to_owned());
    }
    out.sessions.push(s);
    if let Some(parent) = v
        .str("resumeSessionId")
        .filter(|p| *p != sid)
        .and_then(session_id)
    {
        out.links.push(Link {
            kind: LinkKind::Resume,
            copies_prefix: false,
            reason: None,
            parent,
            child: id,
            branch_point: None,
            call_id: None,
            evidence: "resumeSessionId".to_owned(),
        });
    }
    file_event(sid, "background_job", v, len, out)
}

/// The spawn link a subagent's meta file states: the call that started it,
/// in the parent agent it names or else the session it was filed under.
fn spawn_link(stem: &str, session: Option<&str>, v: &Json, out: &mut Output) {
    let Some(call) = v.str("toolUseId") else {
        return;
    };
    let parent = match v.str("parentAgentId") {
        Some(agent) => session_id(&format!("agent-{agent}")),
        None => session.and_then(session_id),
    };
    let (Some(parent), Some(child)) = (parent, session_id(stem)) else {
        return;
    };
    if parent == child {
        return;
    }
    out.links.push(Link {
        kind: LinkKind::Spawn,
        copies_prefix: false,
        reason: None,
        parent,
        child,
        branch_point: None,
        call_id: Some(call.to_owned()),
        evidence: "toolUseId".to_owned(),
    });
}

/// `history.jsonl`: every prompt the operator typed, with its project and
/// time. Newer lines name their session.
struct History;

impl Parser for History {
    type ParserState = ();

    fn kind(&self, _value: &Json) -> String {
        "prompt".to_owned()
    }

    fn parse_record(
        &self,
        _carry: &mut (),
        record: Record<'_>,
        v: &Json,
        out: &mut Output,
        _records: &mut Records,
    ) -> RecordOutcome {
        let Some(object) = v.as_object() else {
            return RecordOutcome::unreadable("history line is not a JSON object");
        };
        let sid = match object.get("sessionId") {
            Some(Json::String(sid)) if !sid.is_empty() => sid.as_str(),
            None | Some(Json::Null) | Some(Json::String(_)) => {
                return RecordOutcome::skipped(
                    "written before the tool recorded session IDs; project and time stay in the stored bytes",
                );
            }
            Some(_) => return RecordOutcome::unreadable("session ID is not a string"),
        };
        let Some(session) = session_id(sid) else {
            return RecordOutcome::unreadable("session ID is not valid");
        };
        out.push_event({
            let (at, time_accuracy) =
                crate::time::parts(v.get("timestamp").and_then(crate::time::epoch_millis));
            Event {
                session: Some(session),
                kind: "prompt_history".to_owned(),
                at,
                at_quality: time_accuracy.quality,
                at_precision: time_accuracy.precision,
                at_until: time_accuracy.until,
                after: None,
                range: Some(super::range(record)),
                data: v.clone(),
            }
        });
        RecordOutcome::Used
    }
}

#[cfg(test)]
mod tests;
