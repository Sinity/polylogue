//! Claude Code's side files: what the tool keeps beside its transcripts.
//! Each file is read whole and becomes events on the session its path or
//! fields name, citing the file's bytes, which the blob store keeps as the
//! input. Project memory is read as a document. Plans are stored
//! without a session; sessions name their plan by `slug`
//! (a `plan` event from the transcript).

use polylogue_model::JsonExt;
/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart =
    crate::origin::ParserPart::new("claude-code-side-files", 3);

use super::{ORIGIN, session_id};
use crate::document::Sink;
use crate::lines::Record;
use crate::locations::{Location, SessionIn, SideFile, SideKind, at, claude_code_side_file};
use crate::parse::{DocumentParser, Output, Parse, Parser};
use crate::time;
use crate::{RecordOutcome, Records};
use polylogue_model::{Event, Json, Link, LinkKind, Session, SessionId, SessionKind, TitleSource};
use std::path::Path;

/// Every side file the reader below reads, relative to the tool's directory.
/// A subagent's `agent-<id>.meta.json` is filed under the session above
/// `subagents`; a tool result there was too large for the transcript.
pub(crate) const SIDE_FILES: [Location; 10] = [
    Location {
        session: Some((ORIGIN, SessionIn::FileStemBefore(1, AGENT))),
        ..at("todos/*.json", SideKind::TodoList)
    },
    at("tasks/*/*.json", SideKind::Task).session_directory(ORIGIN, 1),
    at(
        "projects/*/*/subagents/agent-*.meta.json",
        SideKind::AgentMetadata,
    )
    .session_directory(ORIGIN, 2),
    at(
        "projects/*/*/subagents/workflows/*/agent-*.meta.json",
        SideKind::AgentMetadata,
    )
    .session_directory(ORIGIN, 2),
    at("jobs/*/state.json", SideKind::BackgroundJob),
    at("jobs/*/timeline.jsonl", SideKind::BackgroundJob),
    at("file-history/*/*", SideKind::FileHistory).session_directory(ORIGIN, 1),
    at("projects/*/*/tool-results/*", SideKind::ToolOutput).session_directory(ORIGIN, 2),
    at("plans/*.md", SideKind::Plan),
    at("projects/*/memory/*", SideKind::Memory),
];

/// What a todo list's name has between its session and the agent that
/// kept it.
const AGENT: &str = "-agent-";

pub(crate) const SIDE_LOCATIONS: &[&str] = &{
    let mut patterns = [""; SIDE_FILES.len()];
    let mut n = 0;
    while n < patterns.len() {
        patterns[n] = SIDE_FILES[n].pattern;
        n += 1;
    }
    patterns
};

pub(crate) const HISTORY_LOCATIONS: &[&str] = &["history.jsonl"];

pub(crate) fn recognize_side(path: &Path, _head: &crate::document::Head<'_>) -> bool {
    claude_code_side_file(path).is_some()
}

pub(crate) fn open_side(path: &Path) -> Option<Parse> {
    Some(Parse::Document(Box::new(SideReader::at(path)?)))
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

struct SideReader {
    side: SideFile,
    name: String,
}

impl SideReader {
    fn at(path: &Path) -> Option<Self> {
        Some(Self {
            side: claude_code_side_file(path)?,
            name: path.file_name()?.to_str()?.to_owned(),
        })
    }
}

/// One event on `session` citing the whole file.
fn file_event(
    session: Option<SessionId>,
    kind: &str,
    data: Json,
    len: usize,
    out: &mut Output,
) -> RecordOutcome {
    if session.is_none() {
        return RecordOutcome::unreadable("session ID in the path is empty");
    }
    out.push_event(Event {
        range: Some((0, len as u64)),
        ..Event::new(session, kind.to_owned(), None, data)
    });
    RecordOutcome::Used
}

fn json(bytes: &[u8]) -> Result<Json, RecordOutcome> {
    serde_json::from_slice(crate::document::after_byte_order_mark(bytes))
        .map_err(|e| RecordOutcome::unreadable(format!("malformed JSON: {e}")))
}

impl DocumentParser for SideReader {
    /// Each event cites the whole file and snapshots report its size, so the
    /// parser sees every stored byte; its JSON kinds skip the mark to decode.
    fn strips_byte_order_mark(&self) -> bool {
        false
    }

    fn document(&self, bytes: &[u8], sink: &mut Sink<'_>) {
        let len = bytes.len();
        let name = self.name.as_str();
        let session = self.side.session.clone();
        let (kind, outcome) = match self.side.kind {
            SideKind::TodoList => (
                "todos",
                match json(bytes) {
                    // The list belongs to the agent that kept it: the
                    // subagent's own session when one did.
                    Ok(v) => {
                        let stem = name.strip_suffix(".json").unwrap_or(name);
                        let keeper = match stem.split_once(AGENT) {
                            Some((main, agent)) if agent != main => {
                                session_id(&format!("agent-{agent}"))
                            }
                            _ => session,
                        };
                        file_event(keeper, "todo_list", v, len, sink.out)
                    }
                    Err(d) => d,
                },
            ),
            SideKind::Task => (
                "task",
                match json(bytes) {
                    Ok(v) => file_event(session, "task", v, len, sink.out),
                    Err(d) => d,
                },
            ),
            // Type and description only, as an event: the transcript owns
            // the session's kind and title, so a meta file read before or
            // after it never changes them.
            SideKind::AgentMetadata => (
                "subagent_meta",
                match json(bytes) {
                    Ok(v) => {
                        let agent = session_id(name.strip_suffix(".meta.json").unwrap_or(name));
                        spawn_link(agent.clone(), session, &v, sink.out);
                        file_event(agent, "subagent_meta", v, len, sink.out)
                    }
                    Err(d) => d,
                },
            ),
            SideKind::BackgroundJob if name == "state.json" => {
                ("job_state", job_state(bytes, len, sink.out))
            }
            SideKind::BackgroundJob => (
                "job_timeline",
                RecordOutcome::skipped(
                    "a job's state changes; its state.json names the session, the bytes stay stored",
                ),
            ),
            SideKind::FileHistory => {
                let (hash, version) = name.split_once("@v").unwrap_or((name, ""));
                let data = serde_json::json!({
                    "backup": name, "path_hash": hash, "version": version, "size": len,
                });
                (
                    "file_snapshot",
                    file_event(session, "file_snapshot", data, len, sink.out),
                )
            }
            SideKind::ToolOutput => {
                // The file is named by the tool call (`toolu_…`, `call_…`)
                // or the background task (`b…`) whose output it holds. A
                // result names it by path (`persistedOutputPath`).
                let reference = name.rsplit_once('.').map_or(name, |(s, _)| s);
                let call = (reference.starts_with("toolu_") || reference.starts_with("call_"))
                    .then_some(reference);
                let data = crate::tool_output::facts(name, call, len);
                (
                    "tool_output_file",
                    file_event(session, "tool_output_file", data, len, sink.out),
                )
            }
            SideKind::Plan => (
                "plan",
                RecordOutcome::skipped(
                    "a plan names no session; sessions name their plan by slug (plan event)",
                ),
            ),
            // Memory: the documents reader takes the files it can read.
            _ => (
                "memory",
                RecordOutcome::skipped("no text document reader for this memory file"),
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
    let Some(sid) = v.text("sessionId").map(str::to_owned) else {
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
        s.offer_start(at);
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
        out.links.push(Link::new(
            LinkKind::Resume,
            parent,
            id.clone(),
            "resumeSessionId",
        ));
    }
    file_event(Some(id), "background_job", v, len, out)
}

/// The spawn link a subagent's meta file states: the call that started it,
/// in the parent agent it names or else the session it was filed under.
fn spawn_link(child: Option<SessionId>, session: Option<SessionId>, v: &Json, out: &mut Output) {
    let Some(call) = v.str("toolUseId") else {
        return;
    };
    let parent = match v.str("parentAgentId") {
        Some(agent) => session_id(&format!("agent-{agent}")),
        None => session,
    };
    let (Some(parent), Some(child)) = (parent, child) else {
        return;
    };
    if parent == child {
        return;
    }
    out.links.push(Link {
        call_id: Some(call.to_owned()),
        ..Link::new(LinkKind::Spawn, parent, child, "toolUseId")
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
        out.push_event(Event {
            range: Some(record.range()),
            ..Event::new(
                Some(session),
                "prompt_history",
                v.get("timestamp").and_then(crate::time::epoch_millis),
                v.clone(),
            )
        });
        RecordOutcome::Used
    }
}

#[cfg(test)]
mod tests;
