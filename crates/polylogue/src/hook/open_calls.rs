//! The tool calls a harness has open, read incrementally from the hook
//! spool capture writes: which session (and subagent) a calling tool call
//! belongs to.
use super::spool::{self, ProcessKey};
use command_surface::{
    AgentSession, Author, Authorship, CallerEvidence, Harness, HookIdentity, Via,
};
use polylogue_model::LockExt as _;
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, BufRead, BufReader, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::Mutex,
};

pub struct OpenCalls {
    directory: PathBuf,
    processes: Mutex<BTreeMap<ProcessKey, Process>>,
}

#[derive(Default)]
struct Process {
    opened: bool,
    files: BTreeMap<PathBuf, Cursor>,
    calls: BTreeMap<String, OpenCall>,
}

/// Whose an open tool call is.
#[derive(Clone)]
enum OpenCall {
    /// The session its hook event belongs to for authorship.
    Session(HookCall),
    /// A call of `harness` whose session no rule decides: a subagent of a
    /// harness with no subagent rule, or one whose ID names no session.
    Undecided(Harness),
}

impl OpenCall {
    fn harness(&self) -> &Harness {
        match self {
            Self::Session(call) => &call.identity.session.harness,
            Self::Undecided(harness) => harness,
        }
    }
}

#[derive(Default)]
struct Cursor {
    facts: Option<polylogue_store::FileFacts>,
    offset: u64,
}

#[derive(Deserialize)]
struct Event {
    event: String,
    #[serde(default)]
    at_ns: Option<serde_json::Value>,
    harness_pid: u32,
    #[serde(default)]
    harness_start: Option<u64>,
    provider: String,
    #[serde(default)]
    session_id: Option<String>,
    #[serde(default)]
    tool_use_id: Option<String>,
    #[serde(default)]
    agent_id: Option<String>,
    #[serde(default)]
    payload: Payload,
}

#[derive(Default, Deserialize)]
struct Payload {
    session_id: Option<String>,
    tool_use_id: Option<String>,
    agent_id: Option<String>,
}

/// The harness's hook record of an open tool call.
#[derive(Clone, Debug)]
pub struct HookCall {
    /// The session the call belongs to for authorship: a subagent's own.
    pub identity: HookIdentity,
    /// The session the event names, whose process runs the call: a
    /// subagent's parent.
    pub process_session: AgentSession,
}

/// Who a call is by ([`OpenCalls::author`]).
pub struct CallAuthor {
    pub authorship: Authorship,
    /// The session `self` names for the call.
    pub session: Option<AgentSession>,
    /// The harness's open tool call that decided it.
    pub hook: Option<HookCall>,
}

impl OpenCalls {
    pub fn new(directory: PathBuf) -> Self {
        Self {
            directory,
            processes: Mutex::default(),
        }
    }

    /// The author of a call from `caller` arriving `via`, with the open
    /// tool call of its harness applied, and the session `self` names for
    /// it. A subagent's call that names its tool call is the subagent's; a
    /// call whose session no rule decides is the agent of its harness with
    /// no session, never the session its process started under (nor, for
    /// want of a harness, the operator). The hook identity that decided it,
    /// if one did, comes with it.
    pub fn author(&self, caller: &CallerEvidence, via: Via) -> CallAuthor {
        let open = caller
            .harness_pid
            .and_then(|pid| self.open_call(&ProcessKey::for_pid(pid), caller));
        let mut hook = None;
        let authorship = match open {
            Some(OpenCall::Session(call)) => {
                let authorship = command_surface::author_of(caller, via, Some(&call.identity));
                hook = Some(call);
                authorship
            }
            Some(OpenCall::Undecided(harness)) => {
                let undecided = CallerEvidence {
                    harness: Some(harness),
                    session: None,
                    call_session: None,
                    ambiguous_harness: false,
                    ..caller.clone()
                };
                return CallAuthor {
                    authorship: command_surface::author_of(&undecided, via, None),
                    session: None,
                    hook: None,
                };
            }
            // No open call: the caller named no tool call, or its harness
            // recorded none. Under Claude Code this is every command line:
            // the harness exports no tool-call ID to the commands it runs,
            // and several subagents' calls can be open in one process at
            // once, so neither the process tree nor the time ties a command
            // to its call. The environment's session, the process's (for a
            // subagent, its parent), is the author.
            None => command_surface::author_of(caller, via, None),
        };
        let session = match &authorship.author {
            Author::Agent(session) => Some(session.clone()),
            _ => caller.session.clone(),
        };
        CallAuthor {
            authorship,
            session,
            hook,
        }
    }

    #[cfg(test)]
    pub(super) fn identity(&self, caller: &CallerEvidence) -> Option<HookIdentity> {
        self.identity_for_key(&ProcessKey::for_pid(caller.harness_pid?), caller)
    }

    #[cfg(test)]
    pub(super) fn identity_for_key(
        &self,
        key: &ProcessKey,
        caller: &CallerEvidence,
    ) -> Option<HookIdentity> {
        match self.open_call(key, caller)? {
            OpenCall::Session(call) => Some(call.identity),
            OpenCall::Undecided(_) => None,
        }
    }

    fn open_call(&self, key: &ProcessKey, caller: &CallerEvidence) -> Option<OpenCall> {
        let tool = caller.tool_call_id.as_ref()?;
        let mut processes = self.processes.locked();
        let process = processes.entry(key.clone()).or_default();
        if !process.read(&self.directory, key).ok()? {
            // The active file was replaced or truncated. Rebuild the open
            // calls from the complete lines still present.
            *process = Process::default();
            if !process.read(&self.directory, key).ok()? {
                return None;
            }
        }
        let selected = process.calls.get(tool).cloned();
        selected.filter(|call| {
            caller
                .harness
                .as_ref()
                .is_none_or(|harness| call.harness() == harness)
        })
    }
}

impl Process {
    fn read(&mut self, directory: &Path, key: &ProcessKey) -> io::Result<bool> {
        let pid = key.pid();
        let primary = spool::path(directory, key);
        let mut paths = vec![primary.clone()];
        // Include fallback `{pid}.ndjson` and any pre-upgrade `{pid}-{seg}.ndjson`
        // files present during a live binary switch. When `key` carries a
        // process start time, events from legacy files are accepted only when
        // their recorded `harness_start` matches so PID reuse never leaks
        // prior open calls.
        let fallback = directory.join(format!("{pid}.ndjson"));
        if fallback != primary && fallback.exists() {
            paths.push(fallback);
        }
        if !self.opened {
            match spool::legacy_segments(directory, pid) {
                Ok(segments) => {
                    for seg in segments {
                        paths.push(spool::legacy_segment_path(directory, pid, seg));
                    }
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error),
            }
        } else {
            for existing in self.files.keys() {
                if !paths.contains(existing) {
                    paths.push(existing.clone());
                }
            }
        }

        let mut events = Vec::new();
        for path in paths {
            let is_primary = path == primary;
            let required_start = if is_primary { None } else { key.start() };
            let cursor = self.files.entry(path.clone()).or_default();
            if !cursor.read(&path, pid, required_start, &mut events)? {
                return Ok(false);
            }
        }
        // Both installed hook versions can be in flight during a switch.
        // Their original records carry the observation time across layouts.
        events.sort_by_key(|event| {
            event
                .at_ns
                .as_ref()
                .and_then(|at| {
                    at.as_str()
                        .and_then(|text| text.parse::<i128>().ok())
                        .or_else(|| at.as_i64().map(i128::from))
                })
                .unwrap_or(i128::MIN)
        });
        for event in events {
            self.observe(event);
        }
        self.opened = true;
        Ok(true)
    }

    fn observe(&mut self, event: Event) {
        let tool = event.tool_use_id.or(event.payload.tool_use_id);
        let agent = event.agent_id.or(event.payload.agent_id);
        // The author of a tool call is the session the event belongs to for
        // authorship, decided once for every harness. A call of a known
        // harness whose session that rule does not decide stays open as
        // undecided, so its author is not taken from the calling process.
        let harness = super::Harness::parse(&event.provider);
        let agent_session = |session: &polylogue_model::SessionId| {
            AgentSession::new(
                Harness::new(session.origin().as_str().to_owned())?,
                session.native().to_string(),
            )
        };
        let decided = harness
            .zip(event.session_id.or(event.payload.session_id))
            .and_then(|(harness, native)| {
                let root =
                    polylogue_model::SessionId::parse(&format!("{}:{native}", harness.origin()))
                        .ok()?;
                let session = super::event_session::session_for(
                    super::EventUse::Authorship,
                    harness,
                    root.clone(),
                    agent.as_deref(),
                )?;
                Some((agent_session(&session)?, agent_session(&root)?))
            });
        let identity = match decided {
            Some((session, process_session)) => Some(OpenCall::Session(HookCall {
                identity: HookIdentity {
                    harness_pid: event.harness_pid,
                    tool_call_id: tool.clone(),
                    session,
                    agent_id: None,
                },
                process_session,
            })),
            None => harness
                .and_then(|harness| Harness::new(harness.origin().to_owned()))
                .map(OpenCall::Undecided),
        };
        match event.event.as_str() {
            "SessionStart" | "SessionEnd" => {
                self.calls.clear();
            }
            "PreToolUse" => {
                if let (Some(tool), Some(identity)) = (tool, identity) {
                    self.calls.insert(tool, identity);
                }
            }
            "PostToolUse" | "PostToolUseFailure" | "ToolUseCancelled" => {
                if let Some(tool) = tool {
                    self.calls.remove(&tool);
                }
            }
            _ => {}
        }
    }
}

impl Cursor {
    fn read(
        &mut self,
        path: &Path,
        pid: u32,
        required_start: Option<u64>,
        events: &mut Vec<Event>,
    ) -> io::Result<bool> {
        let file = match File::open(path) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return Ok(self.facts.is_none());
            }
            Err(error) => return Err(error),
        };
        let facts = polylogue_store::FileFacts::of(&file.metadata()?);
        if let Some(old) = self.facts {
            if old == facts {
                return Ok(true);
            }
            if old.device != facts.device || old.inode != facts.inode || facts.size <= old.size {
                return Ok(false);
            }
        }
        let mut input = BufReader::new(file);
        input.seek(SeekFrom::Start(self.offset))?;
        let mut line = Vec::new();
        loop {
            line.clear();
            let bytes = input.read_until(b'\n', &mut line)?;
            if bytes == 0 || line.last() != Some(&b'\n') {
                break;
            }
            self.offset += bytes as u64;
            if let Ok(event) = serde_json::from_slice::<Event>(&line)
                && event.harness_pid == pid
                && required_start.is_none_or(|start| event.harness_start.is_none_or(|s| s == start))
            {
                events.push(event);
            }
        }
        self.facts = Some(facts);
        Ok(true)
    }
}

#[cfg(test)]
mod tests;
