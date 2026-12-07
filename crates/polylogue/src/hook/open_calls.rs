//! The tool calls a harness has open, read incrementally from the hook
//! spool capture writes: which session (and subagent) a calling tool call
//! belongs to.
use super::spool::{self, ProcessKey};
use command_surface::{AgentSession, CallerEvidence, Harness, HookIdentity};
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
    calls: BTreeMap<String, HookIdentity>,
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

impl OpenCalls {
    pub fn new(directory: PathBuf) -> Self {
        Self {
            directory,
            processes: Mutex::default(),
        }
    }

    pub fn identity(&self, caller: &CallerEvidence) -> Option<HookIdentity> {
        let pid = caller.harness_pid?;
        let key = ProcessKey::for_pid(pid);
        self.identity_for_key(&key, caller)
    }

    pub(super) fn identity_for_key(
        &self,
        key: &ProcessKey,
        caller: &CallerEvidence,
    ) -> Option<HookIdentity> {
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
        selected.filter(|identity| {
            caller
                .harness
                .as_ref()
                .is_none_or(|harness| identity.session.harness == *harness)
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
        // authorship, decided once for every harness; a provider with no
        // rule there names no one.
        let session = event
            .session_id
            .or(event.payload.session_id)
            .and_then(|native| {
                let harness = super::Harness::parse(&event.provider)?;
                let root =
                    polylogue_model::SessionId::parse(&format!("{}:{native}", harness.origin()))
                        .ok()?;
                let session = super::event_session::session_for(
                    super::EventUse::Authorship,
                    harness,
                    root,
                    agent.as_deref(),
                )?;
                AgentSession::new(
                    Harness::new(session.origin().as_str().to_owned())?,
                    session.native().to_string(),
                )
            });
        let identity = session.map(|session| HookIdentity {
            harness_pid: event.harness_pid,
            tool_call_id: tool.clone(),
            session,
            agent_id: None,
        });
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
