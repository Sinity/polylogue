//! The tool calls a harness has open, read incrementally from the hook
//! spool capture writes: which session (and subagent) a calling tool call
//! belongs to.
use super::spool;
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
    processes: Mutex<BTreeMap<u32, Process>>,
}

#[derive(Default)]
struct Process {
    opened: bool,
    active: Option<u64>,
    files: BTreeMap<Option<u64>, Cursor>,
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
        let tool = caller.tool_call_id.as_ref()?;
        let mut processes = self.processes.locked();
        let process = processes.entry(pid).or_default();
        if !process.read(&self.directory, pid).ok()? {
            // The active file was replaced or truncated. Rebuild the open
            // calls from the complete lines still present.
            *process = Process::default();
            if !process.read(&self.directory, pid).ok()? {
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
    fn read(&mut self, directory: &Path, pid: u32) -> io::Result<bool> {
        let current = spool::current(directory, pid);
        let mut segments = Vec::new();
        if (!self.opened && current != Some(0))
            || current
                .zip(self.active)
                .is_some_and(|(next, last)| next > last.saturating_add(1) || next < last)
        {
            match spool::segments(directory, pid) {
                Ok(files) => segments = files,
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error),
            }
        }
        segments.extend(self.active);
        segments.extend(current);
        segments.sort_unstable();
        segments.dedup();

        let mut events = Vec::new();
        for segment in std::iter::once(None).chain(segments.into_iter().map(Some)) {
            let path = segment.map_or_else(
                || directory.join(format!("{pid}.ndjson")),
                |number| spool::path(directory, pid, number),
            );
            let cursor = self.files.entry(segment).or_default();
            if !cursor.read(&path, pid, &mut events)? {
                return Ok(false);
            }
        }
        self.active = self
            .files
            .iter()
            .rev()
            .find_map(|(segment, cursor)| cursor.facts.and(*segment));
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
        let session = event
            .session_id
            .or(event.payload.session_id)
            .and_then(|native| AgentSession::new(Harness::new(event.provider)?, native));
        let identity = session.map(|session| HookIdentity {
            harness_pid: event.harness_pid,
            tool_call_id: tool.clone(),
            session,
            agent_id: event.agent_id.or(event.payload.agent_id),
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
    fn read(&mut self, path: &Path, pid: u32, events: &mut Vec<Event>) -> io::Result<bool> {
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
