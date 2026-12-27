//! The tool calls a harness has open, read incrementally from the hook
//! spool capture writes: which session (and subagent) a calling tool call
//! belongs to.
use super::spool::{self, ProcessKey};
use command_surface::{
    AgentSession, Author, Authorship, CallerEvidence, Harness, HookIdentity, Via,
};
use polylogue_model::live::channel::HookRole;
use polylogue_model::{LockExt as _, SessionId};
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
    primary: Cursor,
    fallback: Cursor,
    calls: BTreeMap<String, Open>,
    latest_start: Option<OpenCall>,
}

/// An open tool call and, for a shell call, the command it runs.
#[derive(Clone)]
struct Open {
    call: OpenCall,
    command: Option<String>,
}

/// Whose an open tool call is.
#[derive(Clone)]
enum OpenCall {
    /// The process changed session without restarting its MCP client.
    Started(AgentSession),
    /// The session its hook event belongs to for authorship.
    Session(HookCall),
    /// A call of `harness` whose session no rule decides: a subagent of a
    /// harness with no subagent rule, or one whose ID names no session.
    Undecided(Harness),
}

impl OpenCall {
    fn harness(&self) -> &Harness {
        match self {
            Self::Started(session) => &session.harness,
            Self::Session(call) => &call.identity.session.harness,
            Self::Undecided(harness) => harness,
        }
    }
}

#[derive(Default)]
struct Cursor {
    facts: Option<polylogue_store::FileFacts>,
    offset: u64,
    /// Only primary, lifetime-bound events can establish a mailbox.
    current: Option<CurrentSession>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum HookPresence {
    Main,
    IdleCodex,
    Subagent,
    Absent,
}

#[derive(Clone)]
struct CurrentSession {
    root: SessionId,
    main: bool,
    idle_codex: bool,
    at: Option<i128>,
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
    tool_name: Option<String>,
    #[serde(default)]
    tool_input: ToolInput,
}

#[derive(Default, Deserialize)]
struct ToolInput {
    command: Option<String>,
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

    /// Reuse the hook reader even before the archive has parsed the hook.
    /// A process that switched sessions must no longer vouch for the old one.
    pub(crate) fn current_hook(&self, session: &SessionId) -> HookPresence {
        let mut presence = HookPresence::Absent;
        for key in spool::live_processes(&self.directory) {
            if let Some(current) = self.current(&key)
                && &current.root == session
            {
                if current.main {
                    return if current.idle_codex {
                        HookPresence::IdleCodex
                    } else {
                        HookPresence::Main
                    };
                }
                // A child cannot receive mail for its parent, but the
                // parent process is still alive. Do not start another.
                presence = HookPresence::Subagent;
            }
        }
        presence
    }

    /// The process session, including when a subagent made the call.
    pub(crate) fn runs(
        &self,
        process: &polylogue_model::live::ProcessIdentity,
        session: &SessionId,
    ) -> bool {
        let key = ProcessKey::from_identity(process.pid, Some(process));
        self.current(&key)
            .is_some_and(|current| &current.root == session)
    }

    fn current(&self, key: &ProcessKey) -> Option<CurrentSession> {
        let mut processes = self.processes.locked();
        let process = processes.entry(key.clone()).or_default();
        if process.refresh(&self.directory, key).is_err() {
            *process = Process::default();
            return None;
        }
        let current = process.primary.current.as_ref()?;
        // A later PID-only write could be a switch. It cannot establish
        // a recipient, and we need another identified event to trust one.
        if let Some(fallback) = process.fallback.facts
            && fallback.mtime_ns >= current.at?
        {
            return None;
        }
        let id = crate::live_events::live_identity(key.pid())?;
        (key == &ProcessKey::from_identity(id.pid, Some(&id))).then(|| current.clone())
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
            .and_then(|pid| self.open_call(&ProcessKey::for_pid(pid), caller, via == Via::Mcp));
        let mut hook = None;
        let authorship = match open {
            Some(OpenCall::Started(session)) => {
                let current = CallerEvidence {
                    session: Some(session),
                    ..caller.clone()
                };
                command_surface::author_of(&current, via, None)
            }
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
            // No open call: the caller named no tool call and its command
            // matched no single open call, or its harness recorded none.
            // The environment's session, the process's (for a subagent,
            // its parent), is the author.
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
        match self.open_call(key, caller, false)? {
            OpenCall::Session(call) => Some(call.identity),
            OpenCall::Undecided(_) | OpenCall::Started(_) => None,
        }
    }

    /// The open call the caller runs under: the one its tool-call ID names,
    /// or, for a caller with no tool-call ID (a Claude Code command line:
    /// the harness exports none, and several subagents' calls can be open
    /// in one process at once), the one open shell call whose command is
    /// the caller's tool command. Several calls running the same command
    /// select none.
    fn open_call(&self, key: &ProcessKey, caller: &CallerEvidence, mcp: bool) -> Option<OpenCall> {
        // A PID without a lifetime cannot establish a new process session.
        let follow_start = mcp
            && key.start().is_some()
            && caller.call_session.is_none()
            && !caller.ambiguous_harness
            && caller.harness.is_some();
        if !follow_start && caller.tool_call_id.is_none() && caller.tool_command.is_none() {
            return None;
        }
        let mut processes = self.processes.locked();
        let process = processes.entry(key.clone()).or_default();
        if let Err(error) = process.refresh(&self.directory, key) {
            // A partial spool read cannot establish a session for a write.
            *process = Process::default();
            polylogue_store::log!(
                warning,
                "reading hook calls for process {}: {error}",
                key.pid()
            );
            return caller.harness.clone().map(OpenCall::Undecided);
        }
        let selected = match (&caller.tool_call_id, &caller.tool_command) {
            (Some(tool), _) => process.calls.get(tool).map(|open| open.call.clone()),
            (None, Some(command)) => {
                let mut running = process
                    .calls
                    .values()
                    .filter(|open| open.command.as_ref() == Some(command));
                match (running.next(), running.next()) {
                    (Some(open), None) => Some(open.call.clone()),
                    _ => None,
                }
            }
            (None, None) => None,
        };
        let selected = selected.or_else(|| {
            if follow_start {
                process.latest_start.clone()
            } else {
                None
            }
        });
        selected.filter(|call| {
            caller
                .harness
                .as_ref()
                .is_none_or(|harness| call.harness() == harness)
        })
    }
}

impl Process {
    fn refresh(&mut self, directory: &Path, key: &ProcessKey) -> io::Result<()> {
        if self.read(directory, key)? {
            return Ok(());
        }
        // The active file was replaced or truncated. Rebuild from the
        // complete lines still present, never from the old process state.
        *self = Self::default();
        if !self.read(directory, key)? {
            return Err(io::Error::other("hook spool changed during reread"));
        }
        Ok(())
    }

    fn read(&mut self, directory: &Path, key: &ProcessKey) -> io::Result<bool> {
        let pid = key.pid();
        let mut events = Vec::new();
        if !self
            .primary
            .read(&spool::path(directory, key), key, None, &mut events)?
        {
            return Ok(false);
        }
        if let Some(start) = key.start() {
            let fallback = spool::path(directory, &ProcessKey::Fallback(pid));
            if self.fallback.facts.is_some() || fallback.exists() {
                let lifetime = Lifetime {
                    start,
                    started_ns: crate::live_events::started_ns(start),
                };
                if !self
                    .fallback
                    .read(&fallback, key, Some(lifetime), &mut events)?
                {
                    return Ok(false);
                }
            }
        }
        // The process can write to either path if identity is temporarily
        // unavailable. Apply newly read events in observation order.
        // An untimed record is an ordering boundary in its own spool.
        for run in events.split_mut(|event| event.at().is_none()) {
            run.sort_by_key(Event::at);
        }
        for event in events {
            self.observe(event);
        }
        Ok(true)
    }

    fn observe(&mut self, event: Event) {
        let tool = event.tool_use_id.or(event.payload.tool_use_id);
        let command = (event.payload.tool_name.as_deref() == Some("Bash"))
            .then_some(event.payload.tool_input.command)
            .flatten();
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
                    tool_command: command.clone(),
                },
                process_session,
            })),
            None => harness
                .and_then(|harness| Harness::new(harness.origin().to_owned()))
                .map(OpenCall::Undecided),
        };
        let role = harness.and_then(|harness| super::role(harness, &event.event));
        match role {
            Some(HookRole::SessionStart | HookRole::SessionEnd) => {
                self.calls.clear();
                self.latest_start = identity.map(|call| match call {
                    OpenCall::Session(call) if role == Some(HookRole::SessionStart) => {
                        OpenCall::Started(call.process_session)
                    }
                    other => OpenCall::Undecided(other.harness().clone()),
                });
            }
            Some(HookRole::ToolStart) => {
                if let (Some(tool), Some(call)) = (tool, identity) {
                    self.calls.insert(tool, Open { call, command });
                }
            }
            Some(HookRole::ToolEnd | HookRole::ToolFailure) => {
                if let Some(tool) = tool {
                    self.calls.remove(&tool);
                }
            }
            _ => {}
        }
    }
}

/// The lifetime of an identified process, for events of its PID that a
/// hook recorded without the process's identity.
#[derive(Clone, Copy)]
struct Lifetime {
    /// Clock ticks after boot.
    start: u64,
    /// When it started, in wall-clock nanoseconds, if known.
    started_ns: Option<i128>,
}

impl Lifetime {
    /// An event recorded with a start time is this process's when the
    /// start matches. One recorded without belongs to this lifetime only
    /// when it was recorded after the process started; an earlier one, or
    /// one whose time cannot be compared, came from another process that
    /// had the PID, and stays unattributed.
    fn admits(self, event: &Event) -> bool {
        match event.harness_start {
            Some(start) => start == self.start,
            None => self
                .started_ns
                .zip(event.at())
                .is_some_and(|(started, at)| at >= started),
        }
    }
}

impl Event {
    fn current(&self, key: &ProcessKey) -> Option<CurrentSession> {
        let session = self.session_id.as_ref()?;
        let harness = super::Harness::parse(&self.provider)?;
        let role = super::role(harness, &self.event)?;
        if self.harness_pid != key.pid()
            || self.harness_start? != key.start()?
            || self.payload.session_id.as_ref()?
                != match harness {
                    super::Harness::Hermes => session.rsplit_once("@profile-")?.0,
                    _ => session.as_str(),
                }
            || role == HookRole::SessionEnd
        {
            return None;
        }
        let root =
            polylogue_model::SessionId::parse(&format!("{}:{session}", harness.origin())).ok()?;
        Some(CurrentSession {
            root,
            at: self.at(),
            idle_codex: harness == super::Harness::Codex && role == HookRole::TurnEnd,
            main: self.agent_id.is_none() && self.payload.agent_id.is_none(),
        })
    }

    fn at(&self) -> Option<i128> {
        self.at_ns.as_ref().and_then(|at| {
            at.as_str()
                .and_then(|text| text.parse::<i128>().ok())
                .or_else(|| at.as_i64().map(i128::from))
        })
    }
}

impl Cursor {
    fn read(
        &mut self,
        path: &Path,
        key: &ProcessKey,
        lifetime: Option<Lifetime>,
        events: &mut Vec<Event>,
    ) -> io::Result<bool> {
        use std::os::unix::fs::{MetadataExt as _, OpenOptionsExt as _};
        let file = match File::options()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)
        {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return Ok(self.facts.is_none());
            }
            Err(error) => return Err(error),
        };
        let meta = file.metadata()?;
        if !meta.is_file()
            || meta.uid() != rustix::process::geteuid().as_raw()
            || meta.mode() & 0o022 != 0
        {
            return Err(io::Error::other("untrusted hook spool"));
        }
        let facts = polylogue_store::FileFacts::of(&meta);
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
            if bytes == 0 {
                break;
            }
            if line.last() != Some(&b'\n') {
                self.current = None;
                break;
            }
            self.offset += bytes as u64;
            let event = serde_json::from_slice::<Event>(&line);
            if let Err(error) = &event {
                polylogue_store::log!(
                    warning,
                    "invalid hook record for process {} at byte {} ({:?})",
                    key.pid(),
                    self.offset,
                    error.classify()
                );
            }
            if lifetime.is_none()
                && !event.as_ref().is_ok_and(|event| {
                    matches!(
                        event.event.as_str(),
                        "SessionContext" | polylogue_sources::hook_spool::CONTEXT_EMITTED
                    )
                })
            {
                self.current = event.as_ref().ok().and_then(|event| event.current(key));
            }
            if let Ok(event) = event
                && event.harness_pid == key.pid()
                && event
                    .harness_start
                    .is_none_or(|start| key.start().is_none_or(|expected| start == expected))
                && lifetime.is_none_or(|lifetime| lifetime.admits(&event))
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
