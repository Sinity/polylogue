//! Which channel an act reaches a session through now. One pure function,
//! [`channel`], decides from the act, the session's live state and what
//! the installed harness is known to support; its answer is also the
//! availability shown before acting. A channel is never chosen by trying
//! one and falling back: when the chosen channel fails, the delivery
//! records `not_sent` and the caller may choose again.
//!
//! What each harness offers is declared once, in [`HARNESSES`]: the hook
//! events that accept context, the synchronous permission hook, the
//! headless resume and the control protocol a hosted session runs on. The
//! hook command and the act handlers and `help channels` read these declarations.

use super::LiveState;
use serde::{Deserialize, Serialize};

#[cfg(test)]
mod tests;

/// Something done to an existing session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionAct {
    /// An addressed message; `live` refuses rather than resuming a session
    /// that is not running.
    Send { live: bool },
    /// A signal rule's notice. A notice never starts or resumes a session.
    Notice,
    /// Approve, deny or choose for a pending request, or ahead of one.
    Answer,
    /// Stop the current turn.
    Interrupt,
    /// The harness's own resume.
    Resume,
}

stored_names! {
    /// How an act reaches a session.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Channel {
        /// A control connection Polylogue holds (a hosted session).
        Protocol => "protocol",
        /// The harness's next context-accepting hook event, through the
        /// mailbox; for an answer, its synchronous permission hook.
        Hook => "hook",
        /// A headless run of the harness's own resume command.
        Resume => "resume",
        /// The session's own inbox: Claude Code's messaging socket, or the
        /// thread queue of Codex's shared app-server. It starts a turn in an
        /// idle session; Claude Code's also adds a message to a running turn
        /// at its next tool result.
        Inbox => "inbox",
        /// The browser extension, which writes a turn into a web chat's page.
        Browser => "browser",
    }
}

stored_names! {
    /// The control protocol a hosted session of a harness runs on.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum HostProtocol {
        /// Codex's shared app-server (JSON-RPC over its control socket): the
        /// app-server keeps the thread, so Polylogue reconnects to it.
        CodexAppServer => "codex_app_server",
        /// Claude Code's `--print` stream-json input and output with control
        /// requests, held by a `polylogue internal host` process.
        ClaudeStreamJson => "claude_stream_json",
        /// The Agent Client Protocol over stdio, held by a `polylogue internal host`
        /// process.
        Acp => "acp",
    }
}

/// What a hook event says about the session, which decides what the hook
/// does at it, how long it may take and whether the harness waits for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HookRole {
    /// A session began or was taken up again: it is given its brief.
    SessionStart,
    /// The person's prompt, before the model reads it.
    Prompt,
    ToolStart,
    /// A tool's result, which the harness reads together with the hook's
    /// output.
    ToolEnd,
    /// A tool call that ended without a result.
    ToolFailure,
    /// The harness waits for a permission decision, which the hook may give.
    Permission,
    TurnEnd,
    SessionEnd,
    /// Recorded, and nothing else.
    Record,
}

/// One hook event of a harness.
#[derive(Debug, Clone, Copy)]
pub struct HookEvent {
    pub name: &'static str,
    pub role: HookRole,
    /// The harness version a probe confirmed the event in; it is registered
    /// only from that one on. `None` for an event every version has.
    pub since: Option<&'static str>,
}

impl HookEvent {
    /// Whether the harness accepts context here between steps: after a tool
    /// result and at a prompt, never before a tool runs.
    pub fn takes_mail(&self) -> bool {
        matches!(self.role, HookRole::Prompt | HookRole::ToolEnd)
    }

    /// Whether the harness reads what the hook prints, and so waits for it.
    pub fn answers(&self) -> bool {
        self.takes_mail() || matches!(self.role, HookRole::SessionStart | HookRole::Permission)
    }
}

/// An event every version of the harness has.
const fn event(name: &'static str, role: HookRole) -> HookEvent {
    HookEvent {
        name,
        role,
        since: None,
    }
}

/// An event the harness has from version `since` on.
const fn since(since: &'static str, name: &'static str, role: HookRole) -> HookEvent {
    HookEvent {
        name,
        role,
        since: Some(since),
    }
}

/// What one harness offers Polylogue's acts, as probed on its installed
/// versions.
#[derive(Debug, Clone, Copy)]
pub struct Harness {
    /// The origin name of its sessions.
    pub name: &'static str,
    /// The hook events `polylogue install` registers.
    pub hook_events: &'static [HookEvent],
    /// The program that runs it.
    pub program: &'static str,
    /// The arguments that resume a session in the harness's own terminal
    /// interface, when it can: `{id}` stands for the session's native ID.
    pub resume: Option<&'static [&'static str]>,
    /// The arguments that resume a session headlessly with a prompt, when it
    /// can: `{id}` stands for the session's native ID and `{text}` for the
    /// prompt.
    pub headless_resume: Option<&'static [&'static str]>,
    /// The arguments that open the harness's own fork of a session in its
    /// terminal interface: a new session sharing the source's history,
    /// which the harness's own files link to the source.
    pub fork: Option<&'static [&'static str]>,
    /// Whether the session with this native ID can be resumed on its own:
    /// a Claude Code subagent or sidechain cannot, its main session can.
    pub resumes_alone: fn(&str) -> bool,
    /// Whether a native ID is one this harness issues, so it may stand in
    /// its command line. The ID comes from imported file content; one it
    /// rejects is never put in a command.
    pub native_id: fn(&str) -> bool,
    /// The protocol its hosted sessions run on.
    pub host: Option<HostProtocol>,
    /// Its running sessions have an inbox that takes a message and wakes an
    /// idle session: Claude Code's messaging socket, Codex's thread queue.
    pub inbox: bool,
    /// Its inbox also hands a message to a running turn (Claude Code adds
    /// it at the turn's next tool result, or as the next prompt when the
    /// turn ends first), so a message never needs the harness's word on
    /// whether the session is idle. Codex's thread queue waits for the turn
    /// to end.
    pub inbox_in_turn: bool,
    /// The arguments that run it under a `polylogue internal host` process,
    /// for a protocol that needs one; `{id}` stands for the session ID the
    /// host gives it.
    pub host_arguments: Option<&'static [&'static str]>,
}

/// Every session of the harness can be resumed on its own.
fn every_session(_: &str) -> bool {
    true
}

/// A Claude Code subagent (`agent-<id>`) or sidechain (`<id>~side-<n>`)
/// lives inside its main session and is not resumed on its own.
fn claude_code_main_session(native: &str) -> bool {
    !native.starts_with("agent-") && !native.contains("~side-")
}

/// A UUID in its canonical hyphenated form, as Claude Code and Codex issue.
fn uuid(id: &str) -> bool {
    let bytes = id.as_bytes();
    bytes.len() == 36
        && bytes.iter().enumerate().all(|(i, b)| match i {
            8 | 13 | 18 | 23 => *b == b'-',
            _ => b.is_ascii_hexdigit(),
        })
}

/// A Hermes session ID (`20260506_061005_d5a35b@profile-default`): ASCII
/// letters, digits, `.`, `_`, `@` and `-`, starting with a letter or digit,
/// at most 128 bytes.
fn hermes_id(id: &str) -> bool {
    id.len() <= 128
        && id.bytes().next().is_some_and(|b| b.is_ascii_alphanumeric())
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'@' | b'-'))
}

/// A native ID refused for a harness's command line: it is not an ID the
/// harness issues, and could be read as an option.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{harness} session ID {id:?} is not one {harness} issues; it is not put in a command")]
pub struct UnsafeNativeId {
    pub harness: &'static str,
    pub id: String,
}

impl Harness {
    /// The declared hook event `name`.
    pub fn hook_event(&self, name: &str) -> Option<&'static HookEvent> {
        self.hook_events.iter().find(|event| event.name == name)
    }

    /// The synchronous hook event that may return a permission decision.
    pub fn permission_hook(&self) -> Option<&'static HookEvent> {
        self.hook_events
            .iter()
            .find(|event| event.role == HookRole::Permission)
    }

    /// Refuses a native ID this harness does not issue. An ID starting with
    /// `-` is always refused.
    pub fn check_native_id(&self, id: &str) -> Result<(), UnsafeNativeId> {
        if !id.starts_with('-') && (self.native_id)(id) {
            Ok(())
        } else {
            Err(UnsafeNativeId {
                harness: self.name,
                id: id.to_owned(),
            })
        }
    }

    /// The command that resumes the session `native` in the harness's
    /// terminal interface, or headlessly with `text` when it is given. `None`
    /// when the harness cannot, or the session is not resumed on its own;
    /// an error for a native ID the harness does not issue.
    pub fn resume_command(
        &self,
        native: &str,
        text: Option<&str>,
    ) -> Result<Option<Vec<String>>, UnsafeNativeId> {
        if !(self.resumes_alone)(native) {
            return Ok(None);
        }
        let arguments = match text {
            Some(_) => self.headless_resume,
            None => self.resume,
        };
        match arguments {
            Some(arguments) => self.command(arguments, Some(native), text),
            None => Ok(None),
        }
    }

    /// The command that opens the harness's own fork of the session
    /// `native` in its terminal interface. `None` when the harness has no
    /// fork or the session is not resumed on its own; an error for a native
    /// ID the harness does not issue.
    pub fn fork_command(&self, native: &str) -> Result<Option<Vec<String>>, UnsafeNativeId> {
        if !(self.resumes_alone)(native) {
            return Ok(None);
        }
        match self.fork {
            Some(arguments) => self.command(arguments, Some(native), None),
            None => Ok(None),
        }
    }

    /// The command line of `arguments` (this harness's `headless_resume` or
    /// `host_arguments`), with the session ID and the prompt in their
    /// places: `{id}` stands for the ID wherever it appears in a word,
    /// `{text}` for a whole word. `None` when the arguments name an ID and
    /// there is none; an error for an ID the harness does not issue.
    pub fn command(
        &self,
        arguments: &[&str],
        id: Option<&str>,
        text: Option<&str>,
    ) -> Result<Option<Vec<String>>, UnsafeNativeId> {
        if let Some(id) = id {
            self.check_native_id(id)?;
        }
        Ok(std::iter::once(Some(self.program.to_owned()))
            .chain(arguments.iter().map(|word| match *word {
                "{text}" => text.map(str::to_owned),
                word if word.contains("{id}") => id.map(|id| word.replace("{id}", id)),
                word => Some(word.to_owned()),
            }))
            .collect())
    }
}

use HookRole::{
    Permission, Prompt, Record, SessionEnd, SessionStart, ToolEnd, ToolFailure, ToolStart, TurnEnd,
};

/// Every harness acts can reach.
pub const HARNESSES: &[Harness] = &[
    Harness {
        name: "claude-code",
        hook_events: &[
            event("SessionStart", SessionStart),
            event("UserPromptSubmit", Prompt),
            event("PreToolUse", ToolStart),
            event("PostToolUse", ToolEnd),
            event("Notification", Record),
            event("Stop", TurnEnd),
            event("SubagentStop", Record),
            event("PreCompact", Record),
            event("SessionEnd", SessionEnd),
            // They carry the waits and stalls the live state reads: permission
            // requests, failed stops, subagent starts, questions. A failed call
            // ends with PostToolUseFailure in place of PostToolUse.
            since("2.1.316", "PostToolUseFailure", ToolFailure),
            since("2.1.316", "PermissionRequest", Permission),
            since("2.1.316", "PermissionDenied", Record),
            since("2.1.316", "StopFailure", Record),
            since("2.1.316", "SubagentStart", Record),
            since("2.1.316", "Elicitation", Record),
            // Not WorktreeCreate: a hook on it replaces Claude Code's own
            // worktree creation. FileChanged needs the files to watch.
            since("2.1.355", "ElicitationResult", Record),
            since("2.1.355", "PostCompact", Record),
            since("2.1.355", "CwdChanged", Record),
            since("2.1.355", "Setup", Record),
        ],
        program: "claude",
        resume: Some(&["--resume={id}"]),
        headless_resume: Some(&["--resume={id}", "-p", "--", "{text}"]),
        fork: Some(&["--resume={id}", "--fork-session"]),
        resumes_alone: claude_code_main_session,
        native_id: uuid,
        host: Some(HostProtocol::ClaudeStreamJson),
        // Permission prompts go to the host process.
        host_arguments: Some(&[
            "-p",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--include-hook-events",
            "--permission-prompts",
            "host",
            "--session-id={id}",
        ]),
        inbox: true,
        inbox_in_turn: true,
    },
    Harness {
        name: "codex",
        hook_events: &[
            event("SessionStart", SessionStart),
            event("UserPromptSubmit", Prompt),
            event("PreToolUse", ToolStart),
            event("PostToolUse", ToolEnd),
            event("Stop", TurnEnd),
            // Not PreModelRequest and PostModelRequest: they run at every model
            // request and repeat what the transcript holds.
            since("0.179.0", "PermissionRequest", Record),
            since("0.179.0", "PreCompact", Record),
            since("0.179.0", "PostCompact", Record),
            since("0.179.0", "SubagentStart", Record),
            since("0.179.0", "SubagentStop", Record),
            since("0.179.0", "Interrupt", Record),
            since("0.179.0", "SessionEnd", SessionEnd),
        ],
        program: "codex",
        resume: Some(&["resume", "--", "{id}"]),
        headless_resume: Some(&["exec", "resume", "--", "{id}", "{text}"]),
        fork: Some(&["fork", "--", "{id}"]),
        resumes_alone: every_session,
        native_id: uuid,
        host: Some(HostProtocol::CodexAppServer),
        host_arguments: None,
        inbox: true,
        inbox_in_turn: false,
    },
    Harness {
        name: "gemini-cli",
        hook_events: &[
            event("SessionStart", SessionStart),
            event("BeforeAgent", Prompt),
            event("BeforeTool", ToolStart),
            event("AfterTool", ToolEnd),
            event("AfterAgent", TurnEnd),
            event("Notification", Record),
            event("PreCompress", Record),
            event("SessionEnd", SessionEnd),
        ],
        program: "gemini",
        resume: Some(&["--resume={id}"]),
        headless_resume: None,
        fork: None,
        resumes_alone: every_session,
        native_id: uuid,
        host: Some(HostProtocol::Acp),
        host_arguments: Some(&["--acp"]),
        inbox: false,
        inbox_in_turn: false,
    },
    Harness {
        name: "hermes",
        // Hermes reads its hooks from its own `config.yaml`.
        hook_events: &[event("pre_llm_call", Prompt)],
        program: "hermes",
        resume: None,
        headless_resume: None,
        fork: None,
        resumes_alone: every_session,
        native_id: hermes_id,
        host: Some(HostProtocol::Acp),
        host_arguments: Some(&["acp"]),
        inbox: false,
        inbox_in_turn: false,
    },
];

/// The declaration of the harness named `name`.
pub fn harness(name: &str) -> Option<&'static Harness> {
    HARNESSES.iter().find(|h| h.name == name)
}

/// What is known about a session's harness: probed per installed version,
/// never assumed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Probe {
    /// The harness's origin name (`claude-code`, `codex`, ...).
    pub harness: String,
    /// Polylogue holds a control connection to the session.
    pub hosted: bool,
    /// The session has the hook installed, with context-accepting events:
    /// for a session whose inbox was found, its harness process has run
    /// Polylogue's hook (the hook spool, written as the hook runs);
    /// otherwise its recorded live events show it.
    pub hooks: bool,
    /// The installed harness asks the synchronous permission hook.
    pub permission_hook: bool,
    /// The harness has a headless resume command.
    pub headless_resume: bool,
    /// The session runs inside another session (a subagent): no channel
    /// addresses it on its own.
    pub subagent: bool,
    /// Its live state is settled: the index has caught up with the
    /// archive and its summary does not wait to be computed again, so its
    /// facts are computed from all its rows ([`resumable`]).
    pub settled: bool,
    /// The session's inbox was found now, from the harness's own live
    /// record: a Claude Code process that runs and names its messaging
    /// socket, or a Codex thread its app-server has loaded. The session
    /// runs, whatever the archive's lagging live state says.
    pub inbox: bool,
    /// Whether the harness says now that the session is idle (`Some(true)`)
    /// or in a turn (`Some(false)`): its own live record, read when the act
    /// is decided, not the archive's live state.
    pub idle: Option<bool>,
}

/// A session has stopped running, so a headless resume may start: its live
/// state is settled and not running. For a session that recorded live
/// events, the state comes from them. A settled session with no live events
/// recorded has a harness that records none (no hooks installed for it),
/// since its facts are computed from all its rows; its state comes from its
/// transcript's growth, which ends once the live window passes. A session
/// whose facts a recompute of the live tables emptied is never settled until
/// they are computed again, and no session is settled while the index
/// catches up (its hook events may not be read yet), so neither reads as
/// stopped by growth alone.
pub fn resumable(state: LiveState, settled: bool) -> bool {
    settled && !state.running()
}

stored_names! {
    /// Which rule refused an act a channel.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum RefusalReason {
        Unsupported => "unsupported",
        SessionNotLive => "session_not_live",
        SessionRunning => "session_running",
        SessionUnsettled => "session_unsettled",
    }
}

/// Why an act cannot reach a session now.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Refusal {
    pub reason: RefusalReason,
    pub detail: String,
}

fn refuse<T>(reason: RefusalReason, detail: String) -> Result<T, Refusal> {
    Err(Refusal { reason, detail })
}

/// The channel `act` takes to a session in `state` whose harness `probe`
/// describes; preference: protocol, hook, resume. A message to a running
/// session it does not host takes the session's inbox when that inbox also
/// reaches a running turn ([`Harness::inbox_in_turn`]), when the harness
/// says now that the session is idle (a hook would wait for a turn that may
/// never come), or when it has no hook; otherwise the hook, whose receipt
/// acknowledges the hand-over. A session whose inbox was found, or that
/// Polylogue hosts, runs, so it is never resumed, whatever its archived
/// state reads. A session whose live state is not settled may be running
/// whatever its state reads: a message takes a running session's channel,
/// and nothing resumes it.
///
/// This is the daemon's one answer to whether a session runs (the live
/// record, then the hosted connection, then settled live state), applied
/// to the readings `probe` carries: this crate does no I/O, so the daemon
/// takes the readings and passes them in rather than this function asking.
/// Whether a session runs, from the readings `probe` carries: its inbox was
/// found (the harness's own live record), Polylogue hosts it, or its live
/// state says so.
pub fn runs(state: LiveState, probe: &Probe) -> bool {
    state.running() || probe.inbox || probe.hosted
}

pub fn channel(act: SessionAct, state: LiveState, probe: &Probe) -> Result<Channel, Refusal> {
    let harness = &probe.harness;
    // A subagent's hooks fire inside its parent's process and its harness
    // offers no route that addresses it alone: an act would reach the
    // parent, or a resume of an ID the harness cannot resume.
    if probe.subagent {
        return refuse(
            RefusalReason::Unsupported,
            "the session is a subagent, which Polylogue cannot address on its own yet; act on its parent session".into(),
        );
    }
    let running_channel = |what: &str| {
        if probe.hosted {
            Ok(Channel::Protocol)
        } else if probe.hooks {
            Ok(Channel::Hook)
        } else {
            refuse(
                RefusalReason::Unsupported,
                format!("{harness} has no hook installed to take {what}"),
            )
        }
    };
    let unsettled = || {
        refuse(
            RefusalReason::SessionUnsettled,
            "its live state is not settled yet and it may be running; act again once it is".into(),
        )
    };
    match act {
        SessionAct::Send { live } => {
            let in_turn = self::harness(harness).is_some_and(|h| h.inbox_in_turn);
            if probe.inbox && !probe.hosted && (in_turn || probe.idle == Some(true) || !probe.hooks)
            {
                Ok(Channel::Inbox)
            } else if runs(state, probe) {
                running_channel("a message")
            } else if !resumable(state, probe.settled) {
                if probe.hosted || probe.hooks {
                    running_channel("a message")
                } else {
                    unsettled()
                }
            } else if live {
                refuse(
                    RefusalReason::SessionNotLive,
                    format!(
                        "the session is {}; a live send never resumes it",
                        state.as_str()
                    ),
                )
            } else if probe.headless_resume {
                Ok(Channel::Resume)
            } else {
                refuse(
                    RefusalReason::Unsupported,
                    format!("{harness} has no headless resume"),
                )
            }
        }
        SessionAct::Notice => {
            if runs(state, probe) {
                running_channel("a notice")
            } else {
                refuse(
                    RefusalReason::SessionNotLive,
                    format!(
                        "the session is {}; a notice never starts or resumes a session",
                        state.as_str()
                    ),
                )
            }
        }
        SessionAct::Answer => {
            if !state.running() {
                refuse(
                    RefusalReason::SessionNotLive,
                    format!(
                        "the session is {}; nothing waits for an answer",
                        state.as_str()
                    ),
                )
            } else if probe.hosted {
                Ok(Channel::Protocol)
            } else if probe.permission_hook {
                Ok(Channel::Hook)
            } else {
                refuse(
                    RefusalReason::Unsupported,
                    format!(
                        "{harness} offers no channel for answers to a session Polylogue does not host"
                    ),
                )
            }
        }
        SessionAct::Interrupt => {
            if !runs(state, probe) {
                refuse(
                    RefusalReason::SessionNotLive,
                    format!("the session is {}; no turn runs", state.as_str()),
                )
            } else if probe.hosted {
                Ok(Channel::Protocol)
            } else {
                refuse(
                    RefusalReason::Unsupported,
                    format!("{harness} can be interrupted only through a session Polylogue hosts"),
                )
            }
        }
        SessionAct::Resume => {
            if runs(state, probe) {
                refuse(
                    RefusalReason::SessionRunning,
                    format!(
                        "the session is {}",
                        if probe.inbox {
                            "running by its harness's own record"
                        } else if probe.hosted {
                            "hosted here"
                        } else {
                            state.as_str()
                        }
                    ),
                )
            } else if !resumable(state, probe.settled) {
                unsettled()
            } else if probe.headless_resume {
                Ok(Channel::Resume)
            } else {
                refuse(
                    RefusalReason::Unsupported,
                    format!("{harness} has no headless resume"),
                )
            }
        }
    }
}

/// The protocol a new session of `harness` is started and hosted on: what
/// `start`, a role start and a hand-off use.
pub fn host_protocol(harness: &str) -> Result<HostProtocol, Refusal> {
    match self::harness(harness) {
        Some(Harness {
            host: Some(protocol),
            ..
        }) => Ok(*protocol),
        Some(_) => refuse(
            RefusalReason::Unsupported,
            format!("{harness} has no control protocol Polylogue can host it through"),
        ),
        None => refuse(
            RefusalReason::Unsupported,
            format!("{harness} is not a harness Polylogue starts"),
        ),
    }
}

/// The probe of a session Polylogue observes through the harness's
/// declarations, its hook installed: what the channel table's observed
/// rows show.
pub fn declared_probe(harness: &Harness, hosted: bool) -> Probe {
    Probe {
        harness: harness.name.to_owned(),
        hosted,
        hooks: harness.hook_events.iter().any(HookEvent::takes_mail),
        permission_hook: harness.permission_hook().is_some(),
        headless_resume: harness.headless_resume.is_some(),
        subagent: false,
        settled: true,
        inbox: false,
        idle: None,
    }
}
