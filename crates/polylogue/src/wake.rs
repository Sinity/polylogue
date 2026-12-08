//! Who may wake or start a session on their own behalf: the operator at a
//! command line on this machine, or an agent session on this machine
//! (docs/session-control.md, who may wake a session). The transport decides
//! it once, from the calling process; a variable in the caller's
//! environment, a terminal it opened, or a session an MCP call names for
//! itself is a claim, and a claim alone never counts.
//!
//! - **The operator** is a command-line caller with a controlling terminal
//!   and no harness, whose process runs in a scope: a login session or an
//!   application the operator started (a terminal emulator's window). A
//!   service's processes (a script's unit, the remote gateway and every
//!   shell it runs) stay in their service's cgroup, so a pseudo-terminal
//!   they open does not make them the operator.
//! - **An agent session** is a caller whose nearest harness ancestor is a
//!   live process the harness's own record names as running that session:
//!   for Claude Code its per-process registry record, checked as the inbox
//!   checks it; for other harnesses the process the session's recorded hook
//!   events name. The harness process must be an ancestor of the calling
//!   process as `/proc` shows it now: a harness variable (`CLAUDE_PID`, a
//!   session variable) may say where to look, never be the evidence. A
//!   subagent's call runs in its parent session's process, so that
//!   process's record names the parent; when the call carries its tool-call
//!   ID (every MCP call), the harness's hook record of the call names the
//!   subagent. A Claude Code command line carries none, so it is decided,
//!   and authored, as the parent session.
//! - Anything else is refused with the reason, and so is any request over
//!   HTTP, from the browser extension or from the desktop application.
//!
//! This holds for callers that reach Polylogue through its own interfaces.
//! A process already running arbitrary commands as the same user can pass
//! as either (a terminal in a scope, a registry record or hook event naming
//! its own process) and can reach sessions without Polylogue anyway; the
//! page says so.
use crate::hook::open_calls::HookCall;
use command_surface::{CallerEvidence, HookIdentity};
use polylogue_model::authorship::{Authorship, Channel as Via};
use polylogue_model::live::ProcessIdentity;
use polylogue_model::{Author, SessionId};
use polylogue_reading::operation::Wake;
use std::path::Path;

#[cfg(test)]
mod tests;

/// What a caller's claim is checked against.
pub(crate) struct Checks<'a> {
    /// The calling process as the transport observed it (the socket's
    /// peer), whose ancestors are read from `/proc`.
    pub calling_process: Option<u32>,
    /// Claude Code's per-process registry.
    pub registry: &'a Path,
    pub host: &'a crate::inbox::Host<'a>,
    /// The harness process a session's recorded hook events name.
    pub root_of: &'a dyn Fn(&SessionId) -> Option<ProcessIdentity>,
}

/// Whether the caller whose process showed `caller`, with the open tool
/// call `hook` its harness recorded for the call and the computed
/// `authorship`, may wake or start a session.
pub(crate) fn decide(
    caller: &CallerEvidence,
    hook: Option<&HookCall>,
    authorship: &Authorship,
    checks: &Checks<'_>,
) -> Wake {
    if !matches!(authorship.via, Via::Cli | Via::Mcp) {
        return Wake::Refused(format!("a request by {} may not", authorship.via.as_str()));
    }
    match &authorship.author {
        Author::Operator if authorship.via == Via::Cli => operator(caller),
        Author::Agent(Some(session)) => agent(caller, hook, session, checks),
        author => Wake::Refused(format!(
            "the caller ({author}) is neither the operator at a terminal nor an identified agent session"
        )),
    }
}

/// The operator: a terminal, in a scope rather than a service.
fn operator(caller: &CallerEvidence) -> Wake {
    match caller.unit.as_deref() {
        Some(unit) if unit.ends_with(".scope") => Wake::Operator,
        Some(unit) => Wake::Refused(format!(
            "its process has a terminal but runs in the service {unit} (a script, or a shell the remote gateway runs), not in a login session or an application's scope"
        )),
        None => Wake::Refused("its process has a terminal but its scope could not be read".into()),
    }
}

/// An agent session: its nearest harness ancestor is a live process the
/// harness's own record names as running the session (for a subagent's
/// call, the session whose process runs it).
fn agent(
    caller: &CallerEvidence,
    hook: Option<&HookCall>,
    session: &SessionId,
    checks: &Checks<'_>,
) -> Wake {
    let refused = |why: &str| Wake::Refused(format!("{session}: {why}"));
    // Gathering takes the harness process from `CLAUDE_PID` when it finds
    // no harness ancestor (a caller reparented to init, or whose parent
    // exited); only an observed ancestor counts.
    let Some(pid) = caller.harness_pid else {
        return refused(
            "no harness process among the caller's ancestors runs it; a harness variable alone is a claim",
        );
    };
    if !checks
        .calling_process
        .is_some_and(|process| descends_from(process, pid))
    {
        return refused(&format!(
            "the harness process {pid} is not among the calling process's ancestors; a harness variable alone is a claim"
        ));
    }
    // A subagent's call runs in its parent session's process; the harness's
    // hook record of the call names the subagent and that process's
    // session. Without a hook call (a Claude Code command line, which
    // carries no tool-call ID) `session` is already the process's session.
    let running = hook
        .filter(|hook| {
            hook.identity.harness_pid == pid
                && hook_author(&hook.identity).as_ref() == Some(session)
        })
        .and_then(|hook| SessionId::parse(&hook.process_session.to_string()).ok())
        .unwrap_or_else(|| session.clone());
    let named = if running.origin().as_str() == crate::hook::Harness::ClaudeCode.origin() {
        crate::inbox::record(checks.registry, pid, checks.host)
            .is_some_and(|record| record.session == running.native().as_str())
    } else {
        (checks.host.identity)(pid)
            .is_some_and(|process| (checks.root_of)(&running).as_ref() == Some(&process))
    };
    if named {
        Wake::Agent(session.to_string())
    } else {
        refused(&format!(
            "the harness process {pid} among the caller's ancestors is not recorded by its harness as running {running}"
        ))
    }
}

/// Whether `ancestor` is an ancestor of the live process `process`, by the
/// parents `/proc` shows now.
fn descends_from(process: u32, ancestor: u32) -> bool {
    let mut seen = std::collections::BTreeSet::new();
    let mut pid = process;
    while pid > 1 && seen.insert(pid) {
        let Some(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat"))
            .ok()
            .and_then(|line| crate::live_events::parse_stat(&line))
        else {
            return false;
        };
        if stat.ppid == ancestor {
            return true;
        }
        pid = stat.ppid;
    }
    false
}

/// The session a hook identity makes the author: a subagent's own, or the
/// session's.
fn hook_author(hook: &HookIdentity) -> Option<SessionId> {
    let native = match hook.agent_id.as_deref() {
        Some(agent) if !agent.is_empty() => format!("agent-{agent}"),
        _ => hook.session.native.clone(),
    };
    SessionId::parse(&format!("{}:{native}", hook.session.harness.as_str())).ok()
}
