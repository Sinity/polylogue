//! A running Claude Code session's own message inbox: the Unix socket its
//! harness process listens on. The harness keeps a registry file for each of
//! its processes (`<config>/sessions/<pid>.json`) naming the process, its
//! start time, the session it runs now, whether it is busy, and the socket.
//! The inbox is found from that record when a message is sent, and only
//! when the record is the live process's: the process runs, started when
//! the record says, in this boot; the record names this session (a process
//! that switched session names the new one); the socket has the harness's
//! own name and directory and belongs to this user. Writing checks the
//! socket's peer is that process.
//!
//! The socket answers nothing, not even to a held or refused message, so a
//! delivery through it is recorded as handed toward the session (`unknown`)
//! and reaches `in_conversation` only when the session's transcript shows it.

use polylogue_model::SessionId;
use polylogue_model::live::ProcessIdentity;
use serde_json::Value;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::Duration;

#[cfg(test)]
mod tests;

/// A session's inbox, as its harness process records it now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Inbox {
    pub socket: PathBuf,
    /// The harness process that listens on it.
    pub process: ProcessIdentity,
    /// The harness's own word on whether the session is idle now.
    pub idle: Option<bool>,
    /// The session's transcript, where a message the inbox took appears.
    pub transcript: Option<PathBuf>,
}

/// What the host says of a process and of this boot: how a record is
/// checked against the live system.
pub(crate) struct Host<'a> {
    pub identity: &'a dyn Fn(u32) -> Option<ProcessIdentity>,
    /// When this boot started, in milliseconds.
    pub booted_ms: Option<i64>,
    pub uid: u32,
    /// The directories the harness binds its messaging sockets in.
    pub socket_dirs: Vec<PathBuf>,
}

impl Host<'_> {
    pub(crate) fn this() -> Host<'static> {
        let uid = rustix::process::geteuid().as_raw();
        Host {
            identity: &crate::live_events::identity,
            booted_ms: crate::live_events::boot_time_ms(),
            uid,
            socket_dirs: vec![
                PathBuf::from(format!("/run/user/{uid}/cc-socks")),
                PathBuf::from("/tmp/cc-socks"),
                PathBuf::from(format!("/tmp/cc-socks-{uid}")),
            ],
        }
    }
}

/// The inbox of `session` from the harness registry in `registry` (Claude
/// Code's `sessions` directory), if a record there is its live process's.
pub(crate) fn find(registry: &Path, session: &SessionId, host: &Host<'_>) -> Option<Inbox> {
    if session.origin().as_str() != crate::hook::Harness::ClaudeCode.origin() {
        return None;
    }
    let native = session.native().as_str();
    std::fs::read_dir(registry)
        .ok()?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|e| e == "json"))
        .filter_map(|path| serde_json::from_slice::<Value>(&std::fs::read(path).ok()?).ok())
        .filter(|record| record["sessionId"] == native)
        .find_map(|record| live(&record, registry, host))
}

/// The inbox a registry record names, when it is the live process's.
fn live(record: &Value, registry: &Path, host: &Host<'_>) -> Option<Inbox> {
    let pid = u32::try_from(record["pid"].as_u64()?).ok()?;
    let started: u64 = record["procStart"].as_str()?.parse().ok()?;
    let process = (host.identity)(pid).filter(|process| process.start == started)?;
    // A record written before this boot names a process that is gone,
    // whatever process holds its pid now.
    if host
        .booted_ms
        .is_some_and(|booted| record["updatedAt"].as_i64().is_none_or(|at| at < booted))
    {
        return None;
    }
    let socket = PathBuf::from(record["messagingSocketPath"].as_str()?);
    if !harness_socket(&socket, pid, host) {
        return None;
    }
    let idle = match record["status"].as_str() {
        Some("idle") => Some(true),
        Some("busy") => Some(false),
        _ => None,
    };
    let native = record["sessionId"].as_str()?;
    let transcript = registry
        .parent()
        .and_then(|config| transcript(config, native));
    Some(Inbox {
        socket,
        process,
        idle,
        transcript,
    })
}

/// Whether `socket` is a messaging socket the harness process `pid` would
/// bind: `<pid>.sock` or `<pid>-<hex>.sock` in one of the harness's socket
/// directories, a socket owned by this user.
fn harness_socket(socket: &Path, pid: u32, host: &Host<'_>) -> bool {
    use std::os::unix::fs::{FileTypeExt as _, MetadataExt as _};
    let Some(stem) = socket
        .file_name()
        .and_then(|n| n.to_str())
        .and_then(|name| name.strip_suffix(".sock"))
    else {
        return false;
    };
    let pid = pid.to_string();
    let named = stem == pid
        || stem
            .strip_prefix(&pid)
            .and_then(|rest| rest.strip_prefix('-'))
            .is_some_and(|hex| !hex.is_empty() && hex.chars().all(|c| c.is_ascii_hexdigit()));
    let placed = socket
        .parent()
        .is_some_and(|dir| host.socket_dirs.iter().any(|known| known == dir));
    let owned = std::fs::symlink_metadata(socket)
        .is_ok_and(|meta| meta.file_type().is_socket() && meta.uid() == host.uid);
    named && placed && owned
}

/// The session's transcript under the harness's configuration directory:
/// `projects/<project>/<session>.jsonl`.
fn transcript(config: &Path, native: &str) -> Option<PathBuf> {
    std::fs::read_dir(config.join("projects"))
        .ok()?
        .filter_map(Result::ok)
        .map(|project| project.path().join(format!("{native}.jsonl")))
        .find(|path| path.is_file())
}

/// How long a write to the inbox may take before it is given up.
const WRITE_DEADLINE: Duration = Duration::from_secs(5);

/// Why a write to an inbox failed: before any byte was written (the
/// message is known not to have been sent), or after.
#[derive(Debug)]
pub(crate) enum SendError {
    NotSent(String),
    Unknown(String),
}

/// Writes one user message to the inbox, after checking that the process
/// on the other end of the socket is the harness process the record
/// names. `Ok` means the socket took the bytes; the harness may still hold
/// or refuse the message without saying so.
pub(crate) fn send(inbox: &Inbox, text: &str) -> Result<(), SendError> {
    let not_sent =
        |what: &str, error: &dyn std::fmt::Display| SendError::NotSent(format!("{what}: {error}"));
    let mut stream = crate::socket::connect(&inbox.socket)
        .map_err(|error| not_sent("the inbox socket refused the connection", &error))?;
    let peer = rustix::net::sockopt::socket_peercred(&stream)
        .map_err(|error| not_sent("the inbox socket's peer could not be read", &error))?;
    if u32::try_from(peer.pid.as_raw_nonzero().get()).ok() != Some(inbox.process.pid) {
        return Err(SendError::NotSent(format!(
            "the inbox socket is held by process {}, not the session's process {}",
            peer.pid.as_raw_nonzero(),
            inbox.process.pid
        )));
    }
    stream
        .set_write_timeout(Some(WRITE_DEADLINE))
        .map_err(|error| not_sent("the inbox socket could not be set up", &error))?;
    let line = serde_json::json!({
        "type": "user",
        "message": {"role": "user", "content": text},
    });
    let mut bytes = serde_json::to_vec(&line).map_err(|error| not_sent("encoding", &error))?;
    bytes.push(b'\n');
    stream
        .write_all(&bytes)
        .and_then(|()| stream.flush())
        .and_then(|()| stream.shutdown(std::net::Shutdown::Write))
        .map_err(|error| SendError::Unknown(format!("writing to the inbox socket failed: {error}")))
}
