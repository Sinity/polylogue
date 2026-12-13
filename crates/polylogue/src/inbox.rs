//! A running Claude Code session's own message inbox: the Unix socket its
//! harness process listens on. The harness keeps a registry file for each of
//! its processes (`<config>/sessions/<pid>.json`) naming the process, its
//! start time, the session it runs now, whether it is busy, and the socket.
//! The inbox is found from that record when a message is sent, and only
//! when the record is the live process's: the process runs and is no
//! zombie, started when the record says, in this boot; the record names this
//! session (a process that switched session names the new one, and of
//! several live records naming it the newest counts); the socket has the
//! harness's own name, in one of its own directories, which belongs to this
//! user, is no symlink and is writable by no one else, and is a socket of
//! this user. Writing checks that the socket's peer is that process and this
//! user, and that the process and its record are unchanged once connected.
//!
//! The same record, checked the same way, is the evidence that a calling
//! process descends from the harness process running a session
//! ([`record`], used by the wake rule).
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
    /// The live identity of a process that runs and is no zombie.
    pub identity: &'a dyn Fn(u32) -> Option<ProcessIdentity>,
    /// When this boot started, in milliseconds; a host that cannot say has
    /// no live record.
    pub booted_ms: Option<i64>,
    pub uid: u32,
    /// The directories the harness binds its messaging sockets in.
    pub socket_dirs: Vec<PathBuf>,
    /// How long connecting to an inbox, and then writing to it, may each
    /// take before it is given up: a harness process that is stopped or
    /// wedged accepts nothing.
    pub deadline: Duration,
}

impl Host<'_> {
    pub(crate) fn this() -> Host<'static> {
        let uid = rustix::process::geteuid().as_raw();
        Host {
            identity: &crate::live_events::live_identity,
            booted_ms: crate::live_events::boot_time_ms(),
            uid,
            socket_dirs: vec![
                PathBuf::from(format!("/run/user/{uid}/cc-socks")),
                PathBuf::from("/tmp/cc-socks"),
                PathBuf::from(format!("/tmp/cc-socks-{uid}")),
            ],
            deadline: Duration::from_secs(5),
        }
    }
}

/// A registry record that is its live process's own.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Record {
    pub process: ProcessIdentity,
    /// The session the process runs now (the native ID).
    pub session: String,
    /// When the harness last wrote the record, in milliseconds.
    pub updated_at: i64,
    value: Value,
}

/// The live record of the harness process `pid` in `registry`
/// (`<pid>.json`): its pid and start time match the process, which runs and
/// is no zombie, and it was written in this boot.
pub(crate) fn record(registry: &Path, pid: u32, host: &Host<'_>) -> Option<Record> {
    let value: Value =
        serde_json::from_slice(&std::fs::read(registry.join(format!("{pid}.json"))).ok()?).ok()?;
    if value["pid"].as_u64() != Some(u64::from(pid)) {
        return None;
    }
    let started: u64 = value["procStart"].as_str()?.parse().ok()?;
    let process = (host.identity)(pid).filter(|process| process.start == started)?;
    // A record written before this boot names a process that is gone,
    // whatever process holds its pid now; with no boot time, none is known
    // to be this boot's.
    let updated_at = value["updatedAt"].as_i64()?;
    if updated_at < host.booted_ms? {
        return None;
    }
    Some(Record {
        process,
        session: value["sessionId"].as_str()?.to_owned(),
        updated_at,
        value,
    })
}

/// The inbox of `session` from the harness registry in `registry` (Claude
/// Code's `sessions` directory), if a live record there names it; of
/// several, the newest.
pub(crate) fn find(registry: &Path, session: &SessionId, host: &Host<'_>) -> Option<Inbox> {
    if session.origin().as_str() != crate::hook::Harness::ClaudeCode.origin() {
        return None;
    }
    let native = session.native().as_str();
    let newest = std::fs::read_dir(registry)
        .ok()?
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let name = entry.file_name();
            name.to_str()?.strip_suffix(".json")?.parse::<u32>().ok()
        })
        .filter_map(|pid| record(registry, pid, host))
        .filter(|record| record.session == native)
        .max_by_key(|record| record.updated_at)?;
    inbox(&newest, registry, host)
}

/// The inbox a live record names, when its socket is one the harness binds.
fn inbox(record: &Record, registry: &Path, host: &Host<'_>) -> Option<Inbox> {
    let socket = PathBuf::from(record.value["messagingSocketPath"].as_str()?);
    if !harness_socket(&socket, record.process.pid, host) {
        return None;
    }
    let idle = match record.value["status"].as_str() {
        Some("idle") => Some(true),
        Some("busy") => Some(false),
        _ => None,
    };
    let transcript = registry
        .parent()
        .and_then(|config| transcript(config, &record.session, record.value["cwd"].as_str()));
    Some(Inbox {
        socket,
        process: record.process.clone(),
        idle,
        transcript,
    })
}

/// Whether `socket` is a messaging socket the harness process `pid` would
/// bind: `<pid>.sock` or `<pid>-<hex>.sock` in one of the harness's socket
/// directories, a directory of this user that is no symlink and that no one
/// else may write to, holding a socket of this user.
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
    let placed = socket.parent().is_some_and(|dir| {
        host.socket_dirs.iter().any(|known| known == dir)
            && std::fs::symlink_metadata(dir).is_ok_and(|meta| {
                meta.file_type().is_dir() && meta.uid() == host.uid && meta.mode() & 0o022 == 0
            })
    });
    let owned = std::fs::symlink_metadata(socket)
        .is_ok_and(|meta| meta.file_type().is_socket() && meta.uid() == host.uid);
    named && placed && owned
}

/// Derive the expected path from the addressed registry entry. Never
/// select a transcript merely because it has the same basename.
fn transcript(config: &Path, native: &str, cwd: Option<&str>) -> Option<PathBuf> {
    if native.is_empty() || native.contains('/') {
        return None;
    }
    let Some(cwd) = cwd.filter(|cwd| !cwd.is_empty()) else {
        let session = SessionId::parse(&format!("claude-code:{native}")).ok()?;
        return crate::hook::handed_over::relocated(
            &config.join("projects"),
            std::ffi::OsStr::new(&format!("{native}.jsonl")),
            &session,
        );
    };
    let project: String = cwd
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    Some(
        config
            .join("projects")
            .join(project)
            .join(format!("{native}.jsonl")),
    )
}

/// Why a write to an inbox failed: before any byte was written (the
/// message is known not to have been sent), or after.
#[derive(Debug)]
pub(crate) enum SendError {
    Unclaimed(crate::daemon::Failure),
    NotSent(String),
    Unknown(String),
}

/// Writes one user message to the inbox of `session`. Before writing, the
/// process on the other end of the socket must be the harness process the
/// record named, of this user, and once connected that process must still
/// have the start time recorded and its record must still name the session
/// (a reused pid, or a process that switched session, is caught); with
/// `needs_idle`, its record must also still say the session is idle, read
/// right before writing. `Ok` means the socket took the bytes; the harness
/// may still hold or refuse the message without saying so.
pub(crate) fn send(
    inbox: &Inbox,
    registry: &Path,
    session: &SessionId,
    host: &Host<'_>,
    needs_idle: bool,
    text: &str,
    begin: impl FnOnce() -> Result<(), crate::daemon::Failure>,
) -> Result<(), SendError> {
    let not_sent =
        |what: &str, error: &dyn std::fmt::Display| SendError::NotSent(format!("{what}: {error}"));
    let mut stream = crate::socket::connect_within(&inbox.socket, host.deadline)
        .map_err(|error| not_sent("the inbox socket refused the connection", &error))?;
    let peer = crate::socket::credentials(&stream)
        .map_err(|error| not_sent("the inbox socket's peer could not be read", &error))?;
    if peer.pid != inbox.process.pid || peer.uid != host.uid {
        return Err(SendError::NotSent(format!(
            "the inbox socket is held by process {} of user {}, not the session's process {} of user {}",
            peer.pid, peer.uid, inbox.process.pid, host.uid
        )));
    }
    // The peer is authentic. Commit the attempt and its source boundary
    // before any output, then recheck authority after the writer wait.
    begin().map_err(SendError::Unclaimed)?;
    let Some(now) = record(registry, inbox.process.pid, host)
        .filter(|now| now.process == inbox.process && now.session == session.native().as_str())
    else {
        return Err(SendError::NotSent(
            "the session's process or its record changed while connecting".into(),
        ));
    };
    let current = registry
        .parent()
        .and_then(|config| transcript(config, &now.session, now.value["cwd"].as_str()));
    if current != inbox.transcript
        || now.value["messagingSocketPath"].as_str().map(Path::new) != Some(inbox.socket.as_path())
    {
        return Err(SendError::NotSent(
            "the inbox endpoint changed while the message was accepted".into(),
        ));
    }
    if needs_idle && now.value["status"] != "idle" {
        return Err(SendError::NotSent(
            "the session is no longer idle by its harness's record".into(),
        ));
    }
    stream
        .set_write_timeout(Some(host.deadline))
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
