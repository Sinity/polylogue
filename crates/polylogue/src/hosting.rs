//! Hosted sessions on stdio protocols: Claude Code's stream-json
//! (`claude -p --input-format stream-json --output-format stream-json`)
//! and the Agent Client Protocol of Gemini CLI and Hermes.
//!
//! A per-session `polylogue internal host` process holds the pipes and
//! keeps the agent alive across daemon restarts. It owns
//! initialization, prompts, permission occurrences, status and native I/O.
//! A daemon holds only a typed connection to that host. Codex uses its own
//! app-server directly. Records beside the sockets identify the session
//! and the specific host to which a daemon can reconnect.

mod native;
mod wire;

use crate::live_acts::Reports;
use polylogue_model::LockExt as _;
use polylogue_model::SessionId;
use polylogue_model::live::channel::HostProtocol;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use wire::{Call, Event, Join, Reply};
pub(crate) use wire::{HostedStdio, Question};

#[cfg(test)]
pub(crate) mod fixture;
#[cfg(test)]
mod tests;

/// The protocols `polylogue internal host` speaks over the agent's
/// standard input and output; Codex's app-server is reached directly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StdioProtocol {
    ClaudeStreamJson,
    Acp,
}

impl StdioProtocol {
    /// The stdio protocol `protocol` is, if it is one.
    pub fn of(protocol: HostProtocol) -> Option<Self> {
        match protocol {
            HostProtocol::ClaudeStreamJson => Some(Self::ClaudeStreamJson),
            HostProtocol::Acp => Some(Self::Acp),
            HostProtocol::CodexAppServer => None,
        }
    }

    pub fn host(self) -> HostProtocol {
        match self {
            Self::ClaudeStreamJson => HostProtocol::ClaudeStreamJson,
            Self::Acp => HostProtocol::Acp,
        }
    }

    pub fn as_str(self) -> &'static str {
        self.host().as_str()
    }
}

/// How long the daemon waits on a hosted session's host: for its socket to
/// appear after spawning, for its handshake on connecting, and for the
/// answer to one protocol call.
const HOST_WAIT: Duration = Duration::from_secs(10);

/// The hosted-session directory of the archive at `root`.
pub fn dir(paths: &crate::config::Paths, root: &Path) -> PathBuf {
    paths.runtime_dir(root).join("hosts")
}

/// What the daemon needs to reattach to a hosted session. A stdio host's
/// socket is [`socket_path`] of the same key.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Record {
    pub session: String,
    pub protocol: HostProtocol,
    /// The host launch that owns the pipes. Codex owns its thread directly.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub incarnation: Option<String>,
    /// The author who started the session here, who may allow its requests
    /// beside the operator.
    pub started_by: polylogue_model::Author,
    /// The request ID of the start that created it. Written before the
    /// start's first turn is accepted, so a session whose start was never
    /// accepted (the daemon stopped in between) is found at reattachment.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_request: Option<String>,
}

/// The record file of a host key.
fn record_path(dir: &Path, key: &str) -> PathBuf {
    dir.join(format!("{key}.json"))
}

/// The `polylogue internal host` socket of a host key.
pub(crate) fn socket_path(dir: &Path, key: &str) -> PathBuf {
    dir.join(format!("{key}.sock"))
}

pub(crate) fn write_record(dir: &Path, key: &str, record: &Record) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let path = record_path(dir, key);
    polylogue_engine::atomic_write::write_atomic(&path, &serde_json::to_vec(record)?, None)
}

/// Every record, with its key.
pub(crate) fn records(dir: &Path) -> Vec<std::io::Result<(String, Record)>> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Vec::new(),
        Err(error) => return vec![Err(error)],
    };
    let mut out: Vec<_> = entries
        .filter_map(|entry| {
            let path = match entry {
                Ok(entry) => entry.path(),
                Err(error) => return Some(Err(error)),
            };
            let key = path
                .file_name()?
                .to_str()?
                .strip_suffix(".json")
                .filter(|k| !k.starts_with('.'))?
                .to_owned();
            Some(
                (|| {
                    let record = serde_json::from_slice(&std::fs::read(&path)?)?;
                    Ok((key, record))
                })()
                .map_err(|error: std::io::Error| {
                    std::io::Error::new(error.kind(), format!("{}: {error}", path.display()))
                }),
            )
        })
        .collect();
    out.sort_by(|a, b| {
        a.as_ref()
            .ok()
            .map(|(key, _)| key)
            .cmp(&b.as_ref().ok().map(|(key, _)| key))
    });
    out
}

/// A hosted session that exists but has not had its first turn.
pub(crate) struct CreatedStdio {
    hosted: HostedStdio,
    host: u32,
    dir: PathBuf,
    key: String,
}

impl CreatedStdio {
    /// Stops a session that will not get its first turn.
    pub(crate) fn abandon(self) {
        stop_host(self.host);
        remove(&self.dir, &self.key);
    }

    /// Only a definite refusal or an explicit startup failure permits
    /// cleanup. Losing the socket after submission does not stop the agent.
    pub(crate) fn first_turn(self, text: &str, delivery: &str) -> Result<HostedStdio, SendFailure> {
        let result = self.hosted.exchange(
            Call::Send {
                first: true,
                text: text.into(),
                delivery: delivery.into(),
                before: None,
            },
            None,
        );
        match result {
            Ok(Reply::Sent(true)) => Ok(self.hosted),
            Ok(Reply::FirstFailed(detail)) => {
                self.abandon();
                Err(SendFailure::Unknown(detail))
            }
            Err(error @ SendFailure::NotSent(_)) => {
                self.abandon();
                Err(error)
            }
            Err(error) => Err(error),
            Ok(_) => Err(self.hosted.unexpected()),
        }
    }
}

/// Removes a host's record and socket.
pub(crate) fn remove(dir: &Path, key: &str) {
    for path in [record_path(dir, key), socket_path(dir, key)] {
        if let Err(error) = std::fs::remove_file(path)
            && error.kind() != std::io::ErrorKind::NotFound
        {
            polylogue_store::log!(warning, "could not remove hosted session state: {error}");
        }
    }
}

/// The command line `polylogue internal host` runs for a harness, from its
/// declaration; `None` for a harness without one, or without the session ID
/// its arguments name; an error for a session ID the harness does not issue.
pub fn agent_command(
    harness: &str,
    session_id: Option<&str>,
) -> Result<Option<Vec<String>>, polylogue_model::live::channel::UnsafeNativeId> {
    match polylogue_model::live::channel::harness(harness) {
        Some(harness) => match harness.host_arguments {
            Some(arguments) => harness.command(arguments, session_id, None),
            None => Ok(None),
        },
        None => Ok(None),
    }
}

/// What `polylogue internal host` is asked to run.
#[derive(Debug, Clone)]
pub struct HostConfig {
    pub harness: String,
    pub protocol: StdioProtocol,
    pub argv: Vec<String>,
    pub cwd: PathBuf,
    pub socket: PathBuf,
    /// The daemon's hook spool, if it captures sources.
    pub spool: Option<PathBuf>,
    /// The session's native ID when it is known before the agent starts.
    pub session_id: Option<String>,
}

struct Status {
    spool: crate::live_events::PendingLines,
    boot: String,
    stopping: Arc<AtomicBool>,
}

fn status_line(
    relay: &mut Status,
    config: &HostConfig,
    session: &SessionId,
    identity: Option<&polylogue_model::live::ProcessIdentity>,
    event: &str,
    word: Option<&str>,
    queued: Option<usize>,
) {
    let Some(spool) = &config.spool else {
        return;
    };
    if relay.stopping.load(Ordering::Acquire) && event != "HostedEnded" {
        return;
    }
    let mut payload = json!({});
    if let Some(word) = word {
        let field = if event == "HostedEnded" {
            "detail"
        } else {
            "status"
        };
        payload[field] = json!(word);
    }
    if let Some(count) = queued {
        payload["queued"] = json!(count);
    }
    payload["protocol"] = json!(config.protocol.as_str());
    if let Some(identity) = identity {
        payload["pid"] = json!(identity.pid);
        payload["start"] = json!(identity.start);
        payload["boot_id"] = json!(identity.boot);
    }
    let line =
        crate::live_events::line("registry", event, session, jiff::Timestamp::now(), payload);
    // PendingLines records the error and retains the line for the next flush.
    relay.spool.append(spool, &relay.boot, &[line]).ok();
}

/// Writes out the spool's pending lines, adding none.
fn flush_spool(relay: &mut Status, config: &HostConfig) -> std::io::Result<()> {
    if let Some(spool) = &config.spool {
        relay.spool.append(spool, &relay.boot, &[])?;
    }
    Ok(())
}

/// Called under the relay lock, as is the stop decision and the final flush.
fn retry_status(relay: &mut Status, config: &HostConfig) {
    if relay.stopping.load(Ordering::Acquire) {
        return;
    }
    // A failed retry stays pending until the next event or final shutdown flush.
    flush_spool(relay, config).ok();
}

/// Reads the end of standard error without storing an unbounded line or stream.
pub(crate) fn stderr_tail(mut input: impl std::io::Read) -> std::io::Result<String> {
    const BYTES: usize = 16 * 1024;
    let mut tail = VecDeque::with_capacity(BYTES);
    let mut bytes = [0; 4096];
    loop {
        let count = match input.read(&mut bytes) {
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            result => result?,
        };
        if count == 0 {
            break;
        }
        let excess = (tail.len() + count).saturating_sub(BYTES);
        tail.drain(..excess);
        tail.extend(&bytes[..count]);
    }
    let text = String::from_utf8_lossy(tail.make_contiguous());
    let lines: Vec<_> = text.lines().collect();
    Ok(lines[lines.len().saturating_sub(12)..].join("\n"))
}

/// Describes a harness exit even when it emitted no standard error.
pub(crate) fn exit_reason(
    status: std::process::ExitStatus,
    stderr: std::io::Result<String>,
) -> String {
    match stderr {
        Ok(text) if text.is_empty() => status.to_string(),
        Ok(text) => format!("{status}: {text}"),
        Err(error) => format!("{status}: reading harness standard error failed: {error}"),
    }
}

/// Runs a hosted agent until it exits: the body of `polylogue internal host`.
pub fn serve(config: &HostConfig) -> std::io::Result<()> {
    use std::process::{Command, Stdio};
    let (program, args) = config
        .argv
        .split_first()
        .ok_or_else(|| std::io::Error::other("no agent command"))?;
    let boot = polylogue_store::kernel_boot_id().map_err(|error| {
        std::io::Error::new(error.kind(), format!("host boot identity: {error}"))
    })?;
    if let Some(parent) = config.socket.parent() {
        std::fs::create_dir_all(parent)?;
    }
    use std::os::unix::fs::PermissionsExt as _;
    let listener = crate::socket::bind(&config.socket)?;
    std::fs::set_permissions(&config.socket, std::fs::Permissions::from_mode(0o600))?;
    let mut child = Command::new(program)
        .args(args)
        .current_dir(&config.cwd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let stderr = child.stderr.take().expect("piped stderr");
    let stderr =
        polylogue_model::spawn_named("polylogue-host-stderr", move || stderr_tail(stderr))?;
    let (connected, first_connection) = std::sync::mpsc::sync_channel(1);
    let identity = crate::live_events::identity(child.id());
    let input = child.stdin.take().expect("piped stdin");
    let output = child.stdout.take().expect("piped stdout");
    let stopping = Arc::new(AtomicBool::new(false));
    let status = Status {
        stopping: Arc::clone(&stopping),
        spool: crate::live_events::PendingLines::new("registry", "host", Default::default()),
        boot,
    };
    // A descendant can hold stdin open after the harness and its stdout
    // have gone. Wake a blocked nonblocking pipe writer before taking its lock.
    let (wake, closed) = UnixStream::pair()?;
    let host = Arc::new(Mutex::new(native::Native::new(
        config.clone(),
        identity,
        status,
        input,
        closed,
        child.id(),
    )?));
    let accept = {
        let host = Arc::clone(&host);
        let stopping = Arc::clone(&stopping);
        polylogue_model::spawn_named("polylogue-host-accept", move || {
            for stream in listener.incoming() {
                if stopping.load(Ordering::Acquire) {
                    return;
                }
                let Ok(stream) = stream else { continue };
                if wire::check_peer(&stream).is_err() {
                    continue;
                }
                let host = Arc::clone(&host);
                let connected = connected.clone();
                if let Err(error) =
                    polylogue_model::spawn_named("polylogue-host-client", move || {
                        native::connection(host, stream, connected);
                    })
                {
                    polylogue_store::log!(error, "start a host client worker: {error}");
                }
            }
        })?
    };
    for line in BufReader::new(output).split(b'\n') {
        let Ok(line) = line else { break };
        match serde_json::from_slice(&line) {
            Ok(message) => host.locked().absorb(message),
            Err(_) if line.iter().all(u8::is_ascii_whitespace) => {}
            Err(_) => host.locked().unreadable(line.len()),
        }
    }
    drop(wake);
    let status = child.wait();
    let stderr = stderr
        .join()
        .unwrap_or_else(|_| Err(std::io::Error::other("standard error reader panicked")));
    let reason = match status {
        Ok(status) => exit_reason(status, stderr),
        Err(error) => format!("waiting for the harness failed: {error}"),
    };
    // A harness can exit before the starter connects to the published socket.
    // Stop after the grace period even if the starter never connects.
    first_connection.recv_timeout(HOST_WAIT).ok();
    {
        // Status production and this stop decision share the append owner's lock.
        // A client may still be writing a pipe held open by an agent descendant.
        let _host: std::sync::MutexGuard<'_, native::Native> = host.locked();
        stopping.store(true, Ordering::Release);
    }
    // Wakes the accept loop so it sees it should stop.
    // The accept thread may already have exited. Its join below reports failures.
    crate::socket::connect_within(&config.socket, HOST_WAIT).ok();
    let mut failure = accept
        .join()
        .err()
        .map(|_| std::io::Error::other("host accept worker panicked"));
    let spool_result = host.locked().finish(&reason);
    if let Some(dir) = config.socket.parent()
        && let Some(key) = config.socket.file_stem().and_then(|s| s.to_str())
    {
        remove(dir, key);
    }
    if let Err(error) = spool_result {
        polylogue_store::log!(error, "host live event spool drain: {error}");
        failure = Some(std::io::Error::other(match failure.take() {
            Some(previous) => format!("{previous}; host live event spool drain: {error}"),
            None => format!("host live event spool drain: {error}"),
        }));
    }
    failure.map_or(Ok(()), Err)
}

/// Starts `polylogue internal host` for a new session in its own process group, so
/// it outlives the daemon, and waits for its socket. Returns the host's
/// process ID.
pub(crate) fn spawn_host(
    harness: &str,
    socket: &Path,
    cwd: &Path,
    spool: Option<&Path>,
    session_id: Option<&str>,
) -> std::io::Result<(u32, UnixStream)> {
    let program = std::env::current_exe()?;
    let mut command = std::process::Command::new(program);
    command
        .args(["internal", "host"])
        .arg(harness)
        .arg("--socket")
        .arg(socket)
        .arg({
            let mut flag = std::ffi::OsString::from("--cwd=");
            flag.push(cwd);
            flag
        })
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::inherit());
    if let Some(spool) = spool {
        command.arg("--spool").arg(spool);
    }
    if let Some(id) = session_id {
        command.arg("--session-id").arg(id);
    }
    start_host(&mut command, socket, Instant::now() + HOST_WAIT)
}

fn start_host(
    command: &mut std::process::Command,
    socket: &Path,
    until: Instant,
) -> std::io::Result<(u32, UnixStream)> {
    use std::os::fd::OwnedFd;
    use std::os::unix::process::CommandExt;
    if let Some(parent) = socket.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let watch = crate::socket::Watch::new(socket)?;
    let (exited, notify_exit) = UnixStream::pair()?;
    let mut child = command.process_group(0).spawn()?;
    let pid = child.id();
    let pidfd = crate::live_events::pidfd(pid);
    let exited: OwnedFd = pidfd.unwrap_or_else(|| exited.into());
    // This is also the normal host reaper. On kernels without pidfds, closing
    // its pipe reports the exit to the same poll without a timed fallback.
    let reaper = std::thread::spawn(move || {
        let result = child.wait();
        drop(notify_exit);
        result
    });
    let result = match wait_for_host_socket(&watch, socket, &exited, until) {
        Ok(HostSocket::Listening(stream)) => Ok((pid, stream)),
        Ok(HostSocket::Exited) => match reaper.join() {
            Ok(Ok(status)) => Err(std::io::Error::other(format!(
                "polylogue internal host exited at start ({status})"
            ))),
            Ok(Err(error)) => Err(error),
            Err(_) => Err(std::io::Error::other("host reaper panicked")),
        },
        Err(error) => Err(error),
    };
    if result.is_err() {
        stop_host(pid);
    }
    result
}

#[derive(Debug)]
enum HostSocket {
    Listening(UnixStream),
    Exited,
}

fn wait_for_host_socket(
    watch: &crate::socket::Watch,
    socket: &Path,
    exited: &std::os::fd::OwnedFd,
    until: Instant,
) -> std::io::Result<HostSocket> {
    use crate::socket::Wake;
    use std::os::fd::AsFd as _;
    let exited = Some(exited.as_fd());
    loop {
        if Instant::now() >= until {
            return Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "polylogue internal host did not open its socket before the deadline",
            ));
        }
        // An already exited child wins over a simultaneously published socket.
        if matches!(watch.wait(exited, Some(Duration::ZERO))?, Wake::Woken) {
            return Ok(HostSocket::Exited);
        }
        match crate::socket::connect_within(socket, until.saturating_duration_since(Instant::now()))
        {
            Ok(stream) => return Ok(HostSocket::Listening(stream)),
            Err(error) if crate::client::is_down(&error) => {}
            Err(error) => return Err(error),
        }
        let remaining = until.saturating_duration_since(Instant::now());
        if matches!(watch.wait(exited, Some(remaining))?, Wake::Woken) {
            return Ok(HostSocket::Exited);
        }
    }
}

/// Ends a host's agent; the host then ends with it.
fn stop_agent(pid: u32) {
    if let Ok(pid) = i32::try_from(pid) {
        // SAFETY: signals one process; no memory is shared.
        #[allow(unsafe_code)]
        unsafe {
            libc::kill(pid, libc::SIGTERM);
        }
    }
}

/// Ends a host that never became a session, and its agent.
fn stop_host(pid: u32) {
    if let Ok(pid) = i32::try_from(pid) {
        // SAFETY: signals the process group the host leads; no memory is
        // shared.
        #[allow(unsafe_code)]
        unsafe {
            libc::kill(-pid, libc::SIGTERM);
        }
    }
}

/// Checks an immediate send at the transport's write boundary.
pub(crate) type BeforeSend<'a> = dyn Fn() -> std::io::Result<()> + 'a;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error, Serialize, Deserialize)]
pub(crate) enum SendFailure {
    #[error("{0}")]
    NotSent(String),
    #[error("{0}")]
    Unknown(String),
}

impl HostedStdio {
    /// Establish the native identity and publish its record before the
    /// daemon accepts the first turn. Nothing here submits a prompt.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create(
        harness: &str,
        protocol: StdioProtocol,
        dir: &Path,
        cwd: &Path,
        spool: Option<&Path>,
        started_by: &polylogue_model::Author,
        start_request: &str,
        reports: Reports,
    ) -> std::io::Result<(CreatedStdio, SessionId)> {
        let key = format!("{harness}-{}", uuid::Uuid::now_v7());
        let socket = socket_path(dir, &key);
        let claude_id =
            (protocol == StdioProtocol::ClaudeStreamJson).then(|| uuid::Uuid::new_v4().to_string());
        let (host, stream) = spawn_host(harness, &socket, cwd, spool, claude_id.as_deref())?;
        let result = (|| {
            if crate::socket::credentials(&stream)?.pid != host {
                return Err(std::io::Error::other(
                    "host socket belongs to another process",
                ));
            }
            let (hosted, hello) = Self::connected(
                stream,
                Join {
                    protocol,
                    resume: None,
                },
                reports,
                Instant::now() + HOST_WAIT,
            )?;
            let session = SessionId::parse(&hello.session).map_err(std::io::Error::other)?;
            if session.origin().as_str() != harness
                || claude_id
                    .as_deref()
                    .is_some_and(|id| id != session.native().as_str())
                || hello.submitted != 0
            {
                return Err(std::io::Error::other(
                    "unexpected native session at host startup",
                ));
            }
            write_record(
                dir,
                &key,
                &Record {
                    session: hello.session,
                    protocol: protocol.host(),
                    incarnation: Some(hello.incarnation),
                    started_by: started_by.clone(),
                    start_request: Some(start_request.into()),
                },
            )?;
            Ok((
                CreatedStdio {
                    hosted,
                    host,
                    dir: dir.into(),
                    key: key.clone(),
                },
                session,
            ))
        })();
        if result.is_err() {
            stop_host(host);
            remove(dir, &key);
        }
        result
    }

    pub(crate) fn reattach(
        socket: &Path,
        record: &Record,
        reports: Reports,
    ) -> std::io::Result<(Self, wire::HostHello)> {
        let protocol = StdioProtocol::of(record.protocol)
            .ok_or_else(|| std::io::Error::other("not a stdio host"))?;
        let incarnation = record
            .incarnation
            .clone()
            .ok_or_else(|| std::io::Error::other("missing host incarnation"))?;
        let until = Instant::now() + HOST_WAIT;
        let stream = crate::socket::connect_within(socket, HOST_WAIT)?;
        Self::connected(
            stream,
            Join {
                protocol,
                resume: Some((record.session.clone(), incarnation)),
            },
            reports,
            until,
        )
    }
}

/// The reply to an agent's permission request: Claude's `can_use_tool`
/// control response, or the ACP option of the matching kind (`allow_once`
/// or `allow_always` to approve, `reject_once` or `reject_always` to deny;
/// with none of that kind, the request is cancelled).
pub(crate) fn answer_message(
    protocol: StdioProtocol,
    request: &Value,
    approve: bool,
    text: Option<&str>,
) -> Value {
    match protocol {
        StdioProtocol::ClaudeStreamJson => {
            let response = if approve {
                json!({"behavior": "allow", "updatedInput": request["request"]["input"]})
            } else {
                json!({"behavior": "deny", "message": text.unwrap_or("Denied by the operator through Polylogue")})
            };
            json!({"type": "control_response", "response": {"subtype": "success",
                "request_id": request["request_id"], "response": response}})
        }
        StdioProtocol::Acp => {
            let kinds: &[&str] = if approve {
                &["allow_once", "allow_always"]
            } else {
                &["reject_once", "reject_always"]
            };
            let option = request["params"]["options"]
                .as_array()
                .into_iter()
                .flatten()
                .find(|o| kinds.iter().any(|k| o["kind"] == *k))
                .and_then(|o| o.get("optionId").cloned());
            let outcome = match option {
                Some(id) => json!({"outcome": "selected", "optionId": id}),
                None => json!({"outcome": "cancelled"}),
            };
            json!({"jsonrpc": "2.0", "id": request["id"], "result": {"outcome": outcome}})
        }
    }
}
