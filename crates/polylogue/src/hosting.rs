//! Hosted sessions on stdio protocols: Claude Code's stream-json
//! (`claude -p --input-format stream-json --output-format stream-json`)
//! and the Agent Client Protocol of Gemini CLI and Hermes.
//!
//! **`polylogue internal host`.** These protocols run over the agent's stdin and
//! stdout, so the process that holds those pipes keeps the agent alive. A
//! small per-session `polylogue internal host` process holds them instead of the
//! daemon, so a daemon restart never ends an agent. The host relays lines
//! between the agent and whichever daemon connection its socket has. A new
//! connection starts with the host's current turns and unanswered requests.
//! Completed turns and answers to a former connection's requests need no
//! replay. The host
//! also writes the session's status changes to the registry spool
//! (`HostedStatus`, and `HostedEnded` when the agent exits), naming the
//! agent process it started, which is how the live-state update knows the
//! session's root. It reads no archive and keeps no other state; it exits
//! when the agent exits, removing its socket and its record.
//!
//! **Records.** Each hosted session has a record `hosts/<key>.json` in the
//! archive's runtime directory: the session, the protocol and the
//! protocol's own session (for Codex, the thread on its shared app-server,
//! which keeps the thread itself). A stdio host listens on
//! `hosts/<key>.sock`. At start the daemon reattaches to every recorded
//! session.
//!
//! **The daemon's side** ([`HostedStdio`]) speaks the protocol: a message is
//! a user message (Claude) or a prompt (ACP; queued until the running
//! prompt finishes, since ACP has no steering), an answer replies to the
//! oldest open permission request, and an interrupt is Claude's
//! `interrupt` control request or ACP's `session/cancel`.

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

#[cfg(test)]
mod tests;

/// The protocols a `polylogue internal host` relays over the agent's
/// standard input and output; Codex's app-server is reached directly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
/// appear after spawning, for its hello line on connecting, and for the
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
    /// The protocol's own session or thread ID.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protocol_session: Option<String>,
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

    /// Sends the first turn and waits for the harness's first answer. A
    /// harness that fails or never answers is stopped with its host; the
    /// failure says whether the turn was known not to be written
    /// (`NotSent`) or may have reached the harness (`Unknown`).
    pub(crate) fn first_turn(self, text: &str, delivery: &str) -> Result<HostedStdio, SendFailure> {
        let answered = self.await_first_answer(text, delivery);
        match answered {
            Ok(()) => Ok(self.hosted),
            Err(failure) => {
                stop_host(self.host);
                remove(&self.dir, &self.key);
                Err(failure)
            }
        }
    }

    fn await_first_answer(&self, text: &str, delivery: &str) -> Result<(), SendFailure> {
        self.hosted.state.0.locked().first_prompt = true;
        // The delivery names the prompt, so a relay that outlives the daemon
        // identifies the first turn at reattachment.
        let written = self.hosted.send(text, Some(delivery));
        if let Err(SendFailure::NotSent(message)) = written {
            // A harness that exited before its turn was written says why.
            let ended = self.hosted.state.0.locked().ended.clone();
            return Err(SendFailure::NotSent(ended.unwrap_or(message)));
        }
        let (mutex, ready) = &*self.hosted.state;
        let mut state = mutex.locked();
        let deadline = Instant::now() + HOST_WAIT;
        loop {
            if let Some(reply) = state.first_reply.take() {
                state.first_prompt = false;
                return reply.map_err(SendFailure::Unknown);
            }
            if state.closed {
                return Err(SendFailure::Unknown(state.ended.clone().unwrap_or_else(
                    || "the host closed before the harness answered its first turn".into(),
                )));
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(match written {
                    Err(failure) => failure,
                    Ok(_) => {
                        SendFailure::Unknown("the harness did not answer its first turn".into())
                    }
                });
            }
            state = polylogue_model::unpoisoned(ready.wait_timeout(state, left)).0;
        }
    }
}

/// Removes a host's record and socket.
pub(crate) fn remove(dir: &Path, key: &str) {
    let _ = std::fs::remove_file(record_path(dir, key));
    let _ = std::fs::remove_file(socket_path(dir, key));
}

/// The command line `polylogue internal host` runs for a harness, from its
/// declaration; `None` for a harness without one, or without the session ID
/// its arguments name.
pub fn agent_command(harness: &str, session_id: Option<&str>) -> Option<Vec<String>> {
    let harness = polylogue_model::live::channel::harness(harness)?;
    harness.command(harness.host_arguments?, session_id, None)
}

/// The status a hosted session's protocol traffic states, kept by the
/// host: the word written to the registry spool (`busy`, `idle`,
/// `blocked`), and the agent's requests nobody has answered yet.
#[derive(Debug, Clone)]
pub(crate) struct Tracker {
    protocol: StdioProtocol,
    word: &'static str,
    /// Turns in flight: ACP prompt request IDs, or one placeholder per Claude
    /// user message awaiting its result.
    turns: Vec<Value>,
    /// Turns the daemon has submitted through this host, ever: none means the
    /// harness was never given a turn.
    submitted: u64,
    /// The agent's unanswered requests, oldest first.
    open: Vec<Value>,
}

impl Tracker {
    pub(crate) fn new(protocol: StdioProtocol) -> Self {
        Self {
            protocol,
            word: "idle",
            turns: Vec::new(),
            submitted: 0,
            open: Vec::new(),
        }
    }

    fn update_word(&mut self) -> Option<&'static str> {
        let word = if !self.open.is_empty() {
            "blocked"
        } else if self.busy() {
            "busy"
        } else {
            "idle"
        };
        (word != self.word).then(|| {
            self.word = word;
            word
        })
    }

    /// A turn runs: an ACP prompt awaits its answer, or a Claude user
    /// message awaits its result.
    fn busy(&self) -> bool {
        !self.turns.is_empty()
    }

    /// A line the daemon sent the agent; the new status word if it changed.
    pub(crate) fn client_sent(&mut self, message: &Value) -> Option<&'static str> {
        match self.protocol {
            StdioProtocol::ClaudeStreamJson => match message["type"].as_str() {
                Some("user") => {
                    self.turns.push(Value::Bool(true));
                    self.submitted += 1;
                }
                Some("control_response") => {
                    let id = &message["response"]["request_id"];
                    self.open.retain(|open| &open["request_id"] != id);
                }
                _ => {}
            },
            StdioProtocol::Acp => {
                if message["method"] == "session/prompt" {
                    self.turns.push(message["id"].clone());
                    self.submitted += 1;
                } else if message.get("method").is_none() {
                    let id = &message["id"];
                    self.open.retain(|open| &open["id"] != id);
                }
            }
        }
        self.update_word()
    }

    /// A line the agent sent; the new status word if it changed.
    pub(crate) fn agent_sent(&mut self, message: &Value) -> Option<&'static str> {
        match self.protocol {
            StdioProtocol::ClaudeStreamJson => match message["type"].as_str() {
                Some("control_request") => {
                    self.open.push(message.clone());
                }
                Some("result") => {
                    // One turn finished; messages sent during it run next,
                    // and its permission requests are moot.
                    if !self.turns.is_empty() {
                        self.turns.remove(0);
                    }
                    self.open.clear();
                }
                Some("control_cancel_request") => {
                    let id = &message["request_id"];
                    self.open.retain(|open| &open["request_id"] != id);
                }
                _ => {}
            },
            StdioProtocol::Acp => {
                if message.get("method").is_some() {
                    if message.get("id").is_some() {
                        self.open.push(message.clone());
                    }
                } else {
                    let id = &message["id"];
                    let before = self.turns.len();
                    self.turns.retain(|p| p != id);
                    if self.turns.len() < before && self.turns.is_empty() {
                        // The finished prompt's requests are moot.
                        self.open.clear();
                    }
                }
            }
        }
        self.update_word()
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
    /// The hook spool, whose `registry/` the status lines go to.
    pub spool: PathBuf,
    /// The session's native ID when it is known before the agent starts.
    pub session_id: Option<String>,
}

struct Relay {
    client: Option<UnixStream>,
    tracker: Tracker,
    session: Option<SessionId>,
    spool: crate::live_events::PendingLines,
    /// This boot's identity, which names the spool file.
    boot: String,
    stopping: Arc<AtomicBool>,
}

/// The first line a host sends each new connection.
fn hello(relay: &Relay) -> Vec<u8> {
    let mut line = serde_json::to_vec(&json!({"polylogue_host": {
        "turns": relay.tracker.turns,
        "requests": relay.tracker.open,
        "submitted": relay.tracker.submitted,
    }}))
    .unwrap_or_default();
    line.push(b'\n');
    line
}

fn status_line(
    relay: &mut Relay,
    config: &HostConfig,
    session: &SessionId,
    identity: Option<&polylogue_model::live::ProcessIdentity>,
    event: &str,
    word: Option<&str>,
) {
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
    payload["protocol"] = json!(config.protocol.as_str());
    if let Some(identity) = identity {
        payload["pid"] = json!(identity.pid);
        payload["start"] = json!(identity.start);
        payload["boot_id"] = json!(identity.boot);
    }
    let line =
        crate::live_events::line("registry", event, session, jiff::Timestamp::now(), payload);
    let _ = relay.spool.append(&config.spool, &relay.boot, &[line]);
}

/// Writes out the spool's pending lines, adding none.
fn flush_spool(relay: &mut Relay, config: &HostConfig) -> std::io::Result<()> {
    relay.spool.append(&config.spool, &relay.boot, &[])
}

/// Called under the relay lock, as is the stop decision and the final flush.
fn retry_status(relay: &mut Relay, config: &HostConfig) {
    if relay.stopping.load(Ordering::Acquire) {
        return;
    }
    let _ = flush_spool(relay, config);
}

/// The session a protocol line names, once the agent has said it.
fn session_named(config: &HostConfig, message: &Value) -> Option<SessionId> {
    let native = match config.protocol {
        StdioProtocol::ClaudeStreamJson => message["session_id"].as_str(),
        StdioProtocol::Acp => message["result"]["sessionId"].as_str(),
    }?;
    SessionId::parse(&format!("{}:{native}", config.harness)).ok()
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
    if let Some(parent) = config.socket.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let listener = crate::socket::with_short_path(&config.socket, crate::socket::bind)?;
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
    let input = Arc::new(Mutex::new(child.stdin.take().expect("piped stdin")));
    let output = child.stdout.take().expect("piped stdout");
    let stopping = Arc::new(AtomicBool::new(false));
    let relay = Arc::new(Mutex::new(Relay {
        client: None,
        stopping: Arc::clone(&stopping),
        tracker: Tracker::new(config.protocol),
        spool: crate::live_events::PendingLines::new("registry", "host", Default::default()),
        boot: crate::live_events::boot_id().unwrap_or_else(|| "unknown".into()),
        session: config
            .session_id
            .as_deref()
            .and_then(|id| SessionId::parse(&format!("{}:{id}", config.harness)).ok()),
    }));
    let accept = {
        let relay = Arc::clone(&relay);
        let input = Arc::clone(&input);
        let stopping = Arc::clone(&stopping);
        let config = config.clone();
        let identity = identity.clone();
        polylogue_model::spawn_named("polylogue-host-accept", move || {
            for stream in listener.incoming() {
                if stopping.load(Ordering::SeqCst) {
                    return;
                }
                let Ok(mut stream) = stream else { continue };
                let Ok(reader) = stream.try_clone() else {
                    continue;
                };
                {
                    let mut relay = relay.locked();
                    if stream.write_all(&hello(&relay)).is_err() {
                        continue;
                    }
                    let _ = connected.try_send(());
                    if let Some(previous) = relay.client.replace(stream) {
                        let _ = previous.shutdown(std::net::Shutdown::Both);
                    }
                }
                let relay = Arc::clone(&relay);
                let input = Arc::clone(&input);
                let config = config.clone();
                let identity = identity.clone();
                let client = polylogue_model::spawn_named("polylogue-host-client", move || {
                    for line in BufReader::new(reader).split(b'\n') {
                        let Ok(line) = line else { return };
                        if let Ok(message) = serde_json::from_slice::<Value>(&line) {
                            // The daemon ends a session that never got its
                            // first turn: the agent is stopped, and the host
                            // ends with it.
                            if message["polylogue_host"]["stop"] == true {
                                if let Some(identity) = &identity {
                                    stop_agent(identity.pid);
                                }
                                continue;
                            }
                            let mut relay = relay.locked();
                            if let Some(word) = relay.tracker.client_sent(&message)
                                && let Some(session) = relay.session.clone()
                            {
                                status_line(
                                    &mut relay,
                                    &config,
                                    &session,
                                    identity.as_ref(),
                                    "HostedStatus",
                                    Some(word),
                                );
                            }
                            retry_status(&mut relay, &config);
                        }
                        let mut input = input.locked();
                        if input
                            .write_all(&line)
                            .and_then(|()| input.write_all(b"\n"))
                            .and_then(|()| input.flush())
                            .is_err()
                        {
                            return;
                        }
                    }
                });
                if let Err(error) = client {
                    polylogue_store::log!(error, "start a host client worker: {error}");
                }
            }
        })?
    };
    for line in BufReader::new(output).split(b'\n') {
        let Ok(line) = line else { break };
        let mut relay = relay.locked();
        if let Ok(message) = serde_json::from_slice::<Value>(&line) {
            if relay.session.is_none() {
                relay.session = session_named(config, &message);
            }
            if let Some(word) = relay.tracker.agent_sent(&message)
                && let Some(session) = relay.session.clone()
            {
                status_line(
                    &mut relay,
                    config,
                    &session,
                    identity.as_ref(),
                    "HostedStatus",
                    Some(word),
                );
            }
        }
        retry_status(&mut relay, config);
        let sent = relay.client.as_mut().is_some_and(|client| {
            client
                .write_all(&line)
                .and_then(|()| client.write_all(b"\n"))
                .is_ok()
        });
        if !sent && let Some(client) = relay.client.take() {
            let _ = client.shutdown(std::net::Shutdown::Both);
        }
    }
    let status = child.wait();
    let stderr = stderr
        .join()
        .unwrap_or_else(|_| Err(std::io::Error::other("standard error reader panicked")));
    let reason = match status {
        Ok(status) => exit_reason(status, stderr),
        Err(error) => format!("waiting for the harness failed: {error}"),
    };
    // A harness can exit before the starter connects to the published socket.
    let _ = first_connection.recv_timeout(HOST_WAIT);
    {
        // Status production and this stop decision share the append owner's lock.
        // A client may still be writing a pipe held open by an agent descendant.
        let _relay = relay.locked();
        stopping.store(true, Ordering::Release);
    }
    // Wakes the accept loop so it sees it should stop.
    let _ = crate::socket::connect(&config.socket);
    let mut failure = accept
        .join()
        .err()
        .map(|_| std::io::Error::other("host accept worker panicked"));
    let session = relay.locked().session.clone();
    if let Some(session) = session {
        status_line(
            &mut relay.locked(),
            config,
            &session,
            identity.as_ref(),
            "HostedEnded",
            Some(&reason),
        );
    }
    let spool_result = flush_spool(&mut relay.locked(), config);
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
    // The final line follows the session's event, even at startup.
    if let Some(mut client) = relay.locked().client.take() {
        let _ = writeln!(client, "{}", json!({"polylogue_host": {"ended": reason}}));
        let _ = client.shutdown(std::net::Shutdown::Both);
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
    spool: &Path,
    session_id: Option<&str>,
) -> std::io::Result<(u32, UnixStream)> {
    let program = std::env::current_exe()?;
    let mut command = std::process::Command::new(program);
    command
        .args(["internal", "host"])
        .arg(harness)
        .arg("--socket")
        .arg(socket)
        .arg("--cwd")
        .arg(cwd)
        .arg("--spool")
        .arg(spool)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::inherit());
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
    let pidfd = rustix::process::Pid::from_raw(pid as i32).and_then(|pid| {
        rustix::process::pidfd_open(pid, rustix::process::PidfdFlags::empty()).ok()
    });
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
    use rustix::event::{PollFd, PollFlags, Timespec, poll};
    let mut probe = true;
    loop {
        if Instant::now() >= until {
            return Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "polylogue internal host did not open its socket before the deadline",
            ));
        }
        let mut events = [
            PollFd::new(watch, PollFlags::IN),
            PollFd::new(exited, PollFlags::IN),
        ];
        // An already exited child wins over a simultaneously published socket.
        match poll(&mut events, Some(&Timespec::default())) {
            Ok(_) => {}
            Err(rustix::io::Errno::INTR) => continue,
            Err(error) => return Err(error.into()),
        }
        if !events[1].revents().is_empty() {
            return Ok(HostSocket::Exited);
        }
        if !events[0].revents().is_empty() {
            probe |= watch.changed()?;
        }
        if probe {
            match crate::socket::connect(socket) {
                Ok(stream) => return Ok(HostSocket::Listening(stream)),
                Err(error) if crate::client::is_down(&error) => {}
                Err(error) => return Err(error),
            }
            probe = false;
        }
        let remaining = until.saturating_duration_since(Instant::now());
        let timeout = Timespec::try_from(remaining).map_err(std::io::Error::other)?;
        match poll(&mut events, Some(&timeout)) {
            Ok(_) => {}
            Err(rustix::io::Errno::INTR) => continue,
            Err(error) => return Err(error.into()),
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

/// The callback a queued message's outcome is reported through: its
/// delivery, and whether it was written to the agent.
pub(crate) type SendCallback = Arc<dyn Fn(&str, Result<(), SendFailure>) + Send + Sync>;

/// Checks an immediate send at the transport's write boundary.
pub(crate) type BeforeSend<'a> = dyn Fn() -> std::io::Result<()> + 'a;

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub(crate) enum SendFailure {
    #[error("{0}")]
    NotSent(String),
    #[error("{0}")]
    Unknown(String),
}

/// The callback a delivered prompt's failure is reported through: its
/// delivery and the agent's error.
pub(crate) type FailedCallback = Arc<dyn Fn(&str, String) + Send + Sync>;

/// The callback that learns how many messages wait behind the running turn.
pub(crate) type QueueChanged = Arc<dyn Fn(usize) + Send + Sync>;

/// The daemon's state of one stdio-hosted session, updated by its reader
/// thread as lines arrive.
struct StdioState {
    protocol: StdioProtocol,
    writer: UnixStream,
    /// The agent's requests awaiting an answer, oldest first.
    requests: VecDeque<Value>,
    /// ACP: the IDs of prompts sent and not yet answered.
    prompts: Vec<Value>,
    /// ACP: prompts waiting for the running one to finish, each with the
    /// delivery it carries.
    queued: VecDeque<(String, Option<String>)>,
    /// Reports the outcome of a queued message once it is sent or dropped.
    on_sent: Option<SendCallback>,
    /// Reports a delivered prompt the harness then answered with an error.
    on_failed: Option<FailedCallback>,
    /// Failures that arrived before `on_failed` was given (the reader runs
    /// from the hello on), reported once it is.
    failed_early: Vec<(String, String)>,
    /// Claude Code: user messages written and not yet answered by a result;
    /// all but the first wait for the running turn.
    turns: usize,
    /// Reports the number of messages waiting, when it changes.
    on_queue: Option<QueueChanged>,
    queue_reported: usize,
    /// Answers to the daemon's own requests, by ID.
    answers: Vec<Value>,
    /// The connection to the host closed.
    closed: bool,
    ended: Option<String>,
    first_prompt: bool,
    first_reply: Option<Result<(), String>>,
    protocol_session: String,
    /// A per-connection prefix, so request IDs never repeat across
    /// daemon restarts while an earlier request is still in flight.
    nonce: String,
    next_id: u64,
}

impl StdioState {
    fn write(&mut self, message: &Value) -> std::io::Result<()> {
        self.write_before(message, None)
            .map_err(std::io::Error::other)
    }

    fn write_before(
        &mut self,
        message: &Value,
        before: Option<&BeforeSend<'_>>,
    ) -> Result<(), SendFailure> {
        let mut bytes =
            serde_json::to_vec(message).map_err(|error| SendFailure::NotSent(error.to_string()))?;
        bytes.push(b'\n');
        if let Some(before) = before {
            before().map_err(|error| SendFailure::NotSent(error.to_string()))?;
        }
        self.writer
            .write_all(&bytes)
            .and_then(|()| self.writer.flush())
            .map_err(|error| SendFailure::Unknown(error.to_string()))
    }

    fn id(&mut self) -> Value {
        self.next_id += 1;
        json!(format!("{}-{}", self.nonce, self.next_id))
    }

    fn prompt(&mut self, text: &str, delivery: Option<&str>) -> std::io::Result<()> {
        self.prompt_before(text, delivery, None)
            .map_err(std::io::Error::other)
    }

    fn prompt_before(
        &mut self,
        text: &str,
        delivery: Option<&str>,
        before: Option<&BeforeSend<'_>>,
    ) -> Result<(), SendFailure> {
        let id = match delivery {
            Some(delivery) => json!(format!("{DELIVERY_PROMPT_PREFIX}{delivery}")),
            None => self.id(),
        };
        let message = json!({"jsonrpc": "2.0", "id": id, "method": "session/prompt", "params": {
            "sessionId": self.protocol_session,
            "prompt": [{"type": "text", "text": text}],
        }});
        self.write_before(&message, before)?;
        self.prompts.push(id);
        Ok(())
    }

    /// Messages waiting behind the running turn: ACP prompts held here, or
    /// Claude Code user messages the agent has not started.
    fn waiting(&self) -> usize {
        match self.protocol {
            StdioProtocol::ClaudeStreamJson => self.turns.saturating_sub(1),
            StdioProtocol::Acp => self.queued.len(),
        }
    }

    /// Tells the daemon when the number of waiting messages changed.
    fn queue_changed(&mut self) {
        let waiting = self.waiting();
        if waiting != self.queue_reported {
            self.queue_reported = waiting;
            if let Some(on_queue) = &self.on_queue {
                on_queue(waiting);
            }
        }
    }

    fn report(&self, delivery: Option<&str>, sent: Result<(), SendFailure>) {
        if let (Some(delivery), Some(on_sent)) = (delivery, &self.on_sent) {
            on_sent(delivery, sent);
        }
    }

    /// Reports every local delivery still waiting when the host closes.
    /// A prompt already written keeps its outcome.
    fn close(&mut self) {
        self.closed = true;
        for (_, delivery) in std::mem::take(&mut self.queued) {
            self.report(
                delivery.as_deref(),
                Err(SendFailure::NotSent(
                    "the host connection closed before the queued prompt was sent".into(),
                )),
            );
        }
        self.turns = 0;
        self.queue_changed();
    }

    /// Takes in one line from the host.
    fn absorb(&mut self, message: Value) {
        if let Some(host) = message.get("polylogue_host") {
            if let Some(ended) = host["ended"].as_str() {
                self.ended = Some(ended.to_owned());
                self.close();
            }
            return;
        }
        if self.first_prompt && self.first_reply.is_none() {
            self.first_reply = match self.protocol {
                // A failed turn result answers the turn with its failure.
                StdioProtocol::ClaudeStreamJson
                    if self.turns > 0
                        && message["type"] == "result"
                        && message["is_error"] == true =>
                {
                    Some(Err(message["result"]
                        .as_str()
                        .or_else(|| message["subtype"].as_str())
                        .unwrap_or("the harness answered its first turn with an error")
                        .to_owned()))
                }
                StdioProtocol::ClaudeStreamJson
                    if self.turns > 0 && message["type"].is_string() =>
                {
                    Some(Ok(()))
                }
                StdioProtocol::Acp if self.prompts.contains(&message["id"]) => {
                    Some(match message.get("error") {
                        Some(error) => Err(error.to_string()),
                        None => Ok(()),
                    })
                }
                StdioProtocol::Acp
                    if matches!(
                        message["method"].as_str(),
                        Some("session/update" | "session/request_permission")
                    ) =>
                {
                    Some(Ok(()))
                }
                _ => None,
            };
        }
        self.absorb_line(message);
        self.queue_changed();
    }

    fn absorb_line(&mut self, message: Value) {
        match self.protocol {
            StdioProtocol::ClaudeStreamJson => match message["type"].as_str() {
                Some("control_request") => {
                    if message["request"]["subtype"] == "can_use_tool" {
                        self.requests.push_back(message);
                    }
                }
                Some("control_cancel_request") => {
                    let id = &message["request_id"];
                    self.requests.retain(|r| &r["request_id"] != id);
                }
                // A finished turn's permission requests are moot.
                Some("result") => {
                    self.turns = self.turns.saturating_sub(1);
                    self.requests.clear();
                }
                _ => {}
            },
            StdioProtocol::Acp => {
                let request = message.get("method").is_some() && message.get("id").is_some();
                if request {
                    if message["method"] == "session/request_permission" {
                        self.requests.push_back(message);
                    } else {
                        // Polylogue offers no file system or terminal to
                        // the agent: refuse other client methods at once.
                        let refusal = json!({"jsonrpc": "2.0", "id": message["id"],
                            "error": {"code": -32601, "message": "Polylogue does not provide this method"}});
                        let _ = self.write(&refusal);
                    }
                } else if message.get("method").is_none() {
                    let id = &message["id"];
                    if self.prompts.contains(id) {
                        self.prompts.retain(|p| p != id);
                        // A delivered prompt the agent answered with an
                        // error ran and failed.
                        if let (Some(error), Some(delivery)) = (
                            message.get("error"),
                            id.as_str()
                                .and_then(|id| id.strip_prefix(DELIVERY_PROMPT_PREFIX)),
                        ) {
                            match &self.on_failed {
                                Some(on_failed) => on_failed(delivery, error.to_string()),
                                None => self
                                    .failed_early
                                    .push((delivery.to_owned(), error.to_string())),
                            }
                        }
                        // A finished prompt's permission requests are moot.
                        self.requests.clear();
                        if let Some((next, delivery)) = self.queued.pop_front() {
                            let sent = self
                                .prompt(&next, delivery.as_deref())
                                .map_err(|e| SendFailure::Unknown(e.to_string()));
                            self.report(delivery.as_deref(), sent);
                        }
                    } else {
                        self.answers.push(message);
                    }
                }
            }
        }
    }
}

const DELIVERY_PROMPT_PREFIX: &str = "delivery:";

/// What a host's relay tells a new connection about its session.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct HostHello {
    /// Deliveries whose ACP prompts are still active.
    pub active: Vec<String>,
    /// Turns the relay was ever given; `None` from a host that does not say.
    pub submitted: Option<u64>,
}

/// The daemon's connection to a session a `polylogue internal host` holds.
pub(crate) struct HostedStdio {
    state: Arc<(Mutex<StdioState>, std::sync::Condvar)>,
}

impl HostedStdio {
    fn connected(
        stream: UnixStream,
        protocol: StdioProtocol,
        protocol_session: String,
    ) -> std::io::Result<(Self, HostHello)> {
        let mut reader = BufReader::new(stream.try_clone()?);
        reader.get_ref().set_read_timeout(Some(HOST_WAIT))?;
        let mut first = String::new();
        reader.read_line(&mut first)?;
        let hello: Value = serde_json::from_str(&first)
            .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))?;
        let turns = hello["polylogue_host"]["turns"]
            .as_array()
            .ok_or_else(|| std::io::Error::other("the host did not send its current turns"))?;
        let (turns, prompts) = match protocol {
            StdioProtocol::ClaudeStreamJson => (turns.len(), Vec::new()),
            StdioProtocol::Acp => (0, turns.clone()),
        };
        let hello_facts = HostHello {
            active: prompts
                .iter()
                .filter_map(|id| id.as_str()?.strip_prefix(DELIVERY_PROMPT_PREFIX))
                .map(str::to_owned)
                .collect(),
            submitted: hello["polylogue_host"]["submitted"].as_u64(),
        };
        reader.get_ref().set_read_timeout(None)?;
        let nonce = format!(
            "{:x}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        );
        let mut state = StdioState {
            protocol,
            writer: stream,
            requests: VecDeque::new(),
            prompts,
            queued: VecDeque::new(),
            on_sent: None,
            on_failed: None,
            failed_early: Vec::new(),
            turns,
            on_queue: None,
            queue_reported: 0,
            answers: Vec::new(),
            closed: false,
            ended: None,
            first_prompt: false,
            first_reply: None,
            protocol_session,
            nonce,
            next_id: 0,
        };
        let unanswered = hello["polylogue_host"]["requests"]
            .as_array()
            .ok_or_else(|| {
                std::io::Error::other("the host did not send its unanswered requests")
            })?;
        for request in unanswered {
            state.absorb_line(request.clone());
        }
        let state = Arc::new((Mutex::new(state), std::sync::Condvar::new()));
        let shared = Arc::clone(&state);
        polylogue_model::spawn_named("polylogue-hosted", move || {
            for line in reader.split(b'\n') {
                let Ok(line) = line else { break };
                let Ok(message) = serde_json::from_slice::<Value>(&line) else {
                    continue;
                };
                shared.0.locked().absorb(message);
                shared.1.notify_all();
            }
            let mut state = shared.0.locked();
            state.close();
            shared.1.notify_all();
        })?;
        Ok((Self { state }, hello_facts))
    }

    /// Sends a request and waits for its answer.
    fn call(&self, method: &str, params: Value) -> std::io::Result<Value> {
        let (mutex, ready) = &*self.state;
        let mut state = mutex.locked();
        let id = state.id();
        let written =
            state.write(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}));
        let deadline = Instant::now() + HOST_WAIT;
        loop {
            if let Some(at) = state.answers.iter().position(|a| a["id"] == id) {
                let answer = state.answers.remove(at);
                if let Some(error) = answer.get("error") {
                    return Err(std::io::Error::other(format!(
                        "the agent refused {method}: {error}"
                    )));
                }
                return Ok(answer["result"].clone());
            }
            if state.closed {
                return Err(std::io::Error::other(
                    state
                        .ended
                        .as_deref()
                        .unwrap_or("the host closed the connection"),
                ));
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    written.err().map_or_else(
                        || format!("the agent did not answer {method}"),
                        |error| error.to_string(),
                    ),
                ));
            }
            state = polylogue_model::unpoisoned(ready.wait_timeout(state, left)).0;
        }
    }

    /// Creates a hosted session: its host, the protocol's session and its
    /// record, with nothing sent to the harness yet. The caller records the
    /// first turn's delivery before giving it with [`CreatedStdio::first_turn`],
    /// so no turn is ever submitted without its record.
    pub(crate) fn create(
        harness: &str,
        protocol: StdioProtocol,
        dir: &Path,
        cwd: &Path,
        spool: &Path,
        started_by: &polylogue_model::Author,
        start_request: &str,
    ) -> std::io::Result<(CreatedStdio, SessionId)> {
        let key = format!("{harness}-{}", uuid::Uuid::now_v7());
        let socket = socket_path(dir, &key);
        let claude_id =
            (protocol == StdioProtocol::ClaudeStreamJson).then(|| uuid::Uuid::new_v4().to_string());
        let (host, stream) = spawn_host(harness, &socket, cwd, spool, claude_id.as_deref())?;
        match Self::begin(
            harness,
            protocol,
            dir,
            &key,
            cwd,
            claude_id,
            stream,
            started_by,
            start_request,
        ) {
            Ok((hosted, session)) => Ok((
                CreatedStdio {
                    hosted,
                    host,
                    dir: dir.to_owned(),
                    key,
                },
                session,
            )),
            Err(error) => {
                // A host that never became a session would hold its agent
                // with nobody to reattach to it.
                stop_host(host);
                remove(dir, &key);
                Err(error)
            }
        }
    }

    /// The protocol's session and its record, on a host that just opened
    /// its socket.
    #[allow(clippy::too_many_arguments)]
    fn begin(
        harness: &str,
        protocol: StdioProtocol,
        dir: &Path,
        key: &str,
        cwd: &Path,
        claude_id: Option<String>,
        stream: UnixStream,
        started_by: &polylogue_model::Author,
        start_request: &str,
    ) -> std::io::Result<(Self, SessionId)> {
        let (hosted, _) = Self::connected(stream, protocol, String::new())?;
        let native = match protocol {
            StdioProtocol::ClaudeStreamJson => claude_id.unwrap_or_default(),
            StdioProtocol::Acp => {
                hosted.call(
                    "initialize",
                    json!({"protocolVersion": 1, "clientCapabilities": {
                        "fs": {"readTextFile": false, "writeTextFile": false}, "terminal": false}}),
                )?;
                let created = hosted.call("session/new", json!({"cwd": cwd, "mcpServers": []}))?;
                let id = created["sessionId"]
                    .as_str()
                    .ok_or_else(|| std::io::Error::other("session/new named no session"))?
                    .to_owned();
                hosted.state.0.locked().protocol_session.clone_from(&id);
                id
            }
        };
        let session = SessionId::parse(&format!("{harness}:{native}"))
            .map_err(|e| std::io::Error::other(e.to_string()))?;
        write_record(
            dir,
            key,
            &Record {
                session: session.to_string(),
                protocol: protocol.host(),
                protocol_session: (protocol == StdioProtocol::Acp).then_some(native),
                started_by: started_by.clone(),
                start_request: Some(start_request.to_owned()),
            },
        )?;
        Ok((hosted, session))
    }

    /// Connects to the host at `socket` and returns what its relay knows:
    /// the delivery IDs whose ACP prompts were active at reattachment, and
    /// how many turns it was ever given.
    pub(crate) fn reattach(socket: &Path, record: &Record) -> std::io::Result<(Self, HostHello)> {
        let protocol = StdioProtocol::of(record.protocol).ok_or_else(|| {
            std::io::Error::other(format!(
                "{} is not a protocol a host relays",
                record.protocol.as_str()
            ))
        })?;
        Self::connected(
            crate::socket::connect(socket)?,
            protocol,
            record.protocol_session.clone().unwrap_or_default(),
        )
    }

    /// Ends a session that never got its first turn: its host stops the
    /// agent and ends with it.
    pub(crate) fn stop(&self) {
        let _ = self
            .state
            .0
            .locked()
            .write(&json!({"polylogue_host": {"stop": true}}));
    }

    /// Reports a delivered prompt the harness answered with an error.
    pub(crate) fn on_failed(&self, on_failed: FailedCallback) {
        let mut state = self.state.0.locked();
        for (delivery, detail) in std::mem::take(&mut state.failed_early) {
            on_failed(&delivery, detail);
        }
        state.on_failed = Some(on_failed);
    }

    /// Reports queued messages' outcomes through `on_sent`.
    pub(crate) fn on_sent(&self, on_sent: SendCallback) {
        self.state.0.locked().on_sent = Some(on_sent);
    }

    /// Reports how many messages wait behind the running turn, now and at
    /// each change.
    pub(crate) fn on_queue(&self, on_queue: QueueChanged) {
        let mut state = self.state.0.locked();
        state.on_queue = Some(on_queue);
        state.queue_reported = 0;
        state.queue_changed();
    }

    /// Sends a message: a user message to Claude (which runs it after the
    /// current turn) or a prompt to an ACP agent; `true` when written now.
    /// A message to an ACP agent whose prompt runs waits for that prompt
    /// (`false`); its outcome is reported through `on_sent` when it is
    /// written or dropped.
    pub(crate) fn send(&self, text: &str, delivery: Option<&str>) -> Result<bool, SendFailure> {
        self.send_before(text, delivery, None)
    }

    pub(crate) fn send_before(
        &self,
        text: &str,
        delivery: Option<&str>,
        before: Option<&BeforeSend<'_>>,
    ) -> Result<bool, SendFailure> {
        let mut state = self.state.0.locked();
        if state.closed {
            return Err(SendFailure::NotSent(
                "the hosted session's host is gone".into(),
            ));
        }
        if let Some(before) = before {
            before().map_err(|error| SendFailure::NotSent(error.to_string()))?;
            if state.turns != 0 || !state.prompts.is_empty() || !state.queued.is_empty() {
                return Err(SendFailure::NotSent(
                    "the hosted session cannot accept an immediate prompt".into(),
                ));
            }
        }
        let written = match state.protocol {
            StdioProtocol::ClaudeStreamJson => state
                .write_before(
                    &json!({
                        "type": "user",
                        "message": {"role": "user", "content": [{"type": "text", "text": text}]},
                        "parent_tool_use_id": null,
                        "session_id": "",
                    }),
                    before,
                )
                .map(|()| {
                    state.turns += 1;
                    true
                }),
            StdioProtocol::Acp if !state.prompts.is_empty() => {
                state
                    .queued
                    .push_back((text.to_owned(), delivery.map(str::to_owned)));
                Ok(false)
            }
            StdioProtocol::Acp => state.prompt_before(text, delivery, before).map(|()| true),
        };
        state.queue_changed();
        written
    }

    pub(crate) fn queued(&self, delivery: &str) -> bool {
        self.state
            .0
            .locked()
            .queued
            .iter()
            .any(|(_, queued)| queued.as_deref() == Some(delivery))
    }

    /// The oldest request awaiting an answer, by the protocol's ID.
    pub(crate) fn request(&self) -> Option<String> {
        let state = self.state.0.locked();
        let request = state.requests.front()?;
        let id = match state.protocol {
            StdioProtocol::ClaudeStreamJson => &request["request_id"],
            StdioProtocol::Acp => &request["id"],
        };
        Some(id.as_str().map_or_else(|| id.to_string(), str::to_owned))
    }

    /// Answers the oldest pending request.
    pub(crate) fn answer(
        &self,
        approve: bool,
        text: Option<&str>,
    ) -> std::io::Result<Option<crate::protocol::acts::AnswerCancellation>> {
        let mut state = self.state.0.locked();
        let request = state
            .requests
            .front()
            .ok_or_else(|| std::io::Error::other("no request is pending on the hosted session"))?;
        let reply = answer_message(state.protocol, request, approve, text);
        let cancellation = (reply["result"]["outcome"]["outcome"] == "cancelled").then(|| {
            crate::protocol::acts::AnswerCancellation {
                options: request["params"]["options"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|option| option["kind"].as_str().map(str::to_owned))
                    .collect(),
            }
        });
        state.write(&reply)?;
        state.requests.pop_front();
        Ok(cancellation)
    }

    pub(crate) fn interrupt(&self) -> std::io::Result<()> {
        let mut state = self.state.0.locked();
        match state.protocol {
            StdioProtocol::ClaudeStreamJson => {
                let id = state.id();
                state.write(&json!({"type": "control_request", "request_id": id,
                    "request": {"subtype": "interrupt"}}))
            }
            StdioProtocol::Acp => {
                if state.prompts.is_empty() {
                    return Err(std::io::Error::other("no prompt is running"));
                }
                for (_, delivery) in std::mem::take(&mut state.queued) {
                    state.report(
                        delivery.as_deref(),
                        Err(SendFailure::NotSent(
                            "the running prompt was interrupted before it was sent".into(),
                        )),
                    );
                }
                state.queue_changed();
                let session = state.protocol_session.clone();
                state.write(&json!({"jsonrpc": "2.0", "method": "session/cancel",
                    "params": {"sessionId": session}}))?;
                // ACP: after a cancel the client answers every pending
                // permission request `cancelled`.
                for request in std::mem::take(&mut state.requests) {
                    state.write(&json!({"jsonrpc": "2.0", "id": request["id"],
                        "result": {"outcome": {"outcome": "cancelled"}}}))?;
                }
                Ok(())
            }
        }
    }

    /// Whether the host is still connected.
    pub(crate) fn open(&self) -> bool {
        !self.state.0.locked().closed
    }
}

impl Drop for HostedStdio {
    /// Closes the connection, which ends its reader; the host keeps the
    /// agent running for the next connection.
    fn drop(&mut self) {
        let _ = self
            .state
            .0
            .locked()
            .writer
            .shutdown(std::net::Shutdown::Both);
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
