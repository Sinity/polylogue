//! The daemon's live event writers: the process watcher, the harness
//! registry readers and the commit watcher; and the live clock, which puts transitions that come
//! from the passage of time alone on the change feed. The writers append lines to the hook spool's
//! `process/`, `registry/` and `git/` directories, which the daemon then reads like any other
//! growing input, so everything they observe is a stored input that a
//! rebuild reads again.
//!
//! **Process watcher.** The roots are the harness processes that sessions'
//! live events say are alive. Linux uses pidfds for immediate root exit
//! events and reads descendants from `/proc/<pid>/task/*/children`. macOS
//! checks roots with native process records and confirmed absence. It has
//! no descendant sampler. Earlier boots and proven exits produce
//! `RootGone`; an unavailable native record alone leaves the root unknown.
//!
//! **Registry readers.** Claude Code keeps one `sessions/<pid>.json` per
//! process with its own status word; each change of a file is written as
//! one `Status` line carrying the file whole, plus the process identity.
//! Codex runs its sessions on a shared app-server; while its control socket
//! exists, each change of a loaded thread's status is written as one
//! `ThreadStatus` line carrying the status object whole.

use polylogue_model::JsonExt as _;
use polylogue_model::SessionId;
use polylogue_model::live::ProcessIdentity;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::os::fd::OwnedFd;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::{Duration, Instant, SystemTime};

mod pending;
mod platform;
pub(crate) use pending::{PendingLines, SharedStatus};
pub(crate) use platform::pidfd;

#[cfg(test)]
pub(crate) mod fake_codex;
#[cfg(test)]
mod tests;

/// Descendants of a session with an open tool call are read this often.
const SAMPLE_OPEN_CALL: Duration = Duration::from_secs(1);
/// Descendants of other sessions are read this often: background shells
/// and servers outlive the calls that started them.
const SAMPLE_QUIET: Duration = Duration::from_secs(15);

/// Where the writers read and write.
#[derive(Debug, Clone)]
pub(crate) struct Paths {
    /// The hook spool directory; lines go to its `process/` and `registry/`.
    pub spool: PathBuf,
    /// Whether the writers record into the spool. A daemon that reads no
    /// sources writes nothing there: the spool may be another daemon's,
    /// which would read the lines in. The live clock runs either way.
    pub record: bool,
    /// Claude Code's per-process registry directory.
    pub claude_sessions: PathBuf,
    /// Codex's app-server control socket.
    pub codex_socket: PathBuf,
    /// Where the status reader says whether that socket answers.
    pub codex_reach: CodexReach,
}

/// What `/proc/<pid>/stat` says about a process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Stat {
    pub ppid: u32,
    /// An exited process not yet reaped by its parent.
    pub zombie: bool,
    /// Clock ticks after boot (field 22).
    pub start: u64,
    pub comm: String,
}

/// Parses a `/proc/<pid>/stat` line. The command name is in parentheses
/// and may itself hold spaces and parentheses, so fields are counted from
/// the last `)`.
pub(crate) fn parse_stat(line: &str) -> Option<Stat> {
    let open = line.find('(')?;
    let close = line.rfind(')')?;
    let comm = line.get(open + 1..close)?.to_owned();
    let mut rest = line.get(close + 1..)?.split_whitespace();
    // Fields after the name: 3 state, 4 ppid, …, 22 start time.
    let zombie = rest.next()? == "Z";
    let ppid = rest.next()?.parse().ok()?;
    let start = rest.nth(17)?.parse().ok()?;
    Some(Stat {
        ppid,
        start,
        comm,
        zombie,
    })
}

fn stat(proc_root: &Path, pid: u32) -> Option<Stat> {
    parse_stat(&std::fs::read_to_string(proc_root.join(pid.to_string()).join("stat")).ok()?)
}

/// This boot's identity; `None` if the kernel identity is unavailable.
pub(crate) fn boot_id() -> Option<String> {
    polylogue_store::kernel_boot_id().ok()
}

/// The process identity of `pid` now, on this boot.
pub(crate) fn identity(pid: u32) -> Option<ProcessIdentity> {
    Some(ProcessIdentity {
        boot: boot_id()?,
        pid,
        start: platform::process_start(pid)?.0,
    })
}

/// The process identity of `pid` now, on this boot, when it runs: a zombie
/// has exited and answers nothing.
pub(crate) fn live_identity(pid: u32) -> Option<ProcessIdentity> {
    let (start, zombie) = platform::process_start(pid)?;
    if zombie {
        return None;
    }
    Some(ProcessIdentity {
        boot: boot_id()?,
        pid,
        start,
    })
}

/// When a process that started `start` clock ticks after boot started, in
/// wall-clock nanoseconds. `btime` has one-second resolution, so this may
/// be up to a second early.
pub(crate) fn started_ns(start: u64) -> Option<i128> {
    // SAFETY: sysconf reads a constant.
    #[allow(unsafe_code)]
    let ticks = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
    let ticks = i128::from(u64::try_from(ticks).ok().filter(|ticks| *ticks > 0)?);
    let boot = i128::from(boot_time_ms()?) * 1_000_000;
    Some(boot + i128::from(start) * 1_000_000_000 / ticks)
}

/// When this boot started, in milliseconds, from `btime` in `/proc/stat`.
pub(crate) fn boot_time_ms() -> Option<i64> {
    let text = std::fs::read_to_string("/proc/stat").ok()?;
    let seconds: i64 = text
        .lines()
        .find_map(|l| l.strip_prefix("btime "))?
        .trim()
        .parse()
        .ok()?;
    Some(seconds * 1000)
}

/// Every descendant of `root`, by pid, from the kernel's child lists.
pub(crate) fn descendants(proc_root: &Path, root: u32) -> BTreeMap<u32, Stat> {
    let mut out = BTreeMap::new();
    let mut queue = vec![root];
    while let Some(pid) = queue.pop() {
        let Ok(tasks) = std::fs::read_dir(proc_root.join(pid.to_string()).join("task")) else {
            continue;
        };
        for task in tasks.flatten() {
            let Ok(children) = std::fs::read_to_string(task.path().join("children")) else {
                continue;
            };
            for child in children
                .split_whitespace()
                .filter_map(|c| c.parse::<u32>().ok())
            {
                if child != root
                    && !out.contains_key(&child)
                    && let Some(s) = stat(proc_root, child)
                {
                    out.insert(child, s);
                    queue.push(child);
                }
            }
        }
    }
    out
}

/// One line for the spool: `route` is `process` or `registry`.
pub(crate) fn line(
    route: &str,
    event: &str,
    session: &SessionId,
    at: jiff::Timestamp,
    payload: Value,
) -> Value {
    json!({
        "at_ns": at.as_nanosecond().to_string(),
        "event": event,
        "payload": payload,
        "provider": session.origin().as_str(),
        "route": route,
        "session_id": session.native().to_string(),
    })
}

fn spool_file(spool: &Path, route: &str, boot: &str) -> std::io::Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    let dir = spool.join(route);
    std::fs::create_dir_all(&dir)?;
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .open(dir.join(format!("{boot}.ndjson")))
}

/// Keep only the unwritten suffix when an owned spool write fails.
fn write_pending(bytes: &mut Vec<u8>, writer: &mut impl Write) -> std::io::Result<()> {
    let mut written = 0;
    let result = loop {
        if written == bytes.len() {
            break Ok(());
        }
        match writer.write(&bytes[written..]) {
            Ok(0) => break Err(std::io::ErrorKind::WriteZero.into()),
            Ok(n) => written += n,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => break Err(error),
        }
    };
    bytes.drain(..written);
    result
}

fn identity_payload(identity: &ProcessIdentity) -> Value {
    json!({"pid": identity.pid, "start": identity.start, "boot_id": identity.boot})
}

/// One watched root.
struct WatchedRoot {
    root: ProcessIdentity,
    pidfd: Option<OwnedFd>,
    children: BTreeMap<(u32, u64), Stat>,
    next_sample: Instant,
    open_call: bool,
}

/// The process watcher's state between steps.
pub(crate) struct Watcher {
    proc_root: Option<PathBuf>,
    boot: String,
    boot_time_ms: Option<i64>,
    watched: BTreeMap<String, WatchedRoot>,
    /// Roots already queued gone, until their `RootGone` is committed and
    /// the live events stop naming them.
    reported_gone: BTreeSet<(String, ProcessIdentity)>,
    /// Process observations not yet appended, including a partial line.
    pending: PendingLines,
}

impl Watcher {
    pub(crate) fn new(
        proc_root: Option<PathBuf>,
        boot: String,
        boot_time_ms: Option<i64>,
        status: SharedStatus,
    ) -> Self {
        Self {
            proc_root,
            boot,
            boot_time_ms,
            watched: BTreeMap::new(),
            reported_gone: BTreeSet::new(),
            pending: PendingLines::new("process", "process", status),
        }
    }

    /// The process spool has one writer. Failed appends keep the original
    /// bytes, so later samples retry without changing times or line identities.
    fn append_process(&mut self, spool: &Path, lines: &[Value]) -> std::io::Result<()> {
        self.pending.append(spool, &self.boot, lines)
    }

    /// Brings the watched set in line with the roots the live events name
    /// and returns the lines for roots found gone and for new roots.
    pub(crate) fn update_roots(
        &mut self,
        roots: &[polylogue_store::LiveRoot],
        now: jiff::Timestamp,
    ) -> Vec<Value> {
        let mut out = Vec::new();
        let wanted: BTreeSet<&str> = roots.iter().map(|r| r.session.as_str()).collect();
        self.watched.retain(|s, _| wanted.contains(s.as_str()));
        let named: BTreeSet<(String, ProcessIdentity)> = roots
            .iter()
            .map(|r| (r.session.clone(), r.root.clone()))
            .collect();
        self.reported_gone.retain(|k| named.contains(k));
        for r in roots {
            if self
                .reported_gone
                .contains(&(r.session.clone(), r.root.clone()))
            {
                continue;
            }
            let Ok(session) = SessionId::parse(&r.session) else {
                continue;
            };
            if let Some(w) = self.watched.get_mut(&r.session)
                && w.root == r.root
            {
                w.open_call = r.open_call;
                continue;
            }
            self.watched.remove(&r.session);
            let Some(running) = self.root_running(&r.root) else {
                continue;
            };
            if !running {
                self.reported_gone
                    .insert((r.session.clone(), r.root.clone()));
                let at = if r.root.boot != self.boot {
                    // An earlier boot ended when this one began or before.
                    self.boot_time_ms
                        .and_then(|ms| jiff::Timestamp::from_millisecond(ms).ok())
                        .unwrap_or(now)
                } else {
                    now
                };
                out.push(line(
                    "process",
                    "RootGone",
                    &session,
                    at,
                    identity_payload(&r.root),
                ));
                continue;
            }
            let pidfd = pidfd(r.root.pid);
            let mut started = identity_payload(&r.root);
            started["role"] = json!("harness");
            if let Some(s) = self
                .proc_root
                .as_deref()
                .and_then(|root| stat(root, r.root.pid))
            {
                started["ppid"] = json!(s.ppid);
                started["comm"] = json!(s.comm);
            }
            out.push(line("process", "Started", &session, now, started));
            self.watched.insert(
                r.session.clone(),
                WatchedRoot {
                    root: r.root.clone(),
                    pidfd,
                    children: BTreeMap::new(),
                    next_sample: Instant::now(),
                    open_call: r.open_call,
                },
            );
        }
        out
    }

    /// Read the kernel's current directory only while the watched process
    /// still has the same identity. Recorded cwd values never authorize reads.
    fn instructions(&self) -> BTreeSet<PathBuf> {
        let mut files = BTreeSet::new();
        let Some(proc_root) = &self.proc_root else {
            return files;
        };
        for (session, watched) in &self.watched {
            let Ok(id) = SessionId::parse(session) else {
                continue;
            };
            let Some(tool) = polylogue_sources::locations::TOOLS
                .iter()
                .find(|tool| tool.name == id.origin().as_str())
            else {
                continue;
            };
            if self.root_running(&watched.root) != Some(true) {
                continue;
            }
            let cwd = match std::fs::read_link(
                proc_root.join(watched.root.pid.to_string()).join("cwd"),
            ) {
                Ok(cwd) => cwd,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                Err(error) => {
                    polylogue_store::log!(warning, "reading live process directory: {error}");
                    continue;
                }
            };
            if self.root_running(&watched.root) != Some(true) {
                continue;
            }
            let Some(repository) = ::git_identity::repository_of(&cwd) else {
                continue;
            };
            for directory in cwd
                .ancestors()
                .take_while(|dir| dir.starts_with(&repository))
            {
                for location in tool
                    .locations
                    .iter()
                    .filter(|location| location.in_repository)
                {
                    let path = directory.join(location.pattern);
                    match path.symlink_metadata() {
                        Ok(metadata) if metadata.is_file() => {
                            files.insert(path);
                        }
                        Ok(_) => {}
                        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                        Err(error) => polylogue_store::log!(
                            warning,
                            "checking repository instruction file: {error}"
                        ),
                    }
                }
            }
        }
        files
    }

    /// Whether `root` still runs. An inaccessible native record leaves this
    /// unknown and must not end the archived process interval.
    fn root_running(&self, root: &ProcessIdentity) -> Option<bool> {
        if root.boot != self.boot {
            return Some(false);
        }
        if let Some(proc_root) = &self.proc_root {
            return Some(
                stat(proc_root, root.pid).is_some_and(|s| s.start == root.start && !s.zombie),
            );
        }
        platform::root_running(root.pid, root.start)
    }

    /// Lines for roots whose pidfd reports an exit, or, without pidfd
    /// support, whose process is gone at a sample.
    pub(crate) fn exited(&mut self, ready: &BTreeSet<String>, now: jiff::Timestamp) -> Vec<Value> {
        let mut out = Vec::new();
        let gone: Vec<String> = self
            .watched
            .iter()
            .filter(|(session, w)| {
                ready.contains(*session)
                    || (w.pidfd.is_none() && self.root_running(&w.root) == Some(false))
            })
            .map(|(s, _)| s.clone())
            .collect();
        for session_key in gone {
            let w = self.watched.remove(&session_key).expect("listed above");
            self.reported_gone
                .insert((session_key.clone(), w.root.clone()));
            let Ok(session) = SessionId::parse(&session_key) else {
                continue;
            };
            for (pid, start) in w.children.keys() {
                out.push(line(
                    "process",
                    "Ended",
                    &session,
                    now,
                    json!({"pid": pid, "start": start, "boot_id": self.boot}),
                ));
            }
            out.push(line(
                "process",
                "RootGone",
                &session,
                now,
                identity_payload(&w.root),
            ));
        }
        out
    }

    /// Reads the descendants of every root whose sample is pending and returns
    /// lines for what changed.
    pub(crate) fn sample(&mut self, now: jiff::Timestamp, instant: Instant) -> Vec<Value> {
        let mut out = Vec::new();
        let Some(proc_root) = &self.proc_root else {
            return out;
        };
        for (session_key, w) in &mut self.watched {
            if w.next_sample > instant {
                continue;
            }
            w.next_sample = instant
                + if w.open_call {
                    SAMPLE_OPEN_CALL
                } else {
                    SAMPLE_QUIET
                };
            let Ok(session) = SessionId::parse(session_key) else {
                continue;
            };
            let found: BTreeMap<(u32, u64), Stat> = descendants(proc_root, w.root.pid)
                .into_iter()
                .map(|(pid, s)| ((pid, s.start), s))
                .collect();
            for ((pid, start), s) in &found {
                if !w.children.contains_key(&(*pid, *start)) {
                    let base = proc_root.join(pid.to_string());
                    let argv: Vec<String> = std::fs::read(base.join("cmdline"))
                        .map(|b| {
                            b.split(|c| *c == 0)
                                .filter(|a| !a.is_empty())
                                .map(|a| String::from_utf8_lossy(a).into_owned())
                                .collect()
                        })
                        .unwrap_or_default();
                    let cwd = std::fs::read_link(base.join("cwd"))
                        .ok()
                        .map(|p| p.to_string_lossy().into_owned());
                    out.push(line(
                        "process",
                        "Started",
                        &session,
                        now,
                        json!({"pid": pid, "start": start, "boot_id": self.boot, "ppid": s.ppid,
                               "comm": s.comm, "argv": argv, "cwd": cwd, "role": "child"}),
                    ));
                }
            }
            for (pid, start) in w.children.keys() {
                if !found.contains_key(&(*pid, *start)) {
                    out.push(line(
                        "process",
                        "Ended",
                        &session,
                        now,
                        json!({"pid": pid, "start": start, "boot_id": self.boot}),
                    ));
                }
            }
            w.children = found;
        }
        out
    }

    /// The time until the next due sample.
    fn next_wake(&self) -> Duration {
        if self.proc_root.is_none() {
            return SAMPLE_OPEN_CALL;
        }
        let now = Instant::now();
        self.watched
            .values()
            .map(|w| w.next_sample.saturating_duration_since(now))
            .min()
            .unwrap_or(SAMPLE_QUIET)
            .min(SAMPLE_QUIET)
    }

    /// Waits up to `timeout` for a root's exit; returns the sessions whose
    /// pidfd is readable.
    pub(crate) fn wait(&self, timeout: Duration) -> BTreeSet<String> {
        use rustix::event::{PollFd, PollFlags, poll};
        let keys: Vec<&String> = self
            .watched
            .iter()
            .filter(|(_, w)| w.pidfd.is_some())
            .map(|(k, _)| k)
            .collect();
        let mut fds: Vec<PollFd<'_>> = self
            .watched
            .values()
            .filter_map(|w| w.pidfd.as_ref())
            .map(|fd| PollFd::new(fd, PollFlags::IN))
            .collect();
        if fds.is_empty() {
            return BTreeSet::new();
        }
        let timeout = rustix::event::Timespec::try_from(timeout).ok();
        if poll(&mut fds, timeout.as_ref()).is_err() {
            return BTreeSet::new();
        }
        fds.iter()
            .zip(keys)
            .filter(|(fd, _)| !fd.revents().is_empty())
            .map(|(_, k)| k.clone())
            .collect()
    }
}

/// The registry reader's state: each file's last modification seen.
pub(crate) struct Registry {
    dir: PathBuf,
    seen: BTreeMap<PathBuf, SystemTime>,
}

impl Registry {
    pub(crate) fn new(dir: PathBuf) -> Self {
        Self {
            dir,
            seen: BTreeMap::new(),
        }
    }

    /// Lines for registry files that changed since the last read.
    pub(crate) fn read(
        &mut self,
        now: jiff::Timestamp,
        identity_of: impl Fn(u32) -> Option<ProcessIdentity>,
    ) -> Vec<Value> {
        let Ok(entries) = std::fs::read_dir(&self.dir) else {
            self.seen.clear();
            return Vec::new();
        };
        let mut out = Vec::new();
        let mut present = BTreeSet::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().is_none_or(|e| e != "json") {
                continue;
            }
            present.insert(path.clone());
            let Ok(modified) = entry.metadata().and_then(|m| m.modified()) else {
                continue;
            };
            if self.seen.get(&path) == Some(&modified) {
                continue;
            }
            self.seen.insert(path.clone(), modified);
            let Some(registry) = std::fs::read(&path)
                .ok()
                .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            else {
                continue;
            };
            let (Some(native), Some(status)) = (registry.str("sessionId"), registry.str("status"))
            else {
                continue;
            };
            let Ok(session) = SessionId::parse(&format!("claude-code:{native}")) else {
                continue;
            };
            let mut payload = json!({"status": status, "registry": registry});
            if let Some(identity) = registry
                .u64("pid")
                .and_then(|pid| u32::try_from(pid).ok())
                .and_then(&identity_of)
            {
                payload["pid"] = json!(identity.pid);
                payload["start"] = json!(identity.start);
                payload["boot_id"] = json!(identity.boot);
            }
            out.push(line("registry", "Status", &session, now, payload));
        }
        self.seen.retain(|p, _| present.contains(p));
        out
    }
}

/// Whether Codex's app-server answers, as the status reader last found it:
/// the reason its last connection failed, until one succeeds. Acts that
/// would reach the app-server read it and report it unavailable at once
/// rather than waiting on a socket known not to answer; daemon status shows
/// it.
#[derive(Debug, Clone, Default)]
pub(crate) struct CodexReach(std::sync::Arc<std::sync::Mutex<Option<(PathBuf, String)>>>);

impl CodexReach {
    fn failed(&self, socket: &Path, reason: String) {
        *polylogue_model::unpoisoned(self.0.lock()) = Some((socket.to_owned(), reason));
    }

    fn connected(&self) {
        *polylogue_model::unpoisoned(self.0.lock()) = None;
    }

    /// Why the app-server behind `socket` cannot be reached now, if the
    /// reader found so.
    pub(crate) fn unavailable(&self, socket: &Path) -> Option<String> {
        polylogue_model::unpoisoned(self.0.lock())
            .as_ref()
            .filter(|(failed, _)| failed == socket)
            .map(|(_, reason)| reason.clone())
    }

    /// Why the app-server cannot be reached now, for daemon status.
    pub(crate) fn reason(&self) -> Option<String> {
        polylogue_model::unpoisoned(self.0.lock())
            .as_ref()
            .map(|(_, reason)| reason.clone())
    }
}

/// How long the Codex status reader waits for one answer from the
/// app-server before it drops the connection and connects again later.
const CODEX_ANSWER: Duration = Duration::from_secs(2);

#[derive(Debug, thiserror::Error)]
#[error("codex app-server refused {method}: {error}")]
pub(crate) struct CodexRefusal {
    pub(crate) method: String,
    error: Value,
}

/// An act that may have reached Codex's app-server: a frame that did not go
/// out whole, or a request sent whose answer did not come.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub(crate) struct CodexUnsure(String);

/// A JSON-RPC connection to Codex's shared app-server over its control
/// socket. The socket speaks WebSocket (Codex 0.174's `app-server --listen
/// unix://`): each JSON-RPC message is one text frame. One reader thread
/// takes frames as they come; requests and answers are written between its
/// reads.
pub(crate) struct CodexConnection {
    socket:
        std::sync::Arc<std::sync::Mutex<tungstenite::WebSocket<std::os::unix::net::UnixStream>>>,
    lines: crossbeam_channel::Receiver<Value>,
    open: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Why the reader ended the connection, when it was for a reason of its
    /// own (a message over the size limit).
    ended: std::sync::Arc<std::sync::Mutex<Option<String>>>,
    /// Writers waiting for the connection, whom the reader lets in first.
    writers: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    /// A frame did not go out whole, so the connection was dropped.
    abandoned: bool,
    next_id: u64,
    /// Notifications and server requests that arrived while an answer was
    /// awaited, in arrival order.
    pending: Vec<Value>,
    /// The app-server's user agent from `initialize`: which Codex answered.
    pub(crate) user_agent: String,
}

/// How long the reader holds the connection for one read before it lets a
/// writer in.
const CODEX_READ_SLICE: Duration = Duration::from_millis(20);

/// The largest WebSocket frame or message read from Codex's app-server.
/// `thread/resume` answers with every turn of a thread, so this bounds the
/// threads Polylogue can reattach to; long Codex threads reach hundreds of
/// megabytes of events, whose turns are a fraction of that. The library
/// checks a frame's declared length against it before reserving room, and
/// a message is held about three times over (frame, text, parsed value), so
/// this stays well inside the daemon's memory limit. A thread whose answer
/// is larger is refused with a reason naming the limit.
const CODEX_MESSAGE_LIMIT: usize = 1 << 30;

/// Why a Codex app-server could not be talked to: its control socket does
/// not speak the WebSocket JSON-RPC this Polylogue speaks.
#[derive(Debug, thiserror::Error)]
#[error(
    "Codex's app-server control socket {socket} did not accept a WebSocket JSON-RPC connection \
     ({cause}); Polylogue speaks the transport of Codex 0.174's `app-server --listen unix://`"
)]
pub(crate) struct CodexTransport {
    socket: String,
    cause: String,
}

impl CodexConnection {
    /// Connects to the control socket at `socket` and initializes the
    /// session. A socket that refuses the WebSocket upgrade, or a peer that
    /// does not answer `initialize`, is refused with [`CodexTransport`].
    pub(crate) fn open(socket: &Path) -> std::io::Result<Self> {
        Self::open_with(socket, Value::Null)
    }

    /// The same, opted into the app-server's experimental methods (its
    /// thread queue, `thread/queue/*`).
    pub(crate) fn open_experimental(socket: &Path) -> std::io::Result<Self> {
        Self::open_with(socket, json!({"experimentalApi": true}))
    }

    fn open_with(socket: &Path, capabilities: Value) -> std::io::Result<Self> {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Mutex};
        let refused = |cause: String| {
            std::io::Error::other(CodexTransport {
                socket: socket.display().to_string(),
                cause,
            })
        };
        let stream = crate::socket::connect_within(socket, CODEX_ANSWER)?;
        stream.set_read_timeout(Some(CODEX_ANSWER))?;
        stream.set_write_timeout(Some(CODEX_ANSWER))?;
        let limits = tungstenite::protocol::WebSocketConfig::default()
            .max_message_size(Some(CODEX_MESSAGE_LIMIT))
            .max_frame_size(Some(CODEX_MESSAGE_LIMIT));
        let (websocket, _) =
            tungstenite::client::client_with_config("ws://localhost/", stream, Some(limits))
                .map_err(|error| refused(format!("handshake: {error}")))?;
        websocket
            .get_ref()
            .set_read_timeout(Some(CODEX_READ_SLICE))?;
        let socket_handle = Arc::new(Mutex::new(websocket));
        let open = Arc::new(AtomicBool::new(true));
        let ended = Arc::new(Mutex::new(None));
        let writers = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (sender, lines) = crossbeam_channel::unbounded();
        {
            let socket_handle = Arc::clone(&socket_handle);
            let open = Arc::clone(&open);
            let ended = Arc::clone(&ended);
            let writers = Arc::clone(&writers);
            polylogue_model::spawn_named("polylogue-codex", move || {
                // The connection is closed however the reader ends, a panic
                // included.
                struct Closes(Arc<AtomicBool>);
                impl Drop for Closes {
                    fn drop(&mut self) {
                        self.0.store(false, Ordering::Release);
                    }
                }
                let _closes: Closes = Closes(Arc::clone(&open));
                while open.load(Ordering::Acquire) {
                    // A writer waiting for the connection goes first: the
                    // lock is not fair, and a reader taking it back after
                    // each slice could keep a writer out for seconds.
                    if writers.load(Ordering::Acquire) > 0 {
                        std::thread::sleep(CODEX_READ_SLICE / 4);
                        continue;
                    }
                    let read = polylogue_model::unpoisoned(socket_handle.lock()).read();
                    match read {
                        Ok(tungstenite::Message::Text(text)) => {
                            if let Ok(value) = serde_json::from_str::<Value>(text.as_str())
                                && sender.send(value).is_err()
                            {
                                break;
                            }
                        }
                        Ok(tungstenite::Message::Close(_)) => break,
                        Ok(_) => {}
                        Err(tungstenite::Error::Io(error))
                            if matches!(
                                error.kind(),
                                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                            ) =>
                        {
                            // Let a writer in between reads.
                            std::thread::yield_now();
                        }
                        Err(tungstenite::Error::Capacity(cause)) => {
                            *polylogue_model::unpoisoned(ended.lock()) = Some(format!(
                                "Codex's app-server sent a message larger than the {} MiB \
                                 Polylogue reads ({cause}); the thread stays readable \
                                 through its transcript",
                                CODEX_MESSAGE_LIMIT >> 20
                            ));
                            break;
                        }
                        Err(_) => break,
                    }
                }
            })?;
        }
        let mut connection = Self {
            socket: socket_handle,
            lines,
            open,
            ended,
            writers,
            abandoned: false,
            next_id: 0,
            pending: Vec::new(),
            user_agent: String::new(),
        };
        let mut initialize =
            json!({"clientInfo": {"name": "polylogue", "version": env!("CARGO_PKG_VERSION")}});
        if !capabilities.is_null() {
            initialize["capabilities"] = capabilities;
        }
        let answer = connection
            .call("initialize", initialize)
            .map_err(|error| refused(format!("initialize: {error}")))?;
        connection.user_agent = answer.str("userAgent").unwrap_or_default().to_owned();
        connection.notify("initialized", Value::Null)?;
        Ok(connection)
    }

    /// Sends one message. One that does not go out whole drops the
    /// connection: its rest stays in the WebSocket library's write buffer,
    /// and anything later written on the connection (another act, the reply
    /// to a ping, the close) would send it after it was reported failed.
    /// Such a message may have reached the app-server ([`CodexUnsure`]); one
    /// refused before anything was written did not.
    fn send(
        &mut self,
        message: &Value,
        before: Option<&crate::hosting::BeforeSend<'_>>,
    ) -> std::io::Result<()> {
        use std::sync::atomic::Ordering;
        let text = serde_json::to_string(message)?;
        self.writers.fetch_add(1, Ordering::AcqRel);
        let mut socket = polylogue_model::unpoisoned(self.socket.lock());
        self.writers.fetch_sub(1, Ordering::AcqRel);
        if !self.open.load(Ordering::Acquire) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotConnected,
                self.why_closed("the connection to Codex's app-server is closed"),
            ));
        }
        if let Some(before) = before {
            before()?;
        }
        let Err(error) = socket.send(tungstenite::Message::text(text)) else {
            return Ok(());
        };
        // Shut down under the lock, so the reader thread writes nothing in
        // between.
        self.open.store(false, Ordering::Release);
        self.abandoned = true;
        // Preserve the write failure that made this connection unusable.
        socket.get_ref().shutdown(std::net::Shutdown::Both).ok();
        Err(match error {
            tungstenite::Error::Io(cause) => std::io::Error::new(
                cause.kind(),
                CodexUnsure(format!(
                    "a message to Codex's app-server did not go out whole: {cause}"
                )),
            ),
            refused => std::io::Error::other(refused),
        })
    }

    /// `what`, with the reason the reader ended the connection, if it did.
    fn why_closed(&self, what: &str) -> String {
        match &*polylogue_model::unpoisoned(self.ended.lock()) {
            Some(reason) => format!("{what}: {reason}"),
            None => what.to_owned(),
        }
    }

    /// Whether this side dropped the connection after a message did not go
    /// out whole; the app-server may still hold what it was serving.
    pub(crate) fn abandoned(&self) -> bool {
        self.abandoned
    }

    pub(crate) fn notify(&mut self, method: &str, params: Value) -> std::io::Result<()> {
        let mut message = json!({"jsonrpc": "2.0", "method": method});
        if !params.is_null() {
            message["params"] = params;
        }
        self.send(&message, None)
    }

    /// Sends a request and waits for its answer; messages that arrive
    /// meanwhile are kept for [`Self::take_pending`].
    pub(crate) fn call(&mut self, method: &str, params: Value) -> std::io::Result<Value> {
        self.call_before(method, params, None)
    }

    pub(crate) fn call_before(
        &mut self,
        method: &str,
        params: Value,
        before: Option<&crate::hosting::BeforeSend<'_>>,
    ) -> std::io::Result<Value> {
        self.next_id += 1;
        let id = self.next_id;
        self.send(
            &json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}),
            before,
        )?;
        let deadline = Instant::now() + CODEX_ANSWER;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            // The request went out: without an answer it may have been
            // acted on.
            let message = self.lines.recv_timeout(left).map_err(|error| {
                std::io::Error::new(
                    match error {
                        crossbeam_channel::RecvTimeoutError::Timeout => {
                            std::io::ErrorKind::TimedOut
                        }
                        crossbeam_channel::RecvTimeoutError::Disconnected => {
                            std::io::ErrorKind::UnexpectedEof
                        }
                    },
                    CodexUnsure(
                        self.why_closed(&format!("codex app-server did not answer {method}")),
                    ),
                )
            })?;
            if message.u64("id") == Some(id) && message.get("method").is_none() {
                if let Some(error) = message.get("error") {
                    return Err(std::io::Error::other(CodexRefusal {
                        method: method.into(),
                        error: error.clone(),
                    }));
                }
                return Ok(message.get("result").cloned().unwrap_or(Value::Null));
            }
            self.pending.push(message);
        }
    }

    /// Answers a request the app-server sent.
    pub(crate) fn answer(&mut self, id: &Value, result: Value) -> std::io::Result<()> {
        self.send(&json!({"jsonrpc": "2.0", "id": id, "result": result}), None)
    }

    /// The next notification or server request, waiting up to `timeout`
    /// or until `stop` fires.
    pub(crate) fn next(
        &mut self,
        timeout: Duration,
        stop: &crossbeam_channel::Receiver<()>,
    ) -> WaitOutcome<Value> {
        if !self.pending.is_empty() {
            return WaitOutcome::Arrived(self.pending.remove(0));
        }
        crossbeam_channel::select! {
            recv(self.lines) -> message => match message {
                Ok(message) => WaitOutcome::Arrived(message),
                Err(_) => WaitOutcome::Closed,
            },
            recv(stop) -> _ => WaitOutcome::Stopped,
            default(timeout) => WaitOutcome::Quiet,
        }
    }

    /// Whether the connection to the app-server is still open.
    pub(crate) fn is_running(&mut self) -> bool {
        self.open.load(std::sync::atomic::Ordering::Acquire)
    }

    /// The notifications and server requests received so far.
    pub(crate) fn take_pending(&mut self) -> Vec<Value> {
        while let Ok(message) = self.lines.try_recv() {
            self.pending.push(message);
        }
        std::mem::take(&mut self.pending)
    }
}

impl Drop for CodexConnection {
    fn drop(&mut self) {
        let mut socket = polylogue_model::unpoisoned(self.socket.lock());
        // A connection already closed, or dropped after a failed send,
        // writes nothing more.
        if self.open.swap(false, std::sync::atomic::Ordering::AcqRel) {
            // Drop cannot retry a close handshake after the peer has disconnected.
            socket.close(None).and_then(|()| socket.flush()).ok();
        }
    }
}

/// The word a Codex thread status states: the first active flag
/// (`waitingOnApproval`, `waitingOnUserInput`), else its type (`active`,
/// `idle`, `systemError`, `notLoaded`).
pub(crate) fn codex_status_word(status: &Value) -> Option<String> {
    status
        .array("activeFlags")
        .and_then(|flags| flags.first())
        .or_else(|| status.get("type"))
        .and_then(Value::as_str)
        .map(str::to_owned)
}

/// What a wait on the Codex app-server ended with.
#[derive(Debug, PartialEq)]
pub(crate) enum WaitOutcome<T> {
    Arrived(T),
    /// Nothing within the wait.
    Quiet,
    /// The app-server closed the connection.
    Closed,
    /// The reader's stop signal fired.
    Stopped,
}

/// The Codex status reader: while Codex's app-server control socket
/// exists, it lists the loaded threads and their statuses and writes one
/// registry line per thread whose status changed, the status object whole.
/// A thread that leaves the loaded list is written `notLoaded`.
pub(crate) struct CodexStatus {
    socket: PathBuf,
    reach: CodexReach,
    connection: Option<CodexConnection>,
    seen: BTreeMap<String, Value>,
    /// After a failed connection: how long the reader waits before
    /// connecting again, and when it may.
    backoff: Duration,
    retry_at: Option<Instant>,
}

/// The first wait after a failed Codex connection, and the longest.
const CODEX_RETRY_FIRST: Duration = Duration::from_secs(1);
const CODEX_RETRY_MAX: Duration = Duration::from_secs(60);

/// The wait before the next connection after one more failure.
pub(crate) fn next_codex_backoff(previous: Duration) -> Duration {
    (previous * 2).clamp(CODEX_RETRY_FIRST, CODEX_RETRY_MAX)
}

impl CodexStatus {
    pub(crate) fn new(socket: PathBuf, reach: CodexReach) -> Self {
        Self {
            socket,
            reach,
            connection: None,
            seen: BTreeMap::new(),
            backoff: Duration::ZERO,
            retry_at: None,
        }
    }

    /// Drops the connection and waits longer before the next one, so a
    /// silent or failing app-server never turns into a stream of attempts.
    /// The first failure after a working connection, or after start, is
    /// logged with its reason; the retries that follow are not.
    fn connection_failed(&mut self, reason: &dyn std::fmt::Display) {
        self.reach.failed(&self.socket, reason.to_string());
        if self.backoff.is_zero() {
            polylogue_store::log!(
                warning,
                "codex status reader: no connection to the app-server: {reason}"
            );
        }
        self.connection = None;
        self.backoff = next_codex_backoff(self.backoff);
        self.retry_at = Some(Instant::now() + self.backoff);
    }

    /// Lines for thread statuses that changed since the last read. One
    /// connection serves every read while the app-server answers.
    pub(crate) fn read(
        &mut self,
        now: jiff::Timestamp,
        stop: &crossbeam_channel::Receiver<()>,
    ) -> Option<Vec<Value>> {
        if !matches!(stop.try_recv(), Err(crossbeam_channel::TryRecvError::Empty)) {
            return None;
        }
        if !self.socket.exists() {
            // Nothing listens: an act's own connection fails at once, and
            // a workstation without Codex is not a failure to report.
            self.reach.connected();
            self.connection = None;
            self.backoff = Duration::ZERO;
            self.retry_at = None;
            return Some(self.forget_all(now));
        }
        if self.connection.is_none() {
            if self.retry_at.is_some_and(|at| Instant::now() < at) {
                return Some(Vec::new());
            }
            match CodexConnection::open(&self.socket) {
                Ok(connection) => {
                    if !self.backoff.is_zero() {
                        polylogue_store::log!(
                            info,
                            "codex status reader: connected to {}",
                            connection.user_agent
                        );
                    }
                    self.connection = Some(connection);
                }
                Err(error) => {
                    self.connection_failed(&error);
                    return Some(Vec::new());
                }
            }
        }
        let Some(connection) = self.connection.as_mut() else {
            return Some(Vec::new());
        };
        match Self::statuses(connection, stop) {
            Ok(None) => None,
            Ok(Some(current)) => {
                self.reach.connected();
                self.backoff = Duration::ZERO;
                self.retry_at = None;
                Some(self.changes(current, now))
            }
            Err(error) => {
                self.connection_failed(&error);
                Some(Vec::new())
            }
        }
    }

    /// Every loaded thread's status now, by thread ID.
    fn statuses(
        connection: &mut CodexConnection,
        stop: &crossbeam_channel::Receiver<()>,
    ) -> std::io::Result<Option<BTreeMap<String, Value>>> {
        // A partial list would mark every unseen thread as unloaded.
        let stopped = || !matches!(stop.try_recv(), Err(crossbeam_channel::TryRecvError::Empty));
        let mut threads = Vec::new();
        let mut cursor = Value::Null;
        loop {
            if stopped() {
                return Ok(None);
            }
            let page = connection.call("thread/loaded/list", json!({"cursor": cursor}))?;
            threads.extend(
                page.array("data")
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .map(str::to_owned),
            );
            match page.get("nextCursor") {
                Some(next) if next.is_string() => cursor = next.clone(),
                _ => break,
            }
        }
        let mut out = BTreeMap::new();
        for thread in threads {
            if stopped() {
                return Ok(None);
            }
            let read = connection.call(
                "thread/read",
                json!({"threadId": thread, "includeTurns": false}),
            )?;
            if let Some(status) = read.pointer("/thread/status") {
                out.insert(thread, status.clone());
            }
        }
        // Status changes announced meanwhile are already in the reads.
        connection.take_pending();
        Ok(Some(out))
    }

    fn changes(&mut self, current: BTreeMap<String, Value>, now: jiff::Timestamp) -> Vec<Value> {
        let mut out = Vec::new();
        for (thread, status) in &current {
            if self.seen.get(thread) != Some(status)
                && let Some(line) = codex_line(thread, status, now)
            {
                out.push(line);
            }
        }
        for thread in self.seen.keys() {
            if !current.contains_key(thread)
                && let Some(line) = codex_line(thread, &json!({"type": "notLoaded"}), now)
            {
                out.push(line);
            }
        }
        self.seen = current;
        out
    }

    /// Waits up to `timeout`, or until `stop` fires, for a
    /// `thread/status/changed` notification and returns its line when the
    /// status changed; without a connection it waits only for `stop`.
    pub(crate) fn next_change(
        &mut self,
        timeout: Duration,
        now: jiff::Timestamp,
        stop: &crossbeam_channel::Receiver<()>,
    ) -> WaitOutcome<Value> {
        let Some(connection) = self.connection.as_mut() else {
            return match stop.recv_timeout(timeout) {
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => WaitOutcome::Quiet,
                Ok(()) | Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                    WaitOutcome::Stopped
                }
            };
        };
        let message = match connection.next(timeout, stop) {
            WaitOutcome::Arrived(message) => message,
            WaitOutcome::Closed => {
                self.connection_failed(&"the app-server closed the connection");
                return WaitOutcome::Closed;
            }
            other @ (WaitOutcome::Quiet | WaitOutcome::Stopped) => return other,
        };
        self.status_change(&message, now)
            .map_or(WaitOutcome::Quiet, WaitOutcome::Arrived)
    }

    /// The line for a `thread/status/changed` notification whose status
    /// differs from the one already seen.
    fn status_change(&mut self, message: &Value, now: jiff::Timestamp) -> Option<Value> {
        if message.str("method") != Some("thread/status/changed") {
            return None;
        }
        let params = message.get("params")?;
        let thread = params.get("threadId")?.as_str()?.to_owned();
        let status = params.get("status")?.clone();
        if self.seen.get(&thread) == Some(&status) {
            return None;
        }
        let line = codex_line(&thread, &status, now);
        self.seen.insert(thread, status);
        line
    }

    fn forget_all(&mut self, now: jiff::Timestamp) -> Vec<Value> {
        self.changes(BTreeMap::new(), now)
    }
}

fn codex_line(thread: &str, status: &Value, now: jiff::Timestamp) -> Option<Value> {
    let session = SessionId::parse(&format!("codex:{thread}")).ok()?;
    let word = codex_status_word(status)?;
    Some(line(
        "registry",
        "ThreadStatus",
        &session,
        now,
        json!({"status": word, "registry": {"threadId": thread, "status": status}}),
    ))
}

/// Runs git in `top` and returns its output bytes when it succeeds.
fn git(top: &Path, args: &[&str]) -> Option<Vec<u8>> {
    let output = std::process::Command::new("git")
        .arg("--no-optional-locks")
        .arg("-C")
        .arg(top)
        .args(args)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    output.status.success().then_some(output.stdout)
}

/// The commit HEAD names in `top`.
fn head(top: &Path) -> Option<String> {
    git(top, &["rev-parse", "HEAD"]).map(|out| String::from_utf8_lossy(&out).trim().to_owned())
}

/// The reflog of a worktree's HEAD, which Git appends to on every commit:
/// `.git/logs/HEAD`, or for a linked worktree, in the directory its `.git`
/// file names.
fn head_log(top: &Path) -> Option<PathBuf> {
    let dot_git = top.join(".git");
    if dot_git.is_dir() {
        return Some(dot_git.join("logs/HEAD"));
    }
    let text = std::fs::read_to_string(&dot_git).ok()?;
    let dir = PathBuf::from(text.trim().strip_prefix("gitdir:")?.trim());
    Some(
        if dir.is_absolute() {
            dir
        } else {
            top.join(dir)
        }
        .join("logs/HEAD"),
    )
}

/// One watched worktree: its reflog's modification time and HEAD when last
/// read.
struct Worktree {
    modified: Option<SystemTime>,
    head: Option<String>,
}

/// The commit watcher: for the worktrees of running sessions with a
/// list of edited files, it notices HEAD moving (the reflog changes; one `stat` per
/// worktree per step), lists the new commits with their files, and writes
/// one `Commit` line per session whose edited files a commit contains, naming
/// those files. Live state then drops them from the edited files. No command text
/// is read; the files come from Git.
#[derive(Default)]
pub(crate) struct CommitWatcher {
    worktrees: BTreeMap<PathBuf, Worktree>,
}

impl CommitWatcher {
    pub(crate) fn read(
        &mut self,
        edited_files: &[polylogue_store::LiveEditedFiles],
        now: jiff::Timestamp,
    ) -> Vec<Value> {
        let mut by_worktree: BTreeMap<PathBuf, Vec<&polylogue_store::LiveEditedFiles>> =
            BTreeMap::new();
        for edited in edited_files {
            if let Some(top) = git_identity::repository_of(Path::new(&edited.cwd)) {
                by_worktree.entry(top).or_default().push(edited);
            }
        }
        self.worktrees
            .retain(|top, _| by_worktree.contains_key(top));
        let mut out = Vec::new();
        for (top, sessions) in by_worktree {
            let modified = head_log(&top)
                .and_then(|log| std::fs::metadata(log).ok())
                .and_then(|m| m.modified().ok());
            let Some(seen) = self.worktrees.get_mut(&top) else {
                let head = head(&top);
                self.worktrees.insert(top, Worktree { modified, head });
                continue;
            };
            if seen.modified == modified {
                continue;
            }
            let head = head(&top);
            if head == seen.head {
                seen.modified = modified;
                continue;
            }
            let commits = match (&seen.head, &head) {
                (Some(old), Some(new)) => {
                    let Some(log) = git(
                        &top,
                        &[
                            "log",
                            "-z",
                            "--format=%x01%H %ct",
                            "--name-only",
                            &format!("{old}..{new}"),
                        ],
                    ) else {
                        // A failed read keeps the old position, so the next
                        // step reads the same range again.
                        continue;
                    };
                    parse_commits(&log)
                }
                _ => Vec::new(),
            };
            seen.modified = modified;
            seen.head = head;
            for (commit, seconds, files) in commits {
                let at = jiff::Timestamp::from_second(seconds).unwrap_or(now);
                let files: BTreeSet<PathBuf> = files.iter().map(|f| top.join(f)).collect();
                for edited in &sessions {
                    let cwd = Path::new(&edited.cwd);
                    let contained: Vec<&String> = edited
                        .files
                        .iter()
                        .filter(|path| {
                            let path = Path::new(path.as_str());
                            files.contains(path) || files.contains(&cwd.join(path))
                        })
                        .collect();
                    if contained.is_empty() {
                        continue;
                    }
                    let Ok(session) = SessionId::parse(&edited.session) else {
                        continue;
                    };
                    out.push(line(
                        "git",
                        "Commit",
                        &session,
                        at,
                        json!({"commit": commit, "worktree": top, "files": contained}),
                    ));
                }
            }
        }
        out
    }
}

/// `git log -z --format=%x01%H %ct --name-only` output as (commit, commit
/// time in seconds, files). `-z` keeps paths unquoted, so a path with
/// unusual characters equals the one the session edited. A path that is
/// not UTF-8 names no edited file and is skipped; the rest of its commit
/// stays.
pub(crate) fn parse_commits(output: &[u8]) -> Vec<(String, i64, Vec<String>)> {
    let mut commits: Vec<(String, i64, Vec<String>)> = Vec::new();
    let mut open = false;
    for token in output.split(|byte| *byte == 0) {
        let Ok(token) = std::str::from_utf8(token) else {
            continue;
        };
        if let Some(header) = token.strip_prefix('\u{1}') {
            let parsed = header
                .split_once(' ')
                .and_then(|(commit, seconds)| Some((commit, seconds.parse().ok()?)));
            open = parsed.is_some();
            if let Some((commit, seconds)) = parsed {
                commits.push((commit.to_owned(), seconds, Vec::new()));
            }
        } else if open && let Some(last) = commits.last_mut() {
            let file = token.strip_prefix('\n').unwrap_or(token);
            if !file.is_empty() {
                last.2.push(file.to_owned());
            }
        }
    }
    commits
}

/// The live clock: a session whose `live_until` has passed changed state
/// with no new event, and each such transition is put on the change
/// feed once, so followers see it without polling. A reading at `now`
/// gives every instant after `now`; the clock remembers the latest
/// reading and hands out each remembered instant once it has passed.
#[derive(Default)]
pub(crate) struct LiveClock {
    pending: BTreeMap<String, i64>,
}

impl LiveClock {
    /// Remembers every session's next `until`, read at some instant.
    pub(crate) fn remember(&mut self, untils: &[(String, i64)]) {
        self.pending = untils.iter().cloned().collect();
    }

    /// Takes the sessions whose remembered instant has passed.
    pub(crate) fn take_due(&mut self, now_ms: i64) -> Vec<String> {
        let due: Vec<String> = self
            .pending
            .iter()
            .filter(|(_, until)| **until <= now_ms)
            .map(|(session, _)| session.clone())
            .collect();
        for session in &due {
            self.pending.remove(session);
        }
        due
    }

    /// How long until the earliest remembered instant.
    pub(crate) fn wait(&self, now_ms: i64) -> Option<Duration> {
        self.pending
            .values()
            .min()
            .map(|n| Duration::from_millis(u64::try_from(n - now_ms).unwrap_or(0)))
    }
}

/// How often the readers re-read the archive's live sessions when no
/// commit has changed them.
const REFRESH: Duration = Duration::from_secs(15);

/// The Codex status reader's own thread: while the control socket exists
/// it reads the loaded threads' statuses every second and takes
/// `thread/status/changed` notifications as they come between readings;
/// after a failed connection it waits one second before the next, doubling
/// with each further failure up to a minute.
fn run_codex(
    mut codex: CodexStatus,
    spool: PathBuf,
    boot: String,
    clock: polylogue_model::WallClock,
    stop: crossbeam_channel::Receiver<()>,
    status: SharedStatus,
) -> std::io::Result<()> {
    let mut pending = PendingLines::new("registry", "codex-status", status);
    loop {
        let Some(lines) = codex.read(clock.now(), &stop) else {
            return pending.append(&spool, &boot, &[]);
        };
        // PendingLines records failures and retains the bytes until a retry.
        // The stop path below returns any outstanding error.
        pending.append(&spool, &boot, &lines).ok();
        let deadline = Instant::now() + SAMPLE_OPEN_CALL;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            match codex.next_change(left, clock.now(), &stop) {
                WaitOutcome::Arrived(line) => {
                    pending.append(&spool, &boot, &[line]).ok();
                }
                WaitOutcome::Stopped => return pending.append(&spool, &boot, &[]),
                WaitOutcome::Quiet | WaitOutcome::Closed => {}
            }
        }
    }
}

/// Runs the writers and the live clock until `stop` fires.
pub(crate) fn run(
    daemon: std::sync::Arc<crate::daemon::service::Daemon>,
    paths: Paths,
    clock: polylogue_model::WallClock,
    stop: Receiver<()>,
) -> std::io::Result<()> {
    let Some(boot) = boot_id() else {
        return Err(std::io::Error::other(
            "cannot read boot identity for live event recording",
        ));
    };
    // Dropping the sender stops the Codex status reader at once, wherever
    // it is waiting.
    let (codex_stop, codex_stopped) = crossbeam_channel::bounded::<()>(0);
    let record = paths.record;
    let codex = if !record {
        None
    } else {
        let reader = CodexStatus::new(paths.codex_socket.clone(), paths.codex_reach.clone());
        let (spool, boot, clock, stop) = (
            paths.spool.clone(),
            boot.clone(),
            clock.clone(),
            codex_stopped,
        );
        let status = std::sync::Arc::clone(&daemon.live_spool);
        polylogue_model::spawn_named("polylogue-codex-status", move || {
            run_codex(reader, spool, boot, clock, stop, status)
        })
        .map(Some)?
    };
    let proc_root = cfg!(target_os = "linux").then(|| PathBuf::from("/proc"));
    let boot_time = proc_root.as_ref().and_then(|_| boot_time_ms());
    let mut watcher = Watcher::new(
        proc_root,
        boot.clone(),
        boot_time,
        std::sync::Arc::clone(&daemon.live_spool),
    );
    let mut registry = Registry::new(paths.claude_sessions.clone());
    let mut registry_lines = PendingLines::new(
        "registry",
        "claude-registry",
        std::sync::Arc::clone(&daemon.live_spool),
    );
    let mut git_lines = PendingLines::new("git", "git", std::sync::Arc::clone(&daemon.live_spool));
    let mut live_clock = LiveClock::default();
    let mut commit_watcher = CommitWatcher::default();
    let commits = daemon.writer().content_and_authored_commits();
    let mut roots = Vec::new();
    let mut edited_files = Vec::new();
    let mut refreshed: Option<Instant> = None;
    loop {
        let now = clock.now();
        let now_ms = now.as_millisecond();
        // The archive's live sessions change only with a commit (or, for
        // a stale session, a day later): read them again after a commit.
        let mut changed = polylogue_store::completion::CommittedParts::default();
        while let Ok(parts) = commits.try_recv() {
            changed.merge(parts);
        }
        let due = live_clock.take_due(now_ms);
        let refresh_due = refreshed.is_none_or(|at| at.elapsed() >= REFRESH);
        if changed.content || refresh_due {
            // Read one snapshot for all three watches. On failure keep
            // the previous sets so no root loses its Ended lines.
            if let Ok(reader) = daemon.reads.reader()
                && let Ok(live) = reader.running_candidates(now_ms)
            {
                roots = live.roots();
                edited_files = live.edited_files(now_ms);
                live_clock.remember(&live.untils(now_ms));
            }
            // Commits between scheduled samples must not postpone checking
            // the same process for changed files or a new working directory.
            if refresh_due {
                refreshed = Some(Instant::now());
            }
        }
        if changed.content || changed.authored || refresh_due {
            crate::daemon::service::acts::finish_ended(&daemon, now_ms, false);
        }
        if !due.is_empty()
            && let Err(error) = daemon.writer().live_clock(due)
        {
            polylogue_store::log!(warning, "live clock update failed: {error}");
        }
        if record {
            let mut process_lines = watcher.update_roots(&roots, now);
            if refresh_due || !process_lines.is_empty() {
                let instructions = watcher.instructions();
                if !instructions.is_empty() {
                    daemon.capture_instructions(instructions);
                }
            }
            process_lines.extend(watcher.sample(now, Instant::now()));
            // Each stream records failed appends and retries its own pending bytes.
            // Keep sampling the others and report any remaining failure at shutdown.
            watcher.append_process(&paths.spool, &process_lines).ok();
            registry_lines
                .append(&paths.spool, &boot, &registry.read(now, identity))
                .ok();
            git_lines
                .append(
                    &paths.spool,
                    &boot,
                    &commit_watcher.read(&edited_files, now),
                )
                .ok();
        }
        // Wake for the next sample, a root's exit, the next clock
        // transition, new roots (at most a second later) or the stop signal.
        let wake = watcher
            .next_wake()
            .min(SAMPLE_OPEN_CALL)
            .min(live_clock.wait(now_ms).unwrap_or(SAMPLE_OPEN_CALL));
        let polled = watcher.watched.values().any(|w| w.pidfd.is_some());
        let ready = if polled {
            watcher.wait(wake)
        } else {
            BTreeSet::new()
        };
        let gone = watcher.exited(&ready, clock.now());
        if record {
            // Exit lines share the same pending queue as process samples.
            watcher.append_process(&paths.spool, &gone).ok();
        }
        match stop.recv_timeout(if polled { Duration::ZERO } else { wake }) {
            Err(RecvTimeoutError::Timeout) => {}
            Ok(()) | Err(RecvTimeoutError::Disconnected) => {
                drop(codex_stop);
                let Some(codex) = codex else {
                    return Ok(());
                };
                let mut failure = codex
                    .join()
                    .unwrap_or_else(|_| Err(std::io::Error::other("Codex status worker panicked")))
                    .err();
                let result = watcher.append_process(&paths.spool, &[]);
                for result in [
                    result,
                    registry_lines.append(&paths.spool, &boot, &[]),
                    git_lines.append(&paths.spool, &boot, &[]),
                ] {
                    if let Err(error) = result {
                        failure.get_or_insert(error);
                    }
                }
                return failure.map_or(Ok(()), |error| {
                    Err(std::io::Error::other(format!(
                        "live event spool drain: {error}"
                    )))
                });
            }
        }
    }
}
