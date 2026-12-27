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
use polylogue_model::live::usage::{PROCESS_READING, Reading};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::os::fd::OwnedFd;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::{Duration, Instant, SystemTime};

mod codex;
mod commits;
mod pending;
mod platform;
mod stream;
mod usage;
pub(crate) use codex::{
    CodexConnection, CodexReach, CodexRefusal, CodexStatus, CodexUnsure, WaitOutcome,
};
pub(crate) use commits::CommitWatcher;
pub(crate) use pending::{PendingLines, SharedStatus};
pub(crate) use platform::pidfd;
pub(crate) use stream::StreamFacts;
pub(crate) use usage::read_usage;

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
    /// Clock ticks of processor time it and the children it waited for used.
    pub cpu_ticks: Option<u64>,
    pub resident_pages: Option<u64>,
}

/// Parses a `/proc/<pid>/stat` line. The command name is in parentheses
/// and may itself hold spaces and parentheses, so fields are counted from
/// the last `)`.
pub(crate) fn parse_stat(line: &str) -> Option<Stat> {
    let open = line.find('(')?;
    let close = line.rfind(')')?;
    let comm = line.get(open + 1..close)?.to_owned();
    // Fields are numbered from 1 and the first after the name is 3: 4 ppid,
    // 14 to 17 processor time, 22 start time, 24 resident pages.
    let rest: Vec<&str> = line.get(close + 1..)?.split_whitespace().take(22).collect();
    let number = |field: usize| rest.get(field - 3)?.parse::<u64>().ok();
    Some(Stat {
        ppid: rest.get(1)?.parse().ok()?,
        zombie: *rest.first()? == "Z",
        start: number(22)?,
        comm,
        cpu_ticks: (14..=17).map(number).sum(),
        resident_pages: number(24),
    })
}

fn stat(proc_root: &Path, pid: u32) -> Option<Stat> {
    parse_stat(&std::fs::read_to_string(proc_root.join(pid.to_string()).join("stat")).ok()?)
}

/// This boot's identity; `None` if the kernel identity is unavailable.
pub(crate) fn boot_id() -> Option<String> {
    polylogue_store::kernel_boot_id().ok()
}

/// How long this process has existed, from its start as the kernel recorded
/// it: a process that waited for its own program counts that time too.
/// `None` where the kernel does not say.
#[cfg(target_os = "linux")]
pub(crate) fn own_age() -> Option<std::time::Duration> {
    let started = stat(Path::new("/proc"), std::process::id())?.start;
    let started_ms = started.checked_mul(1_000)? / platform::ticks_per_second()?;
    let uptime = std::fs::read_to_string("/proc/uptime").ok()?;
    Some(std::time::Duration::from_millis(
        uptime_ms(&uptime)?.saturating_sub(started_ms),
    ))
}

/// The first number of `/proc/uptime`, seconds with two decimals.
#[cfg(target_os = "linux")]
fn uptime_ms(text: &str) -> Option<u64> {
    let (seconds, hundredths) = text.split_whitespace().next()?.split_once('.')?;
    let seconds: u64 = seconds.parse().ok()?;
    let hundredths: u64 = hundredths.parse().ok()?;
    seconds.checked_mul(1_000)?.checked_add(hundredths * 10)
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn own_age() -> Option<std::time::Duration> {
    None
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
    let ticks = i128::from(platform::ticks_per_second()?);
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
    add_descendants(proc_root, root, &mut out);
    out
}

/// Adds the descendants of `root` that `out` does not hold.
fn add_descendants(proc_root: &Path, root: u32, out: &mut BTreeMap<u32, Stat>) {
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
}

/// The processes that belong to `root`: its descendants, and those seen as
/// its descendants before that still run after their parent exited and the
/// kernel gave them another, with their descendants.
fn members(
    proc_root: &Path,
    root: u32,
    before: &BTreeMap<(u32, u64), Watched>,
) -> BTreeMap<(u32, u64), Stat> {
    let mut found = descendants(proc_root, root);
    for &(pid, start) in before.keys() {
        if !found.contains_key(&pid)
            && let Some(s) = stat(proc_root, pid).filter(|s| s.start == start && !s.zombie)
        {
            found.insert(pid, s);
            add_descendants(proc_root, pid, &mut found);
        }
    }
    found
        .into_iter()
        .map(|(pid, s)| ((pid, s.start), s))
        .collect()
}

/// A process's arguments; `None` when they cannot be read.
fn arguments(proc_root: &Path, pid: u32) -> Option<Vec<String>> {
    let bytes = std::fs::read(proc_root.join(pid.to_string()).join("cmdline")).ok()?;
    Some(
        bytes
            .split(|c| *c == 0)
            .filter(|a| !a.is_empty())
            .map(|a| String::from_utf8_lossy(a).into_owned())
            .collect(),
    )
}

/// One line for the spool, whose directory `route` names.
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

/// The latest reading of a watched process and the last one written.
struct Watched {
    comm: String,
    argv: Option<Vec<String>>,
    reading: Reading,
    read_at: jiff::Timestamp,
    written: Reading,
    written_at: Instant,
}

impl Watched {
    fn new(
        comm: String,
        argv: Option<Vec<String>>,
        reading: Reading,
        now: jiff::Timestamp,
        instant: Instant,
    ) -> Self {
        Self {
            comm,
            argv,
            written: reading.clone(),
            reading,
            read_at: now,
            written_at: instant,
        }
    }

    /// Takes a reading. One without counters (the process has just gone)
    /// leaves the last that had some.
    fn read(&mut self, reading: Reading, now: jiff::Timestamp) {
        if reading.unavailable.is_none() || self.reading.unavailable.is_some() {
            self.reading = reading;
            self.read_at = now;
        }
    }

    /// The reading when it is worth another line.
    fn due(&mut self, instant: Instant) -> Option<Value> {
        let since = instant.saturating_duration_since(self.written_at);
        if !usage::worth_writing(&self.written.counters, &self.reading.counters, since) {
            return None;
        }
        self.written = self.reading.clone();
        self.written_at = instant;
        Some(json!(self.reading))
    }

    /// The last reading, for a line written when the process is gone.
    fn last(&self) -> Value {
        json!(Reading {
            read_at_ms: Some(self.read_at.as_millisecond()),
            ..self.reading.clone()
        })
    }
}

/// One watched root.
struct WatchedRoot {
    root: ProcessIdentity,
    pidfd: Option<OwnedFd>,
    own: Watched,
    children: BTreeMap<(u32, u64), Watched>,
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
                if w.open_call != r.open_call {
                    w.open_call = r.open_call;
                    // The quiet interval outlasts most calls: look at once
                    // when one opens, and when it ends for what it left.
                    w.next_sample = w.next_sample.min(Instant::now());
                }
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
            let (reading, status) = match self.proc_root.as_deref() {
                Some(root) => usage::read(root, r.root.pid, r.root.start),
                None => (usage::unsupported(), None),
            };
            if let Some(s) = &status {
                started["ppid"] = json!(s.ppid);
                started["comm"] = json!(s.comm);
            }
            started[PROCESS_READING] = json!(reading);
            let comm = status.map(|s| s.comm).unwrap_or_default();
            out.push(line("process", "Started", &session, now, started));
            self.watched.insert(
                r.session.clone(),
                WatchedRoot {
                    root: r.root.clone(),
                    pidfd,
                    own: Watched::new(comm, None, reading, now, Instant::now()),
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
            let mut own = w.own;
            if let Some(proc_root) = &self.proc_root {
                // Until its parent takes its exit status, the root's final
                // counters can still be read.
                own.read(usage::read(proc_root, w.root.pid, w.root.start).0, now);
            }
            for ((pid, start), mut child) in w.children {
                let mut runs = false;
                if let Some(proc_root) = &self.proc_root {
                    let (reading, status) = usage::read(proc_root, pid, start);
                    runs = status.is_some_and(|s| !s.zombie);
                    child.read(reading, now);
                }
                // A background command can outlive the harness. Nothing
                // watches it from here on.
                out.push(line(
                    "process",
                    if runs { "Unwatched" } else { "Ended" },
                    &session,
                    now,
                    json!({"pid": pid, "start": start, "boot_id": self.boot,
                           PROCESS_READING: child.last()}),
                ));
            }
            let mut gone = identity_payload(&w.root);
            gone[PROCESS_READING] = own.last();
            out.push(line("process", "RootGone", &session, now, gone));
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
            w.own
                .read(usage::read(proc_root, w.root.pid, w.root.start).0, now);
            if let Some(reading) = w.own.due(instant) {
                let mut payload = identity_payload(&w.root);
                payload[PROCESS_READING] = reading;
                out.push(line("process", "Usage", &session, now, payload));
            }
            let found = members(proc_root, w.root.pid, &w.children);
            let mut children = BTreeMap::new();
            for ((pid, start), s) in found {
                let (reading, _) = usage::read(proc_root, pid, start);
                let before = w.children.remove(&(pid, start));
                let identity = json!({"pid": pid, "start": start, "boot_id": self.boot});
                // A shell often starts a command by becoming it, which keeps
                // the process and changes its name and arguments.
                let argv = match &before {
                    Some(child) if child.comm == s.comm => child.argv.clone(),
                    _ => arguments(proc_root, pid),
                };
                let child = match before {
                    Some(mut child) if child.argv == argv => {
                        child.comm = s.comm;
                        child.read(reading, now);
                        if let Some(reading) = child.due(instant) {
                            let mut payload = identity;
                            payload[PROCESS_READING] = reading;
                            out.push(line("process", "Usage", &session, now, payload));
                        }
                        child
                    }
                    _ => {
                        let cwd = std::fs::read_link(proc_root.join(pid.to_string()).join("cwd"))
                            .ok()
                            .map(|p| p.to_string_lossy().into_owned());
                        let mut payload = identity;
                        payload["ppid"] = json!(s.ppid);
                        payload["comm"] = json!(s.comm);
                        payload["argv"] = json!(argv);
                        payload["cwd"] = json!(cwd);
                        payload["role"] = json!("child");
                        payload[PROCESS_READING] = json!(reading);
                        out.push(line("process", "Started", &session, now, payload));
                        Watched::new(s.comm, argv, reading, now, instant)
                    }
                };
                children.insert((pid, start), child);
            }
            for ((pid, start), child) in &w.children {
                out.push(line(
                    "process",
                    "Ended",
                    &session,
                    now,
                    json!({"pid": pid, "start": start, "boot_id": self.boot,
                           PROCESS_READING: child.last()}),
                ));
            }
            w.children = children;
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

/// The live clock: a session whose `live_until` has passed changed state
/// with no new event, and each such transition is put on the change
/// feed once, so followers see it without polling. A reading at `now`
/// gives every instant after `now`; the clock remembers the latest
/// reading and hands out each remembered instant once it has passed.
#[derive(Default)]
pub(crate) struct LiveClock {
    pending: BTreeMap<String, i64>,
    unacknowledged: BTreeSet<String>,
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
        for session in due {
            self.pending.remove(&session);
            self.unacknowledged.insert(session);
        }
        self.unacknowledged.iter().cloned().collect()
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
    let mut stream_lines = PendingLines::new(
        "stream",
        "codex-stream",
        std::sync::Arc::clone(&daemon.live_spool),
    );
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
        if !due.is_empty() {
            match daemon.writer().live_clock(due) {
                Ok(()) => live_clock.unacknowledged.clear(),
                Err(error) => polylogue_store::log!(warning, "live clock update failed: {error}"),
            }
        }
        // Taken in even when nothing is recorded: a hosted thread's messages
        // would otherwise pile up until its next act.
        let hosted_lines = daemon.acts.stream_lines();
        if record {
            stream_lines.append(&paths.spool, &boot, &hosted_lines).ok();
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
                    stream_lines.append(&paths.spool, &boot, &daemon.acts.stream_lines()),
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
