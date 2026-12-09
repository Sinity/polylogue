//! Whether the Polylogue process calling the daemon runs the daemon's own
//! build. A process keeps the binary it was started with: an MCP server an
//! agent session started before an activation outlives it, and its requests
//! and answers may no longer match the daemon's. The daemon refuses such a
//! caller with a reason that says which side is older and what to restart,
//! before reading its request, so the caller never waits on or misreads an
//! answer (docs/operations.md, the daemon's states).
//!
//! A build is one executable file: the peer's `/proc/<pid>/exe` and the
//! daemon's own name the same file (device and inode) when they run one
//! build, however each was started, and still do after a newer build
//! replaced the file on disk. Only callers whose executable is named
//! `polylogue` are compared; other clients (the Python client, scripts)
//! speak the documented protocol and are not builds of this program.
use std::os::unix::fs::MetadataExt as _;
use std::path::{Path, PathBuf};

/// An executable file and when a process started it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Running {
    pub file: (u64, u64),
    pub path: PathBuf,
    /// Clock ticks after boot (`/proc/<pid>/stat`, field 22).
    pub started: u64,
}

impl Running {
    /// The process `pid` as `/proc` shows it.
    pub(crate) fn of(pid: &str) -> std::io::Result<Self> {
        let proc = Path::new("/proc").join(pid);
        let metadata = std::fs::metadata(proc.join("exe"))?;
        let path = std::fs::read_link(proc.join("exe"))?;
        let stat = std::fs::read_to_string(proc.join("stat"))?;
        // The command name, in parentheses, may hold spaces and parentheses.
        let started = stat
            .rsplit_once(')')
            .and_then(|(_, rest)| rest.split_whitespace().nth(19))
            .and_then(|field| field.parse().ok())
            .ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("{}: no start time", proc.join("stat").display()),
                )
            })?;
        Ok(Self {
            file: (metadata.dev(), metadata.ino()),
            path,
            started,
        })
    }

    /// Whether the file is a `polylogue` executable; a file replaced since
    /// the process started reads as `<path> (deleted)`.
    fn is_polylogue(&self) -> bool {
        let name = self.path.file_name().map(|name| name.to_string_lossy());
        name.as_deref()
            .map(|name| name.strip_suffix(" (deleted)").unwrap_or(name))
            == Some("polylogue")
    }

    fn named(&self) -> String {
        self.path.display().to_string()
    }
}

/// The reason to refuse `peer`, a process calling a daemon that runs as
/// `daemon`, or `None` when they run one build or the peer is no build of
/// Polylogue.
pub(crate) fn refusal(daemon: &Running, peer: &Running) -> Option<polylogue_model::Reason> {
    use polylogue_model::Reason;
    if peer.file == daemon.file || !peer.is_polylogue() {
        return None;
    }
    let client = peer.named();
    let daemon_named = daemon.named();
    Some(if peer.started < daemon.started {
        Reason::ClientOlderThanDaemon {
            client,
            daemon: daemon_named,
        }
    } else {
        Reason::DaemonOlderThanClient {
            client,
            daemon: daemon_named,
        }
    })
}

/// The daemon process, read once: its executable stays the file it started
/// with.
pub(crate) fn this_daemon() -> Option<&'static Running> {
    static THIS: std::sync::OnceLock<Option<Running>> = std::sync::OnceLock::new();
    THIS.get_or_init(|| Running::of("self").ok()).as_ref()
}

#[cfg(test)]
mod tests;
