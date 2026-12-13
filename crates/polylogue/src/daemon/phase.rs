//! What an archive's daemon is doing, published beside its socket so that
//! a client which cannot connect can say why: the daemon is opening the
//! archive, is stopping, stopped for a storage failure, or is not running.
//! The record is replaced whole by an atomic rename, so a reader sees one
//! version. Only the process it names makes it current: a record whose
//! process no longer runs says nothing, so a daemon that died leaves no
//! claim that it is opening or stopping. A storage failure is kept with the
//! boot it happened in and holds for the rest of that boot (docs/operations.md,
//! storage failure). A run that ends records how (`ended`), and the next
//! start reads that, or the claim of a process that never recorded its end,
//! as how the previous run ended.
use crate::protocol::status::RunEnd;
use polylogue_model::live::ProcessIdentity;
use std::io::Write as _;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "phase", rename_all = "snake_case")]
pub(crate) enum Phase {
    Opening { step: String },
    Serving,
    Stopping { step: String },
    StoppedForStorage { failure: String },
    Ended { end: RunEnd },
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(super) struct Record {
    #[serde(flatten)]
    pub phase: Phase,
    pub process: ProcessIdentity,
}

/// Where the phase of the daemon answering on `socket` is published: beside
/// the socket a link at `socket` names (the managed MCP endpoint, which
/// stays when its daemon has stopped), else beside `socket`.
pub(crate) fn path(socket: &Path) -> PathBuf {
    let socket = match std::fs::read_link(socket) {
        Ok(target) => socket
            .parent()
            .map_or_else(|| target.clone(), |directory| directory.join(&target)),
        Err(_) => socket.to_owned(),
    };
    socket.with_file_name("phase")
}

/// The record at `path`; `Err` when one is there and cannot be read.
pub(super) fn read(path: &Path) -> std::io::Result<Option<Record>> {
    match std::fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes)
            .map(Some)
            .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

/// Publishes this process's `phase` at `path`. A machine that names no boot
/// publishes nothing: no record could be told apart from a later boot's.
pub(super) fn publish(path: &Path, phase: Phase) -> std::io::Result<()> {
    let Some(process) = crate::live_events::identity(std::process::id()) else {
        return Ok(());
    };
    let directory = path
        .parent()
        .filter(|directory| !directory.as_os_str().is_empty());
    if let Some(directory) = directory {
        crate::config::create_private_dir(directory)?;
    }
    let record = Record { phase, process };
    let bytes = serde_json::to_vec(&record).map_err(std::io::Error::other)?;
    match record.phase {
        Phase::Ended { .. } | Phase::StoppedForStorage { .. } => {
            polylogue_engine::atomic_write::write_atomic(path, &bytes, None)
        }
        // Clients use these reports while the daemon runs. Atomic replacement
        // also leaves the last report visible after a process crash in this boot.
        Phase::Opening { .. } | Phase::Serving | Phase::Stopping { .. } => {
            let mut report = tempfile::NamedTempFile::new_in(directory.unwrap_or(Path::new(".")))?;
            report.write_all(&bytes)?;
            report.persist(path).map_err(|error| error.error)?;
            Ok(())
        }
    }
}

/// What the record at `path` says now: a storage failure of this boot, or
/// the phase of a daemon process that still runs; `None` for anything else.
fn current(path: &Path) -> std::io::Result<Option<Record>> {
    let Some(record) = read(path)? else {
        return Ok(None);
    };
    let holds = match record.phase {
        Phase::StoppedForStorage { .. } => {
            crate::live_events::boot_id().as_deref() == Some(record.process.boot.as_str())
        }
        Phase::Opening { .. } | Phase::Serving | Phase::Stopping { .. } | Phase::Ended { .. } => {
            crate::live_events::live_identity(record.process.pid).as_ref() == Some(&record.process)
        }
    };
    Ok(holds.then_some(record))
}

/// Why nothing answers on `socket`, as the reason every client reports.
pub(crate) fn not_running(socket: &Path) -> polylogue_model::Reason {
    use polylogue_model::Reason;
    match current(&path(socket)) {
        Ok(Some(record)) => match record.phase {
            Phase::StoppedForStorage { failure } => Reason::DaemonStoppedForStorage { failure },
            Phase::Opening { step } => Reason::DaemonOpening { step },
            Phase::Stopping { step } => Reason::DaemonStopping { step },
            Phase::Serving | Phase::Ended { .. } => Reason::DaemonStopping {
                step: String::new(),
            },
        },
        Ok(None) => Reason::DaemonNotRunning {
            socket: socket.display().to_string(),
        },
        Err(error) => Reason::DaemonPhaseUnreadable {
            problem: error.to_string(),
        },
    }
}

#[cfg(test)]
mod tests;
