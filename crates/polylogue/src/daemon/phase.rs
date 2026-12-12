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

polylogue_model::stored_names! {
    /// The daemon's phase.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum Phase {
        Opening => "opening",
        Serving => "serving",
        Stopping => "stopping",
        StoppedForStorage => "stopped_for_storage",
        Ended => "ended",
    }
}

/// One published phase.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct Record {
    pub phase: Phase,
    /// The step of opening or stopping in progress.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<String>,
    /// The daemon process that published it.
    pub process: ProcessIdentity,
    /// For a storage failure, what failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
    /// For an ended run, how it ended.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end: Option<RunEnd>,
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
pub(crate) fn read(path: &Path) -> std::io::Result<Option<Record>> {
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
pub(crate) fn publish(
    path: &Path,
    phase: Phase,
    step: Option<&str>,
    failure: Option<String>,
    end: Option<RunEnd>,
) -> std::io::Result<()> {
    let Some(process) = crate::live_events::identity(std::process::id()) else {
        return Ok(());
    };
    let directory = path
        .parent()
        .filter(|directory| !directory.as_os_str().is_empty());
    if let Some(directory) = directory {
        crate::config::create_private_dir(directory)?;
    }
    let record = Record {
        phase,
        step: step.map(str::to_owned),
        process,
        failure,
        end,
    };
    let bytes = serde_json::to_vec(&record).map_err(std::io::Error::other)?;
    match phase {
        Phase::Ended | Phase::StoppedForStorage => {
            polylogue_engine::atomic_write::write_atomic(path, &bytes, None)
        }
        // Clients use these reports while the daemon runs. Atomic replacement
        // also leaves the last report visible after a process crash in this boot.
        Phase::Opening | Phase::Serving | Phase::Stopping => {
            let mut report = tempfile::NamedTempFile::new_in(directory.unwrap_or(Path::new(".")))?;
            report.write_all(&bytes)?;
            report.persist(path).map_err(|error| error.error)?;
            Ok(())
        }
    }
}

/// What the record at `path` says now: a storage failure of this boot, or
/// the phase of a daemon process that still runs; `None` for anything else.
pub(crate) fn current(path: &Path) -> std::io::Result<Option<Record>> {
    let Some(record) = read(path)? else {
        return Ok(None);
    };
    let holds = match record.phase {
        Phase::StoppedForStorage => {
            crate::live_events::boot_id().as_deref() == Some(record.process.boot.as_str())
        }
        Phase::Opening | Phase::Serving | Phase::Stopping | Phase::Ended => {
            crate::live_events::live_identity(record.process.pid).as_ref() == Some(&record.process)
        }
    };
    Ok(holds.then_some(record))
}

/// Why nothing answers on `socket`, as the reason every client reports.
pub(crate) fn not_running(socket: &Path) -> polylogue_model::Reason {
    use polylogue_model::Reason;
    let step = |record: &Record| record.step.clone().unwrap_or_default();
    match current(&path(socket)) {
        Ok(Some(record)) => match record.phase {
            Phase::StoppedForStorage => Reason::DaemonStoppedForStorage {
                failure: record.failure.unwrap_or_default(),
            },
            Phase::Opening => Reason::DaemonOpening {
                step: step(&record),
            },
            // A daemon that still runs and no longer listens is closing.
            Phase::Stopping | Phase::Serving | Phase::Ended => Reason::DaemonStopping {
                step: step(&record),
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

/// How the run that last published at `path` ended: what it recorded, or
/// `unknown` when it claimed a phase and never recorded an end; `None` when
/// nothing was published since the machine started (the runtime directory
/// is emptied at a restart), or the record cannot be read.
pub(crate) fn ended(path: &Path) -> Option<RunEnd> {
    let record = read(path).ok()??;
    Some(match record.phase {
        Phase::Ended => record.end.unwrap_or(RunEnd::Unknown),
        Phase::StoppedForStorage => RunEnd::Failed {
            kind: "io".into(),
            message: record.failure.unwrap_or_default(),
        },
        Phase::Opening | Phase::Serving | Phase::Stopping => RunEnd::Unknown,
    })
}

/// How this process's previous daemon run ended, read once by
/// [`remember_previous_run`] before this run publishes anything; one daemon
/// runs per process.
static PREVIOUS_RUN: std::sync::OnceLock<Option<RunEnd>> = std::sync::OnceLock::new();

pub(crate) fn remember_previous_run(path: &Path) {
    let _ = PREVIOUS_RUN.set(ended(path));
}

pub(crate) fn previous_run() -> Option<RunEnd> {
    PREVIOUS_RUN.get().cloned().flatten()
}

#[cfg(test)]
mod tests;
