//! The hook command's per-process-lifetime spool.
//!
//! Each harness process lifetime writes to one append-only `.ndjson` file named
//! `{boot_id}-{pid}-{start}.ndjson` (falling back to `{pid}.ndjson` only when
//! boot or process start identity is unavailable). An exclusive file lock
//! keeps the lines of concurrent hooks of one process whole; if a prior
//! hook died mid-write leaving a non-newline-terminated tail, the next append
//! writes a single `\n` before its line so the partial bytes are preserved
//! verbatim and subsequent complete events remain readable. The lock protects
//! nothing else: no one rotates or takes over a spool file, and its readers
//! do not lock it. A hook that cannot have the lock soon writes its line to a
//! file of its own beside it.
//!
//! Appending does not sync. A sync on a busy disk can take seconds in a wait
//! that not even a kill ends, so a hook that syncs holds up its harness, and
//! no deadline and no thread changes that. The archive syncs the bytes when
//! it stores them.
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Seek, SeekFrom, Write},
    os::unix::fs::{FileExt, OpenOptionsExt},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

/// How long a hook waits for the lock. A holder only writes one line.
const LOCK_BUDGET: Duration = Duration::from_millis(100);

/// Identity of one harness process lifetime for hook-spool addressing.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum ProcessKey {
    Identified { boot: String, pid: u32, start: u64 },
    Fallback(u32),
}

impl ProcessKey {
    pub(super) fn from_identity(
        pid: u32,
        identity: Option<&polylogue_model::live::ProcessIdentity>,
    ) -> Self {
        match identity {
            Some(id) => Self::Identified {
                boot: id.boot.clone(),
                pid: id.pid,
                start: id.start,
            },
            None => Self::Fallback(pid),
        }
    }

    pub(super) fn for_pid(pid: u32) -> Self {
        let identity = crate::live_events::identity(pid);
        Self::from_identity(pid, identity.as_ref())
    }

    pub(super) fn pid(&self) -> u32 {
        match self {
            Self::Identified { pid, .. } | Self::Fallback(pid) => *pid,
        }
    }

    pub(super) fn start(&self) -> Option<u64> {
        match self {
            Self::Identified { start, .. } => Some(*start),
            Self::Fallback(_) => None,
        }
    }
}

pub(super) fn path(directory: &Path, key: &ProcessKey) -> PathBuf {
    match key {
        ProcessKey::Identified { boot, pid, start } => {
            directory.join(format!("{boot}-{pid}-{start}.ndjson"))
        }
        ProcessKey::Fallback(pid) => directory.join(format!("{pid}.ndjson")),
    }
}

/// Only a process on this boot with its original start token can still
/// take mail. A PID-only fallback file is never a recipient credential.
pub(super) fn live_processes(directory: &Path) -> impl Iterator<Item = ProcessKey> {
    let boot = crate::live_events::boot_id().map(|boot| format!("{boot}-"));
    fs::read_dir(directory)
        .into_iter()
        .flatten()
        .filter_map(move |entry| {
            let entry = entry.ok()?;
            let name = entry.file_name();
            let (pid, start) = name
                .to_str()?
                .strip_prefix(boot.as_ref()?.as_str())?
                .strip_suffix(".ndjson")?
                .split_once('-')?;
            let pid = pid.parse().ok()?;
            let identity = crate::live_events::live_identity(pid)?;
            let key = ProcessKey::from_identity(pid, Some(&identity));
            (start.parse::<u64>().ok()? == identity.start && path(directory, &key) == entry.path())
                .then_some(key)
        })
}

pub(super) fn append(directory: &Path, key: &ProcessKey, line: &[u8]) -> io::Result<()> {
    fs::create_dir_all(directory)?;
    let target = path(directory, key);
    let mut file = open(&target)?;
    if !locked(&file, Instant::now() + LOCK_BUDGET)? {
        file = open(&own_path(&target))?;
        file.lock()?;
    }
    let length = file.metadata()?.len();
    let needs_separator = if length > 0 {
        let mut end = [0u8; 1];
        file.read_exact_at(&mut end, length - 1)?;
        end[0] != b'\n'
    } else {
        false
    };
    file.seek(SeekFrom::End(0))?;
    if needs_separator {
        // Preserve any torn partial line verbatim and start the next complete
        // record on its own line boundary.
        file.write_all(b"\n")?;
    }
    file.write_all(line)
}

fn open(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
}

/// Takes the lock of `file`, or gives up at `until`.
fn locked(file: &File, until: Instant) -> io::Result<bool> {
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(true),
            Err(fs::TryLockError::WouldBlock) if Instant::now() >= until => return Ok(false),
            Err(fs::TryLockError::WouldBlock) => std::thread::sleep(Duration::from_millis(1)),
            Err(fs::TryLockError::Error(error)) => return Err(error),
        }
    }
}

/// The file only this hook process writes, beside the shared `target`.
/// [`live_processes`] takes its name for no harness process.
fn own_path(target: &Path) -> PathBuf {
    target.with_extension(format!("{}.ndjson", std::process::id()))
}
