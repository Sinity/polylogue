//! The hook command's per-process-lifetime spool.
//!
//! Each harness process lifetime writes to one append-only `.ndjson` file named
//! `{boot_id}-{pid}-{start}.ndjson` (falling back to `{pid}.ndjson` only when
//! boot or process start identity is unavailable). Exclusive file locking
//! serializes concurrent hook invocations for the same process; if a prior
//! hook died mid-write leaving a non-newline-terminated tail, the next append
//! writes a single `\n` before its line so the partial bytes are preserved
//! verbatim and subsequent complete events remain readable.
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Seek, SeekFrom, Write},
    os::unix::fs::{FileExt, OpenOptionsExt},
    path::{Path, PathBuf},
};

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

/// Pre-upgrade 20-digit segment path, read-only for `OpenCalls` across
/// activation while an older hook binary may still be finishing in flight.
pub(super) fn legacy_segment_path(directory: &Path, pid: u32, segment: u64) -> PathBuf {
    directory.join(format!("{pid}-{segment:020}.ndjson"))
}

/// Lists any pre-upgrade `{pid}-{segment:020}.ndjson` files present in
/// `directory` for `pid`, in ascending segment order.
pub(super) fn legacy_segments(directory: &Path, pid: u32) -> io::Result<Vec<u64>> {
    let prefix = format!("{pid}-");
    let mut segments = Vec::new();
    for entry in fs::read_dir(directory)? {
        let name = entry?.file_name();
        if let Some(number) = name
            .to_str()
            .and_then(|name| name.strip_prefix(&prefix))
            .and_then(|name| name.strip_suffix(".ndjson"))
            .filter(|number| number.len() == 20)
            .and_then(|number| number.parse().ok())
        {
            segments.push(number);
        }
    }
    segments.sort_unstable();
    Ok(segments)
}

pub(super) fn append(directory: &Path, key: &ProcessKey, line: &[u8]) -> io::Result<()> {
    fs::create_dir_all(directory)?;
    let target = path(directory, key);
    let mut file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&target)?;
    file.lock()?;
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
    file.write_all(line)?;
    file.sync_data()?;
    if length == 0 {
        File::open(directory)?.sync_all()?;
    }
    Ok(())
}
