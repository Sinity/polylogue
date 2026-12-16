//! The state directory's lock (docs/installing.md, several archives on one
//! machine). A daemon that reads sources takes the spools under its state
//! directory into its archive, and its
//! collectors keep their tokens and progress there, so one daemon reads
//! them at a time. The lock file records the holder's pid and archive, so a
//! refused start names the archive that holds the directory.
use std::fs::{File, OpenOptions, TryLockError};
use std::io::{Read as _, Write as _};
use std::os::unix::ffi::{OsStrExt as _, OsStringExt as _};
use std::path::{Path, PathBuf};

const LOCK: &str = "daemon.lock";

/// Held while a daemon reads sources from the state directory.
#[derive(Debug)]
pub(crate) struct StateLock {
    _file: File,
}

/// Another archive's daemon reads its sources from this state directory.
#[derive(Debug, thiserror::Error)]
#[error(
    "{}: the daemon of {} reads its sources from this state directory; start this daemon with --state-home set to a directory of its own, or with --no-sources",
    state.display(),
    holder.as_ref().map_or_else(|| "another archive".to_owned(), |archive| archive.display().to_string())
)]
pub struct StateInUse {
    pub state: PathBuf,
    pub holder: Option<PathBuf>,
}

/// Locks `state` for the daemon serving `archive`. A second daemon of the
/// same archive is refused as the archive lock refuses it.
pub(crate) fn take(state: &Path, archive: &Path) -> std::io::Result<StateLock> {
    std::fs::create_dir_all(state)?;
    let path = state.join(LOCK);
    let mut file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&path)?;
    match file.try_lock() {
        Ok(()) => {}
        Err(TryLockError::WouldBlock) => {
            let mut recorded = Vec::new();
            // Never name the holder from a partial lock record.
            if let Err(error) = file.read_to_end(&mut recorded) {
                polylogue_store::log!(warning, "reading the state lock holder: {error}");
                recorded.clear();
            }
            let mut lines = recorded.split(|byte| *byte == b'\n');
            let pid = lines
                .next()
                .and_then(|line| std::str::from_utf8(line).ok())
                .and_then(|line| line.trim().parse().ok());
            let holder = lines
                .next()
                .filter(|line| !line.is_empty())
                .map(|line| PathBuf::from(std::ffi::OsString::from_vec(line.to_vec())));
            // The same archive under another spelling (a link, `..`).
            let resolved = polylogue_store::paths::HomePaths::resolved_root;
            if holder
                .as_deref()
                .is_some_and(|holder| resolved(holder) == resolved(archive))
            {
                return Err(std::io::Error::other(polylogue_store::StoreError::Locked {
                    path: archive.to_path_buf(),
                    holder: pid,
                }));
            }
            return Err(std::io::Error::other(StateInUse {
                state: state.to_path_buf(),
                holder,
            }));
        }
        Err(TryLockError::Error(error)) => return Err(error),
    }
    file.set_len(0)?;
    let mut record = format!("{}\n", std::process::id()).into_bytes();
    record.extend_from_slice(archive.as_os_str().as_bytes());
    record.push(b'\n');
    file.write_all(&record)?;
    Ok(StateLock { _file: file })
}

#[cfg(test)]
mod tests;
