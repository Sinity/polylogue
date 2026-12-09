//! Crash-safe replacement of a whole file: the bytes go to a private
//! temporary file beside the target, are synced, replace the target in one
//! rename, and the directory entry is synced. A reader sees the previous
//! complete file or the new one, never part of either.
use std::{
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
};

/// Replaces `path` after syncing its bytes, then syncs its directory. The
/// file is private unless the caller supplies permissions.
pub fn write_atomic(
    path: &Path,
    bytes: &[u8],
    permissions: Option<fs::Permissions>,
) -> io::Result<()> {
    let mut file = AtomicFile::create(path, permissions)?;
    file.write_all(bytes)?;
    file.commit()
}

/// Publishes a complete private file without replacing an existing destination.
pub fn write_atomic_if_absent(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut file = AtomicFile::create(path, None)?;
    file.write_all(bytes)?;
    file.publish(false)
}

/// A whole replacement of a file, written in pieces and committed at once.
/// Dropped without [`Self::commit`], it leaves the target as it was.
pub struct AtomicFile {
    temporary: tempfile::NamedTempFile,
    path: PathBuf,
    permissions: Option<fs::Permissions>,
}

impl AtomicFile {
    /// Starts replacing `path`. The file stays private while it is
    /// written; it takes `permissions`, when given, as it is committed.
    pub fn create(path: &Path, permissions: Option<fs::Permissions>) -> io::Result<Self> {
        Ok(Self {
            temporary: tempfile::NamedTempFile::new_in(directory(path))?,
            path: path.to_path_buf(),
            permissions,
        })
    }

    /// Replaces the target with what was written.
    pub fn commit(self) -> io::Result<()> {
        self.publish(true)
    }

    fn publish(self, replace: bool) -> io::Result<()> {
        if let Some(permissions) = self.permissions {
            self.temporary.as_file().set_permissions(permissions)?;
        }
        self.temporary.as_file().sync_all()?;
        let directory = directory(&self.path).to_path_buf();
        if replace {
            self.temporary.persist(&self.path)
        } else {
            self.temporary.persist_noclobber(&self.path)
        }
        .map_err(|error| error.error)?;
        fs::File::open(directory)?.sync_all()
    }
}

impl Write for AtomicFile {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.temporary.write(bytes)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.temporary.flush()
    }
}

/// The directory `path` lies in.
fn directory(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

#[cfg(test)]
mod tests;
