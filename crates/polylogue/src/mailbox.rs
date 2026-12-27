//! The mailbox flag: an empty file `mailbox/<origin>/<session>` in the
//! archive's runtime directory, present while a delivery waits for the
//! session's next context-accepting hook event. A hook checks the one path
//! with a `stat` and asks the daemon only when it exists, so messages and
//! notices cost nothing to sessions with none pending. A native ID is any
//! text its source wrote, so the file name is its percent-encoded form: an ID
//! holding `/` or `..` still names one file inside its origin directory.

use polylogue_model::SessionId;
use std::path::{Path, PathBuf};

/// The mailbox directory of the archive at `root`.
pub fn dir(paths: &crate::config::Paths, root: &Path) -> PathBuf {
    paths.runtime_dir(root).join("mailbox")
}

/// A separate empty hint allows a later hook to wait for committed
/// transcript evidence even at events that must never consume mail.
pub fn observing(dir: &Path) -> PathBuf {
    dir.with_file_name("observing")
}

/// The flag file of `session`.
pub fn flag(dir: &Path, session: &SessionId) -> PathBuf {
    dir.join(session.origin().as_str())
        .join(file_name(session.native().as_str()))
}

/// A native ID as one file name (`file_names::encode`).
fn file_name(native: &str) -> String {
    crate::file_names::encode(native)
}

/// The native ID a flag's file name encodes; `None` for any file that
/// `file_name` would not have written.
fn native_of(name: &str) -> Option<String> {
    let native = percent_encoding::percent_decode_str(name)
        .decode_utf8()
        .ok()?
        .into_owned();
    (file_name(&native) == name).then_some(native)
}

/// Marks a delivery pending for `session`.
pub fn raise(dir: &Path, session: &SessionId) -> std::io::Result<()> {
    let path = flag(dir, session);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path)
        .map(drop)
}

/// Clears the flag once nothing is pending.
pub fn lower(dir: &Path, session: &SessionId) -> std::io::Result<()> {
    match std::fs::remove_file(flag(dir, session)) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        other => other,
    }
}

/// The sessions whose flag is up. A mailbox that was never created has none;
/// any other read failure is an error.
pub fn flagged(dir: &Path) -> std::io::Result<Vec<SessionId>> {
    let origins = match std::fs::read_dir(dir) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        other => other?,
    };
    let mut out = Vec::new();
    for origin in origins {
        let origin = origin?;
        let sessions = match std::fs::read_dir(origin.path()) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            other => other?,
        };
        for session in sessions {
            let session = session?;
            if let Some(native) = session.file_name().to_str().and_then(native_of)
                && let Ok(id) = SessionId::parse(&format!(
                    "{}:{native}",
                    origin.file_name().to_string_lossy()
                ))
            {
                out.push(id);
            }
        }
    }
    Ok(out)
}

/// Whether a delivery may be pending: one `stat`. A flag that cannot be
/// read counts as up, so the daemon is asked.
pub fn raised(dir: &Path, session: &SessionId) -> bool {
    !matches!(
        std::fs::symlink_metadata(flag(dir, session)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound
    )
}

/// The claims of `session` that no hook has finished: one file per claim,
/// named by its request ID and locked by the hook that asks. The daemon
/// records a claim before it answers, so a hook that is stopped, or whose
/// answer comes after its deadline, leaves its file for a later hook to name.
fn open_claims(mailbox: &Path, session: &SessionId) -> PathBuf {
    flag(&mailbox.with_file_name("claims"), session)
}

/// One claim, from before it is sent until its text is handed over.
pub struct OpenClaim {
    path: PathBuf,
    id: String,
    /// Locked while its hook runs; the kernel releases it with the process.
    _file: std::fs::File,
}

impl OpenClaim {
    pub fn begin(mailbox: &Path, session: &SessionId, id: &str) -> std::io::Result<Self> {
        let directory = open_claims(mailbox, session);
        std::fs::create_dir_all(&directory)?;
        // Named only once it is locked, so no other hook finds it unlocked.
        let staged = directory.join(format!(".{id}"));
        let file = std::fs::File::create_new(&staged)?;
        file.lock()?;
        let path = directory.join(id);
        std::fs::rename(&staged, &path)?;
        Ok(Self {
            path,
            id: id.to_owned(),
            _file: file,
        })
    }

    /// The claims of `session` whose hook has ended without finishing them.
    pub fn abandoned(mailbox: &Path, session: &SessionId) -> Vec<Self> {
        use std::os::unix::fs::MetadataExt as _;
        names(&open_claims(mailbox, session))
            .filter_map(|(path, id)| {
                let file = std::fs::File::open(&path).ok()?;
                file.try_lock().ok()?;
                // Another hook may have finished it since it was listed.
                (file.metadata().ok()?.nlink() > 0).then_some(Self {
                    path,
                    id,
                    _file: file,
                })
            })
            .collect()
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    /// The claim needs no later hook.
    pub fn finish(self) -> std::io::Result<()> {
        std::fs::remove_file(&self.path)
    }
}

/// Whether a claim of `session` is open, by this look at one directory.
pub fn has_open_claim(mailbox: &Path, session: &SessionId) -> bool {
    names(&open_claims(mailbox, session)).next().is_some()
}

fn names(directory: &Path) -> impl Iterator<Item = (PathBuf, String)> + use<> {
    std::fs::read_dir(directory)
        .into_iter()
        .flatten()
        .filter_map(|entry| {
            let entry = entry.ok()?;
            let name = entry.file_name().into_string().ok()?;
            (!name.starts_with('.')).then(|| (entry.path(), name))
        })
}

#[cfg(test)]
mod tests;
