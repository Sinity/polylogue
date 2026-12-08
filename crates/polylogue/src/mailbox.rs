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

/// The flag file of `session`.
pub fn flag(dir: &Path, session: &SessionId) -> PathBuf {
    dir.join(session.origin().as_str())
        .join(file_name(session.native().as_str()))
}

/// A native ID as one file name: every byte but ASCII letters, digits, `-`
/// and `_` is written `%XX`.
fn file_name(native: &str) -> String {
    use std::fmt::Write as _;
    let mut name = String::with_capacity(native.len());
    for byte in native.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_') {
            name.push(byte as char);
        } else {
            let _ = write!(name, "%{byte:02X}");
        }
    }
    name
}

/// The native ID a flag's file name encodes; `None` for any file that
/// `file_name` would not have written.
fn native_of(name: &str) -> Option<String> {
    let mut bytes = Vec::with_capacity(name.len());
    let mut rest = name.as_bytes();
    while let Some((&byte, tail)) = rest.split_first() {
        if byte == b'%' {
            let (digits, tail) = tail.split_at_checked(2)?;
            if !digits.iter().all(u8::is_ascii_hexdigit) {
                return None;
            }
            bytes.push(u8::from_str_radix(std::str::from_utf8(digits).ok()?, 16).ok()?);
            rest = tail;
        } else {
            bytes.push(byte);
            rest = tail;
        }
    }
    let native = String::from_utf8(bytes).ok()?;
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
    sessions_named(dir, |name| Some(name))
}

/// Every session with a handed-over record ([`HandedOver`]).
pub fn with_handed_over(dir: &Path) -> std::io::Result<Vec<SessionId>> {
    sessions_named(dir, |name| name.strip_suffix(".handed-over"))
}

/// The sessions whose file under `dir`, with `stem` taking the encoded
/// native ID from its name, `file_name` would have written.
fn sessions_named(dir: &Path, stem: fn(&str) -> Option<&str>) -> std::io::Result<Vec<SessionId>> {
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
            if let Some(native) = session
                .file_name()
                .to_str()
                .and_then(stem)
                .and_then(native_of)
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

#[cfg(test)]
mod tests;

/// Deliveries a session's hook has written to its harness and not yet seen
/// in the session's own transcript: `mailbox/<origin>/<session>.handed-over`,
/// one JSON line per hand-over, beside the flag. Like the flag, the hook
/// checks it with one `stat`; the file goes once every delivery in it has
/// been seen or the session has no transcript to look in.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct HandedOver {
    /// The transcript the session's harness appends to.
    pub transcript: PathBuf,
    /// Where the transcript ended at the hand-over, then where the last
    /// complete line read ended: the reference can only appear after it.
    pub offset: u64,
    pub deliveries: Vec<String>,
}

/// Where a session's handed-over record is.
pub fn handed_over_path(dir: &Path, session: &SessionId) -> PathBuf {
    let mut path = flag(dir, session).into_os_string();
    path.push(".handed-over");
    PathBuf::from(path)
}

/// The session's handed-over record as it is now, read without its lock:
/// the record is replaced whole by a rename, so a read sees one version.
/// Empty when there is none.
pub fn handed_over(dir: &Path, session: &SessionId) -> std::io::Result<Vec<HandedOver>> {
    match std::fs::read_to_string(handed_over_path(dir, session)) {
        Ok(text) => Ok(text
            .lines()
            .filter_map(|line| serde_json::from_str(line).ok())
            .collect()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(error) => Err(error),
    }
}

/// Runs `change` over the session's handed-over record under an exclusive
/// lock, so concurrent hooks of one session never lose a line; an empty
/// result removes the file, and an unchanged one leaves it as it is.
/// `None` when there is no record.
pub fn update_handed_over<T>(
    dir: &Path,
    session: &SessionId,
    create: bool,
    change: impl FnOnce(Vec<HandedOver>) -> (Vec<HandedOver>, T),
) -> std::io::Result<Option<T>> {
    use std::io::{Read as _, Write as _};
    let path = handed_over_path(dir, session);
    if !create && !path.exists() {
        return Ok(None);
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut file = loop {
        let file = match std::fs::OpenOptions::new()
            .create(create)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&path)
        {
            Ok(file) => file,
            Err(e) if !create && e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        file.lock()?;
        // Another hook may have replaced or removed the file while this one
        // waited for the lock; its lines then live in whatever file the path
        // names now, which is opened again.
        use std::os::unix::fs::MetadataExt as _;
        let still_here = std::fs::metadata(&path)
            .is_ok_and(|now| now.ino() == file.metadata().map_or(0, |held| held.ino()));
        if still_here {
            break file;
        }
    };
    let mut text = String::new();
    file.read_to_string(&mut text)?;
    let entries: Vec<HandedOver> = text
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect();
    let before = entries.clone();
    let (kept, value) = change(entries);
    if kept == before && !kept.is_empty() {
        // Nothing to write.
    } else if kept.is_empty() {
        std::fs::remove_file(&path)?;
    } else {
        let mut out = String::new();
        for entry in &kept {
            out.push_str(&serde_json::to_string(entry).map_err(std::io::Error::other)?);
            out.push('\n');
        }
        // Written aside and renamed over the record while its lock is held,
        // so a crash leaves the old lines or the new, never a part.
        let mut aside = path.clone().into_os_string();
        aside.push(".partial");
        let aside = PathBuf::from(aside);
        let mut replacement = std::fs::File::create(&aside)?;
        replacement.write_all(out.as_bytes())?;
        replacement.sync_all()?;
        std::fs::rename(&aside, &path)?;
    }
    drop(file);
    Ok(Some(value))
}
