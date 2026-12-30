//! Installing Polylogue's parts into files that are mostly someone else's.
//!
//! An install target is a list of [`Part`]s: a file and the [`Content`]
//! Polylogue keeps in it. [`run`] computes every change before it writes the
//! first, so a refused file leaves the others untouched, and it alone
//! previews, writes, takes back and reports. A file's bytes from before the
//! first install are kept beside it ([`backup_path`]) and come back exactly
//! on removal when nothing else in the file changed since.
use serde_json::{Value, json};
use std::fs::{self, Permissions};
use std::io;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

/// The file the original bytes are kept in before the first edit.
pub(crate) fn backup_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_owned();
    name.push(".polylogue-backup");
    path.with_file_name(name)
}

/// Adds, replaces or removes Polylogue's block in a text file: the lines
/// from `open` to `close`, which `block` holds with its own marker lines.
/// Text outside the block is kept; markers that are missing, reversed or
/// repeated are refused, naming `what` the block is.
fn edit_marked_block(
    current: &[u8],
    open: &str,
    close: &str,
    block: &str,
    remove: bool,
    what: &str,
) -> io::Result<Vec<u8>> {
    let text = std::str::from_utf8(current)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
    let markers = || {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("the Polylogue {what} block has incomplete, reversed or repeated markers"),
        )
    };
    let (mut start, mut end) = (None, None);
    let mut at = 0;
    for line in text.split_inclusive('\n') {
        let marker = line.strip_suffix('\n').unwrap_or(line);
        let marker = marker.strip_suffix('\r').unwrap_or(marker);
        let repeated = if marker == open {
            start.replace(at).is_some()
        } else if marker == close {
            end.replace(at + line.len()).is_some()
        } else {
            false
        };
        if repeated {
            return Err(markers());
        }
        at += line.len();
    }
    let edited = match (start, end) {
        (None, None) if remove => return Ok(current.to_vec()),
        (None, None) => format!(
            "{text}{}{block}",
            if text.is_empty() || text.ends_with('\n') {
                ""
            } else {
                "\n"
            }
        ),
        (Some(from), Some(until)) if from < until => format!(
            "{}{}{}",
            &text[..from],
            if remove { "" } else { block },
            &text[until..]
        ),
        _ => return Err(markers()),
    };
    Ok(edited.into_bytes())
}

/// What Polylogue keeps in one file.
pub(crate) trait Content {
    /// The file's bytes with Polylogue's part in them.
    fn installed(&self, current: Option<&[u8]>) -> io::Result<Vec<u8>>;

    /// The bytes without Polylogue's part, unchanged when they hold none;
    /// `None` when the whole file is Polylogue's.
    fn without(&self, current: &[u8]) -> io::Result<Option<Vec<u8>>>;

    /// Whether installing into `original` made `current`.
    fn made(&self, original: &[u8], current: &[u8]) -> bool {
        self.installed(Some(original))
            .is_ok_and(|made| made == current)
    }

    /// Whether the part is a file of its own rather than some of one.
    fn whole_file(&self) -> bool {
        false
    }
}

/// Whether a file's bytes are Polylogue's own.
type IsOurs<'a> = Box<dyn Fn(&[u8]) -> bool + 'a>;

/// A file that is all Polylogue's. `ours` recognizes one an install wrote,
/// by this version or an earlier one.
pub(crate) struct Whole<'a> {
    pub bytes: Vec<u8>,
    pub ours: IsOurs<'a>,
}

impl Content for Whole<'_> {
    fn installed(&self, _: Option<&[u8]>) -> io::Result<Vec<u8>> {
        Ok(self.bytes.clone())
    }

    fn without(&self, current: &[u8]) -> io::Result<Option<Vec<u8>>> {
        Ok((!(self.ours)(current)).then(|| current.to_vec()))
    }

    fn whole_file(&self) -> bool {
        true
    }
}

/// Lines in a text file from `open` to `close`; `text` includes both.
pub(crate) struct Block {
    pub open: String,
    pub close: String,
    pub text: String,
    /// What the block is, for a refusal of its markers.
    pub what: &'static str,
}

impl Block {
    fn edit(&self, current: &[u8], remove: bool) -> io::Result<Vec<u8>> {
        edit_marked_block(
            current,
            &self.open,
            &self.close,
            &self.text,
            remove,
            self.what,
        )
    }
}

impl Content for Block {
    fn installed(&self, current: Option<&[u8]>) -> io::Result<Vec<u8>> {
        self.edit(current.unwrap_or_default(), false)
    }

    fn without(&self, current: &[u8]) -> io::Result<Option<Vec<u8>>> {
        self.edit(current, true).map(Some)
    }
}

/// One file of an install target.
pub(crate) struct Part<'a> {
    pub path: PathBuf,
    /// What the part is, after "Polylogue's".
    pub role: &'static str,
    pub content: Box<dyn Content + 'a>,
}

pub(crate) struct Request {
    pub remove: bool,
    pub dry_run: bool,
    pub json: bool,
    /// The preview shows each part by itself, and as text only the first
    /// part's bytes, for a package to write to a file. Otherwise it shows
    /// each file as the install would leave it.
    pub parts_alone: bool,
    /// The command that previews this install.
    pub preview: String,
}

/// Installs, removes or previews `parts` and reports it to `output`; the
/// parts whose files changed, or would.
pub(crate) fn run<'p, 'a>(
    parts: &'p [Part<'a>],
    request: &Request,
    output: &mut dyn io::Write,
) -> io::Result<Vec<&'p Part<'a>>> {
    if request.dry_run && !request.remove {
        preview(parts, request, output)?;
        return Ok(Vec::new());
    }
    refuse_shared_files(parts)?;
    let mut planned = Vec::new();
    for part in parts {
        let file = File::read(&part.path).map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("{error}; `{}` prints Polylogue's part", request.preview),
            )
        })?;
        if let Some(change) = file.change(part.content.as_ref(), !request.remove)? {
            planned.push((part, file, change));
        }
    }
    let changed: Vec<&Part<'_>> = planned.iter().map(|(part, ..)| *part).collect();
    if !request.dry_run {
        for (at, (_, file, change)) in planned.iter().enumerate() {
            file.apply(change).map_err(|error| {
                let done: Vec<_> = changed[..at]
                    .iter()
                    .map(|part| part.path.display().to_string())
                    .collect();
                let done = match done.as_slice() {
                    [] => String::new(),
                    done => format!("; already changed: {}", done.join(", ")),
                };
                io::Error::new(
                    error.kind(),
                    format!("{}: {error}{done}", file.path.display()),
                )
            })?;
        }
    }
    report(&changed, request, output)?;
    Ok(changed)
}

fn preview(parts: &[Part<'_>], request: &Request, output: &mut dyn io::Write) -> io::Result<()> {
    let content = |part: &Part<'_>| -> io::Result<String> {
        // A symlink is managed elsewhere: its source needs the part alone.
        let current = if request.parts_alone || part.path.is_symlink() {
            None
        } else {
            read(&part.path)?.map(|(bytes, _)| bytes)
        };
        String::from_utf8(part.content.installed(current.as_deref())?).map_err(io::Error::other)
    };
    if request.parts_alone && !request.json {
        return output.write_all(content(&parts[0])?.as_bytes());
    }
    // A refused part still fails the preview, but a separately managed
    // server must not hide the hooks or skill needed by its manager.
    let mut files = Vec::new();
    let mut refused = None;
    for part in parts {
        let result = content(part);
        if request.json {
            let mut file = json!({"path": part.path, "role": part.role});
            match &result {
                Ok(text) => file["content"] = text.as_str().into(),
                Err(error) => file["error"] = error.to_string().into(),
            }
            files.push(file);
        } else {
            writeln!(output, "# {} ({})", part.path.display(), part.role)?;
            match &result {
                Ok(text) => {
                    output.write_all(text.as_bytes())?;
                    if !text.ends_with('\n') {
                        writeln!(output)?;
                    }
                }
                Err(error) => writeln!(output, "# Cannot install: {error}")?,
            }
        }
        if let Err(error) = result {
            refused.get_or_insert(error);
        }
    }
    if request.json {
        writeln!(output, "{}", json!({"dry_run": true, "files": files}))?;
    }
    refused.map_or(Ok(()), Err)
}

fn report(changed: &[&Part<'_>], request: &Request, output: &mut dyn io::Write) -> io::Result<()> {
    if request.json {
        let files: Vec<&Path> = changed.iter().map(|part| part.path.as_path()).collect();
        let mut report = json!({"removed": request.remove, "files": files});
        if request.dry_run {
            report["dry_run"] = true.into();
        }
        return writeln!(output, "{report}");
    }
    let (did, place, nothing) = match (request.remove, request.dry_run) {
        (true, true) => ("would remove", "from", "nothing to remove"),
        (true, false) => ("removed", "from", "nothing to remove"),
        (false, _) => ("installed", "in", "already installed"),
    };
    for part in changed {
        writeln!(
            output,
            "{did} Polylogue's {} {place} {}",
            part.role,
            part.path.display()
        )?;
    }
    if changed.is_empty() {
        writeln!(output, "{nothing}")?;
    }
    Ok(())
}

/// Two parts, or one's backup and another, must not be the same file.
fn refuse_shared_files(parts: &[Part<'_>]) -> io::Result<()> {
    let same = |left: &Path, right: &Path| -> io::Result<bool> {
        Ok(std::path::absolute(left)? == std::path::absolute(right)?
            || left
                .canonicalize()
                .ok()
                .zip(right.canonicalize().ok())
                .is_some_and(|(left, right)| left == right))
    };
    for (at, part) in parts.iter().enumerate() {
        for other in &parts[at + 1..] {
            for left in [&part.path, &backup_path(&part.path)] {
                for right in [&other.path, &backup_path(&other.path)] {
                    if same(left, right)? {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!(
                                "the {} and the {} need distinct files and backups",
                                part.role, other.role
                            ),
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

struct File {
    path: PathBuf,
    current: Option<Vec<u8>>,
    backup: Option<Vec<u8>>,
    permissions: Permissions,
    backup_permissions: Option<Permissions>,
}

/// What happens to a file and its backup.
struct Change {
    /// The file's new bytes; `None` removes it.
    bytes: Option<Vec<u8>>,
    permissions: Permissions,
    backup: Backup,
}

enum Backup {
    Leave,
    /// Keep the current bytes as the ones to come back.
    Take,
    Remove,
}

fn read(path: &Path) -> io::Result<Option<(Vec<u8>, Permissions)>> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_symlink() => Err(io::Error::other(format!(
            "{} is a symlink to a managed file; configure its source instead",
            path.display()
        ))),
        Ok(metadata) => Ok(Some((fs::read(path)?, metadata.permissions()))),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

impl File {
    fn read(path: &Path) -> io::Result<Self> {
        let current = read(path)?;
        let backup = read(&backup_path(path))?;
        Ok(Self {
            path: path.to_path_buf(),
            permissions: current
                .as_ref()
                .map_or_else(|| Permissions::from_mode(0o600), |(_, kept)| kept.clone()),
            backup_permissions: backup.as_ref().map(|(_, kept)| kept.clone()),
            current: current.map(|(bytes, _)| bytes),
            backup: backup.map(|(bytes, _)| bytes),
        })
    }

    /// What installing or removing `content` does, `None` for nothing.
    fn change(&self, content: &dyn Content, install: bool) -> io::Result<Option<Change>> {
        let current = self.current.as_deref();
        let change = |bytes: Option<Vec<u8>>, backup| {
            Ok(Some(Change {
                bytes,
                permissions: self.permissions.clone(),
                backup,
            }))
        };
        if install {
            let new = content.installed(current)?;
            if current == Some(new.as_slice()) {
                return Ok(None);
            }
            // A file that already holds Polylogue's part is no original.
            let original = match current {
                Some(current) if self.backup.is_none() => {
                    content.without(current)?.as_deref() == Some(current)
                }
                _ => false,
            };
            return change(
                Some(new),
                if original {
                    Backup::Take
                } else {
                    Backup::Leave
                },
            );
        }
        let restore = |saved: &[u8]| {
            Ok(Some(Change {
                bytes: Some(saved.to_vec()),
                permissions: self
                    .backup_permissions
                    .clone()
                    .unwrap_or_else(|| self.permissions.clone()),
                backup: Backup::Remove,
            }))
        };
        // A backup holding Polylogue's part was taken of an earlier
        // install, not of the person's own file.
        let saved = self.backup.as_deref().filter(|saved| {
            content
                .without(saved)
                .map_or(true, |without| without.as_deref() == Some(*saved))
        });
        let stale = self.backup.is_some() && saved.is_none();
        let leave = if stale { Backup::Remove } else { Backup::Leave };
        let Some(current) = current else {
            return saved.map_or(Ok(None), restore);
        };
        let Some(rest) = content.without(current)? else {
            return saved.map_or_else(|| change(None, leave), restore);
        };
        if let Some(saved) = saved {
            // An install ends a last line that lacked its newline.
            if rest == saved
                || rest.strip_suffix(b"\n") == Some(saved)
                || content.made(saved, current)
            {
                return restore(saved);
            }
            if content.whole_file() {
                return Err(io::Error::other(format!(
                    "{} changed after installation; its original bytes remain in {}",
                    self.path.display(),
                    backup_path(&self.path).display()
                )));
            }
        }
        if rest == current && !stale {
            return Ok(None);
        }
        let empty = rest.is_empty()
            || serde_json::from_slice::<Value>(&rest)
                .is_ok_and(|value| value.as_object().is_some_and(|object| object.is_empty()));
        // A file only the install filled goes with it.
        let created = saved.is_none() && rest != current && empty;
        change((!created).then_some(rest), leave)
    }

    fn apply(&self, change: &Change) -> io::Result<()> {
        use polylogue_engine::atomic_write::write_atomic;
        if let (Backup::Take, Some(current)) = (&change.backup, &self.current) {
            write_atomic(
                &backup_path(&self.path),
                current,
                Some(self.permissions.clone()),
            )?;
        }
        match &change.bytes {
            bytes if *bytes == self.current => {}
            Some(bytes) => {
                if let Some(parent) = self.path.parent() {
                    fs::create_dir_all(parent)?;
                }
                write_atomic(&self.path, bytes, Some(change.permissions.clone()))?;
            }
            None => fs::remove_file(&self.path)?,
        }
        if matches!(change.backup, Backup::Remove) {
            fs::remove_file(backup_path(&self.path))?;
        }
        Ok(())
    }
}
