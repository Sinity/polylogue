//! `@N`: row N of the last list printed in this terminal. Lists printed
//! for a person number their rows; the row IDs are kept per terminal in the
//! archive's runtime directory, and `@N` in a later command is replaced by
//! the ID before the command runs. Output for programs (`--json`) is never remembered.

use std::fs;
use std::path::{Path, PathBuf};

/// The terminal this process talks to (`pts-3`), from the first standard
/// stream that is one.
fn terminal() -> Option<String> {
    let mut path = [0u8; libc::PATH_MAX as usize];
    for fd in [2, 0, 1] {
        // SAFETY: the buffer is writable and its size is supplied to ttyname_r.
        #[allow(unsafe_code)]
        if unsafe { libc::ttyname_r(fd, path.as_mut_ptr().cast(), path.len()) } != 0 {
            continue;
        }
        if let Ok(name) = std::ffi::CStr::from_bytes_until_nul(&path)
            && let Ok(name) = name.to_str()
            && let Some(device) = name.strip_prefix("/dev/")
        {
            return Some(device.replace('/', "-"));
        }
    }
    None
}

/// The terminal session this process belongs to: its session leader and
/// that process's start time, which together name one login on a device
/// even after the device name is given to another.
fn terminal_session() -> Option<String> {
    let leader = rustix::process::getsid(None).ok()?.as_raw_nonzero().get();
    let stat = fs::read_to_string(format!("/proc/{leader}/stat")).ok()?;
    // Fields after the parenthesised command; the start time is field 22.
    let started = stat.rsplit_once(')')?.1.split_whitespace().nth(19)?;
    Some(format!("{leader}:{started}"))
}

/// A list as kept on disk, with the terminal session that printed it.
#[derive(serde::Serialize, serde::Deserialize)]
struct Kept {
    #[serde(default)]
    terminal_session: Option<String>,
    #[serde(flatten)]
    shown: ShownRows,
}

fn rows_file(paths: &crate::config::Paths, root: &Path) -> Option<PathBuf> {
    let tty = terminal()?;
    Some(paths.runtime_dir(root).join(format!("rows-{tty}")))
}

/// The references and search hits shown in one terminal row.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct Row {
    pub reference: String,
    pub hits: Vec<String>,
    /// The row's title as shown, which completion offers beside `@N`.
    pub title: Option<String>,
}

/// Completion of `@`: each row of the last list on this terminal, its
/// title as the description, then `@all`; nothing when no list is kept.
pub(crate) fn candidates(
    paths: &crate::config::Paths,
    root: &Path,
    prefix: &str,
) -> Vec<(String, String)> {
    last_listing(paths, root).map_or_else(|_| Vec::new(), |shown| offered(&shown, prefix))
}

/// The `@` candidates a kept list offers for `prefix`.
fn offered(shown: &ShownRows, prefix: &str) -> Vec<(String, String)> {
    let mut candidates: Vec<(String, String)> = shown
        .rows
        .iter()
        .enumerate()
        .filter_map(|(index, row)| {
            let row = row.as_ref()?;
            Some((
                format!("@{}", index + 1),
                row.title.clone().unwrap_or_else(|| row.reference.clone()),
            ))
        })
        .collect();
    if !shown.rows.is_empty() && shown.rows.iter().all(Option::is_some) {
        candidates.push(("@all".into(), format!("every row of '{}'", shown.selection)));
    }
    candidates.retain(|(value, _)| value.starts_with(prefix));
    candidates
}
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct ShownRows {
    pub selection: String,
    pub shown_at: i64,
    pub rows: Vec<Option<Row>>,
}
/// Row selections are rewritten only in the selection position.
pub(crate) fn is_selection(word: &str) -> bool {
    word == "@all"
        || word.strip_prefix('@').is_some_and(|tail| {
            !tail.is_empty()
                && tail.starts_with(|c: char| c.is_ascii_digit())
                && tail
                    .chars()
                    .all(|c| c.is_ascii_digit() || ",.-".contains(c))
        })
}
pub(crate) fn select(word: &str, shown: &ShownRows) -> Result<Vec<String>, String> {
    if word == "@all" {
        // An empty selection would reach the daemon as no selection at all.
        if shown.rows.is_empty() {
            return Err("@all: the last list has 0 rows".into());
        }
        return shown
            .rows
            .iter()
            .map(|row| {
                row.as_ref()
                    .map(|row| row.reference.clone())
                    .ok_or_else(|| {
                        "@all: the list contains a row without a native reference".to_owned()
                    })
            })
            .collect();
    }
    let row = |number: &str| -> Result<&Row, String> {
        if number == "0" {
            return Err("@0: rows start at 1".into());
        }
        number
            .parse::<usize>()
            .ok()
            .and_then(|n| n.checked_sub(1))
            .and_then(|n| shown.rows.get(n))
            .ok_or_else(|| format!("@{number}: the last list has {} rows", shown.rows.len()))?
            .as_ref()
            .ok_or_else(|| format!("@{number}: this row has no native reference"))
    };
    let mut references = Vec::new();
    for part in word
        .strip_prefix('@')
        .ok_or("row number starts with @")?
        .split(',')
    {
        if part.is_empty() {
            return Err(format!("{word}: a row number is missing between commas"));
        }
        if part.contains('.') && part.contains('-') {
            return Err(format!("@{part}: a row range has no hit; use @1-2 or @2.1"));
        }
        if let Some((number, hit)) = part.split_once('.') {
            let selected = row(number)?;
            let reference = hit
                .parse::<usize>()
                .ok()
                .and_then(|n| n.checked_sub(1))
                .and_then(|n| selected.hits.get(n))
                .ok_or_else(|| format!("row @{number} has no hit {hit}; use @{number}"))?;
            references.push(reference.clone());
        } else if let Some((first, last)) = part.split_once('-') {
            let first: usize = first.parse().map_err(|_| "invalid row range")?;
            let last: usize = last.parse().map_err(|_| "invalid row range")?;
            if first == 0 || last < first {
                return Err(format!("@{first}-{last} is not a row range"));
            }
            if last > shown.rows.len() {
                return Err(format!(
                    "@{first}-{last}: the last list has {} rows",
                    shown.rows.len()
                ));
            }
            for number in first..=last {
                references.push(row(&number.to_string())?.reference.clone());
            }
        } else {
            references.push(row(part)?.reference.clone());
        }
    }
    Ok(references)
}
pub(crate) fn invalidate(paths: &crate::config::Paths, root: &Path) {
    if let Some(path) = rows_file(paths, root) {
        let _ = fs::remove_file(path);
    }
}

pub(crate) fn remember_listing(paths: &crate::config::Paths, root: &Path, shown: &ShownRows) {
    let Some(path) = rows_file(paths, root) else {
        return;
    };
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    replace_listing(&path, terminal_session(), shown, |path, bytes| {
        polylogue_engine::atomic_write::write_atomic(path, bytes, None)
    });
}
/// Remembering rows is a convenience, so a failure is not reported; but a
/// list that cannot be written removes the previous one, so a row number
/// never names a row of an older list.
fn replace_listing(
    path: &Path,
    terminal_session: Option<String>,
    shown: &ShownRows,
    write: impl FnOnce(&Path, &[u8]) -> std::io::Result<()>,
) {
    let kept = Kept {
        terminal_session,
        shown: shown.clone(),
    };
    let written = serde_json::to_vec(&kept)
        .map_err(std::io::Error::other)
        .and_then(|bytes| write(path, &bytes));
    if written.is_err() {
        let _ = fs::remove_file(path);
    }
}
pub(crate) fn last_listing(paths: &crate::config::Paths, root: &Path) -> Result<ShownRows, String> {
    let path = rows_file(paths, root)
        .ok_or("row numbers work on a terminal; use the references printed above")?;
    read_listing(&path, terminal_session())
}

/// The list kept at `path` when the terminal session `current` printed it.
/// A device name is reused by later logins, and a list an earlier one
/// printed names none of this session's rows.
fn read_listing(path: &Path, current: Option<String>) -> Result<ShownRows, String> {
    const NONE_YET: &str = "no list has been printed in this terminal yet";
    let file = fs::File::open(path).map_err(|error| match error.kind() {
        std::io::ErrorKind::NotFound => NONE_YET.to_owned(),
        _ => format!("the last list cannot be read: {error}"),
    })?;
    let kept: Kept = serde_json::from_reader(file).map_err(|error| error.to_string())?;
    if current.is_none() || kept.terminal_session != current {
        return Err(NONE_YET.to_owned());
    }
    Ok(kept.shown)
}

#[cfg(test)]
mod tests;
