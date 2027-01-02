//! `@N`: row N of the last list printed in this terminal. Lists printed
//! for a person number their rows; the row IDs are kept per terminal in the
//! archive's runtime directory, and `@N` in a later command is replaced by
//! the ID before the command runs. Output for programs (`--json`) is never remembered.

use crate::protocol::query::paging;
use std::fs;
use std::path::{Path, PathBuf};

/// The terminal this process talks to, from the first standard stream
/// that is one: its device (`pts-3`) and which use of that device this is.
/// A device is reused once its terminal closes. The session the terminal
/// controls tells a later use from this one; a stream whose terminal is not
/// its controlling one falls back to the device node's change time, which
/// devpts sets when it allocates the device.
fn terminal() -> Option<String> {
    use std::os::unix::fs::MetadataExt;
    let mut path = [0u8; libc::PATH_MAX as usize];
    for fd in [1, 2, 0] {
        // SAFETY: the buffer is writable and its size is supplied to ttyname_r.
        #[allow(unsafe_code)]
        if unsafe { libc::ttyname_r(fd, path.as_mut_ptr().cast(), path.len()) } != 0 {
            continue;
        }
        let Ok(name) = std::ffi::CStr::from_bytes_until_nul(&path) else {
            continue;
        };
        let Some(device) = name
            .to_str()
            .ok()
            .and_then(|name| name.strip_prefix("/dev/"))
        else {
            continue;
        };
        // SAFETY: tcgetsid only reads the descriptor's terminal.
        #[allow(unsafe_code)]
        let session = unsafe { libc::tcgetsid(fd) };
        if let Ok(session) = u32::try_from(session)
            && let Some(leader) = crate::live_events::identity(session)
        {
            return Some(terminal_key(device, &leader));
        }
        if let Ok(node) = fs::metadata(format!("/dev/{device}")) {
            return Some(format!(
                "{}-c{}.{}",
                device.replace('/', "-"),
                node.ctime(),
                node.ctime_nsec()
            ));
        }
    }
    None
}

/// The file-name key of a terminal device serving the session `leader` leads.
fn terminal_key(device: &str, leader: &polylogue_model::live::ProcessIdentity) -> String {
    let boot: String = leader
        .boot
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .take(8)
        .collect();
    format!(
        "{}-{boot}-{}-{}",
        device.replace('/', "-"),
        leader.pid,
        leader.start
    )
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
    for (word, label) in DIRECTIONS {
        if paging::call(&shown.pages, label).is_some() {
            candidates.push((word.into(), label.into()));
        }
    }
    candidates.retain(|(value, _)| value.starts_with(prefix));
    candidates
}
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct ShownRows {
    pub selection: String,
    pub shown_at: i64,
    pub pages: Vec<command_surface::Next>,
    pub rows: Vec<Option<Row>>,
}
const DIRECTIONS: [(&str, &str); 2] = [("@next", paging::NEXT), ("@prev", paging::PREVIOUS)];

pub(crate) fn direction(word: &str) -> Option<&'static str> {
    DIRECTIONS
        .into_iter()
        .find(|(w, _)| *w == word)
        .map(|(_, label)| label)
}

/// A terminal file is never authority to run an operation or a verb.
pub(crate) fn listing_page(
    request: &command_surface::RunnableRequest,
) -> Option<crate::protocol::line::Rows> {
    use serde::Deserialize as _;
    let rows = crate::protocol::line::Rows::deserialize(&request.arguments).ok()?;
    (request.operation == "rows"
        && request.cursor.is_some()
        && rows.steps.is_empty()
        && !rows.dry_run
        && !rows.explain
        && rows.picked.is_none())
    .then_some(rows)
}

/// Row selections are rewritten only in the selection position.
pub(crate) fn is_selection(word: &str) -> bool {
    direction(word).is_some()
        || word == "@all"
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
            let first: usize = first
                .parse()
                .map_err(|error| format!("invalid row range: {error}"))?;
            let last: usize = last
                .parse()
                .map_err(|error| format!("invalid row range: {error}"))?;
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
fn remove_listing(path: &Path) {
    if let Err(error) = fs::remove_file(path)
        && error.kind() != std::io::ErrorKind::NotFound
    {
        eprintln!("polylogue: row numbers may refer to an older list: {error}");
    }
}

pub(crate) fn invalidate(paths: &crate::config::Paths, root: &Path) {
    if let Some(path) = rows_file(paths, root) {
        remove_listing(&path);
    }
}

pub(crate) fn remember_listing(
    paths: &crate::config::Paths,
    root: &Path,
    shown: &ShownRows,
) -> bool {
    let Some(path) = rows_file(paths, root) else {
        return false;
    };
    replace_listing(&path, shown, |path, bytes| {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        polylogue_engine::atomic_write::write_atomic(path, bytes, None)
    })
}
/// Remembering rows is a convenience, so a failure is not reported; but a
/// list that cannot be written removes the previous one, so a row number
/// never names a row of an older list.
fn replace_listing(
    path: &Path,
    shown: &ShownRows,
    write: impl FnOnce(&Path, &[u8]) -> std::io::Result<()>,
) -> bool {
    let written = serde_json::to_vec(shown)
        .map_err(std::io::Error::other)
        .and_then(|bytes| write(path, &bytes));
    if written.is_err() {
        remove_listing(path);
    }
    written.is_ok()
}
pub(crate) fn last_listing(paths: &crate::config::Paths, root: &Path) -> Result<ShownRows, String> {
    let path = rows_file(paths, root)
        .ok_or("row numbers work on a terminal; use the references printed above")?;
    let file = fs::File::open(path).map_err(|error| match error.kind() {
        std::io::ErrorKind::NotFound => "no list has been printed in this terminal yet".to_owned(),
        _ => format!("the last list cannot be read: {error}"),
    })?;
    serde_json::from_reader(file).map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests;
