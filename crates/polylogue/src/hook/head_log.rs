//! Reads the HEAD logs of the worktrees a tool call names, before and after it.
//!
//! No Git process runs and nothing is written: a log is found through the
//! worktree's `.git` and only its end is read. What cannot be read is stated
//! as such, so a missing, unreadable or half-written log never fails a hook.

use polylogue_model::live::head_log::{HeadLog, HeadLogs, HeadMove, MOST_DIRECTORIES};
use polylogue_model::place::git_directories;
use polylogue_model::{Json, JsonExt as _};
use std::io::{Read as _, Seek as _, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// How much of a log's end one hook line reads.
const END: u64 = 4096;
/// Entries older than this at a log's end are left out of the line. A call
/// that ran longer may have a window that was not fully read, and says so.
const RECENT_SECONDS: i64 = 30 * 60;
/// The share of the hook's time the logs may take.
const BUDGET: Duration = Duration::from_millis(50);

/// Which end of the call the hook line reports.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum When {
    Before,
    /// With the time now, in Unix seconds.
    After {
        now: i64,
    },
}

/// The HEAD logs of the worktrees `payload` names: its working directory and
/// every directory its command names for Git. `None` for a call without a
/// command, which runs no Git, or without a directory.
pub(super) fn read(payload: &Json, when: When, until: Instant) -> Option<HeadLogs> {
    let input = payload.get("tool_input");
    let command = ["command", "cmd"]
        .iter()
        .find_map(|key| input?.get(key)?.as_str())?;
    let start = ["workdir", "cwd"]
        .iter()
        .find_map(|key| input?.get(key)?.as_str())
        .filter(|directory| directory.starts_with('/'))
        .or_else(|| payload.str("cwd"));
    let directories = git_directories(start, command);
    if directories.named.is_empty() && !directories.unresolved {
        return None;
    }
    let until = until.min(Instant::now() + BUDGET);
    let (unresolved, named) = (directories.unresolved, directories.named);
    let omitted = named.len();
    super::environment::within(until, move || {
        let mut found = logs_of(named, when, until);
        found.unresolved = unresolved;
        found
    })
    .or_else(|| {
        Some(HeadLogs {
            unresolved,
            omitted,
            ..HeadLogs::default()
        })
    })
}

fn logs_of(directories: Vec<String>, when: When, until: Instant) -> HeadLogs {
    let mut found = HeadLogs {
        omitted: directories.len().saturating_sub(MOST_DIRECTORIES),
        ..HeadLogs::default()
    };
    for directory in directories.into_iter().take(MOST_DIRECTORIES) {
        if Instant::now() >= until {
            found.omitted += 1;
            continue;
        }
        let Some(log) = log_of(Path::new(&directory)) else {
            found.outside.push(directory);
            continue;
        };
        // A path that is not UTF-8 has no exact form in a hook line.
        let Some(path) = log.to_str() else {
            found.omitted += 1;
            continue;
        };
        if found.logs.iter().any(|read| read.log == path) {
            continue;
        }
        let mut read = HeadLog {
            log: path.to_owned(),
            directory,
            ..HeadLog::default()
        };
        match end_of(&log, when) {
            Ok((size, from, entries)) => {
                read.size = Some(size);
                read.from = from;
                read.entries = entries;
            }
            Err(error) => read.unavailable = Some(format!("the HEAD log: {}", error.kind())),
        }
        found.logs.push(read);
    }
    found
}

/// The HEAD log of the worktree `directory` is in, whether or not the log
/// exists. A linked worktree's `.git` is a file that names its own directory.
fn log_of(directory: &Path) -> Option<PathBuf> {
    if !directory.is_dir() {
        return None;
    }
    let git = directory
        .ancestors()
        .map(|above| above.join(".git"))
        .find(|git| git.exists())?;
    if git.is_dir() {
        return Some(git.join("logs/HEAD"));
    }
    let mut stated = String::new();
    regular(&git)
        .ok()?
        .take(END)
        .read_to_string(&mut stated)
        .ok()?;
    let named = stated.strip_prefix("gitdir:")?.trim();
    Some(git.parent()?.join(named).join("logs/HEAD"))
}

/// Opens a regular file. Opening a pipe would wait for its writer.
fn regular(path: &Path) -> std::io::Result<std::fs::File> {
    if !std::fs::metadata(path)?.is_file() {
        return Err(std::io::ErrorKind::InvalidData.into());
    }
    std::fs::File::open(path)
}

type End = (u64, Option<u64>, Vec<HeadMove>);

/// The size of a log up to its last whole line and, after a call, the entries
/// at its end with the byte they start at.
fn end_of(log: &Path, when: When) -> std::io::Result<End> {
    let after = matches!(when, When::After { .. });
    let mut file = match regular(log) {
        Ok(file) => file,
        // A repository without a commit, or one that keeps no log.
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok((0, after.then_some(0), Vec::new()));
        }
        Err(error) => return Err(error),
    };
    let length = file.metadata()?.len();
    let mut start = length.saturating_sub(END);
    file.seek(SeekFrom::Start(start))?;
    let mut bytes = Vec::new();
    file.take(length - start).read_to_end(&mut bytes)?;
    if start > 0 {
        // The first line may have begun earlier.
        let whole = bytes
            .iter()
            .position(|b| *b == b'\n')
            .map_or(bytes.len(), |at| at + 1);
        bytes.drain(..whole);
        start += whole as u64;
    }
    // Git may be writing the last line.
    bytes.truncate(
        bytes
            .iter()
            .rposition(|b| *b == b'\n')
            .map_or(0, |at| at + 1),
    );
    let size = start + bytes.len() as u64;
    let When::After { now } = when else {
        return Ok((size, None, Vec::new()));
    };
    let mut position = start;
    let mut from = start;
    let mut entries = Vec::new();
    for line in bytes.split_inclusive(|b| *b == b'\n') {
        let next = position + line.len() as u64;
        match HeadMove::parse(
            position,
            String::from_utf8_lossy(line).trim_end_matches('\n'),
        ) {
            Some(entry) if entries.is_empty() && entry.at < now - RECENT_SECONDS => from = next,
            Some(entry) => entries.push(entry),
            // What an unreadable line said is not known, so nothing before
            // its end is stated.
            None => {
                entries.clear();
                from = next;
            }
        }
        position = next;
    }
    Ok((size, Some(from), entries))
}

#[cfg(test)]
mod tests;
