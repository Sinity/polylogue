//! The commit watcher: which commits contain files a running session edited.

use super::line;
use polylogue_model::SessionId;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Runs git in `top` and returns its output bytes when it succeeds.
fn git(top: &Path, args: &[&str]) -> Option<Vec<u8>> {
    let output = crate::hook::environment::git_command(top)
        .args(args)
        .output()
        .ok()?;
    output.status.success().then_some(output.stdout)
}

/// The commit HEAD names in `top`.
fn head(top: &Path) -> io::Result<Option<String>> {
    if let Some(out) = git(top, &["rev-parse", "--verify", "HEAD"]) {
        return Ok(Some(String::from_utf8_lossy(&out).trim().to_owned()));
    }
    // Only an absent branch is an unborn HEAD. A failed Git invocation
    // must not make a later observation replay the entire history.
    let branch = git(top, &["symbolic-ref", "-q", "HEAD"])
        .ok_or_else(|| io::Error::other("cannot read symbolic HEAD"))?;
    let status = crate::hook::environment::git_command(top)
        .args([
            "show-ref",
            "--verify",
            "--quiet",
            std::str::from_utf8(&branch)
                .map_err(io::Error::other)?
                .trim(),
        ])
        .output()?
        .status;
    if status.code() == Some(1) {
        Ok(None)
    } else {
        Err(io::Error::other(format!(
            "cannot resolve HEAD (show-ref returned {status})"
        )))
    }
}

/// The reflog of a worktree's HEAD, which Git appends to on every commit:
/// `.git/logs/HEAD`, or for a linked worktree, in the directory its `.git`
/// file names.
fn head_log(top: &Path) -> Option<PathBuf> {
    let dot_git = top.join(".git");
    if dot_git.is_dir() {
        return Some(dot_git.join("logs/HEAD"));
    }
    let text = std::fs::read_to_string(&dot_git).ok()?;
    let dir = PathBuf::from(text.trim().strip_prefix("gitdir:")?.trim());
    Some(
        if dir.is_absolute() {
            dir
        } else {
            top.join(dir)
        }
        .join("logs/HEAD"),
    )
}

/// One watched worktree: its reflog's modification time and HEAD when last
/// read.
struct Worktree {
    modified: Option<SystemTime>,
    head: Option<String>,
}

/// The commit watcher: for the worktrees of running sessions with a
/// list of edited files, it notices HEAD moving (the reflog changes; one `stat` per
/// worktree per step), lists the new commits with their files, and writes
/// one `Commit` line per session whose edited files a commit contains, naming
/// those files. Live state then drops them from the edited files. No command text
/// is read; the files come from Git.
#[derive(Default)]
pub(crate) struct CommitWatcher {
    worktrees: BTreeMap<PathBuf, Worktree>,
}

impl CommitWatcher {
    pub(crate) fn read(
        &mut self,
        edited_files: &[polylogue_store::LiveEditedFiles],
        now: jiff::Timestamp,
    ) -> Vec<Value> {
        let mut by_worktree: BTreeMap<PathBuf, Vec<&polylogue_store::LiveEditedFiles>> =
            BTreeMap::new();
        for edited in edited_files {
            if let Some(top) = git_identity::repository_of(Path::new(&edited.cwd)) {
                by_worktree.entry(top).or_default().push(edited);
            }
        }
        self.worktrees
            .retain(|top, _| by_worktree.contains_key(top));
        let mut out = Vec::new();
        for (top, sessions) in by_worktree {
            let modified = head_log(&top)
                .and_then(|log| std::fs::metadata(log).ok())
                .and_then(|m| m.modified().ok());
            let Some(seen) = self.worktrees.get_mut(&top) else {
                let Ok(head) = head(&top) else {
                    continue;
                };
                self.worktrees.insert(top, Worktree { modified, head });
                continue;
            };
            if seen.modified == modified {
                continue;
            }
            let Ok(head) = head(&top) else {
                continue;
            };
            if head == seen.head {
                seen.modified = modified;
                continue;
            }
            let commits = match (&seen.head, &head) {
                (old, Some(new)) => {
                    let range = match old {
                        Some(old) => format!("{old}..{new}"),
                        None => new.clone(),
                    };
                    let Some(log) = git(
                        &top,
                        &["log", "-z", "--format=%x01%H %ct", "--name-only", &range],
                    ) else {
                        // A failed read keeps the old position, so the next
                        // step reads the same range again.
                        continue;
                    };
                    parse_commits(&log)
                }
                _ => Vec::new(),
            };
            seen.modified = modified;
            seen.head = head;
            for (commit, seconds, files) in commits {
                let at = jiff::Timestamp::from_second(seconds).unwrap_or(now);
                let files: BTreeSet<PathBuf> = files.iter().map(|f| top.join(f)).collect();
                for edited in &sessions {
                    let cwd = Path::new(&edited.cwd);
                    let contained: Vec<&String> = edited
                        .files
                        .iter()
                        .filter(|path| {
                            let path = Path::new(path.as_str());
                            files.contains(path) || files.contains(&cwd.join(path))
                        })
                        .collect();
                    if contained.is_empty() {
                        continue;
                    }
                    let Ok(session) = SessionId::parse(&edited.session) else {
                        continue;
                    };
                    out.push(line(
                        "git",
                        "Commit",
                        &session,
                        at,
                        json!({"commit": commit, "worktree": top, "files": contained}),
                    ));
                }
            }
        }
        out
    }
}

/// `git log -z --format=%x01%H %ct --name-only` output as (commit, commit
/// time in seconds, files). `-z` keeps paths unquoted, so a path with
/// unusual characters equals the one the session edited. A path that is
/// not UTF-8 names no edited file and is skipped; the rest of its commit
/// stays.
pub(crate) fn parse_commits(output: &[u8]) -> Vec<(String, i64, Vec<String>)> {
    let mut commits: Vec<(String, i64, Vec<String>)> = Vec::new();
    let mut open = false;
    for token in output.split(|byte| *byte == 0) {
        let Ok(token) = std::str::from_utf8(token) else {
            continue;
        };
        if let Some(header) = token.strip_prefix('\u{1}') {
            let parsed = header
                .split_once(' ')
                .and_then(|(commit, seconds)| Some((commit, seconds.parse().ok()?)));
            open = parsed.is_some();
            if let Some((commit, seconds)) = parsed {
                commits.push((commit.to_owned(), seconds, Vec::new()));
            }
        } else if open && let Some(last) = commits.last_mut() {
            let file = token.strip_prefix('\n').unwrap_or(token);
            if !file.is_empty() {
                last.2.push(file.to_owned());
            }
        }
    }
    commits
}

#[cfg(test)]
mod tests;
