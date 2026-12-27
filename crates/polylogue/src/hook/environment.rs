//! Process, terminal and Git observations the hook command makes and states in its spool line.
use crate::config::Paths;
use polylogue_model::JsonExt as _;
use polylogue_model::live::channel::HookRole;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub(super) struct Environment {
    host: String,
    boot: Option<String>,
    kitty_pid: Option<u32>,
    kitty_window: Option<String>,
}

impl Environment {
    pub(super) fn observe(host: &str, inputs: &super::Inputs) -> Self {
        Self {
            host: host.to_owned(),
            boot: crate::live_events::boot_id(),
            kitty_pid: inputs.kitty_pid,
            kitty_window: inputs.kitty_window.clone(),
        }
    }
}

/// How long past its deadline a reading may take to say itself that the
/// deadline passed.
const LATE: Duration = Duration::from_millis(50);

/// What `read` returns, or `None` when it has not returned soon after
/// `deadline`. It runs on a thread, so a disk or a process that does not
/// answer cannot hold up the line the hook has to write.
pub(super) fn within<T: Send + 'static>(
    deadline: Instant,
    read: impl FnOnce() -> T + Send + 'static,
) -> Option<T> {
    let (done, wait) = std::sync::mpsc::sync_channel(1);
    std::thread::Builder::new()
        .name("observation".into())
        .spawn(move || {
            // The hook may have stopped waiting.
            done.send(read()).ok();
        })
        .ok()?;
    wait.recv_timeout(deadline.saturating_duration_since(Instant::now()) + LATE)
        .ok()
}

pub(super) fn snapshot(
    role: Option<HookRole>,
    payload: &Value,
    environment: &Environment,
    paths: &Paths,
    deadline: Instant,
) -> Value {
    let mut result = json!({});
    if let Some(boot) = &environment.boot {
        result["boot_id"] = json!(boot);
    }
    if !environment.host.is_empty()
        && let (Some(pid), Some(window)) = (environment.kitty_pid, &environment.kitty_window)
    {
        result["terminal_identity"] = json!({
            "host": environment.host, "adapter": "kitty", "process_id": pid,
            "parent_process_id": parent(pid), "window_id": window,
            "boot_id": environment.boot,
        });
    }
    let starting = role == Some(HookRole::SessionStart)
        || (role == Some(HookRole::Prompt)
            && payload
                .pointer("/extra/is_first_turn")
                .and_then(Value::as_bool)
                == Some(true));
    let states = matches!(role, Some(HookRole::Prompt | HookRole::TurnEnd));
    if !starting && !states {
        return result;
    }
    let (cwd, paths) = (payload.str("cwd").map(PathBuf::from), paths.clone());
    let read = within(deadline, move || {
        repository(cwd.as_deref(), starting, states, &paths, deadline)
    })
    .unwrap_or_else(|| {
        let mut missing = json!({});
        if starting {
            missing["unstated"] = json!(["git identity: not read before the deadline"]);
        }
        if states {
            missing["repo_state"] =
                json!({"unavailable": "repository state: not read before the deadline"});
        }
        missing
    });
    for (key, value) in read.as_object().expect("a repository reading is an object") {
        result[key] = value.clone();
    }
    result
}

/// What Git says of `cwd`: its identity where a session starts, its state at
/// a prompt and at the end of a turn.
fn repository(
    cwd: Option<&Path>,
    starting: bool,
    states: bool,
    paths: &Paths,
    deadline: Instant,
) -> Value {
    let mut result = json!({});
    let mut unstated: Vec<String> = Vec::new();
    if starting {
        if let Some(cwd) = cwd {
            match git_identity(cwd, paths, deadline) {
                Ok((identity, repository, unavailable)) => {
                    result["git_identity"] = identity;
                    unstated.extend(unavailable);
                    if let Some(repository) = repository {
                        result["repository"] = json!(repository);
                    }
                }
                Err(reason) => unstated.push(reason),
            }
        } else {
            unstated.push("git identity: no source cwd".into());
        }
    }
    if states {
        let observation = cwd
            .ok_or_else(|| "repository state: no source cwd".to_owned())
            .and_then(|cwd| repo_state(cwd, deadline));
        result["repo_state"] = observation.unwrap_or_else(|reason| json!({"unavailable":reason}));
    }
    if !unstated.is_empty() {
        result["unstated"] = json!(unstated);
    }
    result
}

/// The repository state a prompt or a stop saw: HEAD, branch, the changed
/// paths and a digest of the status entries. `git status` runs with
/// optional locks off, so it refreshes no index and writes nothing to the
/// repository.
fn repo_state(cwd: &Path, deadline: Instant) -> Result<Value, String> {
    git_status(cwd, deadline).map(|output| parse_status(&output))
}

/// Git run in `directory` for reading only: optional locks off, no input, its
/// errors dropped, and none of the caller's variables that would point it at
/// another repository.
pub(crate) fn git_command(directory: &Path) -> std::process::Command {
    use std::process::Stdio;
    let mut command = std::process::Command::new("git");
    command
        .arg("--no-optional-locks")
        .current_dir(directory)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .stdin(Stdio::null())
        .stderr(Stdio::null());
    command
}

/// `git status --porcelain=v2 -z --branch` in `cwd`, ended at `deadline`.
fn git_status(cwd: &Path, deadline: Instant) -> Result<Vec<u8>, String> {
    use std::io::Read;
    use std::process::Stdio;
    if Instant::now() >= deadline {
        return Err("repository state: git did not answer before the deadline".into());
    }
    let mut child = git_command(cwd)
        .args(["status", "--porcelain=v2", "-z", "--branch"])
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|error| format!("repository state: git: {error}"))?;
    let mut stdout = child.stdout.take().expect("piped stdout");
    let reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        stdout.read_to_end(&mut bytes).map(|_| bytes)
    });
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => {
                let Ok(output) = reader.join() else {
                    return Err("repository state: the output reader panicked".to_owned());
                };
                return output.map_err(|error| format!("repository state: {error}"));
            }
            Ok(Some(status)) => {
                return Err(format!("repository state: git status failed ({status})"));
            }
            Ok(None) if Instant::now() >= deadline => {
                // Killing git closes its output, which ends the reader.
                child
                    .kill()
                    .map_err(|error| format!("repository state: could not stop git: {error}"))?;
                child
                    .wait()
                    .map_err(|error| format!("repository state: could not reap git: {error}"))?;
                return Err("repository state: git did not answer before the deadline".into());
            }
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(1)),
            Err(error) => return Err(format!("repository state: {error}")),
        }
    }
}

/// The recorded state from `git status --porcelain=v2 -z --branch` output:
/// `head` (none before the first commit), `branch` (none when detached),
/// `changed_paths` in Git's order, and `status_digest`, the BLAKE3 hex of
/// the status entries without the branch headers.
pub(super) fn parse_status(output: &[u8]) -> Value {
    let mut head = None;
    let mut branch = None;
    let mut changed_paths = Vec::new();
    let mut digest = blake3::Hasher::new();
    let mut tokens = output
        .split(|byte| *byte == 0)
        .filter(|token| !token.is_empty());
    while let Some(token) = tokens.next() {
        let text = String::from_utf8_lossy(token);
        if let Some(header) = text.strip_prefix("# ") {
            if let Some(oid) = header.strip_prefix("branch.oid ") {
                head = (oid != "(initial)").then(|| oid.to_owned());
            } else if let Some(name) = header.strip_prefix("branch.head ") {
                branch = (name != "(detached)").then(|| name.to_owned());
            }
            continue;
        }
        digest.update(token);
        digest.update(&[0]);
        // The path is the last of a fixed number of space-separated fields,
        // and may itself hold spaces.
        let fields = match token.first() {
            Some(b'1') => 9,
            Some(b'2') => 10,
            Some(b'u') => 11,
            Some(b'?' | b'!') => 2,
            _ => continue,
        };
        if let Some(path) = text.splitn(fields, ' ').nth(fields - 1) {
            changed_paths.push(path.to_owned());
        }
        // A rename or copy is followed by its original path.
        if token.first() == Some(&b'2')
            && let Some(original) = tokens.next()
        {
            digest.update(original);
            digest.update(&[0]);
        }
    }
    json!({
        "head": head,
        "branch": branch,
        "changed_paths": changed_paths,
        "status_digest": digest.finalize().to_hex().to_string(),
    })
}

fn parent(pid: u32) -> Option<u32> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    crate::live_events::parse_stat(&stat).map(|stat| stat.ppid)
}

/// The session's repository through common's `git-identity`, the same rule
/// Sinex and the repository lookup use: root commits without shallow-clone
/// boundaries, the `origin` remote without credentials.
fn git_identity(
    cwd: &Path,
    paths: &Paths,
    deadline: Instant,
) -> Result<(Value, Option<String>, Vec<String>), String> {
    let cache = ::git_identity::repository_of(cwd).map(|repository| paths.git_roots(&repository));
    let known: Option<::git_identity::KnownRoots> = cache
        .as_ref()
        .and_then(|path| std::fs::read(path).ok())
        .and_then(|bytes| serde_json::from_slice(&bytes).ok());
    let (identity, next) = ::git_identity::observe_reusing(cwd, deadline, known.as_ref())
        .map_err(|reason| format!("git identity: {reason}"))?;
    // This is disposable derived state. An unwritable cache never discards a
    // successful observation, and concurrent hooks publish complete tuples.
    if known.as_ref() != Some(&next)
        && let Some(path) = cache
    {
        // Cache misses recompute the roots from git. The identity is already complete.
        save_roots(&path, &next).ok();
    }
    if identity.root_commits.is_empty() {
        return Err("git identity: history reaches no root commit".to_owned());
    }
    let mut unavailable = Vec::new();
    if identity.branch.is_none() {
        unavailable.push("branch: HEAD is detached".to_owned());
    }
    match (&identity.remote, &identity.remote_unavailable) {
        (Some(_), _) => {}
        (None, Some(reason)) => {
            unavailable.push(format!("repository: remote unavailable: {reason}"))
        }
        (None, None) => unavailable.push("repository: no origin remote".to_owned()),
    }
    Ok((
        json!({
            "common_dir": identity.common_dir,
            "root_commits": identity.root_commits,
            "head": identity.head,
            "branch": identity.branch,
        }),
        identity.remote,
        unavailable,
    ))
}

fn save_roots(path: &Path, roots: &::git_identity::KnownRoots) -> std::io::Result<()> {
    let parent = path.parent().expect("Git roots path has a parent");
    std::fs::create_dir_all(parent)?;
    polylogue_engine::atomic_write::write_atomic(path, &serde_json::to_vec(roots)?, None)
}

#[cfg(test)]
mod tests;
