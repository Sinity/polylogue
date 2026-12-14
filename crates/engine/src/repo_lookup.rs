//! Writing repository lookups. For each working directory the index holds that exists on this
//! host, the nearest directory with `.git` above it supplies its `origin`
//! remote and its root commits, read by common's `git-identity` so Sinex and
//! the session hook name the same repository: the remote without credentials,
//! the roots as every root reachable from `HEAD`, sorted, shallow-clone
//! boundaries left out. The result is a small JSON input in the lookup spool,
//! written again only when the remote or the roots change, so the loop stores
//! and parses it like any input and a rebuild joins every session to the same
//! repository. A read that fails, runs past its deadline or names no
//! remote and no root writes nothing, so the last good lookup stays.

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant, SystemTime};

/// How long one repository may take to answer. A lookup is background
/// enrichment, so the bound is generous; a repository that takes longer reads
/// as unknown and is asked again at the next refresh.
const ANSWER_WITHIN: Duration = Duration::from_secs(60);

/// What a repository directory says about itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lookup {
    pub remote: Option<String>,
    /// Sorted; empty when the history reaches no root this checkout holds.
    pub root_commits: Vec<String>,
}

/// Repository results are reused while HEAD and the configuration files are
/// unchanged. Missing history is retried because a fetch can fill it.
#[derive(Default)]
pub struct Cache {
    lookups: HashMap<PathBuf, RepositoryLookupCache>,
}

struct RepositoryLookupCache {
    head: Option<String>,
    files: Vec<(PathBuf, Option<(SystemTime, u64)>)>,
    lookup: Lookup,
}

use git_identity::repository_of;

fn git(repo: &Path, args: &[&str]) -> Option<String> {
    let mut command = Command::new("git");
    command.arg("-C").arg(repo).args(args);
    for name in [
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_COMMON_DIR",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    ] {
        command.env_remove(name);
    }
    command
        .env("GIT_NO_REPLACE_OBJECTS", "1")
        .env("GIT_NO_LAZY_FETCH", "1");
    git_output(&mut command)
}

fn git_output(command: &mut Command) -> Option<String> {
    let output = command.output().ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8(output.stdout).ok())
        .flatten()
}

/// Reads one repository directory: `None` when Git cannot answer (an
/// unreadable repository, its ownership refusal, a read past the deadline)
/// or the repository names neither a remote nor a root.
pub fn read(repo: &Path, cache: &mut Cache) -> Option<Lookup> {
    read_with(repo, cache, |args| git(repo, args), ANSWER_WITHIN)
}

fn read_with(
    repo: &Path,
    cache: &mut Cache,
    mut git: impl FnMut(&[&str]) -> Option<String>,
    answer_within: Duration,
) -> Option<Lookup> {
    let Some(config) = git(&["config", "--null", "--show-origin", "--name-only", "--list"]) else {
        cache.lookups.remove(repo);
        return None;
    };
    let head = git(&["rev-parse", "--verify", "HEAD"]).map(|text| text.trim().to_owned());
    // Git supplies each included configuration file, including conditional
    // includes, so changes outside the checkout invalidate the result too.
    let mut paths: BTreeSet<PathBuf> = config
        .split('\0')
        .step_by(2)
        .filter_map(|origin| origin.strip_prefix("file:").map(PathBuf::from))
        .map(|path| {
            if path.is_absolute() {
                path
            } else {
                repo.join(path)
            }
        })
        .collect();
    // Git names the shallow file's path in every repository it will read,
    // whether or not the file exists, so no answer means Git refused the
    // repository (unsafe ownership, unreadable `.git`): both fields stay
    // unknown, as they do when the configuration cannot be listed.
    let Some(shallow) = git(&[
        "rev-parse",
        "--path-format=absolute",
        "--git-path",
        "shallow",
    ])
    .map(|text| PathBuf::from(text.trim())) else {
        cache.lookups.remove(repo);
        return None;
    };
    paths.insert(shallow);
    let files = paths
        .into_iter()
        .map(|path| {
            let facts = fs::metadata(&path)
                .ok()
                .and_then(|meta| Some((meta.modified().ok()?, meta.len())));
            (path, facts)
        })
        .collect::<Vec<_>>();
    if let Some(old) = cache.lookups.get(repo)
        && old.head == head
        && old.files == files
        && !old.lookup.root_commits.is_empty()
    {
        return Some(old.lookup.clone());
    }
    let deadline = Instant::now() + answer_within;
    // Git refusing the remote (an unreadable or invalid `remote.origin.url`)
    // leaves the repository without one; its root commits still identify it.
    let remote = match git_identity::remote(repo, deadline) {
        Ok(remote) => Ok(remote),
        Err(git_identity::Unavailable::GitFailed { .. }) => Ok(None),
        Err(error) => Err(error),
    };
    let (Ok(remote), Ok(root_commits)) = (remote, git_identity::root_commits(repo, deadline))
    else {
        cache.lookups.remove(repo);
        return None;
    };
    if remote.is_none() && root_commits.is_empty() {
        cache.lookups.remove(repo);
        return None;
    }
    let lookup = Lookup {
        remote,
        root_commits,
    };
    cache.lookups.insert(
        repo.to_path_buf(),
        RepositoryLookupCache {
            head,
            files,
            lookup: lookup.clone(),
        },
    );
    Some(lookup)
}

/// Repository lookups taken on a thread of their own. A working directory
/// on a slow filesystem (an automount waiting for an absent device answers
/// its first look after a long timeout) or a slow repository never holds
/// the loop: its files are captured after they are written.
#[derive(Default)]
pub struct Background {
    running: Option<std::thread::JoinHandle<(Cache, io::Result<usize>)>>,
    cache: Cache,
}

impl Background {
    /// Starts writing the lookups of the working directories the index's
    /// sessions name into `dir`, unless the last refresh is still running.
    /// The sessions are read on the refresh's thread too: over a large index
    /// that read takes seconds, and the loop never waits for it.
    /// `Ok(false)`: nothing started. An error is the finished refresh's; a
    /// new one has started regardless.
    pub fn start(
        &mut self,
        reads: std::sync::Arc<polylogue_store::ReadPool>,
        dir: PathBuf,
        read_at: String,
    ) -> io::Result<bool> {
        let finished = match self.running.take() {
            Some(running) if !running.is_finished() => {
                self.running = Some(running);
                return Ok(false);
            }
            Some(running) => match running.join() {
                Ok((cache, outcome)) => {
                    self.cache = cache;
                    outcome.map(|_| ())
                }
                Err(_) => Err(io::Error::other("the repository lookup thread panicked")),
            },
            None => Ok(()),
        };
        let mut cache = std::mem::take(&mut self.cache);
        self.running = Some(
            std::thread::Builder::new()
                .name("polylogue-repos".into())
                .spawn(move || {
                    let outcome = polylogue_store::fault::check("repo_lookup.refresh", "")
                        .map_err(io::Error::other)
                        .and_then(|()| {
                            reads
                                .reader()
                                .and_then(|reader| reader.session_working_directories())
                                .map_err(io::Error::other)
                        })
                        .and_then(|named| {
                            refresh(working_directories(named), &dir, &mut cache, &read_at)
                        });
                    (cache, outcome)
                })?,
        );
        finished.map(|()| true)
    }

    /// Whether a refresh is still running.
    pub fn running(&self) -> bool {
        self.running
            .as_ref()
            .is_some_and(|running| !running.is_finished())
    }

    /// Forgets the cached repository results; a running refresh finishes.
    pub fn forget(&mut self) {
        self.cache = Cache::default();
    }
}

/// Writes the lookups for `cwds` into `dir`, one file per repository named
/// by the hash of its path. Returns how many files changed. A repository
/// whose file cannot be written does not stop the others; the first such
/// failure is returned, naming its repository, after all were tried.
pub fn refresh(
    cwds: impl IntoIterator<Item = PathBuf>,
    dir: &Path,
    cache: &mut Cache,
    read_at: &str,
) -> io::Result<usize> {
    let repos: BTreeSet<PathBuf> = cwds
        .into_iter()
        .filter_map(|cwd| repository_of(&cwd))
        .collect();
    let mut changed = 0;
    let mut failure = None;
    for repo in repos {
        let lookup = read(&repo, cache);
        match write_lookup(&repo, dir, lookup, read_at) {
            Ok(true) => changed += 1,
            Ok(false) => {}
            Err(error) => {
                failure.get_or_insert_with(|| {
                    io::Error::new(error.kind(), format!("{}: {error}", repo.display()))
                });
            }
        }
    }
    match failure {
        Some(error) => Err(error),
        None => Ok(changed),
    }
}

/// Writes one repository's lookup file unless it already holds the same
/// remote and roots, or the read gave no lookup; whether it wrote.
fn write_lookup(
    repo: &Path,
    dir: &Path,
    lookup: Option<Lookup>,
    read_at: &str,
) -> io::Result<bool> {
    let Some(lookup) = lookup else {
        return Ok(false);
    };
    let path = repo.display().to_string();
    let file = dir.join(format!(
        "{}.json",
        &blake3::hash(path.as_bytes()).to_hex()[..16]
    ));
    if let Some(old) = fs::read(&file)
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        && old["remote"].as_str() == lookup.remote.as_deref()
        && old["root_commits"] == serde_json::json!(lookup.root_commits)
    {
        return Ok(false);
    }
    let doc = serde_json::json!({
        "path": path,
        "remote": lookup.remote,
        "root_commits": lookup.root_commits,
        "read_at": read_at,
    });
    fs::create_dir_all(dir)?;
    let bytes = serde_json::to_vec(&doc)?;
    crate::atomic_write::write_atomic(&file, &bytes, None)?;
    Ok(true)
}

/// The working directories sessions name that are directories here.
pub fn working_directories(named: BTreeSet<PathBuf>) -> BTreeSet<PathBuf> {
    let mut out = named;
    out.retain(|p| p.is_absolute() && p.is_dir());
    out
}

#[cfg(test)]
mod tests;
