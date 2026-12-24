//! Writing repository lookups. For each working directory the index holds that exists on this
//! host, the nearest directory with `.git` above it supplies its `origin`
//! remote and its root commits, read by common's `git-identity` so Sinex and
//! the session hook name the same repository: the remote without credentials,
//! the roots as every root reachable from `HEAD`, sorted, shallow-clone
//! boundaries left out. The result is a small JSON input in the lookup spool,
//! that the loop stores and parses like any input, so a rebuild gives every
//! session the same repository. It states a period: from the reading that
//! first found it (`read_at`) to the latest (`confirmed_at`, moved once in
//! [`CONFIRMED_EVERY`]); a changed remote, root or main checkout starts a new
//! one, and the earlier stays in the archive as the input's earlier chain.
//! A working directory with no `.git` at or above it is written too, as
//! `outside`: a checkout that moved away or was removed. A read that fails, runs past its deadline or names no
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

/// How often an unchanged statement is written again with the time it was
/// last found so. Between two readings that agree nothing depends on it, so
/// it bounds only how exactly the end of a repository's time in a directory
/// is known.
const CONFIRMED_EVERY: Duration = Duration::from_secs(7 * 24 * 3600);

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

/// Writes what `cwds` are into `dir`, one file per checkout or directory
/// outside any, named by the hash of its path. Returns how many files
/// changed. A directory whose file cannot be written does not stop the
/// others; the first such failure is returned, naming it, after all were
/// tried.
pub fn refresh(
    cwds: impl IntoIterator<Item = PathBuf>,
    dir: &Path,
    cache: &mut Cache,
    read_at: &str,
) -> io::Result<usize> {
    let mut repos = BTreeSet::new();
    let mut outside = BTreeSet::new();
    for cwd in cwds {
        match repository_of(&cwd) {
            Some(repo) => {
                repos.insert(repo);
            }
            None if cwd
                .to_str()
                .is_some_and(polylogue_model::place::states_place) =>
            {
                outside.insert(cwd);
            }
            None => {}
        }
    }
    // A directory outside any checkout says so of each one above it. In
    // path order the first one below a directory follows it.
    let mut deepest: Vec<PathBuf> = Vec::new();
    for path in outside {
        if deepest.last().is_some_and(|above| path.starts_with(above)) {
            deepest.pop();
        }
        deepest.push(path);
    }
    let checkouts = repos.into_iter().map(|repo| {
        let lookup = read(&repo, cache).map(|lookup| checkout_document(&repo, &lookup));
        (repo, lookup)
    });
    let outside = deepest
        .into_iter()
        .map(|path| (path, Some(serde_json::json!({"outside": true}))));
    let mut changed = 0;
    let mut failure = None;
    for (path, document) in checkouts.chain(outside) {
        match write_lookup(&path, dir, document, read_at) {
            Ok(true) => changed += 1,
            Ok(false) => {}
            Err(error) => {
                failure.get_or_insert_with(|| {
                    io::Error::new(error.kind(), format!("{}: {error}", path.display()))
                });
            }
        }
    }
    match failure {
        Some(error) => Err(error),
        None => Ok(changed),
    }
}

/// What a checkout's file says apart from where and when.
fn checkout_document(repo: &Path, lookup: &Lookup) -> serde_json::Value {
    let mut document = serde_json::json!({
        "remote": lookup.remote,
        "root_commits": lookup.root_commits,
    });
    if let Some(main) = main_checkout(repo) {
        document["main"] = main.display().to_string().into();
    }
    document
}

/// The main checkout of the linked worktree at `repo`; `None` for a main
/// checkout, a submodule and a worktree of a bare repository.
fn main_checkout(repo: &Path) -> Option<PathBuf> {
    if !repo.join(".git").is_file() {
        return None;
    }
    let common = git(
        repo,
        &["rev-parse", "--path-format=absolute", "--git-common-dir"],
    )?;
    let common = Path::new(common.trim_end_matches('\n'));
    let main = common.parent().filter(|_| common.ends_with(".git"))?;
    (main != repo).then(|| main.to_owned())
}

/// Writes one directory's file, unless the read gave nothing or the file
/// says the same and was confirmed lately; whether it wrote.
fn write_lookup(
    path: &Path,
    dir: &Path,
    document: Option<serde_json::Value>,
    read_at: &str,
) -> io::Result<bool> {
    use polylogue_model::Timestamp;
    let Some(document) = document else {
        return Ok(false);
    };
    let path = path.display().to_string();
    let file = dir.join(format!(
        "{}.json",
        &blake3::hash(path.as_bytes()).to_hex()[..16]
    ));
    let old = fs::read(&file)
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok());
    let same = |old: &serde_json::Value| {
        ["remote", "root_commits", "main", "outside"]
            .iter()
            .all(|key| old[*key] == document[*key])
    };
    let mut since = read_at.to_owned();
    let mut confirmed_at = None;
    if let Some(old) = old.filter(same) {
        let time = |key: &str| old[key].as_str().and_then(Timestamp::parse_rfc3339);
        let confirmed = time("confirmed_at").or_else(|| time("read_at"));
        let due = confirmed
            .zip(Timestamp::parse_rfc3339(read_at))
            .is_some_and(|(confirmed, now)| {
                now.unix_ms() - confirmed.unix_ms() >= CONFIRMED_EVERY.as_millis() as i64
            });
        if !due {
            return Ok(false);
        }
        if let Some(first) = old["read_at"].as_str() {
            since = first.to_owned();
        }
        confirmed_at = Some(read_at);
    }
    // The parser knows the document by `path` coming first.
    let mut written = serde_json::json!({ "path": path });
    if let (Some(written), serde_json::Value::Object(document)) =
        (written.as_object_mut(), document)
    {
        written.extend(document);
    }
    written["read_at"] = since.into();
    if let Some(confirmed_at) = confirmed_at {
        written["confirmed_at"] = confirmed_at.into();
    }
    fs::create_dir_all(dir)?;
    let bytes = serde_json::to_vec(&written)?;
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
