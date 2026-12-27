//! Named archives for other people's traces, each in a directory of its own.
//!
//! `--corpus` selects one for one invocation. The process then runs as if the
//! corpus directory held its whole account: home, configuration, data, state,
//! cache and archive lie inside, and the caller's credentials, notification
//! bus, tool directories and program path are gone ([`confine`]). Only the
//! runtime directory stays the caller's, because socket paths are short; each
//! archive has its own directory there.
//!
//! A corpus has no standing daemon. Its clients hold a shared lock on
//! `in-use.lock`; the first one that finds no daemon starts it ([`ready`]), and it stops
//! once their work is done and it can take the lock alone
//! ([`stop_when_unused`]). A client that dies releases its lock, so nothing is
//! left running.

pub(crate) mod commands;
pub(crate) mod datasets;

use crate::config::{EnvSnapshot, Error, Listen, Overrides, Paths, ProcessInputs};
use polylogue_model::Code;
use serde::{Deserialize, Serialize};
use std::ffi::{OsStr, OsString};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Weak;

/// The file that makes a directory a corpus.
const MARKER: &str = "corpus.json";
/// The version of the directory's layout.
const LAYOUT: u32 = 1;
const PARTS: [&str; 6] = ["home", "config", "data", "state", "cache", "archive"];
const IN_USE: &str = "in-use.lock";
const STARTING: &str = "starting.lock";
/// How long a client waits for the daemon it started before the ordinary
/// wait for an archive that is still opening takes over.
const START_WAIT: std::time::Duration = std::time::Duration::from_secs(30);
/// How long an unused daemon holds itself while it waits for its loop.
const LOOK_AGAIN: std::time::Duration = std::time::Duration::from_secs(1);

/// What the caller's environment still says inside a corpus: how to show
/// text, which agent asks, and how the MCP server relaunches itself.
const KEPT: &[&str] = &[
    "PAGER",
    "VISUAL",
    "EDITOR",
    "NO_COLOR",
    "TERM",
    "COMPLETE",
    "_CLAP_COMPLETE_INDEX",
    "_POLYLOGUE_COMPLETE_PREFIX",
    "CLAUDE_CODE_SESSION_ID",
    "CLAUDE_PID",
    "CLAUDECODE",
    "CODEX_THREAD_ID",
    "CODEX_TOOL_CALL_ID",
    "HERMES_SESSION_ID",
    "GEMINI_CLI",
    "POLYLOGUE_MCP_COMMAND",
    "POLYLOGUE_MCP_HANDOFF",
    "POLYLOGUE_MCP_RELAUNCHED",
];

/// The commands of the calling process that work inside a corpus. The others
/// change the account's harnesses, shell or browser, or serve them.
const LOCAL: &[&str] = &["daemon", "mcp", "web", "dev schema diff"];

/// The marker's content.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Marker {
    layout: u32,
    /// The public dataset the corpus was made for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset: Option<Provenance>,
}

/// The corpus an invocation selected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Corpus {
    /// What `--corpus` takes for it: its name, or its absolute path when it
    /// is not in the caller's registry.
    pub selector: String,
    pub directory: PathBuf,
}

/// Where a corpus's files come from, kept with them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Provenance {
    pub name: String,
    pub repository: String,
    pub revision: String,
    pub license: String,
    pub attribution: String,
}

fn refused(code: Code, message: String) -> Error {
    Error::Corpus { code, message }
}

fn file_error(path: &Path) -> impl FnOnce(std::io::Error) -> Error + '_ {
    move |source| Error::File {
        path: path.to_owned(),
        source,
    }
}

/// The directory whose entries are the corpora known by name.
fn registry(paths: &Paths) -> PathBuf {
    paths.data.join("polylogue-corpora")
}

fn is_name(text: &str) -> bool {
    text.len() <= 64
        && text.starts_with(|first: char| first.is_ascii_lowercase() || first.is_ascii_digit())
        && text.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || b"-_.".contains(&byte)
        })
        && !text.contains("..")
}

/// What `--corpus` and `corpus create` take: a name, or a path, which has a
/// slash. Neither says that the directory is there.
fn directory(value: &OsStr, paths: &Paths, cwd: &Path) -> Result<PathBuf, Error> {
    if value.as_encoded_bytes().contains(&b'/') {
        return std::path::absolute(cwd.join(value)).map_err(file_error(Path::new(value)));
    }
    match value.to_str().filter(|name| is_name(name)) {
        Some(name) => Ok(registry(paths).join(name)),
        None => Err(refused(
            Code::BadValue,
            format!(
                "`{}` is not a corpus name: use up to 64 lowercase letters, digits, `-`, `_` and `.`, starting with a letter or digit, or a directory path containing `/`; `polylogue corpus list` shows the corpora there are",
                value.display()
            ),
        )),
    }
}

/// The names in the registry, whether or not each is a sound corpus.
fn names(paths: &Paths) -> Result<Vec<String>, Error> {
    let registry = registry(paths);
    let entries = match std::fs::read_dir(&registry) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(file_error(&registry)(error)),
    };
    let mut names = Vec::new();
    for entry in entries {
        let entry = entry.map_err(file_error(&registry))?;
        names.extend(
            entry
                .file_name()
                .to_str()
                .filter(|name| is_name(name))
                .map(str::to_owned),
        );
    }
    names.sort();
    Ok(names)
}

/// The corpus `value` selects, with its resolved directory. A corpus that is
/// not there, or whose directory is not as [`create`] made it, is an error: no
/// other archive is ever opened in its place.
fn select(value: &OsStr, paths: &Paths, cwd: &Path) -> Result<(PathBuf, Marker), Error> {
    let directory = directory(value, paths, cwd)?;
    let shown = value.display();
    match std::fs::symlink_metadata(&directory) {
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let known = names(paths)?;
            let known = if known.is_empty() {
                "there are none yet".to_owned()
            } else {
                format!("there are {}", known.join(", "))
            };
            return Err(refused(
                Code::NotFound,
                format!(
                    "no corpus `{shown}` ({known}); `polylogue corpus create {shown}` makes it"
                ),
            ));
        }
        Err(error) => return Err(file_error(&directory)(error)),
    }
    let marker = read(&directory).map_err(|problem| {
        refused(
            Code::Invalid,
            format!(
                "`{shown}` is not a usable corpus: {problem}. Nothing was opened; `polylogue corpus create NAME` makes a new one"
            ),
        )
    })?;
    let directory = directory.canonicalize().map_err(file_error(&directory))?;
    Ok((directory, marker))
}

/// The marker of the corpus at `directory`, or what is wrong with it. Links
/// are refused: one could lead a write out of the corpus.
fn read(directory: &Path) -> Result<Marker, String> {
    let kind = |path: &Path| std::fs::symlink_metadata(path).map(|meta| meta.file_type());
    let shown = directory.display();
    if !kind(directory).is_ok_and(|kind| kind.is_dir()) {
        return Err(format!("{shown} is not a directory"));
    }
    let path = directory.join(MARKER);
    if !kind(&path).is_ok_and(|kind| kind.is_file()) {
        return Err(format!("{shown} has no {MARKER} file"));
    }
    let bytes = std::fs::read(&path).map_err(|error| format!("{}: {error}", path.display()))?;
    let marker: Marker =
        serde_json::from_slice(&bytes).map_err(|error| format!("{}: {error}", path.display()))?;
    if marker.layout != LAYOUT {
        return Err(format!(
            "its layout {} is not the layout {LAYOUT} this build reads",
            marker.layout
        ));
    }
    for part in PARTS {
        if !kind(&directory.join(part)).is_ok_and(|kind| kind.is_dir()) {
            return Err(format!("{shown}/{part} is not a directory of its own"));
        }
    }
    for lock in [IN_USE, STARTING] {
        if kind(&directory.join(lock)).is_ok_and(|kind| !kind.is_file()) {
            return Err(format!("{shown}/{lock} is not a file"));
        }
    }
    Ok(marker)
}

/// Makes the corpus `value` names, whole or not at all. Making one that is
/// already there for the same dataset changes nothing and returns `false`.
fn create(
    value: &OsStr,
    dataset: Option<Provenance>,
    paths: &Paths,
    cwd: &Path,
) -> Result<(PathBuf, bool), Error> {
    let target = directory(value, paths, cwd)?;
    if std::fs::symlink_metadata(&target).is_ok() {
        let (directory, marker) = select(value, paths, cwd)?;
        if dataset.is_some() && marker.dataset != dataset {
            return Err(refused(
                Code::Conflict,
                format!(
                    "the corpus `{}` is there for {}; choose another name",
                    value.display(),
                    marker
                        .dataset
                        .map_or("no named dataset".to_owned(), |known| format!(
                            "{} at revision {}",
                            known.repository, known.revision
                        ))
                ),
            ));
        }
        return Ok((directory, false));
    }
    let (Some(parent), Some(name)) = (target.parent(), target.file_name()) else {
        return Err(refused(
            Code::BadValue,
            format!("`{}` names no directory to make", value.display()),
        ));
    };
    if parent == registry(paths) {
        crate::config::create_private_dir(parent).map_err(file_error(parent))?;
    }
    // A leading dot is no corpus name, so an interrupted creation is never listed.
    let mut staged = OsString::from(".");
    staged.push(name);
    staged.push(format!(".{}.partial", std::process::id()));
    let staged = parent.join(staged);
    let made = make(&staged, dataset).and_then(|()| std::fs::rename(&staged, &target));
    if let Err(error) = made {
        // The first error is the one to report.
        std::fs::remove_dir_all(&staged).ok();
        return Err(file_error(&target)(error));
    }
    let directory = target.canonicalize().map_err(file_error(&target))?;
    Ok((directory, true))
}

fn make(directory: &Path, dataset: Option<Provenance>) -> std::io::Result<()> {
    use std::os::unix::fs::DirBuilderExt as _;
    let mut private = std::fs::DirBuilder::new();
    private.mode(0o700);
    private.create(directory)?;
    for part in PARTS {
        private.create(directory.join(part))?;
    }
    let mut marker = serde_json::to_vec_pretty(&Marker {
        layout: LAYOUT,
        dataset,
    })?;
    marker.push(b'\n');
    let path = directory.join(MARKER);
    std::fs::write(&path, marker)?;
    File::open(path)?.sync_all()
}

/// The process inputs and options of an invocation that names a corpus, as
/// every later step sees them. `None` when it names none.
pub(crate) fn confine(
    process: &ProcessInputs,
    overrides: &Overrides,
) -> Result<Option<(ProcessInputs, Overrides, Corpus)>, Error> {
    let Some(value) = &overrides.corpus else {
        return Ok(None);
    };
    for (given, option) in [
        (overrides.archive.is_some(), "--archive"),
        (overrides.config_file.is_some(), "--config"),
        (overrides.state_home.is_some(), "--state-home"),
        (overrides.auth_token_file.is_some(), "--auth-token-file"),
        (overrides.tls_cert.is_some(), "--tls-cert"),
        (overrides.tls_key.is_some(), "--tls-key"),
    ] {
        if given {
            return Err(refused(
                Code::BadRequest,
                format!(
                    "--corpus selects the archive and its whole deployment; leave out {option}"
                ),
            ));
        }
    }
    let cwd = process.cwd.clone().ok_or(Error::WorkingDirectory)?;
    let paths = Paths::resolve(&process.environment)?;
    let (directory, _) = select(value, &paths, &cwd)?;
    let named = value
        .to_str()
        .filter(|name| is_name(name))
        .map(str::to_owned);
    let selector = named.unwrap_or_else(|| directory.display().to_string());
    let mut values: Vec<(String, OsString)> = KEPT
        .iter()
        .filter_map(|name| {
            let value = process.environment.get_os(name)?;
            Some(((*name).to_owned(), value.to_owned()))
        })
        .collect();
    values.extend(
        [
            ("HOME", directory.join("home")),
            ("XDG_CONFIG_HOME", directory.join("config")),
            ("XDG_DATA_HOME", directory.join("data")),
            ("XDG_STATE_HOME", directory.join("state")),
            ("XDG_CACHE_HOME", directory.join("cache")),
            ("XDG_RUNTIME_DIR", paths.runtime),
        ]
        .map(|(name, path)| (name.to_owned(), path.into_os_string())),
    );
    let process = ProcessInputs {
        environment: EnvSnapshot::from_values(values),
        ..process.clone()
    };
    let overrides = Overrides {
        archive: Some(directory.join("archive")),
        state_home: Some(directory.join("state")),
        listen: overrides.listen.or(Some(Listen::Off)),
        corpus: overrides.corpus.clone(),
        ..Overrides::default()
    };
    let corpus = Corpus {
        selector,
        directory,
    };
    polylogue_render::commands::select_corpus(&corpus.selector);
    Ok(Some((process, overrides, corpus)))
}

/// Refuses an invocation that has no place inside a corpus, before anything
/// of either archive is read.
pub(crate) fn check_command(shape: &crate::invocation::Shape) -> Result<(), Error> {
    use crate::invocation::Shape;
    let command = match shape {
        Shape::Command(Some(row)) if row.name.starts_with("corpus ") => {
            return Err(refused(
                Code::BadRequest,
                format!("`{}` works on all corpora; leave out --corpus", row.name),
            ));
        }
        Shape::Command(Some(row)) if row.operation().is_none() && !LOCAL.contains(&row.name) => {
            row.name
        }
        Shape::NativeHost => "the browser's native host",
        Shape::Hook => "internal hook",
        Shape::Ready(ready) if ready.socket.is_some() => "--socket",
        _ => return Ok(()),
    };
    Err(refused(
        Code::Refused,
        format!(
            "{command} works on this account, not on a corpus; `polylogue help` lists the commands, and importing, reading and annotating work with --corpus"
        ),
    ))
}

/// Refuses a request that would act outside the corpus: start or message an
/// agent, or have a browser or a paid service work for it.
pub(crate) fn check_request(
    paths: &Paths,
    request: &command_surface::RunnableRequest,
) -> Result<(), crate::daemon::Failure> {
    let acts = paths.corpus.is_some()
        && crate::commands::declarations().request_access(request)
            >= Some(command_surface::Access::Permanent);
    if !acts {
        return Ok(());
    }
    Err(crate::daemon::Failure::refused(format!(
        "`{}` would reach agents, a browser or a paid service, and a corpus reaches nothing outside itself; read it with `polylogue --corpus {} sessions`, or run the request without --corpus on the personal archive",
        request.operation,
        polylogue_render::shell_quote(
            paths
                .corpus
                .as_ref()
                .map_or("NAME", |corpus| &corpus.selector)
        ),
    )))
}

/// This process's use of a corpus, kept until the process ends.
static LEASE: std::sync::Mutex<Option<File>> = std::sync::Mutex::new(None);

/// Holds the corpus in use and makes sure its daemon answers, starting it
/// when there is none.
pub(crate) fn ready(corpus: &Corpus, address: &crate::client::Address) -> std::io::Result<()> {
    use polylogue_model::LockExt as _;
    let answers = || crate::socket::connect(&address.socket).is_ok();
    let mut lease = LEASE.locked();
    if lease.is_none() {
        let file = lock_file(&corpus.directory, IN_USE)?;
        // Waits out a daemon that is stopping, so it is never mistaken for one
        // that will answer.
        file.lock_shared()?;
        *lease = Some(file);
    }
    if answers() {
        return Ok(());
    }
    let starting = lock_file(&corpus.directory, STARTING)?;
    starting.lock()?;
    if answers() || address.archive.lock_held() {
        return Ok(());
    }
    start(corpus, address, answers)
}

fn lock_file(corpus: &Path, name: &str) -> std::io::Result<File> {
    File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(corpus.join(name))
}

fn start(
    corpus: &Corpus,
    address: &crate::client::Address,
    answers: impl Fn() -> bool,
) -> std::io::Result<()> {
    use std::os::unix::process::CommandExt as _;
    let directory = &corpus.directory;
    let runtime = address
        .socket
        .ancestors()
        .nth(3)
        .ok_or_else(|| std::io::Error::other("the daemon's socket has no runtime directory"))?;
    let log = directory.join("state/daemon.log");
    let output = File::create(&log)?;
    let mut daemon = std::process::Command::new(this_program()?);
    daemon
        .arg("--corpus")
        .arg(&corpus.selector)
        .args(["daemon", "--until-unused"])
        .env_clear()
        .env("HOME", directory.join("home"))
        // Where a name is looked up, so the daemon selects by the same one.
        .envs(
            directory
                .parent()
                .and_then(Path::parent)
                .map(|data| ("XDG_DATA_HOME", data)),
        )
        .env("XDG_RUNTIME_DIR", runtime)
        .env("SQLITE_TMPDIR", directory.join("cache"))
        .envs(std::env::var_os("TZ").map(|zone| ("TZ", zone)))
        .current_dir(directory)
        // An interrupted client leaves the daemon to the others that use it.
        .process_group(0)
        .stdin(std::process::Stdio::null())
        .stdout(output.try_clone()?)
        .stderr(output);
    let mut daemon = daemon.spawn()?;
    let until = std::time::Instant::now() + START_WAIT;
    while !answers() && std::time::Instant::now() < until {
        if let Some(status) = daemon.try_wait()? {
            let said = std::fs::read_to_string(&log).unwrap_or_default();
            let last: Vec<&str> = said.lines().rev().take(3).collect();
            return Err(std::io::Error::other(format!(
                "the corpus daemon ended at its start ({status}); {} says: {}",
                log.display(),
                last.into_iter().rev().collect::<Vec<_>>().join(" / ")
            )));
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    Ok(())
}

/// The running program. An installation replaced since this process started
/// leaves a path that is gone, and then the kernel still has the file.
fn this_program() -> std::io::Result<PathBuf> {
    let program = std::env::current_exe()?;
    let running = PathBuf::from("/proc/self/exe");
    Ok(if !program.exists() && running.exists() {
        running
    } else {
        program
    })
}

/// Stops this daemon as a service manager would once no client holds the
/// corpus in use and what they left to do is done, so a large import is
/// parsed and searchable without anyone waiting for it. Work that fails is
/// left to the next daemon.
pub(crate) fn stop_when_unused(
    corpus: &Path,
    daemon: Weak<crate::daemon::service::Daemon>,
) -> std::io::Result<()> {
    let file = lock_file(corpus, IN_USE)?;
    polylogue_model::spawn_named("corpus-unused", move || {
        if let Err(error) = last_use(&file, &daemon) {
            polylogue_store::log!(error, "waiting for the corpus's last client: {error}");
        }
        rustix::process::kill_process(rustix::process::getpid(), rustix::process::Signal::TERM)
            .expect("a process may signal itself");
        // Kept until the process is gone: a client that comes meanwhile
        // waits and then starts the next daemon.
        std::mem::forget(file);
    })?;
    Ok(())
}

/// Returns with `file` locked for this daemon alone, or once the daemon ends.
fn last_use(file: &File, daemon: &Weak<crate::daemon::service::Daemon>) -> std::io::Result<()> {
    loop {
        // Waits for the last client without keeping the next one out.
        file.lock()?;
        file.unlock()?;
        let finished = loop {
            let Some(daemon) = daemon.upgrade() else {
                return Ok(());
            };
            let seen = daemon.status.changes();
            let state = daemon.status.get();
            if state.times_idle > 0 && (!state.busy || !state.last_report.errors.is_empty()) {
                break daemon.writer().summarize().is_ok() && !state.busy;
            }
            daemon
                .status
                .wait_past(seen, std::time::Instant::now() + LOOK_AGAIN, None);
        };
        match file.try_lock() {
            Ok(()) if !finished => return Ok(()),
            Ok(()) => {
                let settled = daemon
                    .upgrade()
                    .is_none_or(|daemon| !daemon.status.get().busy);
                if settled {
                    return Ok(());
                }
                file.unlock()?;
            }
            Err(std::fs::TryLockError::WouldBlock) => {}
            Err(std::fs::TryLockError::Error(error)) => return Err(error),
        }
    }
}

#[cfg(test)]
mod tests;
