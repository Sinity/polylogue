//! `bench cold` and `bench restart`: the shipped daemon converging a sample
//! from nothing.
//!
//! Each run reflinks the sample's home and exports into a run directory (so
//! the daemon may write into its home without changing the sample), starts
//! the daemon on a fresh archive in a transient unit with the requested limits,
//! offers the exports in order, and polls every `--poll-seconds`:
//! `status --details`, the session count per origin, and each origin's most
//! recently active session. Once the imports have returned, each poll is a
//! `status --wait` that answers early when the daemon has caught up (its
//! index has taken in the archive's latest commit and nothing is pending).
//! The run ends at the first status that says so, or at `--timeout-seconds`.
//!
//! `bench restart --at CONDITION` kills the daemon (SIGKILL) when a
//! condition is first met and starts it again on the same archive, then
//! records whether what status showed before the kill was still there,
//! and what the restarted daemon spent before it was back where it was.
//!
//! `bench reindex --archive DIR` starts instead from a copy of an archive a
//! cold run kept, with its index removed: the daemon rebuilds the index
//! from the stored originals through its ordinary catch-up, timed to
//! converged the same way.
//!
//! `bench reparse --archive DIR` starts from a copy of a converged archive
//! with its index, every chain marked as parsed by another parser (the state
//! a parser version change leaves), and times the daemon's catch-up to
//! converged.
pub(super) mod measurement;
use measurement::Observation;

use super::answers;
use super::daemon::{self, Client};
use super::results::{self, Figures, Results};
use super::sample::Sample;
use super::unit::{self, Accounting, Limits, MemoryEvents, Unit, Wrapper};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, VecDeque},
    ffi::OsString,
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::Command,
    str::FromStr,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError},
    },
    thread,
    time::{Duration, Instant},
};

#[derive(Debug, Clone, clap::Args)]
pub struct ColdArgs {
    /// A sample directory from `bench sample`, or with `--population` a
    /// `bench inventory` directory.
    #[arg(long)]
    pub sample: PathBuf,
    /// Read the stored originals at --sample in place of a sample manifest.
    #[arg(long, conflicts_with = "population")]
    pub stored: bool,
    /// Run the daemon in this already isolated unit and record its resource use.
    #[arg(long, conflicts_with_all = ["memory_max", "cpus"])]
    pub within_unit: bool,
    /// Record SQLite statement work and plans on the writer connection.
    #[arg(long)]
    pub writer_profile: bool,
    /// Stop after a measured interval, without claiming convergence.
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
    pub window_seconds: Option<u64>,
    /// Require a complete result with this many visible messages.
    #[arg(long, requires = "writer_profile", conflicts_with = "window_seconds", value_parser = clap::value_parser!(u64).range(1..))]
    pub expected_messages: Option<u64>,
    /// Read the whole inventoried population where it lies instead of a
    /// sample copy: no draw, caps or copies. Its home, which must be
    /// read-only (a read-only bind mount), is read in place; the daemon's
    /// own state and data stay in the run.
    #[arg(long)]
    pub population: bool,
    /// The `polylogue` executable to measure.
    #[arg(long)]
    pub binary: Option<PathBuf>,
    /// Where results and explicitly retained files go (default: SAMPLE/runs).
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// Place each run's private derived index below this existing directory.
    #[arg(long)]
    pub index_root: Option<PathBuf>,
    /// The daemon unit's memory limit, systemd syntax (`8G`); no swap.
    #[arg(long)]
    pub memory_max: Option<String>,
    /// The CPUs the daemon may run on, systemd syntax (`0,2,4,6` or `0-7`).
    #[arg(long)]
    pub cpus: Option<String>,
    #[command(flatten)]
    pub priority: super::unit::Priority,
    #[arg(long, default_value_t = 10, value_parser = clap::value_parser!(u64).range(1..))]
    pub poll_seconds: u64,
    /// Reads (a listing, a session read and a search, in turn) per minute
    /// during the run, timed as reads under load; 0 for none.
    #[arg(long, default_value_t = 0)]
    pub reads_per_minute: u32,
    #[arg(long, default_value_t = 86_400)]
    pub timeout_seconds: u64,
    /// Keep the finished archive and home beside the results.
    #[arg(long)]
    pub keep_archive: bool,
    /// Once the daemon has caught up, leave it alone this long and record
    /// what it spends with nothing to do.
    #[arg(long, default_value_t = 0, conflicts_with_all = ["within_unit", "window_seconds", "reads_per_minute"])]
    pub idle_seconds: u64,
}

#[derive(Debug, Clone, clap::Args)]
pub struct RestartArgs {
    /// When to kill the daemon: `seconds:N`, `stored:FRACTION` (of the
    /// sample's bytes stored), `messages:N` (writer work since process start), or `doing:TEXT` (a daemon
    /// thread's current work contains TEXT). Repeat for several stops.
    #[arg(long = "at", required = true)]
    pub at: Vec<StopAt>,
    #[command(flatten)]
    pub cold: ColdArgs,
}

#[derive(Debug, Clone, clap::Args)]
pub struct ReindexArgs {
    /// An archive kept by `bench cold --keep-archive` on the same sample.
    /// It is copied; the copy's index is removed.
    #[arg(long)]
    pub archive: PathBuf,
    /// An entry of the archive directory that belongs to the index: a name,
    /// or a prefix ending in `*`. Repeat to replace the defaults.
    #[arg(long = "index", default_values = ["index", "index.db*", "search-*"])]
    pub index: Vec<String>,
    /// Run on `--archive` itself instead of a copy: a disposable writable
    /// home the caller made for this run (a filesystem snapshot), holding
    /// no index. It is never removed.
    #[arg(long)]
    pub in_place: bool,
    /// Kill and reopen this replay at a condition accepted by bench restart.
    #[arg(long = "at")]
    pub at: Vec<StopAt>,
    #[command(flatten)]
    pub cold: ColdArgs,
}

#[derive(Debug, Clone, clap::Args)]
pub struct ReparseArgs {
    /// A converged archive with its index, kept by `bench cold
    /// --keep-archive` or `bench reindex --keep-archive` on the same sample.
    /// It is copied whole.
    #[arg(long)]
    pub archive: PathBuf,
    /// Only the chains of this input format (an origin name such as
    /// `claude-code` or `claude-code-side`) are marked, as when one parser's
    /// version moves. Repeat for several; by default every chain is.
    #[arg(long = "origin", value_parser = origin_name)]
    pub origins: Vec<String>,
    /// Measure a release upgrade from the copied index's actual parser
    /// versions and schema. The binary alone determines what needs work.
    #[arg(long, conflicts_with = "origins")]
    pub upgrade: bool,
    /// Run on `--archive` itself instead of a copy: a disposable writable
    /// home the caller made for this run (a filesystem snapshot). It is
    /// never removed.
    #[arg(long)]
    pub in_place: bool,
    #[command(flatten)]
    pub cold: ColdArgs,
}

/// An origin name: lowercase letters, digits and hyphens.
fn origin_name(text: &str) -> Result<String, String> {
    if !text.is_empty()
        && text
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
    {
        Ok(text.to_owned())
    } else {
        Err(format!("{text:?} is not an origin name"))
    }
}

/// What a daemon workload starts from.
#[derive(Debug, Clone, Copy)]
pub enum Start<'a> {
    /// A fresh archive, the sample's files discovered and its exports
    /// offered; with stops, a restart run.
    Sample,
    /// A kept archive's stored record without its index.
    StoredRecord(&'a ReindexArgs),
    /// A kept archive with its index, optionally with selected parser
    /// versions invalidated to measure replacement at the same revision.
    ParsedAgain(&'a ReparseArgs),
}

/// Whether a directory entry's name matches an index pattern.
pub fn index_entry(name: &str, pattern: &str) -> bool {
    match pattern.strip_suffix('*') {
        Some(prefix) => name.starts_with(prefix),
        None => name == pattern,
    }
}

/// The daemon sets +C on Btrfs when it creates its archive. A benchmark
/// that creates it first must do the same before copying any databases.
/// This also lets cp reflink files from a +C source on the same filesystem.
pub(super) fn database_directory(directory: &Path) {
    // Other filesystems may not support +C. Report the failure before
    // timing begins and let no_cow_flag record the actual file attributes.
    match Command::new("chattr")
        .args(["+C", "--"])
        .arg(directory)
        .output()
    {
        Ok(output) if output.status.success() => {}
        Ok(output) => eprintln!(
            "chattr +C {} ({}): {}",
            directory.display(),
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ),
        Err(e) => eprintln!("chattr +C {}: {e}", directory.display()),
    }
}

fn create_archive(directory: &Path) -> Result<(), String> {
    fs::create_dir(directory).map_err(|e| format!("{}: {e}", directory.display()))?;
    database_directory(directory);
    Ok(())
}

/// Inspect the actual files, since a split index may live on another
/// filesystem. Leave the flag unknown if the host cannot report it.
pub(super) fn no_cow_flag(file: &Path) -> Option<bool> {
    let result = Command::new("lsattr")
        .args(["-d", "--"])
        .arg(file.canonicalize().ok()?)
        .output()
        .ok()?;
    let flags = result
        .stdout
        .split(|byte| byte.is_ascii_whitespace())
        .next()?;
    (result.status.success() && !flags.is_empty()).then(|| flags.contains(&b'C'))
}

/// Copies the archive without its derived index, returning the omitted names
/// (none when the archive was kept without its index).
pub fn copy_without_index(
    source: &Path,
    destination: &Path,
    patterns: &[String],
) -> Result<Vec<String>, String> {
    let mut omitted = Vec::new();
    let mut retained = Vec::new();
    for entry in fs::read_dir(source).map_err(|e| format!("{}: {e}", source.display()))? {
        let entry = entry.map_err(|e| e.to_string())?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if patterns.iter().any(|p| index_entry(&name, p)) {
            omitted.push(name);
        } else {
            retained.push(entry.path());
        }
    }
    create_archive(destination)?;
    let output = Command::new("cp")
        .args(["-a", "--reflink=auto", "--"])
        .args(retained)
        .arg(destination)
        .output()
        .map_err(|e| e.to_string())?;
    if !output.status.success() {
        return Err(format!(
            "copy of {} into {} failed: {}",
            source.display(),
            destination.display(),
            String::from_utf8_lossy(&output.stderr).trim(),
        ));
    }
    omitted.sort();
    Ok(omitted)
}

/// A point at which `bench restart` kills the daemon, read from its status.
#[derive(Debug, Clone, PartialEq)]
pub enum StopAt {
    Seconds(f64),
    Stored(f64),
    Messages(u64),
    Doing(String),
}

impl FromStr for StopAt {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        let (kind, value) = text
            .split_once(':')
            .ok_or_else(|| format!("{text:?} is not KIND:VALUE"))?;
        let number = |v: &str| v.parse::<f64>().ok().filter(|n| n.is_finite() && *n >= 0.0);
        match kind {
            "seconds" => number(value).map(StopAt::Seconds),
            "stored" => number(value).filter(|n| *n <= 1.0).map(StopAt::Stored),
            "messages" => value.parse().ok().map(StopAt::Messages),
            "doing" if !value.is_empty() => Some(StopAt::Doing(value.to_owned())),
            _ => None,
        }
        .ok_or_else(|| {
            format!("{text:?} is not seconds:N, stored:FRACTION, messages:N or doing:TEXT")
        })
    }
}

impl std::fmt::Display for StopAt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StopAt::Seconds(n) => write!(f, "seconds:{n}"),
            StopAt::Stored(n) => write!(f, "stored:{n}"),
            StopAt::Messages(n) => write!(f, "messages:{n}"),
            StopAt::Doing(t) => write!(f, "doing:{t}"),
        }
    }
}

impl StopAt {
    pub fn reached(&self, seconds: f64, status: &Value, input_bytes: u64) -> bool {
        match self {
            StopAt::Seconds(n) => seconds >= *n,
            StopAt::Stored(fraction) => status["store"]["stored_bytes"]
                .as_u64()
                .is_some_and(|b| input_bytes > 0 && b as f64 >= fraction * input_bytes as f64),
            StopAt::Messages(n) => status["counters"]["writer"]["messages"]
                .as_u64()
                .is_some_and(|m| m >= *n),
            StopAt::Doing(text) => status["threads"].as_array().is_some_and(|threads| {
                threads.iter().any(|thread| {
                    thread["doing"].as_array().is_some_and(|doing| {
                        doing.iter().any(|d| {
                            d["what"]
                                .as_str()
                                .is_some_and(|w| w.contains(text.as_str()))
                        })
                    })
                })
            }),
        }
    }
}

/// Whether the daemon has taken in everything: status's own `caught_up`.
pub fn caught_up(status: &Value) -> bool {
    status["caught_up"] == true
}

/// A run directory with its copy of the sample and its daemon's
/// environment.
pub struct Run {
    pub id: String,
    pub dir: PathBuf,
    pub out: PathBuf,
    pub home: PathBuf,
    /// The daemon's state home (`--state-home`, `XDG_STATE_HOME`).
    pub state: PathBuf,
    /// Where offered exports are read from: the run, or an in-place population.
    pub exports_root: PathBuf,
    pub archive: PathBuf,
    pub log: PathBuf,
    pub client: Client,
    pub(super) _runtime: tempfile::TempDir,
    pub limits: Limits,
    pub wrapper: Wrapper,
    pub segments: usize,
    _scratch: tempfile::TempDir,
    retained: Option<tempfile::TempDir>,
}

/// A job owns TMPDIR. Never fall back to writing live databases beside reports.
pub(super) fn scratch(id: &str) -> Result<tempfile::TempDir, String> {
    tempfile::Builder::new()
        .prefix(&format!("polylogue-{id}-"))
        .permissions(std::os::unix::fs::PermissionsExt::from_mode(0o700))
        .tempdir()
        .map_err(|e| format!("creating benchmark scratch: {e}"))
}

fn artifact_directory(out: &Path, id: &str) -> Result<tempfile::TempDir, String> {
    tempfile::Builder::new()
        .prefix(id)
        .rand_bytes(0)
        .permissions(std::os::unix::fs::PermissionsExt::from_mode(0o700))
        .tempdir_in(out)
        .map_err(|e| format!("creating {id}: {e}"))
}

fn reflink(source: &Path, destination: &Path) -> Result<(), String> {
    let output = Command::new("cp")
        .args(["-a", "--reflink=always"])
        .arg(source)
        .arg(destination)
        .output()
        .map_err(|e| e.to_string())?;
    if !output.status.success() {
        return Err(format!(
            "reflink copy of {} into {} failed (choose TMPDIR and retained output on the sample's filesystem): {}",
            source.display(),
            destination.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(())
}

/// Copy the index directory itself even when a split deployment links to it.
/// Each reader gets its own writable index and WAL.
pub fn copy_archive(
    source: &Path,
    destination: &Path,
    external_index: Option<(&Path, &str)>,
) -> Result<Option<tempfile::TempDir>, String> {
    fn copy(source: &Path, destination: &Path) -> Result<(), String> {
        let result = Command::new("cp")
            .args(["-a", "--reflink=auto", "--"])
            .arg(source)
            .arg(destination)
            .output()
            .map_err(|e| e.to_string())?;
        if !result.status.success() {
            return Err(format!(
                "copying {}: {}",
                source.display(),
                String::from_utf8_lossy(&result.stderr)
            ));
        }
        Ok(())
    }
    if let Some((root, run)) = external_index {
        copy_without_index(source, destination, &["index".into()])?;
        let index = place_index(destination, root, run)?;
        copy(&source.join("index/."), index.path())?;
        return Ok(Some(index));
    }
    create_archive(destination)?;
    copy(&source.join("."), destination)?;
    let index = destination.join("index");
    if index.is_symlink() {
        fs::remove_file(&index).map_err(|e| e.to_string())?;
        copy(
            &source
                .join("index")
                .canonicalize()
                .map_err(|e| e.to_string())?,
            &index,
        )?;
    }
    Ok(None)
}

/// Clones an archive with its index by reflink, following an index
/// directory the archive links to, and refuses rather than copying when
/// the filesystem cannot clone (or the destination is on another one): a
/// full-size archive is too large to copy for each run.
pub fn clone_archive(source: &Path, destination: &Path) -> Result<(), String> {
    fn clone(source: &Path, destination: &Path) -> Result<(), String> {
        let output = Command::new("cp")
            .args(["-a", "--reflink=always", "--"])
            .arg(source)
            .arg(destination)
            .output()
            .map_err(|e| e.to_string())?;
        if !output.status.success() {
            return Err(format!(
                "cloning {} into {} failed; a base is cloned, never copied, so it and the run directory must share a filesystem that clones files (btrfs, XFS): {}",
                source.display(),
                destination.display(),
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
        Ok(())
    }
    if !source.join("index").exists() {
        return Err(format!(
            "{} holds no index; a base is a settled archive with its index",
            source.display()
        ));
    }
    fs::create_dir(destination).map_err(|e| format!("{}: {e}", destination.display()))?;
    // A clone needs both files' copy-on-write attribute to agree, and new
    // files take theirs from the directory.
    if no_cow_flag(source) == Some(true) {
        database_directory(destination);
    }
    clone(&source.join("."), destination)?;
    let index = destination.join("index");
    if index.is_symlink() {
        fs::remove_file(&index).map_err(|e| e.to_string())?;
        let linked = source
            .join("index")
            .canonicalize()
            .map_err(|e| e.to_string())?;
        clone(&linked, &index)?;
    }
    Ok(())
}

pub(super) fn place_index(
    archive: &Path,
    root: &Path,
    run: &str,
) -> Result<tempfile::TempDir, String> {
    let root = root
        .canonicalize()
        .map_err(|e| format!("{}: {e}", root.display()))?;
    let index = tempfile::Builder::new()
        .prefix(run)
        .tempdir_in(root)
        .map_err(|e| e.to_string())?;
    database_directory(index.path());
    if !archive.exists() {
        create_archive(archive)?;
    }
    std::os::unix::fs::symlink(index.path(), archive.join("index")).map_err(|e| e.to_string())?;
    Ok(index)
}

impl Run {
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        workload: &str,
        sample: Option<&Sample>,
        in_place: bool,
        keep: bool,
        out: &Path,
        binary: &Path,
        limits: Limits,
        wrapper: Wrapper,
    ) -> Result<Run, String> {
        let id = super::run_id(workload);
        let out = std::path::absolute(out).map_err(|e| e.to_string())?;
        let scratch = scratch(&id)?;
        let dir = scratch.path().to_owned();
        fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
        fs::set_permissions(&out, std::os::unix::fs::PermissionsExt::from_mode(0o700))
            .map_err(|e| format!("{}: {e}", out.display()))?;
        // A kept base records the paths and inodes of its inputs. Give them
        // their final names from the start, even across Btrfs subvolumes.
        let retained = keep.then(|| artifact_directory(&out, &id)).transpose()?;
        let inputs = retained.as_ref().map_or(dir.as_path(), |d| d.path());
        let source_home = sample.map(|sample| sample.dir.join("home"));
        let (home, state) = match (in_place, source_home) {
            (true, Some(source_home)) => {
                // The population's own home: read where it lies, never
                // written. A user unit cannot make it read-only for the
                // daemon (its mount namespace hides callers' processes,
                // which the daemon inspects), so it must already be.
                let home = source_home
                    .canonicalize()
                    .map_err(|e| format!("{}: {e}", source_home.display()))?;
                let probe = home.join(".polylogue-bench-write-probe");
                match fs::File::create_new(&probe) {
                    Ok(file) => {
                        drop(file);
                        fs::remove_file(&probe).map_err(|e| {
                            format!("removing write probe {}: {e}", probe.display())
                        })?;
                        return Err(format!(
                            "{} is writable; a population run reads a read-only home (a read-only bind mount)",
                            home.display()
                        ));
                    }
                    Err(e)
                        if matches!(
                            e.kind(),
                            std::io::ErrorKind::ReadOnlyFilesystem
                                | std::io::ErrorKind::PermissionDenied
                        ) => {}
                    Err(e) => {
                        return Err(format!("probing {} for write access: {e}", home.display()));
                    }
                }
                (home, dir.join("state"))
            }
            (_, source_home) => {
                let home = inputs.join("home");
                if let Some(source_home) = source_home.filter(|path| path.is_dir()) {
                    reflink(&source_home, &home)?;
                } else {
                    fs::create_dir_all(&home).map_err(|e| e.to_string())?;
                }
                let state = home.join(".local/state");
                (home, state)
            }
        };
        if let Some(sample) = sample.filter(|_| !in_place) {
            for rel in &sample.exports {
                let destination = inputs.join(rel);
                fs::create_dir_all(destination.parent().expect("an export has a directory"))
                    .map_err(|e| e.to_string())?;
                reflink(&sample.dir.join(rel), &destination)?;
            }
        }
        let exports_root = match sample {
            Some(sample) if in_place => sample.dir.clone(),
            _ => inputs.to_owned(),
        };
        let archive = dir.join("archive");
        let mut environment = daemon::environment(&dir, &home, &state)?;
        let runtime = daemon::short_runtime(&mut environment)?;
        Ok(Run {
            log: dir.join("daemon.log"),
            client: Client {
                binary: std::path::absolute(binary).map_err(|e| e.to_string())?,
                archive: archive.clone(),
                environment,
            },
            _runtime: runtime,
            id,
            dir,
            out,
            home,
            state,
            exports_root,
            archive,
            limits,
            wrapper,
            segments: 0,
            _scratch: scratch,
            retained,
        })
    }

    /// Runs the daemon on `home` where it lies instead of the run's own
    /// copy, with its state inside it: the home of a base, whose archive
    /// names its inputs by their paths there. The run never removes it.
    pub fn use_home(&mut self, home: &Path) -> Result<(), String> {
        let home = home
            .canonicalize()
            .map_err(|e| format!("{}: {e}", home.display()))?;
        let state = home.join(".local/state");
        let mut environment = daemon::environment(&self.dir, &home, &state)?;
        self._runtime = daemon::short_runtime(&mut environment)?;
        self.client.environment = environment;
        self.home = home;
        self.state = state;
        Ok(())
    }

    /// Starts the next daemon of the run.
    pub fn launch(&mut self, extra: &[&str]) -> Result<Unit, String> {
        let mut program = self.wrapper.prefix(&self.dir, self.segments);
        program.push(self.client.binary.clone().into_os_string());
        program.push("--archive".into());
        program.push(self.archive.clone().into_os_string());
        // An explicit archive otherwise gets its own empty state directory,
        // separate from the hook and browser spools in the copied home.
        program.push("--state-home".into());
        program.push(self.state.clone().into_os_string());
        program.push("daemon".into());
        program.extend(extra.iter().map(OsString::from));
        let name = format!("polylogue-bench-{}-{}.service", self.id, self.segments);
        self.segments += 1;
        Unit::start(
            &name,
            &program,
            &self.client.environment,
            &self.limits,
            &self.log,
            &self.dir,
        )
    }

    /// Polls status until the daemon answers; its status and when it first
    /// answered, from `started`.
    pub fn wait_ready(
        &self,
        unit: &Unit,
        started: Instant,
        limit: Duration,
    ) -> Result<(Value, f64), String> {
        let began = Instant::now();
        let mut last = None;
        while began.elapsed() < limit {
            let reply = self
                .client
                .request(&["status", "--details", "--deadline", "2000"]);
            if matches!(reply.code, Some(0 | 5))
                && let Some(status) = reply
                    .value
                    .as_ref()
                    .and_then(|v| v.get("value"))
                    .filter(|s| s["pid"].is_u64())
            {
                return Ok((status.clone(), started.elapsed().as_secs_f64()));
            }
            last = Some(reply);
            if !unit.running() {
                return Err(format!(
                    "the daemon exited at startup during run {}",
                    self.id
                ));
            }
            thread::sleep(Duration::from_millis(100));
        }
        let last = last.map_or_else(String::new, |reply| {
            let value = reply.value.map(|v| v.to_string()).unwrap_or_default();
            format!(
                "; the last reply exited {:?} after {:.1} s: {} {}",
                reply.code,
                reply.seconds,
                value.chars().take(600).collect::<String>(),
                reply.error
            )
        });
        Err(format!(
            "the daemon did not answer status within {limit:?}{last}"
        ))
    }

    pub fn retained_path(&self) -> Option<&Path> {
        self.retained.as_ref().map(|d| d.path())
    }

    fn record_resources(&self) -> bool {
        self.limits.inherited
            || matches!(
                self.wrapper,
                Wrapper::PerfRecord { .. } | Wrapper::Heaptrack | Wrapper::Samply
            )
    }

    /// Publish only requested artifacts, after the daemon and profiler stop.
    pub fn finish(self, external_index: Option<tempfile::TempDir>) -> Result<(), String> {
        let resources = self.record_resources();
        let keep_archive = self.retained.is_some();
        let mut artifacts = self.retained;
        for entry in fs::read_dir(&self.dir).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            let name = entry.file_name();
            let text = name.to_string_lossy();
            if text == "writer.json"
                || (resources && text == "resources.jsonl")
                || text.starts_with("perf.data-")
                || text.starts_with("heaptrack.data-")
                || text.starts_with("profile.json.gz-")
            {
                let target = match artifacts.as_ref() {
                    Some(dir) => dir,
                    None => artifacts.insert(artifact_directory(&self.out, &self.id)?),
                };
                fs::copy(entry.path(), target.path().join(&name))
                    .map_err(|e| format!("saving {text}: {e}"))?;
            }
        }
        if let Some(retained) = artifacts {
            // An in-place archive already belongs to its caller. Moving
            // keeps a separate index symlink and each file's copy-on-write
            // flag; Btrfs refuses to clone between files that differ in it.
            if keep_archive && self.archive == self.dir.join("archive") {
                let destination = retained.path().join("archive");
                fs::rename(&self.archive, &destination).map_err(|e| {
                    format!(
                        "keeping {} as {}: {e} (choose TMPDIR and --out on one filesystem)",
                        self.archive.display(),
                        destination.display()
                    )
                })?;
            }
            if keep_archive && let Some(index) = external_index {
                drop(index.keep());
            }
            drop(retained.keep());
        }
        Ok(())
    }

    pub fn conditions(&self, extra: Value) -> Value {
        let mut conditions = json!({
            "memory_max": self.limits.memory_max, "cpus": self.limits.cpus,
            "priority": self.limits.priority.to_json(), "wrapper": self.wrapper.name(),
            "no_cow_flag": {
                "archive": no_cow_flag(&self.archive.join("archive/queries.db")),
                "index": no_cow_flag(&self.archive.join("index/index.db")),
            },
        });
        if let (Some(base), Some(extra)) = (conditions.as_object_mut(), extra.as_object()) {
            base.extend(extra.clone());
        }
        conditions
    }
}

fn pid_of(status: &Value) -> Option<u32> {
    status["pid"].as_u64().map(|p| p as u32)
}

/// The numbers in a status object, one level of nesting flattened with a
/// dot (`archive_write.blob_append_seconds`).
pub fn product_counters(object: &Value) -> Vec<(String, f64)> {
    let mut counters = Vec::new();
    for (name, value) in object.as_object().into_iter().flatten() {
        // An append run subtracts these counters at its two boundaries.
        if name == "max_parse_wait_ms" {
            continue;
        }
        match value {
            Value::Number(n) => counters.extend(n.as_f64().map(|v| (name.clone(), v))),
            Value::Object(inner) => counters.extend(
                inner
                    .iter()
                    .filter_map(|(k, v)| Some((format!("{name}.{k}"), v.as_f64()?))),
            ),
            _ => {}
        }
    }
    counters.sort_by(|a, b| a.0.cmp(&b.0));
    counters
}

/// The size of each top-level entry of `dir`.
pub fn entry_sizes(dir: &Path) -> BTreeMap<String, u64> {
    let Ok(entries) = fs::read_dir(dir) else {
        return BTreeMap::new();
    };
    entries
        .filter_map(Result::ok)
        .map(|entry| {
            let size = match entry.file_type() {
                Ok(kind)
                    if kind.is_dir() || (entry.file_name() == "index" && entry.path().is_dir()) =>
                {
                    dir_size(&entry.path())
                }
                _ => entry.metadata().map_or(0, |m| m.len()),
            };
            (entry.file_name().to_string_lossy().into_owned(), size)
        })
        .collect()
}

/// Total size of the files under `dir`.
pub fn dir_size(dir: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    entries
        .filter_map(Result::ok)
        .map(|entry| match entry.file_type() {
            Ok(kind) if kind.is_dir() => dir_size(&entry.path()),
            Ok(_) => entry.metadata().map_or(0, |m| m.len()),
            Err(_) => 0,
        })
        .sum()
}

/// Checks what the import stored. Accepted inputs that are still being
/// parsed are covered by the later convergence polls.
pub fn import_incomplete(code: Option<i32>, reply: &Value) -> bool {
    let report = &reply["value"];
    !matches!(code, Some(0 | 5))
        || !report.is_object()
        || [
            &report["refused"],
            &report["work"]["errors"],
            &report["readable"]["failed"],
        ]
        .iter()
        .any(|field| field.as_array().is_some_and(|items| !items.is_empty()))
        || report["record_outcomes"]
            .as_array()
            .is_some_and(|outcomes| {
                outcomes
                    .iter()
                    .any(|item| item["unreadable"].as_u64().is_some_and(|n| n > 0))
            })
}

/// Offers each export in turn, again after a failure (the daemon may be
/// restarting), until it returns or the run stops.
fn import_all(
    client: Client,
    exports: Vec<(String, PathBuf, Option<String>)>,
    started: Instant,
    stop: Arc<AtomicBool>,
    log: Arc<Mutex<Vec<Value>>>,
    done: Arc<Mutex<Option<f64>>>,
) {
    for (rel, path, origin) in exports {
        let offered = started.elapsed().as_secs_f64();
        // Offered again only when no reply came (the daemon restarting);
        // a reply of any outcome ends the export's turn.
        let mut attempts = Vec::new();
        let reply = loop {
            let mut args = vec![
                OsString::from("import"),
                path.clone().into_os_string(),
                "--deadline".into(),
                "none".into(),
            ];
            if let Some(origin) = &origin {
                args.extend(["--origin".into(), origin.into()]);
            }
            let reply = client.request(&args);
            attempts.push(json!({"exit_code": reply.code, "seconds": reply.seconds,
                                 "answered": reply.value.is_some(), "stderr": reply.error}));
            if reply.value.is_some() || stop.load(Ordering::Relaxed) || attempts.len() >= 30 {
                break reply;
            }
            thread::sleep(Duration::from_secs(2));
        };
        let answer = reply.value.as_ref().unwrap_or(&Value::Null);
        let report = &answer["value"];
        log.lock().expect("import log").push(json!({
            "export": rel, "offered_seconds": offered,
            "returned_seconds": started.elapsed().as_secs_f64(),
            "exit_code": reply.code, "outcome": answer["outcome"],
            "attempts": attempts,
            "sessions": report["packages"].as_array().into_iter().flatten()
                .filter_map(|p| p["sessions"].as_u64()).sum::<u64>(),
            "refused": report["refused"].as_array().map(Vec::len),
            "incomplete": import_incomplete(reply.code, answer),
            "error": answer["error"],
            "missing": answer["missing"],
        }));
        if stop.load(Ordering::Relaxed) {
            return;
        }
    }
    *done.lock().expect("import end") = Some(started.elapsed().as_secs_f64());
}

/// Marks the chains of an index copy (of `origins`' input formats, or every
/// chain) as parsed by another parser, the state a new parser version opens
/// to: the parser version `dev reparse` leaves (empty), written before the
/// daemon opens the copy so that its first catch-up sweep finds them all.
/// Returns how many chains.
pub fn mark_parsed_by_another_parser(index: &Path, origins: &[String]) -> Result<u64, String> {
    let only = if origins.is_empty() {
        String::new()
    } else {
        // Names are checked by `origin_name`: no quote can occur.
        let names: Vec<String> = origins.iter().map(|o| format!("'{o}'")).collect();
        format!(
            " WHERE input_pk IN (SELECT pk FROM input_key WHERE origin IN ({}))",
            names.join(",")
        )
    };
    let output = Command::new("sqlite3")
        .arg(index)
        .arg(format!(
            "UPDATE parse_state SET parser_version = ''{only}; SELECT changes();"
        ))
        .output()
        .map_err(|e| format!("sqlite3: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "marking the chains of {} as parsed by another parser: {}",
            index.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    String::from_utf8_lossy(&output.stdout)
        .trim()
        .parse()
        .map_err(|e| format!("sqlite3 counted no changed chains: {e}"))
}

/// A word worth searching for in a title: its longest alphabetic run of
/// five letters or more.
pub fn search_word(title: &str) -> Option<String> {
    title
        .split(|c: char| !c.is_alphabetic())
        .filter(|w| w.chars().count() >= 5)
        .max_by_key(|w| w.chars().count())
        .map(str::to_lowercase)
}

pub(super) struct ReadTiming {
    class: &'static str,
    seconds: f64,
    failure: Option<Value>,
}

impl ReadTiming {
    pub(super) fn from_reply(class: &'static str, reply: daemon::Reply) -> Self {
        let failure = (!reply.answered()).then(|| {
            json!({
                "exit_code": reply.code,
                "error": reply.value.as_ref().and_then(|v| v.get("error")),
                "notes": reply.value.as_ref().and_then(|v| v.get("notes")),
                "stderr": reply.error,
            })
        });
        Self {
            class,
            seconds: reply.seconds,
            failure,
        }
    }
}

/// Reads at a fixed rate: a listing, a read of its first session, a search
/// for a title word (or "test" without one), in turn.
pub(super) fn read_load(client: Client, per_minute: u32, until: Receiver<()>) -> Vec<ReadTiming> {
    let mut timings = Vec::new();
    let interval = Duration::from_secs_f64(60.0 / f64::from(per_minute));
    let mut session: Option<(String, Option<String>)> = None;
    let mut delay = Duration::ZERO;
    while let Err(RecvTimeoutError::Timeout) = until.recv_timeout(delay) {
        let began = Instant::now();
        let (class, reply) = match (timings.len() % 3, &session) {
            (1, Some((id, _))) => (
                "read",
                client.request(&[format!("session:{id}").as_str(), "read", "--budget", "4000"]),
            ),
            (2, _) => {
                let word = session
                    .as_ref()
                    .and_then(|(_, word)| word.as_deref())
                    .unwrap_or("test");
                (
                    "search",
                    client.request(&[
                        format!("messages where \"{word}\"").as_str(),
                        "--page-size",
                        "5",
                    ]),
                )
            }
            _ => {
                let reply = client.request(&["sessions", "--page-size", "20"]);
                if let Some(row) = reply
                    .value
                    .as_ref()
                    .and_then(daemon::rows)
                    .and_then(|rows| rows.first())
                    && let Some(id) = row["id"].as_str()
                {
                    session = Some((id.to_owned(), row["title"].as_str().and_then(search_word)));
                }
                ("list", reply)
            }
        };
        timings.push(ReadTiming::from_reply(class, reply));
        delay = interval.saturating_sub(began.elapsed());
    }
    timings
}

/// Read latency figures by class: p50, p95 and largest.
pub(super) fn read_figures(figures: &mut Figures, timings: &[ReadTiming]) -> Value {
    let mut by_class: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    let mut failed: BTreeMap<&str, usize> = BTreeMap::new();
    let mut failures = Vec::new();
    for (turn, timing) in timings.iter().enumerate() {
        if let Some(reason) = &timing.failure {
            *failed.entry(timing.class).or_default() += 1;
            failures.push(json!({
                "probe": turn + 1, "class": timing.class, "seconds": timing.seconds, "reason": reason
            }));
        } else {
            by_class
                .entry(timing.class)
                .or_default()
                .push(timing.seconds);
        }
    }
    for (class, values) in &by_class {
        let (p50, p95, max) = results::percentiles(values).expect("a class has values");
        figures.time(format!("read.{class}.p50_seconds"), Some(p50));
        figures.time(format!("read.{class}.p95_seconds"), Some(p95));
        figures.time(format!("read.{class}.max_seconds"), Some(max));
    }
    json!({"answered": by_class.iter().map(|(k, v)| (k.to_string(), v.len())).collect::<BTreeMap<_, _>>(),
           "failed": failed, "failures": failures})
}

/// Where the daemon's time went and what it held, from its own counters in
/// the last status: seconds per pipeline stage, CPU seconds per kind of
/// thread (the index writer is `writer`, the parse workers `parse`), and
/// the process's CPU and memory.
pub fn counter_figures(figures: &mut Figures, status: &Value) {
    let (stages, threads) = unit::process_timings(status);
    for (stage, seconds) in stages {
        figures.time(format!("stage.{stage}_seconds"), Some(seconds));
    }
    for (thread, seconds) in threads {
        figures.work(format!("thread.{thread}_cpu_seconds"), Some(seconds));
    }
    figures.work(
        "process.cpu_seconds",
        status["counters"]["cpu_seconds"].as_f64(),
    );
    let memory = &status["memory"]["process"];
    for name in [
        "anonymous_bytes",
        "file_bytes",
        "swap_bytes",
        "peak_resident_bytes",
    ] {
        figures.work(format!("process.{name}"), memory[name].as_f64());
    }
}

fn store_number(status: &Value, field: &str) -> Option<u64> {
    status["store"][field].as_u64()
}

fn stored_work(status: &Value) -> Option<(u64, u64)> {
    Some((
        store_number(status, "stored_bytes")?,
        store_number(status, "messages")?,
    ))
}

fn covers(observed: (u64, u64), previous: (u64, u64)) -> bool {
    observed.0 >= previous.0 && observed.1 >= previous.1
}

pub fn first_answer_kept_work(before: &Value, after: &Value) -> Option<bool> {
    Some(covers(stored_work(after)?, stored_work(before)?))
}

struct Regain {
    index: usize,
    previous: Option<(u64, u64)>,
    launched: f64,
}

impl Regain {
    fn observe(&self, receipt: &mut Value, status: &Value, seconds: f64, unit: &Unit) -> bool {
        let Some(work) = stored_work(status) else {
            return false;
        };
        let elapsed = seconds - self.launched;
        if receipt["first_measured_after_restart"].is_null() {
            receipt["first_measured_after_restart"] = json!({
                "seconds_after_restart": elapsed,
                "stored_bytes": work.0,
                "messages": work.1,
                "sessions": store_number(status, "sessions"),
            });
        }
        let Some(previous) = self.previous else {
            return true;
        };
        if !covers(work, previous) {
            return false;
        }
        let spent = unit.accounting();
        receipt["back_where_it_was_seconds"] = json!(elapsed);
        receipt["spent_getting_back"] = json!({
            "cpu_seconds": spent.cpu_seconds, "read_bytes": spent.read_bytes,
            "written_bytes": spent.written_bytes,
        });
        true
    }
}

pub fn run(
    args: &ColdArgs,
    stops: &[StopAt],
    start: Start<'_>,
    binary: &Path,
    wrapper: Wrapper,
    out: Option<&Path>,
) -> Result<PathBuf, String> {
    if args.stored {
        if stops.iter().any(|stop| matches!(stop, StopAt::Stored(_))) {
            return Err(
                "stored:FRACTION needs a sample being captured, not an existing archive".into(),
            );
        }
        let archive = match start {
            Start::StoredRecord(from) => &from.archive,
            Start::ParsedAgain(from) => &from.archive,
            Start::Sample => return Err("--stored needs reindex or reparse".into()),
        };
        if *archive != args.sample {
            return Err(
                "--stored requires --sample and --archive to name the same directory".into(),
            );
        }
    }
    let timeout = Duration::from_secs(args.timeout_seconds);
    let sample = if args.stored {
        Sample::stored(&args.sample)?
    } else if args.population {
        Sample::population(&args.sample)?
    } else {
        Sample::load(&args.sample)?
    };
    let out = out
        .map(Path::to_owned)
        .or_else(|| args.out.clone())
        .unwrap_or_else(|| args.sample.join("runs"));
    let limits = Limits {
        inherited: args.within_unit,
        memory_max: args.memory_max.clone(),
        cpus: args.cpus.clone(),
        priority: args.priority.clone(),
    };
    let workload = match (start, stops.is_empty()) {
        (Start::StoredRecord(_), _) => "reindex",
        (Start::ParsedAgain(_), _) => "reparse",
        (Start::Sample, true) => "cold",
        (Start::Sample, false) => "restart",
    };
    let from_sample = matches!(start, Start::Sample);
    let capture_sample = from_sample.then_some(&sample);
    let mut run = Run::prepare(
        workload,
        capture_sample,
        args.population,
        args.keep_archive,
        &out,
        binary,
        limits,
        wrapper,
    )?;
    results::begin(&run.out, &run.id)?;
    // A reindex and a reparse start from stored originals alone, including
    // stored exports. A reparse keeps the index they were parsed into.
    let reparse = match start {
        Start::ParsedAgain(from) => Some(json!({
            "mode": if from.upgrade { "release_upgrade" } else { "forced_version_change" },
            "origins": from.origins,
        })),
        _ => None,
    };
    let mut removed_index = Vec::new();
    let mut reparsed_chains = None;
    let in_place = match start {
        Start::Sample => None,
        Start::StoredRecord(from) => from.in_place.then_some(&from.archive),
        Start::ParsedAgain(from) => from.in_place.then_some(&from.archive),
    };
    if let Some(home) = in_place {
        if args.index_root.is_some() {
            return Err("--in-place runs on the home's own index; drop --index-root".into());
        }
        run.archive = home
            .canonicalize()
            .map_err(|e| format!("{}: {e}", home.display()))?;
        // The client names the daemon's socket by its archive.
        run.client.archive = run.archive.clone();
    }
    let external_index = match start {
        Start::Sample => None,
        Start::StoredRecord(from) if from.in_place => {
            let index: Vec<_> = fs::read_dir(&run.archive)
                .map_err(|e| format!("{}: {e}", run.archive.display()))?
                .filter_map(|entry| entry.ok())
                .map(|entry| entry.file_name().to_string_lossy().into_owned())
                .filter(|name| from.index.iter().any(|p| index_entry(name, p)))
                .collect();
            if !index.is_empty() {
                return Err(format!(
                    "{} already holds index entries {index:?}; a reindex in place starts without one",
                    run.archive.display()
                ));
            }
            None
        }
        Start::StoredRecord(from) => {
            removed_index = copy_without_index(&from.archive, &run.archive, &from.index)?;
            None
        }
        Start::ParsedAgain(from) if from.in_place => {
            if !run.archive.join("index").exists() {
                return Err(format!(
                    "{} holds no index to parse again",
                    run.archive.display()
                ));
            }
            if !from.upgrade {
                reparsed_chains = Some(mark_parsed_by_another_parser(
                    &run.archive.join("index/index.db"),
                    &from.origins,
                )?);
            }
            None
        }
        Start::ParsedAgain(from) => {
            if !from.archive.join("index").exists() {
                return Err(format!(
                    "{} holds no index to parse again; keep one with `bench reindex --keep-archive`",
                    from.archive.display()
                ));
            }
            let index = copy_archive(
                &from.archive,
                &run.archive,
                args.index_root
                    .as_deref()
                    .map(|root| (root, run.id.as_str())),
            )?;
            if !from.upgrade {
                reparsed_chains = Some(mark_parsed_by_another_parser(
                    &run.archive.join("index/index.db"),
                    &from.origins,
                )?);
            }
            index
        }
    };
    let daemon_args: &[&str] = if from_sample { &[] } else { &["--no-sources"] };
    let external_index = match (external_index, &args.index_root, start) {
        (Some(index), _, _) => Some(index),
        (None, Some(root), Start::Sample | Start::StoredRecord(_)) => {
            Some(place_index(&run.archive, root, &run.id)?)
        }
        (None, _, _) => None,
    };
    let exports: Vec<String> = if from_sample {
        sample.exports.clone()
    } else {
        Vec::new()
    };
    let binary_json = results::binary(&run.client.binary, true)?;
    let load = devkit::bench::LoadMonitor::start()?;
    let (host_before, host_pressure_before) = (unit::Host::now(), unit::Pressure::host());
    let mut unit_pressure = unit::Pressure::default();
    let started = Instant::now();
    if args.writer_profile {
        run.client.environment.push((
            "POLYLOGUE_WRITER_PROFILE".into(),
            run.dir.join("writer.json").into_os_string(),
        ));
    }
    let mut unit = run.launch(daemon_args)?;
    run.client
        .environment
        .retain(|(key, _)| key != "POLYLOGUE_WRITER_PROFILE");
    let (first, first_status_seconds) = run.wait_ready(
        &unit,
        started,
        timeout
            .saturating_sub(started.elapsed())
            .min(Duration::from_secs(600)),
    )?;
    let mut pid = pid_of(&first);
    let affinity = pid
        .and_then(|pid| fs::read_to_string(format!("/proc/{pid}/status")).ok())
        .and_then(|status| {
            status.lines().find_map(|line| {
                line.strip_prefix("Cpus_allowed_list:")
                    .map(|list| list.trim().to_owned())
            })
        });
    let stop = Arc::new(AtomicBool::new(false));
    let imports = Arc::new(Mutex::new(Vec::new()));
    let imports_done = Arc::new(Mutex::new(exports.is_empty().then_some(0.0)));
    let importer = (!exports.is_empty()).then(|| {
        let exports = exports
            .iter()
            .map(|rel| {
                (
                    rel.clone(),
                    run.exports_root.join(rel),
                    sample.export_origins.get(rel).cloned(),
                )
            })
            .collect();
        let (client, stop, imports, done) = (
            run.client.clone(),
            stop.clone(),
            imports.clone(),
            imports_done.clone(),
        );
        thread::spawn(move || import_all(client, exports, started, stop, imports, done))
    });
    let (finish_reads, until) = mpsc::channel();
    let reader = (args.reads_per_minute > 0).then(|| {
        let client = run.client.clone();
        let per_minute = args.reads_per_minute;
        thread::spawn(move || read_load(client, per_minute, until))
    });
    let mut progress =
        fs::File::create(run.dir.join("progress.jsonl")).map_err(|e| e.to_string())?;
    let mut observations: Vec<Observation> = Vec::new();
    let mut accounting = Accounting::default();
    let mut pending: VecDeque<StopAt> = stops.iter().cloned().collect();
    let mut restarts: Vec<Value> = Vec::new();
    let mut regain: Option<Regain> = None;
    let mut probes = 0u64;
    // Memory limit events of the daemons that ended, and of the running one.
    let (mut memory_ended, mut memory_now) = (MemoryEvents::default(), MemoryEvents::default());
    let poll = Duration::from_secs(args.poll_seconds);
    let mut missed = 0;
    let mut failure = None;
    let mut outcome = loop {
        let remaining = timeout.saturating_sub(started.elapsed());
        if remaining.is_zero() {
            break "timeout";
        }
        let poll = poll.min(remaining);
        let imported = imports_done.lock().expect("import end").is_some();
        let status = if imported && pending.is_empty() {
            // Answers as soon as the daemon has caught up after the last
            // poll's changes, so the end is not rounded up to a poll.
            let after = observations
                .last()
                .and_then(|o| o.status.as_ref())
                .and_then(|status| status["changes"].as_u64());
            match run.client.wait_status(poll, after) {
                Ok(status) => Some(status),
                Err(error) => {
                    eprintln!("status request failed: {error}");
                    failure.get_or_insert(error);
                    None
                }
            }
        } else {
            thread::sleep(poll);
            run.client.status()
        };
        let seconds = started.elapsed().as_secs_f64();
        let activity = run.client.origin_activity().unwrap_or_default();
        probes += 2;
        let observation = Observation {
            archive_files: entry_sizes(&run.archive),
            seconds,
            status,
            origins: activity.counts,
            newest: activity.newest,
        };
        writeln!(progress, "{}", observation.to_json()).map_err(|e| e.to_string())?;
        if let Some(events) = unit.memory_events() {
            memory_now = events;
        }
        let status = observation.status.clone().unwrap_or(Value::Null);
        observations.push(observation);
        if started.elapsed() >= timeout {
            break "timeout";
        }
        if !unit.running() {
            break "daemon_exited";
        }
        if !status["caught_up"].is_boolean() {
            missed += 1;
            if missed == 3 {
                break "missing_status";
            }
            continue;
        }
        missed = 0;
        failure = None;
        eprintln!(
            "status {seconds:.1}s messages={} search={} summaries={}",
            status["store"]["messages"],
            status["store"]["search_pending"],
            status["store"]["summaries_pending"]
        );
        if run.record_resources()
            && let Err(error) =
                super::profile::profile_process(&status, &run.dir, seconds, run.segments - 1)
        {
            failure = Some(error);
            break "aborted";
        }
        if args
            .window_seconds
            .is_some_and(|limit| seconds >= limit as f64)
            && imported
            && pending.is_empty()
            && !caught_up(&status)
        {
            break "window";
        }
        if let Some(back) = &regain
            && back.observe(&mut restarts[back.index], &status, seconds, &unit)
        {
            regain = None;
        }
        if let Some(at) = pending.pop_front_if(|at| at.reached(seconds, &status, sample.bytes)) {
            memory_now = unit.memory_events().unwrap_or(memory_now);
            if let Some(pid) = pid {
                daemon::signal(pid, libc::SIGKILL);
            }
            unit.wait_exited(Duration::from_secs(60));
            memory_ended = memory_ended + memory_now;
            memory_now = MemoryEvents::default();
            unit_pressure = unit_pressure + unit.pressure().unwrap_or_default();
            accounting = accounting + unit.finish(None, Duration::from_secs(5));
            let launched = started.elapsed().as_secs_f64();
            unit = run.launch(daemon_args)?;
            let (after, ready) = run.wait_ready(
                &unit,
                started,
                timeout
                    .saturating_sub(started.elapsed())
                    .min(Duration::from_secs(600)),
            )?;
            pid = pid_of(&after);
            let mut restart = json!({
                "at": at.to_string(), "killed_seconds": seconds,
                "before": {"stored_bytes": store_number(&status, "stored_bytes"),
                           "messages": store_number(&status, "messages"),
                           "sessions": store_number(&status, "sessions")},
                "after_restart": {"stored_bytes": store_number(&after, "stored_bytes"),
                                  "messages": store_number(&after, "messages"),
                                  "sessions": store_number(&after, "sessions")},
                "answered_seconds_after_restart": ready - launched,
                "committed_work_kept": first_answer_kept_work(&status, &after),
                "first_measured_after_restart": null,
            });
            let recovery = Regain {
                index: restarts.len(),
                previous: stored_work(&status),
                launched,
            };
            regain = (!recovery.observe(&mut restart, &after, ready, &unit)).then_some(recovery);
            restarts.push(restart);
            continue;
        }
        if imported && pending.is_empty() && caught_up(&status) {
            break "completed";
        }
    };
    let end_seconds = started.elapsed().as_secs_f64();
    let mut idle = None;
    if outcome == "completed" && args.idle_seconds > 0 {
        idle = unit.left_alone(Duration::from_secs(args.idle_seconds));
        if idle.is_none() {
            outcome = "daemon_exited";
        }
    }
    stop.store(true, Ordering::Relaxed);
    // Close the measurement window before requesting shutdown. Finish any
    // probe already in flight on the serving daemon and keep its result.
    drop(finish_reads);
    let timings = reader.map(thread::JoinHandle::join).transpose();
    let last_launch = unit.log_start;
    let log_mark = unit::log_length(&run.log);
    unit_pressure = unit_pressure + unit.pressure().unwrap_or_default();
    memory_now = unit.memory_events().unwrap_or(memory_now);
    accounting = accounting
        + unit.finish(
            pid,
            Duration::from_secs(if outcome == "completed" { 600 } else { 5 }),
        );
    let memory_events = memory_ended + memory_now;
    // What else ran over the run, from the host's totals less the unit's.
    let (host_after, host_pressure_after) = (unit::Host::now(), unit::Pressure::host());
    let accounted_seconds = started.elapsed().as_secs_f64();
    // An inherited unit includes the driver and clients. Their share
    // cannot be subtracted using the child process's counters alone.
    let others =
        (!args.within_unit).then(|| host_after.others(host_before, accounting, accounted_seconds));
    let quiet = others.as_ref().map(unit::quiet);
    if let Some(worker) = importer {
        worker
            .join()
            .map_err(|panic| format!("import worker panicked: {panic:?}"))?;
    }
    let timings = timings
        .map_err(|panic| format!("read load panicked: {panic:?}"))?
        .unwrap_or_default();
    let load = load.finish()?;
    let imports_done = *imports_done.lock().expect("import end");
    let imports = imports.lock().expect("import log").clone();
    let last_status = observations
        .iter()
        .rev()
        .find_map(|o| o.status.clone())
        .unwrap_or(Value::Null);
    let gaps = capture_sample
        .map(|s| s.source_gaps(&last_status))
        .unwrap_or_default();
    let settled = outcome == "completed";
    let verdict = measurement::Verdict::judge(
        outcome,
        failure,
        &imports,
        gaps,
        &last_status,
        args.expected_messages,
    );
    let log = fs::read(&run.log).unwrap_or_default();
    let since = |mark: u64| String::from_utf8_lossy(log.get(mark as usize..).unwrap_or_default());
    let last_process = since(last_launch);
    let measurement::Measurement {
        mut figures,
        input_bytes,
        reads,
        time_left,
        accepted_inputs_settled_seconds,
    } = measurement::Trace {
        observations: &observations,
        imports: &imports,
        imports_done,
        restarts: &restarts,
        timings: &timings,
        first_status_seconds,
        end_seconds,
        accounting,
        idle,
        memory_events,
        instructions: run.wrapper.instructions(&run.dir, run.segments),
        reparsed_chains,
    }
    .measure(
        &run.archive,
        capture_sample,
        &last_process,
        &last_status,
        &verdict,
    );
    let mut conditions = run.conditions(json!({
        "poll_seconds": args.poll_seconds, "reads_per_minute": args.reads_per_minute,
        "index_root": args.index_root,
        "in_place": in_place,
        "stops": stops.iter().map(ToString::to_string).collect::<Vec<_>>(),
    }));
    if let Some(reparse) = reparse {
        conditions["reparse"] = reparse;
    }
    if let Some(seconds) = args.window_seconds {
        conditions["window_seconds"] = json!(seconds);
    }
    if args.within_unit {
        conditions["within_unit"] = json!(true);
    }
    if args.writer_profile {
        conditions["writer_profile"] = json!(true);
    }
    let statement_costs = measurement::writer_costs(
        &mut figures,
        args,
        &run.dir,
        &run.archive,
        &last_status,
        settled,
        matches!(start, Start::StoredRecord(_)),
    )?;
    if args.idle_seconds > 0 {
        conditions["idle_seconds"] = json!(args.idle_seconds);
    }
    let answers = if settled {
        let file = run.out.join(format!("{}.answers", run.id));
        answers::write(&run.archive.join("index/index.db"), &file)?
    } else {
        Value::Null
    };
    let results = Results {
        workload,
        run: run.id.clone(),
        binary: binary_json,
        sample: if args.stored {
            json!({"input_catalog_hash":sample.manifest_hash,"stored_bytes":input_bytes})
        } else {
            sample.to_json()
        },
        conditions,
        outcome: verdict.outcome.into(),
        quiet,
        figures,
        detail: json!({
            "run_directory": run.retained_path(),
            "effective_cpus": affinity,
            "index_removed": removed_index,
            "external_index": external_index.as_ref().filter(|_| args.keep_archive).map(|index| index.path()),
            "input_bytes": input_bytes,
            "input_basis": if from_sample { "sample files" } else { "stored originals" },
            "imports": imports,
            "chains_parsed_again": reparsed_chains,
            "settled": settled, "failure": verdict.failure,
            "sql": statement_costs,
            "imports_returned_seconds": imports_done,
            "incomplete_imports": verdict.incomplete_imports,
            "source_gaps": verdict.gaps,
            "accepted_inputs_settled_seconds": accepted_inputs_settled_seconds,
            "restarts": restarts,
            "reads": reads,
            "probes": probes,
            "answers": answers,
            "sessions_by_origin": observations.last().map(|o| o.origins.clone()),
            "final_status": last_status,
            "opening_steps": unit::opening_stages(&since(0)),
            "log_after_stop": since(log_mark).lines().collect::<Vec<_>>(),
            "time_left": time_left,
            "host_load": load.to_json(),
            "beside": {
                "others": others,
                "quiet": quiet,
                "rule": format!("others below {} cores and {} MB/s of disk", unit::QUIET_CPU_CORES, unit::QUIET_DISK_MB_PER_S),
                "host_pressure": host_pressure_after.shares(host_pressure_before, accounted_seconds),
                "unit_pressure": unit_pressure.shares(unit::Pressure::default(), end_seconds),
            },
        }),
    };
    let path = results.write(&run.out)?;
    verdict.check(workload, &path)?;
    run.finish(external_index)?;
    Ok(path)
}
