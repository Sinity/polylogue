//! The shipped `polylogue` binary driven as a black box, by the end-to-end
//! tests and the benchmark harness alike. Status, queries and imports go
//! through its command line, and a caller that needs the daemon to have
//! taken in everything waits on status's `caught_up` ([`caught_up`]). A
//! daemon runs as a child process ([`Served`]).
use serde_json::Value;
use std::{
    collections::BTreeMap,
    ffi::{OsStr, OsString},
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Duration, Instant},
};

/// The first `name` on PATH.
pub fn which(name: &str) -> Option<PathBuf> {
    std::env::split_paths(&std::env::var_os("PATH")?)
        .map(|dir| dir.join(name))
        .find(|path| path.is_file())
}

/// The longest Unix socket path the kernel takes, with its terminator.
const SOCKET_PATH_MAX: usize = 107;

/// The environment every process of a run gets: a cleared environment
/// whose home is the run's copy of the sample, with the XDG data and state
/// directories at their defaults inside that home (tools keep sessions
/// there), and configuration, cache, runtime and temporary directories
/// under the run.
pub fn environment(
    run: &Path,
    home: &Path,
    state: &Path,
) -> Result<Vec<(String, OsString)>, String> {
    let root = run.join("env");
    let sandbox = polylogue_sandbox::Sandbox::with_home(&root, home, &root.join("config"))
        .map_err(|e| format!("{}: {e}", root.display()))?;
    sandbox
        .create_directories()
        .map_err(|e| format!("{}: {e}", root.display()))?;
    let mut environment: Vec<(String, OsString)> = sandbox
        .environment()
        .into_iter()
        .map(|(name, value)| (name.to_owned(), value))
        .collect();
    let data = if state.starts_with(home) {
        home.join(".local/share")
    } else {
        // A home read in place keeps its data and state; the daemon's own
        // stay in the run.
        state.with_file_name("data")
    };
    for (name, value) in [
        ("XDG_DATA_HOME", data),
        ("XDG_STATE_HOME", state.to_owned()),
    ] {
        environment.retain(|(existing, _)| existing != name);
        environment.push((name.to_owned(), value.into_os_string()));
    }
    Ok(environment)
}

/// The daemon keeps its socket under a twelve-digit archive-path hash.
pub fn check_socket_path(runtime: &Path) -> Result<(), String> {
    let socket = runtime.join("polylogue/000000000000/daemon.sock");
    let length = socket.as_os_str().len();
    if length > SOCKET_PATH_MAX {
        return Err(format!(
            "a daemon socket under {} would be {length} bytes, over the Unix socket limit of {SOCKET_PATH_MAX}; use a shorter XDG_RUNTIME_DIR",
            runtime.display()
        ));
    }
    Ok(())
}

/// Keeps sockets private and short even when reports are nested. The run
/// owns the returned directory for every launch, client call and restart.
pub fn short_runtime(environment: &mut [(String, OsString)]) -> Result<tempfile::TempDir, String> {
    let root = std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let root = std::path::absolute(root).map_err(|e| e.to_string())?;
    let short = tempfile::Builder::new()
        .prefix("pl-bench-")
        .tempdir_in(&root)
        .map_err(|error| format!("{}: {error}", root.display()))?;
    check_socket_path(short.path())?;
    let (_, value) = environment
        .iter_mut()
        .find(|(name, _)| name == "XDG_RUNTIME_DIR")
        .expect("the sandbox supplies a runtime directory");
    *value = short.path().as_os_str().to_owned();
    Ok(short)
}

/// One command-line request's exit status, JSON answer and duration.
#[derive(Debug, Clone)]
pub struct Reply {
    pub code: Option<i32>,
    pub value: Option<Value>,
    pub seconds: f64,
    /// The end of what the command wrote to standard error.
    pub error: String,
}

impl Reply {
    /// Answered, possibly degraded (exit 5) or empty (exit 1).
    pub fn answered(&self) -> bool {
        matches!(self.code, Some(0 | 1 | 5)) && self.value.is_some()
    }
}

/// The command line of one archive, in the run's environment.
#[derive(Debug, Clone)]
pub struct Client {
    pub binary: PathBuf,
    pub archive: PathBuf,
    pub environment: Vec<(String, OsString)>,
}

impl Client {
    pub fn command(&self) -> Command {
        let mut command = Command::new(&self.binary);
        command
            .env_clear()
            .envs(self.environment.iter().map(|(k, v)| (k, v)))
            .arg("--archive")
            .arg(&self.archive)
            .stdin(Stdio::null());
        command
    }

    pub fn request<S: AsRef<OsStr>>(&self, args: &[S]) -> Reply {
        let started = Instant::now();
        let output = self.command().args(args).arg("--json").output();
        let seconds = started.elapsed().as_secs_f64();
        match output {
            Ok(output) => {
                let error = String::from_utf8_lossy(&output.stderr);
                let tail = error.char_indices().rev().nth(1999).map_or(0, |(i, _)| i);
                Reply {
                    code: output.status.code(),
                    value: serde_json::from_slice(&output.stdout).ok(),
                    seconds,
                    error: error[tail..].trim().to_owned(),
                }
            }
            Err(e) => Reply {
                code: None,
                value: None,
                seconds,
                error: e.to_string(),
            },
        }
    }

    /// The daemon's detailed status, when it answers.
    pub fn status(&self) -> Option<Value> {
        let reply = self.request(&["status", "--details", "--deadline", "2000"]);
        if !matches!(reply.code, Some(0 | 5)) {
            return None;
        }
        reply.value.and_then(|v| v.get("value").cloned())
    }

    /// The daemon's detailed status once it has caught up after `after`
    /// changes (any, without it), or when `wait` has passed; see
    /// [`caught_up`].
    pub fn wait_status(&self, wait: Duration, after: Option<u64>) -> Result<Value, String> {
        wait_for_status(self.command(), wait, after, true)
    }

    /// The number of visible sessions and their latest activity at one query snapshot.
    pub fn origin_activity(&self) -> Option<OriginActivity> {
        let reply = self.request(&[
            "sessions | group by origin | agg count(), max(last_active)",
            "--deadline",
            "2000",
        ]);
        if !reply.answered() {
            return None;
        }
        OriginActivity::from_reply(reply.value.as_ref()?)
    }
}

/// One `status --wait`: `command` is the client with its archive and
/// environment, and any status arguments; the answer comes once the
/// daemon has caught up after the change numbered `after` (any change,
/// without it) with what the archive held when the wait began, or when
/// `wait` has passed. Caught up means the index has
/// taken in the archive's latest commit and nothing is pending, so a
/// caller reads `caught_up` and no other field to know it. Each answer
/// follows something the daemon did; nothing is polled. The status is
/// returned either way; a reply that is not a status, or one whose exit
/// code disagrees with its outcome, is an error.
pub fn caught_up(command: Command, wait: Duration, after: Option<u64>) -> Result<Value, String> {
    wait_for_status(command, wait, after, false)
}

fn wait_for_status(
    mut command: Command,
    wait: Duration,
    after: Option<u64>,
    details: bool,
) -> Result<Value, String> {
    let deadline = if details {
        wait.as_millis().saturating_add(2000).to_string()
    } else {
        "none".to_owned()
    };
    let wait = format!("{}s", wait.as_secs().max(1));
    // Detailed benchmark observations allow two seconds for the reply
    // beyond the requested wait. Other callers rely on the wait alone.
    command.args(["--deadline", &deadline, "--json", "status", "--wait", &wait]);
    if details {
        // Completed slow statements are included only with the retained log.
        command.args(["--details", "--log"]);
    }
    if let Some(after) = after {
        command.arg("--after-changes").arg(after.to_string());
    }
    let out = command
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("status --wait: {e}"))?;
    let answer: command_surface::Answer<Value> =
        serde_json::from_slice(&out.stdout).map_err(|error| {
            format!(
                "status --wait answered no reply ({error}); exit {:?}: {}",
                out.status.code(),
                String::from_utf8_lossy(&out.stderr).trim()
            )
        })?;
    if out.status.code() != Some(i32::from(answer.exit_code())) {
        return Err(format!(
            "status --wait exited {:?} for a reply that exits {}: {}",
            out.status.code(),
            answer.exit_code(),
            String::from_utf8_lossy(&out.stdout)
        ));
    }
    answer
        .value()
        .filter(|status| status.is_object())
        .cloned()
        .ok_or_else(|| {
            format!(
                "status --wait failed: {}",
                String::from_utf8_lossy(&out.stdout)
            )
        })
}

/// The rows of a listing reply.
pub fn rows(reply: &Value) -> Option<&Vec<Value>> {
    reply["value"]["reply"]["rows"].as_array()
}

#[derive(Default)]
pub struct OriginActivity {
    pub counts: BTreeMap<String, u64>,
    pub newest: BTreeMap<String, String>,
}

impl OriginActivity {
    pub fn from_reply(reply: &Value) -> Option<Self> {
        let mut activity = Self::default();
        for row in rows(reply)? {
            let origin = row.get("origin")?.as_str()?;
            activity
                .counts
                .insert(origin.to_owned(), row.get("count")?.as_u64()?);
            let latest = row.get("max_last_active")?;
            if !latest.is_null() {
                activity
                    .newest
                    .insert(origin.to_owned(), latest.as_str()?.to_owned());
            }
        }
        Some(activity)
    }
}

/// A daemon run as a child of this process (it dies with it), its output
/// appended to a log. Dropping it kills the daemon; [`Served::stop`] asks
/// it to stop and reports an exit that was not a success.
pub struct Served {
    child: Option<std::process::Child>,
    log: PathBuf,
}

impl Served {
    /// Starts `client`'s daemon with `args` and waits, up to `limit`, until
    /// it answers status. A daemon that exits first is an error naming its
    /// exit status and log.
    pub fn start(
        client: &Client,
        args: &[&str],
        log: &Path,
        limit: Duration,
    ) -> Result<Served, String> {
        let output = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(log)
            .map_err(|e| format!("{}: {e}", log.display()))?;
        let mut command = client.command();
        command
            .arg("daemon")
            .args(args)
            .stdout(Stdio::null())
            .stderr(output);
        let child = polylogue_sandbox::spawn_daemon(&mut command)
            .map_err(|e| format!("{}: {e}", client.binary.display()))?;
        let mut served = Served {
            child: Some(child),
            log: log.to_owned(),
        };
        let started = Instant::now();
        loop {
            served.check_running()?;
            if client.status().is_some() {
                return Ok(served);
            }
            if started.elapsed() > limit {
                return Err(format!(
                    "the daemon did not answer status within {limit:?}; see {}",
                    log.display()
                ));
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    /// An error once the daemon has exited, naming how and where it logged.
    pub fn check_running(&mut self) -> Result<(), String> {
        let child = self.child.as_mut().ok_or("the daemon was stopped")?;
        match child.try_wait().map_err(|e| e.to_string())? {
            None => Ok(()),
            Some(status) => Err(format!(
                "the daemon exited ({status}); see {}",
                self.log.display()
            )),
        }
    }

    /// Asks the daemon to stop as a service manager would and waits for it;
    /// an exit other than success, or a daemon already gone, is an error.
    pub fn stop(mut self) -> Result<(), String> {
        let mut child = self.child.take().ok_or("the daemon was stopped")?;
        if let Ok(Some(status)) = child.try_wait() {
            return Err(format!(
                "the daemon had already exited ({status}); see {}",
                self.log.display()
            ));
        }
        signal(child.id(), libc::SIGTERM);
        let status = child.wait().map_err(|e| e.to_string())?;
        if !status.success() {
            return Err(format!(
                "the daemon exited with {status} when asked to stop; see {}",
                self.log.display()
            ));
        }
        Ok(())
    }
}

impl Drop for Served {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            if let Err(error) = child.kill()
                && error.kind() != std::io::ErrorKind::InvalidInput
            {
                eprintln!("cannot stop test daemon: {error}");
            }
            if let Err(error) = child.wait() {
                eprintln!("cannot reap test daemon: {error}");
            }
        }
    }
}

/// Sends `signal` to process `pid`.
#[allow(unsafe_code)]
pub fn signal(pid: u32, signal: i32) {
    // SAFETY: kill sends a signal and touches no memory of this process.
    unsafe {
        libc::kill(pid as libc::pid_t, signal);
    }
}
