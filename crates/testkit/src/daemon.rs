//! The shipped `polylogue` binary driven as a black box, by the end-to-end
//! tests and the benchmark harness alike. Status, queries and imports go
//! through its command line, and a caller that needs the daemon to have
//! taken in everything waits on status's `caught_up` ([`caught_up`]). A
//! daemon runs as a child process ([`Served`]) or, to be measured, in a
//! transient systemd unit under the run's memory limit and CPU set
//! ([`Unit`]), whose own accounting gives its CPU time, block I/O and peak
//! memory.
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
    // Stage and worker times printed at exit, copied into the results.
    environment.push(("POLYLOGUE_TIMING_WORKERS".into(), "1".into()));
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
/// without it), or when `wait` has passed. Caught up means the index has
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

/// The run's limits, passed to systemd as `MemoryMax` (with no swap) and
/// `AllowedCPUs`.
#[derive(Debug, Clone, Default)]
pub struct Limits {
    /// Use the caller's existing isolation and resource limits.
    pub inherited: bool,
    pub memory_max: Option<String>,
    pub cpus: Option<String>,
    pub priority: Priority,
}

/// The priority the measured daemon runs at. A benchmark raises it for the
/// run only, so the measurement is not starved by the low priority its job
/// (and the standing daemon) keeps.
#[derive(Debug, Clone, PartialEq, Eq, clap::Args)]
pub struct Priority {
    /// The unit's `IOWeight` (1-10000; systemd's default is 100).
    #[arg(long, default_value_t = 100, value_parser = clap::value_parser!(u32).range(1..=10_000))]
    pub io_weight: u32,
    /// The unit's I/O scheduling class.
    #[arg(long, value_enum, default_value = "best-effort")]
    pub io_class: IoClass,
    /// The level within the class, 0 (highest) to 7.
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u8).range(0..=7))]
    pub io_level: u8,
    /// The unit's `CPUWeight` (1-10000; systemd's default is 100).
    #[arg(long, default_value_t = 100, value_parser = clap::value_parser!(u32).range(1..=10_000))]
    pub cpu_weight: u32,
    /// The daemon's niceness.
    #[arg(long, default_value_t = 0, allow_negative_numbers = true, value_parser = clap::value_parser!(i8).range(-20..=19))]
    pub nice: i8,
}

impl Default for Priority {
    fn default() -> Self {
        Priority {
            io_weight: 100,
            io_class: IoClass::BestEffort,
            io_level: 4,
            cpu_weight: 100,
            nice: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum IoClass {
    Realtime,
    BestEffort,
    Idle,
}

impl Priority {
    /// The systemd properties that set it.
    fn class(&self) -> &'static str {
        match self.io_class {
            IoClass::Realtime => "realtime",
            IoClass::BestEffort => "best-effort",
            IoClass::Idle => "idle",
        }
    }

    pub fn properties(&self) -> Vec<String> {
        let class = self.class();
        vec![
            format!("IOWeight={}", self.io_weight),
            format!("IOSchedulingClass={class}"),
            format!("IOSchedulingPriority={}", self.io_level),
            format!("CPUWeight={}", self.cpu_weight),
            format!("Nice={}", self.nice),
        ]
    }

    pub fn to_json(&self) -> Value {
        serde_json::json!({
            "io_weight": self.io_weight, "io_class": self.class(),
            "io_level": self.io_level, "cpu_weight": self.cpu_weight, "nice": self.nice,
        })
    }
}

/// What a unit's accounting says its processes cost so far.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Accounting {
    pub cpu_seconds: Option<f64>,
    pub memory_peak: Option<u64>,
    pub read_bytes: Option<u64>,
    pub written_bytes: Option<u64>,
}

impl Accounting {
    /// What was spent between `earlier` and this reading of one unit.
    pub fn since(self, earlier: Accounting) -> Accounting {
        let less = |a: Option<u64>, b: Option<u64>| Some(a?.saturating_sub(b.unwrap_or(0)));
        Accounting {
            cpu_seconds: self
                .cpu_seconds
                .map(|a| a - earlier.cpu_seconds.unwrap_or(0.0)),
            memory_peak: self.memory_peak,
            read_bytes: less(self.read_bytes, earlier.read_bytes),
            written_bytes: less(self.written_bytes, earlier.written_bytes),
        }
    }
}

fn systemctl(args: &[&str]) -> Result<String, String> {
    let out = Command::new("systemctl")
        .arg("--user")
        .args(args)
        .output()
        .map_err(|e| format!("systemctl: {e}"))?;
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_owned())
    } else {
        Err(format!(
            "systemctl --user {}: {}",
            args.join(" "),
            String::from_utf8_lossy(&out.stderr).trim()
        ))
    }
}

/// `Key=Value` lines as a map.
pub fn properties(text: &str) -> BTreeMap<String, String> {
    text.lines()
        .filter_map(|line| line.split_once('='))
        .map(|(k, v)| (k.to_owned(), v.to_owned()))
        .collect()
}

/// A systemd number, or `None` for `[not set]` and the all-ones "unknown".
fn unit_number(text: &str) -> Option<u64> {
    text.parse().ok().filter(|n| *n != u64::MAX)
}

/// The slice of the unit this process runs in, so a measured unit started
/// from a job is accounted with the job and ends with it. Its priority comes
/// from [`Priority`], not from the job.
fn enclosing() -> Vec<String> {
    let Ok(unit) = systemctl(&["whoami"]) else {
        return Vec::new();
    };
    let Ok(shown) = systemctl(&["show", &unit, "-p", "Slice"]) else {
        return Vec::new();
    };
    let shown = properties(&shown);
    let Some(slice) = shown.get("Slice").filter(|s| !s.is_empty()) else {
        return Vec::new();
    };
    vec![format!("Slice={slice}"), format!("BindsTo={unit}")]
}

/// A transient service running one daemon. It stays loaded after its main
/// process exits, so its accounting can still be read; [`Unit::stop`]
/// unloads it.
pub struct Unit {
    /// The first byte this process can contribute to the run's shared log.
    pub log_start: u64,
    name: String,
    stopped: bool,
    child: Option<std::cell::RefCell<std::process::Child>>,
}

impl Unit {
    /// Starts `program` (a wrapper such as `perf stat -- ` followed by the
    /// binary and its arguments) with exactly `environment`, its output
    /// appended to `log`.
    pub fn start(
        name: &str,
        program: &[OsString],
        environment: &[(String, OsString)],
        limits: &Limits,
        log: &Path,
        directory: &Path,
    ) -> Result<Unit, String> {
        if limits.inherited {
            if limits.memory_max.is_some() || limits.cpus.is_some() {
                return Err("set resource limits on the enclosing unit".into());
            }
            let output = fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(log)
                .map_err(|e| e.to_string())?;
            let mut cmd = Command::new(&program[0]);
            cmd.args(&program[1..])
                .current_dir(directory)
                .env_clear()
                .envs(environment.iter().map(|(k, v)| (k, v)))
                .stdin(Stdio::null())
                .stdout(output.try_clone().map_err(|e| e.to_string())?)
                .stderr(output);
            let log_start = log_length(log);
            let child = polylogue_sandbox::spawn_daemon(&mut cmd).map_err(|e| e.to_string())?;
            return Ok(Unit {
                name: name.into(),
                log_start,
                stopped: false,
                child: Some(std::cell::RefCell::new(child)),
            });
        }
        systemctl(&["show-environment"])
            .map_err(|e| format!("a benchmark daemon runs in a systemd user unit: {e}"))?;
        let mut command = Command::new("systemd-run");
        command
            .args([
                "--user",
                "--quiet",
                "--service-type=exec",
                "--expand-environment=no",
            ])
            .arg(format!("--unit={name}"))
            .arg("--working-directory")
            .arg(directory)
            .args(["-p", "RemainAfterExit=yes"])
            .args(["-p", "MemoryAccounting=yes"])
            .args(["-p", "CPUAccounting=yes"])
            .args(["-p", "IOAccounting=yes"])
            .args(["-p", "KillMode=control-group"])
            .arg("-p")
            .arg(format!("StandardOutput=append:{}", log.display()))
            .arg("-p")
            .arg(format!("StandardError=append:{}", log.display()));
        if let Some(max) = &limits.memory_max {
            command
                .arg("-p")
                .arg(format!("MemoryMax={max}"))
                .args(["-p", "MemorySwapMax=0"]);
        }
        for property in enclosing().into_iter().chain(limits.priority.properties()) {
            command.arg("-p").arg(property);
        }
        // A user unit otherwise inherits the manager's environment, including
        // source roots that a benchmark's sandbox never set.
        command.args(["--", "env", "-i"]);
        for (key, value) in environment {
            let mut binding = OsString::from(format!("{key}="));
            binding.push(value);
            command.arg(binding);
        }
        if let Some(cpus) = &limits.cpus {
            // The user manager may not have the cgroup cpuset controller.
            // Inherit the requested affinity across the wrapper and daemon.
            command.args(["taskset", "--cpu-list", cpus]);
        }
        command.args(program);
        let log_start = log_length(log);
        let out = command.output().map_err(|e| format!("systemd-run: {e}"))?;
        if !out.status.success() {
            // systemd-run can fail before creating the unit. Preserve the startup error.
            systemctl(&["reset-failed", name]).ok();
            return Err(format!(
                "systemd-run could not start {name}: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        Ok(Unit {
            log_start,
            name: name.to_owned(),
            stopped: false,
            child: None,
        })
    }

    /// The unit's own pressure stall totals so far (its cgroup's
    /// `cpu.pressure`, `io.pressure` and `memory.pressure`).
    pub fn pressure(&self) -> Option<Pressure> {
        if self.child.is_some() {
            return None;
        }
        let group = systemctl(&["show", &self.name, "-p", "ControlGroup", "--value"]).ok()?;
        (!group.is_empty()).then(|| {
            Pressure::read(&Path::new("/sys/fs/cgroup").join(group.trim_start_matches('/')))
        })
    }

    /// How often the unit's memory reached its limits so far (its cgroup's
    /// `memory.events`); `None` once the cgroup is gone.
    pub fn memory_events(&self) -> Option<MemoryEvents> {
        if self.child.is_some() {
            return None;
        }
        let group = systemctl(&["show", &self.name, "-p", "ControlGroup", "--value"]).ok()?;
        let path = Path::new("/sys/fs/cgroup")
            .join(group.trim_start_matches('/'))
            .join("memory.events");
        (!group.is_empty())
            .then(|| fs::read_to_string(path).ok())
            .flatten()
            .map(|text| MemoryEvents::parse(&text))
    }

    fn show(&self) -> BTreeMap<String, String> {
        systemctl(&[
            "show",
            &self.name,
            "-p",
            "SubState,MainPID,MemoryPeak,CPUUsageNSec,IOReadBytes,IOWriteBytes",
        ])
        .map(|text| properties(&text))
        .unwrap_or_default()
    }

    pub fn accounting(&self) -> Accounting {
        if self.child.is_some() {
            return Accounting::default();
        }
        let shown = self.show();
        let number = |key: &str| shown.get(key).and_then(|v| unit_number(v));
        Accounting {
            cpu_seconds: number("CPUUsageNSec").map(|ns| ns as f64 / 1e9),
            memory_peak: number("MemoryPeak"),
            read_bytes: number("IOReadBytes"),
            written_bytes: number("IOWriteBytes"),
        }
    }

    /// Whether the unit's main process still runs.
    pub fn running(&self) -> bool {
        if let Some(child) = &self.child {
            return match child.borrow_mut().try_wait() {
                Ok(status) => status.is_none(),
                Err(error) => {
                    eprintln!("checking the benchmark daemon: {error}");
                    false
                }
            };
        }
        self.show().get("SubState").is_some_and(|s| s == "running")
    }

    /// Sends `signal` (`SIGKILL`, `SIGTERM`) to every process of the unit.
    pub fn kill(&self, signal: &str) {
        if let Some(child) = &self.child {
            if self.running() {
                self::signal(
                    child.borrow().id(),
                    if signal == "SIGTERM" {
                        libc::SIGTERM
                    } else {
                        libc::SIGKILL
                    },
                );
            }
            return;
        }
        if let Err(error) = systemctl(&["kill", &format!("--signal={signal}"), &self.name])
            && self.running()
        {
            eprintln!("cannot signal running test daemon: {error}");
        }
    }

    /// Waits until the main process has exited, up to `limit`.
    pub fn wait_exited(&self, limit: Duration) -> bool {
        let started = Instant::now();
        while started.elapsed() < limit {
            if !self.running() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        false
    }

    /// Asks the daemon (`pid`, from its status) to stop as a service
    /// manager would, waits up to `limit`, kills what remains, and returns
    /// the unit's final accounting.
    pub fn finish(mut self, pid: Option<u32>, limit: Duration) -> Accounting {
        match pid {
            // The PID is the daemon's own, which the unit still holds.
            Some(pid) => signal(pid, libc::SIGTERM),
            None => self.kill("SIGTERM"),
        }
        if !self.wait_exited(limit) {
            self.kill("SIGKILL");
            self.wait_exited(Duration::from_secs(30));
        }
        // A wrapper such as `perf stat` writes its counts after its child
        // exits; the main process has exited by now.
        let accounting = self.accounting();
        self.unload();
        accounting
    }

    fn unload(&mut self) {
        if let Some(child) = self.child.take() {
            if let Err(error) = child.into_inner().wait() {
                eprintln!("waiting for the benchmark daemon: {error}");
            }
            self.stopped = true;
        }
        if !self.stopped {
            if let Err(error) = systemctl(&["stop", &self.name]) {
                eprintln!("cannot stop test unit: {error}");
            }
            // Successful transient units disappear on stop. Failed ones must be reset.
            if let Err(error) = systemctl(&["reset-failed", &self.name])
                && !self.show().is_empty()
            {
                eprintln!("cannot unload test unit: {error}");
            }
            self.stopped = true;
        }
    }
}

impl Drop for Unit {
    fn drop(&mut self) {
        if !self.stopped {
            self.kill("SIGKILL");
            self.unload();
        }
    }
}

/// Counts from a cgroup's `memory.events`: reclaim forced above
/// `MemoryHigh`, allocations that reached `MemoryMax`, and processes the
/// kernel killed for memory.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoryEvents {
    pub high: u64,
    pub max: u64,
    pub oom_kill: u64,
}

impl MemoryEvents {
    pub fn parse(text: &str) -> MemoryEvents {
        let count = |key: &str| {
            text.lines()
                .find_map(|line| {
                    line.strip_prefix(key)?
                        .strip_prefix(' ')?
                        .trim()
                        .parse()
                        .ok()
                })
                .unwrap_or(0)
        };
        MemoryEvents {
            high: count("high"),
            max: count("max"),
            oom_kill: count("oom_kill"),
        }
    }
}

/// Pressure stall totals in microseconds: the time some task (or every
/// task, for `full`) waited for the CPU, I/O or memory.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Pressure {
    pub cpu_some: u64,
    pub io_some: u64,
    pub io_full: u64,
    pub memory_some: u64,
    pub memory_full: u64,
}

/// The `total=` of a pressure file's `some` and `full` lines.
pub fn pressure_totals(text: &str) -> (u64, u64) {
    let total = |kind: &str| {
        text.lines()
            .find(|line| line.starts_with(kind))
            .and_then(|line| {
                line.split_whitespace()
                    .find_map(|f| f.strip_prefix("total="))
            })
            .and_then(|n| n.parse().ok())
            .unwrap_or(0)
    };
    (total("some"), total("full"))
}

impl Pressure {
    /// Totals from the pressure files in `dir` (`/proc/pressure` for the
    /// host, a cgroup directory for a unit).
    pub fn read(dir: &Path) -> Pressure {
        let file =
            |name: &str| pressure_totals(&fs::read_to_string(dir.join(name)).unwrap_or_default());
        let (cpu_some, _) = file(if dir.ends_with("pressure") {
            "cpu"
        } else {
            "cpu.pressure"
        });
        let (io_some, io_full) = file(if dir.ends_with("pressure") {
            "io"
        } else {
            "io.pressure"
        });
        let (memory_some, memory_full) = file(if dir.ends_with("pressure") {
            "memory"
        } else {
            "memory.pressure"
        });
        Pressure {
            cpu_some,
            io_some,
            io_full,
            memory_some,
            memory_full,
        }
    }

    pub fn host() -> Pressure {
        Pressure::read(Path::new("/proc/pressure"))
    }

    /// Each stall as a share of `seconds` of wall time, from `earlier`.
    pub fn shares(self, earlier: Pressure, seconds: f64) -> Value {
        let share = |now: u64, then: u64| now.saturating_sub(then) as f64 / 1e6 / seconds.max(1e-9);
        serde_json::json!({
            "cpu_some": share(self.cpu_some, earlier.cpu_some),
            "io_some": share(self.io_some, earlier.io_some),
            "io_full": share(self.io_full, earlier.io_full),
            "memory_some": share(self.memory_some, earlier.memory_some),
            "memory_full": share(self.memory_full, earlier.memory_full),
        })
    }
}

/// The host's busy CPU time and whole-disk bytes so far, for what ran
/// beside a measured daemon: the host's totals less the unit's own.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Host {
    pub busy_seconds: f64,
    pub disk_read: u64,
    pub disk_written: u64,
}

/// Busy CPU seconds from `/proc/stat`'s first line (all but idle and
/// iowait), at 100 ticks a second.
pub fn busy_seconds(stat: &str) -> f64 {
    let ticks: Vec<f64> = stat
        .lines()
        .next()
        .unwrap_or_default()
        .split_whitespace()
        .skip(1)
        .filter_map(|n| n.parse().ok())
        .collect();
    let total: f64 = ticks.iter().take(8).sum();
    let idle = ticks.get(3).copied().unwrap_or(0.0) + ticks.get(4).copied().unwrap_or(0.0);
    (total - idle) / 100.0
}

/// Bytes read and written on whole disks (`nvme0n1`, `sda`, not their
/// partitions) from `/proc/diskstats`.
pub fn disk_bytes(diskstats: &str) -> (u64, u64) {
    let whole = |name: &str| {
        (name.starts_with("nvme") && !name.contains('p'))
            || (name.starts_with("sd") && name.len() == 3)
    };
    diskstats
        .lines()
        .filter_map(|line| {
            let f: Vec<&str> = line.split_whitespace().collect();
            (f.len() > 9 && whole(f[2])).then(|| {
                let sectors = |i: usize| f[i].parse::<u64>().unwrap_or(0) * 512;
                (sectors(5), sectors(9))
            })
        })
        .fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
}

impl Host {
    pub fn now() -> Host {
        let (disk_read, disk_written) =
            disk_bytes(&fs::read_to_string("/proc/diskstats").unwrap_or_default());
        Host {
            busy_seconds: busy_seconds(&fs::read_to_string("/proc/stat").unwrap_or_default()),
            disk_read,
            disk_written,
        }
    }

    /// What everything but the unit used between `earlier` and now, per
    /// second of the run: CPU cores, disk MB/s read and written.
    pub fn others(self, earlier: Host, unit: Accounting, seconds: f64) -> Value {
        let seconds = seconds.max(1e-9);
        let less = |a: u64, b: u64, own: Option<u64>| {
            a.saturating_sub(b).saturating_sub(own.unwrap_or(0)) as f64
        };
        serde_json::json!({
            "cpu_cores": ((self.busy_seconds - earlier.busy_seconds) - unit.cpu_seconds.unwrap_or(0.0)).max(0.0) / seconds,
            "disk_read_mb_per_s": less(self.disk_read, earlier.disk_read, unit.read_bytes) / 1e6 / seconds,
            "disk_written_mb_per_s": less(self.disk_written, earlier.disk_written, unit.written_bytes) / 1e6 / seconds,
        })
    }
}

/// The rule that makes a run's times count: over the run, everything but
/// the measured unit used less than half a core and moved less than
/// 10 MB/s on the disks. A run outside it keeps its work figures; its times
/// are not compared.
pub const QUIET_CPU_CORES: f64 = 0.5;
pub const QUIET_DISK_MB_PER_S: f64 = 10.0;

pub fn quiet(others: &Value) -> bool {
    let number = |key: &str| others[key].as_f64().unwrap_or(f64::INFINITY);
    number("cpu_cores") < QUIET_CPU_CORES
        && number("disk_read_mb_per_s") + number("disk_written_mb_per_s") < QUIET_DISK_MB_PER_S
}

/// The program prefix a daemon runs under: nothing, `perf stat` for its
/// instruction count, or a profiler.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Wrapper {
    Plain,
    CountInstructions,
    Samply,
    PerfRecord,
}

impl Wrapper {
    /// `perf stat` when perf is installed, else nothing.
    pub fn default_for_measuring() -> Wrapper {
        if which("perf").is_some() {
            Wrapper::CountInstructions
        } else {
            Wrapper::Plain
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Wrapper::Plain => "none",
            Wrapper::CountInstructions => "perf-stat",
            Wrapper::Samply => "samply",
            Wrapper::PerfRecord => "perf-record",
        }
    }

    /// The prefix for the `segment`th daemon of a run in `dir`.
    pub fn prefix(&self, dir: &Path, segment: usize) -> Vec<OsString> {
        let file = |name: &str| dir.join(format!("{name}-{segment}")).into_os_string();
        let words = |words: &[&str]| words.iter().map(OsString::from).collect::<Vec<_>>();
        match self {
            Wrapper::Plain => Vec::new(),
            Wrapper::CountInstructions => {
                let mut prefix = words(&["perf", "stat", "-x", ",", "-e", "instructions:u", "-o"]);
                prefix.push(file("perf-stat.csv"));
                prefix.push("--".into());
                prefix
            }
            Wrapper::Samply => {
                let mut prefix = words(&["samply", "record", "--save-only", "-o"]);
                prefix.push(file("profile.json.gz"));
                prefix.push("--".into());
                prefix
            }
            Wrapper::PerfRecord => {
                // Keep both the event and its call chains in user space.
                let mut prefix = words(&[
                    "perf",
                    "record",
                    "-e",
                    "cycles:u",
                    "-F",
                    "999",
                    "--call-graph",
                    "fp",
                    // Selecting a call graph resets its kernel setting.
                    "--user-callchains",
                    "-o",
                ]);
                prefix.push(file("perf.data"));
                prefix.push("--".into());
                prefix
            }
        }
    }

    /// The instructions every `perf stat` file of the run counted.
    pub fn instructions(&self, dir: &Path, segments: usize) -> Option<f64> {
        if *self != Wrapper::CountInstructions {
            return None;
        }
        (0..segments)
            .map(|segment| {
                fs::read_to_string(dir.join(format!("perf-stat.csv-{segment}")))
                    .ok()
                    .and_then(|text| perf_instructions(&text))
            })
            .sum()
    }
}

/// The instruction count in `perf stat -x ,` output.
pub fn perf_instructions(text: &str) -> Option<f64> {
    // A hybrid CPU reports one line per core type (`cpu_core/instructions/u`,
    // `cpu_atom/instructions/u`); the count is their sum.
    let counts: Vec<f64> = text
        .lines()
        .filter(|line| !line.starts_with('#'))
        .filter_map(|line| {
            let fields: Vec<&str> = line.split(',').collect();
            (fields.len() > 2 && fields[2].contains("instructions"))
                .then(|| fields[0].trim().parse().ok())
                .flatten()
        })
        .collect();
    (!counts.is_empty()).then(|| counts.iter().sum())
}

/// The daemon's opening steps and their seconds, from its log lines
/// `opening: STEP took N s`.
pub fn opening_stages(log: &str) -> Vec<(String, f64)> {
    log.lines()
        .filter_map(|line| {
            let rest = line.split_once("opening: ")?.1;
            let (step, took) = rest.rsplit_once(" took ")?;
            Some((step.to_owned(), took.strip_suffix(" s")?.parse().ok()?))
        })
        .collect()
}

/// Figures from the writer's shutdown record. Recognize the counts and
/// timings by their labels, since a binary under test may omit some fields.
pub fn writer_record(log: &str) -> BTreeMap<String, f64> {
    let Some(line) = log
        .lines()
        .rev()
        .find_map(|l| l.split_once("polylogue: writer: ").map(|(_, r)| r))
    else {
        return BTreeMap::new();
    };
    let before = |text: &str, label| {
        text.match_indices(label).find_map(|(at, _)| {
            text[..at]
                .split([' ', '('])
                .next_back()?
                .parse::<f64>()
                .ok()
        })
    };
    let after = |text: &str, label| {
        text.split_once(label)?
            .1
            .split([' ', ',', ';', ')'])
            .next()?
            .parse::<f64>()
            .ok()
    };
    let mut figures = BTreeMap::new();
    for (name, label) in [
        ("transactions", " transactions"),
        ("batches", " batches,"),
        ("groups_of_parsed_rows", " groups of parsed rows"),
        ("messages", " messages"),
        ("new_messages", " new,"),
        ("reconsidered_messages", " reconsidered)"),
        ("batches_lost", " lost to a unit's failure"),
        ("groups_refused", " refused)"),
        ("rows", " rows,"),
        ("statements", " statements"),
        ("vm_steps", " VM steps"),
        ("pages_written", " pages written"),
        ("sessions_composed_whole", " sessions composed whole"),
        ("message_values_read", " full message values read"),
        ("prepared_values", " prepared projections reused"),
        ("folds_read", " folds read"),
        ("session_rows", " session rows"),
        ("borrowed_folds", " borrowed folds read"),
        ("checkpoints_copied", " checkpoints copied"),
    ] {
        figures.extend(before(line, label).map(|number| (name.to_owned(), number)));
    }
    for (name, label) in [
        ("time.parse_rows", "; parse rows "),
        ("time.compose", ", compose "),
        ("time.commit", ", commit "),
        (
            "content_groups_decoded_on_the_writer",
            "content groups decoded on the writer ",
        ),
        ("on_the_summary_thread", ", on the summary thread "),
        ("on_the_summary_thread", ", for summaries "),
        (
            "peak_prepared_bytes",
            " prepared projections reused, peak charge ",
        ),
        ("borrowed_fold_rows", " borrowed folds read "),
        ("checkpoint_pages", " checkpoints copied "),
    ] {
        figures.extend(after(line, label).map(|number| (name.to_owned(), number)));
    }
    if let Some((_, checkpoint)) = line.split_once(" checkpoints copied ") {
        figures.extend(
            after(checkpoint, " pages in ").map(|number| ("time.checkpoint".into(), number)),
        );
    }
    figures
}

/// What the daemon printed at exit under `POLYLOGUE_TIMING_WORKERS`: the
/// seconds of each pipeline stage, and the CPU seconds of its threads by
/// kind (`polylogue-parse-3` counts as `parse`).
pub fn exit_timings(log: &str) -> (BTreeMap<String, f64>, BTreeMap<String, f64>) {
    let Some(record) = log.lines().rev().find_map(|line| {
        let at = line.find("{\"pipeline_timings\"")?;
        serde_json::from_str::<Value>(&line[at..]).ok()
    }) else {
        return Default::default();
    };
    let stages = record["pipeline_timings"]
        .as_object()
        .into_iter()
        .flatten()
        .filter_map(|(stage, seconds)| Some((stage.clone(), seconds.as_f64()?)))
        .collect();
    let mut threads = BTreeMap::new();
    for worker in record["workers"].as_array().into_iter().flatten() {
        let (Some(name), Some(cpu)) = (worker["name"].as_str(), worker["cpu_seconds"].as_f64())
        else {
            continue;
        };
        let name = name.strip_prefix("polylogue-").unwrap_or(name);
        let kind = name
            .rsplit_once('-')
            .filter(|(_, n)| n.chars().all(|c| c.is_ascii_digit()))
            .map_or(name, |(kind, _)| kind);
        *threads.entry(kind.to_owned()).or_insert(0.0) += cpu;
    }
    (stages, threads)
}

/// The size of a file's contents so far, for reading only what a daemon
/// writes after a point.
pub fn log_length(log: &Path) -> u64 {
    fs::metadata(log).map(|m| m.len()).unwrap_or(0)
}

/// The text a log gained after byte `from`.
pub fn log_after(log: &Path, from: u64) -> String {
    use std::io::{Read, Seek, SeekFrom};
    let mut bytes = Vec::new();
    let result = fs::File::open(log).and_then(|mut file| {
        file.seek(SeekFrom::Start(from))?;
        file.read_to_end(&mut bytes)
    });
    if result.is_err() {
        return String::new();
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

impl std::ops::Add for Accounting {
    type Output = Accounting;

    /// Several units' accounting as one: costs add, peaks take the largest.
    fn add(self, other: Accounting) -> Accounting {
        let sum = |a: Option<u64>, b: Option<u64>| match (a, b) {
            (Some(a), Some(b)) => Some(a + b),
            (a, b) => a.or(b),
        };
        Accounting {
            cpu_seconds: match (self.cpu_seconds, other.cpu_seconds) {
                (Some(a), Some(b)) => Some(a + b),
                (a, b) => a.or(b),
            },
            memory_peak: self.memory_peak.max(other.memory_peak),
            read_bytes: sum(self.read_bytes, other.read_bytes),
            written_bytes: sum(self.written_bytes, other.written_bytes),
        }
    }
}

impl std::ops::Add for MemoryEvents {
    type Output = MemoryEvents;

    fn add(self, other: MemoryEvents) -> MemoryEvents {
        MemoryEvents {
            high: self.high + other.high,
            max: self.max + other.max,
            oom_kill: self.oom_kill + other.oom_kill,
        }
    }
}

impl std::ops::Add for Pressure {
    type Output = Pressure;

    fn add(self, other: Pressure) -> Pressure {
        Pressure {
            cpu_some: self.cpu_some + other.cpu_some,
            io_some: self.io_some + other.io_some,
            io_full: self.io_full + other.io_full,
            memory_some: self.memory_some + other.memory_some,
            memory_full: self.memory_full + other.memory_full,
        }
    }
}
