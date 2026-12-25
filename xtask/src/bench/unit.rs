//! A daemon run to be measured: in a transient systemd unit under the run's
//! memory limit and CPU set ([`Unit`]), whose own accounting gives its CPU
//! time, block I/O and peak memory, with the host's load beside it.
use polylogue_testkit::daemon::*;
use serde_json::Value;
use std::{
    collections::BTreeMap,
    ffi::OsString,
    fs,
    path::Path,
    process::{Command, Stdio},
    time::{Duration, Instant},
};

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
        let less = |a: Option<u64>, b: Option<u64>| a?.checked_sub(b?);
        Accounting {
            cpu_seconds: self
                .cpu_seconds
                .zip(earlier.cpu_seconds)
                .filter(|(a, b)| a >= b)
                .map(|(a, b)| a - b),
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

/// The seconds of each pipeline stage and the CPU seconds of the daemon's
/// threads by kind (`parse` for the `polylogue-parse-N` workers) since it
/// started, from a `status --details` reply's `counters`.
pub fn process_timings(status: &Value) -> (BTreeMap<String, f64>, BTreeMap<String, f64>) {
    let counters = &status["counters"];
    let stages = counters["stage_seconds"]
        .as_object()
        .into_iter()
        .flatten()
        .filter_map(|(stage, seconds)| Some((stage.clone(), seconds.as_f64()?)))
        .collect();
    let mut threads = BTreeMap::new();
    for kind in counters["threads"].as_array().into_iter().flatten() {
        let (Some(name), Some(cpu)) = (kind["kind"].as_str(), kind["cpu_seconds"].as_f64()) else {
            continue;
        };
        let name = name.strip_prefix("polylogue-").unwrap_or(name);
        *threads.entry(name.to_owned()).or_insert(0.0) += cpu;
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
