//! Process resources read by the binary that runs the engine: the cores it
//! may use, captured once, and its memory as the kernel counts it, read when
//! status asks. Memory sizes are fixed ([`polylogue_store::memory`]); the
//! machine's memory sizes nothing.

use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
};

/// Physical cores within the process affinity and CPU quota.
#[derive(Debug, Clone, Copy)]
pub struct ProcessAllowance {
    pub cores: Option<usize>,
}

impl ProcessAllowance {
    pub fn capture() -> Self {
        Self::read(
            Path::new("/proc"),
            Path::new("/sys/fs/cgroup"),
            Path::new("/sys/devices/system/cpu"),
            || std::thread::available_parallelism().ok().map(usize::from),
        )
    }

    pub fn worker_limit(self, requested: Option<usize>) -> Option<usize> {
        self.cores
            .map(|cores| cores.min(requested.unwrap_or(cores)))
    }

    fn read(
        proc: &Path,
        cgroups: &Path,
        cpus: &Path,
        fallback_cores: impl FnOnce() -> Option<usize>,
    ) -> Self {
        let mut cores = physical_cores(proc, cpus).or_else(fallback_cores);
        if let Some(path) = own_cgroup(proc, cgroups) {
            for parent in path
                .ancestors()
                .take_while(|path| path.starts_with(cgroups))
            {
                if let Ok(limit) = fs::read_to_string(parent.join("cpu.max")) {
                    let mut fields = limit.split_whitespace();
                    if let (Some(quota), Some(period)) = (fields.next(), fields.next())
                        && let (Ok(quota), Ok(period)) =
                            (quota.parse::<u64>(), period.parse::<u64>())
                        && period > 0
                    {
                        let cpus = (quota / period).max(1) as usize;
                        cores = Some(cores.map_or(cpus, |cores| cores.min(cpus)));
                    }
                }
            }
        }
        Self { cores }
    }
}

/// The process's memory as the kernel counts it (`/proc/self/status`) and
/// its cgroup's memory events and pressure. A figure whose file cannot be
/// read is absent, not zero.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProcessMemory {
    /// Resident anonymous memory (`RssAnon`): heaps and SQLite page caches,
    /// which the kernel can only swap.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anonymous_bytes: Option<u64>,
    /// Resident file-backed memory (`RssFile`), which the kernel can drop.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_bytes: Option<u64>,
    /// Swapped out (`VmSwap`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swap_bytes: Option<u64>,
    /// The highest resident set since the process started (`VmHWM`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_resident_bytes: Option<u64>,
    /// The process's own cgroup; absent when it cannot be found.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cgroup: Option<CgroupMemory>,
}

/// A cgroup's `memory.events` counts and `memory.pressure` averages.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CgroupMemory {
    /// Times its usage went over `memory.high` and it was throttled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub high_events: Option<u64>,
    /// Times its usage was about to go over `memory.max`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_events: Option<u64>,
    /// Times it reached `memory.max` and reclaim failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oom_events: Option<u64>,
    /// Processes in it the OOM killer ended.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oom_kill_events: Option<u64>,
    /// Percent of the last ten seconds some of its tasks waited for memory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pressure_some_avg10: Option<f64>,
    /// Percent of the last ten seconds all of its tasks waited for memory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pressure_full_avg10: Option<f64>,
}

impl ProcessMemory {
    /// From `proc` (`/proc`) and the cgroup hierarchy mounted at `cgroups`.
    pub fn read(proc: &Path, cgroups: &Path) -> Self {
        let status = fs::read_to_string(proc.join("self/status")).ok();
        // `/proc/self/status` gives these in kB.
        let field = |name: &str| {
            status.as_deref()?.lines().find_map(|line| {
                let rest = line.strip_prefix(name)?.strip_prefix(':')?;
                rest.split_whitespace()
                    .next()?
                    .parse::<u64>()
                    .ok()?
                    .checked_mul(1024)
            })
        };
        Self {
            anonymous_bytes: field("RssAnon"),
            file_bytes: field("RssFile"),
            swap_bytes: field("VmSwap"),
            peak_resident_bytes: field("VmHWM"),
            cgroup: own_cgroup(proc, cgroups).map(|path| CgroupMemory::read(&path)),
        }
    }
}

impl CgroupMemory {
    fn read(group: &Path) -> Self {
        let events = fs::read_to_string(group.join("memory.events")).ok();
        let event = |name: &str| {
            events.as_deref()?.lines().find_map(|line| {
                let (key, value) = line.split_once(' ')?;
                (key == name).then(|| value.trim().parse::<u64>().ok())?
            })
        };
        let pressure = fs::read_to_string(group.join("memory.pressure")).ok();
        let avg10 = |kind: &str| {
            pressure.as_deref()?.lines().find_map(|line| {
                let mut fields = line.split_whitespace();
                (fields.next()? == kind).then_some(())?;
                fields
                    .find_map(|field| field.strip_prefix("avg10="))?
                    .parse::<f64>()
                    .ok()
            })
        };
        Self {
            high_events: event("high"),
            max_events: event("max"),
            oom_events: event("oom"),
            oom_kill_events: event("oom_kill"),
            pressure_some_avg10: avg10("some"),
            pressure_full_avg10: avg10("full"),
        }
    }
}

/// The process's own cgroup directory (the unified hierarchy's `0::` line).
fn own_cgroup(proc: &Path, cgroups: &Path) -> Option<PathBuf> {
    let groups = fs::read_to_string(proc.join("self/cgroup")).ok()?;
    let group = groups.lines().find_map(|line| line.strip_prefix("0::"))?;
    Some(cgroups.join(group.trim_start_matches('/')))
}

/// Hardware threads of one core share its execution units, so a second
/// worker on a core adds little.
fn physical_cores(proc: &Path, cpus: &Path) -> Option<usize> {
    let status = fs::read_to_string(proc.join("self/status")).ok()?;
    let allowed = status
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))?;
    let mut cores = BTreeSet::new();
    for range in allowed.trim().split(',') {
        let (first, last) = match range.split_once('-') {
            Some((first, last)) => (first.parse::<usize>().ok()?, last.parse::<usize>().ok()?),
            None => {
                let cpu = range.parse::<usize>().ok()?;
                (cpu, cpu)
            }
        };
        for cpu in first..=last {
            let siblings =
                fs::read_to_string(cpus.join(format!("cpu{cpu}/topology/core_cpus_list"))).ok()?;
            cores.insert(siblings.trim().to_owned());
        }
    }
    (!cores.is_empty()).then_some(cores.len())
}

#[cfg(test)]
mod tests;
