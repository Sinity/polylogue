//! Process resources captured once by the binary that runs the engine.

use polylogue_store::archive::MemoryBudget;
use std::{collections::BTreeSet, fs, path::Path};

/// Physical cores within the process affinity and CPU quota, and available
/// memory capped by the cgroup. An unknown memory allowance uses the engine's
/// default budget.
#[derive(Debug, Clone, Copy)]
pub struct ProcessAllowance {
    pub cores: Option<usize>,
    pub memory_bytes: Option<u64>,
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

    pub fn memory_budget(self) -> MemoryBudget {
        self.memory_bytes
            .map(MemoryBudget::from_allowance)
            .unwrap_or_default()
    }

    fn read(
        proc: &Path,
        cgroups: &Path,
        cpus: &Path,
        fallback_cores: impl FnOnce() -> Option<usize>,
    ) -> Self {
        let mut cores = physical_cores(proc, cpus).or_else(fallback_cores);
        let mut memory_bytes = fs::read_to_string(proc.join("meminfo"))
            .ok()
            .and_then(|memory| {
                memory.lines().find_map(|line| {
                    let mut fields = line.split_whitespace();
                    if fields.next()? != "MemAvailable:" {
                        return None;
                    }
                    fields.next()?.parse::<u64>().ok()?.checked_mul(1024)
                })
            });
        if let Ok(groups) = fs::read_to_string(proc.join("self/cgroup"))
            && let Some(group) = groups.lines().find_map(|line| line.strip_prefix("0::"))
        {
            let path = cgroups.join(group.trim_start_matches('/'));
            for parent in path
                .ancestors()
                .take_while(|path| path.starts_with(cgroups))
            {
                for file in ["memory.max", "memory.high"] {
                    if let Ok(limit) = fs::read_to_string(parent.join(file))
                        && let Ok(limit) = limit.trim().parse::<u64>()
                    {
                        memory_bytes = Some(memory_bytes.map_or(limit, |bytes| bytes.min(limit)));
                    }
                }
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
        Self {
            cores,
            memory_bytes,
        }
    }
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
