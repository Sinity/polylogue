//! Reading a process's resource counters. Linux keeps them in
//! `/proc/<pid>/io` and `/proc/<pid>/stat`; both are read without stopping,
//! tracing or otherwise touching the process.

use super::{Stat, platform, stat};
use polylogue_model::live::ProcessIdentity;
use polylogue_model::live::usage::{Counters, Reading};
use std::io::ErrorKind;
use std::path::Path;
use std::time::Duration;

/// The counters of the process `identity` names, now.
pub(crate) fn read_usage(identity: &ProcessIdentity) -> Reading {
    if cfg!(target_os = "linux") {
        read(Path::new("/proc"), identity.pid, identity.start).0
    } else {
        unsupported()
    }
}

pub(super) fn unsupported() -> Reading {
    Reading::unavailable(format!(
        "process counters are not read on {}",
        std::env::consts::OS
    ))
}

/// The counters of `pid`, if it is still the process that started at
/// `start`, with the status read beside them. The start time is checked after
/// the counters: were the pid reused between the two reads, it would differ.
pub(super) fn read(proc_root: &Path, pid: u32, start: u64) -> (Reading, Option<Stat>) {
    let io = std::fs::read_to_string(proc_root.join(pid.to_string()).join("io"));
    let Some(stat) = stat(proc_root, pid).filter(|stat| stat.start == start) else {
        return (
            Reading::unavailable("the process was gone before its counters were read"),
            None,
        );
    };
    let (mut counters, unavailable) = match io {
        Ok(text) => (parse_io(&text), None),
        Err(error) => (
            Counters::default(),
            Some(match error.kind() {
                ErrorKind::PermissionDenied => {
                    "the kernel refused access to the process's I/O counters".to_owned()
                }
                ErrorKind::NotFound => "the kernel keeps no I/O counters".to_owned(),
                _ => format!("reading its I/O counters failed: {error}"),
            }),
        ),
    };
    counters.cpu_ms = stat.cpu_ticks.and_then(ticks_ms);
    let reading = Reading {
        counters,
        resident_bytes: stat
            .resident_pages
            .and_then(|pages| pages.checked_mul(platform::page_bytes()?)),
        read_at_ms: None,
        unavailable,
    };
    (reading, Some(stat))
}

fn ticks_ms(ticks: u64) -> Option<u64> {
    Some(ticks.checked_mul(1000)? / platform::ticks_per_second()?)
}

/// `/proc/<pid>/io`. `read_bytes` and `write_bytes` there are what the
/// storage layer was asked for; `rchar` and `wchar` are what calls moved.
fn parse_io(text: &str) -> Counters {
    let mut counters = Counters::default();
    for line in text.lines() {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        let counter = match name {
            "rchar" => &mut counters.logical_read_bytes,
            "wchar" => &mut counters.logical_write_bytes,
            "syscr" => &mut counters.read_calls,
            "syscw" => &mut counters.write_calls,
            "read_bytes" => &mut counters.storage_read_bytes,
            "write_bytes" => &mut counters.storage_write_bytes,
            "cancelled_write_bytes" => &mut counters.cancelled_write_bytes,
            _ => continue,
        };
        *counter = value.trim().parse().ok();
    }
    counters
}

/// A running process's reading is written again at most this often.
const WRITE_AGAIN_AFTER: Duration = Duration::from_secs(60);

/// Whether a running process's counters have grown enough since they were
/// last written to write them again: by a quarter, and by a mebibyte or a
/// second of processor time. The lines of one process grow with the
/// logarithm of its use, and losing the watcher loses at most the last step.
pub(super) fn worth_writing(written: &Counters, now: &Counters, since: Duration) -> bool {
    let grew = |before: Option<u64>, now: Option<u64>, least: u64| {
        let (before, now) = (before.unwrap_or(0), now.unwrap_or(0));
        now.saturating_sub(before) >= least.max(before / 4)
    };
    since >= WRITE_AGAIN_AFTER
        && (written
            .values()
            .into_iter()
            .zip(now.values())
            .zip(Counters::NAMES)
            .any(|((before, now), name)| name.ends_with("_bytes") && grew(before, now, 1 << 20))
            || grew(written.cpu_ms, now.cpu_ms, 1000))
}
