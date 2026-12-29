//! Where threads wait. `perf` records each time the kernel takes a thread
//! off a CPU with the thread's stack, and when it comes back; the time
//! between is the stack's. A thread taken off while it could go on running
//! is counted apart, as preempted.
use super::thread_kind;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashMap};

/// Frames listed per kind of thread.
const LONGEST: usize = 20;

/// One recording: CPU samples by stack, and blocked microseconds by stack.
#[derive(Debug, Default)]
pub struct Recording {
    pub cpu: BTreeMap<String, u64>,
    pub blocked: BTreeMap<String, u64>,
    kinds: BTreeMap<String, Waits>,
    /// Records the kernel could not write. Each can hide a wait.
    pub lost: u64,
}

#[derive(Debug, Default)]
struct Waits {
    cpu_samples: u64,
    switches: u64,
    preempted_us: u64,
    /// Blocked microseconds by what was waited for.
    on: BTreeMap<&'static str, u64>,
}

/// What a blocked stack waits for, told from its kernel frames.
fn waits_for(stack: &str) -> &'static str {
    let any = |names: &[&str]| names.iter().any(|name| stack.contains(name));
    if any(&["nanosleep"]) {
        "sleep"
    } else if any(&["futex"]) {
        "lock or queue"
    } else if any(&[
        "io_schedule",
        "folio_wait",
        "blk_",
        "fsync",
        "btrfs_",
        "ext4_",
    ]) {
        "storage"
    } else if any(&["ep_poll", "do_poll", "do_sys_poll", "do_select"]) {
        "poll"
    } else if any(&["pipe_read", "pipe_write", "unix_stream", "sk_wait", "tcp_"]) {
        "pipe or socket"
    } else {
        "other"
    }
}

/// The first line of a record: `COMM TID SECONDS: EVENT`. The name may hold
/// spaces.
struct Header<'a> {
    comm: String,
    tid: u64,
    ns: u64,
    event: &'a str,
}

fn header(line: &str) -> Option<Header<'_>> {
    let (before, event) = line.split_once(": ")?;
    let words: Vec<&str> = before.split_whitespace().collect();
    let [comm @ .., tid, time] = words.as_slice() else {
        return None;
    };
    let (seconds, fraction) = time.split_once('.')?;
    Some(Header {
        comm: comm.join(" "),
        tid: tid.parse().ok()?,
        ns: seconds.parse::<u64>().ok()? * 1_000_000_000
            + format!("{fraction:0<9}").get(..9)?.parse::<u64>().ok()?,
        event: event.trim(),
    })
}

/// A thread off the CPU: since when, on which stack, and whether it could
/// have gone on.
struct Off {
    since: u64,
    kind: String,
    stack: Option<String>,
    preempted: bool,
}

/// Reads `perf script --ns --show-switch-events --show-lost-events
/// -F comm,tid,time,event,ip,sym`.
pub fn read(lines: impl IntoIterator<Item = String>) -> Result<Recording, String> {
    let mut found = Recording::default();
    let mut off: HashMap<u64, Off> = HashMap::new();
    // The stack of each thread's switch, until the switch itself follows.
    let mut leaving: HashMap<u64, String> = HashMap::new();
    let mut sample: Option<(String, u64, bool)> = None;
    let mut frames: Vec<String> = Vec::new();
    let mut last = 0;
    let end = |found: &mut Recording, off: Off, until: u64| {
        let us = until.saturating_sub(off.since) / 1_000;
        let waits = found.kinds.entry(off.kind.clone()).or_default();
        waits.switches += 1;
        if off.preempted {
            waits.preempted_us += us;
            return;
        }
        let stack = off
            .stack
            .unwrap_or_else(|| format!("{};[unknown]", off.kind));
        *waits.on.entry(waits_for(&stack)).or_default() += us;
        *found.blocked.entry(stack).or_default() += us;
    };
    let finish = |found: &mut Recording,
                  leaving: &mut HashMap<u64, String>,
                  sample: &mut Option<(String, u64, bool)>,
                  frames: &mut Vec<String>| {
        if let Some((kind, tid, switch)) = sample.take() {
            let mut stack = kind.clone();
            for frame in frames.iter().rev() {
                stack.push(';');
                stack.push_str(frame);
            }
            if switch {
                leaving.insert(tid, stack);
            } else {
                found.kinds.entry(kind).or_default().cpu_samples += 1;
                *found.cpu.entry(stack).or_default() += 1;
            }
        }
        frames.clear();
    };
    for line in lines {
        if line.trim().is_empty() {
            finish(&mut found, &mut leaving, &mut sample, &mut frames);
            continue;
        }
        if line.starts_with('\t') {
            frames.push(super::symbol(&line));
            continue;
        }
        finish(&mut found, &mut leaving, &mut sample, &mut frames);
        let record = header(&line).ok_or_else(|| format!("perf script gave {line:?}"))?;
        last = last.max(record.ns);
        let kind = thread_kind(&record.comm);
        if let Some(switch) = record.event.strip_prefix("PERF_RECORD_SWITCH") {
            if switch.trim_start().starts_with("IN") {
                if let Some(was) = off.remove(&record.tid) {
                    end(&mut found, was, record.ns);
                }
                continue;
            }
            let stack = leaving.remove(&record.tid);
            // A thread that ends leaves for good.
            if stack
                .as_ref()
                .is_some_and(|stack| stack.contains(";do_exit;"))
            {
                continue;
            }
            off.insert(
                record.tid,
                Off {
                    since: record.ns,
                    kind,
                    stack,
                    preempted: switch.contains("preempt"),
                },
            );
        } else if record.event.starts_with("PERF_RECORD_LOST") {
            let count = record.event.split_whitespace().last();
            found.lost += count.and_then(|n| n.parse::<u64>().ok()).unwrap_or(1);
        } else if !record.event.starts_with("PERF_RECORD") {
            sample = Some((
                kind,
                record.tid,
                record.event.starts_with("context-switches"),
            ));
        }
    }
    finish(&mut found, &mut leaving, &mut sample, &mut frames);
    // Still waiting when the recording ended.
    for (_, was) in off {
        end(&mut found, was, last);
    }
    Ok(found)
}

impl Recording {
    pub fn merge(&mut self, other: Recording) {
        for (into, from) in [
            (&mut self.cpu, other.cpu),
            (&mut self.blocked, other.blocked),
        ] {
            for (stack, count) in from {
                *into.entry(stack).or_default() += count;
            }
        }
        for (kind, from) in other.kinds {
            let into = self.kinds.entry(kind).or_default();
            into.cpu_samples += from.cpu_samples;
            into.switches += from.switches;
            into.preempted_us += from.preempted_us;
            for (what, us) in from.on {
                *into.on.entry(what).or_default() += us;
            }
        }
        self.lost += other.lost;
    }

    /// Each kind of thread's CPU samples beside its waits, those that
    /// waited longest first.
    pub fn report(&self) -> Value {
        let seconds = |us: u64| us as f64 / 1e6;
        let blocked = |waits: &Waits| waits.on.values().sum::<u64>();
        let mut frames: Map<String, Value> =
            super::ranked_kinds(&self.blocked, LONGEST, "blocked_us")
                .into_iter()
                .filter_map(|mut kind| {
                    let name = kind["kind"].as_str()?.to_owned();
                    Some((name, kind["total"].take()))
                })
                .collect();
        let mut kinds: Vec<_> = self.kinds.iter().collect();
        kinds.sort_by_key(|(name, waits)| (std::cmp::Reverse(blocked(waits)), *name));
        json!({
            "lost_records": self.lost,
            "thread_kinds": kinds.into_iter().map(|(name, waits)| json!({
                "kind": name,
                "cpu_samples": waits.cpu_samples,
                "switches": waits.switches,
                "blocked_seconds": seconds(blocked(waits)),
                "preempted_seconds": seconds(waits.preempted_us),
                "waiting_for": waits.on.iter()
                    .map(|(what, us)| ((*what).to_owned(), json!(seconds(*us))))
                    .collect::<Map<_, _>>(),
                "frames": frames.remove(name).unwrap_or_else(|| json!([])),
            })).collect::<Vec<_>>(),
        })
    }

    /// Fails unless the planted program's sleep (`super::planted`) shows as
    /// blocked and not as CPU, and its spinning the other way round.
    pub fn check_planted(&self) -> Result<(), String> {
        let of = |kind: &str| {
            let waits = self.kinds.get(kind);
            let slept = waits.and_then(|w| w.on.get("sleep")).copied();
            (waits.map_or(0, |w| w.cpu_samples), slept.unwrap_or(0))
        };
        let (sleeper, spinner) = (of("sleep"), of("spin"));
        // The kernel starts the clock just before the thread leaves.
        let slept = super::PLANTED_SLEEP.as_micros() as u64 * 99 / 100;
        if sleeper.1 < slept || sleeper.0 > 10 {
            return Err(format!(
                "a planted sleep of {slept} us shows as {} us blocked and {} CPU samples",
                sleeper.1, sleeper.0
            ));
        }
        if spinner.0 < 50 || spinner.1 > 0 {
            return Err(format!(
                "a planted loop shows as {} CPU samples and {} us asleep",
                spinner.0, spinner.1
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
