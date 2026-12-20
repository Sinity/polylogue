//! Time spent per stage of capture and catch-up, summed over the process, so
//! a run can say where its time goes instead of only how long it took, with
//! the CPU time of each kind of named thread and the process's memory
//! ([`ProcessCounters`], which `status --details` reports).
//!
//! Pool stages (read, store, parse) run on many threads at once: their sums
//! are thread-seconds and can exceed the wall time. `writer` is the writers'
//! busy time; how the index writer divides it (parse rows, composition,
//! commit) is in its own record, logged when it stops.
use polylogue_model::LockExt as _;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

mod open_reads;
pub use open_reads::{OldestRead, OpenRead, index_log_bytes, oldest_read, set_index_log_bytes};

polylogue_model::stored_names! {
    name, from_name;
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum TimedStage {
        /// Reading input bytes from files or stored blobs (pool threads).
        Read => "read",
        /// Reading archive chain and blob locations, included in read or writer time
        /// when those paths look them up.
        BlobCatalog => "blob_catalog",
        /// Reading and comparing tool-database rows.
        Database => "database",
        /// Hashing and compressing bytes and packing rows for the writer (pool).
        Store => "store",
        /// Running the parser (pool).
        Parse => "parse",
        /// All writer work between receiving a message and returning to its queue.
        Writer => "writer",
        /// Computing session summaries from written rows.
        Summarize => "summarize",
    }
}

static NANOS: [AtomicU64; TimedStage::ALL.len()] =
    [const { AtomicU64::new(0) }; TimedStage::ALL.len()];

impl TimedStage {
    /// Runs on a pool thread, so its sum is thread-seconds.
    pub fn parallel(self) -> bool {
        matches!(
            self,
            TimedStage::Read
                | TimedStage::BlobCatalog
                | TimedStage::Store
                | TimedStage::Parse
                | TimedStage::Database
        )
    }

    fn index(self) -> usize {
        self as usize
    }
}

pub fn add(stage: TimedStage, spent: Duration) {
    NANOS[stage.index()].fetch_add(spent.as_nanos() as u64, Ordering::Relaxed);
}

/// Times `f` as `stage`.
pub fn time<T>(stage: TimedStage, f: impl FnOnce() -> T) -> T {
    let started = Instant::now();
    let out = f();
    add(stage, started.elapsed());
    out
}

/// Seconds per stage since the process started.
pub fn stage_seconds() -> Vec<(TimedStage, f64)> {
    TimedStage::ALL
        .iter()
        .map(|s| (*s, NANOS[s.index()].load(Ordering::Relaxed) as f64 / 1e9))
        .collect()
}

/// Times a stage from its creation until it is dropped, so the time includes
/// the final operation and early returns.
pub struct TimedStageTimer(TimedStage, Instant);
pub fn start_stage(stage: TimedStage) -> TimedStageTimer {
    TimedStageTimer(stage, Instant::now())
}
impl Drop for TimedStageTimer {
    fn drop(&mut self) {
        add(self.0, self.1.elapsed());
    }
}

/// The named threads of one kind since the process started: those running
/// and those that ended, which includes threads shorter than any sampling
/// period would see.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ThreadKind {
    /// The thread name without a trailing worker number
    /// (`polylogue-parse` for `polylogue-parse-3`).
    pub kind: String,
    /// Threads of this kind started, and of them those still running.
    pub started: u64,
    pub running: u64,
    /// Their lifetimes added together, the running ones' so far.
    pub seconds: f64,
    /// CPU seconds and seconds spent runnable but waiting for a CPU, from
    /// the kernel's scheduler statistics; absent where it gives none.
    pub cpu_seconds: Option<f64>,
    pub run_queue_seconds: Option<f64>,
}

struct LiveThread {
    kind: String,
    tid: i32,
    started: Instant,
    scheduled: Option<(u64, u64)>,
}

#[derive(Default)]
struct Ended {
    started: u64,
    seconds: f64,
    cpu_seconds: Option<f64>,
    run_queue_seconds: Option<f64>,
}

struct Threads {
    live: Vec<LiveThread>,
    ended: BTreeMap<String, Ended>,
}

/// Bounded by the kinds of thread and the threads running, however many
/// threads (one per client connection) the process has started.
static THREADS: Mutex<Threads> = Mutex::new(Threads {
    live: Vec::new(),
    ended: BTreeMap::new(),
});

fn kind_of(name: &str) -> &str {
    name.rsplit_once('-')
        .filter(|(kind, n)| {
            !kind.is_empty() && !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())
        })
        .map_or(name, |(kind, _)| kind)
}

/// CPU and run-queue nanoseconds of a thread (`/proc/.../schedstat`).
fn scheduled(path: &str) -> Option<(u64, u64)> {
    let text = std::fs::read_to_string(path).ok()?;
    let mut fields = text.split_whitespace();
    Some((fields.next()?.parse().ok()?, fields.next()?.parse().ok()?))
}

fn add_some(total: &mut Option<f64>, part: Option<f64>) {
    if let Some(part) = part {
        *total = Some(total.unwrap_or(0.0) + part);
    }
}

fn spent(after: Option<(u64, u64)>, before: Option<(u64, u64)>) -> (Option<f64>, Option<f64>) {
    let both = after.zip(before);
    (
        both.map(|(a, b)| a.0.saturating_sub(b.0) as f64 / 1e9),
        both.map(|(a, b)| a.1.saturating_sub(b.1) as f64 / 1e9),
    )
}

/// Records, from now on, the lifetime and CPU time of every thread
/// `polylogue_model::spawn_named` starts ([`threads`]). The binary's `main`
/// calls it once, before it starts any.
pub fn record_threads() {
    polylogue_model::observe_threads(|| Box::new(ThreadGuard::start()));
}

struct ThreadGuard(i32);

impl ThreadGuard {
    #[allow(unsafe_code)]
    fn start() -> Self {
        // SAFETY: gettid takes no arguments and cannot fail.
        let tid = unsafe { libc::gettid() };
        let live = LiveThread {
            kind: kind_of(std::thread::current().name().unwrap_or("unnamed")).to_owned(),
            tid,
            started: Instant::now(),
            scheduled: scheduled("/proc/thread-self/schedstat"),
        };
        THREADS.locked().live.push(live);
        Self(tid)
    }
}

impl Drop for ThreadGuard {
    fn drop(&mut self) {
        let after = scheduled("/proc/thread-self/schedstat");
        let mut threads = THREADS.locked();
        let Some(at) = threads.live.iter().position(|t| t.tid == self.0) else {
            return;
        };
        let live = threads.live.swap_remove(at);
        let (cpu, queue) = spent(after, live.scheduled);
        let ended = threads.ended.entry(live.kind).or_default();
        ended.started += 1;
        ended.seconds += live.started.elapsed().as_secs_f64();
        add_some(&mut ended.cpu_seconds, cpu);
        add_some(&mut ended.run_queue_seconds, queue);
    }
}

/// Every kind of named thread since [`record_threads`], running threads
/// read as they stand now.
pub fn threads() -> Vec<ThreadKind> {
    let (live, mut kinds): (Vec<_>, BTreeMap<String, ThreadKind>) = {
        let threads = THREADS.locked();
        let live: Vec<_> = threads
            .live
            .iter()
            .map(|t| (t.kind.clone(), t.tid, t.started, t.scheduled))
            .collect();
        let ended = threads
            .ended
            .iter()
            .map(|(kind, e)| {
                (
                    kind.clone(),
                    ThreadKind {
                        kind: kind.clone(),
                        started: e.started,
                        running: 0,
                        seconds: e.seconds,
                        cpu_seconds: e.cpu_seconds,
                        run_queue_seconds: e.run_queue_seconds,
                    },
                )
            })
            .collect();
        (live, ended)
    };
    // The files are read outside the lock, which every thread start and
    // end takes.
    for (kind, tid, started, before) in live {
        let (cpu, queue) = spent(
            scheduled(&format!("/proc/self/task/{tid}/schedstat")),
            before,
        );
        let entry = kinds.entry(kind.clone()).or_insert_with(|| ThreadKind {
            kind,
            started: 0,
            running: 0,
            seconds: 0.0,
            cpu_seconds: None,
            run_queue_seconds: None,
        });
        entry.started += 1;
        entry.running += 1;
        entry.seconds += started.elapsed().as_secs_f64();
        add_some(&mut entry.cpu_seconds, cpu);
        add_some(&mut entry.run_queue_seconds, queue);
    }
    kinds.into_values().collect()
}

/// The CPU seconds the whole process has used, threads that ended
/// included: what the threads' records add up against.
pub fn process_cpu_seconds() -> Option<f64> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    // The command, the second field, may hold spaces; the rest follow it.
    let mut fields = stat.rsplit_once(')')?.1.split_whitespace();
    let user: f64 = fields.nth(11)?.parse().ok()?;
    let system: f64 = fields.next()?.parse().ok()?;
    // Linux reports both in ticks of a hundredth of a second.
    Some((user + system) / 100.0)
}

/// The work and resources of the process since it started, as
/// `status --details` reports them.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ProcessCounters {
    /// Seconds per pipeline stage; the pool stages' are thread-seconds.
    pub stage_seconds: BTreeMap<String, f64>,
    /// The named threads by kind.
    pub threads: Vec<ThreadKind>,
    /// CPU seconds of the whole process, ended threads included.
    pub cpu_seconds: Option<f64>,
    /// The read open longest on the index now, which the index log cannot
    /// be copied past.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oldest_read: Option<OldestRead>,
    /// The index log's size after the writer's last commit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index_log_bytes: Option<u64>,
}

impl ProcessCounters {
    pub fn now() -> Self {
        Self {
            stage_seconds: stage_seconds()
                .into_iter()
                .map(|(stage, seconds)| (stage.name().to_owned(), seconds))
                .collect(),
            threads: threads(),
            cpu_seconds: process_cpu_seconds(),
            oldest_read: oldest_read(),
            index_log_bytes: index_log_bytes(),
        }
    }
}

#[cfg(test)]
mod tests;
