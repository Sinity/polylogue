//! The reads open on the index and the size of its log. A read keeps the
//! index log from being copied past the state it started on, so the log
//! grows for as long as the oldest read stays open; status names that read
//! and its thread.
use polylogue_model::LockExt as _;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Bounded by the reads open at once: one per reading thread.
static OPEN: Mutex<BTreeMap<u64, (Instant, String)>> = Mutex::new(BTreeMap::new());
static NEXT: AtomicU64 = AtomicU64::new(0);
/// The index log's bytes after the writer's last commit; `u64::MAX` before
/// it has committed.
static INDEX_LOG_BYTES: AtomicU64 = AtomicU64::new(u64::MAX);

/// One read open on the index, from its start until this is dropped.
#[must_use]
pub struct OpenRead(u64);

impl OpenRead {
    /// Counts a read started now on this thread.
    pub fn begin() -> Self {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let thread = std::thread::current()
            .name()
            .unwrap_or("unnamed")
            .to_owned();
        OPEN.locked().insert(id, (Instant::now(), thread));
        Self(id)
    }
}

impl Drop for OpenRead {
    fn drop(&mut self) {
        OPEN.locked().remove(&self.0);
    }
}

/// The read open longest and the thread it is on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct OldestRead {
    pub thread: String,
    pub seconds: f64,
}

/// The longest-open read, if any is open.
pub fn oldest_read() -> Option<OldestRead> {
    // Ids rise with start time, so the first entry is the oldest.
    let open = OPEN.locked();
    let (_, (started, thread)) = open.first_key_value()?;
    Some(OldestRead {
        thread: thread.clone(),
        seconds: started.elapsed().as_secs_f64(),
    })
}

/// Records the index log's size after a commit (the index writer's).
pub fn set_index_log_bytes(bytes: u64) {
    INDEX_LOG_BYTES.store(bytes, Ordering::Relaxed);
}

/// The index log's size after the writer's last commit, until this
/// process's writer has committed.
pub fn index_log_bytes() -> Option<u64> {
    Some(INDEX_LOG_BYTES.load(Ordering::Relaxed)).filter(|bytes| *bytes != u64::MAX)
}
