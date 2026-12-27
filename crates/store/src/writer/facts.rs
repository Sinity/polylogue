//! What the index writer did since the process started: what status shows
//! and a benchmark reads. The writer logs it when it stops.

use crate::Result;
use polylogue_model::LockExt as _;
use rusqlite::Connection;
use std::cell::Cell;
use std::sync::Mutex;
use std::time::Duration;

/// The index writer's work since the process started.
#[derive(
    Debug,
    Default,
    Clone,
    Copy,
    PartialEq,
    serde::Serialize,
    serde::Deserialize,
    schemars::JsonSchema,
)]
pub struct WriterFacts {
    /// Messages composed from their statements, including work rolled back.
    pub messages: u64,
    /// Sessions whose pending summary was applied and its mark cleared.
    pub summaries_finished: u64,
    /// SQL statements the writer finished, and their virtual machine steps,
    /// up to its last commit.
    pub statements: u64,
    pub vm_steps: u64,
    /// Database pages written to the log.
    pub pages_written: u64,
    #[serde(skip)]
    pub log: IndexLog,
}

/// The index writer's write-ahead log since the daemon started
/// (docs/architecture.md, index commits): what readers kept from being
/// copied into the index and truncated, what that cost, and the units the
/// writer refused and the batches they rolled back.
#[derive(
    Debug,
    Default,
    Clone,
    Copy,
    PartialEq,
    serde::Serialize,
    serde::Deserialize,
    schemars::JsonSchema,
)]
pub struct IndexLog {
    /// Copies of the log a reader on an earlier state of it stopped short.
    pub copies_stopped_short: u64,
    /// Wholly copied logs a reader kept from being truncated.
    pub truncations_refused: u64,
    /// The largest log a committed batch left, in bytes.
    pub largest_log_bytes: u64,
    /// Units of rows the writer refused; not those read again because their
    /// input had grown since it was read.
    #[serde(default)]
    pub units_refused: u64,
    /// Open batches a unit's failure rolled back; catch-up reads their
    /// other units again.
    #[serde(default)]
    pub batches_lost: u64,
    /// Seconds the writer held its work back until the log, past its limit,
    /// was truncated.
    pub held_seconds: f64,
}

static FACTS: Mutex<WriterFacts> = Mutex::new(WriterFacts {
    messages: 0,
    summaries_finished: 0,
    statements: 0,
    vm_steps: 0,
    pages_written: 0,
    log: IndexLog {
        copies_stopped_short: 0,
        truncations_refused: 0,
        largest_log_bytes: 0,
        units_refused: 0,
        batches_lost: 0,
        held_seconds: 0.0,
    },
});

/// The writer's work since the process started.
pub fn facts() -> WriterFacts {
    *FACTS.locked()
}

impl std::fmt::Display for WriterFacts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.messages == 0 {
            return write!(
                f,
                "0 messages, {} statements, {} VM steps, {} pages written",
                self.statements, self.vm_steps, self.pages_written
            );
        }
        let per = |n: u64| n as f64 / self.messages as f64;
        write!(
            f,
            "{} messages, {} statements ({:.1} per message), {} VM steps ({:.0} per message), \
             {} pages written ({:.2} per message)",
            self.messages,
            self.statements,
            per(self.statements),
            self.vm_steps,
            per(self.vm_steps),
            self.pages_written,
            per(self.pages_written),
        )
    }
}

thread_local! {
    /// The writer thread's statement totals at its last commit.
    static COUNTED: Cell<crate::activity::WriterTotals> = Cell::default();
}

/// Records one committed transaction of `conn`, and returns the pages it
/// wrote.
pub(super) fn committed(conn: &Connection) -> u64 {
    let pages = cache_writes(conn).unwrap_or(0);
    let now = crate::activity::writer_statements();
    let before = COUNTED.replace(now);
    let mut facts = FACTS.locked();
    facts.statements += now.statements.saturating_sub(before.statements);
    facts.vm_steps += now.vm_steps.saturating_sub(before.vm_steps);
    facts.pages_written += pages;
    pages
}

pub(super) fn messages_composed(messages: u64) {
    FACTS.locked().messages += messages;
}

/// Records `sessions` whose pending summaries were applied.
pub(super) fn summaries_finished(sessions: u64) {
    FACTS.locked().summaries_finished += sessions;
}

pub(super) fn log_copied(stopped_short: bool) {
    FACTS.locked().log.copies_stopped_short += u64::from(stopped_short);
}

pub(super) fn unit_refused() {
    FACTS.locked().log.units_refused += 1;
}

/// A unit's failure rolled back the open batch it joined.
pub(super) fn batch_lost() {
    FACTS.locked().log.batches_lost += 1;
}

/// A reader kept a wholly copied log from being truncated.
pub(super) fn truncation_refused() {
    FACTS.locked().log.truncations_refused += 1;
}

/// A batch committed leaving a log of `bytes`.
pub(super) fn log_left(bytes: u64) {
    let mut facts = FACTS.locked();
    facts.log.largest_log_bytes = facts.log.largest_log_bytes.max(bytes);
}

/// The writer held its work back for `time` until a log past the limit
/// was truncated.
pub(super) fn log_held(time: Duration) {
    FACTS.locked().log.held_seconds += time.as_secs_f64();
}

/// The pages `conn` has written to its database files since the last call
/// (`SQLITE_DBSTATUS_CACHE_WRITE`).
#[allow(unsafe_code)]
fn cache_writes(conn: &Connection) -> Result<u64> {
    let (mut current, mut highest) = (0, 0);
    // SAFETY: the handle is the live connection's, borrowed for the call;
    // SQLite writes two live int outputs; the status code is a defined
    // constant.
    let status = unsafe {
        rusqlite::ffi::sqlite3_db_status(
            conn.handle(),
            rusqlite::ffi::SQLITE_DBSTATUS_CACHE_WRITE,
            &mut current,
            &mut highest,
            1,
        )
    };
    if status != rusqlite::ffi::SQLITE_OK {
        return Err(crate::StoreError::internal(
            "SQLite did not report the pages the writer wrote",
        ));
    }
    Ok(u64::try_from(current).unwrap_or(0))
}

/// What tests count to show that composition follows what a change reached.
#[cfg(any(test, feature = "fixture"))]
pub mod counted {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// Committed batches of parsed rows.
    pub static BATCHES: Count = Count::new();
    /// Session names taken up for whole composition.
    pub static WHOLE_SESSIONS: Count = Count::new();
    /// Message headers decoded, and full message values read, from content.
    pub static HEADERS_DECODED: Count = Count::new();
    pub static VALUES_READ: Count = Count::new();

    pub struct Count(AtomicU64);

    impl Count {
        const fn new() -> Self {
            Self(AtomicU64::new(0))
        }

        pub fn get(&self) -> u64 {
            self.0.load(Relaxed)
        }

        pub(crate) fn add(&self, n: u64) {
            self.0.fetch_add(n, Relaxed);
        }
    }
}
