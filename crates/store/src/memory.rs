//! The fixed sizes of the process's caches and work in flight, and what each
//! uses now (`status --details`).
//!
//! No size depends on the machine's memory or the cgroup's allowance: the
//! process needs the same on a small and a large machine, and a machine
//! with more memory leaves the rest to the kernel's page cache, which it can
//! take back under pressure. A SQLite page cache is private anonymous
//! memory that can only be swapped once filled, so the caches hold a working
//! set and no more. These are initial values; each changes only with a
//! paired measurement that shows the benefit.
//!
//! The parse workers are as many as the usable cores (and the read pool's
//! connections, [`READ_POOL`]); their inputs are bounded by
//! [`PARSE_IN_FLIGHT`], so more workers share the same bytes rather than
//! add to them.
use polylogue_model::LockExt as _;
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

/// The serving index writer's page cache: an append touches the tail pages
/// of the append-ordered tables and a few hash-ordered leaves per message.
pub const INDEX_WRITER_CACHE: u64 = 64 << 20;
/// The index writer while the index fills from empty, a private replacement
/// beside the serving writer included: random inserts into the keyed indexes
/// read pages back once these no longer fit.
pub const INDEX_FILL_CACHE: u64 = 2 << 30;
/// Each archive file writer's page cache: small transactions that probe a
/// few unique indexes.
pub const ARCHIVE_WRITER_CACHE: u64 = 32 << 20;
/// Each search and summary connection beside the index writer:
/// reads of a few sessions' rows at a time.
pub const SEARCH_CACHE: u64 = 16 << 20;
/// The read pool's page caches together, divided between its connections.
pub const READ_POOL: u64 = 256 << 20;
/// Input bytes being parsed and held for the writer: a task that does not
/// fit waits.
pub const PARSE_IN_FLIGHT: u64 = 512 << 20;
/// Composed message values a writer batch keeps from its parses, so that
/// composition need not read them back.
pub const PREPARED_VALUES: usize = 256 << 20;
/// Summary work in flight, estimated per input row before a fold starts.
pub const SUMMARY_WORK: u64 = 256 << 20;
/// The page caches together of the workers that read the index at the end
/// of a fill nobody reads and in the summary pass after it.
pub const AFTER_FILL_CACHES: u64 = 256 << 20;
/// The first summary pass after an unread fill borrows part of the fill
/// cache. Reducing the serving cache should release memory to the system,
/// without growing the work in flight. A session larger than the allowance
/// is folded alone.
pub const AFTER_FILL_WORK: u64 = 1280 << 20;
const _: () = assert!(INDEX_WRITER_CACHE + AFTER_FILL_CACHES + AFTER_FILL_WORK <= INDEX_FILL_CACHE);
/// Decoded groups retain their former quarter of the resident budget.
pub const RESIDENT: u64 = 128 << 20;

/// `bytes` as a page-cache size in MiB.
pub(crate) const fn mib(bytes: u64) -> i64 {
    (bytes >> 20) as i64
}

/// One budgeted component as `status --details` shows it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Component {
    pub name: String,
    /// Its fixed size; absent for one that grows with what the archive holds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit_bytes: Option<u64>,
    /// What it holds now; absent when that is not measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub used_bytes: Option<u64>,
}

/// What a component holds now: sampled by the thread that owns it, or
/// computed when status asks.
enum Use {
    Sampled(AtomicU64),
    Probed(Box<dyn Fn() -> Option<u64> + Send + Sync>),
}

/// A component registered with an archive's open; it leaves the report when
/// its owner drops it.
pub struct Part {
    name: &'static str,
    limit: AtomicU64,
    used: Use,
}

const UNKNOWN: u64 = u64::MAX;

impl std::fmt::Debug for Part {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Part")
            .field("name", &self.name)
            .field("limit", &self.limit)
            .finish_non_exhaustive()
    }
}

impl Part {
    /// Sets its limit, as a writer whose index has filled returns to the
    /// serving size.
    pub(crate) fn set_limit(&self, bytes: u64) {
        self.limit.store(bytes, Ordering::Relaxed);
    }

    /// Records the page cache `conn` holds, on the thread that owns `conn`.
    pub(crate) fn sample_cache(&self, conn: &Connection) {
        if let Use::Sampled(used) = &self.used {
            used.store(cache_used(conn).unwrap_or(UNKNOWN), Ordering::Relaxed);
        }
    }

    fn component(&self) -> Component {
        let used = match &self.used {
            Use::Sampled(used) => {
                Some(used.load(Ordering::Relaxed)).filter(|&used| used != UNKNOWN)
            }
            Use::Probed(probe) => probe(),
        };
        Component {
            name: self.name.to_owned(),
            limit_bytes: Some(self.limit.load(Ordering::Relaxed)),
            used_bytes: used,
        }
    }
}

/// The components of one archive open.
#[derive(Debug, Default)]
pub(crate) struct Registry {
    parts: Mutex<Vec<Weak<Part>>>,
}

impl Registry {
    fn add(&self, part: Part) -> Arc<Part> {
        let part = Arc::new(part);
        let mut parts = self.parts.locked();
        parts.retain(|part| part.strong_count() > 0);
        parts.push(Arc::downgrade(&part));
        part
    }

    /// A component whose owner samples its use ([`Part::sample_cache`]).
    pub(crate) fn sampled(&self, name: &'static str, limit: u64) -> Arc<Part> {
        self.add(Part {
            name,
            limit: AtomicU64::new(limit),
            used: Use::Sampled(AtomicU64::new(UNKNOWN)),
        })
    }

    fn report(&self) -> Vec<Component> {
        let parts: Vec<Arc<Part>> = self
            .parts
            .locked()
            .iter()
            .filter_map(Weak::upgrade)
            .collect();
        parts.iter().map(|part| part.component()).collect()
    }
}

impl crate::Archive {
    /// Registers a component whose use `probe` computes when status asks;
    /// it is reported while the returned handle lives.
    pub fn track_memory(
        &self,
        name: &'static str,
        limit: u64,
        probe: impl Fn() -> Option<u64> + Send + Sync + 'static,
    ) -> Arc<Part> {
        self.state.memory.add(Part {
            name,
            limit: AtomicU64::new(limit),
            used: Use::Probed(Box::new(probe)),
        })
    }

    /// Every budgeted component of this open with its limit and, where it is
    /// measured, its use: the registered ones, then the fixed sizes whose
    /// use is not measured.
    pub fn memory(&self) -> Vec<Component> {
        let mut components = self.state.memory.report();
        components.extend(
            [
                ("read pool page caches together", READ_POOL),
                ("search connection page cache, each", SEARCH_CACHE),
                (
                    "prepared message values per writer batch",
                    PREPARED_VALUES as u64,
                ),
                ("summary work in flight", SUMMARY_WORK),
            ]
            .map(|(name, limit_bytes)| Component {
                name: name.to_owned(),
                limit_bytes: Some(limit_bytes),
                used_bytes: None,
            }),
        );
        components
    }
}

/// `SQLITE_DBSTATUS_CACHE_USED`: the page cache `conn` holds, every attached
/// database included.
fn cache_used(conn: &Connection) -> Option<u64> {
    db_status(conn, rusqlite::ffi::SQLITE_DBSTATUS_CACHE_USED, false)
}

/// `SQLITE_DBSTATUS_CACHE_MISS`: the pages `conn` read from its database
/// files, every attached one included, since this was last asked.
pub(crate) fn take_page_reads(conn: &Connection) -> Option<u64> {
    db_status(conn, rusqlite::ffi::SQLITE_DBSTATUS_CACHE_MISS, true)
}

/// Temporary tables and external sorts written to disk by this connection.
#[cfg(test)]
pub(crate) fn take_temp_writes(conn: &Connection) -> u64 {
    db_status(conn, rusqlite::ffi::SQLITE_DBSTATUS_TEMPBUF_SPILL, true)
        .expect("bundled SQLite counts temporary writes")
}

/// The pages read as [`take_page_reads`] counts them, without starting the
/// count over.
///
/// # Safety
/// `db` is an open connection the calling thread uses.
#[allow(unsafe_code)]
pub(crate) unsafe fn page_reads(db: *mut rusqlite::ffi::sqlite3) -> Option<u64> {
    // SAFETY: the caller's promise.
    unsafe { status_of(db, rusqlite::ffi::SQLITE_DBSTATUS_CACHE_MISS, false) }
}

/// One counter of `conn`, set back to 0 when `reset`.
#[allow(unsafe_code)]
fn db_status(conn: &Connection, counter: i32, reset: bool) -> Option<u64> {
    // SAFETY: the handle belongs to `conn`, which outlives the call, and the
    // calling thread owns the connection.
    unsafe { status_of(conn.handle(), counter, reset) }
}

/// # Safety
/// `db` is an open connection the calling thread uses.
#[allow(unsafe_code)]
unsafe fn status_of(db: *mut rusqlite::ffi::sqlite3, counter: i32, reset: bool) -> Option<u64> {
    let (mut current, mut highest) = (0, 0);
    // SAFETY: the caller's promise; the call only reads and resets counters.
    let code = unsafe {
        rusqlite::ffi::sqlite3_db_status(db, counter, &mut current, &mut highest, i32::from(reset))
    };
    (code == rusqlite::ffi::SQLITE_OK)
        .then(|| u64::try_from(current).ok())
        .flatten()
}

/// Sizes an index writer's page cache for whether its index is filling from
/// empty, returning the size.
pub(crate) fn size_index_writer(index: &Connection) -> crate::Result<u64> {
    let filling = crate::index::file::IndexStart::recorded(index)?.is_some();
    let bytes = if filling {
        INDEX_FILL_CACHE
    } else {
        INDEX_WRITER_CACHE
    };
    index.pragma_update(None, "cache_size", -(mib(bytes) * 1024))?;
    Ok(bytes)
}

#[cfg(test)]
mod tests;
