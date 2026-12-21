//! What an append costs the index writer, by the size of the session it
//! appends to: for each committed batch whose new message rows all went to
//! one session that already had messages, its SQLite virtual machine steps,
//! pages read and rows written per appended message, kept in fixed bins per
//! session-size bucket since the process started. A cost that grows with
//! the session's length shows as medians rising from bucket to bucket.
//!
//! The batch is the unit measured: its parse units, composition, summary
//! marks and commit, from the first unit's start to the commit. Batches
//! whose new rows went to several sessions are counted but not attributed:
//! their work cannot be divided between the sessions.

use polylogue_model::LockExt as _;
use rusqlite::{Connection, OptionalExtension as _};
use serde::{Deserialize, Serialize};
use std::sync::Mutex;

/// The session-size buckets: messages the session had before the batch.
pub const BUCKETS: [&str; 6] = ["1-10", "10-100", "100-1k", "1k-10k", "10k-100k", "100k+"];

/// Bins per doubling of a figure per message (one plus the figure): a bin
/// is about 9% wide, so a median read from them is within about 4.5%.
const PER_DOUBLING: f64 = 8.0;
/// Up to about 2^40 per message.
const BINS: usize = 320;

/// The bucket of a session that had `messages` before: none for an empty
/// or new session.
pub fn bucket(messages: u64) -> Option<usize> {
    (messages > 0).then(|| (messages.ilog10() as usize).min(BUCKETS.len() - 1))
}

fn bin(per_message: f64) -> usize {
    ((1.0 + per_message.max(0.0)).log2() * PER_DOUBLING)
        .floor()
        .clamp(0.0, (BINS - 1) as f64) as usize
}

/// The figures per message bin `index` holds: from the first up to the
/// second.
pub fn bin_range(index: usize) -> (f64, f64) {
    let edge = |i: usize| (i as f64 / PER_DOUBLING).exp2() - 1.0;
    (edge(index), edge(index + 1))
}

/// The median of binned figures, `(lowest, highest, count)` per bin in
/// ascending order: the geometric middle (of one plus the figure) of the
/// bin holding the middle observation.
pub fn median(bins: &[(f64, f64, u64)]) -> Option<f64> {
    let count: u64 = bins.iter().map(|(_, _, n)| n).sum();
    if count == 0 {
        return None;
    }
    let middle = count.div_ceil(2);
    let mut seen = 0;
    for &(low, high, n) in bins {
        seen += n;
        if seen >= middle {
            return Some(((1.0 + low) * (1.0 + high)).sqrt() - 1.0);
        }
    }
    None
}

#[derive(Clone, Copy)]
struct Distribution {
    total: u64,
    bins: [u64; BINS],
}

impl Distribution {
    const EMPTY: Self = Self {
        total: 0,
        bins: [0; BINS],
    };

    fn add(&mut self, amount: u64, messages: u64) {
        self.total += amount;
        self.bins[bin(amount as f64 / messages as f64)] += 1;
    }

    fn report(&self) -> PerMessage {
        let bins: Vec<(f64, f64, u64)> = self
            .bins
            .iter()
            .enumerate()
            .filter(|(_, n)| **n > 0)
            .map(|(i, n)| {
                let (low, high) = bin_range(i);
                (low, high, *n)
            })
            .collect();
        PerMessage {
            total: self.total,
            median: median(&bins),
            bins,
        }
    }
}

#[derive(Clone, Copy)]
struct Bucket {
    batches: u64,
    messages: u64,
    vm_steps: Distribution,
    pages_read: Distribution,
    rows_written: Distribution,
}

impl Bucket {
    const EMPTY: Self = Self {
        batches: 0,
        messages: 0,
        vm_steps: Distribution::EMPTY,
        pages_read: Distribution::EMPTY,
        rows_written: Distribution::EMPTY,
    };
}

struct Costs {
    buckets: [Bucket; BUCKETS.len()],
    several_sessions: u64,
    new_sessions: u64,
}

static COSTS: Mutex<Costs> = Mutex::new(Costs {
    buckets: [Bucket::EMPTY; BUCKETS.len()],
    several_sessions: 0,
    new_sessions: 0,
});

/// A figure per appended message over the batches of one bucket.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PerMessage {
    /// The counter added over the batches: with the bucket's `messages`
    /// it gives the mean per message.
    pub total: u64,
    /// The median over the batches of each one's figure per appended
    /// message, read from `bins`.
    pub median: Option<f64>,
    /// The batches by their figure per message: `[lowest, highest,
    /// batches]` for each bin holding any, lowest first. Two reports'
    /// bins subtract to the batches between them.
    pub bins: Vec<(f64, f64, u64)>,
}

/// The batches that appended to sessions of one size.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AppendBucket {
    /// The messages the sessions had before: `1-10`, `10-100`, `100-1k`,
    /// `1k-10k`, `10k-100k` or `100k+`.
    pub session_messages: String,
    pub batches: u64,
    /// Message rows the batches appended.
    pub messages: u64,
    pub vm_steps: PerMessage,
    /// Pages the writer's connection looked up in its page cache, found
    /// there or read from the files.
    pub pages_read: PerMessage,
    /// Rows inserted, updated or deleted, by triggers too.
    pub rows_written: PerMessage,
}

/// The index writer's append cost since the process started.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AppendCost {
    /// The buckets any batch appended to, smallest sessions first.
    pub buckets: Vec<AppendBucket>,
    /// Batches whose new message rows went to more than one session.
    pub several_sessions: u64,
    /// Batches whose new message rows went to one session without a
    /// message count before: new, or its summary not yet computed.
    pub new_sessions: u64,
}

/// The append cost since the process started.
pub fn append_cost() -> AppendCost {
    let costs = COSTS.locked();
    AppendCost {
        buckets: costs
            .buckets
            .iter()
            .zip(BUCKETS)
            .filter(|(bucket, _)| bucket.batches > 0)
            .map(|(bucket, name)| AppendBucket {
                session_messages: name.to_owned(),
                batches: bucket.batches,
                messages: bucket.messages,
                vm_steps: bucket.vm_steps.report(),
                pages_read: bucket.pages_read.report(),
                rows_written: bucket.rows_written.report(),
            })
            .collect(),
        several_sessions: costs.several_sessions,
        new_sessions: costs.new_sessions,
    }
}

/// The writer's counters at one point: its steps, the rows it changed and
/// the pages it looked up.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(in crate::writer) struct Counters {
    vm_steps: u64,
    rows: u64,
    pages: u32,
}

impl Counters {
    /// Read on the writer's thread, for its connection `conn`.
    pub(in crate::writer) fn now(conn: &Connection) -> Self {
        Self {
            vm_steps: crate::activity::writer_statements().vm_steps,
            rows: conn.total_changes(),
            pages: page_lookups(conn),
        }
    }
}

/// The cost of one batch between two readings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Work {
    pub vm_steps: u64,
    pub pages_read: u64,
    pub rows_written: u64,
}

impl Work {
    fn between(start: Counters, end: Counters) -> Self {
        Self {
            vm_steps: end.vm_steps.saturating_sub(start.vm_steps),
            // SQLite keeps the page counters in 32 bits.
            pages_read: u64::from(end.pages.wrapping_sub(start.pages)),
            rows_written: end.rows.saturating_sub(start.rows),
        }
    }
}

/// Where a batch's new message rows went.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Appended {
    /// To one session that had `before` messages: `messages` of them.
    One { before: u64, messages: u64 },
    /// To one session with no message count before.
    New,
    /// To several sessions.
    Several,
}

/// Counts one committed batch.
pub(crate) fn add(appended: Appended, work: Work) {
    let mut costs = COSTS.locked();
    match appended {
        Appended::Several => costs.several_sessions += 1,
        Appended::New => costs.new_sessions += 1,
        Appended::One { before, messages } => {
            let (Some(index), true) = (bucket(before), messages > 0) else {
                costs.new_sessions += 1;
                return;
            };
            let bucket = &mut costs.buckets[index];
            bucket.batches += 1;
            bucket.messages += messages;
            bucket.vm_steps.add(work.vm_steps, messages);
            bucket.pages_read.add(work.pages_read, messages);
            bucket.rows_written.add(work.rows_written, messages);
        }
    }
}

/// The message rows that exist before a batch composes: those after it
/// are the batch's new rows.
pub(in crate::writer) fn last_message(conn: &Connection) -> Option<i64> {
    conn.prepare_cached("SELECT coalesce(max(pk), 0) FROM message")
        .and_then(|mut statement| statement.query_row([], |row| row.get(0)))
        .ok()
}

/// Where the message rows after `last` went, once their batch committed.
/// One aggregate over the new rows, and one session row.
pub(in crate::writer) fn appended(
    conn: &Connection,
    last: i64,
) -> rusqlite::Result<Option<Appended>> {
    let (first, other, messages): (Option<i64>, Option<i64>, u64) = conn
        .prepare_cached(
            "SELECT min(session_pk), max(session_pk), count(*) FROM message WHERE pk > ?1",
        )?
        .query_row([last], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?;
    let session = match (first, other) {
        (Some(first), Some(other)) if first == other => first,
        (Some(_), Some(_)) => return Ok(Some(Appended::Several)),
        _ => return Ok(None),
    };
    let before: Option<i64> = conn
        .prepare_cached("SELECT message_count FROM session WHERE pk = ?1")?
        .query_row([session], |row| row.get(0))
        .optional()?
        .flatten();
    Ok(Some(match before {
        Some(before) if before > 0 => Appended::One {
            before: before as u64,
            messages,
        },
        _ => Appended::New,
    }))
}

/// The batch that started at `start` committed with `last` the message
/// rows before it composed; counted when its new rows went to sessions.
pub(in crate::writer) fn committed(conn: &Connection, start: Counters, last: Option<i64>) {
    let work = Work::between(start, Counters::now(conn));
    if let Some(Ok(Some(appended))) = last.map(|last| appended(conn, last)) {
        add(appended, work);
    }
}

/// Page cache lookups of `conn`, found or read, over its attached
/// databases.
#[allow(unsafe_code)]
fn page_lookups(conn: &Connection) -> u32 {
    let read = |op| {
        let (mut current, mut highest) = (0, 0);
        // SAFETY: the handle is the live connection's, borrowed for the
        // call; SQLite writes two live int outputs; the status code is a
        // defined constant, and nothing is reset.
        let status = unsafe {
            rusqlite::ffi::sqlite3_db_status(conn.handle(), op, &mut current, &mut highest, 0)
        };
        if status == rusqlite::ffi::SQLITE_OK {
            current as u32
        } else {
            0
        }
    };
    read(rusqlite::ffi::SQLITE_DBSTATUS_CACHE_HIT)
        .wrapping_add(read(rusqlite::ffi::SQLITE_DBSTATUS_CACHE_MISS))
}

#[cfg(test)]
mod tests;
