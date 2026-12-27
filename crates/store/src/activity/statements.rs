//! Opt-in writer measurements. SQL uses placeholders, never expanded bindings.
use super::{
    Arc, Duration, Instant, Mutex, RECORD, Record, Serialize, StatementCounters, WriterTotals,
};
use polylogue_model::LockExt as _;
use rusqlite::Connection;
use std::{cell::Cell, collections::HashMap, sync::OnceLock};

#[derive(Default, Clone, Debug, Serialize)]
pub struct WriterStatement {
    pub sql: String,
    pub executions: u64,
    pub vm_steps: u64,
    pub full_scan_steps: u64,
    pub sorts: u64,
    pub automatic_index_rows: u64,
    pub elapsed_us: u64,
    pub plan: Option<Vec<String>>,
    pub plan_error: Option<String>,
}
/// Wall time to begin a main-database write, including lock acquisition
/// and scheduling delays. Bins are disjoint, with exclusive upper bounds.
#[derive(Clone, Copy, Default, Debug, Serialize)]
pub struct WriteStarts {
    pub under_1_ms: u64,
    pub from_1_to_10_ms: u64,
    pub from_10_to_100_ms: u64,
    pub from_100_to_1000_ms: u64,
    pub at_least_1_s: u64,
    pub max_us: u64,
    pub failed: u64,
}

pub(crate) fn profile_start<T>(begin: impl FnOnce() -> crate::Result<T>) -> crate::Result<T> {
    if WRITER.get().is_none() {
        return begin();
    }
    let start = Instant::now();
    let result = begin();
    let elapsed = micros(start.elapsed());
    RECORD.with(|record| {
        if let Some(detail) = &mut record.state.locked().writer_statements.by_sql {
            let starts = &mut detail.write_starts;
            starts.failed += u64::from(result.is_err());
            starts.max_us = starts.max_us.max(elapsed);
            let bin = match elapsed {
                0..1000 => &mut starts.under_1_ms,
                1000..10_000 => &mut starts.from_1_to_10_ms,
                10_000..100_000 => &mut starts.from_10_to_100_ms,
                100_000..1_000_000 => &mut starts.from_100_to_1000_ms,
                _ => &mut starts.at_least_1_s,
            };
            *bin += 1;
        }
    });
    result
}

#[derive(Default, Debug, Serialize)]
pub struct WriterProfile {
    pub write_starts: WriteStarts,
    pub vm_steps: u64,
    pub full_scan_steps: u64,
    pub busy_wait_us: u64,
    pub busy_retries: u64,
    /// Frames in the log at the last commit, not cumulative bytes.
    pub wal_frames: u64,
    /// Pages read from the database files up to the writer's latest request.
    pub pages_read: u64,
    pub statements: Vec<WriterStatement>,
}
#[derive(Default)]
pub(super) struct WriterStatements {
    pub(super) totals: WriterTotals,
    by_sql: Option<BySql>,
}
#[derive(Default)]
struct BySql {
    write_starts: WriteStarts,
    sql: HashMap<Arc<str>, WriterStatement>,
    pending: Vec<Arc<str>>,
    busy_wait_us: u64,
    busy_retries: u64,
    wal_frames: u64,
    pages_read: u64,
}
// Retain the writer's ordinary activity record through thread shutdown,
// so the caller can read the final transaction as well as intermediate ones.
static WRITER: OnceLock<Mutex<Option<Arc<Record>>>> = OnceLock::new();

pub fn enable_writer_profile() {
    WRITER.get_or_init(Mutex::default);
}

pub(super) fn observe(record: &Arc<Record>) {
    if record.name == crate::writer::WRITER_THREAD
        && let Some(writer) = WRITER.get()
    {
        record.state.locked().writer_statements.by_sql = Some(BySql::default());
        *writer.locked() = Some(Arc::clone(record));
    }
}

pub fn writer_profile() -> WriterProfile {
    let Some(record) = WRITER.get().and_then(|writer| writer.locked().clone()) else {
        return WriterProfile::default();
    };
    let state = record.state.locked();
    let writer = &state.writer_statements;
    let Some(detail) = &writer.by_sql else {
        return WriterProfile::default();
    };
    let mut statements: Vec<_> = detail.sql.values().cloned().collect();
    let vm_steps = writer.totals.vm_steps;
    let write_starts = detail.write_starts;
    let (busy_wait_us, busy_retries) = (detail.busy_wait_us, detail.busy_retries);
    let (wal_frames, pages_read) = (detail.wal_frames, detail.pages_read);
    drop(state);
    statements.sort_by(|a, b| b.vm_steps.cmp(&a.vm_steps).then_with(|| a.sql.cmp(&b.sql)));
    WriterProfile {
        write_starts,
        vm_steps,
        full_scan_steps: statements.iter().map(|s| s.full_scan_steps).sum(),
        busy_wait_us,
        busy_retries,
        wal_frames,
        pages_read,
        statements,
    }
}
fn micros(d: Duration) -> u64 {
    u64::try_from(d.as_micros()).unwrap_or(u64::MAX)
}
impl WriterStatements {
    pub(super) fn record(&mut self, sql: &Arc<str>, work: StatementCounters, since: Instant) {
        self.totals.statements += 1;
        self.totals.vm_steps += u64::from(work.vm_steps);
        let Some(detail) = &mut self.by_sql else {
            return;
        };
        if sql.starts_with("EXPLAIN ") {
            return;
        }
        detail.wal_frames = crate::archive::log_bytes(1);
        let BySql {
            sql: by_sql,
            pending,
            ..
        } = detail;
        let entry = by_sql.entry(Arc::clone(sql)).or_insert_with(|| {
            pending.push(Arc::clone(sql));
            WriterStatement {
                sql: sql.to_string(),
                ..Default::default()
            }
        });
        entry.executions += 1;
        entry.vm_steps += u64::from(work.vm_steps);
        entry.full_scan_steps += u64::from(work.full_scan_steps);
        entry.sorts += u64::from(work.sorts);
        entry.automatic_index_rows += u64::from(work.automatic_index_rows);
        entry.elapsed_us += micros(since.elapsed());
    }
}
// Plan on the same connection, outside the trace callback, to see temporary tables.
pub(super) fn explain(conn: &Connection, sql: &str) -> rusqlite::Result<Vec<String>> {
    let mut stmt = conn.prepare(&format!("EXPLAIN QUERY PLAN {sql}"))?;
    let mut rows = stmt.raw_query();
    let mut details = Vec::new();
    while let Some(row) = rows.next()? {
        details.push(row.get(3)?);
    }
    Ok(details)
}
pub(crate) fn explain_pending(conn: &Connection) {
    if WRITER.get().is_none() {
        return;
    }
    RECORD.with(|record| {
        let pending = {
            let mut state = record.state.locked();
            let Some(detail) = &mut state.writer_statements.by_sql else {
                return;
            };
            detail.pages_read += crate::memory::take_page_reads(conn).unwrap_or(0);
            std::mem::take(&mut detail.pending)
        };
        for sql in pending {
            let plan = explain(conn, &sql);
            let mut state = record.state.locked();
            if let Some(entry) = state
                .writer_statements
                .by_sql
                .as_mut()
                .and_then(|d| d.sql.get_mut(&sql))
            {
                match plan {
                    Ok(rows) => entry.plan = Some(rows),
                    Err(error) => entry.plan_error = Some(error.to_string()),
                }
            }
        }
    });
}
thread_local! {static LIMIT: Cell<Duration>=const {Cell::new(crate::archive::BUSY_TIMEOUT)};}
// Mirror SQLite's busy timeout schedule and include scheduling delay in measured sleep.
fn busy(attempt: i32) -> bool {
    let delays = [1, 2, 5, 10, 15, 20, 25, 25, 25, 50, 50, 100];
    let Ok(n) = usize::try_from(attempt) else {
        crate::log!(warning, "invalid SQLite busy attempt {attempt}");
        return false;
    };
    let used = delays.iter().take(n).sum::<u64>() + n.saturating_sub(delays.len()) as u64 * 100;
    let delay = Duration::from_millis(delays.get(n).copied().unwrap_or(100))
        .min(LIMIT.get().saturating_sub(Duration::from_millis(used)));
    if delay.is_zero() {
        return false;
    }
    let start = Instant::now();
    std::thread::sleep(delay);
    let waited = micros(start.elapsed());
    RECORD.with(|record| {
        if let Some(detail) = &mut record.state.locked().writer_statements.by_sql {
            detail.busy_retries += 1;
            detail.busy_wait_us += waited;
        }
    });
    true
}
pub(crate) fn busy_timeout(conn: &Connection, limit: Duration) -> rusqlite::Result<()> {
    if WRITER.get().is_none() {
        return conn.busy_timeout(limit);
    }
    LIMIT.set(limit);
    conn.busy_handler(Some(busy))
}
