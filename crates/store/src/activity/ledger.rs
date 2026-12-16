//! Opt-in writer measurements. SQL uses placeholders, never expanded bindings.
use super::{Arc, Duration, Instant, Mutex, Serialize, StatementCounters};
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
#[derive(Default, Debug, Serialize)]
pub struct WriterLedger {
    pub vm_steps: u64,
    pub full_scan_steps: u64,
    pub busy_wait_us: u64,
    pub busy_retries: u64,
    /// Frames in the log at the last commit, not cumulative bytes.
    pub wal_frames: u64,
    pub statements: Vec<WriterStatement>,
}
#[derive(Default)]
struct Ledger {
    sql: HashMap<Arc<str>, WriterStatement>,
    pending: Vec<Arc<str>>,
    busy_wait_us: u64,
    busy_retries: u64,
    wal_frames: u64,
}
static LEDGER: OnceLock<Mutex<Ledger>> = OnceLock::new();

pub fn enable_writer_ledger() {
    LEDGER.get_or_init(Mutex::default);
}
pub fn writer_ledger() -> WriterLedger {
    let Some(shared) = LEDGER.get() else {
        return WriterLedger::default();
    };
    let ledger = shared.locked();
    let mut statements: Vec<_> = ledger.sql.values().cloned().collect();
    let (busy_wait_us, busy_retries, wal_frames) =
        (ledger.busy_wait_us, ledger.busy_retries, ledger.wal_frames);
    drop(ledger);
    statements.sort_by(|a, b| b.vm_steps.cmp(&a.vm_steps).then_with(|| a.sql.cmp(&b.sql)));
    WriterLedger {
        vm_steps: statements.iter().map(|s| s.vm_steps).sum(),
        full_scan_steps: statements.iter().map(|s| s.full_scan_steps).sum(),
        busy_wait_us,
        busy_retries,
        wal_frames,
        statements,
    }
}
fn micros(d: Duration) -> u64 {
    u64::try_from(d.as_micros()).unwrap_or(u64::MAX)
}
pub(super) fn finished(sql: &Arc<str>, work: StatementCounters, since: Instant) {
    let Some(shared) = LEDGER.get() else { return };
    if sql.starts_with("EXPLAIN ")
        || std::thread::current().name() != Some(crate::writer::WRITER_THREAD)
    {
        return;
    }
    let mut ledger = shared.locked();
    ledger.wal_frames = crate::archive::log_bytes(1);
    let Ledger {
        sql: by_sql,
        pending,
        ..
    } = &mut *ledger;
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
    let Some(shared) = LEDGER.get() else { return };
    let pending = std::mem::take(&mut shared.locked().pending);
    for sql in pending {
        let plan = explain(conn, &sql);
        if let Some(entry) = shared.locked().sql.get_mut(&sql) {
            match plan {
                Ok(rows) => entry.plan = Some(rows),
                Err(error) => entry.plan_error = Some(error.to_string()),
            }
        }
    }
}
thread_local! {static LIMIT: Cell<Duration>=const {Cell::new(crate::archive::BUSY_TIMEOUT)};}
// Mirror SQLite's busy timeout schedule and include scheduling delay in measured sleep.
fn busy(attempt: i32) -> bool {
    let Some(shared) = LEDGER.get() else {
        return false;
    };
    let delays = [1, 2, 5, 10, 15, 20, 25, 25, 25, 50, 50, 100];
    let n = usize::try_from(attempt).unwrap_or_default();
    let used = delays.iter().take(n).sum::<u64>()
        + u64::try_from(n.saturating_sub(delays.len())).unwrap_or_default() * 100;
    let delay = Duration::from_millis(delays.get(n).copied().unwrap_or(100))
        .min(LIMIT.get().saturating_sub(Duration::from_millis(used)));
    if delay.is_zero() {
        return false;
    }
    let start = Instant::now();
    std::thread::sleep(delay);
    let waited = micros(start.elapsed());
    let mut ledger = shared.locked();
    ledger.busy_retries += 1;
    ledger.busy_wait_us += waited;
    true
}
pub(crate) fn busy_timeout(conn: &Connection, limit: Duration) -> rusqlite::Result<()> {
    if LEDGER.get().is_none() {
        return conn.busy_timeout(limit);
    }
    LIMIT.set(limit);
    conn.busy_handler(Some(busy))
}
