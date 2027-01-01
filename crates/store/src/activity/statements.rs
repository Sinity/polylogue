//! Opt-in writer measurements. SQL uses placeholders, never expanded bindings.
use super::{
    Arc, Duration, Instant, Mutex, RECORD, Record, RunningStatement, Serialize, State,
    StatementCounters, WriterTotals,
};
use polylogue_model::LockExt as _;
use rusqlite::{Connection, ffi};
use std::{cell::Cell, collections::HashMap, sync::OnceLock};

/// One SQL text's cost while the writer was doing one thing.
#[derive(Default, Clone, Debug, Serialize)]
pub struct WriterStatement {
    pub sql: String,
    /// What the writer was doing, outermost first, without its subjects.
    pub operation: String,
    /// The product function that ran it first; none in a build without
    /// symbols.
    pub call_site: Option<String>,
    pub executions: u64,
    pub rows_returned: u64,
    /// Rows inserted, updated and deleted, by triggers too. A statement
    /// reset before its end, as one `RETURNING` a single row is, counts none.
    pub rows_changed: u64,
    /// Pages read from the database files, with those of statements run
    /// inside this one.
    pub pages_read: u64,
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

pub(crate) fn all_held(elapsed: Duration) {
    if WRITER.get().is_some() {
        RECORD.with(|record| {
            if let Some(detail) = &mut record.state.locked().writer_statements.by_sql {
                detail.max_all_held_us = detail.max_all_held_us.max(micros(elapsed));
            }
        });
    }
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
    /// Longest interval when a log copy stopped admission of even waited writes.
    pub max_all_held_us: u64,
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
    max_all_held_us: u64,
    statements: HashMap<Key, WriterStatement>,
    /// Each SQL text's plan, or why it has none, once it was asked for.
    plans: HashMap<Arc<str>, Result<Vec<String>, String>>,
    pending: Vec<Arc<str>>,
    busy_wait_us: u64,
    busy_retries: u64,
    wal_frames: u64,
    pages_read: u64,
}
/// A statement's SQL text and what the thread was doing.
type Key = (Arc<str>, Vec<&'static str>);
/// What a statement of a profiled connection starts from.
pub(super) struct Profiled {
    operation: Vec<&'static str>,
    call_site: Option<String>,
    pub(super) rows: u64,
    changes: i64,
    pages: u64,
}
// Retain the writer's ordinary activity record through thread shutdown,
// so the caller can read the final transaction as well as intermediate ones.
static WRITER: OnceLock<Mutex<Option<Arc<Record>>>> = OnceLock::new();

pub fn enable_writer_profile() {
    WRITER.get_or_init(Mutex::default);
}

/// Whether the connections opened from here on report each row.
pub(super) fn profiling() -> bool {
    WRITER.get().is_some()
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
    let mut statements: Vec<_> = detail
        .statements
        .iter()
        .map(|((sql, _), statement)| {
            let mut statement = statement.clone();
            match detail.plans.get(sql) {
                Some(Ok(plan)) => statement.plan = Some(plan.clone()),
                Some(Err(error)) => statement.plan_error = Some(error.clone()),
                None => {}
            }
            statement
        })
        .collect();
    let vm_steps = writer.totals.vm_steps;
    let write_starts = detail.write_starts;
    let max_all_held_us = detail.max_all_held_us;
    let (busy_wait_us, busy_retries) = (detail.busy_wait_us, detail.busy_retries);
    let (wal_frames, pages_read) = (detail.wal_frames, detail.pages_read);
    drop(state);
    statements.sort_by(|a, b| {
        b.vm_steps
            .cmp(&a.vm_steps)
            .then_with(|| (&a.sql, &a.operation).cmp(&(&b.sql, &b.operation)))
    });
    WriterProfile {
        write_starts,
        max_all_held_us,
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
/// The connection's counters a statement's own share is the difference of.
#[allow(unsafe_code)]
fn connection_counters(stmt: *mut ffi::sqlite3_stmt) -> (i64, u64) {
    // SAFETY: called from the statement hook with a live handle, on the
    // thread that uses its connection; both calls only read counters.
    unsafe {
        let db = ffi::sqlite3_db_handle(stmt);
        (
            ffi::sqlite3_total_changes64(db),
            crate::memory::page_reads(db).unwrap_or(0),
        )
    }
}
/// Begins a statement of a writer connection in a profile.
pub(super) fn started(
    state: &State,
    sql: &Arc<str>,
    stmt: *mut ffi::sqlite3_stmt,
) -> Option<Profiled> {
    let detail = state.writer_statements.by_sql.as_ref()?;
    let key = (
        Arc::clone(sql),
        state.doing.iter().map(|entry| entry.what).collect(),
    );
    let call_site = if detail.statements.contains_key(&key) {
        None
    } else {
        call_site(&std::backtrace::Backtrace::force_capture().to_string())
    };
    let (changes, pages) = connection_counters(stmt);
    Some(Profiled {
        operation: key.1,
        call_site,
        rows: 0,
        changes,
        pages,
    })
}
/// The innermost function of the product in a printed backtrace, outside
/// this module and its trace hook. Only its name: a path or line would name
/// the build's directory and change with every edit.
pub(super) fn call_site(backtrace: &str) -> Option<String> {
    let mut lines = backtrace.lines().peekable();
    while let Some(line) = lines.next() {
        let Some((number, name)) = line.trim_start().split_once(": ") else {
            continue;
        };
        if number.parse::<u32>().is_err() {
            continue;
        }
        let path = name.trim_start_matches(['<', '&']);
        if path.starts_with("polylogue") && !path.starts_with("polylogue_store::activity::") {
            // The compiler ends a name with a hash of its own.
            let name = match name.rsplit_once("::h") {
                Some((name, hash)) if hash.len() == 16 => name,
                _ => name,
            };
            return Some(name.to_owned());
        }
        if let Some(site) = lines.peek().and_then(|location| store_site(name, location)) {
            return Some(site);
        }
    }
    None
}

/// Line tables can give just a short function name and a separate source
/// location. Use only the store module's identifiers, never the build root,
/// line number, compiler-generated closures or generic arguments.
fn store_site(name: &str, location: &str) -> Option<String> {
    let name = name.split('<').next()?;
    let path = location.trim_start().strip_prefix("at ")?;
    let relative = path
        .strip_prefix("crates/store/src/")
        .or_else(|| path.rsplit_once("/crates/store/src/").map(|(_, tail)| tail))?;
    let (module, _) = relative.split_once(".rs:")?;
    let identifier = |part: &str| {
        !part.is_empty() && part.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
    };
    if module == "activity"
        || module.starts_with("activity/")
        || !identifier(name)
        || !module.split('/').all(identifier)
    {
        return None;
    }
    let module = module.replace('/', "::");
    Some(format!("polylogue_store::{module}::{name}"))
}
impl WriterStatements {
    pub(super) fn record(
        &mut self,
        running: &mut RunningStatement,
        work: StatementCounters,
        stmt: *mut ffi::sqlite3_stmt,
    ) {
        self.totals.statements += 1;
        self.totals.vm_steps += u64::from(work.vm_steps);
        let Some(detail) = &mut self.by_sql else {
            return;
        };
        let Some(profiled) = running.profiled.take() else {
            return;
        };
        let elapsed = micros(running.since.elapsed());
        detail.wal_frames = crate::archive::log_bytes(1);
        let sql = &running.sql;
        let BySql {
            statements,
            plans,
            pending,
            ..
        } = detail;
        if !plans.contains_key(sql) && !pending.contains(sql) {
            pending.push(Arc::clone(sql));
        }
        let operation = profiled.operation.join(" / ");
        let entry = statements
            .entry((Arc::clone(sql), profiled.operation))
            .or_insert_with(|| WriterStatement {
                sql: sql.to_string(),
                operation,
                call_site: profiled.call_site,
                ..Default::default()
            });
        let (changes, pages) = connection_counters(stmt);
        entry.executions += 1;
        entry.rows_returned += profiled.rows;
        entry.rows_changed += u64::try_from(changes - profiled.changes).unwrap_or(0);
        entry.pages_read += pages.saturating_sub(profiled.pages);
        entry.vm_steps += u64::from(work.vm_steps);
        entry.full_scan_steps += u64::from(work.full_scan_steps);
        entry.sorts += u64::from(work.sorts);
        entry.automatic_index_rows += u64::from(work.automatic_index_rows);
        entry.elapsed_us += elapsed;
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
            let plan = explain(conn, &sql).map_err(|error| error.to_string());
            let mut state = record.state.locked();
            if let Some(detail) = &mut state.writer_statements.by_sql {
                detail.plans.insert(sql, plan);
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
pub(crate) fn busy_timeout(conn: &mut Connection, limit: Duration) -> rusqlite::Result<()> {
    if WRITER.get().is_none() {
        return conn.busy_timeout(limit);
    }
    LIMIT.set(limit);
    conn.busy_handler(Some(busy))
}
