//! What each long-lived thread is doing now and which SQL statements it is
//! running, held in memory so `status` can show it without a reader or a
//! lock on anything busy.
//!
//! Each thread has one record, made on its first use and registered in a
//! process-wide list; `status` reads every record ([`threads`]). A thread
//! says what it is doing with [`doing`] (or [`doing_on`] with a subject such
//! as an operation or an input); the returned guard takes the entry away
//! when dropped. Entries nest: a writer catching up shows the catch-up and
//! the step inside it. [`progressed`] marks progress inside long work; a
//! new entry counts as progress too.
//!
//! The statements come from SQLite's own trace hook, installed on the
//! connections the store opens ([`trace_statements`]): a statement's start
//! adds it to the record of the thread running it and its end removes it.
//! A statement that ran longer than [`SLOW_STATEMENT`] is logged with its
//! counters for that execution. The hook finds the record through a
//! thread-local; each connection runs on one thread at a time.
//!
//! A background thread that follows commits also keeps what each of its
//! statements cost in total ([`keep_statements`]): work it repeats after
//! every commit is never slow enough to be logged.
//!
//! It lives in the store beside the log, for the same reason: the store is
//! the lowest crate whose threads run in the daemon.
use polylogue_model::LockExt as _;
use rusqlite::ffi;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::fmt;
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

/// A statement running at least this long is logged when it ends.
pub const SLOW_STATEMENT: Duration = Duration::from_secs(1);

/// Completed slow statements, grouped by connection and SQL text.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SlowStatement {
    pub connection: String,
    pub sql: String,
    pub count: u64,
    pub at: polylogue_model::Timestamp,
    pub seconds: f64,
    pub longest_seconds: f64,
    pub thread: String,
    pub operation: Option<String>,
}

static SLOW: Mutex<std::collections::VecDeque<SlowStatement>> =
    Mutex::new(std::collections::VecDeque::new());

/// The latest hundred distinct slow statements, oldest first.
pub fn slow_statements() -> Vec<SlowStatement> {
    SLOW.locked().iter().cloned().collect()
}

fn finished_slow_statement(connection: &str, sql: &str, measured: Duration) {
    let operation = RECORD
        .try_with(|record| {
            record
                .state
                .locked()
                .doing
                .last()
                .map(|work| match &work.subject {
                    Some(subject) => format!("{}: {subject}", work.what),
                    None => work.what.to_owned(),
                })
        })
        .ok()
        .flatten();
    // Like the journal log, completed statements carry the time they ended.
    let Some(at) = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .and_then(|since| i64::try_from(since.as_millis()).ok())
        .and_then(polylogue_model::Timestamp::from_unix_ms)
    else {
        return;
    };
    let mut statements = SLOW.locked();
    let previous = statements
        .iter()
        .position(|statement| statement.connection == connection && statement.sql == sql)
        .and_then(|at| statements.remove(at));
    let seconds = measured.as_secs_f64();
    let count = previous.as_ref().map_or(1, |statement| statement.count + 1);
    let longest_seconds = previous
        .as_ref()
        .map_or(seconds, |statement| statement.longest_seconds.max(seconds));
    if statements.len() == 100 {
        statements.pop_front();
    }
    statements.push_back(SlowStatement {
        connection: connection.to_owned(),
        sql: sql.to_owned(),
        count,
        at,
        seconds,
        longest_seconds,
        thread: std::thread::current()
            .name()
            .unwrap_or("unnamed")
            .to_owned(),
        operation,
    });
}

/// One thread's activity as `status` shows it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Thread {
    /// The thread's name.
    pub name: String,
    /// What it is doing, outermost first; empty while it is idle.
    pub doing: Vec<ThreadActivity>,
    /// Seconds since it last made progress; none while it is idle.
    pub seconds_since_progress: Option<f64>,
    /// The SQL statements it is running, longest first.
    pub statements: Vec<Statement>,
    /// State of commit-following work, including failures while idle.
    pub worker: Option<follow::Worker>,
}

/// One thing a thread is doing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ThreadActivity {
    pub what: String,
    /// What it is done to or for: an operation, a build step, an input.
    pub subject: Option<String>,
    /// Seconds since it began.
    pub seconds: f64,
}

/// A SQL statement a thread is running.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Statement {
    /// The connection it runs on: `writer`, `archive writer` or `reader`.
    pub connection: String,
    /// Its SQL text, whitespace runs as single spaces.
    pub sql: String,
    /// Seconds since it started.
    pub seconds: f64,
}

/// The connections whose statements are traced.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Connection {
    /// A write connection to `index.db` or for setup.
    Writer,
    /// A writer's connection to one archive file.
    ArchiveWriter,
    /// A read-only connection.
    Reader,
}

impl Connection {
    const NAMES: [&'static str; 3] = ["writer", "archive writer", "reader"];
}

struct Record {
    name: String,
    state: Mutex<State>,
}

struct State {
    worker: Option<follow::Worker>,
    /// Statements this thread finished on a writer connection, and their
    /// virtual machine steps: the index writer's record of its transactions
    /// reads them before and after each one ([`writer_statements`]).
    writer_statements: statements::WriterStatements,
    /// What the statements of a thread that keeps them cost.
    kept: Option<kept::Kept>,
    doing: Vec<ActivityEntry>,
    next_entry: u64,
    last_progress: Instant,
    statements: Vec<RunningStatement>,
}

struct ActivityEntry {
    id: u64,
    what: &'static str,
    subject: Option<Cow<'static, str>>,
    since: Instant,
}

struct RunningStatement {
    /// The statement's handle: it tells two statements with the same text
    /// apart.
    key: usize,
    connection: &'static str,
    sql: Arc<str>,
    since: Instant,
    counters_at_start: StatementCounters,
    /// Kept while the writer is profiled.
    profiled: Option<statements::Profiled>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StatementCounters {
    full_scan_steps: u32,
    sorts: u32,
    automatic_index_rows: u32,
    vm_steps: u32,
}

impl StatementCounters {
    #[allow(unsafe_code)]
    fn read(stmt: *mut ffi::sqlite3_stmt) -> Self {
        // SAFETY: called from the statement hook with a live handle.
        let status = |op| unsafe { ffi::sqlite3_stmt_status(stmt, op, 0) } as u32;
        // SQLite keeps unsigned counters, even though its API returns int.
        Self {
            full_scan_steps: status(ffi::SQLITE_STMTSTATUS_FULLSCAN_STEP),
            sorts: status(ffi::SQLITE_STMTSTATUS_SORT),
            automatic_index_rows: status(ffi::SQLITE_STMTSTATUS_AUTOINDEX),
            vm_steps: status(ffi::SQLITE_STMTSTATUS_VM_STEP),
        }
    }

    fn since(self, start: Self) -> Self {
        Self {
            full_scan_steps: self.full_scan_steps.wrapping_sub(start.full_scan_steps),
            sorts: self.sorts.wrapping_sub(start.sorts),
            automatic_index_rows: self
                .automatic_index_rows
                .wrapping_sub(start.automatic_index_rows),
            vm_steps: self.vm_steps.wrapping_sub(start.vm_steps),
        }
    }
}

impl fmt::Display for StatementCounters {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} full-scan steps, {} sorts, {} automatic-index rows, {} virtual machine steps",
            self.full_scan_steps, self.sorts, self.automatic_index_rows, self.vm_steps,
        )
    }
}

static THREADS: Mutex<Vec<Weak<Record>>> = Mutex::new(Vec::new());

thread_local! {
    static RECORD: Arc<Record> = register();
}

fn register() -> Arc<Record> {
    let current = std::thread::current();
    let name = current
        .name()
        .map_or_else(|| format!("{:?}", current.id()), str::to_owned);
    let record = Arc::new(Record {
        name,
        state: Mutex::new(State {
            worker: None,
            writer_statements: statements::WriterStatements::default(),
            kept: None,
            doing: Vec::new(),
            next_entry: 0,
            last_progress: Instant::now(),
            statements: Vec::new(),
        }),
    });
    statements::observe(&record);
    let mut threads = THREADS.locked();
    threads.retain(|thread| thread.strong_count() > 0);
    threads.push(Arc::downgrade(&record));
    record
}

/// Something the current thread is doing, until dropped.
#[must_use = "the entry ends when the guard is dropped"]
pub struct ActivityGuard {
    record: Arc<Record>,
    id: u64,
}

impl Drop for ActivityGuard {
    fn drop(&mut self) {
        self.record
            .state
            .locked()
            .doing
            .retain(|entry| entry.id != self.id);
    }
}

/// Records that the current thread is doing `what`.
pub fn doing(what: &'static str) -> ActivityGuard {
    begin(what, None)
}

/// Records that the current thread is doing `what` to or for `subject`.
pub fn doing_on(what: &'static str, subject: impl Into<Cow<'static, str>>) -> ActivityGuard {
    begin(what, Some(subject.into()))
}

fn begin(what: &'static str, subject: Option<Cow<'static, str>>) -> ActivityGuard {
    let record = RECORD.with(Arc::clone);
    let id = {
        let mut state = record.state.locked();
        let id = state.next_entry;
        state.next_entry += 1;
        let now = Instant::now();
        state.last_progress = now;
        state.doing.push(ActivityEntry {
            id,
            what,
            subject,
            since: now,
        });
        id
    };
    ActivityGuard { record, id }
}

/// Records that the current thread made progress in what it is doing.
pub fn progressed() {
    // During TLS destruction there is no live activity record to update.
    RECORD
        .try_with(|record| record.state.locked().last_progress = Instant::now())
        .ok();
}

/// Every other thread that is doing something or running a statement for
/// at least `statements_over`, by name, with those statements. The calling
/// thread is reading this, so it is left out.
pub fn threads(statements_over: Duration) -> Vec<Thread> {
    let caller = RECORD.try_with(Arc::as_ptr).ok();
    let records: Vec<Arc<Record>> = THREADS
        .locked()
        .iter()
        .filter_map(Weak::upgrade)
        .filter(|record| Some(Arc::as_ptr(record)) != caller)
        .collect();
    let now = Instant::now();
    let seconds = |since: Instant| now.saturating_duration_since(since).as_secs_f64();
    let mut threads: Vec<Thread> = records
        .iter()
        .filter_map(|record| {
            let state = record.state.locked();
            let mut statements: Vec<(Instant, Statement)> = state
                .statements
                .iter()
                .filter(|running| now.saturating_duration_since(running.since) >= statements_over)
                .map(|running| {
                    (
                        running.since,
                        Statement {
                            connection: running.connection.to_owned(),
                            sql: running.sql.to_string(),
                            seconds: seconds(running.since),
                        },
                    )
                })
                .collect();
            if state.doing.is_empty()
                && statements.is_empty()
                && state
                    .worker
                    .as_ref()
                    .is_none_or(|worker| matches!(worker, follow::Worker::Running))
            {
                return None;
            }
            let doing = state
                .doing
                .iter()
                .map(|entry| ThreadActivity {
                    what: entry.what.to_owned(),
                    subject: entry.subject.as_ref().map(|subject| subject.to_string()),
                    seconds: seconds(entry.since),
                })
                .collect();
            let seconds_since_progress =
                (!state.doing.is_empty()).then(|| seconds(state.last_progress));
            let worker = state.worker.clone();
            drop(state);
            statements.sort_by_key(|(since, _)| *since);
            for (_, statement) in &mut statements {
                statement.sql = single_spaced(&statement.sql);
            }
            Some(Thread {
                name: record.name.clone(),
                worker,
                doing,
                seconds_since_progress,
                statements: statements
                    .into_iter()
                    .map(|(_, statement)| statement)
                    .collect(),
            })
        })
        .collect();
    threads.sort_by(|a, b| a.name.cmp(&b.name));
    threads
}

fn single_spaced(sql: &str) -> String {
    sql.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// How many statements the running thread has finished on writer
/// connections, and their virtual machine steps, since it started.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WriterTotals {
    pub statements: u64,
    pub vm_steps: u64,
}

/// The running thread's writer totals so far.
pub(crate) fn writer_statements() -> WriterTotals {
    RECORD
        .try_with(|record| record.state.locked().writer_statements.totals)
        .unwrap_or_default()
}

/// Traces the statements `conn` runs into the running thread's record.
///
/// The hook is SQLite's own, not rusqlite's wrapper, which converts each
/// statement's SQL text to UTF-8 on every execution: the writer runs
/// hundreds of thousands of statements a second, some with kilobytes of
/// text. The text is read once per prepared statement, kept by the
/// connection's [`ConnectionTrace`], and shared by every execution.
#[allow(unsafe_code)]
pub(crate) fn trace_statements(conn: &rusqlite::Connection, connection: Connection) {
    // SAFETY: the handle is open for the call; the trace state is the
    // connection's client data, which SQLite frees when it closes the
    // connection, after the last callback, so the pointer passed to the
    // hook lives as long as the hook can be called.
    unsafe {
        let db = conn.handle();
        let mut state =
            ffi::sqlite3_get_clientdata(db, TRACE_STATE.as_ptr()).cast::<ConnectionTrace>();
        if state.is_null() {
            state = Box::into_raw(Box::new(ConnectionTrace {
                connection,
                texts: std::collections::HashMap::new(),
                #[cfg(test)]
                texts_read: 0,
            }));
            ffi::sqlite3_set_clientdata(
                db,
                TRACE_STATE.as_ptr(),
                state.cast(),
                Some(drop_trace_state),
            );
        } else {
            // Another hook may have run statements in between (a request's
            // cost trace replaces this one), so a kept text could name a
            // statement since finalized.
            (*state).connection = connection;
            (*state).texts.clear();
        }
        let mut events = ffi::SQLITE_TRACE_STMT | ffi::SQLITE_TRACE_PROFILE;
        if matches!(connection, Connection::Writer) && statements::profiling() {
            events |= ffi::SQLITE_TRACE_ROW;
        }
        ffi::sqlite3_trace_v2(db, events as std::ffi::c_uint, Some(traced), state.cast());
    }
}

/// The client-data name of a connection's [`ConnectionTrace`].
const TRACE_STATE: &std::ffi::CStr = c"polylogue.activity.trace";

/// Prepared statements' texts kept per connection before the map starts over.
const KEPT_TEXTS: usize = 4096;

/// What the statement hook keeps for one connection.
struct ConnectionTrace {
    connection: Connection,
    /// The SQL text of each prepared statement seen, by its handle.
    texts: std::collections::HashMap<usize, Arc<str>>,
    /// How many times a statement's text was read from SQLite.
    #[cfg(test)]
    texts_read: u64,
}

impl ConnectionTrace {
    /// The text of `stmt`, read from SQLite only for a statement not seen
    /// before. A handle is reused once its statement is finalized, and a
    /// statement's first execution reports its start before SQLite counts
    /// the run, so a run count of zero marks a statement new at that handle.
    #[allow(unsafe_code)]
    fn text_of(&mut self, stmt: *mut ffi::sqlite3_stmt) -> Option<Arc<str>> {
        let key = stmt as usize;
        // SAFETY: the hook is called with a live statement handle.
        let runs = unsafe { ffi::sqlite3_stmt_status(stmt, ffi::SQLITE_STMTSTATUS_RUN, 0) };
        if runs != 0
            && let Some(text) = self.texts.get(&key)
        {
            return Some(Arc::clone(text));
        }
        let text = statement_text(stmt)?;
        #[cfg(test)]
        {
            self.texts_read += 1;
        }
        if self.texts.len() >= KEPT_TEXTS {
            self.texts.clear();
        }
        self.texts.insert(key, Arc::clone(&text));
        Some(text)
    }
}

#[allow(unsafe_code)]
unsafe extern "C" fn drop_trace_state(state: *mut std::ffi::c_void) {
    // SAFETY: SQLite passes back the pointer `trace_statements` boxed.
    drop(unsafe { Box::from_raw(state.cast::<ConnectionTrace>()) });
}

/// The SQL text SQLite keeps for `stmt`; none for a statement without text.
#[allow(unsafe_code)]
fn statement_text(stmt: *mut ffi::sqlite3_stmt) -> Option<Arc<str>> {
    // SAFETY: the handle is live; SQLite keeps the text for its life.
    let text = unsafe {
        let sql = ffi::sqlite3_sql(stmt);
        if sql.is_null() {
            return None;
        }
        std::ffi::CStr::from_ptr(sql)
    };
    let text: Arc<str> = text.to_string_lossy().into();
    (!text.is_empty()).then_some(text)
}

#[allow(unsafe_code)]
unsafe extern "C" fn traced(
    event: std::ffi::c_uint,
    state: *mut std::ffi::c_void,
    stmt: *mut std::ffi::c_void,
    detail: *mut std::ffi::c_void,
) -> std::ffi::c_int {
    // SQLite calls this through C. Tracing must not unwind across the ABI.
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: `state` is the connection's trace state and its
        // callbacks run on the one thread using the connection.
        let state = unsafe { &mut *state.cast::<ConnectionTrace>() };
        let stmt = stmt.cast::<ffi::sqlite3_stmt>();
        match event {
            ffi::SQLITE_TRACE_STMT => statement_started(state, stmt),
            ffi::SQLITE_TRACE_ROW => statement_gave_row(stmt),
            ffi::SQLITE_TRACE_PROFILE => {
                // SAFETY: PROFILE's detail points at the run's nanoseconds.
                let nanos = unsafe { *detail.cast::<i64>() };
                let measured = Duration::from_nanos(u64::try_from(nanos).unwrap_or_default());
                statement_ended(state, stmt, measured, report_slow_statement);
            }
            _ => {}
        }
    }))
    .ok();
    0
}

/// A statement began: it joins the running thread's record. SQLite also
/// reports the start of a trigger's subprogram, and of a statement run
/// inside another one, under the statement's own handle.
fn statement_started(state: &mut ConnectionTrace, stmt: *mut ffi::sqlite3_stmt) {
    let Some(sql) = state.text_of(stmt) else {
        return;
    };
    let key = stmt as usize;
    let connection = Connection::NAMES[state.connection as usize];
    let writer = matches!(state.connection, Connection::Writer);
    // A statement during TLS destruction has no thread record to join.
    RECORD
        .try_with(|record| {
            let mut state = record.state.locked();
            // A trigger's subprogram reports its statement again.
            if state.statements.iter().any(|running| running.key == key) {
                return;
            }
            let profiled = writer
                .then(|| statements::started(&state, &sql, stmt))
                .flatten();
            state.statements.push(RunningStatement {
                key,
                connection,
                sql,
                since: Instant::now(),
                // SQLite calls STMT from OP_Init before adding this run's
                // VM steps. Cached handles keep the preceding runs' totals.
                counters_at_start: StatementCounters::read(stmt),
                profiled,
            });
        })
        .ok();
}

/// A profiled statement returned a row.
fn statement_gave_row(stmt: *mut ffi::sqlite3_stmt) {
    let key = stmt as usize;
    RECORD
        .try_with(|record| {
            let mut state = record.state.locked();
            let running = state.statements.iter_mut().find(|r| r.key == key);
            if let Some(profiled) = running.and_then(|running| running.profiled.as_mut()) {
                profiled.rows += 1;
            }
        })
        .ok();
}

/// A statement ended after `measured`: it leaves the record, and a slow one
/// is reported with its counters for this run.
fn statement_ended(
    state: &mut ConnectionTrace,
    stmt: *mut ffi::sqlite3_stmt,
    measured: Duration,
    report: impl FnOnce(&str, &str, Duration, Option<StatementCounters>),
) {
    let key = stmt as usize;
    let writer = matches!(state.connection, Connection::Writer);
    let running = RECORD
        .try_with(|record| {
            let mut state = record.state.locked();
            let at = state
                .statements
                .iter()
                .position(|running| running.key == key)?;
            let mut running = state.statements.swap_remove(at);
            if writer {
                // PROFILE sees the run's final VM steps.
                let work = StatementCounters::read(stmt).since(running.counters_at_start);
                state.writer_statements.record(&mut running, work, stmt);
            }
            if let Some(kept) = &mut state.kept {
                let work = StatementCounters::read(stmt).since(running.counters_at_start);
                kept.add(&running.sql, work, measured);
            }
            Some((running.sql, running.counters_at_start))
        })
        .ok()
        .flatten();
    // SQLite's own measure, to the millisecond, saves reading the clock
    // again.
    if measured >= SLOW_STATEMENT {
        // A statement SQLite profiles without reporting its start (EXPLAIN)
        // has its text read here, as rarely as slow statements end.
        let (sql, start) = match running {
            Some((sql, start)) => (Some(sql), Some(start)),
            None => (statement_text(stmt), None),
        };
        let Some(sql) = sql else {
            return;
        };
        // PROFILE sees the VM steps that SQLite added at the end of
        // sqlite3VdbeExec. Read final counters only for slow runs.
        let counters = start.map(|start| StatementCounters::read(stmt).since(start));
        report(
            Connection::NAMES[state.connection as usize],
            &single_spaced(&sql),
            measured,
            counters,
        );
    }
}

fn report_slow_statement(
    connection: &str,
    sql: &str,
    measured: Duration,
    counters: Option<StatementCounters>,
) {
    finished_slow_statement(connection, sql, measured);
    let counters = counters.as_ref().map_or(
        &"statement counters unavailable" as &dyn fmt::Display,
        |counts| counts,
    );
    crate::log!(
        progress,
        "slow statement on a {connection} connection: {:.1} s, {counters}: {sql}",
        measured.as_secs_f64(),
    );
}

pub mod follow;
mod kept;
pub(crate) use kept::keeps_statements;
pub use kept::{KeptStatement, KeptStatements, keep_statements, kept_statements};
pub(crate) mod statements;
pub use statements::{
    WriteStarts, WriterProfile, WriterStatement, enable_writer_profile, writer_profile,
};
pub mod pace;
mod stages;
pub use stages::{STALLED_AFTER, Stage, StageHandle, Unit, names, stages};

#[cfg(test)]
mod tests;

/// Sets the commit-following worker state on the current thread.
pub(crate) fn worker(worker: follow::Worker) {
    RECORD.with(|record| record.state.locked().worker = Some(worker));
}
