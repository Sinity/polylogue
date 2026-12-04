//! The index writer's record of its own work (layout/WRITE-PATH.md section
//! 7, measurement 2): per parse transaction the messages, rows changed,
//! statements and virtual machine steps, pages written to the log, and the
//! time spent writing parse rows, composing and committing; per checkpoint
//! the pages copied and the time it took. The totals since the process
//! started are kept here ([`record`]) and logged when the writer stops, so a
//! benchmark run reads where the writer's time went from the product itself.

use crate::Result;
use polylogue_model::LockExt as _;
use rusqlite::Connection;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// The index writer's work since the process started.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct WriterRecord {
    /// Index transactions the writer committed.
    pub transactions: u64,
    /// Those of them that were batches holding parsed rows.
    pub batches: u64,
    /// Pages written to the log by each kind of transaction ([`Wrote`]).
    pub pages_by: [u64; 5],
    /// Transactions of each kind.
    pub commits_by: [u64; 5],
    /// Batches by what ended them ([`Ended`]).
    pub batches_ended: [u64; 7],
    /// Groups of parsed rows written, each a unit inside a transaction.
    pub units: u64,
    /// Messages the transactions stated.
    pub messages: u64,
    /// Messages composed into session rows on the writer thread. Until
    /// composition moves to the parse workers (WRITE-PATH step 5) that is
    /// every composed message.
    pub composed_messages: u64,
    /// Rows inserted, updated or deleted.
    pub rows: u64,
    /// SQL statements the writer thread finished, and their virtual machine
    /// steps.
    pub statements: u64,
    pub vm_steps: u64,
    /// Of those, the statements and steps writing the chains' parse rows
    /// (the rest compose, pair, mark summaries and commit).
    pub parse_statements: u64,
    pub parse_vm_steps: u64,
    /// Database pages the transactions wrote to the log.
    pub pages_written: u64,
    /// Time writing the chains' parse rows.
    pub parse_rows: Duration,
    /// Time composing session rows, pairing calls and marking summaries due.
    pub compose: Duration,
    /// Time committing.
    pub commit: Duration,
    /// Of the messages written, those a plan composed from their own parse
    /// alone: inserted with nothing read back for them.
    pub planned_messages: u64,
    /// Events inserted with their step as its plan found only it to state
    /// them.
    pub planned_events: u64,
    /// Parts written from the plan their worker made, and parts whose plan
    /// was made again on the writer because a session or message it was
    /// made from had been written since its read (or no worker made one).
    pub plans_taken: u64,
    pub plans_made_again: u64,
    /// Message rows shared with the parser after the writer rechecked a plan.
    pub reused_planned_messages: u64,
    /// Parse steps whose messages went in with multi-row inserts, and those
    /// written row by row (a step placing messages before or among stored
    /// ones, or restating stored ones).
    pub batched_steps: u64,
    pub per_row_steps: u64,
    /// Content groups decompressed on the writer thread and on the summary
    /// workers: mostly reading back content a transaction just wrote, which
    /// the write path is to keep in its decoded form instead.
    pub writer_decodes: u64,
    pub summary_decodes: u64,
    /// Session summary runs (folds) and the session rows they read: a run
    /// resumes from the session's saved state, so the rows read follow what
    /// changed, not the session's length.
    pub folds: u64,
    pub fold_rows: u64,
    /// Folds and rows read on spare parse workers, included in the totals.
    pub borrowed_folds: u64,
    pub borrowed_fold_rows: u64,
    /// Checkpoints of the index's log, the pages they copied into the index
    /// file and their time.
    pub checkpoints: u64,
    pub checkpoint_pages: u64,
    pub checkpoint_time: Duration,
}

static RECORD: Mutex<WriterRecord> = Mutex::new(WriterRecord {
    transactions: 0,
    batches: 0,
    pages_by: [0; 5],
    commits_by: [0; 5],
    batches_ended: [0; 7],
    units: 0,
    messages: 0,
    composed_messages: 0,
    rows: 0,
    statements: 0,
    vm_steps: 0,
    parse_statements: 0,
    parse_vm_steps: 0,
    pages_written: 0,
    parse_rows: Duration::ZERO,
    compose: Duration::ZERO,
    commit: Duration::ZERO,
    planned_messages: 0,
    planned_events: 0,
    plans_taken: 0,
    plans_made_again: 0,
    reused_planned_messages: 0,
    batched_steps: 0,
    per_row_steps: 0,
    writer_decodes: 0,
    summary_decodes: 0,
    folds: 0,
    fold_rows: 0,
    borrowed_folds: 0,
    borrowed_fold_rows: 0,
    checkpoints: 0,
    checkpoint_pages: 0,
    checkpoint_time: Duration::ZERO,
});

/// The writer's work since the process started.
pub fn record() -> WriterRecord {
    *RECORD.locked()
}

impl WriterRecord {
    /// One line for the log: totals and the figures per message the write
    /// path design predicts (statements, steps and pages per message).
    pub fn line(&self) -> String {
        let per = |n: u64| n as f64 / self.messages.max(1) as f64;
        format!(
            "{} transactions, {} batches, {} groups of parsed rows, {} messages ({} inserted as planned, {} composed on the writer; \
             {} events inserted as planned; {} plans taken, {} made again on the writer, {} prepared messages reused), {} rows, \
             {} statements ({:.1} per message, {:.1} writing parse rows), \
             {} VM steps ({:.0} per message, {:.0} writing parse rows), \
             {} pages written ({:.2} per message); parse rows {:.3} s, compose {:.3} s, \
             commit {:.3} s; {} steps batched, {} row by row; content groups decoded on the writer {} ({:.2} per message), \
             for summaries {}; {} folds read {} session rows; \
             {} borrowed folds read {} rows; \
             {} checkpoints copied {} pages in {:.3} s; \
             pages by transaction: {} in {} batches, {} in {} of summaries alone, \
             {} in {} of search settles alone, {} in {} following the archive, {} in {} others; \
             batches ended by: {} a reader, {} a request, {} a sender, {} nothing coming, \
             {} no catch-up in them, {} their size or age, {} no group arriving",
            self.transactions,
            self.batches,
            self.units,
            self.messages,
            self.planned_messages,
            self.composed_messages,
            self.planned_events,
            self.plans_taken,
            self.plans_made_again,
            self.reused_planned_messages,
            self.rows,
            self.statements,
            per(self.statements),
            per(self.parse_statements),
            self.vm_steps,
            per(self.vm_steps),
            per(self.parse_vm_steps),
            self.pages_written,
            per(self.pages_written),
            self.parse_rows.as_secs_f64(),
            self.compose.as_secs_f64(),
            self.commit.as_secs_f64(),
            self.batched_steps,
            self.per_row_steps,
            self.writer_decodes,
            per(self.writer_decodes),
            self.summary_decodes,
            self.folds,
            self.fold_rows,
            self.borrowed_folds,
            self.borrowed_fold_rows,
            self.checkpoints,
            self.checkpoint_pages,
            self.checkpoint_time.as_secs_f64(),
            self.pages_by[0],
            self.commits_by[0],
            self.pages_by[1],
            self.commits_by[1],
            self.pages_by[2],
            self.commits_by[2],
            self.pages_by[3],
            self.commits_by[3],
            self.pages_by[4],
            self.commits_by[4],
            self.batches_ended[0],
            self.batches_ended[1],
            self.batches_ended[2],
            self.batches_ended[3],
            self.batches_ended[4],
            self.batches_ended[5],
            self.batches_ended[6],
        )
    }
}

/// Measures one parse transaction on the writer's connection, from before
/// its first statement to after its commit.
pub(super) struct TransactionMeter {
    changes: u64,
    statements: crate::activity::WriterStatements,
    parse_statements: crate::activity::WriterStatements,
    phase_start: Instant,
    parse_rows: Duration,
    compose: Duration,
}

impl TransactionMeter {
    /// Starts measuring; the connection's page commit number starts again.
    pub(super) fn start(conn: &Connection) -> Self {
        PLANNED.with(|planned| planned.set(0));
        Self {
            changes: conn.total_changes(),
            statements: crate::activity::writer_statements(),
            parse_statements: crate::activity::WriterStatements::default(),
            phase_start: Instant::now(),
            parse_rows: Duration::ZERO,
            compose: Duration::ZERO,
        }
    }

    /// The parse rows are written; composition starts.
    pub(super) fn parse_rows_written(&mut self) {
        self.parse_rows = self.phase_start.elapsed();
        let now = crate::activity::writer_statements();
        self.parse_statements = crate::activity::WriterStatements {
            statements: now.statements - self.statements.statements,
            vm_steps: now.vm_steps - self.statements.vm_steps,
        };
        self.phase_start = Instant::now();
    }

    /// Composition is done; the commit starts.
    pub(super) fn composed(&mut self) {
        self.compose = self.phase_start.elapsed();
        self.phase_start = Instant::now();
    }

    /// The transaction committed with `messages` stated and `composed`
    /// composed: its figures join the record.
    /// The unit's rows are written; its pages are counted when the
    /// transaction holding it commits ([`committed`]).
    pub(super) fn written(self, conn: &Connection, messages: u64, composed: u64) {
        let statements = crate::activity::writer_statements();
        let mut record = RECORD.locked();
        let planned = PLANNED.with(|planned| planned.take());
        record.units += 1;
        record.messages += messages;
        record.composed_messages += composed.saturating_sub(planned);
        record.planned_messages += planned;
        record.rows += conn.total_changes().saturating_sub(self.changes);
        record.statements += statements.statements - self.statements.statements;
        record.vm_steps += statements.vm_steps - self.statements.vm_steps;
        record.parse_statements += self.parse_statements.statements;
        record.parse_vm_steps += self.parse_statements.vm_steps;
        record.parse_rows += self.parse_rows;
        record.compose += self.compose;
    }
}

/// An index transaction of the writer committed after `commit` of commit
/// time: the pages it wrote to the log since the commit before it, whatever
/// wrote them (parsed rows, summaries, search settles), are counted here.
pub(super) fn committed(conn: &Connection, commit: Duration, wrote: Wrote) {
    let pages = cache_writes(conn, true).unwrap_or(0);
    let mut record = RECORD.locked();
    record.transactions += 1;
    record.batches += u64::from(wrote == Wrote::Batch);
    record.pages_by[wrote as usize] += pages;
    record.commits_by[wrote as usize] += 1;
    record.pages_written += pages;
    record.commit += commit;
}

/// Records one content group decompression, when it runs on the writer or
/// the summary thread.
/// What a transaction of the writer held: a batch of parsed rows (with the
/// summary writes and search settles that joined it), or one of these alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum Wrote {
    Batch = 0,
    Summaries = 1,
    SearchSettles = 2,
    ArchiveFollowed = 3,
    #[default]
    Other = 4,
}

/// What ended a batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Ended {
    /// Somebody waits to read its rows, or the writer stops.
    Reader = 0,
    /// A message that needs committed rows or writes a transaction of its
    /// own (a flush, a summary pass a caller waits for, a recompute step).
    Request = 1,
    /// A sender waits for the commit, or a group brought no rows, and the
    /// queue was drained.
    Sender = 2,
    /// The parse pool had nothing more in flight.
    NothingComing = 3,
    /// It held no catch-up group.
    NotHeld = 4,
    /// It covered enough rows, bytes or time.
    Full = 5,
    /// No group had come for a while.
    Idle = 6,
}

pub(super) fn batch_ended(by: Ended) {
    RECORD.locked().batches_ended[by as usize] += 1;
}

pub(crate) fn content_decoded() {
    if FOLD_DECODES.with(|count| {
        count.get().is_some_and(|n| {
            count.set(Some(n + 1));
            true
        })
    }) {
        return;
    }
    let thread = std::thread::current();
    match thread.name() {
        Some(super::WRITER_THREAD) => RECORD.locked().writer_decodes += 1,
        Some(super::derive_thread::THREAD) => RECORD.locked().summary_decodes += 1,
        _ => {}
    }
}

thread_local! {
    /// Count a fold's decodes locally so workers need not share a lock per block.
    static FOLD_DECODES: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
    /// Messages inserted from plans in the transaction being formed.
    static PLANNED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

pub(crate) fn records_summary<T>(work: impl FnOnce() -> T) -> T {
    FOLD_DECODES.with(|count| {
        count.set(Some(0));
        let output = work();
        RECORD.locked().summary_decodes += count.replace(None).expect("fold decode count");
        output
    })
}

/// Records messages inserted from a plan in the transaction being formed.
pub(crate) fn planned(messages: u64) {
    PLANNED.with(|planned| planned.set(planned.get() + messages));
}

/// Records events inserted as planned.
pub(crate) fn planned_events(events: u64) {
    RECORD.locked().planned_events += events;
}

/// Records whether a part was written from its worker's plan (`taken`) or
/// from one made again on the writer.
pub(crate) fn plan(taken: bool) {
    let mut record = RECORD.locked();
    if taken {
        record.plans_taken += 1;
    } else {
        record.plans_made_again += 1;
    }
}

pub(crate) fn reused_planned_messages(messages: u64) {
    RECORD.locked().reused_planned_messages += messages;
}

/// Records how a parse step's messages were written.
pub(crate) fn message_step(batched: bool) {
    let mut record = RECORD.locked();
    if batched {
        record.batched_steps += 1;
    } else {
        record.per_row_steps += 1;
    }
}

/// Records one summary run that read `rows` session rows.
pub(crate) fn folded(rows: u64) {
    let borrowed = FOLD_DECODES.with(|count| count.get().is_some());
    let mut record = RECORD.locked();
    record.folds += 1;
    record.fold_rows += rows;
    if borrowed {
        record.borrowed_folds += 1;
        record.borrowed_fold_rows += rows;
    }
}

/// Records one checkpoint of the index's log.
pub(super) fn checkpointed(pages: u64, time: Duration) {
    let mut record = RECORD.locked();
    record.checkpoints += 1;
    record.checkpoint_pages += pages;
    record.checkpoint_time += time;
}

/// The pages `conn` has written to its database files since the counter was
/// last reset (`SQLITE_DBSTATUS_CACHE_WRITE`); `reset` starts it again.
#[allow(unsafe_code)]
fn cache_writes(conn: &Connection, reset: bool) -> Result<u64> {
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
            i32::from(reset),
        )
    };
    if status != rusqlite::ffi::SQLITE_OK {
        return Err(crate::StoreError::internal(
            "SQLite did not report the pages the writer wrote",
        ));
    }
    Ok(u64::try_from(current).unwrap_or(0))
}
