//! The index writer's record of its own work: per parse transaction the messages, rows changed,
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
    /// Messages composed from every statement of them on the writer
    /// thread: those something else also states, or whose own statement
    /// changed.
    pub composed_messages: u64,
    /// Sessions composed whole as a batch ended, once for each batch that
    /// named them.
    pub sessions_composed_whole: u64,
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
    /// Of the messages stated, those that went straight onto a new row as
    /// their own statement shows them: inserted with nothing read back.
    pub inserted_messages: u64,
    /// Content groups decompressed on the writer thread and on the summary
    /// workers: mostly reading back content a transaction just wrote, which
    /// the write path is to keep in its decoded form instead.
    pub writer_decodes: u64,
    pub summary_decodes: u64,
    pub message_reads: MessageReadWork,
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
    /// Copies a reader on an earlier state of the log stopped short of its
    /// end, wholly copied logs a reader kept from being truncated, the
    /// largest log a batch left, and how long the writer held its work
    /// back for a log past [`crate::archive::LOG_LIMIT_BYTES`].
    pub copies_stopped_short: u64,
    pub truncations_refused: u64,
    pub largest_log_bytes: u64,
    pub log_held: Duration,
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
    sessions_composed_whole: 0,
    rows: 0,
    statements: 0,
    vm_steps: 0,
    parse_statements: 0,
    parse_vm_steps: 0,
    pages_written: 0,
    parse_rows: Duration::ZERO,
    compose: Duration::ZERO,
    commit: Duration::ZERO,
    inserted_messages: 0,
    writer_decodes: 0,
    summary_decodes: 0,
    message_reads: MessageReadWork {
        header_decodes: 0,
        header_hits: 0,
        header_evictions: 0,
        peak_header_charge: 0,
        full_values: 0,
    },
    folds: 0,
    fold_rows: 0,
    borrowed_folds: 0,
    borrowed_fold_rows: 0,
    checkpoints: 0,
    checkpoint_pages: 0,
    checkpoint_time: Duration::ZERO,
    copies_stopped_short: 0,
    truncations_refused: 0,
    largest_log_bytes: 0,
    log_held: Duration::ZERO,
});

/// The writer's work since the process started.
pub fn record() -> WriterRecord {
    *RECORD.locked()
}

/// Message content work during statement reduction.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct MessageReadWork {
    /// Header decodes attempted, including uncached claims.
    pub header_decodes: u64,
    pub header_hits: u64,
    pub header_evictions: u64,
    /// Highest estimated retained header memory within one composition pass.
    pub peak_header_charge: u64,
    /// Preparations of a full message value, including sparse alternatives.
    pub full_values: u64,
}

pub(super) fn message_reads(work: MessageReadWork) {
    if work != MessageReadWork::default() {
        let mut record = RECORD.locked();
        let stored = &mut record.message_reads;
        stored.header_decodes += work.header_decodes;
        stored.header_hits += work.header_hits;
        stored.header_evictions += work.header_evictions;
        stored.peak_header_charge = stored.peak_header_charge.max(work.peak_header_charge);
        stored.full_values += work.full_values;
    }
}

impl WriterRecord {
    /// One line for the log: totals and the figures per message the write
    /// path design predicts (statements, steps and pages per message).
    pub fn line(&self) -> String {
        let per = |n: u64| n as f64 / self.messages.max(1) as f64;
        format!(
            "{} transactions, {} batches, {} groups of parsed rows, {} messages ({} inserted as stated, {} composed on the writer), {} rows, \
             {} statements ({:.1} per message, {:.1} writing parse rows), \
             {} VM steps ({:.0} per message, {:.0} writing parse rows), \
             {} pages written ({:.2} per message), {} sessions composed whole; parse rows {:.3} s, compose {:.3} s, \
             commit {:.3} s; content groups decoded on the writer {} ({:.2} per message), \
             for summaries {}; message headers {} decoded, {} reused, {} evicted, peak charge {} bytes; \
             {} full message values prepared; {} folds read {} session rows; \
             {} borrowed folds read {} rows; \
             {} checkpoints copied {} pages in {:.3} s, {} stopped short by a reader, \
             {} truncations refused by a reader, largest log {} bytes, work held {:.3} s for the log; \
             pages by transaction: {} in {} batches, {} in {} of summaries alone, \
             {} in {} of search settles alone, {} in {} following the archive, {} in {} others; \
             batches ended by: {} a reader, {} a request, {} a sender, {} nothing coming, \
             {} no catch-up in them, {} their size or age, {} no group arriving",
            self.transactions,
            self.batches,
            self.units,
            self.messages,
            self.inserted_messages,
            self.composed_messages,
            self.rows,
            self.statements,
            per(self.statements),
            per(self.parse_statements),
            self.vm_steps,
            per(self.vm_steps),
            per(self.parse_vm_steps),
            self.pages_written,
            per(self.pages_written),
            self.sessions_composed_whole,
            self.parse_rows.as_secs_f64(),
            self.compose.as_secs_f64(),
            self.commit.as_secs_f64(),
            self.writer_decodes,
            per(self.writer_decodes),
            self.summary_decodes,
            self.message_reads.header_decodes,
            self.message_reads.header_hits,
            self.message_reads.header_evictions,
            self.message_reads.peak_header_charge,
            self.message_reads.full_values,
            self.folds,
            self.fold_rows,
            self.borrowed_folds,
            self.borrowed_fold_rows,
            self.checkpoints,
            self.checkpoint_pages,
            self.checkpoint_time.as_secs_f64(),
            self.copies_stopped_short,
            self.truncations_refused,
            self.largest_log_bytes,
            self.log_held.as_secs_f64(),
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
        INSERTED.with(|inserted| inserted.set(0));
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
        let inserted = INSERTED.with(|inserted| inserted.take());
        record.units += 1;
        record.messages += messages;
        record.composed_messages += composed.saturating_sub(inserted);
        record.inserted_messages += inserted;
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
/// wrote them (parsed rows, summaries, search settles), are counted here and
/// returned.
pub(super) fn committed(conn: &Connection, commit: Duration, wrote: Wrote) -> u64 {
    let pages = cache_writes(conn, true).unwrap_or(0);
    let mut record = RECORD.locked();
    record.transactions += 1;
    record.batches += u64::from(wrote == Wrote::Batch);
    record.pages_by[wrote as usize] += pages;
    record.commits_by[wrote as usize] += 1;
    record.pages_written += pages;
    record.commit += commit;
    pages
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

/// A parse transaction composed `sessions` whole.
pub(super) fn composed_whole(sessions: usize) {
    RECORD.locked().sessions_composed_whole += sessions as u64;
}

/// Work deferred until the outer batch commits.
pub(super) fn batch_composed(
    time: Duration,
    messages: u64,
    rows: u64,
    before: crate::activity::WriterStatements,
) {
    let after = crate::activity::writer_statements();
    let mut record = RECORD.locked();
    record.compose += time;
    record.messages += messages;
    record.composed_messages += messages;
    record.rows += rows;
    record.statements += after.statements - before.statements;
    record.vm_steps += after.vm_steps - before.vm_steps;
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
        Some(super::summary_thread::THREAD) => RECORD.locked().summary_decodes += 1,
        _ => {}
    }
}

thread_local! {
    /// Count a fold's decodes locally so workers need not share a lock per block.
    static FOLD_DECODES: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
    /// Messages inserted as their own statements show them in the
    /// transaction being formed.
    static INSERTED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

pub(crate) fn records_summary<T>(work: impl FnOnce() -> T) -> T {
    FOLD_DECODES.with(|count| {
        count.set(Some(0));
        let output = work();
        RECORD.locked().summary_decodes += count.replace(None).expect("fold decode count");
        output
    })
}

/// Records messages inserted as their own statements show them in the
/// transaction being formed.
pub(crate) fn inserted(messages: u64) {
    INSERTED.with(|inserted| inserted.set(inserted.get() + messages));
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
pub(super) fn checkpointed(pages: u64, time: Duration, stopped_short: bool) {
    let mut record = RECORD.locked();
    record.checkpoints += 1;
    record.checkpoint_pages += pages;
    record.checkpoint_time += time;
    record.copies_stopped_short += u64::from(stopped_short);
}

/// A reader kept a wholly copied log from being truncated.
pub(super) fn truncation_refused() {
    RECORD.locked().truncations_refused += 1;
}

/// A batch committed leaving a log of `bytes`.
pub(super) fn log_left(bytes: u64) {
    let mut record = RECORD.locked();
    record.largest_log_bytes = record.largest_log_bytes.max(bytes);
}

/// The writer held its work back for `time` until a log past the limit
/// was truncated.
pub(super) fn log_held(time: Duration) {
    RECORD.locked().log_held += time;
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
