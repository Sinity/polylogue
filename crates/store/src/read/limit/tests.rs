use super::*;
use crate::ReadPool;
use std::sync::mpsc::channel;

const SLOW: &str = "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n WHERE x<2000000000) SELECT count(*) FROM n";

fn started(limit: &ReadLimit) {
    let until = Instant::now() + Duration::from_secs(10);
    while limit.sqlite_steps() == 0 {
        assert!(Instant::now() < until, "read never reached SQLite");
        std::thread::yield_now();
    }
}

#[test]
fn slow_statement_stops_at_its_deadline_and_the_slot_can_be_reused() {
    let fixture = crate::fixture::writer::WriterArchive::new();
    let pool = ReadPool::with_budget(&fixture.archive, 1, 8 << 20).unwrap();
    // Warm the connection before the statement's deadline starts, then
    // acquire it within the scope so it installs this request's progress hook.
    drop(pool.reader().unwrap());
    let limit = ReadLimit::new(Duration::from_millis(50), Default::default());
    let result = limit.scope(|| pool.reader()?.query(SLOW, &[]));
    assert!(matches!(result, Err(StoreError::ReadDeadlineExceeded)));
    assert!(matches!(
        limit.check(),
        Err(StoreError::ReadDeadlineExceeded)
    ));
    assert!(limit.sqlite_steps() > 0);
    assert_eq!(
        pool.reader().unwrap().query("SELECT 1 AS n", &[]).unwrap()[0]["n"],
        1
    );
}

#[test]
fn cancelling_a_running_statement_frees_its_only_slot() {
    let fixture = crate::fixture::writer::WriterArchive::new();
    let pool = ReadPool::with_budget(&fixture.archive, 1, 8 << 20).unwrap();
    let limit = ReadLimit::new(Duration::from_secs(30), Default::default());
    std::thread::scope(|scope| {
        let (ready, acquired) = channel();
        let worker_limit = &limit;
        let worker_pool = &pool;
        let worker = scope.spawn(move || {
            worker_limit.scope(|| {
                let reader = worker_pool.reader()?;
                reader.query("SELECT 1", &[])?;
                ready.send(worker_limit.sqlite_steps()).unwrap();
                reader.query(SLOW, &[])
            })
        });
        let before_query = acquired.recv().unwrap();
        let until = Instant::now() + Duration::from_secs(10);
        while limit.sqlite_steps() == before_query {
            assert!(Instant::now() < until, "SLOW query never reached SQLite");
            std::thread::yield_now();
        }
        limit.cancellation.cancel();
        assert!(matches!(
            worker.join().unwrap(),
            Err(StoreError::ReadCancelled)
        ));
        assert!(matches!(limit.check(), Err(StoreError::ReadCancelled)));
        assert!(pool.reader().unwrap().query("SELECT 1", &[]).is_ok());
    });
}

#[test]
fn concurrent_reads_keep_separate_deadlines_and_cancellation() {
    let fixture = crate::fixture::writer::WriterArchive::new();
    let pool = ReadPool::with_budget(&fixture.archive, 2, 8 << 20).unwrap();
    let short = ReadLimit::new(Duration::from_millis(150), Default::default());
    let long = ReadLimit::new(Duration::from_secs(30), Default::default());
    std::thread::scope(|scope| {
        // The short deadline may pass while its reader is still opening; the
        // rule is that it ends that read alone, wherever it is.
        let a = scope.spawn(|| short.scope(|| pool.reader()?.query(SLOW, &[])));
        let b = scope.spawn(|| long.scope(|| pool.reader()?.query(SLOW, &[])));
        started(&long);
        assert!(matches!(
            a.join().unwrap(),
            Err(StoreError::ReadDeadlineExceeded)
        ));
        assert!(matches!(
            short.check(),
            Err(StoreError::ReadDeadlineExceeded)
        ));
        assert!(long.check().is_ok());
        long.cancellation.cancel();
        // SQLite steps start while the reader opens its views, so the
        // cancellation can end the long read before its statement starts.
        assert!(matches!(b.join().unwrap(), Err(StoreError::ReadCancelled)));
    });
}

#[test]
fn deadline_and_cancellation_also_stop_waiting_for_a_reader_slot() {
    let fixture = crate::fixture::writer::WriterArchive::new();
    let pool = ReadPool::with_budget(&fixture.archive, 1, 8 << 20).unwrap();
    let _held = pool.reader().unwrap();
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                let limit = ReadLimit::new(Duration::from_millis(30), Default::default());
                assert!(matches!(
                    limit.scope(|| pool.reader()),
                    Err(StoreError::ReadDeadlineExceeded)
                ));
            })
            .join()
            .unwrap();
        let limit = ReadLimit::new(Duration::from_secs(30), Default::default());
        let (ready, wait) = channel();
        let worker_limit = limit.clone();
        let pool = &pool;
        let worker = scope.spawn(move || {
            worker_limit.scope(|| {
                ready.send(()).unwrap();
                assert!(matches!(pool.reader(), Err(StoreError::ReadCancelled)));
            })
        });
        wait.recv().unwrap();
        limit.cancellation.cancel();
        worker.join().unwrap();
    });
}

#[test]
fn a_read_waiting_for_the_snapshot_lock_stops_at_its_deadline() {
    let fixture = crate::fixture::writer::WriterArchive::new();
    let pool = fixture.reads().unwrap();
    let _held = crate::snapshot_lock::hold(&fixture.archive.paths).unwrap();
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                let limit = ReadLimit::new(Duration::from_millis(50), Default::default());
                let response = limit.scope(|| pool.reader()?.query("SELECT 1", &[]));
                assert!(matches!(response, Err(StoreError::ReadDeadlineExceeded)));
            })
            .join()
            .unwrap();
    });
}

#[test]
fn a_reused_reader_without_a_scope_restores_the_busy_wait() {
    let fixture = crate::fixture::writer::WriterArchive::new();
    let pool = ReadPool::with_budget(&fixture.archive, 1, 8 << 20).unwrap();
    let limit = ReadLimit::new(Duration::from_secs(1), Default::default());
    limit.scope(|| pool.reader().unwrap().query("SELECT 1", &[]).unwrap());
    let reader = pool.reader().unwrap();
    assert_eq!(
        reader
            .query("SELECT timeout FROM pragma_busy_timeout", &[])
            .unwrap()[0]["timeout"],
        30000
    );
}

#[test]
fn a_read_without_a_deadline_still_observes_cancellation() {
    let limit = ReadLimit::without_deadline(Default::default());
    assert!(limit.check().is_ok());
    limit.cancellation.cancel();
    assert!(matches!(limit.check(), Err(StoreError::ReadCancelled)));
}

#[test]
fn finishing_read_preparation_restores_the_enclosing_scope_after_the_write() {
    let outer = ReadLimit::new(Duration::ZERO, Default::default());
    let inner = ReadLimit::new(Duration::from_secs(30), Default::default());
    outer.scope(|| {
        inner.scope(|| {
            ReadLimit::finish_scope("write").unwrap();
            assert!(ReadLimit::current().is_none());
            assert_eq!(inner.stage(), Some("write"));
        });
        assert!(matches!(
            ReadLimit::current().unwrap().check(),
            Err(StoreError::ReadDeadlineExceeded)
        ));
    });
    assert!(ReadLimit::current().is_none());
}

#[test]
fn absolute_deadline_interrupts_sqlite_and_cannot_be_renewed_by_another_scope() {
    let fixture = crate::fixture::writer::WriterArchive::new();
    let pool = fixture.reads().unwrap();
    let deadline = Instant::now() + Duration::from_millis(50);
    let limit = ReadLimit::at(deadline, Default::default());
    assert!(matches!(
        limit.scope(|| pool.reader()?.query(SLOW, &[])),
        Err(StoreError::ReadDeadlineExceeded)
    ));
    assert!(limit.sqlite_steps() > 0);
    assert!(matches!(
        limit.scope(|| pool.reader()?.query("SELECT 1", &[])),
        Err(StoreError::ReadDeadlineExceeded)
    ));
    assert!(pool.reader().unwrap().query("SELECT 1", &[]).is_ok());
}

#[test]
fn absolute_limit_cancellation_interrupts_a_real_pool_wait_before_releasing_the_slot() {
    let fixture = crate::fixture::writer::WriterArchive::new();
    let pool = ReadPool::with_budget(&fixture.archive, 1, 8 << 20).unwrap();
    let held = pool.reader().unwrap();
    let cancellation = Cancellation::default();
    let limit = ReadLimit::at(
        Instant::now() + Duration::from_secs(60),
        cancellation.clone(),
    );
    std::thread::scope(|scope| {
        let worker = scope.spawn(|| limit.scope(|| pool.reader().map(drop)));
        let mut state = pool.state.lock().unwrap();
        while state.waiters == 0 {
            state = pool.changed.wait(state).unwrap();
        }
        drop(state);
        cancellation.cancel();
        assert!(matches!(
            worker.join().unwrap(),
            Err(StoreError::ReadCancelled)
        ));
    });
    drop(held);
    assert!(pool.reader().unwrap().query("SELECT 1", &[]).is_ok());
}

#[test]
fn absolute_limit_cancellation_stops_sqlite_progress_and_joins_reader_cleanup() {
    let fixture = crate::fixture::writer::WriterArchive::new();
    let pool = ReadPool::with_budget(&fixture.archive, 1, 8 << 20).unwrap();
    let cancellation = Cancellation::default();
    let limit = ReadLimit::at(
        Instant::now() + Duration::from_secs(60),
        cancellation.clone(),
    );
    std::thread::scope(|scope| {
        let (before, observed) = channel();
        let worker_limit = &limit;
        let worker_pool = &pool;
        let worker = scope.spawn(move || {
            worker_limit.scope(|| {
                let reader = worker_pool.reader()?;
                reader.query("SELECT 1", &[])?;
                before.send(worker_limit.sqlite_steps()).unwrap();
                reader.query(SLOW, &[])
            })
        });
        let previous = observed.recv().unwrap();
        while limit.sqlite_steps() == previous {
            assert!(
                !worker.is_finished(),
                "statement ended before reaching its progress hook"
            );
            std::thread::yield_now();
        }
        cancellation.cancel();
        assert!(matches!(
            worker.join().unwrap(),
            Err(StoreError::ReadCancelled)
        ));
    });
    assert!(pool.reader().unwrap().query("SELECT 1", &[]).is_ok());
}

#[test]
fn absolute_deadline_stops_a_sqlite_busy_wait() {
    let directory = tempfile::tempdir().unwrap();
    let database = directory.path().join("busy.db");
    let writer = Connection::open(&database).unwrap();
    writer.execute_batch("PRAGMA journal_mode=DELETE; CREATE TABLE sample(value); INSERT INTO sample VALUES(1); BEGIN EXCLUSIVE;").unwrap();
    let limit = ReadLimit::at(
        Instant::now() + Duration::from_millis(50),
        Default::default(),
    );
    let result: Result<i64> = limit.scope(|| {
        let mut reader = Connection::open(&database)?;
        limit.install(&mut reader)?;
        Ok(reader.query_row("SELECT value FROM sample", [], |row| row.get(0))?)
    });
    assert!(matches!(result, Err(StoreError::ReadDeadlineExceeded)));
    writer.execute_batch("ROLLBACK").unwrap();
    assert_eq!(
        Connection::open(&database)
            .unwrap()
            .query_row::<i64, _, _>("SELECT value FROM sample", [], |row| row.get(0))
            .unwrap(),
        1
    );
}

/// A reader that names no request still belongs to its archive: the stop
/// interrupts its endless statement and wakes a checkout waiting for its
/// slot. A newly opened archive is a new process and reads normally.
#[test]
fn the_archive_stop_ends_running_and_waiting_reads() {
    let fixture = crate::fixture::writer::WriterArchive::new();
    let pool = ReadPool::with_budget(&fixture.archive, 1, 8 << 20).unwrap();
    std::thread::scope(|scope| {
        let (started, running) = std::sync::mpsc::channel();
        let pool = &pool;
        let endless = scope.spawn(move || {
            let reader = pool.reader()?;
            reader.query("SELECT 1", &[])?;
            started.send(()).unwrap();
            reader.query(SLOW, &[])
        });
        running.recv().unwrap();
        let waiting = scope.spawn(move || pool.reader().map(drop));
        let mut state = pool.state.lock().unwrap();
        while state.waiters == 0 {
            state = pool.changed.wait(state).unwrap();
        }
        drop(state);
        fixture.archive.stop().cancel();
        assert!(matches!(endless.join().unwrap(), Err(StoreError::Stopped)));
        assert!(matches!(waiting.join().unwrap(), Err(StoreError::Stopped)));
    });
    assert!(matches!(pool.reader().map(drop), Err(StoreError::Stopped)));
    let reopened = fixture.archive.reopened();
    let reads = ReadPool::open(&reopened).unwrap();
    assert_eq!(
        reads.reader().unwrap().query("SELECT 1 AS n", &[]).unwrap()[0]["n"],
        1
    );
}

/// Work given a step allowance stops when it has spent it and reports
/// that it was deferred; the reader goes on answering, and the same work
/// with the deadline lifted runs to its end.
#[test]
fn work_within_steps_is_deferred_past_its_allowance_and_whole_without_a_deadline() {
    let fixture = crate::fixture::writer::WriterArchive::new();
    let pool = ReadPool::with_budget(&fixture.archive, 1, 8 << 20).unwrap();
    const COUNTED: &str = "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n WHERE x<200000) SELECT count(*) AS n FROM n";
    let limit = ReadLimit::new(Duration::from_secs(60), Default::default());
    let (deferred, cheap) = limit.scope(|| {
        let reader = pool.reader().unwrap();
        let deferred = limit
            .within_steps(10_000, || reader.query(COUNTED, &[]))
            .unwrap();
        let cheap = limit
            .within_steps(10_000, || reader.query("SELECT 1 AS n", &[]))
            .unwrap();
        (deferred, cheap)
    });
    assert!(deferred.is_none());
    assert_eq!(cheap.unwrap()[0]["n"], 1);
    assert!(limit.check().is_ok());

    let lifted = ReadLimit::without_deadline(Default::default());
    let whole = lifted.scope(|| {
        let reader = pool.reader().unwrap();
        assert!(
            lifted
                .with_step_budget(10_000, || reader.query(COUNTED, &[]))
                .unwrap()
                .is_none()
        );
        lifted
            .within_steps(10_000, || reader.query(COUNTED, &[]))
            .unwrap()
    });
    assert_eq!(whole.unwrap()[0]["n"], 200000);
}

#[test]
fn short_cached_statements_charge_only_their_own_request() {
    let mut conn = rusqlite::Connection::open_in_memory().unwrap();
    let mut run = |times| {
        let limit = ReadLimit::without_deadline(Default::default()).with_statement_costs();
        limit.scope(|| {
            limit.install(&mut conn).unwrap();
            for _ in 0..times {
                let mut statement = conn.prepare_cached("SELECT 42").unwrap();
                assert_eq!(
                    statement.query_row([], |row| row.get::<_, i64>(0)).unwrap(),
                    42
                );
            }
        });
        limit.statement_steps()
    };
    let one = run(1);
    assert!(one > 0);
    assert_eq!(run(500), 500 * one);
    assert_eq!(run(1), one);
}

#[test]
fn reserved_read_reports_work_without_spending_the_reply_deadline() {
    let parent = ReadLimit::new(Duration::from_secs(30), Default::default()).with_statement_costs();
    let start = Instant::now();
    parent.record_timeline();
    let child = parent.child_until(Instant::now() + Duration::from_secs(10));
    let mut conn = Connection::open_in_memory().unwrap();
    child.scope(|| {
        ReadLimit::set_stage("brief details");
        child.install(&mut conn).unwrap();
        let sum: i64 = conn.query_row(
            "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n WHERE x<10000) SELECT sum(x) FROM n",
            [],
            |row| row.get(0),
        ).unwrap();
        assert_eq!(sum, 50_005_000);
    });
    child.stop_by(Instant::now());
    assert!(child.check().is_err());
    parent.check().unwrap();
    assert!(parent.sqlite_steps() > 0);
    assert!(parent.statement_steps() > 0);
    assert_eq!(parent.stage_timings()[0].0, "brief details");
    let spans = parent.stage_intervals(start, Instant::now());
    assert_eq!(spans[0].0, "brief details");
    assert!(spans[0].2 > spans[0].1);
    parent.scope(|| {
        for _ in 0..40 {
            ReadLimit::set_stage("read");
            ReadLimit::set_stage("send");
        }
    });
    let spans = parent.stage_intervals(start, Instant::now());
    assert!(spans.len() <= 32);
    assert!(spans.windows(2).all(|pair| pair[0].2 <= pair[1].1));
}

#[test]
fn a_part_that_runs_out_of_its_time_leaves_the_request_its_own() {
    let limit = ReadLimit::new(Duration::from_secs(600), Default::default());
    let deadline = limit.deadline();
    let check = || limit.check();
    assert!(matches!(limit.until(Instant::now(), check), Ok(None)));
    assert_eq!(limit.deadline(), deadline);
    limit.check().unwrap();
    let later = Instant::now() + Duration::from_secs(60);
    assert!(matches!(limit.until(later, check), Ok(Some(()))));
    // A failure within the time is the work's own.
    let failed: Result<Option<()>> = limit.until(later, || Err(StoreError::ReadDeadlineExceeded));
    assert!(failed.is_err());
    // The request's own deadline is not excused as the part's.
    let over = ReadLimit::new(Duration::ZERO, Default::default());
    assert!(over.until(Instant::now(), || over.check()).is_err());
}

#[test]
fn active_capture_limits_texts_and_bytes_but_keeps_counting_known_queries() {
    let mut conn = Connection::open_in_memory().unwrap();
    let limit = ReadLimit::tracing(true, || ReadLimit::without_deadline(Default::default()));
    limit.scope(|| {
        limit.install(&mut conn).unwrap();
        let run = |sql: &str| {
            assert_eq!(
                conn.query_row(sql, [], |row| row.get::<_, i64>(0)).unwrap(),
                1
            );
        };
        run("SELECT 1");
        run(&format!("SELECT 1 /*{}*/", "x".repeat(CAPTURE_BYTES)));
        for i in 1..=CAPTURE_TEXTS {
            run(&format!("SELECT 1 /* {i} */"));
        }
        run("SELECT 1");
    });
    let (costs, omitted) = limit.statement_profile();
    assert_eq!(omitted, 2);
    // Each comment changes the retained text but not the VM program.
    let one = costs
        .iter()
        .find(|row| row.runs == 1)
        .unwrap()
        .counters
        .steps;
    assert_eq!(limit.statement_steps(), (CAPTURE_TEXTS as u64 + 3) * one);
    assert_eq!(costs.len(), CAPTURE_TEXTS);
    assert_eq!(
        costs.iter().map(|row| row.runs).sum::<u64>(),
        CAPTURE_TEXTS as u64 + 1
    );
    assert!(costs.iter().map(|row| row.sql.len()).sum::<usize>() <= CAPTURE_BYTES);
    assert_eq!(
        costs.iter().find(|row| row.sql == "SELECT 1").unwrap().runs,
        2
    );
}
