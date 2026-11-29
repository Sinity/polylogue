use super::*;
use std::cell::{Cell, RefCell};
use std::sync::mpsc::{Receiver, Sender, channel};

const THREAD: &str = "activity-test-statement";

/// The statement a connection opened by the store is running is listed
/// with the thread running it and that thread's work while it runs, and is
/// gone once it ends; the work goes when its guard does.
#[test]
fn a_running_statement_is_listed_with_its_thread_until_it_ends() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("activity.db");
    let (entered_tx, entered) = channel::<()>();
    let (release, release_rx) = channel::<()>();
    let (ended_tx, ended) = channel::<()>();
    let (exit, exit_rx) = channel::<()>();
    let worker = std::thread::Builder::new()
        .name(THREAD.into())
        .spawn(move || run_blocked_statement(&path, entered_tx, release_rx, &ended_tx, &exit_rx))
        .unwrap();

    entered.recv().unwrap();
    let running = find(THREAD).expect("the thread is listed while its statement runs");
    assert_eq!(
        (
            running
                .doing
                .iter()
                .map(|work| (work.what.as_str(), work.subject.as_deref()))
                .collect::<Vec<_>>(),
            running.seconds_since_progress.is_some(),
            running
                .statements
                .iter()
                .map(|statement| (statement.connection.as_str(), statement.sql.as_str()))
                .collect::<Vec<_>>(),
        ),
        (
            vec![
                ("testing", None),
                ("waiting in a statement", Some("the test's release")),
            ],
            true,
            vec![("writer", "SELECT count(*) FROM held WHERE test_wait(n) = 1")],
        )
    );

    release.send(()).unwrap();
    ended.recv().unwrap();
    let after = find(THREAD).expect("the thread still has work");
    assert_eq!(
        (
            after
                .doing
                .iter()
                .map(|work| work.what.as_str())
                .collect::<Vec<_>>(),
            after.statements.len()
        ),
        (vec!["testing"], 0)
    );

    exit.send(()).unwrap();
    worker.join().unwrap();
    assert_eq!(find(THREAD), None);
}

/// The calling thread reads the list and is left out of it.
#[test]
fn the_reading_thread_is_left_out() {
    let _doing = doing("reading the activity");
    let me = std::thread::current().name().unwrap().to_owned();
    assert_eq!(
        threads(Duration::ZERO)
            .into_iter()
            .find(|thread| thread.name == me),
        None
    );
}

fn find(name: &str) -> Option<Thread> {
    threads(Duration::ZERO)
        .into_iter()
        .find(|thread| thread.name == name)
}

fn run_blocked_statement(
    path: &std::path::Path,
    entered: Sender<()>,
    release: Receiver<()>,
    ended: &Sender<()>,
    exit: &Receiver<()>,
) {
    let conn = crate::archive::open_write(path, crate::archive::cache::SETUP).unwrap();
    conn.execute_batch("CREATE TABLE held(n INTEGER); INSERT INTO held VALUES (1)")
        .unwrap();
    let release = std::sync::Mutex::new(release);
    conn.create_scalar_function(
        "test_wait",
        1,
        rusqlite::functions::FunctionFlags::SQLITE_UTF8,
        move |_| {
            entered.send(()).unwrap();
            release.lock().unwrap().recv().unwrap();
            Ok(1)
        },
    )
    .unwrap();
    let _outer = doing("testing");
    {
        let _inner = doing_on("waiting in a statement", "the test's release");
        let counted: i64 = conn
            .query_row(
                "SELECT count(*) FROM held
                   WHERE test_wait(n) = 1",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(counted, 1);
    }
    ended.send(()).unwrap();
    exit.recv().unwrap();
}

#[test]
fn slow_statements_keep_counts_and_leave_warnings_in_the_event_log() {
    crate::log!(warning, "synthetic warning before slow SQL");
    let _operation = doing("synthetic read");
    for n in 0..300 {
        finished_slow_statement("reader", "SELECT synthetic", Duration::from_secs(1 + n % 3));
    }
    let statements = slow_statements();
    let statement = statements
        .iter()
        .find(|statement| statement.sql == "SELECT synthetic")
        .unwrap();
    assert_eq!(
        (
            statement.count,
            statement.seconds,
            statement.longest_seconds
        ),
        (300, 3.0, 3.0)
    );
    assert_eq!(statement.operation.as_deref(), Some("synthetic read"));
    let warnings: Vec<_> = crate::log::recent(crate::log::KEPT)
        .into_iter()
        .filter(|record| record.text == "synthetic warning before slow SQL")
        .collect();
    assert_eq!(warnings.len(), 1);
    assert_eq!(warnings[0].priority, crate::log::Priority::Warning);
}

#[test]
fn slow_profiles_count_the_work_of_each_cached_execution() {
    const JOIN: &str = "SELECT sample.value FROM sample CROSS JOIN reference \
                        ON reference.value = sample.value ORDER BY sample.value";
    const INSERT: &str = "INSERT INTO effects SELECT value FROM sample ORDER BY value";
    const EXPLAIN: &str = "EXPLAIN SELECT 103";
    type Report = (String, Duration, Option<StatementCounters>);
    thread_local! {
        static DURATION: Cell<Duration> = const { Cell::new(Duration::ZERO) };
        static REPORTS: RefCell<Vec<Report>> = const { RefCell::new(Vec::new()) };
    }

    let conn = rusqlite::Connection::open_in_memory().unwrap();
    conn.execute_batch(
        "CREATE TABLE sample(value); INSERT INTO sample VALUES (3),(1),(2);
         CREATE TABLE reference(value); INSERT INTO reference VALUES (1),(2),(3);
         CREATE TABLE effects(value);
         CREATE TABLE audits(value);
         CREATE TRIGGER note AFTER INSERT ON effects BEGIN
           INSERT INTO audits VALUES (new.value);
         END;",
    )
    .unwrap();
    let rows = |statement: &mut rusqlite::Statement<'_>| {
        statement
            .query_map([], |row| row.get::<_, i64>(0))
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap()
    };
    // Direct SQLite counters on unused handles give one execution's counts.
    let join_vm_steps = {
        let mut statement = conn.prepare(JOIN).unwrap();
        assert_eq!(rows(&mut statement), [1, 2, 3]);
        statement.get_status(StatementStatus::VmStep) as u32
    };
    let insert_vm_steps = {
        let mut statement = conn.prepare(INSERT).unwrap();
        assert_eq!(statement.execute([]).unwrap(), 3);
        statement.get_status(StatementStatus::VmStep) as u32
    };

    conn.trace_v2(
        TraceEventCodes::SQLITE_TRACE_STMT | TraceEventCodes::SQLITE_TRACE_PROFILE,
        Some(|event| {
            // Keep the native event sequence and supply exact elapsed inputs
            // to cover the time threshold without sleeping in the test.
            let event = match event {
                TraceEvent::Profile(statement, _) => {
                    TraceEvent::Profile(statement, DURATION.with(Cell::get))
                }
                event => event,
            };
            trace_statement::<0>(event, |connection, sql, elapsed, counters| {
                report_slow_statement(connection, sql, elapsed, counters);
                REPORTS
                    .with_borrow_mut(|reports| reports.push((sql.to_owned(), elapsed, counters)));
            });
        }),
    );

    for (run, duration) in [(1, 1_000), (2, 999), (3, 1_250)] {
        DURATION.set(Duration::from_millis(duration));
        let mut statement = conn.prepare_cached(JOIN).unwrap();
        assert_eq!(rows(&mut statement), [1, 2, 3]);
        // The handle is reused and the tracer leaves its totals intact.
        assert_eq!(
            statement.get_status(StatementStatus::VmStep) as u32,
            run * join_vm_steps
        );
    }

    DURATION.set(Duration::from_secs(2));
    assert_eq!(conn.prepare_cached(INSERT).unwrap().execute([]).unwrap(), 3);
    // SQLite profiles EXPLAIN without a STMT callback.
    assert!(!rows(&mut conn.prepare(EXPLAIN).unwrap()).is_empty());

    let join = StatementCounters {
        full_scan_steps: 2,
        sorts: 1,
        automatic_index_rows: 2,
        vm_steps: join_vm_steps,
    };
    let insert = StatementCounters {
        full_scan_steps: 2,
        sorts: 1,
        automatic_index_rows: 0,
        vm_steps: insert_vm_steps,
    };
    assert_eq!(
        REPORTS.take(),
        [
            (JOIN.into(), Duration::from_secs(1), Some(join)),
            (JOIN.into(), Duration::from_millis(1_250), Some(join)),
            (INSERT.into(), Duration::from_secs(2), Some(insert)),
            (EXPLAIN.into(), Duration::from_secs(2), None),
        ]
    );
    let statements = slow_statements();
    let joined = statements.iter().find(|entry| entry.sql == JOIN).unwrap();
    assert_eq!(
        (joined.count, joined.seconds, joined.longest_seconds),
        (2, 1.25, 1.25)
    );
    let explained = statements
        .iter()
        .find(|entry| entry.sql == EXPLAIN)
        .unwrap();
    assert_eq!((explained.count, explained.seconds), (1, 2.0));
}

#[test]
fn statement_counters_crossing_unsigned_wrap_still_report_the_delta() {
    assert_eq!(
        StatementCounters {
            full_scan_steps: 1,
            sorts: 5,
            automatic_index_rows: 0,
            vm_steps: 7,
        }
        .since(StatementCounters {
            full_scan_steps: u32::MAX,
            sorts: 4,
            automatic_index_rows: u32::MAX - 1,
            vm_steps: u32::MAX - 2,
        }),
        StatementCounters {
            full_scan_steps: 2,
            sorts: 1,
            automatic_index_rows: 2,
            vm_steps: 10,
        }
    );
}
