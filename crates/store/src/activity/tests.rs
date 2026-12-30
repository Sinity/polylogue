use super::*;
use rusqlite::StatementStatus;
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
    let _doing: crate::activity::ActivityGuard = doing("reading the activity");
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
    let _outer: crate::activity::ActivityGuard = doing("testing");
    {
        let _inner: crate::activity::ActivityGuard =
            doing_on("waiting in a statement", "the test's release");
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
    let _operation: crate::activity::ActivityGuard = doing("synthetic read");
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

    // The store's own hook, with exact elapsed inputs to cover the time
    // threshold without sleeping in the test.
    install_hook(&conn, profiled_with_set_duration);
    #[allow(unsafe_code)]
    unsafe extern "C" fn profiled_with_set_duration(
        event: std::ffi::c_uint,
        state: *mut std::ffi::c_void,
        stmt: *mut std::ffi::c_void,
        _: *mut std::ffi::c_void,
    ) -> std::ffi::c_int {
        // SAFETY: as in `traced`.
        let state = unsafe { &mut *state.cast::<ConnectionTrace>() };
        let stmt = stmt.cast::<ffi::sqlite3_stmt>();
        match event {
            ffi::SQLITE_TRACE_STMT => statement_started(state, stmt),
            ffi::SQLITE_TRACE_PROFILE => {
                statement_ended(
                    state,
                    stmt,
                    DURATION.with(Cell::get),
                    |connection, sql, elapsed, counters| {
                        report_slow_statement(connection, sql, elapsed, counters);
                        REPORTS.with_borrow_mut(|reports| {
                            reports.push((sql.to_owned(), elapsed, counters))
                        });
                    },
                );
            }
            _ => {}
        }
        0
    }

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

type Hook = unsafe extern "C" fn(
    std::ffi::c_uint,
    *mut std::ffi::c_void,
    *mut std::ffi::c_void,
    *mut std::ffi::c_void,
) -> std::ffi::c_int;

/// Puts `hook` in place of the store's on a connection traced as a writer.
#[allow(unsafe_code)]
fn install_hook(conn: &rusqlite::Connection, hook: Hook) {
    trace_statements(conn, Connection::Writer);
    // SAFETY: the state is the connection's client data, as for `traced`.
    unsafe {
        let db = conn.handle();
        let state = ffi::sqlite3_get_clientdata(db, TRACE_STATE.as_ptr());
        ffi::sqlite3_trace_v2(
            db,
            (ffi::SQLITE_TRACE_STMT | ffi::SQLITE_TRACE_PROFILE) as std::ffi::c_uint,
            Some(hook),
            state,
        );
    }
}

/// How many times the hook read a statement's text on `conn`.
#[allow(unsafe_code)]
fn texts_read(conn: &rusqlite::Connection) -> u64 {
    // SAFETY: the state is the connection's client data, as for `traced`.
    unsafe {
        let state = ffi::sqlite3_get_clientdata(conn.handle(), TRACE_STATE.as_ptr());
        (*state.cast::<ConnectionTrace>()).texts_read
    }
}

/// A prepared statement's text is read from SQLite once, at its first
/// execution, and every execution is still recorded under it; a statement
/// prepared later, at a handle another statement had, is recorded under its
/// own text.
#[test]
fn a_statement_text_is_read_once_per_prepared_statement() {
    let conn = rusqlite::Connection::open_in_memory().unwrap();
    // The text the running thread's record holds for the running statement.
    conn.create_scalar_function(
        "running_sql",
        0,
        rusqlite::functions::FunctionFlags::SQLITE_UTF8,
        |_| {
            Ok(RECORD.with(|record| {
                let state = record.state.locked();
                state
                    .statements
                    .last()
                    .map(|running| running.sql.to_string())
            }))
        },
    )
    .unwrap();
    trace_statements(&conn, Connection::Writer);
    let read_before = texts_read(&conn);
    let finished_before = writer_statements().statements;
    const CACHED: &str = "SELECT running_sql(), 'cached'";
    for _ in 0..5 {
        let text: String = conn
            .prepare_cached(CACHED)
            .unwrap()
            .query_row([], |row| row.get(0))
            .unwrap();
        assert_eq!(text, CACHED);
    }
    assert_eq!(
        (
            texts_read(&conn) - read_before,
            writer_statements().statements - finished_before
        ),
        (1, 5)
    );
    for n in 0..20 {
        let sql = format!("SELECT running_sql(), {n}");
        let text: String = conn.query_row(&sql, [], |row| row.get(0)).unwrap();
        assert_eq!(text, sql);
    }
    assert_eq!(texts_read(&conn) - read_before, 21);
}

#[test]
fn writer_profile_plans_unbound_statements_without_executing_writes() {
    let conn = rusqlite::Connection::open_in_memory().unwrap();
    conn.execute_batch("CREATE TEMP TABLE sample(k INTEGER PRIMARY KEY,v TEXT); INSERT INTO sample VALUES(1,'kept')").unwrap();
    let seek = statements::explain(&conn, "DELETE FROM sample WHERE k=?1").unwrap();
    let scan = statements::explain(&conn, "SELECT k FROM sample WHERE v=?1").unwrap();
    assert!(
        seek.iter().any(|step| step.contains("SEARCH sample")),
        "{seek:?}"
    );
    assert!(
        scan.iter().any(|step| step.contains("SCAN sample")),
        "{scan:?}"
    );
    let kept: String = conn
        .query_row("SELECT v FROM sample", [], |r| r.get(0))
        .unwrap();
    assert_eq!(kept, "kept");
    assert!(statements::explain(&conn, "SELECT * FROM absent").is_err());
}

/// Each statement is counted under what the writer was doing, with the rows
/// it gave and changed, and all of them make up the thread's own total.
#[test]
fn a_profile_counts_a_statement_under_each_operation_that_ran_it() {
    enable_writer_profile();
    const READ: &str = "SELECT k FROM sample WHERE v=?1";
    let total = std::thread::Builder::new()
        .name(crate::writer::WRITER_THREAD.into())
        .spawn(|| {
            let conn = rusqlite::Connection::open_in_memory().unwrap();
            trace_statements(&conn, Connection::Writer);
            let read = |value: &str| {
                let mut statement = conn.prepare_cached(READ).unwrap();
                let rows = statement.query_map([value], |row| row.get::<_, i64>(0));
                rows.unwrap().count()
            };
            {
                let _outer: crate::activity::ActivityGuard =
                    doing_on("filling", "a private subject");
                let _inner: crate::activity::ActivityGuard = doing("rows");
                conn.execute_batch(
                    "CREATE TABLE sample(k INTEGER PRIMARY KEY, v TEXT);
                     INSERT INTO sample(v) VALUES ('a'),('a'),('b');",
                )
                .unwrap();
                assert_eq!((read("a"), read("b")), (2, 1));
            }
            let _reading: crate::activity::ActivityGuard = doing("reading");
            assert_eq!(read("a"), 2);
            conn.execute("DELETE FROM sample WHERE v='a'", []).unwrap();
            statements::explain_pending(&conn);
            writer_statements()
        })
        .unwrap()
        .join()
        .unwrap();
    let profile = writer_profile();
    let found = |sql: &str, operation: &str| {
        let mut rows = profile
            .statements
            .iter()
            .filter(|row| row.sql.contains(sql) && row.operation == operation);
        let row = rows
            .next()
            .unwrap_or_else(|| panic!("{sql} in {operation}"));
        assert!(rows.next().is_none(), "{sql} in {operation} stands twice");
        row
    };
    let counts = |row: &WriterStatement| (row.executions, row.rows_returned, row.rows_changed);
    assert_eq!(counts(found(READ, "filling / rows")), (2, 3, 0));
    assert_eq!(counts(found(READ, "reading")), (1, 2, 0));
    assert_eq!(counts(found("INSERT", "filling / rows")), (1, 0, 3));
    assert_eq!(counts(found("DELETE", "reading")), (1, 0, 2));
    for row in &profile.statements {
        let site = row.call_site.as_deref().unwrap_or_default();
        assert!(!site.contains("/home") && !site.contains(".rs"), "{site}");
        assert!(row.plan.is_some() || row.plan_error.is_some(), "{row:?}");
    }
    let steps: u64 = profile.statements.iter().map(|row| row.vm_steps).sum();
    assert_eq!((steps, profile.vm_steps), (total.vm_steps, total.vm_steps));
    let written = serde_json::to_string(&profile).unwrap();
    assert!(!written.contains("a private subject"));
}

#[test]
fn a_call_site_is_the_innermost_product_function_without_its_place() {
    let printed = "   0: polylogue_store::activity::statements::started
             at /build/source/crates/store/src/activity/statements.rs:190:13
   1: rusqlite::statement::Statement::step
   2: <polylogue_store::unit::Unit as core::ops::Deref>::deref::h0123456789abcdef
             at /build/source/crates/store/src/unit.rs:10:5
   3: polylogue_store::writer::run
";
    assert_eq!(
        statements::call_site(printed).as_deref(),
        Some("<polylogue_store::unit::Unit as core::ops::Deref>::deref")
    );
    assert_eq!(statements::call_site("   0: <unknown>\n   1: main\n"), None);
}

#[test]
fn profiling_line_tables_name_the_store_caller_without_paths_or_arguments() {
    let printed = "  0: started
             at crates/store/src/activity/statements.rs:208:20
  1: traced
             at /local/checkout/crates/store/src/activity.rs:547:39
  2: sqlite3_step
  3: query_row<polylogue_store::writer::Row>
             at /cache/rusqlite/src/statement.rs:231:4
  4: {closure#1}
             at crates/store/src/writer/statements.rs:84:8
  5: append<private::Type>
             at /local/checkout/crates/store/src/writer/statements.rs:12:8
  6: write
             at crates/store/src/writer.rs:102:3";
    assert_eq!(
        statements::call_site(printed).as_deref(),
        Some("polylogue_store::writer::statements::append")
    );
    for location in ["other/src/writer.rs:2", "crates/store/src/../data.rs:4"] {
        assert_eq!(
            statements::call_site(&format!(" 0: write\n at {location}")),
            None
        );
    }
}
