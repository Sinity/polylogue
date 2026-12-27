use super::*;

#[test]
fn archive_cursor_keys_require_exact_hex_bytes() {
    let fixture = crate::fixture::writer::WriterArchive::new();
    let input = rusqlite::Connection::open(fixture.archive.paths().inputs_db()).unwrap();
    let pool = fixture.reads().unwrap();
    let set_key = |key: &str| {
        assert_eq!(
            input
                .execute("UPDATE meta SET value = ?1 WHERE key = 'cursor_key'", [key])
                .unwrap(),
            1
        );
    };
    set_key(&"A5".repeat(32));
    assert_eq!(pool.reader().unwrap().cursor_key().unwrap(), [0xa5; 32]);
    for invalid in ["0".repeat(63), "00".repeat(31), "gg".repeat(32)] {
        set_key(&invalid);
        assert!(pool.reader().unwrap().cursor_key().is_err());
    }
}

#[test]
fn closed_pools_refuse_new_readers_and_let_started_reads_finish() {
    let fixture = crate::fixture::writer::WriterArchive::new();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    reader.status().unwrap();
    pool.close();
    assert!(matches!(pool.reader(), Err(StoreError::ReadPoolClosed)));
    assert_eq!(
        reader.query("SELECT 42 AS answer", &[]).unwrap()[0]["answer"],
        42
    );
    drop(reader);
    pool.close();
    assert!(matches!(pool.reader(), Err(StoreError::ReadPoolClosed)));
}

fn wait_for_waiters(pool: &ReadPool, count: usize) {
    let mut state = pool.state.lock().unwrap();
    while state.waiters < count {
        state = pool.changed.wait(state).unwrap();
    }
}

#[test]
fn concurrent_readers_wait_at_the_cap_and_reuse_released_connections() {
    let fixture = crate::fixture::writer::WriterArchive::new();
    let pool = ReadPool::with_budget(&fixture.archive, 2, 8 << 20).unwrap();
    let (started, received) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        let mut releases = Vec::new();
        for id in 0..8 {
            let (release, released) = std::sync::mpsc::channel();
            releases.push(release);
            let started = started.clone();
            let pool = &pool;
            scope.spawn(move || {
                let reader = pool.reader().unwrap();
                reader.status().unwrap();
                started.send(id).unwrap();
                released.recv().unwrap();
            });
        }
        let first = received.recv().unwrap();
        let second = received.recv().unwrap();
        wait_for_waiters(&pool, 6);
        assert_eq!(pool.state.lock().unwrap().live, 2);
        releases[first].send(()).unwrap();
        releases[second].send(()).unwrap();
        for _ in 0..6 {
            releases[received.recv().unwrap()].send(()).unwrap();
        }
    });
    let state = pool.state.lock().unwrap();
    assert_eq!(state.live, 2);
    assert_eq!(state.idle.len(), 2);
    assert!(state.holders.is_empty());
}

#[test]
fn close_wakes_all_full_pool_waiters_without_cancelling_a_started_read() {
    let fixture = crate::fixture::writer::WriterArchive::new();
    let pool = ReadPool::with_budget(&fixture.archive, 1, 8 << 20).unwrap();
    let reader = pool.reader().unwrap();
    reader.status().unwrap();
    std::thread::scope(|scope| {
        let mut threads = Vec::new();
        for _ in 0..4 {
            threads.push(
                scope.spawn(|| assert!(matches!(pool.reader(), Err(StoreError::ReadPoolClosed)))),
            );
        }
        wait_for_waiters(&pool, 4);
        pool.close();
        for thread in threads {
            thread.join().unwrap();
        }
    });
    assert_eq!(reader.query("SELECT 42 AS n", &[]).unwrap()[0]["n"], 42);
    drop(reader);
    assert_eq!(pool.state.lock().unwrap().live, 0);
}

#[test]
fn nested_readers_are_allowed_but_self_exhaustion_refuses() {
    let fixture = crate::fixture::writer::WriterArchive::new();
    let pool = ReadPool::with_budget(&fixture.archive, 2, 8 << 20).unwrap();
    let first = pool.reader().unwrap();
    let second = pool.reader().unwrap();
    assert!(matches!(pool.reader(), Err(StoreError::ReadPoolNested)));
    drop(first);
    let third = pool.reader().unwrap();
    third.status().unwrap();
    drop((second, third));
    assert!(pool.state.lock().unwrap().holders.is_empty());
}

#[test]
fn open_and_begin_failures_release_the_slot_for_waiters() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = crate::fixture::writer::WriterArchive::new();
    for begin_failure in [false, true] {
        let pool = ReadPool::with_budget(&fixture.archive, 1, 8 << 20).unwrap();
        std::thread::scope(|scope| {
            let (opening, opened) = std::sync::mpsc::channel();
            let (release, released) = std::sync::mpsc::channel();
            let pool = &pool;
            let dir = &dir;
            let attempt = scope.spawn(move || {
                let result = pool.acquire_with(ConnectionClass::Ordinary, None, true, |path| {
                    opening.send(()).unwrap();
                    released.recv().unwrap();
                    if begin_failure {
                        let conn = pool.connect(path)?;
                        conn.execute_batch("BEGIN")?;
                        Ok(conn)
                    } else {
                        crate::archive::open_read(&dir.path().join("missing.db"))
                    }
                });
                assert!(matches!(result, Err(StoreError::Sqlite(_))));
            });
            opened.recv().unwrap();
            let waiter = scope.spawn(|| pool.reader().unwrap().status().unwrap());
            wait_for_waiters(pool, 1);
            release.send(()).unwrap();
            attempt.join().unwrap();
            waiter.join().unwrap();
        });
        let state = pool.state.lock().unwrap();
        assert_eq!(state.live, 1);
        assert_eq!(state.idle.len(), 1);
        assert!(state.holders.is_empty());
    }
}

#[test]
fn close_while_connecting_refuses_the_pending_reader_and_releases_its_slot() {
    let fixture = crate::fixture::writer::WriterArchive::new();
    let pool = ReadPool::with_budget(&fixture.archive, 1, 8 << 20).unwrap();
    std::thread::scope(|scope| {
        let (opening, opened) = std::sync::mpsc::channel();
        let (release, released) = std::sync::mpsc::channel();
        let pool = &pool;
        let attempt = scope.spawn(move || {
            assert!(matches!(
                pool.acquire_with(ConnectionClass::Ordinary, None, true, |path| {
                    opening.send(()).unwrap();
                    released.recv().unwrap();
                    pool.connect(path)
                }),
                Err(StoreError::ReadPoolClosed)
            ));
        });
        opened.recv().unwrap();
        pool.close();
        release.send(()).unwrap();
        attempt.join().unwrap();
    });
    let state = pool.state.lock().unwrap();
    assert_eq!(state.live, 0);
    assert!(state.idle.is_empty());
    assert!(state.holders.is_empty());
}

#[test]
fn failed_transaction_completion_discards_the_connection_and_releases_its_slot() {
    let fixture = crate::fixture::writer::WriterArchive::new();
    let pool = ReadPool::with_budget(&fixture.archive, 1, 8 << 20).unwrap();
    let reader = pool.reader().unwrap();
    reader.conn().unwrap().execute_batch("ROLLBACK").unwrap();
    drop(reader);
    assert_eq!(pool.state.lock().unwrap().live, 0);
    pool.reader().unwrap().status().unwrap();
}

#[test]
fn main_and_attached_cache_targets_leave_room_for_the_optional_vectors_share() {
    let fixture = crate::fixture::writer::WriterArchive::new();
    let pool = ReadPool::with_budget(&fixture.archive, 3, (8 << 20) + 123).unwrap();
    let readers: Vec<_> = (0..3).map(|_| pool.reader().unwrap()).collect();
    let mut total = 0;
    for reader in &readers {
        for schema in ["main", "inputs", "authored", "queries"] {
            let cache: i64 = reader
                .conn()
                .unwrap()
                .pragma_query_value(Some(schema), "cache_size", |r| r.get(0))
                .unwrap();
            // (8 MiB + 123) / (3 readers * 6 cache shares * 1 KiB) = 455 KiB.
            assert_eq!(cache, -455);
            total += (-cache) as u64 * 1024;
            let mmap: i64 = reader
                .conn()
                .unwrap()
                .pragma_query_value(Some(schema), "mmap_size", |r| r.get(0))
                .unwrap();
            assert_eq!(mmap, 0);
        }
    }
    // Four of each slot's six shares are these files; the full-text files
    // and the vectors take the other two.
    assert_eq!(total, 3 * 4 * 455 * 1024);
    assert!(ReadPool::with_budget(&fixture.archive, 0, 8 << 20).is_err());
    assert!(ReadPool::with_budget(&fixture.archive, 3, 3 * 6 * 1024 - 1).is_err());
}

#[test]
fn nested_readers_keep_distinct_consistent_reads_when_connections_are_reused() {
    use crate::fixture::writer::{WriterArchive, prose};

    let mut fixture = WriterArchive::new();
    let pool = ReadPool::with_budget(&fixture.archive, 2, 8 << 20).unwrap();
    let first = pool.reader().unwrap();
    assert_eq!(first.status().unwrap().sessions, 0);
    fixture.write("new", prose("new", 1, 1_000, "new session"));
    let second = pool.reader().unwrap();
    assert_eq!(second.status().unwrap().sessions, 1);
    assert_eq!(first.status().unwrap().sessions, 0);
    drop(second);
    let reused = pool.reader().unwrap();
    assert_eq!(reused.status().unwrap().sessions, 1);
    assert_eq!(first.status().unwrap().sessions, 0);

    first.restart().unwrap();
    fixture.write("later", prose("later", 1, 2_000, "after restart"));
    assert_eq!(first.status().unwrap().sessions, 2);
    assert_eq!(reused.status().unwrap().sessions, 1);
}

#[test]
fn status_counts_rows_and_sums_the_session_count_summaries() {
    use crate::fixture::writer::{WriterArchive, prose};
    let mut w = WriterArchive::new();
    let texts = |session: &str, n: u32| -> Vec<_> {
        (0..n)
            .flat_map(|i| prose(session, i, 1_000 + i64::from(i), "text"))
            .collect()
    };
    w.write("one", texts("one", 3));
    w.write("two", texts("two", 2));
    let counted = |w: &WriterArchive| {
        let pool = w.reads().unwrap();
        let reader = pool.reader().unwrap();
        let status = reader.status().unwrap();
        let rows = |table: &str| -> u64 {
            reader
                .query(&format!("SELECT COUNT(*) AS n FROM {table}"), &[])
                .unwrap()[0]["n"]
                .as_u64()
                .unwrap()
        };
        assert_eq!(status.sessions, rows("session"));
        assert_eq!(status.documents, rows("document"));
        let wire = serde_json::to_value(&status).unwrap();
        assert_eq!(
            wire["tool_calls"].as_u64(),
            status.totals.map(|t| t.tool_calls)
        );
        if status.totals.is_some() {
            assert_eq!(wire["tool_calls"], rows("tool_call"));
            assert!(wire.get("last_summaries").is_none());
        } else {
            assert_eq!(wire["last_summaries"]["messages"], 5);
            assert_eq!(wire["summaries_pending"], 1);
        }
        (status.sessions, wire["messages"].as_u64(), rows("message"))
    };
    assert_eq!(counted(&w), (2, Some(5), 5));
    // A message appended to `one`, read while the summary worker is held:
    // the row is stored, the session's count not yet.
    let pause = w.writer.sender().pause_summary_for_test();
    w.write_underived("one", prose("one", 3, 2_000, "text"));
    pause.wait().unwrap();
    assert_eq!(counted(&w), (2, None, 6), "messages follow the summaries");
    pause.release();
    w.writer.summarize().unwrap();
    assert_eq!(counted(&w), (2, Some(6), 6));
}

mod selection;

mod messages;

mod parents;

mod order;

#[path = "tests/known_inputs.rs"]
mod known_inputs;
mod observations;
pub(crate) mod statement_plans;
mod stored_values;

/// The reserved connection serves only the interactive lane, and readers in
/// the background lane are held by one thread at a time; a thread that
/// already holds one may take another.
#[test]
fn lanes_decide_the_reserved_connection_and_one_background_holder() {
    let fixture = crate::fixture::writer::WriterArchive::new();
    let pool = ReadPool::with_budget(&fixture.archive, 2, 8 << 20).unwrap();
    let unbounded = &limit::ReadLimit::without_deadline(Default::default());
    let pool = &pool;
    let limited = |millis| {
        limit::ReadLimit::new(std::time::Duration::from_millis(millis), Default::default())
    };
    // A refusal is the deadline's; a connection that is free is had long
    // before the other, however busy the machine.
    let expired = || limited(20);
    let ample = || limited(30_000);
    std::thread::scope(|scope| {
        // Both ordinary connections taken on another thread.
        let (held, taken) = std::sync::mpsc::channel();
        let (release, released) = std::sync::mpsc::channel::<()>();
        let holder = scope.spawn(move || {
            let first = pool.checkout(ConnectionClass::Ordinary, unbounded).unwrap();
            let second = pool.checkout(ConnectionClass::Ordinary, unbounded).unwrap();
            held.send(()).unwrap();
            released.recv().unwrap();
            drop((first, second));
        });
        taken.recv().unwrap();
        let ordinary = scope
            .spawn(|| {
                pool.checkout(ConnectionClass::Ordinary, &expired())
                    .map(drop)
            })
            .join()
            .unwrap();
        assert!(matches!(ordinary, Err(StoreError::ReadDeadlineExceeded)));
        let interactive = scope
            .spawn(|| {
                pool.checkout(ConnectionClass::Interactive, &ample())
                    .map(drop)
            })
            .join()
            .unwrap();
        assert!(interactive.is_ok(), "{interactive:?}");
        release.send(()).unwrap();
        holder.join().unwrap();
    });
    std::thread::scope(|scope| {
        let (held, taken) = std::sync::mpsc::channel();
        let (release, released) = std::sync::mpsc::channel::<()>();
        let holder = scope.spawn(move || {
            let first = pool
                .checkout(ConnectionClass::Background, unbounded)
                .unwrap();
            // The holder's own second background reader is not refused.
            let second = pool
                .checkout(ConnectionClass::Background, unbounded)
                .unwrap();
            held.send(()).unwrap();
            released.recv().unwrap();
            drop((first, second));
        });
        taken.recv().unwrap();
        let other = scope
            .spawn(|| {
                pool.checkout(ConnectionClass::Background, &expired())
                    .map(drop)
            })
            .join()
            .unwrap();
        assert!(matches!(other, Err(StoreError::ReadDeadlineExceeded)));
        release.send(()).unwrap();
        holder.join().unwrap();
        assert!(pool.checkout(ConnectionClass::Background, &ample()).is_ok());
    });
}

#[test]
fn status_counts_pending_search_text_up_to_a_bound() {
    // Five texts queued for search as the writer queues a new block's text,
    // with the writer stopped first so its search threads leave the queue
    // as it is.
    let mut f = crate::fixture::writer::WriterArchive::new();
    f.writer.stop();
    let conn =
        crate::archive::open_write(&f.archive.index_db(), crate::archive::cache::SETUP).unwrap();
    for n in 0..5 {
        let text = crate::text_rows::intern(&conn, &format!("queued text {n}")).unwrap();
        conn.execute(
            "INSERT INTO output_pending(text_id, wanted) VALUES (?1, 1)",
            [text],
        )
        .unwrap();
    }
    assert_eq!(super::search_pending(&conn, 3).unwrap(), (3, true));
    assert_eq!(super::search_pending(&conn, 5).unwrap(), (5, false));
    assert_eq!(super::search_pending(&conn, 10).unwrap(), (5, false));
    // The statement stops its scan at the limit, so a long queue costs it
    // no more than the bound.
    let opcodes: Vec<String> = conn
        .prepare(&format!("EXPLAIN {}", super::SEARCH_PENDING_COUNT))
        .unwrap()
        .query_map([1], |row| row.get(1))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    assert!(opcodes.iter().any(|op| op == "DecrJumpZero"), "{opcodes:?}");
}

#[test]
fn restarting_a_read_releases_its_vector_snapshot() {
    let fixture = crate::fixture::writer::WriterArchive::new();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let prefix = &["local/synthetic/".to_owned()];
    let held = reader.vectors().unwrap();
    assert_eq!(held.query_vector(prefix, "parser").unwrap(), None);
    let writer = crate::vectors::Vectors::writer(&fixture.archive, 256).unwrap();
    writer
        .put_query_vector(
            "local/synthetic/2/query/unit",
            "parser",
            &[0.6, 0.8],
            &polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH),
        )
        .unwrap();
    assert!(matches!(reader.restart(), Err(StoreError::Internal(_))));
    assert_eq!(held.query_vector(prefix, "parser").unwrap(), None);
    drop(held);
    assert_eq!(
        reader
            .vectors()
            .unwrap()
            .query_vector(prefix, "parser")
            .unwrap(),
        None
    );
    reader.restart().unwrap();
    assert_eq!(
        reader
            .vectors()
            .unwrap()
            .query_vector(prefix, "parser")
            .unwrap(),
        Some(vec![0.6, 0.8])
    );
}
