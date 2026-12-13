use crate::archive::index_build::Selection;
use crate::{ReadPool, StoreError, read::limit::ReadLimit};
use std::time::{Duration, Instant};

#[test]
fn owner_pools_share_scope_across_a_replacement_but_local_observation_is_separate() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, lock) = crate::Archive::open_or_create(dir.path()).unwrap();
    let first_pool = ReadPool::open(&archive).unwrap();
    let second_pool = ReadPool::open(&archive.clone()).unwrap();
    let local_pool = ReadPool::observe(archive.paths()).unwrap();

    let before = first_pool.reader().unwrap();
    assert!(before.query("SELECT 1", &[]).is_ok());
    let before_index = before.index_identity().unwrap();
    let local = local_pool.reader().unwrap();
    assert!(local.query("SELECT 1", &[]).is_ok());
    assert!(!before.scope_token().same(&local.scope_token()));
    assert!(local.vectors_writer().is_err());

    let replacement = archive.prepare_replacement().unwrap();
    let ready = archive
        .prepare_selection(replacement.clone(), Default::default())
        .unwrap()
        .unwrap();
    assert!(matches!(
        archive
            .select_ready(&replacement, ready, None, || {})
            .unwrap(),
        Selection::Selected(Ok(()))
    ));
    let after = second_pool.reader().unwrap();
    assert!(after.query("SELECT 1", &[]).is_ok());
    assert_ne!(after.index_identity().unwrap(), before_index);
    assert_eq!(before.index_identity().unwrap(), before_index);
    assert_eq!(local.index_identity().unwrap(), before_index);

    archive.advance_index_instance_for_test().unwrap();
    assert!(matches!(
        before.query("SELECT 1", &[]),
        Err(StoreError::ScopeChanged)
    ));
    assert!(matches!(
        after.query("SELECT 1", &[]),
        Err(StoreError::ScopeChanged)
    ));
    assert!(local.query("SELECT 1", &[]).is_ok());

    let fresh = second_pool.reader().unwrap();
    assert!(fresh.query("SELECT 1", &[]).is_ok());
    let prepared = fresh.scope_token();
    drop(lock);
    assert!(matches!(first_pool.reader(), Err(StoreError::Stopped)));
    assert!(matches!(
        second_pool.scope_token(),
        Err(StoreError::Stopped)
    ));
    assert!(matches!(
        fresh.query("SELECT 1", &[]),
        Err(StoreError::Stopped)
    ));
    assert!(matches!(prepared.check(), Err(StoreError::ScopeChanged)));
    assert!(matches!(
        crate::Writer::start(&archive),
        Err(StoreError::Stopped)
    ));
    assert!(matches!(
        crate::vectors::Vectors::writer(&archive, 1024),
        Err(StoreError::Stopped)
    ));
    let (renewed, _lock) = crate::Archive::open_or_create(dir.path()).unwrap();
    assert!(crate::vectors::Vectors::writer(&renewed, 1024).is_ok());
    assert!(local.query("SELECT 1", &[]).is_ok());
}

#[test]
fn reset_invalidates_pinned_reads_and_prepared_delivery_before_cache_changes() {
    let fixture = crate::fixture::writer::WriterArchive::new();
    let pool = ReadPool::with_budget(&fixture.archive, 2, 8 << 20).unwrap();
    let reader = pool.reader().unwrap();
    assert!(reader.query("SELECT 1", &[]).is_ok());
    let delivery = reader.scope_token();
    fixture.archive.state.scope.begin_reset().unwrap();
    assert!(matches!(
        reader.query("SELECT 1", &[]),
        Err(StoreError::ScopeChanged)
    ));
    assert!(matches!(delivery.check(), Err(StoreError::ScopeChanged)));
    assert!(matches!(pool.reader(), Err(StoreError::ScopeChanged)));
    fixture.archive.state.scope.finish_reset();
    assert!(matches!(delivery.check(), Err(StoreError::ScopeChanged)));
    assert!(pool.reader().unwrap().query("SELECT 1", &[]).is_ok());
}

#[test]
fn scope_reset_interrupts_a_statement_without_a_deadline() {
    let fixture = crate::fixture::writer::WriterArchive::new();
    let pool = ReadPool::with_budget(&fixture.archive, 1, 8 << 20).unwrap();
    let limit = ReadLimit::without_deadline(Default::default());
    std::thread::scope(|threads| {
        let (ready, waiting) = std::sync::mpsc::channel();

        let worker_limit = &limit;
        let pool = &pool;
        let work = threads.spawn(move || worker_limit.scope(|| {
            let reader = pool.reader().unwrap();
            reader.query("SELECT 1", &[]).unwrap();
            ready.send(worker_limit.sqlite_steps()).unwrap();
            reader.query("WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n WHERE x<2000000000) SELECT count(*) FROM n", &[])
        }));
        let baseline = waiting.recv().unwrap();
        let until = Instant::now() + Duration::from_secs(5);
        while limit.sqlite_steps() <= baseline {
            assert!(Instant::now() < until, "statement never reached SQLite");
            std::thread::yield_now();
        }

        fixture.archive.state.scope.begin_reset().unwrap();
        assert!(matches!(
            work.join().unwrap(),
            Err(StoreError::ScopeChanged)
        ));
        fixture.archive.state.scope.finish_reset();
    });
    assert!(pool.reader().unwrap().query("SELECT 1", &[]).is_ok());
}

#[test]
fn waiting_for_an_unlimited_reader_slot_stops_when_scope_changes() {
    let fixture = crate::fixture::writer::WriterArchive::new();
    let pool = ReadPool::with_budget(&fixture.archive, 1, 8 << 20).unwrap();
    let _held = pool.reader().unwrap();
    std::thread::scope(|threads| {
        let work = threads.spawn(|| matches!(pool.reader(), Err(StoreError::ScopeChanged)));
        let until = Instant::now() + Duration::from_secs(5);
        while pool.state.lock().unwrap().waiters == 0 {
            assert!(Instant::now() < until);
            std::thread::yield_now();
        }
        fixture.archive.state.scope.begin_reset().unwrap();
        assert!(work.join().unwrap());
        fixture.archive.state.scope.finish_reset();
    });
}
