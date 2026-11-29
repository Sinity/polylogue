use super::*;

#[test]
fn the_lock_is_one_file_for_every_archive_writer() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let file = File::open(lock_file(&archive.paths)).unwrap();
    let guard = hold(&archive.paths).unwrap();
    assert!(matches!(
        file.try_lock_shared(),
        Err(TryLockError::WouldBlock)
    ));
    // A second lock on the same thread refuses instead of waiting for itself.
    assert!(matches!(
        hold(&archive.paths),
        Err(crate::StoreError::Internal(reason)) if reason == "this thread already holds the write lock"
    ));
    drop(guard);
    file.try_lock_shared().unwrap();
}

#[test]
fn an_archive_transaction_takes_the_lock_only_to_commit() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let mut conn = crate::archive::open_archive_writer(&archive, ArchiveSchema::Authored).unwrap();
    let tx = conn.transaction().unwrap();
    tx.execute(
        "INSERT INTO authored.meta(key, value) VALUES ('synthetic', '1')",
        [],
    )
    .unwrap();
    wait_shared(&archive, || panic!("an open transaction holds the lock")).unwrap();
    commit(tx, &archive.paths, ArchiveSchema::Authored).unwrap();
    wait_shared(&archive, || panic!("the commit kept the lock")).unwrap();
}

#[test]
fn readers_start_and_see_a_commit_while_its_log_syncs() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let mut conn = crate::archive::open_archive_writer(&archive, ArchiveSchema::Authored).unwrap();
    let paths = archive.paths.clone();
    crate::fault::arm("write.register_sync", "", crate::fault::Action::Hold, 0, 1);
    let committer = std::thread::spawn(move || {
        let tx = conn.transaction().unwrap();
        tx.execute(
            "INSERT INTO authored.meta(key, value) VALUES ('synthetic', '1')",
            [],
        )
        .unwrap();
        commit(tx, &paths, ArchiveSchema::Authored).unwrap();
    });
    crate::fault::wait_held();
    // The sync is under way: a reader starts without waiting and reads the
    // commit.
    wait_shared(&archive, || panic!("a reader waited for the sync")).unwrap();
    let reader = rusqlite::Connection::open_in_memory().unwrap();
    crate::source::attach(&reader, &archive.paths, &[ArchiveSchema::Authored]).unwrap();
    let value: String = reader
        .query_row(
            "SELECT value FROM authored.meta WHERE key='synthetic'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(value, "1");
    crate::fault::release();
    committer.join().unwrap();
}
