use super::*;

#[test]
fn the_lock_is_one_directory_for_every_archive_writer() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let file = File::open(archive.paths.archive_dir()).unwrap();
    let guard = hold(&archive.paths).unwrap();
    assert!(matches!(
        file.try_lock_shared(),
        Err(TryLockError::WouldBlock)
    ));
    // A second lock on the same thread refuses instead of waiting for itself.
    assert!(matches!(
        hold(&archive.paths),
        Err(crate::StoreError::Internal(reason)) if reason == "this thread already holds the snapshot lock"
    ));
    drop(guard);
    file.try_lock_shared().unwrap();
}

#[test]
fn the_snapshot_lock_does_not_lock_sqlite_or_follow_the_inputs_database_inode() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _writer) = Archive::open_or_create(dir.path()).unwrap();
    let inputs = archive.paths.inputs_db();
    let replacement = dir.path().join("replacement.db");
    std::fs::copy(&inputs, &replacement).unwrap();

    let guard = hold(&archive.paths).unwrap();
    let sqlite =
        rusqlite::Connection::open_with_flags(&inputs, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
            .unwrap();
    sqlite.busy_timeout(std::time::Duration::ZERO).unwrap();
    let table_count: u32 = sqlite
        .query_row("SELECT count(*) FROM sqlite_schema", [], |row| row.get(0))
        .unwrap();
    assert!(table_count > 0);
    drop(sqlite);

    std::fs::rename(replacement, inputs).unwrap();
    assert!(matches!(
        wait_shared(&Archive::with_paths(crate::paths::HomePaths::of(dir.path())), || panic!(
            "a reader of the same archive must refuse before waiting"
        )),
        Err(StoreError::Internal(reason)) if reason == "cannot start a read while this thread holds the snapshot lock"
    ));
    drop(guard);
    wait_shared(&archive, || panic!("the snapshot lock is free")).unwrap();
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
    crate::fault::arm("write.archive_sync", "", crate::fault::Action::Hold, 0, 1);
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

#[test]
fn a_nested_snapshot_lock_and_a_new_read_refuse_without_releasing_the_outer_lock() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _writer) = Archive::open_or_create(dir.path()).unwrap();
    let outer = hold(&archive.paths).unwrap();
    assert!(hold(&archive.paths).is_err());
    assert!(wait_shared(&archive, || panic!("must refuse before waiting")).is_err());
    let probe = File::open(archive.paths.archive_dir()).unwrap();
    assert!(matches!(
        probe.try_lock_shared(),
        Err(TryLockError::WouldBlock)
    ));
    drop(outer);
    probe.try_lock_shared().unwrap();
}

#[test]
fn snapshot_lock_process_child() {
    let Some(home) = std::env::var_os("POLYLOGUE_WRITE_LOCK_TEST_HOME") else {
        return;
    };
    let _lock = hold(&HomePaths::of(std::path::Path::new(&home))).unwrap();
    println!("write-lock-held");
    use std::io::{Read, Write};
    std::io::stdout().flush().unwrap();
    let mut release = [0];
    std::io::stdin().read_exact(&mut release).unwrap();
}

#[test]
fn the_snapshot_lock_excludes_other_processes_and_releases_on_exit() {
    use std::io::{BufRead, Read, Write};
    use std::process::{Command, Stdio};
    struct Child(std::process::Child);
    impl Drop for Child {
        fn drop(&mut self) {
            if let Err(error) = self.0.kill() {
                eprintln!("test child kill: {error}");
            }
            if let Err(error) = self.0.wait() {
                eprintln!("test child reap: {error}");
            }
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let (archive, _writer) = Archive::open_or_create(dir.path()).unwrap();
    let mut child = Child(
        polylogue_sandbox::die_with_parent(&mut Command::new(std::env::current_exe().unwrap()))
            .args([
                "--exact",
                "snapshot_lock::tests::snapshot_lock_process_child",
                "--nocapture",
            ])
            .env("POLYLOGUE_WRITE_LOCK_TEST_HOME", archive.paths.home())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    // The reader stays open until the child exits: its later output would
    // otherwise meet a closed pipe.
    let mut output = std::io::BufReader::new(child.0.stdout.take().unwrap());
    let found = output
        .by_ref()
        .lines()
        .any(|line| line.unwrap().contains("write-lock-held"));
    assert!(found, "the child did not take the snapshot lock");
    let probe = File::open(archive.paths.archive_dir()).unwrap();
    assert!(matches!(
        probe.try_lock_shared(),
        Err(TryLockError::WouldBlock)
    ));
    // A reader in this process waits while the other process holds it.
    let mut waits = 0;
    let mut stdin = child.0.stdin.take();
    let shared = wait_shared(&archive, || {
        waits += 1;
        if let Some(mut stdin) = stdin.take() {
            stdin.write_all(b"x").unwrap();
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
        Ok(())
    })
    .unwrap();
    assert!(waits > 0);
    drop(shared);
    assert!(child.0.wait().unwrap().success());
    probe.try_lock_shared().unwrap();
}

#[test]
fn panic_releases_the_lock_before_another_commit() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _writer) = Archive::open_or_create(dir.path()).unwrap();
    let mut conn = crate::archive::open_archive_writer(&archive, ArchiveSchema::Queries).unwrap();
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _lock = hold(&archive.paths).unwrap();
        panic!("synthetic application failure");
    }));
    assert!(panic.is_err());
    commit(
        conn.transaction().unwrap(),
        &archive.paths,
        ArchiveSchema::Queries,
    )
    .unwrap();
}

#[test]
fn archive_aliases_share_the_snapshot_lock_and_a_copied_archive_can_read() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _writer) = Archive::open_or_create(&dir.path().join("archive")).unwrap();
    let restored = Archive::with_paths(crate::paths::HomePaths::of(&dir.path().join("restored")));
    let restored_dir = restored.paths.archive_dir();
    std::fs::create_dir_all(&restored_dir).unwrap();
    std::fs::copy(archive.paths.inputs_db(), restored.paths.inputs_db()).unwrap();
    let alias = dir.path().join("alias");
    let aliased = Archive::with_paths(crate::paths::HomePaths::of(&alias));
    std::fs::create_dir(&alias).unwrap();
    std::os::unix::fs::symlink(archive.paths.archive_dir(), aliased.paths.archive_dir()).unwrap();
    let _lock = hold(&archive.paths).unwrap();
    assert!(
        wait_shared(&aliased, || panic!(
            "a reader of an alias must refuse before waiting"
        ))
        .is_err()
    );
    wait_shared(&restored, || {
        panic!("the copied archive's snapshot lock is free")
    })
    .unwrap();
    assert_eq!(std::fs::read_dir(restored_dir).unwrap().count(), 1);
}
