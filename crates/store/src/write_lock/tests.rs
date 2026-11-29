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

#[test]
fn a_nested_write_lock_and_a_new_read_refuse_without_releasing_the_outer_lock() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _writer) = Archive::open_or_create(dir.path()).unwrap();
    let outer = hold(&archive.paths).unwrap();
    assert!(hold(&archive.paths).is_err());
    assert!(wait_shared(&archive, || panic!("must refuse before waiting")).is_err());
    let probe = File::open(lock_file(&archive.paths)).unwrap();
    assert!(matches!(
        probe.try_lock_shared(),
        Err(TryLockError::WouldBlock)
    ));
    drop(outer);
    probe.try_lock_shared().unwrap();
}

#[test]
fn write_lock_process_child() {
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
fn the_write_lock_excludes_other_processes_and_releases_on_exit() {
    use std::io::{BufRead, Read, Write};
    use std::process::{Command, Stdio};
    struct Child(std::process::Child);
    impl Drop for Child {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let (archive, _writer) = Archive::open_or_create(dir.path()).unwrap();
    let mut child = Child(
        polylogue_testkit::die_with_parent(&mut Command::new(std::env::current_exe().unwrap()))
            .args([
                "--exact",
                "write_lock::tests::write_lock_process_child",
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
    assert!(found, "the child did not take the write lock");
    let probe = File::open(lock_file(&archive.paths)).unwrap();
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

/// A home reached through a symlink is the same lock file; another home's
/// lock is its own.
#[test]
fn aliases_share_file_identity_and_other_archives_can_read() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _writer) = Archive::open_or_create(&dir.path().join("archive")).unwrap();
    let (other, _other_writer) = Archive::open_or_create(&dir.path().join("other")).unwrap();
    let alias = dir.path().join("alias");
    std::os::unix::fs::symlink(&archive.root, &alias).unwrap();
    let _lock = hold(&archive.paths).unwrap();
    assert!(
        wait_shared(&Archive::at(&alias), || panic!(
            "same-file read must refuse before waiting"
        ))
        .is_err()
    );
    wait_shared(&other, || panic!("another archive's lock is free")).unwrap();
}
