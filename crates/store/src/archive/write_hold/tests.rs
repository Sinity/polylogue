use super::*;
use crate::Archive;
use crate::archive::ArchiveLock;
use std::path::Path;

fn held(root: &Path) {
    Archive::begin_open(root, polylogue_model::Catalog::builtin_shared())
        .and_then(|lock| lock.hold_authored_writes())
        .unwrap();
}

fn open(root: &Path) -> (Archive, ArchiveLock) {
    Archive::open_or_create(root).unwrap()
}

fn refused<T>(result: Result<T>) -> bool {
    matches!(
        result,
        Err(StoreError::Refused(
            polylogue_model::Reason::AuthoredWritesHeld {}
        ))
    )
}

#[test]
fn a_hold_lasts_over_restarts_until_it_is_ended_for_good() {
    let dir = tempfile::tempdir().unwrap();
    held(dir.path());
    // Asking again before the start changes nothing.
    held(dir.path());
    for _ in 0..2 {
        let (archive, _lock) = open(dir.path());
        assert!(archive.write_hold().held());
        assert!(refused(archive.write_hold().admit()));
        assert!(refused(archive.write_hold().check()));
    }
    let (archive, lock) = open(dir.path());
    let mut first = false;
    let hold = archive.write_hold().clone();
    assert!(
        archive
            .accept_authored_writes(|| {
                // The writer is open to this work, and to nobody else's.
                assert!(hold.check().is_ok());
                assert!(refused(hold.admit()));
                first = true;
            })
            .unwrap()
    );
    assert!(first);
    assert!(archive.write_hold().admit().is_ok());
    assert!(
        !archive
            .accept_authored_writes(|| panic!("already accepted"))
            .unwrap()
    );
    drop((archive, lock));

    let again = Archive::begin_open(dir.path(), polylogue_model::Catalog::builtin_shared())
        .unwrap()
        .hold_authored_writes();
    assert!(matches!(
        again,
        Err(StoreError::Refused(
            polylogue_model::Reason::AuthoredWritesAccepted {}
        ))
    ));
    assert!(!open(dir.path()).0.write_hold().held());
}

#[test]
fn an_archive_never_held_accepts_and_records_nothing_of_it() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = open(dir.path());
    assert!(archive.write_hold().admit().is_ok());
    let json = std::fs::read_to_string(archive.paths.archive_json()).unwrap();
    assert!(!json.contains("authored_writes"), "{json}");
}

/// The end of the hold is recorded before anything is written: when that
/// fails, the archive is held as before.
#[test]
fn an_end_that_could_not_be_recorded_leaves_the_hold() {
    use crate::fault;
    let dir = tempfile::tempdir().unwrap();
    held(dir.path());
    let (archive, lock) = open(dir.path());
    fault::arm("archive.accept_writes", "", fault::Action::Fail, 0, 1);
    assert!(
        archive
            .accept_authored_writes(|| panic!("nothing may run"))
            .is_err()
    );
    assert!(archive.write_hold().held());
    drop((archive, lock));
    assert!(open(dir.path()).0.write_hold().held());
}

#[test]
fn work_that_waits_goes_on_at_the_end_of_the_hold_or_ends_with_a_stop() {
    let dir = tempfile::tempdir().unwrap();
    held(dir.path());
    let (archive, _lock) = open(dir.path());
    std::thread::scope(|scope| {
        let stop = archive.stop().child();
        let (hold, waits) = (archive.write_hold().clone(), stop.clone());
        let stopped = scope.spawn(move || hold.wait_accepted(&waits));
        stop.cancel();
        assert!(!stopped.join().unwrap());

        let (hold, stop) = (archive.write_hold().clone(), archive.stop().child());
        let accepted = scope.spawn(move || hold.wait_accepted(&stop));
        archive.accept_authored_writes(|| {}).unwrap();
        assert!(accepted.join().unwrap());
    });
}
