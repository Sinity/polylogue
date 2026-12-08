use super::*;
use std::time::Duration;

/// Waits for the next commit that changed authored records.
fn authored(rest: &Rest) -> Woken {
    loop {
        match rest.wait(Duration::from_secs(60)) {
            Woken::Committed(parts) if !parts.authored => {}
            woken => return woken,
        }
    }
}

#[test]
fn every_commit_after_the_first_wakes_the_wait_again() {
    let daemon = crate::test_daemon::start("a session");
    let rest = Rest::new(&daemon.daemon, CommittedParts::AUTHORED);
    for value in ["512MiB", "256MiB", "128MiB"] {
        daemon.set("daemon.resident_memory", value);
        assert_eq!(
            authored(&rest),
            Woken::Committed(CommittedParts::AUTHORED),
            "after setting {value}"
        );
    }
    // A stop ends the wait however long it has left.
    daemon.daemon.archive.stop().cancel();
    assert_eq!(rest.wait(Duration::from_secs(60)), Woken::Stopped);
}
