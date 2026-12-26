use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

#[test]
fn selected_commits_queue_one_wake_until_the_subscriber_reads_them() {
    let events = CommitEvents::default();
    let wakes = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&wakes);
    let subscription = events.subscribe_with_wake(CommittedParts::CONTENT, move || {
        observed.fetch_add(1, Ordering::SeqCst);
    });
    events.committed(CommittedParts::AUTHORED);
    events.committed(CommittedParts::QUERY_RECORDS);
    assert_eq!(wakes.load(Ordering::SeqCst), 0);
    assert!(matches!(
        subscription.try_recv(),
        Err(mpsc::TryRecvError::Empty)
    ));
    for _ in 0..20 {
        events.committed(CommittedParts::CONTENT);
    }
    assert_eq!(wakes.load(Ordering::SeqCst), 1);
    assert_eq!(subscription.try_recv().unwrap(), CommittedParts::CONTENT);
    events.committed(CommittedParts::CONTENT);
    assert_eq!(wakes.load(Ordering::SeqCst), 2);
    assert_eq!(subscription.try_recv().unwrap(), CommittedParts::CONTENT);
    drop(subscription);
    events.committed(CommittedParts::CONTENT);
    assert_eq!(wakes.load(Ordering::SeqCst), 2);
}

#[test]
fn every_commit_wakes_a_wait_again_and_a_stop_ends_it() {
    use std::time::{Duration, Instant};
    let events = CommitEvents::default();
    let stop = crate::cancellation::Cancellation::default();
    let wait = CommitWait::new(events.subscribe_to_changes(CommittedParts::AUTHORED), &stop);
    let soon = || Some(Instant::now() + Duration::from_secs(60));
    for _ in 0..3 {
        events.committed(CommittedParts::AUTHORED);
        assert_eq!(
            wait.wait(soon()),
            Woken::Committed(CommittedParts::AUTHORED)
        );
    }
    // A wait for the stop alone passes over a commit and keeps it.
    events.committed(CommittedParts::AUTHORED);
    assert!(!wait.stopped_within(Duration::from_millis(20)));
    assert_eq!(
        wait.wait(soon()),
        Woken::Committed(CommittedParts::AUTHORED)
    );
    assert_eq!(wait.wait(Some(Instant::now())), Woken::TimedOut);
    // A stop ends the wait however long it has left, and comes first.
    let stopping = stop.clone();
    let thread = std::thread::spawn(move || stopping.cancel());
    assert_eq!(wait.wait(None), Woken::Stopped);
    thread.join().unwrap();
    events.committed(CommittedParts::AUTHORED);
    assert_eq!(wait.wait(soon()), Woken::Stopped);
}
