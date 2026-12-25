use super::*;
use polylogue_testkit::{ClaudeHome, claude_user};

/// Compares until the status says `wanted`.
fn wait_for_stall(status: &SharedLoopStatus, wanted: bool) -> Option<CaptureStall> {
    status
        .wait_for(Instant::now() + Duration::from_secs(60), |status| {
            status.capture_stalled.is_some() == wanted
        })
        .expect("the capture check tells status")
        .capture_stalled
}

/// The loop is held in the middle of a commit, as a writer that does not
/// answer holds it: what grows meanwhile is a stall, and no longer once the
/// loop goes on.
#[cfg(feature = "faults")]
#[test]
fn files_that_grow_while_the_loop_stands_still_are_a_stall_until_it_goes_on() {
    use crate::{Lifetime, LoopMsg};
    use polylogue_store::fault::{self, Action};
    fault::clear();
    let home = ClaudeHome::new();
    let (mut engine, lock) = crate::import::tests::engine(&home, 1 << 20);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    let config = engine.config.clone();
    let reads = Arc::clone(&engine.reads);
    let stop = engine.archive.stop().clone();
    home.append("held.jsonl", &claude_user("h", "held", "held"));
    fault::arm("capture.after_commit", "", Action::Hold, 0, 1);
    let release = fault::ReleaseOnDrop;
    let status = Arc::new(SharedLoopStatus::default());
    let (tx, rx) = crossbeam_channel::unbounded();
    let ended = tx.clone();
    let run = {
        let status = Arc::clone(&status);
        std::thread::spawn(move || {
            let _lock = lock;
            engine.run(tx, rx, &status, Lifetime::UntilStopped, || {})
        })
    };
    assert!(fault::wait_held_within(Duration::from_secs(30)));

    let growth = Arc::new(Growth::default());
    let now = config.clock.now().into();
    let _comparing: Comparing = Comparing::every(
        Duration::from_millis(20),
        Duration::from_millis(100),
        Arc::clone(&growth),
        config,
        reads,
        Arc::clone(&status),
        &stop,
    )
    .unwrap();
    home.append("arrived.jsonl", &claude_user("a", "arrived", "one"));
    growth.changed(&home.file("arrived.jsonl"), now);
    // Nothing captures this one, so nothing waits for it.
    home.append("notes.unknown", "not a session");
    growth.changed(&home.file("notes.unknown"), now);
    let stall = wait_for_stall(&status, true).unwrap();
    assert_eq!(
        (stall.since, stall.files, stall.path),
        (now, 1, home.file("arrived.jsonl"))
    );

    drop(release);
    assert_eq!(wait_for_stall(&status, false), None);
    // The stall ends with the stored bytes; their parse comes after it.
    status
        .wait_for(Instant::now() + Duration::from_secs(60), |status| {
            !status.busy
        })
        .expect("the loop finishes its work");
    assert_eq!(home.texts("arrived"), ["one"]);
    ended.send(LoopMsg::Stop).unwrap();
    run.join().unwrap().unwrap();
    fault::clear();
}
