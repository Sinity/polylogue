use super::*;
use polylogue_store::fault::{self, Action};
use polylogue_testkit::{ClaudeHome, claude_user};

fn wait_for(what: &str, mut ready: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(15);
    while !ready() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// A file that appears while the loop is working is captured without a
/// further event: the watcher's one wake-up may be taken while the loop is
/// busy with something else.
#[test]
fn a_change_seen_while_the_loop_works_is_captured_without_another_event() {
    fault::clear();
    let home = ClaudeHome::new();
    let (mut engine, lock) = crate::import::tests::engine(&home, 1 << 20);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    std::fs::write(home.file("first.jsonl"), claude_user("f", "first", "one")).unwrap();
    fault::arm("capture.after_commit", "", Action::Hold, 0, 1);
    let release = fault::ReleaseOnDrop;
    let (tx, rx) = crossbeam_channel::unbounded();
    let stop = tx.clone();
    let run = std::thread::spawn(move || {
        let _lock = lock;
        let status = Arc::new(SharedLoopStatus::default());
        engine.run(tx, rx, &status, Lifetime::UntilStopped, || {})
    });
    wait_for("the held capture", fault::held);
    let arrived = home.file("arrived.jsonl");
    std::fs::write(&arrived, claude_user("a", "arrived", "new live file")).unwrap();
    drop(release);
    wait_for("the file that arrived", || {
        home.texts("arrived") == ["new live file"]
    });
    stop.send(LoopMsg::Stop).unwrap();
    let summary = run.join().unwrap().unwrap();
    assert!(summary.work.errors.is_empty(), "{summary:?}");
    fault::clear();
}

/// A location's file is gone and the archive refuses the observation:
/// capture's copy of the archive's facts is read again, and the next look
/// records it.
#[test]
fn a_disappearance_the_archive_refused_is_recorded_at_the_next_look() {
    fault::clear();
    let home = ClaudeHome::new();
    let gone = home.file("gone.jsonl");
    std::fs::write(&gone, claude_user("gone", "gone", "stored")).unwrap();
    let (mut engine, _lock) = crate::import::tests::engine(&home, 1 << 20);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    std::fs::remove_file(&gone).unwrap();
    fault::arm("write.archive_commit", "", Action::Fail, 0, u32::MAX);
    let failed = engine.run_until_idle().unwrap();
    fault::clear();
    assert!(
        failed.errors.iter().any(|error| error
            .to_string()
            .contains("injected fault at write.archive_commit")),
        "{failed:?}"
    );
    let observed = || {
        home.reads()
            .reader()
            .unwrap()
            .known_watched_input_at("test-machine", gone.as_os_str().as_encoded_bytes())
            .unwrap()
            .unwrap()
            .facts
    };
    assert!(observed().is_some(), "the refused observation committed");
    let retry = engine.run_until_idle().unwrap();
    assert!(retry.errors.is_empty(), "{retry:?}");
    assert!(observed().is_none());
    assert_eq!(home.texts("gone"), ["stored"]);
}

/// The loop is not said to be idle while it cannot tell whether summaries
/// are left: it says so, and counts again by itself.
#[test]
fn a_loop_that_cannot_count_its_summaries_is_busy_and_says_why() {
    fault::clear();
    let home = ClaudeHome::new();
    let (mut engine, lock) = crate::import::tests::engine(&home, 1 << 20);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    engine.config.live_every = Duration::from_millis(20);
    fault::arm("loop.summaries_pending", "", Action::Fail, 0, u32::MAX);
    let status = Arc::new(SharedLoopStatus::default());
    let (tx, rx) = crossbeam_channel::unbounded();
    let stop = tx.clone();
    let run = {
        let status = Arc::clone(&status);
        std::thread::spawn(move || {
            let _lock = lock;
            engine.run(tx, rx, &status, Lifetime::UntilStopped, || {})
        })
    };
    let said = |status: &crate::LoopStatus| {
        status.last_report.errors.iter().any(|error| {
            error
                .to_string()
                .contains("counting the sessions to summarize")
        })
    };
    wait_for("the failed count", || said(&status.get()));
    assert!(status.get().busy);
    fault::clear();
    wait_for("the count made again", || {
        let status = status.get();
        !status.busy && status.last_report.errors.is_empty()
    });
    stop.send(LoopMsg::Stop).unwrap();
    run.join().unwrap().unwrap();
}
