//! A watched change made while catch-up rebuilds a cold index is taken up
//! at the next page boundary: it is readable before catch-up has read most
//! of the older inputs.

use super::*;
use polylogue_engine::{Lifetime, SharedLoopStatus};
use polylogue_store::fault::{self, Action};
use std::sync::Arc;

fn wait_until(what: &str, mut ready: impl FnMut() -> bool) {
    let until = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while !ready() {
        assert!(
            std::time::Instant::now() < until,
            "timed out waiting for {what}"
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

#[test]
fn a_live_change_is_readable_before_catch_up_reads_the_older_inputs() {
    const OLD: i64 = 400;
    let w = ClaudeHome::new();
    for n in 0..OLD {
        let session = format!("old{n}");
        w.append(
            &format!("{session}.jsonl"),
            &(user(&format!("u{n}"), &session, "older text")
                + &assistant(&format!("a{n}"), &session, "reply")),
        );
    }
    w.append("live.jsonl", &user("l0", "live", "before the rebuild"));
    {
        let (mut engine, _lock) = w.engine(64 << 20);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    }
    delete_index(&w.root);

    let mut config = w.config(64 << 20);
    config.workers = 2;
    let (archive, lock) = Archive::open_or_create(&w.root).unwrap();
    let stop = archive.stop().clone();
    let mut engine = Engine::new(config, archive).unwrap();
    let (tx, rx) = crossbeam_channel::unbounded();
    let status = Arc::new(SharedLoopStatus::default());
    fault::clear();
    // Catch-up is held at its tenth parse while the watched file changes,
    // and again before it has read half of the older inputs.
    fault::arm("parse", "", Action::Hold, 10, 1);
    fault::arm("parse", "", Action::Hold, OLD as u32 / 2 - 20, 1);
    fault::arm("watch.event", "live.jsonl", Action::Record, 0, 1);
    let looping = {
        let status = Arc::clone(&status);
        std::thread::spawn(move || {
            let summary = engine.run(tx, rx, &status, Lifetime::UntilStopped, || {});
            drop(lock);
            summary
        })
    };
    assert!(
        fault::wait_held_within(std::time::Duration::from_secs(60)),
        "catch-up never reached its tenth parse"
    );
    w.append(
        "live.jsonl",
        &assistant("l1", "live", "written during catch-up"),
    );
    // Catch-up resumes only once the watcher has queued the change, so the
    // next page boundary sees it however the host schedules the watcher's
    // thread; releasing earlier let catch-up run ahead of the notification.
    fault::wait_recorded("watch.event");
    fault::release_held();
    let old = |w: &ClaudeHome| {
        w.count("SELECT count(*) AS n FROM session WHERE id LIKE 'claude-code:old%'")
    };
    assert!(
        fault::wait_held_within(std::time::Duration::from_secs(60)),
        "catch-up never reached its second hold"
    );
    let live = SessionId::parse("claude-code:live").unwrap();
    wait_until("the live change", || {
        match w
            .reads()
            .reader()
            .and_then(|reader| reader.messages(&live, false))
        {
            Ok(messages) => messages
                .iter()
                .any(|message| message.text() == "written during catch-up"),
            Err(error) => panic!("reading the live session: {error}"),
        }
    });
    let read_by_then = old(&w);
    assert!(
        read_by_then < OLD / 2,
        "catch-up read {read_by_then} of {OLD} older inputs before the live change"
    );
    fault::release();
    wait_until("every older input", || old(&w) == OLD);
    fault::clear();
    stop.cancel();
    let summary = looping.join().unwrap().unwrap();
    assert!(summary.work.errors.is_empty(), "{:?}", summary.work.errors);
}
