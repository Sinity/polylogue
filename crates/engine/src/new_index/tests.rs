use super::*;
use crate::import::tests::engine;
use polylogue_store::fault::{self, Action};
use polylogue_testkit::{ClaudeHome, claude_user};
use std::time::{Duration, Instant};

#[test]
fn a_same_cut_retry_due_during_settlement_runs_only_after_selection() {
    fault::clear();
    let home = ClaudeHome::new();
    home.append("retry.jsonl", &claude_user("u1", "retry", "pending text"));
    let (mut engine, _lock) = engine(&home, 4096);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    let before = engine.writer.archive_position();
    fault::arm("parse", "retry.jsonl", Action::Fail, 0, 1);
    fault::arm("index.new.finished", "", Action::Hold, 0, 1);
    let serving = Arc::new(RwLock::new(engine.writer()));
    let (reply, answer) = mpsc::sync_channel(1);
    engine.build_new_index(serving, None, reply);
    let mut report = Report::default();
    let deadline = Some(Instant::now() + Duration::from_secs(60));
    engine
        .drive_catch_up(&mut report, deadline, |engine| {
            Ok(engine
                .new_index
                .as_ref()
                .is_none_or(|index| index.settling.is_some()))
        })
        .unwrap();
    assert!(fault::wait_held_within(Duration::from_secs(30)));
    let State::Online(candidate) = &mut engine.new_index.as_mut().unwrap().state else {
        panic!("expected an online candidate")
    };
    let retries = &mut candidate.catch_up.retries;
    let key = retries.keys().next().unwrap().clone();
    let failure = retries.failures().next().unwrap().clone();
    retries.failed(key, failure, Some(Instant::now()));
    fault::arm("parse", "retry.jsonl", Action::Record, 0, 1);
    engine.step_new_index(false).unwrap();
    let State::Online(candidate) = &engine.new_index.as_ref().unwrap().state else {
        panic!("selected before settlement")
    };
    let still_due = candidate
        .catch_up
        .wakes_at()
        .is_some_and(|at| at <= Instant::now());
    fault::release();
    assert!(still_due, "dispatch consumed a retry during settlement");
    engine
        .drive_catch_up(&mut report, deadline, |engine| {
            Ok(engine.new_index.is_none())
        })
        .unwrap();
    let installed = answer.try_recv().unwrap().unwrap();
    assert_eq!(
        (installed.inputs, installed.authored),
        (before.inputs, before.authored)
    );
    assert!(home.texts("retry").is_empty());
    assert_eq!(fault::recorded("parse").len(), 1);
    engine
        .drive_catch_up(&mut report, deadline, |engine| {
            Ok(engine.catch_up.retries.is_empty() && engine.catch_up.quiet())
        })
        .unwrap();
    assert_eq!(home.texts("retry"), ["pending text"]);
    assert_eq!(fault::recorded("parse").len(), 2);
    fault::clear();
}
