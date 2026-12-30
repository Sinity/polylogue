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
    let (reply, answer) = mpsc::sync_channel(1);
    engine.build_new_index(None, reply);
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
    engine.step_new_index();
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
    let selected = answer.try_recv().unwrap().unwrap();
    selected.sync.unwrap();
    let installed = selected.through;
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

/// Forty old files and two newer ones, all stored, beside an index
fn emptied_index() -> ClaudeHome {
    let home = ClaudeHome::new();
    let write = |session: &str, text: &str, days_ago: u64| {
        home.append(
            &format!("{session}.jsonl"),
            &claude_user(&format!("u-{session}"), session, text),
        );
        let now = home.config(4096).clock.now_ms() as u64;
        std::fs::OpenOptions::new()
            .write(true)
            .open(home.file(&format!("{session}.jsonl")))
            .unwrap()
            .set_modified(
                std::time::UNIX_EPOCH + Duration::from_millis(now - days_ago * 86_400_000),
            )
            .unwrap();
    };
    for n in 0..40 {
        write(&format!("old{n}"), "older text", 30 + n);
    }
    write("new0", "recent text", 1);
    write("new1", "recent text", 6);
    {
        let (mut engine, _lock) = engine(&home, 4096);
        assert!(engine.run_until_idle().unwrap().errors.is_empty());
    }
    std::fs::remove_dir_all(home.root.join("index")).unwrap();
    home
}

/// The directories of the indexes, and whether each is still being filled
/// beside the serving one.
fn generations(home: &ClaudeHome) -> Vec<(String, bool)> {
    std::fs::read_dir(home.root.join("index"))
        .unwrap()
        .map(|entry| entry.unwrap())
        .filter(|entry| entry.file_type().unwrap().is_dir())
        .map(|entry| {
            (
                entry.file_name().into_string().unwrap(),
                entry.path().join("unfinished").exists(),
            )
        })
        .collect()
}

fn parsed(home: &ClaudeHome) -> i64 {
    home.count("SELECT count(*) AS n FROM session")
}

/// Over an emptied index the loop fills a second index with everything while
/// the first one serves and takes in the newest sessions, and swaps. A stop
/// in between leaves the second index, and the next start goes on with it.
#[test]
fn a_large_backlog_is_filled_beside_the_newest_sessions_and_across_a_stop() {
    fault::clear();
    let home = emptied_index();
    fault::arm("index.new.finished", "", Action::Hold, 0, 1);
    let deadline = || Some(Instant::now() + Duration::from_secs(60));
    let left = {
        let (mut engine, _lock) = engine(&home, 4096);
        engine.config.replace_above = 1;
        // The archive is unchanged: only stored originals are read.
        engine.config.captures = false;
        engine
            .drive(&mut Report::default(), deadline(), |engine| {
                matches!(&engine.new_index, Some(NewIndex { state: State::Online(index), .. })
                    if index.writer.sender().read_pool(1, 1 << 20).unwrap().reader().unwrap()
                        .query("SELECT count(*) AS n FROM parse_state", &[]).unwrap()[0]["n"]
                        .as_i64().unwrap() >= 5)
            })
            .unwrap();
        engine
            .drive(&mut Report::default(), deadline(), |_| {
                home.texts("new0") == ["recent text"] && home.texts("new1") == ["recent text"]
            })
            .unwrap();
        assert!(
            engine.new_index.is_some(),
            "the newest sessions became readable only with the second index"
        );
        assert!(
            parsed(&home) < 42,
            "the serving index took in the whole backlog"
        );
        let unfinished: Vec<_> = generations(&home).into_iter().filter(|(_, u)| *u).collect();
        assert_eq!(unfinished.len(), 1);
        fault::release();
        unfinished[0].0.clone()
    };
    let (mut engine, _lock) = engine(&home, 4096);
    engine.config.replace_above = 1;
    engine.config.captures = false;
    assert_eq!(home.texts("new0"), ["recent text"], "it serves at once");
    let mut report = Report::default();
    engine
        .drive(&mut report, deadline(), |engine| {
            engine.backlog_judged && engine.new_index.is_none() && engine.quiet()
        })
        .unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(parsed(&home), 42);
    let selected = home.index_db().canonicalize().unwrap();
    assert!(
        selected.starts_with(home.root.canonicalize().unwrap().join("index").join(&left)),
        "another index than the unfinished one serves"
    );
    assert!(generations(&home).iter().all(|(_, unfinished)| !unfinished));
    fault::clear();
}

/// What the serving index takes in meanwhile is part of the fill's time,
/// and does not keep it from being compared with the next.
#[test]
fn a_fill_in_two_stages_leaves_its_time_for_the_next() {
    use crate::{Lifetime, SharedLoopStatus};
    fault::clear();
    let home = emptied_index();
    let (mut engine, _lock) = engine(&home, 4096);
    engine.config.replace_above = 1;
    engine.config.captures = false;
    engine.fill_time.every = Duration::ZERO;
    assert_eq!(engine.archive.last_fill().unwrap(), None);
    let mut fill = || {
        let (tx, rx) = crossbeam_channel::unbounded();
        let status = Arc::new(SharedLoopStatus::default());
        engine
            .run(tx, rx, &status, Lifetime::UntilIdle, || {})
            .unwrap();
        assert_eq!(status.get().slow_fill, None);
        engine.archive.last_fill().unwrap()
    };
    let kept = fill().expect("a fill from empty is kept");
    assert!(kept.bytes > 0 && kept.seconds > 0.);
    assert_eq!(kept.reached.len(), 100);
    assert!(kept.reached.is_sorted() && kept.reached[99] <= kept.seconds);
    assert_eq!(fill(), Some(kept), "a run with nothing to fill is no fill");
    assert_eq!(home.texts("old0").len(), 1);
}

#[test]
fn sync_failure_after_selection_keeps_serving_the_new_index() {
    fault::clear();
    let home = ClaudeHome::new();
    home.append("keep.jsonl", &claude_user("u1", "keep", "before selection"));
    let (mut engine, _lock) = engine(&home, 4096);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    let before = home.read(|r| r.read_position()).index_instance;
    let through = engine.writer.archive_position();
    fault::arm(
        "index.install.after_rename",
        &home.root.to_string_lossy(),
        Action::Fail,
        0,
        1,
    );
    let (reply, answer) = mpsc::sync_channel(1);
    engine.build_new_index(None, reply);
    engine
        .drive_catch_up(
            &mut Report::default(),
            Some(Instant::now() + Duration::from_secs(60)),
            |engine| Ok(engine.new_index.is_none()),
        )
        .unwrap();
    let selected = answer.try_recv().unwrap().unwrap();
    assert!(selected.sync.is_err());
    assert!(selected.through.index_covers(&through));
    assert!(!engine.collect_indexes);
    let current = home.read(|r| r.read_position()).index_instance;
    assert_ne!(before, current);
    assert_eq!(
        engine
            .reads
            .reader()
            .unwrap()
            .read_position()
            .unwrap()
            .index_instance,
        current
    );

    home.append("keep.jsonl", &claude_user("u2", "keep", "after selection"));
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    assert_eq!(home.read(|r| r.read_position()).index_instance, current);
    assert_eq!(home.texts("keep"), ["before selection", "after selection"]);
    fault::clear();
}
