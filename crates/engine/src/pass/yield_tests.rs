use super::*;
use polylogue_model::authorship::{Author, Authorship, Channel};
use polylogue_store::fault::{self, Action};
use polylogue_testkit::{ClaudeHome, claude_user};

fn import(
    tx: &crossbeam_channel::Sender<LoopMsg>,
    path: PathBuf,
) -> std::sync::mpsc::Receiver<Result<ImportReport, ImportFailure>> {
    let (reply, receive) = std::sync::mpsc::sync_channel(1);
    tx.send(LoopMsg::Import {
        paths: vec![path],
        format: Some("claude-code".into()),
        dry_run: false,
        authorship: Authorship {
            author: Author::Operator,
            via: Channel::Cli,
        },
        parent: None,
        reply,
    })
    .unwrap();
    receive
}

fn wait_for(mut ready: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(15);
    while !ready() {
        assert!(
            Instant::now() < deadline,
            "the loop did not reach the expected state"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

struct Release;
impl Drop for Release {
    fn drop(&mut self) {
        fault::release();
    }
}

#[test]
fn a_watch_notice_consumed_during_a_pass_still_starts_the_next_pass() {
    let home = ClaudeHome::new();
    let (mut engine, lock) = crate::import::tests::engine(&home, 1 << 20);
    // Settle the first sweep, then start a pass whose only work creates no
    // pending summary that could wake the loop after it finishes.
    assert!(engine.run_pass().unwrap().errors.is_empty());
    std::fs::write(home.file("empty.jsonl"), "{}\n").unwrap();

    let (tx, rx) = crossbeam_channel::unbounded();
    let (watch_tx, watch_rx) = crossbeam_channel::unbounded();
    engine.watcher = Some(watch::Roots::new(&engine.config, watch_tx).unwrap());
    engine.wake = Some(tx.clone());
    engine.requests = Some(Requests::new(rx));

    // The pass already took its watched paths. Forward just the watcher's
    // first wake while capture is held, so the active pass can consume it.
    fault::arm("capture.after_commit", "", Action::Hold, 0, 1);
    let release = Release;
    let run = std::thread::spawn(move || {
        let _lock = lock;
        let status = Arc::new(SharedLoopStatus::default());
        engine.run_passes(&status, Lifetime::UntilStopped).unwrap()
    });
    wait_for(fault::held);
    let arrived = home.file("arrived.jsonl");
    let bytes = claude_user("arrived", "arrived", "new live file");
    std::fs::write(&arrived, &bytes).unwrap();
    let wake = watch_rx.recv_timeout(Duration::from_secs(10)).unwrap();
    assert!(matches!(wake, LoopMsg::Changed));
    tx.send(wake).unwrap();
    drop(release);

    let pool = home.reads();
    let deadline = Instant::now() + Duration::from_secs(15);
    let mut captured = false;
    while !captured && Instant::now() < deadline {
        captured = pool
            .reader()
            .unwrap()
            .known_watched_input_at("test-machine", arrived.as_os_str().as_encoded_bytes())
            .unwrap()
            .is_some_and(|input| input.stored == bytes.len() as u64);
        if !captured {
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    tx.send(LoopMsg::Stop).unwrap();
    let summary = run.join().unwrap();
    assert!(summary.work.errors.is_empty(), "{summary:?}");
    assert!(
        captured,
        "the recorded file change waited for a second wake"
    );
}

#[test]
fn an_expired_file_turn_leaves_room_for_later_notices() {
    let directory = tempfile::tempdir().unwrap();
    let create = |name: &str| {
        let path = directory.path().join(name);
        std::fs::File::create(&path).unwrap();
        path
    };
    let first: BTreeSet<PathBuf> = (0..LIVE_BURST)
        .map(|number| create(&format!("early-{number:02}")))
        .collect();
    let later = create("later");
    let mut notices = FileNotices::default();
    notices.paths.extend(first.iter().cloned());
    notices.paths.insert(later.clone());
    let selected = notices.take_turn();
    assert_eq!(selected, first);

    // The turn ran out of time, so the same eight files all return.
    notices.paths.extend(selected);
    assert_eq!(notices.take_turn(), BTreeSet::from([later]));
    assert_eq!(notices.take_turn(), first);
}

#[test]
fn an_import_yield_keeps_watched_progress_and_a_new_live_path() {
    let home = ClaudeHome::new();
    let first = claude_user("u1", "watched", "first");
    let second = claude_user("u2", "watched", "later");
    let third = claude_user("u3", "watched", "third");
    let bytes = format!("{first}{second}{third}");
    let gone = home.file("gone.jsonl");
    let (mut engine, lock) = crate::import::tests::engine(&home, first.len() as u64);
    std::fs::write(&gone, claude_user("gone", "gone", "removed file")).unwrap();
    assert_eq!(engine.run_pass().unwrap().full_scans, 1);
    // No watcher registered this unlink before the next full walk.
    std::fs::remove_file(&gone).unwrap();
    let watched = home.file("watched.jsonl");
    std::fs::write(&watched, &bytes).unwrap();
    let exported = home.dir.path().join("explicit.jsonl");
    std::fs::write(
        &exported,
        claude_user("imported", "explicit", "explicit import"),
    )
    .unwrap();
    engine.config.live_every = Duration::from_millis(10);
    let (tx, rx) = crossbeam_channel::unbounded();
    engine.watcher = Some(watch::Roots::new(&engine.config, tx.clone()).unwrap());
    engine.wake = Some(tx.clone());
    let requests = Requests::new(rx);
    let yielding = Arc::clone(&requests.yielding);
    engine.requests = Some(requests);
    let status = Arc::new(SharedLoopStatus::default());
    let running = Arc::clone(&status);

    // Pause the first watched range after its archive commit but before the
    // capture writer acknowledges it. The request must reach the loop
    // before it can start reading the following range.
    fault::arm("capture.after_commit", "", Action::Hold, 0, 1);
    let release = Release;
    let run = std::thread::spawn(move || {
        let _lock = lock;
        engine.run_passes(&running, Lifetime::UntilStopped).unwrap()
    });
    wait_for(fault::held);
    let pool = home.reads();
    {
        let reader = pool.reader().unwrap();
        let held = reader
            .known_watched_input_at("test-machine", watched.as_os_str().as_encoded_bytes())
            .unwrap()
            .unwrap();
        assert_eq!(held.stored, first.len() as u64);
        assert_eq!(held.chain, Some(1));
    }
    let reply = import(&tx, exported.clone());
    wait_for(|| yielding.load(std::sync::atomic::Ordering::Acquire));
    std::fs::write(
        home.file("arrived.jsonl"),
        claude_user("arrived", "arrived", "new live file"),
    )
    .unwrap();
    drop(release);

    let report = reply
        .recv_timeout(Duration::from_secs(15))
        .unwrap()
        .unwrap();
    assert_eq!(report.imported, [exported]);
    assert!(report.pass.errors.is_empty(), "{report:?}");
    wait_for(|| {
        !status.get().busy && status.get().passes >= 2 && !home.texts("arrived").is_empty()
    });
    tx.send(LoopMsg::Stop).unwrap();
    let summary = run.join().unwrap();
    assert!(summary.work.errors.is_empty(), "{summary:?}");
    assert_eq!(summary.work.full_scans, 1);
    assert_eq!(home.texts("watched"), ["first", "later", "third"]);
    assert_eq!(home.texts("arrived"), ["new live file"]);
    let reader = pool.reader().unwrap();
    let removed = reader
        .known_watched_input_at("test-machine", gone.as_os_str().as_encoded_bytes())
        .unwrap()
        .unwrap();
    assert!(removed.facts.is_none());
    assert_eq!(home.texts("gone"), ["removed file"]);
    let known = reader
        .known_watched_input_at("test-machine", watched.as_os_str().as_encoded_bytes())
        .unwrap()
        .unwrap();
    let blobs = Archive::at(&home.root).blobs().unwrap();
    assert_eq!(known.chain, Some(1));
    assert_eq!(known.stored, bytes.len() as u64);
    assert_eq!(
        reader
            .stored_range(&known.input_id, 1, 0, known.stored, &blobs)
            .unwrap(),
        bytes.as_bytes()
    );
}

#[test]
fn a_walk_error_before_an_import_keeps_watched_checkpoints_and_schedules() {
    let home = ClaudeHome::new();
    let watched = home.file("watched.jsonl");
    std::fs::write(&watched, claude_user("u1", "watched", "stored")).unwrap();
    let (mut engine, _lock) = crate::import::tests::engine(&home, 1 << 20);
    assert!(engine.run_pass().unwrap().errors.is_empty());
    engine.config.live_every = Duration::from_millis(10);
    let checkpoint = |engine: &Engine| {
        let state = &engine.inputs[&watched];
        (state.facts, state.stored, state.chain)
    };
    let before = checkpoint(&engine);
    assert!(before.1 > 0);

    let other = home.home.join(".gemini");
    std::fs::create_dir_all(&other).unwrap();
    std::fs::write(other.join("unreadable"), "synthetic content").unwrap();
    std::fs::write(
        home.file("new.jsonl"),
        claude_user("new", "new", "newly watched"),
    )
    .unwrap();
    let exported = home.dir.path().join("explicit.jsonl");
    std::fs::write(&exported, claude_user("imported", "explicit", "imported")).unwrap();
    let (tx, rx) = crossbeam_channel::unbounded();
    let requests = Requests::new(rx);
    let yielding = Arc::clone(&requests.yielding);
    engine.requests = Some(requests);

    fault::arm("source.walk", other.to_str().unwrap(), Action::Fail, 0, 1);
    fault::arm("capture.after_commit", "", Action::Hold, 0, 1);
    let release = Release;
    let run = std::thread::spawn(move || {
        let result = engine.read_pass(true, false, &BTreeSet::new(), &mut PassProgress::new());
        (engine, result.unwrap())
    });
    wait_for(fault::held);
    let reply = import(&tx, exported.clone());
    wait_for(|| yielding.load(std::sync::atomic::Ordering::Acquire));
    drop(release);

    let (mut engine, paused_outcome) = run.join().unwrap();
    let paused = paused_outcome.pass;
    let seen = paused_outcome.remaining;
    assert!(paused.more_work);
    assert_eq!(paused.full_scans, 1);
    assert_eq!(paused.errors.len(), 1, "{paused:?}");
    assert!(
        paused.errors[0]
            .to_string()
            .contains("injected fault at source.walk")
    );
    assert_eq!(checkpoint(&engine), before, "the unrelated walk failed");
    let collectors_at = engine
        .collectors_at
        .expect("collectors retain their last run");
    let import = engine.requests.as_mut().unwrap().queued().unwrap();
    let mut summary = RunSummary::default();
    engine.answer(
        import,
        &|_| {},
        true,
        &mut summary,
        &mut FileNotices::default(),
    );
    assert_eq!(reply.try_recv().unwrap().unwrap().imported, [exported]);
    let resumed = engine
        .read_pass(
            false,
            true,
            &seen.into_iter().collect(),
            &mut PassProgress::new(),
        )
        .unwrap()
        .pass;
    assert_eq!(resumed.full_scans, 0);
    assert_eq!(engine.collectors_at, Some(collectors_at));
    assert_eq!(home.texts("watched"), ["stored"]);
}

#[test]
fn a_rejected_disappearance_is_retried_after_the_writer_flush() {
    let home = ClaudeHome::new();
    let gone = home.file("gone.jsonl");
    std::fs::write(&gone, claude_user("gone", "gone", "stored")).unwrap();
    let (mut engine, _lock) = crate::import::tests::engine(&home, 1 << 20);
    assert!(engine.run_pass().unwrap().errors.is_empty());
    std::fs::remove_file(&gone).unwrap();

    fault::arm("write.archive_commit", "", Action::Fail, 0, u32::MAX);
    let failed = engine
        .read_pass(
            false,
            false,
            &BTreeSet::from([gone.clone()]),
            &mut PassProgress::new(),
        )
        .unwrap()
        .pass;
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
    assert!(
        observed().is_some(),
        "the rejected disappearance did not commit"
    );

    // A notified-file turn can load the checkpoint cache before the next
    // ordinary pass. No second notice of the disappearance arrives.
    engine.load().unwrap();
    let retry = engine
        .read_pass(false, false, &BTreeSet::new(), &mut PassProgress::new())
        .unwrap()
        .pass;
    assert!(retry.errors.is_empty(), "{retry:?}");
    assert_eq!(retry.full_scans, 0);
    assert!(observed().is_none());
    assert_eq!(home.texts("gone"), ["stored"]);
}

#[test]
fn a_notified_browser_file_commits_between_two_queued_imports() {
    use polylogue_model::capture_log::{Header, MAGIC};
    use serde_json::json;

    let home = ClaudeHome::new();
    let (mut engine, lock) = crate::import::tests::engine(&home, 512);
    engine.config.live_every = Duration::from_secs(2);
    let older = (0..12)
        .map(|i| claude_user(&format!("older-{i}"), "older", &format!("older {i}")))
        .collect::<String>();
    std::fs::write(home.file("older.jsonl"), older).unwrap();
    let browser = engine
        .config
        .spool_dir("browser-capture")
        .join("chatgpt/notified.json");
    std::fs::create_dir_all(browser.parent().unwrap()).unwrap();
    let payload = serde_json::to_vec(&json!({
        "polylogue_capture_kind": "browser_llm_session", "schema_version": 1,
        "provenance": {"captured_at": "2026-10-01T00:00:00Z"},
        "session": {"provider": "chatgpt", "provider_session_id": "notified",
            "turns": [{"provider_turn_id": "live-first", "role": "user", "text": "Notified"}]}
    }))
    .unwrap();
    let mut frame = MAGIC.to_vec();
    frame.extend(Header::of(&payload).encode());
    frame.extend(payload);
    let exports: Vec<_> = ["first", "second"]
        .into_iter()
        .map(|id| {
            let path = home.dir.path().join(format!("{id}.jsonl"));
            std::fs::write(&path, claude_user(id, id, id)).unwrap();
            path
        })
        .collect();

    let (tx, rx) = crossbeam_channel::unbounded();
    let (watch_tx, watch_rx) = crossbeam_channel::unbounded();
    engine.watcher = Some(watch::Roots::new(&engine.config, watch_tx).unwrap());
    // A real burst of directory events sorts ahead of the browser spool.
    // These paths need the ordinary walk and must not spend file slots.
    let project = home.file("older.jsonl");
    let noise: BTreeSet<_> = (0..120)
        .map(|number| project.with_file_name(format!("directory-{number:03}")))
        .collect();
    for path in &noise {
        assert!(path < &browser);
        std::fs::create_dir(path).unwrap();
    }
    let mut observed = BTreeSet::new();
    wait_for(|| {
        observed.extend(engine.watcher.as_mut().unwrap().take_notices());
        noise.is_subset(&observed)
    });
    while watch_rx.try_recv().is_ok() {}
    engine.wake = Some(tx.clone());
    engine.requests = Some(Requests::new(rx));
    let first = import(&tx, exports[0].clone());
    // The first import is taken before discovery and cannot be interrupted.
    fault::arm("capture.after_commit", "", Action::Hold, 0, 1);
    let release = Release;
    let run = std::thread::spawn(move || {
        let _lock = lock;
        let status = Arc::new(SharedLoopStatus::default());
        engine.run_passes(&status, Lifetime::UntilIdle).unwrap()
    });
    wait_for(fault::held);
    std::fs::write(&browser, &frame).unwrap();
    // This signal comes from the actual watcher. The file remains in its
    // recorded path set, even though the test consumes the wake-up.
    assert!(matches!(
        watch_rx.recv_timeout(Duration::from_secs(10)).unwrap(),
        LoopMsg::Changed
    ));
    let second = import(&tx, exports[1].clone());
    assert!(matches!(
        first.try_recv(),
        Err(std::sync::mpsc::TryRecvError::Empty)
    ));
    drop(release);

    for (reply, path) in [first, second].into_iter().zip(&exports) {
        let report = reply
            .recv_timeout(Duration::from_secs(15))
            .unwrap()
            .unwrap();
        assert_eq!(report.imported.as_slice(), std::slice::from_ref(path));
        assert!(report.pass.errors.is_empty(), "{report:?}");
    }
    let summary = run.join().unwrap();
    assert!(summary.work.errors.is_empty(), "{summary:?}");
    assert_eq!(summary.work.full_scans, 1);
    assert_eq!(home.texts("older").len(), 12);
    let commit = |path: &Path| {
        home.read(|reader| {
            reader.query(
                "SELECT min(commit_number) AS committed FROM inputs.observation
                 WHERE machine='test-machine' AND path_bytes=CAST(?1 AS BLOB)",
                &[polylogue_store::SqlValue::Text(
                    path.to_str().unwrap().into(),
                )],
            )
        })[0]["committed"]
            .as_i64()
            .expect("the exact source path was observed")
    };
    let browser_commit = commit(&browser);
    assert!(commit(&exports[0]) < browser_commit);
    assert!(browser_commit < commit(&exports[1]));
    let pool = home.reads();
    let reader = pool.reader().unwrap();
    let stored = reader
        .known_watched_input_at("test-machine", browser.as_os_str().as_encoded_bytes())
        .unwrap()
        .unwrap();
    let blobs = Archive::at(&home.root).blobs().unwrap();
    assert_eq!(
        reader
            .stored_range(&stored.input_id, 1, 0, stored.stored, &blobs)
            .unwrap(),
        frame
    );
}

#[test]
fn an_import_already_queued_does_not_consume_the_requested_source_walk() {
    let home = ClaudeHome::new();
    let (mut engine, _lock) = crate::import::tests::engine(&home, 1 << 20);
    assert_eq!(engine.run_pass().unwrap().full_scans, 1);
    // No watcher was running when this file appeared. Only the new loop's
    // requested source walk can introduce it before the next periodic scan.
    std::fs::write(
        home.file("missed.jsonl"),
        claude_user("u1", "missed", "missing before the walk"),
    )
    .unwrap();
    let exported = home.dir.path().join("explicit.jsonl");
    std::fs::write(
        &exported,
        claude_user("imported", "explicit", "explicit import"),
    )
    .unwrap();
    let (tx, rx) = crossbeam_channel::unbounded();
    let reply = import(&tx, exported.clone());
    let status = Arc::new(SharedLoopStatus::default());
    let summary = engine
        .run(tx, rx, &status, Lifetime::UntilIdle, || {})
        .unwrap();
    let report = reply.try_recv().unwrap().unwrap();
    assert_eq!(report.imported, [exported]);
    assert_eq!(summary.work.full_scans, 1);
    assert_eq!(home.texts("missed"), ["missing before the walk"]);
}

#[test]
fn an_empty_index_serves_a_live_write_and_the_first_turn_before_resuming_the_walk() {
    let home = ClaudeHome::new();
    for i in 0..8 {
        std::fs::write(
            home.file(&format!("stored-{i}.jsonl")),
            claude_user(&format!("u-{i}"), &format!("stored-{i}"), "stored text"),
        )
        .unwrap();
    }
    {
        let (mut engine, _lock) = crate::import::tests::engine(&home, 1 << 20);
        assert!(engine.run_pass().unwrap().errors.is_empty());
        assert_eq!(home.count("SELECT count(*) AS n FROM message"), 8);
    }
    polylogue_testkit::delete_index(&home.root);
    let live = home.file("live.jsonl");
    std::fs::write(&live, claude_user("live-u", "live", "live text")).unwrap();
    let first_count = {
        let (mut engine, _lock) = crate::import::tests::engine(&home, 1 << 20);
        engine.config.workers = 1;
        // A discovered live file is ready now. Pause catch-up after a page
        // for the full source walk already due on the next pass.
        engine.watched_loaded = true;
        engine.last_source_walk = Some(Instant::now() - SOURCE_RECONCILE_EVERY);
        let turn = engine
            .read_pass(
                false,
                false,
                &BTreeSet::from([live]),
                &mut PassProgress::new(),
            )
            .unwrap();
        assert!(turn.pass.errors.is_empty());
        assert!(turn.pass.more_work);
        assert_eq!(home.texts("live"), ["live text"]);
        let count = home.count("SELECT count(*) AS n FROM message");
        assert!(
            (2..=3).contains(&count),
            "first turn exposed {count} messages"
        );
        count
    };

    let (mut engine, _lock) = crate::import::tests::engine(&home, 1 << 20);
    assert_eq!(home.count("SELECT count(*) AS n FROM message"), first_count);
    assert!(engine.run_pass().unwrap().errors.is_empty());
    assert_eq!(home.count("SELECT count(*) AS n FROM message"), 9);
    assert_eq!(home.texts("live"), ["live text"]);
}

#[test]
fn catch_up_pause_does_not_requeue_unchanged_watched_files() {
    let home = ClaudeHome::new();
    let mut all_paths = BTreeSet::new();
    for i in 0..8 {
        let path = home.file(&format!("unchanged-{i}.jsonl"));
        std::fs::write(
            &path,
            claude_user(&format!("u-{i}"), &format!("sess-{i}"), "steady"),
        )
        .unwrap();
        all_paths.insert(path);
    }
    let (mut engine, _lock) = crate::import::tests::engine(&home, 1 << 20);
    assert!(engine.run_pass().unwrap().errors.is_empty());

    // Force a fresh full catch-up sweep whose page size (4 inputs at 1 worker)
    // is smaller than the 8 stored inputs, and age last_source_walk so
    // catch_up pauses between pages with live_waiting=true.
    engine.config.workers = 1;
    engine.catch_up.restart();
    engine.last_source_walk = Some(Instant::now() - SOURCE_RECONCILE_EVERY);
    let mut progress = PassProgress::new();
    let outcome = engine
        .read_pass(false, false, &all_paths, &mut progress)
        .unwrap();
    assert!(outcome.pass.more_work);
    assert!(engine.catch_up.running());
    assert!(outcome.watched_finished);
    assert!(
        outcome.remaining.is_empty(),
        "unchanged watched files must not be re-queued when catch-up pauses: {:?}",
        outcome.remaining
    );

    // Finish the sweep cleanly, then verify a periodic discover check with no
    // new archive commits finishes immediately without starting another sweep.
    engine.last_source_walk = Some(Instant::now());
    let finished = engine
        .read_pass(false, true, &BTreeSet::new(), &mut PassProgress::new())
        .unwrap();
    assert!(!finished.pass.more_work);
    assert!(!engine.catch_up.running());

    engine.catch_up.sweep_again();
    let mut pass = Pass::default();
    assert!(!engine.catch_up(&mut pass).unwrap());
    assert!(!engine.catch_up.running());
    assert!(!engine.catch_up_pending().unwrap());
}
