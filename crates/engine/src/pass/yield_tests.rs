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
    struct Release;
    impl Drop for Release {
        fn drop(&mut self) {
            fault::release();
        }
    }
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
