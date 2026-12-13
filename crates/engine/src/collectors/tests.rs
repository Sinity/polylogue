use super::*;
use std::io::{Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};

static WAITING: Collector = Collector {
    advance: Some(|paths, _| {
        use std::fs::OpenOptions;
        OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(paths.state.join("advanced"))
            .map(|_| ())
            .map_err(|error| error.to_string())
    }),
    sync: |paths, _stop| {
        let mut socket = UnixStream::connect(paths.spool).unwrap();
        assert!(paths.state.join("advanced").is_file());
        let mut reply = [0];
        socket.read_exact(&mut reply).unwrap();
        vec!["finished request".into()]
    },
};

#[test]
fn a_waiting_collector_runs_off_the_loop_thread_and_does_not_start_twice() {
    let temp = tempfile::tempdir().unwrap();
    let socket = temp.path().join("collector.sock");
    let listener = UnixListener::bind(&socket).unwrap();
    listener.set_nonblocking(true).unwrap();
    let home = polylogue_testkit::ClaudeHome::new();
    let (engine, _lock) = crate::import::tests::engine(&home, 64 << 10);
    let mut collectors = Collectors::default();
    let paths = CollectorPaths {
        home: temp.path(),
        state: temp.path(),
        spool: &socket,
    };
    assert!(
        collectors
            .run(
                "waiting",
                &WAITING,
                &paths,
                engine.capture.collector_archive()
            )
            .is_empty()
    );
    // A blocking accept waits for the worker while the calling thread is free.
    listener.set_nonblocking(false).unwrap();
    let (mut request, _) = listener.accept().unwrap();
    assert!(
        collectors
            .run(
                "waiting",
                &WAITING,
                &paths,
                engine.capture.collector_archive()
            )
            .is_empty()
    );
    assert_eq!(collectors.tasks.len(), 1);
    listener.set_nonblocking(true).unwrap();
    assert_eq!(
        listener.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
    request.write_all(&[1]).unwrap();
    let task = collectors.tasks.remove("waiting").unwrap();
    let errors = task.join().unwrap();
    assert_eq!(errors.len(), 1);
    assert!(errors[0].to_string().contains("finished request"));
}

static STOPPING: Collector = Collector {
    advance: None,
    sync: |paths, stop| {
        let mut socket = UnixStream::connect(paths.spool).unwrap();
        while !stop.load(Ordering::Relaxed) {
            std::thread::park_timeout(std::time::Duration::from_millis(5));
        }
        socket.write_all(&[1]).unwrap();
        Vec::new()
    },
};

#[test]
fn dropping_collectors_signals_stop_before_joining_the_workers() {
    let temp = tempfile::tempdir().unwrap();
    let socket = temp.path().join("collector.sock");
    let listener = UnixListener::bind(&socket).unwrap();
    let home = polylogue_testkit::ClaudeHome::new();
    let (engine, _lock) = crate::import::tests::engine(&home, 64 << 10);
    let mut collectors = Collectors::default();
    assert!(
        collectors
            .run(
                "stopping",
                &STOPPING,
                &CollectorPaths {
                    home: temp.path(),
                    state: temp.path(),
                    spool: &socket,
                },
                engine.capture.collector_archive(),
            )
            .is_empty()
    );
    let (mut request, _) = listener.accept().unwrap();
    drop(collectors);
    let mut stopped = [0];
    request.read_exact(&mut stopped).unwrap();
    assert_eq!(stopped, [1]);
}

static ARCHIVE_ACCEPTANCE: Collector = Collector {
    sync: |_, _| Vec::new(),
    advance: Some(|paths, accepted| {
        let requested =
            std::fs::read(paths.state.join("expected.json")).map_err(|e| e.to_string())?;
        if accepted(
            &paths.spool.join("1AbC.json"),
            polylogue_model::BlobHash::of(&requested),
            requested.len() as u64,
        )? {
            Ok(())
        } else {
            Err("revision is not archived".into())
        }
    }),
};

#[test]
fn collector_acceptance_requires_the_complete_archived_body() {
    let home = polylogue_testkit::ClaudeHome::new();
    let (mut engine, _lock) = crate::import::tests::engine(&home, 64 << 10);
    let spool = engine.config.state_dir().join("drive/ai-studio");
    std::fs::create_dir_all(&spool).unwrap();
    let paths = CollectorPaths {
        home: &home.home,
        state: home.dir.path(),
        spool: &spool,
    };
    let path = spool.join("1AbC.json");
    let small = br#"{"runSettings":{},"chunkedPrompt":{"chunks":[]}}"#;
    let complete = br#"{"runSettings":{},"chunkedPrompt":{"chunks":[{"role":"user","text":"full stored bytes"}]}}"#;
    std::fs::write(paths.state.join("expected.json"), complete).unwrap();
    assert_eq!(
        engine
            .capture
            .collector_archive()
            .advance("ai-studio", &ARCHIVE_ACCEPTANCE, &paths)
            .unwrap_err()
            .to_string(),
        "revision is not archived"
    );
    std::fs::write(&path, small).unwrap();
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert_eq!(
        engine
            .capture
            .collector_archive()
            .advance("ai-studio", &ARCHIVE_ACCEPTANCE, &paths)
            .unwrap_err()
            .to_string(),
        "revision is not archived"
    );
    std::fs::write(&path, complete).unwrap();
    assert_eq!(
        engine
            .capture
            .collector_archive()
            .advance("ai-studio", &ARCHIVE_ACCEPTANCE, &paths)
            .unwrap_err()
            .to_string(),
        "revision is not archived"
    );
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    engine
        .capture
        .collector_archive()
        .advance("ai-studio", &ARCHIVE_ACCEPTANCE, &paths)
        .unwrap();
    assert_eq!(
        engine
            .capture
            .collector_archive()
            .advance("codex", &ARCHIVE_ACCEPTANCE, &paths)
            .unwrap_err()
            .to_string(),
        "revision is not archived"
    );
    let mut wrong = complete.to_vec();
    let at = wrong.iter().position(|byte| *byte == b'f').unwrap();
    wrong[at] = b'F';
    std::fs::write(paths.state.join("expected.json"), &wrong).unwrap();
    assert_eq!(
        engine
            .capture
            .collector_archive()
            .advance("ai-studio", &ARCHIVE_ACCEPTANCE, &paths)
            .unwrap_err()
            .to_string(),
        "revision is not archived"
    );
    // A missing local file must be written again; it is never an acceptance.
    std::fs::remove_file(&path).unwrap();
    assert_eq!(
        engine
            .capture
            .collector_archive()
            .advance("ai-studio", &ARCHIVE_ACCEPTANCE, &paths)
            .unwrap_err()
            .to_string(),
        "revision is not archived"
    );
}

/// A commit is visible to readers before its sync ends. The spool's copy
/// is the other copy of the bytes, so the collector accepts only a commit
/// the writer has synced.
#[test]
fn collector_acceptance_waits_for_the_commit_to_be_synced() {
    use polylogue_store::fault;
    let home = polylogue_testkit::ClaudeHome::new();
    let (mut engine, _lock) = crate::import::tests::engine(&home, 64 << 10);
    let spool = engine.config.state_dir().join("drive/ai-studio");
    std::fs::create_dir_all(&spool).unwrap();
    let paths = CollectorPaths {
        home: &home.home,
        state: home.dir.path(),
        spool: &spool,
    };
    let complete =
        br#"{"runSettings":{},"chunkedPrompt":{"chunks":[{"role":"user","text":"synced bytes"}]}}"#;
    std::fs::write(paths.state.join("expected.json"), complete).unwrap();
    std::fs::write(spool.join("1AbC.json"), complete).unwrap();
    let archive = engine.capture.collector_archive();
    fault::arm("write.archive_sync", "", fault::Action::Hold, 0, 1);
    std::thread::scope(|scope| {
        let capture = scope.spawn(|| engine.run_until_idle());
        assert!(fault::wait_held_within(std::time::Duration::from_secs(60)));
        // The capture's commit is visible and its sync has not ended.
        assert_eq!(
            archive
                .advance("ai-studio", &ARCHIVE_ACCEPTANCE, &paths)
                .unwrap_err()
                .to_string(),
            "revision is not archived"
        );
        fault::release();
        let pass = capture.join().unwrap().unwrap();
        assert!(pass.errors.is_empty(), "{pass:?}");
    });
    fault::clear();
    archive
        .advance("ai-studio", &ARCHIVE_ACCEPTANCE, &paths)
        .unwrap();
}
