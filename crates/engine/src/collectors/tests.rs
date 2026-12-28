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
        let mut socket = UnixStream::connect(&paths.spool).unwrap();
        assert!(paths.state.join("advanced").is_file());
        let mut reply = [0];
        socket.read_exact(&mut reply).unwrap();
        vec!["finished request".into()]
    },
};

/// The runs of `background` that ended, once one has.
fn ended(background: &mut Background) -> Vec<Ended> {
    loop {
        let ended = background.ended();
        if !ended.is_empty() {
            return ended;
        }
        std::thread::yield_now();
    }
}

#[test]
fn a_waiting_collector_runs_off_the_loop_thread_and_does_not_start_twice() {
    let temp = tempfile::tempdir().unwrap();
    let socket = temp.path().join("collector.sock");
    let listener = UnixListener::bind(&socket).unwrap();
    let home = polylogue_testkit::ClaudeHome::new();
    let (engine, _lock) = crate::import::tests::engine(&home, 64 << 10);
    let mut background = Background::default();
    let start = |background: &mut Background| {
        let paths = CollectorPaths {
            home: temp.path().to_path_buf(),
            state: temp.path().to_path_buf(),
            spool: socket.clone(),
        };
        let archive = engine.capture.collector_archive();
        background
            .start("waiting", crossbeam_channel::bounded(1).0, move |stop| {
                WAITING.run("waiting", &paths, &archive, stop)
            })
            .unwrap();
    };
    start(&mut background);
    // A blocking accept waits for the worker while the calling thread is free.
    let (mut request, _) = listener.accept().unwrap();
    start(&mut background);
    assert!(background.ended().is_empty());
    listener.set_nonblocking(true).unwrap();
    assert_eq!(
        listener.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
    request.write_all(&[1]).unwrap();
    let ended = ended(&mut background);
    assert_eq!(ended.len(), 1);
    let (step, failures) = &ended[0];
    assert_eq!(step, "waiting");
    assert_eq!(failures.len(), 1);
    assert!(failures[0].to_string().contains("finished request"));
}

/// A failure shows when its run ends, not at the next run, and a run still
/// going neither ends it nor counts as working.
#[test]
fn a_failure_shows_when_its_run_ends_and_lasts_until_a_later_run_works() {
    let home = polylogue_testkit::ClaudeHome::new();
    let (mut engine, _lock) = crate::import::tests::engine(&home, 64 << 10);
    let woken = engine.answered.clone();
    let capture = &mut engine.capture;
    let mut report = crate::Report::default();
    let failing = |capture: &crate::capture::Capture| {
        let failures = capture.retries.failures();
        failures.map(ToString::to_string).collect::<Vec<_>>()
    };
    let provider = "provider collector";
    let failure = Failure::stated(provider, Cause::Environment, Code::Io, "no answer");
    let shown = [failure.to_string()];
    capture.start(provider, move |_| vec![failure], &mut report);
    woken.recv().unwrap();
    capture.take_results(&mut report);
    assert_eq!(failing(capture), shown);
    assert_eq!(report.errors.len(), 1);

    let (answer, wait) = channel::<()>();
    let work = move |_: &AtomicBool| {
        wait.recv().unwrap();
        Vec::new()
    };
    capture.start(provider, work, &mut report);
    capture.take_results(&mut report);
    assert_eq!(failing(capture), shown, "the second run has not ended");
    answer.send(()).unwrap();
    woken.recv().unwrap();
    capture.take_results(&mut report);
    assert!(failing(capture).is_empty());

    capture.start(provider, |_| panic!("a synthetic bug"), &mut report);
    woken.recv().unwrap();
    capture.take_results(&mut report);
    assert!(failing(capture)[0].contains("a synthetic bug"));
}

static STOPPING: Collector = Collector {
    advance: None,
    sync: |paths, stop| {
        let mut socket = UnixStream::connect(&paths.spool).unwrap();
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
    let mut background = Background::default();
    let paths = CollectorPaths {
        home: temp.path().to_path_buf(),
        state: temp.path().to_path_buf(),
        spool: socket.clone(),
    };
    let archive = engine.capture.collector_archive();
    background
        .start("stopping", crossbeam_channel::bounded(1).0, move |stop| {
            STOPPING.run("stopping", &paths, &archive, stop)
        })
        .unwrap();
    let (mut request, _) = listener.accept().unwrap();
    drop(background);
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
        home: home.home.clone(),
        state: home.dir.path().to_path_buf(),
        spool: spool.clone(),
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
        home: home.home.clone(),
        state: home.dir.path().to_path_buf(),
        spool: spool.clone(),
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
