//! A new index built beside the serving one (docs/architecture.md, One
//! path): the request that asked for it can give it up, it comes to serve
//! although the archive keeps committing, and an import is not kept
//! waiting behind chains the walk found.

use super::*;
use polylogue_engine::{Lifetime, LoopMsg, SharedLoopStatus};
use polylogue_store::fault::{self, Action};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The request that asked for a new index is cancelled while the index is
/// being made: the build is given up, the request is answered with that,
/// and the index that served goes on serving and following the archive.
#[test]
fn a_new_index_is_given_up_when_its_request_is_cancelled() {
    fault::clear();
    let w = ClaudeHome::new();
    w.append("main.jsonl", &user("one", "main", "first"));
    let (mut engine, _lock) = w.engine(64 << 20);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    let before = w.read(|reader| reader.read_position()).index_instance;

    let request = engine.archive.stop().child();
    let parent = polylogue_store::writer::ParentLifetime::capture(None, request.clone());
    fault::arm("index.new.before_reading", "", Action::Hold, 0, 1);
    let (tx, rx) = crossbeam_channel::unbounded();
    let status = Arc::new(SharedLoopStatus::default());
    let serving = Arc::new(std::sync::RwLock::new(engine.writer()));
    let (reply, answer) = std::sync::mpsc::sync_channel(1);
    tx.send(LoopMsg::NewIndex {
        serving,
        parent: Some(parent),
        reply,
    })
    .unwrap();
    let cancelling = std::thread::spawn(move || {
        assert!(
            fault::wait_held_within(Duration::from_secs(60)),
            "the new index was never begun"
        );
        request.cancel();
    });
    // The loop ends once it is idle and no index is being built.
    let summary = engine
        .run(tx, rx, &status, Lifetime::UntilIdle, || {})
        .unwrap();
    cancelling.join().unwrap();
    fault::release();
    assert!(summary.work.errors.is_empty(), "{:?}", summary.work.errors);
    assert!(
        answer.try_recv().unwrap().is_err(),
        "a cancelled request is not answered with an index"
    );
    assert_eq!(
        w.read(|reader| reader.read_position()).index_instance,
        before,
        "the index that served still serves"
    );
    w.append("main.jsonl", &assistant("two", "main", "second"));
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    assert_eq!(w.texts("main"), ["first", "second"]);
    fault::clear();
}

/// A file grows every few milliseconds for as long as a new index is
/// built: the index still comes to hold the whole archive and serves, and
/// every line written meanwhile is read from it.
#[test]
fn a_new_index_serves_while_a_file_keeps_growing() {
    let w = ClaudeHome::new();
    for n in 0..40 {
        let session = format!("old{n}");
        w.append(
            &format!("{session}.jsonl"),
            &(user(&format!("u{n}"), &session, "older text")
                + &assistant(&format!("a{n}"), &session, "reply")),
        );
    }
    w.append("live.jsonl", &user("l0", "live", "line 0"));
    let (mut engine, lock) = w.engine(64 << 20);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    let before = w.read(|reader| reader.read_position()).index_instance;

    let stop = engine.archive.stop().clone();
    let serving = Arc::new(std::sync::RwLock::new(engine.writer()));
    let (tx, rx) = crossbeam_channel::unbounded();
    let status = Arc::new(SharedLoopStatus::default());
    let looping = {
        let (tx, status) = (tx.clone(), Arc::clone(&status));
        std::thread::spawn(move || engine.run(tx, rx, &status, Lifetime::UntilStopped, || {}))
    };
    let (reply, answer) = std::sync::mpsc::sync_channel(1);
    tx.send(LoopMsg::NewIndex {
        serving,
        parent: None,
        reply,
    })
    .unwrap();
    let started = Instant::now();
    let mut written = 1;
    loop {
        match answer.recv_timeout(Duration::from_millis(3)) {
            Ok(served) => {
                served.unwrap();
                break;
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                assert!(
                    started.elapsed() < Duration::from_secs(60),
                    "the new index never served while the file grew"
                );
                w.append(
                    "live.jsonl",
                    &user(&format!("l{written}"), "live", &format!("line {written}")),
                );
                written += 1;
            }
            Err(error) => panic!("the loop ended: {error}"),
        }
    }
    assert!(written > 1, "nothing was written while the index was built");
    assert_ne!(
        w.read(|reader| reader.read_position()).index_instance,
        before
    );
    let until = Instant::now() + Duration::from_secs(60);
    while w.texts("live").len() < written {
        assert!(
            Instant::now() < until,
            "{} of {written}",
            w.texts("live").len()
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(w.texts("old7"), ["older text", "reply"]);
    stop.cancel();
    let summary = looping.join().unwrap().unwrap();
    assert!(summary.work.errors.is_empty(), "{:?}", summary.work.errors);
    drop(lock);
}

/// Every stored chain waits to be parsed again under a new parser version
/// when an old file is imported. The import's chain is parsed ahead of
/// them, whatever the file's modification time, and the import answers
/// with it readable while most of the others still wait.
#[test]
fn an_import_is_parsed_ahead_of_the_chains_waiting_for_a_new_parser_version() {
    const STORED: i64 = 24;
    let w = ClaudeHome::new();
    for n in 0..STORED {
        let session = format!("stored{n}");
        w.append(
            &format!("{session}.jsonl"),
            &user(&format!("u{n}"), &session, "stored text"),
        );
    }
    let mut config = w.config(64 << 20);
    config.workers = 1;
    config.live_every = Duration::from_secs(600);
    let (archive, _lock) = Archive::open_or_create(&w.root).unwrap();
    let mut engine = Engine::new(config, archive).unwrap();
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    polylogue_store::fixture::older_parse(&engine.archive, "claude-code").unwrap();
    // The files are gone, so nothing but catch-up has work.
    for n in 0..STORED {
        fs::remove_file(w.file(&format!("stored{n}.jsonl"))).unwrap();
    }

    let old = w.dir.path().join("years-old.jsonl");
    fs::write(&old, user("o1", "years-old", "an old session")).unwrap();
    fs::File::options()
        .write(true)
        .open(&old)
        .unwrap()
        .set_modified(std::time::UNIX_EPOCH + Duration::from_secs(1_000_000_000))
        .unwrap();
    let report = engine
        .import_with_options(
            std::slice::from_ref(&old),
            &ImportOptions {
                origin: Some("claude-code".into()),
                ..ImportOptions::default()
            },
        )
        .unwrap();
    assert!(report.refused.is_empty(), "{report:?}");
    assert_eq!(report.readable, polylogue_engine::Readable::Now);
    assert_eq!(w.texts("years-old"), ["an old session"]);
    let waiting =
        w.count("SELECT count(*) AS n FROM parse_state WHERE parser_version = 'older parse'");
    assert!(
        waiting >= STORED - 4,
        "{waiting} of {STORED} chains still wait: the import did not wait for them"
    );
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    assert_eq!(
        w.count("SELECT count(*) AS n FROM parse_state WHERE parser_version = 'older parse'"),
        0
    );
}

/// A chain whose parse fails for a cause other than its bytes does not
/// keep a new index from serving: the index serves with every other
/// chain, and the chain is parsed when the cause has passed.
#[test]
fn a_new_index_serves_with_a_chain_still_being_tried_again() {
    fault::clear();
    let w = ClaudeHome::new();
    w.append("main.jsonl", &user("one", "main", "first"));
    w.append("busy.jsonl", &user("b1", "busy", "cannot be read just now"));
    let (mut engine, _lock) = w.engine(64 << 20);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    let before = w.read(|reader| reader.read_position()).index_instance;

    fault::arm("parse", "busy.jsonl", Action::Fail, 0, u32::MAX);
    let (tx, rx) = crossbeam_channel::unbounded();
    let status = Arc::new(SharedLoopStatus::default());
    let serving = Arc::new(std::sync::RwLock::new(engine.writer()));
    let (reply, answer) = std::sync::mpsc::sync_channel(1);
    tx.send(LoopMsg::NewIndex {
        serving,
        parent: None,
        reply,
    })
    .unwrap();
    engine
        .run(tx, rx, &status, Lifetime::UntilIdle, || {})
        .unwrap();
    answer
        .try_recv()
        .expect("the request was answered")
        .expect("the new index serves");
    assert_ne!(
        w.read(|reader| reader.read_position()).index_instance,
        before
    );
    assert_eq!(w.texts("main"), ["first"]);
    assert!(w.texts("busy").is_empty());

    fault::clear();
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    assert_eq!(w.texts("busy"), ["cannot be read just now"]);
}

/// A chain that fails to parse into an index being built is shown by
/// `status` while the build goes on: the index would serve without it.
#[test]
fn status_shows_a_chain_failing_in_an_index_being_built() {
    fault::clear();
    let w = ClaudeHome::new();
    w.append("main.jsonl", &user("one", "main", "first"));
    w.append("busy.jsonl", &user("b1", "busy", "cannot be read just now"));
    let (mut engine, lock) = w.engine(64 << 20);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    let stop = engine.archive.stop().clone();

    // Both chains are parsed in the serving index, so only the new index
    // reads them: one fails there, and the other is held to keep the
    // build going.
    fault::arm("parse", "busy.jsonl", Action::Fail, 0, u32::MAX);
    fault::arm("parse", "main.jsonl", Action::Hold, 0, 1);
    let (tx, rx) = crossbeam_channel::unbounded();
    let status = Arc::new(SharedLoopStatus::default());
    let serving = Arc::new(std::sync::RwLock::new(engine.writer()));
    let (reply, answer) = std::sync::mpsc::sync_channel(1);
    tx.send(LoopMsg::NewIndex {
        serving,
        parent: None,
        reply,
    })
    .unwrap();
    let looping = {
        let status = Arc::clone(&status);
        std::thread::spawn(move || {
            let ended = engine.run(tx, rx, &status, Lifetime::UntilStopped, || {});
            drop(lock);
            ended
        })
    };
    assert!(
        fault::wait_held_within(Duration::from_secs(60)),
        "the new index never parsed the held chain"
    );
    let shown = status.wait_for(Instant::now() + Duration::from_secs(30), |status| {
        status.last_report.errors.iter().any(|error| {
            let error = error.to_string();
            error.contains("busy.jsonl") && error.contains("in the index being built")
        })
    });
    let still_building = fault::held() && answer.try_recv().is_err();
    fault::release();
    assert!(
        still_building,
        "the build ended before `status` was looked at"
    );
    assert!(
        shown.is_some(),
        "`status` does not show the chain failing in the index being built: {:?}",
        status.get().last_report.errors
    );
    answer
        .recv_timeout(Duration::from_secs(60))
        .expect("the request is answered")
        .expect("the new index serves");
    stop.cancel();
    looping.join().unwrap().unwrap();
    fault::clear();
}
