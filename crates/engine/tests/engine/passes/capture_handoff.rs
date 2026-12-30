//! End-to-end verification of the capture-to-parse commit boundary:
//! a notification that a chain changed is disposable once its bytes and
//! observation are durable in `inputs.db`.

use super::*;
use polylogue_store::fault::{self, Action};

fn wait_until(what: &str, mut ready: impl FnMut() -> bool) {
    let until = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while !ready() {
        assert!(
            std::time::Instant::now() < until,
            "timed out waiting for {what}"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

struct FaultGuard;
impl Drop for FaultGuard {
    fn drop(&mut self) {
        fault::release();
        fault::clear();
    }
}

/// A second append while the sampled range is in hand must not move its
/// end or defer storing that range to the next walk.
#[test]
fn a_file_appended_to_while_its_range_is_read_stores_that_range() {
    fault::clear();
    let _guard = FaultGuard;
    let home = ClaudeHome::new();
    let name = "grows.jsonl";
    home.append(name, &user("g1", "grows", "one"));
    let (mut engine, _lock) = home.engine(1 << 20);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());

    home.append(name, &user("g2", "grows", "two"));
    let sampled = fs::metadata(home.file(name)).unwrap().len();
    fault::arm("read.source_range", name, Action::Hold, 0, 1);
    let pass = std::thread::scope(|scope| {
        let run = scope.spawn(|| engine.run_until_idle());
        let release = fault::ReleaseOnDrop;
        wait_until("sampled range", fault::held);
        home.append(name, &user("g3", "grows", "three"));
        drop(release);
        run.join().unwrap().unwrap()
    });
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    // The watcher may already have scheduled the third line. The separate
    // revision at the sampled end distinguishes a retry of the entire file.
    assert_eq!(
        home.count(&format!(
            "SELECT count(*) AS n FROM inputs.revision WHERE length={sampled}"
        )),
        1
    );
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    assert_eq!(home.texts("grows"), ["one", "two", "three"]);
}

/// Captures an input, stops after archive commit and before any parse,
/// removes the original file, restarts, and compares reader replies against
/// an uninterrupted run.
#[test]
fn captured_input_survives_stop_before_parse_and_deleted_source() {
    let body = user("u1", "handoff", "captured before stop")
        + &assistant("a1", "handoff", "parsed only after restart");

    let uninterrupted = ClaudeHome::new();
    uninterrupted.append("handoff.jsonl", &body);
    {
        let (mut engine, _lock) = uninterrupted.engine(64 << 20);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    }

    let w = ClaudeHome::new();
    w.append("handoff.jsonl", &body);
    let _guard = FaultGuard;
    fault::clear();
    fault::arm("capture.after_commit", "", Action::Hold, 0, 1);
    // Parsing takes turns with capture and may reach the committed chain
    // while capture is held; hold it too. After the stop, a released parse
    // ends at its stop check before producing rows.
    fault::arm("parse", "", Action::Hold, 0, u32::MAX);

    let (archive, lock) = Archive::open_or_create(&w.root).unwrap();
    let stop = archive.stop().clone();
    let mut engine = Engine::new(w.config(64 << 20), archive).unwrap();
    let run = std::thread::spawn(move || {
        let _lock = lock;
        engine.run_until_idle()
    });

    wait_until("archive commit hold", fault::held);
    stop.cancel();
    fault::release();
    assert!(matches!(
        run.join().unwrap(),
        Err(polylogue_engine::EngineError::Stopped)
    ));
    fault::clear();

    // Bytes are durable in inputs.db, while parsing has not happened yet.
    {
        let pool = w.reads();
        let reader = pool.reader().unwrap();
        let known = reader
            .known_watched_input_at(
                "test-machine",
                w.file("handoff.jsonl").as_os_str().as_encoded_bytes(),
            )
            .unwrap()
            .expect("observation committed to inputs.db");
        assert_eq!(known.stored, body.len() as u64);
        let chain = w.count("SELECT number AS n FROM inputs.chain");
        assert_eq!(known.chain, Some(chain));
    }
    assert!(w.texts("handoff").is_empty(), "stopped before any parse");

    // Delete the original source file before restarting.
    fs::remove_file(w.file("handoff.jsonl")).unwrap();

    // Restart with a fresh Engine; catch-up finds and parses the committed chain
    // strictly from stored bytes.
    {
        let (mut engine, _lock) = w.engine(64 << 20);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    }
    assert_eq!(
        w.export("claude-code:handoff"),
        uninterrupted.export("claude-code:handoff")
    );
}

/// A stored input whose original location is no longer watched (or when the
/// engine runs without source reading) is still indexed from its stored bytes.
#[test]
fn a_stored_input_no_longer_watched_is_indexed_from_its_bytes() {
    let body = user("u1", "unwatched", "stored earlier")
        + &assistant("a1", "unwatched", "indexed without watching");

    let w = ClaudeHome::new();
    w.append("unwatched.jsonl", &body);
    let _guard = FaultGuard;
    fault::clear();
    fault::arm("capture.after_commit", "", Action::Hold, 0, 1);
    // Parsing takes turns with capture and may reach the committed chain
    // while capture is held; hold it too. After the stop, a released parse
    // ends at its stop check before producing rows.
    fault::arm("parse", "", Action::Hold, 0, u32::MAX);

    let (archive, lock) = Archive::open_or_create(&w.root).unwrap();
    let stop = archive.stop().clone();
    let mut engine = Engine::new(w.config(64 << 20), archive).unwrap();
    let run = std::thread::spawn(move || {
        let _lock = lock;
        engine.run_until_idle()
    });
    wait_until("archive commit hold", fault::held);
    stop.cancel();
    fault::release();
    assert!(matches!(
        run.join().unwrap(),
        Err(polylogue_engine::EngineError::Stopped)
    ));
    fault::clear();

    assert!(w.texts("unwatched").is_empty(), "stopped before any parse");

    // Restart with captures = false so no watched folders are scanned.
    let mut config = w.config(64 << 20);
    config.captures = false;
    let (archive, _lock) = Archive::open_or_create(&w.root).unwrap();
    let mut engine = Engine::new(config, archive).unwrap();
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    assert_eq!(
        w.texts("unwatched"),
        ["stored earlier", "indexed without watching"]
    );
}

/// Holds an older parse in flight, appends and parses newer bytes on the same
/// chain, and verifies that neither a late continuation batch nor a late
/// whole-chain replacement can move `parsed_to` or session messages backward.
#[test]
fn late_parse_cannot_move_reading_backward_after_live_append() {
    let first = user("u1", "late", "first line");
    let second = assistant("a1", "late", "appended line");
    let third = user("u2", "late", "third line");
    let w = ClaudeHome::new();
    w.append("late.jsonl", &first);
    {
        let (mut engine, _lock) = w.engine(64 << 20);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    }

    let (input_id, chain) = {
        let pool = w.reads();
        let reader = pool.reader().unwrap();
        let known = reader
            .known_watched_input_at(
                "test-machine",
                w.file("late.jsonl").as_os_str().as_encoded_bytes(),
            )
            .unwrap()
            .unwrap();
        (known.input_id, known.chain.unwrap())
    };

    // Append two more lines and let the engine capture + parse them live.
    w.append("late.jsonl", &(second.clone() + &third));
    {
        let (mut engine, _lock) = w.engine(64 << 20);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    }
    let mid_len = (first.len() + second.len()) as u64;
    let full_len = (first.len() + second.len() + third.len()) as u64;
    assert_eq!(
        w.texts("late"),
        ["first line", "appended line", "third line"]
    );

    let (archive, _lock) = Archive::open_or_create(&w.root).unwrap();
    let writer = polylogue_store::Writer::start(&archive).unwrap();
    let origin = polylogue_sources::origin::by_name("claude-code").unwrap();
    let parser = (origin.open)(&w.file("late.jsonl")).unwrap();
    let input_key = polylogue_store::InputKey {
        id: input_id.clone(),
        format: "claude-code".into(),
        route: origin.route,
    };

    // 1. Late continuation batch covering `first.len()..mid_len` after `full_len`
    //    has already committed: refused with StalePart.
    let (mut steps, _) = parser
        .steps(None, second.as_bytes(), first.len() as u64, true)
        .unwrap();
    let step = steps.remove(0);
    let mut stale_part = polylogue_store::ParsePart::new(
        step.output,
        step.counts,
        first.len() as u64..mid_len,
        true,
    );
    stale_part.parse_version = origin.parse_version();
    let stale_batch = polylogue_store::Batch {
        input: input_key.clone(),
        change: polylogue_store::Change::Reparse { chain },
        observation: None,
        length: mid_len,
        parse: vec![stale_part],
        release: Default::default(),
    };
    writer
        .send(stale_batch)
        .expect("queue the stale continuation before checking flush");
    let report = writer.flush().unwrap();
    assert!(
        !report.errors.is_empty(),
        "expected stale continuation refusal, got {:?}",
        report.errors
    );

    // 2. Late whole-chain replacement covering only `0..first.len()` after the
    //    chain grew to `full_len`: refused with SourceChanged.
    let (mut first_steps, _) = parser.steps(None, first.as_bytes(), 0, true).unwrap();
    let first_step = first_steps.remove(0);
    let mut first_part = polylogue_store::ParsePart::new(
        first_step.output,
        first_step.counts,
        0..first.len() as u64,
        true,
    );
    first_part.parse_version = origin.parse_version();
    let (mut replacement, committed) = polylogue_store::writer::Replacement::of(
        &writer.sender(),
        input_key,
        chain,
        first.len() as u64,
    )
    .unwrap();
    replacement.push(first_part).unwrap();
    replacement.end().unwrap();
    assert!(
        matches!(
            committed.recv().unwrap(),
            Err(polylogue_store::StoreError::SourceChanged(_))
        ),
        "stale replacement must be refused with SourceChanged"
    );
    drop(writer);

    // The index kept the newer reading intact.
    let pool = w.reads();
    let reader = pool.reader().unwrap();
    let state = reader.chain_state(&input_id, chain).unwrap();
    assert_eq!(
        state.parsed_to(),
        full_len,
        "stale parse must not move parsed_to backward"
    );
    assert_eq!(
        w.texts("late"),
        ["first line", "appended line", "third line"]
    );
}
