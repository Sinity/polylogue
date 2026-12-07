//! A part of a parse commits only where the index's state of its chain
//! ends (docs/archive.md, parser versions). One read from an earlier state
//! is refused and changes nothing: the chain is judged again from its
//! state, and nothing is reported as failing.

use super::*;
use polylogue_engine::{Lifetime, SharedLoopStatus};
use polylogue_store::fault::{self, Action};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The daemon starts on a file that grew while it was down and never
/// changes again. Its parse of the new bytes is held while the chain's
/// state moves past where that parse began, as it did when two paths of
/// one input were both read at a start. The held part is then refused.
/// `status` must not carry that as a failure: the chain is caught up, and
/// the file will never be looked at again to clear one.
#[test]
fn a_part_refused_at_the_daemons_start_leaves_nothing_failing() {
    fault::clear();
    let w = ClaudeHome::new();
    let first = user("u1", "grown", "first line");
    let second = assistant("a1", "grown", "second line");
    w.append("grown.jsonl", &first);
    {
        let (mut engine, _lock) = w.engine(64 << 20);
        let caught_up = engine.run_until_idle().unwrap();
        assert!(caught_up.errors.is_empty(), "{:?}", caught_up.errors);
    }
    w.append("grown.jsonl", &second);
    let path = w.file("grown.jsonl");
    let full = (first.len() + second.len()) as u64;

    let (archive, lock) = Archive::open_or_create(&w.root).unwrap();
    let stop = archive.stop().clone();
    let mut engine = Engine::new(w.config(64 << 20), archive).unwrap();
    let writer = engine.writer();
    fault::arm("parse", "grown.jsonl", Action::Hold, 0, 1);
    let (tx, rx) = crossbeam_channel::unbounded();
    let status = Arc::new(SharedLoopStatus::default());
    let looping = {
        let status = Arc::clone(&status);
        std::thread::spawn(move || {
            let summary = engine.run(tx, rx, &status, Lifetime::UntilStopped, || {});
            drop(lock);
            summary
        })
    };
    assert!(
        fault::wait_held_within(Duration::from_secs(60)),
        "the grown file's parse never began"
    );

    // The same bytes reach the index by another route while the part is
    // held: the chain's state now ends at the file's end.
    let (input, chain) = {
        let reads = w.reads();
        let known = reads
            .reader()
            .unwrap()
            .known_watched_input_at("test-machine", path.as_os_str().as_encoded_bytes())
            .unwrap()
            .unwrap();
        assert_eq!(known.stored, full, "capture stored the new bytes");
        (known.input_id, known.chain.unwrap())
    };
    let origin = polylogue_sources::origin::by_name("claude-code").unwrap();
    let parser = (origin.open)(&path).unwrap();
    let (mut steps, _) = parser
        .steps(None, second.as_bytes(), first.len() as u64, false)
        .unwrap();
    let step = steps.remove(0);
    let mut part =
        polylogue_store::ParsePart::new(step.output, step.counts, first.len() as u64..full, true);
    part.parse_version = origin.parse_version();
    part.prepare();
    writer
        .send(polylogue_store::Batch {
            input: polylogue_store::InputKey {
                id: input.clone(),
                format: "claude-code".into(),
                route: origin.route,
            },
            change: polylogue_store::Change::Reparse { chain },
            observation: None,
            continues: false,
            new_blob: None,
            blobs: Vec::new(),
            length: full,
            parse: vec![part],
            capture_read: None,
            release: Default::default(),
        })
        .unwrap();
    let written = writer.flush().unwrap();
    assert!(written.errors.is_empty(), "{:?}", written.errors);
    assert_eq!(w.texts("grown"), ["first line", "second line"]);

    fault::release();
    let idle = status
        .wait_for(Instant::now() + Duration::from_secs(60), |status| {
            status.times_idle > 0 && !status.busy
        })
        .expect("the loop went idle after the refused part");
    assert_eq!(
        idle.last_report.errors,
        [],
        "a refused part is not a failure"
    );
    assert_eq!(idle.since_start.errors, []);
    let state = w
        .reads()
        .reader()
        .unwrap()
        .chain_state(&input, chain)
        .unwrap();
    assert_eq!(state.parsed_to(), full);
    assert_eq!(w.texts("grown"), ["first line", "second line"]);
    fault::clear();
    stop.cancel();
    let summary = looping.join().unwrap().unwrap();
    assert!(summary.work.errors.is_empty(), "{:?}", summary.work.errors);
}
