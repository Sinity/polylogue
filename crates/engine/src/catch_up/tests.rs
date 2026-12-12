use super::*;
use crate::{Engine, import::tests::engine_with_workers};
use polylogue_model::SessionId;
use polylogue_store::fault::{self, Action};
use polylogue_testkit::{ClaudeHome, claude_user};
use std::time::{Duration, UNIX_EPOCH};

fn capture_file(engine: &mut Engine, home: &ClaudeHome, id: &str, modified: u64) {
    let path = home.file(&format!("{id}.jsonl"));
    std::fs::write(&path, claude_user(id, id, "a source message")).unwrap();
    std::fs::File::open(&path)
        .unwrap()
        .set_modified(UNIX_EPOCH + Duration::from_secs(modified))
        .unwrap();
    engine.capture.walk();
    let mut report = Report::default();
    while engine
        .capture
        .step(&engine.pool, &mut report, &mut engine.phases)
        .unwrap()
    {}
    engine
        .answered
        .recv_timeout(Duration::from_secs(30))
        .unwrap();
    engine.capture.take_results(&mut report);
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_ne!(report.bytes_stored, 0, "{id} was not stored");
}

#[test]
fn a_capture_before_the_walk_opens_keeps_its_priority() {
    struct Release;
    impl Drop for Release {
        fn drop(&mut self) {
            fault::release();
        }
    }

    fault::clear();
    let home = ClaudeHome::new();
    let (mut engine, _lock) = engine_with_workers(&home, 1 << 20, 1);
    // Open the stored walk between the two startup captures' commits.
    capture_file(&mut engine, &home, "startup-newer", 2);
    let mut report = Report::default();
    engine.catch_up.begin_walk(&mut report).unwrap();
    capture_file(&mut engine, &home, "startup-older", 1);

    fault::arm("parse", "startup-older.jsonl", Action::Hold, 0, 1);
    let release = Release;
    engine
        .catch_up
        .step(
            &engine.pool,
            false,
            false,
            false,
            &mut report,
            &mut engine.phases,
        )
        .unwrap();
    assert!(fault::wait_held_within(Duration::from_secs(30)));
    engine.writer.flush_rows().unwrap();
    let reader = engine.reads.reader().unwrap();
    let newer = SessionId::parse("claude-code:startup-newer").unwrap();
    assert_eq!(reader.messages(&newer, false).unwrap().len(), 1, "{newer}");

    drop(reader);
    drop(release);
    drop(engine);
    fault::clear();
}
