use super::*;
use crate::Engine;
use polylogue_testkit::{ClaudeHome, claude_user};
use std::time::{Duration, UNIX_EPOCH};

impl Engine {
    /// Capture one change and let the index follow its archive commit
    /// before catch-up chooses among the pending chains.
    pub(crate) fn capture_line(
        &mut self,
        home: &ClaudeHome,
        session: &str,
        message: &str,
        modified: u64,
    ) {
        let file = format!("{session}.jsonl");
        home.append(&file, &claude_user(message, session, message));
        std::fs::File::open(home.file(&file))
            .unwrap()
            .set_modified(UNIX_EPOCH + Duration::from_secs(modified))
            .unwrap();
        self.capture.walk();
        let mut report = Report::default();
        while !self.capture.quiet() {
            let again = self
                .capture
                .step(&self.pool, &mut report, &mut self.phases)
                .unwrap();
            if !again && !self.capture.in_flight.is_empty() {
                self.answered.recv_timeout(Duration::from_secs(30)).unwrap();
            }
        }
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        assert_ne!(report.bytes_stored, 0);
        self.writer
            .followed(self.writer.archive().committed_position(), None)
            .unwrap();
    }
}

#[cfg(feature = "faults")]
#[test]
fn a_capture_before_the_walk_opens_keeps_its_priority() {
    use crate::import::tests::engine_with_workers;
    use polylogue_model::SessionId;
    use polylogue_store::fault::{self, Action};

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
    engine.capture_line(&home, "startup-newer", "newer", 2);
    let mut report = Report::default();
    engine.catch_up.begin_walk(&mut report).unwrap();
    engine.capture_line(&home, "startup-older", "older", 1);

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
