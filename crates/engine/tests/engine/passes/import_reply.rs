//! An import answers once its bytes are committed: what it has not parsed
//! by `live_every` is left to catch-up, and its reply carries the position
//! a client waits on.

use super::*;
use polylogue_store::fault::{self, Action};

#[test]
fn an_import_answers_after_its_bytes_commit_and_catch_up_reads_the_rest() {
    let w = ClaudeHome::new();
    let file = w.dir.path().join("session.jsonl");
    fs::write(
        &file,
        user("u1", "imported", "imported text") + &assistant("a1", "imported", "reply"),
    )
    .unwrap();
    let mut config = w.config(64 << 20);
    // Zero wait allows a reply before catch-up without forbidding an
    // immediate parse. Hold that parse so pending is deterministic.
    config.live_every = std::time::Duration::ZERO;
    config.captures = false;
    let (archive, _lock) = Archive::open_or_create(&w.root).unwrap();
    let mut engine = Engine::new(config, archive).unwrap();
    fault::arm("parse", "", Action::Hold, 0, 1);
    let result = engine.import_with_options(
        std::slice::from_ref(&file),
        &ImportOptions {
            origin: Some("claude-code".into()),
            ..ImportOptions::default()
        },
    );
    fault::release();
    let report = result.unwrap();
    assert!(report.refused.is_empty(), "{report:?}");
    assert_eq!(report.imported, std::slice::from_ref(&file));
    assert!(report.position.inputs > 0, "{report:?}");
    match &report.readable {
        polylogue_engine::Readable::Incomplete { pending, failed } => {
            assert_eq!(pending, std::slice::from_ref(&file));
            assert!(failed.is_empty());
        }
        readable => panic!("parsed before the reply: {readable:?}"),
    }
    let pass = engine.run_until_idle().unwrap();
    fault::clear();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    assert_eq!(w.texts("imported"), ["imported text", "reply"]);
}
