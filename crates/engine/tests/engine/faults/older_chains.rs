use super::*;
use polylogue_testkit::{ClaudeHome, claude_user, delete_index};

#[test]
fn an_older_chain_parse_failure_waits_across_restart_until_the_parser_version_changes() {
    {
        fault::clear();
        let w = ClaudeHome::new();
        w.append(
            "history.jsonl",
            &claude_user("old", "history", "historical unique secret"),
        );
        let before;
        {
            let (mut engine, _lock) = w.engine(64 << 20);
            assert!(engine.run_until_idle().unwrap().errors.is_empty());
            fs::write(
                w.file("history.jsonl"),
                claude_user("new", "history", "current sibling"),
            )
            .unwrap();
            assert!(engine.run_until_idle().unwrap().errors.is_empty());
            before = w.texts("history");
            let mut sorted = before.clone();
            sorted.sort();
            assert_eq!(sorted, ["current sibling", "historical unique secret"]);
        }
        delete_index(&w.root);
        fault::arm("parse", "history.jsonl", Action::Panic, 1, 1);
        let (mut engine, lock) = w.engine(64 << 20);
        // One worker reads the newest chain first, so the second parse,
        // the one that fails, is the older chain's.
        engine.config.workers = 1;
        let first = engine.run_until_idle().unwrap();
        assert_eq!(first.errors.len(), 1, "{:?}", first.errors);
        assert!(first.errors[0].to_string().contains("panicked"));
        assert_eq!(w.texts("history"), ["current sibling"]);
        assert_eq!(w.count("SELECT count(*) AS n FROM inputs.revision"), 2);
        assert_eq!(
            w.count("SELECT count(*) AS n FROM parse_state WHERE state<>'failed'"),
            1,
            "failed history is not marked parsed"
        );
        // The failure is the older chain's parse state (docs/archive.md).
        assert_eq!(
            w.count("SELECT count(*) AS n FROM parse_state WHERE state='failed'"),
            1
        );
        // The fault was one-shot: retry would now succeed, but unchanged
        // failure still waits rather than silently retrying on every pass.
        let unchanged = engine.run_until_idle().unwrap();
        assert!(unchanged.errors.is_empty(), "{:?}", unchanged.errors);
        assert_eq!(unchanged.bytes_read, 0);
        assert_eq!(w.texts("history"), ["current sibling"]);
        fault::clear();
        drop(engine);
        drop(lock);
        let (mut restarted, _lock) = w.engine(64 << 20);
        let unchanged = restarted.run_until_idle().unwrap();
        assert!(unchanged.errors.is_empty(), "{unchanged:?}");
        assert_eq!(unchanged.bytes_read, 0, "{unchanged:?}");
        assert_eq!(w.texts("history"), ["current sibling"]);
        polylogue_store::fixture::older_parse(&restarted.archive, "claude-code").unwrap();
        let after = restarted.run_until_idle().unwrap();
        assert!(after.errors.is_empty(), "{:?}", after.errors);
        assert_eq!(after.bytes_stored, 0, "{after:?}");
        assert_eq!(w.texts("history"), before);
        assert_eq!(w.count("SELECT count(*) AS n FROM inputs.revision"), 2);
    }
}

/// A rebuild's reading commits batch by batch: a parser failure after a
/// committed range keeps that range and records the diagnosis at the
/// committed cursor.
#[test]
fn a_failure_after_a_build_range_leaves_a_diagnosis_at_the_committed_cursor() {
    fault::clear();
    let w = ClaudeHome::new();
    let path = w.file("scratch-failure.jsonl");
    let first = claude_user("one", "scratch", "First complete record");
    let second = claude_user("two", "scratch", "Second complete record");
    fs::write(&path, format!("{first}{second}")).unwrap();
    {
        let (mut engine, _lock) = w.engine(64 << 20);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    }
    assert_eq!(w.texts("scratch").len(), 2);
    let watched = w
        .read(|reader| reader.known_watched_inputs("test-machine"))
        .into_iter()
        .next()
        .unwrap();
    let chain = watched.chain.unwrap();
    fs::remove_file(&path).unwrap();
    delete_index(&w.root);

    // Commit one complete line before the next parser call fails.
    fault::arm("parse", "scratch-failure.jsonl", Action::Panic, 1, 1);
    let (mut engine, _lock) = w.engine(first.len() as u64);
    // Replay only the retained range. Capturing the disappearance here
    // would invalidate this parse and consume the fault on a stale attempt.
    engine.config.captures = false;
    let pass = engine.run_until_idle().unwrap();
    assert_eq!(pass.errors.len(), 1, "{:?}", pass.errors);
    assert!(pass.errors[0].to_string().contains("panicked"));
    assert_eq!(w.count("SELECT count(*) AS n FROM message_parse"), 1);
    let state = w.read(|reader| reader.chain_state(&watched.input_id, chain));
    let polylogue_model::chain::ChainState::Failed {
        parsed_to, seen_to, ..
    } = state
    else {
        panic!("the failed reading should have a recorded diagnosis: {state:?}");
    };
    assert_eq!(parsed_to, first.len() as u64);
    assert_eq!(seen_to, (first.len() + second.len()) as u64);

    // The one-shot fault is gone, but this version's failed attempt is
    // already recorded. An idle pass should not try it again.
    fault::clear();
    // Let acquisition record the missing file. Its bytes and the parser
    // version have not changed, so the committed diagnosis still holds.
    engine.config.captures = true;
    let idle = engine.run_until_idle().unwrap();
    assert!(idle.errors.is_empty(), "{:?}", idle.errors);
    assert_eq!(idle.bytes_read, 0);
}
