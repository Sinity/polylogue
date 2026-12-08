use super::*;
use polylogue_store::fault::{self, Action};

/// A session of 2,000 exchanges, more than twenty parts of `CHUNK`.
fn long_session(w: &ClaudeHome) {
    let filler = "quokka ".repeat(100);
    let mut lines = String::new();
    for i in 0..2_000 {
        lines += &user(&format!("u{i}"), "long", &format!("{filler}{i}"));
        lines += &assistant(&format!("a{i}"), "long", &format!("{filler}{i}"));
    }
    w.append("long.jsonl", &lines);
    assert!(lines.len() as u64 / CHUNK >= 20, "{} bytes", lines.len());
}

const CHUNK: u64 = 64 << 10;

fn engine_of_eight(w: &ClaudeHome) -> (Engine, polylogue_store::ArchiveLock) {
    let (archive, lock) = Archive::open_or_create(&w.root).unwrap();
    let mut config = w.config(CHUNK);
    config.workers = 8;
    (Engine::new(config, archive).unwrap(), lock)
}

/// Runs `engine` until idle and gives the workers that parsed the parts
/// of the long session, which is then read whole.
fn workers_that_parsed(w: &ClaudeHome, engine: &mut Engine) -> std::collections::BTreeSet<String> {
    fault::clear();
    fault::arm("parse", "long.jsonl", Action::Record, 0, u32::MAX);
    let pass = engine.run_until_idle().unwrap();
    let parsed = fault::recorded("parse");
    fault::clear();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    assert_eq!(w.texts("long").len(), 4_000);
    assert!(parsed.len() >= 20, "{} parts parsed", parsed.len());
    let workers: std::collections::BTreeSet<String> =
        parsed.into_iter().map(|(_, thread)| thread).collect();
    assert!(
        workers
            .iter()
            .all(|worker| worker.starts_with("polylogue-parse-")),
        "{workers:?}"
    );
    workers
}

/// A stored chain is parsed part by part on one worker, so its parse
/// holds one worker's memory, not a part's worth with every worker in
/// turn (docs/architecture.md, One order at the workers).
#[test]
fn the_parts_of_a_stored_input_are_parsed_on_one_worker() {
    let w = ClaudeHome::new();
    long_session(&w);
    {
        // Stored, with its parse failing: the next engine finds one
        // chain to parse.
        let (mut engine, _lock) = engine_of_eight(&w);
        fault::clear();
        fault::arm("parse", "long.jsonl", Action::Fail, 0, u32::MAX);
        let stored = engine.run_until_idle().unwrap();
        fault::clear();
        assert_eq!(stored.inputs_changed, 1, "{stored:?}");
    }
    let (mut engine, _lock) = engine_of_eight(&w);
    let workers = workers_that_parsed(&w, &mut engine);
    assert_eq!(workers.len(), 1, "the parts ran on {workers:?}");
}

/// A lone large input parsed while it is being stored is parsed by
/// several tasks, one for what was stored when each began. Each goes to a
/// worker that just ended a task, the one that stored the file or the one
/// that parsed it before: never to every worker in turn.
#[test]
fn a_lone_input_parsed_while_it_is_stored_keeps_to_two_workers() {
    let w = ClaudeHome::new();
    long_session(&w);
    let (mut engine, _lock) = engine_of_eight(&w);
    polylogue_testkit::install_empty_index(&mut engine);
    let workers = workers_that_parsed(&w, &mut engine);
    assert!(workers.len() <= 2, "the parts ran on {workers:?}");
}
