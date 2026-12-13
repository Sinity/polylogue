//! `first_seen` and `seen_by`: what Polylogue had, and when.

use super::*;
use polylogue_testkit::{ClaudeHome, claude_user};

fn query(home: &ClaudeHome, text: &str) -> Result<Value, Failure> {
    let pool = home.reads();
    let reader = pool.reader().unwrap();
    let mut request = ask(text);
    let fields = vec!["id".into(), "first_seen".into()];
    request.fields = &fields;
    request.page_size = Some(100);
    run(&reader, request)
}

#[test]
fn seen_by_reads_the_rows_polylogue_had_then() {
    let home = ClaudeHome::new();
    home.append("a.jsonl", &claude_user("a1", "a", "first prompt"));
    let (mut engine, lock) = home.engine(64 << 20);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    let first = query(&home, "messages | sort by first_seen").unwrap();
    let then = first["rows"][0]["first_seen"].as_str().unwrap().to_owned();
    // Each capture receives an explicit observation clock; elapsed wall time
    // does not advance the clock captured by the previous engine.
    drop(engine);
    drop(lock);
    let mut config = home.config(64 << 20);
    config.clock = polylogue_model::WallClock::fixed("2026-10-07T10:00:01Z".parse().unwrap());
    let (archive, _lock) = polylogue_store::Archive::open_or_create(&home.root).unwrap();
    let mut engine = polylogue_engine::Engine::new(config, archive).unwrap();
    home.append("a.jsonl", &claude_user("a2", "a", "second prompt"));
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    let all = query(&home, "messages | sort by first_seen").unwrap();
    assert_eq!(all["count"], 2);
    assert_eq!(all["rows"][0]["first_seen"], then.as_str(), "{all}");
    assert_eq!(
        all["rows"][1]["first_seen"], "2026-10-07T10:00:01Z",
        "{all}"
    );
    let until_then = query(&home, &format!("messages where seen_by:{then}")).unwrap();
    assert_eq!(until_then["count"], 1, "{until_then}");
    assert_eq!(until_then["rows"][0]["id"], first["rows"][0]["id"]);
    let session = query(&home, "sessions | sort by first_seen").unwrap();
    assert_eq!(session["rows"][0]["first_seen"], then.as_str());
    let refused = query(&home, &format!("sessions where seen_by:{then}")).unwrap_err();
    assert_eq!(refused.code(), "invalid_query");
}
