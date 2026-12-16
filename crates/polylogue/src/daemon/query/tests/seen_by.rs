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

/// A note written and then withdrawn, read as of between the two: as it
/// stood then, current and not withdrawn, in its membership, its
/// projected standing and a condition on it alike.
#[test]
fn an_annotation_read_as_of_a_time_stands_as_it_stood_then() {
    let w = morrow();
    // The fixture's requests are a millisecond apart: read as of the
    // note's own time, before its withdrawal.
    w.note(
        "note",
        None,
        Some("an early note"),
        "session:claude-code:7f3a2c10-0002-4000-8000-000000000002",
    );
    let note = q(&w, "annotations where kind:note")["rows"][0].clone();
    let reference = note["reference"].as_str().unwrap().to_owned();
    let written = note["created_at"].as_str().unwrap().to_owned();
    w.user(polylogue_model::user::UserWrite::WithdrawAnnotations {
        targets: vec![polylogue_model::Reference::parse(&reference).unwrap()],
        reason: None,
    })
    .unwrap();
    assert_eq!(q(&w, "annotations where kind:note")["outcome"], "empty");
    let then = format!("annotations where kind:note seen_by:{written}");
    let v = q(
        &w,
        &format!("{then} | fields reference, current, withdrawn"),
    );
    assert_eq!(
        v["rows"],
        json!([{"reference": reference, "current": true, "withdrawn": false}]),
        "{v}"
    );
    assert_eq!(q(&w, &format!("{then} current:true"))["count"], 1);
    assert_eq!(q(&w, &format!("{then} withdrawn:true"))["outcome"], "empty");
}
