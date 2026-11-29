//! A table group whose rules changed is recreated empty when the index is
//! opened, and its rows are recomputed by the loop after live and stored
//! input; what it then holds equals what it held before.

use super::*;

/// Each session's ID and its messages' texts, read through the reader.
fn sessions(w: &ClaudeHome) -> Vec<(String, Vec<String>)> {
    let mut ids: Vec<String> = w
        .read(|reader| reader.query("SELECT id FROM session", &[]))
        .iter()
        .map(|row| row["id"].as_str().unwrap().to_owned())
        .collect();
    ids.sort();
    ids.into_iter()
        .map(|id| {
            let session = id.strip_prefix("claude-code:").unwrap().to_owned();
            let texts = w.texts(&session);
            (id, texts)
        })
        .collect()
}

#[test]
fn a_session_group_recomputed_after_a_rule_change_equals_its_first_fill() {
    let w = ClaudeHome::new();
    for n in 0..4 {
        let session = format!("s{n}");
        w.append(
            &format!("{session}.jsonl"),
            &(user(&format!("u{n}"), &session, &format!("prompt {n}"))
                + &assistant(&format!("a{n}"), &session, &format!("answer {n}"))),
        );
    }
    {
        let (mut engine, _lock) = w.engine(64 << 20);
        let pass = engine.run_pass().unwrap();
        assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    }
    let before = sessions(&w);
    assert_eq!(before.len(), 4);
    // As if this build's composition rules were newer than the index's.
    {
        let index = rusqlite::Connection::open(w.index_db()).unwrap();
        let stored: String = index
            .query_row(
                "SELECT value FROM meta WHERE key = 'group_versions'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        let mut versions: serde_json::Value = serde_json::from_str(&stored).unwrap();
        let rule = versions["session"]["rule"].as_u64().unwrap();
        versions["session"]["rule"] = serde_json::json!(rule + 1);
        index
            .execute(
                "UPDATE meta SET value = ?1 WHERE key = 'group_versions'",
                [versions.to_string()],
            )
            .unwrap();
    }
    let (mut engine, _lock) = w.engine(64 << 20);
    let pass = engine.run_pass().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    assert_eq!(sessions(&w), before);
}
