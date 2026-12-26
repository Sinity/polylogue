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
fn sessions_parsed_again_after_a_rule_change_equal_their_first_fill() {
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
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    }
    let before = sessions(&w);
    assert_eq!(before.len(), 4);
    // As if this build's composition rules were newer than the index's:
    // the session rows hold their statements, so the chains are parsed again.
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
        let rule = versions["parse"]["rule"].as_u64().unwrap();
        versions["parse"]["rule"] = serde_json::json!(rule + 1);
        index
            .execute(
                "UPDATE meta SET value = ?1 WHERE key = 'group_versions'",
                [versions.to_string()],
            )
            .unwrap();
    }
    let (mut engine, _lock) = w.engine(64 << 20);
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    assert_eq!(sessions(&w), before);
}

/// Every row of `table`, each as its JSON text with an input's local key
/// replaced by the input's ID, sorted: two indexes of one archive may number
/// their inputs differently (docs/architecture.md, the archive and the index).
fn rows(w: &ClaudeHome, table: &str) -> Vec<String> {
    let inputs: std::collections::HashMap<i64, String> = w
        .read(|reader| reader.query("SELECT pk, id FROM input_key", &[]))
        .iter()
        .map(|row| {
            (
                row["pk"].as_i64().unwrap(),
                row["id"].as_str().unwrap().to_owned(),
            )
        })
        .collect();
    let mut rows: Vec<String> = w
        .read(|reader| reader.query(&format!("SELECT * FROM {table}"), &[]))
        .into_iter()
        .map(|mut row| {
            if let Some(pk) = row.get("input_pk").and_then(serde_json::Value::as_i64) {
                row["input_pk"] = serde_json::json!(inputs[&pk]);
            }
            row.to_string()
        })
        .collect();
    rows.sort();
    rows
}

const PARSE_TABLES: [&str; 5] = [
    "directory_statement",
    "import_member",
    "import_change",
    "import_asset_metadata",
    "import_asset_sidecar",
];

/// The `parse` group holds what parsing derives beside sessions: statements
/// about directories and the import tables an export's members and sidecars fill.
/// After a rule change the index starts empty and the loop fills it again
/// (every chain parsed again, every import observation scanned again) to
/// the rows it had.
#[test]
fn a_parse_group_recomputed_after_a_rule_change_equals_its_first_fill() {
    let w = ClaudeHome::new();
    let lookups = w
        .config(64 << 20)
        .spool_dir(polylogue_sources::repo_lookup::ORIGIN);
    fs::create_dir_all(&lookups).unwrap();
    fs::write(
        lookups.join("0123456789abcdef.json"),
        serde_json::json!({
            "path": "/synthetic/repository",
            "remote": "https://example.invalid/repository.git",
            "root_commits": ["0".repeat(40)],
            "read_at": "2026-11-29T00:00:00Z",
        })
        .to_string(),
    )
    .unwrap();
    let export = w.dir.path().join("account");
    fs::create_dir_all(&export).unwrap();
    fs::write(
        export.join("conversations.json"),
        serde_json::json!([{
            "id": "asset-session", "title": "Attachment example", "current_node": "node",
            "mapping": {"node": {"id": "node", "parent": null, "children": [], "message": {
                "id": "asset-message", "author": {"role": "user"}, "create_time": 1_700_000_000,
                "content": {"content_type": "multimodal_text", "parts": [{
                    "content_type": "image_asset_pointer",
                    "asset_pointer": "file-service://file-Native"
                }]},
                "metadata": {}
            }}}
        }])
        .to_string(),
    )
    .unwrap();
    fs::write(export.join("file-Native.dat"), b"attachment bytes").unwrap();
    fs::write(
        export.join("conversation_asset_file_names.json"),
        br#"{"file-Native.dat":"native-name.png"}"#,
    )
    .unwrap();
    {
        let (mut engine, _lock) = w.engine(64 << 20);
        let report = engine.import(std::slice::from_ref(&export)).unwrap();
        assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    }
    let before = PARSE_TABLES.map(|table| rows(&w, table));
    for (table, rows) in PARSE_TABLES.iter().zip(&before) {
        assert!(!rows.is_empty(), "{table} has no rows to compare");
    }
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
        let rule = versions["parse"]["rule"].as_u64().unwrap();
        versions["parse"]["rule"] = serde_json::json!(rule + 1);
        index
            .execute(
                "UPDATE meta SET value = ?1 WHERE key = 'group_versions'",
                [versions.to_string()],
            )
            .unwrap();
    }
    let (mut engine, _lock) = w.engine(64 << 20);
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    assert_eq!(PARSE_TABLES.map(|table| rows(&w, table)), before);
}

/// An export's place in the catch-up order is the newest message time it
/// states. Recomputing the group that holds the order, after the export
/// is parsed, gives the same place: the time is kept with the parse.
#[test]
fn an_exports_place_in_the_catch_up_order_is_the_same_after_its_group_is_recomputed() {
    let w = ClaudeHome::new();
    let export = w.dir.path().join("account");
    fs::create_dir_all(&export).unwrap();
    fs::write(
        export.join("conversations.json"),
        serde_json::json!([{
            "id": "exported-session", "title": "An export", "current_node": "node",
            "mapping": {"node": {"id": "node", "parent": null, "children": [], "message": {
                "id": "exported-message", "author": {"role": "user"}, "create_time": 1_700_000_000,
                "content": {"content_type": "text", "parts": ["exported text"]},
                "metadata": {}
            }}}
        }])
        .to_string(),
    )
    .unwrap();
    {
        let (mut engine, _lock) = w.engine(64 << 20);
        let report = engine.import(std::slice::from_ref(&export)).unwrap();
        assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
        assert!(engine.run_until_idle().unwrap().errors.is_empty());
    }
    let before = rows(&w, "catch_up_order");
    assert!(
        before.iter().any(|row| row.contains("1700000000000")),
        "the export is ordered by its newest message: {before:?}"
    );
    {
        let index = rusqlite::Connection::open(w.index_db()).unwrap();
        index
            .execute(
                "UPDATE meta SET value = json_set(value, '$.capture_facts.rule', 0)
                 WHERE key = 'group_versions'",
                [],
            )
            .unwrap();
    }
    let (mut engine, _lock) = w.engine(64 << 20);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    drop(engine);
    assert_eq!(rows(&w, "catch_up_order"), before);
}
