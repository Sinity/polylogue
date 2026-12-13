use polylogue_testkit::{ClaudeHome, delete_index};
use std::fs;

/// A killed parse has neither partial metadata nor a successful outcome.
/// Ordinary reopen schedules the missing role from committed membership.
#[test]
fn sidecar_crash_replays_only_complete_metadata() {
    let w = ClaudeHome::new();
    let export = w.dir.path().join("export");
    fs::create_dir(&export).unwrap();
    let conversation = serde_json::json!([{
        "id": "asset-session", "title": "Synthetic export attachment", "current_node": "node",
        "mapping": {"node": {"id": "node", "parent": null, "children": [], "message": {
            "id": "asset-message", "author": {"role": "user"}, "create_time": 1_700_000_000,
            "content": {"content_type": "multimodal_text", "parts": [
                {"content_type": "image_asset_pointer", "asset_pointer": "file-service://file-Native"}]},
            "metadata": {}}}}}]);
    fs::write(export.join("conversations.json"), conversation.to_string()).unwrap();
    fs::write(export.join("file-Native.dat"), b"synthetic asset bytes").unwrap();
    fs::write(
        export.join("conversation_asset_file_names.json"),
        br#"{"file-Native.dat":"named.png"}"#,
    )
    .unwrap();
    {
        let (mut engine, _lock) = w.installed_engine(64 << 20);
        let report = engine.import(std::slice::from_ref(&export)).unwrap();
        assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
    }
    let count = |sql: &str| -> i64 {
        rusqlite::Connection::open(w.index_db())
            .unwrap()
            .query_row(sql, [], |r| r.get(0))
            .unwrap()
    };
    assert_eq!(count("SELECT count(*) FROM message"), 1);
    assert_eq!(count("SELECT count(*) FROM import_asset_metadata"), 1);
    fs::remove_dir_all(&export).unwrap();
    delete_index(&w.root);
    super::write_failures::interrupt_write(&w, "assets.install", false);
    assert_eq!(
        count("SELECT count(*) FROM import_member WHERE sidecar IS NOT NULL"),
        1
    );
    assert_eq!(count("SELECT count(*) FROM import_asset_metadata"), 0);
    assert_eq!(count("SELECT count(*) FROM import_asset_sidecar"), 0);
    let (mut engine, _lock) = w.engine(64 << 20);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    assert_eq!(count("SELECT count(*) FROM message"), 1);
    assert_eq!(count("SELECT count(*) FROM import_asset_metadata"), 1);
}
