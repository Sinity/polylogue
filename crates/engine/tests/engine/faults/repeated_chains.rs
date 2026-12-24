use super::*;
use polylogue_testkit::{
    ClaudeHome, claude_user as user, delete_index, index_differences, set_index_aside,
};

/// A Claude Code record without a `uuid`, so its message is named by its
/// content.
pub(super) fn unnamed(session: &str, text: &str) -> String {
    format!(
        "{}\n",
        serde_json::json!({
            "type": "user", "sessionId": session, "timestamp": "2026-03-01T10:00:05Z",
            "message": {"role": "user", "content": text}
        })
    )
}

/// A capture log holding one capture per entry, each with these turns.
pub(super) fn capture_log(captures: &[&[&str]]) -> Vec<u8> {
    let mut log = polylogue_model::capture_log::MAGIC.to_vec();
    for turns in captures {
        let payload = serde_json::to_vec(&serde_json::json!({
            "polylogue_capture_kind": "browser_llm_session", "schema_version": 1,
            "provenance": {"captured_at": "2026-10-01T00:00:00Z"},
            "session": {"provider": "gemini", "provider_session_id": "same",
                "turns": turns.iter().enumerate().map(|(n, text)| serde_json::json!({
                    "provider_turn_id": format!("t{n}"),
                    "role": if n % 2 == 0 { "user" } else { "assistant" },
                    "text": text,
                })).collect::<Vec<_>>()}
        }))
        .unwrap();
        log.extend(polylogue_model::capture_log::Header::of(&payload).encode());
        log.extend(payload);
    }
    log
}

/// A rebuild reads the bytes two chains share once. One whose second parse
/// fails keeps what it committed: the next start reads only what is left
/// and ends with the same index (docs/archive.md, parses).
#[test]
fn a_rebuild_reads_shared_bytes_once_and_goes_on_after_a_failure() {
    fault::clear();
    let w = ClaudeHome::new();
    let a = user("u1", "same", "first prompt") + &unnamed("same", "only in a");
    let b = user("u1", "same", "first prompt") + &unnamed("same", "only in b");
    let log = w
        .config(64 << 20)
        .spool_dir("browser-capture")
        .join("gemini/same.json");
    fs::create_dir_all(log.parent().unwrap()).unwrap();
    let captured = capture_log(&[&["a question", "an answer"]]);
    {
        let (mut engine, _lock) = w.engine(64 << 20);
        fs::write(&log, &captured).unwrap();
        for bytes in [&a, &b, &a, &b] {
            fs::write(w.file("same.jsonl"), bytes).unwrap();
            assert!(engine.run_until_idle().unwrap().errors.is_empty());
        }
        assert!(engine.writer().flush().unwrap().errors.is_empty());
    }
    let kept = set_index_aside(&w);
    let same_rows = || assert_eq!(index_differences(&kept, &w.index_db()), "");
    let rebuild = || {
        let (archive, lock) = polylogue_store::Archive::open_or_create(&w.root).unwrap();
        let mut config = w.config(64 << 20);
        config.workers = 1;
        config.captures = false;
        let mut engine = polylogue_engine::Engine::new(config, archive).unwrap();
        let pass = engine.run_until_idle().unwrap();
        assert!(engine.writer().flush().unwrap().errors.is_empty());
        drop(engine);
        drop(lock);
        pass
    };
    let whole = rebuild();
    assert!(whole.errors.is_empty(), "{:?}", whole.errors);
    assert_eq!(
        whole.bytes_read,
        (a.len() + b.len() + captured.len()) as u64
    );
    same_rows();

    delete_index(&w.root);
    fault::arm("parse", "", Action::Fail, 1, 1);
    let failed = rebuild();
    assert_eq!(failed.errors.len(), 1, "{failed:?}");
    fault::clear();
    let resumed = rebuild();
    assert!(resumed.errors.is_empty(), "{:?}", resumed.errors);
    assert!(resumed.bytes_read < whole.bytes_read, "{resumed:?}");
    same_rows();
}
