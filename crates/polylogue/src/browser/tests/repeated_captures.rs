use super::*;
use polylogue_engine::Engine;
use polylogue_model::SessionId;
use polylogue_store::{Archive, ReadPool};

fn text(messages: &[polylogue_model::Message]) -> Vec<String> {
    messages
        .iter()
        .map(|m| m.blocks.iter().filter_map(|b| b.text()).collect::<String>())
        .collect()
}

#[test]
fn rapid_captures_show_the_latest_and_keep_retry_identity() {
    let dir = tempfile::tempdir().unwrap();
    let config = config_at(dir.path());
    std::fs::create_dir_all(&config.roots.home).unwrap();
    let (archive, _lock) = Archive::open_or_create(&dir.path().join("archive")).unwrap();
    // Captures are stored in the spool; no daemon answers on this socket.
    let host = Arc::new(BrowserHost::at(&config, dir.path().join("daemon.sock")).unwrap());
    let first = capture("rapid", "first earlier version");
    let second = capture("rapid", "second current version");
    let ack = store_capture(&host, &first);
    assert_eq!(ack.status, 200);
    assert_eq!(store_capture(&host, &second).status, 200);
    assert_eq!(ack.json()["new"], true);
    let path = host.capture_log("chatgpt", "rapid");
    let before = std::fs::read(&path).unwrap();
    assert_eq!(store_capture(&host, &first).json()["new"], false);
    assert_eq!(std::fs::read(&path).unwrap(), before);
    let sid = SessionId::parse("chatgpt:rapid").unwrap();
    let mut engine = Engine::new(config.clone(), archive.clone()).unwrap();
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    {
        let pool = ReadPool::open(&archive).unwrap();
        let reader = pool.reader().unwrap();
        assert_eq!(
            text(&reader.messages(&sid, false).unwrap()),
            ["second current version"]
        );
    }
    drop(engine);
    let mut engine = Engine::new(config, archive.clone()).unwrap();
    let pass = engine.run_until_idle().unwrap();
    assert_eq!(pass.bytes_read, 0, "restart must use stored progress");
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    let pool = ReadPool::open(&archive).unwrap();
    assert_eq!(
        text(&pool.reader().unwrap().messages(&sid, false).unwrap()),
        ["second current version"]
    );
    drop(pool);
    // A fresh item can observe the original content again.
    let mut reversion: Value =
        serde_json::from_slice(&capture("rapid", "first earlier version")).unwrap();
    reversion["provenance"]["captured_at"] = json!("2026-03-01T11:00:00Z");
    let reversion = serde_json::to_vec(&reversion).unwrap();
    assert_eq!(store_capture(&host, &reversion).status, 200);
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    let new_frame = (reversion.len() + polylogue_model::capture_log::HEADER_LEN) as u64;
    assert_eq!(pass.bytes_read, before.len() as u64 + 2 * new_frame);
    assert_eq!(pass.bytes_stored, new_frame);
    assert_eq!(pass.messages_written, 1);
    let pool = ReadPool::open(&archive).unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(
        text(&reader.messages(&sid, false).unwrap()),
        ["first earlier version"]
    );
}

#[test]
fn lost_ack_after_an_intervening_read_and_identical_reversion_returns_first_interval() {
    let dir = tempfile::tempdir().unwrap();
    let host = host_without_daemon(dir.path());
    let a1 = capture("revert", "same");
    let b = capture("revert", "changed");
    let a2 = capture("revert", "same");
    let first = store_capture(&host, &a1).json();
    assert_eq!(store_capture(&host, &b).status, 200);
    let third = store_capture(&host, &a2).json();
    assert_eq!(third["new"], true);
    assert!(
        third["receipt"]["start"].as_u64().unwrap() > first["receipt"]["end"].as_u64().unwrap()
    );
    let path = host.capture_log("chatgpt", "revert");
    let before = std::fs::read(&path).unwrap();
    let after_restart = host_without_daemon(dir.path());
    let retry = store_capture(&after_restart, &a1).json();
    assert_eq!(retry["new"], false);
    assert_eq!(retry["receipt"], first["receipt"]);
    let conflict = String::from_utf8(a1).unwrap().replace("same", "changed");
    assert_eq!(store_capture(&host, conflict.as_bytes()).status, 400);
    assert_eq!(std::fs::read(&path).unwrap(), before);
}
