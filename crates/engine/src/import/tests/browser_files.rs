use super::*;
use polylogue_model::{BlobHash, SessionId};
use polylogue_testkit::ClaudeHome;
use serde_json::json;

fn capture(file: serde_json::Value, at: &str) -> Vec<u8> {
    serde_json::to_vec(&json!({"polylogue_capture_kind":"browser_llm_session", "schema_version":1,
        "provenance":{"captured_at":at}, "session":{"provider":"gemini", "provider_session_id":"files",
        "turns":[{"provider_turn_id":"m1", "role":"user", "text":"an attachment"}],
        "attachments":[file]}})).unwrap()
}

fn append(path: &Path, bytes: &[u8]) {
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .unwrap();
    if file.metadata().unwrap().len() == 0 {
        file.write_all(polylogue_model::capture_log::MAGIC).unwrap();
    }
    file.write_all(&polylogue_model::capture_log::Header::of(bytes).encode())
        .unwrap();
    file.write_all(bytes).unwrap();
}

#[test]
fn browser_import_mixes_native_and_normalized_provider_records() {
    let home = ClaudeHome::new();
    let captures = [
        (
            "chatgpt",
            "native-chat",
            json!({"provider":"chatgpt", "provider_session_id":"native-chat"}),
            json!({
                "id":"native-chat", "current_node":"node",
                "mapping":{"node":{"id":"node","parent":null,"children":[],"message":{
                    "id":"chat-first","author":{"role":"user"},
                    "content":{"content_type":"text","parts":["ChatGPT message"]}}}}
            }),
            "ChatGPT message",
        ),
        (
            "grok",
            "native-grok",
            json!({"provider":"grok", "provider_session_id":"native-grok"}),
            json!({
                "conversation":{"conversationId":"native-grok","title":"Native conversation"},
                "responses":[{"responseId":"grok-first","sender":"HUMAN","message":"Native message"}]
            }),
            "Native message",
        ),
        (
            "grok",
            "normalized-grok",
            json!({"provider":"grok", "provider_session_id":"normalized-grok",
                "turns":[{"provider_turn_id":"grok-turn","role":"user","text":"Normalized message"}]}),
            serde_json::Value::Null,
            "Normalized message",
        ),
    ];
    let (mut engine, _lock) = engine(&home, 1 << 20);
    let options = ImportOptions {
        origin: Some("browser-capture".into()),
        ..Default::default()
    };
    for (provider, session, envelope, provider_json, text) in captures {
        let path = home.dir.path().join(format!("{session}.json"));
        let bytes = serde_json::to_vec(&json!({
            "polylogue_capture_kind":"browser_llm_session", "schema_version":1,
            "provenance":{"source_url":format!("https://{provider}.com/c/{session}"),
                "captured_at":"2026-10-27T00:00:00Z"},
            "session":envelope, "raw_provider_payload":provider_json,
        }))
        .unwrap();
        append(&path, &bytes);
        let report = engine.import_with_options(&[path], &options).unwrap();
        assert!(report.work.errors.is_empty(), "{report:?}");
        let id = SessionId::parse(&format!("{provider}:{session}")).unwrap();
        let messages = home.read(|reader| reader.messages(&id, false));
        assert_eq!(
            messages
                .iter()
                .map(polylogue_model::Message::text)
                .collect::<Vec<_>>(),
            [text],
        );
    }
}

#[test]
fn claude_ai_keeps_the_first_message_in_each_capture_and_uses_the_latest_capture() {
    fn capture(text: &str, at: &str) -> Vec<u8> {
        serde_json::to_vec(&json!({
            "polylogue_capture_kind":"browser_llm_session", "schema_version":1,
            "provenance":{"captured_at":at},
            "session":{"provider":"claude-ai", "provider_session_id":"repeated-message"},
            "raw_provider_payload":{"uuid":"repeated-message", "chat_messages":[
                {"uuid":"turn", "sender":"human", "text":text, "created_at":at},
                {"uuid":"turn", "sender":"human", "text":"conflicting second statement", "created_at":"2026-10-25T00:00:00Z"}
            ]}
        }))
        .unwrap()
    }

    let home = ClaudeHome::new();
    let path = home
        .config(1 << 20)
        .spool_dir("browser-capture")
        .join("claude-ai/repeated-message.json");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let session = SessionId::parse("claude-ai:repeated-message").unwrap();
    let texts = || {
        home.read(|reader| reader.messages(&session, false))
            .iter()
            .map(polylogue_model::Message::text)
            .collect::<Vec<_>>()
    };
    let (mut engine, lock) = engine(&home, 1 << 20);
    for (text, at) in [
        ("first capture", "2026-10-27T00:00:00Z"),
        ("later capture", "2026-10-27T00:01:00Z"),
    ] {
        append(&path, &capture(text, at));
        let report = engine.run_until_idle().unwrap();
        assert!(report.errors.is_empty(), "{report:?}");
        assert_eq!(texts(), [text]);
    }
    drop(engine);
    drop(lock);
    std::fs::remove_file(path).unwrap();
    polylogue_testkit::delete_index(&home.root);
    let (mut engine, _lock) = super::engine(&home, 1 << 20);
    let report = engine.run_until_idle().unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
    assert_eq!(texts(), ["later capture"]);
}

#[test]
fn pending_files_survive_a_restart_and_known_hashes_can_be_reused() {
    let w = ClaudeHome::new();
    let path = w
        .config(64 << 20)
        .spool_dir("browser-capture")
        .join("gemini/files.json");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let session = SessionId::parse("gemini-app:files").unwrap();
    let file = json!({"provider_attachment_id":"file1", "message_provider_id":"m1", "name":"file.txt", "not_fetched":"downloading"});
    append(&path, &capture(file, "2026-10-27T00:00:00Z"));
    let (mut engine, lock) = engine(&w, 64 << 20);
    let report = engine.run_until_idle().unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
    assert!(
        engine
            .reads
            .reader()
            .unwrap()
            .captured_sessions(std::slice::from_ref(&session))
            .unwrap()[0]
            .as_ref()
            .unwrap()
            .downloading
    );
    drop(engine);
    drop(lock);
    let (mut engine, _lock) = super::engine(&w, 64 << 20);
    assert!(
        engine
            .reads
            .reader()
            .unwrap()
            .captured_sessions(std::slice::from_ref(&session))
            .unwrap()[0]
            .as_ref()
            .unwrap()
            .downloading
    );
    let file = json!({"provider_attachment_id":"file1", "message_provider_id":"m1", "content_base64":"aGVsbG8="});
    append(&path, &capture(file, "2026-10-27T00:00:00Z"));
    let report = engine.run_until_idle().unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
    let reader = engine.reads.reader().unwrap();
    assert!(
        !reader
            .captured_sessions(std::slice::from_ref(&session))
            .unwrap()[0]
            .as_ref()
            .unwrap()
            .downloading
    );
    let blobs = |messages: Vec<polylogue_model::Message>| {
        messages
            .iter()
            .flat_map(|m| &m.blocks)
            .flat_map(polylogue_model::Block::attachments)
            .filter_map(|a| a.blob)
            .collect::<Vec<_>>()
    };
    assert_eq!(
        blobs(reader.messages(&session, false).unwrap()),
        [BlobHash::of(b"hello")]
    );
    let first_captured_at = reader
        .captured_sessions(std::slice::from_ref(&session))
        .unwrap()[0]
        .as_ref()
        .unwrap()
        .last_captured_at
        .unwrap();
    drop(reader);
    let file = json!({"provider_attachment_id":"file1", "message_provider_id":"m1", "blob":BlobHash::of(b"hello").to_string()});
    append(&path, &capture(file, "2026-10-27T00:01:00Z"));
    let report = engine.run_until_idle().unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
    let reader = engine.reads.reader().unwrap();
    assert_eq!(
        blobs(reader.messages(&session, false).unwrap()),
        [BlobHash::of(b"hello")]
    );
    let reused = reader
        .captured_sessions(std::slice::from_ref(&session))
        .unwrap()[0]
        .as_ref()
        .unwrap()
        .last_captured_at
        .unwrap();
    assert_eq!(reused - first_captured_at, 60_000);
}

/// A later capture names a file only by the hash of the bytes an earlier one
/// carried. Those are stored whole when the earlier capture is read, also
/// when an import of the same bytes was cut before, and again when the index
/// is built anew.
#[test]
fn a_large_file_named_only_by_hash_is_found_although_an_import_of_it_is_cut() {
    let w = ClaudeHome::new();
    let path = w
        .config(64 << 20)
        .spool_dir("browser-capture")
        .join("gemini/files.json");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let body = large_body();
    let hash = BlobHash::of(&body);
    let session = SessionId::parse("gemini-app:files").unwrap();
    let named = |engine: &Engine| {
        let messages = engine
            .reads
            .reader()
            .unwrap()
            .messages(&session, false)
            .unwrap();
        messages
            .iter()
            .flat_map(|m| &m.blocks)
            .flat_map(polylogue_model::Block::attachments)
            .filter_map(|a| a.blob)
            .collect::<Vec<_>>()
    };
    let (mut engine, lock) = engine(&w, 64 << 20);
    import_in_chunks(&engine, &body);
    assert!(engine.blobs.extent(&hashed_blobs::Hash(hash.0)).is_err());

    let carried = json!({"provider_attachment_id":"file1", "message_provider_id":"m1", "content_base64":base64(&body)});
    append(&path, &capture(carried, "2026-10-27T00:00:00Z"));
    engine.run_until_idle().unwrap();
    let hashed = json!({"provider_attachment_id":"file1", "message_provider_id":"m1", "blob":hash.to_string(), "size_bytes":body.len()});
    append(&path, &capture(hashed, "2026-10-27T00:01:00Z"));
    engine.run_until_idle().unwrap();
    assert_eq!(named(&engine), [hash]);
    assert_named_body(&engine, hash, &body);

    drop(engine);
    drop(lock);
    std::fs::remove_file(path).unwrap();
    polylogue_testkit::delete_index(&w.root);
    let (mut engine, _lock) = super::engine(&w, 64 << 20);
    engine.run_until_idle().unwrap();
    assert_eq!(named(&engine), [hash]);
    assert_named_body(&engine, hash, &body);
}

#[test]
fn an_unknown_hash_keeps_the_conversation_and_the_name_of_the_absent_file() {
    let w = ClaudeHome::new();
    let (mut engine, _lock) = engine(&w, 64 << 20);
    let path = w.dir.path().join("capture.json");
    let file = json!({"provider_attachment_id":"file1", "message_provider_id":"m1", "blob":BlobHash::of(b"absent").to_string()});
    std::fs::write(&path, capture(file, "2026-10-27T00:00:00Z")).unwrap();
    let report = engine
        .import_with_options(
            std::slice::from_ref(&path),
            &ImportOptions {
                origin: Some("browser-capture".into()),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(report.work.errors.is_empty(), "{report:?}");
    let reader = engine.reads.reader().unwrap();
    let session = SessionId::parse("gemini-app:files").unwrap();
    assert_eq!(
        reader
            .captured_sessions(std::slice::from_ref(&session))
            .unwrap()[0]
            .as_ref()
            .unwrap()
            .messages,
        1
    );
    let messages = reader.messages(&session, false).unwrap();
    assert_eq!(messages.len(), 1);
    let files: Vec<_> = messages[0]
        .blocks
        .iter()
        .filter_map(|block| match block {
            polylogue_model::Block::File(file) => Some(file),
            _ => None,
        })
        .collect();
    assert_eq!(files.len(), 1);
    let absent = BlobHash::of(b"absent");
    assert_eq!(files[0].blob, Some(absent));
    // The message's text is its first block.
    let shown = reader.attachment(&messages[0].id, 1, 0);
    let refusals = shown.unwrap().refusals;
    assert_eq!(refusals, [polylogue_store::assets::not_stored(&absent)]);
}
