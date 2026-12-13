use super::*;
use polylogue_testkit::{ClaudeHome, claude_user, delete_index};

fn message_parses(w: &ClaudeHome) -> Vec<polylogue_model::Json> {
    let pool = ReadPool::observe(&polylogue_store::paths::HomePaths::of(&w.root)).unwrap();
    pool.reader().unwrap().query("SELECT m.id,r.id AS input,s.chain,s.source_start,s.source_start+s.source_length AS source_end,hex(s.hash) AS version FROM message_parse s JOIN message m ON m.pk=s.message_pk JOIN input_key r ON r.pk=s.input_pk ORDER BY m.id,r.id,s.chain,s.source_start",&[]).unwrap()
}

#[test]
fn repeated_chatgpt_native_id_keeps_both_mapping_nodes_in_the_archive() {
    use polylogue_model::{AttachmentDirection, Block, Role, SessionId};

    let home = ClaudeHome::new();
    let path = home.dir.path().join("conversations.json");
    let bytes = include_bytes!(
        "../../../../../examples/sources/chatgpt/python-duplicate-attachments/input.json"
    );
    std::fs::write(&path, bytes).unwrap();
    let (mut engine, lock) = engine(&home, 1024);
    let report = engine.import(std::slice::from_ref(&path)).unwrap();
    assert!(report.work.errors.is_empty(), "{report:?}");
    let session = SessionId::parse("chatgpt:native-occurrences").unwrap();
    let before = home.read(|reader| reader.messages(&session, false));
    let [user, assistant] = before.as_slice() else {
        panic!("expected one user and one assistant node, got {before:?}");
    };
    assert_eq!(user.id.to_string(), "chatgpt:node:9:duplicate:user-node");
    assert_eq!(
        assistant.id.to_string(),
        "chatgpt:node:9:duplicate:assistant-node"
    );
    assert_eq!(user.role, Role::User);
    assert_eq!(assistant.role, Role::Assistant);
    assert_eq!(user.parent, None);
    assert_eq!(assistant.parent.as_ref(), Some(&user.id));
    for (message, direction) in [
        (user, AttachmentDirection::Input),
        (assistant, AttachmentDirection::Output),
    ] {
        let [Block::Text { .. }, Block::Image(attachment)] = message.blocks.as_slice() else {
            panic!("unexpected blocks: {:?}", message.blocks);
        };
        assert_eq!(attachment.direction, direction);
    }
    drop(engine);
    drop(lock);
    std::fs::remove_file(path).unwrap();
    delete_index(&home.root);
    let (mut engine, _lock) = super::engine(&home, 1024);
    let report = engine.run_until_idle().unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
    assert_eq!(home.read(|reader| reader.messages(&session, false)), before);
}

#[test]
fn first_claude_code_native_statement_survives_appending_and_rebuilding() {
    use polylogue_model::SessionId;

    let bytes = include_str!(
        "../../../../../examples/sources/claude-code/python-normalization-main/input.jsonl"
    );
    let split = bytes.match_indices('\n').nth(4).unwrap().0 + 1;
    let session = SessionId::parse("claude-code:claude-normalization-main").unwrap();
    for append_separately in [false, true] {
        let home = ClaudeHome::new();
        if append_separately {
            home.append("normalization.jsonl", &bytes[..split]);
            let (mut engine, _lock) = engine(&home, 1 << 20);
            let report = engine.run_until_idle().unwrap();
            assert!(report.errors.is_empty(), "{report:?}");
            home.append("normalization.jsonl", &bytes[split..]);
        } else {
            home.append("normalization.jsonl", bytes);
        }
        let (mut engine, lock) = engine(&home, 1 << 20);
        let report = engine.run_until_idle().unwrap();
        assert!(report.errors.is_empty(), "{report:?}");
        let before = home.read(|reader| reader.messages(&session, false));
        let first: Vec<_> = before
            .iter()
            .filter(|message| message.id.native().as_str() == "main-u1")
            .map(polylogue_model::Message::text)
            .collect();
        assert_eq!(first, ["Review the parser."]);
        drop(engine);
        drop(lock);
        std::fs::remove_file(home.file("normalization.jsonl")).unwrap();
        delete_index(&home.root);
        let (mut engine, _lock) = super::engine(&home, 1 << 20);
        let report = engine.run_until_idle().unwrap();
        assert!(report.errors.is_empty(), "{report:?}");
        assert_eq!(home.read(|reader| reader.messages(&session, false)), before);
    }
}

#[test]
fn conflicting_claude_ai_native_statement_keeps_first_array_message_on_rebuild() {
    use polylogue_model::SessionId;
    let home = ClaudeHome::new();
    let path = home.dir.path().join("conversations.json");
    let bytes = include_bytes!(
        "../../../../../examples/sources/claude-ai/python-event-occurrences/input.json"
    );
    std::fs::write(&path, bytes).unwrap();
    let (mut engine, lock) = engine(&home, 1024);
    let report = engine.import(std::slice::from_ref(&path)).unwrap();
    assert!(report.work.errors.is_empty(), "{report:?}");
    let session = SessionId::parse("claude-ai:event-occurrences").unwrap();
    let before = home.read(|reader| reader.messages(&session, false));
    let messages: Vec<_> = before
        .iter()
        .filter(|message| message.id.native().as_str() == "repeated")
        .map(|message| (message.text(), message.model.as_deref()))
        .collect();
    assert_eq!(
        messages,
        [("first occurrence".to_owned(), Some("synthetic-first"))]
    );
    drop(engine);
    drop(lock);
    std::fs::remove_file(path).unwrap();
    delete_index(&home.root);
    let (mut engine, _lock) = super::engine(&home, 1024);
    let report = engine.run_until_idle().unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
    assert_eq!(home.read(|reader| reader.messages(&session, false)), before);
}

#[test]
fn immutable_imports_sharing_a_path_rebuild_every_source_and_never_become_watchers() {
    let w = ClaudeHome::new();
    let path = w.dir.path().join("same.jsonl");
    let (mut e, lock) = engine(&w, 64);
    for (id, body) in [
        ("one", "first stored import"),
        ("two", "second stored import"),
    ] {
        std::fs::write(&path, claude_user(id, "s", body)).unwrap();
        assert!(
            e.import_with_options(
                std::slice::from_ref(&path),
                &ImportOptions {
                    origin: Some("claude-code".into()),
                    ..Default::default()
                }
            )
            .unwrap()
            .work
            .errors
            .is_empty()
        );
    }
    let before = message_parses(&w);
    assert_eq!(before.len(), 2);
    assert_eq!(w.texts("s").len(), 2);
    drop(e);
    drop(lock);
    std::fs::remove_file(&path).unwrap();
    delete_index(&w.root);
    let (mut e, _lock) = engine(&w, 64);
    let first = e.run_until_idle().unwrap();
    assert!(first.errors.is_empty(), "{first:?}");
    assert_eq!(message_parses(&w), before);
    assert_eq!(w.texts("s").len(), 2);
    assert!(e.capture.locations.is_empty());
    let quiet = e.run_until_idle().unwrap();
    assert!(quiet.errors.is_empty());
    assert_eq!(quiet.bytes_read, 0);
    assert_eq!(quiet.inputs_changed, 0);
    let pool = ReadPool::open(&e.archive).unwrap();
    let r = pool.reader().unwrap();
    assert_eq!(
        r.query(
            "SELECT count(DISTINCT input) AS n FROM inputs.revision WHERE kind='imported'",
            &[]
        )
        .unwrap()[0]["n"],
        2
    );
    assert!(
        r.known_watched_inputs(&e.config.machine)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        r.query(
            "SELECT count(*) AS n FROM inputs.observation WHERE kind='deleted'",
            &[]
        )
        .unwrap()[0]["n"],
        0
    );
}

#[test]
fn an_import_observation_does_not_replace_mutable_source_discovery_state() {
    let w = ClaudeHome::new();
    w.append(
        "live.jsonl",
        &claude_user("one", "s", "original native text"),
    );
    let path = w.home.join(".claude/projects/-proj/live.jsonl");
    let (mut e, lock) = engine(&w, 64);
    assert!(e.run_until_idle().unwrap().errors.is_empty());
    assert!(
        e.import(std::slice::from_ref(&path))
            .unwrap()
            .work
            .errors
            .is_empty()
    );
    drop(e);
    drop(lock);
    std::fs::write(
        &path,
        claude_user("one", "s", "changed native text with new bytes"),
    )
    .unwrap();
    let (mut e, _lock) = engine(&w, 64);
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert_eq!(w.texts("s"), ["changed native text with new bytes"]);
    let pool = ReadPool::open(&e.archive).unwrap();
    let r = pool.reader().unwrap();
    let watched = r.known_watched_inputs(&e.config.machine).unwrap();
    assert_eq!(watched.len(), 1);
    let imported = r
        .query(
            "SELECT DISTINCT input FROM inputs.revision WHERE kind='imported'",
            &[],
        )
        .unwrap();
    assert_eq!(imported.len(), 1);
    assert_ne!(watched[0].input_id, imported[0]["input"]);
}

#[test]
fn refused_import_can_be_imported_under_its_declared_structure() {
    let w = ClaudeHome::new();
    let unknown = w.dir.path().join("renamed.json");
    let standard = w.dir.path().join("prod-grok-backend.json");
    // Read whole, a Grok export is recognized whatever its name when its
    // first conversation has responses; this one's first has none, so only
    // the export's own name declares it.
    let bytes = format!(
        r#"{{"metadata":"{}","conversations":[{{"conversation":{{"id":"no-responses"}}}},{{"conversation":{{"id":"recognized-later"}},"responses":[{{"responseId":"one","sender":"human","message":"stored later parse"}}]}}]}}"#,
        "synthetic ".repeat(12)
    );
    std::fs::write(&unknown, &bytes).unwrap();
    std::fs::write(&standard, &bytes).unwrap();
    let id = blake3::hash(bytes.as_bytes()).to_hex().to_string();
    let (mut e, lock) = engine(&w, 1024);
    let opaque = e.import(std::slice::from_ref(&unknown)).unwrap();
    assert_eq!(opaque.refused.len(), 1, "{opaque:?}");
    assert!(opaque.imported.is_empty());
    let prior = register(&w.root);
    let parsed = e.import(std::slice::from_ref(&standard)).unwrap();
    assert!(parsed.work.errors.is_empty(), "{:?}", parsed.work.errors);
    assert_eq!(parsed.imported.as_slice(), std::slice::from_ref(&standard));
    assert_eq!(
        w.count("SELECT count(*) AS n FROM session WHERE id='grok:recognized-later'"),
        1
    );
    assert_eq!(
        e.reads
            .reader()
            .unwrap()
            .query(
                "SELECT origin FROM inputs.input WHERE id=?1",
                &[polylogue_store::SqlValue::Text(id.clone())]
            )
            .unwrap()[0]["origin"],
        "grok"
    );
    let after = register(&w.root);
    assert_eq!(
        after[..prior.len()],
        prior[..],
        "recognition must not change register rows already written"
    );
    // A later refused input leaves the declared parser path intact.
    e.import(std::slice::from_ref(&unknown)).unwrap();
    drop(e);
    drop(lock);
    std::fs::remove_file(unknown).unwrap();
    std::fs::remove_file(standard).unwrap();
    delete_index(&w.root);
    let (mut e, _lock) = engine(&w, 1024);
    let report = e.run_until_idle().unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(
        w.count("SELECT count(*) AS n FROM session WHERE id='grok:recognized-later'"),
        1
    );
    assert_eq!(
        e.reads
            .reader()
            .unwrap()
            .query(
                "SELECT origin FROM inputs.input WHERE id=?1",
                &[polylogue_store::SqlValue::Text(id)]
            )
            .unwrap()[0]["origin"],
        "grok"
    );
}

#[test]
fn unknown_bytes_are_refused_without_archive_rows() {
    let w = ClaudeHome::new();
    let path = w.dir.path().join("opaque.dat");
    std::fs::write(&path, b"unparsed binary\0\xff").unwrap();
    let (mut e, _lock) = engine(&w, 1024);
    let report = e.import(std::slice::from_ref(&path)).unwrap();
    assert_eq!(report.refused.len(), 1);
    assert_eq!(w.count("SELECT COUNT(*) AS n FROM inputs.input"), 0);
}

#[test]
fn a_conflicting_new_parsed_origin_is_refused_without_changing_stored_rows() {
    let w = ClaudeHome::new();
    let path = w.dir.path().join("prod-grok-backend.json");
    std::fs::write(&path, br#"{"conversations":[]}"#).unwrap();
    let (mut e, _lock) = engine(&w, 1024);
    assert!(
        e.import(std::slice::from_ref(&path))
            .unwrap()
            .work
            .errors
            .is_empty()
    );
    let before = w.count("SELECT count(*) AS n FROM inputs.observation");
    let mut captured =
        StagedImport::stream(&e.archive, std::fs::File::open(&path).unwrap()).unwrap();
    captured.member = Some(polylogue_store::ImportMember {
        not_expanded: None,
        version: 1,
        import_id: "competing".into(),
        authorship: None,
        member: "conversations.json".into(),
        format: None,
    });
    let mut report = ImportReport::default();
    e.import_captured(
        &path,
        polylogue_sources::origin::by_name("chatgpt").unwrap(),
        captured,
        None,
        &mut report,
    )
    .unwrap();
    assert!(report.work.errors.iter().any(|error| {
        error
            .to_string()
            .contains("already parsed as another origin")
    }));
    assert_eq!(
        w.count("SELECT count(*) AS n FROM inputs.observation"),
        before
    );
}

/// Every revision, extent and observation row, in write order.
fn register(root: &std::path::Path) -> Vec<String> {
    let conn = rusqlite::Connection::open(root.join("archive/inputs.db")).unwrap();
    let mut rows = Vec::new();
    for sql in [
        "SELECT input, number, kind, chain, length FROM revision ORDER BY commit_number, input, number",
        "SELECT input, chain, chain_offset, length, hex(blob) FROM extent ORDER BY input, chain, chain_offset",
        "SELECT id, input, kind, revision, CAST(path_bytes AS TEXT) FROM observation ORDER BY id",
    ] {
        let mut statement = conn.prepare(sql).unwrap();
        let columns = statement.column_count();
        let mut query = statement.query([]).unwrap();
        while let Some(row) = query.next().unwrap() {
            let values: Vec<String> = (0..columns)
                .map(|i| format!("{:?}", row.get_ref(i).unwrap()))
                .collect();
            rows.push(values.join(" "));
        }
    }
    rows
}

#[test]
fn ai_studio_chunks_read_and_rebuild_from_stored_inputs_without_empty_sessions() {
    fn read(w: &ClaudeHome) -> serde_json::Value {
        let pool = ReadPool::observe(&polylogue_store::paths::HomePaths::of(&w.root)).unwrap();
        let reader = pool.reader().unwrap();
        let id =
            polylogue_model::SessionId::parse("ai-studio:content-c58928695e9edda481843ae08d4ef183")
                .unwrap();
        serde_json::json!({
            "messages": reader.messages(&id, false).unwrap(),
            "sessions": reader.query("SELECT id FROM session WHERE has_transcript=1 ORDER BY id", &[]).unwrap(),
            "sources": reader.query("SELECT m.id,s.source_start,s.source_start+s.source_length AS source_end FROM message_parse s JOIN message m ON m.pk=s.message_pk ORDER BY m.id", &[]).unwrap(),
        })
    }
    let w = ClaudeHome::new();
    let path = w.dir.path().join("Chat.json");
    let empty = w.dir.path().join("Empty.json");
    let bytes = serde_json::to_vec(&serde_json::json!({
        "runSettings": {"model": "models/test"},
        "systemInstruction": {"text": "Be brief"},
        "chunkedPrompt": {"chunks": [
            {"role":"user", "id":"ask", "text":"question"},
            {"role":"model", "isThought":true, "text":"thinking", "tokenCount":7},
            {"role":"model", "id":"reply", "text":"answer", "tokenCount":3,
             "inlineImage":{"mimeType":"image/png", "data":"aGk="}},
            {"role":"unknown", "text":"unreadable"}
        ]}
    }))
    .unwrap();
    std::fs::write(&path, &bytes).unwrap();
    std::fs::write(&empty, br#"{"runSettings":{},"systemInstruction":{"text":"header"},"chunkedPrompt":{"chunks":[]}}"#).unwrap();
    let (mut e, lock) = engine(&w, 64);
    let imported = e.import(&[path.clone(), empty.clone()]).unwrap();
    assert!(imported.work.errors.is_empty(), "{imported:?}");
    let before = read(&w);
    // An imported prompt is named by its first chunk, never by its file
    // name: BLAKE3 of "polylogue-ai-studio-first-chunk", a zero byte and
    // {"id":"ask","role":"user","text":"question"}.
    assert_eq!(
        before["sessions"],
        serde_json::json!([{"id":"ai-studio:content-c58928695e9edda481843ae08d4ef183"}])
    );
    let messages = before["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 4);
    assert!(messages[2].to_string().contains("thinking"));
    assert!(messages[3].to_string().contains("answer"));
    for row in before["sources"].as_array().unwrap() {
        if row["id"].as_str().unwrap().ends_with("#system:0:") {
            continue;
        }
        let start = row["source_start"].as_u64().unwrap() as usize;
        let end = row["source_end"].as_u64().unwrap() as usize;
        let chunk: serde_json::Value = serde_json::from_slice(&bytes[start..end]).unwrap();
        assert!(matches!(chunk["role"].as_str(), Some("user" | "model")));
    }
    drop(e);
    drop(lock);
    std::fs::remove_file(path).unwrap();
    std::fs::remove_file(empty).unwrap();
    delete_index(&w.root);
    let (mut e, _lock) = engine(&w, 64);
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert_eq!(read(&w), before);
}
