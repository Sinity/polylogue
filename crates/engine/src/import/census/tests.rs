use super::*;
use std::io::Write as _;
use std::path::Path;

/// One ChatGPT conversation with `turns` user messages, each its own node.
fn conversation(id: &str, turns: usize) -> serde_json::Value {
    let mut mapping = serde_json::Map::new();
    for turn in 0..turns {
        let node = format!("{id}-node-{turn}");
        mapping.insert(
            node.clone(),
            serde_json::json!({
                "id": node,
                "parent": (turn > 0).then(|| format!("{id}-node-{}", turn - 1)),
                "children": if turn + 1 < turns { vec![format!("{id}-node-{}", turn + 1)] } else { vec![] },
                "message": {
                    "id": format!("{id}-message-{turn}"),
                    "create_time": 1_700_000_000 + turn,
                    "author": {"role": "user"},
                    "content": {"content_type": "text", "parts": [format!("Synthetic turn {turn}")]},
                    "metadata": {}
                }
            }),
        );
    }
    serde_json::json!({
        "id": id,
        "title": format!("Synthetic {id}"),
        "current_node": format!("{id}-node-{}", turns - 1),
        "mapping": mapping,
    })
}

/// A ZIP export holding `conversations` as its `conversations.json`.
fn export(path: &Path, conversations: &[serde_json::Value]) {
    let mut zip = zip::ZipWriter::new(std::fs::File::create(path).unwrap());
    zip.start_file(
        "conversations.json",
        zip::write::SimpleFileOptions::default(),
    )
    .unwrap();
    zip.write_all(&serde_json::to_vec(conversations).unwrap())
        .unwrap();
    zip.finish().unwrap();
}

/// Two cumulative exports (the second repeats the first's conversation and
/// adds one) and one long Claude Code session: the copies are the repeated
/// conversation's messages, each session is counted once by its distinct
/// messages, and nothing is left behind.
#[test]
fn a_census_counts_copies_across_cumulative_exports_and_a_long_session_in_its_band() {
    let home = polylogue_testkit::ClaudeHome::new();
    for turn in 0..120 {
        home.append(
            "long.jsonl",
            &polylogue_testkit::claude_user(&format!("u{turn}"), "long", "Synthetic long turn"),
        );
    }
    let first = home.dir.path().join("first.zip");
    let second = home.dir.path().join("second.zip");
    export(&first, &[conversation("kept", 2)]);
    export(
        &second,
        &[conversation("kept", 2), conversation("added", 3)],
    );
    let base = Config::new(
        home.home.clone(),
        BTreeMap::new(),
        "synthetic-machine".into(),
        "synthetic-host".into(),
        1,
        polylogue_model::WallClock::fixed("2026-11-29T12:00:00Z".parse().unwrap()),
    )
    .unwrap();
    let census = census(
        std::slice::from_ref(&home.home),
        &[first.clone().into(), second.clone().into()],
        &base,
        2,
    )
    .unwrap();
    assert!(census.refused.is_empty(), "{:?}", census.refused);

    let chatgpt = &census.origins["chatgpt"];
    assert_eq!(chatgpt.members, 2);
    assert_eq!(chatgpt.files, 0);
    assert_eq!(chatgpt.failed_inputs, 0);
    // The index holds each message once: the repeated conversation's two
    // messages are copies, not rows.
    assert_eq!(chatgpt.rows.messages, 2 + 3);
    assert_eq!(chatgpt.copies, 2);
    // The same exports imported by the engine: the index's distinct
    // messages, their sessions, and its message parses past one per message
    // are the census's messages, sessions and copies.
    let (mut engine, _lock) = home.engine(1 << 20);
    let report = engine.import(&[first, second]).unwrap();
    assert!(report.pass.errors.is_empty(), "{report:?}");
    drop(engine);
    let pool = polylogue_store::ReadPool::open(&polylogue_store::Archive::at(&home.root)).unwrap();
    let reader = pool.reader().unwrap();
    let held = reader
        .query(
            "SELECT count(*) AS messages, count(DISTINCT m.session_pk) AS sessions
             FROM message m JOIN session s ON s.pk = m.session_pk WHERE s.origin = 'chatgpt'",
            &[],
        )
        .unwrap();
    let parses = reader
        .query(
            "SELECT count(*) AS parses FROM message_parse p
             JOIN input_key k ON k.pk = p.input_pk WHERE k.origin = 'chatgpt'",
            &[],
        )
        .unwrap();
    let messages = held[0]["messages"].as_u64().unwrap();
    assert_eq!(chatgpt.rows.messages, messages);
    assert_eq!(
        chatgpt.sessions.count,
        held[0]["sessions"].as_u64().unwrap()
    );
    assert_eq!(
        chatgpt.copies,
        parses[0]["parses"].as_u64().unwrap() - messages
    );
    assert_eq!(chatgpt.sessions.count, 2);
    assert_eq!(chatgpt.sessions.messages, 5);
    assert_eq!(chatgpt.sessions.max, 3);
    assert_eq!(chatgpt.sessions.bands[0].sessions, 2);
    assert_eq!(chatgpt.sessions.bands[0].messages, 5);
    assert!(chatgpt.searchable_chars > 0);
    assert!(chatgpt.text_bytes > 0);
    assert_eq!(chatgpt.rows.transcript_lines, None);

    let claude = &census.origins["claude-code"];
    assert_eq!(claude.files, 1);
    assert_eq!(claude.rows.messages, 120);
    assert_eq!(claude.copies, 0);
    assert_eq!(claude.sessions.count, 1);
    assert_eq!(claude.sessions.max, 120);
    assert_eq!(
        claude.sessions.bands[2].messages_per_session,
        "101 to 1,000"
    );
    assert_eq!(claude.sessions.bands[2].sessions, 1);
    assert_eq!(claude.records, 120);

    assert!(
        census
            .notes
            .iter()
            .any(|note| note.contains("not measured"))
    );
    assert!(census.notes.iter().any(|note| note.contains("probability")));
}

fn config(home: &polylogue_testkit::ClaudeHome) -> Config {
    Config::new(
        home.home.clone(),
        BTreeMap::new(),
        "test-machine".into(),
        "test".into(),
        1,
        polylogue_model::WallClock::fixed("2026-10-07T10:00:00Z".parse().unwrap()),
    )
    .unwrap()
}

/// Messages and the sessions holding them in the index a pass over `home`
/// writes: what the census must equal.
fn indexed(home: &polylogue_testkit::ClaudeHome) -> (u64, u64) {
    let (mut engine, _lock) = home.engine(1 << 20);
    let pass = engine.run_pass().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    drop(engine);
    let pool = polylogue_store::ReadPool::open(&polylogue_store::Archive::at(&home.root)).unwrap();
    let rows = pool
        .reader()
        .unwrap()
        .query(
            "SELECT count(*) AS messages, count(DISTINCT session_pk) AS sessions FROM message",
            &[],
        )
        .unwrap();
    (
        rows[0]["messages"].as_u64().unwrap(),
        rows[0]["sessions"].as_u64().unwrap(),
    )
}

/// One Claude Code response written as two records with one message ID is
/// one message, and a subagent's transcript beside the session is its own
/// session, as the index composes them.
#[test]
fn a_census_counts_claude_code_messages_and_sessions_as_the_index_holds_them() {
    let home = polylogue_testkit::ClaudeHome::new();
    let record = |kind: &str, uuid: &str, parent: Option<&str>, extra: serde_json::Value| {
        let mut value = serde_json::json!({
            "type": kind, "uuid": uuid, "parentUuid": parent, "sessionId": "s1",
            "timestamp": "2026-03-01T10:00:00Z",
        });
        value
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        format!("{value}\n")
    };
    home.append(
        "s1.jsonl",
        &record(
            "user",
            "u1",
            None,
            serde_json::json!({"message": {"role": "user", "content": "ParseWork it"}}),
        ),
    );
    for (uuid, parent, block) in [
        (
            "a1",
            "u1",
            serde_json::json!({"type": "text", "text": "First part"}),
        ),
        (
            "a2",
            "a1",
            serde_json::json!({"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {"command": "ls"}}),
        ),
    ] {
        home.append(
            "s1.jsonl",
            &record(
                "assistant",
                uuid,
                Some(parent),
                serde_json::json!({"message": {"id": "msg_one", "role": "assistant", "content": [block]}}),
            ),
        );
    }
    let subagents = home.file("s1/subagents");
    std::fs::create_dir_all(&subagents).unwrap();
    let agent = |uuid: &str, parent: Option<&str>, kind: &str, content: serde_json::Value| {
        format!(
            "{}\n",
            serde_json::json!({
                "type": kind, "uuid": uuid, "parentUuid": parent, "sessionId": "s1",
                "agentId": "helper", "isSidechain": true,
                "timestamp": "2026-03-01T10:00:02Z",
                "message": {"id": format!("msg_{uuid}"), "role": kind, "content": content},
            })
        )
    };
    std::fs::write(
        subagents.join("agent-helper.jsonl"),
        agent("g1", None, "user", serde_json::json!("Look around"))
            + &agent(
                "g2",
                Some("g1"),
                "assistant",
                serde_json::json!([{"type": "text", "text": "Looked"}]),
            ),
    )
    .unwrap();

    let census = census(std::slice::from_ref(&home.home), &[], &config(&home), 1).unwrap();
    let claude = &census.origins["claude-code"];
    let (messages, sessions) = indexed(&home);
    assert_eq!(claude.rows.messages, messages);
    assert_eq!(claude.sessions.count, sessions);
    assert_eq!(claude.rows.tool_calls, 1);
    // Three records of the session make two messages; the subagent's two
    // records two more, in a session of their own.
    assert_eq!(claude.rows.messages, 4);
    assert_eq!(claude.sessions.count, 2);
}

/// A compressed Codex rollout is read through the capture path's decoder as
/// the Codex rollout it compresses: the same records and messages.
#[test]
fn a_compressed_rollout_counts_as_its_plain_rollout() {
    const THREAD: &str = "019a0000-0000-7000-8000-000000000003";
    let rollout = polylogue_testkit::codex::observations(THREAD);
    let counted = |compressed: bool| {
        let home = polylogue_testkit::ClaudeHome::new();
        let sessions = home.home.join(".codex/sessions/2026/10/24");
        std::fs::create_dir_all(&sessions).unwrap();
        let name = format!("rollout-synthetic-{THREAD}.jsonl");
        if compressed {
            std::fs::write(
                sessions.join(format!("{name}.zst")),
                zstd::encode_all(rollout.as_bytes(), 3).unwrap(),
            )
            .unwrap();
        } else {
            std::fs::write(sessions.join(name), &rollout).unwrap();
        }
        let census = census(std::slice::from_ref(&home.home), &[], &config(&home), 1).unwrap();
        census.origins["codex"].clone()
    };
    let plain = counted(false);
    let compressed = counted(true);
    assert!(plain.records > 0);
    assert!(plain.rows.messages > 0);
    assert_eq!(compressed.records, plain.records);
    assert_eq!(compressed.rows.messages, plain.rows.messages);
    assert_eq!(compressed.rows.events, plain.rows.events);
    assert_eq!(compressed.sessions.count, plain.sessions.count);
}

#[test]
fn an_import_item_can_be_read_as_a_named_origin() {
    let home = polylogue_testkit::ClaudeHome::new();
    let transcript = home.dir.path().join("kept-outside.jsonl");
    let lines: String = (0..3)
        .map(|n| polylogue_testkit::claude_user(&format!("outside-{n}"), "outside", "named origin"))
        .collect();
    std::fs::write(&transcript, lines).unwrap();
    let plain = census(&[], &[transcript.clone().into()], &config(&home), 1).unwrap();
    assert!(
        plain
            .origins
            .get("claude-code")
            .is_none_or(|o| o.rows.messages == 0)
    );
    assert_eq!(plain.refused.len(), 1, "{:?}", plain.refused);
    let named = ImportItem {
        path: transcript,
        origin: Some("claude-code".into()),
    };
    let census = census(&[], &[named], &config(&home), 1).unwrap();
    assert!(census.refused.is_empty(), "{:?}", census.refused);
    assert_eq!(census.origins["claude-code"].rows.messages, 3);
}

/// A session that starts from another's history counts as a session, as
/// the product counts it, though it adds no message of its own; the
/// sessions that add messages are counted apart.
#[test]
fn a_session_that_repeats_another_s_history_counts_as_a_session() {
    use polylogue_testkit::claude_user;
    let home = polylogue_testkit::ClaudeHome::new();
    std::fs::write(
        home.file("a.jsonl"),
        claude_user("u1", "a", "first") + &claude_user("u2", "a", "second"),
    )
    .unwrap();
    std::fs::write(
        home.file("b.jsonl"),
        claude_user("u1", "b", "first")
            + &claude_user("u2", "b", "second")
            + &claude_user("u3", "b", "third"),
    )
    .unwrap();
    std::fs::write(home.file("c.jsonl"), claude_user("u1", "c", "first")).unwrap();
    // The census sees the newest input first. Give the copied prefix an
    // older time so the fixture exercises a session that adds no messages.
    for (name, modified) in [("a.jsonl", 3), ("b.jsonl", 2), ("c.jsonl", 1)] {
        std::fs::File::open(home.file(name))
            .unwrap()
            .set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(modified))
            .unwrap();
    }
    let census = census(std::slice::from_ref(&home.home), &[], &config(&home), 1).unwrap();
    let claude = &census.origins["claude-code"];
    assert_eq!(claude.rows.messages, 3);
    assert_eq!(claude.copies, 3);
    assert_eq!(claude.sessions.count, 3);
    assert_eq!(claude.sessions.adding_messages, 2, "{:?}", claude.sessions);
}
