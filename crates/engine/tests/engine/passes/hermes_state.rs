use super::*;
use polylogue_model::{Block, ErrorReason, PromptKind, Role, ToolOutcome};

pub(super) fn tool_database(path: &Path, id: &str, prompt: &str) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let connection = rusqlite::Connection::open(path).unwrap();
    connection.execute_batch("CREATE TABLE schema_version(version INTEGER); INSERT INTO schema_version VALUES(16);
        CREATE TABLE sessions(id TEXT PRIMARY KEY,source TEXT,model TEXT,model_config TEXT,parent_session_id TEXT,started_at REAL,ended_at REAL,title TEXT,end_reason TEXT);
        CREATE TABLE messages(id INTEGER PRIMARY KEY,session_id TEXT,role TEXT,content TEXT,tool_call_id TEXT,tool_name TEXT,tool_calls TEXT,reasoning_content TEXT,timestamp REAL,active INTEGER,compacted INTEGER,observed INTEGER);").unwrap();
    connection.execute("INSERT INTO sessions VALUES(?1,'cli','synthetic-model','{}',NULL,1712000000,NULL,'Native Hermes',NULL)", [id]).unwrap();
    connection
        .execute(
            "INSERT INTO messages VALUES(1,?1,'user',?2,NULL,NULL,NULL,NULL,1712000001,1,0,0)",
            rusqlite::params![id, prompt],
        )
        .unwrap();
    connection.execute("INSERT INTO messages VALUES(2,?1,'assistant','answer λ🙂',NULL,NULL,?2,'native reasoning',1712000002,1,0,0)", rusqlite::params![id,r#"[{"id":"ok-call","function":{"name":"terminal","arguments":"{\"command\":\"printf x\"}"}},{"id":"bad-call","function":{"name":"terminal","arguments":"{}"}}]"#]).unwrap();
    connection.execute("INSERT INTO messages VALUES(3,?1,'tool',?2,'ok-call','terminal',NULL,NULL,1712000003,1,0,0)", rusqlite::params![id,r#"{"output":"exact successful output","exit_code":0}"#]).unwrap();
    connection.execute("INSERT INTO messages VALUES(4,?1,'tool',?2,'bad-call','terminal',NULL,NULL,1712000004,1,0,0)", rusqlite::params![id,r#"{"output":"exact failure output","exit_code":7}"#]).unwrap();
}

fn hermes_ids(w: &ClaudeHome) -> Vec<SessionId> {
    w.reads()
        .reader()
        .unwrap()
        .query(
            "SELECT id FROM session WHERE id GLOB 'hermes:*' ORDER BY id",
            &[],
        )
        .unwrap()
        .iter()
        .map(|row| SessionId::parse(row["id"].as_str().unwrap()).unwrap())
        .collect()
}

#[test]
fn hermes_state_reads_roles_reasoning_and_outcomes() {
    let w = ClaudeHome::new();
    tool_database(
        &w.home.join(".hermes/state.db"),
        "same-native-id",
        "Question Ω",
    );
    let (mut engine, _lock) = w.engine(64 << 20);
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    let ids = hermes_ids(&w);
    assert_eq!(
        ids.len(),
        1,
        "stored Hermes rows must become a conversation"
    );
    assert!(
        ids[0]
            .to_string()
            .starts_with("hermes:same-native-id@profile-")
    );
    let pool = w.reads();
    let reader = pool.reader().unwrap();
    let messages = reader.messages(&ids[0], false).unwrap();
    assert_eq!(messages.len(), 4);
    assert_eq!(messages[0].role, Role::User);
    assert_eq!(messages[0].prompt_kind, Some(PromptKind::Prose));
    assert_eq!(messages[0].text(), "Question Ω");
    assert_eq!(messages[1].role, Role::Assistant);
    assert_eq!(messages[1].model.as_deref(), Some("synthetic-model"));
    assert!(messages[1].blocks.iter().any(|block| matches!(block, Block::Thinking { text:Some(text), .. } if text == "native reasoning")));
    assert_eq!(messages[2].role, Role::System);
    assert_eq!(messages[2].prompt_kind, Some(PromptKind::Harness));
    assert!(messages[2].blocks.iter().any(|block| matches!(block, Block::ToolResult { outcome:ToolOutcome::Ok, output:Some(text), .. } if text == "exact successful output")));
    assert!(messages[3].blocks.iter().any(|block| matches!(block, Block::ToolResult { outcome:ToolOutcome::Error {reason:Some(ErrorReason::ExitCode(7))}, output:Some(text), .. } if text == "exact failure output")));
}

#[test]
fn two_profiles_with_one_session_id_stay_apart_after_provider_removal_and_rebuild() {
    // A Hermes session is named by its profile's name (docs/capture.md),
    // so the home and a profile under it holding the same native ID are two
    // sessions.
    let w = ClaudeHome::new();
    let first = w.home.join(".hermes/state.db");
    let second = w.home.join(".hermes/profiles/work/state.db");
    tool_database(&first, "same-native-id", "first profile text");
    tool_database(&second, "same-native-id", "second profile text");
    let before;
    {
        let (mut engine, _lock) = w.engine(64 << 20);
        assert!(engine.run_until_idle().unwrap().errors.is_empty());
        before = hermes_ids(&w);
        assert_eq!(before.len(), 2);
        assert_ne!(before[0], before[1]);
        let mut names: Vec<_> = before.iter().map(ToString::to_string).collect();
        names.sort();
        assert_eq!(
            names,
            [
                "hermes:same-native-id@profile-default",
                "hermes:same-native-id@profile-work"
            ]
        );
        let bodies = before
            .iter()
            .map(|id| w.reads().reader().unwrap().messages(id, false).unwrap()[0].text())
            .collect::<Vec<_>>();
        // Ids are sorted: the default profile (the home) comes before "work".
        assert_eq!(bodies, ["first profile text", "second profile text"]);
    }
    fs::remove_file(first).unwrap();
    fs::remove_file(second).unwrap();
    delete_index(&w.root);
    let (mut restored, _lock) = w.engine(64 << 20);
    let pass = restored.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    assert_eq!(hermes_ids(&w), before);
    for (id, body) in before
        .iter()
        .zip(["first profile text", "second profile text"])
    {
        let messages = w.reads().reader().unwrap().messages(id, false).unwrap();
        assert_eq!(messages.len(), 4);
        assert_eq!(messages[0].text(), body);
    }
}

#[test]
fn hermes_many_messages_in_records_keep_supplied_subagent_metadata() {
    let w = ClaudeHome::new();
    let path = w.home.join(".hermes/state.db");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut db = rusqlite::Connection::open(&path).unwrap();
    db.execute_batch("CREATE TABLE sessions(id TEXT PRIMARY KEY,source TEXT,title TEXT,model TEXT,cwd TEXT); INSERT INTO sessions VALUES('child','subagent','Supplied child title','supplied-model','/synthetic/work'); CREATE TABLE messages(id INTEGER PRIMARY KEY,session_id TEXT,role TEXT,content TEXT,active INTEGER,compacted INTEGER);").unwrap();
    let tx = db.transaction().unwrap();
    for n in 0..128 {
        tx.execute(
            "INSERT INTO messages VALUES(?1,'child','assistant',?2,0,0)",
            rusqlite::params![n, format!("stored body {n}")],
        )
        .unwrap();
    }
    tx.commit().unwrap();
    drop(db);
    let (mut e, _lock) = w.engine(64 << 20);
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    let pool = w.reads();
    let r = pool.reader().unwrap();
    let ids = hermes_ids(&w);
    assert_eq!(ids.len(), 1);
    let session = r.session(&ids[0]).unwrap().unwrap();
    assert_eq!(session.kind, polylogue_model::SessionKind::Subagent);
    assert_eq!(session.title.unwrap().text, "Supplied child title");
    assert_eq!(session.cwd, vec!["/synthetic/work"]);
    let messages = r.messages(&ids[0], false).unwrap();
    assert_eq!(messages.len(), 128);
    assert!(
        messages
            .iter()
            .all(|m| m.model.as_deref() == Some("supplied-model"))
    );
    assert_eq!(
        r.query(
            "SELECT count(*) AS n FROM message WHERE on_active_path=0",
            &[]
        )
        .unwrap()[0]["n"],
        128
    );
    let counts = r
        .query(
            "SELECT used+skipped+unreadable AS records FROM parse_state",
            &[],
        )
        .unwrap();
    println!("Hermes128 messages: counts={counts:?}");
    assert_eq!(counts[0]["records"], 130);
}

/// Hermes' conversation snapshots are captured as their own format, merge
/// with the profile database by unique identical content, keep the text
/// only a snapshot holds, and read the same after the sources are gone
/// (docs/capture.md, Hermes; carried over from #7570).
#[test]
fn hermes_snapshots_merge_with_the_profile_database_and_restore_from_the_record() {
    use serde_json::json;
    let w = ClaudeHome::new();
    let profile = w.home.join(".hermes/profiles/research");
    let snapshot = profile.join("sessions/session_sample.json");
    let saved = profile.join("sessions/saved/hermes_conversation_20260618.json");
    let request = profile.join("sessions/request_dump_sample.json");
    let usage = profile.join("observability/nemo-relay/usage.json");
    let messages = json!([
        {"role":"user","content":"distinct request","timestamp":100},
        {"role":"assistant","content":"distinct reply","timestamp":101},
        {"role":"user","content":"text held only by the snapshot","timestamp":102}
    ]);
    let bytes = serde_json::to_vec(
        &json!({"session_id":"sample","model":"sample-model","messages":messages}),
    )
    .unwrap();
    let saved_bytes = serde_json::to_vec(
        &json!({"session_id":"saved","model":"sample-model","messages":[
            {"role":"user","content":"independent saved prompt"}
        ]}),
    )
    .unwrap();
    for (path, data) in [
        (&snapshot, bytes.as_slice()),
        (&saved, saved_bytes.as_slice()),
        (
            &request,
            br#"{"request":{"model":"sample-model"}}"#.as_slice(),
        ),
        (&usage, br#"{"runs":3}"#.as_slice()),
    ] {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, data).unwrap();
    }
    let db = rusqlite::Connection::open(profile.join("state.db")).unwrap();
    db.execute_batch(
        "CREATE TABLE sessions(id TEXT PRIMARY KEY,source TEXT,model TEXT,started_at REAL,title TEXT);
         CREATE TABLE messages(id INTEGER PRIMARY KEY,session_id TEXT,role TEXT,content TEXT,timestamp REAL,
                               active INTEGER,compacted INTEGER);
         INSERT INTO sessions VALUES('sample','cli','sample-model',99,'Native title');
         INSERT INTO messages VALUES(1,'sample','user','distinct request',100,1,0),
                                    (2,'sample','assistant','distinct reply',101,1,0);",
    )
    .unwrap();
    drop(db);
    let mut before = None;
    for restoring in [false, true] {
        if restoring {
            fs::remove_dir_all(w.home.join(".hermes")).unwrap();
            delete_index(&w.root);
        }
        let (mut engine, _lock) = w.engine(64 << 20);
        engine.config.captures = !restoring;
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{:?}", pass.errors);
        let pool = w.reads();
        let reader = pool.reader().unwrap();
        let sample = SessionId::parse("hermes:sample@profile-research").unwrap();
        let rows = reader.messages(&sample, false).unwrap();
        assert_eq!(
            rows.iter().map(|m| m.text()).collect::<Vec<_>>(),
            [
                "distinct request",
                "distinct reply",
                "text held only by the snapshot"
            ]
        );
        let saved_id = SessionId::parse("hermes:saved@profile-research").unwrap();
        assert_eq!(
            reader.messages(&saved_id, false).unwrap()[0].text(),
            "independent saved prompt"
        );
        let marks = reader
            .query(
                "SELECT r.origin,m.duplicate_reason,m.on_active_path FROM message m
                 JOIN message_parse p ON p.pk=m.statement_pk
                 JOIN input_key r ON r.pk=p.input_pk JOIN session s ON s.pk=m.session_pk
                 WHERE s.id='hermes:sample@profile-research' ORDER BY m.id",
                &[],
            )
            .unwrap();
        assert_eq!(
            marks
                .iter()
                .filter(|row| row["duplicate_reason"].is_string())
                .count(),
            2
        );
        assert_eq!(
            marks
                .iter()
                .filter(|row| row["origin"] == "hermes-snapshot"
                    && row["duplicate_reason"].is_null()
                    && row["on_active_path"].is_null())
                .count(),
            1
        );
        let store = polylogue_store::paths::HomePaths::of(&w.root).blobs();
        for (path, expected, origin) in [
            (&snapshot, bytes.as_slice(), "hermes-snapshot"),
            (&saved, saved_bytes.as_slice(), "hermes-snapshot"),
            (
                &request,
                br#"{"request":{"model":"sample-model"}}"#.as_slice(),
                "tool-context",
            ),
            (&usage, br#"{"runs":3}"#.as_slice(), "tool-context"),
        ] {
            let captured = reader
                .known_input_at("test-machine", path.as_os_str().as_encoded_bytes())
                .unwrap()
                .unwrap();
            let recorded = reader
                .query(
                    "SELECT origin FROM inputs.input WHERE id=?1",
                    &[polylogue_store::SqlValue::Text(captured.input_id.clone())],
                )
                .unwrap();
            assert_eq!(recorded[0]["origin"], origin);
            assert_eq!(
                reader
                    .stored_range(&captured.input_id, 1, 0, expected.len() as u64, &store)
                    .unwrap(),
                expected
            );
        }
        if let Some(before) = before.take() {
            assert_eq!(rows, before);
        } else {
            before = Some(rows);
        }
    }
}

/// A Hermes session snapshot is a record of its own: with no `state.db`
/// beside it, the snapshot alone yields its session and messages
/// (docs/capture.md, "the snapshot is the record").
#[test]
fn a_hermes_snapshot_alone_yields_its_session() {
    let w = ClaudeHome::new();
    let sessions = w.home.join(".hermes/sessions");
    fs::create_dir_all(&sessions).unwrap();
    fs::write(
        sessions.join("session_alone.json"),
        br#"{"messages":[{"role":"user","content":"snapshot request"},{"role":"assistant","content":"snapshot reply"}],"session_id":"alone","session_start":"2026-01-02T03:04:05"}"#,
    )
    .unwrap();
    let (mut engine, _lock) = w.engine(64 << 20);
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    let sessions =
        w.read(|reader| reader.query("SELECT id FROM session WHERE id LIKE 'hermes:%alone%'", &[]));
    assert_eq!(sessions.len(), 1, "{sessions:?}");
    let id = polylogue_model::SessionId::parse(sessions[0]["id"].as_str().unwrap()).unwrap();
    let texts: Vec<String> = w
        .read(|reader| reader.messages(&id, false))
        .iter()
        .map(polylogue_model::Message::text)
        .collect();
    assert_eq!(texts, ["snapshot request", "snapshot reply"]);
}
