use super::*;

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
            let chain = reader
                .latest_chain(&captured.input_id)
                .unwrap()
                .unwrap()
                .chain;
            assert_eq!(
                reader
                    .stored_range(&captured.input_id, chain, 0, expected.len() as u64, &store)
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

#[test]
fn integer_session_keys_keep_ownership_after_the_database_is_gone() {
    let w = ClaudeHome::new();
    let path = w.home.join(".hermes/state.db");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    rusqlite::Connection::open(&path).unwrap().execute_batch(
        "CREATE TABLE sessions(id INTEGER PRIMARY KEY, source TEXT, parent_session_id INTEGER, started_at REAL);
         CREATE TABLE messages(id INTEGER PRIMARY KEY, session_id INTEGER, role TEXT, content TEXT, timestamp REAL, active INTEGER);
         INSERT INTO sessions VALUES (9007199254740993,'cli',NULL,1),(0,'tool',9007199254740993,2);
         INSERT INTO messages VALUES (1,9007199254740993,'user','Main',1,1),(2,0,'user','Task',2,1);"
    ).unwrap();
    let check = || {
        let ids = hermes_ids(&w);
        assert_eq!(ids.len(), 2);
        for (id, text) in [
            ("hermes:0@profile-default", "Task"),
            ("hermes:9007199254740993@profile-default", "Main"),
        ] {
            let session = SessionId::parse(id).unwrap();
            let rows = w.read(|reader| reader.messages(&session, false));
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0].text(), text);
        }
    };
    {
        let (mut engine, _lock) = w.engine(64 << 20);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{pass:?}");
        check();
    }
    fs::remove_file(path).unwrap();
    delete_index(&w.root);
    let (mut restored, _lock) = w.engine(64 << 20);
    let pass = restored.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    check();
}
