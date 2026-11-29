//! Inputs whose origin reads them as exports (a Gemini CLI session, a Hermes
//! profile's runtime records), found by the daemon's pass while the pool
//! reads other inputs, are read item by item, never range by range.
use super::*;
use polylogue_model::SessionId;
use serde_json::json;

/// A Gemini CLI session holding `turns` question and answer pairs, as the
/// CLI rewrites it after each turn.
fn gemini_turns(turns: usize) -> Vec<u8> {
    let messages: Vec<_> = (1..=turns)
        .flat_map(|k| {
            [
                json!({"id": format!("u{k}"), "timestamp": "2026-08-01T10:00:01.000Z",
                       "type": "user", "content": format!("question {k}")}),
                json!({"id": format!("g{k}"), "timestamp": "2026-08-01T10:00:02.000Z",
                       "type": "gemini", "content": format!("answer {k}")}),
            ]
        })
        .collect();
    serde_json::to_vec(&json!({
        "sessionId": "routed", "projectHash": "synthetic-project",
        "startTime": "2026-08-01T10:00:00.000Z", "lastUpdated": "2026-08-01T10:00:02.000Z",
        "kind": "chat", "messages": messages
    }))
    .unwrap()
}

fn atof_mark(n: u32) -> String {
    format!(
        "{}\n",
        json!({"atof_version": "0.1", "kind": "mark", "category": "agent",
               "uuid": format!("00000000-0000-4000-8000-00000000000{n}"),
               "timestamp": "2026-01-02T03:04:05Z", "name": format!("synthetic.mark.{n}"),
               "metadata": {"session_id": "run-alpha"}, "data": {"n": n}})
    )
}

fn append(path: &Path, text: &str) {
    use std::io::Write;
    std::fs::OpenOptions::new()
        .append(true)
        .open(path)
        .unwrap()
        .write_all(text.as_bytes())
        .unwrap();
}

/// The changes the archive recorded for the input at `path`, in order.
fn revisions(engine: &Engine, path: &Path) -> Vec<String> {
    let reader = engine.reads.reader().unwrap();
    let known = reader
        .known_input_at("test-machine", path.as_os_str().as_encoded_bytes())
        .unwrap()
        .unwrap();
    reader
        .query(
            "SELECT produced FROM a.revision WHERE input=?1 ORDER BY number",
            &[polylogue_store::SqlValue::Text(known.input_id)],
        )
        .unwrap()
        .iter()
        .map(|row| row["produced"].as_str().unwrap().to_owned())
        .collect()
}

fn expected_texts(n: usize) -> Vec<String> {
    (1..=n)
        .flat_map(|k| [format!("question {k}"), format!("answer {k}")])
        .collect()
}

fn expected_marks(n: u32) -> Vec<String> {
    (1..=n).map(|k| format!("synthetic.mark.{k}")).collect()
}

#[test]
fn hermes_snapshots_merge_with_the_profile_database_and_restore_from_the_record() {
    let home = ClaudeHome::new();
    let profile = home.home.join(".hermes/profiles/research");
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
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, data).unwrap();
    }
    let database = profile.join("state.db");
    let db = rusqlite::Connection::open(&database).unwrap();
    db.execute_batch(
        "CREATE TABLE sessions(id TEXT PRIMARY KEY,source TEXT,model TEXT,started_at REAL,title TEXT);
         CREATE TABLE messages(id INTEGER PRIMARY KEY,session_id TEXT,role TEXT,content TEXT,timestamp REAL,
                               active INTEGER,compacted INTEGER);
         INSERT INTO sessions VALUES('sample','cli','sample-model',99,'Native title');
         INSERT INTO messages VALUES(1,'sample','user','distinct request',100,1,0),
                                    (2,'sample','assistant','distinct reply',101,1,0);",
    ).unwrap();
    drop(db);
    let mut before = None;
    for restoring in [false, true] {
        if restoring {
            std::fs::remove_dir_all(home.home.join(".hermes")).unwrap();
            polylogue_testkit::delete_index(&home.root);
        }
        let (mut engine, _lock) = open_engine(&home);
        engine.config.reads_sources = !restoring;
        let pass = engine.run_pass().unwrap();
        assert!(pass.errors.is_empty(), "{:?}", pass.errors);
        let reader = engine.reads.reader().unwrap();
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
             JOIN input_ref r ON r.pk=m.input_pk JOIN session s ON s.pk=m.session_pk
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
                    "SELECT origin FROM a.input WHERE id=?1",
                    &[polylogue_store::SqlValue::Text(captured.input_id.clone())],
                )
                .unwrap();
            assert_eq!(recorded[0]["origin"], origin);
            assert_eq!(
                reader
                    .stored_range(
                        &captured.input_id,
                        1,
                        0,
                        expected.len() as u64,
                        &engine.blobs
                    )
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
fn gemini_cli_and_hermes_files_are_read_and_so_are_their_changes_found_during_a_pool_run() {
    let home = ClaudeHome::new();
    let (mut engine, _lock) = crate::import::tests::engine(&home, 64 << 10);
    engine.config.workers = 1;
    // Read watcher changes while the pool works on the Claude Code file.
    engine.config.live_every = Duration::ZERO;
    let filler = "synthetic filler ".repeat(200);
    let claude_lines = |from: u32, to: u32| {
        (from..to)
            .map(|n| claude_user(&format!("u{n}"), "big", &format!("{n} {filler}")))
            .collect::<String>()
    };
    home.append("big.jsonl", &claude_lines(0, 20));
    let gemini = home
        .home
        .join(".gemini/tmp/h/chats/session-2026-08-01.json");
    std::fs::create_dir_all(gemini.parent().unwrap()).unwrap();
    std::fs::write(&gemini, gemini_turns(1)).unwrap();
    let atof = home
        .home
        .join(".hermes/profiles/research/observability/nemo-relay/atof/events.jsonl");
    std::fs::create_dir_all(atof.parent().unwrap()).unwrap();
    std::fs::write(&atof, atof_mark(1) + &atof_mark(2)).unwrap();

    let session = SessionId::parse("gemini-cli:routed").unwrap();
    let texts = |engine: &Engine| -> Vec<String> {
        engine
            .reads
            .reader()
            .unwrap()
            .messages(&session, false)
            .unwrap()
            .iter()
            .map(polylogue_model::Message::text)
            .collect()
    };
    let marks = |engine: &Engine| -> Vec<String> {
        engine
            .reads
            .reader()
            .unwrap()
            .query(
                "SELECT json_extract((SELECT pl_text_at(g.body,e.content_start+e.content_length,e.data_length) FROM content_group g WHERE g.id=e.content_group),'$.name') AS name FROM event e \
                 WHERE kind='hermes_observer_mark' ORDER BY source_start",
                &[],
            )
            .unwrap()
            .iter()
            .map(|row| row["name"].as_str().unwrap().to_owned())
            .collect()
    };
    let unfinished = |engine: &Engine| {
        engine
            .reads
            .reader()
            .unwrap()
            .query(
                "SELECT count(*) AS n FROM parse_state WHERE NOT (state='parsed' AND waiting=0)",
                &[],
            )
            .unwrap()[0]["n"]
            .as_i64()
            .unwrap()
    };

    let first = engine.run_pass().unwrap();
    assert!(first.errors.is_empty(), "{:?}", first.errors);
    assert_eq!(texts(&engine), expected_texts(1));
    assert_eq!(marks(&engine), expected_marks(2));

    // The CLI rewrites its session with a new turn and Hermes appends a
    // record while the pool reads the Claude Code file's append: the pool
    // finds both changes itself.
    engine.watcher =
        Some(watch::Roots::new(&engine.config, crossbeam_channel::unbounded().0).unwrap());
    home.append("big.jsonl", &claude_lines(20, 40));
    std::fs::write(&gemini, gemini_turns(2)).unwrap();
    append(&atof, &atof_mark(3));
    let watcher = engine.watcher.as_ref().unwrap();
    let expiry = Instant::now() + Duration::from_secs(10);
    while !watcher.saw(&gemini) || !watcher.saw(&atof) {
        assert!(Instant::now() < expiry, "both changes reach the watcher");
        std::thread::yield_now();
    }
    let claude = home.file("big.jsonl");
    let facts = FileFacts::of(&std::fs::metadata(&claude).unwrap());
    let claude_plan = engine
        .plan(&claude, facts, &mut crate::FileCaptureWork::default())
        .unwrap()
        .unwrap();
    let mut live = Pass::default();
    engine
        .execute_pool(vec![claude_plan], Vec::new(), &[], &mut live)
        .unwrap();
    assert!(live.errors.is_empty(), "{:?}", live.errors);
    assert_eq!(texts(&engine), expected_texts(2));
    assert_eq!(marks(&engine), expected_marks(3));
    assert_eq!(unfinished(&engine), 0);

    // The same changes planned by a pass are read by its own plans, while
    // the pool reads the Claude Code file first.
    home.append("big.jsonl", &claude_lines(40, 60));
    std::fs::write(&gemini, gemini_turns(3)).unwrap();
    append(&atof, &atof_mark(4));
    let third = engine.run_pass().unwrap();
    assert!(third.errors.is_empty(), "{:?}", third.errors);
    assert_eq!(texts(&engine), expected_texts(3));
    assert_eq!(marks(&engine), expected_marks(4));
    assert_eq!(unfinished(&engine), 0);
    // Each change is stored once, by the plan that reads it.
    assert_eq!(
        revisions(&engine, &gemini),
        ["first", "rewritten", "rewritten"]
    );
    assert_eq!(revisions(&engine, &atof), ["first", "appended", "appended"]);
    assert_eq!(engine.run_pass().unwrap().inputs_changed, 0);
}
