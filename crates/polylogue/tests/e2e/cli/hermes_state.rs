use super::claude_account_text::{messages, reading, records};
use super::*;
use polylogue_model::bundle::Record;
use serde_json::{Value, json};

fn serve_recorded_state(env: &crate::Fixture) -> (Daemon, Value) {
    let daemon = serving(command(env), &["--no-sources"]);
    let status = wait_caught_up(env);
    (daemon, status)
}

// The fixture changes the provider database only between snapshots. A
// watching daemon can start another SQLite capture during the CLI assertions.
fn capture_state(env: &crate::Fixture) -> (Daemon, Value) {
    let captured = cli(env, &["daemon", "--until-idle"]);
    assert!(captured.status.success(), "{captured:?}");
    serve_recorded_state(env)
}

#[test]
fn hermes_query_read_export_keep_compression_parents() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let state_db = home.join(".hermes/state.db");
    std::fs::create_dir_all(state_db.parent().unwrap()).unwrap();
    let db = rusqlite::Connection::open(&state_db).unwrap();
    db.execute_batch("CREATE TABLE sessions(id TEXT PRIMARY KEY,source TEXT,model TEXT,parent_session_id TEXT,end_reason TEXT,started_at REAL,title TEXT);
        INSERT INTO sessions VALUES('parent','cli','supplied-model',NULL,'compression',0,'Native parent');
        INSERT INTO sessions VALUES('child','cli','supplied-model','parent',NULL,1,'Native child');
        CREATE TABLE messages(id INTEGER PRIMARY KEY,session_id TEXT,role TEXT,content TEXT,reasoning_content TEXT,tool_calls TEXT,tool_call_id TEXT,timestamp REAL,active INTEGER,compacted INTEGER);
        INSERT INTO messages VALUES(1,'parent','user','stored ancestor Ω',NULL,NULL,NULL,0,0,1);").unwrap();
    let calls = json!([{"id":"native-call","function":{"name":"terminal","arguments":"{\"command\":\"printf synthetic\",\"custom\":7}"}}]).to_string();
    db.execute("INSERT INTO messages VALUES(2,'child','assistant','native reply λ🙂','native reasoning',?1,NULL,1,1,0)", [&calls]).unwrap();
    let result = json!({"output":"exact native output","exit_code":7,"custom":{"supplied":false}});
    db.execute(
        "INSERT INTO messages VALUES(3,'child','tool',?1,NULL,NULL,'native-call',2,1,0)",
        [result.to_string()],
    )
    .unwrap();
    drop(db);
    let archive = dir.path().join("archive");
    let config = dir.path().join("config");
    let env = crate::Fixture::new(archive.as_path(), home.as_path(), config.as_path());
    let _daemon = start_daemon(&env);
    wait_status(&env, |status| {
        status["store"]["messages"].as_u64() == Some(3)
    });
    let query = cli(
        &env,
        &[
            "--json",
            "sessions where physical:true origin:hermes | sort by id",
        ],
    );
    assert!(query.status.success(), "{query:?}");
    let query = listing(json(&query));
    assert_eq!(query["count"], 2);
    let child = query["rows"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["title"] == "Native child")
        .unwrap()["id"]
        .as_str()
        .unwrap();
    assert!(child.starts_with("hermes:child@profile-"));
    let child_messages = messages(&env, child);
    assert_eq!(child_messages.len(), 3);
    let without_prefix = dir.path().join("without-prefix");
    std::fs::create_dir(&without_prefix).unwrap();
    let hidden = cli(
        &env,
        &[
            &format!("session:{child}"),
            "read",
            "--format",
            "jsonl",
            "--hide",
            "inherited",
            "--to",
            without_prefix.to_str().unwrap(),
        ],
    );
    assert!(hidden.status.success(), "{hidden:?}");
    let hidden_messages: Vec<_> = std::fs::read_to_string(without_prefix.join("records.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<Record>(line).unwrap())
        .filter_map(|record| match record {
            Record::Message(record) => Some(record.message),
            _ => None,
        })
        .collect();
    assert_eq!(hidden_messages.len(), 2);
    assert!(
        hidden_messages
            .iter()
            .all(|message| message.session.to_string() == child)
    );
    assert!(
        child_messages
            .iter()
            .any(|message| message["blocks"][0]["text"] == "stored ancestor Ω")
    );
    let messages: Vec<_> = child_messages
        .iter()
        .filter(|m| m["session"] == child)
        .collect();
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0]["role"], "assistant");
    assert_eq!(messages[0]["model"], "supplied-model");
    assert_eq!(messages[0]["at"], "1970-01-01T00:00:01Z");
    assert_eq!(messages[0]["blocks"][0]["text"], "native reasoning");
    let call = messages[0]["blocks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|block| block["type"] == "tool_call")
        .unwrap();
    assert_eq!(
        call["input"],
        json!({"command":"printf synthetic","custom":7})
    );
    assert_eq!(call["call_id"], "native-call");
    assert_eq!(messages[1]["role"], "system");
    assert_eq!(messages[1]["prompt_kind"], "harness");
    assert_eq!(messages[1]["blocks"][0]["data"], result);
    let inherited = reading(&env, child, &["--show", "inherited"]);
    // The recorded continuation point includes the stored parent even
    // though the child file did not copy it.
    let own = reading(&env, child, &[]);
    for (page, expected) in [
        (&inherited, polylogue_model::read::ValueState::known(true)),
        (&own, polylogue_model::read::ValueState::NotApplicable),
    ] {
        match &page.document.items[0].kind {
            polylogue_model::read::ItemKind::Card { card } => match card.as_ref() {
                polylogue_model::read::Card::Session {
                    lineage_complete, ..
                } => {
                    assert_eq!(*lineage_complete, expected);
                }
                other => panic!("first item is a session card, not {other:?}"),
            },
            other => panic!("first item is a card, not {other:?}"),
        }
    }
    let has_ancestor = |page: &polylogue_model::read::ReadPage| {
        page.document.items.iter().any(|item| {
            matches!(
                &item.kind, polylogue_model::read::ItemKind::Text { text }
                    if text == "stored ancestor Ω"
            )
        })
    };
    assert!(has_ancestor(&inherited));
    assert!(!has_ancestor(&own));
    let exported = records(&env, child);
    let mut exported_messages: Vec<_> = exported
        .iter()
        .filter_map(|record| match record {
            Record::Message(record) => Some(record),
            _ => None,
        })
        .collect();
    assert_eq!(exported_messages.len(), 3);
    exported_messages.retain(|record| record.message.session.to_string() == child);
    exported_messages.sort_by_key(|record| record.order);
    assert_eq!(exported_messages.len(), 2);
    let links: Vec<_> = exported
        .iter()
        .filter_map(|record| match record {
            Record::Link(record) => Some(&record.link),
            _ => None,
        })
        .collect();
    assert_eq!(links.len(), 1);
    let link = links[0];
    assert_eq!(link.kind, polylogue_model::LinkKind::Continuation);
    assert!(link.parent.native().as_str().starts_with("parent@profile-"));
    assert!(
        link.branch_point
            .as_ref()
            .unwrap()
            .native()
            .as_str()
            .starts_with("parent@profile-")
    );
    let parent = super::claude_account_text::messages(&env, &link.parent.to_string());
    assert_eq!(parent[0]["blocks"][0]["text"], "stored ancestor Ω");
    assert_eq!(
        parent[0]["id"],
        link.branch_point.as_ref().unwrap().to_string()
    );
    assert!(matches!(
        &exported_messages[1].message.blocks[0],
        polylogue_model::Block::ToolResult {
            outcome: polylogue_model::ToolOutcome::Error {
                reason: Some(polylogue_model::ErrorReason::ExitCode(7))
            },
            ..
        }
    ));
}

#[test]
fn empty_active_path_differs_from_missing_flags() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let state_db = home.join(".hermes/state.db");
    std::fs::create_dir_all(state_db.parent().unwrap()).unwrap();
    let db = rusqlite::Connection::open(&state_db).unwrap();
    db.execute_batch("CREATE TABLE sessions(id TEXT PRIMARY KEY,source TEXT,title TEXT);
        INSERT INTO sessions VALUES('empty','cli','All inactive'),('mixed','cli','Mixed activity'),('unknown','cli','Unknown activity');
        CREATE TABLE messages(id INTEGER PRIMARY KEY,session_id TEXT,role TEXT,content TEXT,active INTEGER,compacted INTEGER);
        INSERT INTO messages VALUES
          (1,'empty','user','inactive first',0,0),(2,'empty','assistant','inactive second',0,0),
          (3,'mixed','user','abandoned first',0,0),(4,'mixed','assistant','active reply',1,0),(5,'mixed','user','abandoned last',0,0),
          (6,'unknown','user','unknown first',NULL,NULL),(7,'unknown','assistant','unknown second',NULL,NULL);").unwrap();
    drop(db);
    let archive = dir.path().join("archive");
    let config = dir.path().join("config");
    let env = crate::Fixture::new(archive.as_path(), home.as_path(), config.as_path());
    let (daemon, status) = capture_state(&env);
    // Seven messages are stored; the total counts those on a session's
    // active path or with an unknown one: 0 + 1 + 2.
    assert_eq!(status["store"]["messages"], 3);
    let listed = cli(&env, &["--json", "sessions where origin:hermes"]);
    assert!(listed.status.success(), "{listed:?}");
    let listed = listing(json(&listed));
    let mut states = Vec::new();
    for (title, stored, active) in [
        ("All inactive", 2, 0),
        ("Mixed activity", 3, 1),
        ("Unknown activity", 2, 2),
    ] {
        let sid = listed["rows"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["title"] == title)
            .unwrap()["id"]
            .as_str()
            .unwrap();
        assert_eq!(stored_messages(&env, sid), stored, "{title}: stored");
        // The default export leaves out abandoned branches: a session whose
        // messages are all inactive exports none.
        assert_eq!(messages(&env, sid).len(), active, "{title}: default export");
        let query = format!("messages where session.title:\"{title}\"");
        let visible = cli(&env, &["--json", &query]);
        assert_eq!(
            query_rows(&visible)["count"],
            active,
            "{title}: default active-path query"
        );
        let all = format!("messages where session:{sid} active:*");
        let all = cli(&env, &["--json", &all]);
        assert!(all.status.success(), "{all:?}");
        assert_eq!(listing(json(&all))["count"], stored);
        let markers = cli(
            &env,
            &[
                "--json",
                &format!("events where session:{sid} kind:active_path_empty"),
            ],
        );
        assert_eq!(
            query_rows(&markers)["count"],
            u64::from(title == "All inactive")
        );
        let export = records(&env, sid);
        let events: Vec<_> = export
            .iter()
            .filter_map(|record| match record {
                Record::Event(record) => Some(&record.event),
                _ => None,
            })
            .collect();
        let message_states: Vec<_> = events
            .iter()
            .filter(|event| event.kind == "hermes_message_state")
            .collect();
        assert_eq!(message_states.len(), stored);
        for event in message_states {
            if title == "All inactive" {
                assert_eq!(
                    serde_json::to_value(&event.data).unwrap(),
                    json!({"active":0,"compacted":0})
                );
            }
            if title == "Unknown activity" {
                assert_eq!(
                    serde_json::to_value(&event.data).unwrap(),
                    json!({"active":null,"compacted":null})
                );
            }
        }
        if title == "All inactive" {
            let marker = events
                .iter()
                .find(|e| e.kind == "active_path_empty")
                .unwrap();
            assert!(marker.after.is_none());
        }
        states.push((sid.to_owned(), listing(json(&all)), active));
    }
    let unknown = states
        .iter()
        .find(|(id, _, _)| id.starts_with("hermes:unknown@profile-"))
        .unwrap()
        .0
        .clone();
    let pool = polylogue_store::ReadPool::open(&polylogue_store::Archive::at(&archive)).unwrap();
    assert!(pool.reader().unwrap().query("SELECT m.on_active_path FROM message m JOIN session s ON s.pk=m.session_pk WHERE s.id=?1",&[polylogue_store::SqlValue::Text(unknown)]).unwrap().iter().all(|r|r["on_active_path"].is_null()));
    drop(pool);
    drop(daemon);
    let empty = states
        .iter()
        .find(|(id, _, _)| id.starts_with("hermes:empty@profile-"))
        .unwrap()
        .0
        .clone();
    // An unknown flag leaves the session's path unknown: `active` is
    // three-valued, so those messages answer `active:unknown`.
    for (flag, condition, expected) in [
        (Some(1), "active:true", 1),
        (Some(0), "active:true", 0),
        (None, "active:unknown", 2),
        (Some(0), "active:unknown", 0),
    ] {
        let db = rusqlite::Connection::open(&state_db).unwrap();
        db.execute("UPDATE messages SET active=?1 WHERE id=2", [flag])
            .unwrap();
        drop(db);
        let (daemon, _) = capture_state(&env);
        let out = cli(
            &env,
            &[
                "--json",
                &format!("messages where session:{empty} {condition}"),
            ],
        );
        assert_eq!(query_rows(&out)["count"], expected, "{condition}");
        assert_eq!(stored_messages(&env, &empty), 2);
        drop(daemon);
    }
    std::fs::remove_file(&state_db).unwrap();
    polylogue_testkit::delete_index(&archive);
    let (_rebuilt, status) = serve_recorded_state(&env);
    // The last flag written left `empty` wholly inactive: 0 + 1 + 2 counted.
    assert_eq!(status["store"]["messages"], 3);
    for (sid, expected, active) in states {
        let query = format!("messages where session:{sid} active:*");
        let out = cli(&env, &["--json", &query]);
        assert!(out.status.success(), "{out:?}");
        let out = listing(json(&out));
        assert_eq!(out["rows"], expected["rows"]);
        assert_eq!(out["columns"], expected["columns"]);
        assert_eq!(out["count"], expected["count"]);
        // `active` is three-valued: a session whose path is unknown has no
        // message on or off it, and `active:unknown` names them.
        let (on_path, unknown_path) = if sid.starts_with("hermes:unknown@") {
            (0, active)
        } else {
            (active, 0)
        };
        for (condition, expected) in [("active:true", on_path), ("active:unknown", unknown_path)] {
            let visible = cli(
                &env,
                &[
                    "--json",
                    &format!("messages where session:{sid} {condition}"),
                ],
            );
            assert_eq!(query_rows(&visible)["count"], expected, "{sid} {condition}");
        }
    }
}

/// How many messages a session stores, abandoned branches included: its
/// export with `--show branches` (the default export leaves them out).
fn stored_messages(env: &crate::Fixture, reference: &str) -> usize {
    let directory = tempfile::tempdir().unwrap();
    let target = super::claude_account_text::target(reference);
    let out = cli(
        env,
        &[
            "--json",
            &target,
            "read",
            "--format",
            "jsonl",
            "--show",
            "branches",
            "--to",
            directory.path().to_str().unwrap(),
        ],
    );
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    std::fs::read_to_string(directory.path().join("records.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<Record>(line).unwrap())
        .filter(|record| matches!(record, Record::Message(_)))
        .count()
}
