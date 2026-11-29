use super::claude_account_text::{import_report, messages, records};
use super::*;
use polylogue_model::bundle::Record;
use serde_json::json;
use std::collections::BTreeSet;

#[test]
fn grok_account_import_reads_turns_without_path_or_export_order_identity() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let archive = dir.path().join("archive");
    let config = dir.path().join("config");
    std::fs::create_dir_all(&home).unwrap();
    let env = crate::Fixture::new(archive.as_path(), home.as_path(), config.as_path());
    let _daemon = start_daemon(&env);
    let a = json!({"conversation":{"title":"Synthetic account A", "create_time":{"$date":{"$numberLong":"1712000000000"}}}, "responses":[
        {"response":{"sender":"human", "message":"# AGENTS.md\nExplain this synthetic document.", "create_time":{"$date":{"$numberLong":"1712000001000"}}}},
        {"response":{"sender":"assistant", "message":"answer A λ🙂", "create_time":1712000002}},
        {"response":{"sender":"assistant", "message":"answer A λ🙂", "create_time":1712000002}}
    ]});
    let mut b = a.clone();
    b["conversation"]["title"] = json!("Synthetic account B");
    b["responses"] = json!([a["responses"][0].clone(), {"response":{"sender":"assistant", "message":"answer B", "create_time":1712000002}}]);
    let first = json!({"conversations":[a.clone(), b.clone()]});
    let source = dir.path().join("prod-grok-backend.json");
    let original = serde_json::to_vec_pretty(&first).unwrap();
    std::fs::write(&source, &original).unwrap();
    let import = cli(&env, &["--json", "import", source.to_str().unwrap()]);
    let _ = import_report(&import);
    let query = cli(&env, &["--json", "origin:grok | sort by id"]);
    assert!(query.status.success(), "{query:?}");
    let rows = listing(json(&query))["rows"].as_array().unwrap().clone();
    assert_eq!(
        rows.len(),
        2,
        "same opening text and time do not identify one conversation"
    );
    let sessions: BTreeSet<String> = rows
        .iter()
        .map(|row| row["id"].as_str().unwrap().to_owned())
        .collect();
    let mut original_ids = BTreeSet::new();
    for row in &rows {
        let session = row["id"].as_str().unwrap();
        assert!(session.starts_with("grok:~"));
        let messages = messages(&env, session);
        assert_eq!(messages[0]["role"], "user");
        assert_eq!(messages[0]["prompt_kind"], "prose");
        assert_eq!(
            messages[0]["blocks"][0]["text"],
            "# AGENTS.md\nExplain this synthetic document."
        );
        assert_eq!(messages[0]["at"], "2024-04-01T19:33:21Z");
        assert_eq!(messages[1]["role"], "assistant");
        assert!(messages[1].get("model").is_none());
        if row["title"] == "Synthetic account A" {
            assert_eq!(messages.len(), 3);
            assert_eq!(messages[1]["blocks"][0]["text"], "answer A λ🙂");
            assert_eq!(messages[1]["blocks"], messages[2]["blocks"]);
            assert_ne!(messages[1]["id"], messages[2]["id"]);
        } else {
            assert_eq!(messages.len(), 2);
        }
        original_ids.extend(
            messages
                .iter()
                .map(|message| message["id"].as_str().unwrap().to_owned()),
        );
    }
    let mut reordered = first.clone();
    reordered["conversations"].as_array_mut().unwrap().reverse();
    for conversation in reordered["conversations"].as_array_mut().unwrap() {
        conversation["conversation"]["create_time"] = json!("2024-04-01T21:33:20+02:00");
        conversation["responses"].as_array_mut().unwrap().reverse();
        for entry in conversation["responses"].as_array_mut().unwrap() {
            *entry = entry["response"].take();
        }
    }
    let renamed = dir.path().join("another-location/prod-grok-backend.json");
    std::fs::create_dir_all(renamed.parent().unwrap()).unwrap();
    std::fs::write(&renamed, serde_json::to_vec(&reordered).unwrap()).unwrap();
    let import = cli(&env, &["--json", "import", renamed.to_str().unwrap()]);
    let _ = import_report(&import);
    let query = cli(&env, &["--json", "origin:grok | sort by id"]);
    let rows = listing(json(&query))["rows"].as_array().unwrap().clone();
    assert_eq!(
        rows.iter()
            .map(|row| row["id"].as_str().unwrap().to_owned())
            .collect::<BTreeSet<_>>(),
        sessions
    );
    let messages = cli(&env, &["--json", "messages where origin:grok"]);
    assert!(messages.status.success(), "{messages:?}");
    let messages = listing(json(&messages));
    assert_eq!(messages["count"], 5);
    assert_eq!(
        messages["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row["id"].as_str().unwrap().to_owned())
            .collect::<BTreeSet<_>>(),
        original_ids
    );
    assert_eq!(std::fs::read(&source).unwrap(), original);

    let mut changed = a;
    changed["responses"]
        .as_array_mut()
        .unwrap()
        .push(json!({"response":{"sender":"assistant", "message":"new appended evidence"}}));
    let appended = dir.path().join("appended/prod-grok-backend.json");
    std::fs::create_dir_all(appended.parent().unwrap()).unwrap();
    std::fs::write(
        &appended,
        serde_json::to_vec(&json!({"conversations":[changed]})).unwrap(),
    )
    .unwrap();
    let imported = cli(&env, &["--json", "import", appended.to_str().unwrap()]);
    let _ = import_report(&imported);
    let query = cli(&env, &["--json", "origin:grok"]);
    assert_eq!(
        listing(json(&query))["count"],
        3,
        "append continuity without IDs is not guessed"
    );
}

#[test]
fn grok_native_ids_blank_content_and_unknown_shapes_are_visible() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let archive = dir.path().join("archive");
    let config = dir.path().join("config");
    std::fs::create_dir_all(&home).unwrap();
    let env = crate::Fixture::new(archive.as_path(), home.as_path(), config.as_path());
    let _daemon = start_daemon(&env);
    let value = json!({"conversations":[{"conversation":{"conversationId":"native-account", "title":"", "model":"not-inherited"}, "responses":[
        {"sender":"human", "responseId":"native-user", "message":"", "create_time":null},
        {"sender":"assistant", "responseId":"native-answer", "parentResponseId":"native-user", "message":"native supplied λ🙂\nanswer", "model":"supplied-model", "createTime":{"$date":{"$numberLong":"1712000000123"}}},
        {"sender":"assistant", "responseId":"native-no-model", "message":"no inherited model"},
            {"sender":"assistant", "responseId":"native-empty-model", "message":"explicit empty model", "model":"", "create_time":0},
        {"sender":"unrecognized", "message":"unknown authorship"}, {"sender":"human", "message":null}, null
    ]}]});
    let source = dir.path().join("grok-native/prod-grok-backend.json");
    std::fs::create_dir_all(source.parent().unwrap()).unwrap();
    std::fs::write(&source, serde_json::to_vec(&value).unwrap()).unwrap();
    let imported = cli(&env, &["--json", "import", source.to_str().unwrap()]);
    assert_eq!(imported.status.code(), Some(5), "{imported:?}");
    let report = json(&imported);
    assert_eq!(report["imported"], json!([source]));
    assert_eq!(report["packages"][0]["sessions"], 1);
    assert_eq!(report["refused"], json!([]));
    assert_eq!(report["pass"]["errors"], json!([]));
    assert_eq!(
        report["readable"],
        json!({"when":"incomplete", "pending":[], "failed":[]})
    );
    assert_eq!(
        report["record_outcomes"],
        json!([{
            "path": source,
            "used": 6,
            "skipped": 1,
            "unreadable": 2,
            "skipped_reasons": {"response: unrecognized Grok sender; authorship was not assigned": 1},
            "unreadable_reasons": {
                "response: Grok message is not a supplied string": 1,
                "response: Grok response is not an object": 1,
            },
        }])
    );
    let messages = messages(&env, "grok:native-account");
    assert_eq!(messages.len(), 4);
    assert_eq!(messages[0]["id"], "grok:native-user");
    assert_eq!(messages[0]["blocks"][0]["text"], "");
    assert!(messages[0].get("at").is_none());
    assert_eq!(messages[1]["at"], "2024-04-01T19:33:20.123Z");
    assert_eq!(messages[1]["parent"], "grok:native-user");
    assert_eq!(messages[1]["model"], "supplied-model");
    assert!(messages[2].get("model").is_none());
    assert!(messages[2].get("at").is_none());
    assert_eq!(messages[3]["model"], "");
    assert_eq!(messages[3]["at"], "1970-01-01T00:00:00Z");
    let diagnostics: Vec<_> = records(&env, "grok:native-account")
        .into_iter()
        .filter_map(|record| match record {
            Record::Event(record) if record.event.kind == "grok_import_diagnostic" => {
                Some(record.event.data["warnings"].clone())
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        diagnostics,
        [json!([
            "a response is not an object; original bytes stay in the stored input",
            "missing, null or structured message is not read as text; original bytes stay in the stored input",
            "unrecognized response sender; original bytes stay in the stored input",
        ])]
    );
}

#[test]
fn grok_metadata_before_the_shared_recognition_prefix_requires_the_standard_filename() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let archive = dir.path().join("archive");
    let config = dir.path().join("config");
    std::fs::create_dir_all(&home).unwrap();
    let env = crate::Fixture::new(archive.as_path(), home.as_path(), config.as_path());
    let _daemon = start_daemon(&env);
    // Read whole, an export whose first conversation has responses is
    // recognized under any name; this one's first has none, so only the
    // export's own name declares it.
    let conversations = json!([{"conversation":{"id":"no-responses"}},
        {"conversation":{"id":"metadata-prefix"}, "responses":[
        {"responseId":"prefix-turn", "sender":"human", "message":"synthetic prefix turn"}
    ]}]);
    let bytes = format!(
        "{{\"account_metadata\":\"{}\",\"conversations\":{conversations}}}",
        "synthetic ".repeat(12)
    );
    let renamed = dir.path().join("renamed-metadata-first.json");
    std::fs::write(&renamed, &bytes).unwrap();
    let unsupported = cli(&env, &["--json", "import", renamed.to_str().unwrap()]);
    assert_eq!(unsupported.status.code(), Some(2), "{unsupported:?}");
    let answer: command_surface::Answer<serde_json::Value> =
        serde_json::from_slice(&unsupported.stdout).unwrap();
    let failure = answer.failure().unwrap();
    assert_eq!(failure.kind, command_surface::FailureKind::BadValue);
    assert_eq!(
        failure.message,
        format!(
            "no files were stored\nrefused {}: no declared structure matched",
            renamed.display()
        )
    );
    let standard = dir.path().join("prod-grok-backend.json");
    std::fs::write(&standard, &bytes).unwrap();
    let imported = cli(&env, &["--json", "import", standard.to_str().unwrap()]);
    let report = import_report(&imported);
    assert_eq!(report.imported.len(), 1);
    assert!(report.already_stored.is_empty());
    assert_eq!(report.members[0].origin.as_deref(), Some("grok"));
    let read = messages(&env, "grok:metadata-prefix");
    assert_eq!(read[0]["blocks"][0]["text"], "synthetic prefix turn");
    drop(_daemon);
    std::fs::remove_file(renamed).unwrap();
    std::fs::remove_file(standard).unwrap();
    polylogue_testkit::delete_index(&archive);
    let _daemon = start_daemon(&env);
    wait_status(&env, |status| status["store"]["messages"] == 1);
    let rebuilt = messages(&env, "grok:metadata-prefix");
    assert_eq!(rebuilt[0]["blocks"][0]["text"], "synthetic prefix turn");
}
