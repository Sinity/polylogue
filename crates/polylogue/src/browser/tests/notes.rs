use super::*;
use crate::daemon::server;

/// Every current note annotation.
fn notes(host: &BrowserHost) -> Vec<Value> {
    let data = call(
        host,
        "rows",
        json!({"selection":"annotations where kind:note"}),
    )
    .unwrap();
    assert_eq!(data["kind"], "listing");
    data["reply"]["rows"].as_array().unwrap().clone()
}

fn selection() -> Value {
    json!({
        "request_id":"019c6e27-e55b-73d1-87d8-4e01f1f75043",
        "body":"My own reading of the passage",
        "quote":"Exact  provider\npassage",
        "source": {"provider":"chatgpt","conversation_id":"selection-session","message_id":"t1",
            "page_url":"https://chatgpt.com/c/selection-session","selected_at":"2026-10-24T00:00:00Z"}
    })
}

#[test]
fn selected_passage_notes_survive_restart_and_identical_retries() {
    let dir = tempfile::tempdir().unwrap();
    let config = crate::test_daemon::empty_home(dir.path().join("home"), 1);
    let root = dir.path().join("archive");
    let mut runtime = crate::test_daemon::start_runtime(&root, config.clone()).unwrap();
    let host = BrowserHost::at(&config, runtime.daemon.address().socket).unwrap();
    let mut socket = server::Server::start(Arc::clone(&runtime.daemon)).unwrap();
    store_capture(
        &host,
        &capture("selection-session", "Exact  provider\npassage"),
    )
    .unwrap();
    loop {
        if matches!(crate::protocol::into_value(crate::test_daemon::Call::new("status", serde_json::json!({})).answer(&runtime.daemon)), Ok(data) if data["store"]["messages"] == 1 && data["caught_up"] == true)
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let input = selection();
    let saved = save_note(&host, &input).unwrap();
    assert_eq!(saved["id"], input["request_id"]);
    assert_eq!(saved["repeat"], false);
    runtime.stop_accepting();
    socket.shutdown().unwrap();
    runtime.shutdown().unwrap();
    drop(runtime);
    let mut runtime = crate::test_daemon::start_runtime(&root, config).unwrap();
    let mut socket = server::Server::start(Arc::clone(&runtime.daemon)).unwrap();
    let retry = save_note(&host, &input).unwrap();
    assert_eq!(retry["id"], input["request_id"]);
    assert_eq!(retry["repeat"], true);
    let data = notes(&host);
    assert_eq!(data.len(), 1);
    // This in-process host uses the test process's socket identity.
    // The external browser-host test checks Extension -> Operator attribution.
    let request = runtime
        .daemon
        .reads
        .reader()
        .unwrap()
        .user_request(input["request_id"].as_str().unwrap())
        .unwrap()
        .unwrap();
    assert_eq!(data[0]["author"], request.authorship.author.to_string());
    assert_eq!(
        data[0]["about"],
        "message:chatgpt:t1 session:chatgpt:selection-session"
    );
    assert_eq!(
        data[0]["value"],
        json!(
            "My own reading of the passage\n\nQuoted selection:\nExact  provider\npassage\n\nSource: https://chatgpt.com/c/selection-session\nSelected at: 2026-10-24T00:00:00Z"
        )
    );
    let mut changed = input;
    changed["body"] = "An edit needs a new note ID".into();
    let conflict = save_note(&host, &changed);
    assert_eq!(conflict.unwrap_err().kind, FailureKind::Conflict);
    runtime.stop_accepting();
    socket.shutdown().unwrap();
    runtime.shutdown().unwrap();
}

#[test]
fn missing_or_malformed_browser_note_targets_never_acknowledge_a_save() {
    let w = test_daemon::start("unrelated");
    let host = host(&w);
    let input = selection();
    let missing = save_note(&host, &input);
    assert_eq!(missing.unwrap_err().kind, FailureKind::Conflict);
    // A project's conversation page names the same conversation, so it gets
    // as far as looking for the message.
    let mut project = input.clone();
    project["source"]["page_url"] =
        "https://chatgpt.com/g/g-p-synthetic/c/selection-session".into();
    assert_eq!(
        save_note(&host, &project).unwrap_err().kind,
        FailureKind::Conflict
    );
    for field in ["message_id", "conversation_id", "page_url"] {
        let mut bad = input.clone();
        bad["source"][field] = "".into();
        assert_eq!(
            save_note(&host, &bad).unwrap_err().kind,
            FailureKind::BadRequest
        );
    }
    let mut elsewhere = input.clone();
    elsewhere["source"]["page_url"] = "https://chatgpt.com/c/another-session".into();
    assert_eq!(
        save_note(&host, &elsewhere).unwrap_err().kind,
        FailureKind::BadRequest
    );
    let data = notes(&host);
    assert!(data.is_empty());
}

#[test]
fn a_native_message_id_shared_by_two_conversations_is_not_guessed() {
    let w = test_daemon::start("unrelated");
    let host = host(&w);
    for session in ["selection-session", "another-session"] {
        store_capture(&host, &capture(session, "shared native ID")).unwrap();
    }
    w.wait_for(|status| status["store"]["sessions_physical"] == 3);
    let refused = save_note(&host, &selection());
    assert_eq!(refused.unwrap_err().kind, FailureKind::Conflict);
    let data = notes(&host);
    assert!(data.is_empty());
}
