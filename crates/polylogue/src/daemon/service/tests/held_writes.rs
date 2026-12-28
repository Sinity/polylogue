//! An archive on trial: it captures and answers, takes no authored write on
//! any client, and is opened by the operator's one action.
use crate::test_daemon::{self, Call, TestDaemon};
use command_surface::Via;
use polylogue_store::Archive;
use serde_json::{Value, json};

fn hold(root: &std::path::Path) {
    Archive::begin_open(root, polylogue_model::Catalog::builtin_shared())
        .and_then(|lock| lock.hold_authored_writes())
        .unwrap();
}

/// A session whose reply carries one note marker, in the daemon's home.
fn marked(d: &TestDaemon, name: &str) {
    let project = d.home.join(".claude/projects/held");
    std::fs::create_dir_all(&project).unwrap();
    std::fs::write(
        project.join(format!("{name}.jsonl")),
        polylogue_testkit::claude_assistant(
            &format!("reply-{name}"),
            name,
            &format!("::note: kept from {name}"),
        ),
    )
    .unwrap();
}

fn on_trial() -> TestDaemon {
    let mut d = test_daemon::start("a question about wombats");
    let root = d.daemon.archive.root.clone();
    let mut start = Some(root);
    d.restart_after_stop(|| hold(&start.take().unwrap()));
    d
}

fn note(id: &str) -> Call {
    Call::new(
        "rows",
        json!({"selection": "session:claude-code:s1", "steps": [{"verb": "note", "text": "seen"}]}),
    )
    .id(id)
}

fn failure(d: &TestDaemon, call: Call) -> Value {
    serde_json::to_value(call.answer(&d.daemon)).unwrap()["error"].clone()
}

fn status(d: &TestDaemon) -> Value {
    crate::protocol::into_value(Call::new("status", json!({})).answer(&d.daemon)).unwrap()
}

/// The authored file and its log, byte for byte.
fn authored(d: &TestDaemon) -> Vec<Option<Vec<u8>>> {
    let archive = d.daemon.archive.root.join("archive");
    ["authored.db", "authored.db-wal"]
        .map(|name| std::fs::read(archive.join(name)).ok())
        .to_vec()
}

fn notes(d: &TestDaemon) -> u64 {
    let reader = d.daemon.reads.reader().unwrap();
    reader
        .query(
            "SELECT count(*) AS n FROM authored.annotation WHERE kind='note'",
            &[],
        )
        .unwrap()[0]["n"]
        .as_u64()
        .unwrap()
}

#[test]
fn a_held_archive_refuses_every_authored_write_alike_and_goes_on_capturing() {
    let d = on_trial();
    let before = authored(&d);
    let refusal = failure(&d, note("held-cli").by_operator());
    assert_eq!(
        refusal["reason"]["name"], "authored_writes_held",
        "{refusal}"
    );
    assert!(
        refusal["message"]
            .as_str()
            .unwrap()
            .contains("polylogue accept-writes"),
        "{refusal}"
    );
    for via in [Via::Mcp, Via::Web] {
        assert_eq!(failure(&d, note("held-other").channel(via)), refusal);
    }
    for (operation, arguments) in [
        ("set", json!({"key": "embed.calls", "value": "on"})),
        ("start", json!({"text": "go on", "in": "codex"})),
        (
            "rows",
            json!({"selection": "session:claude-code:s1", "steps": [{"verb": "send", "text": "hello"}]}),
        ),
    ] {
        let call = Call::new(operation, arguments).by_operator();
        assert_eq!(failure(&d, call), refusal, "{operation}");
    }

    marked(&d, "later");
    d.wait_for(|status| status["store"]["unapplied_markers"] == 1);
    let found = Call::new("rows", json!({"selection": "wombats"})).answer(&d.daemon);
    assert!(found.failure().is_none(), "{found:?}");
    let status = status(&d);
    assert!(status["writes_held"].is_string(), "{status}");
    assert!(
        status["headline"]["line"]
            .as_str()
            .unwrap()
            .contains("authored writes held"),
        "{status}"
    );
    // Work that waits is no failure.
    assert_eq!(status["pending_writes"]["mailbox_failures"], 0);
    assert_eq!(status["pending_writes"]["delivery_write_failures"], 0);
    let errors = &status["last_report"]["errors"];
    assert!(errors.as_array().is_none_or(Vec::is_empty), "{status}");
    assert_eq!(notes(&d), 0);
    assert_eq!(authored(&d), before);
}

#[test]
fn only_the_operator_opens_it_and_the_waiting_markers_are_applied_once() {
    let mut d = on_trial();
    marked(&d, "later");
    d.wait_for(|status| status["store"]["unapplied_markers"] == 1);
    let agent = Call::new("accept-writes", json!({})).calling_session("claude-code:s1");
    assert_eq!(
        failure(&d, agent)["reason"]["name"],
        "accept_writes_needs_operator"
    );
    // A restart keeps the hold.
    d.restart();
    assert!(status(&d)["writes_held"].is_string());

    let accept = || Call::new("accept-writes", json!({})).by_operator();
    let opened = crate::test_answers::json(accept().answer(&d.daemon));
    assert_eq!(opened, json!({"were_held": true}));
    assert_eq!(status(&d)["writes_held"], Value::Null);
    d.wait_for(|status| status["store"]["unapplied_markers"] == 0);
    assert_eq!(notes(&d), 1);
    crate::test_answers::ok(note("after").by_operator().answer(&d.daemon));
    assert_eq!(notes(&d), 2);

    let repeated = crate::test_answers::json(accept().answer(&d.daemon));
    assert_eq!(repeated, json!({"were_held": false}));
    d.restart();
    assert_eq!(status(&d)["writes_held"], Value::Null);
    assert_eq!(notes(&d), 2);
}
