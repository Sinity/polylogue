use super::*;

fn status(d: &test_daemon::TestDaemon) -> serde_json::Value {
    crate::protocol::into_value(test_daemon::call(
        &d.daemon,
        "status",
        serde_json::json!({}),
    ))
    .unwrap()
}

#[test]
fn a_daemon_over_an_index_from_another_format_starts_an_empty_one_and_catches_up() {
    let mut d = test_daemon::start("text the catch-up reads again");
    let index = d.daemon.archive.paths.index_db();
    d.restart_after_stop(|| {
        rusqlite::Connection::open(&index)
            .unwrap()
            .execute_batch("PRAGMA user_version=1; CREATE TABLE synthetic_older(value)")
            .unwrap();
    });
    d.wait_for(|status| {
        status["store"]["messages"] == 1
            && status["index"]["installed"]["state"] == "current"
            && status["store"]["index_start"].is_object()
    });
    let start = status(&d)["store"]["index_start"].clone();
    assert_eq!(start, serde_json::json!({"kind": "base_changed"}));
    let found = crate::test_answers::ok(
        test_daemon::Call::new("rows", serde_json::json!({"selection": "sessions"}))
            .answer(&d.daemon),
    );
    assert_eq!(found["kind"], "listing", "{found}");
    assert_eq!(found["reply"]["count"], 1, "{found}");
    let tables: Vec<String> = rusqlite::Connection::open(&index)
        .unwrap()
        .prepare("SELECT name FROM sqlite_master WHERE name = 'synthetic_older'")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    assert_eq!(tables, Vec::<String>::new());
}

#[test]
fn online_rebuild_keeps_reads_and_writes_live_and_reopens_the_new_index() {
    use polylogue_store::fault::{self, Action};
    let mut d = test_daemon::start("original replacement marker");
    let installed = d.daemon.archive.index_db();
    let old_files = installed.canonicalize().unwrap();
    let suffix = d.daemon.archive.root.to_string_lossy();
    fault::arm("index.replay.before_reading", &suffix, Action::Hold, 0, 1);
    let daemon = Arc::clone(&d.daemon);
    let rebuild = std::thread::spawn(move || {
        let mut request = test_daemon::Call::new("rebuild-index", serde_json::json!({}));
        request.deadline = command_surface::Deadline::None;
        request.answer(&daemon)
    });
    assert!(fault::wait_held_within(std::time::Duration::from_secs(15)));
    let resume = d.daemon.archive.stop().on_cancel(fault::release);
    let old = d.daemon.reads.reader().unwrap();
    let old_position = old.read_position().unwrap();

    let captured = d.home.join(".claude/projects/-p/during-replacement.jsonl");
    std::fs::write(
        &captured,
        polylogue_testkit::claude_user(
            "during-1",
            "during-replacement",
            "second replacement marker",
        ),
    )
    .unwrap();
    d.set("browser.actions", "on");
    d.wait_for(|status| status["store"]["messages"] == 2);
    assert_eq!(installed.canonicalize().unwrap(), old_files);
    assert_eq!(old.read_position().unwrap(), old_position);
    fault::release();

    crate::test_answers::ok(rebuild.join().unwrap());
    drop(resume);
    let new_files = installed.canonicalize().unwrap();
    assert_ne!(new_files, old_files);
    let next = d.daemon.reads.reader().unwrap();
    assert_ne!(
        next.read_position().unwrap().index_instance,
        old_position.index_instance
    );
    assert_eq!(old.read_position().unwrap(), old_position);
    let second = polylogue_model::SessionId::parse("claude-code:during-replacement").unwrap();
    assert_eq!(next.messages(&second, false).unwrap().len(), 1);
    assert!(old_files.exists());
    drop((old, next));
    let query = |selection: &str| {
        test_daemon::Call::new("rows", serde_json::json!({"selection": selection}))
            .answer(&d.daemon)
    };
    let found = crate::test_answers::ok(query("messages where \"second replacement marker\""));
    assert_eq!(found["reply"]["count"], 1, "{found}");
    // A cursor from the replaced index lists the sessions again
    // (operations.md, The change feed).
    let stale = crate::test_answers::ok(query(&format!(
        "feed where after:{old_position} AND kind:session"
    )));
    assert!(stale["reply"]["count"].as_u64().unwrap() > 0, "{stale}");

    let after = d.home.join(".claude/projects/-p/after-replacement.jsonl");
    std::fs::write(
        after,
        polylogue_testkit::claude_user("after-1", "after-replacement", "third replacement marker"),
    )
    .unwrap();
    d.wait_for(|status| status["store"]["messages"] == 3);
    let released_by = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while old_files.exists() && std::time::Instant::now() < released_by {
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    assert!(!old_files.exists(), "the old reader's files were retained");
    d.restart();
    d.wait_for(|status| status["store"]["messages"] == 3);
    assert_eq!(installed.canonicalize().unwrap(), new_files);
}
