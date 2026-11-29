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
