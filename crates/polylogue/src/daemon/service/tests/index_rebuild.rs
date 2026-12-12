use super::*;

fn status(d: &test_daemon::TestDaemon) -> serde_json::Value {
    crate::protocol::into_value(test_daemon::call(
        &d.daemon,
        "status",
        serde_json::json!({}),
    ))
    .unwrap()
}

/// The status reply as soon as it satisfies `ok`, whether or not it has
/// caught up: the state in the middle of a fill.
fn status_when(
    d: &test_daemon::TestDaemon,
    ok: impl Fn(&serde_json::Value) -> bool,
) -> serde_json::Value {
    let until = std::time::Instant::now() + std::time::Duration::from_secs(60);
    loop {
        let seen = d.daemon.status.changes();
        let status = status(d);
        if ok(&status) {
            return status;
        }
        assert!(
            std::time::Instant::now() < until,
            "status never matched: {status}"
        );
        d.daemon.status.wait_past(seen, until, None);
    }
}

/// Waits for the fill's end to remove the index's record of why it
/// started empty; the writer removes it after the last parse commits.
fn fill_ended(d: &test_daemon::TestDaemon) {
    let until = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while d.daemon.reads.reader().unwrap().index_filling().unwrap() {
        assert!(std::time::Instant::now() < until, "the fill did not end");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

/// A Claude Code file in the test home holding one record, its time set to
/// `unix_seconds` (the records' own time is 2026-03-01T10:00Z).
fn older_session(d: &test_daemon::TestDaemon, name: &str, text: &str, unix_seconds: u64) {
    let written = d.dir.path().join(format!("{name}.jsonl"));
    std::fs::write(
        &written,
        polylogue_testkit::claude_user(&format!("{name}-1"), name, text),
    )
    .unwrap();
    std::fs::File::options()
        .write(true)
        .open(&written)
        .unwrap()
        .set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(unix_seconds))
        .unwrap();
    std::fs::rename(
        &written,
        d.home.join(format!(".claude/projects/-p/{name}.jsonl")),
    )
    .unwrap();
}

/// A daemon over an index of another format starts an empty one and fills
/// it newest first. While it fills, status leads with the rebuild, a reply
/// carries one sentence for the stored files not parsed yet with how far
/// back the walk has reached, and an empty answer over the part not parsed
/// yet says that it covers only what is indexed. Once the fill ends, the
/// record of why the index started empty is gone and none of this is said
/// (docs/operations.md, What it shows; docs/query.md, Replies).
#[test]
fn a_daemon_over_an_index_from_another_format_says_it_rebuilds_until_it_has() {
    use polylogue_store::fault::{self, Action};
    let mut d = test_daemon::start_with_workers("text the catch-up reads again", 1);
    // 2026-03-01T13:00Z and 12:00Z: older than the first session's file,
    // which was written now, and newer than their records.
    older_session(&d, "older-a", "harbour lantern", 1_772_370_000);
    older_session(&d, "older-b", "harbour lantern", 1_772_366_400);
    d.wait_for(|status| status["store"]["messages"] == 3);
    fill_ended(&d);
    let index = d.daemon.archive.paths.index_db();
    fault::clear();
    // With one worker held on the newer of the two older files, the oldest
    // stays waiting.
    fault::arm("parse", "older-a", Action::Hold, 0, 1);
    d.restart_after_stop(|| {
        rusqlite::Connection::open(&index)
            .unwrap()
            .execute_batch("PRAGMA user_version=1; CREATE TABLE synthetic_older(value)")
            .unwrap();
    });
    // A failed assertion below still lets the held parse go, so the
    // daemon can stop.
    struct Release;
    impl Drop for Release {
        fn drop(&mut self) {
            fault::release();
        }
    }
    let _release = Release;
    assert!(fault::wait_held_within(std::time::Duration::from_secs(30)));
    let filling = status_when(&d, |status| {
        status["store"]["messages"] == 1
            && status["store"]["summaries_pending"] == 0
            && status["store"]["search_pending"] == 0
            && status["files"]["counts"].is_array()
            && status["files"]["from_previous_run"].is_null()
    });
    assert_eq!(
        filling["store"]["index_start"],
        serde_json::json!({"kind": "tables_changed"})
    );
    // The pending messages are estimated from the bytes per message of the
    // file parsed so far; this home has no Drive authorization, a note
    // that follows the rebuild.
    assert_eq!(
        filling["headline"]["words"],
        "rebuilding the index: 1 of about 3 messages (33%) · not enough yet to say how long · AI Studio through Drive is not authorized; run `polylogue install drive` to collect it",
        "{filling}"
    );
    assert_eq!(filling["headline"]["state"], "problem", "{filling}");

    // The walk read all three files in its first page, the oldest last.
    let sentence = "the index is being filled from the stored files, newest first: sessions last active before 1 Mar 2026 12:00 UTC are not all in it yet (2 files left to parse)";
    let query = |selection: &str| {
        test_daemon::Call::new("rows", serde_json::json!({"selection": selection}))
            .answer(&d.daemon)
    };
    let (_, reasons) = crate::test_answers::degraded(query("sessions"));
    assert_eq!(reasons, [sentence]);
    let (_, reasons) = crate::test_answers::degraded(query("\"harbour lantern\" until:2026-03-02"));
    assert_eq!(
        reasons,
        [
            "nothing matched in the part of the archive indexed so far",
            sentence
        ]
    );

    fault::release();
    // The fill's end removes the record of why the index started empty.
    d.wait_for(|status| status["store"]["messages"] == 3);
    fill_ended(&d);
    fault::clear();
    let done = status(&d);
    assert_eq!(done["headline"]["state"], "problem", "{done}");
    assert!(
        !done["headline"]["words"]
            .as_str()
            .unwrap()
            .contains("index"),
        "{done}"
    );
    let found = crate::test_answers::ok(query("\"harbour lantern\" until:2026-03-02"));
    assert_eq!(found["reply"]["count"], 2, "{found}");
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
    // Let the candidate finish its first cut, then advance both histories
    // while its dispatch is frozen. The serving tail must remain live.
    fault::clear();
    fault::arm("index.new.finished", "", Action::Hold, 0, 1);
    fault::arm("index.new.finished", "", Action::Record, 0, 1);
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
    assert_eq!(fault::recorded("index.new.finished").len(), 2);
    fault::clear();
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

#[test]
fn reparse_waiting_on_the_retiring_index_is_stale_after_selection() {
    use polylogue_store::{
        fault::{self, Action},
        writer::Again,
    };
    use std::time::{Duration, Instant};

    let d = test_daemon::start("reparse during replacement");
    let old = d.daemon.writer();
    fault::arm("index.new.finished", "", Action::Hold, 0, 1);
    let resume = d.daemon.archive.stop().on_cancel(fault::release);
    let daemon = Arc::clone(&d.daemon);
    let rebuild = std::thread::spawn(move || {
        let mut request = test_daemon::Call::new("rebuild-index", serde_json::json!({}));
        request.deadline = command_surface::Deadline::None;
        request.answer(&daemon)
    });
    assert!(fault::wait_held_within(Duration::from_secs(30)));

    // While the candidate is settling, the old sweep is paused. The old
    // writer must actually accept a force flag before the switch.
    let daemon = Arc::clone(&d.daemon);
    let reparse = std::thread::spawn(move || {
        test_daemon::Call::new("dev reparse", serde_json::json!({"origin":"claude-code"}))
            .answer(&daemon)
    });
    let deadline = Instant::now() + Duration::from_secs(15);
    while old
        .again(Again::OriginWaiting("claude-code".into()))
        .unwrap()
        == 0
    {
        assert!(Instant::now() < deadline && !reparse.is_finished());
        std::thread::sleep(Duration::from_millis(10));
    }
    fault::release();
    crate::test_answers::ok(rebuild.join().unwrap());
    let failure = crate::test_answers::refusal(reparse.join().unwrap());
    assert_eq!(failure.code.as_deref(), Some("stale"));
    assert!(!old.same_index(&d.daemon.writer()));
    drop(resume);
    fault::clear();
}
