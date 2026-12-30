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
/// reports progress through the files without promising coverage of any
/// period, and an empty answer covers only what is indexed. Once the fill
/// ends, the record of why the index started empty is gone
/// (docs/operations.md, What it shows; docs/query.md, Replies).
#[test]
fn a_daemon_over_an_index_from_another_format_says_it_rebuilds_until_it_has() {
    use polylogue_store::fault::{self, Action};
    use serde_json::json;
    use std::io::Write;
    use std::time::{Duration, Instant};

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
    let _release = fault::ReleaseOnDrop;
    assert!(fault::wait_held_within(std::time::Duration::from_secs(30)));
    let filling = status_when(&d, |status| {
        status["store"]["messages"] == 1
            && status["store"]["summaries_pending"] == 0
            && status["store"]["search_pending"] == 0
            && status["files"]["counts"].is_array()
            && status["files"]["counting"].is_null()
    });
    assert_eq!(
        filling["store"]["index_start"],
        serde_json::json!({"kind": "tables_changed"})
    );
    // The pending messages are estimated from the bytes per message of the
    // file parsed so far.
    assert_eq!(
        filling["headline"]["words"],
        "rebuilding the index: 1 of about 3 messages processed this run (33%) · not enough yet to say how long",
        "{filling}"
    );
    assert_eq!(filling["headline"]["state"], "working", "{filling}");

    // The walk read all three files in its first page, the oldest last.
    let sentence = "the index is filling newest first and has reached files dated 1 Mar 2026 12:00 UTC, but results for any period may be incomplete (2 files left to parse)";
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
            // Which condition emptied the answer holds over the part indexed.
            "\"harbour lantern\" emptied the answer: without it 1 rows match",
            "nothing matched in the part of the archive indexed so far",
            sentence
        ]
    );

    // A name the index does not have is no statement about the archive yet,
    // whether a stored file holds it or none does. What does not come from
    // stored files is missing at once.
    let named = |selection: &str, steps: serde_json::Value| {
        let arguments = json!({"selection": selection, "steps": steps});
        let mut call = test_daemon::Call::new("rows", arguments);
        // The worker is held, so waiting for a stored file ends by this.
        call.request.deadline = command_surface::Deadline::Milliseconds(2_000);
        call.answer(&d.daemon)
    };
    let read = json!([{"verb": "read"}]);
    for (selection, steps) in [
        ("session:claude-code:older-b", &read),
        ("session:claude-code:older-b", &json!([])),
        ("session:claude-code:no-such-session", &read),
    ] {
        let answer = named(selection, steps.clone());
        let failure = answer.failure().unwrap_or_else(|| panic!("{answer:?}"));
        assert_eq!(
            failure.code.as_deref(),
            Some("not_yet_available"),
            "{failure:?}"
        );
        assert!(failure.retryable, "{failure:?}");
        assert!(failure.message.ends_with(sentence), "{failure:?}");
        if selection.ends_with("older-b") {
            let bytes =
                polylogue_testkit::claude_user("older-b-1", "older-b", "harbour lantern").len();
            assert!(failure.message.contains("older-b.jsonl"), "{failure:?}");
            assert!(
                failure.message.contains(&format!("bytes 0..{bytes};")),
                "{failure:?}"
            );
        } else {
            assert!(
                !failure.message.contains("pending candidate"),
                "{failure:?}"
            );
        }
    }
    let absent = named("page:no-such-page", read.clone());
    assert_eq!(
        absent.failure().unwrap().code.as_deref(),
        Some("not_found"),
        "{absent:?}"
    );

    let path = d.dir.path().join("admitted-during-rebuild.jsonl");
    let bytes = polylogue_testkit::claude_user(
        "admitted-message",
        "admitted-during-rebuild",
        "copper beacon",
    );
    std::fs::write(&path, &bytes).unwrap();
    let refused = d.dir.path().join("unrecognized.txt");
    std::fs::write(&refused, "an unrecognized file").unwrap();
    let call = |operation, arguments| {
        let until = Instant::now() + Duration::from_secs(30);
        let mut client = crate::socket::connect_until(&d.daemon.address().socket, until).unwrap();
        let mut request = test_daemon::Call::new(operation, arguments).request;
        request.deadline = command_surface::Deadline::None;
        writeln!(client, "{}", test_daemon::request_line(&request)).unwrap();
        crate::client::receive(&mut client, Some(until), |_| Ok(false))
            .unwrap_or_else(|error| panic!("{operation} did not answer: {error}"))
            .expect("the daemon answered")
    };
    let (value, _) = crate::test_answers::degraded(call(
        "import",
        json!({"paths": [&path], "origin": "claude-code"}),
    ));
    let receipt: polylogue_engine::ImportReport = serde_json::from_value(value).unwrap();
    assert_eq!(receipt.imported, std::slice::from_ref(&path));
    assert!(receipt.refused.is_empty());
    assert!(receipt.position.inputs > 0);
    assert!(matches!(
        &receipt.readable,
        polylogue_engine::Readable::Incomplete { pending, failed }
            if pending == &receipt.imported && failed.is_empty()
    ));
    let [member] = receipt.members.as_slice() else {
        panic!("expected one admitted member: {receipt:?}");
    };
    assert_eq!(member.path, path);
    let accepted = member.accepted.as_ref().unwrap();
    let digest = polylogue_model::BlobHash::of(bytes.as_bytes());
    assert_eq!(accepted.input, digest.to_string());
    assert_eq!(accepted.bytes, bytes.len() as u64);
    let import_status =
        || crate::test_answers::ok(call("dev import-status", json!({"inputs": [digest]})));
    let held_input = import_status();
    assert_eq!(
        held_input["inputs"][0]["stored"]["readable"], false,
        "{held_input}"
    );
    let original = d
        .daemon
        .reads
        .reader()
        .unwrap()
        .stored_chain(&accepted.input, accepted.chain, accepted.bytes)
        .unwrap()
        .read_range(&d.daemon.archive.blobs().unwrap(), 0, accepted.bytes)
        .unwrap();
    assert_eq!(original, bytes.as_bytes());
    std::fs::remove_file(&path).unwrap();

    let failure = crate::test_answers::refusal(call("import", json!({"paths": [&refused]})));
    assert_eq!(failure.code.as_deref(), Some("bad_value"), "{failure:?}");
    assert_eq!(failure.reason().unwrap().name, "import_refused");
    assert!(
        failure.message.contains(refused.to_str().unwrap()),
        "{failure:?}"
    );
    let progress = crate::protocol::into_value(call("status", json!({}))).unwrap();
    assert_eq!(progress["caught_up"], false, "{progress}");
    assert_eq!(
        progress["store"]["index_start"],
        filling["store"]["index_start"]
    );
    assert!(
        progress["headline"]["words"]
            .as_str()
            .unwrap()
            .starts_with("rebuilding the index:"),
        "{progress}"
    );

    fault::release();
    // The fill's end removes the record of why the index started empty.
    let settled = crate::protocol::into_value(call("status", json!({"wait": "25s"}))).unwrap();
    assert_eq!(settled["caught_up"], true, "{settled}");
    let input = import_status();
    let position: polylogue_model::ReadPosition =
        serde_json::from_value(input["position"].clone()).unwrap();
    assert!(position.inputs >= i64::try_from(receipt.position.inputs).unwrap());
    assert_eq!(input["inputs"][0]["stored"]["chain"], accepted.chain);
    assert_eq!(input["inputs"][0]["stored"]["readable"], true, "{input}");
    fill_ended(&d);
    fault::clear();
    let done = status(&d);
    assert_eq!(done["headline"]["state"], "up_to_date", "{done}");
    assert!(
        !done["headline"]["words"]
            .as_str()
            .unwrap()
            .contains("index"),
        "{done}"
    );
    let found = crate::test_answers::ok(query("\"harbour lantern\" until:2026-03-02"));
    assert_eq!(found["reply"]["count"], 2, "{found}");
    crate::test_answers::line(named("session:claude-code:older-b", read.clone()));
    let absent = named("session:claude-code:no-such-session", read);
    assert_eq!(
        absent.failure().unwrap().code.as_deref(),
        Some("not_found"),
        "{absent:?}"
    );
    let imported = crate::test_answers::ok(query("messages where \"copper beacon\""));
    assert_eq!(imported["reply"]["count"], 1, "{imported}");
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

/// A reply to one request over the socket, with a deadline, and how long
/// it took.
fn timed_read(
    socket: &std::path::Path,
    selection: &str,
    deadline_ms: u64,
) -> (
    command_surface::Answer<serde_json::Value>,
    std::time::Duration,
) {
    use std::io::Write as _;
    let started = std::time::Instant::now();
    let until = started + std::time::Duration::from_secs(30);
    let mut client = crate::socket::connect_until(socket, until).unwrap();
    let mut request = test_daemon::Call::new(
        "rows",
        serde_json::json!({"selection": selection, "steps": [{"verb": "read"}]}),
    )
    .request;
    request.deadline = command_surface::Deadline::Milliseconds(deadline_ms);
    writeln!(client, "{}", test_daemon::request_line(&request)).unwrap();
    let answer = crate::client::receive(&mut client, Some(until), |_| Ok(false))
        .unwrap()
        .expect("the daemon answered");
    (answer, started.elapsed())
}

/// While the index fills, a reader opens sessions it does not hold yet.
/// Many such readers at once end by their deadline and hold up neither a
/// reader of an indexed session nor the file that is read next. One whose
/// deadline leaves the time gets the session as soon as its file is parsed.
#[test]
fn sessions_opened_before_they_are_indexed_say_so_and_hold_nothing_up() {
    use polylogue_store::fault::{self, Action};
    use std::time::Duration;

    let mut d = test_daemon::start_with_workers("text of the newest session", 1);
    older_session(&d, "older-a", "harbour lantern", 1_772_370_000);
    older_session(&d, "older-b", "copper beacon", 1_772_366_400);
    d.wait_for(|status| status["store"]["messages"] == 3);
    fill_ended(&d);
    let index = d.daemon.archive.paths.index_db();
    fault::clear();
    fault::arm("parse", "older-a", Action::Hold, 0, 1);
    d.restart_after_stop(|| {
        rusqlite::Connection::open(&index)
            .unwrap()
            .execute_batch("PRAGMA user_version=1")
            .unwrap();
    });
    let _release = fault::ReleaseOnDrop;
    assert!(fault::wait_held_within(Duration::from_secs(30)));
    status_when(&d, |status| status["store"]["messages"] == 1);

    let socket = d.daemon.address().socket.clone();
    let stored = "session:claude-code:older-b";
    let absent = "session:claude-code:never-written";
    let waiting: Vec<_> = (0..40)
        .map(|n| {
            let socket = socket.clone();
            let session = if n % 2 == 0 { stored } else { absent };
            std::thread::spawn(move || (session, timed_read(&socket, session, 1_500)))
        })
        .collect();
    let (indexed, took) = timed_read(&socket, "\"text of the newest session\"", 5_000);
    assert!(
        matches!(indexed.exit_code(), 0 | 5),
        "an indexed session: {indexed:?}"
    );
    assert!(
        took < Duration::from_secs(3),
        "an indexed session: {took:?}"
    );
    for reader in waiting {
        let (session, (answer, took)) = reader.join().unwrap();
        assert!(took < Duration::from_secs(5), "{session}: {took:?}");
        let failure = crate::test_answers::refusal(answer);
        let code = failure.code.as_deref();
        assert_eq!(code, Some("not_yet_available"), "{failure:?}");
    }
    // Whatever is asked of the session, and by an agent too.
    let asked = |session: &str| {
        let message = format!("message:{}-1", session.trim_start_matches("session:"));
        [
            (session.to_owned(), serde_json::json!([])),
            (
                message,
                serde_json::json!([{"verb": "read", "view": "trace"}]),
            ),
            (session.to_owned(), serde_json::json!([{"verb": "resume"}])),
        ]
        .map(|(selection, steps)| {
            let arguments = serde_json::json!({"selection": selection, "steps": steps});
            let call = || {
                let mut call = test_daemon::Call::new("rows", arguments.clone());
                call.request.deadline = command_surface::Deadline::Milliseconds(1_500);
                call
            };
            let over_mcp =
                crate::mcp::tests::structured_request(d.daemon.archive.paths(), &call().request);
            [call().answer(&d.daemon), over_mcp].map(|answer| {
                let failure = crate::test_answers::refusal(answer);
                (failure.code, failure.message)
            })
        })
    };
    let [shown, traced, resumed] = asked(stored);
    for (code, message) in shown.into_iter().chain(traced) {
        assert_eq!(code.as_deref(), Some("not_yet_available"), "{message}");
    }
    // Whether it runs is asked before what it holds.
    for (code, message) in resumed {
        assert_eq!(code.as_deref(), Some("refused"), "{message}");
        assert!(message.starts_with("session_unsettled"), "{message}");
    }

    let patient = {
        let socket = socket.clone();
        std::thread::spawn(move || timed_read(&socket, stored, 20_000).0)
    };
    // A reader that does not wait has its answer before the worker goes on.
    for _ in 0..10 {
        if !patient.is_finished() {
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    fault::release();
    let opened = patient.join().unwrap();
    assert!(matches!(opened.exit_code(), 0 | 5), "{opened:?}");
    fill_ended(&d);
    fault::clear();
    let (opened, _) = timed_read(&socket, stored, 5_000);
    assert!(matches!(opened.exit_code(), 0 | 5), "{opened:?}");
    let (gone, _) = timed_read(&socket, absent, 5_000);
    let failure = crate::test_answers::refusal(gone);
    assert_eq!(failure.code.as_deref(), Some("not_found"));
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
        request.request.deadline = command_surface::Deadline::None;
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
    // A separate client may wait for capacity while the old read stays pinned.
    let daemon = Arc::clone(&d.daemon);
    let instance = std::thread::spawn(move || {
        let next = daemon.reads.reader().unwrap();
        let second = polylogue_model::SessionId::parse("claude-code:during-replacement").unwrap();
        assert_eq!(next.messages(&second, false).unwrap().len(), 1);
        next.read_position().unwrap().index_instance
    })
    .join()
    .unwrap();
    assert_ne!(instance, old_position.index_instance);
    assert_eq!(old.read_position().unwrap(), old_position);
    assert!(old_files.exists());
    drop(old);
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
        request.request.deadline = command_surface::Deadline::None;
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
