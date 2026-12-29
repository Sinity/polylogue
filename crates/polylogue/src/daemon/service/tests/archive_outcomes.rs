//! Outcomes over the Morrow archive with generated files (docs/interfaces.md,
//! Exit codes): what waiting ends makes a reply degraded and says how many
//! and of which origin; what waiting does not end (an origin with no
//! parser, a file of no bytes, a failed parse) leaves a read ok or empty,
//! and status names a failed parse.
use super::*;
use crate::test_answers;
use crate::test_daemon::{Call, TestDaemon};
use polylogue_store::fault::{self, Action};
use serde_json::json;
use std::path::Path;

fn listing(d: &TestDaemon, selection: &str) -> command_surface::Answer<serde_json::Value> {
    Call::new("rows", json!({ "selection": selection })).answer(&d.daemon)
}

/// Morrow's #5 is its only session in the repository `morrow` (FACTS.md);
/// Morrow is older than a day.
const ROWS: &str = "repo:morrow";
const NO_ROWS: &str = "repo:morrow since:1d";

/// A Codex rollout naming a local image, whose list of references is kept
/// as bytes of the `tool-context` origin, which has no parser; and a Claude
/// Code session file of no bytes.
fn bytes_only_and_empty(home: &Path) {
    let codex = home.join(".codex/sessions");
    std::fs::create_dir_all(&codex).unwrap();
    let header = json!({"type": "session_meta", "payload": {"id": "generated-images"}});
    let row = json!({"type": "event_msg", "payload": {"type": "user_message",
        "message": "attachment", "local_images": ["missing.png"]}});
    std::fs::write(
        codex.join("rollout-generated-images.jsonl"),
        format!("{header}\n{row}\n"),
    )
    .unwrap();
    let claude = home.join(".claude/projects/-generated");
    std::fs::create_dir_all(&claude).unwrap();
    std::fs::write(claude.join("empty.jsonl"), b"").unwrap();
}

#[test]
fn bytes_only_origins_and_empty_files_leave_replies_ok_with_rows_and_empty_without() {
    let d = test_daemon::start_over_morrow(&bytes_only_and_empty);
    let reader = d.daemon.reads.reader().unwrap();
    let counts = reader
        .file_counts(&polylogue_engine::parser_contracts())
        .unwrap();
    assert_eq!(
        counts.total(polylogue_store::read::FileState::Side),
        1,
        "{counts:?}"
    );
    let empty = reader
        .query(
            "SELECT count(*) AS n FROM inputs.revision WHERE length = 0",
            &[],
        )
        .unwrap();
    assert_eq!(empty[0]["n"], 1);
    drop(reader);

    let rows = listing(&d, ROWS);
    assert_eq!(rows.exit_code(), 0, "{rows:?}");
    let rows = test_answers::ok(rows);
    assert_eq!(rows["reply"]["rows"].as_array().unwrap().len(), 4, "{rows}");
    let none = listing(&d, NO_ROWS);
    assert_eq!(none.exit_code(), 1, "{none:?}");
    test_answers::empty(none);
    let status = test_daemon::call(&d.daemon, "status", json!({}));
    assert_eq!(status.exit_code(), 0, "{status:?}");
}

#[test]
fn a_failed_parse_leaves_reads_ok_and_status_names_it_with_its_origin() {
    // A parser that panics fails its chain (docs/archive.md, Reading
    // versions); the failure stands until the bytes or the parser change.
    fault::arm("parse", "generated-broken", Action::Panic, 0, u32::MAX);
    let d = test_daemon::start_over_morrow(&|home| {
        let dir = home.join(".claude/projects/-generated");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("generated-broken.jsonl"),
            polylogue_testkit::claude_user("b1", "generated-broken", "a body the parser fails"),
        )
        .unwrap();
    });
    let rows = listing(&d, ROWS);
    assert_eq!(rows.exit_code(), 0, "{rows:?}");
    test_answers::empty(listing(&d, NO_ROWS));

    let status = test_daemon::call(&d.daemon, "status", json!({}));
    assert_eq!(status.exit_code(), 5, "{status:?}");
    let (value, notes) = test_answers::degraded(status);
    let [problem] = notes.as_slice() else {
        panic!("one file is one problem: {notes:?}");
    };
    assert!(
        problem.starts_with("1 claude-code file could not be parsed: /")
            && problem.contains("generated-broken.jsonl: panicked: injected panic at parse"),
        "{problem}"
    );
    assert!(
        value["origins"]
            .as_array()
            .unwrap()
            .iter()
            .any(|row| row["origin"] == "claude-code"
                && row["state"] == "stalled"
                && row["reason"] == "parse_failed")
    );
    // Counted as a failed file with its stored bytes, never as pending work.
    let counts = value["files"]["counts"].as_array().unwrap();
    assert!(
        counts.iter().any(|count| count["origin"] == "claude-code"
            && count["state"] == "failed"
            && count["count"] == 1
            && count["bytes"].as_u64().is_some_and(|bytes| bytes > 0)),
        "{value}"
    );
    assert!(value.get("missing").is_none(), "{value}");
    assert!(value.get("time_left").is_none(), "{value}");
    drop(d);
    fault::clear();
}

#[test]
fn a_reply_while_the_index_catches_up_is_degraded_with_the_count_and_origin() {
    let mut d = test_daemon::start_over_morrow(&|_| {});
    let archive = d.daemon.archive.clone();
    let mut older = 0;
    // Every Claude Code chain read under an earlier parser version, and
    // every parse held, so the daemon stays catching up while it is asked.
    d.restart_after_stop(|| {
        older = polylogue_store::fixture::older_parse(&archive, "claude-code")
            .unwrap()
            .0;
        fault::arm("parse", "", Action::Hold, 0, u32::MAX);
    });
    assert!(older > 0);
    fault::wait_held();
    let rows = listing(&d, ROWS);
    fault::release();
    assert_eq!(rows.exit_code(), 5, "{rows:?}");
    let (value, notes) = test_answers::degraded(rows);
    // The held parse also holds the restarted daemon's first scan of its
    // watched folders.
    assert_eq!(
        notes,
        [
            "watched folders are still being checked for new files since the start; files not reached yet are not in this reply".to_owned(),
            format!(
                "{older} claude-code files are being parsed again by the updated claude-code reader; until then they show what the earlier reader found"
            )
        ]
    );
    let _ = value;
    d.wait_for(|status| status["caught_up"] == true);
    test_answers::ok(listing(&d, ROWS));
    fault::clear();
}

#[test]
fn import_status_requires_the_serving_daemons_current_parser() {
    let mut d = test_daemon::start_over_morrow(&|_| {});
    let scratch = tempfile::tempdir().unwrap();
    let path = scratch.path().join("accepted.jsonl");
    let text = polylogue_testkit::claude_user("one", "accepted", "kept original");
    std::fs::write(&path, &text).unwrap();
    let receipt =
        Call::new("import", json!({"paths":[path], "origin":"claude-code"})).answer(&d.daemon);
    let receipt = test_answers::ok(receipt);
    let input = &receipt["packages"][0]["original"];
    let read = |d: &TestDaemon| {
        test_answers::ok(
            Call::new("dev import-status", json!({"inputs":[input]})).answer(&d.daemon),
        )
    };
    let current = read(&d);
    assert_eq!(current["inputs"][0]["stored"]["readable"], true);

    let archive = d.daemon.archive.clone();
    d.restart_after_stop(|| {
        polylogue_store::fixture::older_parse(&archive, "claude-code").unwrap();
        fault::arm("parse", "", Action::Hold, 0, u32::MAX);
    });
    fault::wait_held();
    let stale = read(&d);
    fault::release();
    let stored = &stale["inputs"][0]["stored"];
    assert_eq!(stored["state"], "parsing");
    assert_eq!(stored["readable"], false);
    assert_eq!(stored["bytes"], text.len());
    assert_eq!(stored["checkpoint_version"], "older parse");
    assert_eq!(
        stored["parser_version"],
        current["inputs"][0]["stored"]["parser_version"]
    );
    d.wait_for(|status| status["caught_up"] == true);
    assert_eq!(read(&d)["inputs"][0]["stored"]["readable"], true);
    fault::clear();
}

/// An import whose asset names are still unread is not readable, in the
/// import's reply and in a later question alike; both say so when it is.
#[test]
fn import_status_waits_for_assets_as_the_import_reply_does() {
    let d = test_daemon::start_over_morrow(&|_| {});
    let scratch = tempfile::tempdir().unwrap();
    let directory = scratch.path().join("export");
    std::fs::create_dir_all(&directory).unwrap();
    std::fs::write(directory.join("file-Native.dat"), b"native bytes").unwrap();
    let names = br#"{"file-Native.dat":"named.png"}"#;
    std::fs::write(directory.join("conversation_asset_file_names.json"), names).unwrap();
    std::fs::write(directory.join("conversations.json"), "[]").unwrap();
    fault::arm("assets.install", "", Action::Hold, 0, 1);
    let release = fault::ReleaseOnDrop;
    let limit = polylogue_store::read::limit::ReadLimit::new(
        std::time::Duration::from_secs(2),
        Default::default(),
    );
    let receipt = Call::new("import", json!({"paths":[directory]}))
        .within(&limit)
        .answer(&d.daemon);
    let receipt = receipt.value().cloned().expect("a receipt");
    let pending = receipt["readable"].to_string();
    assert!(
        pending.contains("conversation_asset_file_names.json"),
        "{receipt}"
    );
    let input = polylogue_model::BlobHash::of(names).to_string();
    let read = || {
        let answer = Call::new("dev import-status", json!({"inputs":[&input]})).answer(&d.daemon);
        test_answers::ok(answer)["inputs"][0]["stored"].clone()
    };
    let held = read();
    assert_eq!(held["readable"], false, "{held}");
    assert_eq!(held["assets"], "pending");
    drop(release);
    d.wait_for(|status| status["caught_up"] == true);
    let ready = read();
    assert_eq!(ready["readable"], true, "{ready}");
    assert!(ready.get("assets").is_none());
    fault::clear();
}

/// Measure what one returned slot buys a queued read. The barrier, not a
/// sleep, establishes saturation before every sample. These are service
/// times on Morrow, not predictions of an installed archive's queue length.
#[test]
fn short_reads_and_briefs_queued_behind_ordinary_readers() {
    use polylogue_store::read::limit::ReadLimit;
    use std::time::{Duration, Instant};

    fn sample(d: &TestDaemon, phase: &str) {
        let daemon = &*d.daemon;
        let pool = &daemon.reads;
        for (name, args) in [
            ("list", json!({"selection":"sessions | limit 1"})),
            (
                "brief",
                json!({"selection":"chrono","steps":[{"verb":"brief"}]}),
            ),
        ] {
            let mut elapsed = Vec::new();
            let mut wait = Vec::new();
            let mut other = Vec::new();
            for _ in 0..20 {
                let mut held = Vec::new();
                // Another reader (for example status) may already hold a slot.
                let ready = Instant::now() + Duration::from_secs(10);
                while held.len() < pool.max_readers() {
                    let free = held.len() + 1;
                    assert!(pool.wait_for_checkouts(
                        ..free,
                        ready.saturating_duration_since(Instant::now())
                    ));
                    match pool.reader() {
                        Ok(reader) => {
                            reader.read_position().unwrap();
                            held.push(reader);
                        }
                        Err(polylogue_store::StoreError::ReadPoolNested)
                            if Instant::now() < ready => {}
                        Err(e) => panic!("holding a reader: {e}"),
                    }
                }
                let limit = ReadLimit::new(Duration::from_secs(10), Default::default());
                let request = Call::new("rows", args.clone()).within(&limit);
                let took = std::thread::scope(|scope| {
                    let handle = scope.spawn(move || {
                        let start = Instant::now();
                        let answer = request.answer(daemon);
                        assert!(answer.value().is_some(), "{name}: {answer:?}");
                        start.elapsed()
                    });
                    let stage = limit.wait_for_stage(Duration::from_secs(5), |s| {
                        s == Some("waiting for a free reader")
                    });
                    drop(held.pop());
                    assert_eq!(stage, Some("waiting for a free reader"));
                    handle.join().unwrap()
                });
                let queued = limit
                    .stage_timings()
                    .into_iter()
                    .find(|(stage, _)| *stage == "waiting for a free reader")
                    .unwrap()
                    .1;
                wait.push(queued);
                elapsed.push(took);
                other.push(took.checked_sub(queued).unwrap());
            }
            for (stage, mut times) in [
                ("elapsed", elapsed),
                ("reader wait", wait),
                ("other", other),
            ] {
                times.sort_unstable();
                eprintln!(
                    "{phase} {name} {stage} p50 {:?} p95 {:?}",
                    times[9], times[18]
                );
            }
        }
    }

    let mut d = test_daemon::start_over_morrow(&|_| {});
    sample(&d, "idle");
    let archive = d.daemon.archive.clone();
    d.restart_after_stop(|| {
        let (older, _) = polylogue_store::fixture::older_parse(&archive, "claude-code").unwrap();
        assert!(older > 0);
        fault::arm("parse", "", Action::Hold, 0, u32::MAX);
    });
    let release = fault::ReleaseOnDrop;
    fault::wait_held();
    sample(&d, "reparse held");
    drop(release);
    d.wait_for(|status| status["caught_up"] == true);
    fault::clear();
}

#[test]
fn a_waiting_listing_keeps_its_deadline_while_the_index_catches_up() {
    use polylogue_store::read::limit::ReadLimit;
    use std::time::{Duration, Instant};

    let mut d = test_daemon::start("source read under the previous parser");
    let archive = d.daemon.archive.clone();
    d.restart_after_stop(|| {
        let (older, _) = polylogue_store::fixture::older_parse(&archive, "claude-code").unwrap();
        assert!(older > 0);
        fault::arm("parse", "", Action::Hold, 0, 1);
    });
    // The restarted parser stays behind until the first page has been read.
    let release = fault::ReleaseOnDrop;
    fault::wait_held();

    let selection = "sessions where id:claude-code:absent";
    let (first, _) = test_answers::degraded(
        Call::new("rows", json!({"selection": selection})).answer(&d.daemon),
    );
    assert_eq!(first["reply"]["rows"], json!([]));

    let limit = ReadLimit::new(Duration::from_secs(5), Default::default());
    let request = Call::new("rows", json!({"selection": selection, "wait": "1m"})).within(&limit);
    std::thread::scope(|scope| {
        let (send, received) = std::sync::mpsc::sync_channel(1);
        let daemon = &d.daemon;
        scope.spawn(move || {
            send.send(request.answer(daemon)).expect("request receiver");
        });

        // A page that will be retried keeps the required read phase open.
        // Its count must not take the budget away from that retry.
        if limit.wait_for_stage(Duration::from_secs(60), |stage| {
            matches!(stage, Some("listing wait" | "optional query count"))
        }) != Some("listing wait")
        {
            limit.cancellation.cancel();
            panic!(
                "the first page did not keep waiting under the read limit: {:?}",
                limit.stage()
            );
        }

        // A commit from the resumed parser wakes the listing. Its next
        // required read must time out even with all ordinary slots held.
        let pool = &d.daemon.reads;
        let ready = Instant::now() + Duration::from_secs(4);
        let held = loop {
            match (0..pool.max_readers())
                .map(|_| pool.reader())
                .collect::<Result<Vec<_>, _>>()
            {
                Ok(held) => break held,
                Err(polylogue_store::StoreError::ReadPoolNested) if Instant::now() < ready => {
                    std::thread::yield_now();
                }
                Err(error) => {
                    limit.cancellation.cancel();
                    panic!("could not hold the reader slots: {error}");
                }
            }
        };
        fault::release();
        let reply = received.recv_timeout(Duration::from_secs(6));
        drop(held);
        let reply = reply.expect("the listing must finish while the reader slots are held");
        let records = crate::daemon::execution::slow_reads();
        let record = records
            .iter()
            .find(|r| {
                r.failed
                    && r.operation == "rows"
                    && r.stages.iter().any(|s| s.stage == "listing wait")
            })
            .expect("deadline recorded with the wait");
        assert!(record.stages.iter().any(|s| s.stage == "sending reply"));
        assert!(record.summary().contains("failed in"));
        assert_eq!(
            test_answers::refusal(reply).code.as_deref(),
            Some("deadline_exceeded")
        );
    });
    d.wait_for(|status| status["caught_up"] == true);
    drop(release);
    fault::clear();
}

/// Import and reads arrive on connections of their own, as separate command
/// lines send them. What the import says about its rows holds for the reads
/// after it.
#[test]
fn an_import_says_whether_the_next_client_reads_its_rows() {
    use command_surface::Deadline;

    let d = test_daemon::start_over_morrow(&|_| {});
    let scratch = tempfile::tempdir().unwrap();
    let address = d.daemon.address();
    let send = |operation: &str, arguments: serde_json::Value, deadline| {
        let mut request = command_surface::RunnableRequest::new(
            operation,
            arguments,
            polylogue_store::user_writes::new_request_id(),
        );
        request.deadline = deadline;
        crate::client::call_ready(&address, &request).unwrap()
    };
    let import = |name: &str, deadline| {
        let path = scratch.path().join(format!("{name}.jsonl"));
        std::fs::write(&path, polylogue_testkit::claude_user(name, name, name)).unwrap();
        let answer = send(
            "import",
            json!({"paths": [path], "origin": "claude-code"}),
            deadline,
        );
        answer.value().expect("a receipt")["readable"]["when"].clone()
    };
    let list = |name: &str| {
        let selection = format!("sessions where id:claude-code:{name}");
        send("rows", json!({ "selection": selection }), Deadline::Default)
    };

    fault::arm("parse", "", Action::Hold, 0, u32::MAX);
    let release = fault::ReleaseOnDrop;
    assert_eq!(import("held", Deadline::Milliseconds(2_000)), "incomplete");
    let (value, missing) = test_answers::degraded(list("held"));
    assert_eq!(value["reply"]["rows"], json!([]), "{value}");
    assert!(!missing.is_empty());

    drop(release);
    assert_eq!(import("ready", Deadline::Default), "now");
    // The released file can still wait for its parse, and the listing then
    // says so; the row the import called readable is there either way.
    let answer = list("ready");
    let value = answer.value().expect("a listing");
    assert_eq!(
        value["reply"]["rows"].as_array().unwrap().len(),
        1,
        "{value}"
    );
    d.wait_for(|status| status["caught_up"] == true);
    let value = test_answers::ok(list("held"));
    assert_eq!(
        value["reply"]["rows"].as_array().unwrap().len(),
        1,
        "{value}"
    );
    fault::clear();
}

#[test]
fn listing_releases_the_reader_before_its_outcome_is_durable() {
    let d = test_daemon::start("a recorded question");
    d.wait_for(|_| true);
    // Let the run start commit and hold the outcome at its sync.
    fault::arm("write.archive_sync", "", Action::Hold, 1, 1);
    std::thread::scope(|scope| {
        let request = scope.spawn(|| listing(&d, "sessions"));
        let release = fault::ReleaseOnDrop;
        fault::wait_held();
        d.assert_reads_released();
        assert!(!request.is_finished());
        drop(release);
        let answer = test_answers::ok(request.join().unwrap());
        assert_eq!(answer["reply"]["rows"].as_array().unwrap().len(), 1);
    });
    fault::clear();
}
