use super::*;

/// The reply without a snapshot, as `answer` composes it while none is read.
fn unread(
    d: &Daemon,
    figures_from: crate::protocol::status::FiguresFrom,
    vectors: Option<Result<polylogue_store::vectors::VectorStatus, String>>,
    whole_log: bool,
    details: bool,
    changes: u64,
) -> command_surface::Answer<crate::protocol::status::Answer> {
    compose(
        d,
        figures_from,
        None,
        StatusParts {
            vectors,
            whole_log,
            details,
            changes,
        },
    )
}

/// Before a snapshot is read, status says since when: the daemon's start,
/// or a built index's install; once read, it answers from the snapshot with
/// the time it was read.
/// (docs/operations.md#status).
#[test]
fn status_says_what_it_answers_from() {
    use crate::protocol::status::{FiguresFrom, NotReadSince};
    let daemon = crate::test_daemon::start("synthetic source");
    let d = &daemon.daemon;
    assert!(matches!(
        StatusSnapshot::default().latest(),
        LatestSnapshot::NotRead(NotReadSince::Start)
    ));
    let started = unread(
        d,
        FiguresFrom::NotReadYet {
            since: NotReadSince::Start,
        },
        None,
        false,
        false,
        0,
    );
    let command_surface::Outcome::Degraded { value, missing } = &started.outcome else {
        panic!("{started:?}");
    };
    assert_eq!(missing, &["figures not read yet since the daemon started"]);
    assert_eq!(
        (
            value.store.is_none(),
            value.totals_error.as_deref(),
            value.notices.is_none(),
            value.running.is_none()
        ),
        (true, None, true, true)
    );

    d.status_snapshot.clear(d);
    let installed = answer(d, None, false, false);
    assert_eq!(installed.exit_code(), 5);
    let command_surface::Outcome::Degraded { value, missing } = &installed.outcome else {
        panic!("{installed:?}");
    };
    assert_eq!(
        value.figures_from,
        FiguresFrom::NotReadYet {
            since: NotReadSince::Install
        }
    );
    assert_eq!(
        missing,
        &["figures not read yet since the new index was installed"]
    );

    let before = polylogue_model::Timestamp::from(d.clock.now());
    d.status_snapshot.refresh(d, &d.reads.reader().unwrap(), 0);
    let read = answer(d, None, false, false);
    let value = read.value().unwrap();
    let FiguresFrom::Snapshot { read_at } = value.figures_from else {
        panic!("{:?}", value.figures_from);
    };
    assert!(read_at >= before, "{read_at:?} {before:?}");
    assert_eq!(
        value
            .store
            .as_ref()
            .map(|store| store.totals.unwrap().messages),
        Some(1)
    );
    assert!(value.notices.is_some() && value.running.is_some());
}

#[test]
fn status_is_not_caught_up_when_it_cannot_read_completeness() {
    let daemon = crate::test_daemon::start("synthetic source");
    daemon.wait_for(|status| status["caught_up"] == true);
    let d = &daemon.daemon;
    let mut snapshot = Snapshot::read(d, &d.reads.reader().unwrap(), d.writer().commits_made());
    snapshot.missing = Err(polylogue_store::StoreError::ScopeChanged);
    let reply = compose(
        d,
        crate::protocol::status::FiguresFrom::Snapshot {
            read_at: snapshot.read_at,
        },
        Some(&snapshot),
        StatusParts {
            vectors: None,
            whole_log: false,
            details: false,
            changes: 0,
        },
    );
    assert_eq!(reply.exit_code(), 5, "{reply:?}");
    let value = reply.value().unwrap();
    assert_eq!(
        value
            .store
            .as_ref()
            .map(|store| store.totals.unwrap().messages),
        Some(1)
    );
    assert!(!value.caught_up);
}

/// A snapshot read before the writer's latest commit is not caught up,
/// however recent. The headline must not claim otherwise.
#[test]
fn a_snapshot_missing_the_latest_commit_is_not_caught_up() {
    let daemon = crate::test_daemon::start("synthetic source");
    // The summary worker commits on its own after the pass; settled first
    // so the commit count below stays the latest.
    daemon.wait_for(|status| {
        status["caught_up"] == true && status["store"]["summaries_pending"] == 0
    });
    let d = &daemon.daemon;
    let made = d.writer().commits_made();
    assert!(made > 0);
    let compose_from = |commits_read| {
        let snapshot = Snapshot::read(d, &d.reads.reader().unwrap(), commits_read);
        let reply = compose(
            d,
            crate::protocol::status::FiguresFrom::Snapshot {
                read_at: snapshot.read_at,
            },
            Some(&snapshot),
            StatusParts {
                vectors: None,
                whole_log: false,
                details: false,
                changes: 0,
            },
        );
        let value = reply.value().unwrap();
        (
            value.caught_up,
            value.headline.state,
            value.headline.line.clone(),
        )
    };
    let (caught_up, settled_state, _) = compose_from(made);
    assert!(caught_up);
    let (caught_up, state, line) = compose_from(made - 1);
    assert!(!caught_up);
    assert_ne!(
        settled_state,
        crate::protocol::status::HeadlineState::Working
    );
    assert_eq!(
        state,
        crate::protocol::status::HeadlineState::Working,
        "{line}"
    );
    assert!(line.contains("refreshing archive counts"), "{line}");
}

fn status_is_waiting(limit: &polylogue_store::read::limit::ReadLimit) {
    assert_eq!(
        limit.wait_for_stage(std::time::Duration::from_secs(60), |stage| stage
            == Some("status wait")),
        Some("status wait"),
        "status did not reach its wait"
    );
}

#[test]
fn a_plain_status_wait_crosses_a_generation_change_without_old_figures() {
    use crate::test_daemon::Call;
    use polylogue_store::{cancellation::CancelOnDrop, read::limit::ReadLimit};
    use serde_json::json;

    let daemon = crate::test_daemon::start("synthetic source");
    // The summary worker commits on its own after the pass. A commit after
    // the waits below start would refresh the snapshot and answer the deep
    // wait before the index changes, so it is settled first.
    daemon.wait_for(|status| status["store"]["summaries_pending"] == 0);
    let d = &daemon.daemon;
    let mut old = Snapshot::read(d, &d.reads.reader().unwrap(), 0);
    old.store
        .as_mut()
        .unwrap()
        .totals
        .as_mut()
        .unwrap()
        .messages = 42;
    let old = std::sync::Arc::new(old);
    d.status_snapshot.clear(d);

    let plain = ReadLimit::without_deadline(Default::default());
    let deep = ReadLimit::without_deadline(Default::default());
    let mut plain_wait = Call::new("status", json!({"wait":"1m"})).within(&plain);
    plain_wait.request.deadline = command_surface::Deadline::None;
    // The vector request must remain pending even if the status worker
    // publishes a fresh snapshot before the index changes.
    let mut deep_wait = Call::new(
        "status",
        json!({"wait":"1m", "vectors":true, "after_changes":u64::MAX}),
    )
    .within(&deep);
    deep_wait.request.deadline = command_surface::Deadline::None;

    std::thread::scope(|scope| {
        let _stop_plain: CancelOnDrop = CancelOnDrop::new(plain.cancellation.clone());
        let _stop_deep: CancelOnDrop = CancelOnDrop::new(deep.cancellation.clone());
        let waiting = scope.spawn(|| plain_wait.answer(d));
        let reading_vectors = scope.spawn(|| deep_wait.answer(d));
        status_is_waiting(&plain);
        status_is_waiting(&deep);

        d.archive.advance_index_instance_for_test().unwrap();
        assert!(matches!(
            old.scope.check(),
            Err(polylogue_store::StoreError::ScopeChanged)
        ));
        // The previous snapshot can still be in memory when the index changes.
        *d.status_snapshot.latest.locked() = LatestSnapshot::Read(old);
        d.status.changed();

        let reply = Call::new("status", json!({})).answer(d);
        let (value, _) = crate::test_answers::degraded(reply);
        assert_eq!(
            value["figures_from"],
            json!({"kind":"not_read_yet", "since":"install"})
        );
        assert!(value["store"].is_null(), "{value}");
        assert_eq!(value["caught_up"], false);

        let reader = d.reads.reader().unwrap();
        let commits = d.writer().commits_made();
        d.status_snapshot.refresh(d, &reader, commits);
        let (value, vector_reply) = (
            crate::test_answers::ok(waiting.join().unwrap()),
            reading_vectors.join().unwrap(),
        );
        assert_eq!(value["figures_from"]["kind"], "snapshot");
        assert_eq!(value["store"]["messages"], 1, "{value}");
        assert_eq!(value["caught_up"], true);
        let command_surface::Outcome::Error(error) = vector_reply.outcome else {
            panic!("expected the vector wait to refuse the new index: {vector_reply:?}");
        };
        assert_eq!(error.code.as_deref(), Some("scope_changed"));
    });
}

#[test]
fn a_current_status_does_not_inherit_a_replaced_scope_read() {
    use polylogue_store::completion::{CommitEvents, CommitWait};
    use std::sync::mpsc;
    use std::time::Duration;

    let daemon = crate::test_daemon::start("synthetic source");
    daemon.wait_for(|status| status["caught_up"] == true);
    let d = &daemon.daemon;
    let old = d.archive.scope_token().unwrap();
    d.archive.advance_index_instance_for_test().unwrap();
    d.status_snapshot
        .refresh(d, &d.reads.reader().unwrap(), d.writer().commits_made());

    let events = CommitEvents::default();
    let stop = polylogue_store::cancellation::Cancellation::default();
    let subscription = events.subscribe();
    // The second attempt starts only after the follower has handled the
    // old token's error. Hold it before it can report a successful read.
    subscription.wake_handle().try_send(()).unwrap();
    let commits = CommitWait::new(subscription, &stop);
    let (retrying, retry) = mpsc::channel();
    let (release, released) = mpsc::channel::<()>();
    let worker = std::thread::Builder::new()
        .name("replaced scope read test".into())
        .spawn(move || {
            let mut first = true;
            polylogue_store::activity::follow::follow(
                "replaced scope read test",
                &commits,
                || polylogue_model::Timestamp::from_unix_ms(1_700_000_000_000).unwrap(),
                || {},
                || None,
                || {
                    if std::mem::take(&mut first) {
                        old.check()
                    } else {
                        retrying.send(()).unwrap();
                        released
                            .recv()
                            .expect_err("dropping the sender releases the reader");
                        Ok(())
                    }
                },
            )
        })
        .unwrap();
    let reached = retry.recv_timeout(Duration::from_secs(10));
    let reply = answer(d, None, false, false);
    stop.cancel();
    drop(release);
    worker.join().unwrap();
    reached.unwrap();

    assert_eq!(reply.exit_code(), 0, "{reply:?}");
    let value = reply.value().unwrap();
    assert!(value.caught_up);
    assert_eq!(
        value
            .store
            .as_ref()
            .map(|store| store.totals.unwrap().messages),
        Some(1)
    );
}

#[test]
fn cancelling_a_sleeping_status_wait_wakes_it() {
    use crate::test_daemon::Call;
    use polylogue_store::{cancellation::CancelOnDrop, read::limit::ReadLimit};
    use serde_json::json;
    use std::time::Duration;

    let daemon = crate::test_daemon::start("synthetic source");
    let d = &daemon.daemon;
    let limit = ReadLimit::without_deadline(Default::default());
    let request =
        Call::new("status", json!({"wait":"1m", "after_changes":u64::MAX})).within(&limit);
    std::thread::scope(|scope| {
        let (send, receive) = std::sync::mpsc::sync_channel(1);
        let _stop: CancelOnDrop = CancelOnDrop::new(limit.cancellation.clone());
        scope.spawn(move || {
            send.send(request.answer(d)).expect("status receiver");
        });
        status_is_waiting(&limit);
        limit.cancellation.cancel();
        let reply = receive.recv_timeout(Duration::from_secs(4));
        if reply.is_err() {
            d.status.changed();
        }
        assert_eq!(
            crate::test_answers::refusal(reply.expect("cancellation did not wake status"))
                .code
                .as_deref(),
            Some("cancelled")
        );
    });
}

/// A status reply takes each of the daemon's locks for its own read. While
/// it waits for one, here the live spool's, it holds no other: a stop that
/// clears the listener's record, and every other status request, go on.
#[test]
fn a_status_waiting_on_one_lock_holds_no_other() {
    use polylogue_store::fault::{self, Action};
    use polylogue_store::read::limit::ReadLimit;
    let daemon = crate::test_daemon::start("synthetic source");
    fault::clear();
    fault::arm("status.live_spool", "", Action::Record, 0, u32::MAX);
    let limit = ReadLimit::new(std::time::Duration::from_secs(60), Default::default());
    let spool = daemon.daemon.live_spool.lock().unwrap();
    std::thread::scope(|scope| {
        let asking = scope.spawn(|| {
            crate::test_daemon::Call::new("status", serde_json::json!({}))
                .within(&limit)
                .answer(&daemon.daemon)
        });
        // The request has come to the lock it waits on.
        fault::wait_recorded("status.live_spool");
        // Its deadline passes while it waits there.
        limit.stop_by(std::time::Instant::now());
        let listener_free = daemon.daemon.web.try_lock().is_ok();
        drop(spool);
        let answer = asking.join().unwrap();
        assert!(
            listener_free,
            "status held the listener's record while it waited for the live spool"
        );
        // Held up past its deadline, it answers that, as any late read does.
        assert_eq!(
            crate::test_answers::refusal(answer).code.as_deref(),
            Some("deadline_exceeded")
        );
    });
}

/// What a Drive collector that ran before leaves behind, with no token.
fn drive_was_set_up(daemon: &mut crate::test_daemon::TestDaemon) {
    let spool = daemon.daemon.state_dir.join("drive/ai-studio");
    // The first status snapshot must see the collector state. A direct
    // snapshot read over a running daemon can race an unrelated commit.
    daemon.restart_after_stop(|| {
        std::fs::create_dir_all(&spool).unwrap();
        std::fs::write(
            spool.join(".revisions.json"),
            br#"{"version":1,"accepted":{"synthetic-prompt":"head"},"undownloadable_revisions":{"synthetic-prompt":{"old":"2026-05-17T12:01:00Z","older":"2026-05-17T12:00:00Z"}}}"#,
        )
        .unwrap();
    });
}

/// One caught-up daemon asked over the socket and over MCP: each reply
/// holds the same headline, whose problems are the reasons that end the
/// reply with 5. A note is no problem.
#[test]
fn every_client_gets_the_headline_the_daemon_composed() {
    use crate::protocol::status::{Headline, HeadlineState};
    let mut daemon = crate::test_daemon::start("synthetic source");
    drive_was_set_up(&mut daemon);
    daemon.wait_for(|status| status["caught_up"] == true);
    let answer =
        crate::test_daemon::Call::new("status", serde_json::json!({})).answer(&daemon.daemon);
    assert_eq!(answer.exit_code(), 5, "{answer:?}");
    assert_eq!(answer.envelope.notes.len(), 1, "{answer:?}");
    let (socket, problems) = crate::test_answers::degraded(answer);
    let [problem] = problems.as_slice() else {
        panic!("the lost authorization alone: {problems:?}");
    };
    let expected = serde_json::to_value(Headline {
        state: HeadlineState::Problem,
        words: problem.clone(),
        problems: problems.clone(),
        line: problem.clone(),
    })
    .unwrap();
    assert_eq!(socket["headline"], expected, "{socket}");
    let archive = polylogue_store::paths::HomePaths::of(&daemon.daemon.archive.root);
    let mcp = crate::mcp::tests::structured_call_as(
        &archive,
        "status",
        serde_json::Map::new(),
        "status-headline",
    );
    assert_eq!(mcp.value().unwrap()["headline"], expected, "{mcp:?}");
    // The service manager's line carries the same words.
    assert_eq!(headline(&daemon.daemon).as_deref(), Some(problem.as_str()));
}

/// A tool's folder made after the walk is no longer called absent once a
/// file from it is stored.
#[test]
fn a_folder_made_after_the_walk_is_present_once_a_file_in_it_is_found() {
    let daemon = crate::test_daemon::start("synthetic source");
    let status_of_codex = |status: &serde_json::Value| {
        status["sources"]["walks"]["machines"][0]["roots"]
            .as_array()
            .and_then(|roots| {
                roots
                    .iter()
                    .find(|root| root["path"].as_str().unwrap().ends_with("/.codex"))
            })
            .map(|root| root["status"].clone())
    };
    daemon.wait_for(|status| status_of_codex(status) == Some("absent".into()));
    let dir = daemon.home.join(".codex/sessions/2026/11/01");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("rollout-2026-11-01T10-00-00-0a0a0a0a-0000-7000-8000-000000000001.jsonl"),
        "{\"type\":\"session_meta\",\"payload\":{\"id\":5}}\n",
    )
    .unwrap();
    daemon.wait_for(|status| status_of_codex(status) == Some("accessible".into()));
}

#[test]
fn verification_retains_runtime_pending_and_named_problem_outcomes() {
    let daemon = crate::test_daemon::start("synthetic source");
    let status = answer(&daemon.daemon, None, false, false);
    let mut status = status.map(|mut status| {
        status.pending_writes.delivery_outcomes = 2;
        status.pending_writes.last_error = Some("synthetic retry pending".into());
        status
    });
    let mut value = crate::protocol::into_value(status).unwrap();
    let pending = vec!["awaiting source confirmation".into()];
    value.headline = headline::of(&value, pending.clone(), daemon.daemon.clock.now_ms());
    status = command_surface::Answer::degraded(value, pending);
    status.envelope.notes.push("synthetic runtime note".into());
    let checked = crate::daemon::verify::run(&daemon.daemon, None);
    let found = crate::protocol::into_value(checked).unwrap();
    let expected_verification = found.clone();
    let checked =
        command_surface::Answer::degraded(found, vec!["synthetic storage problem".into()]);
    let combined = with_verification(&daemon.daemon, status, checked);
    let command_surface::Outcome::Degraded { value, missing } = combined.outcome else {
        panic!("{combined:?}");
    };
    // The headline counts the reasons added to the reply after it was
    // composed. A note is no problem.
    assert_eq!(
        value.headline,
        crate::protocol::status::Headline {
            state: crate::protocol::status::HeadlineState::Problem,
            words: "awaiting source confirmation".into(),
            problems: vec![
                "awaiting source confirmation".into(),
                "synthetic storage problem".into(),
            ],
            line: "awaiting source confirmation (+1 more)".into(),
        }
    );
    assert_eq!(
        missing,
        ["awaiting source confirmation", "synthetic storage problem"]
    );
    assert_eq!(combined.envelope.notes, ["synthetic runtime note"]);
    assert_eq!(value.pending_writes.delivery_outcomes, 2);
    assert_eq!(
        value.pending_writes.last_error.as_deref(),
        Some("synthetic retry pending")
    );
    assert_eq!(value.verification, Some(expected_verification));
}

/// `recent_log` carries the daemon's latest records, a logged warning
/// among them; `--log` returns every kept record, more than an ordinary
/// answer's twenty.
#[test]
fn status_carries_the_recent_log_and_log_returns_every_kept_record() {
    let daemon = crate::test_daemon::start("synthetic source");
    for n in 0..30 {
        polylogue_store::log!(info, "synthetic progress {n}");
    }
    polylogue_store::log!(warning, "synthetic degraded reading");
    let status = |arguments| {
        let answer = crate::test_daemon::Call::new("status", arguments).answer(&daemon.daemon);
        let value = answer.value().expect("status answers").clone();
        serde_json::from_value::<crate::protocol::status::Answer>(value)
            .unwrap()
            .recent_log
    };
    // By default the warnings and errors only; progress lines are stages.
    let recent = status(serde_json::json!({}));
    assert!(
        recent
            .iter()
            .all(|record| record.priority != polylogue_store::log::Priority::Info),
        "{recent:?}"
    );
    let last = recent.last().unwrap();
    assert_eq!(
        (last.priority, last.text.as_str()),
        (
            polylogue_store::log::Priority::Warning,
            "synthetic degraded reading"
        )
    );
    let detailed = status(serde_json::json!({"details": true}));
    assert_eq!(detailed.len(), crate::protocol::status::RECENT_LOG);
    let whole = status(serde_json::json!({"log": true}));
    assert!(whole.len() > crate::protocol::status::RECENT_LOG);
    let progress: Vec<&str> = whole
        .iter()
        .map(|record| record.text.as_str())
        .filter(|text| text.starts_with("synthetic progress"))
        .collect();
    assert_eq!(progress.len(), 30);
    assert_eq!(progress.first(), Some(&"synthetic progress 0"));
}

/// Status is answered from the daemon's snapshot and its own state, so
/// repeated requests through the socket while a pass ingests a large corpus
/// each arrive within the status class's default deadline, also while every
/// read connection is held, as reads waiting on a disk busy with the
/// writer's I/O hold them (docs/operations.md#status,
/// docs/operations.md#the-daemons-cache).
#[test]
fn status_answers_within_its_default_deadline_while_a_pass_ingests_a_large_corpus() {
    use polylogue_store::fault::{self, Action};
    use std::sync::Arc;
    use std::time::Duration;
    const SESSIONS: usize = 200;
    const TURNS: usize = 60;
    /// Status requests sent while every read connection is held.
    const WHILE_HELD: usize = 20;
    let daemon = crate::test_daemon::start("synthetic source");
    // Prepare the whole corpus before making it visible to the watcher.
    let project = daemon.dir.path().join("corpus");
    std::fs::create_dir_all(&project).unwrap();
    let words = [
        "parse", "index", "archive", "record", "stream", "column", "window",
    ];
    for s in 0..SESSIONS {
        let session = format!("corpus-{s}");
        let mut text = String::new();
        for t in 0..TURNS {
            let line: String = (0..120)
                .map(|w| words[(s + t + w) % words.len()])
                .collect::<Vec<_>>()
                .join(" ");
            text.push_str(&polylogue_testkit::claude_user(
                &format!("{session}-u{t}"),
                &session,
                &line,
            ));
            text.push_str(&polylogue_testkit::claude_assistant(
                &format!("{session}-a{t}"),
                &session,
                &line,
            ));
        }
        std::fs::write(project.join(format!("{session}.jsonl")), text).unwrap();
    }
    let total = 1 + (SESSIONS * TURNS * 2) as u64;
    let socket = daemon.daemon.address().socket;
    let status = || {
        let request = command_surface::RunnableRequest::new(
            "status",
            serde_json::json!({}),
            polylogue_store::user_writes::new_request_id(),
        );
        assert_eq!(request.deadline, command_surface::Deadline::Default);
        crate::client::call(&socket, &request).unwrap()
    };
    // Keep a real parsed-row write open while the requests run. The
    // published status can skip intermediate counts when commits coalesce.
    fault::clear();
    let release_write = fault::ReleaseOnDrop;
    fault::arm("write.index_commit", "", Action::Hold, 0, 1);
    std::fs::rename(&project, daemon.home.join(".claude/projects/-corpus")).unwrap();
    assert!(
        fault::wait_held_within(Duration::from_secs(30)),
        "the corpus reached a parsed-row commit"
    );

    let during_write = status();
    // Every connection, including the interactive one, stays checked out
    // while the writer's transaction is open and status answers.
    let readers = daemon.daemon.reads.max_readers() + 1;
    let (held, acquired) = std::sync::mpsc::channel();
    let holders: Vec<_> = (0..readers)
        .map(|_| {
            let d = Arc::clone(&daemon.daemon);
            let held = held.clone();
            let (release, released) = std::sync::mpsc::sync_channel::<()>(0);
            let thread = std::thread::spawn(move || {
                let reader = d
                    .reads
                    .checkout(
                        polylogue_store::ConnectionClass::Interactive,
                        &polylogue_store::read::limit::ReadLimit::without_deadline(
                            Default::default(),
                        ),
                    )
                    .unwrap();
                reader.query("SELECT 1 AS n", &[]).unwrap();
                held.send(()).unwrap();
                released
                    .recv()
                    .expect_err("dropping the sender releases the reader");
            });
            (release, thread)
        })
        .collect();
    for _ in 0..readers {
        acquired
            .recv_timeout(Duration::from_secs(10))
            .expect("every reader is held");
    }
    let during_write_and_reads: Vec<_> = (0..WHILE_HELD).map(|_| status()).collect();
    for (release, thread) in holders {
        drop(release);
        thread.join().unwrap();
    }
    drop(release_write);

    assert!(
        during_write.value().is_some(),
        "status while writing: {:?}",
        during_write.outcome
    );
    for answer in during_write_and_reads {
        assert!(
            answer.value().is_some(),
            "status while writing and all readers are held: {:?}",
            answer.outcome
        );
    }
    daemon.wait_for(|status| status["store"]["messages"].as_u64() == Some(total));
    fault::clear();
    let caught_up = status();
    let value = caught_up.value().expect("status answers after ingestion");
    assert_eq!(value["caught_up"], true);
    assert_eq!(value["store"]["messages"], total);
    assert_eq!(value["store"]["sessions"], 1 + SESSIONS as u64);
}

/// Status takes no reader (docs/operations.md, interactive work): with
/// every connection of the read pool held, the interactive one included,
/// status through the socket still answers within its default deadline.
#[test]
fn status_answers_while_every_reader_is_held() {
    let daemon = crate::test_daemon::start("synthetic source");
    let readers = daemon.daemon.reads.max_readers() + 1;
    let (taken, held) = std::sync::mpsc::channel();
    let releases: Vec<_> = (0..readers)
        .map(|_| {
            let daemon = std::sync::Arc::clone(&daemon.daemon);
            let taken = taken.clone();
            let (release, released) = std::sync::mpsc::channel::<()>();
            std::thread::spawn(move || {
                let limit =
                    polylogue_store::read::limit::ReadLimit::without_deadline(Default::default());
                let _reader = daemon
                    .reads
                    .checkout(polylogue_store::ConnectionClass::Interactive, &limit)
                    .unwrap();
                taken.send(()).unwrap();
                released
                    .recv()
                    .expect_err("dropping the sender releases the reader");
            });
            release
        })
        .collect();
    for _ in 0..readers {
        held.recv_timeout(std::time::Duration::from_secs(10))
            .expect("every reader is held");
    }
    let request = command_surface::RunnableRequest::new(
        "status",
        serde_json::json!({}),
        polylogue_store::user_writes::new_request_id(),
    );
    let answer = crate::client::call(&daemon.daemon.address().socket, &request).unwrap();
    drop(releases);
    let status = answer
        .value()
        .unwrap_or_else(|| panic!("{:?}", answer.outcome));
    assert_eq!(status["pid"], std::process::id());
}

/// `threads` lists each daemon thread that is doing something, with what it
/// is doing, outermost first, and how long since it made progress; a thread
/// whose work ended is not listed (docs/operations.md#status).
#[test]
fn status_lists_what_each_busy_thread_is_doing() {
    use std::sync::mpsc::channel;
    const THREAD: &str = "status-test-busy";
    let daemon = crate::test_daemon::start("synthetic source");
    let threads = || {
        let answer =
            crate::test_daemon::Call::new("status", serde_json::json!({})).answer(&daemon.daemon);
        let value = answer.value().expect("status answers").clone();
        serde_json::from_value::<crate::protocol::status::Answer>(value)
            .unwrap()
            .threads
            .into_iter()
            .find(|thread| thread.name == THREAD)
    };
    let (busy_tx, busy) = channel::<()>();
    let (finish, finish_rx) = channel::<()>();
    let (idle_tx, idle) = channel::<()>();
    let (exit, exit_rx) = channel::<()>();
    let worker = std::thread::Builder::new()
        .name(THREAD.into())
        .spawn(move || {
            {
                let _outer: polylogue_store::activity::ActivityGuard =
                    polylogue_store::activity::doing("building the index");
                let _inner: polylogue_store::activity::ActivityGuard =
                    polylogue_store::activity::doing_on("indexing", "sessions");
                busy_tx.send(()).unwrap();
                finish_rx.recv().unwrap();
            }
            idle_tx.send(()).unwrap();
            exit_rx.recv().unwrap();
        })
        .unwrap();
    busy.recv().unwrap();
    let busy = threads().expect("a busy thread is listed");
    assert_eq!(
        (
            busy.doing
                .iter()
                .map(|work| (work.what.as_str(), work.subject.as_deref()))
                .collect::<Vec<_>>(),
            busy.seconds_since_progress.is_some(),
            busy.statements,
        ),
        (
            vec![("building the index", None), ("indexing", Some("sessions"))],
            true,
            Vec::new(),
        )
    );
    finish.send(()).unwrap();
    idle.recv().unwrap();
    assert_eq!(threads(), None, "an idle thread is not listed");
    exit.send(()).unwrap();
    worker.join().unwrap();
}

#[test]
fn lasting_worker_failure_is_a_status_problem() {
    use polylogue_model::{Cause, Code, Failure};
    use polylogue_store::{
        StoreError,
        completion::{CommitEvents, CommitWait},
    };
    use std::sync::mpsc;

    let daemon = crate::test_daemon::start("synthetic source");
    for cause in [Cause::Transient, Cause::Environment] {
        let events = CommitEvents::default();
        let stop = polylogue_store::cancellation::Cancellation::default();
        let commits = CommitWait::new(events.subscribe(), &stop);
        let (sent, changed) = mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("status failure test".into())
            .spawn(move || {
                polylogue_store::activity::follow::follow(
                    "status failure test",
                    &commits,
                    || polylogue_model::Timestamp::from_unix_ms(1_700_000_000_000).unwrap(),
                    || sent.send(()).unwrap(),
                    || None,
                    || {
                        Err(StoreError::Failed(Failure::stated(
                            "",
                            cause,
                            Code::Io,
                            "synthetic worker failure",
                        )))
                    },
                )
            })
            .unwrap();
        changed.recv().unwrap();
        let state = if cause == Cause::Transient {
            "failing"
        } else {
            "halted"
        };
        let expected = format!("status failure test: {state}: synthetic worker failure");
        for reply in [
            answer(&daemon.daemon, None, false, false),
            unread(
                &daemon.daemon,
                crate::protocol::status::FiguresFrom::NotReadYet {
                    since: crate::protocol::status::NotReadSince::Start,
                },
                None,
                false,
                false,
                0,
            ),
        ] {
            let command_surface::Outcome::Degraded { value, missing } = reply.outcome else {
                panic!("worker failure must degrade status");
            };
            assert!(missing.contains(&expected), "{missing:?}");
            let worker = value
                .threads
                .iter()
                .find(|thread| thread.name == "status failure test")
                .unwrap()
                .worker
                .as_ref()
                .unwrap();
            assert_eq!(
                worker.problem("status failure test"),
                Some(expected.clone())
            );
        }
        stop.cancel();
        thread.join().unwrap();
    }
}

#[test]
fn status_summarizes_twenty_roots_and_details_are_explicit() {
    use polylogue_model::capture::{
        Accessibility, Classification, FileWalk, PatternFileCount, RootFileCounts,
    };
    let root = tempfile::tempdir().unwrap();
    let mut config = crate::test_daemon::engine_config(root.path().join("home"));
    config.captures = false;
    let runtime = crate::test_daemon::start_runtime(&root.path().join("archive"), config).unwrap();
    let d = &runtime.daemon;
    let _server = crate::daemon::server::Server::start(std::sync::Arc::clone(d)).unwrap();
    let machine = "synthetic-walk";
    let mut wait = crate::test_daemon::Call::new("status", serde_json::json!({"wait":"60s"}));
    wait.request.deadline = command_surface::Deadline::None;
    let before = crate::protocol::into_value(wait.answer(d)).unwrap();
    assert_eq!(before["caught_up"], true, "{before}");
    assert_eq!(before["sources"]["watching"], false);
    assert_eq!(before["sources"]["walks"]["state"], "not_observed");
    d.writer()
        .coverage(FileWalk {
            version: 1,
            machine: machine.into(),
            observed_at: polylogue_model::Timestamp::from_unix_ms(1_700_000_000_000).unwrap(),
            roots: (0..20)
                .map(|n| RootFileCounts {
                    origins: Vec::new(),
                    watch_errors: Vec::new(),
                    path_bytes: format!("/home/op/root-{n}").into_bytes(),
                    status: Accessibility::Accessible,
                    entries: (0..100)
                        .map(|p| PatternFileCount {
                            class: if p == 99 {
                                Classification::Unrecognized
                            } else {
                                Classification::Collected
                            },
                            pattern: format!("pattern-{p}/**"),
                            origin: (p == 0).then(|| "synthetic-origin".to_owned()),
                            reason: None,
                            example: (p == 99).then(|| "novel.xyz".to_owned()),
                            files: 1,
                            bytes: 10,
                            newest_mtime_ms: None,
                        })
                        .collect(),
                    unstored: 0,
                    unavailable_paths: Vec::new(),
                })
                .collect(),
        })
        .unwrap();
    let mut wait = crate::test_daemon::Call::new(
        "status",
        serde_json::json!({"wait":"60s", "after_changes":before["changes"]}),
    );
    wait.request.deadline = command_surface::Deadline::None;
    let caught_up = crate::protocol::into_value(wait.answer(d)).unwrap();
    assert_eq!(caught_up["caught_up"], true, "{caught_up}");
    assert_eq!(
        caught_up["sources"]["walks"]["machines"][0]["machine"],
        machine
    );
    d.status.update(|status| {
        status.last_report.archive_write = polylogue_store::ArchiveWriteWork {
            blobs_prepared: 1,
            decoded_bytes_prepared: 512,
            blob_catalog_lookups: 1,
            blob_catalog_commits: 1,
            capture_commits: 1,
            ..Default::default()
        };
    });
    let request = |details| {
        crate::test_daemon::Call::new("status", serde_json::json!({"details":details})).answer(d)
    };
    // The size of the answer is under test, not its read deadline: a loaded
    // host must not turn this into a deadline refusal.
    let mut params = crate::mcp::tests::tool_call("status", serde_json::json!({}), "status-size");
    params["arguments"]["deadline"] = serde_json::Value::Null;
    let mcp = crate::mcp::tests::call_params(d.archive.paths(), params).unwrap();
    // On failure, the size of each part says what to shorten.
    let parts = || -> String {
        let value: serde_json::Value = serde_json::from_str(&mcp).unwrap_or_default();
        let mut sizes: Vec<(usize, String)> = value
            .as_object()
            .into_iter()
            .flatten()
            .map(|(key, part)| (part.to_string().len(), key.clone()))
            .collect();
        sizes.sort_unstable_by(|a, b| b.cmp(a));
        format!("{sizes:?}")
    };
    assert!(
        mcp.chars().count() < 8000,
        "{} MCP text characters: {}",
        mcp.chars().count(),
        parts()
    );
    let default = request(false);
    let text = serde_json::to_string(&default).unwrap();
    assert!(
        text.chars().count() < 8000,
        "{} characters",
        text.chars().count()
    );
    let value = default.value().unwrap();
    let compact = &value["sources"]["walks"]["machines"][0];
    assert!(value["last_report"].get("archive_write").is_none());
    assert_eq!(compact["roots"][19]["path"], "/home/op/root-19");
    assert_eq!(compact["roots"][0]["collected"], 99);
    assert_eq!(compact["roots"][0]["unrecognized"], 1);
    assert!(compact["roots"][0].get("entries").is_none());
    assert_eq!(
        compact["roots"][0]["origins"],
        serde_json::json!(["synthetic-origin"])
    );
    let details = request(true);
    let value = details.value().unwrap();
    assert_eq!(
        value["last_report"]["archive_write"]["decoded_bytes_prepared"],
        512
    );
    assert!(
        value["flight"]["background"]
            .as_array()
            .unwrap()
            .iter()
            .any(|entry| entry["thread"] == "polylogue-loop")
    );
    let detailed = &value["sources"]["walks"]["machines"][0];
    assert_eq!(detailed["roots"][0]["entries"][99]["example"], "novel.xyz");
    assert_eq!(
        detailed["roots"][19]["entries"][99]["pattern"],
        "pattern-99/**"
    );

    let mut store = d.reads.reader().unwrap().status().unwrap();
    store.unused = vec![("synthetic:field".into(), 2)];
    store.unused_fields = 1;
    let compact = crate::protocol::status::Store::from_snapshot(store.clone(), false);
    let detailed = crate::protocol::status::Store::from_snapshot(store, true);
    assert!(compact.unused.is_empty());
    assert_eq!(compact.unused_fields, 1);
    assert_eq!(detailed.unused, [("synthetic:field".into(), 2)]);
}

#[test]
fn unavailable_source_observation_leaves_a_settled_archive_readable() {
    let root = tempfile::tempdir().unwrap();
    let archive = root.path().join("archive");
    // A directory in place of the optional file makes its read fail even
    // under a privileged test user.
    std::fs::create_dir_all(polylogue_store::paths::HomePaths::of(&archive).run_state()).unwrap();
    let mut config = crate::test_daemon::engine_config(root.path().join("home"));
    config.captures = false;
    let runtime = crate::test_daemon::start_runtime(&archive, config).unwrap();
    let d = &runtime.daemon;
    let _server = crate::daemon::server::Server::start(std::sync::Arc::clone(d)).unwrap();
    let mut wait = crate::test_daemon::Call::new("status", serde_json::json!({"wait":"60s"}));
    wait.request.deadline = command_surface::Deadline::None;
    let reply = wait.answer(d);
    let command_surface::Outcome::Degraded { value, missing } = reply.outcome else {
        panic!("expected an unavailable source observation: {reply:?}");
    };
    assert_eq!(value["caught_up"], true, "{value}");
    assert_eq!(value["store"]["stored_bytes"], 0);
    assert!(value.get("totals_error").is_none());
    assert_eq!(value["sources"]["walks"]["state"], "unavailable");
    assert!(
        missing
            .iter()
            .any(|reason| reason.starts_with("source walks:"))
    );
}

#[test]
fn status_names_update_errors_and_failed_snapshot_parts() {
    let daemon = crate::test_daemon::start("synthetic source");
    let d = &daemon.daemon;
    let mut snapshot = Snapshot::read(d, &d.reads.reader().unwrap(), 0);
    snapshot.notices = Err("synthetic notices read failed".into());
    snapshot.source_walks = Ok([d.config.identity.machine.clone(), "other-machine".into()]
        .into_iter()
        .map(|machine| polylogue_model::capture::FileWalk {
            version: 1,
            machine,
            observed_at: polylogue_model::Timestamp::from(d.clock.now()),
            roots: vec![polylogue_model::capture::RootFileCounts {
                origins: Vec::new(),
                watch_errors: Vec::new(),
                path_bytes: b"/home/op/root".to_vec(),
                status: polylogue_model::capture::Accessibility::Unavailable,
                entries: Vec::new(),
                unstored: 0,
                unavailable_paths: Vec::new(),
            }],
        })
        .collect());
    *d.status_snapshot.latest.locked() = LatestSnapshot::Read(std::sync::Arc::new(snapshot));
    d.status.update(|s| {
        s.last_report.unreadable_roots = vec!["/home/op/root".into()];
        s.last_report.errors = vec![polylogue_model::Failure::stated(
            "source root /home/op/root",
            polylogue_model::Cause::Environment,
            polylogue_model::Code::Io,
            "permission denied",
        )]
    });
    let answer = answer(d, None, false, false);
    assert_eq!(answer.exit_code(), 5);
    let command_surface::Outcome::Degraded { value, missing } = answer.outcome else {
        panic!("expected degraded status");
    };
    assert_eq!(
        missing,
        [
            "source root /home/op/root: permission denied",
            "notices: synthetic notices read failed"
        ]
    );
    assert_eq!(value.headline.problems, missing);
    assert_eq!(value.loop_status.last_report.unreadable_roots.len(), 1);
    let crate::protocol::status::SourceWalks::Observed { machines: roots } =
        value.sources.unwrap().walks
    else {
        panic!("expected observed roots");
    };
    assert_eq!(
        roots[0].roots[0].error.as_deref(),
        Some("source root /home/op/root: permission denied")
    );
    assert_eq!(roots[1].roots[0].error, None);
    assert!(
        matches!(value.notices, Some(crate::protocol::status::Notices::Unavailable { error }) if error == "synthetic notices read failed")
    );
}

#[test]
fn status_keeps_a_root_error_until_a_scan_finds_the_root_readable() {
    use std::os::unix::fs::PermissionsExt;
    let daemon = crate::test_daemon::start_with_sources_and_workers(
        "synthetic source",
        &|home| {
            std::fs::create_dir_all(home.join(".codex")).unwrap();
        },
        0,
        2,
    );
    let d = &daemon.daemon;
    let root = daemon.home.join(".claude");
    std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o000)).unwrap();
    daemon.wait_for(|status| {
        status["last_report"]["unreadable_roots"]
            .as_array()
            .is_some_and(|paths| paths.iter().any(|path| path.as_str() == root.to_str()))
    });
    for n in 0..4 {
        let result = crate::test_daemon::Call::new("status", serde_json::json!({})).answer(d);
        assert_eq!(result.exit_code(), 5, "{result:?}");
        let words = crate::protocol::notes(&result)
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join("; ");
        assert!(
            words.contains(&root.display().to_string())
                && words.to_lowercase().contains("permission denied"),
            "{words}"
        );
        let value = result.value().unwrap();
        let roots = value["sources"]["walks"]["machines"][0]["roots"]
            .as_array()
            .unwrap();
        let observed = roots
            .iter()
            .find(|item| item["path"].as_str() == root.to_str())
            .unwrap();
        assert!(
            observed["error"]
                .as_str()
                .unwrap()
                .to_lowercase()
                .contains("permission denied")
        );
        let before = value["times_idle"].as_u64().unwrap();
        std::fs::write(
            daemon.home.join(format!(".codex/unrecognized-{n}")),
            "synthetic file",
        )
        .unwrap();
        daemon.wait_for(|status| {
            status["times_idle"]
                .as_u64()
                .is_some_and(|passes| passes > before)
        });
    }
    std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700)).unwrap();
    daemon.wait_for(|status| {
        status["last_report"]["errors"] == serde_json::json!([])
            && status["last_report"]["unreadable_roots"] == serde_json::json!([])
    });
    let result = crate::test_daemon::Call::new("status", serde_json::json!({})).answer(d);
    assert_eq!(result.exit_code(), 0, "{result:?}");
}

#[test]
fn revisions_drive_declined_are_a_note_and_a_lost_authorization_is_a_problem() {
    let mut daemon = crate::test_daemon::start("synthetic source");
    drive_was_set_up(&mut daemon);
    let mut request = crate::test_daemon::Call::new("status", serde_json::json!({"wait":"60s"}));
    request.request.deadline = command_surface::Deadline::None;
    let reply = request.answer(&daemon.daemon);
    assert_eq!(reply.exit_code(), 5, "{reply:?}");
    assert_eq!(
        reply
            .envelope
            .notes
            .iter()
            .map(|note| note.as_str())
            .collect::<Vec<_>>(),
        ["Drive declined to serve 2 historical AI Studio prompt revisions"]
    );
    let (value, problems) = crate::test_answers::degraded(reply);
    assert_eq!(value["caught_up"], true, "{value}");
    assert_eq!(
        value["sources"]["drive_revisions"],
        serde_json::json!({"state":"observed", "undownloadable":2}),
    );
    assert_eq!(
        problems,
        [
            "AI Studio through Drive is no longer authorized; run `polylogue install drive` to go on collecting it"
        ]
    );
}

/// The files that could not be parsed are one line: a single file with its
/// path and reason, several with their count and the newest.
#[test]
fn files_that_could_not_be_parsed_are_one_problem() {
    use polylogue_store::read::{FailedChain, FileCount, FileCounts, FileState};
    let counts = |rows: &[(&str, FileState, u64)]| FileCounts {
        counts: rows
            .iter()
            .map(|(origin, state, count)| FileCount {
                origin: (*origin).into(),
                state: *state,
                count: *count,
                bytes: 1,
            })
            .collect(),
        ..Default::default()
    };
    let newest = FailedChain {
        input: "i1".into(),
        path: Some("/home/op/a.jsonl".into()),
        detail: "no session id".into(),
    };
    assert_eq!(
        file_problems(&counts(&[("codex", FileState::Failed, 1)]), Some(&newest)),
        [
            "1 codex file could not be parsed: /home/op/a.jsonl: no session id; it is parsed again when the file or its reader changes"
        ]
    );
    assert_eq!(
        file_problems(
            &counts(&[
                ("claude-code", FileState::Failed, 1_200),
                ("codex", FileState::Failed, 2),
                ("codex", FileState::Refused, 1),
            ]),
            Some(&newest)
        ),
        [
            "1,203 files could not be parsed (1,200 claude-code, 3 codex), the newest /home/op/a.jsonl: no session id; they are parsed again when the file or its reader changes"
        ]
    );
    // Its state is read again: nothing is failed now.
    assert!(file_problems(&counts(&[]), Some(&newest)).is_empty());
}

/// The snapshot follows commits on a cadence, not after each one: commits
/// that come right after a read wait for one pause after that read ended,
/// however many there are, four times the read's length, at least a second
/// unless a caller waits for them, and at most `REFRESH_GAP`; none is owed while the snapshot shows every commit
/// (docs/operations.md#status).
#[test]
fn commits_after_a_snapshot_read_wait_for_a_pause_in_proportion_to_the_read() {
    let daemon = crate::test_daemon::start("synthetic source");
    let d = &daemon.daemon;
    let snapshot = StatusSnapshot::default();
    assert!(
        snapshot
            .due_at(0)
            .is_some_and(|at| at <= std::time::Instant::now())
    );

    let commits = d.writer().commits_made();
    snapshot.refresh(d, &d.reads.reader().unwrap(), commits);
    let ended = std::time::Instant::now();
    assert_eq!(snapshot.due_at(commits), None);
    let first = snapshot.due_at(commits + 1).unwrap();
    assert!(first <= ended + REFRESH_GAP);
    for burst in 2..=50 {
        assert_eq!(snapshot.due_at(commits + burst), Some(first));
    }

    let end = std::time::Instant::now();
    let read_of = |took| {
        *snapshot.read_end.lock().unwrap() = Some((end, took));
        snapshot.due_at(commits + 1).unwrap()
    };
    assert_eq!(
        read_of(std::time::Duration::from_millis(30)),
        end + std::time::Duration::from_secs(1)
    );
    assert_eq!(
        read_of(std::time::Duration::from_millis(500)),
        end + std::time::Duration::from_secs(2)
    );
    assert_eq!(
        read_of(std::time::Duration::from_secs(2)),
        end + REFRESH_GAP
    );

    // Commits the snapshot shows change nothing; one it lacks lifts only the
    // pause of a second.
    snapshot.want(commits);
    assert_eq!(
        read_of(std::time::Duration::from_millis(30)),
        end + std::time::Duration::from_secs(1)
    );
    snapshot.want(commits + 1);
    assert_eq!(
        read_of(std::time::Duration::from_millis(30)),
        end + std::time::Duration::from_millis(120)
    );
    assert_eq!(
        read_of(std::time::Duration::from_secs(2)),
        end + REFRESH_GAP
    );
    // Read again, it shows them, and the next commit waits as before.
    snapshot.refresh(d, &d.reads.reader().unwrap(), commits + 1);
    *snapshot.read_end.lock().unwrap() = Some((end, std::time::Duration::from_millis(30)));
    assert_eq!(
        snapshot.due_at(commits + 2),
        Some(end + std::time::Duration::from_secs(1))
    );
}

fn stage(name: &str, ended: bool) -> polylogue_store::activity::Stage {
    let at = polylogue_model::Timestamp::from_unix_ms(1_000).expect("time");
    polylogue_store::activity::Stage {
        name: name.into(),
        started: Some(at),
        ended: ended.then_some(at),
        ..Default::default()
    }
}

/// Each piece of work is one row: the running stage of its name, with what
/// replies lack until it ends, or a row of its own when none runs. A fill
/// from empty is said once, by parsing.
#[test]
fn what_replies_lack_stands_with_the_work_that_ends_it() {
    let missing = [
        Missing::files(MissingKind::FilesNotRead, "codex", 3),
        Missing::files(MissingKind::FilesNotRead, "claude-code", 4),
        Missing::files(MissingKind::FilesNotRead, "hook-spool", 5),
        Missing::new(MissingKind::FilesBeingCounted),
    ];
    let snapshot = StatusSnapshot::default();
    let rows = |filling| {
        let running = vec![stage(stages::PARSING, true), stage(stages::PARSING, false)];
        let rows = snapshot.work(running, &missing, filling, 1_000);
        rows.into_iter()
            .map(|row| {
                let lacking = row.missing.iter().map(|item| (item.kind, item.count));
                (row.name, row.ended.is_some(), lacking.collect())
            })
            .collect::<Vec<(String, bool, Vec<_>)>>()
    };
    let row = |name: &str, ended, lacking| (name.to_owned(), ended, lacking);
    let hooks = || {
        row(
            stages::PARSING_HOOKS,
            false,
            vec![(MissingKind::FilesNotRead, Some(5))],
        )
    };
    assert_eq!(
        rows(false),
        [
            row(stages::PARSING, true, Vec::new()),
            row(
                stages::PARSING,
                false,
                vec![(MissingKind::FilesNotRead, Some(7))]
            ),
            hooks(),
            row(
                stages::CAPTURE_FACTS,
                false,
                vec![(MissingKind::FilesBeingCounted, None)]
            ),
        ]
    );
    assert_eq!(
        rows(true),
        [
            row(stages::PARSING, true, Vec::new()),
            row(
                stages::PARSING,
                false,
                vec![(MissingKind::IndexBuilding, Some(7))]
            ),
            hooks(),
        ]
    );
}

#[test]
fn a_running_stage_shows_each_ended_part_name_once() {
    let mut running = stage("importing", false);
    for _ in 0..116 {
        running.children.push(stage("reading the file", true));
        running.children.push(stage("summarizing", true));
    }
    running.children.push(stage("reading the file", false));
    let shown = shown_work(vec![running.clone()], false);
    let names: Vec<_> = shown[0]
        .children
        .iter()
        .map(|child| (child.name.as_str(), child.ended.is_some()))
        .collect();
    assert_eq!(
        names,
        [
            ("reading the file", true),
            ("summarizing", true),
            ("reading the file", false)
        ]
    );
    assert_eq!(shown_work(vec![running], true)[0].children.len(), 233);
}

/// `status --wait` for a change made only after an index replacement
/// answers on that change, not at its wait's end.
#[test]
fn a_status_wait_across_an_index_replacement_answers_on_a_later_commit() {
    use crate::test_daemon::Call;
    use serde_json::json;
    use std::time::{Duration, Instant};

    let daemon = crate::test_daemon::start("synthetic source");
    let d = &daemon.daemon;
    let mut first = Call::new("status", json!({"wait":"60s"}));
    first.request.deadline = command_surface::Deadline::None;
    let before = crate::protocol::into_value(first.answer(d)).unwrap();
    let mut rebuild = Call::new("rebuild-index", json!({}));
    rebuild.request.deadline = command_surface::Deadline::None;
    crate::test_answers::ok(rebuild.answer(d));
    let mut settled = Call::new("status", json!({"wait":"60s"}));
    settled.request.deadline = command_surface::Deadline::None;
    let settled = crate::protocol::into_value(settled.answer(d)).unwrap();
    assert!(
        settled["changes"].as_u64() >= before["changes"].as_u64(),
        "{settled}"
    );
    std::thread::scope(|scope| {
        let started = Instant::now();
        let waiting = scope.spawn(|| {
            let mut wait = Call::new(
                "status",
                json!({"wait":"60s", "after_changes":settled["changes"]}),
            );
            wait.request.deadline = command_surface::Deadline::None;
            crate::protocol::into_value(wait.answer(d)).unwrap()
        });
        std::thread::sleep(Duration::from_millis(200));
        std::fs::write(
            daemon.home.join(".claude/projects/-p/s2.jsonl"),
            polylogue_testkit::claude_user("u2", "s2", "after the replacement"),
        )
        .unwrap();
        let answer = waiting.join().unwrap();
        assert!(
            answer["changes"].as_u64() > settled["changes"].as_u64(),
            "{answer}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(30),
            "status waited out its wait: {answer}"
        );
    });
}

/// `--details` reports each budgeted component against its fixed size and
/// the process's own memory; a plain status leaves it out
/// (docs/operations.md#memory).
#[test]
fn status_details_report_memory_against_the_fixed_sizes() {
    let daemon = crate::test_daemon::start("synthetic source");
    let status = |details: bool| {
        let answer =
            crate::test_daemon::Call::new("status", serde_json::json!({ "details": details }))
                .answer(&daemon.daemon);
        let value = answer.value().expect("status answers").clone();
        serde_json::from_value::<crate::protocol::status::Answer>(value).unwrap()
    };
    assert_eq!(status(false).memory, None);
    let memory = status(true).memory.expect("details carry memory");
    let component = |name: &str| {
        memory
            .components
            .iter()
            .find(|component| component.name == name)
            .unwrap_or_else(|| panic!("{name} in {:?}", memory.components))
    };
    let writer = component("index writer page cache");
    assert!(
        [Some(64 << 20), Some(2 << 30)].contains(&writer.limit_bytes),
        "{writer:?}"
    );
    assert!(writer.used_bytes.is_some_and(|used| used > 0), "{writer:?}");
    assert_eq!(
        component("inputs writer page cache").limit_bytes,
        Some(32 << 20)
    );
    let parse = component("parse work in flight");
    assert_eq!(parse.limit_bytes, Some(daemon.config.bytes_in_flight));
    assert!(parse.used_bytes.is_some(), "{parse:?}");
    assert_eq!(
        component("decoded content groups").limit_bytes,
        Some(128 << 20)
    );
    assert_eq!(component("read pool page caches together").used_bytes, None);
    // The test runs on Linux, whose kernel counts the process's memory.
    assert!(
        memory
            .process
            .anonymous_bytes
            .is_some_and(|bytes| bytes > 0)
    );
}
