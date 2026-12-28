//! Stopping the daemon while its loop is working.

use polylogue_model::SessionId;
use polylogue_store::fault::{self, Action};
use std::time::{Duration, Instant};

/// One session is parsed, then five more are written together and the
/// parse of the first of them is held. A stop then discards the held
/// parse's private reading, keeps its stored bytes and starts no queued
/// work.
#[test]
fn stop_during_a_pass_keeps_committed_rows() {
    let mut daemon = crate::test_daemon::start_with_workers("before the pass", 1);
    let project = daemon.home.join(".claude/projects/-p");
    let names = ["stop-1", "stop-2", "stop-3", "stop-4", "stop-5", "stop-6"];
    fault::clear();
    fault::arm("parse", "stop-2", Action::Hold, 0, 1);
    for (i, name) in names.iter().enumerate() {
        // Each later session is older: new files are read newest first, so
        // the one worker takes them in this order. The times are in the
        // past: a time in the future counts as the moment the file was
        // read, which would order them by when each was seen.
        let text = format!("{name} ").repeat(60 - 5 * i);
        let records: String = (0..3)
            .map(|n| polylogue_testkit::claude_user(&format!("{name}-{n}"), name, &text))
            .collect();
        // Each file appears whole with its time, so it is captured once.
        let written = daemon.dir.path().join(format!("{name}.jsonl"));
        std::fs::write(&written, records).unwrap();
        std::fs::File::options()
            .write(true)
            .open(&written)
            .unwrap()
            .set_modified(
                std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000 - i as u64),
            )
            .unwrap();
        std::fs::rename(&written, project.join(format!("{name}.jsonl"))).unwrap();
        if i == 0 {
            // The first session is parsed before the others are written:
            // which of two files written together is parsed first is not
            // promised, and the test needs one parse committed before the
            // held one begins.
            let session = SessionId::parse(&format!("claude-code:{name}")).unwrap();
            let until = Instant::now() + Duration::from_secs(30);
            while daemon
                .daemon
                .reads
                .reader()
                .unwrap()
                .messages(&session, false)
                .unwrap()
                .len()
                < 3
            {
                assert!(Instant::now() < until, "the first session was not parsed");
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }
    assert!(
        fault::wait_held_within(std::time::Duration::from_secs(30)),
        "no thread reached the held point"
    );
    // What the worker handed over before the held parse is committed by the
    // writer's own threads; wait for that commit before cancelling.
    daemon.daemon.writer().flush_rows().unwrap();
    // The held parser returns once the stop is made; the stop does not wait
    // for the queued sessions.
    let _release: polylogue_store::cancellation::CancellationWake =
        daemon.daemon.archive.stop().on_cancel(fault::release);
    daemon.stop().unwrap();
    fault::clear();

    let (archive, _lock) =
        polylogue_store::Archive::open_or_create(&daemon.dir.path().join("archive")).unwrap();
    let reads = polylogue_store::ReadPool::open(&archive).unwrap();
    let reader = reads.reader().unwrap();
    for (i, name) in names.iter().enumerate() {
        let session = SessionId::parse(&format!("claude-code:{name}")).unwrap();
        let messages = reader.messages(&session, false).unwrap();
        let expected = if i == 0 { 3 } else { 0 };
        assert_eq!(
            messages.len(),
            expected,
            "{name}: only the earlier committed parse is shown"
        );
    }
    let held_path = project.join("stop-2.jsonl");
    let held = reader
        .known_input_at(
            "synthetic-machine",
            held_path.as_os_str().as_encoded_bytes(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(
        reader
            .chain_state(&held.input_id, held.chain.unwrap())
            .unwrap(),
        polylogue_model::chain::ChainState::Unparsed,
        "private parsing did not advance"
    );
    let original = std::fs::read(&held_path).unwrap();
    assert_eq!(held.stored, original.len() as u64);
    let source = reader
        .stored_chain(&held.input_id, held.chain.unwrap(), held.stored)
        .unwrap();
    assert_eq!(
        source
            .read_range(&archive.blobs().unwrap(), 0, held.stored)
            .unwrap(),
        original,
        "the held parser's read bytes stay stored unchanged"
    );
    drop(reader);
    drop(reads);
    drop(_lock);
    let mut resumed = crate::test_daemon::start_runtime(
        &daemon.dir.path().join("archive"),
        daemon.config.clone(),
    )
    .unwrap();
    let until = Instant::now() + Duration::from_secs(30);
    loop {
        let reader = resumed.daemon.reads.reader().unwrap();
        let all_complete = names.iter().enumerate().all(|(i, name)| {
            let session = SessionId::parse(&format!("claude-code:{name}")).unwrap();
            let messages = reader.messages(&session, false).unwrap();
            let text = format!("{name} ").repeat(60 - 5 * i);
            messages.len() == 3 && messages.iter().all(|message| message.text() == text)
        });
        if all_complete {
            break;
        }
        assert!(
            Instant::now() < until,
            "restart did not complete each source exactly once"
        );
        std::thread::yield_now();
    }
    resumed.shutdown().unwrap();
}

/// The daemon can read a committed part of a populated archive while
/// other recorded chains are pending, and retains that part across a stop.
#[test]
fn missing_index_serves_committed_rows_during_replay_and_resumes_them() {
    use crate::test_daemon;
    use polylogue_model::missing::{Missing, MissingKind};
    use serde_json::json;

    let mut original = test_daemon::start_with_sources_and_workers(
        "first needle",
        &|home| {
            std::fs::write(
                home.join(".claude/projects/-p/second.jsonl"),
                polylogue_testkit::claude_user("second-message", "second", "second needle"),
            )
            .unwrap();
        },
        1,
        1,
    );
    original.stop().unwrap();
    let root = original.dir.path().join("archive");
    polylogue_testkit::delete_index(&root);
    let mut config = original.config.clone();
    config.captures = false;

    fault::clear();
    fault::arm("parse", "", Action::Hold, 1, 1);
    let mut runtime = crate::daemon::service::start(
        crate::config::Config::for_test(&config, &root),
        config.clone(),
        polylogue_engine::Lifetime::UntilStopped,
        Vec::new(),
        &Default::default(),
    )
    .unwrap();
    let _release: polylogue_store::cancellation::CancellationWake =
        runtime.daemon.archive.stop().on_cancel(fault::release);
    assert!(fault::wait_held_within(Duration::from_secs(30)));
    let ids = ["claude-code:s1", "claude-code:second"].map(|id| SessionId::parse(id).unwrap());
    let deadline = Instant::now() + Duration::from_secs(30);
    let (instance, visible) = loop {
        let reader = runtime.daemon.reads.reader().unwrap();
        let visible: Vec<_> = ids
            .iter()
            .filter(|id| !reader.messages(id, false).unwrap().is_empty())
            .collect();
        // Until this run has counted the stored files, the counts are the
        // ones stored before the restart. The index fills from empty, so
        // one item stands for the files not parsed yet (docs/query.md,
        // Replies).
        let counted = |missing: &[Missing]| {
            missing
                .iter()
                .any(|item| item.kind == MissingKind::IndexBuilding && item.count == Some(1))
        };
        if let [visible] = visible.as_slice()
            && counted(&runtime.daemon.missing(&reader).unwrap())
        {
            drop(reader);
            let reply = test_daemon::call(
                &runtime.daemon,
                "rows",
                json!({"selection": "sessions where needle since:2026-03-01"}),
            );
            if let Some(data) = reply.value()
                && data["reply"]["rows"]
                    .as_array()
                    .is_some_and(|rows| rows.len() == 1)
            {
                assert_eq!(reply.exit_code(), 5, "{reply:?}");
                let reader = runtime.daemon.reads.reader().unwrap();
                break (reader.read_position().unwrap().index_instance, *visible);
            }
        }
        assert!(
            Instant::now() < deadline,
            "committed rows did not appear in the date-filtered search: {visible:?}"
        );
        std::thread::yield_now();
    };
    runtime.shutdown().unwrap();
    fault::clear();
    let mut resumed = test_daemon::start_runtime(&root, config).unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let reader = resumed.daemon.reads.reader().unwrap();
        assert_eq!(reader.read_position().unwrap().index_instance, instance);
        assert_eq!(reader.messages(visible, false).unwrap().len(), 1);
        if ids
            .iter()
            .all(|id| reader.messages(id, false).unwrap().len() == 1)
        {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "the remaining reading did not resume"
        );
        std::thread::yield_now();
    }
    resumed.shutdown().unwrap();
}

/// While an old file still waits to be parsed, a list of recent messages is
/// whole; one that reaches back to the file's time is not, and neither is a
/// list of sessions, which an older file can join.
#[test]
fn recent_messages_are_whole_while_an_older_file_waits() {
    use crate::test_daemon;
    use serde_json::json;

    let mut original = test_daemon::start_with_sources_and_workers(
        "first needle",
        &|home| {
            let path = home.join(".claude/projects/-p/old.jsonl");
            std::fs::write(
                &path,
                polylogue_testkit::claude_user("old-message", "old", "old needle"),
            )
            .unwrap();
            let written = std::time::UNIX_EPOCH + Duration::from_secs(1_767_225_600);
            std::fs::File::options()
                .write(true)
                .open(&path)
                .unwrap()
                .set_times(std::fs::FileTimes::new().set_modified(written))
                .unwrap();
        },
        1,
        1,
    );
    original.stop().unwrap();
    let root = original.dir.path().join("archive");
    polylogue_testkit::delete_index(&root);
    let mut config = original.config.clone();
    config.captures = false;

    fault::clear();
    fault::arm("parse", "", Action::Hold, 1, 1);
    let mut runtime = crate::daemon::service::start(
        crate::config::Config::for_test(&config, &root),
        config,
        polylogue_engine::Lifetime::UntilStopped,
        Vec::new(),
        &Default::default(),
    )
    .unwrap();
    let _release: polylogue_store::cancellation::CancellationWake =
        runtime.daemon.archive.stop().on_cancel(fault::release);
    assert!(fault::wait_held_within(Duration::from_secs(30)));
    let ask = |selection: &str| {
        let reply = test_daemon::call(&runtime.daemon, "rows", json!({"selection": selection}));
        let rows = reply
            .value()
            .and_then(|data| data["reply"]["rows"].as_array().map(Vec::len));
        (reply.exit_code(), rows, format!("{reply:?}"))
    };
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let (code, rows, said) = ask("messages where since:2026-03-01");
        if code == 0 && rows == Some(1) {
            assert!(
                said.contains("older files are still being parsed"),
                "{said}"
            );
            break;
        }
        assert!(Instant::now() < deadline, "never whole: {said}");
        std::thread::yield_now();
    }
    for partial in [
        "messages where since:2025-12-01",
        "sessions where since:2026-03-01",
    ] {
        let (code, _, said) = ask(partial);
        assert_eq!(code, 5, "{partial}: {said}");
    }
    runtime.shutdown().unwrap();
    fault::clear();
}

/// A new archive submits captures newest first across tools and serves
/// already completed reads while the declared parent's parse is held.
#[test]
fn a_new_archive_shows_files_newest_first_whatever_tool_wrote_them() {
    use polylogue_model::read::{
        Card, Format, ItemKind, ReadBudget, ReadDelivery, ReadOptions, View,
    };
    use serde_json::json;
    use std::fs::{File, FileTimes};
    use std::time::UNIX_EPOCH;

    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let project = home.join(".claude/projects/-p");
    let chats = home.join(".gemini/tmp/project/chats");
    let rollouts = home.join(".codex/archived_sessions");
    let cwd = home.join("project");
    for parent in [&project, &chats, &rollouts, &cwd] {
        std::fs::create_dir_all(parent).unwrap();
    }
    let write_at = |path: &std::path::Path, bytes: &[u8], seconds| {
        std::fs::write(path, bytes).unwrap();
        File::open(path)
            .unwrap()
            .set_times(FileTimes::new().set_modified(UNIX_EPOCH + Duration::from_secs(seconds)))
            .unwrap();
    };
    let claude = |name: &str, session: &str, modified, text: &str| {
        let mut record: serde_json::Value =
            serde_json::from_str(&polylogue_testkit::claude_user(name, session, text)).unwrap();
        record["cwd"] = json!(cwd);
        write_at(
            &project.join(format!("{name}.jsonl")),
            format!("{record}\n").as_bytes(),
            modified,
        );
    };
    for (name, modified, text) in [
        ("claude-new", 4, "recent needle".to_owned()),
        ("claude-old", 3, "older text ".repeat(512)),
    ] {
        claude(name, name, modified, &text);
    }
    for (name, modified, text) in [
        ("gemini-new", 2, "recent needle"),
        ("gemini-old", 1, "earlier conversation"),
    ] {
        let file = format!(
            r#"{{"sessionId":"{name}","projectHash":"abc","startTime":"2026-03-14T18:01:43Z",
                "lastUpdated":"2026-03-14T18:01:43Z","messages":[{{"id":"{name}",
                "timestamp":"2026-03-14T18:01:43Z","type":"user",
                "content":[{{"text":"{text}"}}]}}]}}"#
        );
        write_at(
            &chats.join(format!("session-{name}.json")),
            file.as_bytes(),
            modified,
        );
    }
    for (name, modified) in [("codex-new", 3), ("codex-next", 2), ("codex-old", 1)] {
        let message = json!({"type":"response_item","payload":{
            "type":"message","role":"user","content":[{"type":"input_text","text":"rollout text"}]
        }});
        let mut metadata = json!({"type":"session_meta","payload":{"id":name,"cwd":cwd}});
        if name == "codex-new" {
            metadata["payload"]["forked_from_id"] = json!("codex-old");
        }
        let bytes = format!("{metadata}\n{message}\n");
        let packed = zstd::stream::encode_all(bytes.as_bytes(), 1).unwrap();
        write_at(
            &rollouts.join(format!("rollout-{name}.jsonl.zst")),
            &packed,
            modified,
        );
    }

    let root = dir.path().join("archive");
    let mut engine = crate::test_daemon::engine_config(home);
    engine.workers = 1;
    fault::clear();
    let startup_files = [
        ("claude-new.jsonl", 4),
        ("claude-old.jsonl", 3),
        ("rollout-codex-new.jsonl.zst", 3),
        ("session-gemini-new.json", 2),
        ("rollout-codex-next.jsonl.zst", 2),
        ("session-gemini-old.json", 1),
        ("rollout-codex-old.jsonl.zst", 1),
    ];
    for (name, _) in startup_files {
        fault::arm("capture.writer_taken", name, Action::Record, 0, 1);
    }
    // Hold the parent itself to observe the fork before its parent is
    // published. Capture order is checked separately below.
    fault::arm("parse", "rollout-codex-old", Action::Hold, 0, 1);
    let mut runtime = crate::daemon::service::start(
        crate::config::Config::for_test(&engine, &root),
        engine,
        polylogue_engine::Lifetime::UntilStopped,
        Vec::new(),
        &Default::default(),
    )
    .unwrap();
    let release = fault::ReleaseOnDrop;
    assert!(fault::wait_held_within(Duration::from_secs(30)));
    // What the worker handed over before the held parse is stored and
    // committed by the writer's own threads; wait for them, not the pool.
    runtime.daemon.writer().flush_rows().unwrap();
    let reader = runtime.daemon.reads.reader().unwrap();
    for (id, shown) in [
        ("claude-code:claude-new", 1),
        ("claude-code:claude-old", 1),
        ("codex:codex-new", 1),
        ("codex:codex-old", 0),
    ] {
        let id = SessionId::parse(id).unwrap();
        assert_eq!(reader.messages(&id, false).unwrap().len(), shown, "{id}");
    }
    let gemini_messages = |id| {
        reader
            .messages(&SessionId::parse(id).unwrap(), false)
            .unwrap()
    };
    assert!(
        gemini_messages("gemini-cli:gemini-old").is_empty()
            || gemini_messages("gemini-cli:gemini-new").len() == 1,
        "the older Gemini export appeared before the newer one"
    );
    let codex_new = SessionId::parse("codex:codex-new").unwrap();
    assert!(
        reader
            .lineage_root(&codex_new)
            .unwrap()
            .unwrap()
            .root_pending
    );
    let position = reader.read_position().unwrap();
    drop(reader);
    let tree = crate::test_answers::read(
        crate::test_daemon::read_call(polylogue_reading::ReadRequest {
            start: Default::default(),
            references: None,
            accepted_question: None,
            fixed_run: None,
            target: format!("session:{codex_new}"),
            options: ReadOptions {
                view: View::Tree,
                ..ReadOptions::default()
            },
            delivery: ReadDelivery::Page,
            format: Format::Json,
            budget: ReadBudget::Tokens(60),
            alternates: Vec::new(),
            cursor: None,
        })
        .answer(&runtime.daemon),
    );
    assert_eq!(
        tree.snapshot.read_position.index_instance,
        position.index_instance
    );
    assert!(!tree.snapshot.missing.is_empty());
    assert!(tree.document.items.iter().any(|item| matches!(
        &item.kind, ItemKind::Card { card } if matches!(
            card.as_ref(),
            Card::LinkNode { reference, lineage: None, .. } if reference == "session:codex:codex-old"
        )
    )));
    let next_tree_page = tree
        .document
        .footer
        .next
        .expect("the fork is on the next page");
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let reply = crate::test_daemon::call(
            &runtime.daemon,
            "rows",
            json!({"selection": "sessions where needle since:2026-03-01"}),
        );
        if let Some(rows) = reply
            .value()
            .and_then(|value| value["reply"]["rows"].as_array())
            && rows.iter().any(|row| row["id"] == "claude-code:claude-new")
        {
            assert!(
                (1..=2).contains(&rows.len())
                    && rows.iter().all(|row| matches!(
                        row["id"].as_str(),
                        Some("claude-code:claude-new" | "gemini-cli:gemini-new")
                    )),
                "{reply:?}"
            );
            assert_eq!(reply.exit_code(), 5, "{reply:?}");
            break;
        }
        assert!(Instant::now() < deadline, "{reply:?}");
        std::thread::yield_now();
    }

    // Ask through the same step the startup hook sends. The brief covers
    // the directory's committed rows while an older file's parse is held.
    loop {
        let reply = crate::test_daemon::call(
            &runtime.daemon,
            "rows",
            json!({"steps": [{"verb": "brief", "cwd": cwd, "source": "startup"}]}),
        );
        if let Some(value) = reply.value() {
            let brief = &value["reply"]["steps"][0]["outcome"]["reply"]["reply"];
            let refs = &brief["prepared"]["refs"];
            if refs.as_array().is_some_and(|refs| {
                refs.contains(&json!("session:claude-code:claude-new"))
                    && refs.contains(&json!("session:codex:codex-new"))
            }) {
                let coverage: crate::brief::BriefArchiveScope =
                    serde_json::from_value(brief["coverage"].clone()).unwrap();
                assert_eq!(coverage.position.index_instance, position.index_instance);
                assert!(coverage.position.index >= position.index);
                assert!(!coverage.missing.is_empty(), "{brief}");
                assert!(
                    brief["prepared"]["text"]
                        .as_str()
                        .unwrap()
                        .contains("The archive has not caught up yet"),
                    "{brief}"
                );
                assert!(
                    !refs
                        .as_array()
                        .unwrap()
                        .contains(&json!("session:codex:codex-old"))
                );
                break;
            }
        }
        assert!(Instant::now() < deadline, "{reply:?}");
        std::thread::yield_now();
    }

    claude("claude-late", "claude-new", 5, "late recent needle");
    drop(release);
    let deadline = Instant::now() + Duration::from_secs(30);
    let claude_new = SessionId::parse("claude-code:claude-new").unwrap();
    let codex_old = SessionId::parse("codex:codex-old").unwrap();
    loop {
        let reader = runtime.daemon.reads.reader().unwrap();
        assert_eq!(
            reader.read_position().unwrap().index_instance,
            position.index_instance
        );
        if [
            "claude-code:claude-old",
            "gemini-cli:gemini-new",
            "gemini-cli:gemini-old",
            "codex:codex-next",
            "codex:codex-old",
        ]
        .iter()
        .all(|id| {
            reader
                .messages(&SessionId::parse(id).unwrap(), false)
                .unwrap()
                .len()
                == 1
        }) && reader
            .messages(&claude_new, false)
            .unwrap()
            .iter()
            .any(|message| message.text() == "late recent needle")
        {
            assert_eq!(reader.messages(&claude_new, false).unwrap().len(), 2);
            let lineage = reader.lineage_root(&codex_new).unwrap().unwrap();
            assert_eq!(lineage.root.as_ref(), Some(&codex_old));
            assert!(!lineage.root_pending);
            break;
        }
        assert!(
            Instant::now() < deadline,
            "known older or newly arriving files did not become readable"
        );
        std::thread::yield_now();
    }
    // Filling the already recorded parent's transcript updates lineage without
    // moving the fork's position in the tree.
    let resumed = crate::test_answers::read(
        crate::test_daemon::Call::from_request(&next_tree_page.request).answer(&runtime.daemon),
    );
    assert_eq!(
        resumed.snapshot.read_position.index_instance,
        position.index_instance
    );
    assert!(resumed.snapshot.read_position.index > tree.snapshot.read_position.index);
    assert_eq!(resumed.document.footer.position, Some(1));
    assert!(resumed.document.items.iter().any(|item| matches!(
        &item.kind, ItemKind::Card { card } if matches!(
            card.as_ref(),
            Card::LinkNode { reference, lineage: Some(lineage), .. }
                if reference == "session:codex:codex-new"
                    && lineage.root.as_ref() == Some(&codex_old)
                    && !lineage.root_pending
        )
    )));
    runtime.shutdown().unwrap();
    let captures = fault::recorded("capture.writer_taken");
    let order: Vec<_> = captures
        .iter()
        .map(|(path, _)| {
            startup_files
                .iter()
                .find(|(name, _)| std::path::Path::new(path).ends_with(name))
                .unwrap()
                .1
        })
        .collect();
    assert_eq!(order, [4, 3, 3, 2, 2, 1, 1], "{captures:?}");
    fault::clear();
}

fn pending_summaries(root: &std::path::Path) -> i64 {
    rusqlite::Connection::open(root.join("index/index.db"))
        .unwrap()
        .query_row("SELECT count(*) FROM summary_pending", [], |row| row.get(0))
        .unwrap()
}

/// A stop while the summary thread holds a computed step drops that step:
/// the session stays pending, and the next start derives it.
#[test]
fn a_stop_during_derivation_leaves_the_session_due_and_restart_derives_it() {
    let mut daemon = crate::test_daemon::start_with_workers("before derivation", 1);
    let root = daemon.dir.path().join("archive");
    let pause = daemon.daemon.writer().pause_summary_for_test();
    std::fs::write(
        daemon.home.join(".claude/projects/-p/derive.jsonl"),
        polylogue_testkit::claude_user("d1", "derive", "a session to derive"),
    )
    .unwrap();
    while pause.wait().is_err() {}
    let pause = std::sync::Mutex::new(Some(pause));
    let _release: polylogue_store::cancellation::CancellationWake =
        daemon.daemon.archive.stop().on_cancel(move || {
            if let Some(pause) = pause.lock().unwrap().take() {
                pause.release();
            }
        });
    daemon.stop().unwrap();
    assert_eq!(
        pending_summaries(&root),
        1,
        "the dropped step stays pending"
    );

    let mut resumed = crate::test_daemon::start_runtime(&root, daemon.config.clone()).unwrap();
    let until = Instant::now() + Duration::from_secs(30);
    while pending_summaries(&root) != 0 {
        assert!(Instant::now() < until, "restart did not derive the session");
        std::thread::sleep(Duration::from_millis(10));
    }
    resumed.shutdown().unwrap();
}

/// Stopping during an admitted export leaves an exact receipt with
/// pending readability. The next import finishes the same revision.
#[test]
fn a_stop_during_an_import_is_not_reported_done_and_importing_again_finishes_it() {
    let mut daemon = crate::test_daemon::start_with_workers("before the import", 1);
    let root = daemon.dir.path().join("archive");
    let export = daemon.dir.path().join("conversations.json");
    let conversations: Vec<_> = (0..3)
        .map(|n| {
            serde_json::json!({
                "uuid": format!("imported-{n}"),
                "chat_messages": [{
                    "uuid": format!("imported-message-{n}"),
                    "sender": "human",
                    "text": format!("imported words {n}"),
                }],
            })
        })
        .collect();
    std::fs::write(&export, serde_json::to_vec(&conversations).unwrap()).unwrap();
    fault::clear();
    // The second item holds until the stop is made.
    fault::arm("parse", "conversations.json", Action::Hold, 1, 1);
    let _release: polylogue_store::cancellation::CancellationWake =
        daemon.daemon.archive.stop().on_cancel(fault::release);
    let mut client = crate::socket::connect(&daemon.daemon.address().socket).unwrap();
    let request = command_surface::Request {
        operation: "import".into(),
        arguments: serde_json::json!({"paths": [export]}),
        request_id: "import-during-stop".into(),
        deadline: command_surface::Deadline::None,
        budget_tokens: Default::default(),
        cursor: None,
        fresh: false,
        format: Default::default(),
    };
    use std::io::Write;
    writeln!(client, "{}", crate::test_daemon::request_line(&request)).unwrap();
    assert!(
        fault::wait_held_within(std::time::Duration::from_secs(30)),
        "no thread reached the held point"
    );
    daemon.stop().unwrap();
    fault::clear();
    let answer = crate::client::receive(&mut client, None, |_| Ok(false))
        .unwrap()
        .expect("the import answers");
    let command_surface::Outcome::Degraded { value, .. } = answer.outcome else {
        panic!("the stopped import must retain its admission receipt: {answer:?}");
    };
    let receipt: polylogue_engine::ImportReport = serde_json::from_value(value).unwrap();
    assert!(matches!(
        &receipt.readable,
        polylogue_engine::Readable::Incomplete { pending, failed }
            if pending == &receipt.imported && pending.len() == 1 && failed.is_empty()
    ));
    let accepted = receipt.members[0].accepted.as_ref().unwrap();
    let bytes = std::fs::read(&export).unwrap();
    assert_eq!(
        accepted.input,
        polylogue_model::BlobHash::of(&bytes).to_string()
    );
    assert_eq!(accepted.bytes, bytes.len() as u64);

    let session = |n: usize| SessionId::parse(&format!("claude-ai:imported-{n}")).unwrap();
    {
        let (archive, _lock) = polylogue_store::Archive::open_or_create(&root).unwrap();
        let reads = polylogue_store::ReadPool::open(&archive).unwrap();
        let reader = reads.reader().unwrap();
        assert!(
            reader.messages(&session(2), false).unwrap().is_empty(),
            "no item after the stop was parsed"
        );
    }
    let mut resumed = crate::test_daemon::start_runtime(&root, daemon.config.clone()).unwrap();
    let retried: polylogue_engine::ImportReport = serde_json::from_value(crate::test_answers::ok(
        crate::test_daemon::Call::new("import", serde_json::json!({"paths": [export]}))
            .answer(&resumed.daemon),
    ))
    .unwrap();
    assert_eq!(retried.readable, polylogue_engine::Readable::Now);
    assert_eq!(retried.already_stored.len(), 1);
    let retried_member = retried.members[0].accepted.as_ref().unwrap();
    assert_eq!(retried_member.input, accepted.input);
    assert_eq!(retried_member.chain, accepted.chain);
    let reader = resumed.daemon.reads.reader().unwrap();
    let texts: Vec<String> = (0..3)
        .flat_map(|n| reader.messages(&session(n), false).unwrap())
        .map(|message| message.text())
        .collect();
    assert_eq!(
        texts,
        ["imported words 0", "imported words 1", "imported words 2"]
    );
    drop(reader);
    resumed.shutdown().unwrap();
}

#[test]
fn status_reports_a_source_walk_and_what_the_loop_then_did() {
    use crate::test_daemon;
    use serde_json::json;

    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let source = home.join(".claude");
    let project = source.join("projects/-p");
    std::fs::create_dir_all(&project).unwrap();
    for n in 0..50 {
        let id = format!("pass-source-{n}");
        std::fs::write(
            project.join(format!("{id}.jsonl")),
            polylogue_testkit::claude_user(
                &id,
                &id,
                if n == 0 {
                    "walrus one message"
                } else {
                    "one message"
                },
            ),
        )
        .unwrap();
    }
    let archive = dir.path().join("archive");
    let config = test_daemon::engine_config(home);
    fault::arm(
        "source.walk",
        &source.to_string_lossy(),
        Action::Hold,
        49,
        1,
    );
    let mut runtime = crate::daemon::service::start(
        crate::config::Config::for_test(&config, &archive),
        config,
        polylogue_engine::Lifetime::UntilIdle,
        Vec::new(),
        &Default::default(),
    )
    .unwrap();
    let release_walk = fault::ReleaseOnDrop;
    assert!(
        fault::wait_held_within(Duration::from_secs(30)),
        "the walk did not reach the last file"
    );
    let call = |operation, arguments| {
        let mut request = test_daemon::Call::new(operation, arguments);
        // The fixture checks observations during a held walk, independent
        // of the host's scheduling within the interactive latency budget.
        request.request.deadline = command_surface::Deadline::Milliseconds(10_000);
        request.answer(&runtime.daemon)
    };
    let read_status = || {
        let answer = call("status", json!({}));
        answer
            .value()
            .unwrap_or_else(|| panic!("status: {answer:?}"))
            .clone()
    };
    let held = read_status();
    let partial = call("rows", json!({"selection": "sessions"}));
    drop(release_walk);
    assert_eq!(partial.exit_code(), 5, "{partial:?}");
    let lacking = held["work"].as_array().unwrap().iter();
    assert!(
        lacking
            .flat_map(|row| row["missing"].as_array().into_iter().flatten())
            .any(|item| *item == json!({"kind": "folders_being_checked"})),
        "{held}"
    );
    let threads: Vec<polylogue_store::activity::Thread> =
        serde_json::from_value(held["threads"].clone()).unwrap();
    let walking = threads
        .iter()
        .find(|thread| {
            thread
                .doing
                .first()
                .is_some_and(|work| work.what == "walking source files")
        })
        .expect("the sources are still being listed");
    let work: Vec<_> = walking
        .doing
        .iter()
        .map(|work| work.what.as_str())
        .collect();
    assert_eq!(work, ["walking source files"]);
    let root = walking.doing.last().unwrap();
    assert_eq!(root.subject.as_deref(), source.to_str());
    assert!(walking.seconds_since_progress.unwrap() < root.seconds);

    let mut idle = runtime.idle();
    let summary = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(idle.wait_for(Option::is_some))
        .unwrap()
        .clone()
        .unwrap();
    assert!(summary.work.errors.is_empty(), "{summary:?}");
    let finished = read_status();
    let pass: polylogue_engine::Report =
        serde_json::from_value(finished["last_report"].clone()).unwrap();
    assert_eq!(pass.inputs_seen, 50, "{pass:?}");
    let reader = runtime.daemon.reads.reader().unwrap();
    for n in 0..50 {
        let session = SessionId::parse(&format!("claude-code:pass-source-{n}")).unwrap();
        assert_eq!(
            reader.messages(&session, false).unwrap().len(),
            1,
            "{session}"
        );
    }
    assert_eq!(reader.status().unwrap().search_pending, 0);
    drop(reader);
    let hits = call("rows", json!({"selection": "sessions where walrus"}));
    let rows = hits.value().unwrap()["reply"]["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 1, "{hits:?}");
    assert!(
        pass.stages
            .iter()
            .any(|(phase, _)| phase == "finding source files")
    );
    assert_eq!(
        pass.seconds,
        pass.stages.iter().map(|(_, seconds)| seconds).sum::<f64>()
    );
    runtime.shutdown().unwrap();
    fault::clear();
}

#[test]
fn parked_requests_remain_admitted_and_regain_priority_after_unwind() {
    let requests = super::Requests::default();
    let follow = requests.enter().unwrap();
    follow.foreground(true);
    let write = requests.enter().unwrap();
    write.foreground(true);
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        follow.waiting(|| {
            assert!(requests.has_foreground());
            drop(write);
            let _turn = requests.background().unwrap();
            assert_eq!(requests.running(), 1);
            let deadline = requests.refuse();
            assert!(requests.enter().is_err());
            assert_eq!(requests.refuse(), deadline);
            panic!("interrupted follow");
        });
    }));
    assert_eq!(
        unwound.unwrap_err().downcast_ref::<&str>(),
        Some(&"interrupted follow")
    );
    assert!(requests.has_foreground());
    drop(follow);
    assert_eq!(requests.wait(), 0);
    assert!(!requests.has_foreground());
}

#[test]
fn yielding_a_stream_releases_the_reader_outside_the_gate() {
    let requests = super::Requests::default();
    let foreground = requests.enter().unwrap();
    foreground.foreground(true);
    requests.idle_releasing(|| drop(foreground)).unwrap();
    assert_eq!(requests.running(), 0);
}
