use super::*;
use polylogue_store::Archive;

/// The settings edit over a settings value.
pub(super) fn merge_hooks(
    settings: Value,
    harness: Harness,
    version: Option<&HarnessVersion>,
    install: bool,
) -> std::io::Result<Value> {
    let text = super::settings::edit(&settings.to_string(), harness, version, install)?;
    serde_json::from_str(&text).map_err(std::io::Error::other)
}

/// Installs or removes the hooks in one settings file.
pub(super) fn install(
    path: &Path,
    harness: Harness,
    version: impl Fn() -> Option<HarnessVersion>,
    install: bool,
) -> std::io::Result<()> {
    let part = crate::installation::Part {
        path: path.to_owned(),
        role: "hooks",
        content: Box::new(Settings {
            harness,
            hooks: Some(&version),
            server: None,
        }),
    };
    let request = crate::installation::Request {
        remove: !install,
        dry_run: false,
        json: false,
        parts_alone: false,
        preview: "polylogue install --dry-run".into(),
    };
    crate::installation::run(&[part], &request, &mut std::io::sink()).map(|_| ())
}

fn engine() -> polylogue_engine::Config {
    polylogue_engine::Config::new(
        polylogue_engine::Roots::new(PathBuf::from("/synthetic/home")),
        "synthetic-machine".into(),
        "synthetic-host".into(),
        1,
        polylogue_model::WallClock::fixed("2026-01-01T00:00:00Z".parse().unwrap()),
    )
    .unwrap()
}

pub(super) fn setup() -> Setup {
    Setup::for_test(&engine(), Path::new("/synthetic/archive"))
}

pub(super) fn spool_files(dir: &Path) -> Vec<PathBuf> {
    std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "ndjson"))
        .collect()
}

pub(super) fn one_spool_file(dir: &Path) -> PathBuf {
    let files = spool_files(dir);
    assert_eq!(files.len(), 1, "{files:?}");
    files.into_iter().next().unwrap()
}

/// Where the hook of `setup` finds its daemon, with its runtime
/// directory made, ready for a stand-in daemon to bind.
fn daemon_socket(setup: &Setup) -> std::path::PathBuf {
    let socket = setup.socket();
    crate::config::create_private_dir(socket.parent().unwrap()).unwrap();
    socket
}

#[test]
fn hook_spool_files_get_one_line_per_event() {
    let dir = tempfile::tempdir().unwrap();
    append_to_spool(
        dir.path(),
        Harness::ClaudeCode,
        "Stop",
        &json!({"session_id": "a"}),
        &json!({}),
        &setup(),
    )
    .unwrap();
    append_to_spool(
        dir.path(),
        Harness::Codex,
        "SessionEnd",
        &json!({"session_id": "b"}),
        &json!({}),
        &setup(),
    )
    .unwrap();
    let file = one_spool_file(dir.path());
    let text = std::fs::read_to_string(file).unwrap();
    let lines: Vec<Value> = text
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 2);
    let event_id = uuid::Uuid::parse_str(lines[0]["event_id"].as_str().unwrap()).unwrap();
    assert_eq!(event_id.get_timestamp().unwrap().to_unix().0, 1767225600);
    assert_eq!(lines[0]["at_ns"], "1767225600000000000");
    assert_ne!(lines[0]["event_id"], lines[1]["event_id"]);
    assert_eq!(lines[0]["provider"], "claude-code");
    assert_eq!(lines[0]["session_id"], "a");
    assert_eq!(lines[1]["event"], "SessionEnd");
    assert_eq!(lines[1]["provider"], "codex");
    assert_eq!(lines[1]["session_id"], "b");
}

#[test]
fn the_next_hook_after_a_large_event_uses_one_spool_and_bounded_prefix_check() {
    let dir = tempfile::tempdir().unwrap();
    let archive_path = dir.path().join("archive");
    let config = crate::test_daemon::engine_config(dir.path().join("home"));
    let setup = Setup::for_test(&config, &archive_path);
    let spool = config.spool_dir(polylogue_sources::hook_spool::ORIGIN);
    let (archive, _lock) = Archive::open_or_create(&archive_path).unwrap();
    let mut engine = polylogue_engine::Engine::new(config, archive).unwrap();
    let record = |payload: Value| {
        append_to_spool(
            &spool,
            Harness::ClaudeCode,
            "PreToolUse",
            &payload,
            &json!({}),
            &setup,
        )
        .unwrap()
    };
    let first = record(json!({
        "session_id": "capture",
        "tool_use_id": "large",
        "tool_input": "x".repeat(256 << 10),
    }));
    let original = one_spool_file(&spool);
    let original_bytes = std::fs::read(&original).unwrap();
    assert!(original_bytes.len() > (64 << 10));
    assert!(engine.run_until_idle().unwrap().errors.is_empty());

    let next = record(json!({"session_id": "capture", "tool_use_id": "small"}));
    assert_eq!(spool_files(&spool), vec![original.clone()]);
    let grown_bytes = std::fs::read(&original).unwrap();
    let new_bytes = grown_bytes.len() - original_bytes.len();
    assert!(grown_bytes.starts_with(&original_bytes));
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert_eq!(
        pass.file_capture.prefix_bytes, 4096,
        "owned hook spool append checks only the 4 KiB trailing boundary: {pass:?}"
    );
    assert_eq!(pass.bytes_stored, new_bytes as u64, "{pass:?}");

    let reads = polylogue_store::ReadPool::open(&engine.archive).unwrap();
    let reader = reads.reader().unwrap();
    let mut event_ids = std::collections::BTreeSet::new();
    reader
        .visit_events_by_kind("hook_pre_tool_use", |event| {
            if let Some(id) = event.data.str("event_id") {
                event_ids.insert(id.to_owned());
            }
            std::ops::ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!(event_ids, [first, next].into_iter().collect());
}

#[test]
fn concurrent_hooks_append_one_spool_without_splitting_or_reordering_each_writers_lines() {
    let dir = tempfile::tempdir().unwrap();
    let key = spool::ProcessKey::Identified {
        boot: "boot-test".into(),
        pid: 42,
        start: 1001,
    };
    let record_count = 12;
    std::thread::scope(|scope| {
        for writer in 0..4 {
            let directory = dir.path();
            let key = key.clone();
            scope.spawn(move || {
                for sequence in 0..record_count {
                    let line = format!(
                        "{}\n",
                        json!({"writer": writer, "sequence": sequence, "body": "x".repeat(4096)})
                    );
                    spool::append(directory, &key, line.as_bytes()).unwrap();
                }
            });
        }
    });
    let files = spool_files(dir.path());
    assert_eq!(files.len(), 1);
    let text = std::fs::read_to_string(&files[0]).unwrap();
    assert!(text.ends_with('\n'));
    let mut count = [0; 4];
    for line in text.lines() {
        let event: Value = serde_json::from_str(line).unwrap();
        let writer = event["writer"].as_u64().unwrap() as usize;
        assert_eq!(event["body"].as_str().unwrap().len(), 4096);
        assert_eq!(event["sequence"].as_u64(), Some(count[writer]));
        count[writer] += 1;
    }
    assert_eq!(count, [record_count; 4]);
}

/// Lines far longer than one write of the kernel stay whole when hooks write
/// them at once, whether a hook had the lock or gave up on it.
#[test]
fn concurrent_lines_of_megabytes_stay_whole_and_none_is_lost() {
    let dir = tempfile::tempdir().unwrap();
    let key = spool::ProcessKey::Fallback(42);
    std::thread::scope(|scope| {
        for writer in 0..6 {
            let (directory, key) = (dir.path(), key.clone());
            scope.spawn(move || {
                for sequence in 0..4 {
                    let body = char::from(b'a' + writer).to_string().repeat(3 << 20);
                    let line = json!({"writer": writer, "sequence": sequence, "body": body});
                    spool::append(directory, &key, format!("{line}\n").as_bytes()).unwrap();
                }
            });
        }
    });
    let mut seen = std::collections::BTreeSet::new();
    for file in spool_files(dir.path()) {
        for line in std::fs::read_to_string(file).unwrap().lines() {
            let line: Value = serde_json::from_str(line).unwrap();
            let writer = line["writer"].as_u64().unwrap();
            let body = line["body"].as_str().unwrap();
            assert_eq!(body.len(), 3 << 20);
            assert!(body.bytes().all(|byte| u64::from(byte - b'a') == writer));
            assert!(seen.insert((writer, line["sequence"].as_u64().unwrap())));
        }
    }
    assert_eq!(seen.len(), 24);
}

/// A hook of the same harness process holds the lock and does not end: the
/// next one still records its event, in a file of its own that no reader
/// takes for a running harness.
#[test]
fn a_held_lock_does_not_keep_an_event_from_being_recorded() {
    let dir = tempfile::tempdir().unwrap();
    let key = spool::ProcessKey::for_pid(std::process::id());
    spool::append(dir.path(), &key, b"{\"n\":1}\n").unwrap();
    let shared = spool::path(dir.path(), &key);
    let holder = std::fs::File::open(&shared).unwrap();
    holder.lock().unwrap();
    let started = Instant::now();
    spool::append(dir.path(), &key, b"{\"n\":2}\n").unwrap();
    assert!(started.elapsed() < Duration::from_secs(1));
    assert_eq!(std::fs::read_to_string(&shared).unwrap(), "{\"n\":1}\n");
    let own: Vec<_> = spool_files(dir.path())
        .into_iter()
        .filter(|path| *path != shared)
        .collect();
    let [own] = &own[..] else { panic!("{own:?}") };
    assert_eq!(std::fs::read_to_string(own).unwrap(), "{\"n\":2}\n");
    assert_eq!(spool::live_processes(dir.path()).collect::<Vec<_>>(), [key]);
}

#[test]
fn the_deadline_counts_from_the_start_of_the_process() {
    let left = |age| deadline_of_a_process(age).saturating_duration_since(Instant::now());
    assert!(left(Duration::ZERO) > CONTEXT_BUDGET - Duration::from_millis(200));
    assert!(left(Duration::from_secs(1)) <= CONTEXT_BUDGET - Duration::from_secs(1));
    assert!(left(Duration::from_secs(8)).is_zero());
    // Every limit the installer writes leaves the hook time to end by itself.
    for harness in Harness::ALL {
        for event in harness.declaration().hook_events {
            let entry = super::settings::entry(harness, event.name);
            let limit = entry["hooks"][0]["timeout"].as_u64().unwrap();
            let limit = if harness == Harness::GeminiCli {
                Duration::from_millis(limit)
            } else {
                Duration::from_secs(limit)
            };
            assert!(
                CONTEXT_BUDGET + DELIVERED_BUDGET + Duration::from_millis(400) <= limit,
                "{harness:?} {}",
                event.name
            );
        }
    }
}

#[test]
fn torn_last_line_is_preserved_and_next_event_recovers_in_archive() {
    let dir = tempfile::tempdir().unwrap();
    let archive_path = dir.path().join("archive");
    let config = crate::test_daemon::engine_config(dir.path().join("home"));
    let spool_dir = config.spool_dir(polylogue_sources::hook_spool::ORIGIN);
    let key = spool::ProcessKey::Identified {
        boot: "boot-torn".into(),
        pid: 99,
        start: 555,
    };
    let first = format!(
        "{}\n",
        json!({
            "event_id": "evt-first",
            "at_ns": "100",
            "event": "PreToolUse",
            "harness_pid": 99,
            "harness_start": 555,
            "provider": "claude-code",
            "session_id": "s-torn",
            "payload": {"tool_use_id": "t1"}
        })
    );
    spool::append(&spool_dir, &key, first.as_bytes()).unwrap();
    let target = spool::path(&spool_dir, &key);
    let torn = b"{\"event_id\":\"evt-torn\",\"provider\":\"claude-code\"";
    {
        use std::io::Write as _;
        let mut f = std::fs::OpenOptions::new()
            .append(true)
            .open(&target)
            .unwrap();
        f.write_all(torn).unwrap();
    }
    let recovered = format!(
        "{}\n",
        json!({
            "event_id": "evt-after",
            "at_ns": "200",
            "event": "PreToolUse",
            "harness_pid": 99,
            "harness_start": 555,
            "provider": "claude-code",
            "session_id": "s-torn",
            "payload": {"tool_use_id": "t2"}
        })
    );
    spool::append(&spool_dir, &key, recovered.as_bytes()).unwrap();

    let raw = std::fs::read(&target).unwrap();
    let mut expected = Vec::new();
    expected.extend_from_slice(first.as_bytes());
    expected.extend_from_slice(torn);
    expected.push(b'\n');
    expected.extend_from_slice(recovered.as_bytes());
    assert_eq!(
        raw, expected,
        "torn bytes stay intact before separator newline"
    );

    let (archive, _lock) = Archive::open_or_create(&archive_path).unwrap();
    let mut engine = polylogue_engine::Engine::new(config, archive).unwrap();
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    let reads = polylogue_store::ReadPool::open(&engine.archive).unwrap();
    let reader = reads.reader().unwrap();
    let mut event_ids = std::collections::BTreeSet::new();
    reader
        .visit_events_by_kind("hook_pre_tool_use", |event| {
            if let Some(id) = event.data.str("event_id") {
                event_ids.insert(id.to_owned());
            }
            std::ops::ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!(
        event_ids,
        ["evt-first".to_owned(), "evt-after".to_owned()]
            .into_iter()
            .collect()
    );
}

#[test]
fn hermes_turn_and_tool_events_follow_the_probed_version() {
    let events = |version: &str| {
        let config = hermes_config(
            &json!({"command":"polylogue","args":[]}),
            HarnessVersion::parse(version).as_ref(),
        );
        config
            .lines()
            .filter_map(|line| {
                line.split_once("polylogue internal hook ")?
                    .1
                    .split_whitespace()
                    .next()
                    .map(str::to_owned)
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(events("unavailable"), ["pre_llm_call"]);
    assert_eq!(events("Hermes Agent v0.18.1"), ["pre_llm_call"]);
    assert_eq!(
        events("Hermes Agent v0.18.2 (2026.7.7.2)"),
        [
            "pre_llm_call",
            "on_session_start",
            "on_session_end",
            "pre_tool_call",
            "post_tool_call",
            "subagent_start",
            "subagent_stop"
        ]
    );
}

#[test]
fn a_hermes_turn_keeps_its_event_without_the_conversation() {
    let dir = tempfile::tempdir().unwrap();
    let payload = json!({
        "hook_event_name": "pre_llm_call",
        "session_id": "20260101_000000_abc",
        "cwd": "/tmp",
        "extra": {"is_first_turn": true, "user_message": "hi", "conversation_history": [{"role": "user"}]},
    });
    append_to_spool(
        dir.path(),
        Harness::Hermes,
        "pre_llm_call",
        &payload,
        &json!({}),
        &setup(),
    )
    .unwrap();
    let file = one_spool_file(dir.path());
    let line: Value = serde_json::from_str(std::fs::read_to_string(file).unwrap().trim()).unwrap();
    assert_eq!(line["provider"], "hermes");
    assert!(
        line["payload"]["extra"]
            .get("conversation_history")
            .is_none()
    );
    assert_eq!(line["payload"]["extra"]["user_message"], "hi");
    let native = line["session_id"].as_str().unwrap();
    assert!(
        native.starts_with("20260101_000000_abc@profile-"),
        "{native}"
    );
}

#[test]
fn hermes_session_uses_the_resolved_source_profile_and_machine() {
    let mut setup = setup();
    setup.roots.tool_dirs.insert(
        "HERMES_HOME".into(),
        PathBuf::from("/synthetic/hermes/profiles/work"),
    );
    assert_eq!(
        session_of(Harness::Hermes, &json!({"session_id":"turn-1"}), &setup),
        Some(SessionId::parse("hermes:turn-1@profile-work").unwrap())
    );
}

#[test]
fn context_uses_the_configured_archive_socket_and_clock() {
    use std::io::{BufRead, BufReader};
    let dir = tempfile::tempdir().unwrap();
    let setup = Setup::for_test(&engine(), dir.path());
    let listener = crate::socket::bind(&daemon_socket(&setup)).unwrap();
    listener.set_nonblocking(true).unwrap();
    let peer = std::thread::spawn(move || {
        let until = std::time::Instant::now() + Duration::from_secs(2);
        let mut stream = loop {
            match listener.accept() {
                Ok((stream, _)) => break stream,
                Err(error)
                    if error.kind() == std::io::ErrorKind::WouldBlock
                        && std::time::Instant::now() < until =>
                {
                    std::thread::sleep(Duration::from_millis(1));
                }
                Err(error) => panic!("configured archive was not contacted: {error}"),
            }
        };
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let mut request = String::new();
        BufReader::new(&stream).read_line(&mut request).unwrap();
        let request: Value = serde_json::from_str(&request).unwrap();
        assert_eq!(request["operation"], "rows");
        assert_eq!(
            request["arguments"],
            json!({"steps": [{"verb":"brief", "cwd":"/synthetic/project", "for":"codex:turn-1", "source":"startup"}]})
        );
        // The caller's budget, less the time spent reaching the call
        // (the subtraction itself is `forwarded_deadline_is_what_is_left`).
        assert!(
            request["deadline"]
                .as_u64()
                .is_some_and(|milliseconds| (1..=30_000).contains(&milliseconds)),
            "{}",
            request["deadline"]
        );
        assert!(request.get("budget_tokens").is_none());
        let id = uuid::Uuid::parse_str(request["request_id"].as_str().unwrap()).unwrap();
        assert_eq!(id.get_timestamp().unwrap().to_unix().0, 1767225600);
        let response = command_surface::Answer::ok(
            json!({"kind":"steps", "reply":{"resolved":null, "steps":[{"verb":"brief", "request_id":format!("{}-1", request["request_id"].as_str().unwrap()), "outcome":{"status":"done", "reply":{"kind":"brief", "reply":{"delivery":"context-1", "prepared":{"event":"session_start","empty":false,"text":"configured archive","refs":[],"left_out":[]}}}}}]}}),
        );
        write!(
            stream,
            "event: answer\ndata: {}\n\n",
            serde_json::to_string(&response).unwrap()
        )
        .unwrap();
    });
    let reply = respond(
        Harness::Codex,
        "SessionStart",
        &json!({"session_id":"turn-1","cwd":"/synthetic/project"}),
        &setup,
        ready_now() + Duration::from_secs(30),
    );
    peer.join().unwrap();
    assert_eq!(
        reply,
        Some(HookContext {
            deliveries: vec![HookDelivery {
                id: "context-1".into(),
                record: None
            }],
            text: "configured archive".into(),
            session_start: true
        })
    );
}

#[test]
fn forwarded_deadline_is_what_is_left() {
    let start = Instant::now();
    let deadline = HookDeadline::before_at(
        start + Duration::from_millis(400),
        start + Duration::from_millis(150),
    );
    let request = deadline.request("rows", json!({}), "id".into());
    assert!(
        matches!(
            request.deadline,
            command_surface::Deadline::Milliseconds(250)
        ),
        "{:?}",
        request.deadline
    );
    let late = HookDeadline::before_at(start, start + Duration::from_millis(1));
    assert!(late.allowance.is_zero());
}

#[test]
fn pasted_session_briefs_use_rows() {
    use std::io::{BufRead, BufReader};
    let recipient = SessionId::parse("codex:receiving-session").unwrap();
    for (mentions, expected) in [
        (
            vec!["session:claude-code:parser-session".into()],
            json!({"steps":[{"verb":"brief", "mentions":["session:claude-code:parser-session"], "for":"codex:receiving-session"}]}),
        ),
        (
            vec!["session:claude-code:first".into(), "f00ba123".into()],
            json!({"steps":[{"verb":"brief", "mentions":["session:claude-code:first","f00ba123"], "for":"codex:receiving-session"}]}),
        ),
        (
            ["first", "second", "third"]
                .map(|id| format!("session:claude-code:{id}"))
                .to_vec(),
            json!({"steps":[{"verb":"brief", "mentions":["session:claude-code:first","session:claude-code:second","session:claude-code:third"], "for":"codex:receiving-session"}]}),
        ),
    ] {
        let ask = BriefAsk::Mentions {
            sessions: mentions,
            for_session: Some(recipient.clone()),
        };
        let dir = tempfile::tempdir().unwrap();
        let setup = Setup::for_test(&engine(), dir.path());
        let listener = crate::socket::bind(&daemon_socket(&setup)).unwrap();
        listener.set_nonblocking(true).unwrap();
        let peer = std::thread::spawn(move || {
            let until = std::time::Instant::now() + Duration::from_secs(2);
            let mut stream = loop {
                match listener.accept() {
                    Ok((stream, _)) => break stream,
                    Err(error)
                        if error.kind() == std::io::ErrorKind::WouldBlock
                            && std::time::Instant::now() < until =>
                    {
                        std::thread::sleep(Duration::from_millis(1))
                    }
                    Err(error) => panic!("brief exchange was not contacted: {error}"),
                }
            };
            stream
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            let mut line = String::new();
            BufReader::new(&stream).read_line(&mut line).unwrap();
            let request: Value = serde_json::from_str(&line).unwrap();
            assert_eq!(request["operation"], "rows");
            assert_eq!(request["arguments"], expected);
            assert_eq!(request["budget_tokens"], 1000);
            let response = command_surface::Answer::ok(json!({
                "kind":"steps", "reply":{"resolved":null, "steps":[{
                    "verb":"brief", "request_id":format!("{}-1", request["request_id"].as_str().unwrap()),
                    "outcome":{"status":"done", "reply":{"kind":"brief", "reply":{
                        "delivery":"brief-1", "prepared":{"event":"session_brief", "empty":false, "text":"prepared context", "refs":[], "left_out":[]}
                    }}}
                }]}
            }));
            write!(
                stream,
                "event: answer\ndata: {}\n\n",
                serde_json::to_string(&response).unwrap()
            )
            .unwrap();
        });
        let reply = context(&setup, ask, Some(1000), ready_now() + CONTEXT_BUDGET);
        peer.join().unwrap();
        assert_eq!(
            reply,
            Some(Context {
                deliveries: vec![HookDelivery {
                    id: "brief-1".into(),
                    record: None
                }],
                text: "prepared context".into(),
                timed_out: false,
            })
        );
    }
}

#[test]
fn hooks_fail_open_without_a_daemon() {
    // Without a daemon the hooks fail open: no context, no output, for an
    // event that asks the daemon for session-start context and for one that
    // asks it for an advisory.
    let start = json!({"session_id": "a", "cwd": "/nonexistent", "source": "startup"});
    assert!(
        respond(
            Harness::Codex,
            "SessionStart",
            &start,
            &setup(),
            ready_now() + CONTEXT_BUDGET
        )
        .is_none()
    );
    let prompt =
        json!({"session_id": "a", "cwd": "/synthetic/project", "prompt": "Inspect src/parser.rs"});
    assert!(
        respond(
            Harness::ClaudeCode,
            "UserPromptSubmit",
            &prompt,
            &setup(),
            ready_now() + CONTEXT_BUDGET
        )
        .is_none()
    );
}

#[test]
fn pasted_ids_are_found_in_prose() {
    let ids = pasted_sessions(
        "pick up from claude-code:7f3e9a1c-0000-4000-8000-000000000001, and see \
         `0199a1b2-3c4d-7e8f-9012-345678901234`.",
    );
    assert_eq!(
        ids,
        [
            "session:claude-code:7f3e9a1c-0000-4000-8000-000000000001",
            "0199a1b2-3c4d-7e8f-9012-345678901234",
        ]
    );
    assert!(pasted_sessions("no ids here: http://x").is_empty());
}

/// A harness hands its own notices and other agents' messages to the prompt
/// hook. No daemon runs here, so a request for a brief would be reported;
/// what counts is who is taken to have composed each.
#[test]
fn a_composed_message_is_not_a_prompt_naming_sessions() {
    let id = "claude-code:7f3e9a1c-0000-4000-8000-000000000001";
    for (prompt, by) in [
        (
            format!("<task-notification>\n<task-id>b7f3e9a1c</task-id>\n{id}"),
            Some(ComposedBy::Harness),
        ),
        (
            format!("<cross-session-message from=\"uds:/x\">\n{id}"),
            Some(ComposedBy::Agent),
        ),
        (
            format!("<agent-message from=\"a7f3e9a1c\"> {id}"),
            Some(ComposedBy::Agent),
        ),
        (
            format!("Message from agent:{id} (delivery:d1, annotation:a1):\nlook"),
            Some(ComposedBy::Agent),
        ),
        (
            format!("Message from operator (delivery:d1, annotation:a1):\ntake over {id}"),
            None,
        ),
        (format!("take over {id}"), None),
        (
            format!("why did this say <task-notification> about {id}?"),
            None,
        ),
    ] {
        assert_eq!(composed_by(&prompt), by, "{prompt}");
    }
}

#[test]
fn hook_install_merges_and_is_idempotent() {
    let other = json!({
        "model": "opus",
        "hooks": {
            "Stop": [{"hooks": [{"type": "command", "command": "notify-send done"}]}]
        }
    });
    let once = merge_hooks(other.clone(), Harness::ClaudeCode, None, true).unwrap();
    let twice = merge_hooks(once.clone(), Harness::ClaudeCode, None, true).unwrap();
    assert_eq!(once, twice);
    assert_eq!(once["model"], "opus");
    let stop = once["hooks"]["Stop"].as_array().unwrap();
    assert_eq!(stop.len(), 2);
    assert_eq!(stop[0]["hooks"][0]["command"], "notify-send done");
    let removed = merge_hooks(once, Harness::ClaudeCode, None, false).unwrap();
    assert_eq!(removed["hooks"]["Stop"].as_array().unwrap().len(), 1);
    assert!(removed["hooks"].get("SessionStart").is_none());
}

#[test]
fn install_writes_a_file_and_refuses_symlinks() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.json");
    install(&path, Harness::ClaudeCode, || None, true).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.contains("polylogue internal hook SessionStart"));
    let link = dir.path().join("linked.json");
    std::os::unix::fs::symlink(&path, &link).unwrap();
    assert_eq!(
        install(&link, Harness::ClaudeCode, || None, true)
            .unwrap_err()
            .to_string(),
        format!(
            "{} is a symlink to a managed file; configure its source instead; `polylogue install --dry-run` prints Polylogue's part",
            link.display()
        )
    );
}

#[test]
fn hook_entries_call_internal_hook() {
    for (harness, event, expected) in [
        (
            Harness::ClaudeCode,
            "SessionStart",
            "polylogue internal hook SessionStart",
        ),
        (
            Harness::Codex,
            "SessionStart",
            "polylogue internal hook SessionStart --harness codex",
        ),
        (
            Harness::GeminiCli,
            "BeforeAgent",
            "polylogue internal hook BeforeAgent --harness gemini-cli",
        ),
    ] {
        let settings = merge_hooks(json!({}), harness, None, true).unwrap();
        assert_eq!(settings["hooks"][event][0]["hooks"][0]["command"], expected);
    }
}

/// docs/installing.md: recording entries run asynchronously where the
/// harness supports it (Claude Code's `async`); context entries do not.
#[test]
fn claude_code_recording_hooks_run_in_the_background() {
    let settings = merge_hooks(json!({}), Harness::ClaudeCode, None, true).unwrap();
    for (event, background) in [
        ("SessionStart", false),
        ("UserPromptSubmit", false),
        ("PostToolUse", false),
        ("PreToolUse", true),
        ("Notification", true),
        ("Stop", true),
        ("SubagentStop", true),
        ("PreCompact", true),
        ("SessionEnd", true),
    ] {
        let hook = &settings["hooks"][event][0]["hooks"][0];
        assert_eq!(
            hook.get("async"),
            background.then_some(&json!(true)),
            "{event}"
        );
    }
    let codex = merge_hooks(json!({}), Harness::Codex, None, true).unwrap();
    let stop = &codex["hooks"]["Stop"][0]["hooks"][0];
    assert!(stop["command"].is_string());
    assert!(stop.get("async").is_none());
}

#[test]
fn codex_hooks_name_the_harness_and_replace_their_own() {
    let once = merge_hooks(json!({}), Harness::Codex, None, true).unwrap();
    let start = &once["hooks"]["SessionStart"][0]["hooks"][0]["command"];
    assert_eq!(
        start,
        "polylogue internal hook SessionStart --harness codex"
    );
    assert!(
        once["hooks"].get("Notification").is_none(),
        "Codex has no such event"
    );
    let twice = merge_hooks(once.clone(), Harness::Codex, None, true).unwrap();
    assert_eq!(once, twice);
    let removed = merge_hooks(twice, Harness::Codex, None, false).unwrap();
    // A `hooks` object only Polylogue's commands filled goes with them.
    assert_eq!(removed, json!({}));
}

#[test]
fn install_preserves_permissions_and_ignores_an_old_temporary_name() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.json");
    let other = dir.path().join("other.json");
    std::fs::write(&path, r#"{"model":"example"}"#).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o640)).unwrap();
    std::fs::write(&other, b"unchanged").unwrap();
    let stale = dir
        .path()
        .join(format!(".settings.json.polylogue-{}", std::process::id()));
    std::os::unix::fs::symlink(&other, stale).unwrap();
    install(&path, Harness::ClaudeCode, || None, true).unwrap();
    assert_eq!(std::fs::read(&other).unwrap(), b"unchanged");
    assert!(!path.is_symlink());
    assert_eq!(
        std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o640
    );
    let settings: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(settings["model"], "example");
    assert!(settings["hooks"]["SessionStart"].is_array());
}

mod rollback;
mod settings;

#[test]
fn a_silent_daemon_cannot_hold_a_hook_past_its_deadline() {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("daemon.sock");
    let listener = crate::socket::bind(&socket).unwrap();
    let budget = Duration::from_millis(20);
    let mut request = command_surface::RunnableRequest::new("status", json!({}), "status");
    request.deadline = command_surface::Deadline::Milliseconds(20);
    // The listener stays open and queues the connection without a peer thread.
    // Only the hook's deadline can finish the exchange before we accept it.
    let error = exchange(&socket, &request, HookDeadline::after(budget)).unwrap_err();
    assert!(matches!(error, HookNoAnswer::TimedOut(actual) if actual == budget));

    listener.set_nonblocking(true).unwrap();
    let (mut stream, _) = listener.accept().unwrap();
    stream.set_nonblocking(false).unwrap();
    let mut line = String::new();
    stream.read_to_string(&mut line).unwrap();
    assert!(line.ends_with('\n'), "incomplete request: {line:?}");
    assert_eq!(
        crate::protocol::wire::incoming(&line).unwrap().request,
        request
    );
}

/// A daemon whose queue is full accepts no connection: the hook gives up at
/// its deadline.
#[test]
fn a_daemon_that_accepts_nothing_cannot_hold_a_hook_past_its_deadline() {
    use rustix::net::{AddressFamily, SocketAddrUnix, SocketFlags, SocketType};
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("daemon.sock");
    let listener = rustix::net::socket_with(
        AddressFamily::UNIX,
        SocketType::STREAM,
        SocketFlags::CLOEXEC,
        None,
    )
    .unwrap();
    rustix::net::bind(&listener, &SocketAddrUnix::new(&socket).unwrap()).unwrap();
    rustix::net::listen(&listener, 0).unwrap();
    let mut held = Vec::new();
    while let Ok(stream) = crate::socket::connect_within(&socket, Duration::from_millis(50)) {
        held.push(stream);
        assert!(held.len() < 64, "the queue never filled");
    }
    let request = command_surface::RunnableRequest::new("status", json!({}), "status");
    let started = Instant::now();
    let budget = Duration::from_millis(100);
    exchange(&socket, &request, HookDeadline::after(budget)).unwrap_err();
    assert!(started.elapsed() < Duration::from_secs(2));
}

#[test]
fn web_links_resolve_to_the_same_sessions_as_captures() {
    let links = [
        ("https://chatgpt.com/c/demo?model=x", "chatgpt:demo"),
        ("https://chat.openai.com/c/demo", "chatgpt:demo"),
        (
            "https://chatgpt.com/g/g-project/c/demo#turn",
            "chatgpt:demo",
        ),
        ("https://gemini.google.com/u/0/app/demo", "gemini-app:demo"),
        (
            "https://aistudio.google.com/u/2/prompts/demo",
            "ai-studio:demo",
        ),
        ("https://claude.ai/chat/demo", "claude-ai:demo"),
        ("https://www.Claude.ai/chat/demo/", "claude-ai:demo"),
        ("https://chatgpt.com/c/a%2Fb", "chatgpt:a%2Fb"),
        ("https://gemini.google.com/app/demo", "gemini-app:demo"),
        ("https://aistudio.google.com/prompts/demo", "ai-studio:demo"),
        ("https://grok.com/c/demo", "grok:demo"),
    ];
    for (url, expected) in links {
        assert_eq!(
            pasted_sessions(&format!("continue [{url}]({url}).")),
            vec![format!("session:{expected}")]
        );
    }
    for url in [
        "https://chatgpt.com.evil.invalid/c/demo",
        "http://chatgpt.com/c/demo",
        "https://u@chatgpt.com/c/demo",
        "https://chatgpt.com:443/c/demo",
        "https://claude.ai/other/../chat/demo",
        "https://chatgpt.com/c/demo/extra",
        "https://chatgpt.com/share/demo",
        "https://claude.ai/g/project/chat/demo",
        "https://grok.com/u/0/c/demo",
        "https://gemini.google.com/u/account/app/demo",
        "https://aistudio.google.com/g/project/prompts/demo",
        "https://chatgpt.com/u/0/c/demo",
    ] {
        assert!(pasted_sessions(url).is_empty(), "{url}");
    }
}

#[test]
fn gemini_hooks_use_the_documented_events_and_millisecond_timeouts() {
    let settings =
        json!({"hooks":{"BeforeAgent":[{"hooks":[{"type":"command", "command":"other"}]}]}});
    let once = merge_hooks(settings.clone(), Harness::GeminiCli, None, true).unwrap();
    assert_eq!(
        merge_hooks(once.clone(), Harness::GeminiCli, None, true).unwrap(),
        once
    );
    assert_eq!(
        once["hooks"]["SessionStart"][0]["hooks"][0]["timeout"],
        10000
    );
    assert_eq!(once["hooks"]["BeforeTool"][0]["hooks"][0]["timeout"], 2000);
    assert_eq!(
        once["hooks"]["BeforeAgent"][1]["hooks"][0]["command"],
        "polylogue internal hook BeforeAgent --harness gemini-cli"
    );
    assert_eq!(
        merge_hooks(once, Harness::GeminiCli, None, false).unwrap(),
        settings
    );
    assert_eq!(
        session_of(Harness::GeminiCli, &json!({"session_id":"test"}), &setup())
            .unwrap()
            .to_string(),
        "gemini-cli:test"
    );
}

#[test]
fn gemini_context_output_matches_the_harness_protocol() {
    assert_eq!(
        output_for(Harness::GeminiCli, "SessionStart", "brief"),
        json!({"hookSpecificOutput":{"hookEventName":"SessionStart","additionalContext":"brief"}})
    );
    assert_eq!(
        output_for(Harness::GeminiCli, "BeforeAgent", "takeover"),
        json!({"hookSpecificOutput":{"hookEventName":"BeforeAgent","additionalContext":"takeover"}})
    );
}

/// What a stand-in daemon does with one connection.
enum StandIn {
    Answers(fn(&Value) -> command_surface::Answer<Value>),
    Closes,
}

/// A daemon that takes one connection for each of `exchanges` and gives the
/// requests back. It waits a bounded time for each, so it always ends, and
/// whatever fails in it is its result.
fn stand_in(
    listener: std::os::unix::net::UnixListener,
    exchanges: Vec<StandIn>,
) -> std::thread::JoinHandle<std::io::Result<Vec<Value>>> {
    use std::io::{BufRead as _, BufReader, ErrorKind};
    const LIMIT: Duration = Duration::from_secs(10);
    std::thread::spawn(move || {
        listener.set_nonblocking(true)?;
        let mut requests = Vec::new();
        for exchange in exchanges {
            let until = std::time::Instant::now() + LIMIT;
            let mut stream = loop {
                match listener.accept() {
                    Ok((stream, _)) => break stream,
                    Err(error)
                        if error.kind() == ErrorKind::WouldBlock
                            && std::time::Instant::now() < until =>
                    {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    Err(error) => return Err(error),
                }
            };
            stream.set_nonblocking(false)?;
            stream.set_read_timeout(Some(LIMIT))?;
            let mut line = String::new();
            BufReader::new(&stream).read_line(&mut line)?;
            let request: Value = serde_json::from_str(&line)?;
            if let StandIn::Answers(answer) = exchange {
                let answer = serde_json::to_string(&answer(&request))?;
                write!(stream, "event: answer\ndata: {answer}\n\n")?;
            }
            requests.push(request);
        }
        Ok(requests)
    })
}

fn a_prepared_brief(request: &Value) -> command_surface::Answer<Value> {
    let delivery = format!("{}-1", request["request_id"].as_str().unwrap_or("none"));
    command_surface::Answer::ok(json!({
        "kind":"steps", "reply":{"resolved":null, "steps":[{
            "verb":"brief", "request_id":delivery,
            "outcome":{"status":"done", "reply":{"kind":"brief", "reply":{
                "delivery":delivery, "prepared":{
                    "event":"session_brief", "empty":false, "text":"Synthetic context",
                    "refs":[], "left_out":[]
                }
            }}}
        }]}
    }))
}

/// One Gemini event against a daemon that does `exchanges`, with time that
/// a busy host does not use up: the daemon's requests, and what is written
/// for Gemini. The daemon has ended when this returns.
fn gemini_exchange(
    event: &str,
    payload: &Value,
    exchanges: Vec<StandIn>,
) -> std::io::Result<(Vec<Value>, Value)> {
    let dir = tempfile::tempdir()?;
    let setup = Setup::for_test(&engine(), dir.path());
    let daemon = stand_in(crate::socket::bind(&daemon_socket(&setup))?, exchanges);
    let ample = Duration::from_secs(30);
    let context = respond(
        Harness::GeminiCli,
        event,
        payload,
        &setup,
        ready_now() + ample,
    );
    let mut output = Vec::new();
    if let Some(context) = &context {
        assert!(write_context(
            &mut output,
            Harness::GeminiCli,
            event,
            &context.text
        ));
        for receipt in &context.deliveries {
            delivered(&setup, receipt, HookDeadline::after(ample));
        }
    }
    let requests = daemon.join().expect("the stand-in daemon panicked")?;
    Ok((requests, serde_json::from_slice(&output)?))
}

/// Each event asks for its context once, hands Gemini what the daemon
/// answers, and reports that delivery.
#[test]
fn daemon_answers_reach_gemini() {
    for (event, payload, step) in [
        (
            "SessionStart",
            json!({"session_id":"current","cwd":"/synthetic/project","source":"resume"}),
            json!({"verb":"brief", "cwd":"/synthetic/project","for":"gemini-cli:current","source":"resume"}),
        ),
        (
            "BeforeAgent",
            json!({"session_id":"current","prompt":"Continue https://chatgpt.com/c/previous and inspect src/parser.rs"}),
            json!({"verb":"brief", "mentions":["session:chatgpt:previous"], "for":"gemini-cli:current"}),
        ),
    ] {
        let (requests, output) = gemini_exchange(
            event,
            &payload,
            vec![
                StandIn::Answers(a_prepared_brief),
                StandIn::Answers(|_| command_surface::Answer::ok(json!({}))),
            ],
        )
        .unwrap();
        let [asked, reported] = &requests[..] else {
            panic!("{requests:?}")
        };
        assert_eq!(asked["operation"], "rows");
        assert_eq!(asked["arguments"], json!({"steps": [step]}));
        let id = asked["request_id"].as_str().unwrap();
        assert!(!id.is_empty());
        assert_eq!(reported["operation"], "internal delivery-event");
        assert_eq!(reported["arguments"]["delivery"], format!("{id}-1"));
        assert_eq!(reported["arguments"]["outcome"], "delivered");
        assert_eq!(
            output,
            json!({"hookSpecificOutput":{"hookEventName":event,"additionalContext":"Synthetic context"}})
        );
    }
}

/// A connection closed on either side fails the exchange above: neither the
/// hook's silence nor the stand-in daemon's failed write passes for one.
#[test]
fn a_closed_connection_fails_the_gemini_exchange() {
    let payload = json!({"session_id":"current","cwd":"/synthetic/project","source":"resume"});
    gemini_exchange("SessionStart", &payload, vec![StandIn::Closes])
        .expect_err("a daemon that closes without an answer");

    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("daemon.sock");
    let listener = crate::socket::bind(&socket).unwrap();
    let mut client = std::os::unix::net::UnixStream::connect(&socket).unwrap();
    writeln!(client, "{}", json!({"request_id":"gone"})).unwrap();
    drop(client);
    let failed = stand_in(listener, vec![StandIn::Answers(a_prepared_brief)])
        .join()
        .unwrap()
        .expect_err("a client that has left");
    assert_eq!(failed.kind(), std::io::ErrorKind::BrokenPipe);
}

/// A process that came to run too late says so and asks nothing.
#[test]
fn a_gemini_hook_older_than_its_limit_reports_the_timeout() {
    let dir = tempfile::tempdir().unwrap();
    let setup = Setup::for_test(&engine(), dir.path());
    let listener = crate::socket::bind(&daemon_socket(&setup)).unwrap();
    listener.set_nonblocking(true).unwrap();
    let reply = respond(
        Harness::GeminiCli,
        "SessionStart",
        &json!({"session_id":"current","cwd":"/synthetic/project","source":"resume"}),
        &setup,
        deadline_of_a_process(CONTEXT_BUDGET),
    );
    assert_eq!(
        reply,
        Some(HookContext {
            deliveries: Vec::new(),
            text: TIMEOUT_NOTICE.into(),
            session_start: false,
        })
    );
    assert_eq!(
        listener.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
}

#[test]
fn decoded_hook_context_has_visible_terminal_controls() {
    let text = "\x1b]8;;https://example.test\x1b\\link\x1b]8;;\x1b\\\x7f\u{202e}\n\tcontext";
    for harness in [
        Harness::ClaudeCode,
        Harness::Codex,
        Harness::Hermes,
        Harness::GeminiCli,
    ] {
        let mut bytes = Vec::new();
        assert!(write_context(&mut bytes, harness, "SessionStart", text));
        let value: Value = serde_json::from_slice(&bytes).unwrap();
        let context = match harness {
            Harness::Hermes => &value["context"],
            _ => &value["hookSpecificOutput"]["additionalContext"],
        };
        assert_eq!(
            context,
            "\\x1b]8;;https://example.test\\x1b\\link\\x1b]8;;\\x1b\\\\x7f\\u{202e}\n\tcontext"
        );
    }
}

#[test]
fn context_output_records_a_parsable_emission() {
    for printed in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let setup = setup();
        let payload = json!({"session_id":"emission-session","cwd":"/synthetic/project"});
        let observed = json!({"boot_id":"synthetic-boot"});
        let invocation = append_to_spool(
            dir.path(),
            Harness::ClaudeCode,
            "SessionStart",
            &payload,
            &observed,
            &setup,
        )
        .unwrap();
        let recorder = EmissionRecorder {
            dir: dir.path(),
            harness: Harness::ClaudeCode,
            event: "SessionStart",
            invocation: Some(&invocation),
            session: session_of(Harness::ClaudeCode, &payload, &setup),
            observed: &observed,
            setup: &setup,
        };
        let emitted = recorder.emit(
            &["first-receipt".into(), "second:receipt".into()],
            "context text is not an attribution marker",
            |harness, event, text| {
                assert_eq!(harness, Harness::ClaudeCode);
                assert_eq!(event, "SessionStart");
                assert_eq!(text, "context text is not an attribution marker");
                let path = one_spool_file(dir.path());
                assert_eq!(
                    std::fs::read_to_string(path).unwrap().lines().count(),
                    1,
                    "emission was recorded before output succeeded"
                );
                printed
            },
        );
        assert_eq!(emitted, printed);
        let path = one_spool_file(dir.path());
        let bytes = std::fs::read(&path).unwrap();
        assert!(polylogue_sources::hook_spool::open(&path).is_some());
        let step = polylogue_sources::parse::run(
            &polylogue_sources::hook_spool::HookSpool::default(),
            &mut polylogue_sources::lines::NoState::default(),
            &bytes,
            0,
        )
        .unwrap();
        assert_eq!(step.output.events.len(), if printed { 2 } else { 1 });
        assert!(step.output.messages.is_empty());
        let emissions = step
            .output
            .events
            .iter()
            .filter(|row| row.event.kind.ends_with("hook_context_emitted"))
            .collect::<Vec<_>>();
        if printed {
            assert_eq!(emissions.len(), 1);
            assert_eq!(emissions[0].event.data["invocation"], invocation);
            assert_eq!(
                emissions[0].event.data["session"],
                "claude-code:emission-session"
            );
            assert_eq!(emissions[0].event.data["hook_event"], "SessionStart");
            assert_eq!(
                emissions[0].event.data["deliveries"],
                serde_json::json!(["delivery:first-receipt", "delivery:second:receipt"])
            );
            assert_ne!(step.output.events[1].event.data["event_id"], invocation);
        } else {
            assert!(emissions.is_empty());
        }
    }
}

/// The newer Claude Code events (permission requests, failed stops,
/// subagent starts, questions) are registered only for a version a probe
/// confirmed; an unknown or older version gets the base events, and
/// removal takes them out whatever version installed them.
#[test]
fn newer_events_are_registered_only_for_a_confirmed_version() {
    use super::settings::HarnessVersion;
    let newer = |settings: &Value| {
        [
            "PermissionRequest",
            "StopFailure",
            "SubagentStart",
            "Elicitation",
        ]
        .iter()
        .filter(|e| settings["hooks"].get(**e).is_some())
        .count()
    };
    assert_eq!(
        HarnessVersion::parse("2.1.316 (Claude Code)"),
        HarnessVersion::parse("x 2.1.316")
    );
    assert!(HarnessVersion::parse("2.1.40") < HarnessVersion::parse("2.1.316"));
    assert_eq!(HarnessVersion::parse("no version"), None);
    let unknown = merge_hooks(json!({}), Harness::ClaudeCode, None, true).unwrap();
    assert_eq!(newer(&unknown), 0);
    let older = HarnessVersion::parse("2.1.40").unwrap();
    let old = merge_hooks(json!({}), Harness::ClaudeCode, Some(&older), true).unwrap();
    assert_eq!(newer(&old), 0);
    assert!(old["hooks"].get("SessionStart").is_some());
    let current = HarnessVersion::parse("2.1.316").unwrap();
    let new = merge_hooks(json!({}), Harness::ClaudeCode, Some(&current), true).unwrap();
    assert_eq!(newer(&new), 4);
    assert_eq!(
        new["hooks"]["PermissionRequest"][0]["hooks"][0]["command"],
        "polylogue internal hook PermissionRequest"
    );
    // Installing again for an older version takes the newer events out.
    let downgraded = merge_hooks(new.clone(), Harness::ClaudeCode, Some(&older), true).unwrap();
    assert_eq!(newer(&downgraded), 0);
    let removed = merge_hooks(new, Harness::ClaudeCode, None, false).unwrap();
    // A `hooks` object only Polylogue's commands filled goes with them.
    assert_eq!(removed, json!({}));
}

/// Codex 0.179.0 has the events that say a turn waits, was interrupted or
/// handed work to a subagent; an older Codex gets none of them.
#[test]
fn codex_registers_the_events_its_version_has() {
    use super::settings::HarnessVersion;
    let events = |version| {
        let version = HarnessVersion::parse(version).unwrap();
        let settings = merge_hooks(json!({}), Harness::Codex, Some(&version), true).unwrap();
        let hooks = settings["hooks"].as_object().unwrap();
        let mut events: Vec<_> = hooks.keys().cloned().collect();
        events.sort();
        events.join(" ")
    };
    assert_eq!(
        events("codex-cli 0.164.0"),
        "PostToolUse PreToolUse SessionStart Stop UserPromptSubmit"
    );
    assert_eq!(
        events("codex-cli 0.179.0"),
        "Interrupt PermissionRequest PostCompact PostToolUse PreCompact PreToolUse SessionEnd \
         SessionStart Stop SubagentStart SubagentStop UserPromptSubmit"
    );
}

/// Messages and notices are claimed only after a tool result or at a prompt,
/// never before a tool runs.
#[test]
fn the_mailbox_is_claimed_only_between_steps() {
    for harness in [Harness::ClaudeCode, Harness::Codex] {
        assert!(accepts_mail(harness, "PostToolUse"));
        assert!(accepts_mail(harness, "UserPromptSubmit"));
        assert!(!accepts_mail(harness, "PreToolUse"));
        assert!(!accepts_mail(harness, "SessionStart"));
        assert!(!accepts_mail(harness, "PermissionRequest"));
    }
    assert!(accepts_mail(Harness::GeminiCli, "AfterTool"));
    assert!(!accepts_mail(Harness::GeminiCli, "BeforeTool"));
    assert!(accepts_mail(Harness::Hermes, "pre_llm_call"));
}

/// A decision given ahead becomes Claude Code's permission decision; no
/// decision prints nothing, so the harness's own prompt stands.
#[test]
fn a_standing_answer_becomes_the_permission_decision() {
    assert_eq!(permission_output(&json!({"decision": null})), None);
    assert_eq!(
        permission_output(&json!({"decision": "approve", "text": null, "delivery": "d"})),
        Some(
            json!({"hookSpecificOutput": {"hookEventName": "PermissionRequest",
            "decision": {"behavior": "allow"}}})
        )
    );
    assert_eq!(
        permission_output(&json!({"decision": "deny", "text": "not on main"})),
        Some(
            json!({"hookSpecificOutput": {"hookEventName": "PermissionRequest",
            "decision": {"behavior": "deny", "message": "not on main"}}})
        )
    );
}

#[test]
fn a_context_timeout_emits_an_unreferenced_notice_and_reports_no_delivery() {
    use std::io::{BufRead, BufReader};
    let dir = tempfile::tempdir().unwrap();
    let setup = Setup::for_test(&engine(), dir.path());
    let listener = crate::socket::bind(&daemon_socket(&setup)).unwrap();
    listener.set_nonblocking(true).unwrap();
    let peer = std::thread::spawn(move || {
        let accept = || {
            let until = std::time::Instant::now() + Duration::from_secs(2);
            loop {
                match listener.accept() {
                    Ok((stream, _)) => break stream,
                    Err(error)
                        if error.kind() == std::io::ErrorKind::WouldBlock
                            && std::time::Instant::now() < until =>
                    {
                        std::thread::sleep(Duration::from_millis(1))
                    }
                    Err(error) => panic!("context exchange was not contacted: {error}"),
                }
            }
        };
        let mut stream = accept();
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let mut line = String::new();
        BufReader::new(&stream).read_line(&mut line).unwrap();
        let prepare: Value = serde_json::from_str(&line).unwrap();
        let failure = command_surface::Answer::ok(json!({
            "kind":"steps", "reply":{"resolved":null, "steps":[{
                "verb":"brief", "request_id":format!("{}-1", prepare["request_id"].as_str().unwrap()),
                "outcome":{"status":"failed", "error":crate::protocol::failure(polylogue_model::Code::DeadlineExceeded, "fixture timeout")}
            }]}
        }));
        write!(
            stream,
            "event: answer\ndata: {}\n\n",
            serde_json::to_string(&failure).unwrap()
        )
        .unwrap();
        listener
    });
    let reply = context(
        &setup,
        BriefAsk::SessionStart {
            cwd: "/synthetic/project".into(),
            session: None,
            source: StartSource::Startup,
        },
        None,
        ready_now() + CONTEXT_BUDGET,
    )
    .unwrap();
    let listener = peer.join().unwrap();
    assert_eq!(reply, Context::timed_out());
    // Nothing was written, so the hook reports no delivery.
    assert_eq!(
        listener.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
}

#[test]
fn file_advisory_hook_uses_the_shared_request_and_silences_timeout() {
    use std::io::{BufRead, BufReader};
    for timed_out in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let setup = Setup::for_test(&engine(), dir.path());
        let listener = crate::socket::bind(&daemon_socket(&setup)).unwrap();
        let (ready, listening) = std::sync::mpsc::sync_channel(0);
        let peer = std::thread::spawn(move || {
            ready.send(()).unwrap();
            let (mut stream, _) = listener.accept().unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            let mut line = String::new();
            BufReader::new(&stream).read_line(&mut line).unwrap();
            assert!(line.ends_with('\n'), "incomplete request: {line:?}");
            let request: Value = serde_json::from_str(&line).unwrap();
            let answer = if timed_out {
                command_surface::Answer::error(crate::protocol::failure(
                    polylogue_model::Code::DeadlineExceeded,
                    "fixture timeout",
                ))
            } else {
                command_surface::Answer::ok(
                    json!({"delivery":request["request_id"],"prepared":{"event":"advice","empty":false,"text":"one pointer", "refs":[],"left_out":[]}}),
                )
            };
            write!(
                stream,
                "event: answer\ndata: {}\n\n",
                serde_json::to_string(&answer).unwrap()
            )
            .unwrap();
            assert_eq!(request["operation"], "internal advisory");
            assert_eq!(
                request["arguments"],
                json!({"prompt":"Inspect src/parser.rs", "cwd":"/synthetic/project", "session":"codex:turn-1"})
            );
            assert_eq!(request["deadline"], 20);
            assert!(request.get("budget_tokens").is_none());
            let id = uuid::Uuid::parse_str(request["request_id"].as_str().unwrap()).unwrap();
            assert_eq!(id.get_timestamp().unwrap().to_unix().0, 1767225600);
            listener.set_nonblocking(true).unwrap();
            listener
        });
        listening.recv().unwrap();
        let result = respond(
            Harness::Codex,
            "UserPromptSubmit",
            &json!({"session_id":"turn-1","cwd":"/synthetic/project","prompt":"Inspect src/parser.rs"}),
            &setup,
            ready_now() + CONTEXT_BUDGET,
        );
        let listener = peer.join().unwrap();
        if timed_out {
            assert!(result.is_none(), "optional timeout must emit no notice");
        } else {
            assert_eq!(result.unwrap().text, "one pointer");
        }
        assert_eq!(
            listener.accept().unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock,
            "respond neither acknowledges emission nor retries preparation"
        );
    }
}

#[test]
fn a_forked_session_start_asks_for_no_context() {
    let dir = tempfile::tempdir().unwrap();
    let setup = Setup::for_test(&engine(), dir.path());
    let listener = crate::socket::bind(&daemon_socket(&setup)).unwrap();
    listener.set_nonblocking(true).unwrap();
    assert!(
        respond(
            Harness::ClaudeCode,
            "SessionStart",
            &json!({"session_id":"fork-1","cwd":"/synthetic/project","source":"fork"}),
            &setup,
            ready_now() + CONTEXT_BUDGET
        )
        .is_none()
    );
    assert_eq!(
        listener.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
}

#[test]
fn prompt_without_a_path_needs_no_advisory_exchange() {
    let dir = tempfile::tempdir().unwrap();
    let setup = Setup::for_test(&engine(), dir.path());
    let listener = crate::socket::bind(&daemon_socket(&setup)).unwrap();
    listener.set_nonblocking(true).unwrap();
    assert!(respond(Harness::Codex, "UserPromptSubmit", &json!({"session_id":"turn-1","cwd":"/synthetic/project","prompt":"Continue the current work"}), &setup, ready_now() + CONTEXT_BUDGET).is_none());
    assert_eq!(
        listener.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
}

#[test]
fn the_hook_spool_lives_under_the_state_directory() {
    let engine = polylogue_engine::Config::new(
        polylogue_engine::Roots {
            home: PathBuf::from("/synthetic/home"),
            tool_dirs: [(
                "XDG_STATE_HOME".to_owned(),
                PathBuf::from("/synthetic/state"),
            )]
            .into(),
            named: Default::default(),
        },
        "synthetic-machine".into(),
        "synthetic-host".into(),
        1,
        polylogue_model::WallClock::fixed("2026-01-01T00:00:00Z".parse().unwrap()),
    )
    .unwrap();
    assert_eq!(
        engine.spool_dir(polylogue_sources::hook_spool::ORIGIN),
        Path::new("/synthetic/state/polylogue/hooks")
    );
}

#[test]
fn an_elapsed_hook_deadline_sends_no_request_or_delivery() {
    let dir = tempfile::tempdir().unwrap();
    let setup = Setup::for_test(&engine(), dir.path());
    let listener = crate::socket::bind(&daemon_socket(&setup)).unwrap();
    listener.set_nonblocking(true).unwrap();
    let until = Instant::now();
    let result = respond(
        Harness::Codex,
        "SessionStart",
        &json!({"session_id":"turn-1", "cwd":"/synthetic/project"}),
        &setup,
        until,
    );
    assert_eq!(
        result,
        Some(HookContext {
            deliveries: Vec::new(),
            text: TIMEOUT_NOTICE.into(),
            session_start: false
        })
    );
    assert!(
        claim(
            &setup,
            &SessionId::parse("codex:turn-1").unwrap(),
            None,
            "expired",
            until
        )
        .is_none()
    );
    permission(
        &setup,
        &SessionId::parse("claude-code:turn-1").unwrap(),
        &json!({"tool_name":"Read","tool_input":{}}),
        "expired",
        until,
    );
    assert_eq!(
        listener.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
}

#[test]
fn expired_multi_session_context_emits_one_unreferenced_notice() {
    let setup = setup();
    let result = respond(
        Harness::Codex,
        "UserPromptSubmit",
        &json!({"session_id":"turn-1", "prompt":"codex:aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee codex:bbbbbbbb-cccc-dddd-eeee-ffffffffffff"}),
        &setup,
        Instant::now(),
    );
    assert_eq!(
        result,
        Some(HookContext {
            deliveries: Vec::new(),
            text: TIMEOUT_NOTICE.into(),
            session_start: false
        })
    );
}

/// docs/agent-context.md: three or more pasted sessions inject one index,
/// asked for in one request that names them all.
#[test]
fn three_pasted_sessions_give_one_index() {
    use std::io::{BufRead, BufReader};
    let dir = tempfile::tempdir().unwrap();
    let setup = Setup::for_test(&engine(), dir.path());
    let listener = crate::socket::bind(&daemon_socket(&setup)).unwrap();
    let peer = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let mut line = String::new();
        BufReader::new(&stream).read_line(&mut line).unwrap();
        let request: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(request["operation"], "rows");
        assert_eq!(
            request["arguments"],
            json!({
                "steps": [{
                    "verb": "brief",
                    "for": "codex:receiving",
                    "mentions": ["session:claude-code:s1", "session:claude-code:s2", "session:claude-code:s3"],
                }],
            })
        );
        let response = command_surface::Answer::ok(json!({
            "kind":"steps", "reply":{"resolved":null, "steps":[{
                "verb":"brief", "request_id":format!("{}-1", request["request_id"].as_str().unwrap()),
                "outcome":{"status":"done", "reply":{"kind":"brief", "reply":{
                    "delivery":"index-1", "prepared":{"event":"session_brief", "empty":false, "text":"session index", "refs":[], "left_out":[]}
                }}}
            }]}
        }));
        write!(
            stream,
            "event: answer\ndata: {}\n\n",
            serde_json::to_string(&response).unwrap()
        )
        .unwrap();
        // No second request arrives: one index, not a takeover per session.
        let mut rest = String::new();
        assert_eq!(BufReader::new(&stream).read_line(&mut rest).unwrap_or(0), 0);
    });
    let reply = prompt_context(
        Harness::Codex,
        &json!({"session_id": "receiving"}),
        "compare claude-code:s1, claude-code:s2 and claude-code:s3",
        &setup,
        ready_now() + CONTEXT_BUDGET,
    );
    peer.join().unwrap();
    assert_eq!(
        reply,
        Some(Context {
            deliveries: vec![HookDelivery {
                id: "index-1".into(),
                record: None
            }],
            text: "session index".into(),
            timed_out: false,
        })
    );
}

#[test]
fn a_hook_that_cannot_reach_the_daemon_names_the_cause() {
    let dir = tempfile::tempdir().unwrap();
    let request = command_surface::RunnableRequest::new("status", json!({}), "status");
    let budget = Duration::from_millis(50);
    // Refused: no daemon listens on the socket.
    let missing = dir.path().join("missing.sock");
    let cause = exchange(&missing, &request, HookDeadline::after(budget)).unwrap_err();
    assert!(matches!(cause, HookNoAnswer::NotRunning(_)), "{cause:?}");
    assert_eq!(
        cause.to_string(),
        format!(
            "no daemon answers on {}; start it with `polylogue daemon`, or start its service",
            missing.display()
        )
    );
    // Timeout: a daemon that accepts and never answers.
    let silent = dir.path().join("silent.sock");
    let listener = crate::socket::bind(&silent).unwrap();
    let held = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut request = Vec::new();
        stream.read_to_end(&mut request).unwrap();
    });
    let cause = exchange(&silent, &request, HookDeadline::after(budget)).unwrap_err();
    assert_eq!(cause.to_string(), "the daemon did not answer within 50 ms");
    held.join().unwrap();
    // Decode: an answer line that is not an answer.
    let garbled = dir.path().join("garbled.sock");
    let listener = crate::socket::bind(&garbled).unwrap();
    let answering = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut line = String::new();
        std::io::BufRead::read_line(&mut std::io::BufReader::new(&stream), &mut line).unwrap();
        writeln!(stream, "not an answer").unwrap();
    });
    let cause = exchange(&garbled, &request, HookDeadline::after(budget)).unwrap_err();
    assert!(matches!(cause, HookNoAnswer::Undecodable(_)), "{cause:?}");
    assert!(
        cause
            .to_string()
            .starts_with("the daemon's answer could not be decoded: "),
        "{cause}"
    );
    answering.join().unwrap();
}

#[test]
fn capture_only_records_start_and_prompt_without_preparing_context() {
    let archive = polylogue_testkit::Morrow::build(polylogue_testkit::MorrowSet::Main);
    let mut setup = Setup::for_test(&archive.config(), &archive.root);
    setup.inputs.capture_only = true;
    let spool = setup.spool();
    let previous = spool_files(&spool);
    let session = polylogue_testkit::session(1);
    for (event, payload) in [
        (
            "SessionStart",
            json!({"session_id":session.native(), "cwd":"/home/op/morrow", "source":"startup"}),
        ),
        (
            "UserPromptSubmit",
            json!({"session_id":session.native(), "cwd":"/home/op/morrow", "prompt":session.to_string()}),
        ),
    ] {
        assert_eq!(
            run_event(
                Harness::ClaudeCode,
                event,
                payload,
                &setup,
                ready_now() + CONTEXT_BUDGET,
                |_, _, _| panic!("capture-only hook emitted context")
            ),
            ExitCode::SUCCESS
        );
    }
    let captured: Vec<Value> = spool_files(&spool)
        .into_iter()
        .filter(|path| !previous.contains(path))
        .flat_map(|path| {
            std::fs::read_to_string(path)
                .unwrap()
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect::<Vec<Value>>()
        })
        .collect();
    let events: Vec<_> = captured
        .iter()
        .map(|record| record["event"].as_str().unwrap())
        .collect();
    assert_eq!(events, ["SessionStart", "UserPromptSubmit"]);
}

#[test]
fn a_morrow_session_start_without_context_is_stored_and_counted_after_daemon_start() {
    use crate::daemon::server::Server;
    let archive = polylogue_testkit::Morrow::build(polylogue_testkit::MorrowSet::Main);
    let setup = Setup::for_test(&archive.config(), &archive.root);
    let spool = setup.spool();
    let previous = spool_files(&spool);
    let new_spool = || {
        let new: Vec<_> = spool_files(&spool)
            .into_iter()
            .filter(|path| !previous.contains(path))
            .collect();
        let [path] = new.as_slice() else {
            panic!("expected one new hook segment, got {new:?}");
        };
        std::fs::read_to_string(path).unwrap()
    };
    let session = polylogue_testkit::session(1);
    let payload =
        json!({"session_id":session.native(), "cwd":"/home/op/morrow", "source":"startup"});
    assert_eq!(
        run_event(
            Harness::ClaudeCode,
            "SessionStart",
            payload.clone(),
            &setup,
            ready_now() + CONTEXT_BUDGET,
            |_, _, _| panic!("no context to emit")
        ),
        ExitCode::SUCCESS
    );
    let mut runtime = crate::test_daemon::start_runtime(&archive.root, archive.config()).unwrap();
    let mut server = Server::start(std::sync::Arc::clone(&runtime.daemon)).unwrap();
    crate::test_daemon::wait_until_idle(&runtime.daemon);
    let status = crate::protocol::into_value(crate::test_daemon::call(
        &runtime.daemon,
        "status",
        json!({"wait":"5s"}),
    ))
    .unwrap();
    assert_eq!(
        status["session_starts_without_context"],
        json!({
            "since":"2026-10-07T10:00:00Z", "causes":{"daemon_unreachable":1}
        })
    );
    let rows = crate::protocol::into_value(crate::test_answers::listing(crate::test_daemon::call(
        &runtime.daemon,
        "rows",
        json!({"selection":"events where kind:hook_session_context", "fields":["data", "session"]}),
    )))
    .unwrap();
    assert_eq!(rows["count"], 1, "{rows}");
    assert_eq!(rows["rows"][0]["session"], session.to_string());
    let data = &rows["rows"][0]["data"];
    assert_eq!(data["outcome"], "not_given");
    assert_eq!(data["cause"], "daemon_unreachable");
    assert_eq!(data["cwd"], "/home/op/morrow");
    assert_eq!(
        data["detail"],
        format!(
            "no daemon answers on {}; start it with `polylogue daemon`, or start its service",
            setup.paths.socket(&archive.root).display()
        )
    );
    for (reference, expected) in [
        (
            "claude-code:absent",
            "session claude-code:absent is not in the archive (yet)",
        ),
        (
            "https://chatgpt.com/c/absent",
            "session chatgpt:absent is not in the archive (yet); capture it with `polylogue import chatgpt`",
        ),
    ] {
        let reply = respond(
            Harness::ClaudeCode,
            "UserPromptSubmit",
            &json!({"session_id":session.native(), "prompt":reference}),
            &setup,
            ready_now() + CONTEXT_BUDGET,
        )
        .unwrap();
        assert_eq!(reply.text, expected);
    }
    let mut text = String::new();
    assert_eq!(
        run_event(
            Harness::Hermes,
            "pre_llm_call",
            json!({"session_id":"starting", "extra":{"is_first_turn":true,"user_message":"claude-code:absent"}}),
            &setup,
            ready_now() + CONTEXT_BUDGET,
            |_, _, context| {
                text = context.into();
                true
            }
        ),
        ExitCode::SUCCESS
    );
    assert_eq!(
        text,
        "session claude-code:absent is not in the archive (yet)"
    );
    let text = new_spool();
    let starts: Vec<Value> = text
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .filter(|line| line["provider"] == "hermes" && line["event"] == "SessionContext")
        .collect();
    assert_eq!(starts.len(), 1);
    assert_eq!(
        starts[0]["payload"],
        json!({"outcome":"not_given", "cause":"directory", "detail":"the hook payload names no working directory"})
    );
    assert_eq!(
        context(
            &setup,
            BriefAsk::SessionStart {
                cwd: "/home/op/morrow".into(),
                session: Some(session.clone()),
                source: StartSource::Startup,
            },
            Some(1),
            ready_now() + CONTEXT_BUDGET
        ),
        None
    );
    let text = new_spool();
    let last: Value = serde_json::from_str(text.lines().last().unwrap()).unwrap();
    assert_eq!(last["event"], "SessionContext");
    assert_eq!(last["payload"]["outcome"], "not_given");
    assert_eq!(last["payload"]["cause"], "refusal");
    let mut config = archive.config();
    config.clock = polylogue_model::WallClock::fixed("2026-10-07T10:00:01Z".parse().unwrap());
    let setup = Setup::for_test(&config, &archive.root);
    let mut text = String::new();
    assert_eq!(
        run_event(
            Harness::ClaudeCode,
            "SessionStart",
            payload.clone(),
            &setup,
            ready_now() + CONTEXT_BUDGET,
            |_, _, context| {
                text = context.into();
                true
            }
        ),
        ExitCode::SUCCESS
    );
    assert!(
        text.contains("Polylogue brief for /home/op/morrow"),
        "{text}"
    );
    server.shutdown().unwrap();
    runtime.shutdown().unwrap();
    let mut runtime = crate::test_daemon::start_runtime(&archive.root, archive.config()).unwrap();
    crate::test_daemon::wait_until_idle(&runtime.daemon);
    let status = crate::protocol::into_value(crate::test_daemon::call(
        &runtime.daemon,
        "status",
        json!({"wait":"5s"}),
    ))
    .unwrap();
    assert_eq!(
        status["session_starts_without_context"],
        json!({"since":null, "causes":{}})
    );
    runtime.shutdown().unwrap();
    let mut config = archive.config();
    config.clock =
        polylogue_model::WallClock::fixed("2026-10-07T10:00:01.000000001Z".parse().unwrap());
    let setup = Setup::for_test(&config, &archive.root);
    let mut text = String::new();
    assert_eq!(
        run_event(
            Harness::ClaudeCode,
            "SessionStart",
            payload,
            &setup,
            Instant::now(),
            |_, _, context| {
                text = context.into();
                true
            }
        ),
        ExitCode::SUCCESS
    );
    assert_eq!(text, TIMEOUT_NOTICE);
    let mut runtime = crate::test_daemon::start_runtime(&archive.root, archive.config()).unwrap();
    crate::test_daemon::wait_until_idle(&runtime.daemon);
    let status = crate::protocol::into_value(crate::test_daemon::call(
        &runtime.daemon,
        "status",
        json!({"wait":"5s"}),
    ))
    .unwrap();
    assert_eq!(
        status["session_starts_without_context"],
        json!({"since":"2026-10-07T10:00:01.000000001Z", "causes":{"timeout":1}})
    );
    runtime.shutdown().unwrap();
}

#[test]
fn a_session_start_names_a_wrong_archive_path() {
    let dir = tempfile::tempdir().unwrap();
    let setup = Setup::for_test(
        &crate::test_daemon::engine_config(dir.path().join("home")),
        &dir.path().join("absent"),
    );
    assert_eq!(
        respond(
            Harness::Codex,
            "SessionStart",
            &json!({"session_id":"s1", "cwd":"/home/op/morrow"}),
            &setup,
            ready_now() + CONTEXT_BUDGET
        ),
        None
    );
    let spool = setup.spool();
    let path = one_spool_file(&spool);
    let text = std::fs::read_to_string(path).unwrap();
    let record: Value = serde_json::from_str(text.trim()).unwrap();
    assert_eq!(record["event"], "SessionContext");
    assert_eq!(record["payload"]["cause"], "archive_path");
    assert_eq!(
        record["payload"]["detail"],
        format!(
            "no archive at {}; check the archive path",
            setup.archive.display()
        )
    );
}

#[test]
fn a_failed_spool_write_leaves_the_harness_running() {
    use crate::daemon::server::Server;
    let archive = polylogue_testkit::Morrow::build(polylogue_testkit::MorrowSet::Main);
    let mut runtime = crate::test_daemon::start_runtime(&archive.root, archive.config()).unwrap();
    let mut server = Server::start(std::sync::Arc::clone(&runtime.daemon)).unwrap();
    let setup = Setup::for_test(
        &crate::test_daemon::engine_config(archive.dir.path().join("blocked-home")),
        &archive.root,
    );
    let spool = setup.spool();
    std::fs::create_dir_all(spool.parent().unwrap()).unwrap();
    std::fs::write(&spool, "synthetic unwritable spool").unwrap();
    assert_eq!(
        run_event(
            Harness::Codex,
            "SessionStart",
            json!({"session_id":"s1", "cwd":"/home/op/morrow"}),
            &setup,
            ready_now() + CONTEXT_BUDGET,
            |_, _, _| panic!("no context to emit after a failed spool write")
        ),
        ExitCode::SUCCESS
    );
    assert_eq!(
        std::fs::read_to_string(spool).unwrap(),
        "synthetic unwritable spool"
    );
    server.shutdown().unwrap();
    runtime.shutdown().unwrap();
}

/// The hook's harnesses are the declared ones, in declaration order, and
/// each is spelled on the command line as its declaration names it.
#[test]
fn hook_harnesses_are_the_declared_harnesses() {
    let declared: Vec<&str> = polylogue_model::live::channel::HARNESSES
        .iter()
        .map(|harness| harness.name)
        .collect();
    let hooked: Vec<&str> = Harness::ALL.iter().map(|h| h.origin()).collect();
    assert_eq!(hooked, declared);
    for harness in Harness::ALL {
        assert_eq!(
            serde_json::to_value(harness).unwrap(),
            serde_json::json!(harness.origin())
        );
        assert_eq!(Harness::parse(harness.origin()), Some(harness));
    }
}
