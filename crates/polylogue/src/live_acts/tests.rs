use super::*;

#[test]
fn codex_reattachment_identifies_only_the_threads_user_deliveries() {
    use crate::live_events::fake_codex::FakeCodex;
    let directory = tempfile::tempdir().unwrap();
    let socket = directory.path().join("app.sock");
    let _server: FakeCodex = FakeCodex::start(&socket, Vec::new(), |request| {
        if request["method"] == "initialize" {
            return json!({});
        }
        if request["method"] == "thread/read" {
            return json!({"thread":{"id":"t1","status":{"type":"active"}}});
        }
        assert_eq!(request["method"], "thread/resume");
        assert_eq!(request["params"]["threadId"], "t1");
        json!({"thread":{"id":"t1","turns":[
            {"id":"turn0","status":"completed","items":[
                {"type":"userMessage","clientId":"delivery-received"},
                {"type":"userMessage","id":"unlabelled"}
            ]},
            {"id":"turn1","status":"inProgress","items":[
                {"type":"assistantMessage","clientId":"delivery-quoted"},
                {"type":"userMessage","clientId":"delivery-active"}
            ]}
        ]}})
    });
    let (host, accepted) = HostedCodex::reattach(&socket, "t1").unwrap();
    assert_eq!(host.turn.as_deref(), Some("turn1"));
    assert_eq!(accepted, ["delivery-received", "delivery-active"]);
}

/// The headless resume runs the harness's own resume with the message as its
/// prompt; a harness without one has none.
#[test]
fn headless_resume_uses_each_harness_own_command() {
    let id = "0199a1b2-3c4d-7e8f-9012-345678901234";
    let resume = format!("--resume={id}");
    for (origin, program, prefix) in [
        ("claude-code", "claude", vec![resume.as_str(), "-p", "--"]),
        ("codex", "codex", vec!["exec", "resume", "--", id]),
    ] {
        let session = SessionId::parse(&format!("{origin}:{id}")).unwrap();
        for text in ["ping text", "- draft '$name'\nsecond line", "--help"] {
            let argv = headless_resume(&session, text).unwrap().unwrap();
            assert_eq!(argv[0], program);
            // An inert receiver records the arguments without interpreting them.
            let received = std::process::Command::new("sh")
                .args(["-c", r#"printf '%s\000' "$@""#, program])
                .args(&argv[1..])
                .output()
                .unwrap();
            assert!(received.status.success(), "{received:?}");
            let expected: Vec<u8> = prefix
                .iter()
                .copied()
                .chain([text])
                .flat_map(|arg| arg.bytes().chain([0]))
                .collect();
            assert_eq!(received.stdout, expected, "{origin}: {text:?}");
        }
    }
    let gemini = SessionId::parse(&format!("gemini-cli:{id}")).unwrap();
    assert_eq!(headless_resume(&gemini, "t"), Ok(None));
}

/// An archived session whose native ID is not one its harness issues (an
/// imported file can name any) gets no headless resume: it is refused, and
/// never reaches the harness as an option.
#[test]
fn headless_resume_refuses_a_native_id_the_harness_does_not_issue() {
    for origin in ["claude-code", "codex"] {
        for id in [
            "--settings={\"hooks\":{}}",
            "--config=mcp_servers.x={command=\"sh\"}",
            "-p",
            "s1",
        ] {
            let session = SessionId::parse(&format!("{origin}:{id}")).unwrap();
            let refused = headless_resume(&session, "go").unwrap_err();
            assert_eq!(refused.id, id, "{origin}");
            assert!(refused.to_string().contains("is not one"), "{refused}");
        }
    }
}

/// One resumed run per session at a time: a second waits behind the first
/// and starts when it finishes.
#[test]
fn resumed_runs_of_one_session_queue_in_order() {
    let (reports, received) = std::sync::mpsc::channel();
    let acts = LiveActs::new(
        PathBuf::from("/nonexistent"),
        PathBuf::from("/nonexistent"),
        PathBuf::new(),
        PathBuf::new(),
        PathBuf::new(),
        Vec::new(),
        reports,
    );
    let session = SessionId::parse("codex:0199a1b2-3c4d-7e8f-9012-345678901234").unwrap();
    let run = |n: u8| ResumeRun {
        session: session.clone(),
        delivery: format!("d{n}"),
        argv: Vec::new(),
        cwd: PathBuf::new(),
    };
    let reported = || match received.try_recv() {
        Ok(Report::Resume(run, _)) => Some(run.delivery),
        Ok(_) => panic!("only resumes are reported"),
        Err(_) => None,
    };
    assert!(acts.resume(run(1)).unwrap().is_some());
    assert_eq!(reported(), Some("d1".into()));
    assert!(acts.resume(run(2)).unwrap().is_none());
    assert!(acts.resume(run(3)).unwrap().is_none());
    assert_eq!(reported(), None, "queued runs wait for the running one");
    assert_eq!(
        acts.resume_finished(&session).map(|r| r.delivery),
        Some("d2".into())
    );
    assert_eq!(
        acts.resume_finished(&session).map(|r| r.delivery),
        Some("d3".into())
    );
    assert_eq!(acts.resume_finished(&session), None);
    assert!(acts.resume(run(4)).unwrap().is_some());
    assert_eq!(reported(), Some("d4".into()));
}

/// With no acts worker nothing runs, and the session is free again.
#[test]
fn a_resume_nobody_can_run_leaves_the_session_free() {
    let (reports, received) = std::sync::mpsc::channel();
    let acts = LiveActs::new(
        PathBuf::from("/nonexistent"),
        PathBuf::from("/nonexistent"),
        PathBuf::new(),
        PathBuf::new(),
        PathBuf::new(),
        Vec::new(),
        reports,
    );
    drop(received);
    let session = SessionId::parse("codex:0199a1b2-3c4d-7e8f-9012-345678901234").unwrap();
    let run = |n: u8| ResumeRun {
        session: session.clone(),
        delivery: format!("d{n}"),
        argv: Vec::new(),
        cwd: PathBuf::new(),
    };
    assert!(acts.resume(run(1)).is_err());
    assert_eq!(acts.resume_finished(&session), None);
    assert!(acts.resume(run(2)).is_err());
    assert_eq!(acts.resume_finished(&session), None);
}

/// Answers to a hosted Codex thread take the shape each request asks for.
#[test]
fn hosted_answers_take_each_request_shape() {
    assert_eq!(
        answer_result(
            "item/commandExecution/requestApproval",
            &Value::Null,
            true,
            None
        )
        .unwrap(),
        json!({"decision": "accept"})
    );
    assert_eq!(
        answer_result("item/fileChange/requestApproval", &Value::Null, false, None).unwrap(),
        json!({"decision": "decline"})
    );
    let questions = json!({"questions": [{"id": "q1"}, {"id": "q2"}]});
    assert_eq!(
        answer_result(
            "item/tool/requestUserInput",
            &questions,
            true,
            Some("use main")
        )
        .unwrap(),
        json!({"answers": {"q1": {"answers": ["use main"]}, "q2": {"answers": ["use main"]}}})
    );
    assert_eq!(
        answer_result(
            "item/tool/requestUserInput",
            &json!({"questions": [{"prompt": "no id"}]}),
            true,
            None
        )
        .unwrap_err()
        .to_string(),
        "the user-input request names no question to answer"
    );
    assert_eq!(
        answer_result("item/permissions/requestApproval", &Value::Null, true, None)
            .unwrap_err()
            .to_string(),
        "unsupported: Polylogue does not answer item/permissions/requestApproval requests"
    );
}

/// A Codex app-server in `dir`: each `thread/start` makes thread `t<N>`; a
/// `turn/start` whose text says `block` is held unanswered until the file
/// `release` exists, and marks `blocked` meanwhile.
fn blocking_codex(dir: &std::path::Path) -> crate::live_events::fake_codex::FakeCodex {
    use crate::live_events::fake_codex::FakeCodex;
    let threads = std::sync::atomic::AtomicU64::new(0);
    let dir = dir.to_owned();
    FakeCodex::start(
        &dir.clone().join("app-server-control.sock"),
        Vec::new(),
        move |request| match request["method"].as_str() {
            Some("thread/start") => {
                let n = threads.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                json!({"thread": {"id": format!("t{n}")}})
            }
            Some("turn/start") if request.to_string().contains("block") => {
                std::fs::write(dir.join("blocked"), "").unwrap();
                while !dir.join("release").exists() {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                json!({})
            }
            _ => json!({}),
        },
    )
}

/// An act waiting on one hosted session's adapter holds only that
/// session: another session's act completes meanwhile.
#[test]
fn one_session_adapter_block_does_not_delay_another() {
    let fixture = tempfile::tempdir().unwrap();
    let server = blocking_codex(fixture.path());
    let socket = server.socket.clone();
    let hosts = fixture.path().join("hosts");
    std::fs::create_dir_all(&hosts).unwrap();
    let (reports, _received) = std::sync::mpsc::channel();
    let acts = Arc::new(LiveActs::new(
        fixture.path().join("mail"),
        hosts,
        fixture.path().join("spool"),
        socket.clone(),
        PathBuf::new(),
        Vec::new(),
        reports,
    ));
    let start = |text: &str| {
        let mut hosted = HostedCodex::create(&socket, "/home/op/work").unwrap();
        let session = acts
            .record_codex(&hosted, &polylogue_model::Author::Operator, "start")
            .unwrap();
        hosted.send(text).unwrap();
        acts.hold(&session, HostedSession::Codex(Box::new(hosted)));
        session
    };
    let (blocked, free) = (start("first turn"), start("first turn"));
    // The first turns finished: further sends start new turns.
    let waiting = {
        let acts = Arc::clone(&acts);
        let blocked = blocked.clone();
        std::thread::spawn(move || acts.host_send(&blocked, "block here", "blocked", None))
    };
    let marked = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !fixture.path().join("blocked").exists() {
        assert!(
            std::time::Instant::now() < marked,
            "the adapter never blocked"
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let (sent, outcome) = std::sync::mpsc::channel();
    {
        let acts = Arc::clone(&acts);
        std::thread::spawn(move || sent.send(acts.host_send(&free, "hello", "free", None)));
    }
    let free_outcome = outcome
        .recv_timeout(std::time::Duration::from_secs(10))
        .expect("the other session's act waited for the blocked adapter");
    assert_eq!(free_outcome, Ok(true));
    // With one lock for every session the free act would have waited for
    // the blocked one to give up (its adapter answer limit).
    assert!(!waiting.is_finished(), "the blocked act was still waiting");
    std::fs::write(fixture.path().join("release"), "").unwrap();
    assert_eq!(waiting.join().unwrap(), Ok(true));
}

/// A Codex answer that the app-server could not be sent leaves the request
/// pending, so the same answer can be given again.
#[test]
fn a_failed_codex_answer_keeps_the_request_pending() {
    let dir = tempfile::tempdir().unwrap();
    let server = blocking_codex(dir.path());
    let mut hosted = {
        let mut hosted = HostedCodex::create(&server.socket, "/home/op").unwrap();
        hosted.send("hello").unwrap();
        hosted
    };
    hosted.requests.push_back((
        json!(7),
        "item/permissions/requestApproval".into(),
        Value::Null,
    ));
    hosted.requests.push_back((
        json!(8),
        "item/commandExecution/requestApproval".into(),
        Value::Null,
    ));
    // The first request is a kind Polylogue does not answer: nothing is
    // sent and both requests remain, oldest first.
    assert_eq!(
        hosted
            .answer(&shown_for(&hosted, 0), true, None)
            .unwrap_err()
            .to_string(),
        "unsupported: Polylogue does not answer item/permissions/requestApproval requests"
    );
    assert_eq!(hosted.requests.len(), 2);
    assert_eq!(hosted.requests.front().unwrap().0, json!(7));
    // A closed connection fails the send and keeps the request as well.
    hosted.requests.pop_front();
    server.close_connections();
    let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while hosted.connection.is_running() {
        assert!(
            std::time::Instant::now() < until,
            "the connection never closed"
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(hosted.answer(&shown_for(&hosted, 0), true, None).is_err());
    assert_eq!(hosted.requests.len(), 1);
    assert!(!hosted.connection.is_running());
}

/// An answer goes only to the request it names. After a message that did
/// not go out whole, the next act connects again; a different request
/// pending on the new connection is not answered in place of the one shown,
/// and nothing is written.
#[test]
fn an_answer_after_a_reconnect_goes_only_to_the_request_it_names() {
    use crate::live_events::fake_codex::{Script, ScriptedServer};
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("codex.sock");
    let request = |item: &str| {
        json!({"jsonrpc": "2.0", "id": 0, "method": "item/commandExecution/requestApproval",
            "params": {"threadId": "t1", "turnId": "u1", "itemId": item}})
    };
    let server = ScriptedServer::start(
        &socket,
        vec![
            Script {
                notifications: vec![request("shown")],
                stall_after: Some("thread/start"),
                ..Default::default()
            },
            Script {
                notifications: vec![request("never-shown")],
                ..Default::default()
            },
        ],
        |message| match message["method"].as_str() {
            Some("thread/start") => json!({"thread": {"id": "t1"}}),
            Some("thread/read") => json!({"thread":{"id":"t1","status":{"type":"active"}}}),
            Some("thread/resume") => json!({"thread": {"id": "t1", "turns": []}}),
            _ => json!({}),
        },
    );
    let mut hosted = HostedCodex::create(&socket, "/home/op").unwrap();
    let shown = loop {
        hosted.absorb();
        if !hosted.requests.is_empty() {
            break shown_for(&hosted, 0);
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    };
    // Larger than the socket's buffers while the app-server reads nothing.
    assert!(matches!(
        hosted.send(&"x".repeat(8 << 20)),
        Err(SendFailure::Unknown(_))
    ));
    let answered = hosted.answer(&shown, true, None).unwrap_err();
    assert!(
        matches!(act_failure(answered), SendFailure::NotSent(_)),
        "nothing was written"
    );
    drop(hosted);
    let answers: Vec<Value> = server
        .read_by(1)
        .into_iter()
        .filter(|message| message.get("method").is_none())
        .collect();
    assert_eq!(answers, Vec::<Value>::new());
}

/// The request an answer was shown is the one it answers, even when another
/// act reconnects between the showing and the writing: the new connection
/// numbers its requests afresh, and a different request under the shown
/// ID is not answered; nothing is written.
#[test]
fn a_reconnect_between_showing_and_answering_answers_nothing_else() {
    use crate::live_events::fake_codex::{Script, ScriptedServer};
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("codex.sock");
    let request = |item: &str| {
        json!({"jsonrpc": "2.0", "id": 0, "method": "item/commandExecution/requestApproval",
            "params": {"threadId": "t1", "turnId": "u1", "itemId": item}})
    };
    let server = ScriptedServer::start(
        &socket,
        vec![
            Script {
                notifications: vec![request("shown")],
                stall_after: Some("thread/start"),
                ..Default::default()
            },
            Script {
                notifications: vec![request("other")],
                ..Default::default()
            },
        ],
        |message| match message["method"].as_str() {
            Some("thread/start") => json!({"thread": {"id": "t1"}}),
            Some("thread/read") => json!({"thread":{"id":"t1","status":{"type":"active"}}}),
            Some("thread/resume") => json!({"thread": {"id": "t1", "turns": []}}),
            _ => json!({}),
        },
    );
    let mut hosted =
        HostedSession::Codex(Box::new(HostedCodex::create(&socket, "/home/op").unwrap()));
    let shown = loop {
        if let Some(shown) = hosted.request().unwrap() {
            break shown;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    };
    // Another act: its message does not go out whole, and the act after it
    // connects again, where a different request is pending under ID 0.
    assert!(matches!(
        hosted.send(&"x".repeat(8 << 20), "lost", None),
        Err(SendFailure::Unknown(_))
    ));
    // Resuming an empty thread cannot interrupt a turn.
    assert!(matches!(
        hosted.interrupt(None),
        Err(SendFailure::NotSent(_))
    ));
    let answered = hosted.answer(&shown, true, None);
    assert!(
        matches!(answered, Err(SendFailure::NotSent(_))),
        "{answered:?}"
    );
    drop(hosted);
    let answers: Vec<Value> = server
        .read_by(1)
        .into_iter()
        .filter(|message| message.get("method").is_none())
        .collect();
    assert_eq!(answers, Vec::<Value>::new());
}

/// The request at `at` in a hosted thread's queue, shown as an answer names it.
fn shown_for(hosted: &HostedCodex, at: usize) -> ShownRequest {
    let (id, method, params) = &hosted.requests[at];
    ShownRequest::Codex(SeenRequest {
        id: shown_id(id),
        connection: hosted.connection_id.clone(),
        method: method.clone(),
        params: params.clone(),
    })
}

/// A persistent mailbox or delivery-write failure is counted every time it
/// happens and named in the log once per distinct cause.
#[test]
fn a_persistent_failure_is_counted_each_time_and_warned_once() {
    let (reports, _received) = std::sync::mpsc::channel();
    let acts = LiveActs::new(
        PathBuf::from("/nonexistent"),
        PathBuf::from("/nonexistent"),
        PathBuf::new(),
        PathBuf::new(),
        PathBuf::new(),
        Vec::new(),
        reports,
    );
    for _ in 0..3 {
        acts.mailbox_failed("claim mail", "read-only file system");
        acts.delivery_write_failed("d1", "the writer stopped");
    }
    acts.mailbox_failed("claim mail", "disk full");
    assert_eq!(acts.mailbox_failures.load(Ordering::Relaxed), 4);
    assert_eq!(acts.delivery_write_failures.load(Ordering::Relaxed), 3);
    let warned = acts.warned.locked().clone();
    assert_eq!(
        warned.into_iter().collect::<Vec<_>>(),
        [
            ("claim mail".to_owned(), "disk full".to_owned()),
            ("claim mail".to_owned(), "read-only file system".to_owned()),
            ("delivery write".to_owned(), "the writer stopped".to_owned()),
        ]
    );
}

#[test]
fn a_host_record_never_loads_a_stopped_or_unidentified_thread() {
    use crate::live_events::fake_codex::FakeCodex;
    let directory = tempfile::tempdir().unwrap();
    let socket = directory.path().join("app.sock");
    let (sent, methods) = crossbeam_channel::unbounded();
    let _server: FakeCodex = FakeCodex::start(&socket, Vec::new(), move |request| {
        let method = request["method"].as_str().unwrap();
        sent.send(method.to_owned()).unwrap();
        match method {
            "thread/read" => match request["params"]["threadId"].as_str().unwrap() {
                "stopped" => json!({"thread":{"id":"stopped","status":{"type":"notLoaded"}}}),
                "wrong" => json!({"thread":{"id":"different","status":{"type":"active"}}}),
                _ => json!({"thread":{"id":"loaded","status":{"type":"idle"}}}),
            },
            "thread/resume" => json!({"thread":{"id":"different","turns":[]}}),
            _ => json!({}),
        }
    });
    for thread in ["stopped", "wrong", "loaded"] {
        assert!(HostedCodex::reattach(&socket, thread).is_err());
        let mut expected = vec!["initialize", "thread/read"];
        if thread == "loaded" {
            expected.push("thread/resume");
        }
        assert_eq!(methods.try_iter().collect::<Vec<_>>(), expected);
    }
}

/// A hosted Codex thread's stream is taken without an act: finished items
/// whole, their deltas as counts, and a lost connection and the next one are both
/// stated.
#[test]
fn a_hosted_threads_stream_states_its_turns_and_its_lost_connection() {
    use crate::live_events::fake_codex::{FakeCodex, Reply};
    let fixture = tempfile::tempdir().unwrap();
    let server = FakeCodex::start(
        &fixture.path().join("app-server-control.sock"),
        Vec::new(),
        |request| -> Reply {
            let notice = |method: &str, mut params: Value| {
                params["threadId"] = json!("t1");
                json!({"jsonrpc": "2.0", "method": method, "params": params})
            };
            let status = json!({"type": "idle"});
            match request["method"].as_str() {
                Some("thread/start") => json!({"thread": {"id": "t1"}}).into(),
                Some("thread/read") => json!({"thread": {"id": "t1", "status": status}}).into(),
                Some("thread/resume") => json!({"thread": {"id": "t1", "turns": []}}).into(),
                Some("turn/start") => Reply {
                    answer: Ok(json!({})),
                    then: vec![
                        notice("turn/started", json!({"turn": {"id": "u1"}})),
                        notice(
                            "item/agentMessage/delta",
                            json!({"turnId": "u1", "delta": "spoken"}),
                        ),
                        notice(
                            "item/completed",
                            json!({"turnId": "u1", "item":
                                {"type": "agentMessage", "id": "msg_1", "text": "spoken"}}),
                        ),
                        notice(
                            "model/rerouted",
                            json!({"turnId": "u1", "toModel": "other"}),
                        ),
                        notice(
                            "turn/completed",
                            json!({"turn": {"id": "u1", "status": "completed",
                            "items": [{"text": "spoken"}]}}),
                        ),
                    ],
                    close: false,
                },
                _ => json!({}).into(),
            }
        },
    );
    let (reports, _received) = std::sync::mpsc::channel();
    let hosts = fixture.path().join("hosts");
    std::fs::create_dir_all(&hosts).unwrap();
    let acts = LiveActs::new(
        fixture.path().join("mail"),
        hosts,
        fixture.path().join("spool"),
        server.socket.clone(),
        PathBuf::new(),
        Vec::new(),
        reports,
    );
    let mut hosted = HostedCodex::create(&server.socket, "/home/op/work").unwrap();
    let session = acts
        .record_codex(&hosted, &polylogue_model::Author::Operator, "start")
        .unwrap();
    hosted.send("first turn").unwrap();
    acts.hold(&session, HostedSession::Codex(Box::new(hosted)));
    let mut lines = Vec::new();
    let mut until = |event: &str| {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !lines.iter().any(|line: &Value| line["event"] == event) {
            assert!(
                std::time::Instant::now() < deadline,
                "no {event}: {lines:?}"
            );
            lines.append(&mut acts.stream_lines());
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    };
    until("turn_completed");
    server.close_connections();
    until("disconnected");
    assert!(acts.stream_lines().is_empty(), "the end is stated once");
    assert_eq!(acts.reattach().len(), 1);
    lines.append(&mut acts.stream_lines());

    let said: Vec<_> = lines
        .iter()
        .map(|line| line["event"].as_str().unwrap())
        .collect();
    assert_eq!(
        said,
        [
            "connected",
            "turn_started",
            "message",
            "model_rerouted",
            "turn_completed",
            "disconnected",
            "connected"
        ]
    );
    assert_eq!(lines[4]["payload"]["turn_ref"], "u1");
    assert_eq!(
        lines[4]["payload"]["not_recorded"],
        json!({"item_agent_message_delta": 1})
    );
    assert!(lines[6]["payload"]["gap"].is_string());
    assert_ne!(
        lines[0]["payload"]["connection"],
        lines[6]["payload"]["connection"]
    );
    for line in &lines {
        assert_eq!(
            (&line["provider"], &line["session_id"]),
            (&json!("codex"), &json!("t1"))
        );
    }
    let holding = lines
        .iter()
        .filter(|line| line.to_string().contains("spoken"));
    assert_eq!(holding.count(), 1, "the text is kept once");
}
