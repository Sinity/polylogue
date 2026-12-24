use super::*;
use polylogue_store::Archive;

fn status() -> command_surface::RunnableRequest {
    command_surface::RunnableRequest::new("status", serde_json::json!({}), "status")
}

#[test]
fn a_missing_daemon_is_answered_as_not_running() {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("daemon.sock");
    let expected = serde_json::json!({
        "name": "daemon_not_running",
        "fields": {"socket": socket},
    });
    let reason = |answer: command_surface::Answer<serde_json::Value>| {
        let failure = answer.failure().unwrap().clone();
        assert_eq!(failure.code.as_deref(), Some("not_running"));
        serde_json::to_value(&failure).unwrap()["reason"].clone()
    };
    let answer = crate::client::call(&socket, &status()).unwrap();
    assert_eq!(reason(answer), expected);
    assert!(!polylogue_store::paths::HomePaths::of(dir.path()).lock_held());
    let answer = crate::client::call_ready(
        &crate::client::Address {
            archive: polylogue_store::paths::HomePaths::of(dir.path()),
            socket: socket.clone(),
        },
        &status(),
    )
    .unwrap();
    assert_eq!(reason(answer), expected);
}

#[test]
fn a_starting_daemon_is_waited_for() {
    let dir = tempfile::tempdir().unwrap();
    let archive = polylogue_store::paths::HomePaths::of(dir.path());
    // The daemon's order: take the lock, open the archive, then bind.
    let (_, lock) = Archive::open_or_create(dir.path()).unwrap();
    assert!(archive.lock_held());
    let socket = dir.path().join("daemon.sock");
    let server = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(300));
        let listener = crate::socket::bind(&socket).unwrap();
        loop {
            let (stream, _) = listener.accept().unwrap();
            let mut line = String::new();
            if std::io::BufRead::read_line(&mut std::io::BufReader::new(&stream), &mut line)
                .unwrap()
                == 0
            {
                // The readiness connection checks listening without a request.
                continue;
            }
            let reply = serde_json::to_string(&command_surface::Answer::ok(
                serde_json::json!({"ready": true}),
            ))
            .unwrap();
            std::io::Write::write_all(
                &mut &stream,
                format!("event: answer\ndata: {reply}\n\n").as_bytes(),
            )
            .unwrap();
            break;
        }
        drop(lock);
    });
    // A deadline longer than the start; the status class's own is shorter.
    let mut request = status();
    request.deadline = command_surface::Deadline::Milliseconds(30_000);
    let daemon = crate::client::Address {
        archive,
        socket: dir.path().join("daemon.sock"),
    };
    let response = crate::client::call_ready(&daemon, &request).unwrap();
    assert_eq!(
        crate::test_answers::ok(response),
        serde_json::json!({"ready": true})
    );
    server.join().unwrap();
}

#[test]
fn clients_wait_with_deadlines_only_for_reads_and_explicit_stream_limits() {
    use std::time::Duration;
    let stream = || {
        command_surface::RunnableRequest::new(
            "rows",
            serde_json::json!({"selection":"sessions", "steps":[{"verb":"read","delivery":"stream","format":"json"}]}),
            "stream",
        )
    };
    let mut limited = stream();
    limited.deadline = command_surface::Deadline::Milliseconds(120_000);
    let mut build =
        command_surface::RunnableRequest::new("embed", serde_json::json!({"yes":true}), "build");
    build.deadline = command_surface::Deadline::Milliseconds(120_000);
    // A waiting listing is bounded by its own wait, so the client waits for
    // its answer.
    let waiting = command_surface::RunnableRequest::new(
        "rows",
        serde_json::json!({"selection":"sessions where tag:later", "wait":"5m"}),
        "waiting",
    );
    for (request, expected) in [
        (status(), Some(Duration::from_millis(80 + 50))),
        (stream(), None),
        (waiting, None),
        (limited, Some(Duration::from_millis(120_000 + 50))),
        (build, None),
    ] {
        assert_eq!(
            crate::client::connection_deadline(&request, None),
            expected,
            "{}",
            request.operation
        );
    }
}

#[test]
fn only_read_only_requests_end_the_client_wait_at_their_read_deadline() {
    // The writer can finish after the read deadline, so a writing line keeps
    // waiting for its committed outcome.
    let writing = command_surface::RunnableRequest::new(
        "rows",
        serde_json::json!({"selection":"messages","steps":[{"verb":"note","text":"a lesson","as":"lesson"}]}),
        "write-1",
    );
    assert_eq!(crate::client::connection_deadline(&writing, None), None);
}

#[test]
fn shell_completion_escapes_daemon_help_and_omits_control_values() {
    let data = serde_json::json!([
        {"value": "tag:ordinary", "help": "\x1b]8;;https://example.test\x1b\\link\x1b]8;;\x1b\\\x7f\u{202e}"},
        {"value": "tag:bad\x1b", "help": ""},
        {"value": "query:bad\u{202e}", "help": ""},
        {"value": "tag:bad\n", "help": ""},
        {"value": "tag:bad\t", "help": ""}
    ]);
    let found = data
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|item| {
            completion::candidate(
                item["value"].as_str().unwrap().into(),
                item["help"].as_str().unwrap().into(),
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].get_value(), "tag:ordinary");
    assert_eq!(
        found[0].get_help().unwrap().to_string(),
        r"\x1b]8;;https://example.test\x1b\link\x1b]8;;\x1b\\x7f\u{202e}"
    );
}

#[test]
fn an_answer_frame_without_its_end_is_the_daemon_gone() {
    use std::io::{BufRead, Write};
    let directory = tempfile::tempdir().unwrap();
    let archive = polylogue_store::paths::HomePaths::of(directory.path());
    let listener =
        std::os::unix::net::UnixListener::bind(directory.path().join("daemon.sock")).unwrap();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(2)))
            .unwrap();
        let mut request = String::new();
        std::io::BufReader::new(&stream)
            .read_line(&mut request)
            .unwrap();
        write!(
            stream,
            "event: answer\ndata: {}",
            serde_json::to_string(&command_surface::Answer::ok(
                serde_json::json!({"stale":"complete JSON but incomplete frame"})
            ))
            .unwrap()
        )
        .unwrap();
    });
    let call = command_surface::Request {
        operation: "status".into(),
        arguments: serde_json::json!({}),
        request_id: "incomplete-answer-example".into(),
        deadline: command_surface::Deadline::None,
        budget_tokens: Default::default(),
        cursor: None,
        fresh: false,
        format: Default::default(),
    };
    let daemon = crate::client::Address {
        archive,
        socket: directory.path().join("daemon.sock"),
    };
    let answer = crate::client::call_ready(&daemon, &call).unwrap();
    assert_eq!(
        answer.failure().and_then(|failure| failure.code.as_deref()),
        Some("not_running"),
        "{answer:?}"
    );
    server.join().unwrap();
}

#[test]
fn captured_output_policy_reaches_query_and_error_renderers_per_sink() {
    use crate::config::OutputConfig;
    let daemon = crate::test_daemon::start("match stored \x1b[31m λ");
    let answer = crate::client::call(
        &daemon.daemon.address().socket,
        &command_surface::RunnableRequest::new(
            "rows",
            serde_json::json!({"selection": "messages where match", "fields": ["role"]}),
            "colour-query",
        ),
    )
    .unwrap();
    let document = crate::test_answers::ok(answer.clone());
    let data = &document["reply"];
    assert_eq!(data["rows"][0]["role"], "user");
    assert_eq!(
        data["rows"][0]["snippet"],
        serde_json::json!({
            "text":"match stored \x1b[31m λ", "marks":[[0,5]],
            "session":"claude-code:s1", "message":"claude-code:u1"
        })
    );
    // Colour is decided for each sink, as specified in terminal.md.
    for (stdout, stderr, no_color, term, stdout_color, stderr_color) in [
        (false, false, false, Some("xterm"), false, false),
        (true, false, false, Some("xterm"), true, false),
        (false, true, false, Some("xterm"), false, true),
        (true, true, false, Some("xterm"), true, true),
        (true, true, true, Some("xterm"), false, false),
        (true, true, false, Some("dumb"), false, false),
    ] {
        let output = OutputConfig::new(stdout, stderr, no_color, term);
        let style = style(output);
        let text = crate::commands::declarations()
            .render_text("rows", &answer, style)
            .unwrap();
        assert_eq!(text.contains("\x1b[1m"), stdout_color, "stdout: {output:?}");
        assert!(
            !text.contains("\x1b[31m"),
            "archived ANSI must remain inert"
        );
        assert!(text.contains("\\x1b[31m"));
        let error = crate::print::diagnostic(
            "invalid_query",
            "stored \x1b[31m λ",
            Some("query λ"),
            output.stderr_color(),
        );
        assert_eq!(
            error.contains("\x1b[1m"),
            stderr_color,
            "stderr: {output:?}"
        );
        assert!(!error.contains("\x1b[31m"));
        assert!(error.contains("\\x1b[31m"));
        assert!(error.ends_with("polylogue: try: query λ\n"));
        let json = crate::print::json(data, style);
        assert!(!json.contains('\x1b'));
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&json).unwrap(),
            *data
        );
    }
}

#[test]
fn help_and_parse_errors_use_captured_stdout_and_stderr_policies() {
    let help = command()
        .try_get_matches_from(["polylogue", "--help"])
        .unwrap_err();
    let error = command()
        .try_get_matches_from(["polylogue", "--unknown-option"])
        .unwrap_err();
    assert!(!help.use_stderr());
    assert!(error.use_stderr());
    // The parser produces plain text before the displaying client's styling.
    assert!(!help.render().ansi().to_string().contains('\x1b'));
    assert!(!error.render().ansi().to_string().contains('\x1b'));
    // Colour is decided for each sink, as specified in terminal.md.
    for (stdout, stderr, no_color, term, stdout_color, stderr_color) in [
        (true, false, false, Some("xterm"), true, false),
        (false, true, false, Some("xterm"), false, true),
        (false, false, false, Some("xterm"), false, false),
        (true, true, false, Some("xterm"), true, true),
        (true, true, true, Some("xterm"), false, false),
        (true, true, false, Some("dumb"), false, false),
    ] {
        let output = crate::config::OutputConfig::new(stdout, stderr, no_color, term);
        assert_eq!(
            parse_text(&help, output).contains("\x1b[1m"),
            stdout_color,
            "stdout: {output:?}"
        );
        assert_eq!(
            parse_text(&error, output).contains("\x1b[1m"),
            stderr_color,
            "stderr: {output:?}"
        );
    }
}

#[test]
fn help_and_build_revision_exit_before_loading_an_explicit_deployment() {
    let root = tempfile::tempdir().unwrap();
    let config = root.path().join("polylogue.toml");
    let archive = root.path().join("unopened-archive");
    let malformed = "invalid = [";
    std::fs::write(&config, malformed).unwrap();
    for (flag, kind) in [
        ("--version", clap::error::ErrorKind::DisplayVersion),
        ("--help", clap::error::ErrorKind::DisplayHelp),
    ] {
        let error = command()
            .try_get_matches_from([
                std::ffi::OsStr::new("polylogue"),
                std::ffi::OsStr::new("--config"),
                config.as_os_str(),
                std::ffi::OsStr::new("--archive"),
                archive.as_os_str(),
                std::ffi::OsStr::new(flag),
            ])
            .unwrap_err();
        assert_eq!(error.kind(), kind);
        assert!(!error.use_stderr());
        if flag == "--version" {
            let revision = option_env!("POLYLOGUE_REVISION").unwrap_or("unavailable");
            assert_eq!(
                error.to_string(),
                format!(
                    "polylogue {} (revision {revision})\n",
                    env!("CARGO_PKG_VERSION")
                )
            );
        }
    }
    assert!(!archive.exists());
    assert_eq!(std::fs::read_to_string(config).unwrap(), malformed);
}

#[test]
fn an_answer_from_another_protocol_is_refused_before_it_is_printed() {
    // A daemon from an earlier build still put the outcome in the document.
    let older = Answer::ok(serde_json::json!({
        "outcome": "rows", "unit": "sessions", "rows": [], "count": 0
    }));
    for name in ["rows", "status"] {
        let command = crate::commands::command(name).unwrap_or_else(|| panic!("{name}"));
        let refused = crate::commands::declarations()
            .validate_answer(command.name, &older)
            .map_err(|failure| crate::protocol::protocol_mismatch(command.name, failure.message))
            .unwrap_err();
        assert_eq!(
            refused.code.as_deref(),
            Some("daemon_protocol_mismatch"),
            "{name}"
        );
        assert_eq!(
            refused.kind,
            command_surface::FailureKind::NotRunning,
            "{name}"
        );
    }
    let failed: Answer<serde_json::Value> = Answer::error(crate::protocol::failure(
        polylogue_model::Code::NotFound,
        "nothing",
    ));
    crate::commands::declarations()
        .validate_answer("rows", &failed)
        .unwrap();
}

#[test]
fn status_exit_code_is_degraded_when_answer_is_degraded() {
    let root = tempfile::tempdir().unwrap();
    let daemon = crate::test_daemon::start("status example");
    let startup = crate::config::Startup::for_test(daemon.config.clone(), root.path());
    // A whole status answer, read or degraded, with its running part unreadable.
    let mut data = crate::test_daemon::call(&daemon.daemon, "status", serde_json::json!({}))
        .value()
        .cloned()
        .expect("status answers with a value");
    data.as_object_mut().unwrap().insert(
        "running".into(),
        serde_json::json!({"error": "the live table is unavailable"}),
    );
    let degraded =
        command_surface::Answer::degraded(data.clone(), vec!["the index is behind".into()]);
    for line in [false, true] {
        let argv = if line {
            vec!["polylogue", "status", "--line"]
        } else {
            vec!["polylogue", "status"]
        };
        let (_, values) = parse(&argv).unwrap();
        assert_eq!(
            status_output(&values, &degraded, &startup.client, true),
            ExitCode::from(5),
            "line: {line}"
        );
        assert_eq!(
            status_output(
                &values,
                &command_surface::Answer::ok(data.clone()),
                &startup.client,
                true
            ),
            ExitCode::SUCCESS
        );
    }
}

fn resume_plan(harness: Option<crate::resume::Command>) -> crate::resume::Plan {
    let session = polylogue_model::SessionId::parse("claude-code:s1").unwrap();
    crate::resume::Plan {
        harness_command: harness,
        context_assisted: crate::resume::Command {
            program: "polylogue".into(),
            args: vec!["session:claude-code:s1".into(), "brief".into()],
            cwd: None,
        },
        session,
    }
}

/// docs/interfaces.md#exit-codes: a session that cannot be reopened here
/// is `refused` (3), whichever part is missing.
#[test]
fn resume_without_a_way_to_reopen_exits_3() {
    let output = crate::config::OutputConfig::new(false, false, true, None);
    let missing = tempfile::tempdir().unwrap().path().join("gone");
    for harness in [
        None,
        Some(crate::resume::Command {
            program: "claude".into(),
            args: vec![],
            cwd: None,
        }),
        Some(crate::resume::Command {
            program: "claude".into(),
            args: vec![],
            cwd: Some(missing.display().to_string()),
        }),
    ] {
        for replace in [false, true] {
            assert_eq!(run_plan(&resume_plan(harness.clone()), output, replace), 3);
        }
    }
}

/// A harness that cannot be started is an `io` failure (4), whether this
/// process waits for it or becomes it.
#[test]
fn resume_exec_failure_exits_4() {
    let output = crate::config::OutputConfig::new(false, false, true, None);
    let directory = tempfile::tempdir().unwrap();
    let harness = crate::resume::Command {
        program: directory
            .path()
            .join("no-such-harness")
            .display()
            .to_string(),
        args: vec!["--resume".into(), "s1".into()],
        cwd: Some(directory.path().display().to_string()),
    };
    for replace in [false, true] {
        assert_eq!(
            run_plan(&resume_plan(Some(harness.clone())), output, replace),
            4
        );
    }
}

#[test]
fn explain_reads_the_line_back_in_words_without_the_daemon() {
    // `repo:` first would be a reference shape (rule 7), whatever follows.
    let args = ["since:7d repo:sinex", "tag", "needs-tests", "--all"].map(String::from);
    let parsed = line::parse(&args, true).unwrap();
    let text = run_line::explain(&parsed);
    assert!(
        text.starts_with("first word: query text, rule 8\n"),
        "{text}"
    );
    assert!(text.contains("selection:  'since:7d repo:sinex'"), "{text}");
    assert!(
        text.lines()
            .any(|line| line.starts_with("step 1:     tag") && line.contains("needs-tests")),
        "{text}"
    );
    assert!(text.contains("line:       --all"), "{text}");
}

fn help_text(answer: &serde_json::Value, style: TextStyle) -> String {
    crate::explain::print(&serde_json::from_value(answer.clone()).unwrap(), style)
}

#[test]
fn help_without_a_topic_answers_without_the_daemon() {
    let answer = crate::explain::help(&serde_json::json!({}), None).unwrap();
    let text = help_text(&answer, TextStyle::Plain);
    // The cheatsheet: one screen of at most 24 lines (docs/terminal.md#help).
    assert!(text.starts_with("polylogue 'QUERY' [VERB …]"), "{text}");
    assert!(text.lines().count() <= 24, "{text}");
    assert!(
        text.lines()
            .any(|line| line.starts_with("commands") && line.contains("status")),
        "{text}"
    );
    // Verbs as they are typed, not as their MCP signatures.
    let verbs: Vec<&str> = text
        .lines()
        .filter(|line| {
            ["look", "annotate", "act"]
                .iter()
                .any(|group| line.starts_with(group))
        })
        .collect();
    assert_eq!(
        verbs,
        [
            "look      read   pick   brief   sheet",
            "annotate  note TEXT   import-lines LINES   tag NAME   field NAME [INSTRUCTION]   set ANSWER   fill ANSWERS   edit [TEXT]   withdraw   judge VERDICT   save [NAME]",
            "act       send TEXT   answer VALUE   interrupt   resume",
        ]
    );
    let verb = crate::explain::help(&serde_json::json!({"topic": "tag"}), None).unwrap();
    assert!(
        help_text(&verb, TextStyle::Plain).starts_with("tag(name)\n"),
        "{verb}"
    );
}

#[test]
fn help_for_a_command_and_for_views_answers_without_the_daemon() {
    for command in ["import", "install"] {
        let answer = crate::explain::help(&serde_json::json!({"topic": command}), None).unwrap();
        let text = help_text(&answer, TextStyle::Plain);
        assert!(
            text.starts_with(&format!("polylogue {command}\n")),
            "{text}"
        );
        assert!(text.contains("  --dry-run  "), "{text}");
    }
    let dev = crate::explain::help(&serde_json::json!({"topic": "dev"}), None).unwrap();
    assert!(
        help_text(&dev, TextStyle::Plain).contains("polylogue dev sql\n"),
        "{dev}"
    );
    let views = crate::explain::help(&serde_json::json!({"topic": "views"}), None).unwrap();
    let names: Vec<_> = views["entries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["view"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        [
            "transcript",
            "dialogue",
            "overview",
            "context",
            "tree",
            "changes",
            "live",
            "raw",
            "trace",
            "compare",
            "contents"
        ]
    );
    let text = help_text(&views, TextStyle::Plain);
    assert!(text.starts_with("transcript  ("), "{text}");
    let unknown =
        crate::explain::help(&serde_json::json!({"topic":"nonexistent"}), None).unwrap_err();
    assert!(unknown.error.message.contains("no such topic"));
}

#[test]
fn a_command_refuses_a_deadline_written_as_a_duration_with_its_milliseconds() {
    assert_eq!(
        crate::cli::parse(&["polylogue", "status", "--deadline", "40s"]).err(),
        Some("--deadline takes milliseconds or none; 40s is --deadline 40000".to_owned())
    );
    assert!(crate::cli::parse(&["polylogue", "status", "--deadline", "40000"]).is_ok());
    assert!(crate::cli::parse(&["polylogue", "status", "--deadline", "none"]).is_ok());
}

#[test]
fn ready_preserves_uuid_and_all_envelope_options_in_printed_retries() {
    let id = "11223344-5566-4788-99aa-bbccddeeff00";
    for arguments in [
        serde_json::json!({}),
        serde_json::json!({"selection":"sessions"}),
        serde_json::json!({"selection":"status\n--help", "steps":[{"verb":"read", "delivery":"stream", "cursor":"inner"}]}),
    ] {
        let mut call = RunnableRequest::new("rows", arguments, id);
        call.cursor = Some("outer".into());
        call.deadline = command_surface::Deadline::None;
        call.budget_tokens = command_surface::TokenBudget::Unlimited;
        let command = crate::protocol::person_line(&call);
        let (words, _) = line::tests::shell_arguments(&command);
        if call.arguments["selection"] == "sessions" {
            let parsed = line::parse(&words, false).unwrap();
            let sent = run_line::request(&parsed).unwrap();
            assert_eq!(sent.request_id, id);
            assert_eq!(sent.deadline, call.deadline);
            assert_eq!(sent.budget_tokens, call.budget_tokens);
            assert_eq!(sent.cursor, call.cursor);
            assert_eq!(sent.arguments["selection"], "sessions");
        } else {
            assert_eq!(words[0], "--request");
            assert_eq!(ready_request(&words[1], std::io::empty()).unwrap(), call);
        }
    }
}

#[test]
fn ready_rejects_invalid_objects_and_unsupported_delivery_before_loading_a_client() {
    for payload in [
        r#"{"operation":"rows","arguments":{}}"#,
        r#"{"operation":"rows","arguments":{},"request_id":"a","request_id":"b"}"#,
        r#"{"operation":"rows","arguments":{},"request_id":"a","caller":{}}"#,
        r#"{"operation":"rows","arguments":{},"request_id":"a"} {}"#,
        r#"["rows",{},"a"]"#,
    ] {
        assert!(ready_request("-", payload.as_bytes()).is_err(), "{payload}");
    }
    for (name, args) in [
        (
            "rows",
            serde_json::json!({"steps":[{"verb":"read", "to":"out"}]}),
        ),
        ("rows", serde_json::json!({"steps":[{"verb":"pick"}]})),
        ("status", serde_json::json!({"watch":true})),
        ("status", serde_json::json!({"line":true})),
        ("install", serde_json::json!({})),
        ("dev feed", serde_json::json!({})),
        ("internal hook", serde_json::json!({})),
    ] {
        let call = RunnableRequest::new(name, args, "ready");
        assert!(admit_ready(&call, false).is_err(), "{call:?}");
    }
    let call = RunnableRequest::new("status", serde_json::json!({}), "ready");
    assert!(matches!(
        admit_ready(&call, false),
        Ok(ReadyCall::Command(_))
    ));
    assert!(admit_ready(&call, true).is_err());
    let call = RunnableRequest::new("rows", serde_json::json!({}), "ready");
    assert!(matches!(admit_ready(&call, true), Ok(ReadyCall::Rows(_))));
}

#[test]
fn ready_checks_the_whole_typed_line_even_when_effects_are_suppressed() {
    for step in [
        serde_json::json!({"verb":"note","text":"a"}),
        serde_json::json!({"verb":"send","text":"b"}),
        serde_json::json!({"verb":"read","follow":true}),
        serde_json::json!({"verb":"read","delivery":"stream"}),
    ] {
        for preview in ["dry_run", "explain"] {
            let call = RunnableRequest::new(
                "rows",
                serde_json::json!({
                    "selection":"session:test:one", (preview):true, "steps":[{"verb":"read"},step]
                }),
                "mcp-derived:retry",
            );
            assert!(
                matches!(admit_ready(&call, false), Ok(ReadyCall::Rows(_))),
                "{call:?}"
            );
            assert!(admit_ready(&call, true).is_err(), "{call:?}");
        }
    }
}

#[test]
fn ready_keeps_row_local_request_arguments_separate_from_the_envelope() {
    let (_, values) = parse(&[
        "polylogue",
        "--json",
        "status",
        "--request",
        r#"{"details":true}"#,
        "--request-id",
        "named",
    ])
    .unwrap();
    assert_eq!(
        values.request.arguments,
        serde_json::json!({"details":true})
    );
    assert_eq!(values.request.request_id, "named");
    assert!(parse(&["polylogue", "status", "--request={}", "--details"]).is_err());
    assert!(parse(&["polylogue", "assistant-event", "--request={}"]).is_err());
}
