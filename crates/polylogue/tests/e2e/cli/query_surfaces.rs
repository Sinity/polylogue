//! Query refusals through the real CLI, socket and MCP commands.

use super::*;
use serde_json::{Value, json};
use std::io::Write;
use std::os::unix::net::UnixStream;
use std::process::{ChildStdin, ChildStdout};

pub(super) struct Mcp {
    _process: Daemon,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    next: u64,
}

impl Mcp {
    pub(super) fn start(env: &crate::Fixture) -> Self {
        Self::start_command(env.command())
    }

    pub(super) fn spawn(mut command: Command) -> Self {
        command
            .arg("mcp")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut process = Daemon(polylogue_sandbox::spawn_daemon(&mut command).unwrap());
        let input = process.0.stdin.take().unwrap();
        let output = BufReader::new(process.0.stdout.take().unwrap());
        Self {
            _process: process,
            input,
            output,
            next: 0,
        }
    }

    pub(super) fn start_command(command: Command) -> Self {
        let mut mcp = Self::spawn(command);
        let initialized = mcp.request(
            "initialize",
            json!({
                "protocolVersion": "2025-03-26", "capabilities": {},
                "clientInfo": { "name": "query-tests", "version": "1" }
            }),
        );
        assert!(initialized["error"].is_null(), "{initialized}");
        writeln!(
            mcp.input,
            "{}",
            json!({"jsonrpc":"2.0", "method":"notifications/initialized"})
        )
        .unwrap();
        mcp
    }

    /// The server's process.
    pub(super) fn pid(&self) -> u32 {
        self._process.0.id()
    }

    /// Writes `bytes` to the server's input as they are.
    pub(super) fn write_raw(&mut self, bytes: &[u8]) {
        self.input.write_all(bytes).unwrap();
        self.input.flush().unwrap();
    }

    /// The next message the server writes.
    pub(super) fn next_message(&mut self) -> Value {
        let mut line = String::new();
        assert_ne!(
            self.output.read_line(&mut line).unwrap(),
            0,
            "MCP closed before its next message"
        );
        serde_json::from_str(&line).unwrap()
    }

    pub(super) fn request(&mut self, method: &str, params: Value) -> Value {
        self.next += 1;
        writeln!(
            self.input,
            "{}",
            json!({"jsonrpc":"2.0", "id":self.next, "method":method, "params":params})
        )
        .unwrap();
        loop {
            let mut line = String::new();
            assert_ne!(
                self.output.read_line(&mut line).unwrap(),
                0,
                "MCP closed before replying to {method}"
            );
            let reply: Value = serde_json::from_str(&line).unwrap();
            if reply["id"] == self.next {
                return reply;
            }
        }
    }
}

fn value(answer: command_surface::Answer<Value>) -> Result<Value, command_surface::Failure> {
    match answer {
        command_surface::Answer {
            outcome: command_surface::Outcome::Error(error),
            ..
        } => Err(error),
        other => Ok(other
            .value()
            .expect("an answered query carries a value")
            .clone()),
    }
}

/// The command line's typed answer to `text`, whose exit status it checks.
fn cli_answer(env: &crate::Fixture, text: &str) -> command_surface::Answer<Value> {
    let out = cli(env, &["--json", text]);
    let answer: command_surface::Answer<Value> = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(
        out.status.code(),
        Some(i32::from(answer.exit_code())),
        "{out:?}"
    );
    answer
}

/// The whole typed answer one surface gave, with the CLI's exit status.
fn surface_answer(
    env: &crate::Fixture,
    mcp: &mut Mcp,
    surface: &str,
    text: &str,
) -> command_surface::Answer<Value> {
    match surface {
        "cli" => cli_answer(env, text),
        "socket" => {
            let mut stream = UnixStream::connect(env.socket()).unwrap();
            let request = command_surface::Request {
                operation: "rows".into(),
                arguments: json!({"selection":text}),
                request_id: uuid::Uuid::now_v7().to_string(),
                deadline: command_surface::Deadline::Default,
                budget_tokens: Default::default(),
                cursor: None,
                fresh: false,
                format: Default::default(),
            };
            writeln!(stream, "{}", super::request_line(env, &request)).unwrap();
            super::socket_answer(stream)
        }
        "mcp" => {
            let reply = mcp.request(
                "tools/call",
                json!({"name":"polylogue_read", "arguments":{
                    "operation":"rows", "arguments":{"selection":text}, "format":"json", "request_id":uuid::Uuid::now_v7().to_string()
                }}),
            );
            assert!(reply["error"].is_null(), "{reply}");
            let result = &reply["result"];
            let answered: command_surface::Answer<Value> =
                serde_json::from_value(result["structuredContent"].clone()).unwrap();
            assert_eq!(
                result["isError"],
                matches!(
                    answered,
                    command_surface::Answer {
                        outcome: command_surface::Outcome::Error(_),
                        ..
                    }
                )
            );
            answered
        }
        _ => unreachable!(),
    }
}

#[test]
fn running_managed_mcp_reads_each_daemon_after_an_archive_cutover() {
    let directory = tempfile::tempdir().unwrap();
    // One user's processes share one runtime directory, where each daemon's
    // socket is; an MCP server picking another archive finds it there.
    let shared = directory.path().join("shared-runtime");
    let fixture = |name| {
        let root = directory.path().join(name);
        crate::Fixture::new(
            &root.join("archive"),
            &root.join("home"),
            &root.join("config"),
        )
        .with_runtime(shared.clone())
    };
    let first = fixture("first");
    let second = fixture("second");
    let copy = fixture("copy");
    let runtime = directory.path().join("runtime");
    std::fs::create_dir(&runtime).unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&runtime, std::fs::Permissions::from_mode(0o700)).unwrap();
    let endpoint = runtime.join("polylogue-mcp.sock");
    let managed = |fixture: &crate::Fixture| {
        let mut command = fixture.native_command();
        command.env("POLYLOGUE_MCP_SOCKET", &endpoint);
        command
    };
    let explicit = |fixture: &crate::Fixture| {
        let mut command = managed(fixture);
        command.arg("--archive").arg(copy.archive());
        command
    };
    let status = |mcp: &mut Mcp| {
        let reply = mcp.request(
            "tools/call",
            json!({"name":"polylogue_read", "arguments":{
                "operation":"status", "arguments":{}, "format":"json", "request_id":uuid::Uuid::now_v7().to_string()
            }}),
        );
        let answer: command_surface::Answer<Value> =
            serde_json::from_value(reply["result"]["structuredContent"].clone()).unwrap();
        value(answer)
    };

    let first_daemon = start_daemon_with(&first, managed(&first));
    // The explicitly selected copy cannot replace the installed endpoint.
    let _copy_daemon: crate::cli::Daemon = start_daemon_with(&copy, explicit(&copy));
    let mut live_mcp = Mcp::start_command(managed(&first));
    let mut copy_mcp = Mcp::start_command(explicit(&first));
    assert_eq!(std::fs::read_link(&endpoint).unwrap(), first.socket());
    assert_eq!(
        status(&mut live_mcp).unwrap()["archive"],
        first.archive().to_str().unwrap()
    );
    assert_eq!(
        status(&mut copy_mcp).unwrap()["archive"],
        copy.archive().to_str().unwrap()
    );

    drop(first_daemon);
    assert_eq!(
        status(&mut live_mcp).unwrap_err().code.as_deref(),
        Some("not_running")
    );
    let _second_daemon: crate::cli::Daemon = start_daemon_with(&second, managed(&second));
    assert_eq!(std::fs::read_link(&endpoint).unwrap(), second.socket());
    assert_eq!(
        status(&mut live_mcp).unwrap()["archive"],
        second.archive().to_str().unwrap()
    );
    assert_eq!(
        status(&mut copy_mcp).unwrap()["archive"],
        copy.archive().to_str().unwrap()
    );
}

#[test]
fn mcp_and_socket_briefs_are_the_same_and_record_no_delivery() {
    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::new(
        &dir.path().join("archive"),
        &dir.path().join("home"),
        &dir.path().join("config"),
    );
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    wait_status(&env, |status| status["store"]["messages"] == 0);
    let archive = polylogue_store::paths::HomePaths::of(env.archive());
    let reads = polylogue_store::ReadPool::observe(&archive).unwrap();
    let mut mcp = Mcp::start(&env);
    for (source, request_id, empty) in [
        // A brief asked for over a tool carries no manual (the tool's
        // instructions do), so an empty directory's brief is empty.
        ("startup", "native-context-startup", true),
        ("resume", "native-context-resume", true),
    ] {
        let position = reads.reader().unwrap().read_position().unwrap();
        let direct: command_surface::Answer<Value> = if source == "startup" {
            let output = cli(
                &env,
                &[
                    "--json",
                    "--request-id",
                    request_id,
                    "brief",
                    "--cwd",
                    "/synthetic",
                ],
            );
            assert!(output.status.success(), "{output:?}");
            serde_json::from_slice(&output.stdout).unwrap()
        } else {
            let mut socket = UnixStream::connect(env.socket()).unwrap();
            let request = command_surface::RunnableRequest::new(
                "rows",
                json!({"steps":[{"verb":"brief","cwd":"/synthetic","source":source}]}),
                request_id,
            );
            writeln!(socket, "{}", super::request_line(&env, &request)).unwrap();
            super::socket_answer(socket)
        };
        let brief = |answer| {
            let value = value(answer).unwrap();
            let reports = value["reply"]["steps"].as_array().unwrap();
            assert_eq!(reports.len(), 1, "{value}");
            assert_eq!(reports[0]["outcome"]["status"], "done", "{value}");
            assert_eq!(reports[0]["outcome"]["reply"]["kind"], "brief", "{value}");
            reports[0]["outcome"]["reply"]["reply"].clone()
        };
        let expected = brief(direct);
        assert_eq!(expected["delivery"], Value::Null);
        // The index may commit derived rows in between; the archive files
        // must not move, since neither brief writes a delivery.
        let at = &expected["coverage"]["position"];
        assert_eq!(at["index_instance"], json!(position.index_instance));
        assert_eq!(
            (&at["inputs"], &at["authored"], &at["queries"]),
            (
                &json!(position.inputs),
                &json!(position.authored),
                &json!(position.queries)
            ),
            "{at}"
        );
        assert_eq!(expected["prepared"]["empty"], empty);
        assert!(
            !expected["prepared"]["text"]
                .as_str()
                .unwrap()
                .contains(request_id),
            "{expected}",
        );
        let reply = mcp.request(
            "tools/call",
            json!({"name":"polylogue_read", "arguments":{
                "operation":"rows",
                "arguments":{"steps":[{"verb":"brief", "cwd":"/synthetic", "source":source}]},
                "request_id":request_id,
                "format":"json",
            }}),
        );
        assert!(reply["error"].is_null(), "{reply}");
        assert_eq!(reply["result"]["isError"], false, "{reply}");
        let mcp: command_surface::Answer<Value> =
            serde_json::from_value(reply["result"]["structuredContent"].clone()).unwrap();
        // A brief the caller asks for itself is no delivery, on MCP as on
        // the socket (agent-context.md#deliveries).
        assert_eq!(expected["delivery"], Value::Null, "{expected}");
        assert_eq!(brief(mcp), expected, "native {source} context");
        assert!(
            reads
                .reader()
                .unwrap()
                .delivery(&format!("{request_id}-1"))
                .unwrap()
                .is_none()
        );
    }
}

fn same_query(actual: &str, expected: &str) {
    let catalog = polylogue_query::catalog::catalog(&[]);
    let identity = |text: &str| {
        let query = query_language::parse::parse(text, &catalog).unwrap();
        query_language::identity::query_id(&query, &catalog, &Default::default()).unwrap()
    };
    assert_eq!(identity(actual), identity(expected));
}

/// The command line hands a line's words to the daemon as they were
/// typed: a command word runs its command, a near miss of one still runs
/// it, a quoted command word is a search, and a misspelt unit is refused
/// with its correction and the refusal's exit status. What the daemon makes
/// of each kind of word is
/// line_words_run_commands_correct_near_misses_and_refuse_closed_set_values.
#[test]
fn the_command_line_passes_query_words_to_the_daemon_unchanged() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let archive = dir.path().join("archive");
    let config = dir.path().join("config");
    let project = home.join(".claude/projects/-query");
    std::fs::create_dir_all(&project).unwrap();
    std::fs::write(
        project.join("query.jsonl"),
        line("q1", "query", "synthetic walrus prompt"),
    )
    .unwrap();
    let env = crate::Fixture::new(archive.as_path(), home.as_path(), config.as_path());
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    wait_status(&env, |s| s["store"]["messages"].as_u64() == Some(1));
    let status = value(cli_answer(&env, "status")).unwrap();
    assert!(status["store"].is_object(), "{status}");
    value(cli_answer(&env, "statsu")).unwrap();
    let quoted = value(cli_answer(&env, "\"status\"")).unwrap();
    assert_eq!(quoted["kind"], "listing", "{quoted}");
    let refused = cli_answer(&env, "messges cargo");
    assert_eq!(refused.exit_code(), 2, "{refused:?}");
    let failure = value(refused).unwrap_err();
    assert_eq!(failure.kind, command_surface::FailureKind::NotAQuery);
    let Some(command_surface::Suggestion::Query(corrected)) = failure.suggestion() else {
        panic!("missing typed correction: {failure:?}");
    };
    same_query(corrected, "messages where cargo");
}

/// An answer assembled with a missing part is degraded on every surface,
/// keeps its rows, and names the missing part in its notes: the daemon's
/// typed outcome reaches CLI JSON, the socket and MCP structured output
/// unchanged.
#[test]
fn a_degraded_answer_keeps_its_outcome_and_notes_on_every_surface() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let archive = dir.path().join("archive");
    let config = dir.path().join("config");
    let project = home.join(".claude/projects/-query");
    std::fs::create_dir_all(&project).unwrap();
    std::fs::write(
        project.join("query.jsonl"),
        line("q1", "query", "synthetic walrus prompt"),
    )
    .unwrap();
    let env = crate::Fixture::new(archive.as_path(), home.as_path(), config.as_path());
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    wait_status(&env, |s| s["store"]["messages"].as_u64() == Some(1));
    let mut mcp = Mcp::start(&env);
    let text = "walrus similar:\"walrus migration\"";
    let mut answers = Vec::new();
    for surface in ["cli", "socket", "mcp"] {
        let answer = surface_answer(&env, &mut mcp, surface, text);
        let command_surface::Answer {
            outcome:
                command_surface::Outcome::Degraded {
                    value,
                    missing: notes,
                    ..
                },
            ..
        } = &answer
        else {
            panic!("{surface}: {answer:?}");
        };
        assert_eq!(answer.exit_code(), 5, "{surface}");
        assert_eq!(listing(value.clone())["count"], 1, "{surface}: {value}");
        assert!(
            notes.iter().any(|note| note
                == "semantic search is off; enable it with `polylogue set embed.provider local`; rows are ranked by text relevance alone"),
            "{surface}: {notes:?}"
        );
        answers.push(notes.clone());
    }
    assert!(
        answers.windows(2).all(|pair| pair[0] == pair[1]),
        "{answers:?}"
    );
}

#[test]
fn unavailable_rankings_and_empty_reads_explain_themselves_on_morrow() {
    let morrow = polylogue_testkit::Morrow::build(polylogue_testkit::MorrowSet::Main);
    let env = crate::Fixture::new(
        &morrow.root,
        &morrow.home,
        &morrow.dir.path().join("config"),
    );
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    let answer = |selection: &str, read: bool| {
        let mut arguments = vec!["--json", selection];
        if read {
            arguments.push("read");
        }
        let output = cli(&env, &arguments);
        let answer: command_surface::Answer<Value> =
            serde_json::from_slice(&output.stdout).unwrap();
        let failed_step = answer
            .value()
            .and_then(|value| value["reply"]["steps"].as_array())
            .and_then(|steps| steps.first())
            .filter(|step| step["outcome"]["status"] == "failed")
            .map(|step| {
                serde_json::from_value::<command_surface::Failure>(step["outcome"]["error"].clone())
                    .unwrap()
            });
        let expected_exit = failed_step
            .as_ref()
            .map_or(answer.exit_code(), |error| error.kind.exit_code());
        assert_eq!(
            output.status.code(),
            Some(i32::from(expected_exit)),
            "{output:?}"
        );
        answer
    };
    for read in [false, true] {
        let response = answer("similar:\"ambiguous dates\"", read);
        if !read {
            assert_eq!(response.exit_code(), 3, "{response:?}");
        }
        let error = if read {
            read_failure(response)
        } else {
            let command_surface::Outcome::Error(error) = response.outcome else {
                panic!("{response:?}")
            };
            error
        };
        assert_eq!(error.kind.name(), "refused");
        assert_eq!(error.kind.exit_code(), 3);
        assert_eq!(error.code.as_deref(), Some("embeddings_off"));
        assert_eq!(
            error.message,
            "semantic search is off; enable it with `polylogue set embed.provider local`"
        );
        assert_eq!(error.reason().unwrap().name, "embeddings_off");
    }
    let plain = answer("sessions where chrono", false);
    assert_eq!(listing(plain.value().unwrap().clone())["count"], 4);
    let hybrid = answer("sessions where chrono similar:\"ambiguous dates\"", false);
    assert_eq!(hybrid.exit_code(), 5, "{hybrid:?}");
    assert_eq!(
        listing(hybrid.value().unwrap().clone())["rows"],
        listing(plain.value().unwrap().clone())["rows"]
    );
    let expected = "semantic search is off; enable it with `polylogue set embed.provider local`; rows are ranked by text relevance alone";
    assert!(
        matches!(&hybrid.outcome, command_surface::Outcome::Degraded { missing, .. } if missing.iter().any(|note| note == expected)),
        "{hybrid:?}"
    );
    let hybrid = answer("sessions where chrono similar:\"ambiguous dates\"", true);
    assert_eq!(hybrid.exit_code(), 5, "{hybrid:?}");
    assert!(
        matches!(&hybrid.outcome, command_surface::Outcome::Degraded { missing, .. } if missing.iter().any(|note| note == expected)),
        "{hybrid:?}"
    );
    let limited = answer(
        "sessions where chrono similar:\"ambiguous dates\" | limit 1 | count",
        false,
    );
    assert_eq!(limited.exit_code(), 5, "{limited:?}");
    assert_eq!(
        listing(limited.value().unwrap().clone())["rows"][0]["count"],
        1
    );
    let empty = answer("zzzznothing", true);
    assert!(
        matches!(empty.outcome, command_surface::Outcome::Empty(_)),
        "{empty:?}"
    );
    assert_eq!(empty.exit_code(), 1);
    assert_eq!(empty.envelope.notes, ["no rows matched"]);
    let text = cli(&env, &["zzzznothing", "read"]);
    assert_eq!(text.status.code(), Some(1), "{text:?}");
    assert_eq!(
        String::from_utf8(text.stderr).unwrap().trim(),
        "polylogue: note: no rows matched"
    );
    let near = answer("near:\"x\"", false);
    assert_eq!(near.exit_code(), 2, "{near:?}");
    let command_surface::Outcome::Error(error) = near.outcome else {
        panic!("{near:?}")
    };
    assert_eq!(error.kind.name(), "unknown_field");
    assert_eq!(error.code.as_deref(), Some("unknown_field"));
    assert_eq!(
        error.hint.as_deref(),
        Some("use similar: for semantic ranking")
    );
    assert_eq!(
        serde_json::to_value(error.suggestion()).unwrap()["query"],
        "similar:\"x\""
    );
    let text_field = answer("messages where text:chrono", false);
    assert_eq!(text_field.exit_code(), 2, "{text_field:?}");
    let command_surface::Outcome::Error(error) = text_field.outcome else {
        panic!("{text_field:?}")
    };
    assert_eq!(error.kind.name(), "unknown_field");
    assert_eq!(error.code.as_deref(), Some("unknown_field"));
    assert_eq!(
        error.hint.as_deref(),
        Some("use quoted words for full-text search, or text ~ \"fragment\" for a substring")
    );
    let measure = answer("sessions | measure nosuch", false);
    assert_eq!(measure.exit_code(), 2, "{measure:?}");
    let command_surface::Outcome::Error(error) = measure.outcome else {
        panic!("{measure:?}")
    };
    assert_eq!(error.kind.name(), "bad_value");
    assert_eq!(error.code.as_deref(), Some("bad_value"));
    assert_eq!(
        error.message,
        "unknown measurement `nosuch`; choose one of compare, daily, facets, failing, outcomes, outlook, process, quota, reruns, responses, rhythm, sessions, shell-stages, survival, survival-turns, time, unanswered, usage"
    );
    let origin = answer("origin:nosuch", false);
    assert_eq!(origin.exit_code(), 2, "{origin:?}");
    let command_surface::Outcome::Error(error) = origin.outcome else {
        panic!("{origin:?}")
    };
    assert_eq!(error.kind.name(), "bad_value");
    assert_eq!(error.code.as_deref(), Some("bad_value"));
    // No origin is a typing mistake away, so they keep their declared order.
    let origins = "claude-code, shell-assistant, claude-code-side, claude-code-history, codex, codex-database, gemini-cli, antigravity, antigravity-database, antigravity-exports, hermes, hermes-snapshot, grok-cli, polylogue-repo-lookup, hook-spool, browser-capture, browser-file, pi, llm, direct-llm-api, tool-context, tool-database, codex-local-file, codex-compressed, codex-cloud, aider, export-file, polylogue-bundle, chatgpt, chatgpt-space, claude-ai, claude-design, ai-studio, ai-studio-drive-attachment, ai-studio-drive-assets, gemini-app, grok, otel-genai, openrouter, openai-chat";
    assert_eq!(error.candidates(), origins.split(", ").collect::<Vec<_>>());
    assert_eq!(
        error.message.lines().next().unwrap(),
        format!("`origin` on `sessions` is one of: {origins}")
    );
    // A typing mistake leads, then the origins the word begins.
    for (typed, leading) in [
        ("codx", &["codex"][..]),
        ("gemini", &["gemini-cli", "gemini-app"][..]),
        ("openai", &["openai-chat"][..]),
    ] {
        let answer = answer(&format!("origin:{typed}"), false);
        let command_surface::Outcome::Error(error) = answer.outcome else {
            panic!("{answer:?}")
        };
        assert_eq!(&error.candidates()[..leading.len()], leading, "{typed}");
    }
    // The embedding settings are the operator's to change.
    let set = |key: &str, value: &str| {
        let output = env.operator_output(&["set", key, value]);
        assert!(output.status.success(), "{output:?}");
    };
    set("embed.provider", "local");
    let check_note = |is_note: &dyn Fn(&str) -> bool| {
        for read in [false, true] {
            let response = answer("similar:\"ambiguous dates\"", read);
            assert_eq!(response.exit_code(), 5, "{response:?}");
            let command_surface::Outcome::Degraded { missing, .. } = response.outcome else {
                panic!("{response:?}")
            };
            assert_eq!(
                missing.iter().filter(|note| is_note(note)).count(),
                1,
                "{missing:?}"
            );
        }
    };
    let check_missing = |sentence: &str| check_note(&|note| note == sentence);
    check_missing(
        "no vectors are stored for model `qwen3-embedding:0.6b`; preview their cost with `polylogue embed`; rows are ordered by time and unranked",
    );
    set("embed.endpoint", "https://example.invalid/v1");
    check_missing(
        "semantic search configuration is invalid: embed.endpoint https://example.invalid/v1 is not on this machine; the local provider only sends text to a loopback address; rows are ordered by time and unranked",
    );
    set("embed.endpoint", "http://127.0.0.1:11434/v1");
    let path = morrow.root.join("archive/vectors.db");
    std::fs::rename(&path, morrow.root.join("archive/unreadable-vectors.db")).unwrap();
    std::fs::create_dir(&path).unwrap();
    // SQLite's own words for the directory follow the first part.
    check_note(&|note| {
        note.starts_with("the embeddings store cannot be read: ")
            && note.ends_with("; rows are ordered by time and unranked")
    });
}

#[test]
fn morrow_retries_cite_the_failed_call_edit_and_pass_on_every_surface() {
    let morrow = polylogue_testkit::Morrow::build(polylogue_testkit::MorrowSet::Main);
    let env = crate::Fixture::new(
        &morrow.root,
        &morrow.home,
        &morrow.dir.path().join("config"),
    );
    let _daemon = start_daemon(&env);
    let mut mcp = Mcp::start(&env);
    for surface in ["cli", "socket", "mcp"] {
        let reply = listing(
            value(surface_answer(
                &env,
                &mut mcp,
                surface,
                "sessions | measure reruns",
            ))
            .unwrap(),
        );
        let pairs = reply["data"].as_array().unwrap();
        let pair = pairs
            .iter()
            .find(|p| p["failed"]["call_id"] == "toolu_0206")
            .unwrap_or_else(|| panic!("{surface}: {pairs:?}"));
        assert_eq!(pair["command"], "cargo test");
        assert_eq!(pair["outcome"], "later passed");
        assert_eq!(pair["next_attempt"]["call_id"], "toolu_0208");
        assert_eq!(pair["edits"].as_array().unwrap().len(), 1);
        assert_eq!(pair["edits"][0]["path"], "/home/op/morrow/src/parse.rs");
        assert!(pair["model_cost_nusd"].as_i64().unwrap() > 0);
        assert_eq!(pair["unpriced_responses"], 0);
        let total: i64 = pair["parties"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["ms"].as_i64().unwrap())
            .sum();
        assert_eq!(Some(total), pair["elapsed_ms"].as_i64());
        let lookup = listing(
            value(surface_answer(
                &env,
                &mut mcp,
                surface,
                "sessions | measure reruns:tomorrow_at_noon",
            ))
            .unwrap(),
        );
        let hits = lookup["data"].as_array().unwrap();
        assert_eq!(hits.len(), 1, "{lookup}");
        assert_eq!(hits[0]["failed"]["call_id"], "toolu_0206");
        assert_eq!(hits[0]["next_attempt"]["call_id"], "toolu_0208");
    }
}
