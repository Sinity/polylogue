//! Client responses match: the command line, MCP and the HTTP API
//! give the daemon the same request for the same arguments and hand back
//! the complete answer, with the caller details the transport observed and the read positions.

use super::*;
use crate::test_daemon;
use axum::body::{Body, to_bytes};
use polylogue_model::authorship::Authorship;
use std::sync::Arc;
use tower::ServiceExt;

/// Every read command all three surfaces offer, with the arguments it is
/// asked with here.
const ASKED: &[(&str, &[&str])] = &[
    ("rows", &["sessions"]),
    ("rows", &["messages where parser"]),
    ("rows", &["sessions where"]),
    ("help", &["units"]),
    ("dev sql", &["SELECT id FROM v1_sessions ORDER BY id"]),
    ("dev schema infer", &[]),
    ("dev schema unread", &[]),
    ("rows", &["query:running"]),
    ("rows", &["query:waiting"]),
    ("rows", &["query:notices"]),
    ("rows", &["session:claude-code:s1", "read"]),
    ("rows", &["session:claude-code:missing", "read"]),
    ("rows", &["attachment:claude-code:missing#0", "read"]),
    ("rows", &["annotation:missing", "read"]),
    ("rows", &["session:claude-code:s1", "resume"]),
    ("rows", &["brief", "--cwd", "/synthetic"]),
    ("rows", &["session:claude-code:s1", "brief"]),
    ("rows", &["session:claude-code:missing", "brief"]),
    ("rows", &["parser", "brief", "--cwd", "/synthetic"]),
    ("rows", &["chat_actions"]),
    ("rows", &["import_jobs where state:waiting"]),
    (
        "rows",
        &["sessions where since:2024-01-01 until:2024-01-01 | measure responses"],
    ),
];
fn parse_line(argv: &[&str]) -> Result<(&'static Command, command_surface::ParsedCommand), String> {
    let words = argv
        .iter()
        .skip(1)
        .map(|word| (*word).to_owned())
        .collect::<Vec<_>>();
    let parsed = crate::cli::line::parse(&words, false).map_err(|error| error.message)?;
    if parsed.first == crate::cli::line::FirstWord::Command {
        return crate::cli::parse(argv);
    }
    let row = command("rows").unwrap();
    let request = crate::cli::run_line::request(&parsed).map_err(|error| error.message)?;
    Ok((
        row,
        command_surface::ParsedCommand {
            request,
            kind: declarations().spec_named("rows").unwrap().kind.clone(),
            json: parsed.line.json,
            calling_process: Default::default(),
        },
    ))
}

/// Read commands left out, each with the reason.
const LEFT_OUT: &[(&str, &str)] = &[(
    "status",
    "it answers with the moment it is asked: uptime and the loop's progress",
)];

/// An answer as the client shows it: the daemon's data, or its refusal.
type Answer = Result<Value, String>;

/// The exit code that names an answer's outcome: 0 ok, 1 empty, 5 degraded,
/// or the refusal's code. A refusal before the request is sent has none.
type Exit = Option<u8>;

fn cli_answer(w: &test_daemon::TestDaemon, argv: &[&str], request_id: &str) -> (Answer, Exit) {
    let (c, values) = match parse_line(argv) {
        Ok(parsed) => parsed,
        Err(e) => return (Err(format!("bad_request: {e}")), None),
    };
    let request =
        command_surface::RunnableRequest::new(c.name, values.request.arguments, request_id);
    let answer = crate::client::call_ready(&w.daemon.address(), &request).unwrap();
    let exit = answer.exit_code();
    let shown = crate::protocol::into_value(answer).map_err(|error| {
        format!(
            "{}: {}",
            error.code.as_deref().unwrap_or_default(),
            error.message
        )
    });
    (shown, Some(exit))
}

/// The MCP answer for the same request through its declared operation.
fn mcp_answer(
    w: &test_daemon::TestDaemon,
    c: &Command,
    values: &command_surface::ParsedCommand,
    request_id: &str,
) -> Answer {
    let names: Vec<&str> = crate::commands::declarations()
        .spec_named(c.name)
        .expect("declared row")
        .arguments
        .iter()
        .filter(|a| !a.calling_process)
        .map(|a| a.name.as_str())
        .collect();
    let arguments = values
        .request
        .arguments
        .as_object()
        .unwrap()
        .iter()
        .filter(|(k, _)| names.contains(&k.as_str()))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let answer = crate::mcp::tests::structured_call_as(
        w.daemon.archive.paths(),
        c.name,
        arguments,
        request_id,
    );
    crate::protocol::into_value(answer).map_err(|error| {
        format!(
            "{}: {}",
            error.code.as_deref().unwrap_or_default(),
            error.message
        )
    })
}

/// Text as a query parameter value.
fn encoded(text: &str) -> String {
    text.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                (b as char).to_string()
            }
            _ => format!("%{b:02X}"),
        })
        .collect()
}

fn http_answer(
    web: &Arc<crate::web::Web>,
    c: &Command,
    values: &command_surface::ParsedCommand,
    request_id: &str,
) -> (Answer, Exit) {
    let names: Vec<&str> = crate::commands::declarations()
        .spec_named(c.name)
        .expect("declared row")
        .arguments
        .iter()
        .filter(|a| !a.calling_process)
        .map(|a| a.name.as_str())
        .collect();
    let arguments: serde_json::Map<String, Value> = values
        .request
        .arguments
        .as_object()
        .unwrap()
        .iter()
        .filter(|(name, _)| names.contains(&name.as_str()))
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect();
    let arguments = Value::Object(arguments);
    let reads = crate::commands::declarations().request_access(
        &command_surface::RunnableRequest::new(c.name, arguments.clone(), request_id),
    ) == Some(command_surface::Access::Read);
    let pairs = [
        format!("operation={}", encoded(c.name)),
        format!("arguments={}", encoded(&arguments.to_string())),
        format!("request_id={}", encoded(request_id)),
    ];
    let uri = format!("/api/v1{}?{}", c.http_path(), pairs.join("&"));
    let (request, body) = if !reads {
        let body =
            serde_json::json!({"operation":c.name,"arguments":arguments,"request_id":request_id});
        (
            axum::http::Request::post(format!("/api/v1{}", c.http_path())).header(
                axum::http::header::ORIGIN,
                format!("http://127.0.0.1:{}", web.port),
            ),
            Body::from(body.to_string()),
        )
    } else {
        (axum::http::Request::get(uri), Body::empty())
    };
    let request = request
        .header(axum::http::header::CONTENT_TYPE, "application/json")
        .header(axum::http::header::HOST, format!("127.0.0.1:{}", web.port))
        .header(
            axum::http::header::COOKIE,
            format!("polylogue_{}={}", web.key, web.token),
        )
        .body(body)
        .unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let body: Value = runtime.block_on(async {
        let response = crate::web::router(Arc::clone(web))
            .oneshot(request)
            .await
            .unwrap();
        let status = response.status();
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        serde_json::from_slice(&bytes).unwrap_or_else(|error| {
            panic!(
                "{} HTTP {status} returned invalid JSON: {error}: {}",
                c.name,
                String::from_utf8_lossy(&bytes)
            )
        })
    });
    let answer: command_surface::Answer<Value> = serde_json::from_value(body).unwrap();
    let exit = answer.exit_code();
    let shown = crate::protocol::into_value(answer).map_err(|error| {
        format!(
            "{}: {}",
            error.code.as_deref().unwrap_or_default(),
            error.message
        )
    });
    (shown, Some(exit))
}

// The socket peer is this fixture process; HTTP has the trusted Web
// channel. Expectations come from those boundaries, never from an answer.
fn socket_authorship() -> Authorship {
    let (_client, server) = std::os::unix::net::UnixStream::pair().unwrap();
    let crate::daemon::server::Peer {
        evidence: details,
        via,
        ..
    } = crate::daemon::server::peer(&server, &Default::default()).unwrap();
    assert_eq!(via, command_surface::Via::Cli);
    command_surface::author_of(&details, via, None).into()
}

fn context_authorship_path(name: &str) -> Option<&'static str> {
    match name {
        "rows" => Some("/reply/resolved/context/authorship"),
        _ => None,
    }
}

fn assert_transport_authorship(answer: &Answer, name: &str, expected: &Authorship) {
    if let (Ok(value), Some(path)) = (answer, context_authorship_path(name)) {
        if name == "rows" && value["kind"] != "listing" {
            return;
        }
        assert_eq!(
            value.pointer(path).expect("operation context authorship"),
            &serde_json::to_value(expected).unwrap()
        );
    }
}

fn expected_transport_answer(baseline: &Answer, name: &str, authorship: &Authorship) -> Answer {
    let mut expected = baseline.clone();
    if let (Ok(value), Some(path)) = (&mut expected, context_authorship_path(name)) {
        if name == "rows" && value["kind"] != "listing" {
            return expected;
        }
        *value
            .pointer_mut(path)
            .expect("operation context authorship") = serde_json::to_value(authorship).unwrap();
    }
    expected
}

// Observe the archive position for each invocation independently of its
// reply, once the daemon has caught up with what earlier requests wrote.
fn read_position(w: &test_daemon::TestDaemon) -> polylogue_model::ReadPosition {
    w.wait_for(|_| true);
    w.daemon.reads.reader().unwrap().read_position().unwrap()
}

fn assert_read_page(answer: &Answer, position: &polylogue_model::ReadPosition) {
    let value = answer.as_ref().expect("session read succeeds");
    let page = crate::test_answers::read(command_surface::Answer::ok(value.clone()));
    assert_eq!(
        &page.snapshot.read_position, position,
        "the page must report the independently observed position"
    );
    assert!(
        page.document.footer.next.is_none(),
        "small full-read fixture fits one page"
    );
    let body = page
        .document
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            polylogue_model::read::ItemKind::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect::<String>();
    assert_eq!(body, "look at the parser");
}

/// The reader's HTTP service over `w`, signed in with a fixed key and token.
fn web(w: &test_daemon::TestDaemon) -> Arc<crate::web::Web> {
    Arc::new(crate::web::Web {
        daemon: Arc::clone(&w.daemon),
        key: "abc123def456".into(),
        token: "t0ken".into(),
        port: 8765,
    })
}

/// The answer one client gives for `argv`: `cli`, `mcp` or `http`.
fn answer_from(
    client: &str,
    w: &test_daemon::TestDaemon,
    web: &Arc<crate::web::Web>,
    argv: &[&str],
    request_id: &str,
) -> Answer {
    let (c, values) = parse_line(argv).unwrap();
    match client {
        "cli" => cli_answer(w, argv, request_id).0,
        "mcp" => mcp_answer(w, c, &values, request_id),
        _ => http_answer(web, c, &values, request_id).0,
    }
}

/// A setting written through any client answers with its write result, the
/// same request again repeats that result, and reading the key answers alike
/// on every client.
#[test]
fn every_client_writes_repeats_and_reads_a_setting_the_same_way() {
    use crate::protocol::setting::Answer as Setting;
    let w = test_daemon::start("setting parity");
    let web = web(&w);
    let write = ["polylogue", "set", "reading.alternates", "[]"];
    for client in ["cli", "mcp", "http"] {
        let request_id = format!("setting-write-{client}");
        let outcome = |answer: Answer| match serde_json::from_value(answer.unwrap()).unwrap() {
            Setting::Outcome(outcome) => outcome,
            other => panic!("{client}: a write answers with its result: {other:?}"),
        };
        let first = outcome(answer_from(client, &w, &web, &write, &request_id));
        assert!(!first.repeat, "{client}");
        let repeat = outcome(answer_from(client, &w, &web, &write, &request_id));
        assert_eq!(repeat.id, first.id, "{client}");
        assert!(repeat.repeat, "{client}");
    }
    let read = ["polylogue", "set", "reading.alternates"];
    let current: Vec<Value> = ["cli", "mcp", "http"]
        .into_iter()
        .map(|client| {
            answer_from(client, &w, &web, &read, &format!("setting-read-{client}")).unwrap()
        })
        .collect();
    let Setting::Current(shown) = serde_json::from_value(current[0].clone()).unwrap() else {
        panic!(
            "reading a key answers with its current value: {}",
            current[0]
        );
    };
    assert_eq!(shown.current.key, "reading.alternates");
    assert_eq!(
        shown.history.last().unwrap().value,
        polylogue_model::settings::Value::Alternates(vec![])
    );
    assert_eq!(current[1], current[0], "MCP and the command line differ");
    assert_eq!(current[2], current[0], "HTTP and the command line differ");
}

/// Archive verification runs only on the command line; vector counts are
/// offered on every client, without a verification.
#[test]
fn only_the_command_line_verifies_the_archive() {
    let w = test_daemon::start("verification parity");
    let web = web(&w);
    for client in ["mcp", "http"] {
        let refused = answer_from(
            client,
            &w,
            &web,
            &["polylogue", "status", "--verify"],
            &format!("verify-{client}"),
        )
        .expect_err("archive verification is refused off the command line");
        assert!(
            refused.contains("only on the command line"),
            "{client}: {refused}"
        );
        let counted = answer_from(
            client,
            &w,
            &web,
            &["polylogue", "status", "--vectors"],
            &format!("vectors-{client}"),
        );
        let status: crate::protocol::status::Answer =
            serde_json::from_value(counted.unwrap()).unwrap();
        assert_eq!(
            status.vectors,
            Some(polylogue_store::vectors::VectorStatus::default()),
            "{client}"
        );
        assert!(status.verification.is_none(), "{client}");
    }
}

#[test]
fn internal_completion_http_returns_candidates() {
    let daemon = test_daemon::start("synthetic HTTP completion");
    let web = web(&daemon);
    let (command, arguments) = crate::cli::parse(&[
        "polylogue",
        "internal",
        "complete",
        "tool_calls where outcome:err",
    ])
    .unwrap();
    assert_eq!(command.http_path(), "/internal/complete");
    let (answer, exit) = http_answer(&web, command, &arguments, "internal-http-completion");
    assert_eq!(exit, Some(0));
    let candidates = answer.unwrap();
    // The outcomes are ok, error, pending and unknown; only `error` starts with `err`.
    let values: Vec<&str> = candidates
        .as_array()
        .unwrap()
        .iter()
        .map(|candidate| candidate["value"].as_str().unwrap())
        .collect();
    assert_eq!(values, ["error"], "{candidates}");
}

fn listing_identity(
    w: &test_daemon::TestDaemon,
    answer: &Answer,
    authorship: &Authorship,
    position: &polylogue_model::ReadPosition,
) -> Option<(String, Value)> {
    let value = answer.as_ref().ok()?;
    if value["kind"] != "listing" {
        return None;
    }
    let reply = &value["reply"];
    let run_ref = reply["resolved"]["run"].as_str().expect("listing run");
    let polylogue_model::Reference::Run(id) = polylogue_model::Reference::parse(run_ref).unwrap()
    else {
        panic!("listing reference must name its run");
    };
    let reader = w.daemon.reads.reader().unwrap();
    let run = reader.query_run(&id).unwrap().unwrap();
    assert_eq!(&run.authorship, authorship);
    assert_eq!(&run.read_position, position);
    let outcome = reader.query_run_outcome(&id).unwrap().unwrap();
    assert_eq!(outcome.count, reply["count"].as_u64());
    let read = &reply["read_position"];
    assert_eq!(read["index_instance"], position.index_instance);
    assert_eq!(read["index"], position.index);
    assert_eq!(read["inputs"], position.inputs);
    assert_eq!(read["authored"], position.authored);
    assert_eq!(read["queries"], position.queries);
    Some((run_ref.to_owned(), read.clone()))
}

#[test]
fn every_client_answers_the_same_request_identically() {
    let offered: Vec<&str> = COMMANDS
        .iter()
        .filter(|c| {
            c.tool.is_some() && c.http && !c.writes && matches!(c.run, CommandRunner::Daemon(_))
        })
        .map(|c| c.name)
        .collect();
    for name in &offered {
        assert!(
            ASKED.iter().any(|(asked, _)| asked == name)
                || LEFT_OUT.iter().any(|(left, _)| left == name),
            "the client comparison does not ask `{name}`"
        );
    }
    let w = test_daemon::start_with_clock(
        "look at the parser",
        polylogue_model::WallClock::fixed("2026-03-01T12:00:00Z".parse().unwrap()),
    );
    let web = web(&w);
    let socket_author = socket_authorship();
    // These HTTP requests carry no connection, so no peer process is found.
    let web_author: Authorship = command_surface::Authorship {
        author: command_surface::Author::Unattributed,
        via: command_surface::Via::Web,
    }
    .into();
    for (index, (name, args)) in ASKED.iter().enumerate() {
        let request_id = format!("client-parity-{index}");
        let command = command(name).unwrap();
        let words = command.cli_words();
        let mut argv = vec!["polylogue"];
        if command.cli != Cli::Line {
            argv.extend(words.iter().map(String::as_str));
        }
        argv.extend(*args);
        let (c, values) = parse_line(&argv).unwrap();
        let cli_position = read_position(&w);
        let (cli, cli_exit) = cli_answer(&w, &argv, &request_id);
        let owned = crate::commands::declarations().request_access(&values.request)
            > Some(command_surface::Access::Read);
        let stored = |id: &str| w.daemon.reads.reader().unwrap().user_request(id).unwrap();
        let original =
            owned.then(|| stored(&request_id).expect("the owned line retains its accepted intent"));
        let mcp_position = read_position(&w);
        let mcp = mcp_answer(&w, c, &values, &request_id);
        if let Some(original) = &original {
            assert_eq!(original.authorship, socket_author);
            assert_eq!(
                stored(&request_id).as_ref(),
                Some(original),
                "same-author replay preserves the exact accepted body"
            );
            let (same, exit) = cli_answer(&w, &argv, &request_id);
            assert_eq!((&same, exit), (&cli, cli_exit));
            assert_eq!(stored(&request_id).as_ref(), Some(original));
        }
        let session_read = *args == ["session:claude-code:s1", "read"];
        if session_read && mcp.is_ok() {
            // The MCP reply is visible before its display acknowledgement
            // reaches the writer. Observe that write before taking the
            // independent position for the next client.
            let target = [polylogue_model::Reference::parse(args[0]).unwrap()];
            let author = socket_author.author.to_string();
            w.wait_for(|_| {
                !w.daemon
                    .reads
                    .reader()
                    .unwrap()
                    .seen_marks(&author, &target)
                    .unwrap()
                    .is_empty()
            });
        }
        let http_position = read_position(&w);
        let http_id = if owned {
            let (refused, _) = http_answer(&web, c, &values, &request_id);
            assert_eq!(
                refused,
                Err(format!(
                    "conflict: request {request_id} was already used for different content"
                )),
                "a different author cannot take over an accepted request"
            );
            assert_eq!(stored(&request_id), original);
            format!("{request_id}-web")
        } else {
            request_id.clone()
        };
        let (http, http_exit) = http_answer(&web, c, &values, &http_id);
        if let Some(original) = &original {
            let independent = stored(&http_id).expect("the web action owns its own request");
            assert_eq!(independent.machine, original.machine);
            assert_eq!(independent.authorship, web_author);
            for (accepted, id) in [(original, &request_id), (&independent, &http_id)] {
                let polylogue_model::user::UserWrite::ResolveLine { request, .. } = &accepted.write
                else {
                    panic!("the accepted line")
                };
                let request: command_surface::RunnableRequest =
                    serde_json::from_value(request.clone()).unwrap();
                assert_eq!(&request.request_id, id);
                assert_eq!(
                    serde_json::from_value::<crate::protocol::line::Rows>(request.arguments)
                        .unwrap(),
                    serde_json::from_value::<crate::protocol::line::Rows>(
                        values.request.arguments.clone()
                    )
                    .unwrap(),
                    "each channel accepted the same semantic line"
                );
            }
            let (again, exit) = http_answer(&web, c, &values, &http_id);
            assert_eq!((&again, exit), (&http, http_exit));
            assert_eq!(stored(&http_id).as_ref(), Some(&independent));
        }
        if cli_exit.is_some() {
            assert_eq!(
                cli_exit,
                http_exit,
                "`{}`: the command line and HTTP name different outcomes; CLI: {cli:?}; HTTP: {http:?}",
                argv.join(" ")
            );
        }
        assert_transport_authorship(&cli, name, &socket_author);
        assert_transport_authorship(&mcp, name, &socket_author);
        assert_transport_authorship(&http, name, &web_author);
        if session_read {
            assert_read_page(&cli, &cli_position);
            assert_read_page(&mcp, &mcp_position);
            assert_read_page(&http, &http_position);
            // Keep the complete raw answer. Only its expected per-invocation
            // descriptor differs, and that value was observed outside the answer.
            let mut expected = cli.as_ref().unwrap().clone();
            expected["reply"]["steps"][0]["outcome"]["reply"]["reply"]["snapshot"]["read_position"] =
                serde_json::to_value(mcp_position).unwrap();
            assert_eq!(Ok(expected.clone()), mcp, "whole MCP read answer");
            expected["reply"]["steps"][0]["outcome"]["reply"]["reply"]["snapshot"]["read_position"] =
                serde_json::to_value(http_position).unwrap();
            assert_eq!(Ok(expected), http, "whole HTTP read answer");
            continue;
        }
        if args.contains(&"brief")
            && let Ok(value) = &cli
        {
            // Session's protocol handler runs in this test process. The
            // daemon observes that socket peer as CLI, so it does not record
            // a model delivery. The MCP process control is in e2e.
            assert_eq!(
                value["reply"]["steps"][0]["outcome"]["reply"]["reply"]["delivery"],
                Value::Null
            );
            assert_eq!(
                http.as_ref().unwrap()["reply"]["steps"][0]["outcome"]["reply"]["reply"]["delivery"],
                Value::Null
            );
            assert_eq!(
                mcp.as_ref().unwrap()["reply"]["steps"][0]["outcome"]["reply"]["reply"]["delivery"],
                Value::Null
            );
        }
        if let Some((cli_run, _)) = listing_identity(&w, &cli, &socket_author, &cli_position) {
            let (mcp_run, mcp_read) =
                listing_identity(&w, &mcp, &socket_author, &mcp_position).unwrap();
            let (http_run, http_read) =
                listing_identity(&w, &http, &web_author, &http_position).unwrap();
            assert_ne!(cli_run, mcp_run);
            assert_ne!(cli_run, http_run);
            assert_ne!(mcp_run, http_run);
            let mut expected = cli.clone().unwrap();
            expected["reply"]["resolved"]["run"] = serde_json::json!(mcp_run);
            expected["reply"]["read_position"] = mcp_read;
            assert_eq!(Ok(expected), mcp, "whole MCP listing");
            let mut expected = expected_transport_answer(&cli, name, &web_author).unwrap();
            expected["reply"]["resolved"]["run"] = serde_json::json!(http_run);
            expected["reply"]["read_position"] = http_read;
            assert_eq!(Ok(expected), http, "whole HTTP listing");
            continue;
        }
        assert_eq!(
            cli,
            mcp,
            "`{}`: the command line and MCP differ",
            argv.join(" ")
        );
        let mut expected_http = expected_transport_answer(&cli, name, &web_author);
        if owned {
            let value = expected_http.as_mut().expect("the independent resume plan");
            assert_eq!(
                value["reply"]["steps"][0]["request_id"],
                format!("{request_id}-1")
            );
            value["reply"]["steps"][0]["request_id"] = serde_json::json!(format!("{http_id}-1"));
        }
        assert_eq!(
            expected_http,
            http,
            "`{}`: the command line and HTTP differ",
            argv.join(" ")
        );
    }
}
