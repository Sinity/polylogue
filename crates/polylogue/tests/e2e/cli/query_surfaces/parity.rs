//! One archive and one request. Only the transport and the presentation vary.
use super::*;
use command_surface::{Answer, Deadline, RunnableRequest};

const SESSION: &str = "session:codex:01a20000-0005-7000-8000-000000000005";

fn http(env: &crate::Fixture, path: &str, body: Option<&str>) -> String {
    let status = wait_status(env, |s| s["web"]["origin"].is_string());
    let origin = status["web"]["origin"].as_str().unwrap();
    let host = origin.strip_prefix("http://").unwrap();
    let mut peer = std::net::TcpStream::connect(host).unwrap();
    peer.set_read_timeout(Some(READY_DEADLINE)).unwrap();
    let method = if body.is_some() { "POST" } else { "GET" };
    let body = body.unwrap_or_default();
    write!(peer,"{method} {path} HTTP/1.1\r\nHost: {host}\r\nOrigin: {origin}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).unwrap();
    let mut reply = String::new();
    peer.read_to_string(&mut reply).unwrap();
    let (headers, content) = reply.split_once("\r\n\r\n").unwrap();
    assert!(!headers.contains("transfer-encoding: chunked"), "{headers}");
    content.to_owned()
}

pub(super) fn answers(
    env: &crate::Fixture,
    mcp: &mut Mcp,
    request: &RunnableRequest,
) -> Vec<(&'static str, Answer<Value>)> {
    let body = serde_json::to_string(request).unwrap();
    let output = cli(env, &["--json", "--request", &body]);
    let line: Answer<Value> =
        serde_json::from_slice(&output.stdout).unwrap_or_else(|e| panic!("{e}: {output:?}"));
    assert_eq!(
        output.status.code(),
        Some(i32::from(line.exit_code())),
        "{output:?}"
    );
    let mut socket = UnixStream::connect(env.socket()).unwrap();
    socket.set_read_timeout(Some(READY_DEADLINE)).unwrap();
    writeln!(socket, "{}", request_line(env, request)).unwrap();
    let native = socket_answer(socket);
    let json = http(env, "/api/v1/rows", Some(&body));
    let web = serde_json::from_str(&json).unwrap_or_else(|e| panic!("{e}: {json}"));
    let tool = tool_answer(
        mcp,
        "polylogue_read",
        serde_json::to_value(request).unwrap(),
    );
    vec![
        ("cli", line),
        ("socket", native),
        ("http", web),
        ("mcp", tool),
    ]
}

fn tool_answer(mcp: &mut Mcp, tool: &str, arguments: Value) -> Answer<Value> {
    let reply = mcp.request("tools/call", json!({"name":tool,"arguments":arguments}));
    assert!(reply["error"].is_null(), "{reply}");
    let answer: Answer<Value> =
        serde_json::from_value(reply["result"]["structuredContent"].clone())
            .unwrap_or_else(|e| panic!("{e}: {reply}"));
    assert_eq!(reply["result"]["isError"], answer.is_error(), "{reply}");
    answer
}

pub(super) fn request(id: &str, arguments: Value) -> RunnableRequest {
    let mut request = RunnableRequest::new("rows", arguments, id);
    request.format = command_surface::Format::Json;
    request.deadline = Deadline::Milliseconds(30000);
    request
}

#[test]
fn morrow_totals_references_and_continuations_agree_across_transports() {
    let morrow = polylogue_testkit::Morrow::build(polylogue_testkit::MorrowSet::Main);
    let env = crate::Fixture::new(
        &morrow.root,
        &morrow.home,
        &morrow.dir.path().join("config"),
    );
    let daemon = start_daemon(&env);
    let mut mcp = Mcp::start(&env);
    let first = request(
        "first",
        json!({"selection":"sessions | sort by id","page_size":2,"fields":["id"]}),
    );
    let mut seen = std::collections::BTreeSet::new();
    let mut current = first.clone();
    for offset in [0, 2, 4] {
        let replies = answers(&env, &mut mcp, &current);
        let expected = listing(replies[0].1.value().unwrap().clone());
        let mut continuation = None;
        for (via, answer) in replies {
            let page = listing(
                answer
                    .value()
                    .unwrap_or_else(|| panic!("{via}: {answer:?}"))
                    .clone(),
            );
            assert_eq!(
                answer.envelope.count,
                Some(command_surface::Count::exact(6)),
                "{via}"
            );
            assert_eq!(answer.envelope.shown, Some(2), "{via}");
            assert_eq!(page["offset"], offset, "{via}");
            assert_eq!(page["count"], 6, "{via}");
            assert_eq!(page["count_exact"], true, "{via}");
            for field in ["rows", "references", "incomplete"] {
                assert_eq!(page[field], expected[field], "{via} {field}");
            }
            if offset == 4 {
                assert!(page["next"].is_null(), "{via}");
            } else {
                let next = answer
                    .envelope
                    .next
                    .iter()
                    .find(|n| n.label == "next page")
                    .unwrap_or_else(|| panic!("{via}: {answer:?}"));
                let cursor = next.request.cursor.as_deref().unwrap();
                if via == "mcp" {
                    assert!(page["next"].is_null());
                } else {
                    assert_eq!(page["next"], cursor, "{via}");
                }
                assert_eq!(next.request.arguments, first.arguments, "{via}");
                assert_eq!(next.request.deadline, first.deadline, "{via}");
                continuation = Some(next.request.clone());
            }
        }
        for reference in expected["references"].as_array().unwrap() {
            let reference = reference.as_str().unwrap();
            assert!(reference.starts_with("session:"), "{reference}");
            assert!(seen.insert(reference.to_owned()));
        }
        if let Some(next) = continuation {
            current = next;
        }
    }
    assert_eq!(seen.len(), 6);
    assert!(seen.contains(SESSION));
    let refused = request("refusal", json!({"selection":"messges cargo"}));
    for (via, answer) in answers(&env, &mut mcp, &refused) {
        assert_eq!(
            value(answer).unwrap_err().kind,
            command_surface::FailureKind::NotAQuery,
            "{via}"
        );
    }
    // Fresh is a shared envelope option with no Polylogue implementation.
    // Losing it in a conversion would turn the refusal into a successful read.
    let mut unsupported = first.clone();
    unsupported.request_id = "fresh".into();
    unsupported.fresh = true;
    for (via, answer) in answers(&env, &mut mcp, &unsupported) {
        assert_eq!(
            value(answer).unwrap_err().message,
            "polylogue does not take fresh",
            "{via}"
        );
    }
    let mut expired = first;
    expired.request_id = "expired".into();
    expired.deadline = Deadline::Milliseconds(0);
    for (via, answer) in answers(&env, &mut mcp, &expired) {
        assert_eq!(
            value(answer).unwrap_err().code.as_deref(),
            Some("deadline_exceeded"),
            "{via}"
        );
    }
    drop(mcp);
    drop(daemon);
    polylogue_testkit::delete_index(&morrow.root);
    let _rebuilt: crate::cli::Daemon = start_daemon(&env);
    for (via, answer) in answers(&env, &mut Mcp::start(&env), &current) {
        assert_eq!(
            value(answer).unwrap_err().kind.name(),
            "stale_cursor",
            "{via}"
        );
    }
}

fn footer(html: &str) -> (String, String) {
    let mut line = None;
    let mut tool = None;
    for encoded in html.split("data-copy=\"").skip(1) {
        let decoded = encoded
            .split_once('"')
            .unwrap()
            .0
            .replace("&quot;", "\"")
            .replace("&#39;", "'")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&amp;", "&");
        let target: Value = serde_json::from_str(&decoded).unwrap();
        let form = &target["forms"][0];
        if target["label"] != "page" {
            continue;
        }
        if form["label"] == "CLI command" {
            line = Some(form["text"].as_str().unwrap().to_owned());
        }
        if form["label"] == "MCP call" {
            tool = Some(form["text"].as_str().unwrap().to_owned());
        }
    }
    (line.expect("page command"), tool.expect("page MCP call"))
}

#[test]
fn footer_reproduces_view_in_cli_and_mcp() {
    let morrow = polylogue_testkit::Morrow::build(polylogue_testkit::MorrowSet::Main);
    let env = crate::Fixture::new(
        &morrow.root,
        &morrow.home,
        &morrow.dir.path().join("config"),
    );
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    let mut mcp = Mcp::start(&env);
    let arguments = json!({"selection":SESSION,"steps":[{"verb":"read","view":"dialogue"}]});
    let route = format!(
        "/rows?arguments={}&request_id=reader&deadline=30000&format=json",
        web_shell::encode_url_component(&arguments.to_string())
    );
    let html = http(&env, &route, None);
    let prompt = "Review src/parse.rs for edge cases in weekday handling.";
    assert!(html.contains(prompt), "{html}");
    let (line, call) = footer(&html);
    let expected: Answer<Value> =
        serde_json::from_str(&http(&env, &format!("/api/v1{route}"), None)).unwrap();
    let expected = read_page(value(expected).unwrap());
    assert_eq!(expected.document.header.target, SESSION);
    assert!(read_text(&expected.document.items).contains(prompt));
    assert!(html.contains("CLI templates"));
    assert!(!html.contains(env.archive().to_str().unwrap()));
    assert!(line.contains("--corpus CHOOSE"));
    let bound = line.replacen(
        "--corpus CHOOSE",
        &format!(
            "--archive {}",
            polylogue_render::shell_quote(env.archive().to_str().unwrap())
        ),
        1,
    );
    let output = printed_cli(&env, &bound);
    let cli: Answer<Value> = serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|e| panic!("{line}: {e}: {output:?}"));
    let (tool, args) = call.split_once(' ').unwrap();
    let args: Value = serde_json::from_str(args).unwrap();
    assert_eq!(args["arguments"], arguments);
    assert_eq!(args["deadline"], 30000);
    let mcp = tool_answer(&mut mcp, tool, args);
    for (via, answer) in [("cli", cli), ("mcp", mcp)] {
        let page = read_page(value(answer).unwrap());
        assert_eq!(
            page.document.header.view, expected.document.header.view,
            "{via}"
        );
        assert_eq!(page.document.items, expected.document.items, "{via}");
        assert_eq!(
            page.document.footer.coverage, expected.document.footer.coverage,
            "{via}"
        );
        assert_eq!(page.snapshot.missing, expected.snapshot.missing, "{via}");
        assert_eq!(
            page.snapshot.incomplete, expected.snapshot.incomplete,
            "{via}"
        );
    }
}

#[test]
fn scope_filters_and_call_addresses_agree_across_transports() {
    let morrow = polylogue_testkit::Morrow::build(polylogue_testkit::MorrowSet::Main);
    let env = crate::Fixture::new(
        &morrow.root,
        &morrow.home,
        &morrow.dir.path().join("config"),
    );
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    let mut mcp = Mcp::start(&env);
    for (name, selection) in [("repo", "repo:morrow"), ("cwd", "cwd:/home/op/morrow")] {
        let explain = request(
            &format!("explain-{name}"),
            json!({"selection":selection,"explain":true}),
        );
        for (via, answer) in answers(&env, &mut mcp, &explain) {
            let explained = value(answer).unwrap();
            let reply = &explained["reply"];
            assert_eq!(reply["form"], "query", "{via} {selection}");
            let plan = &reply["plan"]["explanation"];
            assert_eq!(plan["program"]["unit"], "sessions", "{via} {selection}");
            assert!(
                plan["parsed"]["source"]["condition"]
                    .to_string()
                    .contains(name),
                "{via} {plan}"
            );
        }
        let list = request(name, json!({"selection":selection,"fields":["id"]}));
        for (via, answer) in answers(&env, &mut mcp, &list) {
            let rows = listing(value(answer).unwrap());
            assert_eq!(rows["unit"], "sessions", "{via} {selection}");
            assert!(
                rows["references"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|r| r == SESSION),
                "{via} {rows}"
            );
        }
    }

    let tool = "tool:claude-code:7f3a2c10-0001-4000-8000-000000000001#toolu_0101";
    let read = request("call", json!({"selection":tool,"steps":[{"verb":"read"}]}));
    for (via, answer) in answers(&env, &mut mcp, &read) {
        let page = read_page(value(answer).unwrap());
        let call = page.document.items.iter().find(|item| matches!(&item.kind,
            polylogue_model::read::ItemKind::Call { call } if call.call_id.as_deref() == Some("toolu_0101")
        )).unwrap_or_else(|| panic!("{via} {:?}", page.document.items));
        assert_eq!(call.source.block, Some(1), "{via}");
    }
    // A fixed population goes through the record reader, including repeats.
    // Its continuation must name the same two concrete occurrences.
    let fixed = request(
        "calls",
        json!({"references":[tool,tool],"steps":[{"verb":"read","view":"raw","budget":1}]}),
    );
    {
        let answer = tool_answer(
            &mut mcp,
            "polylogue_read",
            serde_json::to_value(fixed).unwrap(),
        );
        let first = read_page(value(answer).unwrap());
        let next = first.document.footer.next.expect("tiny first page");
        let again = tool_answer(
            &mut mcp,
            "polylogue_read",
            serde_json::to_value(next.request).unwrap(),
        );
        let second = read_page(value(again).unwrap());
        assert_eq!(first.snapshot.selection, second.snapshot.selection);
    }
}

#[test]
fn morrow_agent_tasks_use_the_three_stdio_tools() {
    let morrow = polylogue_testkit::Morrow::build(polylogue_testkit::MorrowSet::Main);
    let env = crate::Fixture::new(
        &morrow.root,
        &morrow.home,
        &morrow.dir.path().join("config"),
    );
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    let mut mcp = Mcp::start(&env);
    let mut ask = |tool: &str, arguments: Value| {
        let answer = tool_answer(
            &mut mcp,
            tool,
            json!({"arguments":arguments,"format":"json","deadline":30000}),
        );
        assert!(!answer.is_error(), "{answer:?}");
        value(answer).unwrap()
    };
    let read = "polylogue_read";
    let roots = listing(ask(
        read,
        json!({"selection":"sessions where origin:codex","fields":["id"]}),
    ));
    assert_eq!(roots["references"], json!([SESSION]));
    let physical = listing(ask(
        read,
        json!({"selection":"sessions where origin:codex physical:true | sort by id","fields":["id"]}),
    ));
    assert_eq!(
        physical["references"],
        json!([
            SESSION,
            "session:codex:01a20000-0006-7000-8000-000000000006"
        ])
    );
    let review = ask(
        read,
        json!({"selection":SESSION,"steps":[{"verb":"read","view":"dialogue"}]}),
    );
    let page = read_page(review);
    assert!(
        read_text(&page.document.items)
            .contains("Review src/parse.rs for edge cases in weekday handling.")
    );
    let errors = listing(ask(
        read,
        json!({"selection":"tool_calls where outcome:error"}),
    ));
    let failures = errors["rows"]
        .as_array()
        .unwrap()
        .iter()
        .zip(errors["references"].as_array().unwrap())
        .map(|(row, reference)| {
            (
                row["command"].as_str().unwrap(),
                reference.as_str().unwrap(),
            )
        })
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        failures,
        std::collections::BTreeSet::from([
            (
                "cargo test",
                "block:claude-code:c2000000-0000-4000-8000-000000000008#0"
            ),
            (
                "cargo clippy -- -D warnings",
                "block:claude-code:c4000000-0000-4000-8000-000000000004#0"
            ),
        ])
    );
    let finding =
        json!({"selection":SESSION,"steps":[{"verb":"note","text":"Check the Friday boundary."}]});
    for repeat in [false, true] {
        let receipt = ask("polylogue_write", finding.clone());
        assert_eq!(
            receipt["reply"]["steps"][0]["outcome"]["reply"]["reply"]["repeat"],
            repeat
        );
    }
    let notes = listing(ask(
        read,
        json!({"selection":"annotations where kind:note"}),
    ));
    assert_eq!(notes["count"], 1);
    // An agent can inspect a proposed action without waking any harness.
    let preview = ask(
        "polylogue_act",
        json!({"selection":SESSION,"dry_run":true,"steps":[{"verb":"send","text":"Review the boundary."}]}),
    );
    assert!(preview.to_string().contains("send"), "{preview}");
    let sent = listing(ask(
        read,
        json!({"selection":"deliveries where event:message"}),
    ));
    assert_eq!(sent["rows"], json!([]));
}

#[test]
fn mcp_listing_budget_pages_at_whole_rows_in_both_directions() {
    // Each projected text alone is 1,500 tokens. Three exceed the default
    // budget, while all five fit on a single ordinary 20-row page.
    let path = |n: usize| format!("/{n}{}", "z".repeat(5998));
    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::under(dir.path());
    let home = dir.path().join("home");
    std::fs::create_dir_all(home.join(".claude/projects/-p")).unwrap();
    for n in 1..=5 {
        let mut event: Value = serde_json::from_str(&polylogue_testkit::claude_user(
            &format!("m{n}"),
            &format!("s{n}"),
            "hello",
        ))
        .unwrap();
        event["cwd"] = json!(path(n));
        std::fs::write(
            home.join(format!(".claude/projects/-p/s{n}.jsonl")),
            format!("{event}\n"),
        )
        .unwrap();
    }

    let _daemon: crate::cli::Daemon = start_daemon(&env);
    wait_caught_up(&env);
    let mut mcp = Mcp::start(&env);
    let mut page = |mut call: Value| {
        call["format"] = json!("json");
        let answer = tool_answer(&mut mcp, "polylogue_read", call);
        let follow = |label: &str| {
            answer
                .envelope
                .next
                .iter()
                .find(|n| n.label == label)
                .map(|n| serde_json::to_value(&n.request).unwrap())
        };
        let next = follow("next page");
        let previous = follow("previous page");
        let rows = listing(value(answer).unwrap());
        assert!(rows["next"].is_null() && rows["previous"].is_null());
        (rows, next, previous)
    };
    let first_call = json!({"arguments":{"selection":"sessions | sort by id", "fields":["cwd"]}});
    let mut call = Some(first_call.clone());
    let mut pages = Vec::new();
    for offset in [0, 2, 4] {
        let (reply, next, previous) = page(call.take().unwrap());
        assert_eq!(reply["offset"], offset);
        let rows = reply["rows"].as_array().unwrap();
        assert_eq!(
            rows.len(),
            if offset == 4 { 1 } else { 2 },
            "{:?}",
            rows.iter()
                .map(|r| r["cwd"].as_str().map(str::len))
                .collect::<Vec<_>>()
        );
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(row["cwd"], path(offset + i + 1));
        }
        call = next;
        pages.push((reply, previous));
    }
    assert!(call.is_none());
    for i in [2, 1] {
        let prior = pages[i].1.clone().unwrap();
        assert_eq!(page(prior).0["rows"], pages[i - 1].0["rows"]);
    }
    let mut call = first_call;
    call["budget_tokens"] = json!(1);
    let (first, next, _) = page(call);
    assert_eq!(first["rows"], json!([{"cwd":path(1)}]));
    assert!(next.is_some());
}

#[test]
fn morrow_interval_clocks_agree_across_transports() {
    use polylogue_model::read::{Card, ItemKind};
    let morrow = polylogue_testkit::Morrow::build(polylogue_testkit::MorrowSet::Main);
    let env = crate::Fixture::new(
        &morrow.root,
        &morrow.home,
        &morrow.dir.path().join("config"),
    );
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    let mut mcp = Mcp::start(&env);
    let read = request(
        "intervals",
        json!({
            "selection":"session:claude-code:7f3a2c10-0002-4000-8000-000000000002",
            "steps":[{"verb":"read","view":"time"}]
        }),
    );
    let mut expected = None;
    for (via, answer) in answers(&env, &mut mcp, &read) {
        let doc = read_page(value(answer).unwrap()).document;
        // The failed test ran 08:37:42–08:41:25, the retry 08:45:09–08:48:53.
        let calls: std::collections::BTreeMap<_, _> = doc
            .items
            .iter()
            .filter_map(|row| {
                let ItemKind::Card { card } = &row.kind else {
                    return None;
                };
                let Card::Interval { interval } = &**card else {
                    return None;
                };
                Some((interval.call.as_deref()?, interval.duration_ms()?))
            })
            .collect();
        assert_eq!(calls.get("toolu_0206"), Some(&223_000), "{via}");
        assert_eq!(calls.get("toolu_0208"), Some(&224_000), "{via}");
        let observed = (doc.header.figures, doc.items);
        assert_eq!(
            &observed,
            expected.get_or_insert_with(|| observed.clone()),
            "{via}"
        );
    }
}
