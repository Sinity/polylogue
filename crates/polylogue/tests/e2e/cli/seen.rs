//! The actual output destination, rather than merely asking for a page, marks it.
use super::*;
use serde_json::{Value, json};

pub(super) fn count(env: &crate::Fixture) -> u64 {
    // Any write: the writer answers it after the marks queued before it.
    let barrier = cli(env, &["set", "drive.client_id", "synthetic-client"]);
    assert!(barrier.status.success(), "{barrier:?}");
    query_rows(env, &["--json", "annotations where kind:seen"])["count"]
        .as_u64()
        .unwrap()
}

#[test]
fn pipe_file_and_finite_stream_do_not_mark_but_explicit_pager_does() {
    let dir = tempfile::tempdir().unwrap();
    let (env, _daemon) = super::read_pages::three_prompts(dir.path());
    let target = "session:claude-code:pager";
    let pipe = cli(
        &env,
        &[
            "--json", target, "read", "--from", "seen", "--budget", "100000",
        ],
    );
    assert!(pipe.status.success(), "{pipe:?}");
    assert_eq!(count(&env), 0);
    let path = dir.path().join("reading.md");
    let file = cli(&env, &[target, "read", "--to", path.to_str().unwrap()]);
    assert!(file.status.success(), "{file:?}");
    assert!(
        std::fs::read_to_string(&path)
            .unwrap()
            .contains("third marker gamma")
    );
    assert_eq!(count(&env), 0);
    let bundle = format!("{}/bundle/", dir.path().display());
    let stream = cli(&env, &[target, "read", "--to", &bundle]);
    assert!(stream.status.success(), "{stream:?}");
    assert_eq!(count(&env), 0);

    let displayed = env
        .command()
        .env("PAGER", "cat")
        .args([target, "read", "--to", "pager"])
        .output()
        .unwrap();
    assert!(displayed.status.success(), "{displayed:?}");
    assert_eq!(count(&env), 1);
    // What the session appends after the displayed reading is its remainder.
    let mut capture = std::fs::OpenOptions::new()
        .append(true)
        .open(dir.path().join("home/.claude/projects/-pager/pager.jsonl"))
        .unwrap();
    capture
        .write_all(line("u4", "pager", "fourth marker delta").as_bytes())
        .unwrap();
    drop(capture);
    wait_status(&env, |status| {
        status["store"]["messages"] == 4 && status["store"]["search_pending"] == 0
    });
    let after = cli(
        &env,
        &[
            "--json", target, "read", "--from", "seen", "--budget", "100000",
        ],
    );
    let after = read_page(json(&after));
    let mut text = Items::default();
    text.extend(&after.document.items);
    assert_eq!(read_text(&text.finish()), "fourth marker delta");
    let file_after = dir.path().join("after.json");
    let out = cli(
        &env,
        &[
            target,
            "read",
            "--from",
            "seen",
            "--format",
            "json",
            "--to",
            file_after.to_str().unwrap(),
        ],
    );
    assert!(out.status.success(), "{out:?}");
    let document: polylogue_model::read::ReadDocument =
        serde_json::from_slice(&std::fs::read(file_after).unwrap()).unwrap();
    let mut items = Items::default();
    items.extend(&document.items);
    assert_eq!(read_text(&items.finish()), "fourth marker delta");
    assert_eq!(
        count(&env),
        1,
        "exporting the remainder cannot advance its display mark"
    );
    let again = cli(
        &env,
        &[
            "--json", target, "read", "--from", "seen", "--budget", "100000",
        ],
    );
    let again = read_page(json(&again));
    let mut items = Items::default();
    items.extend(&again.document.items);
    assert_eq!(
        read_text(&items.finish()),
        "fourth marker delta",
        "export must leave the accepted mark unchanged"
    );
}

#[test]
fn raw_bundle_after_seen_exports_matching_source_records() {
    use polylogue_model::{bundle::Record, read::ItemKind};

    let dir = tempfile::tempdir().unwrap();
    let (env, _daemon) = super::read_pages::three_prompts(dir.path());
    let target = "session:claude-code:pager";
    let displayed = env
        .command()
        .env("PAGER", "cat")
        .args([target, "read", "--to", "pager"])
        .output()
        .unwrap();
    assert!(displayed.status.success(), "{displayed:?}");
    assert_eq!(count(&env), 1);

    let message = line("u4", "pager", "new raw message");
    let event = json!({
        "type":"system", "subtype":"turn_duration", "uuid":"duration",
        "sessionId":"pager", "timestamp":"2026-03-01T10:00:01Z", "durationMs":12
    });
    let mut capture = std::fs::OpenOptions::new()
        .append(true)
        .open(dir.path().join("home/.claude/projects/-pager/pager.jsonl"))
        .unwrap();
    writeln!(capture, "{}{event}", message).unwrap();
    drop(capture);
    wait_status(&env, |status| {
        status["store"]["messages"] == 4 && status["store"]["search_pending"] == 0
    });

    let first = cli(
        &env,
        &[
            "--json", target, "read", "--view", "raw", "--from", "seen", "--budget", "1",
        ],
    );
    assert!(first.status.success(), "{first:?}");
    let mut page = read_page(json(&first));
    let mut presented = Vec::new();
    let position = page.snapshot.read_position.clone();
    let mut finished = false;
    for _ in 0..10 {
        let has_next = page.document.footer.next.is_some();
        assert!(
            !has_next || !page.document.items.is_empty(),
            "a raw page skipped an invisible block"
        );
        presented.extend(
            page.document
                .items
                .into_iter()
                .filter_map(|item| match item.kind {
                    ItemKind::Raw { record } => Some((record.reference, record.bytes)),
                    _ => None,
                }),
        );
        let Some(next) = page.document.footer.next else {
            finished = true;
            break;
        };
        let answer = follow(&env, &next);
        assert_eq!(answer.exit_code(), 0, "{answer:?}");
        page = read_page(answer.value().unwrap().clone());
    }
    assert!(finished, "the raw continuation reached the end");
    assert_eq!(presented.len(), 2);
    assert_eq!(
        serde_json::from_slice::<Value>(&presented[0].1).unwrap(),
        serde_json::from_str::<Value>(&message).unwrap()
    );
    assert_eq!(
        serde_json::from_slice::<Value>(&presented[1].1).unwrap(),
        event
    );

    let stream_path = dir.path().join("raw-after-seen.json");
    let streamed = cli(
        &env,
        &[
            target,
            "read",
            "--view",
            "raw",
            "--from",
            "seen",
            "--format",
            "json",
            "--to",
            stream_path.to_str().unwrap(),
        ],
    );
    assert!(streamed.status.success(), "{streamed:?}");
    let stream: polylogue_model::read::ReadDocument =
        serde_json::from_slice(&std::fs::read(&stream_path).unwrap()).unwrap();
    let raw_stream: Vec<_> = stream
        .items
        .into_iter()
        .filter_map(|item| match item.kind {
            ItemKind::Raw { record } => Some((record.reference, record.bytes)),
            _ => None,
        })
        .collect();
    assert_eq!(raw_stream, presented);

    let destination = format!("{}/raw-after-seen/", dir.path().display());
    let exported = cli(
        &env,
        &[
            target,
            "read",
            "--view",
            "raw",
            "--from",
            "seen",
            "--to",
            &destination,
        ],
    );
    assert!(exported.status.success(), "{exported:?}");
    let destination = Path::new(&destination);
    let Record::Manifest(manifest) =
        serde_json::from_slice(&std::fs::read(destination.join("manifest.json")).unwrap()).unwrap()
    else {
        panic!("the directory bundle has its own manifest");
    };
    manifest.validate().unwrap();
    assert_eq!((manifest.counts.messages, manifest.counts.events), (1, 1));
    assert_eq!(
        manifest.read_position.index_instance,
        position.index_instance
    );
    let records = std::fs::read_to_string(destination.join("records.jsonl")).unwrap();
    let source: Vec<_> = records
        .lines()
        .map(|line| serde_json::from_str::<Record>(line).unwrap())
        .filter(|record| matches!(record, Record::Message(_) | Record::Event(_)))
        .collect();
    assert_eq!(
        source
            .iter()
            .map(|record| record.reference().unwrap())
            .collect::<Vec<_>>(),
        presented
            .iter()
            .map(|(reference, _)| reference.as_str())
            .collect::<Vec<_>>(),
    );
    let Record::Message(message) = &source[0] else {
        panic!("message leads the selected activity")
    };
    message.validate().unwrap();
    assert_eq!(message.message.text(), "new raw message");
    assert_eq!(message.block_ordinals, [0]);
    assert_eq!(count(&env), 1);
}

#[test]
fn actual_mcp_returned_page_marks_and_from_seen_reads_the_remainder() {
    let dir = tempfile::tempdir().unwrap();
    let (env, _daemon) = super::read_pages::three_prompts(dir.path());
    let large = "large native MCP remainder ".repeat(2000);
    assert!(large.len() > polylogue_model::read::PageBudget::default().bytes.get());
    let mut capture = std::fs::OpenOptions::new()
        .append(true)
        .open(dir.path().join("home/.claude/projects/-pager/pager.jsonl"))
        .unwrap();
    capture
        .write_all(line("u4", "pager", &large).as_bytes())
        .unwrap();
    drop(capture);
    wait_status(&env, |status| {
        status["store"]["messages"] == 4 && status["store"]["search_pending"] == 0
    });
    let mut mcp = super::query_surfaces::Mcp::start(&env);
    let request = |step: Value| {
        command_surface::RunnableRequest::new(
            "rows",
            json!({"selection":"session:claude-code:pager", "steps":[step]}),
            uuid::Uuid::now_v7().to_string(),
        )
    };
    let mut read = |call: command_surface::RunnableRequest| {
        let call = command_surface::RunnableRequest {
            format: command_surface::Format::Json,
            ..call
        };
        let reply = mcp.request(
            "tools/call",
            json!({"name":"polylogue_read", "arguments":call}),
        );
        assert!(reply["error"].is_null(), "{reply}");
        assert_eq!(reply["result"]["isError"], false, "{reply}");
        let answer: command_surface::Answer<Value> =
            serde_json::from_value(reply["result"]["structuredContent"].clone()).unwrap();
        read_page(answer.value().unwrap().clone())
    };
    // One item a page, until the first message is shown whole; each page
    // the MCP call returns is displayed.
    let mut page = read(request(
        json!({"verb":"read", "budget":1, "hide":["annotations"]}),
    ));
    let mut text = Items::default();
    text.extend(&page.document.items);
    while !text.is_complete() || read_text(text.items()) != "opening question" {
        let next = page.document.footer.next.expect("a next page");
        page = read(next.request);
        text.extend(&page.document.items);
    }
    assert_eq!(count(&env), 1);
    let mut page = read(request(
        json!({"verb":"read", "from":"seen", "budget":100000}),
    ));
    let mut items = Items::default();
    let mut saw_fragment = false;
    let mut cursors = std::collections::BTreeSet::new();
    loop {
        saw_fragment |= page.document.items.iter().any(|item| {
            matches!(
                item.kind,
                polylogue_model::read::ItemKind::Fragment { .. }
                    | polylogue_model::read::ItemKind::TextPiece { .. }
            )
        });
        items.extend(&page.document.items);
        let Some(next) = page.document.footer.next else {
            break;
        };
        assert!(
            cursors.insert(serde_json::to_string(&next.request).unwrap()),
            "native MCP continuation advances"
        );
        page = read(next.request);
    }
    assert!(
        saw_fragment,
        "the actual MCP body must cross its byte transfer bound"
    );
    assert!(!cursors.is_empty());
    assert_eq!(
        read_text(&items.finish()),
        format!("second marker betathird marker gamma{large}")
    );
    assert_eq!(count(&env), 1);
    let end = read(request(
        json!({"verb":"read", "from":"seen", "budget":100000}),
    ));
    assert!(
        !end.document
            .items
            .iter()
            .any(|item| item.source.message.is_some())
    );
}

#[test]
fn logical_read_reuses_physical_progress_through_cli_and_actual_mcp() {
    let dir = tempfile::tempdir().unwrap();
    let (env, _daemon) = super::read_pages::three_prompts(dir.path());
    let project = dir.path().join("home/.claude/projects/-pager");
    let mut source = std::fs::OpenOptions::new()
        .append(true)
        .open(project.join("pager.jsonl"))
        .unwrap();
    writeln!(
        source,
        "{}",
        json!({"type":"continued-in","sessionId":"pager","continuedInSessionId":"cont"})
    )
    .unwrap();
    drop(source);
    std::fs::write(
        project.join("cont.jsonl"),
        line("c1", "cont", "already read continuation"),
    )
    .unwrap();
    wait_status(&env, |status| {
        status["store"]["messages"] == 4 && status["store"]["search_pending"] == 0
    });
    let displayed = env
        .command()
        .env("PAGER", "cat")
        .args(["session:claude-code:cont", "read", "--to", "pager"])
        .output()
        .unwrap();
    assert!(displayed.status.success(), "{displayed:?}");
    assert_eq!(count(&env), 1);
    let target = "root:claude-code:pager";
    let pipe = cli(
        &env,
        &[
            "--json", target, "read", "--from", "seen", "--budget", "100000",
        ],
    );
    let mut items = Items::default();
    items.extend(&read_page(json(&pipe)).document.items);
    assert_eq!(
        read_text(&items.finish()),
        "opening questionsecond marker betathird marker gamma"
    );
    assert_eq!(count(&env), 1);
    let bundle = format!("{}/logical-bundle/", dir.path().display());
    let stream = cli(&env, &[target, "read", "--from", "seen", "--to", &bundle]);
    assert!(stream.status.success(), "{stream:?}");
    assert_eq!(
        count(&env),
        1,
        "exporting a composed stream cannot mark its unread root"
    );
    let mut mcp = super::query_surfaces::Mcp::start(&env);
    let mut read = |selection: &str| {
        let request = command_surface::RunnableRequest::new(
            "rows",
            json!({"selection":selection,"steps":[{"verb":"read","from":"seen","budget":100000}]}),
            uuid::Uuid::now_v7().to_string(),
        );
        let request = command_surface::RunnableRequest {
            format: command_surface::Format::Json,
            ..request
        };
        let reply = mcp.request(
            "tools/call",
            json!({"name":"polylogue_read","arguments":request}),
        );
        assert_eq!(reply["result"]["isError"], false, "{reply}");
        let answer: command_surface::Answer<Value> =
            serde_json::from_value(reply["result"]["structuredContent"].clone()).unwrap();
        read_page(answer.value().unwrap().clone())
    };
    // MCP's computed author is independent from the CLI's. Establish its own
    // physical continuation progress before reading that author's logical root.
    let mut items = Items::default();
    items.extend(&read("session:claude-code:cont").document.items);
    assert_eq!(read_text(&items.finish()), "already read continuation");
    assert_eq!(count(&env), 2);
    let mut items = Items::default();
    items.extend(&read(target).document.items);
    assert_eq!(
        read_text(&items.finish()),
        "opening questionsecond marker betathird marker gamma"
    );
    assert_eq!(count(&env), 3, "MCP advances its own root physical mark");
    let mut items = Items::default();
    items.extend(&read(target).document.items);
    assert_eq!(read_text(&items.finish()), "");
    let again = cli(
        &env,
        &[
            "--json", target, "read", "--from", "seen", "--budget", "100000",
        ],
    );
    let mut items = Items::default();
    items.extend(&read_page(json(&again)).document.items);
    assert_eq!(
        read_text(&items.finish()),
        "opening questionsecond marker betathird marker gamma",
        "MCP cannot consume the CLI reader's root progress"
    );
}

#[test]
fn failed_pager_leaves_the_displayed_candidate_unread() {
    let dir = tempfile::tempdir().unwrap();
    let (env, _daemon) = super::read_pages::three_prompts(dir.path());
    let target = "session:claude-code:pager";
    // Even a small page can fit entirely into a pipe before its reader fails.
    let failed = env
        .command()
        .env("PAGER", "cat >/dev/null; exit 1")
        .args([target, "read", "--from", "seen", "--to", "pager"])
        .output()
        .unwrap();
    assert!(!failed.status.success(), "{failed:?}");
    assert_eq!(count(&env), 0);
    let retry = env
        .command()
        .env("PAGER", "cat")
        .args([target, "read", "--from", "seen", "--to", "pager"])
        .output()
        .unwrap();
    assert!(retry.status.success(), "{retry:?}");
    let text = String::from_utf8(retry.stdout).unwrap();
    assert!(
        text.contains("opening question") && text.contains("third marker gamma"),
        "{text}"
    );
    assert_eq!(count(&env), 1);
}

#[test]
fn pager_progress_survives_a_later_follow_deadline() {
    let dir = tempfile::tempdir().unwrap();
    let (env, _daemon) = super::read_pages::three_prompts(dir.path());
    let target = "session:claude-code:pager";
    let run = |pager| {
        env.command()
            .env("PAGER", pager)
            .args([
                "--deadline",
                "1000",
                target,
                "read",
                "--to",
                "pager",
                "read",
                "--follow",
            ])
            .output()
            .unwrap()
    };

    let failed = run("cat; exit 1");
    assert!(!failed.status.success(), "{failed:?}");
    assert!(
        String::from_utf8_lossy(&failed.stdout).contains("third marker gamma"),
        "{failed:?}"
    );
    assert!(
        String::from_utf8_lossy(&failed.stderr).contains("pager exited"),
        "{failed:?}"
    );
    assert_eq!(
        count(&env),
        0,
        "pager output that exited with an error is unread"
    );

    let displayed = run("cat");
    assert_eq!(displayed.status.code(), Some(7), "{displayed:?}");
    assert!(
        String::from_utf8_lossy(&displayed.stdout).contains("third marker gamma"),
        "{displayed:?}"
    );
    assert_eq!(count(&env), 1);

    let remainder = cli(
        &env,
        &[
            "--json", target, "read", "--from", "seen", "--budget", "100000",
        ],
    );
    assert!(remainder.status.success(), "{remainder:?}");
    assert!(
        read_page(json(&remainder))
            .document
            .items
            .iter()
            .all(|item| item.source.message.is_none())
    );
}
