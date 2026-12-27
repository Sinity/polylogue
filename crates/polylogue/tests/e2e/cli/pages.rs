//! Pages through the real command line and the real MCP server over one
//! daemon and the Morrow archive: the same steps on either surface place
//! the same slots and read as the same page (docs/pages.md,
//! same-on-every-surface). The Morrow facts used are session 5 of
//! examples/morrow/FACTS.md and its second user message.
use super::query_surfaces::Mcp;
use super::*;
use serde_json::{Value, json};

const SESSION: &str = "session:codex:01a20000-0005-7000-8000-000000000005";
const MESSAGE: &str = "message:codex:msg_01a20000u2";
const QUESTION: &str = "sessions where origin:codex | fields id,origin";

/// The steps that build one page: a selection and the verb words after it.
fn steps(page: &str) -> Vec<(&'static str, String, Value)> {
    let finding =
        format!("Weekday arithmetic used `>=` where it needs `>`; see [the review]({SESSION}).");
    let save = json!({"verb": "save", "name": format!("page:{page}")});
    let with = |mut step: Value, more: Value| {
        step.as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        step
    };
    vec![
        (
            "page",
            format!("page:{page}"),
            json!({"verb": "note", "text": "Why is CI flaky on Fridays?", "as": "page"}),
        ),
        (
            "evidence",
            format!("page:{page}"),
            json!({"verb": "note", "text": "Evidence", "as": "heading"}),
        ),
        (
            "finding",
            format!("page:{page}"),
            json!({"verb": "note", "text": finding, "as": "finding", "section": "Findings"}),
        ),
        (
            "excerpt",
            MESSAGE.into(),
            with(save.clone(), json!({"section": "Evidence"})),
        ),
        (
            "embed",
            SESSION.into(),
            with(
                save.clone(),
                json!({"section": "Evidence", "x": 0, "y": 2, "w": 4, "h": 3}),
            ),
        ),
        (
            "question",
            QUESTION.into(),
            with(save, json!({"live": true, "section": "Recent work"})),
        ),
    ]
}

/// One step's options as the command line writes them.
fn words(step: &Value) -> Vec<String> {
    let mut words = vec![step["verb"].as_str().unwrap().to_owned()];
    for positional in ["text", "name"] {
        if let Some(word) = step[positional].as_str() {
            words.push(word.to_owned());
        }
    }
    for (name, value) in step.as_object().unwrap() {
        match (name.as_str(), value) {
            ("verb" | "text" | "name", _) => {}
            (_, Value::Bool(true)) => words.push(format!("--{name}")),
            (_, value) => {
                words.push(format!("--{name}"));
                words.push(match value {
                    Value::String(text) => text.clone(),
                    other => other.to_string(),
                });
            }
        }
    }
    words
}

/// The page's typed reading: each slot with its own identity, its writer
/// and when it was written left out, which is all that differs between two
/// surfaces.
fn slots(env: &crate::Fixture, page: &str, prefix: &str) -> Vec<Value> {
    let out = cli(env, &["--json", &format!("page:{page}"), "read"]);
    assert!(out.status.success(), "{out:?}");
    let reading = read_page(json(&out));
    let text = serde_json::to_string(&reading.document.items)
        .unwrap()
        .replace(&format!("annotation:{prefix}-"), "annotation:")
        .replace(&format!("@{prefix}-"), "@")
        .replace(&format!("\"{prefix}-"), "\"");
    let mut items: Vec<Value> = serde_json::from_str(&text).unwrap();
    for item in &mut items {
        let slot = item["kind"]["slot"].as_object_mut().unwrap();
        slot.remove("author");
        slot.remove("position");
        if slot["shows"]["kind"] == "text" {
            let shows = slot["shows"].as_object_mut().unwrap();
            shows.remove("author");
            let written = shows["facts"].as_object_mut().unwrap().remove("written_at");
            assert!(written.is_some(), "{shows:?}");
        }
    }
    items
}

fn via(env: &crate::Fixture, channel: &str) -> u64 {
    query_rows(
        env,
        &[
            "--json",
            &format!("annotations where via:{channel} kind:(page|slot|finding)"),
        ],
    )["count"]
        .as_u64()
        .unwrap()
}

#[test]
fn the_command_line_and_mcp_build_the_same_page() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    polylogue_testkit::Morrow::lay_out_in(polylogue_testkit::MorrowSet::Main, &home);
    let env = crate::Fixture::under(dir.path());
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    wait_caught_up(&env);

    for (request, selection, step) in steps("by-cli") {
        let mut args = vec!["--request-id".to_owned(), format!("c-{request}"), selection];
        args.extend(words(&step));
        let out = cli(&env, &args.iter().map(String::as_str).collect::<Vec<_>>());
        assert!(out.status.success(), "{request}: {out:?}");
    }
    let mut mcp = Mcp::start(&env);
    for (request, selection, step) in steps("by-mcp") {
        let reply = mcp.request(
            "tools/call",
            json!({"name": "polylogue_write", "arguments": {
                "operation": "rows",
                "arguments": {"selection": selection, "steps": [step]},
                "request_id": format!("m-{request}"), "deadline": null
            }}),
        );
        assert_eq!(reply["result"]["isError"], false, "{request}: {reply}");
    }

    // Each surface wrote the page record, three headings, the finding and
    // four more slots, under its own channel.
    assert_eq!(via(&env, "cli"), 9);
    assert_eq!(via(&env, "mcp"), 9);
    let by_cli = slots(&env, "by-cli", "c");
    assert_eq!(by_cli, slots(&env, "by-mcp", "m"));
    assert_eq!(by_cli.len(), 7);

    // The terminal reading prints the page in the linear layout; the session
    // card between the excerpt and the embed's own lines is the session
    // reader's.
    let out = cli(&env, &["page:by-cli", "read", "--format", "terminal"]);
    assert!(out.status.success(), "{out:?}");
    let text = String::from_utf8(out.stdout).unwrap();
    let reading = read_page(json(&cli(&env, &["--json", "page:by-cli", "read"])));
    let polylogue_model::read::ItemKind::Slot { slot } = &reading.document.items[0].kind else {
        panic!("a page reads as slots")
    };
    let a = slot.author.to_string();
    assert_ne!(a, "operator");
    let (before, rest) = text
        .split_once(&format!("{SESSION} · "))
        .expect("the embedded session's card");
    let (_, after) = rest
        .split_once(&format!("shows {SESSION}\n"))
        .expect("the embed's source line");
    assert_eq!(
        before,
        format!(
            "Why is CI flaky on Fridays?\n\
             page:by-cli · transcript\n\
             name: \"by-cli\"\n\
             record: \"page:c-page-1@c-page-1\"\n\
             layout: \"linear\"\n\
             brief: \"contents\"\n\
             slots: 7\n\
             Times UTC.\n\
             \n\
             ## Evidence\n\
             slot annotation:c-evidence-1 · placed by {a}\n\
             \n\
             > Review src/parse.rs for edge cases in weekday handling.\n\
             — user, {SESSION}, 2026-10-05 14:04 +00:00 · {MESSAGE} · ✓\n\
             slot annotation:c-excerpt-1 · placed by {a}\n\
             \n"
        )
    );
    let (body, action) = after
        .split_once("Run a fresh search using your context: ")
        .expect("the query has a fresh listing action");
    assert_eq!(
        body,
        format!(
            "slot annotation:c-embed-1 · placed by {a} · board x=0 y=2 w=4 h=3\n\
             \n\
             ## Findings\n\
             slot annotation:c-finding-1.1 · placed by {a}\n\
             \n\
             proposed\n\
             polylogue annotation:c-finding-1.2@c-finding-1.2 judge accept\n\
             polylogue annotation:c-finding-1.2@c-finding-1.2 judge reject\n\
             polylogue annotation:c-finding-1.2@c-finding-1.2 edit\n\
             Weekday arithmetic used `>=` where it needs `>`; see [the review]({SESSION}).\n\
             — finding by {a} · annotation:c-finding-1.2@c-finding-1.2\n\
             slot annotation:c-finding-1.3 · placed by {a}\n\
             \n\
             ## Recent work\n\
             slot annotation:c-question-1.1 · placed by {a}\n\
             \n\
             Live query: {QUESTION}\n\
             | id | origin | Reference |\n\
             | --- | --- | --- |\n\
             | codex:01a20000-0005-7000-8000-000000000005 | codex | {SESSION} |\n"
        )
    );

    assert!(action.contains(QUESTION), "{action}");
    assert!(
        action.ends_with(&format!(
            "slot annotation:c-question-1.2 · placed by {a}\n\n"
        )),
        "{action}"
    );

    // A slot row is its annotation: the listing's row withdraws it.
    let out = cli(
        &env,
        &[
            "--request-id",
            "c-withdraw",
            &format!("slots where page:by-cli shows:{MESSAGE}"),
            "withdraw",
        ],
    );
    assert!(out.status.success(), "{out:?}");
    assert_eq!(slots(&env, "by-cli", "c").len(), 6);
}
