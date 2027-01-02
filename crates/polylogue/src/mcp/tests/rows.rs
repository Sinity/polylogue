use super::*;

fn invoke(archive: &HomePaths, tool: ToolAccess, call: Value) -> (String, Answer<Value>, bool) {
    let (text, structured, failed) = call_with_limit(
        archive,
        tool.name(),
        args(call),
        None,
        &CancellationToken::new(),
        None,
    )
    .unwrap();
    (text, serde_json::from_value(structured).unwrap(), failed)
}

#[test]
fn mcp_rows_default_operation() {
    let daemon = test_daemon::start("a prompt for the listing");
    let (text, answer, failed) = invoke(
        daemon.daemon.archive.paths(),
        ToolAccess::Read,
        json!({"arguments":{"selection":"sessions"}}),
    );
    assert!(!failed, "{text}");
    let value = answer.value().unwrap();
    assert_eq!(value["kind"], "listing");
    assert_eq!(value["reply"]["count"], 1);
    assert!(text.contains("claude-code:s1"), "{text}");
}

#[test]
fn mcp_keeps_coverage_gaps_and_shows_row_notes_once() {
    let daemon = test_daemon::start("a neutral session");
    let (_, answer, failed) = invoke(
        daemon.daemon.archive.paths(),
        ToolAccess::Read,
        json!({"arguments":{"selection":"sessions"}}),
    );
    assert!(!failed);
    let mut value = answer.value().unwrap().clone();
    value["reply"]["notes"] = json!(["count deferred"]);
    value["reply"]["incomplete"] = json!(["one partition unreadable"]);
    let answer = Answer::degraded(
        value,
        vec![
            "one partition unreadable".into(),
            "count deferred".into(),
            "index still building".into(),
        ],
    );
    let text = format_answer(
        crate::commands::command("rows").unwrap(),
        &Value::Null,
        &answer,
        command_surface::Format::Text,
    );
    for note in [
        "count deferred",
        "one partition unreadable",
        "index still building",
    ] {
        assert_eq!(text.matches(note).count(), 1, "{text}");
    }
}

#[test]
fn mcp_listing_pages_carry_their_offset_and_previous_cursor() {
    let daemon = test_daemon::start_with_sources_and_workers(
        "first prompt",
        &|home| {
            for n in 2..=3 {
                std::fs::write(
                    home.join(format!(".claude/projects/-p/s{n}.jsonl")),
                    polylogue_testkit::claude_user(
                        &format!("u{n}"),
                        &format!("s{n}"),
                        "another prompt",
                    ),
                )
                .unwrap();
            }
        },
        2,
        2,
    );
    use crate::protocol::query::paging;
    // The test process itself is a CLI peer on the daemon socket.
    let serve = |request: &command_surface::RunnableRequest| {
        test_daemon::Call::from_request(request)
            .channel(command_surface::Via::Mcp)
            .answer(&daemon.daemon)
    };
    let mut request = command_surface::RunnableRequest::new(
        "rows",
        json!({"selection":"sessions | sort by id","fields":["id"],"page_size":2}),
        "listing",
    );
    request.format = command_surface::Format::Json;
    request.budget_tokens = command_surface::TokenBudget::Tokens(400);
    let follow = |answer: &Answer<Value>, label| {
        let call = paging::call(&answer.envelope.next, label).unwrap();
        assert_eq!(call.budget_tokens, request.budget_tokens);
        let cursor = call.cursor.as_deref().unwrap();
        assert_eq!(
            serde_json::to_string(answer)
                .unwrap()
                .matches(cursor)
                .count(),
            1
        );
        assert_eq!(call.format, request.format);
        serve(call)
    };
    let first = serve(&request);
    let page = &first.value().unwrap()["reply"];
    assert_eq!(page["offset"], 0);
    assert_eq!(page["count"], 3);
    assert!(page["previous"].is_null());
    let second = follow(&first, paging::NEXT);
    let last = &second.value().unwrap()["reply"];
    assert_eq!(last["rows"], json!([{"id":"claude-code:s3"}]));
    assert_eq!(last["offset"], 2);
    let back = follow(&second, paging::PREVIOUS);
    let returned = &back.value().unwrap()["reply"];
    assert_eq!(returned["rows"], page["rows"]);
    assert_eq!(returned["offset"], 0);
    assert!(returned["previous"].is_null());
}

/// An MCP listing says how much it showed and pages by calls an agent runs
/// unchanged on the same tool, never by command-line flags.
#[test]
fn mcp_listing_text_pages_by_runnable_calls() {
    let daemon = test_daemon::start_with_sources_and_workers(
        "first prompt",
        &|home| {
            for n in 2..=3 {
                std::fs::write(
                    home.join(format!(".claude/projects/-p/s{n}.jsonl")),
                    polylogue_testkit::claude_user(
                        &format!("u{n}"),
                        &format!("s{n}"),
                        "another prompt",
                    ),
                )
                .unwrap();
            }
        },
        2,
        2,
    );
    let archive = daemon.daemon.archive.paths();
    let call_labelled = |text: &str, label: &str| -> Value {
        let prefix = format!("next: {label}: polylogue_read ");
        let line = text
            .lines()
            .find_map(|line| line.strip_prefix(&prefix))
            .unwrap_or_else(|| panic!("no {label} call in {text}"));
        serde_json::from_str(line).unwrap()
    };
    let (first, _, failed) = invoke(
        archive,
        ToolAccess::Read,
        json!({"arguments":{"selection":"sessions | sort by id","fields":["id"],"page_size":2}}),
    );
    assert!(!failed, "{first}");
    assert!(!first.contains("--cursor"), "{first}");
    assert_eq!(first.matches("next: ").count(), 1, "{first}");
    assert!(first.contains("\nshown 2 of 3\n"), "{first}");
    let (second, answer, failed) = invoke(
        archive,
        ToolAccess::Read,
        call_labelled(&first, "next page"),
    );
    assert!(!failed, "{second}");
    assert_eq!(
        answer.value().unwrap()["reply"]["rows"],
        json!([{"id":"claude-code:s3"}])
    );
    assert!(!second.contains("next: next page"), "{second}");
    let (back, answer, failed) = invoke(
        archive,
        ToolAccess::Read,
        call_labelled(&second, "previous page"),
    );
    assert!(!failed, "{back}");
    assert_eq!(answer.value().unwrap()["reply"]["offset"], 0);
    assert_eq!(answer.envelope.shown, Some(2));
}

#[test]
fn mcp_retry_without_request_id_repeats() {
    let daemon = test_daemon::start("a prompt for the note");
    let call = json!({"arguments":{"selection":"session:claude-code:s1","steps":[{"verb":"note","text":"The timeout follows the read."}]}});
    let (_, first, failed) = invoke(
        daemon.daemon.archive.paths(),
        ToolAccess::Write,
        call.clone(),
    );
    assert!(!failed, "{first:?}");
    // Moving a retry to a larger tool keeps the home tool's request identity.
    let (_, second, failed) = invoke(daemon.daemon.archive.paths(), ToolAccess::Act, call);
    assert!(!failed, "{second:?}");
    let first = first.value().unwrap();
    let second = second.value().unwrap();
    assert_eq!(
        first["reply"]["steps"][0]["outcome"]["reply"]["reply"]["repeat"],
        false
    );
    assert_eq!(
        second["reply"]["steps"][0]["outcome"]["reply"]["reply"]["repeat"],
        true
    );
    // A client that sends `"request_id": null` gives no request ID either.
    let mut with_null = json!({"arguments":{"selection":"session:claude-code:s1","steps":[{"verb":"note","text":"The timeout follows the read."}]}});
    with_null["request_id"] = Value::Null;
    let (_, third, failed) = invoke(daemon.daemon.archive.paths(), ToolAccess::Write, with_null);
    assert!(!failed, "{third:?}");
    assert_eq!(
        third.value().unwrap()["reply"]["steps"][0]["outcome"]["reply"]["reply"]["repeat"],
        true
    );
    let (_, notes, failed) = invoke(
        daemon.daemon.archive.paths(),
        ToolAccess::Read,
        json!({"arguments":{"selection":"annotations where kind:note"}}),
    );
    assert!(!failed, "{notes:?}");
    assert_eq!(notes.value().unwrap()["reply"]["count"], 1);
}

/// The same call sets the same state again after another call changed it,
/// and a repeat with nothing changed is answered as done.
#[test]
fn a_state_is_set_again_without_a_request_id() {
    let daemon = test_daemon::start("a prompt to tag");
    let paths = daemon.daemon.archive.paths();
    let write = |selection: &str, steps: Value| {
        let call = json!({"arguments":{"selection":selection,"steps":steps}});
        let (text, answer, failed) = invoke(paths, ToolAccess::Write, call);
        assert!(!failed, "{text}");
        answer.value().unwrap();
    };
    let rows = |selection: &str| {
        let call = json!({"arguments":{"selection":selection}});
        let (text, answer, failed) = invoke(paths, ToolAccess::Read, call);
        assert!(!failed, "{text}");
        answer.value().unwrap()["reply"]["references"]
            .as_array()
            .unwrap()
            .clone()
    };
    test_daemon::check_state_retries(write, rows);
}

#[test]
fn read_tool_refuses_write_step() {
    let directory = tempfile::tempdir().unwrap();
    let call = json!({"arguments":{"selection":"session:claude-code:s1","steps":[{"verb":"note","text":"A note."}]},"deadline":null});
    let (text, answer, failed) = invoke(
        &polylogue_store::paths::HomePaths::of(directory.path()),
        ToolAccess::Read,
        call.clone(),
    );
    assert!(failed);
    assert_eq!(
        answer.failure().unwrap().message,
        "rows with these arguments needs polylogue_write"
    );
    assert!(text.contains("polylogue_write"), "{text}");
    let next = &answer.envelope.next[0];
    assert_eq!(next.request.arguments, call["arguments"]);
    assert_eq!(next.request.deadline, command_surface::Deadline::None);
    // The corrected call as a model writes it: the tool name, then the call.
    let corrected: Value = serde_json::from_str(
        corrected_call(next)
            .strip_prefix("polylogue_write ")
            .unwrap(),
    )
    .unwrap();
    assert_eq!(corrected["arguments"], call["arguments"], "{}", next.label);
}

#[test]
fn write_tool_runs_read_operations() {
    let daemon = test_daemon::start("a prompt for status");
    let (_, answer, failed) = invoke(
        daemon.daemon.archive.paths(),
        ToolAccess::Write,
        json!({"operation":"status","arguments":{}}),
    );
    assert!(!failed, "{answer:?}");
    assert_eq!(answer.value().unwrap()["store"]["messages"], 1);
}

#[test]
fn needs_all_next_call_adds_all() {
    let daemon = test_daemon::start_with_sources_and_workers(
        "first prompt",
        &|home| {
            std::fs::write(
                home.join(".claude/projects/-p/s2.jsonl"),
                polylogue_testkit::claude_user("u2", "s2", "second prompt"),
            )
            .unwrap();
        },
        1,
        2,
    );
    let call = json!({"arguments":{"selection":"sessions","steps":[{"verb":"tag","name":"later"}]},"deadline":null,"request_id":"all-required"});
    let (text, answer, failed) = invoke(
        daemon.daemon.archive.paths(),
        ToolAccess::Write,
        call.clone(),
    );
    assert!(failed, "{text}");
    assert_eq!(answer.failure().unwrap().code.as_deref(), Some("needs_all"));
    assert_eq!(answer.envelope.next.len(), 1);
    let next = &answer.envelope.next[0].request;
    let mut expected = call["arguments"].clone();
    expected["all"] = json!(true);
    assert_eq!(next.arguments, expected);
    assert_eq!(next.request_id, "all-required");
    assert_eq!(next.deadline, command_surface::Deadline::None);
    let (text, answer, failed) = invoke(
        daemon.daemon.archive.paths(),
        ToolAccess::Write,
        crate::commands::declarations().mcp_call(next).unwrap()["arguments"].clone(),
    );
    assert!(!failed, "{text}");
    assert_eq!(
        answer.value().unwrap()["reply"]["steps"][0]["outcome"]["reply"]["reply"]["targets"],
        2
    );
}

#[test]
fn mcp_step_failure_keeps_undo_and_skipped_steps() {
    let daemon = test_daemon::start("a prompt for step reports");
    let (text, answer, failed) = invoke(
        daemon.daemon.archive.paths(),
        ToolAccess::Write,
        json!({"arguments":{
        "selection":"session:claude-code:s1","steps":[
            {"verb":"note","text":"A note."},
            {"verb":"edit","text":"The session is not a note."},
            {"verb":"read"}
        ]},"request_id":"step-failure"}),
    );
    assert!(failed, "{text}");
    assert_eq!(
        answer.value().unwrap()["reply"]["steps"][2]["outcome"]["status"],
        "not_run"
    );
    let reports = &answer.value().unwrap()["reply"]["steps"];
    let actions = reports[0]["outcome"]["undo"].as_array().unwrap();
    assert_eq!(actions.len(), 1);
    let undo = actions[0].as_str().unwrap();
    let request: Value =
        serde_json::from_str(undo.strip_prefix("polylogue_write ").unwrap()).unwrap();
    assert_eq!(
        request,
        json!({"operation":"rows","request_id":"step-failure-1-undo","arguments":{
            "selection":"annotation:step-failure-1@step-failure-1","steps":[{"verb":"withdraw"}]
        }})
    );
    assert_eq!(reports[1]["outcome"]["error"]["kind"], "bad_request");
    assert_eq!(reports[1]["request_id"], "step-failure-2");
    assert!(text.contains(&format!("undo: {undo}")), "{text}");
    assert_eq!(text.matches("error (bad_request)").count(), 1, "{text}");
    assert_eq!(text.matches("undo: ").count(), 1, "{text}");
    assert!(text.contains("edit failed"), "{text}");
    assert!(text.contains("read not run"), "{text}");
}

#[test]
fn mcp_read_step_renders_archive_text() {
    let daemon = test_daemon::start("a prompt in the shared read renderer");
    let (text, answer, failed) = invoke(
        daemon.daemon.archive.paths(),
        ToolAccess::Read,
        json!({"arguments":{"selection":"session:claude-code:s1","steps":[{"verb":"read"}]}}),
    );
    assert!(!failed, "{answer:?}");
    assert!(text.starts_with(polylogue_render::ARCHIVE_NOTICE), "{text}");
    assert!(
        text.contains("a prompt in the shared read renderer"),
        "{text}"
    );
}

#[test]
fn mcp_follow_returns_paged_call() {
    let daemon = test_daemon::start("a prompt in the finite read after follow");
    let (_, answer, failed) = invoke(
        daemon.daemon.archive.paths(),
        ToolAccess::Read,
        json!({"arguments":{"selection":"session:claude-code:s1","steps":[{"verb":"read","follow":true,"view":"dialogue","budget":128}]}}),
    );
    assert!(failed);
    assert_eq!(
        answer.failure().unwrap().message,
        "a model cannot hold a stream; read again to continue"
    );
    // The same line with each read paged: the typed line, whose defaults
    // (no follow, a page) are left out.
    let next = &answer.envelope.next[0].request;
    assert_eq!(
        next.arguments,
        json!({
            "selection":"session:claude-code:s1",
            "steps":[{"verb":"read","view":"dialogue","budget":128}]
        })
    );
    let (text, read, failed) = invoke(
        daemon.daemon.archive.paths(),
        ToolAccess::Read,
        crate::commands::declarations().mcp_call(next).unwrap()["arguments"].clone(),
    );
    assert!(!failed, "{read:?}");
    assert_eq!(
        read.value().unwrap()["reply"]["steps"][0]["outcome"]["reply"]["kind"],
        "read"
    );
    assert!(
        text.contains("a prompt in the finite read after follow"),
        "{text}"
    );
}

#[test]
fn set_listing_is_read_access() {
    let daemon = test_daemon::start("a prompt for setting access");
    let (_, catalog, failed) = invoke(
        daemon.daemon.archive.paths(),
        ToolAccess::Read,
        json!({"operation":"set","arguments":{}}),
    );
    assert!(!failed, "{catalog:?}");
    let catalog = catalog.value().unwrap().as_array().unwrap();
    let listed = catalog
        .iter()
        .find(|setting| setting["key"] == "browser.actions")
        .unwrap();
    assert_eq!(listed["value"], json!({"type":"boolean","value":false}));

    let show = json!({"operation":"set","arguments":{"key":"browser.actions"}});
    let (_, current, failed) = invoke(
        daemon.daemon.archive.paths(),
        ToolAccess::Read,
        show.clone(),
    );
    assert!(!failed, "{current:?}");
    let current = current.value().unwrap().clone();
    assert_eq!(current["key"], "browser.actions");
    assert_eq!(current["value"], json!({"type":"boolean","value":false}));

    let call = json!({"operation":"set","arguments":{"key":"browser.actions","value":"on"}});
    let (text, refused, failed) = invoke(
        daemon.daemon.archive.paths(),
        ToolAccess::Read,
        call.clone(),
    );
    assert!(failed, "{text}");
    assert_eq!(
        refused.failure().unwrap().message,
        "set with these arguments needs polylogue_write"
    );
    let next = &refused.envelope.next[0];
    assert_eq!(next.request.operation, "set");
    assert_eq!(next.request.arguments, call["arguments"]);
    let corrected: Value = serde_json::from_str(
        corrected_call(next)
            .strip_prefix("polylogue_write ")
            .unwrap(),
    )
    .unwrap();
    assert_eq!(corrected["operation"], "set", "{}", next.label);
    assert_eq!(corrected["arguments"], call["arguments"], "{}", next.label);
    let (_, unchanged, failed) = invoke(daemon.daemon.archive.paths(), ToolAccess::Read, show);
    assert!(!failed, "{unchanged:?}");
    assert_eq!(unchanged.value().unwrap(), &current);
}

#[test]
fn import_provider_is_act_access() {
    let directory = tempfile::tempdir().unwrap();
    let archive = polylogue_store::paths::HomePaths::of(directory.path());
    for provider in ["chatgpt", "claude-ai", "gemini", "grok"] {
        let call = json!({"operation":"import","arguments":{"paths":[provider]}});
        let (text, refused, failed) = invoke(&archive, ToolAccess::Write, call.clone());
        assert!(failed, "{provider}: {text}");
        assert_eq!(
            refused.failure().unwrap().message,
            "import with these arguments needs polylogue_act",
            "{provider}"
        );
        let next = &refused.envelope.next[0];
        assert_eq!(next.request.operation, "import");
        assert_eq!(next.request.arguments, call["arguments"]);
        let corrected: Value =
            serde_json::from_str(corrected_call(next).strip_prefix("polylogue_act ").unwrap())
                .unwrap();
        assert_eq!(corrected["operation"], "import");
        assert_eq!(corrected["arguments"], call["arguments"]);
        let (_, accepted, failed) = invoke(&archive, ToolAccess::Act, corrected);
        assert!(failed);
        assert_eq!(
            accepted.failure().unwrap().code.as_deref(),
            Some("not_running")
        );

        let (text, path, failed) = invoke(
            &archive,
            ToolAccess::Write,
            json!({"operation":"import","arguments":{"paths":[format!("./{provider}")]}}),
        );
        assert!(failed, "{provider}: {text}");
        assert_eq!(path.failure().unwrap().code.as_deref(), Some("not_running"));

        let named = json!({"operation":"import","arguments":{"provider":provider}});
        let (text, refused, failed) = invoke(&archive, ToolAccess::Write, named.clone());
        assert!(failed, "{provider}: {text}");
        assert_eq!(
            refused.failure().unwrap().message,
            "import with these arguments needs polylogue_act",
            "{provider}"
        );
        assert_eq!(
            refused.envelope.next[0].request.arguments,
            named["arguments"]
        );
    }
}

#[test]
fn mcp_and_cli_print_the_same_step_text() {
    use crate::protocol::line::{StepAnswer, StepOutcome, StepReport, StepsAnswer};
    use polylogue_model::saved_queries::SavedResultSummary;
    use polylogue_model::user::{AssertQueryOutcome, SaveReport, SavedPart};
    let at = polylogue_model::Timestamp::from_unix_ms(1_767_225_600_000).unwrap();
    let done = |verb: &str, reply: StepAnswer| StepReport {
        verb: verb.into(),
        request_id: None,
        outcome: StepOutcome::Done {
            reply,
            undo: vec![],
        },
    };
    let plan = crate::resume::Plan {
        session: polylogue_model::SessionId::parse("codex:step-text").unwrap(),
        harness_command: Some(crate::resume::Command {
            program: "codex".into(),
            args: vec!["resume".into(), "step-text".into()],
            cwd: Some("/home/op/project".into()),
        }),
        context_assisted: crate::resume::Command {
            program: "polylogue".into(),
            args: vec!["session:codex:step-text".into(), "brief".into()],
            cwd: None,
        },
    };
    let line = LineAnswer::Steps(StepsAnswer {
        resolved: None,
        steps: vec![
            done(
                "resume",
                StepAnswer::Resume(Box::new(crate::protocol::resume::Answer::Plan(plan))),
            ),
            done(
                "save",
                StepAnswer::Saved(SaveReport {
                    request: "save-request".into(),
                    saved: Some(SavedPart {
                        id: "annotation:open-work@1".into(),
                        name: "open-work".into(),
                        revision: 1,
                        new_revision: true,
                    }),
                    saved_rows: SavedResultSummary {
                        registration: None,
                        result: "result:kept-1".into(),
                        rows: 3,
                        at,
                    },
                    watch: None,
                    repeat: false,
                }),
            ),
            done(
                "tag",
                StepAnswer::WroteEach(AssertQueryOutcome {
                    id: Some("tag-request".into()),
                    repeat: false,
                    targets: 2,
                    written: 2,
                    already: vec![],
                }),
            ),
        ],
    });
    let expected = format!(
        "harness command:    cd /home/op/project && codex resume step-text\n\
         with context:       polylogue session:codex:step-text brief\n\
         \nsaved   query:open-work (revision 1): runs again each time you use it\n\
         rows    result:kept-1 (3 rows, {at}), now result:open-work\n\
         \ntagged 2 rows\n"
    );
    let expected = expected.replace("\n\n", "\n");
    let answer = Answer::ok(serde_json::to_value(&line).unwrap());
    assert_eq!(
        format_answer(
            crate::commands::command("rows").unwrap(),
            &serde_json::Value::Null,
            &answer,
            command_surface::Format::Text
        ),
        expected
    );
    assert_eq!(
        crate::print::line(&line, command_surface::TextStyle::Plain),
        expected
    );
}

#[test]
fn mcp_selection_of_a_saved_name_is_its_saved_query() {
    let daemon = test_daemon::start("a prompt for the listing");
    let archive = daemon.daemon.archive.paths();
    // As a search, `recent` matches no word of the prompt.
    let (text, answer, failed) = invoke(
        archive,
        ToolAccess::Read,
        json!({"arguments":{"selection":"recent"}}),
    );
    assert!(!failed, "{text}");
    let listing = &answer.value().unwrap()["reply"];
    assert_eq!(listing["rows"][0]["id"], "claude-code:s1");
    assert_eq!(listing["count"], 1);
    assert_eq!(listing["ranked"], false);
    let (text, ordinary, failed) = invoke(
        archive,
        ToolAccess::Read,
        json!({"arguments":{"selection":"sessions"}}),
    );
    assert!(!failed, "{text}");
    assert_eq!(listing["rows"], ordinary.value().unwrap()["reply"]["rows"]);
    assert!(listing["rows"][0].get("last_active").is_some());
    // `waiting` is also a field, which the query language refuses bare.
    let (text, answer, failed) = invoke(
        archive,
        ToolAccess::Read,
        json!({"arguments":{"selection":"waiting"}}),
    );
    assert!(!failed, "{text}");
    assert!(
        matches!(answer.outcome, command_surface::Outcome::Empty(_)),
        "{answer:?}"
    );
    let (text, _, failed) = invoke(
        archive,
        ToolAccess::Write,
        json!({"arguments":{"selection":"sessions where origin:claude-code","steps":[{"verb":"save","name":"mine"}]}}),
    );
    assert!(!failed, "{text}");
    let (text, answer, failed) = invoke(
        archive,
        ToolAccess::Read,
        json!({"arguments":{"selection":"mine"}}),
    );
    assert!(!failed, "{text}");
    assert_eq!(answer.value().unwrap()["reply"]["count"], 1, "{text}");
}

#[test]
fn preview_refusal_is_advice_without_an_execution_error() {
    let daemon = test_daemon::start("preview a read");
    let (text, answer, failed) = invoke(
        daemon.daemon.archive.paths(),
        ToolAccess::Read,
        json!({"arguments":{"selection":"session:claude-code:s1","dry_run":true,
            "steps":[{"verb":"read","show":["unknown-kind"]}]}}),
    );
    assert!(!failed, "{text}");
    let value = crate::test_answers::ok(answer);
    let outcome = &value["reply"]["steps"][0]["outcome"];
    assert_eq!(outcome["status"], "would_do");
    assert_eq!(outcome["refusal"]["kind"], "bad_request");
    assert_eq!(text.matches("unknown-kind").count(), 1, "{text}");
}

/// The refusal's next request as the call a model writes.
fn corrected_call(next: &command_surface::Next) -> String {
    assert_eq!(next.label, "corrected call");
    crate::commands::declarations()
        .follow_up(command_surface::Via::Mcp, &next.request)
        .unwrap()
}

#[test]
fn portable_mcp_image_attachment_returns_image_content() {
    let daemon = test_daemon::start("local attachment");
    let png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";
    let record = json!({"type":"user","uuid":"photo","sessionId":"pictures","timestamp":"2026-03-01T10:00:00Z","message":{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":png}}]}});
    std::fs::write(
        daemon.home.join(".claude/projects/-p/pictures.jsonl"),
        format!("{record}\n"),
    )
    .unwrap();
    daemon.wait_for(|status| status["store"]["messages"] == 2);
    let request = command_surface::RunnableRequest::new(
        "rows",
        json!({"selection":"attachment:claude-code:photo#0","steps":[{"verb":"read"}]}),
        "photo",
    );
    let reply = Peer::initialized(daemon.daemon.archive.paths()).request(json!({
        "jsonrpc":"2.0","id":1,"method":"tools/call",
        "params":crate::commands::declarations().mcp_call(&request).unwrap()
    }));
    assert!(
        reply["result"]["content"]
            .as_array()
            .unwrap()
            .iter()
            .any(|block| block["type"] == "image"
                && block["mimeType"] == "image/png"
                && block["data"] == png),
        "{reply}"
    );
}

#[test]
fn discovery_opens_an_exact_decision_while_machine_rows_stay_exact() {
    let d = test_daemon::start("a neutral prompt");
    let paths = d.daemon.archive.paths();
    let (text, _, failed) = invoke(
        paths,
        ToolAccess::Write,
        json!({"arguments":{
            "selection":"session:claude-code:s1",
            "steps":[{"verb":"note","as":"decision","text":"Use mangoarrival on Friday"}]
        }}),
    );
    assert!(!failed, "{text}");
    let (text, answer, failed) = invoke(
        paths,
        ToolAccess::Read,
        json!({"arguments":{"selection":"mangoarrival"}}),
    );
    assert!(!failed, "{text}");
    let hit = &answer.value().unwrap()["reply"]["authored"][0];
    let exact = hit["reference"].as_str().unwrap();
    assert!(
        text.contains("Friday") && text.contains(exact) && exact.contains('@'),
        "{text}"
    );
    let (opened, _, failed) = invoke(
        paths,
        ToolAccess::Read,
        json!({"arguments":{
            "selection":exact,"steps":[{"verb":"read"}]
        }}),
    );
    assert!(!failed && opened.contains("Friday"), "{opened}");
    for request in [
        json!({"format":"json","arguments":{"selection":"mangoarrival"}}),
        json!({"arguments":{"selection":"mangoarrival","page_size":1}}),
        json!({"arguments":{"selection":"mangoarrival","fields":["id"]}}),
    ] {
        let (_, exact, _) = invoke(paths, ToolAccess::Read, request);
        let value = exact.value().unwrap();
        assert_eq!(value["kind"], "listing");
        assert_eq!(value["reply"]["rows"], json!([]));
    }
}
