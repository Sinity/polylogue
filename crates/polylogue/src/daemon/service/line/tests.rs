mod annotation_edits;
mod compare;
mod discovery;
mod fields;
mod outside_tables;
mod paging;
mod query_words;
mod read_after_write;
mod saved_occurrences;
mod saved_queries;
mod saved_word;
mod sends;
mod short_references;

use crate::test_daemon::{self, Call, TestDaemon};
use serde_json::{Value, json};

/// A daemon holding two Claude Code sessions, `s1` and `s2`.
fn two_sessions() -> TestDaemon {
    test_daemon::start_with_sources_and_workers(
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
    )
}

fn line(d: &TestDaemon, id: &str, rows: Value) -> command_surface::Answer<Value> {
    Call::new("rows", rows).id(id).answer(&d.daemon)
}

#[track_caller]
fn steps(d: &TestDaemon, id: &str, rows: Value) -> Vec<Value> {
    let answer = crate::test_answers::line(line(d, id, rows));
    assert_eq!(answer["kind"], "steps", "{answer}");
    answer["reply"]["steps"].as_array().unwrap().clone()
}

#[track_caller]
fn refusal(answer: command_surface::Answer<Value>) -> command_surface::Failure {
    match answer.outcome {
        command_surface::Outcome::Error(error) => error,
        other => panic!("{other:?}"),
    }
}

#[track_caller]
fn count(d: &TestDaemon, query: &str) -> u64 {
    let answer = Call::new("rows", json!({ "selection": query })).answer(&d.daemon);
    let value = answer
        .value()
        .cloned()
        .unwrap_or_else(|| panic!("{answer:?}"));
    value["reply"]["count"].as_u64().unwrap()
}

#[test]
fn rows_listing_preserves_fields_and_pages() {
    let d = two_sessions();
    let explained = crate::test_answers::ok(line(
        &d,
        "explain-listing",
        json!({"selection":"sessions | sort by id", "fields":["id"], "page_size":1, "explain":true}),
    ));
    let program = &explained["reply"]["plan"]["explanation"]["program"];
    assert_eq!(program["page_size"], 1);
    assert_eq!(program["columns"].as_array().unwrap().len(), 1);
    assert_eq!(program["columns"][0]["name"], "id");
    let listed = crate::test_answers::ok(line(
        &d,
        "listing",
        json!({"selection":"sessions | sort by id", "fields":["id"], "page_size":1}),
    ));
    assert_eq!(listed["kind"], "listing");
    assert_eq!(listed["reply"]["rows"], json!([{"id":"claude-code:s1"}]));
    assert!(listed["reply"]["next"].is_string());
    let next = listed["reply"]["next"].as_str().unwrap();
    let second = Call::new(
        "rows",
        json!({"selection":"sessions | sort by id", "fields":["id"], "page_size":1}),
    )
    .id("listing-second")
    .cursor(Some(next))
    .answer(&d.daemon);
    let second = crate::test_answers::ok(second);
    assert_eq!(second["reply"]["rows"], json!([{"id":"claude-code:s2"}]));
    assert!(second["reply"]["next"].is_null(), "{second}");
}

#[test]
fn listing_navigation_retains_the_accepted_envelope_and_hit_positions() {
    let d = two_sessions();
    let mut original = command_surface::RunnableRequest::new(
        "rows",
        json!({
            "selection":"sessions where prompt | sort by id", "fields":["title"], "page_size":1
        }),
        "navigation",
    );
    original.deadline = command_surface::Deadline::None;
    original.budget_tokens = command_surface::TokenBudget::Unlimited;
    let answer = Call::from_request(&original).answer(&d.daemon);
    use crate::protocol::query::paging;
    let crate::protocol::line::LineAnswer::Listing(listing) =
        crate::cli::run_line::decoded(&answer).unwrap()
    else {
        panic!()
    };
    let labels: Vec<_> = answer
        .envelope
        .next
        .iter()
        .map(|n| n.label.as_str())
        .collect();
    assert_eq!(labels, [paging::NEXT, paging::EXPLAIN]);
    assert_eq!(answer.envelope.shown, Some(1));
    assert_eq!(
        answer.envelope.count,
        Some(command_surface::Count::exact(2))
    );
    let mut toggle = original.clone();
    toggle.arguments["why"] = json!(true);
    assert_eq!(
        paging::call(&answer.envelope.next, paging::EXPLAIN),
        Some(&toggle)
    );
    let next = paging::call(&answer.envelope.next, paging::NEXT).unwrap();
    original.cursor = listing.next().map(str::to_owned);
    assert_eq!(next, &original);
    let second = Call::from_request(next).answer(&d.daemon);
    let labels: Vec<_> = second
        .envelope
        .next
        .iter()
        .map(|n| n.label.as_str())
        .collect();
    assert_eq!(
        labels,
        [paging::PREVIOUS, paging::EXPLAIN_FROM_FIRST],
        "the page before the second is the first"
    );
    let back = paging::call(&second.envelope.next, paging::PREVIOUS).unwrap();
    let first = crate::test_answers::ok(Call::from_request(back).answer(&d.daemon));
    assert_eq!(
        first["reply"]["references"],
        json!(["session:claude-code:s1"])
    );
}

#[test]
fn malformed_line_shapes_are_refused_before_anything_resolves() {
    let d = two_sessions();
    for (rows, message) in [
        (json!({"selection":" "}), "selection must not be empty"),
        (
            json!({"selection":"sessions","references":["session:claude-code:s1"]}),
            "a line takes a selection or references, not both",
        ),
        (json!({}), "a listing needs a selection"),
        (
            json!({"steps":[{"verb":"read"}]}),
            "read needs rows: name a selection; on a terminal the command line opens the picker",
        ),
        (
            json!({"steps":[{"verb":"tag","name":"x"}]}),
            "tag needs rows first: name a selection",
        ),
    ] {
        let refused = refusal(line(&d, "shape", rows.clone()));
        assert_eq!(refused.code.as_deref(), Some("bad_request"), "{rows}");
        assert_eq!(refused.message, message, "{rows}");
    }
}

#[test]
fn selection_resolved_once_across_steps() {
    let d = test_daemon::start("a prompt about the clock");
    let steps = steps(
        &d,
        "seen",
        json!({
            "selection": "sessions where NOT tag:seen",
            "steps": [{"verb": "tag", "name": "seen"}, {"verb": "read", "view": "dialogue"}],
        }),
    );
    assert_eq!(
        steps[0]["outcome"]["reply"]["reply"]["targets"], 1,
        "{steps:?}"
    );
    let page: polylogue_model::read::ReadPage =
        serde_json::from_value(steps[1]["outcome"]["reply"]["reply"].clone()).unwrap();
    assert!(
        page.document.items.iter().any(|item| matches!(
            &item.kind,
            polylogue_model::read::ItemKind::Text { text } if text.contains("a prompt about the clock")
        )),
        "{page:?}"
    );
}

#[test]
fn accepted_ranked_save_replays_without_calling_a_new_provider() {
    const TEXT: &str = "A parser prompt";
    const QUERY: &str = "messages where similar:parser";
    let d = test_daemon::start(TEXT);
    let first_provider = d.local_embeddings();
    let save = json!({"selection": QUERY, "steps": [{"verb":"save","name":"ranked-example"}]});
    let first = steps(&d, "ranked-save", save.clone());
    assert_eq!(first[0]["outcome"]["status"], "done", "{first:?}");
    assert_eq!(
        first[0]["outcome"]["reply"]["reply"]["saved_rows"]["rows"],
        1
    );
    first_provider.join().unwrap();

    let unavailable = test_daemon::embeddings::SyntheticProvider::answering(|_| 503);
    d.set("embed.endpoint", &unavailable.origin);
    d.set("embed.model", "replacement-model");
    {
        let reader = d.daemon.reads.reader().unwrap();
        reader
            .vectors_writer()
            .unwrap()
            .put(
                "local/replacement-model/2/document/unit",
                &[polylogue_store::vectors::Vector {
                    text_hash: polylogue_model::BlobHash::of(TEXT.as_bytes()).0.to_vec(),
                    chunk: 0,
                    values: vec![1.0, 0.0],
                }],
                &polylogue_model::WallClock::new(jiff::Timestamp::now),
            )
            .unwrap();
    }
    let replay = steps(&d, "ranked-save", save);
    assert_eq!(replay[0]["outcome"]["status"], "done", "{replay:?}");
    assert_eq!(replay[0]["outcome"]["reply"]["reply"]["repeat"], true);
    assert_eq!(
        replay[0]["outcome"]["reply"]["reply"]["saved_rows"],
        first[0]["outcome"]["reply"]["reply"]["saved_rows"]
    );
    assert_eq!(replay[0]["outcome"]["undo"], first[0]["outcome"]["undo"]);
    assert!(unavailable.requests().is_empty());

    let _ = line(
        &d,
        "fresh-ranked-wait",
        json!({"selection": QUERY, "wait": "50ms"}),
    );
    assert!(
        unavailable
            .requests()
            .iter()
            .any(|request| request["input"] == json!(["parser"])),
        "a fresh ranking reaches the replacement provider"
    );
}

#[test]
fn failing_step_stops_line_and_prints_undo() {
    let d = test_daemon::start("first prompt");
    let answer = line(
        &d,
        "line",
        json!({
            "selection": "session:claude-code:s1",
            "steps": [
                {"verb": "note", "text": "flaky because the clock is real"},
                {"verb": "edit", "text": "steady"},
                {"verb": "read"},
            ],
        }),
    );
    // The line ends in the failure and still carries what completed.
    assert!(
        matches!(answer.outcome, command_surface::Outcome::ErrorAfter { .. }),
        "{answer:?}"
    );
    assert_eq!(
        answer.failure().map(|failure| failure.kind),
        Some(command_surface::FailureKind::BadRequest)
    );
    let value = answer.value().unwrap().clone();
    let steps = value["reply"]["steps"].as_array().unwrap().clone();
    let statuses: Vec<&Value> = steps
        .iter()
        .map(|step| &step["outcome"]["status"])
        .collect();
    assert_eq!(statuses, ["done", "failed", "not_run"]);
    assert_eq!(
        steps[0]["outcome"]["undo"][0]["arguments"]["selection"],
        json!("annotation:line-1@line-1")
    );
    assert_eq!(steps[0]["outcome"]["undo"][0]["request_id"], "line-1-undo");
    assert_eq!(steps[1]["outcome"]["error"]["kind"], "bad_request");
    assert_eq!(steps[1]["request_id"], "line-2");
}

#[test]
fn query_selection_write_needs_all() {
    let d = two_sessions();
    let tag = |all: bool| json!({"selection": "sessions", "steps": [{"verb": "tag", "name": "later"}], "all": all});
    let refused = refusal(line(&d, "without", tag(false)));
    assert_eq!(refused.code.as_deref(), Some("needs_all"));
    assert_eq!(
        refused.message,
        "2 sessions of \"sessions\" match. Choose one reference below as your selection. To act on every match, use all (`all: true`, `--all` on the command line)"
    );
    assert_eq!(refused.candidates().len(), 2);
    // The refusal carries the same line with `all` set, ready to run.
    let Some(command_surface::Suggestion::Request(retry)) = refused.suggestion() else {
        panic!("{refused:?}");
    };
    assert_eq!(retry.arguments, tag(true));
    assert_eq!(count(&d, "sessions where tag:later"), 0);
    let answer = crate::test_answers::ok(Call::from_request(retry).answer(&d.daemon));
    assert_eq!(
        answer["reply"]["steps"][0]["outcome"]["reply"]["reply"]["targets"],
        2
    );
    assert_eq!(count(&d, "sessions where tag:later"), 2);
}

#[test]
fn edit_without_text_gives_the_lines_that_edit_by_hand() {
    let d = two_sessions();
    let steps = steps(
        &d,
        "edit-without-text",
        json!({"selection": "annotation:some-note", "steps": [{"verb": "edit"}]}),
    );
    assert_eq!(steps[0]["outcome"]["status"], "failed");
    let refused = &steps[0]["outcome"]["error"];
    assert_eq!(refused["code"], "bad_request");
    assert_eq!(
        refused["message"],
        "edit needs its new text; with no text a terminal opens your editor. Without one, write the text out with `polylogue annotation:some-note read --to FILE.md`, change the file, and check it in with `polylogue import FILE.md`"
    );
}

/// docs/agent-context.md: three or more sessions named together inject an
/// index, one line per session, never a takeover of each.
#[test]
fn three_named_sessions_brief_as_one_index() {
    let d = test_daemon::start_with_sources_and_workers(
        "first prompt",
        &|home| {
            for (message, session) in [("u2", "s2"), ("u3", "s3")] {
                std::fs::write(
                    home.join(format!(".claude/projects/-p/{session}.jsonl")),
                    polylogue_testkit::claude_user(message, session, "another prompt"),
                )
                .unwrap();
            }
        },
        2,
        2,
    );
    let steps = steps(
        &d,
        "index",
        json!({
            "references": ["session:claude-code:s1", "session:claude-code:s2", "session:claude-code:s3"],
            "steps": [{"verb": "brief"}],
        }),
    );
    let text = steps[0]["outcome"]["reply"]["reply"]["prepared"]["text"]
        .as_str()
        .unwrap();
    assert!(
        text.starts_with("[polylogue session index: refs in entry map]"),
        "{text}"
    );
    assert!(
        text.contains("index of 3 sessions named together"),
        "{text}"
    );
    for session in ["s1", "s2", "s3"] {
        assert_eq!(
            text.matches(&format!("  session:claude-code:{session}  "))
                .count(),
            1,
            "{session}: {text}"
        );
    }
    assert!(!text.contains("takeover"), "{text}");
    assert!(
        text.trim_end()
            .ends_with("`polylogue REF brief` for any of these."),
        "{text}"
    );
}

#[test]
fn named_references_need_no_all() {
    let d = two_sessions();
    let steps = steps(
        &d,
        "named",
        json!({
            "references": ["session:claude-code:s1", "session:claude-code:s2"],
            "steps": [{"verb": "tag", "name": "later"}],
        }),
    );
    assert_eq!(steps[0]["outcome"]["reply"]["reply"]["targets"], 2);
    assert_eq!(count(&d, "sessions where tag:later"), 2);
}

#[test]
fn dry_run_line_writes_nothing() {
    let d = test_daemon::start("first prompt");
    let steps = steps(
        &d,
        "dry",
        json!({
            "selection": "session:claude-code:s1",
            "steps": [{"verb": "note", "text": "flaky"}],
            "dry_run": true,
        }),
    );
    assert_eq!(steps[0]["outcome"]["status"], "would_do");
    assert_eq!(
        steps[0]["outcome"]["would"],
        "would write a note about each of session:claude-code:s1"
    );
    assert_eq!(count(&d, "annotations where kind:note"), 0);
}

#[test]
fn dry_run_tag_names_the_tag_and_writes_nothing() {
    let d = test_daemon::start("first prompt");
    let steps = steps(
        &d,
        "dry-tag",
        json!({
            "selection": "session:claude-code:s1",
            "steps": [{"verb": "tag", "name": "later"}],
            "dry_run": true,
        }),
    );
    assert_eq!(steps[0]["outcome"]["status"], "would_do");
    assert_eq!(
        steps[0]["outcome"]["would"],
        "would tag session:claude-code:s1 later"
    );
    assert_eq!(count(&d, "sessions where tag:later"), 0);
}

#[test]
fn grouped_selection_refuses_write_before_running() {
    let d = test_daemon::start("first prompt");
    let refused = refusal(line(
        &d,
        "grouped",
        json!({
            "selection": "sessions | group by repo",
            "steps": [{"verb": "note", "text": "first"}, {"verb": "tag", "name": "later"}],
        }),
    ));
    assert_eq!(
        refused.message,
        "note needs archive rows; the selection is grouped or measured"
    );
}

#[test]
fn follow_must_be_last() {
    let d = test_daemon::start("first prompt");
    let refused = refusal(line(
        &d,
        "follow",
        json!({
            "selection": "session:claude-code:s1",
            "steps": [{"verb": "read", "follow": true}, {"verb": "tag", "name": "later"}],
        }),
    ));
    assert_eq!(refused.message, "read --follow must be the last step");
    assert_eq!(count(&d, "sessions where tag:later"), 0);
}

#[test]
fn retried_line_writes_once() {
    let d = test_daemon::start("first prompt");
    let rows = json!({
        "selection": "session:claude-code:s1",
        "steps": [{"verb": "note", "text": "flaky because the clock is real"}],
    });
    let first = steps(&d, "again", rows.clone());
    let second = steps(&d, "again", rows);
    assert_eq!(first[0]["outcome"]["reply"]["reply"]["repeat"], false);
    assert_eq!(second[0]["outcome"]["reply"]["reply"]["repeat"], true);
    assert_eq!(count(&d, "annotations where kind:note"), 1);
}

#[test]
fn daemon_refuses_row_numbers() {
    let d = test_daemon::start("first prompt");
    for selection in ["@1", "@1.2", "@2-5", "@1,4", "@all"] {
        let failure = refusal(line(&d, "row", json!({"selection": selection})));
        assert_eq!(failure.code.as_deref(), Some("row_numbers_off_terminal"));
        assert_eq!(
            failure.message,
            "row numbers are resolved by the command line; use the references printed above"
        );
    }
    let failure = refusal(line(
        &d,
        "references",
        json!({"references": ["@1"], "steps": [{"verb": "read"}]}),
    ));
    assert_eq!(failure.code.as_deref(), Some("row_numbers_off_terminal"));
}

#[test]
fn answer_reference_refused_with_run_line() {
    let d = test_daemon::start("first prompt");
    let answer = line(
        &d,
        "answer-reference",
        json!({"selection": "answer:sample:run"}),
    );
    let failure = refusal(answer.clone());
    assert_eq!(failure.kind, command_surface::FailureKind::BadRequest);
    assert_eq!(
        failure.message,
        "answer references are query runs; use polylogue run:sample:run read"
    );
    let next = &answer.envelope.next[0].request;
    assert_eq!(next.operation, "rows");
    assert_eq!(
        next.arguments,
        json!({"selection": "run:sample:run", "steps": [{"verb": "read", "view": "transcript"}]})
    );
    assert_eq!(
        failure.suggestion(),
        Some(&command_surface::Suggestion::Request(next.clone()))
    );
}

#[test]
fn mcp_follow_refused_with_read_call() {
    let d = test_daemon::start("first prompt");
    let rows = json!({"selection": "session:claude-code:s1", "steps": [{"verb": "read", "follow": true, "view": "dialogue"}]});
    let answer = Call::new("rows", rows)
        .channel(command_surface::Via::Mcp)
        .answer(&d.daemon);
    assert_eq!(
        refusal(answer.clone()).message,
        "a model cannot hold a stream; read again to continue"
    );
    let next = &answer.envelope.next[0].request;
    assert_eq!(next.operation, "rows");
    assert_eq!(
        next.arguments,
        json!({"selection": "session:claude-code:s1", "steps": [{"verb": "read", "view": "dialogue"}]})
    );
    let read = crate::test_answers::ok(
        Call::from_request(next)
            .channel(command_surface::Via::Mcp)
            .answer(&d.daemon),
    );
    assert_eq!(read["reply"]["steps"][0]["outcome"]["status"], "done");
}

#[test]
fn listing_wait_returns_when_rows_match() {
    let d = test_daemon::start("first prompt");
    std::thread::scope(|scope| {
        let waiting = scope.spawn(|| {
            line(
                &d,
                "wait",
                json!({"selection": "sessions where tag:ready", "wait": "1m"}),
            )
        });
        // The listing is waiting, or about to: either way the tag below is
        // the change it answers with.
        while d.daemon.requests.running() == 0 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let tagged = steps(
            &d,
            "ready",
            json!({"selection": "session:claude-code:s1", "steps": [{"verb": "tag", "name": "ready"}]}),
        );
        assert_eq!(tagged[0]["outcome"]["status"], "done");
        let answer = crate::test_answers::ok(waiting.join().unwrap());
        assert_eq!(answer["reply"]["rows"].as_array().unwrap().len(), 1);
        assert_eq!(answer["reply"]["rows"][0]["id"], "claude-code:s1");
    });
}

/// A waiting listing on an ID no session has yet keeps waiting, and returns
/// the session once it is imported (docs/query.md, References).
#[test]
fn a_waiting_listing_on_an_absent_id_returns_when_the_session_appears() {
    let d = test_daemon::start("first prompt");
    std::thread::scope(|scope| {
        let waiting = scope.spawn(|| {
            // Under the request's default deadline, which bounds a listing
            // without a wait and must not cut this one short.
            Call::new(
                "rows",
                json!({"selection": "sessions where id:claude-code:s2", "wait": "1m"}),
            )
            .id("wait-for-s2")
            .answer(&d.daemon)
        });
        // The listing is waiting, or about to: either way the import below
        // is the change it answers with.
        while d.daemon.requests.running() == 0 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        std::fs::write(
            d.home.join(".claude/projects/-p/s2.jsonl"),
            polylogue_testkit::claude_user("u2", "s2", "second prompt"),
        )
        .unwrap();
        // The new session's derivation may still be running: the listing
        // then answers degraded, with the row.
        let answer = waiting.join().unwrap();
        let listing = answer
            .value()
            .unwrap_or_else(|| panic!("{answer:?}"))
            .clone();
        assert_eq!(
            listing["reply"]["rows"].as_array().unwrap().len(),
            1,
            "{listing}"
        );
        assert_eq!(listing["reply"]["rows"][0]["id"], "claude-code:s2");
        assert_eq!(listing["reply"]["count"], 1);
    });
}

/// docs/interfaces.md, `--wait D`: a listing with no rows on an up-to-date
/// index waits past the listing's default deadline (2 s) instead of being
/// cut by it, and then answers empty with the same line as its next line.
#[test]
fn a_waiting_listing_with_no_rows_outlasts_the_default_deadline_and_answers_empty() {
    let d = test_daemon::start("first prompt");
    let answer = Call::new(
        "rows",
        json!({"selection": "sessions where tag:never", "wait": "3s"}),
    )
    .answer(&d.daemon);
    assert_eq!(answer.exit_code(), 1, "{answer:?}");
    assert_eq!(
        answer.envelope.next[0].request.arguments,
        json!({"selection": "sessions where tag:never", "wait": "3s"})
    );
    crate::test_answers::empty(answer);
}

/// A reference selection that names no session is `not_found`; only a
/// query's condition on an absent ID answers empty.
#[test]
fn a_reference_that_names_nothing_answers_not_found() {
    let d = test_daemon::start("first prompt");
    let read = steps(
        &d,
        "absent-reference",
        json!({"selection": "session:claude-code:absent", "steps": [{"verb": "read"}]}),
    );
    assert_eq!(read[0]["outcome"]["status"], "failed", "{read:?}");
    assert_eq!(read[0]["outcome"]["error"]["kind"], "not_found", "{read:?}");
    assert_eq!(read[0]["outcome"]["error"]["code"], "not_found", "{read:?}");
}

#[test]
fn a_conversation_url_with_an_escaped_id_reads_one_exact_reference() {
    let d = test_daemon::start("first prompt");
    let read = steps(
        &d,
        "absent-provider-session",
        json!({"selection": "https://claude.ai/chat/a%2Fb", "steps": [{"verb": "read"}]}),
    );
    assert_eq!(read[0]["outcome"]["error"]["code"], "not_found", "{read:?}");
}

#[test]
fn listing_wait_caps_long_mcp_requests() {
    use std::time::Duration;

    assert_eq!(
        super::listing_wait("1h", polylogue_model::authorship::Channel::Mcp).unwrap(),
        Duration::from_secs(50)
    );
    assert_eq!(
        super::listing_wait("25ms", polylogue_model::authorship::Channel::Mcp).unwrap(),
        Duration::from_millis(25)
    );
    assert_eq!(
        super::listing_wait("1h", polylogue_model::authorship::Channel::Cli).unwrap(),
        Duration::from_secs(3600)
    );
}

#[test]
fn mcp_wait_returns_empty_with_same_call() {
    let d = test_daemon::start("first prompt");
    let request = command_surface::RunnableRequest {
        operation: "rows".into(),
        arguments: json!({"selection": "sessions where tag:later", "wait": "25ms", "fields": [], "all": false}),
        request_id: "wait-retry".into(),
        deadline: command_surface::Deadline::None,
        budget_tokens: Default::default(),
        cursor: None,
        fresh: false,
        format: Default::default(),
    };
    let answer = Call::from_request(&request)
        .channel(command_surface::Via::Mcp)
        .answer(&d.daemon);
    assert!(
        matches!(answer.outcome, command_surface::Outcome::Empty(_)),
        "{answer:?}"
    );
    assert_eq!(answer.envelope.next.len(), 1);
    assert_eq!(answer.envelope.next[0].request, request);
}

#[test]
fn listing_wait_answers_before_request_deadline() {
    let d = test_daemon::start("first prompt");
    let answer = Call::new(
        "rows",
        json!({"selection": "sessions where tag:later", "wait": "1h"}),
    )
    .within(&polylogue_store::read::limit::ReadLimit::new(
        std::time::Duration::from_secs(5),
        Default::default(),
    ))
    .answer(&d.daemon);
    let empty = crate::test_answers::empty(answer.clone());
    assert_eq!(empty["reply"]["rows"], json!([]));
    assert_eq!(answer.envelope.next.len(), 1);
    assert_eq!(
        answer.envelope.next[0].request.arguments,
        json!({"selection": "sessions where tag:later", "wait": "1h"})
    );
}

fn socket_events(d: &TestDaemon, id: &str, arguments: Value) -> Vec<(String, Value)> {
    let request = command_surface::RunnableRequest::new("rows", arguments, id);
    let mut events = Vec::new();
    let answer = crate::client::call_streaming(
        &d.daemon.address(),
        &request,
        Some(std::time::Duration::from_secs(10)),
        |frame| {
            events.push((frame.event, serde_json::from_str(&frame.data).unwrap()));
            Ok(false)
        },
    )
    .unwrap_or_else(|error| {
        let frames: Vec<_> = events.iter().map(|(name, _)| name.as_str()).collect();
        panic!("socket line {id:?} after {frames:?}: {error}")
    })
    .expect("the line answers");
    events.push(("answer".into(), serde_json::to_value(answer).unwrap()));
    events
}

/// Through the socket, a line whose step failed answers `error` with the
/// failure and the reports of the steps that completed before it.
#[test]
fn a_failed_step_answers_error_with_the_completed_reports_over_the_socket() {
    let d = test_daemon::start("socket failure prompt");
    let events = socket_events(
        &d,
        "failed-after",
        json!({
            "selection": "session:claude-code:s1",
            "steps": [
                {"verb": "note", "text": "kept before the failure"},
                {"verb": "edit", "text": "refused"},
            ],
        }),
    );
    let (name, answer) = events.last().unwrap();
    assert_eq!(name, "answer");
    assert_eq!(answer["outcome"], "error", "{answer}");
    assert_eq!(answer["error"]["kind"], "bad_request", "{answer}");
    let statuses: Vec<&Value> = answer["value"]["reply"]["steps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|step| &step["outcome"]["status"])
        .collect();
    assert_eq!(statuses, ["done", "failed"], "{answer}");
    let typed: command_surface::Answer<Value> = serde_json::from_value(answer.clone()).unwrap();
    assert_eq!(
        typed.exit_code(),
        command_surface::FailureKind::BadRequest.exit_code()
    );
}

#[test]
fn socket_chain_streams_each_read_at_its_step_and_retries_writes_once() {
    let d = test_daemon::start("ordered stream prompt");
    let arguments = json!({
        "selection": "sessions where NOT tag:done",
        "steps": [
            {"verb":"tag", "name":"done"},
            {"verb":"read", "view":"transcript", "delivery":"stream"},
            {"verb":"note", "text":"after-note"},
            {"verb":"read", "view":"transcript", "delivery":"stream"}
        ]
    });
    for retry in [false, true] {
        let events = socket_events(&d, "ordered", arguments.clone());
        let names: Vec<_> = events.iter().map(|(event, _)| event.as_str()).collect();
        assert_eq!(
            names.iter().filter(|event| **event == "begin").count(),
            2,
            "{events:?}"
        );
        assert_eq!(
            names.iter().filter(|event| **event == "complete").count(),
            2
        );
        assert_eq!(names.last(), Some(&"answer"));
        let reports: Vec<_> = events
            .iter()
            .filter(|(name, _)| name == "steps" || name == "answer")
            .flat_map(|(_, answer)| answer["value"]["reply"]["steps"].as_array().unwrap().iter())
            .collect();
        assert_eq!(
            reports
                .iter()
                .map(|report| report["verb"].as_str().unwrap())
                .collect::<Vec<_>>(),
            ["tag", "read", "note", "read"]
        );
        for index in [0, 2] {
            assert_eq!(reports[index]["outcome"]["reply"]["reply"]["repeat"], retry);
        }
        let completions: Vec<_> = events
            .iter()
            .filter(|(event, _)| event == "complete")
            .map(|(_, value)| value)
            .collect();
        for (report, complete) in [reports[1], reports[3]].into_iter().zip(completions) {
            assert_eq!(report["outcome"]["reply"]["kind"], "streamed");
            assert_eq!(&report["outcome"]["reply"]["reply"], complete);
        }
        let mut reads = vec![String::new(), String::new()];
        let mut index = 0;
        for (name, value) in &events {
            if name == "record" {
                reads[index].push_str(&value.to_string());
            }
            if name == "complete" {
                index += 1;
            }
        }
        assert!(
            reads
                .iter()
                .all(|read| read.contains("ordered stream prompt")),
            "{reads:?}"
        );
        assert!(
            reads.iter().all(|read| read.contains("\"key\":\"done\"")),
            "{reads:?}"
        );
        if !retry {
            assert!(!reads[0].contains("after-note"), "{reads:?}");
            assert!(reads[1].contains("after-note"), "{reads:?}");
        }
        assert_eq!(count(&d, "annotations where kind:tag OR kind:note"), 2);
    }
    let changed = json!({"selection":"sessions", "steps":[{"verb":"note", "text":"another"}]});
    assert_eq!(
        refusal(line(&d, "ordered", changed)).kind,
        command_surface::FailureKind::Conflict
    );
}

#[test]
fn stream_prefix_failure_keeps_undo_and_does_not_start_a_read() {
    let d = test_daemon::start("prefix failure prompt");
    for retry in [false, true] {
        let events = socket_events(
            &d,
            "prefix",
            json!({
                "references":["session:claude-code:s1"],
                "steps":[{"verb":"note","text":"kept-note"},{"verb":"edit","text":"cannot-edit-session"},
                    {"verb":"read","delivery":"stream"}]
            }),
        );
        assert!(
            events
                .iter()
                .all(|(name, _)| name == "steps" || name == "answer"),
            "{events:?}"
        );
        let reports: Vec<_> = events
            .iter()
            .flat_map(|(_, answer)| answer["value"]["reply"]["steps"].as_array().unwrap().iter())
            .collect();
        assert_eq!(
            reports
                .iter()
                .map(|step| step["outcome"]["status"].as_str().unwrap())
                .collect::<Vec<_>>(),
            ["done", "failed", "not_run"]
        );
        assert_eq!(
            reports[0]["outcome"]["undo"][0]["arguments"]["selection"],
            json!("annotation:prefix-1@prefix-1")
        );
        assert_eq!(
            reports[0]["outcome"]["undo"][0]["request_id"],
            "prefix-1-undo"
        );
        assert_eq!(reports[0]["outcome"]["reply"]["reply"]["repeat"], retry);
        assert_eq!(count(&d, "annotations where kind:note"), 1);
    }
}

#[test]
fn empty_fixed_selection_streams_no_records_and_keeps_empty_outcome() {
    let d = test_daemon::start("not selected");
    let events = socket_events(
        &d,
        "empty",
        json!({
            "selection":"sessions where 0 = 1", "steps":[
                {"verb":"tag","name":"no-target"}, {"verb":"read","delivery":"stream"}]
        }),
    );
    assert!(
        events.iter().all(|(name, _)| name != "record"),
        "{events:?}"
    );
    assert_eq!(events.last().unwrap().1["outcome"], "empty", "{events:?}");
    assert_eq!(count(&d, "annotations"), 0);
}

#[test]
fn fixed_empty_read_and_save_keep_the_accepted_question_after_name_withdrawal() {
    let d = test_daemon::start("not part of the accepted population");
    steps(
        &d,
        "define-empty",
        json!({"selection":"sessions where 0 = 1","steps":[{"verb":"save","name":"empty-scope"}]}),
    );
    let arguments = json!({"selection":"query:empty-scope","steps":[
        {"verb":"tag","name":"no-target"},
        {"verb":"read"},
        {"verb":"save","name":"kept-empty"},
    ]});
    let first = steps(&d, "accepted-empty", arguments.clone());
    let kept = saved_result(&d, &first[2]);
    assert_eq!(kept["rows"], json!([]));
    let first_read = &first[1]["outcome"]["reply"]["reply"];
    assert_eq!(first_read["snapshot"]["selection"]["kind"], "empty");
    let original_revision = &first_read["document"]["header"]["kind"]["selected_revision"];
    assert!(
        original_revision
            .as_str()
            .unwrap()
            .starts_with("annotation:")
    );
    steps(
        &d,
        "withdraw-empty",
        json!({"selection":"annotations where kind:saved_query key:empty-scope","steps":[{"verb":"withdraw"}]}),
    );
    let repeated = steps(&d, "accepted-empty", arguments);
    let read = &repeated[1]["outcome"]["reply"]["reply"];
    assert_eq!(
        read["snapshot"]["selection"],
        first_read["snapshot"]["selection"]
    );
    assert_eq!(
        read["document"]["header"]["kind"]["selected_revision"],
        *original_revision
    );
    assert_eq!(saved_result(&d, &repeated[2])["rows"], json!([]));
    assert_eq!(
        repeated[2]["outcome"]["reply"]["reply"]["saved_rows"]["result"],
        first[2]["outcome"]["reply"]["reply"]["saved_rows"]["result"]
    );
}

#[test]
fn streamed_read_keeps_the_fixed_query_order() {
    let d = two_sessions();
    let events = socket_events(
        &d,
        "ordered-population",
        json!({
            "selection":"sessions | sort by id desc", "all":true,
            "steps":[{"verb":"tag","name":"ordered"},{"verb":"read","delivery":"stream","view":"transcript"}]
        }),
    );
    let sessions: Vec<String> = events
        .iter()
        .filter(|(event, _)| event == "record")
        .filter_map(|(_, value)| {
            let record: polylogue_model::read::ReadRecord =
                serde_json::from_value(value.clone()).unwrap();
            match record.record() {
                Some(polylogue_model::bundle::Record::Session(session)) => {
                    Some(session.reference.clone())
                }
                _ => None,
            }
        })
        .collect();
    assert_eq!(
        sessions,
        ["session:claude-code:s2", "session:claude-code:s1"]
    );
}

#[test]
fn streamed_read_keeps_message_grain_in_a_fixed_reference_population() {
    let d = two_sessions();
    let events = socket_events(
        &d,
        "message-population",
        json!({
            "references":["message:claude-code:u2","message:claude-code:u1","message:claude-code:u2"],
            "all":true,
            "steps":[{"verb":"read","delivery":"stream","view":"transcript"}]
        }),
    );
    let snapshot = &events.iter().find(|(event, _)| event == "begin").unwrap().1["snapshot"];
    assert_eq!(snapshot["selection"]["kind"], "fixed");
    assert_eq!(
        snapshot["selection"]["references"],
        json!([
            "message:claude-code:u2",
            "message:claude-code:u1",
            "message:claude-code:u2"
        ])
    );
    assert!(snapshot.get("execution").is_none());
    let mut messages = Vec::new();
    for (_, value) in events.iter().filter(|(event, _)| event == "record") {
        let record: polylogue_model::read::ReadRecord =
            serde_json::from_value(value.clone()).unwrap();
        match record.record() {
            Some(polylogue_model::bundle::Record::Session(_)) => {
                panic!("message selection became session grain")
            }
            Some(polylogue_model::bundle::Record::Message(message)) => {
                messages.push(message.reference.clone())
            }
            _ => {}
        }
    }
    assert_eq!(
        messages,
        [
            "message:claude-code:u2",
            "message:claude-code:u1",
            "message:claude-code:u2"
        ]
    );
}

#[test]
fn session_notes_are_visible_in_pages_and_hide_or_withdraw_removes_them() {
    use polylogue_model::read::{Card, ItemKind, ReadPage};
    let daemon = test_daemon::start("session note visibility");
    let written = steps(
        &daemon,
        "page-note",
        json!({"selection":"session:claude-code:s1",
        "steps":[{"verb":"note","text":"current session note"},{"verb":"read"}]}),
    );
    let page: ReadPage =
        serde_json::from_value(written[1]["outcome"]["reply"]["reply"].clone()).unwrap();
    let notes = |page: &ReadPage| {
        page.document
            .items
            .iter()
            .flat_map(|item| match &item.kind {
                ItemKind::Card { card } => match card.as_ref() {
                    Card::Session { annotations, .. } => annotations.clone(),
                    _ => vec![],
                },
                _ => vec![],
            })
            .collect::<Vec<_>>()
    };
    let shown = notes(&page);
    assert_eq!(shown.len(), 1);
    assert_eq!(shown[0].value, json!("current session note"));
    let hidden = steps(
        &daemon,
        "hide-note",
        json!({"selection":"session:claude-code:s1",
        "steps":[{"verb":"read","hide":["annotations"]}]}),
    );
    let hidden: ReadPage =
        serde_json::from_value(hidden[0]["outcome"]["reply"]["reply"].clone()).unwrap();
    assert!(notes(&hidden).is_empty());
    let withdrawn = steps(
        &daemon,
        "withdraw-note",
        json!({"selection":"annotation:page-note-1",
        "steps":[{"verb":"withdraw"}]}),
    );
    assert_eq!(withdrawn[0]["outcome"]["status"], "done");
    let read = steps(
        &daemon,
        "read-after-withdraw",
        json!({"selection":"session:claude-code:s1",
        "steps":[{"verb":"read"}]}),
    );
    let read: ReadPage =
        serde_json::from_value(read[0]["outcome"]["reply"]["reply"].clone()).unwrap();
    assert!(notes(&read).is_empty());
}

#[test]
fn line_deadline_still_applies_after_resolution_journal_handoff() {
    use polylogue_store::read::limit::ReadLimit;
    use std::time::Instant;
    let d = test_daemon::start("whole line deadline");
    let pause = polylogue_store::fault::pause("write.user_owned", "line-deadline");
    let limit = ReadLimit::without_deadline(Default::default());
    let request = Call::new(
        "rows",
        json!({
            "selection":"session:claude-code:s1", "steps":[
                {"verb":"note","text":"must not be written after the deadline"},
                {"verb":"read"}
            ]
        }),
    )
    .id("line-deadline");
    let (answer, taken) = std::thread::scope(|scope| {
        let worker = scope.spawn(|| request.within(&limit).answer(&d.daemon));
        let taken = pause.wait();
        if taken.is_ok() {
            // The writer owns the journal. Only the remaining line reads
            // and steps inherit the expired read deadline.
            limit.stop_by(Instant::now());
        }
        pause.release();
        (worker.join().unwrap(), taken)
    });
    assert!(
        taken.is_ok(),
        "writer did not take the line resolution journal: {answer:?}"
    );
    let answer = crate::test_answers::line(answer);
    let reports = answer["reply"]["steps"].as_array().unwrap();
    assert_eq!(reports[0]["outcome"]["status"], "failed");
    assert_eq!(reports[0]["outcome"]["error"]["kind"], "timeout");
    assert_eq!(reports[1]["outcome"]["status"], "not_run");
    let reader = d.daemon.reads.reader().unwrap();
    assert!(reader.user_request("line-deadline").unwrap().is_some());
    assert!(reader.user_request("line-deadline-1").unwrap().is_none());
    drop(reader);
    assert_eq!(count(&d, "annotations"), 0);
}

/// docs/interfaces.md, Exit codes: a session with figures that gets a line is
/// complete as of the read position, and a note says what is due.
#[test]
fn figures_due_for_a_new_line_leave_the_listing_ok_with_a_note() {
    use std::io::Write as _;
    let d = test_daemon::start("a session being written");
    d.wait_for(|_| true);
    let pause = d.daemon.writer().pause_summary_for_test();
    let grown = polylogue_testkit::claude_user("u-later", "s1", "a later line");
    std::fs::OpenOptions::new()
        .append(true)
        .open(d.home.join(".claude/projects/-p/s1.jsonl"))
        .unwrap()
        .write_all(grown.as_bytes())
        .unwrap();
    pause.wait().unwrap();
    // A reply counts the figures as due once the session has been quiet.
    let due = || {
        let reader = d.daemon.reads.reader().unwrap();
        let missing = reader.missing(&polylogue_engine::parser_contracts(), None);
        let kind = polylogue_model::missing::MissingKind::SessionDetails;
        missing.unwrap().iter().any(|item| item.kind == kind)
    };
    while !due() {
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    let listed = line(&d, "grown", json!({"selection":"sessions"}));
    let notes: Vec<_> = crate::protocol::notes(&listed).cloned().collect();
    crate::test_answers::ok(listed);
    assert!(
        notes
            .iter()
            .any(|note| note.contains("titles and message counts")),
        "{notes:?}"
    );
    pause.release();
}

#[test]
fn ordered_read_stream_preserves_degraded_read_outcome() {
    use polylogue_store::fault::{self, Action};

    let d = test_daemon::start("readable session beside an incomplete source");
    // Hold this one parse across both requests. A normal archive commit
    // wakes the parser even when the source never changes again.
    fault::arm("parse", "pending.jsonl", Action::Hold, 0, 1);
    let release = fault::ReleaseOnDrop;
    std::fs::write(
        d.home.join(".claude/projects/-p/pending.jsonl"),
        polylogue_testkit::claude_user("u-pending", "s-pending", "not parsed yet"),
    )
    .unwrap();
    fault::wait_held();
    let missing = d
        .daemon
        .reads
        .reader()
        .unwrap()
        .missing(&polylogue_engine::parser_contracts(), None)
        .unwrap();
    assert!(
        !missing.is_empty(),
        "a stored file not read yet degrades reads"
    );
    let finite = line(
        &d,
        "finite-degraded",
        json!({
            "selection":"session:claude-code:s1", "steps":[{"verb":"read"}]
        }),
    );
    let (_, notes) = crate::test_answers::degraded(finite);
    assert!(!notes.is_empty());
    let events = socket_events(
        &d,
        "stream-degraded",
        json!({
            "selection":"session:claude-code:s1", "steps":[
                {"verb":"read","delivery":"stream"},
                {"verb":"read","delivery":"stream"}
            ]
        }),
    );
    assert_eq!(
        events
            .iter()
            .filter(|(event, _)| event == "complete")
            .count(),
        2
    );
    let (event, final_answer) = events.last().unwrap();
    assert_eq!(event, "answer");
    let final_answer: command_surface::Answer<Value> =
        serde_json::from_value(final_answer.clone()).unwrap();
    let (_, streamed_notes) = crate::test_answers::degraded(final_answer);
    for note in notes {
        assert!(streamed_notes.contains(&note), "{streamed_notes:?}");
    }
    drop(release);
    d.wait_for(|status| status["caught_up"] == true);
    crate::test_answers::ok(line(
        &d,
        "finite-complete",
        json!({"selection":"session:claude-code:s-pending", "steps":[{"verb":"read"}]}),
    ));
    fault::clear();
}

fn listing_value(d: &TestDaemon, selection: &str) -> Value {
    let answer = line(
        d,
        &uuid::Uuid::now_v7().to_string(),
        json!({"selection":selection}),
    );
    let value = answer.value().unwrap_or_else(|| panic!("{answer:?}"));
    assert_eq!(value["kind"], "listing", "{value}");
    value["reply"].clone()
}

fn saved_result(d: &TestDaemon, report: &Value) -> Value {
    assert_eq!(report["outcome"]["status"], "done", "{report}");
    let result = report["outcome"]["reply"]["reply"]["saved_rows"]["result"]
        .as_str()
        .unwrap();
    listing_value(d, result)
}

#[test]
fn repeated_aggregate_evidence_can_be_saved_and_read() {
    let d = test_daemon::start("Aggregate evidence");
    let query = "sessions | agg sum(cost), avg(cost)";
    let displayed = listing_value(&d, query);
    let reports = steps(
        &d,
        "keep-aggregate-evidence",
        json!({"selection":query,"steps":[{"verb":"save"}]}),
    );
    let kept = saved_result(&d, &reports[0]);
    for name in ["unknown_cost", "partial_cost"] {
        assert_eq!(
            kept["columns"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|column| column["name"] == name)
                .count(),
            1,
            "{kept}"
        );
    }
    assert_eq!(kept["rows"], displayed["rows"]);
}

#[test]
fn empty_entity_population_stays_empty_across_two_saves_and_retry() {
    let mut d = test_daemon::start("fixed empty save population");
    let expected = listing_value(&d, "annotations");
    assert_eq!(expected["count"], 0);
    let request = json!({"selection":"annotations", "steps":[
        {"verb":"save","name":"first-empty"}, {"verb":"save","name":"second-empty"}
    ]});
    for restart in [false, true] {
        if restart {
            d.restart();
        }
        let reports = steps(&d, "fixed-empty-save", request.clone());
        for report in reports {
            let result = saved_result(&d, &report);
            for field in ["unit", "columns", "rows", "count"] {
                assert_eq!(result[field], expected[field], "{field}: {result}");
            }
        }
    }
    assert_eq!(count(&d, "annotations where kind:saved_query"), 2);
}

#[test]
fn keyed_save_hydrates_earlier_title_and_read_sees_earlier_annotations() {
    let d = test_daemon::start("original synthetic title");
    let reports = steps(
        &d,
        "keyed-current-save",
        json!({
            "selection":"sessions", "steps":[
                {"verb":"tag","name":"before-save"},
                {"verb":"note","as":"title","text":"Title from earlier step"},
                {"verb":"save","name":"current-entity"},
                {"verb":"read","show":["annotations"]}
            ]
        }),
    );
    let kept = saved_result(&d, &reports[2]);
    assert_eq!(
        kept["rows"][0]["title"], "Title from earlier step",
        "{kept}"
    );
    let read = reports[3]["outcome"]["reply"]["reply"].to_string();
    assert!(read.contains("before-save"), "{read}");
    assert!(read.contains("Title from earlier step"), "{read}");
}

#[test]
fn unkeyed_aggregate_is_unchanged_by_its_own_saves() {
    let d = test_daemon::start("aggregate save population");
    let query = "annotations | count";
    let expected = listing_value(&d, query);
    let reports = steps(
        &d,
        "aggregate-save",
        json!({"selection":query,"steps":[
            {"verb":"save","name":"first-count","denominator":"annotations"}, {"verb":"save","name":"second-count","denominator":"annotations"}
        ]}),
    );
    for report in reports {
        let kept = saved_result(&d, &report);
        assert_eq!(kept["rows"], expected["rows"], "{kept}");
        assert_eq!(kept["columns"], expected["columns"], "{kept}");
    }
    assert_eq!(count(&d, "annotations where kind:saved_query"), 2);
}

#[test]
fn projected_native_relation_is_fixed_while_a_later_read_is_current() {
    let d = test_daemon::start("original projected title");
    let query = "sessions | fields id, title";
    let expected = listing_value(&d, query);
    let reports = steps(
        &d,
        "projected-native-save",
        json!({"selection":query,"steps":[
            {"verb":"note","as":"title","text":"Current title after projection"},
            {"verb":"save","name":"fixed-projection"},
            {"verb":"read"}
        ]}),
    );
    let kept = saved_result(&d, &reports[1]);
    assert_eq!(kept["rows"], expected["rows"], "{kept}");
    assert!(
        reports[2]["outcome"]["reply"]["reply"]
            .to_string()
            .contains("Current title after projection"),
        "{:?}",
        reports[2]
    );
}

#[test]
fn saving_a_saved_kept_relation_retains_nested_output_schemas() {
    let mut d = test_daemon::start("Nested kept source title");
    let original = steps(
        &d,
        "kept-source",
        json!({"selection":"session:claude-code:s1","steps":[{"verb":"save"}]}),
    );
    let source = original[0]["outcome"]["reply"]["reply"]["saved_rows"]["result"]
        .as_str()
        .unwrap();
    let expected = saved_result(&d, &original[0]);
    let named = steps(
        &d,
        "name-kept-source",
        json!({"selection":source,"steps":[{"verb":"save","name":"kept-source"}]}),
    );
    assert_eq!(saved_result(&d, &named[0])["rows"], expected["rows"]);
    let request =
        json!({"selection":"query:kept-source","steps":[{"verb":"save","name":"nested-kept"}]});
    let nested = steps(&d, "nested-kept-source", request.clone());
    assert_eq!(saved_result(&d, &nested[0])["rows"], expected["rows"]);
    d.restart();
    let repeated = steps(&d, "nested-kept-source", request);
    assert_eq!(saved_result(&d, &repeated[0])["rows"], expected["rows"]);
}

#[test]
fn kept_paged_measure_follows_every_page_with_its_original_population() {
    let d = test_daemon::start_with_sources_and_workers(
        "First measurement session",
        &|home| {
            for index in 0..30 {
                let id = format!("measure-{index}");
                std::fs::write(
                    home.join(format!(".claude/projects/-p/{id}.jsonl")),
                    polylogue_testkit::claude_user(
                        &format!("u-{index}"),
                        &id,
                        "Synthetic measured session",
                    ),
                )
                .unwrap();
            }
        },
        30,
        2,
    );
    let query = "sessions | measure contrast:origin";
    let first = listing_value(&d, query);
    assert!(
        first["next"].is_string(),
        "fixture must exceed ordinary measure page size: {first}"
    );
    let request = json!({"selection":query,"steps":[{"verb":"save","name":"complete-measure","denominator":"sessions"}]});
    let reports = steps(&d, "complete-paged-measure", request.clone());
    let kept = saved_result(&d, &reports[0]);
    assert_eq!(kept["shape"], "summary", "{kept}");
    assert_eq!(kept["rows"].as_array().unwrap().len(), 1, "{kept}");
    assert_eq!(kept["rows"][0]["measure"], "contrast:origin");
    let sessions = kept["rows"][0]["data"]["sessions"].as_array().unwrap();
    assert_eq!(sessions.len(), 31, "{kept}");
    let expected: std::collections::BTreeSet<_> = std::iter::once("claude-code:s1".to_owned())
        .chain((0..30).map(|index| format!("claude-code:measure-{index}")))
        .collect();
    let actual: std::collections::BTreeSet<_> = sessions
        .iter()
        .map(|session| session["session"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(actual, expected);
    let repeated = steps(&d, "complete-paged-measure", request);
    assert_eq!(saved_result(&d, &repeated[0])["rows"], kept["rows"]);
}

#[test]
fn picker_prefix_reconnects_to_the_original_occurrences_after_a_lost_reply() {
    let mut d = two_sessions();
    let request = json!({
        "selection":"sessions where NOT tag:prefix | sort by id",
        "all":true,
        "steps":[{"verb":"tag","name":"prefix"},{"verb":"pick"}]
    });
    let id = "accepted-picker-prefix";
    let original = command_surface::RunnableRequest::new("rows", request.clone(), id);
    let stopped = crate::client::call_streaming(
        &d.daemon.address(),
        &original,
        Some(std::time::Duration::from_secs(10)),
        |event| Ok(event.event == "steps"),
    )
    .unwrap();
    assert!(stopped.is_none());
    d.restart();
    let events = socket_events(&d, id, request);
    let rows = events
        .iter()
        .filter(|(event, _)| event == "candidate")
        .map(|(_, row)| (row["ordinal"].clone(), row["reference"].clone()))
        .collect::<Vec<_>>();
    assert_eq!(
        rows,
        [
            (json!(0), json!("session:claude-code:s1")),
            (json!(1), json!("session:claude-code:s2"))
        ],
        "{events:?}"
    );
    assert_eq!(
        events.last().unwrap().1["value"]["reply"]["resolved"]["count"],
        2
    );
    assert_eq!(count(&d, "sessions where NOT tag:prefix"), 0);
    assert_eq!(count(&d, "annotations where kind:tag"), 2);
    let conflict = socket_events(
        &d,
        id,
        json!({
            "selection":"sessions","all":true,
            "steps":[{"verb":"tag","name":"prefix"},{"verb":"pick"}]
        }),
    );
    assert_eq!(conflict.last().unwrap().1["error"]["code"], "conflict");
}

#[test]
fn picker_suffix_checks_the_original_ordinal_before_any_effect() {
    let d = two_sessions();
    let events = socket_events(
        &d,
        "named-picker",
        json!({
            "references":["session:claude-code:s1","session:claude-code:s2","session:claude-code:s1"],
            "steps":[{"verb":"tag","name":"prefix"},{"verb":"pick"}]
        }),
    );
    let rows = events
        .iter()
        .filter(|(event, _)| event == "candidate")
        .map(|(_, row)| row["reference"].clone())
        .collect::<Vec<_>>();
    assert_eq!(
        rows,
        [
            json!("session:claude-code:s1"),
            json!("session:claude-code:s2"),
            json!("session:claude-code:s1")
        ],
        "{events:?}"
    );
    let suffix = |index| {
        json!({
            "references":["session:claude-code:s1"],
            "picked":{"line":"named-picker","ordinals":[index]},
            "steps":[{"verb":"tag","name":"chosen"}]
        })
    };
    let invalid = socket_events(&d, "wrong-occurrence", suffix(1));
    assert_eq!(invalid.last().unwrap().1["error"]["code"], "conflict");
    assert_eq!(count(&d, "sessions where tag:chosen"), 0);
    for _ in 0..2 {
        let selected = socket_events(&d, "second-a", suffix(2));
        assert!(
            selected.last().unwrap().1["error"].is_null(),
            "{selected:?}"
        );
    }
    assert_eq!(count(&d, "sessions where tag:chosen"), 1);
}

#[test]
fn picker_effectful_suffix_recovers_hits_and_order_without_running_before_confirmation() {
    let mut d = two_sessions();
    let prefix = json!({
        "selection":"sessions where prompt | sort by id",
        "steps":[{"verb":"pick"},{"verb":"save"}]
    });
    let call = command_surface::RunnableRequest::new("rows", prefix.clone(), "pick-before-save");
    let lost = crate::client::call_streaming(
        &d.daemon.address(),
        &call,
        Some(std::time::Duration::from_secs(10)),
        |event| Ok(event.event == "candidate"),
    )
    .unwrap();
    assert!(lost.is_none());
    d.restart();
    let events = socket_events(&d, "pick-before-save", prefix);
    assert_eq!(
        events
            .iter()
            .filter(|(event, _)| event == "candidate")
            .count(),
        2,
        "{events:?}"
    );
    assert_eq!(count(&d, "results"), 0);
    let suffix = json!({
        "references":["session:claude-code:s2","session:claude-code:s1"],
        "picked":{"line":"pick-before-save","ordinals":[1,0]},
        "steps":[{"verb":"save"}]
    });
    for _ in 0..2 {
        let events = socket_events(&d, "confirm-save", suffix.clone());
        assert!(events.last().unwrap().1["error"].is_null(), "{events:?}");
    }
    assert_eq!(count(&d, "results"), 1);
    let reader = d.daemon.reads.reader().unwrap();
    let saved = reader.user_request("confirm-save-1").unwrap().unwrap();
    let polylogue_model::user::UserWrite::Save(save) = saved.write else {
        panic!()
    };
    let kept: Value = serde_json::from_str(&save.rows_json).unwrap();
    assert_eq!(
        kept["identities"],
        json!([["claude-code:s2"], ["claude-code:s1"]])
    );
    assert_eq!(
        kept["hits"],
        json!({"0":"block:claude-code:u2#0","1":"block:claude-code:u1#0"})
    );
}

#[test]
fn picker_save_before_and_after_confirmation_keeps_only_the_chosen_matches() {
    let d = two_sessions();
    let original = socket_events(
        &d,
        "keep-both",
        json!({
            "selection":"sessions where exists messages(role:user)","all":true,
            "steps":[{"verb":"save"},{"verb":"pick"},{"verb":"save"}]
        }),
    );
    let target = "session:claude-code:s2";
    let (_, occurrence) = original
        .iter()
        .find(|(event, row)| event == "candidate" && row["reference"] == target)
        .unwrap_or_else(|| panic!("{original:?}"));
    assert_eq!(count(&d, "result:keep-both-1.matches"), 2);
    let events = socket_events(
        &d,
        "keep-one",
        json!({
            "references":[target],
            "picked":{"line":"keep-both","ordinals":[occurrence["ordinal"]]},
            "steps":[{"verb":"save"}]
        }),
    );
    assert!(events.last().unwrap().1["error"].is_null(), "{events:?}");
    let matches = listing_value(&d, "result:keep-one-1.matches");
    assert_eq!(matches["count"], 1);
    assert_eq!(matches["rows"][0]["parent"], target);
    assert_eq!(matches["rows"][0]["step"], "message:claude-code:u2");
}

#[test]
fn picker_read_prefix_preserves_distinct_positions_and_brief_checks_them() {
    let d = two_sessions();
    let a = "session:claude-code:s1";
    let b = "session:claude-code:s2";
    let events = socket_events(
        &d,
        "read-before-save",
        json!({
            "references":[a,b,a],
            "steps":[{"verb":"read"},{"verb":"pick"},{"verb":"save"}]
        }),
    );
    assert_eq!(
        events
            .iter()
            .filter(|(event, _)| event == "candidate")
            .count(),
        3,
        "{events:?}"
    );
    assert_eq!(count(&d, "results"), 0);
    let choose = |index, verb| {
        json!({
            "references":[a],
            "picked":{"line":"read-before-save","ordinals":[index]},
            "steps":[{"verb":verb}]
        })
    };
    let bad = socket_events(&d, "bad-brief", choose(1, "brief"));
    assert_eq!(bad.last().unwrap().1["error"]["code"], "conflict");
    let first = socket_events(&d, "choose-a", choose(2, "save"));
    assert!(first.last().unwrap().1["error"].is_null(), "{first:?}");
    let changed = socket_events(&d, "choose-a", choose(0, "save"));
    assert_eq!(changed.last().unwrap().1["error"]["code"], "conflict");
    assert_eq!(count(&d, "results"), 1);
}

#[test]
fn picker_read_only_gather_creates_no_accepted_write() {
    let d = two_sessions();
    for (id, steps) in [
        ("browse", json!([{"verb":"pick"}])),
        ("read-browse", json!([{"verb":"read"},{"verb":"pick"}])),
    ] {
        let events = socket_events(&d, id, json!({"selection":"sessions","steps":steps}));
        assert_eq!(
            events
                .iter()
                .filter(|(event, _)| event == "candidate")
                .count(),
            2,
            "{events:?}"
        );
        assert!(
            d.daemon
                .reads
                .reader()
                .unwrap()
                .user_request(id)
                .unwrap()
                .is_none()
        );
    }
}

#[test]
fn picker_ordered_reference_listing_pages_in_both_directions() {
    let d = two_sessions();
    let a = "session:claude-code:s1";
    let b = "session:claude-code:s2";
    let page = |cursor: Option<&str>| {
        let answer = Call::new(
            "rows",
            json!({"references":[b,a,b],"fields":["id"],"page_size":2}),
        )
        .cursor(cursor)
        .answer(&d.daemon);
        crate::test_answers::ok(crate::test_answers::listing(answer))
    };
    let first = page(None);
    assert_eq!(first["count"], 3);
    assert_eq!(first["references"], json!([b, a]));
    assert_eq!(
        first["rows"],
        json!([{"id":"claude-code:s2"},{"id":"claude-code:s1"}])
    );
    let last = page(Some(first["next"].as_str().unwrap()));
    assert_eq!(last["offset"], 2);
    assert_eq!(last["references"], json!([b]));
    assert!(last["next"].is_null());
    let previous = page(Some(last["previous"].as_str().unwrap()));
    assert_eq!(previous["rows"], first["rows"]);
    let changed = Call::new(
        "rows",
        json!({"references":[b,a,a],"fields":["id"],"page_size":2}),
    )
    .cursor(first["next"].as_str())
    .answer(&d.daemon);
    assert!(changed.is_error());
}

#[test]
fn picker_global_stream_supplies_native_targets_and_hits() {
    let d = two_sessions();
    let events = socket_events(
        &d,
        "rank-picker",
        json!({
            "selection":"sessions where prompt | sort by id", "page_size":1,
            "steps":[{"verb":"pick"}]
        }),
    );
    let candidates = events
        .iter()
        .filter(|(event, _)| event == "candidate")
        .map(|(_, row)| row)
        .collect::<Vec<_>>();
    assert_eq!(candidates.len(), 2, "{events:?}");
    assert_eq!(candidates[1]["reference"], "session:claude-code:s2");
    assert_eq!(candidates[1]["ordinal"], 1);
    assert_eq!(candidates[1]["hit"], "block:claude-code:u2#0");
    let listing = line(
        &d,
        "rank-opening",
        json!({"selection":"sessions where prompt | sort by id","page_size":1}),
    );
    let decoded = crate::cli::run_line::decoded(&listing).unwrap();
    let crate::protocol::line::LineAnswer::Listing(page) = decoded else {
        panic!()
    };
    let rows = page.into_rows().unwrap();
    assert_eq!(
        rows.hits["0"].to_string(),
        candidates[0]["hit"].as_str().unwrap()
    );
    assert_eq!(
        crate::protocol::query::paging::call(
            &listing.envelope.next,
            crate::protocol::query::paging::NEXT
        )
        .unwrap()
        .cursor,
        rows.next
    );
}

#[test]
fn dry_run_picker_describes_steps_without_writing() {
    let d = two_sessions();
    let reports = steps(
        &d,
        "dry-picker",
        json!({"selection":"sessions","all":true,"dry_run":true,
        "steps":[{"verb":"tag","name":"prefix"},{"verb":"pick"},{"verb":"tag","name":"suffix"}]}),
    );
    assert_eq!(reports.len(), 3);
    assert!(
        reports[1]["outcome"]["would"]
            .as_str()
            .unwrap()
            .contains("picker"),
        "{reports:?}"
    );
    assert_eq!(count(&d, "annotations where kind:tag"), 0);
}

#[test]
fn newly_saved_names_cannot_be_captured_by_commands_or_verbs() {
    let d = test_daemon::start("saved name grammar");
    for name in [
        "status", "read", "sessions", "latest", "self", "here", "query", "result", "deadbeef",
    ] {
        let failure = crate::test_answers::refusal(line(
            &d,
            &format!("reserved-{name}"),
            json!({
                "selection":"sessions", "steps":[{"verb":"save","name":name}]
            }),
        ));
        assert_eq!(failure.code.as_deref(), Some("bad_value"));
        assert!(failure.message.contains(name), "{failure:?}");
    }
    assert_eq!(count(&d, "annotations where kind:saved_query"), 0);
    steps(
        &d,
        "ordinary-saved-name",
        json!({"selection":"sessions", "steps":[{"verb":"save","name":"grammar-control"}]}),
    );
    assert_eq!(count(&d, "query:grammar-control"), 1);
}

#[test]
fn a_save_retry_retains_original_child_revisions_and_undo_after_definition_changes() {
    let d = test_daemon::start("Save child identities");
    let save = |query: &str| json!({"selection":query,"steps":[{"verb":"save","name":"child-name","watch":true,"hold":"20m"}]});
    let first = steps(&d, "first-save", save("sessions"));
    let second = steps(&d, "second-save", save("sessions"));
    let part = |report: &Value| report["outcome"]["reply"]["reply"].clone();
    let first_parts = part(&first[0]);
    let second_parts = part(&second[0]);
    // A new Save keeps new rows but reuses an unchanged question and watch.
    for (field, created) in [("saved", "new_revision"), ("watch", "new_rule")] {
        assert_eq!(second_parts[field]["id"], first_parts[field]["id"]);
        assert_eq!(first_parts[field][created], true);
        assert_eq!(second_parts[field][created], false);
    }
    assert_eq!(second_parts["repeat"], false);
    assert!(
        second[0]["outcome"].get("undo").is_none(),
        "a keep-only Save has no undo"
    );
    assert_eq!(second_parts["saved_rows"]["result"], "result:second-save-1");
    steps(&d, "changed-definition", save("messages"));
    for (id, original) in [("first-save", &first[0]), ("second-save", &second[0])] {
        let retry = steps(&d, id, save("sessions"));
        for field in ["saved", "watch", "saved_rows"] {
            assert_eq!(part(&retry[0])[field], part(original)[field]);
        }
        assert_eq!(part(&retry[0])["repeat"], true);
        assert_eq!(retry[0]["outcome"]["undo"], original["outcome"]["undo"]);
    }
    let undo = first[0]["outcome"]["undo"].as_array().unwrap();
    assert_eq!(undo.len(), 1);
    let command = undo[0].to_string();
    assert!(
        command.contains("annotation:first-save-1.1@first-save-1.1"),
        "{command}"
    );
    assert!(
        command.contains("annotation:first-save-1.2@first-save-1.2"),
        "{command}"
    );
    assert!(command.contains("first-save-1-undo"), "{command}");
}

#[test]
fn an_owned_save_finishes_atomically_after_deadline_then_stops_later_steps() {
    use polylogue_store::read::limit::ReadLimit;
    use std::time::Duration;
    let d = test_daemon::start("atomic Save ownership");
    let pause = polylogue_store::fault::pause("write.user_owned", "owned-save-1");
    let limit = ReadLimit::new(Duration::from_secs(2), Default::default());
    let request = Call::new(
        "rows",
        json!({"selection":"sessions","steps":[
            {"verb":"save","name":"owned-question","watch":true,"hold":"20m"},
            {"verb":"read"},{"verb":"tag","name":"not-after-deadline"}
        ]}),
    )
    .id("owned-save");
    let answer = std::thread::scope(|scope| {
        let worker = scope.spawn(|| request.within(&limit.clone()).answer(&d.daemon));
        pause.wait().expect("Save must reach writer ownership");
        while limit.check().is_ok() {
            std::thread::yield_now();
        }
        pause.release();
        worker.join().unwrap()
    });
    let value = crate::test_answers::line(answer);
    let reports = value["reply"]["steps"].as_array().unwrap();
    assert_eq!(reports[0]["outcome"]["status"], "done", "{value}");
    assert_eq!(
        reports[0]["outcome"]["undo"].as_array().unwrap().len(),
        1,
        "{value}"
    );
    assert_eq!(reports[1]["outcome"]["error"]["kind"], "timeout", "{value}");
    assert_eq!(reports[2]["outcome"]["status"], "not_run", "{value}");
    let reader = d.daemon.reads.reader().unwrap();
    let accepted = reader.user_request("owned-save-1").unwrap().unwrap();
    let polylogue_model::user::UserWrite::Save(save) = accepted.write else {
        panic!("one atomic Save request")
    };
    assert_eq!(
        save.outcomes.as_ref().unwrap().saved_rows.result,
        "result:owned-save-1"
    );
    for child in ["owned-save-1.1", "owned-save-1.2"] {
        assert!(
            reader.user_request(child).unwrap().is_none(),
            "one parent receipt: {child}"
        );
    }
    drop(reader);
    assert_eq!(count(&d, "annotations where kind:saved_query"), 1);
    assert_eq!(count(&d, "annotations where kind:notice_rule"), 1);
    assert_eq!(count(&d, "annotations where kind:tag"), 0);
    assert_eq!(count(&d, "result:owned-save-1"), 1);
}

#[test]
fn unnamed_save_keeps_only_rows_and_named_only_options_explain_the_refusal() {
    let d = test_daemon::start("unnamed Save");
    let kept = steps(
        &d,
        "only-rows",
        json!({"selection":"sessions", "steps":[{"verb":"save"}]}),
    );
    let report = &kept[0]["outcome"]["reply"]["reply"];
    assert!(
        report["saved"].is_null() && report["watch"].is_null(),
        "{report}"
    );
    assert_eq!(report["saved_rows"]["rows"], 1);
    assert_eq!(report["saved_rows"]["result"], "result:only-rows-1");
    assert!(
        kept[0]["outcome"].get("undo").is_none(),
        "an unnamed Save has no undo"
    );
    assert_eq!(count(&d, "annotations where kind:(saved_query|signal)"), 0);
    let watch = crate::test_answers::refusal(line(
        &d,
        "nameless-watch",
        json!({
            "selection":"sessions where 'a quoted question'", "steps":[{"verb":"save","watch":true}]
        }),
    ));
    assert_eq!(watch.code.as_deref(), Some("bad_request"));
    assert!(watch.message.contains("same archive"));
    assert!(
        watch
            .message
            .ends_with(r"'sessions where '\''a quoted question'\''' save NAME --watch"),
        "{}",
        watch.message
    );
    let figure = crate::test_answers::refusal(line(
        &d,
        "nameless-figure",
        json!({
            "selection":"sessions | count", "steps":[{"verb":"save","denominator":"sessions"}]
        }),
    ));
    assert_eq!(figure.code.as_deref(), Some("bad_request"));
    assert_eq!(figure.message, "a figure needs a saved query name");
    for (option, value) in [("hold", json!("20m")), ("notify", json!(true))] {
        let mut step = json!({"verb":"save","name":"refined"});
        step[option] = value;
        let error = crate::test_answers::refusal(line(
            &d,
            &format!("unwatched-{option}"),
            json!({
                "selection":"sessions", "steps":[step]
            }),
        ));
        assert_eq!(error.code.as_deref(), Some("bad_request"));
        assert_eq!(error.message, format!("save --{option} needs --watch"));
    }
    assert_eq!(count(&d, "results"), 1);
}

#[test]
fn save_keeps_the_accepted_membership_after_an_earlier_step_changes_the_predicate() {
    let d = test_daemon::start("accepted Save membership");
    let query = "sessions where NOT tag:handled";
    let before = listing_value(&d, query);
    assert_eq!(before["count"], 1);
    let reports = steps(
        &d,
        "membership",
        json!({"selection":query, "steps":[
            {"verb":"tag", "name":"handled"}, {"verb":"save", "name":"before-handled"}
        ]}),
    );
    assert_eq!(reports[0]["outcome"]["status"], "done");
    assert_eq!(
        count(&d, query),
        0,
        "the original predicate must now be false"
    );
    let kept = saved_result(&d, &reports[1]);
    assert_eq!(kept["count"], 1, "{kept}");
    assert_eq!(kept["rows"][0]["id"], "claude-code:s1", "{kept}");
    assert_eq!(
        reports[1]["outcome"]["reply"]["reply"]["saved_rows"]["rows"],
        1
    );
}

#[test]
fn run_references_refuse_row_verbs_and_offer_the_recorded_run_reading() {
    let d = test_daemon::start("run reference admission");
    let reference = "run:018f0000-0000-7000-8000-000000000011";
    for verb in [
        json!({"verb":"tag","name":"not-run-rows"}),
        json!({"verb":"save","name":"not-run-rows"}),
    ] {
        let error = crate::test_answers::refusal(line(
            &d,
            "run-refusal",
            json!({
                "selection":reference, "steps":[verb]
            }),
        ));
        assert_eq!(error.code.as_deref(), Some("bad_request"));
        assert_eq!(
            error.message,
            format!("a run holds no rows; use polylogue {reference} read")
        );
        let Some(command_surface::Suggestion::Request(next)) = error.suggestion() else {
            panic!("{error:?}");
        };
        assert_eq!(next.arguments["selection"], reference);
        assert_eq!(next.arguments["steps"].as_array().unwrap().len(), 1);
        assert_eq!(next.arguments["steps"][0]["verb"], "read");
    }
    let pending_read = crate::test_answers::refusal(line(
        &d,
        "run-read-pending",
        json!({
            "selection":reference, "steps":[{"verb":"read"}]
        }),
    ));
    assert_eq!(pending_read.code.as_deref(), Some("not_found"));
    assert_eq!(count(&d, "annotations"), 0);
    assert_eq!(count(&d, "results"), 0);
}

#[test]
fn saved_occurrences_keep_repetitions_while_the_named_question_is_a_union() {
    let d = two_sessions();
    let request = json!({
        "references":["session:claude-code:s2", "session:claude-code:s1", "session:claude-code:s2"],
        "steps":[{"verb":"save","name":"ordered-input"}]
    });
    let reports = steps(&d, "save-ordered-input", request);
    let kept = saved_result(&d, &reports[0]);
    let ids = |answer: &Value| {
        answer["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row["id"].as_str().unwrap().to_owned())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        ids(&kept),
        ["claude-code:s2", "claude-code:s1", "claude-code:s2"]
    );
    assert_eq!(
        ids(&listing_value(&d, "query:ordered-input | sort by id")),
        ["claude-code:s1", "claude-code:s2"]
    );
    let result = reports[0]["outcome"]["reply"]["reply"]["saved_rows"]["result"]
        .as_str()
        .unwrap();
    // A cut and a sort of the kept rows keep each occurrence once.
    for (text, expected) in [
        (format!("{result} | limit 1"), vec!["claude-code:s2"]),
        (
            format!("{result} | limit 3"),
            vec!["claude-code:s2", "claude-code:s1", "claude-code:s2"],
        ),
        (
            format!("{result} | sort by id"),
            vec!["claude-code:s1", "claude-code:s2", "claude-code:s2"],
        ),
        (
            format!("{result} | sort by id | limit 2"),
            vec!["claude-code:s1", "claude-code:s2"],
        ),
    ] {
        assert_eq!(ids(&listing_value(&d, &text)), expected, "{text}");
    }
    let refused = refusal(line(
        &d,
        "duplicates-need-all",
        json!({
            "selection":format!(r#"{result} | where id = "claude-code:s2""#),
            "steps":[{"verb":"tag","name":"duplicate"}]
        }),
    ));
    assert_eq!(refused.code.as_deref(), Some("needs_all"));
}

#[test]
fn a_line_is_held_to_the_class_of_its_steps_and_selection() {
    use crate::daemon::handler::Operation;
    use command_surface::LatencyClass;
    let class = |rows: Value| {
        let rows: crate::protocol::line::Rows = serde_json::from_value(rows).unwrap();
        super::Line::policy(&rows, polylogue_model::authorship::Channel::Cli)
            .unwrap()
            .latency
    };
    assert_eq!(
        class(json!({"references": ["session:claude-code:s1"], "steps": [{"verb": "read"}]})),
        Some(LatencyClass::Read)
    );
    assert_eq!(
        class(json!({"selection": "session:claude-code:s1", "steps": [{"verb": "read"}]})),
        Some(LatencyClass::Read)
    );
    assert_eq!(
        class(json!({"steps": [{"verb": "brief"}]})),
        Some(LatencyClass::Brief)
    );
    assert_eq!(
        class(json!({"selection": "parser", "steps": [{"verb": "brief"}]})),
        Some(LatencyClass::Brief)
    );
    assert_eq!(
        class(json!({"selection": "parser"})),
        Some(LatencyClass::Search)
    );
    assert_eq!(
        class(json!({"selection": "origin:claude-code"})),
        Some(LatencyClass::Search)
    );
}

/// A listing waiting when the installed index is replaced wakes on a commit
/// made after the replacement, long before its wait ends.
#[test]
fn a_waiting_listing_across_an_index_replacement_returns_on_a_later_commit() {
    let d = test_daemon::start("first prompt");
    std::thread::scope(|scope| {
        let started = std::time::Instant::now();
        let waiting = scope.spawn(|| {
            Call::new(
                "rows",
                json!({"selection": "sessions where id:claude-code:s2", "wait": "1m"}),
            )
            .id("wait-across-replacement")
            .answer(&d.daemon)
        });
        while d.daemon.requests.running() == 0 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        std::thread::sleep(std::time::Duration::from_millis(200));
        let mut rebuild = Call::new("rebuild-index", json!({}));
        rebuild.request.deadline = command_surface::Deadline::None;
        crate::test_answers::ok(rebuild.answer(&d.daemon));
        std::fs::write(
            d.home.join(".claude/projects/-p/s2.jsonl"),
            polylogue_testkit::claude_user("u2", "s2", "second prompt"),
        )
        .unwrap();
        let answer = waiting.join().unwrap();
        let listing = answer
            .value()
            .unwrap_or_else(|| panic!("{answer:?}"))
            .clone();
        assert_eq!(
            listing["reply"]["rows"][0]["id"], "claude-code:s2",
            "{listing}"
        );
        assert!(
            started.elapsed() < std::time::Duration::from_secs(30),
            "the listing waited out its wait"
        );
    });
}

/// A listing waiting across an index replacement still stops at once when
/// its request is cancelled.
#[test]
fn cancelling_a_listing_waiting_across_an_index_replacement_wakes_it() {
    use polylogue_store::{cancellation::CancelOnDrop, read::limit::ReadLimit};
    let d = test_daemon::start("first prompt");
    let limit = ReadLimit::without_deadline(Default::default());
    let request = Call::new(
        "rows",
        json!({"selection": "sessions where id:claude-code:never", "wait": "1m"}),
    )
    .within(&limit);
    std::thread::scope(|scope| {
        let (send, receive) = std::sync::mpsc::sync_channel(1);
        let _stop: CancelOnDrop = CancelOnDrop::new(limit.cancellation.clone());
        let daemon = &d.daemon;
        scope.spawn(move || {
            send.send(request.answer(daemon)).expect("request receiver");
        });
        let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while limit.stage() != Some("listing wait") {
            assert!(
                std::time::Instant::now() < until,
                "the listing did not wait"
            );
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let mut rebuild = Call::new("rebuild-index", json!({}));
        rebuild.request.deadline = command_surface::Deadline::None;
        crate::test_answers::ok(rebuild.answer(&d.daemon));
        limit.cancellation.cancel();
        let reply = receive
            .recv_timeout(std::time::Duration::from_secs(4))
            .expect("cancellation did not wake the listing");
        assert_eq!(refusal(reply).code.as_deref(), Some("cancelled"));
    });
}
