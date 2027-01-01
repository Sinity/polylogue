//! Stored text stays exact; presentation escapes active controls and markup.
use super::*;
use polylogue_model::read::{IndicatorKind, ItemKind, ReadPage};
use serde_json::{Value, json};

pub(super) fn with_source(records: &[Value], check: impl FnOnce(&crate::Fixture, &Path)) {
    let directory = tempfile::tempdir().unwrap();
    let home = directory.path().join("home");
    let project = home.join(".claude/projects/-stored-text");
    std::fs::create_dir_all(&project).unwrap();
    let source = project.join("stored.jsonl");
    let original: String = records.iter().map(|value| format!("{value}\n")).collect();
    std::fs::write(&source, &original).unwrap();
    let fixture = crate::Fixture::under(directory.path());
    let _daemon: crate::cli::Daemon = start_daemon(&fixture);
    wait_status(&fixture, |status| {
        status["store"]["messages"] == records.len()
    });
    check(&fixture, directory.path());
    assert_eq!(std::fs::read_to_string(source).unwrap(), original);
}

pub(super) fn source_record(id: &str, role: &str, content: Value) -> Value {
    json!({"type":role,"uuid":id,"sessionId":"stored","timestamp":"2026-03-01T10:00:00Z","message":{"role":role,"content":content}})
}
pub(super) fn page(fixture: &crate::Fixture, options: &[&str]) -> ReadPage {
    let mut arguments = vec![
        "--deadline",
        "none",
        "--json",
        "session:claude-code:stored",
        "read",
        "--budget",
        "100000",
    ];
    arguments.extend_from_slice(options);
    let output = cli(fixture, &arguments);
    assert!(output.status.success(), "{output:?}");
    let page: ReadPage = read_page(json(&output));
    assert!(
        page.document.footer.next.is_none(),
        "small fixture must be complete"
    );
    page
}
pub(super) fn texts(page: &ReadPage) -> Vec<&str> {
    page.document
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            ItemKind::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect()
}
pub(super) fn bundle(
    fixture: &crate::Fixture,
    directory: &Path,
) -> Vec<polylogue_model::bundle::Record> {
    bundle_for(fixture, directory, "session:claude-code:stored")
}
fn bundle_for(
    fixture: &crate::Fixture,
    directory: &Path,
    target: &str,
) -> Vec<polylogue_model::bundle::Record> {
    std::fs::create_dir(directory).unwrap();
    wait_caught_up(fixture);
    let output = cli(
        fixture,
        &[
            "--deadline",
            "none",
            "--json",
            target,
            "read",
            "--format",
            "jsonl",
            "--to",
            directory.to_str().unwrap(),
        ],
    );
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    std::fs::read_to_string(directory.join("records.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

#[test]
fn credential_shaped_fragments_stay_unchanged_and_in_order() {
    let expected = [
        "prefix -----BEGIN PRIVATE KEY-----private-one",
        "private-two-----END PRIVATE KEY----- visible λ🙂",
    ];
    with_source(
        &[
            source_record("u1", "user", json!(expected[0])),
            source_record("a1", "assistant", json!(expected[1])),
        ],
        |fixture, _| {
            let shown = page(fixture, &[]);
            assert_eq!(texts(&shown), expected);
            let ids: Vec<_> = shown
                .document
                .items
                .iter()
                .filter(|item| matches!(item.kind, ItemKind::MessageHeader { .. }))
                .map(|item| item.source.reference.as_str())
                .collect();
            assert_eq!(ids, ["message:claude-code:u1", "message:claude-code:a1"]);
        },
    );
}

#[test]
fn a_file_trace_source_reopens_the_same_line_at_the_observed_commit() {
    let revision = "0123456789abcdef0123456789abcdef01234567";
    let command = format!("git show {revision}:src/lib.rs");
    with_source(
        &[
            source_record(
                "a1",
                "assistant",
                json!([
                    {"type":"tool_use","id":"c1","name":"Bash","input":{"command":command}}
                ]),
            ),
            source_record(
                "u1",
                "user",
                json!([
                    {"type":"tool_result","tool_use_id":"c1","content":"first\nsecond\n"}
                ]),
            ),
        ],
        |fixture, _| {
            let trace = |target| {
                let out = cli(fixture, &["--json", target, "read", "--view", "trace"]);
                assert!(out.status.success(), "{out:?}");
                read_page(json(&out)).document.items
            };
            let items = trace("file:src/lib.rs#L2");
            let source = &items[0].source.reference;
            assert_eq!(source, &format!("file:src/lib.rs@{revision}#L2"));
            assert_eq!(trace(source), items);
        },
    );
}

#[test]
fn tool_aliases_preserve_input_values_and_result_bytes() {
    let input = json!({"command":"private-command-tail-----END PRIVATE KEY----- visible command","notes":"independent notes","number":0,"enabled":false,"empty":"","nil":null});
    let output = "-----BEGIN PRIVATE KEY-----private-result λ🙂";
    with_source(
        &[
            source_record(
                "a1",
                "assistant",
                json!([{"type":"tool_use","id":"c1","name":"Bash","input":input}]),
            ),
            source_record(
                "u1",
                "user",
                json!([{"type":"tool_result","tool_use_id":"c1","content":output}]),
            ),
        ],
        |fixture, _| {
            let shown = page(fixture, &["--show", "tools:full"]);
            let calls: Vec<_> = shown
                .document
                .items
                .iter()
                .filter_map(|item| match &item.kind {
                    ItemKind::Call { call } => Some(call),
                    _ => None,
                })
                .collect();
            let call = calls
                .iter()
                .find(|call| call.input.is_some())
                .expect("prepared tool input");
            assert_eq!(call.input.as_ref(), Some(&input));
            assert_eq!(calls.len(), 1, "one call must own its paired result");
            assert_eq!(
                call.result_source.as_ref().unwrap().reference,
                "block:claude-code:u1#0"
            );
            let expanded = page(fixture, &["--show", "tools:full,harness:full"]);
            assert_eq!(
                expanded
                    .document
                    .items
                    .iter()
                    .filter(|item| matches!(item.kind, ItemKind::Call { .. }))
                    .count(),
                1,
                "explicit harness expansion must not emit the matched result twice"
            );
            let direct = cli(
                fixture,
                &[
                    "--deadline",
                    "none",
                    "--json",
                    "block:claude-code:a1#0",
                    "read",
                    "--show",
                    "tools:full",
                    "--budget",
                    "100000",
                ],
            );
            assert!(direct.status.success(), "{direct:?}");
            let direct: ReadPage = read_page(json(&direct));
            let direct_calls: Vec<_> = direct
                .document
                .items
                .iter()
                .filter_map(|item| match &item.kind {
                    ItemKind::Call { call } => Some(call),
                    _ => None,
                })
                .collect();
            assert_eq!(direct_calls.len(), 1);
            assert_eq!(direct_calls[0].input.as_ref(), Some(&input));
            assert_eq!(direct_calls[0].output.as_deref(), Some(output));
            assert!(
                calls
                    .iter()
                    .any(|call| call.output.as_deref() == Some(output)),
                "{calls:?}"
            );
        },
    );
}

#[test]
fn dialogue_filters_tool_output_without_rewriting_the_remaining_source() {
    let visible = "private-hidden-tail-----END PRIVATE KEY----- visible";
    with_source(
        &[source_record(
            "u1",
            "user",
            json!([{"type":"tool_result","tool_use_id":"missing","content":"-----BEGIN PRIVATE KEY-----private-hidden"},{"type":"text","text":visible}]),
        )],
        |fixture, _| {
            assert_eq!(texts(&page(fixture, &["--view", "dialogue"])), [visible]);
            let full = page(fixture, &["--show", "tools:full"]);
            let results = full
                .document
                .items
                .iter()
                .filter(|item| match &item.kind {
                    ItemKind::Call { call } => {
                        call.output.as_deref() == Some("-----BEGIN PRIVATE KEY-----private-hidden")
                    }
                    _ => false,
                })
                .count();
            assert_eq!(results, 1, "{:?}", full.document.items);
        },
    );
}

#[test]
fn title_derivation_preserves_credential_shaped_source_text() {
    let title = "--token=synthetic-title-value visible title";
    with_source(
        &[source_record("u1", "user", json!(title))],
        |fixture, _| {
            let shown = page(fixture, &[]);
            assert_eq!(
                shown.document.header.title.value().map(String::as_str),
                Some(title)
            );
            assert_eq!(texts(&shown), [title]);
        },
    );
}

#[test]
fn indexed_tool_result_pages_reconstruct_the_pair_once() {
    let output = "λ🙂 exact remote result\n".repeat(1500);
    let input = json!({"command":"synthetic command","enabled":false});
    with_source(
        &[
            source_record(
                "a1",
                "assistant",
                json!([{"type":"tool_use","id":"c1","name":"Bash","input":input}]),
            ),
            source_record(
                "u1",
                "user",
                json!([{"type":"tool_result","tool_use_id":"c1","content":output}]),
            ),
        ],
        |fixture, _| {
            let args: Vec<String> = [
                "--deadline",
                "none",
                "--json",
                "block:claude-code:a1#0",
                "read",
                "--show",
                "tools:full",
                "--budget",
                "1000",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect();
            let raw = cli(
                fixture,
                &args.iter().map(String::as_str).collect::<Vec<_>>(),
            );
            assert!(raw.status.success(), "{raw:?}");
            let mut shown = read_page(json(&raw));
            let mut items = Items::default();
            let mut cursors = std::collections::BTreeSet::new();
            let mut pages = 0usize;
            loop {
                pages += 1;
                assert!(
                    pages <= output.len() + input.to_string().len(),
                    "finite source must advance"
                );
                items.extend(&shown.document.items);
                let Some(next) = &shown.document.footer.next else {
                    break;
                };
                assert!(cursors.insert(serde_json::to_string(next).unwrap()));
                shown = followed_page(fixture, next);
            }
            let values = items.finish();
            let calls: Vec<_> = values
                .iter()
                .filter_map(|item| match &item.kind {
                    ItemKind::Call { call } => Some(call),
                    _ => None,
                })
                .collect();
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].input.as_ref(), Some(&input));
            assert_eq!(calls[0].output.as_deref(), Some(output.as_str()));
            assert!(
                !cursors.is_empty(),
                "large paired output must produce fragments"
            );
            person_reads_the_output_once(fixture);
        },
    );
}

/// The command line's pages and a model's, neither naming a format, show the
/// output as it was printed, each line once, under the call it belongs to.
fn person_reads_the_output_once(fixture: &crate::Fixture) {
    let line = "λ🙂 exact remote result\n";
    let mut shown = cli(
        fixture,
        &[
            "--deadline",
            "none",
            "block:claude-code:a1#0",
            "read",
            "--show",
            "tools:full",
            "--budget",
            "1000",
        ],
    );
    let (mut lines, mut pages) = (0, 0);
    loop {
        assert!(shown.status.success(), "{shown:?}");
        pages += 1;
        assert!(pages < 100, "finite source must advance");
        let text = String::from_utf8(shown.stdout.clone()).unwrap();
        assert!(text.contains("▸ Bash  synthetic command"), "{text}");
        lines += text.matches(line).count();
        let Some(next) = super::read_pages::continue_command(&shown) else {
            break;
        };
        shown = printed_cli(fixture, &next);
    }
    assert!(pages > 2);
    assert_eq!(lines, 1500);

    let mut mcp = super::query_surfaces::Mcp::start(fixture);
    let mut arguments = json!({
        "operation":"rows",
        "arguments":{"selection":"block:claude-code:a1#0", "steps":[{"verb":"read", "show":["tools:full"]}]},
        "deadline":null
    });
    lines = 0;
    for _ in 0..100 {
        let reply = mcp.request(
            "tools/call",
            json!({"name":"polylogue_read", "arguments":arguments}),
        );
        assert_eq!(reply["result"]["isError"], false, "{reply}");
        let text = reply["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("▸ Bash  synthetic command"), "{text}");
        lines += text.matches(line).count();
        let Some(next) = text
            .lines()
            .find_map(|line| line.strip_prefix("next: next page: polylogue_read "))
        else {
            break;
        };
        arguments = serde_json::from_str(next).unwrap();
    }
    assert_eq!(lines, 1500);
}

#[test]
fn a_selected_result_owns_the_pair_when_the_call_is_outside_the_reading() {
    let input = json!({"command":"synthetic command","detail":"call input"});
    let output = "error: synthetic result λ🙂";
    with_source(
        &[
            source_record(
                "a1",
                "assistant",
                json!([{"type":"tool_use","id":"c1","name":"Bash","input":input}]),
            ),
            source_record(
                "u1",
                "user",
                json!([{"type":"tool_result","tool_use_id":"c1","is_error":true,"content":output}]),
            ),
        ],
        |fixture, _| {
            for (show, full) in [
                ("tools:line,harness:full", false),
                ("tools:full,harness:full", true),
            ] {
                let whole = page(fixture, &["--show", show]);
                let range = page(fixture, &["--show", show, "--last", "1"]);
                let result = cli(
                    fixture,
                    &[
                        "--deadline",
                        "none",
                        "--json",
                        "message:claude-code:u1",
                        "read",
                        "--show",
                        show,
                        "--budget",
                        "100000",
                    ],
                );
                assert!(result.status.success(), "{result:?}");
                let single = read_page(json(&result));
                for (page, expected_source) in [
                    (whole, "block:claude-code:a1#0"),
                    (range, "block:claude-code:u1#0"),
                    (single, "block:claude-code:u1#0"),
                ] {
                    let calls: Vec<_> = page
                        .document
                        .items
                        .iter()
                        .filter_map(|item| match &item.kind {
                            ItemKind::Call { call } => Some((&item.source, call)),
                            _ => None,
                        })
                        .collect();
                    let [(source, call)] = calls.as_slice() else {
                        panic!("expected one pair in {expected_source}: {page:?}");
                    };
                    assert_eq!(source.reference, expected_source);
                    assert_eq!(call.call_id.as_deref(), Some("c1"));
                    assert_eq!(call.tool.value().map(String::as_str), Some("Bash"));
                    assert_eq!(call.outcome.value().map(String::as_str), Some("error"));
                    assert_eq!(call.error_line.as_deref(), Some(output));
                    assert_eq!(call.output.as_deref(), full.then_some(output));
                    assert_eq!(
                        call.input.as_ref(),
                        (full && expected_source.ends_with("a1#0")).then_some(&input)
                    );
                    assert_eq!(
                        call.result_source.as_ref().unwrap().reference,
                        "block:claude-code:u1#0"
                    );
                }
            }
        },
    );
}

#[test]
fn collapsed_tool_pairs_keep_selected_input_target() {
    with_source(
        &[
            source_record(
                "a1",
                "assistant",
                json!([{"type":"tool_use","id":"c1","name":"synthetic_unknown_tool","input":{"opaque_tool_argument":"native-value"}}]),
            ),
            source_record(
                "u1",
                "user",
                json!([{"type":"tool_result","tool_use_id":"c1","content":"native result"}]),
            ),
        ],
        |fixture, _| {
            let shown = page(fixture, &[]);
            let calls: Vec<_> = shown
                .document
                .items
                .iter()
                .filter_map(|item| match &item.kind {
                    ItemKind::Call { call } => Some(call),
                    _ => None,
                })
                .collect();
            assert_eq!(calls.len(), 1);
            assert_eq!(
                calls[0].target.value().map(String::as_str),
                Some("native-value")
            );
            assert_eq!(calls[0].outcome.value().map(String::as_str), Some("ok"));
            assert!(calls[0].input.is_none());
            assert!(calls[0].output.is_none());
            assert_eq!(
                calls[0].result_source.as_ref().unwrap().reference,
                "block:claude-code:u1#0"
            );
        },
    );
}

#[test]
fn around_tool_call_reads_holding_message() {
    with_source(
        &[
            source_record("m0", "user", json!("outside the window")),
            source_record("m1", "user", json!("before the call")),
            source_record(
                "m2",
                "assistant",
                json!([
                    {"type":"text","text":"beside the call"},
                    {"type":"tool_use","id":"c1","name":"Bash","input":{"command":"synthetic"}}
                ]),
            ),
            source_record(
                "m3",
                "user",
                json!([{"type":"tool_result","tool_use_id":"c1","content":"synthetic result"}]),
            ),
            source_record("m4", "assistant", json!("outside after the result")),
        ],
        |fixture, _| {
            let target = "tool:claude-code:stored#c1";
            for (show, hide, following_is_call) in [
                ("tools:full,harness:full", "inherited", true),
                ("harness:full", "tools", false),
            ] {
                let output = cli(
                    fixture,
                    &[
                        "--deadline",
                        "none",
                        "--json",
                        target,
                        "read",
                        "--around",
                        "1",
                        "--show",
                        show,
                        "--hide",
                        hide,
                        "--budget",
                        "100000",
                    ],
                );
                assert!(output.status.success(), "{output:?}");
                let page = read_page(json(&output));
                let items = &page.document.items;
                let headers: Vec<_> = items
                    .iter()
                    .filter(|item| matches!(item.kind, ItemKind::MessageHeader { .. }))
                    .map(|item| item.source.reference.as_str())
                    .collect();
                assert_eq!(
                    headers,
                    [
                        "message:claude-code:m1",
                        "message:claude-code:m2",
                        "message:claude-code:m3"
                    ]
                );
                let marks: Vec<_> = items
                    .iter()
                    .enumerate()
                    .filter(|(_, item)| {
                        matches!(
                            item.kind,
                            ItemKind::Indicator {
                                indicator: IndicatorKind::Selected,
                                ..
                            }
                        )
                    })
                    .collect();
                let [(at, mark)] = marks.as_slice() else {
                    panic!("expected one selection mark: {items:?}");
                };
                assert_eq!(mark.source.reference, target);
                assert_eq!(
                    mark.source.message.as_ref().unwrap().to_string(),
                    "claude-code:m2"
                );
                assert_eq!(mark.source.block, Some(1));
                if following_is_call {
                    let ItemKind::Call { call } = &items[*at + 1].kind else {
                        panic!("selection should mark the call: {items:?}");
                    };
                    assert_eq!(call.output.as_deref(), Some("synthetic result"));
                } else {
                    assert_eq!(items[*at - 1].source.reference, "message:claude-code:m2");
                }
            }
        },
    );
}

#[test]
fn span_read_marks_item() {
    with_source(
        &[
            source_record("m1", "user", json!("outside")),
            source_record(
                "m2",
                "assistant",
                json!([{"type":"text","text":"first"},{"type":"text","text":"aλz"}]),
            ),
        ],
        |fixture, _| {
            for target in [
                "block:claude-code:m2#1",
                "span:block:claude-code:m2#1#b=1-3",
                "span:message:claude-code:m2#c=8-9",
            ] {
                let output = cli(
                    fixture,
                    &[
                        "--deadline",
                        "none",
                        "--json",
                        target,
                        "read",
                        "--budget",
                        "100000",
                    ],
                );
                assert!(output.status.success(), "{output:?}");
                let page = read_page(json(&output));
                assert_eq!(texts(&page), ["first", "aλz"]);
                let items = &page.document.items;
                let marks: Vec<_> = items
                    .iter()
                    .enumerate()
                    .filter(|(_, item)| {
                        matches!(
                            item.kind,
                            ItemKind::Indicator {
                                indicator: IndicatorKind::Selected,
                                ..
                            }
                        )
                    })
                    .collect();
                let [(at, mark)] = marks.as_slice() else {
                    panic!("expected one selection mark: {items:?}");
                };
                assert_eq!(mark.source.reference, target);
                assert_eq!(
                    mark.source.message.as_ref().unwrap().to_string(),
                    "claude-code:m2"
                );
                assert_eq!(mark.source.block, Some(1));
                assert!(matches!(&items[*at + 1].kind, ItemKind::Text { text } if text == "aλz"));
            }
        },
    );
}

#[test]
fn tool_output_span_reads_and_traces_the_result_message() {
    use polylogue_model::{
        Reference,
        read::{Card, TraceStep},
    };

    with_source(
        &[
            source_record(
                "a1",
                "assistant",
                json!([{"type":"tool_use","id":"c1","name":"Bash","input":{"command":"synthetic input"}}]),
            ),
            source_record(
                "u1",
                "user",
                json!([
                    {"type":"text","text":"separate body"},
                    {"type":"tool_result","tool_use_id":"c1","content":"a💡z"}
                ]),
            ),
        ],
        |fixture, _| {
            let target = "span:tool:claude-code:stored#c1#u16=1-3";
            let output = cli(
                fixture,
                &[
                    "--deadline",
                    "none",
                    "--json",
                    target,
                    "read",
                    "--show",
                    "tools:full,harness:full",
                    "--budget",
                    "100000",
                ],
            );
            assert!(output.status.success(), "{output:?}");
            let read = read_page(json(&output));
            let headers: Vec<_> = read
                .document
                .items
                .iter()
                .filter(|item| matches!(item.kind, ItemKind::MessageHeader { .. }))
                .map(|item| item.source.reference.as_str())
                .collect();
            assert_eq!(headers, ["message:claude-code:u1"]);
            let marks: Vec<_> = read
                .document
                .items
                .iter()
                .filter(|item| {
                    matches!(
                        item.kind,
                        ItemKind::Indicator {
                            indicator: IndicatorKind::Selected,
                            ..
                        }
                    )
                })
                .collect();
            let [mark] = marks.as_slice() else {
                panic!("expected one selection mark: {read:?}");
            };
            assert_eq!(mark.source.reference, target);
            assert_eq!(mark.source.block, Some(1));
            assert_eq!(
                mark.source.message.as_ref().unwrap().to_string(),
                "claude-code:u1"
            );
            let calls: Vec<_> = read
                .document
                .items
                .iter()
                .filter_map(|item| match &item.kind {
                    ItemKind::Call { call } => Some(call),
                    _ => None,
                })
                .collect();
            let [call] = calls.as_slice() else {
                panic!("expected the call's result once: {read:?}");
            };
            assert_eq!(call.output.as_deref(), Some("a💡z"));
            assert!(call.input.is_none());

            let output = cli(
                fixture,
                &[
                    "--deadline",
                    "none",
                    "--json",
                    target,
                    "read",
                    "--view",
                    "trace",
                    "--budget",
                    "100000",
                ],
            );
            assert!(output.status.success(), "{output:?}");
            let traced = read_page(json(&output));
            let trace = traced
                .document
                .items
                .iter()
                .find_map(|item| match &item.kind {
                    ItemKind::Card { card } => match card.as_ref() {
                        Card::Trace(trace) => Some(trace),
                        _ => None,
                    },
                    _ => None,
                })
                .expect("result record trace");
            assert_eq!(trace.item, Reference::parse(target).unwrap());
            let records: Vec<_> = trace
                .chain
                .iter()
                .filter_map(|step| match step {
                    TraceStep::Record { reference } => Some(reference.to_string()),
                    _ => None,
                })
                .collect();
            assert_eq!(records, [target, "message:claude-code:u1"]);
        },
    );
}

#[test]
fn user_state_moves_between_archives_twice() {
    use polylogue_model::bundle::Record;
    let requests = |records: Vec<Record>| {
        records
            .into_iter()
            .filter_map(|record| match record {
                Record::Authored(record) => Some(record.prepared),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    with_source(
        &[source_record("u1", "user", json!("seed"))],
        |fixture, directory| {
            for title in ["first", "amended"] {
                let noted = cli(
                    fixture,
                    &[
                        "--json",
                        "session:claude-code:stored",
                        "note",
                        title,
                        "--as",
                        "title",
                    ],
                );
                assert!(noted.status.success(), "{noted:?}");
            }
            let transfer = directory.join("transfer");
            let expected = requests(bundle(fixture, &transfer));
            assert_eq!(expected.len(), 2, "both revisions travel");
            assert_eq!(
                expected[0].effect.annotations[0].root,
                expected[1].effect.annotations[0].root
            );
            let restore = directory.join("restore");
            let restored = crate::Fixture::under(&restore);
            let _daemon: crate::cli::Daemon = start_daemon(&restored);
            for pass in 1..=2 {
                let imported = cli(
                    &restored,
                    &[
                        "--deadline",
                        "none",
                        "--json",
                        "import",
                        transfer.to_str().unwrap(),
                    ],
                );
                assert!(imported.status.success(), "{imported:?}");
                assert_eq!(
                    requests(bundle(&restored, &directory.join(format!("copy-{pass}")))),
                    expected
                );
            }
        },
    );
}

#[test]
fn kept_result_moves_with_its_original_save() {
    use polylogue_model::bundle::Record;
    with_source(
        &[source_record("u1", "user", json!("seed"))],
        |fixture, directory| {
            let saved = cli(
                fixture,
                &[
                    "--request-id",
                    "kept-original",
                    "--all",
                    "messages | sort by id",
                    "save",
                    "sample",
                ],
            );
            assert!(saved.status.success(), "{saved:?}");
            let export = |fixture: &crate::Fixture, path: &Path| {
                bundle_for(fixture, path, "result:sample")
                    .into_iter()
                    .find_map(|record| match record {
                        Record::Authored(record)
                            if !record.prepared.effect.saved_rows.is_empty() =>
                        {
                            Some(record.prepared)
                        }
                        _ => None,
                    })
                    .expect("whole result includes the accepted Save")
            };
            let path = directory.join("kept");
            let original = export(fixture, &path);
            let restore = directory.join("restore");
            let restored = crate::Fixture::under(&restore);
            let _daemon: crate::cli::Daemon = start_daemon(&restored);
            let imported = cli(
                &restored,
                &[
                    "--deadline",
                    "none",
                    "--json",
                    "import",
                    path.to_str().unwrap(),
                ],
            );
            assert!(imported.status.success(), "{imported:?}");
            assert_eq!(export(&restored, &directory.join("again")), original);
        },
    );
}

#[test]
fn page_bundle_carries_its_placed_text() {
    with_source(
        &[source_record("u1", "user", json!("seed"))],
        |fixture, directory| {
            for args in [
                ["page:guide", "note", "Guide", "--as", "page"],
                ["page:guide", "note", "Findings", "--as", "heading"],
                ["page:guide", "note", "Only once", "--section", "Findings"],
            ] {
                let output = cli(fixture, &args);
                assert!(output.status.success(), "{output:?}");
            }
            let path = directory.join("page");
            bundle_for(fixture, &path, "page:guide");
            let restore = directory.join("restore");
            let restored = crate::Fixture::under(&restore);
            let _daemon: crate::cli::Daemon = start_daemon(&restored);
            let imported = cli(
                &restored,
                &[
                    "--deadline",
                    "none",
                    "--json",
                    "import",
                    path.to_str().unwrap(),
                ],
            );
            assert!(imported.status.success(), "{imported:?}");
            let page = cli(&restored, &["page:guide", "read", "--format", "markdown"]);
            assert!(page.status.success(), "{page:?}");
            let text = String::from_utf8(page.stdout).unwrap();
            assert!(text.contains("Findings"), "{text}");
            assert_eq!(text.matches("Only once").count(), 1, "{text}");
        },
    );
}

#[test]
fn citations_keep_each_hits_spans_together_and_leave_out_unmatched_messages() {
    with_source(
        &[
            source_record(
                "u1",
                "user",
                json!([
                    {"type":"text","text":"needle λ"},
                    {"type":"text","text":"second\nline"}
                ]),
            ),
            source_record("u2", "user", json!("unrelated")),
            source_record("u3", "user", json!("thimble")),
        ],
        |fixture, _| {
            let cite = |selection: &str| {
                let out = cli(fixture, &[selection, "read", "--format", "citation"]);
                assert!(out.status.success(), "{out:?}");
                String::from_utf8(out.stdout).unwrap()
            };
            // The quotation of the block that matched says so.
            let expected = |first: &str, second: &str| {
                format!(
                    "[^1]: \"needle λ\" <span:block:claude-code:u1#0#b=0-9> b3:{}{first} \"second\\nline\" <span:block:claude-code:u1#1#b=0-11> b3:{}{second}\n",
                    polylogue_model::BlobHash::of("needle λ".as_bytes()),
                    polylogue_model::BlobHash::of(b"second\nline"),
                )
            };
            for (word, first, second) in
                [("needle", " (selected)", ""), ("second", "", " (selected)")]
            {
                let expected = expected(first, second);
                assert_eq!(cite(word), expected);
                assert_eq!(cite(&format!("messages where {word}")), expected);

                let out = cli(fixture, &["--json", word, "read", "--format", "citation"]);
                assert!(out.status.success(), "{out:?}");
                let frames: Vec<Value> = String::from_utf8(out.stdout)
                    .unwrap()
                    .lines()
                    .map(|line| serde_json::from_str(line).unwrap())
                    .collect();
                assert_eq!(frames[0]["event"], "begin");
                assert_eq!(frames.last().unwrap()["event"], "answer");
                let quotes: Vec<_> = frames
                    .iter()
                    .filter_map(|frame| {
                        let quotes = frame.get("citations")?;
                        assert_eq!(frame["event"], "record");
                        assert!(frame["data"]["parts"].is_array());
                        Some(quotes.as_array().unwrap().iter())
                    })
                    .flatten()
                    .collect();
                assert_eq!(
                    quotes,
                    vec![
                        &json!({"number":1,"span":"span:block:claude-code:u1#0#b=0-9",
                        "b3":polylogue_model::BlobHash::of("needle λ".as_bytes()),"selected":!first.is_empty()}),
                        &json!({"number":1,"span":"span:block:claude-code:u1#1#b=0-11",
                        "b3":polylogue_model::BlobHash::of(b"second\nline"),"selected":!second.is_empty()}),
                    ]
                );
            }
            let expected = expected("", "");
            let all = cite("session:claude-code:stored");
            assert!(all.starts_with(&expected), "{all}");
            assert_eq!(all.lines().count(), 3);
            assert!(all.contains("[^3]: \"thimble\""), "{all}");
        },
    );
}

#[test]
fn portable_outputs_preserve_message_bytes_and_local_destinations() {
    use std::os::unix::fs::PermissionsExt;
    with_source(
        &[source_record("u1", "user", json!("=1,\"λ\"\nsecond"))],
        |fixture, dir| {
            let invoke = |args: &[&str]| {
                command(fixture)
                    .args(args)
                    .env("PATH", dir)
                    .env("OUT", dir.join("received"))
                    .env("TMPDIR", dir)
                    .output()
                    .unwrap()
            };
            let run = |args: &[&str]| {
                let out = invoke(args);
                assert!(out.status.success(), "{args:?} {out:?}");
                String::from_utf8(out.stdout).unwrap()
            };
            let csv = run(&["messages", "--format", "csv"]);
            assert_eq!(
                csv,
                "session_id,message_id,role,timestamp,text\r\n\"claude-code:stored\",\"claude-code:u1\",user,2026-03-01T10:00:00Z,\"'=1,\"\"λ\"\"\nsecond\"\r\n"
            );
            let selected = run(&["messages", "--fields", "role,id", "--format", "csv"]);
            assert_eq!(
                selected,
                "\"role\",\"id\"\r\n\"user\",\"claude-code:u1\"\r\n"
            );
            assert_eq!(
                run(&["messages | fields role,id", "--format", "csv"]),
                selected
            );
            let session = "session:claude-code:stored";
            let citation = run(&[session, "read", "--format", "citation"]);
            assert!(
                citation.contains("<span:block:claude-code:u1#0#b=0-14> b3:"),
                "{citation}"
            );
            let failed = invoke(&[session, "read", "--to", "clipboard"]);
            assert!(!failed.status.success());
            let diagnostic = String::from_utf8(failed.stderr).unwrap();
            for name in ["wl-copy", "xclip", "pbcopy"] {
                assert!(diagnostic.contains(name), "{diagnostic}");
            }
            for (helper, script) in [
                (
                    "wl-copy",
                    "while IFS= read -r line; do printf '%s\\n' \"$line\"; done > \"$OUT\"",
                ),
                ("xdg-open", "printf '%s' \"$1\" > \"$OUT\""),
            ] {
                let path = dir.join(helper);
                std::fs::write(&path, format!("#!/bin/sh\n{script}\n")).unwrap();
                std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700)).unwrap();
            }
            run(&[session, "read", "--format", "citation", "--to", "clipboard"]);
            assert_eq!(
                std::fs::read_to_string(dir.join("received")).unwrap(),
                citation
            );
            run(&[session, "read", "--to", "browser"]);
            let opened = std::fs::read_to_string(dir.join("received")).unwrap();
            let html = std::fs::read_to_string(opened).unwrap();
            let file = dir.join("report.html");
            run(&[session, "read", "--to", file.to_str().unwrap()]);
            assert_eq!(html, std::fs::read_to_string(file).unwrap());
            assert!(
                html.starts_with("<!doctype html>")
                    && html.contains("second")
                    && html.contains("</body></html>")
            );
        },
    );
}

#[test]
fn portable_csv_follows_pages_with_one_header() {
    with_source(
        &[
            source_record("a", "user", json!("alpha")),
            source_record("b", "assistant", json!("beta")),
        ],
        |fixture, dir| {
            let file = dir.join("rows.csv");
            let out = cli(
                fixture,
                &[
                    "messages | sort by id | fields role,id",
                    "--page-size",
                    "1",
                    "--to",
                    file.to_str().unwrap(),
                ],
            );
            assert!(out.status.success(), "{out:?}");
            assert_eq!(
                std::fs::read_to_string(file).unwrap(),
                "\"role\",\"id\"\r\n\"user\",\"claude-code:a\"\r\n\"assistant\",\"claude-code:b\"\r\n"
            );
        },
    );
}
