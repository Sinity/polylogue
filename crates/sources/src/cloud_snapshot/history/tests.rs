use crate::cloud_snapshot::open;
use polylogue_model::cloud::{CLOUD_RECORD_EVENT, OpenTurn, RecordFile};
use polylogue_model::{
    Block, ErrorReason, Json, Output, PromptKind, RecordCounts, ToolAction, ToolOutcome,
    UnknownReason, WrittenBy,
};
use serde_json::json;
use std::path::Path;

const THREAD: &str = "019b8d99-6900-7000-8000-0000000000a1";
const TURN: &str = "019b8d99-6900-7000-8000-0000000000b1";
const LATER: &str = "019b8d99-6900-7000-8000-0000000000b2";
/// 2026-12-20T10:00:00Z.
const START: i64 = 1_797_760_800_000;

fn history(turns: Json, items: Json) -> Json {
    json!({
        "schema": "codex-typed-history/1",
        "provider": "codex",
        "session_id": THREAD,
        "version": "rust-v0.180.0",
        "turns": turns,
        "items": items,
    })
}

fn turn(id: &str, status: &str, seconds: i64, end: Option<i64>) -> Json {
    json!({
        "id": id,
        "status": status,
        "started_at": START / 1000 + seconds,
        "completed_at": end.map(|end| START / 1000 + end),
        "duration_ms": end.map(|end| (end - seconds) * 1000),
        "error": null,
    })
}

/// An entry of `TURN` that began and ended these milliseconds after `START`.
fn entry(started: i64, completed: Option<i64>, item: Json) -> Json {
    json!({
        "turn_id": TURN,
        "started_at_ms": START + started,
        "completed_at_ms": completed.map(|completed| START + completed),
        "item": item,
    })
}

fn command(id: &str, output: Json, exit_code: Json, status: &str) -> Json {
    json!({
        "type": "command", "id": id, "command": "cargo test -p tasks", "cwd": "/workspace/app",
        "output": output, "duration_ms": 1500, "exit_code": exit_code, "source": "Agent",
        "status": status,
    })
}

fn parse(bytes: &[u8]) -> (Output, RecordCounts) {
    let path = format!("/d/codex/{THREAD}/2026-12-20.jsonl");
    let mut parser = open(Path::new(&path)).expect("a place for a record");
    let step = crate::export::fixture::parse(&mut parser, bytes).expect("a readable record");
    (step.output, step.counts)
}

fn read(history: &Json) -> Output {
    parse(history.to_string().as_bytes()).0
}

type ThreadMessage<'a> = (u64, String, Option<i64>, WrittenBy, &'a [Block]);

/// The messages by their names in the thread, each with its place, its time
/// after `START`, who wrote it and its blocks.
fn messages(output: &Output) -> Vec<ThreadMessage<'_>> {
    let session = format!("{}:{THREAD}#", THREAD.len());
    let messages = output.messages.iter().map(|row| {
        let message = &row.message;
        let name = message.id.native().as_str().strip_prefix(&session);
        (
            row.attributes.order.expect("a place in the list"),
            name.expect("an ID in the thread").to_owned(),
            message.at.map(|at| at.unix_ms() - START),
            WrittenBy::of(message),
            message.blocks.as_slice(),
        )
    });
    messages.collect()
}

fn events(output: &Output) -> Vec<(&str, Option<&str>, &Json)> {
    let events = output.events.iter().map(|row| {
        let after = row.event.after.as_ref();
        (
            row.event.kind.as_str(),
            after.and_then(|after| after.native().as_str().split_once('#').map(|id| id.1)),
            &row.event.data,
        )
    });
    events.collect()
}

fn file(output: &Output) -> RecordFile {
    let event = output
        .events
        .iter()
        .find(|row| row.event.kind == CLOUD_RECORD_EVENT)
        .expect("what the file is");
    RecordFile::of_event(&event.event.data).expect("a readable record event")
}

#[test]
fn the_order_is_the_lists_and_the_times_are_kept_as_they_are() {
    let history = history(
        json!([turn(TURN, "Completed", 0, Some(9))]),
        json!([
            entry(
                0,
                Some(0),
                json!({
                    "type": "user", "id": "item-1", "client_id": "client-1",
                    "content": [
                        {"text": "Fix the failing test."},
                        {"image": "omitted"},
                        {"name": "tests.md", "path": "docs/tests.md"},
                    ],
                })
            ),
            entry(
                8_000,
                Some(8_500),
                json!({
                    "type": "assistant", "id": "item-2", "text": "I am looking at the test.",
                    "phase": "Commentary",
                })
            ),
            entry(
                3_000,
                Some(4_500),
                command("item-3", json!("2 passed\n"), json!(0), "Completed")
            ),
            entry(
                2_000,
                Some(2_000),
                json!({"type": "not_exported", "id": "item-4"})
            ),
            entry(
                5_000,
                Some(5_100),
                json!({
                    "type": "file_change", "id": "item-5", "status": "Completed",
                    "changes": [{"kind": "update", "to": null, "path": "src/list.rs", "diff": "+x\n"}],
                })
            ),
            entry(
                8_600,
                Some(9_000),
                json!({
                    "type": "assistant", "id": "item-6", "text": "The test passes now.",
                    "phase": "FinalAnswer",
                })
            ),
        ]),
    );
    let output = read(&history);
    let told: Vec<_> = messages(&output)
        .into_iter()
        .map(|(place, name, at, by, _)| (place, name, at, by))
        .collect();
    let named = |name: &str| format!("{TURN}/{name}");
    assert_eq!(
        told,
        [
            (0, named("item-1"), Some(0), WrittenBy::Human),
            (2, named("item-2"), Some(8_000), WrittenBy::Model),
            (4, named("item-3"), Some(3_000), WrittenBy::Model),
            (5, named("item-3/result"), Some(4_500), WrittenBy::Tool),
            (6, named("item-4"), Some(2_000), WrittenBy::Model),
            (8, named("item-5"), Some(5_000), WrittenBy::Model),
            (9, named("item-5/result"), Some(5_100), WrittenBy::Tool),
            (10, named("item-6"), Some(8_600), WrittenBy::Model),
        ]
    );

    let row = |name: &str| {
        let at = told.iter().position(|(_, id, ..)| *id == named(name));
        &output.messages[at.unwrap()].message
    };
    let user = row("item-1");
    assert_eq!(user.prompt_kind, Some(PromptKind::Prose));
    assert_eq!(user.blocks[0].text(), Some("Fix the failing test."));
    assert_eq!(
        user.blocks[1].omission(),
        Some(("image", "left out of the history"))
    );
    assert_eq!(
        user.blocks[2],
        Block::Other {
            type_name: "mention".into(),
            data: json!({"name": "tests.md", "path": "docs/tests.md"}),
        }
    );
    let phase = |name: &str| row(name).production.phase.as_deref();
    assert_eq!(phase("item-2"), Some("commentary"));
    assert_eq!(phase("item-6"), Some("final_answer"));

    let Block::ToolCall {
        call_id,
        action,
        input,
        command,
        ..
    } = &row("item-3").blocks[0]
    else {
        panic!("a command is a call");
    };
    assert_eq!(call_id.as_deref(), Some("item-3"));
    assert_eq!(*action, ToolAction::Shell);
    assert_eq!(command.as_deref(), Some("cargo test -p tasks"));
    assert_eq!(
        *input,
        json!({"command": "cargo test -p tasks", "cwd": "/workspace/app"})
    );
    assert_eq!(row("item-3").attrs["source"], "Agent");
    let [
        Block::ToolResult {
            call_id,
            outcome,
            output: text,
            reported_duration_ms,
            ..
        },
    ] = row("item-3/result").blocks.as_slice()
    else {
        panic!("one result: {:?}", row("item-3/result").blocks);
    };
    assert_eq!(call_id.as_deref(), Some("item-3"));
    assert_eq!(*outcome, ToolOutcome::ExitZero);
    assert_eq!(text.as_deref(), Some("2 passed\n"));
    assert_eq!(*reported_duration_ms, Some(1500));

    // Reasoning is there, and what it said is not.
    assert!(matches!(
        row("item-4").blocks.as_slice(),
        [Block::Thinking {
            text: None,
            summary: None,
            ..
        }]
    ));
    let Block::ToolCall { path, action, .. } = &row("item-5").blocks[0] else {
        panic!("a change is a call");
    };
    assert_eq!(path.as_deref(), Some("src/list.rs"));
    assert_eq!(*action, ToolAction::FileEdit);

    // Nothing says which model answered or what it cost.
    for row in &output.messages {
        assert_eq!(row.message.model, None);
        assert_eq!(row.message.usage, Default::default());
    }
}

#[test]
fn a_missing_output_is_told_from_an_empty_one() {
    let entries = json!([
        entry(
            0,
            Some(10),
            command("empty", json!(""), json!(0), "Completed")
        ),
        entry(
            20,
            Some(30),
            command("missing", json!(null), json!(0), "Completed")
        ),
        entry(
            40,
            Some(50),
            command(
                "failed",
                json!("error: no such test\n"),
                json!(101),
                "Failed"
            )
        ),
        entry(
            60,
            Some(70),
            command("declined", json!(null), json!(null), "Declined")
        ),
    ]);
    let output = read(&history(json!([]), entries));
    let results: Vec<_> = output
        .messages
        .iter()
        .filter_map(|row| match row.message.blocks.as_slice() {
            [
                Block::ToolResult {
                    call_id,
                    outcome,
                    output,
                    ..
                },
                rest @ ..,
            ] => Some((
                call_id.as_deref()?,
                outcome.clone(),
                output.as_deref(),
                rest.iter().find_map(Block::omission),
            )),
            _ => None,
        })
        .collect();
    let lacking = Some(("command output", "not supplied by the provider"));
    let error = |reason| ToolOutcome::Error {
        reason: Some(reason),
    };
    assert_eq!(
        results,
        [
            ("empty", ToolOutcome::ExitZero, Some(""), None),
            ("missing", ToolOutcome::ExitZero, None, lacking),
            (
                "failed",
                error(ErrorReason::ExitCode(101)),
                Some("error: no such test\n"),
                None
            ),
            (
                "declined",
                error(ErrorReason::Denied("declined".into())),
                None,
                lacking
            ),
        ]
    );
}

#[test]
fn a_turn_that_goes_on_has_no_end() {
    let running = history(
        json!([
            turn(TURN, "Completed", 0, Some(5)),
            turn(LATER, "InProgress", 6, None),
        ]),
        json!([
            entry(0, Some(0), json!({"type": "user", "id": "ask", "content": [{"text": "Go on."}]})),
            entry(100, Some(200), json!({"type": "assistant", "id": "answer", "text": "Done."})),
            {
                "turn_id": LATER, "started_at_ms": START + 6_000, "completed_at_ms": null,
                "item": command("build", json!(null), json!(null), "InProgress"),
            },
        ]),
    );
    let output = read(&running);
    assert_eq!(
        file(&output).open_turns,
        [OpenTurn {
            turn_id: LATER.into(),
            status: Some("in_progress".into()),
        }]
    );
    assert!(file(&output).is_running());
    let answer = format!("{TURN}/answer");
    let turns: Vec<_> = events(&output)
        .into_iter()
        .filter(|(kind, ..)| *kind != CLOUD_RECORD_EVENT)
        .map(|(kind, after, data)| (kind, after, data["turn_id"].as_str().unwrap()))
        .collect();
    assert_eq!(
        turns,
        [
            ("task_started", None, TURN),
            ("task_complete", Some(answer.as_str()), TURN),
            ("task_started", Some(answer.as_str()), LATER),
        ]
    );
    // The command has no result yet, and is not one that went on alone.
    assert_eq!(output.messages.len(), 3);
    let [reading] = output.background.as_slice() else {
        panic!("one reading of the command");
    };
    assert!(reading.of_item);
    assert_eq!(
        reading.outcome,
        ToolOutcome::Unknown {
            reason: UnknownReason::StillRunning
        }
    );
}

#[test]
fn a_turn_ends_as_its_status_says() {
    for (status, kind, data) in [
        ("Completed", "task_complete", "completed"),
        ("Failed", "task_complete", "failed"),
        ("Interrupted", "turn_aborted", "interrupted"),
    ] {
        let mut ended = turn(TURN, status, 0, Some(3));
        ended["error"] = "the connection was lost".into();
        let output = read(&history(json!([ended]), json!([])));
        let end = events(&output)
            .into_iter()
            .find(|(found, ..)| *found == kind)
            .unwrap_or_else(|| panic!("{status} ends the turn"));
        assert_eq!(end.2["status"], data);
        assert_eq!(end.2["error"], "the connection was lost");
        assert!(!file(&output).is_running());
    }
}

/// What has no ID is found again by its turn, its times and its place among
/// those that share them, wherever in the list it is.
#[test]
fn an_unsupported_entry_is_a_gap_found_again_at_another_place() {
    let gap = |category: Option<&str>| {
        let mut gap = entry(500, Some(700), json!({"type": "unsupported"}));
        if let Some(category) = category {
            gap["unsupported_category"] = category.into();
        }
        gap
    };
    let said = |id: &str, text: &str| {
        entry(
            0,
            Some(1),
            json!({"type": "assistant", "id": id, "text": text}),
        )
    };
    let first = read(&history(
        json!([]),
        json!([
            said("a", "One."),
            gap(Some("mcp")),
            gap(None),
            gap(Some("compaction"))
        ]),
    ));
    let gaps = |output: &Output| -> Vec<_> {
        let gaps = output.messages.iter().filter_map(|row| {
            let [block] = row.message.blocks.as_slice() else {
                return None;
            };
            let (what, _) = block.omission()?;
            assert_eq!(WrittenBy::of(&row.message), WrittenBy::Harness);
            Some((row.message.id.clone(), what.to_owned()))
        });
        gaps.collect()
    };
    let found = gaps(&first);
    let whats: Vec<_> = found.iter().map(|(_, what)| what.as_str()).collect();
    assert_eq!(whats, ["MCP tool call", "item"]);
    assert_ne!(found[0].0, found[1].0);

    // The boundary follows what came before it, and has no summary.
    let boundary = |output: &Output| {
        let row = output
            .events
            .iter()
            .find(|row| row.event.kind == "compaction")
            .expect("a compaction");
        let data: polylogue_model::CompactionBoundary =
            serde_json::from_value(row.event.data.clone()).unwrap();
        assert_eq!(data, Default::default());
        assert_eq!(
            row.event.after.as_ref(),
            Some(&output.messages.last().unwrap().message.id)
        );
        row.id.clone().expect("an identity of its own")
    };
    let shifted = read(&history(
        json!([]),
        json!([
            said("a", "One."),
            said("b", "Two."),
            gap(Some("mcp")),
            gap(None),
            gap(Some("compaction")),
        ]),
    ));
    assert_eq!(gaps(&shifted), found);
    assert_eq!(boundary(&shifted), boundary(&first));
}

#[test]
fn a_record_ends_with_or_without_a_newline() {
    let history = history(
        json!([turn(TURN, "Completed", 0, Some(1))]),
        json!([entry(
            0,
            Some(1),
            json!({"type": "assistant", "id": "a", "text": "Done."})
        )]),
    )
    .to_string();
    let (without, counts) = parse(history.as_bytes());
    assert_eq!(without.messages.len(), 1);
    assert_eq!(
        counts.unreadable,
        Default::default(),
        "nothing is unreadable"
    );
    let (with, _) = parse(format!("{history}\n").as_bytes());
    assert_eq!(with.messages, without.messages);
}

/// The names of the lists and of the format can come in any order.
#[test]
fn the_format_is_found_wherever_the_file_names_it() {
    let last = format!(
        "{{\"items\":[{}],\"turns\":[],\"session_id\":\"{THREAD}\",\"provider\":\"codex\",\
         \"schema\":\"codex-typed-history/1\"}}",
        entry(
            0,
            Some(1),
            json!({"type": "assistant", "id": "a", "text": "Done."})
        )
    );
    let (output, _) = parse(last.as_bytes());
    assert_eq!(output.messages.len(), 1);
    assert_eq!(
        file(&output).schema.as_deref(),
        Some("codex-typed-history/1")
    );
}

#[test]
fn a_record_of_another_session_or_format_is_named_and_not_read() {
    let answer = entry(
        0,
        Some(1),
        json!({"type": "assistant", "id": "a", "text": "Done."}),
    );
    let mut other = history(json!([]), json!([answer]));
    other["session_id"] = "019b8d99-6900-7000-8000-0000000000ff".into();
    let mut later = history(json!([]), json!([answer]));
    later["schema"] = "codex-opaque-tools/1".into();
    for (record, schema, unread) in [
        (
            other.to_string(),
            Some("codex-typed-history/1"),
            "it says it is a record of codex:019b8d99-6900-7000-8000-0000000000ff",
        ),
        (
            later.to_string(),
            Some("codex-opaque-tools/1"),
            "a format this build does not read",
        ),
        (
            "{\"type\":\"thread.started\"}\n{\"type\":\"turn.started\"}\n".to_owned(),
            None,
            "it names no format",
        ),
    ] {
        let (output, counts) = parse(record.as_bytes());
        assert!(output.messages.is_empty());
        let file = file(&output);
        assert_eq!(file.name, "2026-12-20.jsonl");
        assert_eq!(file.schema.as_deref(), schema);
        assert_eq!(file.unread.as_deref(), Some(unread));
        // The session is there, and nothing of it failed.
        assert_eq!(output.sessions.len(), 1);
        assert_eq!(counts.unreadable, Default::default());
    }
}

#[test]
fn exec_stream_keeps_first_item_order_and_replaces_a_command_start_with_its_result() {
    let stream = format!(
        r#"{{"type":"thread.started","thread_id":"{THREAD}"}}
{{"type":"turn.started"}}
{{"type":"item.started","item":{{"id":"item_0","type":"command_execution","command":"pwd","status":"in_progress"}}}}
{{"type":"item.completed","item":{{"id":"item_1","type":"agent_message","text":"Checking the directory."}}}}
{{"type":"item.completed","item":{{"id":"item_0","type":"command_execution","command":"pwd","status":"completed","exit_code":0,"aggregated_output":"/work"}}}}
{{"type":"turn.completed","usage":{{"input_tokens":84,"output_tokens":3}}}}
"#
    );
    let (output, _) = parse(stream.as_bytes());
    assert_eq!(output.messages.len(), 3);
    assert!(
        matches!(&output.messages[0].message.blocks[..],[Block::ToolCall{command:Some(command),..}] if command=="pwd")
    );
    assert!(
        matches!(&output.messages[1].message.blocks[..],[Block::ToolResult{output:Some(text),..}] if text=="/work")
    );
    assert!(
        matches!(&output.messages[2].message.blocks[..],[Block::Text{text}] if text=="Checking the directory.")
    );
    assert!(output.messages.iter().all(|row| row.message.at.is_none()));
    let other = stream.replace(THREAD, "019b8d99-6900-7000-8000-0000000000ff");
    let (output, _) = parse(other.as_bytes());
    assert!(output.messages.is_empty());
    assert_eq!(
        file(&output).unread.as_deref(),
        Some("the stream names another thread")
    );
}
