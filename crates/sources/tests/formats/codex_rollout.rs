//! Codex rollout knowledge from the Python version's
//! `test_parsers_codex.py` and `test_codex_event_stream_contract.py`.

use crate::support::{blocks, jsonl, messages, parse, sessions};
use polylogue_model::Block;
use serde_json::{Value, json};
use std::path::Path;

const PATH: &str = ".codex/sessions/2026/03/01/rollout-2026-03-01T10-00-00-019a0000-0000-7000-8000-000000000001.jsonl";
const SID: &str = "019a0000-0000-7000-8000-000000000001";

fn record(kind: &str, payload: Value) -> Value {
    json!({"timestamp": "2026-03-01T10:00:01.000Z", "type": kind, "payload": payload})
}

fn meta(extra: Value) -> Value {
    let mut p = json!({"id": SID, "timestamp": "2026-03-01T10:00:00.000Z", "cwd": "/work",
        "originator": "codex_cli_rs", "cli_version": "0.160.0"});
    p.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    record("session_meta", p)
}

fn call(id: &str, name: &str) -> Value {
    record(
        "response_item",
        json!({"type": "function_call", "name": name,
        "arguments": r#"{"cmd":"ls"}"#, "call_id": id}),
    )
}

fn output(id: &str, text: &str) -> Value {
    record(
        "response_item",
        json!({"type": "function_call_output", "call_id": id, "output": text}),
    )
}

fn user(text: &str) -> Value {
    record(
        "response_item",
        json!({"type": "message", "role": "user",
        "content": [{"type": "input_text", "text": text}]}),
    )
}

fn run(records: &[Value]) -> Value {
    parse("codex", PATH, &jsonl(records))
}

/// The outcome of one `exec_command` call whose output is `text`.
fn outcome(text: &str) -> Value {
    let p = run(&[
        meta(json!({})),
        call("c1", "exec_command"),
        output("c1", text),
    ]);
    blocks(&p)
        .into_iter()
        .find(|b| b["type"] == "tool_result")
        .unwrap()["outcome"]
        .clone()
}

#[test]
fn exec_output_header_gives_the_exit_code() {
    assert_eq!(
        outcome("Chunk ID: a\nWall time: 1.0 seconds\nProcess exited with code 0\nOutput:\nok"),
        json!({"kind": "exit_zero"})
    );
    assert_eq!(
        outcome("Chunk ID: a\nWall time: 1.0 seconds\nProcess exited with code 2\nOutput:\nfail"),
        json!({"kind": "error", "reason": {"kind": "exit_code", "detail": 2}})
    );
    assert_eq!(
        outcome("Exit code: 1\nWall time: 1s\nOutput:\nx"),
        json!({"kind": "error", "reason": {"kind": "exit_code", "detail": 1}})
    );
}

#[test]
fn exit_wording_inside_the_command_output_is_not_the_exit_status() {
    let text = "Chunk ID: abc123\nWall time: 5.0 seconds\nProcess exited with code 0\n\
                Output:\n##[error]Process completed with exit code 1.\nsome CI log tail\n";
    assert_eq!(outcome(text), json!({"kind": "exit_zero"}));
    // No header at all: the marker in the output decides nothing.
    let text = "Chunk ID: a\nWall time: 1.0 seconds\nOutput:\nProcess exited with code 1\n";
    assert_eq!(outcome(text)["kind"], "unknown");
    assert_eq!(
        outcome("The log says: Process exited with code 1")["kind"],
        "unknown"
    );
}

#[test]
fn a_still_running_command_has_no_verdict_yet() {
    assert_eq!(
        outcome(
            "Chunk ID: a\nWall time: 10.0 seconds\nProcess running with session ID 5\nOutput:\nwait"
        ),
        json!({"kind": "unknown", "reason": "running_in_background"})
    );
}

#[test]
fn repeated_polls_keep_the_background_result_on_the_starting_call() {
    for (start, poll, args, running, terminal, expected) in [
        (
            "exec_command",
            "write_stdin",
            json!({"session_id": 31337, "chars": ""}),
            "Process running with session ID 31337",
            "Process exited with code 7",
            json!({"kind": "error", "reason": {"kind": "exit_code", "detail": 7}}),
        ),
        (
            "exec",
            "wait",
            json!({"cell_id": "4"}),
            "Script running with cell ID 4",
            "Script failed",
            json!({"kind": "error"}),
        ),
    ] {
        let poll_call = |id| {
            let mut call = call(id, poll);
            call["payload"]["arguments"] = json!(args.to_string());
            call
        };
        let p = run(&[
            meta(json!({})),
            call("start", start),
            output("start", running),
            poll_call("intermediate"),
            output("intermediate", running),
            poll_call("terminal"),
            output("terminal", terminal),
        ]);
        let updates = p["output"]["background"].as_array().unwrap();
        assert_eq!(updates.len(), 1);
        assert_eq!(updates[0]["call_id"], "start");
        assert_eq!(updates[0]["outcome"], expected);
        let result = blocks(&p)
            .into_iter()
            .find(|b| b["type"] == "tool_result" && b["call_id"] == "intermediate")
            .unwrap();
        assert_eq!(
            result["outcome"],
            json!({"kind": "unknown", "reason": "running_in_background"})
        );
    }
}

const INLINE_PNG: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2ioAAAAASUVORK5CYII=";

fn image_prompt(id: &str) -> Value {
    let mut item = user("image probe");
    item["payload"]["id"] = json!(id);
    item["payload"]["content"]
        .as_array_mut()
        .unwrap()
        .push(json!({"type": "input_image", "image_url": INLINE_PNG}));
    item
}

#[test]
fn prompt_mirrors_keep_inline_images_in_both_orders_across_appends() {
    let event = record(
        "event_msg",
        json!({"type": "user_message", "message": "image probe", "images": []}),
    );
    let item = image_prompt("prompt-item");
    let origin = polylogue_sources::origin::by_name("codex").unwrap();
    let parser = (origin.open)(Path::new(PATH)).unwrap();
    for (first, second) in [(event.clone(), item.clone()), (item, event)] {
        let header = meta(json!({}));
        let all = jsonl(&[header.clone(), first.clone(), second.clone()]);
        let prefix = jsonl(&[header, first]);
        let ([whole], _) = parser
            .steps(None, &all, 0, false)
            .map(|(steps, state)| (<[_; 1]>::try_from(steps).expect("one step"), state))
            .unwrap();
        let ([before], state) = parser
            .steps(None, &prefix, 0, false)
            .map(|(steps, state)| (<[_; 1]>::try_from(steps).expect("one step"), state))
            .unwrap();
        let ([after], _) = parser
            .steps(Some(&state), &jsonl(&[second]), before.consumed, false)
            .map(|(steps, state)| (<[_; 1]>::try_from(steps).expect("one step"), state))
            .unwrap();

        assert_eq!(whole.output.messages.len(), 1);
        let rich = &whole.output.messages[0];
        assert!(matches!(
            rich.message.blocks.as_slice(),
            [Block::Text { text }, Block::Image(image)]
                if text == "image probe" && image.media_type.as_deref() == Some("image/png")
        ));
        assert_eq!(whole.output.blobs.len(), 1);
        let blob = &whole.output.blobs[0];
        assert_eq!(blob.size, 68);
        assert!(blob.bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

        assert_eq!(before.output.messages.len(), 1);
        let first_row = &before.output.messages[0];
        if before.output.blobs.is_empty() {
            // A mirror appended after a visible prompt updates the same row.
            assert_eq!(rich.message.id, first_row.message.id);
            assert_eq!(rich.offset, first_row.offset);
            assert_eq!(after.output.messages, whole.output.messages);
            assert_eq!(after.output.blobs, whole.output.blobs);
        } else {
            assert_eq!(rich, first_row);
            assert!(after.output.messages.is_empty());
            assert!(after.output.blobs.is_empty());
        }
    }
}

/// The local images a prompt names are attachments of that prompt: a
/// standalone event's `local_images` and a typed `local_image` part each
/// give an image referring to the path. When the mirrored item carries the
/// same image inline, the path names that image rather than adding another.
#[test]
fn local_images_are_attachments_of_their_prompt() {
    let event = |local: Value| {
        record(
            "event_msg",
            json!({"type": "user_message", "message": "image probe", "images": [], "local_images": local}),
        )
    };
    let image_urls = |p: &Value| -> Vec<(Value, bool)> {
        blocks(p)
            .into_iter()
            .filter(|b| b["type"] == "image")
            .map(|b| {
                (
                    b["url"].clone(),
                    b.get("blob").is_some_and(|v| !v.is_null()),
                )
            })
            .collect()
    };
    let alone = run(&[
        meta(json!({})),
        event(json!(["shot.png", {"path": "/work/b.png"}])),
    ]);
    assert_eq!(
        image_urls(&alone),
        [(json!("shot.png"), false), (json!("/work/b.png"), false)]
    );
    let mut typed = user("image probe");
    typed["payload"]["content"]
        .as_array_mut()
        .unwrap()
        .push(json!({"type": "local_image", "path": "/work/c.png"}));
    assert_eq!(
        image_urls(&run(&[meta(json!({})), typed])),
        [(json!("/work/c.png"), false)]
    );
    for order in [false, true] {
        let mut records = vec![event(json!(["shot.png"])), image_prompt("prompt-item")];
        if order {
            records.reverse();
        }
        records.insert(0, meta(json!({})));
        let p = run(&records);
        assert_eq!(messages(&p).len(), 1);
        assert_eq!(
            image_urls(&p),
            [(json!("shot.png"), true)],
            "item first: {order}"
        );
    }
}

#[test]
fn distinct_equal_text_prompts_keep_each_occurrence() {
    let p = run(&[
        meta(json!({})),
        image_prompt("first"),
        image_prompt("second"),
    ]);
    let prompts = messages(&p);
    assert_eq!(prompts.len(), 2);
    assert_eq!(prompts[0]["id"], "codex:first");
    assert_eq!(prompts[1]["id"], "codex:second");
    for prompt in prompts {
        assert_eq!(prompt["blocks"][0]["text"], "image probe");
        assert_eq!(prompt["blocks"][1]["type"], "image");
    }
}

#[test]
fn a_structural_timeout_is_an_error() {
    assert_eq!(
        outcome(r#"{"message": "Wait timed out.", "timed_out": true}"#),
        json!({"kind": "error", "reason": {"kind": "timed_out"}})
    );
}

#[test]
fn json_tool_output_gives_the_exit_code() {
    assert_eq!(
        outcome(r#"{"output":"x","metadata":{"exit_code":0}}"#),
        json!({"kind": "exit_zero"})
    );
    assert_eq!(
        outcome(r#"{"output":"x","metadata":{"exit_code":3}}"#)["reason"]["detail"],
        3
    );
}

/// An output written as a JSON object states its status the same way as
/// the same object written as a string.
#[test]
fn an_object_output_states_its_status_like_its_string_form() {
    let object_outcome = |tool: &str, value: Value| {
        let p = run(&[
            meta(json!({})),
            call("c1", tool),
            record(
                "response_item",
                json!({"type": "function_call_output", "call_id": "c1", "output": value}),
            ),
        ]);
        blocks(&p)
            .into_iter()
            .find(|b| b["type"] == "tool_result")
            .unwrap()["outcome"]
            .clone()
    };
    for value in [
        json!({"output": "x", "metadata": {"exit_code": 3}}),
        json!({"output": "x", "metadata": {"exit_code": 0}}),
        json!({"output": "x", "timed_out": true}),
        json!({"output": "x", "success": false}),
    ] {
        assert_eq!(
            object_outcome("exec_command", value.clone()),
            outcome(&value.to_string()),
            "{value}"
        );
        let zero = value["metadata"]["exit_code"] == json!(0);
        assert_eq!(
            object_outcome("view_image", value.clone())["kind"],
            if zero { "exit_zero" } else { "error" },
            "{value}"
        );
    }
}

#[test]
fn an_unmarked_command_output_is_unknown_not_success() {
    assert_eq!(
        outcome("file.txt"),
        json!({"kind": "unknown", "reason": "status_field_unreadable"})
    );
}

#[test]
fn a_result_before_its_call_still_pairs_by_call_id() {
    let p = run(&[meta(json!({})), output("c9", "early"), call("c9", "shell")]);
    let ids: Vec<_> = blocks(&p).iter().map(|b| b["call_id"].clone()).collect();
    assert_eq!(ids, [json!("c9"), json!("c9")]);
    let mut types: Vec<_> = blocks(&p)
        .iter()
        .map(|b| b["type"].as_str().unwrap().to_owned())
        .collect();
    types.sort();
    assert_eq!(types, ["tool_call", "tool_result"]);
}

#[test]
fn a_truncated_stream_keeps_the_call_without_a_result() {
    let p = run(&[meta(json!({})), call("c1", "shell")]);
    let b = blocks(&p);
    assert_eq!(b.len(), 1);
    assert_eq!(b[0]["type"], "tool_call");
}

#[test]
fn harness_context_written_as_a_user_message_is_not_typed_by_the_operator() {
    let p = run(&[
        meta(json!({})),
        user("<environment_context>\n<cwd>/w</cwd>\n</environment_context>"),
        user("<user_instructions>do x</user_instructions>"),
        user("real prompt"),
        record(
            "response_item",
            json!({"type": "message", "role": "developer",
            "content": [{"type": "input_text", "text": "dev"}]}),
        ),
    ]);
    let kinds: Vec<_> = messages(&p)
        .iter()
        .map(|m| (m["role"].clone(), m["prompt_kind"].clone()))
        .collect();
    assert_eq!(
        kinds,
        [
            (json!("user"), json!("harness")),
            (json!("user"), json!("harness")),
            (json!("user"), json!("prose")),
            (json!("system"), Value::Null),
        ]
    );
}

#[test]
fn reasoning_is_kept_as_summary_text_raw_text_or_a_redacted_mark() {
    let p = run(&[
        meta(json!({})),
        record(
            "response_item",
            json!({"type": "reasoning", "id": "rs1",
            "summary": [{"type": "summary_text", "text": "Sum"}], "encrypted_content": "gAAA"}),
        ),
        record(
            "response_item",
            json!({"type": "reasoning", "id": "rs2", "summary": [], "encrypted_content": "gBBB"}),
        ),
        record(
            "response_item",
            json!({"type": "reasoning", "id": "rs3", "summary": [],
            "content": [{"type": "reasoning_text", "text": "raw"}]}),
        ),
    ]);
    let b = blocks(&p);
    assert_eq!(
        *b[0],
        json!({"type": "thinking", "text": "Sum", "signature": "gAAA"})
    );
    assert_eq!(
        *b[1],
        json!({"type": "thinking", "text": null, "redacted": true, "signature": "gBBB"}),
        "encrypted-only reasoning is still recorded"
    );
    assert_eq!(*b[2], json!({"type": "thinking", "text": "raw"}));
}

#[test]
fn a_fork_names_its_parent_session() {
    let p = run(&[
        meta(json!({"forked_from_id": "019a0000-0000-7000-8000-0000000000ff"})),
        user("hi"),
    ]);
    let links = p["output"]["links"].as_array().unwrap();
    assert_eq!(links.len(), 1);
    assert_eq!(links[0]["kind"], "fork");
    assert_eq!(
        links[0]["parent"],
        "codex:019a0000-0000-7000-8000-0000000000ff"
    );
}

#[test]
fn turn_context_directory_changes_join_the_session_directories_in_order() {
    let p = run(&[
        meta(json!({})),
        record("turn_context", json!({"cwd": "/a", "model": "gpt-5"})),
        user("x"),
        record("turn_context", json!({"cwd": "/b", "model": "gpt-5"})),
        user("y"),
        record("turn_context", json!({"cwd": "/b", "model": "gpt-5"})),
        record("turn_context", json!({"cwd": "/a", "model": "gpt-5"})),
    ]);
    // Each change is recorded, a return to an earlier directory included;
    // a repeat of the current one is not.
    assert_eq!(sessions(&p)[0]["cwd"], json!(["/work", "/a", "/b", "/a"]));
}

#[test]
fn a_second_session_meta_does_not_open_another_session() {
    let p = run(&[
        meta(json!({})),
        user("a"),
        meta(json!({"id": "019a0000-0000-7000-8000-000000000002"})),
        user("b"),
    ]);
    assert_eq!(sessions(&p).len(), 1);
    let all = messages(&p);
    assert_eq!(all.len(), 2);
    assert!(all.iter().all(|m| m["session"] == format!("codex:{SID}")));
}

#[test]
fn codex_item_without_id_shown_once_after_offset_shift() {
    // Response items carry no `id`. A rewritten rollout with an earlier
    // record added moves every later item to another offset; each keeps
    // its ID, so the session shows it once.
    let ids = |records: &[Value]| -> Vec<String> {
        let parsed = run(records);
        parsed["output"]["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                assert_eq!(row["id_kind"], "content");
                row["message"]["id"].as_str().unwrap().to_owned()
            })
            .collect()
    };
    let before = ids(&[meta(json!({})), user("first"), user("second")]);
    let after = ids(&[
        meta(json!({})),
        user("an earlier prompt"),
        user("first"),
        user("second"),
    ]);
    assert_eq!(before.len(), 2);
    assert_eq!(after[1..], before[..]);
    assert!(before[0].starts_with(&format!("codex:{SID}~user-")));
}

#[test]
fn empty_call_ids_do_not_bind_a_result() {
    let p = run(&[
        meta(json!({})),
        call("", "exec_command"),
        output("", "unrelated"),
    ]);
    let items = blocks(&p);
    assert_eq!(items.len(), 2);
    assert_eq!(items[0]["tool"], "exec_command");
    assert_eq!(items[1]["output"], "unrelated");
    assert!(items.iter().all(|block| block["call_id"].is_null()));
}

#[test]
fn adjacent_prompt_mirrors_a_millisecond_apart_are_one_prompt() {
    let mut event = record(
        "event_msg",
        json!({"type":"user_message","message":"review"}),
    );
    event["timestamp"] = json!("2026-03-01T10:00:01.001Z");
    for pair in [[event.clone(), user("review")], [user("review"), event]] {
        let p = run(&[
            meta(json!({})),
            pair[0].clone(),
            pair[1].clone(),
            user("different"),
        ]);
        let turns = messages(&p);
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0]["blocks"][0]["text"], "review");
        assert_eq!(turns[1]["blocks"][0]["text"], "different");
    }
}

#[test]
fn progressive_reasoning_keeps_the_native_id_and_each_supplied_summary() {
    let reasoning = |text: &str| {
        record(
            "response_item",
            json!({"type":"reasoning","id":"r","summary":[{"type":"summary_text","text":text}]}),
        )
    };
    let p = run(&[
        meta(json!({})),
        reasoning("Read"),
        reasoning("Read the test."),
    ]);
    let rows = messages(&p);
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["id"], "codex:r");
    assert_eq!(rows[1]["id"], "codex:r");
    assert_eq!(rows[0]["blocks"][0]["text"], "Read");
    assert_eq!(rows[1]["blocks"][0]["text"], "Read the test.");
}
