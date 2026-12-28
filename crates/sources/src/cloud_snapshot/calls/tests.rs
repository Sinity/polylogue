use crate::cloud_snapshot::open;
use polylogue_model::cloud::thread;
use polylogue_model::{Block, Json, Output, ToolAction, ToolOutcome, UnknownReason, WrittenBy};
use serde_json::json;
use std::path::Path;

const THREAD: &str = "019b8d99-6900-7000-8000-0000000000a1";
const TURN: &str = "019b8d99-6900-7000-8000-0000000000b1";

fn calls(items: Json) -> Json {
    json!({
        "schema": "codex-mcp-observed/1",
        "provider": "codex",
        "session_id": THREAD,
        "status": "inferred_fields",
        "items": items,
    })
}

fn call(ordinal: u64) -> Json {
    json!({
        "ordinal": ordinal,
        "turn_id": TURN,
        "started_at_ms": 1_797_760_800_000_i64,
        "completed_at_ms": 1_797_760_800_250_i64,
        "category": "mcp",
        "bytes": 512,
        "tool_sha256": "0".repeat(64),
        "server": "tracker",
        "tool": "find_tasks",
        "tool_label": "Find tasks",
        "candidate_id": "call_example_1",
        "arguments": {"query": "open tasks"},
        "content": [{"type": "text", "text": "3 open tasks"}],
        "structured": {"count": 3},
    })
}

fn read(calls: &Json) -> Output {
    let path = format!("/d/codex/{THREAD}/calls.jsonl");
    let mut parser = open(Path::new(&path)).expect("a place for a record");
    crate::export::fixture::parse(&mut parser, calls.to_string().as_bytes())
        .expect("readable calls")
        .output
}

#[test]
fn a_decoded_call_says_that_its_fields_are_inferred() {
    let output = read(&calls(json!([call(4)])));
    let [request, result] = output.messages.as_slice() else {
        panic!("a call and its result");
    };
    // Its place is that of the entry it was decoded from.
    assert_eq!(request.attributes.order, Some(8));
    assert_eq!(result.attributes.order, Some(9));
    for row in [request, result] {
        assert_eq!(row.message.attrs["mapping"], "inferred_fields");
        assert_eq!(row.message.attrs["turn_id"], TURN);
    }
    assert_eq!(request.message.attrs["candidate_id"], "call_example_1");
    assert_eq!(request.message.attrs["tool_label"], "Find tasks");
    let [
        Block::ToolCall {
            call_id,
            tool,
            action,
            input,
            ..
        },
    ] = request.message.blocks.as_slice()
    else {
        panic!("one call");
    };
    assert_eq!(tool.as_deref(), Some("mcp__tracker__find_tasks"));
    assert_eq!(*action, ToolAction::Mcp);
    assert_eq!(*input, json!({"query": "open tasks"}));
    // The guessed ID is no ID of the call.
    assert_ne!(call_id.as_deref(), Some("call_example_1"));
    let [
        Block::ToolResult {
            call_id: answered,
            outcome,
            output: text,
            data,
            ..
        },
    ] = result.message.blocks.as_slice()
    else {
        panic!("one result");
    };
    assert_eq!(answered, call_id);
    assert_eq!(text.as_deref(), Some("3 open tasks"));
    assert_eq!(*data, Some(json!({"count": 3})));
    assert_eq!(
        *outcome,
        ToolOutcome::Unknown {
            reason: UnknownReason::StatusFieldUnreadable
        }
    );
    assert_eq!(WrittenBy::of(&result.message), WrittenBy::Tool);
}

/// The place of an entry is another one in another history, and the call the
/// same.
#[test]
fn a_call_has_one_name_wherever_its_entry_is() {
    let names = |items: Json| -> Vec<String> {
        let output = read(&calls(items));
        let calls = output.messages.iter().step_by(2);
        calls
            .map(|row| row.message.id.native().as_str().to_owned())
            .collect()
    };
    let one = names(json!([call(4)]));
    assert_eq!(names(json!([call(7)])), one);
    // Two equal calls are two.
    let two = names(json!([call(4), call(5)]));
    assert_eq!(two.len(), 2);
    assert_eq!(two[0], one[0]);
    assert_ne!(two[1], one[0]);
    // Both have the stamp of the entries they were decoded from.
    let stamp = thread::stamp(Some(TURN), Some(1_797_760_800_000), Some(1_797_760_800_250));
    let gap = format!("36:{THREAD}#{}", thread::unsupported(&stamp, 1));
    for call in &two {
        assert_eq!(
            thread::stamp_of_call(call),
            thread::stamp_of_unsupported(&gap)
        );
    }
}

#[test]
fn parts_of_a_result_that_are_no_text_are_kept() {
    let mut mixed = call(0);
    mixed["content"] = json!([
        {"type": "text", "text": "See the picture."},
        {"type": "image", "data": "aGVsbG8=", "mimeType": "image/png"},
        {"type": "resource_link", "uri": "tasks://open"},
    ]);
    let output = read(&calls(json!([mixed])));
    let Block::ToolResult {
        output: text,
        attachments,
        data,
        ..
    } = &output.messages[1].message.blocks[0]
    else {
        panic!("a result");
    };
    assert_eq!(text.as_deref(), Some("See the picture."));
    assert_eq!(attachments.len(), 1);
    assert_eq!(attachments[0].media_type.as_deref(), Some("image/png"));
    assert_eq!(output.blobs[0].bytes, b"hello");
    assert_eq!(
        *data,
        Some(json!({
            "content": [{"type": "resource_link", "uri": "tasks://open"}],
            "structured": {"count": 3},
        }))
    );
}

#[test]
fn a_call_that_goes_on_has_no_result() {
    let mut running = call(0);
    running["completed_at_ms"] = Json::Null;
    running["content"] = json!([]);
    running["structured"] = Json::Null;
    assert_eq!(read(&calls(json!([running]))).messages.len(), 1);
}
