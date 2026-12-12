use super::*;
use polylogue_model::{Block, SessionId, ToolOutcome};
use serde_json::json;
use std::{fs, io::Write};

#[test]
fn pi_capture_resumes_a_growing_session_with_a_waiting_result() {
    let home = ClaudeHome::new();
    let path = home
        .home
        .join(".pi/agent/sessions/--example--/sample.jsonl");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let prefix = concat!(
        "{\"type\":\"session\",\"id\":\"sample\",\"version\":3,\"timestamp\":\"2026-12-01T12:00:00Z\",\"cwd\":\"/example\"}\n",
        "{\"type\":\"message\",\"id\":\"10000001\",\"parentId\":null,\"message\":{\"role\":\"user\",\"content\":\"Read the sample.\"}}\n",
        "{\"type\":\"message\",\"id\":\"10000002\",\"parentId\":\"10000001\",\"message\":{\"role\":\"assistant\",\"content\":[{\"type\":\"toolCall\",\"id\":\"fixture-call\",\"name\":\"read\",\"arguments\":{\"path\":\"sample.txt\"}}]}}\n",
        "{\"type\":\"label\",\"id\":\"10000003\",\"parentId\":\"10000002\",\"targetId\":\"10000002\",\"label\":\"checkpoint\"}\n",
    );
    let result = concat!(
        "{\"type\":\"message\",\"id\":\"10000004\",\"parentId\":\"10000003\",",
        "\"message\":{\"role\":\"toolResult\",\"toolCallId\":\"fixture-call\",\"toolName\":\"read\",",
        "\"content\":[{\"type\":\"text\",\"text\":\"Sample body.\"}],\"isError\":false}}\n",
    );
    let (initial, tail) = result.split_at(result.len() / 2);
    fs::write(&path, format!("{prefix}{initial}")).unwrap();
    let id = SessionId::parse("pi:sample").unwrap();
    let calls = "SELECT call_id, path, outcome FROM v1_tool_calls WHERE session = 'pi:sample'";
    let chain = {
        let (mut engine, _lock) = crate::import::tests::engine(&home, 1024);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{pass:?}");
        let reader = engine.reads.reader().unwrap();
        let input = engine.capture.location_id(&path);
        let progress = reader.latest_chain(&input).unwrap().unwrap();
        assert_eq!(progress.stored, (prefix.len() + initial.len()) as u64);
        assert_eq!(progress.state.parsed_to(), prefix.len() as u64);
        assert_eq!(
            reader.query(calls, &[]).unwrap(),
            [json!({"call_id":"fixture-call","path":"sample.txt","outcome":"unknown"})],
        );
        progress.chain
    };

    fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap()
        .write_all(tail.as_bytes())
        .unwrap();
    let (mut engine, _lock) = crate::import::tests::engine(&home, 1024);
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert_eq!(pass.bytes_stored, tail.len() as u64);
    let reader = engine.reads.reader().unwrap();
    let input = engine.capture.location_id(&path);
    let progress = reader.latest_chain(&input).unwrap().unwrap();
    let full = format!("{prefix}{result}");
    assert_eq!(progress.chain, chain);
    assert_eq!(progress.state.parsed_to(), full.len() as u64);
    assert_eq!(
        reader
            .stored_range(&input, chain, 0, progress.stored, &engine.blobs)
            .unwrap(),
        full.as_bytes(),
    );
    let messages = reader.messages(&id, false).unwrap();
    let complete = messages
        .iter()
        .find(|m| m.id.native().as_str() == "sample:10000004")
        .unwrap();
    assert_eq!(
        complete.parent.as_ref().unwrap().native().as_str(),
        "sample:10000002"
    );
    assert!(matches!(
        complete.blocks.as_slice(),
        [Block::ToolResult { output: Some(text), outcome: ToolOutcome::Ok, .. }] if text == "Sample body."
    ));
    assert_eq!(
        reader.query(calls, &[]).unwrap(),
        [json!({"call_id":"fixture-call","path":"sample.txt","outcome":"ok"})],
    );
}
