use super::*;
use polylogue_model::{ToolOutcome, WrittenBy};
use serde_json::json;

/// The rule as a file found at a location meets it: its first bytes alone.
fn recognize(path: &std::path::Path, head: &[u8]) -> bool {
    super::recognize(path, &crate::document::Head::new(head))
}

fn session(messages: Vec<Json>) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "sessionId": "s1", "projectHash": "abc", "startTime": "2026-03-14T18:01:43.756Z",
        "lastUpdated": "2026-03-14T18:46:59.577Z", "kind": "main", "summary": "Review the code",
        "messages": messages
    }))
    .unwrap()
}

#[test]
fn a_turn_with_a_tool_call_and_its_result() {
    let bytes = session(vec![
        json!({"id": "u1", "timestamp": "2026-03-14T18:01:43.756Z", "type": "user",
               "content": [{"text": "list files"}]}),
        json!({"id": "g1", "timestamp": "2026-03-14T18:01:50Z", "type": "gemini",
               "content": "Listing.", "model": "gemini-3-pro",
               "thoughts": [{"subject": "Plan", "description": "run ls", "timestamp": "x"}],
               "tokens": {"input": 100, "output": 7, "cached": 60, "thoughts": 20, "tool": 0, "total": 127},
               "toolCalls": [{"id": "c1", "name": "run_shell_command", "args": {"command": "ls"},
                              "result": [{"functionResponse": {"id": "c1", "name": "run_shell_command",
                                                               "response": {"output": "a\nb"}}}],
                              "status": "success", "timestamp": "x", "resultDisplay": "a\nb",
                              "displayName": "Shell", "description": "d", "renderOutputAsMarkdown": false}]}),
        json!({"id": "i1", "timestamp": "2026-03-14T18:02:00Z", "type": "info",
               "content": "Request cancelled."}),
        json!({"id": "e1", "type": "error", "content": "Synthetic API error."}),
    ]);
    let step =
        crate::export::fixture::parse(&mut Parse::Export(Box::new(GeminiCli::default())), &bytes)
            .unwrap();
    let msgs: Vec<&Message> = step.output.messages.iter().map(|r| &r.message).collect();
    assert_eq!(msgs[0].text(), "list files");
    assert_eq!(msgs[1].parent.as_ref().unwrap().native().as_str(), "u1");
    assert_eq!(msgs[1].usage.input, Some(40));
    assert_eq!(msgs[1].usage.cached_input, Some(60));
    assert_eq!(msgs[1].usage.output, Some(7));
    assert_eq!(msgs[1].usage.reasoning, Some(20));
    match &msgs[1].blocks[2] {
        Block::ToolCall {
            run_by_script: false,
            call_id,
            tool,
            command,
            action,
            ..
        } => {
            assert_eq!(call_id.as_deref(), Some("c1"));
            assert_eq!(tool.as_deref(), Some("run_shell_command"));
            assert_eq!(command.as_deref(), Some("ls"));
            assert_eq!(*action, polylogue_model::ToolAction::Shell);
        }
        other => panic!("{other:?}"),
    }
    match &msgs[1].blocks[3] {
        Block::ToolResult {
            call_id,
            outcome,
            output,
            ..
        } => {
            assert_eq!(call_id.as_deref(), Some("c1"));
            assert_eq!(*outcome, ToolOutcome::Ok);
            assert_eq!(output.as_deref(), Some("a\nb"));
        }
        other => panic!("{other:?}"),
    }
    let notice = step
        .output
        .events
        .iter()
        .find(|e| e.event.kind == "notice")
        .unwrap();
    assert_eq!(notice.event.after.as_ref().unwrap().native().as_str(), "g1");
    assert_eq!(notice.event.data, json!("Request cancelled."));
    let error = &step
        .output
        .events
        .iter()
        .find(|e| e.event.kind == "api_error")
        .unwrap()
        .event;
    assert_eq!(error.after, notice.event.after);
    assert_eq!(error.at, None);
    let (start, end) = error.range.unwrap();
    let raw: Json = serde_json::from_slice(&bytes[start as usize..end as usize]).unwrap();
    assert_eq!(raw["id"], "e1");
    assert_eq!(
        step.counts.unread_fields,
        std::collections::BTreeMap::from([
            ("gemini.thoughts[].timestamp".into(), 1),
            ("gemini.tokens.tool".into(), 1),
            ("gemini.tokens.total".into(), 1),
            ("gemini.toolCalls[].description".into(), 1),
            ("gemini.toolCalls[].displayName".into(), 1),
            ("gemini.toolCalls[].renderOutputAsMarkdown".into(), 1),
        ])
    );
    assert_eq!(step.counts.records, 5);
}

#[test]
fn cached_above_input_leaves_input_unknown() {
    let bytes = session(vec![
        json!({"id": "g1", "timestamp": "2026-03-14T18:01:50Z",
        "type": "gemini", "content": "ok", "model": "gemini-3-pro",
        "tokens": {"input": 50, "output": 7, "cached": 60}}),
    ]);
    let step =
        crate::export::fixture::parse(&mut Parse::Export(Box::new(GeminiCli::default())), &bytes)
            .unwrap();
    let usage = &step.output.messages[0].message.usage;
    assert_eq!(usage.input, None);
    assert_eq!(usage.cached_input, Some(60));
}

#[test]
fn recognizes_chat_files_only() {
    let p = Path::new("/h/.gemini/tmp/proj/chats/session-1.json");
    assert!(recognize(p, b"{\n  \"sessionId\": \"4ab5\""));
    assert!(!recognize(
        Path::new("/h/.gemini/state.json"),
        b"{\"sessionId\": \"x\""
    ));
    let chats = Path::new("/h/.gemini/tmp/proj/chats/session-1.json");
    assert!(!recognize(chats, b"{\"messages\": []}"));
    assert!(!recognize(chats, b"[{\"sessionId\": \"x\"}]"));
    assert!(!recognize(
        Path::new("/h/.gemini/tmp/proj/chats/session-1.txt"),
        b"{\"sessionId\": \"x\""
    ));
}

#[test]
fn gemini_cli_jsonl_replays_checkpoints_and_repeated_ids_with_exact_ranges() {
    // Gemini CLI v0.45.2 replaces a repeated Map key in its first slot,
    // clears the Map for $set.messages, and cuts at (including) $rewindTo.
    let bytes = concat!(
        "\u{feff}",
        r#"{"sessionId":"sample","projectHash":"before","summary":"Original","directories":["/old"]}"#, "\r\n",
        r#"{"id":"discarded","type":"user","content":"before checkpoint"}"#, "\n",
        r#"{"$set":{"messages":[{"id":"u1","type":"user","content":"checkpoint prompt"}, {"id":"a1","type":"gemini","content":"draft"}, {"id":"u2","type":"user","content":"checkpoint follow-up"}],"projectHash":"after","directories":["/new"]}}"#, "\n",
        "{invalid}\n",
        r#"{"id":"a1","type":"gemini","content":[{"text":"completed answer"}],"tokens":{"input":13,"cached":3}}"#, "\n",
        r#"{"id":"drop","type":"gemini","content":"before rewind"}"#, "\n",
        r#"{"$rewindTo":"drop"}"#, "\n",
        r#"{"id":"notice","type":"info","content":"finished"}"#, "\n",
        r#"{"$set":{"summary":"Updated"}}"#, "\n",
        r#"{"id":"a2","type":"gemini","content":"completed suffix"}"#, "\n",
        r#"{"id":"partial","type":"gemini","content":"cut"#,
    ).as_bytes();
    let path = Path::new(".gemini/tmp/project/chats/parent/sample.jsonl");
    assert!(recognize(
        path,
        crate::document::after_byte_order_mark(&bytes[..64])
    ));
    let step = crate::export::fixture::parse(&mut open(path).unwrap(), bytes).unwrap();
    let session = &step.output.sessions[0];
    assert_eq!(session.id.to_string(), "gemini-cli:sample");
    assert_eq!(session.title.as_ref().unwrap().text, "Updated");
    assert_eq!(session.cwd, ["/new"]);
    let rows = &step.output.messages;
    assert_eq!(rows.len(), 4);
    for (index, (id, text)) in [
        ("u1", "checkpoint prompt"),
        ("a1", "completed answer"),
        ("u2", "checkpoint follow-up"),
        ("a2", "completed suffix"),
    ]
    .into_iter()
    .enumerate()
    {
        let row = &rows[index];
        assert_eq!(row.message.id.native().as_str(), id);
        assert_eq!(row.message.text(), text);
        assert_eq!(
            row.message.parent.as_ref(),
            index.checked_sub(1).map(|i| &rows[i].message.id)
        );
        let raw: Json =
            serde_json::from_slice(&bytes[row.offset as usize..row.end as usize]).unwrap();
        assert_eq!(raw["id"], id);
        assert_eq!(
            crate::document::text_of(raw.get("content")).as_deref(),
            Some(text)
        );
    }
    assert_eq!(rows[1].message.usage.input, Some(10));
    assert_eq!(rows[1].message.usage.cached_input, Some(3));
    assert!(rows[1].offset > rows[2].offset);
    let event = |kind: &str| {
        &step
            .output
            .events
            .iter()
            .find(|row| row.event.kind == kind)
            .unwrap()
            .event
    };
    let raw = |event: &Event| {
        let (start, end) = event.range.unwrap();
        serde_json::from_slice::<Json>(&bytes[start as usize..end as usize]).unwrap()
    };
    assert_eq!(event("notice").after.as_ref(), Some(&rows[2].message.id));
    assert_eq!(raw(event("notice"))["id"], "notice");
    assert_eq!(raw(event("project"))["$set"]["projectHash"], "after");
    assert_eq!(step.counts.unreadable.values().sum::<u64>(), 2);
    assert_eq!(step.counts.skipped.values().sum::<u64>(), 3);
}

#[test]
fn gemini_cli_jsonl_reports_unreconstructable_recordings() {
    let header = "{\"sessionId\":\"empty\",\"projectHash\":\"p\"}\n";
    let path = Path::new(".gemini/tmp/project/chats/session-empty.jsonl");
    let delta = r#"{"$set":{"summary":"No underlying turns"}}"#;
    for suffix in ["", delta] {
        let bytes = format!("{header}{suffix}");
        assert!(recognize(path, bytes.as_bytes()));
        let step =
            crate::export::fixture::parse(&mut open(path).unwrap(), bytes.as_bytes()).unwrap();
        assert!(step.output.sessions.is_empty());
        assert!(step.output.events.is_empty());
        assert!(step.output.messages.is_empty());
        assert_eq!(step.counts.unreadable.values().sum::<u64>(), 1);
    }
    assert!(!recognize(path, delta.as_bytes()));
    assert!(!recognize(
        Path::new(".gemini/tmp/project/logs.jsonl"),
        header.as_bytes()
    ));
}

#[test]
fn an_unknown_session_kind_reads_as_main_and_is_reported() {
    let parse = |kind: &str| {
        let bytes =
            serde_json::to_vec(&json!({"sessionId": "s1", "kind": kind, "messages": []})).unwrap();
        crate::export::fixture::parse(&mut Parse::Export(Box::new(GeminiCli::default())), &bytes)
            .unwrap()
            .output
    };
    let out = parse("delegate");
    assert_eq!(out.sessions[0].kind, SessionKind::Main);
    let reported: Vec<_> = out
        .events
        .iter()
        .filter(|row| row.event.kind == "session_kind_unknown")
        .map(|row| row.event.data.clone())
        .collect();
    assert_eq!(reported, [json!({"kind": "delegate"})]);
    for known in ["main", "subagent"] {
        assert!(
            parse(known)
                .events
                .iter()
                .all(|row| row.event.kind != "session_kind_unknown")
        );
    }
    // A subagent chat with no message yet has no session to name.
    assert!(parse("subagent").sessions.is_empty());
}

#[test]
fn a_subagent_chat_is_its_own_session_spawned_by_its_parent() {
    let doc = |kind: &str, first: &str| {
        serde_json::to_vec(&json!({"sessionId": "s1", "kind": kind, "messages": [
            {"id": first, "type": "user", "content": "task"},
            {"id": format!("{first}-r"), "type": "gemini", "content": "done"},
        ]}))
        .unwrap()
    };
    let read = |bytes: &[u8]| {
        crate::export::fixture::parse(&mut Parse::Export(Box::new(GeminiCli::default())), bytes)
            .unwrap()
            .output
    };
    let main = read(&doc("main", "m1"));
    assert_eq!(main.sessions[0].id.to_string(), "gemini-cli:s1");
    assert!(main.links.is_empty());
    assert_eq!(WrittenBy::of(&main.messages[0].message), WrittenBy::Human);
    let sub = read(&doc("subagent", "x1"));
    assert_eq!(sub.sessions[0].id.to_string(), "gemini-cli:s1/x1");
    assert_eq!(sub.sessions[0].kind, SessionKind::Subagent);
    assert!(
        sub.messages
            .iter()
            .all(|row| row.message.session == sub.sessions[0].id)
    );
    assert_eq!(WrittenBy::of(&sub.messages[0].message), WrittenBy::Model);
    assert_eq!(sub.links.len(), 1);
    assert_eq!(sub.links[0].kind, polylogue_model::LinkKind::Spawn);
    assert_eq!(sub.links[0].parent, main.sessions[0].id);
    assert_eq!(sub.links[0].child, sub.sessions[0].id);
    let jsonl = concat!(
        r#"{"sessionId":"s1","projectHash":"p","kind":"subagent"}"#,
        "\n",
        r#"{"id":"y1","type":"user","content":"task"}"#,
        "\n",
        r#"{"id":"y2","type":"gemini","content":"done"}"#,
        "\n",
    );
    let path = Path::new(".gemini/tmp/project/chats/s1/agent.jsonl");
    let step = crate::export::fixture::parse(&mut open(path).unwrap(), jsonl.as_bytes()).unwrap();
    assert_eq!(step.output.sessions[0].id.to_string(), "gemini-cli:s1/y1");
    assert_eq!(
        WrittenBy::of(&step.output.messages[0].message),
        WrittenBy::Model
    );
    assert_eq!(step.output.links[0].parent.to_string(), "gemini-cli:s1");
}

#[test]
fn a_missing_cache_count_leaves_uncached_input_unknown() {
    let bytes = session(vec![
        json!({"id": "u1", "timestamp": "2026-03-14T18:01:43.756Z", "type": "user",
               "content": [{"text": "hello"}]}),
        json!({"id": "g1", "timestamp": "2026-03-14T18:01:50Z", "type": "gemini",
               "content": "Hi.", "model": "gemini-3-pro",
               "tokens": {"input": 100, "output": 7, "thoughts": 20, "total": 127}}),
    ]);
    let step =
        crate::export::fixture::parse(&mut Parse::Export(Box::new(GeminiCli::default())), &bytes)
            .unwrap();
    let usage = &step.output.messages[1].message.usage;
    assert_eq!(usage.input, None);
    assert_eq!(usage.cached_input, None);
    assert_eq!(usage.total_input(), Some(100));
    assert_eq!(usage.output, Some(7));
    assert_eq!(usage.reasoning, Some(20));
}

#[test]
fn an_unresolved_rewind_or_invalid_checkpoint_keeps_the_readable_history() {
    let bytes = concat!(
        r#"{"sessionId":"rewind","projectHash":"p"}"#,
        "\n",
        r#"{"id":"a","type":"user","content":"kept prompt"}"#,
        "\n",
        "{\"id\":\"b\",broken}\n",
        r#"{"$rewindTo":"b"}"#,
        "\n",
        r#"{"$set":{"messages":"not a list"}}"#,
        "\n",
        r#"{"id":"c","type":"gemini","content":"kept answer"}"#,
        "\n",
    )
    .as_bytes();
    let path = Path::new(".gemini/tmp/project/chats/session-rewind.jsonl");
    let step = crate::export::fixture::parse(&mut open(path).unwrap(), bytes).unwrap();
    let texts: Vec<_> = step
        .output
        .messages
        .iter()
        .map(|row| row.message.text())
        .collect();
    assert_eq!(texts, ["kept prompt", "kept answer"]);
    assert_eq!(step.counts.skipped.values().sum::<u64>(), 0);
    // The malformed line, the unresolved rewind and the invalid messages value.
    assert_eq!(step.counts.unreadable.values().sum::<u64>(), 3);
}

#[test]
fn a_checkpoint_can_hold_the_only_copy_of_the_typed_prompt() {
    let bytes = concat!(
        r#"{"sessionId":"s","projectHash":"p"}"#,"\n",
        r#"{"$set":{"messages":[{"type":"user","id":"u","displayContent":"Read @draft"},{"type":"gemini","id":"a","displayContent":"UI placeholder","tokens":{"input":10,"cached":0}}]}}"#,"\n",
    ).as_bytes();
    let mut parser = open(Path::new(".gemini/tmp/p/chats/session-test.jsonl")).unwrap();
    let step = crate::export::fixture::parse(&mut parser, bytes).unwrap();
    let rows = &step.output.messages;
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].message.text(), "Read @draft");
    assert!(rows[1].message.blocks.is_empty());
    assert_eq!(rows[1].message.usage.input, Some(10));
    let raw: Json =
        serde_json::from_slice(&bytes[rows[0].offset as usize..rows[0].end as usize]).unwrap();
    assert_eq!(raw["displayContent"], "Read @draft");
}

#[test]
fn tool_call_keeps_its_own_clock_endpoints() {
    let bytes = session(vec![
        json!({"id":"g1","timestamp":"2026-03-14T18:01:50Z","type":"gemini",
 "toolCalls":[{"id":"c1","name":"run_shell_command","timestamp":"2026-03-14T18:01:51.100Z","endTimestamp":"2026-03-14T18:01:53.625Z","status":"success","args":{"command":"ls"}}]}),
    ]);
    let step =
        crate::export::fixture::parse(&mut Parse::Export(Box::new(GeminiCli::default())), &bytes)
            .unwrap();
    let event = &step
        .output
        .events
        .iter()
        .find(|row| row.event.kind == "item_time")
        .unwrap()
        .event;
    assert_eq!(event.data["item_id"], "c1");
    assert_eq!(
        event.data["completed_at_ms"].as_i64().unwrap()
            - event.data["started_at_ms"].as_i64().unwrap(),
        2525
    );
}
