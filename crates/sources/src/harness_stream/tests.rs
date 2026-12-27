use super::*;
use crate::parse::{ParseStep, run_to};

fn read(input: &str, finished: bool) -> ParseStep {
    let state = &mut ParserState::default();
    run_to(&HarnessStream, state, input.as_bytes(), 0, finished).unwrap()
}

fn events(step: &ParseStep) -> Vec<(&str, &Json)> {
    step.output
        .events
        .iter()
        .map(|row| (row.event.kind.as_str(), &row.event.data))
        .collect()
}

const CLAUDE: &str =
    include_str!("../../../../examples/sources/harness-stream/claude-print-run/input.jsonl");
const CODEX: &str =
    include_str!("../../../../examples/sources/harness-stream/codex-exec-interrupted/input.jsonl");

#[test]
fn a_claude_stream_states_its_transcripts_messages_and_only_references_a_subagents() {
    let step = read(CLAUDE, true);
    let stated = events(&step);
    let kinds: Vec<_> = stated.iter().map(|(kind, _)| *kind).collect();
    assert_eq!(
        kinds,
        ["stream_init", "stream_subagent_message", "stream_result"]
    );
    assert_eq!(stated[1].1["parent_tool_use_id"], "toolu_02");
    assert_eq!(
        stated[1].1["message"]["content"][0]["text"],
        "A subagent's words."
    );
    // The last message holds the text, so the result gives only its size.
    assert_eq!(stated[2].1["result_bytes"], 22);
    assert_eq!(stated[2].1.get("result"), None);
    assert_eq!(stated[2].1["total_cost_usd"], 0.01);
    assert_eq!(
        stated[2].1["event_id"],
        "e0000000-0000-4000-8000-000000000003"
    );
    for row in &step.output.messages {
        assert_eq!(row.message.usage, Default::default());
        assert_eq!(row.message.stop_reason, None);
    }
}

#[test]
fn a_codex_run_cut_off_names_its_open_item_and_turn() {
    let step = read(CODEX, true);
    let stated = events(&step);
    let kinds: Vec<_> = stated.iter().map(|(kind, _)| *kind).collect();
    assert_eq!(
        kinds,
        [
            "stream_thread_started",
            "stream_turn_started",
            "stream_item_completed",
            "stream_item_completed",
            "stream_item_unfinished",
            "stream_turn_unfinished"
        ]
    );
    assert_eq!(stated[2].1["item"]["text"], "I will list the files.");
    assert_eq!(stated[3].1["item"]["aggregated_output"], "kettle.toml\n");
    assert_eq!(stated[4].1["item"]["command"], "sleep 600");
    assert!(step.output.messages.is_empty());
    // A file that may still grow has not ended.
    let growing = read(CODEX, false);
    assert!(
        events(&growing)
            .iter()
            .all(|(kind, _)| !kind.ends_with("unfinished"))
    );
}

#[test]
fn only_a_harness_stream_is_recognized() {
    let recognized =
        |text: &str| recognize_lines(Path::new("run.jsonl"), &mut text.as_bytes()).unwrap();
    assert!(recognized(CLAUDE));
    assert!(recognized(CODEX), "a notice before the first event");
    assert!(!recognized(""));
    assert!(!recognized(
        "{\"type\":\"user\",\"uuid\":\"u\",\"sessionId\":\"s\"}\n"
    ));
    assert!(!recognized(
        "{\"type\":\"session_meta\",\"payload\":{\"id\":\"s\"}}\n"
    ));
    assert!(!recognized(
        "{\"session_id\":\"s\",\"uuid\":\"u\",\"type\":\"note\"}\n"
    ));
}

#[test]
fn a_permission_request_names_its_call_and_not_the_calls_input() {
    let secret = "deploy --token=synthetic";
    let asked = [
        claude(
            &json!({"type": "control_request", "request_id": "r1", "request": {
            "subtype": "can_use_tool", "tool_name": "Bash", "tool_use_id": "toolu_01",
            "input": {"command": secret}}}),
        ),
        acp(
            &json!({"id": 9, "method": "session/request_permission", "params": {"sessionId": "s",
            "toolCall": {"toolCallId": "c1", "kind": "execute", "title": secret,
                "rawInput": {"command": secret}}, "options": []}}),
        ),
        codex_server(
            &json!({"id": 4, "method": "item/commandExecution/requestApproval",
            "params": {"threadId": "t", "turnId": "u", "itemId": "call_1", "command": secret}}),
        ),
    ];
    for (fact, call) in asked.into_iter().zip(["toolu_01", "c1", "call_1"]) {
        let Fact::Event { data, .. } = fact else {
            panic!("a permission request was only counted")
        };
        let data = data.to_string();
        assert!(data.contains(call), "{data}");
        assert!(!data.contains("token"), "{data}");
    }
}

#[test]
fn ticks_and_a_sign_in_are_only_counted() {
    for method in [
        "item/agentMessage/delta",
        "item/started",
        "thread/tokenUsage/updated",
    ] {
        let message = json!({"method": method, "params": {"threadId": "t"}});
        assert!(
            matches!(codex_server(&message), Fact::Counted(_)),
            "{method}"
        );
    }
    let sign_in = json!({"type": "auth_status", "output": ["code 1234"], "uuid": "u"});
    assert_eq!(claude(&sign_in), Fact::Counted("auth_status".into()));
}

#[test]
fn an_agent_client_protocol_call_is_kept_as_it_started_and_as_it_ended() {
    let update = |update: Json| {
        acp(&json!({"method": "session/update", "params": {"sessionId": "s", "update": update}}))
    };
    let running = json!({"sessionUpdate": "tool_call_update", "toolCallId": "c1",
        "status": "in_progress"});
    assert!(matches!(update(running), Fact::Counted(_)));
    let ended = json!({"sessionUpdate": "tool_call_update", "toolCallId": "c1",
        "status": "completed", "rawOutput": {"text": "kettle.toml"}});
    let Fact::Event { name, data, .. } = update(ended) else {
        panic!("a finished call was not kept")
    };
    assert_eq!(name, "tool_call_update");
    assert_eq!(data["rawOutput"]["text"], "kettle.toml");
    let said = json!({"sessionUpdate": "agent_message_chunk",
        "content": {"type": "text", "text": "One"}});
    assert_eq!(
        update(said),
        Fact::Part {
            name: "agent_message".into(),
            text: "One".into()
        }
    );
}

/// The line a control connection's holder writes for a Codex item.
fn item_line(item: Json) -> String {
    let line = json!({"at_ns": "1790000000000000000", "event": "message", "route": "stream",
        "provider": "codex", "session_id": "0199a1b2-0000-7000-8000-000000000001",
        "event_id": item["id"], "payload": {"message": {"threadId": "t", "turnId": "u1",
            "completedAtMs": 1_790_000_000_000_u64, "item": item}}});
    format!("{line}\n")
}

#[test]
fn a_hosted_items_native_id_decides_between_a_message_and_an_event() {
    let command = |id: &str| {
        item_line(
            json!({"type": "commandExecution", "id": id, "command": "ls", "cwd": "/work",
            "status": "completed", "exitCode": 0, "aggregatedOutput": "kettle.toml\n",
            "durationMs": 5, "commandActions": []}),
        )
    };
    let input = item_line(json!({"type": "agentMessage", "id": "msg_1", "text": "Listing."}))
        + &item_line(
            json!({"type": "reasoning", "id": "rs_1", "summary": ["Look first."],
            "content": []}),
        )
        + &item_line(json!({"type": "reasoning", "id": "rs_2", "summary": [], "content": []}))
        + &command("exec-1")
        + &command("call_1")
        + &item_line(json!({"type": "userMessage", "id": "item-1",
            "content": [{"type": "text", "text": "which files?"}]}));
    let step = read(&input, false);
    let ids: Vec<_> = step
        .output
        .messages
        .iter()
        .map(|row| row.message.id.to_string())
        .collect();
    assert_eq!(ids, ["codex:msg_1", "codex:rs_1", "codex:exec-1"]);
    let shown = serde_json::to_string(&step.output.messages[2].message).unwrap();
    assert!(
        shown.contains("kettle.toml") && shown.contains("\"ls\""),
        "{shown}"
    );
    // The rollout names a direct call and a prompt otherwise, so stating
    // them as messages would show each twice.
    let stated = events(&step);
    let kept: Vec<_> = stated
        .iter()
        .map(|(kind, data)| (*kind, data["message"]["item"]["id"].as_str().unwrap()))
        .collect();
    assert_eq!(
        kept,
        [
            ("stream_item_completed", "call_1"),
            ("stream_item_completed", "item-1")
        ]
    );
    assert_eq!(
        stated[0].1["message"]["item"]["aggregatedOutput"],
        "kettle.toml\n"
    );
}
