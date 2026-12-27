use super::*;
use crate::parse::{ParseStep, run};
use polylogue_model::{ErrorReason, UnknownReason};
use serde_json::json;
use std::collections::BTreeMap;

const THREAD: &str = "019a0000-0000-7000-8000-000000000001";
const PARENT: &str = "019a0000-0000-7000-8000-0000000000aa";

fn rollout() -> Rollout {
    Rollout {
        thread: Some(THREAD.into()),
    }
}

fn jsonl(records: &[Json]) -> Vec<u8> {
    let mut out = Vec::new();
    for r in records {
        out.extend(serde_json::to_vec(r).unwrap());
        out.push(b'\n');
    }
    out
}

fn env(ordinal: u64, ty: &str, payload: Json) -> Json {
    json!({"timestamp": format!("2026-03-01T10:00:{:02}.000Z", ordinal % 60), "ordinal": ordinal, "type": ty, "payload": payload})
}

fn meta(extra: Json) -> Json {
    let mut p = json!({"id": THREAD, "timestamp": "2026-03-01T10:00:00.000Z", "cwd": "/work/repo",
                       "originator": "codex_cli_rs", "cli_version": "0.160.0", "source": "cli",
                       "model_provider": "openai", "base_instructions": {"text": "..."},
                       "git": {"branch": "main", "commit_hash": "abc"}});
    if let (Some(p), Some(e)) = (p.as_object_mut(), extra.as_object()) {
        for (k, v) in e {
            p.insert(k.clone(), v.clone());
        }
    }
    env(1, "session_meta", p)
}

fn user(o: u64, text: &str) -> Json {
    env(
        o,
        "response_item",
        json!({"type": "message", "role": "user",
        "content": [{"type": "input_text", "text": text}]}),
    )
}

fn turn() -> Vec<Json> {
    vec![
        meta(json!({})),
        env(
            2,
            "turn_context",
            json!({"turn_id": "t1", "cwd": "/work/repo", "model": "gpt-6.1-sol",
            "approval_policy": "never", "sandbox_policy": {"type": "danger-full-access"}, "summary": "auto"}),
        ),
        user(
            3,
            "<environment_context>\n  <cwd>/work/repo</cwd>\n</environment_context>",
        ),
        user(4, "run the tests"),
        env(
            5,
            "response_item",
            json!({"type": "reasoning", "summary": [{"type": "summary_text", "text": "Run cargo."}],
            "content": null, "encrypted_content": "gAAA"}),
        ),
        env(
            6,
            "response_item",
            json!({"type": "function_call", "name": "exec_command",
            "arguments": "{\"cmd\":\"cargo test\",\"workdir\":\"/work/repo\"}", "call_id": "call_1"}),
        ),
        env(
            7,
            "event_msg",
            json!({"type": "token_count",
            "info": {"last_token_usage": {"input_tokens": 1000, "cached_input_tokens": 600,
                     "output_tokens": 50, "reasoning_output_tokens": 20, "total_tokens": 1050}},
            "rate_limits": {"primary": {"used_percent": 12.0, "window_minutes": 300}}}),
        ),
        env(
            8,
            "event_msg",
            json!({"type": "item_completed", "thread_id": THREAD, "turn_id": "t1",
            "item": {"type": "CommandExecution", "id": "call_1", "command": ["zsh", "-lc", "cargo test"],
                     "status": "completed", "exit_code": 101, "duration": {"secs": 2, "nanos": 0},
                     "aggregated_output": "test failed", "source": "unified_exec_startup"},
            "completed_at_ms": 1}),
        ),
        env(
            9,
            "response_item",
            json!({"type": "function_call_output", "call_id": "call_1",
            "output": "Chunk ID: a\nWall time: 2.0 seconds\nProcess exited with code 101\nOutput:\ntest failed"}),
        ),
        env(
            10,
            "event_msg",
            json!({"type": "agent_message", "message": "One test fails.", "phase": "final_answer"}),
        ),
        env(
            11,
            "response_item",
            json!({"type": "message", "role": "assistant", "phase": "final_answer",
            "content": [{"type": "output_text", "text": "One test fails."}]}),
        ),
        env(
            12,
            "event_msg",
            json!({"type": "token_count",
            "info": {"last_token_usage": {"input_tokens": 1200, "cached_input_tokens": 1000,
                     "output_tokens": 10, "reasoning_output_tokens": 0, "total_tokens": 1210}},
            "rate_limits": {"primary": {"used_percent": 12.0, "window_minutes": 300}}}),
        ),
        env(
            13,
            "event_msg",
            json!({"type": "task_complete", "turn_id": "t1", "last_agent_message": "One test fails."}),
        ),
    ]
}

/// Applies steps the way the writer does for one input: a row at the same
/// offset replaces the earlier one.
fn final_messages(steps: &[ParseStep]) -> Vec<Message> {
    let mut rows: BTreeMap<u64, Message> = BTreeMap::new();
    for step in &crate::chain_names::tests::settled(steps) {
        for row in &step.output.messages {
            rows.insert(row.offset, row.message.clone());
        }
    }
    rows.into_values().collect()
}

/// The events and links of steps, in a canonical order: the session facts
/// written when a pass ends move with where the pass ends.
fn facts(steps: &[&ParseStep]) -> Vec<String> {
    let mut facts: Vec<String> = steps
        .iter()
        .flat_map(|step| {
            step.output
                .events
                .iter()
                .map(|event| serde_json::to_string(event).unwrap())
                .chain(
                    step.output
                        .links
                        .iter()
                        .map(|link| serde_json::to_string(link).unwrap()),
                )
        })
        .collect();
    facts.sort();
    facts
}

fn texts(msgs: &[Message]) -> Vec<String> {
    msgs.iter().map(Message::text).collect()
}

#[test]
fn a_turn_becomes_one_message_per_item() {
    let mut parser_state = ParserState::default();
    let step = run(&rollout(), &mut parser_state, &jsonl(&turn()), 0).unwrap();
    assert!(
        step.counts.unreadable.is_empty(),
        "{:?}",
        step.counts.unreadable
    );
    let msgs = final_messages(std::slice::from_ref(&step));
    let roles: Vec<_> = msgs.iter().map(|m| m.role).collect();
    assert_eq!(
        roles,
        [
            Role::User,
            Role::User,
            Role::Assistant,
            Role::Assistant,
            Role::User,
            Role::Assistant
        ]
    );
    assert_eq!(msgs[0].prompt_kind, Some(PromptKind::Harness));
    assert_eq!(msgs[1].prompt_kind, Some(PromptKind::Prose));
    assert_eq!(msgs[2].text(), "Run cargo.");
    assert_eq!(msgs[5].text(), "One test fails.");
    assert_eq!(msgs[5].model.as_deref(), Some("gpt-6.1-sol"));
    // The mirror of the final answer is not stored twice.
    assert_eq!(
        texts(&msgs)
            .iter()
            .filter(|t| *t == "One test fails.")
            .count(),
        1
    );
    let session = &step.output.sessions[0];
    assert_eq!(session.id.to_string(), format!("codex:{THREAD}"));
    assert_eq!(session.cwd, ["/work/repo"]);
    assert_eq!(session.git_branch.as_deref(), Some("main"));
    assert_eq!(session.tool_version.as_deref(), Some("0.160.0"));
}

fn reports(step: &ParseStep) -> Vec<polylogue_model::UsageReport> {
    step.output
        .events
        .iter()
        .filter(|e| e.event.kind == polylogue_model::reports::USAGE_REPORT)
        .map(|e| serde_json::from_value(e.event.data.clone()).unwrap())
        .collect()
}

#[test]
fn usage_is_independent_of_items_and_partial_counters_do_not_prove_completion() {
    let step = run(&rollout(), &mut ParserState::default(), &jsonl(&turn()), 0).unwrap();
    let reports = reports(&step);
    assert_eq!(reports.len(), 2);
    assert_eq!(reports[0].usage.input, Some(400));
    assert_eq!(reports[0].usage.output, Some(30));
    assert_eq!(reports[1].usage.input, Some(200));
    assert!(reports.iter().all(|r| r.response.is_none()
        && r.measured_completion.is_none()
        && r.measured_at.is_none()));
    assert!(
        step.output
            .messages
            .iter()
            .all(|row| row.message.usage.is_empty())
    );
}

#[test]
fn rate_limits_are_stored_independently_when_they_change() {
    let step = run(&rollout(), &mut ParserState::default(), &jsonl(&turn()), 0).unwrap();
    assert_eq!(
        step.output
            .events
            .iter()
            .filter(|e| e.event.kind == "quota_report")
            .count(),
        1
    );
    assert_eq!(
        step.output
            .events
            .iter()
            .filter(|e| e.event.kind == "token_count")
            .count(),
        2
    );
}

/// Rate limits that return to an earlier sample are a new report at their
/// own time: A, B, A at three times are three reports, in order.
#[test]
fn a_reading_that_returns_is_a_new_report_in_its_place() {
    let limits = |used: f64| {
        json!({"type": "token_count", "info": null,
               "rate_limits": {"primary": {"used_percent": used, "window_minutes": 300}}})
    };
    let records = [
        meta(json!({})),
        env(2, "event_msg", limits(12.0)),
        env(3, "event_msg", limits(40.0)),
        env(4, "event_msg", limits(12.0)),
    ];
    let step = run(&rollout(), &mut ParserState::default(), &jsonl(&records), 0).unwrap();
    let reports: Vec<(Option<i64>, Json)> = step
        .output
        .events
        .iter()
        .filter(|e| e.event.kind == "quota_report")
        .map(|e| {
            (
                e.event.at.map(|at| at.unix_ms()),
                e.event.data["sample"].clone(),
            )
        })
        .collect();
    let at = |second: i64| Some(1_772_359_200_000 + second * 1_000);
    assert_eq!(
        reports.iter().map(|(at, _)| *at).collect::<Vec<_>>(),
        [at(2), at(3), at(4)]
    );
    assert_eq!(reports[0].1, reports[2].1);
    assert_ne!(reports[0].1, reports[1].1);
    // Each report is named by BLAKE3 of the hand-written canonical JSON of
    // its record's time and its sample (`content_ids::untagged_hash`).
    let named = |second: u32, used: &str| {
        blake3::hash(
            format!(
                r#"["2026-03-01T10:00:{second:02}Z",{{"windows":[{{"limit":"codex","minutes":300,"used_percent":{used}}}]}}]"#
            )
            .as_bytes(),
        )
        .to_hex()
        .to_string()
    };
    let ids: Vec<&str> = step
        .output
        .events
        .iter()
        .filter(|e| e.event.kind == "quota_report")
        .filter_map(|e| e.event.data["report_id"].as_str())
        .collect();
    assert_eq!(ids, [named(2, "12.0"), named(3, "40.0"), named(4, "12.0")]);
}

/// The quota report of the `turn-with-command` golden is named from its
/// record's time and its sample, written out here by hand.
#[test]
fn the_golden_quota_report_is_named_by_its_time_and_reading() {
    let input = include_bytes!("../../../../examples/sources/codex/turn-with-command/input.jsonl");
    let step = run(&rollout(), &mut ParserState::default(), input, 0).unwrap();
    let ids: Vec<&str> = step
        .output
        .events
        .iter()
        .filter(|e| e.event.kind == "quota_report")
        .filter_map(|e| e.event.data["report_id"].as_str())
        .collect();
    let expected = blake3::hash(
        br#"["2026-03-01T10:00:09Z",{"windows":[{"limit":"codex","minutes":300,"resets_at":"2026-03-01T13:00:00Z","used_percent":4.0}]}]"#,
    )
    .to_hex()
    .to_string();
    assert_eq!(ids, [expected.as_str()]);
}

#[test]
fn the_thread_item_gives_the_call_its_exit_code_and_duration() {
    let mut parser_state = ParserState::default();
    let step = run(&rollout(), &mut parser_state, &jsonl(&turn()), 0).unwrap();
    let msgs = final_messages(&[step]);
    let Block::ToolCall { command, tool, .. } = &msgs[3].blocks[0] else {
        panic!("{:?}", msgs[3].blocks)
    };
    assert_eq!(command.as_deref(), Some("cargo test"));
    assert_eq!(tool.as_deref(), Some("exec_command"));
    let Block::ToolResult {
        outcome,
        reported_duration_ms,
        ..
    } = &msgs[4].blocks[0]
    else {
        panic!()
    };
    assert_eq!(
        *outcome,
        ToolOutcome::Error {
            reason: Some(ErrorReason::ExitCode(101))
        }
    );
    assert_eq!(*reported_duration_ms, Some(2000));
}

#[test]
fn parsing_in_appended_bytes_equals_parsing_at_once() {
    let input = jsonl(&turn());
    let mut whole_carry = ParserState::default();
    let whole_step = run(&rollout(), &mut whole_carry, &input, 0).unwrap();
    let whole_facts = facts(&[&whole_step]);
    let whole = final_messages(&[whole_step]);
    let mut cut = 0;
    while cut < input.len() {
        let mut parser_state = ParserState::default();
        let first = run(&rollout(), &mut parser_state, &input[..cut], 0).unwrap();
        let mut parser_state: ParserState =
            serde_json::from_value(serde_json::to_value(&parser_state).unwrap()).unwrap();
        let used = first.consumed as usize;
        let second = run(&rollout(), &mut parser_state, &input[used..], used as u64).unwrap();
        assert_eq!(facts(&[&first, &second]), whole_facts, "cut at {cut}");
        assert_eq!(final_messages(&[first, second]), whole, "cut at {cut}");
        cut += 37;
    }
}

#[test]
fn a_command_left_running_is_updated_when_it_ends() {
    let mut records = vec![
        meta(json!({})),
        env(
            2,
            "response_item",
            json!({"type": "function_call", "name": "exec_command",
            "arguments": "{\"cmd\":\"cargo build\"}", "call_id": "call_a"}),
        ),
        env(
            3,
            "response_item",
            json!({"type": "function_call_output", "call_id": "call_a",
            "output": "Chunk ID: x\nWall time: 1.0 seconds\nProcess running with session ID 4242\nOutput:\n"}),
        ),
        env(
            4,
            "response_item",
            json!({"type": "function_call", "name": "write_stdin",
            "arguments": "{\"session_id\":4242,\"chars\":\"\"}", "call_id": "call_b"}),
        ),
        env(
            5,
            "response_item",
            json!({"type": "function_call_output", "call_id": "call_b",
            "output": "Chunk ID: y\nWall time: 5.0 seconds\nProcess exited with code 1\nOutput:\nerror"}),
        ),
    ];
    // A later poll cannot report the completed original call again.
    records.extend([
        env(
            6,
            "response_item",
            json!({"type":"function_call","name":"write_stdin",
            "arguments":"{\"session_id\":4242,\"chars\":\"\"}","call_id":"call_c"}),
        ),
        env(
            7,
            "response_item",
            json!({"type":"function_call_output","call_id":"call_c",
            "output":"Process exited with code 1\nOutput:\nerror"}),
        ),
    ]);
    let mut parser_state = ParserState::default();
    let step = run(&rollout(), &mut parser_state, &jsonl(&records), 0).unwrap();
    let msgs = final_messages(std::slice::from_ref(&step));
    let Block::ToolResult { outcome, .. } = &msgs[1].blocks[0] else {
        panic!()
    };
    assert_eq!(
        *outcome,
        ToolOutcome::Unknown {
            reason: UnknownReason::RunningInBackground
        }
    );
    let [update] = step.output.background.as_slice() else {
        panic!("{:?}", step.output.background)
    };
    assert_eq!(update.call_id.as_deref(), Some("call_a"));
    assert_eq!(
        update.outcome,
        ToolOutcome::Error {
            reason: Some(ErrorReason::ExitCode(1))
        }
    );
}

#[test]
fn commands_a_script_ran_are_recovered_as_calls() {
    let records = vec![
        meta(json!({})),
        env(
            2,
            "response_item",
            json!({"type": "custom_tool_call", "status": "completed", "call_id": "call_s",
            "name": "exec", "input": "await tools.exec_command({cmd: 'ls'})"}),
        ),
        env(
            3,
            "event_msg",
            json!({"type": "item_completed", "thread_id": THREAD, "turn_id": "t1",
            "item": {"type": "CommandExecution", "id": "call_inner", "command": ["zsh", "-lc", "ls"],
                     "cwd": "file:///work", "status": "completed", "exit_code": 0, "aggregated_output": "a\nb",
                     "duration": {"secs": 0, "nanos": 5_000_000}, "source": "unified_exec_startup"},
            "completed_at_ms": 1}),
        ),
        env(
            4,
            "response_item",
            json!({"type": "custom_tool_call_output", "call_id": "call_s",
            "output": [{"type": "input_text", "text": "Script completed\nWall time 0.1 seconds\nOutput:\na\nb"}]}),
        ),
    ];
    let mut parser_state = ParserState::default();
    let step = run(&rollout(), &mut parser_state, &jsonl(&records), 0).unwrap();
    let msgs = final_messages(&[step]);
    assert_eq!(msgs.len(), 3);
    let recovered = &msgs[1];
    assert_eq!(recovered.id.native().as_str(), "call_inner");
    assert_eq!(recovered.duration_ms, Some(5));
    let Block::ToolCall { command, tool, .. } = &recovered.blocks[0] else {
        panic!()
    };
    assert_eq!(command.as_deref(), Some("ls"));
    assert_eq!(tool.as_deref(), Some("exec_command"));
    let Block::ToolResult {
        outcome, output, ..
    } = &recovered.blocks[1]
    else {
        panic!()
    };
    assert_eq!(*outcome, ToolOutcome::ExitZero);
    assert_eq!(output.as_deref(), Some("a\nb"));
    let Block::ToolResult { outcome, .. } = &msgs[2].blocks[0] else {
        panic!()
    };
    assert_eq!(*outcome, ToolOutcome::Ok);
}

#[test]
fn a_subagents_copied_history_is_stored_once_in_the_parent() {
    let records = vec![
        meta(
            json!({"thread_source": "subagent", "parent_thread_id": PARENT, "forked_from_id": PARENT,
                    "agent_nickname": "Volta", "subagent_history_start_ordinal": 5}),
        ),
        env(
            2,
            "compacted",
            json!({"message": "", "replacement_history": [
            {"type": "message", "id": "msg_p1", "role": "user", "content": [{"type": "input_text", "text": "parent prompt"}]}]}),
        ),
        env(
            3,
            "response_item",
            json!({"type": "message", "id": "msg_p2", "role": "assistant",
            "content": [{"type": "output_text", "text": "parent answer"}]}),
        ),
        env(
            4,
            "response_item",
            json!({"type": "message", "role": "user",
            "content": [{"type": "input_text", "text": "copied without an id"}]}),
        ),
        env(
            5,
            "response_item",
            json!({"type": "message", "id": "msg_c1", "role": "user",
            "content": [{"type": "input_text", "text": "your task"}]}),
        ),
    ];
    let mut parser_state = ParserState::default();
    let step = run(&rollout(), &mut parser_state, &jsonl(&records), 0).unwrap();
    let settled = crate::chain_names::tests::settled(&[step]);
    let step = &settled[0];
    assert_eq!(
        step.output.copies,
        [CopyObservation::Source {
            run: CopyRun {
                parent: SessionId::parse(&format!("codex:{PARENT}")).unwrap(),
                child: SessionId::parse(&format!("codex:{THREAD}")).unwrap(),
                mode: CopyMode::FromChain,
                source: None,
            },
            expected_members: None,
        }]
    );
    let placed: Vec<_> = step
        .output
        .messages
        .iter()
        .map(|row| (row.message.text(), row.message.session.native().as_str()))
        .collect();
    assert_eq!(
        placed,
        [
            ("parent answer".to_owned(), PARENT),
            ("copied without an id".to_owned(), PARENT),
            ("your task".to_owned(), THREAD),
        ]
    );
    assert_eq!(step.output.messages[1].id_kind, IdKind::Content);
    assert_eq!(step.counts.skipped.values().sum::<u64>(), 1);
    let session = &step.output.sessions[0];
    assert_eq!(session.kind, SessionKind::Subagent);
    assert_eq!(session.title.as_ref().unwrap().text, "Volta");
    let [spawn] = step.output.links.as_slice() else {
        panic!("{:?}", step.output.links)
    };
    assert_eq!(spawn.kind, LinkKind::Spawn);
    assert_eq!(spawn.parent.native().as_str(), PARENT);
    assert_eq!(
        spawn.branch_point.as_ref(),
        Some(&step.output.messages[1].message.id)
    );
}

#[test]
fn spawned_agents_are_linked_from_the_call() {
    let records = vec![
        meta(json!({})),
        env(
            2,
            "response_item",
            json!({"type": "function_call", "name": "spawn_agent",
            "arguments": "{\"message\":\"go\"}", "call_id": "call_sp"}),
        ),
        env(
            3,
            "response_item",
            json!({"type": "function_call_output", "call_id": "call_sp",
            "output": "{\"agent_id\":\"019a0000-0000-7000-8000-0000000000bb\",\"nickname\":\"Euler\"}"}),
        ),
    ];
    let mut parser_state = ParserState::default();
    let step = run(&rollout(), &mut parser_state, &jsonl(&records), 0).unwrap();
    let [l] = step.output.links.as_slice() else {
        panic!()
    };
    assert_eq!(l.kind, LinkKind::Spawn);
    assert_eq!(l.call_id.as_deref(), Some("call_sp"));
    assert_eq!(
        l.child.native().as_str(),
        "019a0000-0000-7000-8000-0000000000bb"
    );
}

#[test]
fn only_starting_a_subagent_states_a_spawn() {
    let child = "019a0000-0000-7000-8000-0000000000cc";
    let activity = |ordinal: u64, id: &str, kind: Option<&str>, other: &str| {
        let mut item = json!({"type": "SubAgentActivity", "id": id, "agent_thread_id": other});
        if let Some(kind) = kind {
            item["kind"] = json!(kind);
        }
        env(
            ordinal,
            "event_msg",
            json!({"type": "item_completed", "thread_id": THREAD, "turn_id": "t1",
            "item": item, "completed_at_ms": 1}),
        )
    };
    let records = [
        meta(json!({"source": {"subagent": {"thread_spawn": {"parent_thread_id": PARENT}}}})),
        activity(2, "act_parent", Some("interacted"), PARENT),
        activity(3, "act_child", Some("interacted"), child),
        activity(4, "act_start", Some("started"), child),
        activity(5, "act_duplicate", Some("started"), child),
        activity(6, "act_complete", Some("completed"), child),
        activity(7, "act_unspecified", None, PARENT),
    ];
    let assert_activity = |steps: &[ParseStep]| {
        let links = steps
            .iter()
            .flat_map(|step| &step.output.links)
            .collect::<Vec<_>>();
        let [parent, spawn] = links.as_slice() else {
            panic!("unexpected links: {links:?}");
        };
        assert_eq!(parent.kind, LinkKind::Spawn);
        assert_eq!(parent.parent.native().as_str(), PARENT);
        assert_eq!(parent.child.native().as_str(), THREAD);
        assert_eq!(spawn.kind, LinkKind::Spawn);
        assert_eq!(spawn.parent.native().as_str(), THREAD);
        assert_eq!(spawn.child.native().as_str(), child);
        assert_eq!(spawn.call_id.as_deref(), Some("act_start"));
        let events = steps
            .iter()
            .flat_map(|step| &step.output.events)
            .filter(|row| row.event.kind == "subagent_activity")
            .map(|event| {
                event
                    .event
                    .data
                    .pointer("/item/id")
                    .and_then(Json::as_str)
                    .unwrap()
            })
            .collect::<Vec<_>>();
        assert_eq!(
            events,
            [
                "act_parent",
                "act_child",
                "act_start",
                "act_duplicate",
                "act_complete",
                "act_unspecified"
            ]
        );
    };
    let mut parser_state = ParserState::default();
    let whole = run(&rollout(), &mut parser_state, &jsonl(&records), 0).unwrap();
    assert_activity(&[whole]);
    let bytes = jsonl(&records);
    let split = jsonl(&records[..4]).len();
    let mut parser_state = ParserState::default();
    let first = run(&rollout(), &mut parser_state, &bytes[..split], 0).unwrap();
    let parser_state_json = serde_json::to_string(&parser_state).unwrap();
    let mut parser_state: ParserState = serde_json::from_str(&parser_state_json).unwrap();
    let rest = run(&rollout(), &mut parser_state, &bytes[split..], split as u64).unwrap();
    assert_activity(&[first, rest]);
}

#[test]
fn rollouts_from_2025_have_a_header_and_bare_items() {
    let records = vec![
        json!({"id": THREAD, "timestamp": "2025-08-11T16:59:28.000Z", "instructions": null,
               "git": {"commit_hash": "abc", "branch": "main"}}),
        json!({"record_type": "state"}),
        json!({"type": "message", "id": null, "role": "user",
               "content": [{"type": "input_text", "text": "hello"}]}),
        json!({"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "gAAA"}),
        json!({"type": "function_call", "id": "fc_1", "name": "shell",
               "arguments": "{\"command\":[\"bash\",\"-lc\",\"ls\"]}", "call_id": "call_l"}),
        json!({"type": "function_call_output", "call_id": "call_l",
               "output": "{\"output\":\"a\\n\",\"metadata\":{\"exit_code\":0,\"duration_seconds\":0.1}}"}),
    ];
    let mut parser_state = ParserState::default();
    let step = run(&rollout(), &mut parser_state, &jsonl(&records), 0).unwrap();
    assert!(step.counts.unreadable.is_empty(), "{:?}", step.counts);
    let msgs = final_messages(std::slice::from_ref(&step));
    assert_eq!(msgs.len(), 4);
    assert!(msgs.iter().all(|m| m.at.is_none()));
    let Block::Thinking { redacted, text, .. } = &msgs[1].blocks[0] else {
        panic!()
    };
    assert!(*redacted && text.is_none());
    let Block::ToolResult { outcome, .. } = &msgs[3].blocks[0] else {
        panic!()
    };
    assert_eq!(*outcome, ToolOutcome::ExitZero);
    assert_eq!(
        step.output.sessions[0].started,
        polylogue_model::Timestamp::parse_rfc3339("2025-08-11T16:59:28.000Z")
    );
}

#[test]
fn every_record_is_accounted_for() {
    let mut records = turn();
    records.push(json!({"type": "brand_new_record_type", "payload": {"x": 1}}));
    records.push(json!([1, 2]));
    let mut parser_state = ParserState::default();
    let step = run(&rollout(), &mut parser_state, &jsonl(&records), 0).unwrap();
    assert_eq!(step.counts.counted(), step.counts.records);
    assert_eq!(
        step.counts
            .skipped
            .get("brand_new_record_type: unrecognized record type"),
        Some(&1)
    );
}

#[test]
fn files_are_told_apart_by_name() {
    let f = |p: &str| File::from_path(Path::new(p));
    assert_eq!(
        f(
            "sessions/2026/03/01/rollout-2026-03-01T10-00-00-019a0000-0000-7000-8000-000000000001.jsonl"
        ),
        Some(File::Rollout {
            thread: Some(THREAD.into())
        })
    );
    assert_eq!(f("history.jsonl"), Some(File::History));
    assert_eq!(f("session_index.jsonl"), Some(File::SessionIndex));
    assert_eq!(f("sessions/notes.jsonl"), None);
    let non_ascii = format!("rollout-{}x.jsonl", "é".repeat(18));
    assert_eq!(f(&non_ascii), Some(File::Rollout { thread: None }));
    // Four hyphens in the last 36 bytes do not make a thread ID: the
    // groups must be a UUID's.
    assert_eq!(
        f("rollout-2026-03-01T10-00-00-019a0000-0000-7000-80000-00000000001.jsonl"),
        Some(File::Rollout { thread: None })
    );
    assert_eq!(
        f("rollout-2026-03-01T10-00-00-019A0000-0000-7000-8000-00000000000A.jsonl"),
        Some(File::Rollout {
            thread: Some("019A0000-0000-7000-8000-00000000000A".into())
        })
    );
}

#[test]
fn the_index_names_threads_and_the_history_keeps_prompts() {
    let names = jsonl(&[
        json!({"id": THREAD, "thread_name": "first", "updated_at": "2026-03-01T10:00:00Z"}),
        json!({"id": THREAD, "thread_name": "renamed", "updated_at": "2026-03-01T11:00:00Z"}),
    ]);
    let mut parser_state = index::Names::default();
    let step = run(&index::SessionIndex, &mut parser_state, &names, 0).unwrap();
    assert_eq!(step.output.sessions.len(), 1);
    assert_eq!(
        step.output.sessions[0].title.as_ref().unwrap().text,
        "renamed"
    );
    let history =
        jsonl(&[json!({"session_id": THREAD, "ts": 1_772_359_200, "text": "run the tests"})]);
    let mut parser_state = crate::lines::NoState::default();
    let step = run(&index::History, &mut parser_state, &history, 0).unwrap();
    let [e] = step.output.events.as_slice() else {
        panic!()
    };
    assert_eq!(e.event.kind, "prompt");
    assert_eq!(e.event.at.unwrap().unix_ms(), 1_772_359_200_000);
}

#[test]
fn the_thread_settings_give_later_usage_its_service_tier() {
    let mut records = turn();
    records.insert(
        1,
        env(
            1,
            "event_msg",
            json!({"type": "thread_settings",
                   "thread_settings": {"model": "gpt-6.1-sol", "service_tier": "flex"}}),
        ),
    );
    let mut parser_state = ParserState::default();
    let step = run(&rollout(), &mut parser_state, &jsonl(&records), 0).unwrap();
    let reports = reports(&step);
    assert_eq!(reports.len(), 2);
    assert!(
        reports
            .iter()
            .all(|m| m.usage.service_tier.as_deref() == Some("flex"))
    );
}

#[test]
fn rate_limits_read_as_windows_classified_by_length_not_name() {
    let q = json!({"limit_id": "codex", "plan_type": "pro", "credits": {"balance": "12.5"},
        "primary": {"used_percent": 42.0, "window_minutes": 10080, "resets_at": 1_790_600_000},
        "secondary": null});
    let r = quota(&q).unwrap();
    assert_eq!(
        (r.plan.as_deref(), r.credits.as_deref()),
        (Some("pro"), Some("12.5"))
    );
    assert_eq!(r.windows.len(), 1);
    let w = &r.windows[0];
    assert_eq!((w.limit.limit.as_ref(), w.limit.minutes), ("codex", 10_080));
    assert!(!w.limit.from_first_response);
    assert_eq!(w.used_percent, Some(42.0));
    assert_eq!(w.resets_at.map(|t| t.unix_ms()), Some(1_790_600_000_000));
    // Older rollouts give the reset in seconds after the record.
    let q =
        json!({"primary": {"used_percent": "1", "window_minutes": 300, "resets_in_seconds": 60}});
    let w = &quota(&q).unwrap().windows[0];
    assert_eq!(w.resets_at.map(|t| t.unix_ms()), None);
    assert_eq!(w.used_percent, Some(1.0));
}

#[test]
fn absent_quota_facts_remain_absent_and_extreme_resets_do_not_overflow() {
    assert!(quota(&json!({})).is_none());
    for field in ["resets_at", "resets_in_seconds"] {
        let q = json!({"primary": {"window_minutes": 300, field: i64::MAX}});
        let sample = quota(&q).unwrap();
        let window = &sample.windows[0];
        assert_eq!(window.used_percent, None);
        assert_eq!(window.resets_at, None);
        assert_eq!(sample.plan, None);
        assert_eq!(sample.credits, None);
    }
}

mod reports;

fn background_start_records() -> Vec<Json> {
    vec![
        meta(json!({})),
        env(
            2,
            "response_item",
            json!({"type":"function_call","name":"exec_command","arguments":"{\"cmd\":\"build\"}","call_id":"call_a"}),
        ),
        env(
            3,
            "response_item",
            json!({"type":"function_call_output","call_id":"call_a","output":"Chunk ID: x\nWall time: 1.0 seconds\nProcess running with session ID 4242\nOutput:\n"}),
        ),
    ]
}

#[test]
fn background_poll_keeps_precision_and_missing_clock() {
    use polylogue_model::{Precision, TimeAccuracy, Timestamp};
    for (clock, precision) in [
        (Some("2026-03-01T10:00:05Z"), Some(Precision::Second)),
        (
            Some("2026-03-01T10:00:05.123456789Z"),
            Some(Precision::Instant),
        ),
        (None, None),
    ] {
        let mut records = background_start_records();
        records.push(env(4,"response_item",json!({"type":"function_call","name":"write_stdin","arguments":"{\"session_id\":4242,\"chars\":\"\"}","call_id":"call_b"})));
        let mut done = env(
            5,
            "response_item",
            json!({"type":"function_call_output","call_id":"call_b","output":"Chunk ID: y\nWall time: 5.0 seconds\nProcess exited with code 0\nOutput:\ndone"}),
        );
        if let Some(clock) = clock {
            done["timestamp"] = json!(clock);
        } else {
            done.as_object_mut().unwrap().remove("timestamp");
        }
        records.push(done);
        let step = run(&rollout(), &mut ParserState::default(), &jsonl(&records), 0).unwrap();
        let [update] = step.output.background.as_slice() else {
            panic!("{:?}", step.output.background)
        };
        assert_eq!(update.result_at, clock.and_then(Timestamp::parse_rfc3339));
        assert_eq!(
            update.result_at_evidence,
            precision.map_or(TimeAccuracy::UNKNOWN, TimeAccuracy::intrinsic)
        );
    }
}

#[test]
fn background_completion_keeps_its_time_accuracy() {
    use polylogue_model::{Precision, TimeAccuracy};
    for payload in [
        json!({"type":"item_completed","item":{"type":"CommandExecution","id":"call_a","status":"completed","exit_code":0}}),
        json!({"type":"exec_command_end","call_id":"call_a","exit_code":0}),
    ] {
        let mut records = background_start_records();
        let mut done = env(4, "event_msg", payload);
        done["timestamp"] = json!("2026-03-01T10:00:04.123456789Z");
        records.push(done);
        let step = run(&rollout(), &mut ParserState::default(), &jsonl(&records), 0).unwrap();
        let [update] = step.output.background.as_slice() else {
            panic!("{:?}", step.output.background)
        };
        assert_eq!(update.result_at.unwrap().unix_ns(), 1772359204123456789);
        assert_eq!(
            update.result_at_evidence,
            TimeAccuracy::intrinsic(Precision::Instant)
        );
    }
}

#[test]
fn resumed_rollout_records_the_provider_session_relation() {
    let records = [meta(json!({})), meta(json!({"id": PARENT}))];
    let mut state = ParserState::default();
    let out = run(&rollout(), &mut state, &jsonl(&records), 0)
        .unwrap()
        .output;
    let [link] = out.links.as_slice() else {
        panic!("{:?}", out.links)
    };
    assert_eq!(link.kind, LinkKind::Resume);
    assert_eq!(link.parent.native().as_str(), PARENT);
    assert_eq!(link.child.native().as_str(), THREAD);
    assert!(!link.copies_prefix);
}

#[test]
fn copied_history_branch_point_survives_split_appends() {
    let fork = "fork-source";
    let records = [
        meta(json!({"thread_source":"subagent","parent_thread_id":PARENT,
            "forked_from_id":fork,"subagent_history_start_ordinal":4})),
        env(
            2,
            "response_item",
            json!({"type":"message","id":"copied-first","role":"user",
            "content":[{"type":"input_text","text":"first copied context"}]}),
        ),
        env(
            3,
            "response_item",
            json!({"type":"message","id":"copied-last","role":"assistant",
            "content":[{"type":"output_text","text":"last copied context"}]}),
        ),
        // The copied prefix ends where the thread branched, whatever a
        // compaction after it restates.
        env(
            4,
            "compacted",
            json!({"message":"","replacement_history":[{"type":"message","id":"restated"}]}),
        ),
        user(5, "own task"),
    ];
    let input = jsonl(&records);
    for cut in [
        0,
        jsonl(&records[..1]).len(),
        jsonl(&records[..2]).len(),
        jsonl(&records[..3]).len(),
        jsonl(&records[..4]).len(),
        input.len(),
    ] {
        let mut state = ParserState::default();
        let first = run(&rollout(), &mut state, &input[..cut], 0).unwrap();
        assert!(!first.output.links.iter().any(|link| {
            link.branch_point
                .as_ref()
                .is_some_and(|id| id.native().as_str() == "copied-first")
        }));
        let mut state: ParserState =
            serde_json::from_value(serde_json::to_value(state).unwrap()).unwrap();
        let second = run(&rollout(), &mut state, &input[cut..], cut as u64).unwrap();
        let links: Vec<_> = first
            .output
            .links
            .iter()
            .chain(&second.output.links)
            .collect();
        let with_branch_point: Vec<_> = links
            .iter()
            .filter(|link| link.branch_point.is_some())
            .collect();
        assert_eq!(with_branch_point.len(), 1, "cut {cut}");
        assert_eq!(with_branch_point[0].kind, LinkKind::Fork);
        assert_eq!(with_branch_point[0].parent.native().as_str(), fork);
        assert_eq!(
            with_branch_point[0]
                .branch_point
                .as_ref()
                .unwrap()
                .native()
                .as_str(),
            "copied-last"
        );
        assert!(with_branch_point[0].copies_prefix);
        assert!(
            links
                .iter()
                .filter(|link| link.kind == LinkKind::Spawn)
                .all(|link| link.branch_point.is_none() && !link.copies_prefix)
        );
        assert_eq!(second.output.sessions[0].kind, SessionKind::Subagent);
        assert!(
            run(&rollout(), &mut state, b"", input.len() as u64)
                .unwrap()
                .output
                .links
                .is_empty()
        );
    }
}

#[test]
fn verified_answers_keep_their_payload_and_actual_call_across_appends() {
    for native_id in [None, Some("question-message")] {
        let mut call = json!({"type":"function_call", "name":"request_user_input",
            "call_id":"question-call", "arguments":"{\"questions\":[{\"question\":\"Which colour?\"}]}"});
        if let Some(native_id) = native_id {
            call["id"] = json!(native_id);
            call["namespace"] = json!("functions");
        }
        let first_bytes = jsonl(&[meta(json!({})), env(2, "response_item", call)]);
        let payload = json!({"type":"verified_answer", "call_id":"question-call", "turn_id":"t1",
            "acceptance_order":2, "questions":[{"question":"Which colour?", "answer":"Blue",
                "future_answer_detail":{"value":7}}], "future_field":["retained"]});
        let second_bytes = jsonl(&[
            user(3, "An intervening message is not the answer's call."),
            env(4, "retained_context", payload.clone()),
        ]);
        let mut state = ParserState::default();
        let first = run(&rollout(), &mut state, &first_bytes, 0).unwrap();
        let actual_call = first.output.messages[0].message.id.clone();
        let mut state: ParserState =
            serde_json::from_value(serde_json::to_value(state).unwrap()).unwrap();
        let second = run(&rollout(), &mut state, &second_bytes, first.consumed).unwrap();
        let answer = second
            .output
            .events
            .iter()
            .find(|e| e.event.kind == "verified_answer")
            .unwrap();
        assert_eq!(answer.event.data, payload);
        assert_eq!(answer.event.after, Some(actual_call));
        assert_eq!(answer.event.session, session_id(THREAD));
        let written = serde_json::to_value(answer).unwrap();
        assert_eq!(written["at"], "2026-03-01T10:00:04Z");
        assert_eq!(written["at_quality"], "intrinsic");
        assert_eq!(written["at_precision"], "instant");
        assert_eq!(second.output.messages.len(), 1);
        assert_eq!(second.counts.used["retained_context"], 1);
        // The record starts after the intervening message's line and ends
        // before its own line break.
        let intervening =
            jsonl(&[user(3, "An intervening message is not the answer's call.")]).len();
        assert_eq!(
            answer.event.range,
            Some((
                (first_bytes.len() + intervening) as u64,
                (first_bytes.len() + second_bytes.len() - 1) as u64
            ))
        );
    }
}

#[test]
fn realtime_markers_keep_their_time_and_payload_without_a_message_anchor() {
    let started = json!({"type":"realtime_session_started", "id":"marker-start",
        "realtime_session_id":"realtime-one", "future_field":{"value":1}});
    let closed = json!({"type":"realtime_session_closed", "id":"marker-close",
        "realtime_session_id":"realtime-one", "outcome":"ended",
        "timestamp":"2026-03-01T10:00:09.125Z"});
    let mut closing = env(4, "realtime_item", closed.clone());
    closing["timestamp"] = Json::Null;
    let step = run(
        &rollout(),
        &mut ParserState::default(),
        &jsonl(&[
            meta(json!({})),
            user(2, "A message before the realtime activity."),
            env(3, "realtime_item", started.clone()),
            closing,
        ]),
        0,
    )
    .unwrap();
    let events: Vec<_> = step
        .output
        .events
        .iter()
        .filter(|e| e.event.kind.starts_with("realtime_session_"))
        .collect();
    assert_eq!(events.len(), 2);
    for (event, payload, time) in [
        (events[0], started, "2026-03-01T10:00:03Z"),
        (events[1], closed, "2026-03-01T10:00:09.125Z"),
    ] {
        assert_eq!(event.event.data, payload);
        assert_eq!(event.event.after, None);
        assert_eq!(event.event.session, session_id(THREAD));
        assert_eq!(serde_json::to_value(event).unwrap()["at"], time);
    }
    assert_eq!(step.output.messages.len(), 1);
    assert_eq!(step.counts.used["realtime_item"], 2);
}

#[test]
fn verified_answers_with_no_known_call_keep_an_unknown_anchor_and_time() {
    let payload = json!({"type":"verified_answer", "call_id":"unseen-call", "questions":[]});
    let mut answer = env(3, "retained_context", payload.clone());
    answer["timestamp"] = Json::Null;
    let step = run(
        &rollout(),
        &mut ParserState::default(),
        &jsonl(&[
            meta(json!({})),
            user(2, "An unrelated previous message."),
            answer,
        ]),
        0,
    )
    .unwrap();
    let answer = step
        .output
        .events
        .iter()
        .find(|e| e.event.kind == "verified_answer")
        .unwrap();
    assert_eq!(answer.event.data, payload);
    assert_eq!(answer.event.after, None);
    assert_eq!(answer.event.at, None);
    assert_eq!(
        serde_json::to_value(answer).unwrap()["at_quality"],
        "unknown"
    );
}

#[test]
fn unknown_retained_and_realtime_payloads_name_what_could_not_be_read() {
    let records = [
        env(1, "retained_context", json!({"type":"future_context"})),
        env(2, "realtime_item", json!({"type":"future_realtime"})),
        env(3, "retained_context", json!({})),
        env(4, "realtime_item", Json::Null),
        env(
            5,
            "unknown_context",
            json!({"type":"verified_answer", "call_id":"unseen"}),
        ),
    ];
    let step = run(&rollout(), &mut ParserState::default(), &jsonl(&records), 0).unwrap();
    assert_eq!(
        step.counts.skipped,
        BTreeMap::from([
            (
                "retained_context: retained_context payload type future_context has no reader"
                    .into(),
                1
            ),
            (
                "realtime_item: realtime_item payload type future_realtime has no reader".into(),
                1
            ),
            (
                "retained_context: retained_context payload type missing has no reader".into(),
                1
            ),
            (
                "realtime_item: realtime_item payload type missing has no reader".into(),
                1
            ),
            ("unknown_context: unrecognized record type".into(), 1),
        ])
    );
    assert_eq!(step.counts.records, 5);
}

#[test]
fn a_rollout_is_named_by_its_header_in_either_shape() {
    let bare = format!(r#"{{"id":"{THREAD}","timestamp":"2025-08-11T16:59:28.000Z"}}"#);
    assert_eq!(
        rollout_id(bare.as_bytes()).unwrap(),
        RecordedId::Named(THREAD.into())
    );
    let meta = format!(r#"{{"type":"session_meta","payload":{{"id":"{THREAD}"}}}}"#);
    assert_eq!(
        rollout_id(meta.as_bytes()).unwrap(),
        RecordedId::Named(THREAD.into())
    );
    let marked = format!("\u{feff}\n{meta}\n");
    let read = ROLLOUT_ID.read;
    assert_eq!(
        read(&mut marked.as_bytes()).unwrap(),
        RecordedId::Named(format!("codex:rollout:{THREAD}"))
    );
    let item = b"{\"type\":\"message\",\"id\":\"m1\",\"role\":\"user\"}\n";
    assert_eq!(
        rollout_id(item.as_slice()).unwrap(),
        RecordedId::Unrecognized
    );
    assert_eq!(
        rollout_id(&item[..item.len() - 1]).unwrap(),
        RecordedId::Unrecognized
    );
    assert_eq!(
        rollout_id(&b"{\"type\":\"session_meta\""[..]).unwrap(),
        RecordedId::Incomplete
    );
    assert_eq!(
        rollout_id(&b"not json\n"[..]).unwrap(),
        RecordedId::Unrecognized
    );
}

#[test]
fn a_spawned_threads_nickname_in_its_spawn_source_titles_it() {
    // Codex writes the spawn as `source.subagent.thread_spawn`, naming the
    // parent thread and the agent's nickname.
    let records = [meta(json!({"source": {"subagent": {"thread_spawn": {
        "parent_thread_id": PARENT, "depth": 1, "agent_nickname": "Volta", "agent_role": "explorer"}}}}))];
    let out = run(&rollout(), &mut ParserState::default(), &jsonl(&records), 0)
        .unwrap()
        .output;
    let session = out
        .sessions
        .iter()
        .find(|s| s.id.native().as_str() == THREAD)
        .unwrap();
    assert_eq!(session.kind, SessionKind::Subagent);
    let title = session.title.as_ref().unwrap();
    assert_eq!(
        (title.text.as_str(), title.source),
        ("Volta", TitleSource::AgentName)
    );
    assert!(out.links.iter().any(|l| l.kind == LinkKind::Spawn
        && l.parent.native().as_str() == PARENT
        && l.child.native().as_str() == THREAD));
}

/// Encrypted reasoning and a compaction's restated history are named where
/// the record holds them, so the index need not copy them; the place given
/// reads back as the value parsed, for enveloped and 2025 bare items alike.
#[test]
fn encrypted_reasoning_and_restated_history_are_named_in_their_records() {
    let pointed = |bytes: &[u8], field: &polylogue_model::StoredField| -> Json {
        let record: Json =
            serde_json::from_slice(bytes[field.start as usize..field.end as usize].trim_ascii())
                .unwrap();
        record.pointer(&field.pointer).unwrap().clone()
    };
    let mut records = turn();
    records.push(env(
        30,
        "compacted",
        json!({"message": "", "replacement_history": [
            {"type": "message", "id": "msg_p1", "role": "user",
             "content": [{"type": "input_text", "text": "restated prompt"}]}]}),
    ));
    let bytes = jsonl(&records);
    let step = run(&rollout(), &mut ParserState::default(), &bytes, 0).unwrap();
    let reasoning = step
        .output
        .messages
        .iter()
        .position(|row| matches!(row.message.blocks[0], Block::Thinking { .. }))
        .unwrap();
    let fields = &step.output.messages[reasoning].attributes.stored_fields;
    assert_eq!(fields.len(), 1);
    assert_eq!(
        (fields[0].block, fields[0].field.as_str()),
        (Some(0), "/signature")
    );
    assert_eq!(pointed(&bytes, &fields[0]), json!("gAAA"));
    let compaction = step
        .output
        .events
        .iter()
        .position(|row| row.event.kind == "compaction")
        .unwrap();
    let fields = &step.output.events[compaction].stored_fields;
    assert_eq!(
        (fields[0].block, fields[0].field.as_str()),
        (None, "/replacement_history")
    );
    assert_eq!(
        pointed(&bytes, &fields[0]),
        step.output.events[compaction].event.data["replacement_history"]
    );
    // A 2025 rollout's items are bare.
    let bare = jsonl(&[
        json!({"id": THREAD, "timestamp": "2025-08-11T16:59:28.000Z", "instructions": null}),
        json!({"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "gBBB"}),
    ]);
    let step = run(&rollout(), &mut ParserState::default(), &bare, 0).unwrap();
    let fields = &step.output.messages[0].attributes.stored_fields;
    assert_eq!(fields[0].pointer, "/encrypted_content");
    assert_eq!(pointed(&bare, &fields[0]), json!("gBBB"));
}

#[test]
fn peer_delivery_preserves_model_authorship_and_opaque_source_content() {
    let bytes = jsonl(&[
        json!({"type": "session_meta", "payload": {"id": THREAD}}),
        json!({"type": "response_item", "payload": {
            "type": "agent_message", "id": "from-peer",
            "author": "worker-a", "recipient": "worker-b",
            "content": [
                {"type": "input_text", "text": "A delivery with a readable note."},
                {"type": "encrypted", "encrypted_content": "opaque-fixture"}
            ]
        }}),
    ]);
    let step = run(&rollout(), &mut ParserState::default(), &bytes, 0).unwrap();
    let message = &step.output.messages[0].message;
    assert_eq!(message.role, Role::User);
    assert_eq!(
        polylogue_model::WrittenBy::of(message),
        polylogue_model::WrittenBy::Model
    );
    assert_eq!(
        message.blocks[1].text(),
        Some("A delivery with a readable note.")
    );
    assert!(
        matches!(&message.blocks[2], Block::Encrypted { ciphertext } if ciphertext == "opaque-fixture")
    );
    assert_eq!(message.blocks[2].text(), None);
    let field = &step.output.messages[0].attributes.stored_fields[0];
    assert_eq!(
        (field.block, field.field.as_str()),
        (Some(2), "/ciphertext")
    );
    let raw: Json =
        serde_json::from_slice(&bytes[field.start as usize..field.end as usize]).unwrap();
    assert_eq!(raw.pointer(&field.pointer), Some(&json!("opaque-fixture")));
}

/// The harness encrypts what one agent sends another before it writes the
/// call; the input says so and keeps everything else.
#[test]
fn an_encrypted_argument_is_said_to_be_encrypted() {
    let ciphertext = format!("gAAAAABp{}", "Ab_-".repeat(30));
    let input = |tool: &str, message: &str| {
        items::without_ciphertext(tool, json!({"target": "/root/w", "message": message}))
    };
    assert_eq!(
        input("collaboration.send_message", &ciphertext),
        json!({"target": "/root/w", "message": {"encrypted": true}})
    );
    for (tool, message) in [
        ("collaboration.send_message", "gAAAA is how a token starts"),
        ("exec_command", ciphertext.as_str()),
    ] {
        assert_eq!(input(tool, message)["message"], message);
    }
}

/// A message from another thread names it and links to it; an ordinary
/// result that only quotes the envelope stays a result.
#[test]
fn a_message_from_another_thread_is_linked_to_its_sender() {
    let envelope = format!(
        "<codex_delegation>\n  <source_thread_id>{PARENT}</source_thread_id>\n  <input>count <b>two</b> crates</input>\n</codex_delegation>"
    );
    let output = |call: Option<&str>| {
        let mut item = json!({"type": "function_call_output", "id": "out_1",
            "name": "send_message_to_thread", "namespace": "codex_tui", "output": envelope});
        if let Some(call) = call {
            item["call_id"] = json!(call);
        }
        let bytes = jsonl(&[meta(json!({})), env(2, "response_item", item)]);
        run(&rollout(), &mut ParserState::default(), &bytes, 0)
            .unwrap()
            .output
    };
    let received = output(None);
    let message = &received.messages[0].message;
    assert_eq!(
        polylogue_model::WrittenBy::of(message),
        polylogue_model::WrittenBy::Model
    );
    assert_eq!(
        message.blocks,
        [
            items::between_agents(
                Some(&json!(format!("codex:{PARENT}"))),
                Some(&json!(format!("codex:{THREAD}"))),
            ),
            Block::Text {
                text: "count <b>two</b> crates".into()
            },
        ]
    );
    let [link] = received.links.as_slice() else {
        panic!("{:?}", received.links)
    };
    assert_eq!(
        (link.kind, link.reason, link.parent.native().as_str()),
        (LinkKind::Reference, Some(ReferenceReason::Send), PARENT)
    );
    let quoted = output(Some("call_1"));
    assert!(quoted.links.is_empty());
    assert!(matches!(
        quoted.messages[0].message.blocks[0],
        Block::ToolResult { .. }
    ));
}

/// A finished subagent leaves the carried state: after any number of
/// children have started and completed, the state is what it was with none.
#[test]
fn completed_subagents_leave_the_carried_state() {
    let activity = |ordinal: u64, n: u64, kind: &str| {
        env(
            ordinal,
            "event_msg",
            json!({"type": "item_completed", "thread_id": THREAD, "turn_id": "t1",
            "item": {"type": "SubAgentActivity", "id": format!("act-{n}-{kind}"),
                     "agent_thread_id": format!("019b0000-0000-7000-8000-{n:012}"), "kind": kind},
            "completed_at_ms": 1}),
        )
    };
    let carried = |children: u64| {
        let mut records = vec![meta(json!({}))];
        for n in 0..children {
            records.push(activity(2 + 2 * n, n, "started"));
            records.push(activity(3 + 2 * n, n, "completed"));
        }
        let mut parser_state = ParserState::default();
        let step = run(&rollout(), &mut parser_state, &jsonl(&records), 0).unwrap();
        let spawns = step
            .output
            .links
            .iter()
            .filter(|l| l.kind == LinkKind::Spawn)
            .count() as u64;
        assert_eq!(spawns, children);
        serde_json::to_vec(&parser_state).unwrap().len()
    };
    assert_eq!(carried(32), carried(0));
}

/// Codex splits a long thread across files: a later page's header names the
/// same thread and the number of its records the page continues from
/// (`history_base`). Each file is its own input, named by the thread and, for
/// a later page, that record; both state the one session, and the page holds
/// only its own messages.
#[test]
fn a_paginated_thread_is_one_session_across_its_files() {
    let page_id = "019a0000-0000-7000-8000-00000000ffff";
    let first = jsonl(&[
        meta(json!({"history_mode": "paginated"})),
        user(2, "first page prompt"),
        env(
            3,
            "response_item",
            json!({"type": "message", "role": "assistant",
            "content": [{"type": "output_text", "text": "first page answer"}]}),
        ),
    ]);
    let page = jsonl(&[
        meta(json!({"history_mode": "paginated",
            "history_base": {"thread_id": THREAD, "end_ordinal_exclusive": 3,
                             "end_byte_offset": first.len()}})),
        user(2, "second page prompt"),
    ]);
    let read = ROLLOUT_ID.read;
    assert_eq!(
        read(&mut first.as_slice()).unwrap(),
        RecordedId::Named(format!("codex:rollout:{THREAD}"))
    );
    assert_eq!(
        read(&mut page.as_slice()).unwrap(),
        RecordedId::Named(format!("codex:rollout:{THREAD}:page:3"))
    );
    // A base naming another thread is not a page of this one.
    let other = jsonl(&[meta(json!({"history_mode": "paginated",
        "history_base": {"thread_id": PARENT, "end_ordinal_exclusive": 3, "end_byte_offset": 1}}))]);
    assert_eq!(
        read(&mut other.as_slice()).unwrap(),
        RecordedId::Named(format!("codex:rollout:{THREAD}"))
    );
    assert!(matches!(
        File::from_path(Path::new(&format!(
            "rollout-2026-12-06T10-14-45-{THREAD}_{page_id}.jsonl"
        ))),
        Some(File::Rollout { thread: Some(thread) }) if thread == THREAD
    ));
    let texts = |bytes: &[u8]| {
        let step = run(&rollout(), &mut ParserState::default(), bytes, 0).unwrap();
        final_messages(&[step])
            .into_iter()
            .map(|m| {
                assert_eq!(m.session.native().as_str(), THREAD);
                crate::content_ids::text(&m.blocks)
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(texts(&first), ["first page prompt", "first page answer"]);
    assert_eq!(texts(&page), ["second page prompt"]);
}

/// A thread started without a terminal (`codex exec`) took its prompts from
/// the program that started it, so their writer is unknown; a spawned
/// subagent's prompts are the delegating agent's; a prompt typed into the
/// terminal is the person's.
#[test]
fn prompt_writers_follow_how_the_thread_was_started() {
    let writer = |header: Json| {
        let bytes = jsonl(&[meta(header), user(2, "run the tests")]);
        let step = run(&rollout(), &mut ParserState::default(), &bytes, 0).unwrap();
        let message = &final_messages(&[step])[0];
        (polylogue_model::WrittenBy::of(message), message.prompt_kind)
    };
    assert_eq!(
        writer(json!({"source": "exec", "originator": "codex_exec"})),
        (polylogue_model::WrittenBy::Unknown, None)
    );
    assert_eq!(
        writer(json!({"source": {"subagent": {"thread_spawn": {"parent_thread_id": PARENT}}}})),
        (polylogue_model::WrittenBy::Model, Some(PromptKind::Model))
    );
    assert_eq!(
        writer(json!({})),
        (polylogue_model::WrittenBy::Human, Some(PromptKind::Prose))
    );
}

/// What the harness puts in the user role is the harness's: versions that
/// name each content part say so, and earlier ones are known by how the
/// text opens. The person's own text is theirs however it opens.
#[test]
fn user_items_the_harness_composed_are_not_the_persons() {
    let item = |ordinal: u64, text: &str, kinds: Json| {
        let mut payload = json!({"type": "message", "role": "user",
            "content": [{"type": "input_text", "text": text}]});
        if !kinds.is_null() {
            payload["internal_chat_message_metadata_passthrough"] =
                json!({"turn_id": "t1", "content_item_kinds": kinds});
        }
        env(ordinal, "response_item", payload)
    };
    let records = [
        meta(json!({})),
        item(
            2,
            "<goal_context>\nContinue working toward the active thread goal.\n</goal_context>",
            Json::Null,
        ),
        item(
            3,
            "Warning: The maximum number of unified exec processes you can keep open is 60 and you currently have 60 processes open.",
            Json::Null,
        ),
        item(
            4,
            "Warning: apply_patch was requested via exec_command. Use the apply_patch tool instead of exec_command.",
            Json::Null,
        ),
        item(
            5,
            "Continue with the queued work.",
            json!(["goal.internal_context"]),
        ),
        item(6, "Warning: the cache is cold, wait for it", Json::Null),
        item(7, "<goal_context> is the tag I mean", json!(["user.text"])),
        item(8, "run the tests", json!(["user.image", "user.text"])),
    ];
    let step = run(&rollout(), &mut ParserState::default(), &jsonl(&records), 0).unwrap();
    let kinds: Vec<_> = final_messages(&[step])
        .iter()
        .map(|m| (polylogue_model::WrittenBy::of(m), m.prompt_kind))
        .collect();
    let harness = (
        polylogue_model::WrittenBy::Harness,
        Some(PromptKind::Harness),
    );
    let person = (polylogue_model::WrittenBy::Human, Some(PromptKind::Prose));
    assert_eq!(
        kinds,
        [harness, harness, harness, harness, person, person, person]
    );
}

/// A thread spawned without a fork holds only its own records, whatever
/// ordinal its header carries: they stay in its session and its prompt is
/// the delegating agent's.
#[test]
fn a_spawned_thread_without_a_fork_keeps_its_own_records() {
    let records = [
        meta(
            json!({"thread_source": "subagent", "parent_thread_id": PARENT,
            "subagent_history_start_ordinal": 9,
            "source": {"subagent": {"thread_spawn": {"parent_thread_id": PARENT}}}}),
        ),
        user(2, "Review the change and report."),
        env(
            3,
            "response_item",
            json!({"type": "message", "id": "msg_c1", "role": "assistant",
            "content": [{"type": "output_text", "text": "No findings."}]}),
        ),
    ];
    let step = run(&rollout(), &mut ParserState::default(), &jsonl(&records), 0).unwrap();
    let messages = final_messages(&[step]);
    let stated: Vec<_> = messages
        .iter()
        .map(|m| {
            (
                m.session.native().as_str(),
                m.role,
                polylogue_model::WrittenBy::of(m),
            )
        })
        .collect();
    assert_eq!(
        stated,
        [
            (THREAD, Role::User, polylogue_model::WrittenBy::Model),
            (THREAD, Role::Assistant, polylogue_model::WrittenBy::Model),
        ]
    );
}

/// Codex before 0.149 writes a fork's copied-history ordinal as its whole
/// record count. The copy ends at the fork's first prompt, the message of
/// the last spawn call it copied: that prompt and what follows are the
/// fork's own, and the prompt is the delegating agent's.
#[test]
fn an_older_fork_keeps_its_own_records_after_the_copy() {
    let fork = "fork-source";
    let records = [
        meta(
            json!({"cli_version": "0.147.0", "thread_source": "subagent",
            "parent_thread_id": fork, "forked_from_id": fork,
            "subagent_history_start_ordinal": 6}),
        ),
        user(2, "Check the parser."),
        env(
            3,
            "response_item",
            json!({"type": "function_call", "name": "spawn_agent", "id": "fc_spawn",
            "arguments": "{\"message\":\"Read codex.rs and report.\",\"fork_context\":true}",
            "call_id": "call_sp"}),
        ),
        user(4, "Read codex.rs and report."),
        env(
            5,
            "response_item",
            json!({"type": "message", "id": "msg_own", "role": "assistant",
            "content": [{"type": "output_text", "text": "Reported."}]}),
        ),
    ];
    let input = jsonl(&records);
    for whole in 0..records.len() {
        // Read in two parts, with the state between them stored.
        let cut = jsonl(&records[..whole]).len();
        let mut state = ParserState::default();
        let first = run(&rollout(), &mut state, &input[..cut], 0).unwrap();
        let mut state = serde_json::from_value(serde_json::to_value(state).unwrap()).unwrap();
        let second = run(&rollout(), &mut state, &input[cut..], cut as u64).unwrap();
        let steps = [first, second];
        let messages = final_messages(&steps);
        let stated: Vec<_> = messages
            .iter()
            .map(|m| {
                (
                    m.session.native().as_str(),
                    m.role,
                    polylogue_model::WrittenBy::of(m),
                )
            })
            .collect();
        assert_eq!(
            stated,
            [
                (fork, Role::User, polylogue_model::WrittenBy::Human),
                (fork, Role::Assistant, polylogue_model::WrittenBy::Model),
                (THREAD, Role::User, polylogue_model::WrittenBy::Model),
                (THREAD, Role::Assistant, polylogue_model::WrittenBy::Model),
            ],
            "cut after {whole} records"
        );
        let fork_link = steps
            .iter()
            .flat_map(|step| &step.output.links)
            .find(|link| link.copies_prefix)
            .expect("fork relation");
        assert_eq!(
            fork_link.branch_point.as_ref().unwrap().native().as_str(),
            "fc_spawn"
        );
    }
}

/// A message item's role is one the Responses item format defines; one with
/// another role or none is an unreadable record, never given a guessed role
/// (docs/capture.md, "A bad record is not a bad file").
#[test]
fn a_message_with_an_unknown_role_is_an_unreadable_record() {
    let message = |o: u64, role: Json| {
        env(
            o,
            "response_item",
            json!({"type": "message", "role": role,
            "content": [{"type": "input_text", "text": format!("item {o}")}]}),
        )
    };
    let records = [
        meta(json!({})),
        message(2, json!("developer")),
        message(3, json!("system")),
        message(4, json!("narrator")),
        message(5, Json::Null),
        user(6, "still read"),
    ];
    let mut parser_state = ParserState::default();
    let step = run(&rollout(), &mut parser_state, &jsonl(&records), 0).unwrap();
    let msgs = final_messages(std::slice::from_ref(&step));
    assert_eq!(
        msgs.iter().map(|m| (m.role, m.text())).collect::<Vec<_>>(),
        [
            (Role::System, "item 2".to_owned()),
            (Role::System, "item 3".to_owned()),
            (Role::User, "still read".to_owned()),
        ]
    );
    assert_eq!(
        step.counts.unreadable,
        BTreeMap::from([
            (
                "response_item/message: a message with no role".to_owned(),
                1
            ),
            ("response_item/message: unknown role narrator".to_owned(), 1),
        ])
    );
}

#[test]
fn shared_item_bytes_take_their_time_and_span_from_each_envelope() {
    let inner = "2026-03-01T09:00:00.123456Z";
    let outer = "2026-03-01T10:00:00Z";
    let item = json!({"type":"reasoning","timestamp":inner,"encrypted_content":"opaque"});
    let input = jsonl(&[
        json!({"type":"response_item","timestamp":outer,"payload":item}),
        json!({"type":"response_item","timestamp":"invalid","payload":item}),
        item,
    ]);
    let step = run(&rollout(), &mut ParserState::default(), &input, 0).unwrap();
    assert_eq!(step.counts.used["response_item/reasoning"], 3);
    let rows = step.output.messages;
    assert_eq!(rows.len(), 3);
    for (row, time) in rows.iter().zip([outer, inner, inner]) {
        assert_eq!(
            row.message.at,
            polylogue_model::Timestamp::parse_rfc3339(time)
        );
        let field = &row.attributes.stored_fields[0];
        assert_eq!((field.start, field.end), (row.offset, row.end));
        let bytes = &input[field.start as usize..field.end as usize];
        let record: Json = serde_json::from_slice(bytes).unwrap();
        assert_eq!(record.pointer(&field.pointer), Some(&json!("opaque")));
    }
    assert!(
        rows.windows(2)
            .all(|pair| pair[0].end + 1 == pair[1].offset)
    );
}

/// The sessions a fork's messages land in, for a header and first own prompt.
fn fork_sessions(header: serde_json::Value, prompt: &str) -> Vec<String> {
    let records = [
        meta(header),
        user(2, "Check the parser."),
        env(
            3,
            "response_item",
            json!({"type": "function_call", "name": "spawn_agent", "id": "fc_spawn",
            "arguments": "{\"message\":\"Read codex.rs and report.\",\"fork_context\":true}",
            "call_id": "call_sp"}),
        ),
        user(4, prompt),
        env(
            5,
            "response_item",
            json!({"type": "message", "id": "msg_own", "role": "assistant",
            "content": [{"type": "output_text", "text": "Reported."}]}),
        ),
    ];
    let step = run(&rollout(), &mut ParserState::default(), &jsonl(&records), 0).unwrap();
    final_messages(std::slice::from_ref(&step))
        .iter()
        .map(|m| m.session.native().as_str().to_owned())
        .collect()
}

#[test]
fn the_older_fork_boundary_applies_only_where_the_version_cannot_state_it() {
    let fork = "fork-source";
    let header = |version: Option<&str>| {
        let mut header = json!({"thread_source": "subagent", "parent_thread_id": fork,
            "forked_from_id": fork, "subagent_history_start_ordinal": 6});
        // `meta` states a current version unless the header overrides it.
        header["cli_version"] = version.map_or(Json::Null, |version| json!(version));
        header
    };
    let whole_copy = [fork, fork, fork, fork];
    let own_after = [fork, fork, THREAD, THREAD];
    // From 0.149 the header's ordinal is the boundary, even at the end.
    assert_eq!(
        fork_sessions(header(Some("0.149.0")), "Read codex.rs and report."),
        whole_copy
    );
    // An older fork whose prompt matches no spawn message keeps the stated
    // boundary: nothing in the records locates another.
    assert_eq!(
        fork_sessions(header(Some("0.147.0")), "Something else entirely."),
        whole_copy
    );
    // A header without a version is read as an older one.
    assert_eq!(
        fork_sessions(header(None), "Read codex.rs and report."),
        own_after
    );
}

/// A byte order mark or blank lines ahead of the header do not change how
/// the rollout's usage counters are read: the first record still starts
/// them from zero.
#[test]
fn a_byte_order_mark_or_leading_blank_line_starts_usage_the_same() {
    let body = jsonl(&turn());
    let read = |input: &[u8]| {
        let mut state = ParserState::default();
        let step = run(&rollout(), &mut state, input, 0).unwrap();
        (
            reports(&step),
            serde_json::to_value(&state).unwrap()["usage"].clone(),
        )
    };
    let plain = read(&body);
    for prefix in [&b"\xEF\xBB\xBF"[..], b"\n\n"] {
        let mut input = prefix.to_vec();
        input.extend(&body);
        assert_eq!(read(&input), plain, "prefix {prefix:?}");
    }
}

/// Fields beside a checked item's payload are accounted too, so a new
/// envelope field is reported unread rather than lost.
#[test]
fn envelope_fields_beside_a_checked_payload_are_accounted() {
    let mut reasoning = env(
        2,
        "response_item",
        json!({"type": "reasoning", "summary": [], "content": null}),
    );
    reasoning["history_sequence"] = json!(4);
    reasoning["sampled_through_sequence"] = json!(3);
    let mut message = user(3, "hello");
    message["client_authored"] = json!(true);
    let step = run(
        &rollout(),
        &mut ParserState::default(),
        &jsonl(&[meta(json!({})), reasoning, message]),
        0,
    )
    .unwrap();
    let unread: Vec<_> = step
        .counts
        .unread_fields
        .keys()
        .filter(|path| path.contains(" envelope."))
        .cloned()
        .collect();
    for field in [
        "history_sequence",
        "sampled_through_sequence",
        "client_authored",
    ] {
        assert!(
            unread
                .iter()
                .any(|path| path.ends_with(&format!(".{field}"))),
            "{field} missing from {unread:?}"
        );
    }
    assert!(
        !unread
            .iter()
            .any(|path| path.ends_with(".ordinal") || path.ends_with(".timestamp")),
        "{unread:?}"
    );
}

#[test]
fn completion_disagreement_is_a_field_fault_and_keeps_the_record() {
    for (answer, expected) in [("One test fails.", 0), ("All passed.", 1)] {
        let mut records = turn();
        let mut end = records.pop().unwrap();
        end["payload"]["last_agent_message"] = json!(answer);
        let bytes = jsonl(&records);
        let mut state = ParserState::default();
        let initial = run(&rollout(), &mut state, &bytes, 0).unwrap();
        assert!(initial.counts.field_faults.is_empty());
        let mut resumed = serde_json::from_value(serde_json::to_value(state).unwrap()).unwrap();
        let step = run(&rollout(), &mut resumed, &jsonl(&[end]), bytes.len() as u64).unwrap();
        assert_eq!(step.counts.field_faults.values().sum::<u64>(), expected);
        assert!(step.counts.unreadable.is_empty());
        let event = &step
            .output
            .events
            .iter()
            .find(|row| row.event.kind == "task_complete")
            .unwrap()
            .event;
        assert_eq!(event.data["last_agent_message"], answer);
    }
}

#[test]
fn numeric_rollout_clocks_preserve_units_and_unknown_precision() {
    for (clock, expected) in [
        (json!(1772359200), Some(1772359200000)),
        (json!(1772359200123_i64), Some(1772359200123)),
        (json!(1772359200123456_i64), None),
    ] {
        let mut prompt = user(2, "orchard");
        prompt["timestamp"] = clock;
        let step = run(
            &rollout(),
            &mut ParserState::default(),
            &jsonl(&[meta(json!({})), prompt]),
            0,
        )
        .unwrap();
        assert_eq!(
            final_messages(&[step])[0].at.map(|at| at.unix_ms()),
            expected
        );
    }
}

#[test]
fn absent_output_is_not_an_empty_string_or_a_missing_result() {
    let mut records = vec![
        meta(json!({})),
        env(2, "turn_context", json!({"turn_id":"orchard"})),
    ];
    for id in ["empty", "absent", "unresolved"] {
        records.push(env(
            3,
            "response_item",
            json!({"type":"function_call","name":"exec_command","arguments":"{}","call_id":id}),
        ));
    }
    records.push(env(
        4,
        "response_item",
        json!({"type":"function_call_output","call_id":"absent"}),
    ));
    records.push(env(
        5,
        "response_item",
        json!({"type":"function_call_output","call_id":"empty","output":""}),
    ));
    let step = run(&rollout(), &mut ParserState::default(), &jsonl(&records), 0).unwrap();
    let messages = final_messages(&[step]);
    let mut results = Vec::new();
    for message in &messages {
        assert_eq!(message.attrs["turn_id"], "orchard");
        if let Block::ToolResult {
            call_id, output, ..
        } = &message.blocks[0]
        {
            results.push((call_id.as_deref(), output.as_deref()));
        }
    }
    assert_eq!(results, [(Some("absent"), None), (Some("empty"), Some(""))]);
}

#[test]
fn item_clocks_keep_both_endpoints_independently_of_message_time() {
    let mut records = turn();
    let command = &mut records[7]["payload"];
    command["started_at_ms"] = json!(1000);
    command["completed_at_ms"] = json!(3500);
    records.push(env(14,"event_msg",json!({"type":"item_completed","turn_id":"t1","started_at_ms":4000,"completed_at_ms":4800,"item":{"type":"AgentMessage","id":"answer"}})));
    let step = run(&rollout(), &mut ParserState::default(), &jsonl(&records), 0).unwrap();
    let clocks: Vec<_> = step
        .output
        .events
        .iter()
        .filter(|e| e.event.kind == "item_time")
        .map(|row| {
            let item = &row.event.data;
            (
                item["turn_id"].as_str(),
                item["item_id"].as_str(),
                item["started_at_ms"].as_i64(),
                item["completed_at_ms"].as_i64(),
            )
        })
        .collect();
    assert_eq!(
        clocks,
        [
            (Some("t1"), Some("call_1"), Some(1000), Some(3500)),
            (Some("t1"), Some("answer"), Some(4000), Some(4800))
        ]
    );
}

#[test]
fn spawn_identity_is_independent_of_the_session_title() {
    let records = [meta(
        json!({"source":{"subagent":{"thread_spawn":{"parent_thread_id":PARENT,"agent_path":"/root/check","agent_role":"worker","agent_nickname":"Volta"}}}}),
    )];
    let step = run(&rollout(), &mut ParserState::default(), &jsonl(&records), 0).unwrap();
    let facts = &step
        .output
        .events
        .iter()
        .find(|e| e.event.kind == "thread_facts")
        .unwrap()
        .event
        .data;
    assert_eq!(
        facts,
        &json!({"agent_path":"/root/check","agent_role":"worker","agent_nickname":"Volta"})
    );
    let plain = run(
        &rollout(),
        &mut ParserState::default(),
        &jsonl(&[meta(json!({}))]),
        0,
    )
    .unwrap();
    assert!(
        !plain
            .output
            .events
            .iter()
            .any(|e| e.event.kind == "thread_facts")
    );
}

#[test]
fn turn_events_keep_the_recorded_clocks_duration_and_structured_failure() {
    let records = [
        meta(json!({})),
        env(
            2,
            "event_msg",
            json!({"type":"task_started","turn_id":"first","started_at":1772359202}),
        ),
        env(
            3,
            "event_msg",
            json!({"type":"error","turn_id":"first","codex_error_info":"usage_limit_exceeded","message":"Quota reached"}),
        ),
        env(
            4,
            "event_msg",
            json!({"type":"task_complete","turn_id":"first","completed_at":1772359204,"duration_ms":1750}),
        ),
        env(
            5,
            "event_msg",
            json!({"type":"task_started","turn_id":"second"}),
        ),
        user(6, "usage_limit_exceeded"),
    ];
    let step = run(&rollout(), &mut ParserState::default(), &jsonl(&records), 0).unwrap();
    let events: Vec<_> = step
        .output
        .events
        .iter()
        .filter(|e| e.event.data["turn_id"] == "first")
        .map(|e| &e.event)
        .collect();
    assert_eq!(events.len(), 3);
    assert_eq!(events[0].data["started_at"], 1772359202);
    assert_eq!(events[1].kind, "error");
    assert_eq!(events[1].data["codex_error_info"], "usage_limit_exceeded");
    assert_eq!(events[1].data["message"], "Quota reached");
    assert_eq!(events[2].data["completed_at"], 1772359204);
    assert_eq!(events[2].data["duration_ms"], 1750);
}

#[test]
fn late_output_does_not_inherit_another_turns_status() {
    let records = [
        meta(json!({})),
        env(2, "turn_context", json!({"turn_id":"second"})),
        env(
            3,
            "response_item",
            json!({"type":"function_call","name":"exec_command","arguments":"{}","call_id":"same"}),
        ),
        env(
            4,
            "event_msg",
            json!({"type":"item_completed","turn_id":"second","item":{"type":"CommandExecution","id":"same","status":"failed","exit_code":11,"durationMs":51}}),
        ),
        env(
            5,
            "response_item",
            json!({"type":"function_call_output","turn_id":"first","call_id":"same","output":"orchard"}),
        ),
        env(
            6,
            "response_item",
            json!({"type":"function_call_output","turn_id":"second","call_id":"same","output":"meadow"}),
        ),
    ];
    let step = run(&rollout(), &mut ParserState::default(), &jsonl(&records), 0).unwrap();
    let messages = final_messages(&[step]);
    let durations: Vec<_> = messages
        .iter()
        .filter_map(|m| match &m.blocks[0] {
            Block::ToolResult {
                reported_duration_ms,
                ..
            } => Some((m.attrs["turn_id"].as_str(), *reported_duration_ms)),
            _ => None,
        })
        .collect();
    assert_eq!(
        durations,
        [(Some("first"), None), (Some("second"), Some(51))]
    );
}

#[test]
fn a_scripts_command_that_ends_in_a_later_turn_keeps_its_command_and_output() {
    let call = |second, turn: &str, id: &str| {
        env(
            second,
            "response_item",
            json!({"type":"function_call","name":"exec_command","arguments":"{}",
                "turn_id":turn,"call_id":id}),
        )
    };
    let ended = |second, turn: &str, id: &str, output: &str| {
        env(
            second,
            "event_msg",
            json!({"type":"item_completed","turn_id":turn,"item":{"type":"CommandExecution",
                "id":id,"command":["sh","-c","make orchard"],"status":"completed","exit_code":0,
                "aggregated_output":output,"durationMs":70}}),
        )
    };
    let records = [
        meta(json!({})),
        env(
            2,
            "event_msg",
            json!({"type":"task_started","turn_id":"first"}),
        ),
        call(3, "first", "call_open"),
        env(
            4,
            "event_msg",
            json!({"type":"turn_aborted","turn_id":"first"}),
        ),
        env(
            5,
            "event_msg",
            json!({"type":"task_started","turn_id":"second"}),
        ),
        // A script of the first turn started this one: no call item names it.
        ended(6, "first", "exec-inner", "apples"),
        // This one has its call above.
        ended(7, "first", "call_open", "pears"),
    ];
    let bytes = jsonl(&records);
    let whole = run(&rollout(), &mut ParserState::default(), &bytes, 0).unwrap();
    let cut = jsonl(&records[..5]).len();
    let mut parser_state = ParserState::default();
    let first = run(&rollout(), &mut parser_state, &bytes[..cut], 0).unwrap();
    let rest = run(&rollout(), &mut parser_state, &bytes[cut..], cut as u64).unwrap();
    for steps in [vec![whole], vec![first, rest]] {
        let ends: Vec<_> = steps
            .iter()
            .flat_map(|step| &step.output.background)
            .map(|end| (end.task_id.clone(), end.turn_id.clone()))
            .collect();
        assert_eq!(ends, [("call_open".to_owned(), Some("first".to_owned()))]);
        let messages = final_messages(&steps);
        let commands: Vec<_> = messages
            .iter()
            .filter(|message| message.id.native().as_str() == "exec-inner")
            .collect();
        assert_eq!(commands.len(), 1);
        assert_eq!(commands[0].attrs["turn_id"], "first");
        assert_eq!(commands[0].duration_ms, Some(70));
        assert!(matches!(&commands[0].blocks[0],
            Block::ToolCall { command: Some(command), .. } if command == "make orchard"));
        assert!(matches!(&commands[0].blocks[1],
            Block::ToolResult { outcome: ToolOutcome::ExitZero, output: Some(output), .. } if output == "apples"));
        assert!(
            !messages
                .iter()
                .any(|message| message.id.native().as_str() == "call_open")
        );
    }
}

#[test]
fn hazard_absent_prompt_text_is_not_an_empty_prompt() {
    let input = jsonl(&[
        meta(json!({})),
        env(2, "event_msg", json!({"type":"user_message"})),
    ]);
    let step = run(&rollout(), &mut ParserState::default(), &input, 0).unwrap();
    assert!(step.output.messages.is_empty());
    assert_eq!(step.counts.unreadable.values().sum::<u64>(), 1);
}

#[test]
fn codex_delivery_requires_the_native_recipient_turn_client_and_whole_text() {
    let text = "Message from agent:codex:peer (delivery:note-0, annotation:note):\nReview";
    let mut prompt = user(2, text);
    prompt["payload"]["turn_id"] = json!("turn");
    let completed = env(
        3,
        "event_msg",
        json!({"type":"item_completed","thread_id":THREAD,"turn_id":"turn",
        "item":{"type":"UserMessage","client_id":"note-0","content":[{"type":"text","text":text}]}}),
    );
    for (field, value) in [
        ("/thread_id", json!(PARENT)),
        ("/turn_id", json!("other")),
        ("/item/client_id", Json::Null),
        ("/item/content/0/text", json!("different")),
        ("/item/type", json!("AgentMessage")),
        (
            "/item/content",
            json!([{"type":"text","text":text},{"type":"text","text":"quoted"}]),
        ),
    ] {
        let mut other = completed.clone();
        *other["payload"].pointer_mut(field).unwrap() = value;
        let bytes = jsonl(&[meta(json!({})), prompt.clone(), other]);
        let step = run(&rollout(), &mut ParserState::default(), &bytes, 0).unwrap();
        assert_eq!(
            final_messages(&[step])[0].prompt_kind,
            Some(PromptKind::Prose),
            "{field}"
        );
    }
}

#[test]
fn trace_git_codex_exec_reads_only_a_direct_success() {
    let output =
        "Chunk ID: 1\nWall time: 0.1 seconds\nProcess exited with code 0\nOutput:\nobject\n";
    let bytes = jsonl(&[
        meta(json!({})),
        env(
            2,
            "response_item",
            json!({"type":"function_call","name":"exec_command","arguments":"{\"cmd\":\"git write-tree\"}","call_id":"c"}),
        ),
        env(
            3,
            "response_item",
            json!({"type":"function_call_output","call_id":"c","output":output}),
        ),
    ]);
    let step = run(&rollout(), &mut ParserState::default(), &bytes, 0).unwrap();
    let mut messages = final_messages(&[step]);
    let (left, right) = messages.split_at_mut(1);
    let call = &mut left[0].blocks[0];
    let result = &right[0].blocks[0];
    assert_eq!(
        exec_output(call, result),
        Some(("git write-tree", "object\n"))
    );
    if let Block::ToolCall { run_by_script, .. } = call {
        *run_by_script = true;
    }
    assert_eq!(exec_output(call, result), None);
}
