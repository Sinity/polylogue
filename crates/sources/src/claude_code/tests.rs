use super::*;
use crate::parse::run;
use serde_json::json;
use std::collections::{BTreeMap, HashMap};

/// The rule as a file found at a location meets it: its first bytes alone.
fn recognize(path: &std::path::Path, head: &[u8]) -> bool {
    super::recognize(path, &crate::document::Head::new(head))
}

fn main_file(stem: &str) -> ClaudeCode {
    ClaudeCode {
        file: File::Main { stem: stem.into() },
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

/// Settles a run of steps' chain-local names and applies them the way the
/// writer does for one input: a row at the same offset replaces the earlier
/// one, and of several versions of one message the earliest in the input is
/// shown.
fn final_messages(steps: &[crate::parse::ParseStep]) -> Vec<Message> {
    let mut rows: BTreeMap<u64, Message> = BTreeMap::new();
    for step in &crate::chain_names::tests::settled(steps) {
        for row in &step.output.messages {
            rows.insert(row.offset, row.message.clone());
        }
    }
    let mut seen = HashMap::new();
    rows.into_values()
        .filter(|m| seen.insert(m.id.clone(), ()).is_none())
        .collect()
}

fn assistant(uuid: &str, msg_id: &str, block: Json) -> Json {
    json!({"type":"assistant","uuid":uuid,"sessionId":"s1","timestamp":"2026-01-01T00:00:00Z",
           "message":{"id":msg_id,"role":"assistant","model":"claude-opus-5-5","content":[block],
                      "usage":{"input_tokens":3,"output_tokens":5}}})
}

fn conversation() -> Vec<Json> {
    vec![
        json!({"type":"user","uuid":"u1","sessionId":"s1","timestamp":"2026-01-01T00:00:00Z",
               "cwd":"/repo","gitBranch":"main","version":"2.1.0",
               "message":{"role":"user","content":"run the tests"}}),
        assistant(
            "a1",
            "msg_1",
            json!({"type":"thinking","thinking":"plan","signature":"sig"}),
        ),
        assistant("a2", "msg_1", json!({"type":"text","text":"Running."})),
        assistant(
            "a3",
            "msg_1",
            json!({"type":"tool_use","id":"toolu_1","name":"Bash","input":{"command":"cargo test"}}),
        ),
        json!({"type":"user","uuid":"u2","parentUuid":"a3","sessionId":"s1","timestamp":"2026-01-01T00:00:01Z",
               "message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","is_error":true,"content":"failed\nExit code 101"}]}}),
        assistant(
            "a4",
            "msg_2",
            json!({"type":"text","text":"One test fails."}),
        ),
    ]
}

#[test]
fn a_response_split_over_records_is_one_message() {
    let mut parser_state = ParserState::default();
    let step = run(
        &main_file("s1"),
        &mut parser_state,
        &jsonl(&conversation()),
        0,
    )
    .unwrap();
    let msgs = final_messages(&[step]);
    let ids: Vec<_> = msgs.iter().map(|m| m.id.native().as_str()).collect();
    assert_eq!(ids, ["u1", "a1", "u2", "a4"]);
    assert_eq!(msgs[1].blocks.len(), 3);
    assert_eq!(
        msgs[0].prompt_kind,
        Some(polylogue_model::PromptKind::Prose)
    );
    assert_eq!(
        msgs[2].prompt_kind,
        Some(polylogue_model::PromptKind::Harness)
    );
    let polylogue_model::Block::ToolResult {
        outcome, call_id, ..
    } = &msgs[2].blocks[0]
    else {
        panic!("{:?}", msgs[2].blocks)
    };
    assert_eq!(call_id.as_deref(), Some("toolu_1"));
    assert_eq!(
        *outcome,
        ToolOutcome::Error {
            reason: Some(ErrorReason::ExitCode(101))
        }
    );
}

#[test]
fn parsing_in_appended_bytes_equals_parsing_at_once() {
    let bytes = jsonl(&conversation());
    let whole = {
        let mut parser_state = ParserState::default();
        final_messages(&[run(&main_file("s1"), &mut parser_state, &bytes, 0).unwrap()])
    };
    for cut in 0..=bytes.len() {
        let parser = main_file("s1");
        let mut parser_state = ParserState::default();
        let first = run(&parser, &mut parser_state, &bytes[..cut], 0).unwrap();
        let mut parser_state: ParserState =
            serde_json::from_value(serde_json::to_value(&parser_state).unwrap()).unwrap();
        let used = first.consumed as usize;
        let second = run(&parser, &mut parser_state, &bytes[used..], used as u64).unwrap();
        assert_eq!(final_messages(&[first, second]), whole, "cut at {cut}");
    }
}

#[test]
fn a_late_continuation_reopens_its_response() {
    let records = vec![
        assistant("a1", "msg_1", json!({"type":"text","text":"part one"})),
        assistant("b1", "msg_2", json!({"type":"text","text":"other"})),
        assistant("a2", "msg_1", json!({"type":"text","text":"part two"})),
    ];
    let mut parser_state = ParserState::default();
    let step = run(&main_file("s1"), &mut parser_state, &jsonl(&records), 0).unwrap();
    let msgs = final_messages(&[step]);
    assert_eq!(msgs.len(), 2);
    let first = msgs
        .iter()
        .find(|m| m.id.native().as_str() == "a1")
        .unwrap();
    assert_eq!(first.text(), "part one\n\npart two");
}

#[test]
fn a_repeated_uuid_keeps_the_first_record() {
    let records = vec![
        json!({"type":"user","uuid":"u1","sessionId":"s1","message":{"role":"user","content":"original"}}),
        json!({"type":"user","uuid":"u1","sessionId":"s1","message":{"role":"user","content":"conflicting"}}),
    ];
    let mut parser_state = ParserState::default();
    let step = run(&main_file("s1"), &mut parser_state, &jsonl(&records), 0).unwrap();
    assert_eq!(step.output.messages.len(), 2);
    let msgs = final_messages(&[step]);
    assert_eq!(msgs.len(), 1);
    assert_eq!(msgs[0].text(), "original");
}

#[test]
fn a_response_accepts_distinct_uuids_and_discards_conflicting_repeats() {
    let records = [
        assistant("a1", "msg_1", json!({"type":"text","text":"first"})),
        assistant("a2", "msg_1", json!({"type":"text","text":"second"})),
        assistant(
            "a1",
            "msg_1",
            json!({"type":"text","text":"replaced first"}),
        ),
        assistant(
            "a2",
            "msg_1",
            json!({"type":"text","text":"replaced second"}),
        ),
    ];
    for split in [0, 2, records.len()] {
        let parser = main_file("s1");
        let mut state = ParserState::default();
        let prefix = jsonl(&records[..split]);
        let suffix = jsonl(&records[split..]);
        let first = run(&parser, &mut state, &prefix, 0).unwrap();
        let next = run(&parser, &mut state, &suffix, prefix.len() as u64).unwrap();
        let messages = final_messages(&[first, next]);
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].id.native().as_str(), "a1");
        assert_eq!(messages[0].text(), "first\n\nsecond");
    }
}

#[test]
fn copied_history_stays_in_its_original_session() {
    let records = vec![
        json!({"type":"user","uuid":"old","sessionId":"s1","message":{"role":"user","content":"earlier"}}),
        json!({"type":"user","uuid":"new","sessionId":"s2","message":{"role":"user","content":"resumed"}}),
    ];
    let mut parser_state = ParserState::default();
    let step = run(&main_file("s2"), &mut parser_state, &jsonl(&records), 0).unwrap();
    let out = &step.output;
    assert_eq!(out.messages[0].message.session.native().as_str(), "s1");
    assert_eq!(out.messages[1].message.session.native().as_str(), "s2");
    assert!(out.links.is_empty());
    assert_eq!(
        out.copies,
        [CopyObservation::Source {
            run: CopyRun {
                parent: session_id("s1").unwrap(),
                child: session_id("s2").unwrap(),
                mode: CopyMode::FromChain,
                source: None,
            },
            expected_members: None,
        }]
    );
}

#[test]
fn subagent_links_its_carrier_only_by_sidechain_flag() {
    let sub = ClaudeCode {
        file: File::Subagent {
            stem: "agent-x1".into(),
        },
    };
    let records = vec![
        json!({"type":"user","uuid":"u","sessionId":"s1","agentId":"x1","isSidechain":true,
                              "message":{"role":"user","content":"do the subtask"}}),
    ];
    let mut parser_state = ParserState::default();
    let out = run(&sub, &mut parser_state, &jsonl(&records), 0)
        .unwrap()
        .output;
    assert_eq!(
        out.messages[0].message.session.native().as_str(),
        "agent-x1"
    );
    assert_eq!(out.sessions[0].kind, SessionKind::Subagent);
    assert!(out.links.is_empty());
    assert_eq!(out.messages[0].message.prompt_kind, Some(PromptKind::Model));

    let records = vec![
        json!({"type":"user","uuid":"u","sessionId":"s1","isSidechain":true,
                              "message":{"role":"user","content":"side"}}),
    ];
    let mut parser_state = ParserState::default();
    let out = run(&main_file("s1"), &mut parser_state, &jsonl(&records), 0)
        .unwrap()
        .output;
    assert_eq!(
        out.messages[0].message.session.native().as_str(),
        "s1~side-u"
    );
    assert_eq!(out.links[0].kind, LinkKind::Spawn);
}

#[test]
fn an_agent_calls_result_links_the_agent_it_started() {
    let records = vec![json!({"type":"user","uuid":"r1","sessionId":"s1",
               "toolUseResult":{"isAsync":true,"status":"async_launched","agentId":"a9"},
               "message":{"role":"user","content":[
                   {"type":"tool_result","tool_use_id":"toolu_9","content":"launched"}]}})];
    let mut parser_state = ParserState::default();
    let out = run(&main_file("s1"), &mut parser_state, &jsonl(&records), 0)
        .unwrap()
        .output;
    let l = &out.links[0];
    assert_eq!(l.kind, LinkKind::Spawn);
    assert_eq!(l.parent.native().as_str(), "s1");
    assert_eq!(l.child.native().as_str(), "agent-a9");
    assert_eq!(l.call_id.as_deref(), Some("toolu_9"));
    assert_eq!(l.evidence, "toolUseResult.agentId");
}

#[test]
fn two_parallel_agent_results_each_link_their_own_call() {
    // One record answering two agent calls; its metadata is keyed by call.
    let records = vec![json!({"type":"user","uuid":"r1","sessionId":"s1",
               "toolUseResult":[
                   {"tool_use_id":"toolu_b","agentId":"b2","status":"async_launched"},
                   {"tool_use_id":"toolu_a","agentId":"a1","status":"async_launched"}],
               "message":{"role":"user","content":[
                   {"type":"tool_result","tool_use_id":"toolu_a","content":"launched"},
                   {"type":"tool_result","tool_use_id":"toolu_b","content":"launched"}]}})];
    let mut parser_state = ParserState::default();
    let out = run(&main_file("s1"), &mut parser_state, &jsonl(&records), 0)
        .unwrap()
        .output;
    let calls: BTreeMap<String, Option<String>> = out
        .links
        .iter()
        .filter(|l| l.evidence == "toolUseResult.agentId")
        .map(|l| (l.child.native().to_string(), l.call_id.clone()))
        .collect();
    assert_eq!(
        calls,
        BTreeMap::from([
            ("agent-a1".to_owned(), Some("toolu_a".to_owned())),
            ("agent-b2".to_owned(), Some("toolu_b".to_owned())),
        ])
    );
}

#[test]
fn the_prompt_source_is_kept_on_the_message() {
    let records = vec![json!({"type":"user","uuid":"u1","sessionId":"s1",
        "promptSource":"typed","message":{"role":"user","content":"hello"}})];
    let mut parser_state = ParserState::default();
    let out = run(&main_file("s1"), &mut parser_state, &jsonl(&records), 0)
        .unwrap()
        .output;
    assert_eq!(out.messages[0].message.attrs["prompt_source"], "typed");
}

#[test]
fn titles_follow_precedence() {
    let records = vec![
        json!({"type":"custom-title","customTitle":"Mine","sessionId":"s1"}),
        json!({"type":"ai-title","aiTitle":"Generated","sessionId":"s1"}),
        json!({"type":"summary","summary":"Summary","leafUuid":"x"}),
    ];
    let mut parser_state = ParserState::default();
    let out = run(&main_file("s1"), &mut parser_state, &jsonl(&records), 0)
        .unwrap()
        .output;
    assert_eq!(out.sessions[0].title.as_ref().unwrap().text, "Mine");
}

#[test]
fn background_completion_updates_the_outcome() {
    let record = json!({"type":"queue-operation","operation":"enqueue","sessionId":"s1",
        "content":"<task-notification><task-id>bg7</task-id><status>failed</status></task-notification>"});
    let mut parser_state = ParserState::default();
    let out = run(&main_file("s1"), &mut parser_state, &jsonl(&[record]), 0)
        .unwrap()
        .output;
    assert_eq!(out.background.len(), 1);
    assert_eq!(out.background[0].task_id, "bg7");
    assert_eq!(
        out.background[0].outcome,
        ToolOutcome::Error { reason: None }
    );
    let record = json!({"type":"queue-operation","sessionId":"s1",
        "content":"<task-notification>\n<task-id>bg8</task-id>\n<tool-use-id>toolu_8</tool-use-id>\n<status>failed</status>\n<summary>Background command \"x\" failed with exit code 7</summary>\n</task-notification>"});
    let mut parser_state = ParserState::default();
    let out = run(&main_file("s1"), &mut parser_state, &jsonl(&[record]), 0)
        .unwrap()
        .output;
    assert_eq!(out.background[0].call_id.as_deref(), Some("toolu_8"));
    assert_eq!(
        out.background[0].outcome,
        ToolOutcome::Error {
            reason: Some(ErrorReason::ExitCode(7))
        }
    );
    assert_eq!(out.events[0].event.kind, "queue");
}

#[test]
fn every_record_is_accounted_for() {
    let mut bytes = jsonl(&[
        json!({"type":"progress","data":{"type":"bash_progress"},"sessionId":"s1"}),
        json!({"type":"mystery","sessionId":"s1"}),
        json!({"type":"user","uuid":"u","sessionId":"s1","newField":1,"message":{"role":"user","content":"x"}}),
    ]);
    bytes.extend(b"{not json\n");
    let mut parser_state = ParserState::default();
    let step = run(&main_file("s1"), &mut parser_state, &bytes, 0).unwrap();
    let acc = &step.counts;
    assert_eq!(acc.records, 4);
    assert_eq!(acc.counted(), 4);
    assert_eq!(acc.used["user"], 1);
    assert!(
        acc.skipped
            .contains_key("mystery: unrecognized record type")
    );
    assert_eq!(acc.unreadable.len(), 1);
    assert_eq!(acc.unread_fields["user.newField"], 1);
}

#[test]
fn file_roles_come_from_the_path() {
    let file = |p: &str| File::from_path(Path::new(p));
    let main = |s: &str| Some(File::Main { stem: s.into() });
    let sub = |s: &str| Some(File::Subagent { stem: s.into() });
    assert_eq!(file("/h/.claude/projects/p/s1.jsonl"), main("s1"));
    // A copy kept in the session's own directory.
    assert_eq!(file("/h/.claude/projects/p/s1/s1.jsonl"), main("s1"));
    assert_eq!(file("/h/.claude/projects/p/s1/other.jsonl"), None);
    assert_eq!(
        file("/h/.claude/projects/p/s1.orphaned-17840-d0d1.jsonl"),
        main("s1")
    );
    assert_eq!(
        file("/h/.claude/projects/p/s1/subagents/agent-a.jsonl"),
        sub("agent-a")
    );
    // The older layout beside the session file.
    assert_eq!(file("/h/.claude/projects/p/agent-a.jsonl"), sub("agent-a"));
    assert_eq!(
        file("/h/.claude/projects/p/s1/subagents/workflows/wf_1/agent-b.jsonl"),
        sub("agent-b")
    );
    assert_eq!(
        file("/h/.claude/projects/p/s1/subagents/workflows/wf_1/journal.jsonl"),
        Some(File::Journal {
            session: "s1".into(),
            run: "wf_1".into()
        })
    );
    assert_eq!(file("/h/.claude/projects/p/s1/subagents/other.jsonl"), None);
    assert_eq!(file("/h/.claude/projects/p/s1.json"), None);
    let path = Path::new("/h/.claude/projects/p/s.jsonl");
    assert!(recognize(path, b"  {\"type\""));
    assert!(!recognize(path, b"[1,2]"));
}

#[test]
fn a_session_names_its_plan_once_per_slug() {
    let rec = |uuid: &str, slug: &str| {
        json!({"type":"permission-mode","uuid":uuid,"sessionId":"s1","slug":slug,
               "timestamp":"2026-01-01T00:00:00Z","permissionMode":"plan"})
    };
    let bytes = jsonl(&[
        rec("u1", "quiet-river"),
        rec("u2", "quiet-river"),
        rec("u3", "loud-sea"),
    ]);
    let step = run(&main_file("s1"), &mut ParserState::default(), &bytes, 0).unwrap();
    let plans: Vec<_> = step
        .output
        .events
        .iter()
        .filter(|e| e.event.kind == "plan")
        .map(|e| e.event.data["slug"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(plans, ["quiet-river", "loud-sea"]);
}

#[test]
fn usage_keeps_one_hour_cache_writes_and_the_speed() {
    let rec = json!({"type":"assistant","uuid":"a1","sessionId":"s1","timestamp":"2026-01-01T00:00:00Z",
        "message":{"id":"msg_1","role":"assistant","model":"claude-opus-5-5",
                   "content":[{"type":"text","text":"ok"}],
                   "usage":{"input_tokens":3,"output_tokens":5,"cache_read_input_tokens":100,
                            "cache_creation_input_tokens":900,
                            "cache_creation":{"ephemeral_5m_input_tokens":300,"ephemeral_1h_input_tokens":600},
                            "service_tier":"standard","speed":"fast"}}});
    let step = run(&main_file("s1"), &mut Default::default(), &jsonl(&[rec]), 0).unwrap();
    let u = &final_messages(&[step])[0].usage;
    assert_eq!(u.cache_write, Some(900));
    assert_eq!(u.cache_write_long, Some(600));
    assert_eq!(u.service_tier.as_deref(), Some("standard"));
    assert_eq!(u.speed.as_deref(), Some("fast"));
}

fn usage_of(usage: Json) -> polylogue_model::Usage {
    let rec = json!({"type":"assistant","uuid":"a1","sessionId":"s1","timestamp":"2026-01-01T00:00:00Z",
        "message":{"id":"msg_1","role":"assistant","model":"claude-opus-5-5",
                   "content":[{"type":"text","text":"ok"}],"usage":usage}});
    let step = run(&main_file("s1"), &mut Default::default(), &jsonl(&[rec]), 0).unwrap();
    final_messages(&[step])[0].usage.clone()
}

#[test]
fn thinking_is_inside_output_tokens() {
    let u = usage_of(json!({"output_tokens":305,"output_tokens_details":{"thinking_tokens":100}}));
    assert_eq!(u.output, Some(205));
    assert_eq!(u.reasoning, Some(100));
    let u = usage_of(json!({"output_tokens":5}));
    assert_eq!((u.output, u.reasoning), (Some(5), None));
}

#[test]
fn thinking_above_output_leaves_output_unknown() {
    let u = usage_of(json!({"output_tokens":10,"output_tokens_details":{"thinking_tokens":11}}));
    assert_eq!(u.output, None);
    assert_eq!(u.reasoning, Some(11));
}

#[test]
fn background_notice_keeps_clock_precision_or_unknown() {
    use polylogue_model::{Precision, TimeAccuracy, Timestamp};
    for (clock, precision) in [
        (Some("2026-03-01T10:00:05Z"), Some(Precision::Second)),
        (
            Some("2026-03-01T10:00:05.123456789Z"),
            Some(Precision::Instant),
        ),
        (None, None),
    ] {
        let mut record = json!({"type":"queue-operation","sessionId":"s1","content":"<task-notification><task-id>bg7</task-id><status>completed</status></task-notification>"});
        if let Some(clock) = clock {
            record["timestamp"] = json!(clock);
        }
        let step = run(
            &main_file("s1"),
            &mut ParserState::default(),
            &jsonl(&[record]),
            0,
        )
        .unwrap();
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

mod hook_fields;

#[test]
fn a_response_joins_its_records_across_any_records_and_steps_between() {
    let mut records = vec![assistant(
        "a1",
        "response-a",
        json!({"type":"text","text":"first"}),
    )];
    for name in ["b", "c", "d", "e", "f"] {
        records.push(assistant(name, name, json!({"type":"text","text":name})));
    }
    records.push(assistant(
        "a2",
        "response-a",
        json!({"type":"text","text":"last"}),
    ));
    let bytes = jsonl(&records);
    let mut state = ParserState::default();
    let whole = final_messages(&[run(&main_file("s1"), &mut state, &bytes, 0).unwrap()]);
    assert_eq!(whole.len(), 6);
    assert_eq!(
        whole
            .iter()
            .find(|m| m.id.native().as_str() == "a1")
            .unwrap()
            .text(),
        "first\n\nlast"
    );
    let parser = Parse::Lines(Box::new(main_file("s1")));
    for cut in 0..=bytes.len() {
        let ([first], state) = parser
            .steps(None, &bytes[..cut], 0, false)
            .map(|(steps, state)| (<[_; 1]>::try_from(steps).expect("one step"), state))
            .unwrap();
        let used = first.consumed as usize;
        let state = serde_json::from_slice(&serde_json::to_vec(&state).unwrap()).unwrap();
        let ([second], _) = parser
            .steps(Some(&state), &bytes[used..], used as u64, false)
            .map(|(steps, state)| (<[_; 1]>::try_from(steps).expect("one step"), state))
            .unwrap();
        assert_eq!(final_messages(&[first, second]), whole, "cut {cut}");
    }
}

#[test]
fn a_child_resolves_its_parent_through_aliases_however_far_back() {
    let mut records = vec![
        assistant("a1", "response-a", json!({"type":"text","text":"first"})),
        assistant("a2", "response-a", json!({"type":"text","text":"last"})),
    ];
    for n in 0..=5000 {
        records.push(json!({"type":"progress","uuid":format!("progress-{n}"),"parentUuid":"a1","sessionId":"s1","data":{"type":"bash_progress"}}));
    }
    records.push(json!({"type":"user","uuid":"child","parentUuid":"a2","sessionId":"s1","message":{"role":"user","content":"follow-up"}}));
    let mut state = ParserState::default();
    let messages =
        final_messages(&[run(&main_file("s1"), &mut state, &jsonl(&records), 0).unwrap()]);
    assert_eq!(
        messages
            .iter()
            .find(|m| m.id.native().as_str() == "child")
            .unwrap()
            .parent,
        message_id("a1")
    );
}

#[test]
fn explicit_resume_and_distinct_fork_points_survive_source_deduplication() {
    let records = vec![
        json!({"type":"user","uuid":"a","sessionId":"child","resumeSessionId":"prior",
            "forkedFrom":{"sessionId":"parent","messageUuid":"first"},
            "message":{"role":"user","content":"first branch observation"}}),
        json!({"type":"user","uuid":"b","sessionId":"child",
            "forkedFrom":{"sessionId":"parent","messageUuid":"second"},
            "message":{"role":"user","content":"second branch observation"}}),
    ];
    let mut state = ParserState::default();
    let out = run(&main_file("child"), &mut state, &jsonl(&records), 0)
        .unwrap()
        .output;
    let resume = out
        .links
        .iter()
        .find(|l| l.kind == LinkKind::Resume)
        .unwrap();
    assert_eq!(resume.parent.native().as_str(), "prior");
    assert_eq!(resume.child.native().as_str(), "child");
    assert!(!resume.copies_prefix);
    let branch_points: Vec<_> = out
        .links
        .iter()
        .filter(|l| l.kind == LinkKind::Fork)
        .map(|l| l.branch_point.as_ref().unwrap().native().as_str())
        .collect();
    assert_eq!(branch_points, ["first", "second"]);
}

#[test]
fn inline_compaction_keeps_one_summary_message_and_normalized_kept_coordinates() {
    let records = [
        json!({"type":"user","uuid":"first","sessionId":"s1","message":{"content":"original"}}),
        json!({"type":"system","subtype":"compact_boundary","uuid":"boundary","sessionId":"s1",
            "logicalParentUuid":"first","compactMetadata":{"trigger":"auto","preTokens":182000,"postTokens":14500,
            "preservedSegment":{"headUuid":"first","tailUuid":"first","anchorUuid":"summary"}}}),
        json!({"type":"user","uuid":"summary","parentUuid":"boundary","sessionId":"s1","isCompactSummary":true,
            "message":{"content":"Known compressed context."}}),
    ];
    let out = crate::chain_names::tests::settled(&[run(
        &main_file("s1"),
        &mut ParserState::default(),
        &jsonl(&records),
        0,
    )
    .unwrap()])
    .remove(0)
    .output;
    assert_eq!(
        out.messages
            .iter()
            .map(|row| row.message.id.to_string())
            .collect::<Vec<_>>(),
        ["claude-code:first", "claude-code:summary"]
    );
    let summary = &out.messages[1].message;
    assert_eq!(summary.text(), "Known compressed context.");
    assert_eq!(summary.prompt_kind, Some(PromptKind::CompactionSummary));
    assert_eq!(
        polylogue_model::WrittenBy::of(summary),
        polylogue_model::WrittenBy::Harness
    );
    assert_eq!(
        summary.parent.as_ref().unwrap().to_string(),
        "claude-code:first"
    );
    let events: Vec<_> = out
        .events
        .iter()
        .filter(|row| row.event.kind == "compaction")
        .collect();
    assert_eq!(events.len(), 1);
    let boundary: polylogue_model::CompactionBoundary =
        serde_json::from_value(events[0].event.data.clone()).unwrap();
    assert_eq!(
        (
            boundary.pre_tokens,
            boundary.post_tokens,
            boundary.trigger.as_deref()
        ),
        (Some(182000), Some(14500), Some("auto"))
    );
    let kept = boundary.kept_range.unwrap();
    assert_eq!(
        (kept.first.to_string(), kept.last.to_string()),
        ("claude-code:first".into(), "claude-code:first".into())
    );
    assert_eq!(
        boundary.kept_after.unwrap().to_string(),
        "claude-code:summary"
    );
}

#[test]
fn a_nested_agent_carrier_does_not_invent_an_immediate_parent() {
    let parser = ClaudeCode {
        file: File::Subagent {
            stem: "agent-nested".into(),
        },
    };
    let records = [
        json!({"type":"user","uuid":"task","sessionId":"root-carrier","agentId":"nested",
        "isSidechain":true,"message":{"content":"A delegated task"}}),
    ];
    let out = run(&parser, &mut ParserState::default(), &jsonl(&records), 0)
        .unwrap()
        .output;
    assert!(out.links.is_empty());
    assert_eq!(
        out.messages[0].message.session.to_string(),
        "claude-code:agent-nested"
    );
    assert_eq!(out.messages[0].message.prompt_kind, Some(PromptKind::Model));
}

#[test]
fn rewritten_compactor_markers_report_unknown_session() {
    let parser = ClaudeCode {
        file: File::Subagent {
            stem: "agent-acompact-one".into(),
        },
    };
    let records = [
        json!({"type":"user","uuid":"replayed","sessionId":"root-carrier",
        "agentId":"acompact-one","isSidechain":true,"message":{"content":"kept context"}}),
    ];
    let out = run(&parser, &mut ParserState::default(), &jsonl(&records), 0)
        .unwrap()
        .output;
    assert!(out.links.is_empty());
    let issue = out
        .events
        .iter()
        .find(|row| row.event.kind == "compaction_ownership_unknown")
        .unwrap();
    assert!(
        issue.event.data["reason"]
            .as_str()
            .unwrap()
            .contains("do not establish")
    );
    assert_eq!(
        out.messages[0].message.session.to_string(),
        "claude-code:agent-acompact-one"
    );
    assert_eq!(out.messages[0].message.prompt_kind, None);
    assert_eq!(
        polylogue_model::WrittenBy::of(&out.messages[0].message),
        polylogue_model::WrittenBy::Unknown
    );
}

/// An event after a later record of a response follows the latest message
/// opened before it, read at once or in two steps.
#[test]
fn an_event_after_a_reopened_response_follows_the_latest_opened_message() {
    let records = vec![
        assistant("a1", "msg_1", json!({"type":"text","text":"one"})),
        assistant("b1", "msg_2", json!({"type":"text","text":"two"})),
        json!({"type":"user","uuid":"u1","parentUuid":"b1","sessionId":"s1",
               "message":{"role":"user","content":"go on"}}),
        assistant("a2", "msg_1", json!({"type":"text","text":"more"})),
        json!({"type":"system","subtype":"informational","uuid":"e1","sessionId":"s1"}),
    ];
    let bytes = jsonl(&records);
    let after = |steps: Vec<crate::parse::ParseStep>| {
        crate::chain_names::tests::settled(&steps)
            .iter()
            .flat_map(|step| step.output.events.clone())
            .find(|row| row.event.kind == "informational")
            .unwrap()
            .event
            .after
    };
    let whole = after(vec![
        run(&main_file("s1"), &mut ParserState::default(), &bytes, 0).unwrap(),
    ]);
    assert_eq!(whole, message_id("u1"));
    let cut = jsonl(&records[..4]).len();
    let mut state = ParserState::default();
    let first = run(&main_file("s1"), &mut state, &bytes[..cut], 0).unwrap();
    let second = run(&main_file("s1"), &mut state, &bytes[cut..], cut as u64).unwrap();
    assert_eq!(after(vec![first, second]), whole);
}

/// A file history snapshot names no session, so it is stated for the file's
/// own session, yet after a later record of a resumed session's response it
/// follows the latest message that session opened, read at once or in two
/// steps.
#[test]
fn a_sessionless_event_follows_the_latest_opened_message_of_any_session() {
    let resumed = |uuid: &str, msg_id: &str, text: &str| {
        let mut record = assistant(uuid, msg_id, json!({"type":"text","text":text}));
        record["sessionId"] = json!("s2");
        record
    };
    let records = vec![
        assistant("a1", "msg_1", json!({"type":"text","text":"own"})),
        resumed("b1", "msg_2", "resumed"),
        resumed("c1", "msg_3", "another"),
        resumed("b2", "msg_2", "resumed, continued"),
        json!({"type":"file-history-snapshot","messageId":"b2","snapshot":{}}),
    ];
    let bytes = jsonl(&records);
    let after = |steps: Vec<crate::parse::ParseStep>| {
        crate::chain_names::tests::settled(&steps)
            .iter()
            .flat_map(|step| step.output.events.clone())
            .find(|row| row.event.kind == "file_history")
            .unwrap()
            .event
            .after
    };
    let whole = after(vec![
        run(&main_file("s1"), &mut ParserState::default(), &bytes, 0).unwrap(),
    ]);
    assert_eq!(whole, message_id("c1"));
    let cut = jsonl(&records[..4]).len();
    let mut state = ParserState::default();
    let first = run(&main_file("s1"), &mut state, &bytes[..cut], 0).unwrap();
    let second = run(&main_file("s1"), &mut state, &bytes[cut..], cut as u64).unwrap();
    assert_eq!(after(vec![first, second]), whole);
}

#[test]
fn a_title_summary_is_not_a_compaction_boundary() {
    // Claude Code writes `{"type":"summary","summary":…,"leafUuid":…}` as the
    // session's title line; compactions are `isCompactSummary` user records.
    let records = [
        json!({"type":"user","uuid":"first","sessionId":"s1","message":{"content":"Fix the parser"}}),
        json!({"type":"summary","summary":"Parser fix","leafUuid":"first"}),
    ];
    let out = run(
        &main_file("s1"),
        &mut ParserState::default(),
        &jsonl(&records),
        0,
    )
    .unwrap()
    .output;
    assert_eq!(
        out.messages
            .iter()
            .map(|row| row.message.id.to_string())
            .collect::<Vec<_>>(),
        ["claude-code:first"]
    );
    assert!(out.events.iter().all(|row| row.event.kind != "compaction"));
    let title = out.sessions[0].title.as_ref().unwrap();
    assert_eq!(
        (title.text.as_str(), title.source),
        ("Parser fix", TitleSource::Summary)
    );
}

#[test]
fn a_compaction_summary_is_recorded() {
    let boundary = json!({"type":"system","subtype":"compact_boundary","uuid":"boundary","sessionId":"s1",
        "logicalParentUuid":"first","compactMetadata":{"trigger":"manual","preTokens":90000}});
    let summary = json!({"type":"user","uuid":"summary","parentUuid":"boundary","sessionId":"s1",
        "isCompactSummary":true,"message":{"content":"Known compressed context."}});
    let first = jsonl(&[
        json!({"type":"user","uuid":"first","sessionId":"s1","message":{"content":"original"}}),
        boundary.clone(),
    ]);
    let second = jsonl(std::slice::from_ref(&summary));
    // The summary arrives in a later step than its boundary, as when the
    // file is read while Claude Code writes it.
    let parser = main_file("s1");
    let mut state = ParserState::default();
    let one = run(&parser, &mut state, &first, 0).unwrap();
    assert!(
        one.output
            .events
            .iter()
            .all(|row| row.event.kind != "compaction")
    );
    let two = run(&parser, &mut state, &second, first.len() as u64).unwrap();
    let events: Vec<_> = two
        .output
        .events
        .iter()
        .filter(|row| row.event.kind == "compaction")
        .collect();
    assert_eq!(events.len(), 1);
    // The event depends on both records: its range runs from the boundary
    // record's start to the summary record's end (each line without its
    // newline).
    let boundary_line = serde_json::to_vec(&boundary).unwrap().len() as u64;
    let boundary_start = first.len() as u64 - 1 - boundary_line;
    let summary_end = (first.len() + second.len()) as u64 - 1;
    assert_eq!(events[0].event.range, Some((boundary_start, summary_end)));
    assert_eq!(
        events[0]
            .event
            .after
            .as_ref()
            .map(ToString::to_string)
            .as_deref(),
        Some("claude-code:first")
    );
    let recorded: polylogue_model::CompactionBoundary =
        serde_json::from_value(events[0].event.data.clone()).unwrap();
    assert_eq!(
        recorded
            .summary
            .as_ref()
            .map(ToString::to_string)
            .as_deref(),
        Some("claude-code:summary")
    );
    assert_eq!(
        (recorded.trigger.as_deref(), recorded.pre_tokens),
        (Some("manual"), Some(90000))
    );

    // A boundary that no summary follows is sent with the next record,
    // naming no summary.
    let records = [
        boundary,
        json!({"type":"user","uuid":"next","sessionId":"s1","message":{"content":"go on"}}),
    ];
    let out = run(&parser, &mut ParserState::default(), &jsonl(&records), 0)
        .unwrap()
        .output;
    let events: Vec<_> = out
        .events
        .iter()
        .filter(|row| row.event.kind == "compaction")
        .collect();
    assert_eq!(events.len(), 1);
    let recorded: polylogue_model::CompactionBoundary =
        serde_json::from_value(events[0].event.data.clone()).unwrap();
    assert_eq!(recorded.summary, None);

    // A summary with no boundary record before it is a boundary of its own.
    let out = run(&parser, &mut ParserState::default(), &jsonl(&[summary]), 0)
        .unwrap()
        .output;
    let recorded: Vec<polylogue_model::CompactionBoundary> = out
        .events
        .iter()
        .filter(|row| row.event.kind == "compaction")
        .map(|event| serde_json::from_value(event.event.data.clone()).unwrap())
        .collect();
    assert_eq!(recorded.len(), 1);
    assert_eq!(
        recorded[0]
            .summary
            .as_ref()
            .map(ToString::to_string)
            .as_deref(),
        Some("claude-code:summary")
    );
}

#[test]
fn a_sidechain_with_a_missing_parent_starts_its_own_session() {
    let records = vec![
        json!({"type":"user","uuid":"first","sessionId":"s1","isSidechain":true,
            "parentUuid":"absent-one","message":{"role":"user","content":"First task."}}),
        json!({"type":"user","uuid":"second","sessionId":"s1","isSidechain":true,
            "parentUuid":"absent-two","message":{"role":"user","content":"Second task."}}),
        json!({"type":"assistant","uuid":"answer","sessionId":"s1","isSidechain":true,
            "parentUuid":"second","message":{"role":"assistant","content":"Second answer."}}),
    ];
    let piece = run(
        &main_file("s1"),
        &mut ParserState::default(),
        &jsonl(&records),
        0,
    )
    .unwrap();
    let messages = final_messages(&[piece]);
    assert_eq!(
        messages
            .iter()
            .map(|message| message.session.native().as_str())
            .collect::<Vec<_>>(),
        ["s1~side-first", "s1~side-second", "s1~side-second"]
    );
    assert_eq!(messages[0].parent, message_id("absent-one"));
    assert_eq!(messages[1].parent, message_id("absent-two"));
}

#[test]
fn morrows_older_sidechain_uses_its_first_record_uuid() {
    let bytes = include_bytes!(
        "../../../../examples/morrow/claude-code-only/claude-code/projects/-home-op-morrow/7f3a2c10-0101-4000-8000-000000000101.jsonl"
    );
    let piece = run(
        &main_file("7f3a2c10-0101-4000-8000-000000000101"),
        &mut ParserState::default(),
        bytes,
        0,
    )
    .unwrap();
    let pieces = crate::chain_names::tests::settled(&[piece]);
    let out = &pieces[0].output;
    let side = "7f3a2c10-0101-4000-8000-000000000101~side-d1500000-0000-4000-8000-000000000001";
    assert_eq!(
        out.sessions
            .iter()
            .filter(|session| session.kind == SessionKind::Sidechain)
            .map(|session| session.id.native().as_str())
            .collect::<Vec<_>>(),
        [side]
    );
    assert_eq!(
        out.messages
            .iter()
            .filter(|row| row.message.session.native().as_str() == side)
            .map(|row| row.message.id.native().as_str())
            .collect::<Vec<_>>(),
        [
            "d1500000-0000-4000-8000-000000000001",
            "d1500000-0000-4000-8000-000000000002"
        ]
    );
    assert_eq!(
        out.links
            .iter()
            .filter(|link| link.kind == LinkKind::Spawn && link.child.native().as_str() == side)
            .map(|link| link.call_id.as_deref())
            .collect::<Vec<_>>(),
        [Some("toolu_1102")]
    );
    let prompt = &out
        .messages
        .iter()
        .find(|row| row.message.session.native().as_str() == side)
        .unwrap()
        .message;
    assert_eq!(
        polylogue_model::WrittenBy::of(prompt),
        polylogue_model::WrittenBy::Model
    );
}

#[test]
fn a_parent_before_the_latest_sidechain_record_starts_a_separate_sidechain() {
    let records = vec![
        json!({"type":"user","uuid":"first","sessionId":"s1","isSidechain":true,
            "parentUuid":null,"message":{"role":"user","content":"Review the file."}}),
        json!({"type":"assistant","uuid":"second","sessionId":"s1","isSidechain":true,
            "parentUuid":"first","message":{"role":"assistant","content":"File reviewed."}}),
        json!({"type":"user","uuid":"third","sessionId":"s1","isSidechain":true,
            "parentUuid":"first","message":{"role":"user","content":"Check the test."}}),
        json!({"type":"assistant","uuid":"fourth","sessionId":"s1","isSidechain":true,
            "parentUuid":"second","message":{"role":"assistant","content":"Review finished."}}),
    ];
    let piece = run(
        &main_file("s1"),
        &mut ParserState::default(),
        &jsonl(&records),
        0,
    )
    .unwrap();
    let messages = final_messages(&[piece]);
    assert_eq!(
        messages
            .iter()
            .map(|message| message.session.native().as_str())
            .collect::<Vec<_>>(),
        [
            "s1~side-first",
            "s1~side-first",
            "s1~side-third",
            "s1~side-first"
        ]
    );
}

fn check_appended(
    parser: &ClaudeCode,
    records: &[Json],
    check: impl Fn(&[crate::parse::ParseStep]),
) {
    let bytes = jsonl(records);
    check(&[run(parser, &mut ParserState::default(), &bytes, 0).unwrap()]);
    for cut in bytes
        .iter()
        .enumerate()
        .filter_map(|(i, byte)| (*byte == b'\n' && i + 1 < bytes.len()).then_some(i + 1))
    {
        let mut state = ParserState::default();
        let first = run(parser, &mut state, &bytes[..cut], 0).unwrap();
        let mut state = serde_json::from_value(serde_json::to_value(state).unwrap()).unwrap();
        let second = run(parser, &mut state, &bytes[cut..], cut as u64).unwrap();
        check(&[first, second]);
    }
}

#[test]
fn fork_records_copy_the_named_parent_messages() {
    let records = [
        json!({"type":"user","uuid":"copy-u","sessionId":"fork","parentUuid":null,
               "forkedFrom":{"sessionId":"root","messageUuid":"root-u"},
               "message":{"role":"user","content":"Check the table."}}),
        json!({"type":"assistant","uuid":"copy-a","sessionId":"fork","parentUuid":"copy-u",
               "forkedFrom":{"sessionId":"root","messageUuid":"root-a"},
               "message":{"id":"answer","role":"assistant","content":"The table checks out."}}),
        json!({"type":"user","uuid":"fork-u","sessionId":"fork","parentUuid":"copy-a",
               "message":{"role":"user","content":"Check the dates too."}}),
    ];
    check_appended(&main_file("fork"), &records, |steps| {
        let messages = final_messages(steps);
        let facts: Vec<_> = messages
            .iter()
            .map(|m| {
                (
                    m.session.native().as_str(),
                    m.id.native().as_str(),
                    m.parent.as_ref().map(|id| id.native().as_str()),
                )
            })
            .collect();
        assert_eq!(
            facts,
            [
                ("root", "root-u", None),
                ("root", "root-a", Some("root-u")),
                ("fork", "fork-u", Some("root-a")),
            ]
        );
        let run = CopyRun {
            parent: session_id("root").unwrap(),
            child: session_id("fork").unwrap(),
            mode: CopyMode::Listed,
            source: None,
        };
        let copies: Vec<_> = steps
            .iter()
            .flat_map(|step| step.output.copies.iter().cloned())
            .collect();
        assert_eq!(
            copies,
            [("root-u", 0), ("root-a", jsonl(&records[..1]).len() as u64)].map(|(name, offset)| {
                CopyObservation::Member {
                    run: run.clone(),
                    message: message_id(name).unwrap(),
                    position: [offset, 0],
                    agreeing_blocks: None,
                }
            })
        );
    });
}

fn task(uuid: &str, id: &str, prompt: &str) -> Json {
    assistant(
        uuid,
        uuid,
        json!({"type":"tool_use","name":"Task","id":id,"input":{"prompt":prompt}}),
    )
}

fn sidechain(uuid: &str, content: Json) -> Json {
    json!({"type":"user","uuid":uuid,"sessionId":"s1","isSidechain":true,"parentUuid":null,
           "message":{"role":"user","content":content}})
}

fn check_sidechain_calls(records: &[Json], expected: &[(&str, Option<&str>)]) {
    check_appended(&main_file("s1"), records, |steps| {
        let calls: Vec<_> = steps
            .iter()
            .flat_map(|step| &step.output.links)
            .map(|link| {
                assert_eq!(link.parent, session_id("s1").unwrap());
                assert_eq!(link.kind, LinkKind::Spawn);
                (link.child.native().as_str(), link.call_id.as_deref())
            })
            .collect();
        assert_eq!(calls, expected);
    });
}

#[test]
fn sidechain_names_its_only_open_task() {
    let records = [
        task("a1", "call-one", "Review the index."),
        sidechain("review", json!("Review the index.")),
        json!({"type":"user","uuid":"result","sessionId":"s1",
               "message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"call-one","content":"Done."}]}}),
        sidechain("unmatched", json!("Review the index.")),
    ];
    check_sidechain_calls(
        &records,
        &[
            ("s1~side-review", Some("call-one")),
            ("s1~side-unmatched", None),
        ],
    );
}

#[test]
fn interleaved_sidechains_match_their_own_open_tasks() {
    let records = [
        task("a1", "call-one", "Review the index."),
        task("a2", "call-two", "Review the appendix."),
        sidechain("index", json!(["Review the index."])),
        sidechain(
            "appendix",
            json!([{"type":"text","text":"Your task: Review the appendix. Report any issues."}]),
        ),
        json!({"type":"assistant","uuid":"index-answer","sessionId":"s1","isSidechain":true,
               "parentUuid":"index","message":{"role":"assistant","content":"The index is correct."}}),
        json!({"type":"assistant","uuid":"appendix-answer","sessionId":"s1","isSidechain":true,
               "parentUuid":"appendix","message":{"role":"assistant","content":"The appendix is correct."}}),
    ];
    check_sidechain_calls(
        &records,
        &[
            ("s1~side-index", Some("call-one")),
            ("s1~side-appendix", Some("call-two")),
        ],
    );
}

#[test]
fn sidechain_names_no_call_when_several_prompts_match() {
    let records = [
        task("a1", "call-one", "Review the index."),
        task("a2", "call-two", "Review the appendix."),
        sidechain("both", json!("Review the index. Review the appendix.")),
    ];
    check_sidechain_calls(&records, &[("s1~side-both", None)]);
}

#[test]
fn opening_sidechain_prompt_is_written_by_a_model() {
    use polylogue_model::WrittenBy;
    let mut opening = sidechain("opening", json!("Check the table."));
    opening["parentUuid"] = json!("task-record");
    let mut follow_up = sidechain("follow-up", json!("Now check the appendix."));
    follow_up["parentUuid"] = json!("opening");
    follow_up["origin"] = json!({"kind":"human"});
    let records = [
        task("task-record", "call", "Check the table."),
        opening,
        follow_up,
    ];
    check_appended(&main_file("s1"), &records, |steps| {
        let messages = final_messages(steps);
        let prompts: Vec<_> = messages
            .iter()
            .filter(|message| message.session.native().as_str() == "s1~side-opening")
            .map(|message| (WrittenBy::of(message), message.prompt_kind))
            .collect();
        assert_eq!(
            prompts,
            [
                (WrittenBy::Model, Some(PromptKind::Model)),
                (WrittenBy::Human, Some(PromptKind::Prose)),
            ]
        );
    });
}

#[test]
fn a_subagents_prompts_after_copied_messages_are_written_by_a_model() {
    use polylogue_model::WrittenBy;
    let agent = ClaudeCode {
        file: File::Subagent {
            stem: "agent-next".into(),
        },
    };
    let records = [
        json!({"type":"user","uuid":"original","sessionId":"s1","agentId":"first","parentUuid":null,
               "message":{"role":"user","content":"Check the table."}}),
        json!({"type":"assistant","uuid":"answer","sessionId":"s1","agentId":"first","parentUuid":"original",
               "message":{"role":"assistant","content":"The table is correct."}}),
        json!({"type":"user","uuid":"delegated","sessionId":"s1","agentId":"next","parentUuid":"answer",
               "message":{"role":"user","content":"Check the appendix."}}),
        json!({"type":"user","uuid":"later","sessionId":"s1","agentId":"next","parentUuid":"delegated",
               "message":{"role":"user","content":"That is enough."}}),
        json!({"type":"user","uuid":"typed","sessionId":"s1","agentId":"next","parentUuid":"later",
               "origin":{"kind":"human"},"message":{"role":"user","content":"Stop here."}}),
    ];
    check_appended(&agent, &records, |steps| {
        let messages = final_messages(steps);
        let writers: Vec<_> = messages
            .iter()
            .map(|m| {
                (
                    m.session.native().as_str(),
                    m.id.native().as_str(),
                    WrittenBy::of(m),
                )
            })
            .collect();
        assert_eq!(
            writers,
            [
                ("agent-first", "original", WrittenBy::Model),
                ("agent-first", "answer", WrittenBy::Model),
                ("agent-next", "delegated", WrittenBy::Model),
                ("agent-next", "later", WrittenBy::Model),
                ("agent-next", "typed", WrittenBy::Human),
            ]
        );
        assert_eq!(messages[2].prompt_kind, Some(PromptKind::Model));
    });
}

/// Who wrote a prompt, as Claude Code records it: a fork's boilerplate
/// (beside the result of the call that started it) and the coordinating
/// agent's messages are a model's; a prompt a program supplied through the
/// SDK has an unknown writer; a typed prompt that opens with a heading is
/// prose, and a one-line `#` note is a command.
#[test]
fn prompt_writers_follow_what_the_harness_records() {
    use polylogue_model::WrittenBy;
    let agent = ClaudeCode {
        file: File::Subagent {
            stem: "agent-fork".into(),
        },
    };
    let fork = [
        json!({"type":"assistant","uuid":"call","sessionId":"s1","agentId":"fork","parentUuid":null,
               "message":{"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"Agent","input":{}}]}}),
        json!({"type":"user","uuid":"boilerplate","sessionId":"s1","agentId":"fork","parentUuid":"call",
               "message":{"role":"user","content":[
                   {"type":"tool_result","tool_use_id":"toolu_1","content":"started"},
                   {"type":"text","text":"<fork-boilerplate>You are a worker fork.</fork-boilerplate>"}]}}),
        json!({"type":"user","uuid":"directive","sessionId":"s1","agentId":"fork","parentUuid":"boilerplate",
               "message":{"role":"user","content":"You have inherited the context above. Fix the test."}}),
        json!({"type":"user","uuid":"message","sessionId":"s1","agentId":"fork","parentUuid":"directive",
               "isMeta":true,"origin":{"kind":"coordinator"},
               "message":{"role":"user","content":"Also update the page."}}),
    ];
    let writers = |parser: &ClaudeCode, records: &[Json]| {
        let step = run(parser, &mut ParserState::default(), &jsonl(records), 0).unwrap();
        final_messages(&[step])
            .iter()
            .filter(|m| m.role == Role::User)
            .map(|m| {
                (
                    m.id.native().as_str().to_owned(),
                    WrittenBy::of(m),
                    m.prompt_kind,
                )
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(
        writers(&agent, &fork),
        [
            (
                "boilerplate".to_owned(),
                WrittenBy::Model,
                Some(PromptKind::Model)
            ),
            (
                "directive".to_owned(),
                WrittenBy::Model,
                Some(PromptKind::Model)
            ),
            (
                "message".to_owned(),
                WrittenBy::Model,
                Some(PromptKind::Model)
            ),
        ]
    );
    let prompt = |uuid: &str, text: &str, extra: Json| {
        let mut record = json!({"type":"user","uuid":uuid,"sessionId":"s1","parentUuid":null,
                                "message":{"role":"user","content":text}});
        for (key, value) in extra.as_object().unwrap() {
            record[key] = value.clone();
        }
        record
    };
    let main = [
        prompt("sdk", "Review the change.", json!({"promptSource":"sdk"})),
        prompt(
            "heading",
            "# Assignment\n\nReview the change.",
            json!({"promptSource":"typed","origin":{"kind":"human"}}),
        ),
        prompt("note", "# keep tests fast", json!({})),
        prompt(
            "typed",
            "Review the change.",
            json!({"promptSource":"typed","origin":{"kind":"human"}}),
        ),
    ];
    assert_eq!(
        writers(&main_file("s1"), &main),
        [
            ("sdk".to_owned(), WrittenBy::Unknown, None),
            (
                "heading".to_owned(),
                WrittenBy::Human,
                Some(PromptKind::Prose)
            ),
            (
                "note".to_owned(),
                WrittenBy::Human,
                Some(PromptKind::Command)
            ),
            (
                "typed".to_owned(),
                WrittenBy::Human,
                Some(PromptKind::Prose)
            ),
        ]
    );
}

/// Text an agent or the harness composed is theirs when it arrives as a
/// user turn that no person is recorded to have submitted: another
/// session's or a teammate's message in versions that name no writer, the
/// plan a session starts from, a shell escape's output, the summary an older
/// version wrote without its flag.
#[test]
fn user_turns_an_agent_or_the_harness_composed_carry_that_writer() {
    use polylogue_model::WrittenBy;
    let records = [
        prompt_record(
            "peer",
            "Another Claude session sent a message:\n<teammate-message teammate_id=\"fixer\">Done.</teammate-message>",
            json!({}),
        ),
        prompt_record(
            "teammate",
            "<teammate-message teammate_id=\"fixer\" color=\"blue\">Task 3 is complete.</teammate-message>",
            json!({}),
        ),
        prompt_record(
            "team-notice",
            "<teammate-message teammate_id=\"system\">\n{\"type\":\"teammate_terminated\"}\n</teammate-message>",
            json!({}),
        ),
        prompt_record(
            "plan",
            "Implement the following plan:\n\n# Faster index\n\nBuild it in one pass.",
            json!({"planContent":"# Faster index\n\nBuild it in one pass."}),
        ),
        prompt_record(
            "shell-output",
            "<bash-stdout>On branch main</bash-stdout><bash-stderr></bash-stderr>",
            json!({}),
        ),
        prompt_record("placeholder", "(no content)", json!({})),
        prompt_record(
            "old-summary",
            "This session is being continued from a previous conversation that ran out of context. The conversation is summarized below:\nAnalysis: the tests pass.",
            json!({}),
        ),
        prompt_record(
            "unmarked-plan",
            "Implement the following plan:\n\n# Faster index",
            json!({}),
        ),
    ];
    let expected = [
        ("peer", WrittenBy::Model, PromptKind::Model),
        ("teammate", WrittenBy::Model, PromptKind::Model),
        ("team-notice", WrittenBy::Harness, PromptKind::Harness),
        ("plan", WrittenBy::Model, PromptKind::Model),
        ("shell-output", WrittenBy::Harness, PromptKind::Harness),
        ("placeholder", WrittenBy::Harness, PromptKind::Harness),
        (
            "old-summary",
            WrittenBy::Harness,
            PromptKind::CompactionSummary,
        ),
        ("unmarked-plan", WrittenBy::Human, PromptKind::Prose),
    ]
    .map(|(id, writer, kind)| (id.to_owned(), writer, Some(kind)));
    assert_eq!(prompt_writers(&main_file("s1"), &records), expected);
}

/// Claude Code attaches a prompt sent while a turn runs to that turn, inside
/// a notice for the model. The message is the prompt, by the writer the
/// record names, whether or not the record keeps the notice.
#[test]
fn a_prompt_sent_during_a_turn_is_its_writers_message() {
    use polylogue_model::WrittenBy;
    let attached = |uuid: &str, mode: Option<&str>, origin: Option<&str>, prompt: Json| {
        let text = prompt.as_str().unwrap_or("a picture").to_owned();
        let mut record = json!({"type":"attachment","uuid":uuid,"sessionId":"s1","parentUuid":"call",
            "entrypoint":"cli","timestamp":"2026-01-05T10:00:00Z",
            "rendered":[{"content":format!(
                "<system-reminder>\nThe user sent a new message while you were working:\n{text}\n</system-reminder>")}],
            "attachment":{"type":"queued_command","prompt":prompt}});
        if let Some(mode) = mode {
            record["attachment"]["commandMode"] = mode.into();
        }
        if let Some(origin) = origin {
            record["attachment"]["origin"] = json!({"kind":origin});
        }
        record
    };
    let mut unrendered = attached(
        "older",
        Some("prompt"),
        Some("human"),
        json!("Use the old name."),
    );
    unrendered.as_object_mut().unwrap().remove("rendered");
    let mut peer = attached("peer", None, Some("peer"), json!("The build is green."));
    peer["attachment"]["isMeta"] = true.into();
    let records = [
        attached(
            "typed",
            Some("prompt"),
            Some("human"),
            json!("Stop and explain."),
        ),
        unrendered,
        attached("command", Some("prompt"), Some("human"), json!("/compact")),
        attached(
            "pasted",
            Some("prompt"),
            Some("human"),
            json!([{"type":"text","text":"What is this?"},
                   {"type":"image","source":{"type":"base64","media_type":"image/png","data":"iVBORw0KGgo="}}]),
        ),
        peer,
        attached(
            "coordinator",
            None,
            Some("coordinator"),
            json!("Also update the page."),
        ),
        attached("unnamed", Some("prompt"), None, json!("Go on.")),
        attached(
            "notice",
            Some("task-notification"),
            Some("task-notification"),
            json!("Task 7 ended."),
        ),
        attached(
            "older-notice",
            Some("task-notification"),
            None,
            json!("Task 8 ended."),
        ),
    ];
    let step = run(
        &main_file("s1"),
        &mut ParserState::default(),
        &jsonl(&records),
        0,
    )
    .unwrap();
    let messages = final_messages(&[step]);
    let read: Vec<_> = messages
        .iter()
        .map(|m| {
            let text = match &m.blocks[0] {
                Block::Text { text } => text.as_str(),
                other => panic!("{other:?}"),
            };
            (
                m.id.native().as_str(),
                m.role,
                WrittenBy::of(m),
                m.prompt_kind,
                text,
            )
        })
        .collect();
    let wrapped = |n: u8| {
        format!(
            "<system-reminder>\nThe user sent a new message while you were working:\nTask {n} ended.\n</system-reminder>"
        )
    };
    let (seven, eight) = (wrapped(7), wrapped(8));
    let context = Some(PromptKind::InjectedContext);
    assert_eq!(
        read,
        [
            (
                "typed",
                Role::User,
                WrittenBy::Human,
                Some(PromptKind::Prose),
                "Stop and explain."
            ),
            (
                "older",
                Role::User,
                WrittenBy::Human,
                Some(PromptKind::Prose),
                "Use the old name."
            ),
            (
                "command",
                Role::User,
                WrittenBy::Human,
                Some(PromptKind::Command),
                "/compact"
            ),
            (
                "pasted",
                Role::User,
                WrittenBy::Human,
                Some(PromptKind::Prose),
                "What is this?"
            ),
            (
                "peer",
                Role::User,
                WrittenBy::Model,
                Some(PromptKind::Model),
                "The build is green."
            ),
            (
                "coordinator",
                Role::User,
                WrittenBy::Model,
                Some(PromptKind::Model),
                "Also update the page."
            ),
            ("unnamed", Role::User, WrittenBy::Unknown, None, "Go on."),
            (
                "notice",
                Role::System,
                WrittenBy::Harness,
                context,
                seven.as_str()
            ),
            (
                "older-notice",
                Role::System,
                WrittenBy::Harness,
                context,
                eight.as_str()
            ),
        ]
    );
    assert_eq!(messages[3].blocks.len(), 2);
    assert_eq!(
        messages[0].attrs,
        json!({"entrypoint":"cli"}).as_object().unwrap().clone()
    );
}

/// A user record of session `s1` entered at the terminal, with further
/// fields.
fn prompt_record(uuid: &str, text: &str, extra: Json) -> Json {
    let mut record = json!({"type":"user","uuid":uuid,"sessionId":"s1","parentUuid":null,
                            "entrypoint":"cli","message":{"role":"user","content":text}});
    for (key, value) in extra.as_object().unwrap() {
        record[key] = value.clone();
    }
    record
}

fn prompt_writers(
    parser: &ClaudeCode,
    records: &[Json],
) -> Vec<(String, polylogue_model::WrittenBy, Option<PromptKind>)> {
    let step = run(parser, &mut ParserState::default(), &jsonl(records), 0).unwrap();
    final_messages(&[step])
        .iter()
        .filter(|m| m.role == Role::User)
        .map(|m| {
            (
                m.id.native().as_str().to_owned(),
                polylogue_model::WrittenBy::of(m),
                m.prompt_kind,
            )
        })
        .collect()
}

/// A turn the harness records as a person's is theirs whatever it opens
/// with. A side agent's note is offered to the person, who submits it as
/// their own message, usually with a reply under it.
#[test]
fn a_persons_turn_that_opens_with_an_offered_note_is_the_persons() {
    use polylogue_model::WrittenBy;
    let note = "Here is a note offered by a side agent:\n\n> Heads up: the check is still red.";
    let records = [
        prompt_record(
            "note-and-reply",
            &format!("{note}\n\nyes, fix that first, then land it"),
            json!({"promptSource":"typed","origin":{"kind":"human"}}),
        ),
        prompt_record(
            "note-only",
            note,
            json!({"promptSource":"queued","origin":{"kind":"human"}}),
        ),
    ];
    let person = |id: &str| (id.to_owned(), WrittenBy::Human, Some(PromptKind::Prose));
    assert_eq!(
        prompt_writers(&main_file("s1"), &records),
        [person("note-and-reply"), person("note-only")]
    );
}

/// What a person quotes or pastes at the start of their own message does
/// not change who submitted it: a harness notice, a reminder, a prompt
/// written for an agent, another session's message, an earlier summary.
/// Versions that record only the prompt source say the same by it.
#[test]
fn a_persons_turn_that_quotes_composed_text_is_the_persons() {
    use polylogue_model::WrittenBy;
    let human = json!({"promptSource":"typed","origin":{"kind":"human"}});
    let records = [
        prompt_record(
            "notice",
            "<task-notification><task-id>bg7</task-id><status>completed</status></task-notification>\nwhy did this one finish so late?",
            human.clone(),
        ),
        prompt_record(
            "reminder",
            "<system-reminder>Plan mode is active.</system-reminder> is this still on?",
            human.clone(),
        ),
        prompt_record(
            "dispatch",
            "You are a read-only reviewer. Review the change and report.\n\nuse this prompt for the next worker",
            human.clone(),
        ),
        prompt_record(
            "peer-quote",
            "Another Claude session sent a message:\n<teammate-message teammate_id=\"fixer\">Done.</teammate-message>\n\ncheck whether that is true",
            human.clone(),
        ),
        prompt_record(
            "summary-quote",
            "This session is being continued from a previous conversation that ran out of context. is what it printed; where is the rest?",
            json!({"promptSource":"queued"}),
        ),
        prompt_record(
            "shell-quote",
            "<bash-stdout>error: no such table</bash-stdout> happens on every start",
            json!({"promptSource":"typed"}),
        ),
    ];
    let expected = [
        "notice",
        "reminder",
        "dispatch",
        "peer-quote",
        "summary-quote",
        "shell-quote",
    ]
    .map(|id| (id.to_owned(), WrittenBy::Human, Some(PromptKind::Prose)));
    assert_eq!(prompt_writers(&main_file("s1"), &records), expected);
}

/// A slash command a person entered with arguments is their command.
#[test]
fn a_slash_command_with_typed_arguments_is_the_persons_command() {
    use polylogue_model::WrittenBy;
    let records = [
        prompt_record(
            "expanded",
            "<command-name>/goal</command-name>\n<command-message>goal</command-message>\n<command-args>finish the index rebuild and report</command-args>",
            json!({"origin":{"kind":"human"}}),
        ),
        prompt_record(
            "typed",
            "/compact keep the decisions about the index",
            json!({"promptSource":"typed"}),
        ),
    ];
    let command = |id: &str| (id.to_owned(), WrittenBy::Human, Some(PromptKind::Command));
    assert_eq!(
        prompt_writers(&main_file("s1"), &records),
        [command("expanded"), command("typed")]
    );
}

/// A message a person types into a running subagent or fork is theirs,
/// also in the wrapper some versions deliver it in; the prompts the
/// delegating agent wrote around it stay that agent's.
#[test]
fn a_message_typed_into_a_subagent_is_the_persons() {
    use polylogue_model::WrittenBy;
    let agent = ClaudeCode {
        file: File::Subagent {
            stem: "agent-fork".into(),
        },
    };
    let record = |uuid: &str, parent: Json, text: &str, extra: Json| {
        let mut record = json!({"type":"user","uuid":uuid,"sessionId":"s1","agentId":"fork",
                                "parentUuid":parent,"entrypoint":"cli",
                                "message":{"role":"user","content":text}});
        for (key, value) in extra.as_object().unwrap() {
            record[key] = value.clone();
        }
        record
    };
    let records = [
        record("task", Json::Null, "Fix the failing test.", json!({})),
        record(
            "typed",
            json!("task"),
            "the phone is unlocked now, go on",
            json!({"origin":{"kind":"human"}}),
        ),
        record(
            "wrapped",
            json!("typed"),
            "The user sent a new message while you were working:\nstatus report?",
            json!({"origin":{"kind":"human"},"isMeta":true}),
        ),
    ];
    assert_eq!(
        prompt_writers(&agent, &records),
        [
            ("task".to_owned(), WrittenBy::Model, Some(PromptKind::Model)),
            (
                "typed".to_owned(),
                WrittenBy::Human,
                Some(PromptKind::Prose)
            ),
            (
                "wrapped".to_owned(),
                WrittenBy::Human,
                Some(PromptKind::Prose)
            ),
        ]
    );
}

/// The prompt a session was started with came from the program that
/// started it, so its writer is unknown. Versions that record no prompt
/// source show it by the SDK entry point, and before that by the prompt
/// queued at the head of the file. What a person types afterwards in such
/// a session is theirs, and so is the first prompt where the record names
/// the terminal.
#[test]
fn the_prompt_a_session_was_started_with_has_an_unknown_writer() {
    use polylogue_model::WrittenBy;
    let enqueue = json!({"type":"queue-operation","operation":"enqueue","sessionId":"s1",
                         "timestamp":"2026-01-01T00:00:00Z","content":"Classify this title."});
    let prompt = |uuid: &str, text: &str, entry: Option<&str>| {
        let mut record = json!({"type":"user","uuid":uuid,"sessionId":"s1","parentUuid":null,
                                "message":{"role":"user","content":text}});
        if let Some(entry) = entry {
            record["entrypoint"] = json!(entry);
        }
        record
    };
    let first = |entry| prompt("p1", "Classify this title.", entry);
    let unknown = |id: &str| (id.to_owned(), WrittenBy::Unknown, None);
    let prose = |id: &str| (id.to_owned(), WrittenBy::Human, Some(PromptKind::Prose));
    let parser = main_file("s1");
    assert_eq!(
        prompt_writers(&parser, &[first(Some("sdk-py"))]),
        [unknown("p1")]
    );
    assert_eq!(
        prompt_writers(
            &parser,
            &[
                enqueue.clone(),
                first(None),
                prompt("p2", "now do the next one", None),
                prompt("p3", "/exit", None),
            ]
        ),
        [
            unknown("p1"),
            prose("p2"),
            ("p3".to_owned(), WrittenBy::Human, Some(PromptKind::Command)),
        ]
    );
    assert_eq!(
        prompt_writers(&parser, &[enqueue, first(Some("cli"))]),
        [prose("p1")]
    );
    assert_eq!(prompt_writers(&parser, &[first(None)]), [prose("p1")]);
}

/// Equivalent encodings of a file start the same session: a byte order
/// mark or blank lines ahead of the first record, read at once or with the
/// first read holding only them, leave the queued prompt's writer unknown.
#[test]
fn a_byte_order_mark_or_leading_blank_line_keeps_the_queued_prompt() {
    use crate::parse::IncrementalParser;
    use polylogue_model::WrittenBy;
    let records = [
        json!({"type":"queue-operation","operation":"enqueue","sessionId":"s1",
               "timestamp":"2026-01-01T00:00:00Z","content":"Classify this title."}),
        json!({"type":"user","uuid":"p1","sessionId":"s1","parentUuid":null,
               "message":{"role":"user","content":"Classify this title."}}),
    ];
    let body = jsonl(&records);
    let parser = main_file("s1");
    for prefix in [&b"\xEF\xBB\xBF"[..], b"\n", b"\xEF\xBB\xBF\r\n\n"] {
        let mut whole = prefix.to_vec();
        whole.extend(&body);
        for cut in [0, prefix.len()] {
            let mut steps = Vec::new();
            let (first, state) = parser.step(None, &whole[..cut], 0, false).unwrap();
            let consumed = first.consumed;
            steps.push(first);
            let (second, _) = parser
                .step(Some(&state), &whole[consumed as usize..], consumed, true)
                .unwrap();
            steps.push(second);
            let writers: Vec<_> = final_messages(&steps)
                .iter()
                .filter(|m| m.role == Role::User)
                .map(WrittenBy::of)
                .collect();
            assert_eq!(writers, [WrittenBy::Unknown], "prefix {prefix:?} cut {cut}");
        }
    }
}

/// A finished input that ends in a compaction boundary keeps the boundary:
/// no summary will follow it. A live file still waits for one.
#[test]
fn a_finished_input_ending_in_a_compaction_keeps_the_boundary() {
    use crate::parse::IncrementalParser;
    let input = jsonl(&[
        json!({"type":"user","uuid":"first","sessionId":"s1","message":{"content":"original"}}),
        json!({"type":"system","subtype":"compact_boundary","uuid":"boundary","sessionId":"s1",
               "logicalParentUuid":"first","compactMetadata":{"trigger":"manual","preTokens":90000}}),
    ]);
    let boundaries = |finished| {
        let (step, _) = main_file("s1").step(None, &input, 0, finished).unwrap();
        step.output
            .events
            .iter()
            .filter(|row| row.event.kind == "compaction")
            .map(|row| row.event.range)
            .collect::<Vec<_>>()
    };
    assert!(boundaries(false).is_empty());
    let boundary_start = input[..input.len() - 1]
        .iter()
        .rposition(|&b| b == b'\n')
        .unwrap() as u64
        + 1;
    assert_eq!(
        boundaries(true),
        [Some((boundary_start, input.len() as u64 - 1))]
    );
}

/// A compaction summary of another session does not complete the pending
/// boundary: the boundary is sent as it is and the summary is a boundary of
/// its own session.
#[test]
fn a_summary_of_another_session_does_not_take_the_pending_boundary() {
    let input = jsonl(&[
        json!({"type":"user","uuid":"first","sessionId":"s1","message":{"content":"original"}}),
        json!({"type":"system","subtype":"compact_boundary","uuid":"boundary","sessionId":"s1",
               "logicalParentUuid":"first","compactMetadata":{"trigger":"manual","preTokens":90000}}),
        json!({"type":"user","uuid":"summary","sessionId":"s2","isCompactSummary":true,
               "message":{"content":"Another session's context."}}),
    ]);
    let step = run(&main_file("s1"), &mut ParserState::default(), &input, 0).unwrap();
    let mut by_session: Vec<_> = step
        .output
        .events
        .iter()
        .filter(|row| row.event.kind == "compaction")
        .map(|row| {
            let data: polylogue_model::CompactionBoundary =
                serde_json::from_value(row.event.data.clone()).unwrap();
            (
                row.event
                    .session
                    .as_ref()
                    .map(|s| s.native().as_str().to_owned()),
                data.summary.map(|m| m.native().as_str().to_owned()),
            )
        })
        .collect();
    by_session.sort();
    assert_eq!(
        by_session,
        [
            (Some("s1".to_owned()), None),
            (Some("s2".to_owned()), Some("summary".to_owned())),
        ]
    );
}

#[test]
fn records_of_one_prompt_share_a_turn() {
    let records = vec![
        json!({"type":"user","uuid":"u1","sessionId":"s1","promptId":"p1",
               "message":{"role":"user","content":"first"}}),
        assistant("a1", "m1", json!({"type":"text","text":"one"})),
        json!({"type":"user","uuid":"u2","sessionId":"s1","promptId":"p2",
               "message":{"role":"user","content":"second"}}),
        assistant("a2", "m2", json!({"type":"text","text":"two"})),
    ];
    // Read whole and with a checkpoint between every record.
    let bytes = jsonl(&records);
    let mut whole_state = ParserState::default();
    let whole = run(&main_file("s1"), &mut whole_state, &bytes, 0)
        .unwrap()
        .output;
    let turns = |messages: Vec<&Message>| -> Vec<(String, Option<String>)> {
        messages
            .into_iter()
            .map(|m| {
                (
                    m.id.native().to_string(),
                    m.attrs
                        .get("prompt_id")
                        .and_then(Json::as_str)
                        .map(str::to_owned),
                )
            })
            .collect()
    };
    let expected = vec![
        ("u1".to_owned(), Some("p1".to_owned())),
        ("a1".to_owned(), Some("p1".to_owned())),
        ("u2".to_owned(), Some("p2".to_owned())),
        ("a2".to_owned(), Some("p2".to_owned())),
    ];
    assert_eq!(
        turns(whole.messages.iter().map(|r| &r.message).collect()),
        expected
    );
    let mut split = Vec::new();
    let mut offset = 0;
    let mut state = ParserState::default();
    for record in &records {
        let line = jsonl(std::slice::from_ref(record));
        state = serde_json::from_value(serde_json::to_value(&state).unwrap()).unwrap();
        let step = run(&main_file("s1"), &mut state, &line, offset as u64).unwrap();
        split.extend(step.output.messages.into_iter().map(|r| r.message));
        offset += line.len();
    }
    assert_eq!(turns(split.iter().collect()), expected);
}

#[test]
fn tool_result_pairs_through_source_tool_assistant_uuid() {
    let records = vec![
        assistant(
            "a1",
            "m1",
            json!({"type":"tool_use","id":"toolu_1","name":"Bash","input":{"command":"true"}}),
        ),
        // The result block carries no call ID; the record names the
        // assistant record that holds the call.
        json!({"type":"user","uuid":"u1","sessionId":"s1","parentUuid":"a1",
               "sourceToolAssistantUUID":"a1",
               "message":{"role":"user","content":[
                   {"type":"tool_result","content":"done"}]}}),
    ];
    let mut parser_state = ParserState::default();
    let out = run(&main_file("s1"), &mut parser_state, &jsonl(&records), 0)
        .unwrap()
        .output;
    let call = out.messages[1].message.blocks.iter().find_map(|b| match b {
        Block::ToolResult { call_id, .. } => Some(call_id.clone()),
        _ => None,
    });
    assert_eq!(call, Some(Some("toolu_1".to_owned())));
    assert!(parser_state.open_calls.is_empty());
}

#[test]
fn an_unclaimed_agent_result_links_the_call_of_the_record_it_answers() {
    let records = vec![
        assistant(
            "a1",
            "m1",
            json!({"type":"tool_use","id":"toolu_7","name":"Agent","input":{"prompt":"go"}}),
        ),
        // The metadata names the agent but no call; the result block has no
        // call ID either.
        json!({"type":"user","uuid":"u1","sessionId":"s1","parentUuid":"a1",
               "sourceToolAssistantUUID":"a1",
               "toolUseResult":{"agentId":"c3","status":"completed"},
               "message":{"role":"user","content":[
                   {"type":"tool_result","content":"finished"}]}}),
    ];
    let mut parser_state = ParserState::default();
    let out = run(&main_file("s1"), &mut parser_state, &jsonl(&records), 0)
        .unwrap()
        .output;
    let link = out
        .links
        .iter()
        .find(|l| l.evidence == "toolUseResult.agentId")
        .unwrap();
    assert_eq!(link.child.native().as_str(), "agent-c3");
    assert_eq!(link.call_id.as_deref(), Some("toolu_7"));
}

#[test]
fn a_result_naming_a_record_with_two_open_calls_stays_unpaired() {
    let records = vec![
        json!({"type":"assistant","uuid":"a1","sessionId":"s1",
               "message":{"id":"m1","role":"assistant","content":[
                   {"type":"tool_use","id":"toolu_1","name":"Bash","input":{"command":"a"}},
                   {"type":"tool_use","id":"toolu_2","name":"Bash","input":{"command":"b"}}]}}),
        json!({"type":"user","uuid":"u1","sessionId":"s1","sourceToolAssistantUUID":"a1",
               "message":{"role":"user","content":[{"type":"tool_result","content":"?"}]}}),
    ];
    let mut parser_state = ParserState::default();
    let out = run(&main_file("s1"), &mut parser_state, &jsonl(&records), 0)
        .unwrap()
        .output;
    assert!(
        out.messages[1]
            .message
            .blocks
            .iter()
            .any(|b| matches!(b, Block::ToolResult { call_id: None, .. }))
    );
}

#[test]
fn a_prompt_suggestion_agent_is_its_own_kind() {
    let parser = ClaudeCode {
        file: File::Subagent {
            stem: "agent-aprompt_suggestion-5fb526".into(),
        },
    };
    let records = vec![json!({"type":"user","uuid":"u1","sessionId":"s1",
        "isSidechain":true,"agentId":"aprompt_suggestion-5fb526",
        "message":{"role":"user","content":"[SUGGESTION MODE: Suggest what the user might type next.]"}})];
    let mut parser_state = ParserState::default();
    let out = run(&parser, &mut parser_state, &jsonl(&records), 0)
        .unwrap()
        .output;
    assert!(
        out.sessions
            .iter()
            .filter(|s| s.id.native().as_str() == "agent-aprompt_suggestion-5fb526")
            .all(|s| s.kind == SessionKind::Suggestion)
    );
    assert_eq!(out.messages[0].message.prompt_kind, Some(PromptKind::Model));
}

#[test]
fn a_transcript_states_its_sessions_page_until_it_is_given_up() {
    let change = |uuid: &str, url: Json| {
        json!({"type":"attachment","uuid":uuid,"sessionId":"s1",
            "attachment":{"type":"remote_session_change","url":url,"commit":"Session: x"}})
    };
    let records = [
        change("a1", json!("https://claude.ai/code/session_0synthetic")),
        change("a2", Json::Null),
        // Another attachment that quotes one states nothing.
        json!({"type":"attachment","uuid":"a3","sessionId":"s1",
            "attachment":{"type":"other","url":"https://claude.ai/code/session_1synthetic"}}),
    ];
    let mut parser_state = ParserState::default();
    let out = run(&main_file("s1"), &mut parser_state, &jsonl(&records), 0)
        .unwrap()
        .output;
    let stated: Vec<&Json> = out
        .events
        .iter()
        .filter(|e| e.event.kind == polylogue_model::SESSION_URL_EVENT)
        .map(|e| &e.event.data)
        .collect();
    assert_eq!(
        stated,
        [&json!({"url":"https://claude.ai/code/session_0synthetic"})]
    );
}

#[test]
fn each_failed_mcp_server_is_an_event_and_rendered_text_is_context() {
    let records = vec![json!({"type":"attachment","uuid":"t1","sessionId":"s1",
        "attachment":{"type":"deferred_tools_delta","failedMcpServers":[
            {"name":"notes"},
            {"name":"search","errorCode":"CONNECTION_CLOSED","error":"Connection closed"}]},
        "rendered":[{"content":"Context for the model."}],"renderedRole":"system"})];
    let mut parser_state = ParserState::default();
    let out = run(&main_file("s1"), &mut parser_state, &jsonl(&records), 0)
        .unwrap()
        .output;
    let failed: Vec<&Json> = out
        .events
        .iter()
        .filter(|e| e.event.kind == "mcp_server_failed")
        .map(|e| &e.event.data)
        .collect();
    assert_eq!(
        failed,
        vec![
            &json!({"name":"notes","error":null,"code":null}),
            &json!({"name":"search","error":"Connection closed","code":"CONNECTION_CLOSED"}),
        ]
    );
    let context = &out.messages[0].message;
    assert_eq!(context.prompt_kind, Some(PromptKind::InjectedContext));
    assert_eq!(context.role, Role::System);
}

/// Agents started under one key are attempts at one task; the result names
/// the one the run used, and every event names its run.
#[test]
fn a_workflow_retry_names_the_attempt_it_repeats() {
    let bytes = include_bytes!(
        "../../../../examples/sources/claude-code/workflow-run-attempts/input.jsonl"
    );
    let parser = ClaudeCode {
        file: File::from_path(std::path::Path::new(
            "/h/.claude/projects/p/s1/subagents/workflows/wf_1/journal.jsonl",
        ))
        .unwrap(),
    };
    let step = run(&parser, &mut ParserState::default(), bytes, 0).unwrap();
    let facts: Vec<_> = step
        .output
        .events
        .iter()
        .map(|row| {
            let data = &row.event.data;
            assert_eq!(data["run"], "wf_1");
            (
                row.event.kind.as_str(),
                data["agentId"].as_str(),
                data["attempt"].as_u64(),
                data["retry_of"].as_str(),
            )
        })
        .collect();
    assert_eq!(
        facts,
        [
            ("workflow_launched", None, None, None),
            ("workflow_agent_started", Some("w1"), Some(1), None),
            ("workflow_agent_started", Some("w2"), Some(2), Some("w1")),
            ("workflow_agent_result", Some("w2"), Some(2), Some("w1")),
        ]
    );
}

#[test]
fn undeclared_record_type_is_drift() {
    let bytes = jsonl(&[
        json!({"type":"mode","mode":"normal"}),
        json!({"type":"later-record","payload":{"note":"unread"}}),
    ]);
    let step = run(&main_file("s1"), &mut ParserState::default(), &bytes, 0).unwrap();
    let drift = crate::records::tests::unexpected(&step.counts, ("unlisted_record", None, "/type"));
    assert_eq!(drift.len(), 1);
    assert_eq!(drift[0].unknown_kinds, 1);
    assert_eq!(drift[0].last_end, Some(bytes.len() as u64 - 1));
    assert_eq!(
        step.counts.skipped["later-record: unrecognized record type"],
        1
    );
    assert_eq!(step.counts.unread_fields["later-record.payload.note"], 1);
    assert!(step.output.messages.is_empty());
}

#[test]
fn undeclared_attachment_subtype_is_drift() {
    let records = [
        json!({"type":"attachment","sessionId":"s1","attachment":{"type":"file","path":"notes"}}),
        json!({"type":"attachment","sessionId":"s1","attachment":{"type":"new_context","details":{"a":1}}}),
    ];
    let step = run(
        &main_file("s1"),
        &mut ParserState::default(),
        &jsonl(&records),
        0,
    )
    .unwrap();
    let drift =
        crate::records::tests::unexpected(&step.counts, ("attachment", None, "/attachment/type"));
    assert_eq!(drift.len(), 1);
    assert_eq!(drift[0].unknown_kinds, 1);
    assert_eq!(step.counts.unexpected_fields.len(), 1);
    assert_eq!(step.counts.used["attachment"], 2);
    assert_eq!(step.output.events[1].event.data, records[1]);
}

#[test]
fn empty_and_unrelated_records_do_not_create_messages_or_sessions() {
    let parser = main_file("s1");
    let mut state = ParserState::default();
    let empty = run(&parser, &mut state, b"", 0).unwrap();
    assert_eq!(empty.counts.records, 0);
    assert!(empty.output.sessions.is_empty());
    let bytes = jsonl(&[
        json!({"analysis":"notes","conversation":"other"}),
        json!({"tool_use_id":"orphan"}),
        json!({"type":"user","id":"u","content":"Gemini prompt"}),
        json!({"type":"progress","data":{"type":"bash_progress"}}),
    ]);
    let step = run(&parser, &mut state, &bytes, 0).unwrap();
    assert_eq!(step.counts.counted(), 4);
    assert!(step.output.messages.is_empty());
    assert!(step.output.sessions.is_empty());
}

#[test]
fn a_long_checkpoint_prefix_does_not_hide_the_first_prompt() {
    let checkpoint = json!({"type":"file-history-snapshot","sessionId":"s1","snapshot":{"trackedFileBackups":{}}});
    let prefix = jsonl(&vec![checkpoint; 32]);
    let parser = main_file("s1");
    let mut state = ParserState::default();
    let step = run(&parser, &mut state, &prefix, 0).unwrap();
    assert!(step.output.messages.is_empty());
    assert_eq!(step.output.events.len(), 32);
    let next = jsonl(&[
        json!({"type":"user","uuid":"u","sessionId":"s1","message":{"role":"user","content":"begin"}}),
    ]);
    let step = run(&parser, &mut state, &next, prefix.len() as u64).unwrap();
    assert_eq!(step.output.messages.len(), 1);
    assert_eq!(step.output.messages[0].message.text(), "begin");
    assert_eq!(step.output.messages[0].offset, prefix.len() as u64);
}

#[test]
fn a_malformed_line_does_not_change_the_next_records_bytes() {
    for line in [
        b"{\"type\":\"user\",\"uuid\":\"\xff\"}\n".as_slice(),
        b"{\"type\":\"user\",\"costUSD\":NaN}\n",
    ] {
        let mut bytes = line.to_vec();
        bytes.extend(jsonl(&[json!({"type":"user","uuid":"u","sessionId":"s1","message":{"role":"user","content":"a\u{2028}b\u{2029}c\u{85}d"}})]));
        let step = run(&main_file("s1"), &mut ParserState::default(), &bytes, 0).unwrap();
        assert_eq!(step.counts.records, 2);
        assert_eq!(step.counts.unreadable.values().sum::<u64>(), 1);
        assert_eq!(step.output.messages.len(), 1);
        let row = &step.output.messages[0];
        assert_eq!(
            (row.offset, row.end),
            (line.len() as u64, bytes.len() as u64 - 1)
        );
        assert_eq!(row.message.text(), "a\u{2028}b\u{2029}c\u{85}d");
    }
}

#[test]
fn competing_fork_claims_keep_both_parents_for_lineage_resolution() {
    let bytes = jsonl(&[
        json!({"type":"user","uuid":"a","sessionId":"child","forkedFrom":{"sessionId":"left","messageUuid":"l"},"message":{"role":"user","content":"first"}}),
        json!({"type":"user","uuid":"b","sessionId":"child","forkedFrom":{"sessionId":"right","messageUuid":"r"},"message":{"role":"user","content":"second"}}),
    ]);
    let out = run(&main_file("child"), &mut ParserState::default(), &bytes, 0)
        .unwrap()
        .output;
    let claims: Vec<_> = out
        .links
        .iter()
        .filter(|l| l.kind == LinkKind::Fork)
        .map(|l| (l.parent.native().as_str(), l.child.native().as_str()))
        .collect();
    assert_eq!(claims, [("left", "child"), ("right", "child")]);
}

#[test]
fn an_older_summary_envelope_and_microcompaction_are_different_boundaries() {
    let bytes = jsonl(&[
        json!({"type":"summary","uuid":"s","sessionId":"s1","message":{"role":"user","content":"Earlier work."}}),
        json!({"type":"system","subtype":"microcompact_boundary","sessionId":"s1","microcompactMetadata":{"tokensSaved":12}}),
    ]);
    let step = run(&main_file("s1"), &mut ParserState::default(), &bytes, 0).unwrap();
    assert_eq!(step.output.messages.len(), 1);
    let summary = &step.output.messages[0].message;
    assert_eq!(summary.text(), "Earlier work.");
    assert_eq!(summary.prompt_kind, Some(PromptKind::CompactionSummary));
    assert_eq!(step.output.events.len(), 2);
    assert_eq!(step.output.events[0].event.kind, "compaction");
    assert_eq!(step.output.events[0].event.data["summary"], "claude-code:s");
    assert_eq!(step.output.events[1].event.kind, "microcompaction");
    assert_eq!(step.output.events[1].event.data["tokens_saved"], 12);
    assert!(
        step.counts
            .unexpected_fields
            .iter()
            .all(|field| field.unknown_kinds == 0)
    );
}

#[test]
fn a_fork_reference_before_any_session_id_states_the_exact_parent_prefix() {
    let sub = ClaudeCode {
        file: File::Subagent {
            stem: "agent-x".into(),
        },
    };
    let bytes = jsonl(&[
        json!({"type":"fork-context-ref","agentId":"x","parentSessionId":"p",
               "parentLastUuid":"cut","contextLength":477}),
        json!({"type":"user","uuid":"u","sessionId":"p","agentId":"x","isSidechain":true,
               "message":{"role":"user","content":"Find the callers."}}),
    ]);
    let out = run(&sub, &mut ParserState::default(), &bytes, 0)
        .unwrap()
        .output;
    let [link] = out.links.as_slice() else {
        panic!("expected one spawn")
    };
    assert_eq!(link.kind, LinkKind::Spawn);
    assert_eq!(link.parent.native().as_str(), "p");
    assert_eq!(link.child.native().as_str(), "agent-x");
    assert_eq!(link.branch_point, message_id("cut"));
    assert!(link.copies_prefix);
    assert_eq!(out.messages.len(), 1);
    assert_eq!(out.messages[0].message.session, link.child);
}

#[test]
fn interleaved_results_keep_both_calls_on_one_response() {
    let call = |uuid: &str, id: &str| {
        assistant(
            uuid,
            "one",
            json!({"type":"tool_use","id":id,"name":"Read","input":{"file_path":id}}),
        )
    };
    let result = |uuid: &str, parent: &str, id: &str| {
        json!({
            "type":"user","uuid":uuid,"parentUuid":parent,"sessionId":"s1",
            "message":{"role":"user","content":[{"type":"tool_result","tool_use_id":id,"content":"ok"}]}
        })
    };
    let bytes = jsonl(&[
        call("a1", "left"),
        result("u1", "a1", "left"),
        call("a2", "right"),
        result("u2", "a2", "right"),
    ]);
    let step = run(&main_file("s1"), &mut ParserState::default(), &bytes, 0).unwrap();
    assert!(step.output.links.is_empty());
    let rows = final_messages(&[step]);
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0].id.native().as_str(), "a1");
    assert_eq!(rows[0].blocks.len(), 2);
    for ((block, reply), id) in rows[0].blocks.iter().zip(&rows[1..]).zip(["left", "right"]) {
        assert!(matches!(block, Block::ToolCall { call_id: Some(key), .. } if key == id));
        assert_eq!(reply.parent.as_ref(), Some(&rows[0].id));
        assert!(
            matches!(reply.blocks.as_slice(), [Block::ToolResult { call_id: Some(key), .. }] if key == id)
        );
    }
}

#[test]
fn zero_usage_is_distinct_from_missing_and_invalid_counters() {
    let measured = usage_of(json!({"input_tokens":0,"cache_read_input_tokens":0,
        "cache_creation_input_tokens":0,"output_tokens":0,"thinking_tokens":0}));
    assert_eq!(
        [
            measured.input,
            measured.cached_input,
            measured.cache_write,
            measured.output,
            measured.reasoning
        ],
        [Some(0); 5]
    );
    let other = usage_of(json!({"input_tokens":-1,"cache_read_input_tokens":null,
        "output_tokens":3.5,"thinking_tokens":"unknown"}));
    assert_eq!(
        [
            other.input,
            other.cached_input,
            other.cache_write,
            other.output,
            other.reasoning
        ],
        [None; 5]
    );
}

#[test]
fn hazard_malformed_server_counts_leave_a_diagnostic() {
    let mut msg = assistant("u1", "m1", json!({"type":"text","text":"ok"}));
    msg["message"]["usage"]["server_tool_use"] = json!({"web_search_requests":"bad"});
    let step = run(
        &main_file("s1"),
        &mut ParserState::default(),
        &jsonl(&[msg]),
        0,
    )
    .unwrap();
    assert_eq!(step.output.messages.len(), 1);
    assert_eq!(step.counts.field_faults.values().sum::<u64>(), 1);
}

mod growth;

#[test]
fn export_labels_do_not_make_sessions_or_copy_edges() {
    let own = json!({"type":"user","uuid":"one","sessionId":"actual","message":{"role":"user","content":"start"}});
    let title = json!({"type":"ai-title","aiTitle":"Parser","sessionId":"actual"});
    let snapshot = json!({"type":"file-history-snapshot","messageId":"one","snapshot":{}});
    for label in ["export.jsonl", "actual.jsonl", "agent-renamed.jsonl"] {
        for first in [true, false] {
            let parser = crate::origin::by_name(ORIGIN)
                .unwrap()
                .open_input(Path::new(label), "example", 1, true)
                .unwrap();
            let metadata = jsonl(&[title.clone(), snapshot.clone()]);
            let messages = jsonl(std::slice::from_ref(&own));
            let (a, b) = if first {
                (&metadata, &messages)
            } else {
                (&messages, &metadata)
            };
            let input = [a.as_slice(), b.as_slice()].concat();
            let step = crate::export::fixture::parse(&mut { parser }, &input).unwrap();
            let id = session_id("actual").unwrap();
            assert!(step.output.copies.is_empty());
            assert!(step.output.sessions.iter().all(|s| s.id == id));
            let event = &step
                .output
                .events
                .iter()
                .find(|e| e.event.kind == "file_history")
                .unwrap()
                .event;
            assert_eq!(event.session.as_ref(), Some(&id));
            let (from, to) = event.range.unwrap();
            assert_eq!(
                serde_json::from_slice::<Json>(&input[from as usize..to as usize]).unwrap(),
                snapshot
            );
            assert!(
                step.output
                    .sessions
                    .iter()
                    .any(|s| s.title.as_ref().is_some_and(|t| t.text == "Parser"))
            );
            assert_eq!(step.output.messages.len(), 1);
        }
    }
}

#[test]
fn mixed_exports_keep_unowned_records_and_exact_message_links() {
    let input = jsonl(&[
        json!({"type":"file-history-snapshot","messageId":"later","snapshot":{}}),
        json!({"type":"ai-title","aiTitle":"Ambiguous"}),
        json!({"type":"user","uuid":"one","sessionId":"a","message":{"role":"user","content":"alpha"}}),
        json!({"type":"user","uuid":"later","sessionId":"b","message":{"role":"user","content":"beta"}}),
        json!({"type":"file-history-snapshot","messageId":"one","snapshot":{}}),
    ]);
    let parser = open_import(Path::new("other.jsonl")).unwrap();
    let step = crate::export::fixture::parse(&mut { parser }, &input).unwrap();
    let out = &step.output;
    assert!(
        out.sessions
            .iter()
            .all(|s| matches!(s.id.native().as_str(), "a" | "b"))
    );
    assert!(out.copies.is_empty());
    assert!(
        out.sessions
            .iter()
            .all(|s| s.title.as_ref().is_none_or(|t| t.text != "Ambiguous"))
    );
    assert!(
        out.events.iter().any(|e| e.event.session.is_none()
            && e.event.range.is_some()
            && e.event.kind == "title")
    );
    let owners = out
        .events
        .iter()
        .filter(|e| e.event.kind == "file_history")
        .map(|e| e.event.session.clone())
        .collect::<Vec<_>>();
    assert_eq!(owners, [session_id("b"), session_id("a")]);
    let native = Path::new("projects/work/copy.jsonl");
    assert_eq!(File::at(native, true), File::from_path(native));
}

#[test]
fn a_late_conflict_does_not_assign_a_contested_snapshot() {
    let snapshot = json!({"type":"file-history-snapshot","messageId":"x","snapshot":{}});
    let title = json!({"type":"ai-title","aiTitle":"First"});
    let explicit = json!({"type":"ai-title","aiTitle":"Explicit","sessionId":"a"});
    let a =
        json!({"type":"user","uuid":"x","sessionId":"a","message":{"role":"user","content":"a"}});
    let b =
        json!({"type":"user","uuid":"x","sessionId":"ab","message":{"role":"user","content":"b"}});
    let mut bytes = jsonl(&[snapshot, title, a.clone(), explicit]);
    let read = |bytes: &[u8]| {
        crate::export::fixture::parse(&mut open_import(Path::new("renamed.jsonl")).unwrap(), bytes)
            .unwrap()
            .output
    };
    let first = read(&bytes);
    assert!(
        first
            .events
            .iter()
            .any(|e| e.event.kind == "file_history" && e.event.session == session_id("a"))
    );
    bytes.extend(jsonl(&[b, a]));
    let later = read(&bytes);
    for kind in ["title", "file_history"] {
        assert!(
            later.events.iter().any(|e| e.event.kind == kind
                && e.event.session.is_none()
                && e.event.range.is_some())
        );
    }
    assert!(
        later
            .sessions
            .iter()
            .any(|s| s.id == session_id("a").unwrap()
                && s.title.as_ref().is_some_and(|t| t.text == "Explicit"))
    );
}
