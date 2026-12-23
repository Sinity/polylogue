use super::*;
use crate::{parse::IncrementalParser, run};

const HEADER: &str = r#"{"type":"session","version":3,"id":"sample","timestamp":"2026-12-11T12:00:00.000Z","cwd":"/example"}"#;
const USER: &str = r#"{"type":"message","id":"00000001","parentId":null,"timestamp":"2026-12-11T12:00:01.000Z","message":{"role":"user","content":"What is the working directory?"}}"#;
const ANSWER: &str = r#"{"type":"message","id":"00000002","parentId":"00000001","timestamp":"2026-12-11T12:00:01.001Z","message":{"role":"assistant","content":[{"type":"text","text":"Use pwd."}],"provider":"fixture","model":"example","usage":{"input":11,"cacheRead":3,"output":2,"cacheWrite":0,"cost":{"total":0}},"stopReason":"stop"}}"#;
const CONTEXT: &str = r#"{"type":"custom_message","id":"00000003","parentId":"00000002","timestamp":"2026-12-11T12:00:01.002Z","customType":"polylogue.brief","content":"Earlier evidence","display":false,"details":{"refs":["message:pi:other:00000001"]}}"#;
const ERROR: &str = r#"{"type":"message","id":"00000004","parentId":"00000003","timestamp":"2026-12-11T12:00:01.003Z","message":{"role":"assistant","content":[],"stopReason":"error","errorMessage":"Fixture provider error"}}"#;
const CANCEL: &str = r#"{"type":"message","id":"00000005","parentId":"00000004","timestamp":"2026-12-11T12:00:01.004Z","message":{"role":"assistant","content":[],"stopReason":"aborted"}}"#;

#[test]
fn native_entry_references_and_usage_survive_incremental_parse_resume() {
    let prefix = [HEADER, USER, ANSWER, CONTEXT, ""].join("\n");
    let suffix = [ERROR, CANCEL, ""].join("\n");
    let bytes = format!("{prefix}{suffix}");
    let (first, saved) = Pi
        .step(None, &bytes.as_bytes()[..prefix.len() + 9], 0, false)
        .unwrap();
    assert_eq!(first.consumed, prefix.len() as u64);
    let (second, _) = Pi
        .step(Some(&saved), suffix.as_bytes(), first.consumed, false)
        .unwrap();
    let full = run(&Pi, &mut State::default(), bytes.as_bytes(), 0).unwrap();
    let rows = full.output.messages;
    assert_eq!(
        first
            .output
            .messages
            .into_iter()
            .chain(second.output.messages)
            .collect::<Vec<_>>(),
        rows
    );
    let [user, answer, context, error, cancel] = rows.as_slice() else {
        panic!("wanted five entries")
    };
    assert_eq!(user.message.id.to_string(), "pi:sample:00000001");
    assert_eq!(user.message.prompt_kind, None);
    assert_eq!(answer.message.parent.as_ref(), Some(&user.message.id));
    assert_eq!(answer.message.usage.total_input(), Some(14));
    assert_eq!(answer.message.usage.output, Some(2));
    assert_eq!(
        context.message.prompt_kind,
        Some(PromptKind::InjectedContext)
    );
    assert_eq!(
        context.message.attrs["details"]["refs"][0],
        "message:pi:other:00000001"
    );
    assert_eq!(error.message.stop_reason.as_deref(), Some("error"));
    assert_eq!(
        error.message.attrs["message.errorMessage"],
        "Fixture provider error"
    );
    assert_eq!(cancel.message.stop_reason.as_deref(), Some("aborted"));
    assert_eq!(cancel.message.usage, Usage::default());
    assert_eq!(&bytes[cancel.offset as usize..cancel.end as usize], CANCEL);
}

#[test]
fn a_branch_can_resume_from_metadata_in_an_earlier_append() {
    let meta = r#"{"type":"label","id":"00000006","parentId":"00000001","targetId":"00000001","label":"checkpoint"}"#;
    let leaf = CANCEL.replace("00000004", "00000006");
    let first = [HEADER, USER, meta, ANSWER, ""].join("\n");
    let mut state = State::default();
    let mut step = run(&Pi, &mut state, first.as_bytes(), 0).unwrap();
    let mut names = crate::chain_names::ChainNames::new(crate::chain_names::NoEarlierRows);
    names.settle(&mut step.output).unwrap();
    let mut appended = run(
        &Pi,
        &mut state,
        format!("{leaf}\n").as_bytes(),
        first.len() as u64,
    )
    .unwrap();
    names
        .settle_from(&mut appended.output, first.len() as u64)
        .unwrap();
    assert_eq!(
        appended.output.messages[0]
            .message
            .parent
            .as_ref()
            .unwrap()
            .to_string(),
        "pi:sample:00000001"
    );
}

#[test]
fn pi_records_distinguish_unknown_wire_content_and_missing_producers() {
    let input = include_bytes!("../../../../examples/sources/pi/session-tree/input.jsonl");
    let step = run(&Pi, &mut State::default(), input, 0).unwrap();
    assert_eq!(
        step.counts.unreadable["message: unknown role future_role"],
        1
    );
    assert_eq!(
        step.counts.unreadable["future_entry: unknown Pi entry type future_entry"],
        1
    );
    let leaf = &step.output.messages.last().unwrap().message;
    assert!(matches!(
        &leaf.blocks[1],
        Block::Other { type_name, data } if type_name == "future_part" && data["payload"]["marker"] == "kept"
    ));
    let call = &step.output.messages[2].message;
    assert_eq!(call.usage.output, Some(5));
    assert_eq!(call.usage.reasoning, Some(3));
    assert_eq!(call.duration_ms, Some(500));
    assert_eq!(
        call.reported_cost_usd
            .as_ref()
            .and_then(serde_json::Number::as_f64),
        Some(0.01)
    );
    assert_eq!(
        polylogue_model::WrittenBy::of(&step.output.messages[1].message),
        polylogue_model::WrittenBy::Unknown,
    );

    let fork = std::str::from_utf8(input).unwrap().replace(
        "\"id\":\"fixture\",",
        "\"id\":\"fork\",\"parentSession\":\"/example/renamed.jsonl\",",
    );
    let forked = run(&Pi, &mut State::default(), fork.as_bytes(), 0).unwrap();
    assert_eq!(
        forked.output.messages[1].message.id.to_string(),
        "pi:fork:10000002"
    );
    assert_eq!(
        forked.output.events[0].event.data["parentSession"],
        "/example/renamed.jsonl"
    );
}

#[test]
fn pi_compaction_keeps_a_summary_and_the_recorded_range() {
    let input = [
        HEADER, USER, ANSWER,
        r#"{"type":"compaction","id":"00000007","parentId":"00000002","summary":"Earlier context.","firstKeptEntryId":"00000002","tokensBefore":30}"#,
        r#"{"type":"compaction","id":"00000008","parentId":"00000007","summary":"All prior messages compacted.","firstKeptEntryId":"00000008","tokensBefore":34}"#,
        "",
    ].join("\n");
    let step = run(&Pi, &mut State::default(), input.as_bytes(), 0).unwrap();
    for (ix, native, first, tokens) in [
        (2, "pi:sample:00000007", Some("pi:sample:00000002"), 30),
        (3, "pi:sample:00000008", None, 34),
    ] {
        let row = &step.output.messages[ix];
        let event = &step.output.events[ix - 1].event;
        assert_eq!(row.message.prompt_kind, Some(PromptKind::CompactionSummary));
        assert_eq!(event.kind, "compaction");
        assert_eq!(event.range, Some((row.offset, row.end)));
        let boundary: CompactionBoundary = serde_json::from_value(event.data.clone()).unwrap();
        assert_eq!(boundary.summary.unwrap().to_string(), native);
        assert_eq!(boundary.pre_tokens, Some(tokens));
        assert_eq!(
            boundary
                .kept_range
                .map(|range| (range.first.to_string(), range.last.to_string())),
            first.map(|id| (id.to_owned(), id.to_owned()))
        );
    }
}

#[test]
fn pi_tool_images_and_structured_data_survive_even_without_status() {
    let result = r#"{"type":"message","id":"00000007","parentId":"00000002","message":{"role":"toolResult","toolCallId":"fixture-call","content":[{"type":"image","mimeType":"image/png","data":"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jZ2sAAAAASUVORK5CYII="},{"type":"image","mimeType":"image/png","data":"*"},{"type":"text","text":"first"},{"type":"text","text":"second"},{"type":"thinking","thinking":"opaque here"}],"details":{"fixture":true},"durationMs":4}}"#;
    let input = [HEADER, USER, ANSWER, result, ""].join("\n");
    let step = run(&Pi, &mut State::default(), input.as_bytes(), 0).unwrap();
    let [
        Block::ToolResult {
            attachments,
            call_id,
            outcome,
            output,
            data,
            reported_duration_ms,
            output_file: None,
        },
    ] = step.output.messages[2].message.blocks.as_slice()
    else {
        panic!("expected tool result")
    };
    assert_eq!(call_id.as_deref(), Some("fixture-call"));
    assert_eq!(
        *outcome,
        ToolOutcome::Unknown {
            reason: UnknownReason::StatusFieldUnreadable
        }
    );
    assert_eq!(output.as_deref(), Some("first\nsecond"));
    let data = data.as_ref().unwrap();
    assert_eq!(data["details"]["fixture"], true);
    assert_eq!(data["other_content"][0]["thinking"], "opaque here");
    assert_eq!(*reported_duration_ms, Some(4));
    assert_eq!(attachments.len(), 2);
    assert_eq!(attachments[0].blob, Some(step.output.blobs[0].hash));
    assert!(step.output.blobs[0].bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
    assert_eq!(
        attachments[1].failure,
        Some(polylogue_model::AttachmentFailure::InvalidBase64)
    );
    for (is_error, expected) in [
        (false, ToolOutcome::Ok),
        (true, ToolOutcome::Error { reason: None }),
    ] {
        let stated = input.replace(
            r#""durationMs":4"#,
            &format!(r#""durationMs":4,"isError":{is_error}"#),
        );
        let step = run(&Pi, &mut State::default(), stated.as_bytes(), 0).unwrap();
        assert!(matches!(
            &step.output.messages[2].message.blocks[0],
            Block::ToolResult { outcome, .. } if *outcome == expected
        ));
    }
}

#[test]
fn pi_unsupported_versions_have_a_named_outcome() {
    let bytes = HEADER.replace("\"version\":3,", "");
    assert!(recognize_lines(Path::new("session.jsonl"), &mut bytes.as_bytes()).unwrap());
    let (step, saved) = Pi.step(None, bytes.as_bytes(), 0, true).unwrap();
    assert_eq!(
        step.counts.unreadable["session: unsupported Pi session version 1"],
        1
    );
    assert!(step.output.sessions.is_empty());
    let (resumed, _) = Pi
        .step(Some(&saved), HEADER.as_bytes(), step.consumed, true)
        .unwrap();
    assert!(resumed.output.sessions.is_empty());
}
