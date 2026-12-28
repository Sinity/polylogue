use super::*;

#[test]
fn blocks_serialize_with_a_type_tag() {
    let b = Block::ToolResult {
        reported_duration_ms: None,
        call_id: Some("t1".into()),
        outcome: ToolOutcome::Error {
            reason: Some(ErrorReason::ExitCode(2)),
        },
        output: Some("boom".into()),
        data: None,
        attachments: vec![],
        output_file: None,
    };
    let v = serde_json::to_value(&b).unwrap();
    assert_eq!(v["type"], "tool_result");
    assert_eq!(v["outcome"]["kind"], "error");
    assert_eq!(v["outcome"]["reason"]["kind"], "exit_code");
    let back: Block = serde_json::from_value(v).unwrap();
    assert_eq!(back, b);
}

#[test]
fn a_tool_call_stored_without_an_action_reads_as_other() {
    // A block stored before calls carried an action reads as `other`.
    let old: Block = serde_json::from_str(
        r#"{"type": "tool_call", "call_id": null, "tool": "x", "input": null}"#,
    )
    .unwrap();
    assert!(matches!(
        old,
        Block::ToolCall {
            action: ToolAction::Other,
            ..
        }
    ));
}

#[test]
fn text_covers_prose_and_thinking_only() {
    assert_eq!(Block::Text { text: "a".into() }.text(), Some("a"));
    let reasoning = Block::Thinking {
        summary: None,
        text: Some("t".into()),
        signature: None,
        redacted: false,
    };
    assert_eq!(reasoning.text(), Some("t"));
    let redacted = Block::Thinking {
        summary: None,
        text: None,
        signature: Some("sig".into()),
        redacted: true,
    };
    assert_eq!(redacted.text(), None);
    let call = Block::ToolCall {
        written_text: None,
        run_by_script: false,
        call_id: None,
        tool: None,
        action: ToolAction::Other,
        input: Json::Null,
        command: None,
        path: None,
    };
    assert_eq!(call.text(), None);
}

#[test]
fn explicit_unknown_attachment_direction_keeps_known_wire_values() {
    for (direction, wire) in [
        (AttachmentDirection::Input, "input"),
        (AttachmentDirection::Output, "output"),
        (AttachmentDirection::Unknown, "unknown"),
    ] {
        let value = Attachment {
            source_id: Some("images/neutral.png".into()),
            direction,
            ..Attachment::default()
        };
        let encoded = serde_json::to_value(&value).unwrap();
        assert_eq!(
            encoded,
            serde_json::json!({"source_id":"images/neutral.png","direction":wire})
        );
        assert_eq!(
            serde_json::from_value::<Attachment>(encoded).unwrap(),
            value
        );
    }
    assert_eq!(Attachment::default().direction, AttachmentDirection::Input);
}

#[test]
fn attachments_keep_direct_and_tool_result_source_order() {
    let first = Attachment {
        name: Some("first.png".into()),
        media_type: Some("image/png".into()),
        direction: AttachmentDirection::Input,
        ..Attachment::default()
    };
    let second = Attachment {
        name: Some("second.txt".into()),
        direction: AttachmentDirection::Output,
        ..Attachment::default()
    };
    assert_eq!(
        Block::Image(first.clone()).attachments(),
        std::slice::from_ref(&first)
    );
    assert_eq!(
        Block::File(second.clone()).attachments(),
        std::slice::from_ref(&second)
    );
    let result = Block::ToolResult {
        reported_duration_ms: None,
        call_id: None,
        outcome: ToolOutcome::Ok,
        output: None,
        data: None,
        attachments: vec![first.clone(), second.clone()],
        output_file: None,
    };
    assert_eq!(result.attachments(), &[first, second]);
    let without_attachments = [
        Block::Text {
            text: "text".into(),
        },
        Block::Thinking {
            summary: None,
            text: Some("thought".into()),
            signature: None,
            redacted: false,
        },
        Block::ToolCall {
            call_id: None,
            tool: None,
            action: ToolAction::Other,
            input: serde_json::json!({"attachments": [{"name": "input.json"}]}),
            written_text: None,
            command: None,
            path: None,
            run_by_script: false,
        },
        Block::Other {
            type_name: "outside".into(),
            data: serde_json::json!({}),
        },
    ];
    for block in without_attachments {
        assert_eq!(block.attachments(), &[]);
    }
}

/// Which attachments a block holds is answered by `Block::attachments` alone.
/// Every block kind is listed here without a wildcard, so a new kind does
/// not compile until it says whether it carries attachments.
#[test]
fn every_block_kind_reports_its_attachments() {
    let attachment = Attachment {
        name: Some("a.png".into()),
        media_type: Some("image/png".into()),
        size: Some(1),
        stated_size: None,
        blob: None,
        failure: None,
        url: None,
        source_id: None,
        direction: AttachmentDirection::Input,
    };
    for kind in BlockKind::ALL {
        let (block, carried) = match kind {
            BlockKind::Text => (Block::Text { text: "t".into() }, 0),
            BlockKind::Thinking => (
                Block::Thinking {
                    summary: None,
                    text: Some("t".into()),
                    signature: None,
                    redacted: false,
                },
                0,
            ),
            BlockKind::ToolCall => (
                Block::ToolCall {
                    call_id: Some("c".into()),
                    tool: Some("x".into()),
                    action: ToolAction::Other,
                    input: Json::Null,
                    written_text: None,
                    command: None,
                    path: None,
                    run_by_script: false,
                },
                0,
            ),
            BlockKind::ToolResult => (
                Block::ToolResult {
                    reported_duration_ms: None,
                    call_id: Some("c".into()),
                    outcome: ToolOutcome::Ok,
                    output: None,
                    data: None,
                    attachments: vec![attachment.clone(), attachment.clone()],
                    output_file: None,
                },
                2,
            ),
            BlockKind::Image => (Block::Image(attachment.clone()), 1),
            BlockKind::File => (Block::File(attachment.clone()), 1),
            BlockKind::Other => (
                Block::Other {
                    type_name: "x".into(),
                    data: Json::Null,
                },
                0,
            ),
        };
        assert_eq!(block.kind(), *kind);
        assert_eq!(block.attachments().len(), carried, "{kind:?}");
        assert!(
            block.attachments().iter().all(|a| *a == attachment),
            "{kind:?}"
        );
    }
}

#[test]
fn a_record_says_when_the_source_states_no_size() {
    let shown = Attachment {
        size: Some(18),
        stated_size: Some(None),
        ..Attachment::default()
    };
    let json = serde_json::to_value(&shown).unwrap();
    assert_eq!(json.get("stated_size"), Some(&serde_json::Value::Null));
    assert_eq!(serde_json::from_value::<Attachment>(json).unwrap(), shown);
    assert_eq!(shown.stated(), Attachment::default());
}
