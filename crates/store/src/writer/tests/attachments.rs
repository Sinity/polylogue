use super::*;
use crate::writer::attachments::size;
use polylogue_model::Attachment;

#[test]
fn absent_and_present_blobs_keep_other_prepared_values() {
    let archive = Connection::open_in_memory().unwrap();
    archive
        .execute_batch(
            "ATTACH DATABASE ':memory:' AS inputs;
             CREATE TABLE inputs.blob(hash BLOB, length INTEGER)",
        )
        .unwrap();
    let present = BlobHash::of(b"hello");
    archive
        .execute("INSERT INTO inputs.blob VALUES (?1, 5)", [&present.0[..]])
        .unwrap();
    let mut message = text_message("m", "s", Role::Assistant, "text", Some("end_turn"));
    message.blocks.push(Block::ToolCall {
        written_text: None,
        call_id: Some("call".into()),
        tool: Some("Bash".into()),
        action: ToolAction::Shell,
        input: serde_json::json!({"command":"printf hello"}),
        command: None,
        path: None,
        run_by_script: false,
    });
    message.blocks.push(Block::ToolResult {
        reported_duration_ms: None,
        call_id: Some("call".into()),
        outcome: ToolOutcome::Ok,
        output: Some("hello".into()),
        data: Some(serde_json::json!({"answer":42})),
        attachments: vec![
            Attachment {
                blob: Some(BlobHash::of(b"absent")),
                ..Attachment::default()
            },
            Attachment {
                blob: Some(present),
                ..Attachment::default()
            },
        ],
        output_file: None,
    });
    message.blocks.push(Block::Other {
        type_name: "detail".into(),
        data: serde_json::json!({"kept":true}),
    });
    let mut original = batch(
        "input1",
        Route::Live,
        1,
        vec![row(0, message.clone())],
        &["s"],
    );
    let step = original
        .parse
        .remove(0)
        .prepare(|hash| size(&archive, hash))
        .unwrap();
    let actual = step.rows.message_value(0).unwrap();
    if let Block::ToolResult {
        reported_duration_ms: None,
        attachments,
        ..
    } = &mut message.blocks[2]
    {
        attachments[0].blob = None;
        attachments[1].size = Some(5);
    }
    assert_eq!(actual, message);
    assert_eq!(actual.session, sid("s"));
    assert_eq!(
        step.rows.messages[0].1.hash,
        message.content_hash().unwrap().0
    );
}
