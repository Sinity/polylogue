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

#[test]
fn sealed_callback_replay_preserves_the_accepted_attachment_observation() {
    use polylogue_model::batch::{ExportDelivery, ExportDeliverySource};

    let w = test_archive();
    let hash = BlobHash::of(b"hello");
    let mut message = text_message("with-file", "s", Role::User, "attached file", None);
    message.blocks.push(Block::File(Attachment {
        blob: Some(hash),
        size: Some(42),
        ..Default::default()
    }));
    let input = blake3::hash(&SOURCE_RECORD).to_string();
    let mut export = batch(&input, Route::Export, 0, vec![row(0, message)], &["s"]);
    let part = &mut export.parse[0];
    part.at_end = false;
    part.parsed_upto = 0;
    part.seal_export(
        0,
        ExportDeliverySource::Item { start: 0, end: 100 },
        ExportDelivery::seed(),
    )
    .unwrap();
    let export = w.commit_source(export, &SOURCE_RECORD).unwrap();
    let pool = ReadPool::open(&w.archive).unwrap();
    let observed = || {
        let reader = pool.reader().unwrap();
        let messages = reader.messages(&sid("s"), false).unwrap();
        assert_eq!(messages.len(), 1);
        let file = &messages[0].blocks[1].attachments()[0];
        (file.blob, file.size)
    };
    w.store_reading(export.clone(), None).unwrap();
    assert_eq!(observed(), (None, Some(42)));
    w.writer
        .store_blob(w.archive.prepare_bytes(&b"hello"[..]).unwrap())
        .unwrap();
    w.store_reading(export.clone(), None).unwrap();
    assert_eq!(observed(), (None, Some(42)));

    let mut changed = export;
    changed.parse[0].output.messages[0].message.blocks[1].attachments_mut()[0].size = Some(5);
    assert!(
        matches!(w.writer.send(changed),Err(StoreError::Invalid(reason)) if reason.contains("sealed body"))
    );
    assert_eq!(observed(), (None, Some(42)));
}
