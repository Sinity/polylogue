use super::*;
use polylogue_model::{Attachment, AttachmentDirection, OutputFile};

#[test]
fn has_attachments_includes_media_returned_by_a_tool() {
    let media = Attachment {
        media_type: Some("image/png".into()),
        direction: AttachmentDirection::Output,
        ..Default::default()
    };
    let result = |attachments, output_file| Block::ToolResult {
        reported_duration_ms: None,
        call_id: None,
        outcome: ToolOutcome::Ok,
        output: Some("preview.png".into()),
        data: Some(serde_json::json!({"attachments": ["preview.png"]})),
        attachments,
        output_file,
    };
    let file = Box::new(OutputFile {
        session: SessionId::parse("test:plain").unwrap(),
        name: "output.txt".into(),
    });
    let message = |session, id, block| message_in(session, id, Role::User, 1_000, vec![block]);
    let fixture = archive_of(vec![
        (
            "test:tool",
            vec![
                prompt("test:tool", "test:prompt", 900),
                message(
                    "test:tool",
                    "test:returned",
                    result(vec![media.clone()], None),
                ),
            ],
        ),
        (
            "test:plain",
            vec![
                message(
                    "test:plain",
                    "test:bare",
                    result_block("call", ToolOutcome::Ok, "done"),
                ),
                message("test:plain", "test:output", result(vec![], Some(file))),
            ],
        ),
        (
            "test:image",
            vec![message("test:image", "test:photo", Block::Image(media))],
        ),
        (
            "test:file",
            vec![message(
                "test:file",
                "test:document",
                Block::File(Attachment::default()),
            )],
        ),
    ]);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let ids = |query: &str| {
        group_rows(&reader, &format!("{query} | fields id | sort by id"))
            .iter()
            .map(|row| row["id"].as_str().unwrap().to_owned())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        ids("sessions where has:attachments"),
        ["test:file", "test:image", "test:tool"]
    );
    assert_eq!(ids("sessions where NOT has:attachments"), ["test:plain"]);
    assert_eq!(
        ids("messages where has:attachments"),
        ["test:document", "test:photo", "test:returned"]
    );
    assert_eq!(
        ids("messages where NOT has:attachments"),
        ["test:bare", "test:output", "test:prompt"]
    );
}
