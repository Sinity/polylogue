use super::*;
use polylogue_model::{Attachment, AttachmentDirection, OutputFile};

fn archive() -> WriterArchive {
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
    archive_of(vec![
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
    ])
}

#[test]
fn has_attachments_includes_media_returned_by_a_tool() {
    let fixture = archive();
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

#[test]
fn checking_one_session_skips_unrelated_blocks() {
    let mut options = options();
    options.fields = vec!["id".into()];
    let program = crate::query::compile(
        r#"sessions where id = "test:target" NOT has:attachments"#,
        &options,
    )
    .unwrap();
    let steps = |unrelated| {
        let other = message_in(
            "test:other",
            "test:other-message",
            Role::User,
            1_000,
            vec![
                Block::Text {
                    text: "unrelated".into()
                };
                unrelated
            ],
        );
        let fixture = archive_of(vec![("test:other", vec![other]), one_prompt("test:target")]);
        let pool = fixture.reads().unwrap();
        let reader = pool.reader().unwrap();
        let (rows, steps) = crate::fixture::steps(reader.conn().unwrap(), |_| {
            reader.query_rows(&program).unwrap()
        });
        assert_eq!(rows[0]["id"], "test:target");
        steps
    };
    let small = steps(10);
    let large = steps(1_000);
    assert!(
        large <= 2 * small,
        "checking one session took {small} then {large} steps"
    );
}

#[test]
fn has_attachments_requires_only_the_selected_tool_result_bodies() {
    let fixture = archive();
    let conn =
        crate::archive::open_write(&fixture.archive.index_db(), crate::archive::cache::SETUP)
            .unwrap();
    crate::content::poison_bodies(&conn, "block", "1", []).unwrap();
    drop(conn);

    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut options = options();
    options.fields = vec!["id".into()];
    let rows = |query: &str| reader.query_rows(&crate::query::compile(query, &options).unwrap());
    for (unit, direct, tool) in [
        ("sessions", "test:file", "test:tool"),
        ("messages", "test:document", "test:returned"),
    ] {
        let query = format!(r#"{unit} where id = "{direct}" has:attachments"#);
        assert_eq!(rows(&query).unwrap()[0]["id"], direct);
        for filter in ["has:attachments", "NOT has:attachments"] {
            let query = format!(r#"{unit} where id = "{tool}" {filter}"#);
            assert_eq!(
                rows(&query).unwrap_err().code(),
                polylogue_model::Code::Store
            );
        }
    }
}

#[test]
fn attachments_continue_between_equal_files_in_one_tool_result() {
    let mut tool = result_block("call", ToolOutcome::Ok, "two files");
    let Block::ToolResult { attachments, .. } = &mut tool else {
        unreachable!()
    };
    let file = Attachment {
        name: Some("two.txt".into()),
        // This fixture stores its single record as r and a newline.
        // The size in the descriptor disagrees with that stored body.
        size: Some(7),
        blob: Some(polylogue_model::BlobHash::of(b"r\n")),
        ..Default::default()
    };
    attachments.extend([file.clone(), file]);
    let fixture = archive_of(vec![(
        "test:tool",
        vec![message_in(
            "test:tool",
            "test:result",
            Role::User,
            1_000,
            vec![
                Block::Text {
                    text: "files".into(),
                },
                tool,
            ],
        )],
    )]);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut opts = options();
    opts.fields.clear();
    let program = crate::query::compile("attachments", &opts).unwrap();
    let first = reader.query_page(&program, None).unwrap();
    assert!(first.more);
    let after = program
        .order
        .iter()
        .map(|key| first.rows[0][&key.column].clone())
        .collect::<Vec<_>>();
    let second = reader.query_page(&program, Some(&after)).unwrap();
    assert!(!second.more);
    for (idx, page) in [first, second].into_iter().enumerate() {
        assert_eq!(page.rows.len(), 1);
        let mut row = page.rows.into_iter().next().unwrap();
        present(&program, &mut row).unwrap();
        assert_eq!(row["message"], "test:result");
        assert_eq!(row["block"], 1);
        assert_eq!(row["position"], idx);
        assert_eq!(row["supplied_by"], "tool");
        assert_eq!(row["size"], 2);
        assert_eq!(row["availability"], "present");
    }
    assert_eq!(group_rows(&reader, "attachments | count")[0]["count"], 2);
    assert_eq!(
        group_rows(&reader, "messages where exists attachments(size = 2)")[0]["id"],
        "test:result"
    );
}
