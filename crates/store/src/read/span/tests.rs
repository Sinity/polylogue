use super::*;
use crate::StoreError;
use crate::fixture::writer::{WriterArchive, message};
use polylogue_model::{BlobHash, Block, Role};

fn reference(text: &str) -> Reference {
    Reference::parse(text).unwrap()
}

#[test]
fn split_response_alias_spans_bind_the_original_message_and_cite_its_text() {
    use crate::fixture::writer::message_in;
    use polylogue_model::{Alias, IdKind, MessageRow, Output, Session, SessionKind};

    let mut archive = WriterArchive::new();
    let message = message_in(
        "claude-code:keyed",
        "claude-code:first",
        Role::Assistant,
        1,
        vec![
            Block::Text {
                text: "first".into(),
            },
            Block::Text {
                text: "last".into(),
            },
        ],
    );
    let output = Output {
        sessions: vec![Session::new(message.session.clone(), SessionKind::Main)],
        aliases: vec![Alias {
            offset: 1,
            end: 2,
            name: polylogue_model::MessageId::parse("claude-code:late").unwrap(),
            target: Some(message.id.clone()),
        }],
        messages: vec![MessageRow {
            offset: 0,
            end: 2,
            id_kind: IdKind::Native,
            response: Some("response-a".into()),
            page_text: false,
            message,
            attributes: Default::default(),
        }],
        ..Default::default()
    };
    archive.write_output("keyed", "synthetic", "/synthetic/keyed", output, 2);
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let reader = pool.reader().unwrap();
    let conn = reader.conn().unwrap();
    for (alias, canonical, prefix) in [
        (
            "span:message:claude-code:late#b=7-11",
            "span:message:claude-code:first#b=7-11",
            "first\n\n",
        ),
        (
            "span:block:claude-code:late#1#b=0-4",
            "span:block:claude-code:first#1#b=0-4",
            "",
        ),
    ] {
        let alias = reference(alias);
        let canonical = reference(canonical);
        let source = reader.reading_item(&alias).unwrap().unwrap();
        let direct = reader.reading_item(&canonical).unwrap().unwrap();
        assert_eq!(source.reference, alias.to_string());
        assert_eq!(source.message.unwrap().to_string(), "claude-code:first");
        assert_eq!(source.source_session, direct.source_session);
        assert_eq!(source.block, Some(1));
        assert_eq!(direct.block, Some(1));
        assert_eq!(
            reader.reference_hash(&alias).unwrap(),
            Some(BlobHash::of(b"last"))
        );
        let quote = crate::reference::link_quote(conn, conn, &alias)
            .unwrap()
            .unwrap();
        assert_eq!(quote.exact, "last");
        assert_eq!(quote.prefix, prefix);
        assert!(quote.suffix.is_empty());
    }
    for (range, ordinal) in [("5-7", 0), ("6-8", 0), ("7-7", 0), ("7-8", 1)] {
        let span = reference(&format!("span:message:claude-code:late#b={range}"));
        assert_eq!(
            reader.reading_item(&span).unwrap().unwrap().block,
            Some(ordinal),
            "{range}"
        );
    }
    for missing in [
        "span:message:claude-code:missing#b=7-11",
        "span:block:claude-code:late#2#b=0-4",
    ] {
        let missing = reference(missing);
        assert!(reader.reading_item(&missing).unwrap().is_none());
        assert!(reader.reference_hash(&missing).unwrap().is_none());
        assert!(
            crate::reference::link_quote(conn, conn, &missing)
                .unwrap()
                .is_none()
        );
    }
}

#[test]
fn native_span_trace_opens_known_prefix_with_unavailable_suffix() {
    let mut archive = WriterArchive::new();
    let original = message(
        "prefix",
        "s",
        Role::Assistant,
        1,
        vec![
            Block::Text {
                text: "a💡e\u{301}".into(),
            },
            Block::Thinking {
                summary: None,
                text: None,
                signature: Some("unavailable".into()),
                redacted: true,
            },
            Block::Text {
                text: "text after the unavailable body".into(),
            },
        ],
    );
    archive.write("s", vec![original]);
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let reader = pool.reader().unwrap();
    for coordinate in ["b=1-5", "c=1-2", "u16=1-3"] {
        let span = reference(&format!("span:message:claude-code:s-prefix#{coordinate}"));
        let source = reader.reading_item(&span).unwrap().unwrap();
        assert_eq!(source.reference, span.to_string());
        assert_eq!(source.block, Some(0));
        assert_eq!(source.message.unwrap().to_string(), "claude-code:s-prefix");
    }
    assert!(matches!(
        reader.reference_hash(&reference("message:claude-code:s-prefix")),
        Err(StoreError::ReferenceUnavailable { .. })
    ));
    assert!(matches!(
        reader.reading_item(&reference("span:message:claude-code:s-prefix#c=0-20")),
        Err(StoreError::ReferenceUnavailable { .. })
    ));
    assert!(matches!(
        reader.reading_item(&reference("span:message:claude-code:s-prefix#b=1-2")),
        Err(StoreError::Refused(polylogue_model::Reason::BadSpan { .. }))
    ));
    assert!(matches!(
        reader.reading_item(&reference("span:message:claude-code:s-prefix#u16=1-2")),
        Err(StoreError::Refused(polylogue_model::Reason::BadSpan { .. }))
    ));
}
#[test]
fn source_cancellation_stops_before_unavailable_next_body() {
    let mut archive = WriterArchive::new();
    archive.write(
        "s",
        vec![message(
            "stop",
            "s",
            Role::User,
            1,
            vec![
                Block::Text {
                    text: "first".into(),
                },
                Block::Thinking {
                    summary: None,
                    text: None,
                    signature: None,
                    redacted: true,
                },
            ],
        )],
    );
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let reader = pool.reader().unwrap();
    let mut visits = 0;
    assert_eq!(
        reader
            .visit_reference_text(&reference("message:claude-code:s-stop"), |_| {
                visits += 1;
                Ok(ControlFlow::Break(()))
            })
            .unwrap(),
        Some(ControlFlow::Break(5))
    );
    assert_eq!(visits, 1);
}
#[test]
fn accessible_empty_absent_and_unavailable_text_remain_distinct() {
    let mut archive = WriterArchive::new();
    archive.write(
        "s",
        vec![
            message("empty", "s", Role::User, 1, vec![]),
            message(
                "unknown",
                "s",
                Role::User,
                2,
                vec![Block::Thinking {
                    summary: None,
                    text: None,
                    signature: None,
                    redacted: true,
                }],
            ),
        ],
    );
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let reader = pool.reader().unwrap();
    let empty = reader
        .reading_item(&reference("span:message:claude-code:s-empty#b=0-0"))
        .unwrap()
        .unwrap();
    assert_eq!(empty.block, None);
    assert_eq!(empty.message.unwrap().to_string(), "claude-code:s-empty");
    assert_eq!(
        reader
            .reference_hash(&reference("span:message:claude-code:s-empty#b=0-0"))
            .unwrap(),
        Some(BlobHash::of(b""))
    );
    assert!(
        reader
            .reading_item(&reference("span:message:claude-code:missing#b=0-0"))
            .unwrap()
            .is_none()
    );
    assert!(matches!(
        reader.reading_item(&reference("span:message:claude-code:s-unknown#b=0-0")),
        Err(StoreError::ReferenceUnavailable { .. })
    ));
}

#[test]
fn native_span_trace_preserves_sparse_ordinals_without_bridging_unknown_blocks() {
    use polylogue_model::{MessageRow, Output, Session, SessionKind, bundle::ShownBlocks};
    let mut archive = WriterArchive::new();
    let original = message(
        "sparse",
        "s",
        Role::User,
        1,
        vec![
            Block::Text {
                text: "prefix".into(),
            },
            Block::Text {
                text: "missing".into(),
            },
            Block::Text {
                text: "tail".into(),
            },
        ],
    );
    let mut selected = original.clone();
    selected.blocks = vec![original.blocks[0].clone(), original.blocks[2].clone()];
    let mut output = Output {
        sessions: vec![Session::new(original.session.clone(), SessionKind::Main)],
        messages: vec![MessageRow {
            response: None,
            page_text: false,
            id_kind: polylogue_model::IdKind::Native,
            offset: 0,
            end: 1,
            message: selected,
            attributes: Default::default(),
        }],
        ..Default::default()
    };
    output.messages[0].attributes.block_selection = Some(ShownBlocks {
        source_version: original.content_hash().unwrap(),
        block_count: 3,
        block_ordinals: vec![0, 2],
    });
    archive.write_output("sparse", "synthetic", "/synthetic/sparse", output, 1);
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let reader = pool.reader().unwrap();
    let source = reader
        .reading_item(&reference("span:message:claude-code:s-sparse#b=0-6"))
        .unwrap()
        .unwrap();
    assert_eq!(source.block, Some(0));
    assert_eq!(source.message.unwrap().to_string(), "claude-code:s-sparse");
    assert!(matches!(
        reader.reading_item(&reference("span:message:claude-code:s-sparse#b=6-8")),
        Err(StoreError::ReferenceUnavailable { .. })
    ));
    assert!(
        reader
            .reference_hash(&reference("message:claude-code:s-sparse"))
            .is_err()
    );
    let tail = reader
        .reading_item(&reference("span:block:claude-code:s-sparse#2#b=0-4"))
        .unwrap()
        .unwrap();
    assert_eq!(tail.block, Some(2));
    assert_eq!(tail.message.unwrap().to_string(), "claude-code:s-sparse");
    assert_eq!(
        reader.reference_hash(&reference(&tail.reference)).unwrap(),
        Some(BlobHash::of(b"tail"))
    );
    assert!(matches!(
        reader.reading_item(&reference("span:block:claude-code:s-sparse#1#b=0-1")),
        Err(StoreError::ReferenceUnavailable { .. })
    ));
}

#[test]
fn native_tool_span_trace_opens_the_paired_result_block() {
    use crate::fixture::writer::call;
    let mut archive = WriterArchive::new();
    let mut messages = call(
        "s",
        1,
        1,
        "synthetic",
        None,
        serde_json::json!({}),
        Ok("a💡z"),
    );
    messages[1].blocks.insert(
        0,
        Block::Text {
            text: "separate body".into(),
        },
    );
    let result = messages[1].id.clone();
    archive.write("s", messages);
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let requested = reference("span:tool:claude-code:s#t1#u16=1-3");
    {
        let reader = pool.reader().unwrap();
        let source = reader.reading_item(&requested).unwrap().unwrap();
        assert_eq!(source.reference, requested.to_string());
        assert_eq!(source.message, Some(result));
        assert_eq!(source.block, Some(1));
        let mut reference_text = String::new();
        assert_eq!(
            reader
                .visit_reference_text(&requested, |piece| {
                    reference_text.push_str(piece);
                    Ok(ControlFlow::Continue(()))
                })
                .unwrap(),
            Some(ControlFlow::Continue(4))
        );
        assert_eq!(reference_text, "💡");
    }

    let conn =
        crate::archive::open_write(&archive.archive.index_db(), crate::archive::cache::SETUP)
            .unwrap();
    conn.execute(
        "UPDATE tool_call SET result_message_id=NULL, result_position=NULL WHERE call_id='t1'",
        [],
    )
    .unwrap();
    let reader = pool.reader().unwrap();
    assert!(matches!(
        reader.reading_item(&requested),
        Err(StoreError::ReferenceUnavailable { .. })
    ));
    assert!(matches!(
        reader.visit_reference_text(&requested, |_| Ok(ControlFlow::Continue(()))),
        Err(StoreError::ReferenceUnavailable { .. })
    ));
}

#[test]
fn tool_span_refuses_ambiguous_or_unavailable_output() {
    use crate::fixture::writer::call;

    let mut archive = WriterArchive::new();
    let mut messages = call(
        "s",
        1,
        1,
        "synthetic",
        None,
        serde_json::json!({}),
        Ok("ignored"),
    );
    let Block::ToolResult { output, .. } = &mut messages[1].blocks[0] else {
        panic!("result fixture");
    };
    *output = None;
    messages.extend(call(
        "s",
        2,
        3,
        "synthetic",
        None,
        serde_json::json!({}),
        Ok("first"),
    ));
    messages.extend(call(
        "s",
        3,
        5,
        "synthetic",
        None,
        serde_json::json!({}),
        Ok("second"),
    ));
    archive.write("s", messages);
    let conn =
        crate::archive::open_write(&archive.archive.index_db(), crate::archive::cache::SETUP)
            .unwrap();
    conn.execute("UPDATE tool_call SET call_id='t2' WHERE call_id='t3'", [])
        .unwrap();
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let reader = pool.reader().unwrap();
    let missing = reference("span:tool:claude-code:s#missing#b=0-0");
    assert!(reader.reading_item(&missing).unwrap().is_none());
    let without_text = reference("span:tool:claude-code:s#t1#b=0-0");
    assert!(matches!(
        reader.reading_item(&without_text),
        Err(StoreError::ReferenceUnavailable { .. })
    ));
    let ambiguous = reference("span:tool:claude-code:s#t2#b=0-0");
    assert!(matches!(
        reader.reading_item(&ambiguous),
        Err(StoreError::Ambiguous { reference, candidates })
            if reference == "tool:claude-code:s#t2"
                && candidates == ["message:claude-code:s-c2", "message:claude-code:s-c3"]
    ));
}
