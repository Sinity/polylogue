use super::*;
use crate::fixture::writer::{WriterArchive, message_in};
use std::ops::ControlFlow;

#[test]
fn recent_transcript_preparation_is_used_by_another_reader() {
    use rusqlite::trace::{TraceEvent, TraceEventCodes};
    use std::cell::Cell;
    use std::time::Duration;

    thread_local! { static GROUP_READS: Cell<usize> = const { Cell::new(0) }; }
    let mut fixture = WriterArchive::new();
    let session = SessionId::parse("claude-code:recent").unwrap();
    let message = message_in(
        "claude-code:recent",
        "claude-code:prompt",
        polylogue_model::Role::User,
        1000,
        vec![polylogue_model::Block::Text {
            text: "Recent text".into(),
        }],
    );
    fixture.write_output(
        "input-recent",
        "claude-code",
        "/p/recent",
        polylogue_model::Output {
            sessions: vec![polylogue_model::Session::new(
                session.clone(),
                polylogue_model::SessionKind::Main,
            )],
            messages: vec![polylogue_model::MessageRow {
                response: None,
                page_text: false,
                id_kind: polylogue_model::IdKind::Native,
                offset: 0,
                end: 1,
                message,
            }],
            ..Default::default()
        },
        1,
    );
    let reads = fixture.reads().unwrap();
    let read = |reader: &Reader<'_>| {
        GROUP_READS.set(0);
        reader.conn().unwrap().trace_v2(
            TraceEventCodes::SQLITE_TRACE_STMT,
            Some(|event| {
                if let TraceEvent::Stmt(statement, _) = event
                    && statement.sql()
                        == "SELECT pl_group_body(body,at,length) FROM content_group WHERE id=?1"
                {
                    GROUP_READS.set(GROUP_READS.get() + 1);
                }
            }),
        );
        let messages = reader.messages(&session, false).unwrap();
        reader
            .conn()
            .unwrap()
            .trace_v2(TraceEventCodes::empty(), None);
        (messages, GROUP_READS.get())
    };
    let first = reads.reader().unwrap();
    let (cold, loads) = read(&first);
    assert_eq!(cold.len(), 1);
    assert!(loads > 0);
    let limit = crate::read::limit::ReadLimit::new(Duration::from_secs(2), Default::default());
    reads.prepare_recent_content(0, &limit, || true).unwrap();
    let (warm, loads) = read(&reads.reader().unwrap());
    assert_eq!(warm, cold);
    assert_eq!(loads, 0);
}

#[test]
fn tied_source_positions_use_ids_in_physical_logical_and_prompt_reads() {
    // A parser's declared reading order places the two tied messages at one
    // place: equal order, input and record position.
    let mut fixture = WriterArchive::new();
    let id = "claude-code:ties";
    let messages = [
        "claude-code:z-tied",
        "claude-code:a-tied",
        "claude-code:zz-earlier",
    ]
    .into_iter()
    .enumerate()
    .map(|(i, message)| polylogue_model::MessageRow {
        response: None,
        page_text: false,
        id_kind: polylogue_model::IdKind::Native,
        offset: i as u64,
        end: i as u64 + 1,
        message: message_in(
            id,
            message,
            polylogue_model::Role::User,
            0,
            vec![polylogue_model::Block::Text {
                text: message.into(),
            }],
        ),
    })
    .collect();
    fixture.write_output(
        "input-ties",
        "claude-code",
        "/p/ties",
        polylogue_model::Output {
            sessions: vec![polylogue_model::Session::new(
                SessionId::parse(id).unwrap(),
                polylogue_model::SessionKind::Main,
            )],
            messages,
            message_order: [(0, 7), (1, 7), (2, 0)].into_iter().collect(),
            ..Default::default()
        },
        3,
    );
    let session = fixture.session_pk(id);
    let conn =
        crate::archive::open_write(&fixture.archive.index_db(), crate::archive::cache::SETUP)
            .unwrap();
    let expected = [
        "claude-code:zz-earlier",
        "claude-code:a-tied",
        "claude-code:z-tied",
    ];
    let pool = fixture.reads().unwrap();
    let id = SessionId::parse("claude-code:ties").unwrap();
    for changed_plan in [false, true] {
        if changed_plan {
            // Reverse tied native IDs in the read index. Row identities,
            // bodies and source positions remain unchanged.
            conn.execute_batch("DROP INDEX message_session; CREATE INDEX message_session ON message(session_pk,session_order,id DESC)").unwrap();
        }
        let r = pool.reader().unwrap();
        for with_parents in [false, true] {
            let selected = r.select_messages(&id, with_parents).unwrap();
            let mut visited = Vec::new();
            selected
                .visit(Default::default(), |message| {
                    visited.push(message.id.to_string());
                    ControlFlow::Continue(())
                })
                .unwrap();
            assert_eq!(
                visited, expected,
                "with_parents={with_parents}, changed_plan={changed_plan}"
            );
            let mut key_ids = Vec::new();
            for pk in selected.keys().unwrap() {
                key_ids.push(
                    r.query(
                        "SELECT id FROM message WHERE pk=?1",
                        &[crate::read::SqlValue::Int(pk.0)],
                    )
                    .unwrap()[0]["id"]
                        .as_str()
                        .unwrap()
                        .to_owned(),
                );
            }
            assert_eq!(key_ids, visited);
        }
        assert_eq!(
            r.prompts("claude-code:ties")
                .unwrap()
                .iter()
                .map(|prompt| prompt.message_id.as_str())
                .collect::<Vec<_>>(),
            expected
        );
        let mut blocks = Vec::new();
        crate::ordered_blocks::visit_text(r.conn().unwrap(), session, |block| {
            blocks.push(block.text().unwrap().to_owned());
            Ok(ControlFlow::Continue(()))
        })
        .unwrap();
        assert_eq!(blocks, expected);
    }
}
