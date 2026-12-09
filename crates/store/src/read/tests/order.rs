use super::*;
use crate::fixture::writer::{WriterArchive, message_in};
use std::ops::ControlFlow;

#[test]
fn tied_source_positions_use_ids_in_physical_logical_and_prompt_reads() {
    // A parser's declared reading order places the two tied messages at one
    // place: equal order, input and record position.
    let mut fixture = WriterArchive::new();
    let id = "claude-code:ties";
    let messages: Vec<polylogue_model::MessageRow> = [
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
        attributes: Default::default(),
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
            messages: messages
                .into_iter()
                .zip([7, 7, 0])
                .map(|(mut row, order)| {
                    row.attributes.order = Some(order);
                    row
                })
                .collect(),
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
