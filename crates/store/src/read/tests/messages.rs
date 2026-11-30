use super::*;
use crate::fixture::writer::{WriterArchive, link, message_in, result_block, shell_block};
use polylogue_model::{Block, LinkKind, Role, ToolOutcome};
use std::ops::ControlFlow;

/// The message `id` (full ID) of `session` (its name) saying `text`.
fn said(session: &str, id: &str, role: Role, text: &str) -> polylogue_model::Message {
    message_in(
        &format!("claude-code:{session}"),
        id,
        role,
        0,
        vec![Block::Text { text: text.into() }],
    )
}

#[test]
fn breaking_message_visit_does_not_decode_later_bodies() {
    let mut fixture = WriterArchive::new();
    fixture.write(
        "bounded",
        vec![
            said("bounded", "claude-code:first", Role::User, "first"),
            said("bounded", "claude-code:later", Role::User, "later"),
        ],
    );
    let later = fixture.rows("SELECT pk FROM message WHERE id='claude-code:later'")[0]["pk"]
        .as_i64()
        .unwrap();
    let conn =
        crate::archive::open_write(&fixture.archive.index_db(), crate::archive::cache::SETUP)
            .unwrap();
    crate::content::poison_bodies(&conn, "block", "message_pk=?1", [later]).unwrap();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let id = SessionId::parse("claude-code:bounded").unwrap();
    let mut visited = 0;
    reader
        .visit_messages(&id, false, |message| {
            visited += 1;
            assert_eq!(message.id.to_string(), "claude-code:first");
            ControlFlow::Break(())
        })
        .unwrap();
    assert_eq!(visited, 1);
    assert!(
        reader.messages(&id, false).is_err(),
        "the reference case must decode the corrupt later record"
    );
}

#[test]
fn message_visits_include_the_same_logical_history() {
    let mut fixture = WriterArchive::new();
    fixture.write(
        "parent",
        vec![said("parent", "claude-code:p1", Role::User, "inherited")],
    );
    let mut fork = link(LinkKind::Fork, "claude-code:parent", "claude-code:child");
    fork.branch_point = Some(MessageId::parse("claude-code:p1").unwrap());
    fixture.links.push(fork);
    fixture.write(
        "child",
        vec![said("child", "claude-code:c1", Role::User, "own")],
    );
    let pool = fixture.reads().unwrap();
    let id = SessionId::parse("claude-code:child").unwrap();
    let reader = pool.reader().unwrap();
    let mut messages = Vec::new();
    reader
        .visit_messages(&id, true, |m| {
            messages.push(m.text());
            ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!(messages, ["inherited", "own"]);
    drop(reader);
    fixture.write(
        "parent",
        vec![said(
            "parent",
            "claude-code:p2",
            Role::Assistant,
            "new inherited",
        )],
    );
    // A parent's message after the branch point is not inherited.
    let reader = pool.reader().unwrap();
    let mut messages = Vec::new();
    reader
        .visit_messages(&id, true, |m| {
            messages.push(m.text());
            ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!(messages, ["inherited", "own"]);
}

#[test]
fn visible_tool_outcomes_use_original_source_block_indices() {
    let mut fixture = WriterArchive::new();
    let session = "claude-code:outcome";
    let call = message_in(
        session,
        "claude-code:outcome-0",
        Role::Assistant,
        0,
        vec![
            Block::Text {
                text: "before tool".into(),
            },
            shell_block("t1", "synthetic-check"),
        ],
    );
    let result = message_in(
        session,
        "claude-code:outcome-1",
        Role::User,
        1,
        vec![result_block(
            "t1",
            ToolOutcome::Error {
                reason: Some(polylogue_model::ErrorReason::ExitCode(1)),
            },
            "synthetic failure",
        )],
    );
    fixture.events.push(polylogue_model::Event {
        session: Some(SessionId::parse(session).unwrap()),
        kind: "compaction".into(),
        at: None,
        at_quality: polylogue_model::TimeQuality::Unknown,
        at_precision: None,
        at_until: None,
        after: Some(MessageId::parse("claude-code:outcome-0").unwrap()),
        range: None,
        // A compaction's data is its boundary, here with nothing recorded.
        data: serde_json::to_value(polylogue_model::CompactionBoundary::default()).unwrap(),
    });
    fixture.write("outcome", vec![call, result]);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let id = MessageId::parse("claude-code:outcome-0").unwrap();
    assert_eq!(
        reader.tool_outcomes(&id).unwrap(),
        vec![(1, polylogue_model::CallOutcome::Error)]
    );
    // The compaction event is one of the session's transcript lines, after
    // the message it follows.
    let items = reader
        .item_index(&SessionId::parse("claude-code:outcome").unwrap())
        .unwrap()
        .unwrap();
    let events: Vec<_> = items
        .entries
        .iter()
        .filter_map(|entry| entry.event_kind.as_deref())
        .collect();
    assert_eq!(events, ["compaction"]);
    let at = items
        .entries
        .iter()
        .position(|entry| entry.event_kind.is_some())
        .unwrap();
    assert!(at > 0, "the event follows the message entry, not before it");
}
