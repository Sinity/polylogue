use super::*;
use crate::fixture::writer::{WriterArchive, message_in};
use polylogue_model::{Block, MessageRow, Output, Role, Session, SessionId, SessionKind};

/// Message `n` of `session`: a prompt, or a reply with a text and a tool
/// call, so a session's lines mix headers and later lines.
fn message_row(session: &str, n: usize) -> MessageRow {
    let (role, blocks) = if n.is_multiple_of(2) {
        (
            Role::User,
            vec![Block::Text {
                text: format!("Question {n}"),
            }],
        )
    } else {
        (
            Role::Assistant,
            vec![
                Block::Text {
                    text: format!("Answer {n}"),
                },
                Block::ToolCall {
                    call_id: Some(format!("call-{n}")),
                    tool: Some("Read".into()),
                    action: Default::default(),
                    input: serde_json::json!({"file_path": format!("/home/op/{n}.txt")}),
                    written_text: None,
                    command: None,
                    path: Some(format!("/home/op/{n}.txt")),
                    run_by_script: false,
                },
            ],
        )
    };
    MessageRow {
        response: None,
        page_text: false,
        id_kind: polylogue_model::IdKind::Native,
        offset: 0,
        end: 1,
        message: message_in(
            session,
            &format!("{session}-m{n}"),
            role,
            1_000 + n as i64,
            blocks,
        ),
        attributes: Default::default(),
    }
}

/// Writes `messages` more messages of `session`, from message `from`.
fn write_messages(fixture: &mut WriterArchive, session: &str, from: usize, messages: usize) {
    fixture.write_output(
        &format!("input-{session}"),
        "claude-code",
        &format!("/p/{session}"),
        Output {
            sessions: vec![Session::new(
                SessionId::parse(session).unwrap(),
                SessionKind::Main,
            )],
            messages: (from..from + messages)
                .map(|n| message_row(session, n))
                .collect(),
            ..Default::default()
        },
        1,
    );
}

fn archive_with(messages: usize) -> (WriterArchive, SessionId) {
    let mut fixture = WriterArchive::new();
    write_messages(&mut fixture, "claude-code:resident", 0, messages);
    (fixture, SessionId::parse("claude-code:resident").unwrap())
}

#[test]
fn only_demanded_groups_are_used_by_another_reader() {
    use rusqlite::trace::{TraceEvent, TraceEventCodes};
    use std::cell::Cell;

    thread_local! { static GROUP_READS: Cell<usize> = const { Cell::new(0) }; }
    let (fixture, session) = archive_with(1);
    let reads = fixture.reads().unwrap();
    let read =
        |reader: &mut Reader<'_>| {
            GROUP_READS.set(0);
            reader.conn_mut().unwrap().trace_v2(
            TraceEventCodes::SQLITE_TRACE_STMT,
            Some(|event: TraceEvent<'_>| {
                if let TraceEvent::Stmt(statement, _) = event
                    && statement.sql()
                        == "SELECT pl_group_body(body,at,length) FROM content_group WHERE id=?1"
                {
                    GROUP_READS.set(GROUP_READS.get() + 1);
                }
            }),
        ).unwrap();
            let messages = reader.messages(&session, false).unwrap();
            reader
                .conn_mut()
                .unwrap()
                .trace_v2(TraceEventCodes::empty(), None::<fn(TraceEvent<'_>)>)
                .unwrap();
            (messages, GROUP_READS.get())
        };
    let view = reads
        .reader()
        .unwrap()
        .set_resident_budget(64 << 20)
        .unwrap();
    assert_eq!(view.summary().unwrap().groups, 0);
    let (cold, loads) = read(&mut reads.reader().unwrap());
    assert_eq!(cold.len(), 1);
    assert!(loads > 0);
    let (warm, loads) = read(&mut reads.reader().unwrap());
    assert_eq!(warm, cold);
    assert_eq!(loads, 0);
    reads.reader().unwrap().set_resident_budget(0).unwrap();
    assert_eq!(view.summary().unwrap().group_bytes, 0);
    let (uncached, loads) = read(&mut reads.reader().unwrap());
    assert_eq!(uncached, cold);
    assert!(loads > 0);
}
