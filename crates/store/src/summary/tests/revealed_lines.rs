use super::*;
use crate::summary::{Output, SessionWrite, Token, Write};
use crate::writer::{InputKey, ParsePart, Replacement};
use rusqlite::{Connection, params};

fn duplicate_write(
    conn: &Connection,
    session: i64,
    message: i64,
    duplicate: Option<&str>,
) -> Write {
    let token = Token::read(conn, session).unwrap().unwrap().0;
    Write {
        sessions: vec![SessionWrite {
            pk: session,
            token,
            computed: Vec::new(),
            output: Output {
                duplicates: vec![(message, duplicate.map(str::to_owned))],
                ..Output::default()
            },
            restart: None,
            folded: None,
        }],
        finish: false,
        claims: Vec::new(),
    }
}

fn hidden() -> (WriterArchive, Connection, i64, i64) {
    let mut world = WriterArchive::new();
    world.write(
        "session",
        prose("session", 1, 1000, "retained original content"),
    );
    let conn = crate::archive::open_write(&world.archive.index_db(), crate::archive::cache::SETUP)
        .unwrap();
    let (message, session) = conn
        .query_row("SELECT pk,session_pk FROM message", [], |row| {
            Ok((row.get::<_, i64>(0)?, row.get::<_, i64>(1)?))
        })
        .unwrap();
    crate::summary::mark(&conn, session, &crate::summary::Key::start(), None).unwrap();
    let hide = duplicate_write(&conn, session, message, Some("synthetic-repeat"));
    assert_eq!(
        crate::summary::apply(&conn, &hide, &super::super::builtin_versions())
            .unwrap()
            .accepted,
        vec![true]
    );
    (world, conn, session, message)
}

/// A message the unordered step reveals is written into the lines of the same
/// round from its blocks: the summary worker reads it, not the writer.
#[test]
fn a_revealed_message_gets_its_lines_from_its_blocks() {
    let (world, conn, session, _) = hidden();
    assert!(world.writer.summarize().unwrap() > 0);
    let expected = crate::summary::lines::computed_entries(&conn, session).unwrap();
    let actual = crate::items::stored_entries(&conn, session, 0).unwrap();
    assert_eq!(actual, expected);
    assert_eq!(actual[1].body_bytes, 25);
}

#[test]
fn adjacent_messages_read_each_shared_content_group_once() {
    use rusqlite::trace::{TraceEvent, TraceEventCodes};
    use std::cell::Cell;

    thread_local! {
        static GROUP_LOADS: Cell<u32> = const { Cell::new(0) };
    }

    let mut world = WriterArchive::new();
    let mut messages = prose("session", 1, 1_000, "first message");
    messages.extend(prose("session", 2, 2_000, "one more message"));
    let pause = world.writer.sender().pause_summary_for_test();
    world.write_underived("session", messages);
    pause.wait().unwrap();

    let conn = crate::archive::open_write(&world.archive.index_db(), crate::archive::cache::SETUP)
        .unwrap();
    let (session, messages): (i64, i64) = conn
        .query_row(
            "SELECT min(session_pk), count(DISTINCT message_pk) FROM block",
            [],
            |r| <(_, _)>::try_from(r),
        )
        .unwrap();
    let groups = conn
        .query_row(
            "SELECT count(*) FROM (
            SELECT content_group FROM block
            UNION SELECT t.group_id FROM block b JOIN text t ON t.id=b.text_id
        )",
            [],
            |r| r.get::<_, u32>(0),
        )
        .unwrap();
    assert_eq!((messages, groups), (2, 2));
    let expected = crate::summary::lines::computed_entries(&conn, session).unwrap();

    GROUP_LOADS.set(0);
    conn.trace_v2(
        TraceEventCodes::SQLITE_TRACE_STMT,
        Some(|event| {
            if let TraceEvent::Stmt(statement, _) = event
                && statement.sql()
                    == "SELECT pl_group_body(body,at,length) FROM content_group WHERE id=?1"
            {
                GROUP_LOADS.set(GROUP_LOADS.get() + 1);
            }
        }),
    );
    let lines =
        crate::summary::lines::compute(&conn, session, &super::super::Key::start()).unwrap();
    assert_eq!(GROUP_LOADS.get(), groups);
    crate::summary::lines::apply(&conn, session, &lines).unwrap();
    let actual = crate::items::stored_entries(&conn, session, 0).unwrap();
    assert_eq!(actual, expected);
    pause.release();
}

#[test]
fn restart_between_waves_keeps_the_earliest_changed_message_due() {
    use crate::summary::{Key, Pass};
    use std::cell::Cell;

    let mut world = WriterArchive::new();
    let mut messages = prose("session", 1, 1_000, "earlier prompt");
    messages.extend(prose("session", 2, 2_000, "later prompt"));
    world.write("session", messages);
    let conn = crate::archive::open_write(&world.archive.index_db(), crate::archive::cache::SETUP)
        .unwrap();
    let (message, session, order, id): (i64, i64, Vec<u8>, String) = conn
        .query_row(
            "SELECT pk,session_pk,session_order,id FROM message ORDER BY session_order LIMIT 1",
            [],
            |r| <(_, _, _, _)>::try_from(r),
        )
        .unwrap();
    let message_count = || one(&world, "SELECT message_count FROM session");
    let expected_count = message_count();
    let expected_lines = crate::items::stored_entries(&conn, session, 0).unwrap();

    let first = Key::message(&order, &id);
    crate::summary::mark(&conn, session, &first, None).unwrap();
    let hide = duplicate_write(&conn, session, message, Some("synthetic-repeat"));
    crate::summary::apply(&conn, &hide, &super::super::builtin_versions()).unwrap();
    world.writer.summarize().unwrap();
    assert_ne!(message_count(), expected_count);
    assert_ne!(
        crate::items::stored_entries(&conn, session, 0).unwrap(),
        expected_lines
    );

    crate::summary::mark(&conn, session, &Key::past_every_row(), None).unwrap();
    crate::summary::invalidate_marks(&conn, session, true, false).unwrap();
    let committed = Cell::new(false);
    let pass = Pass::for_archive(&world.archive);
    let result = pass.run(
        &conn,
        &mut |write| {
            assert!(!write.finish);
            let applied = crate::summary::apply(&conn, &write, &super::super::builtin_versions())?;
            assert_eq!(applied.accepted, [true]);
            committed.set(true);
            Ok(applied)
        },
        &|| committed.get(),
        true,
        &mut || Ok(()),
    );
    assert!(matches!(result, Err(crate::StoreError::WriterGone)));
    assert_eq!(Token::read(&conn, session).unwrap().unwrap().1.from, first);
    drop(conn);

    world.restart();
    world.writer.summarize().unwrap();
    let conn = crate::archive::open_read(&world.archive.index_db()).unwrap();
    assert_eq!(
        one(&world, "SELECT message_count FROM session"),
        expected_count
    );
    assert_eq!(
        crate::items::stored_entries(&conn, session, 0).unwrap(),
        expected_lines
    );
}

#[test]
fn stale_reveal_cannot_restore_an_old_version_or_retracted_message() {
    for retract in [false, true] {
        let (mut world, conn, session, message) = hidden();
        let reveal = duplicate_write(&conn, session, message, None);
        if retract {
            let mut replacement = Replacement::new().unwrap();
            replacement
                .push(&mut ParsePart::new(
                    polylogue_model::Output::default(),
                    polylogue_model::RecordCounts::default(),
                    0..world.offset(),
                    true,
                ))
                .unwrap();
            world
                .writer
                .replace_chain(
                    InputKey {
                        id: "input-session".into(),
                        format: "claude-code".into(),
                        route: polylogue_model::Route::Live,
                    },
                    1,
                    world.offset(),
                    replacement,
                )
                .unwrap();
            world.writer.summarize().unwrap();
            assert_eq!(
                conn.query_row("SELECT count(*) FROM message", [], |row| row
                    .get::<_, i64>(0))
                    .unwrap(),
                0,
                "the replacement must retract the message before the stale reveal arrives"
            );
        } else {
            world.write_snapshot(
                "session",
                prose("session", 1, 2000, "newer selected content"),
            );
        }
        let before: Vec<Vec<u8>> = conn
            .prepare("SELECT body FROM transcript_line ORDER BY position")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        assert_eq!(
            crate::summary::apply(&conn, &reveal, &super::super::builtin_versions())
                .unwrap()
                .accepted,
            vec![false]
        );
        let after: Vec<Vec<u8>> = conn
            .prepare("SELECT body FROM transcript_line ORDER BY position")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        assert_eq!(after, before);
        if retract {
            assert_eq!(
                conn.query_row(
                    "SELECT count(*) FROM message WHERE pk=?1",
                    [message],
                    |row| row.get::<_, i64>(0)
                )
                .unwrap(),
                0
            );
        } else {
            let selected = crate::summary::lines::computed_entries(&conn, session).unwrap();
            assert_eq!(selected[1].body_bytes, 22);
            let hidden: bool = conn
                .query_row(
                    "SELECT EXISTS(SELECT 1 FROM message WHERE pk=?1 AND duplicate_of IS NOT NULL)",
                    params![message],
                    |row| row.get(0),
                )
                .unwrap();
            assert!(!hidden);
        }
    }
}
