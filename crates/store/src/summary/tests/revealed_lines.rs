use super::*;
use polylogue_model::{IdKind, LinkKind, MessageId, MessageRow, Output};

/// Two independent observations of one turn, with a branch anchored to
/// the capture. The other observation wins until its source is withdrawn.
fn hidden_branch() -> WriterArchive {
    let mut world = WriterArchive::new();
    let prompt = "retained original content";
    world.write_output(
        "capture",
        "browser-capture",
        "/p/capture",
        Output {
            sessions: vec![Session::new(sid("parent"), SessionKind::Main)],
            messages: vec![MessageRow {
                response: None,
                page_text: false,
                id_kind: IdKind::Native,
                offset: 0,
                end: 1,
                message: prose("parent", 0, 1_000, prompt).remove(0),
                attributes: Default::default(),
            }],
            ..Output::default()
        },
        1,
    );
    world.write("parent", prose("parent", 1, 2_000, prompt));
    let mut fork = link(LinkKind::Fork, "claude-code:parent", "claude-code:child");
    fork.branch_point = Some(MessageId::parse("claude-code:parent-p0").unwrap());
    world.links.push(fork);
    world.write("child", prose("child", 0, 3_000, "after the fork"));
    assert_eq!(
        one(
            &world,
            "SELECT duplicate_of FROM message WHERE id='claude-code:parent-p0'"
        ),
        json!({"duplicate_of":"claude-code:parent-p1"})
    );
    world
}

#[test]
fn a_revealed_branch_is_inherited_before_the_summary_runs() {
    let mut world = hidden_branch();
    let pool = world.reads().unwrap();
    let old = pool.reader().unwrap();
    let hidden = old.item_index(&sid("parent")).unwrap().unwrap();
    let pause = world.writer.sender().pause_summary_for_test();
    let bodies_before = crate::summary::lines::counted::now()[2];
    world.reparse_output("input-parent", Output::default(), false);
    pause.wait().unwrap();
    assert_eq!(
        crate::summary::lines::counted::now()[2] - bodies_before,
        0,
        "the withdrawal already recomposed the surviving statement"
    );
    let reader = pool.reader().unwrap();
    let (parts, parents, _) = reader.parent_parts(&sid("child")).unwrap();
    assert!(parents.issues.is_empty(), "{:?}", parents.issues);
    assert_eq!(parts.len(), 1);
    assert_eq!(parts[0].session, sid("parent"));
    assert_eq!((parts[0].start, parts[0].end), (0, 2));
    let shown = reader.item_index(&sid("parent")).unwrap().unwrap();
    assert!(shown.rewrite_version > hidden.rewrite_version);
    assert_eq!(
        shown.entries[0].key,
        polylogue_model::read::EntryKey::header(
            &MessageId::parse("claude-code:parent-p0").unwrap()
        )
    );
    assert_eq!(shown.entries[1].body_bytes, Some(25));
    assert_eq!(
        shown.entries,
        crate::summary::lines::computed_entries(reader.conn().unwrap(), shown.session_pk).unwrap()
    );
    assert_eq!(
        crate::summary::lines::counted::now()[2] - bodies_before,
        1,
        "the independent reconstruction must actually read the surviving body"
    );
    assert_eq!(old.item_index(&sid("parent")).unwrap().unwrap(), hidden);
    pause.release();
    drop(reader);
    drop(old);
    drop(pool);
    world.restart();
    world.writer.summarize().unwrap();
    assert_eq!(
        world
            .reads()
            .unwrap()
            .reader()
            .unwrap()
            .item_index(&sid("parent"))
            .unwrap()
            .unwrap(),
        shown
    );
    assert_eq!(
        one(
            &world,
            "SELECT message_count FROM session WHERE id='claude-code:parent'"
        ),
        json!({"message_count":1})
    );
}

#[test]
fn a_late_parent_in_another_session_moves_the_active_path_and_due_key() {
    let mut world = WriterArchive::new();
    let mut messages = prose("s", 0, 1_000, "root");
    let mut leaf = prose("s", 1, 3_000, "leaf").remove(0);
    leaf.parent = Some(MessageId::parse("claude-code:bridge-p0").unwrap());
    messages.push(leaf);
    world.events.push(event(
        "claude-code:s",
        "active_leaf",
        4_000,
        Some("claude-code:s-p1"),
    ));
    world.write("s", messages);
    let pool = world.reads().unwrap();
    let before = pool
        .reader()
        .unwrap()
        .item_index(&sid("s"))
        .unwrap()
        .unwrap();
    assert_eq!(before.entries[0].active_path, Some(false));

    let pause = world.writer.sender().pause_summary_for_test();
    let mut bridge = prose("bridge", 0, 2_000, "middle");
    bridge[0].parent = Some(MessageId::parse("claude-code:s-p0").unwrap());
    world.write_underived("bridge", bridge);
    pause.wait().unwrap();
    let reader = pool.reader().unwrap();
    let after = reader.item_index(&sid("s")).unwrap().unwrap();
    assert_eq!(after.entries[0].active_path, None);
    assert!(after.rewrite_version > before.rewrite_version);
    let conn = reader.conn().unwrap();
    assert_eq!(
        crate::summary::lines::computed_entries(conn, after.session_pk).unwrap(),
        after.entries
    );
    let order: Vec<u8> = conn
        .query_row(
            "SELECT session_order FROM message WHERE id='claude-code:s-p0'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    let (_, pending) = crate::summary::Token::read(conn, after.session_pk)
        .unwrap()
        .unwrap();
    assert_eq!(
        pending.from,
        crate::summary::Key::message(&order, "claude-code:s-p0")
    );
    pause.release();
    drop(reader);
    world.writer.summarize().unwrap();
    assert_eq!(
        one(
            &world,
            "SELECT message_count FROM session WHERE id='claude-code:s'"
        ),
        json!({"message_count":2})
    );

    world.reparse_output("input-bridge", Output::default(), false);
    let withdrawn = pool
        .reader()
        .unwrap()
        .item_index(&sid("s"))
        .unwrap()
        .unwrap();
    assert_eq!(withdrawn.entries, before.entries);
    assert!(withdrawn.rewrite_version > after.rewrite_version);
}

#[test]
fn withdrawing_the_last_message_clears_lines_and_counters_together() {
    let mut world = WriterArchive::new();
    let session = Session::new(sid("s"), SessionKind::Main);
    world.write("s", prose("s", 0, 1_000, "original"));
    let pool = world.reads().unwrap();
    let before = pool
        .reader()
        .unwrap()
        .item_index(&sid("s"))
        .unwrap()
        .unwrap();
    let pause = world.writer.sender().pause_summary_for_test();
    world.reparse_session_underived("input-s", session.clone(), Vec::new());
    pause.wait().unwrap();
    let empty = pool.reader().unwrap();
    assert!(
        empty
            .item_index(&sid("s"))
            .unwrap()
            .unwrap()
            .entries
            .is_empty()
    );
    assert_eq!(
        crate::items::line_version(empty.conn().unwrap(), before.session_pk).unwrap(),
        None
    );
    assert!(
        crate::items::stored_entries(empty.conn().unwrap(), before.session_pk, 0)
            .unwrap()
            .is_empty()
    );
    world.reparse_session_underived("input-s", session, prose("s", 0, 1_000, "replacement"));
    let replaced = pool
        .reader()
        .unwrap()
        .item_index(&sid("s"))
        .unwrap()
        .unwrap();
    assert!(replaced.rewrite_version > before.rewrite_version);
    assert_eq!(replaced.entries[1].body_bytes, Some(11));
    pause.release();
    world.writer.summarize().unwrap();
    assert_eq!(
        pool.reader()
            .unwrap()
            .item_index(&sid("s"))
            .unwrap()
            .unwrap(),
        replaced
    );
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
    let actual = crate::items::stored_entries(&conn, session, 0).unwrap();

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
    let expected = crate::summary::lines::computed_entries(&conn, session).unwrap();
    assert_eq!(GROUP_LOADS.get(), groups);
    assert_eq!(actual, expected);
    pause.release();
}

#[test]
fn an_attachment_of_unknown_size_reads_unknown() {
    use polylogue_model::{Attachment, Block, Role};
    let mut w = WriterArchive::new();
    let m = message_in(
        "test:sizes",
        "test:files",
        Role::User,
        1000,
        [None, Some(0), Some(17)]
            .map(|size| {
                Block::File(Attachment {
                    size,
                    ..Default::default()
                })
            })
            .to_vec(),
    );
    w.write("test:sizes", vec![m]);
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    let lines = reader
        .item_index(&polylogue_model::SessionId::parse("test:sizes").unwrap())
        .unwrap()
        .unwrap();
    assert_eq!(
        lines.entries[1..]
            .iter()
            .map(|e| e.body_bytes)
            .collect::<Vec<_>>(),
        [None, Some(0), Some(17)]
    );
}
