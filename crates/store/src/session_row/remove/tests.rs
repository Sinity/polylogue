use super::*;
use rusqlite::Connection;

fn database() -> Connection {
    let db = Connection::open_in_memory().unwrap();
    crate::schema::create_index(&db).unwrap();
    db.pragma_update(None, "foreign_keys", true).unwrap();
    db.execute_batch(
        "INSERT INTO input_key(pk,id) VALUES(1,'first'),(2,'second');
         INSERT INTO content_group(id,hash,length,body) VALUES(1,X'01',1,X'00');
         INSERT INTO session(pk,id,origin,native_id,kind,commit_number) VALUES
             (1,'claude-code:removed','claude-code','removed','main',1),
             (2,'claude-code:survivor','claude-code','survivor','main',1);",
    )
    .unwrap();
    db
}

fn message(tx: &Connection, pk: i64, session: i64) {
    let id = format!("claude-code:m-{pk}");
    tx.execute(
        "INSERT INTO message_parse(input_pk,chain,message_id,session_id,source_start,source_length,
             position,record_position,route,finish_state,id_kind,hash,content_group,content_start,
             content_length)
         SELECT 1,1,?1,id,0,0,0,0,'live','complete','native',X'00',1,0,0
         FROM session WHERE pk=?2",
        params![id, session],
    )
    .unwrap();
    let source = tx.last_insert_rowid();
    tx.execute(
        "INSERT INTO message(pk,id,session_pk,session_order,role,written_by,statement_pk)
         VALUES (?1,?2,?3,?4,'user','human',?5)",
        params![
            pk,
            id,
            session,
            crate::encoding::message_order_key(None, "fixture", pk, 0),
            source
        ],
    )
    .unwrap();
    tx.execute(
        "UPDATE message_parse SET message_pk=?1 WHERE pk=?2",
        params![pk, source],
    )
    .unwrap();
}

#[test]
fn selections_and_donors_must_belong_to_the_displayed_message_at_commit() {
    let mut db = database();
    let setup = db.transaction().unwrap();
    message(&setup, 1, 1);
    message(&setup, 2, 2);
    setup.commit().unwrap();

    for invalid in [
        "UPDATE message SET statement_pk=(SELECT pk FROM message_parse WHERE message_id='claude-code:m-2')
         WHERE id='claude-code:m-1'",
        "INSERT INTO message_route(message_pk,field_group,statement_pk)
         SELECT m.pk,'model',p.pk FROM message m CROSS JOIN message_parse p
         WHERE m.id='claude-code:m-1' AND p.message_id='claude-code:m-2'",
    ] {
        let tx = db.transaction().unwrap();
        tx.execute(invalid, []).unwrap();
        let error = tx.commit().unwrap_err();
        assert!(
            matches!(&error, rusqlite::Error::SqliteFailure(code, _)
                if code.extended_code == rusqlite::ffi::SQLITE_CONSTRAINT_FOREIGNKEY),
            "{invalid}: {error}"
        );
    }

    // Composition can change both selections before changing association.
    let tx = db.transaction().unwrap();
    tx.execute_batch(
        "UPDATE message SET statement_pk=(
             SELECT p.pk FROM message_parse p WHERE p.message_pk<>message.pk
         );
         UPDATE message_parse SET message_pk=(
             SELECT m.pk FROM message m WHERE m.statement_pk=message_parse.pk
         );",
    )
    .unwrap();
    tx.commit().unwrap();
    let swapped = db
        .prepare(
            "SELECT m.id,p.message_id
             FROM message m JOIN message_parse p ON p.pk=m.statement_pk AND p.message_pk=m.pk
             ORDER BY m.id",
        )
        .unwrap()
        .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
        .unwrap()
        .collect::<rusqlite::Result<Vec<_>>>()
        .unwrap();
    assert_eq!(
        swapped,
        [
            ("claude-code:m-1".to_owned(), "claude-code:m-2".to_owned()),
            ("claude-code:m-2".to_owned(), "claude-code:m-1".to_owned()),
        ]
    );
}

#[test]
fn many_tool_calls_remove_search_entries_and_keep_another_session() {
    let mut db = database();
    let tx = db.transaction().unwrap();
    message(&tx, 1, 1);
    message(&tx, 2, 2);
    for pk in 1..=4097 {
        let session = if pk == 4097 { 2 } else { 1 };
        tx.execute("INSERT INTO block(pk,message_pk,session_pk,position,kind,content_group,content_start,content_length) VALUES(?1,?2,?2,?1,'tool_call',0,0,0)",params![pk,session]).unwrap();
        let command = format!("echo syntheticcommand{pk}");
        let path = format!("/synthetic/path/{pk}");
        tx.execute("INSERT INTO tool_call(pk,session_pk,call_block_pk,tool,command,path,outcome) VALUES(?1,?2,?1,'shell',?3,?4,'unknown')",params![pk,session,command,path]).unwrap();
        tx.execute(
            "INSERT INTO tool_call_trigram(rowid,command,path) VALUES(?1,?2,?3)",
            params![pk, command, path],
        )
        .unwrap();
    }
    remove(
        &tx,
        1,
        "claude-code:removed",
        crate::archive::bump_counter(&tx).unwrap(),
    )
    .unwrap();
    assert_eq!(
        tx.query_row("SELECT pk, session_pk, command FROM tool_call", [], |r| Ok(
            (
                r.get::<_, i64>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, String>(2)?
            )
        ))
        .unwrap(),
        (4097, 2, "echo syntheticcommand4097".to_owned())
    );
    // The external-content index has no triggers: only the removal's own
    // 'delete' entries take the removed session's commands and paths out.
    for term in ["syntheticcommand1", "/synthetic/path/1"] {
        assert_eq!(
            tx.query_row(
                "SELECT count(*) FROM tool_call_trigram WHERE tool_call_trigram MATCH ?1",
                [crate::search::holds_every_sequence(term)],
                |r| r.get::<_, i64>(0)
            )
            .unwrap(),
            0,
            "{term}"
        );
    }
    assert_eq!(
        tx.query_row(
            "SELECT rowid FROM tool_call_trigram WHERE tool_call_trigram MATCH ?1",
            [crate::search::holds_every_sequence("syntheticcommand4097")],
            |r| r.get::<_, i64>(0)
        )
        .unwrap(),
        4097
    );
}

#[test]
fn sessions_can_be_removed_while_an_outer_temp_cursor_remains_open() {
    let mut db = database();
    let tx = db.transaction().unwrap();
    message(&tx, 1, 1);
    message(&tx, 2, 2);
    tx.execute_batch(
        "CREATE TEMP TABLE outer_selection(pk INTEGER); INSERT INTO outer_selection VALUES(1),(2)",
    )
    .unwrap();
    let counter = crate::archive::bump_counter(&tx).unwrap();
    let mut statement = tx
        .prepare("SELECT pk FROM outer_selection ORDER BY pk")
        .unwrap();
    let mut rows = statement.query([]).unwrap();
    let mut visited = Vec::new();
    while let Some(row) = rows.next().unwrap() {
        let pk: i64 = row.get(0).unwrap();
        let id = if pk == 1 {
            "claude-code:removed"
        } else {
            "claude-code:survivor"
        };
        remove(&tx, pk, id, counter).unwrap();
        visited.push(pk);
    }
    drop(rows);
    drop(statement);
    tx.commit().unwrap();
    // Each pass of the open cursor removed its session and that session's
    // messages; the cursor itself still saw both selected rows.
    assert_eq!(visited, [1, 2]);
    let count = |sql: &str| db.query_row(sql, [], |r| r.get::<_, i64>(0)).unwrap();
    assert_eq!(count("SELECT count(*) FROM session"), 0);
    assert_eq!(count("SELECT count(*) FROM message"), 0);
    // Losing a display row leaves the original statements intact.
    assert_eq!(
        count("SELECT count(*) FROM message_parse WHERE message_pk IS NULL"),
        2
    );
    let mut vanished = db
        .prepare("SELECT session_id FROM vanished_session ORDER BY session_id")
        .unwrap()
        .query_map([], |r| r.get::<_, String>(0))
        .unwrap()
        .collect::<rusqlite::Result<Vec<_>>>()
        .unwrap();
    vanished.sort();
    assert_eq!(vanished, ["claude-code:removed", "claude-code:survivor"]);
}
