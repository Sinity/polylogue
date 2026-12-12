use super::*;

/// An index on disk with its schema.
fn index(dir: &std::path::Path) -> Connection {
    let (archive, _lock) = crate::Archive::open_or_create(&dir.join("archive")).unwrap();
    crate::archive::open_write(&archive.index_db(), crate::archive::cache::SETUP).unwrap()
}

fn hash(n: usize) -> [u8; 32] {
    *blake3::hash(format!("text {n}").as_bytes()).as_bytes()
}

/// Stores texts `from..to`, each found or inserted as the writer does.
fn store(conn: &Connection, range: std::ops::Range<usize>) -> Vec<i64> {
    range
        .map(|n| crate::text_rows::intern(conn, &format!("text {n}")).unwrap())
        .collect()
}

fn merged(conn: &Connection) -> (i64, i64) {
    (
        conn.query_row("SELECT count(*) FROM text_key", [], |row| row.get(0))
            .unwrap(),
        conn.query_row(
            "SELECT coalesce((SELECT through FROM row_key_state WHERE kind = 'text'), 0)",
            [],
            |row| row.get(0),
        )
        .unwrap(),
    )
}

#[test]
fn a_text_is_found_by_its_hash_before_and_after_it_is_merged_and_stored_once() {
    let dir = tempfile::tempdir().unwrap();
    let conn = index(dir.path());
    let first = store(&conn, 0..ROUND_MIN + 10);
    assert_eq!(merged(&conn), (0, 0), "nothing is merged before a round");
    // Storing the same texts again finds every row.
    assert_eq!(store(&conn, 0..ROUND_MIN + 10), first);
    // A round merges them, a step at a time, each a transaction of its own.
    let mut steps = 0;
    while merge_step(&conn).unwrap() {
        steps += 1;
    }
    assert!(steps >= 1, "more than one step");
    let (entries, through) = merged(&conn);
    assert_eq!(entries as usize, ROUND_MIN + 10);
    assert_eq!(through, *first.last().unwrap());
    // Merged rows and the rows added since are found by the writer.
    let later = store(&conn, ROUND_MIN + 10..ROUND_MIN + 20);
    assert_eq!(
        store(&conn, 0..ROUND_MIN + 20),
        [first.clone(), later.clone()].concat()
    );
    let reader = crate::archive::open_read(conn.path().unwrap().as_ref()).unwrap();
    let wanted: Vec<[u8; 32]> = [0, ROUND_MIN + 9, ROUND_MIN + 15].map(hash).to_vec();
    let found = find(&conn, Keyed::Text, &wanted).unwrap();
    assert_eq!(found.get(&wanted[0]), Some(&first[0]));
    assert_eq!(found.get(&wanted[1]), Some(&first[ROUND_MIN + 9]));
    assert_eq!(found.get(&wanted[2]), Some(&later[5]));
    // A second connection, with nothing in memory, reads the rows not
    // merged from the table.
    drop(conn);
    let again = crate::archive::open_write(
        reader.path().unwrap().as_ref(),
        crate::archive::cache::SETUP,
    )
    .unwrap();
    assert_eq!(
        store(&again, 0..ROUND_MIN + 20),
        [first, later].concat(),
        "every text is still one row"
    );
}

#[test]
fn rows_of_a_transaction_that_was_rolled_back_are_not_found() {
    let dir = tempfile::tempdir().unwrap();
    let conn = index(dir.path());
    let kept = store(&conn, 0..3);
    conn.execute_batch("BEGIN").unwrap();
    let lost = store(&conn, 3..6);
    conn.execute_batch("ROLLBACK").unwrap();
    assert_eq!(
        find(&conn, Keyed::Text, &[hash(1), hash(4)]).unwrap(),
        HashMap::from([(hash(1), kept[1])])
    );
    // Their keys are given out again, to other texts.
    let other = store(&conn, 10..13);
    assert_eq!(other, lost, "the keys are given out again");
    assert_eq!(
        find(&conn, Keyed::Text, &[hash(4), hash(11)]).unwrap(),
        HashMap::from([(hash(11), other[1])])
    );
    assert_eq!(store(&conn, 3..6).len(), 3);
    assert_eq!(
        conn.query_row(
            "SELECT count(*), count(DISTINCT hash) FROM text",
            [],
            |row| { Ok((row.get::<_, i64>(0)?, row.get::<_, i64>(1)?)) }
        )
        .unwrap(),
        (9, 9)
    );
}

#[test]
fn a_rolled_back_batch_does_not_advance_the_merge_position() {
    let dir = tempfile::tempdir().unwrap();
    let conn = index(dir.path());
    conn.execute_batch("BEGIN").unwrap();
    store(&conn, 0..ROUND_MIN + 1);
    take_in_written(&conn).unwrap();
    conn.execute_batch("ROLLBACK").unwrap();

    assert!(!merge_step(&conn).unwrap());
    assert_eq!(merged(&conn), (0, 0));
}

#[test]
fn an_event_replacing_the_last_row_during_a_merge_stays_findable() {
    let dir = tempfile::tempdir().unwrap();
    let conn = index(dir.path());
    conn.execute("INSERT INTO input_key(id) VALUES ('row keys test')", [])
        .unwrap();
    let input = conn.last_insert_rowid();
    conn.execute(
        "INSERT INTO content_group(id,hash,length,body) VALUES (1,X'01',1,X'00')",
        [],
    )
    .unwrap();
    let insert = |id: &str| {
        conn.execute(
            "INSERT INTO event_parse(input_pk,chain,event_id,position,kind,route,hash,imported_sources,
                 content_group,content_start,content_length,data_length)
             VALUES (?1,1,?2,0,'message','live',X'00','[]',1,0,0,0)",
            params![input, id],
        )
        .unwrap();
        let source = conn.last_insert_rowid();
        conn.execute(
            "INSERT INTO event(id,position,kind,statement_pk) VALUES (?1,0,'message',?2)",
            params![id, source],
        )
        .unwrap();
        conn.last_insert_rowid()
    };
    for n in 0..ROUND_MIN {
        insert(&format!("original {n}"));
    }
    let removed = conn.last_insert_rowid();
    take_in_written(&conn).unwrap();
    assert!(merge_step(&conn).unwrap());

    conn.execute("DELETE FROM event WHERE pk=?1", [removed])
        .unwrap();
    let replacement = insert("replacement");
    take_in_written(&conn).unwrap();
    while merge_step(&conn).unwrap() {}

    for n in 0..ROUND_MIN {
        insert(&format!("later {n}"));
    }
    take_in_written(&conn).unwrap();
    while merge_step(&conn).unwrap() {}

    let reader = crate::archive::open_read(conn.path().unwrap().as_ref()).unwrap();
    let found = read(&reader, Keyed::Event, &[b"replacement"]).unwrap();
    assert_eq!(
        found.get(b"replacement".as_slice()),
        Some(&vec![replacement])
    );
}
