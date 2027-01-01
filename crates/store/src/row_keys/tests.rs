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

/// Forget only this fixture's process cache. Reopening the connection alone
/// would still find every row in the writer's shared map.
fn forget(conn: &Connection) {
    with_all(|all| all.retain(|(file, _), _| file != conn.path().unwrap()));
    crate::archive::shrink_memory(conn);
}

#[allow(unsafe_code)]
fn pages(conn: &Connection, counter: i32) -> i32 {
    let (mut current, mut peak) = (0, 0);
    // SAFETY: this connection owns the handle throughout the status read.
    let result = unsafe {
        rusqlite::ffi::sqlite3_db_status(conn.handle(), counter, &mut current, &mut peak, 1)
    };
    assert_eq!(result, rusqlite::ffi::SQLITE_OK);
    current
}

#[test]
fn restart_reads_packed_keys_and_only_the_changed_suffix() {
    use rusqlite::ffi::{SQLITE_DBSTATUS_CACHE_MISS, SQLITE_DBSTATUS_CACHE_WRITE};
    let dir = tempfile::tempdir().unwrap();
    let conn = index(dir.path());
    let page: i32 = conn.scalar("PRAGMA page_size", []).unwrap();
    // Model an established key table large enough to keep two blocks
    // unmerged. Use real event statements with 64-byte identifiers.
    conn.execute_batch(
        "INSERT INTO input_key(pk,id) VALUES (1,'events');
         INSERT INTO content_group(id,hash,length,body) VALUES (1,X'01',1,X'00');",
    )
    .unwrap();
    let event_id = |n: usize| format!("{n:064x}");
    conn.execute(
        "INSERT INTO row_key_state VALUES ('event_parse',0,?1)",
        [BLOCK * 24],
    )
    .unwrap();
    let insert = |from: usize, to: usize| {
        let tx = conn.unchecked_transaction().unwrap();
        let mut stmt = tx
            .prepare("INSERT INTO event_parse(input_pk,chain,event_id,position,kind,route,hash,imported_sources,
                 content_group,content_start,content_length,data_length)
             VALUES (1,1,?1,?2,'message','live',?3,'[]',1,0,0,0)")
            .unwrap();
        for n in from..to {
            stmt.execute(params![event_id(n), n, hash(n)]).unwrap();
        }
        drop(stmt);
        tx.commit().unwrap();
    };
    let n = 2 * BLOCK;
    insert(0, n);
    let load = |name: &str, last: usize| {
        forget(&conn);
        pages(&conn, SQLITE_DBSTATUS_CACHE_MISS);
        let start = std::time::Instant::now();
        let cpu = || {
            std::fs::read_to_string("/proc/thread-self/schedstat")
                .ok()
                .and_then(|line| line.split_whitespace().next()?.parse::<u64>().ok())
                .unwrap_or_default()
        };
        let before = cpu();
        let ids = [0, BLOCK, last].map(event_id);
        let wanted = ids.each_ref().map(String::as_bytes);
        let found = written(&conn, Keyed::EventParse, &wanted).unwrap();
        let elapsed = start.elapsed();
        let ns = cpu().saturating_sub(before);
        let bytes = page * pages(&conn, SQLITE_DBSTATUS_CACHE_MISS);
        eprintln!(
            "restart {name}: {bytes} SQLite bytes read, {ns} thread CPU ns, {elapsed:?} to lookup"
        );
        for (key, id) in wanted.into_iter().zip([1, BLOCK + 1, last + 1]) {
            assert_eq!(found[key], vec![id as i64]);
        }
        bytes
    };
    let raw = load("upgrade", n - 1);
    pages(&conn, SQLITE_DBSTATUS_CACHE_WRITE);
    assert!(merge_step(&conn).unwrap());
    let added = page * pages(&conn, SQLITE_DBSTATUS_CACHE_WRITE);
    eprintln!("restart first block: {added} SQLite bytes written for {BLOCK} keys");
    assert!(added < BLOCK as i32 * 24);
    let partial = load("interrupted", n - 1);
    assert!(partial < raw * 3 / 4);
    assert!(!merge_step(&conn).unwrap());
    let unchanged = load("unchanged", n - 1);
    // Allow the packed pairs plus fixed tree, metadata and candidate
    // pages. One more row may split a leaf but cannot reread a block of
    // original statements.
    assert!(unchanged <= n as i32 * 16 + 12 * page);
    insert(n, n + 1);
    assert!(load("one new row", n) <= unchanged + 2 * page);
    let changes = conn.total_changes();
    assert!(!merge_step(&conn).unwrap());
    assert_eq!(changes, conn.total_changes(), "no prefix rewritten");
    // Make a round due and leave a reader on the preceding snapshot.
    let reader = crate::archive::open_read(conn.path().unwrap().as_ref()).unwrap();
    reader.execute_batch("BEGIN").unwrap();
    let blocks = |c: &Connection| {
        c.scalar::<i64>("SELECT count(*) FROM row_key_block", [])
            .unwrap()
    };
    assert_eq!(blocks(&reader), 2);
    conn.execute("UPDATE row_key_state SET entries=0", [])
        .unwrap();
    forget(&conn);
    take_in_written(&conn).unwrap();
    assert!(merge_step(&conn).unwrap());
    assert_eq!(blocks(&conn), 2);
    forget(&conn);
    take_in_written(&conn).unwrap();
    while merge_step(&conn).unwrap() {}
    // A previous release can merge without retiring saved blocks.
    // Restore those obsolete blocks and append another row. The next open
    // must use the merge position and include the new suffix.
    assert_eq!(blocks(&conn), 0);
    let mut statement = reader
        .prepare("SELECT kind,through,pairs,after_row FROM row_key_block")
        .unwrap();
    let mut rows = statement.query([]).unwrap();
    while let Some(row) = rows.next().unwrap() {
        conn.execute(
            "INSERT INTO row_key_block VALUES (?1,?2,?3,?4)",
            params![
                row.get_ref(0).unwrap(),
                row.get_ref(1).unwrap(),
                row.get_ref(2).unwrap(),
                row.get_ref(3).unwrap()
            ],
        )
        .unwrap();
    }
    insert(n + 1, n + 2);
    assert!(load("after rollback merge", n + 1) < unchanged);
    forget(&conn);
    assert_eq!(blocks(&reader), 2);
    for c in [&conn, &reader] {
        assert_eq!(
            read(c, Keyed::EventParse, &[event_id(BLOCK).as_bytes()]).unwrap()
                [event_id(BLOCK).as_bytes()],
            vec![BLOCK as i64 + 1]
        );
    }
}

#[test]
fn a_rolled_back_block_cannot_hide_a_reused_row_number() {
    let dir = tempfile::tempdir().unwrap();
    let conn = index(dir.path());
    conn.execute(
        "INSERT INTO row_key_state VALUES ('content_group',0,?1)",
        [BLOCK * 16],
    )
    .unwrap();
    let add = |value: usize| {
        conn.execute(
            "INSERT INTO content_group(hash,length,body) VALUES (?1,1,X'00')",
            [hash(value)],
        )
        .unwrap();
    };
    conn.execute_batch("BEGIN").unwrap();
    for n in 0..BLOCK - 1 {
        add(n);
    }
    conn.execute_batch("COMMIT; BEGIN").unwrap();
    add(BLOCK);
    take_in_written(&conn).unwrap();
    conn.execute_batch("ROLLBACK").unwrap();
    assert!(!merge_step(&conn).unwrap());
    assert_eq!(
        conn.scalar::<i64>("SELECT count(*) FROM row_key_block", [])
            .unwrap(),
        0
    );
    add(BLOCK + 1);
    take_in_written(&conn).unwrap();
    assert!(!merge_step(&conn).unwrap());
    forget(&conn);
    assert_eq!(
        find(&conn, Keyed::Group, &[hash(BLOCK), hash(BLOCK + 1)]).unwrap(),
        HashMap::from([(hash(BLOCK + 1), BLOCK as i64)])
    );
}

#[test]
fn a_broken_block_chain_resumes_at_the_last_proven_row() {
    let dir = tempfile::tempdir().unwrap();
    let conn = index(dir.path());
    conn.execute(
        "INSERT INTO row_key_state VALUES ('content_group',0,?1)",
        [BLOCK * 32],
    )
    .unwrap();
    let tx = conn.unchecked_transaction().unwrap();
    let mut add = tx
        .prepare("INSERT INTO content_group(id,hash,length,body) VALUES (?1,?2,1,X'00')")
        .unwrap();
    for n in 1..=3 * BLOCK {
        add.execute(params![2 * n, hash(n)]).unwrap();
    }
    drop(add);
    tx.commit().unwrap();
    take_in_written(&conn).unwrap();
    while merge_step(&conn).unwrap() {}
    let middle = BLOCK * 4;
    for damage in [
        "DELETE FROM row_key_block WHERE through=?1",
        "UPDATE row_key_block SET through=through+1 WHERE through=?1",
        "UPDATE row_key_block SET pairs=CAST(substr(pairs,17,16)||substr(pairs,1,16)||substr(pairs,33) AS BLOB) WHERE through=?1",
    ] {
        assert_eq!(conn.execute(damage, [middle]).unwrap(), 1);
        forget(&conn);
        let wanted = hash(BLOCK + 1);
        let expected = 2 * (BLOCK + 1) as i64;
        assert_eq!(
            read(&conn, Keyed::Group, &[&wanted]).unwrap()[wanted.as_slice()],
            vec![expected]
        );
        assert_eq!(
            find_one(&conn, Keyed::Group, &wanted).unwrap(),
            Some(expected)
        );
        let saved = || with_all(|all| all[&(conn.path().unwrap().to_owned(), Keyed::Group)].saved);
        assert_eq!(saved(), 2 * BLOCK as i64);
        assert!(merge_step(&conn).unwrap());
        assert!(!merge_step(&conn).unwrap());
        forget(&conn);
        assert_eq!(
            find_one(&conn, Keyed::Group, &wanted).unwrap(),
            Some(expected)
        );
        assert_eq!(saved(), 6 * BLOCK as i64);
    }
}
