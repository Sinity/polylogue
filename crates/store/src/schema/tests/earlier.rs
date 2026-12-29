//! Archive files with rows in them, brought from an earlier version to this
//! build's. The rows are written out as the program of that version stored
//! them, and what they become is stated here, not computed.
use super::*;

/// A file as `file`'s first step left it, holding `rows`.
fn first_version(dir: &Path, file: &ArchiveFile, rows: &str) {
    let conn = Connection::open(dir.join(format!("{}.db", file.schema.name()))).unwrap();
    conn.pragma_update(None, "foreign_keys", true).unwrap();
    conn.execute_batch(file.steps[0]).unwrap();
    conn.execute(
        "INSERT INTO meta(key, value) VALUES ('archive_id', ?1), ('commit_number', '9')",
        [&id().0],
    )
    .unwrap();
    conn.execute_batch(rows).unwrap();
    conn.pragma_update(None, "application_id", file.application_id)
        .unwrap();
    conn.pragma_update(None, "user_version", 1).unwrap();
}

/// Every row `sql` answers, its values joined by a space.
fn lines(conn: &Connection, sql: &str) -> Vec<String> {
    let mut statement = conn.prepare(sql).unwrap();
    let columns = statement.column_count();
    statement
        .query_map([], |row| {
            (0..columns)
                .map(|n| {
                    Ok(match row.get_ref(n)? {
                        rusqlite::types::ValueRef::Null => "-".to_owned(),
                        rusqlite::types::ValueRef::Integer(n) => n.to_string(),
                        rusqlite::types::ValueRef::Text(text) => {
                            String::from_utf8_lossy(text).into_owned()
                        }
                        other => format!("{other:?}"),
                    })
                })
                .collect::<rusqlite::Result<Vec<_>>>()
                .map(|values| values.join(" "))
        })
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap()
}

/// `live` grew without an observation, went away, came back, was rewritten
/// after the clock went back, and was seen holding part of its chain. `file`
/// was imported twice. When `old` was read is not known.
const INPUT_ROWS: &str = "
INSERT INTO commit_identity VALUES (9, zeroblob(16));
INSERT INTO input VALUES ('live','synthetic'),('file','synthetic'),('old','synthetic');
INSERT INTO blob VALUES (x'aa',100,10,x'00');
INSERT INTO revision VALUES
  ('live',1,'first',1,10,1000,5,6,NULL,1),
  ('live',2,'appended',1,30,2000,7,8,20,2),
  ('live',3,'rewritten',3,12,1500,9,9,NULL,6),
  ('file',1,'imported',1,40,3000,NULL,NULL,NULL,3),
  ('old',1,'first',1,5,NULL,NULL,NULL,NULL,1),
  ('old',2,'appended',1,6,NULL,NULL,NULL,NULL,2);
INSERT INTO chain VALUES ('live',1,1),('live',3,6),('file',1,3),('old',1,1);
INSERT INTO extent VALUES
  ('live',1,0,10,x'aa',0,1),('live',1,10,20,x'aa',10,2),('live',3,0,12,x'aa',50,6),
  ('file',1,0,40,x'aa',0,3),('old',1,0,5,x'aa',0,1),('old',1,5,1,x'aa',5,2);
INSERT INTO observation(id,input,machine,host,kind,revision,chain,length,details_json,
  polylogue_version,seen_at,commit_number,path_bytes) VALUES
  ('1-1','live','m','h','first',1,NULL,10,NULL,'0.1.0',1000,1,x'2f61'),
  ('3-1','file','m','h','imported',1,NULL,40,'{\"import_format\":\"synthetic-export\"}','0.1.0',3000,3,x'2f62'),
  ('4-1','live','m','h','deleted',NULL,NULL,NULL,NULL,'0.1.0',2500,4,x'2f61'),
  ('5-1','live','m',NULL,'back',2,NULL,30,NULL,'0.1.0',2500,5,x'2f61'),
  ('6-1','live','m','h','rewritten',3,NULL,12,NULL,'0.1.0',1500,6,x'2f61'),
  ('7-1','live','m','h','back',NULL,3,4,NULL,'0.1.0',4000,7,x'2f61'),
  ('8-1','file','m','h','imported',1,NULL,40,'{\"import_format\":\"synthetic-export\"}','0.1.0',5000,8,x'2f63');
";

const NOTE_ROWS: &str = "
INSERT INTO annotation VALUES ('n','n','note',NULL,'text','user:local','import','m',1,NULL,1);
INSERT INTO annotation_source VALUES
  ('n','live',1,'m','user:local',4,1),('n','live',3,'m','user:local',5,1),
  ('n','old',2,'m','user:local',5,1),('n','elsewhere',3,'m','user:local',6,1);
";

const CALL_ROWS: &str = "
INSERT INTO vector(text_hash, embedding_key, chunk, chunk_chars, dims, vector, embedded_at)
  VALUES (zeroblob(32),'k',0,6000,1,x'0000803f',4);
INSERT INTO provider_call VALUES
  (2,100,'p','m','document',3,50,1,50,0),(5,200,'p','m','query',1,7,0,0,9);
";

#[test]
fn an_archive_with_rows_in_its_first_version_keeps_them_in_this_one() {
    let dir = tempfile::tempdir().unwrap();
    let cases = [
        (&INPUTS, INPUT_ROWS),
        (&AUTHORED, NOTE_ROWS),
        (&VECTORS, CALL_ROWS),
    ];
    let mut opened = Vec::new();
    for (file, rows) in cases {
        first_version(dir.path(), file, rows);
        let path = dir.path().join(format!("{}.db", file.schema.name()));
        let before = inspect(&path, file, true, &id()).unwrap();
        assert!(before.is_older());
        drop(before);
        let old = |sql| lines(&Connection::open(&path).unwrap(), sql);
        let tables = "SELECT name, sql FROM sqlite_master ORDER BY rowid";
        let held = old(tables);
        // A stop after any of the steps leaves the first version.
        crate::fault::arm("archive.step", "", crate::fault::Action::Fail, 0, 1);
        open(&path, file, true).unwrap_err();
        crate::fault::clear();
        assert_eq!(old(tables), held);
        assert_eq!(old("PRAGMA user_version"), ["1"]);

        let conn = open(&path, file, true).unwrap();
        assert_eq!(
            schema_rows(&conn, "main").unwrap(),
            declared_rows(file.steps).unwrap()
        );
        assert!(lines(&conn, "PRAGMA foreign_key_check").is_empty());
        assert_eq!(lines(&conn, "PRAGMA integrity_check"), ["ok"]);
        // Nothing a step worked with is left on the connection.
        let attached = "SELECT name FROM pragma_database_list WHERE name NOT IN ('main', 'temp')";
        assert!(lines(&conn, attached).is_empty());
        assert!(lines(&conn, "SELECT name FROM temp.sqlite_schema").is_empty());
        drop(conn);
        assert!(!inspect(&path, file, true, &id()).unwrap().is_older());
        opened.push(open(&path, file, true).unwrap());
    }
    let [inputs, authored, vectors] = opened.try_into().unwrap();

    assert_eq!(
        lines(&inputs, "SELECT * FROM recorder"),
        [format!("1 {} 10", id().0)]
    );
    // The clock went back before the rewrite, and `old` states no time: such
    // an entry is numbered one above the entry before it.
    assert_eq!(
        lines(
            &inputs,
            "SELECT input, number, kind, chain, length, seen_at, file_mtime_ns, file_ctime_ns,
                    compared_length, agreed, recorder, sequence, commit_number
             FROM revision ORDER BY input, number"
        ),
        [
            "file 3000000 imported 3000000 40 3000 - - - - 1 5 3",
            "live 1000000 first 1000000 10 1000 5 6 - - 1 1 1",
            "live 2000000 appended 1000000 30 2000 7 8 20 - 1 3 2",
            "live 2500002 rewritten 2500002 12 1500 9 9 - - 1 8 6",
            "old 1 first 1 5 - - - - - 1 2 1",
            "old 2 appended 1 6 - - - - - 1 4 2",
        ]
    );
    assert_eq!(
        lines(&inputs, "SELECT * FROM chain ORDER BY input, number"),
        [
            "file 3000000 3",
            "live 1000000 1",
            "live 2500002 6",
            "old 1 1"
        ]
    );
    assert_eq!(
        lines(
            &inputs,
            "SELECT input, chain, chain_offset, length, hex(blob), blob_offset, commit_number
             FROM extent ORDER BY input, chain, chain_offset"
        ),
        [
            "file 3000000 0 40 AA 0 3",
            "live 1000000 0 10 AA 0 1",
            "live 1000000 10 20 AA 10 2",
            "live 2500002 0 12 AA 50 6",
            "old 1 0 5 AA 0 1",
            "old 1 5 1 AA 5 2",
        ]
    );
    assert_eq!(
        lines(
            &inputs,
            "SELECT id, number, sequence, host, kind, revision, chain, length, seen_at,
                    commit_number, CAST(path_bytes AS TEXT)
             FROM observation ORDER BY id"
        ),
        [
            "00000000000f4240-live 1000000 1 h first 1000000 - 10 1000 1 /a",
            "00000000002625a0-live 2500000 6 h deleted 2000000 - - 2500 4 /a",
            "00000000002625a1-live 2500001 7 - back 2000000 - 30 2500 5 /a",
            "00000000002625a2-live 2500002 8 h rewritten 2500002 - 12 1500 6 /a",
            "00000000002dc6c0-file 3000000 5 h imported 3000000 - 40 3000 3 /b",
            "00000000003d0900-live 4000000 9 h back - 2500002 4 4000 7 /a",
            "00000000004c4b40-file 5000000 10 h imported 3000000 - 40 5000 8 /c",
        ]
    );
    assert_eq!(
        lines(
            &inputs,
            "SELECT id, format, observation FROM input_reading ORDER BY id"
        ),
        [
            "file synthetic-export 00000000004c4b40-file",
            "live synthetic -",
            "old synthetic -",
        ]
    );
    // An index of the first version cannot prove its history any more.
    assert_eq!(
        lines(
            &inputs,
            "SELECT commit_number, identity = zeroblob(16) FROM commit_identity"
        ),
        ["0 0", "9 0"]
    );
    assert_eq!(
        lines(
            &authored,
            "SELECT annotation, input, chain, imported_at FROM annotation_source ORDER BY input, chain"
        ),
        [
            "n elsewhere 3 6",
            "n live 1000000 4",
            "n live 2500002 5",
            "n old 2 5"
        ]
    );
    assert_eq!(
        lines(&authored, "SELECT id, value FROM annotation"),
        ["n text"]
    );
    assert_eq!(
        lines(
            &vectors,
            "SELECT id, recorder, sequence, sent_at, inputs, tokens, reported, free_tokens, cost_nusd
             FROM provider_call ORDER BY id"
        ),
        [
            format!("2 {} 1 100 3 50 1 50 0", id().0),
            format!("5 {} 2 200 1 7 0 0 9", id().0),
        ]
    );
    assert_eq!(
        lines(&vectors, "SELECT embedding_key, hex(vector) FROM vector"),
        ["k 0000803F"]
    );
}

/// A reference the first version should not hold is not made to name
/// something else: the open stops, with the file as it was.
#[test]
fn a_chain_that_names_no_revision_stops_the_step() {
    let dir = tempfile::tempdir().unwrap();
    first_version(dir.path(), &INPUTS, INPUT_ROWS);
    let path = dir.path().join("inputs.db");
    let conn = Connection::open(&path).unwrap();
    conn.pragma_update(None, "foreign_keys", false).unwrap();
    conn.execute("INSERT INTO extent VALUES ('live',9,0,1,x'aa',0,1)", [])
        .unwrap();
    drop(conn);
    open(&path, &INPUTS, true).unwrap_err();
    let conn = Connection::open(&path).unwrap();
    assert_eq!(lines(&conn, "PRAGMA user_version"), ["1"]);
    assert_eq!(
        lines(
            &conn,
            "SELECT input, number FROM chain ORDER BY input, number"
        ),
        ["file 1", "live 1", "live 3", "old 1"]
    );
}

/// Give both upgrades the same identity, including the cursor signing key
/// that would otherwise be chosen at random when the archive opens.
fn previous_home(root: &Path) -> crate::paths::HomePaths {
    use crate::archive::metadata;
    let paths = crate::paths::HomePaths::of(root);
    let mut json = metadata::create(&paths, id()).unwrap();
    for (file, rows) in [
        (&INPUTS, INPUT_ROWS),
        (&AUTHORED, NOTE_ROWS),
        (&QUERIES, ""),
        (&VECTORS, CALL_ROWS),
    ] {
        first_version(&paths.archive_dir(), file, rows);
        json.files.insert(file.schema);
    }
    Connection::open(paths.inputs_db())
        .unwrap()
        .execute_batch("INSERT INTO meta VALUES ('cursor_key',hex(zeroblob(32)))")
        .unwrap();
    metadata::write(&paths, &json).unwrap();
    paths
}

fn assert_same_as_uninterrupted(paths: &crate::paths::HomePaths) {
    let dir = tempfile::tempdir().unwrap();
    let reference = previous_home(dir.path());
    drop(crate::Archive::open_or_create(dir.path()).unwrap());
    // An ordinary open completes the remaining steps. A second open must
    // neither repeat one nor find any unfinished work.
    for _ in 0..2 {
        drop(crate::Archive::open_or_create(paths.home()).unwrap());
        for file in ARCHIVE_FILES {
            let conn = Connection::open(file.schema.path(paths)).unwrap();
            assert_eq!(user_version(&conn, "main").unwrap(), file.version());
            assert_eq!(
                schema_rows(&conn, "main").unwrap(),
                declared_rows(file.steps).unwrap()
            );
            assert_eq!(lines(&conn, "PRAGMA integrity_check"), ["ok"]);
            assert!(lines(&conn, "PRAGMA foreign_key_check").is_empty());
            conn.execute(
                "ATTACH ?1 AS fresh",
                [file.schema.path(&reference).to_str().unwrap()],
            )
            .unwrap();
            for table in lines(
                &conn,
                "SELECT name FROM main.sqlite_schema WHERE type='table'",
            ) {
                // Each independent upgrade invalidates the old index with
                // new random identities. The same commits must survive.
                let columns = if table == "commit_identity" {
                    "commit_number, length(identity)"
                } else {
                    "*"
                };
                for (from, to) in [("main", "fresh"), ("fresh", "main")] {
                    let difference = format!(
                        r#"SELECT {columns} FROM {from}."{table}" EXCEPT SELECT {columns} FROM {to}."{table}""#
                    );
                    assert_eq!(
                        lines(&conn, &difference),
                        Vec::<String>::new(),
                        "{}.{table}",
                        file.schema.name()
                    );
                }
            }
        }
    }
}

#[test]
#[allow(unsafe_code)]
fn a_kill_after_inputs_commit_resumes_before_converting_note_sources() {
    use std::os::unix::process::ExitStatusExt;
    const CHILD: &str = "POLYLOGUE_UPGRADE_CHILD";
    if let Some(root) = std::env::var_os(CHILD) {
        crate::fault::arm(
            "archive.file_ready",
            "inputs",
            crate::fault::Action::StopProcess,
            0,
            1,
        );
        drop(crate::Archive::open_or_create(Path::new(&root)).unwrap());
        panic!("missed the commit");
    }
    let dir = tempfile::tempdir().unwrap();
    let paths = previous_home(dir.path());
    let mut child = polylogue_sandbox::die_with_parent(
        std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "schema::tests::earlier::a_kill_after_inputs_commit_resumes_before_converting_note_sources"])
            .env(CHILD, dir.path()),
    ).spawn().unwrap();
    let mut status = 0;
    let pid = child.id() as libc::pid_t;
    // SAFETY: this test is the child's only waiter and owns the status slot.
    assert_eq!(
        unsafe { libc::waitpid(pid, &mut status, libc::WUNTRACED) },
        pid
    );
    assert!(
        libc::WIFSTOPPED(status),
        "child exited before the commit: {status}"
    );
    child.kill().unwrap();
    assert_eq!(child.wait().unwrap().signal(), Some(libc::SIGKILL));
    assert_eq!(libc::WSTOPSIG(status), libc::SIGSTOP);
    assert!(
        !inspect(&paths.inputs_db(), &INPUTS, true, &id())
            .unwrap()
            .is_older()
    );
    assert!(
        inspect(&paths.authored_db(), &AUTHORED, true, &id())
            .unwrap()
            .is_older()
    );
    assert_same_as_uninterrupted(&paths);
}

#[test]
fn no_space_for_the_call_index_leaves_the_purchases_for_the_next_open() {
    let dir = tempfile::tempdir().unwrap();
    let paths = previous_home(dir.path());
    for file in [&INPUTS, &AUTHORED, &QUERIES] {
        drop(open(&file.schema.path(&paths), file, true).unwrap());
    }
    let path = paths.vectors_db();
    let vectors = inspect(&path, &VECTORS, true, &id()).unwrap();
    // Make the next allocation fail with SQLITE_FULL on this connection only.
    let conn = vectors.connection();
    let pages: u32 = conn
        .query_row("PRAGMA page_count", [], |row| row.get(0))
        .unwrap();
    let limit: u32 = conn
        .query_row(&format!("PRAGMA max_page_count={pages}"), [], |row| {
            row.get(0)
        })
        .unwrap();
    assert_eq!(limit, pages);

    let error = vectors.finish(&id()).unwrap_err();
    assert!(
        matches!(&error, StoreError::Sqlite(rusqlite::Error::SqliteFailure(code, _))
        if code.extended_code == rusqlite::ffi::SQLITE_FULL),
        "{error}"
    );
    let conn = Connection::open(&path).unwrap();
    assert_eq!(user_version(&conn, "main").unwrap(), 1);
    assert_eq!(
        lines(&conn, "SELECT id, cost_nusd FROM provider_call ORDER BY id"),
        ["2 0", "5 9"]
    );
    drop(conn);
    assert_same_as_uninterrupted(&paths);
}
