use super::*;
use polylogue_store::Batch;

#[test]
fn initial_database_capture_takes_one_snapshot_per_origin_before_the_next() {
    use polylogue_store::fault::{self, Action};

    let dir = tempfile::tempdir().unwrap();
    let mut config = crate::test_config();
    config.home = dir.path().join("home");
    let samples = [
        (
            config.home.join(".codex/state_5.sqlite"),
            "first_codex_snapshot",
        ),
        (config.home.join(".hermes/state.db"), "hermes_snapshot"),
        (
            config.home.join(".codex/state_6.sqlite"),
            "second_codex_snapshot",
        ),
    ];
    for (path, table) in &samples {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        rusqlite::Connection::open(path)
            .unwrap()
            .execute_batch(&format!(
                "CREATE TABLE {table}(id INTEGER PRIMARY KEY); INSERT INTO {table} VALUES(1)"
            ))
            .unwrap();
    }
    let start = config.clock.now().as_millisecond();
    let millis = std::sync::atomic::AtomicI64::new(start + 1);
    config.clock = polylogue_model::WallClock::new(move || {
        let next = if std::thread::current().name() == Some("polylogue-databases") {
            millis.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        } else {
            start
        };
        jiff::Timestamp::from_millisecond(next).unwrap()
    });
    let machine = config.machine.clone();
    let (archive, _lock) = Archive::open_or_create(&dir.path().join("archive")).unwrap();
    fault::clear();
    fault::arm("database.after_row", "snapshot", Action::Record, 0, 3);
    let mut engine = Engine::new(config, archive.clone()).unwrap();
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    assert_eq!(
        fault::recorded("database.after_row")
            .iter()
            .map(|(table, _)| table.as_str())
            .collect::<Vec<_>>(),
        samples.each_ref().map(|(_, table)| *table),
    );
    let reads = ReadPool::open(&archive).unwrap();
    let reader = reads.reader().unwrap();
    let blobs = archive.blobs().unwrap();
    let mut previous = start;
    for (path, table) in &samples {
        let input = reader
            .known_input_at(&machine, path.as_os_str().as_encoded_bytes())
            .unwrap()
            .unwrap();
        let bytes = reader
            .stored_chain(&input.input_id, input.chain.unwrap(), input.stored)
            .unwrap()
            .read_range(&blobs, 0, input.stored)
            .unwrap();
        let mut records = bytes.split(|&b| b == b'\n');
        let header: serde_json::Value = serde_json::from_slice(records.next().unwrap()).unwrap();
        let row: serde_json::Value = serde_json::from_slice(records.next().unwrap()).unwrap();
        let observed = header["at_ms"].as_i64().unwrap();
        assert!(observed > previous, "{header:?}");
        previous = observed;
        assert_eq!(header["source"]["path"], path.to_str().unwrap());
        assert_eq!(row["t"], *table);
        assert_eq!(row["r"]["id"], 1);
    }
    fault::clear();
}

#[test]
fn completed_records_wake_the_loop_and_unchanged_sources_need_no_archive_read() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("state_5.sqlite");
    rusqlite::Connection::open(&db).unwrap().execute_batch("CREATE TABLE kept(id INTEGER PRIMARY KEY,body TEXT); INSERT INTO kept VALUES(1,'synthetic');").unwrap();
    let (archive, _lock) = Archive::open_or_create(&dir.path().join("archive")).unwrap();
    let writer = Writer::start(&archive).unwrap();
    let source = || DatabaseInput {
        path: db.clone(),
        input: InputKey {
            id: "synthetic-input".into(),
            format: "codex-database".into(),
            route: polylogue_model::Route::Live,
        },
        source_read: crate::source_read::SourceReadContext {
            source: polylogue_store::source_read::SourceSelector {
                origin: "codex-database".into(),
                machine: "test-machine".into(),
                path_bytes: db.as_os_str().as_encoded_bytes().to_vec(),
            },
            route: polylogue_store::source_read::ReadRoute::NativeCapture,
            facts: None,
            clock: polylogue_model::WallClock::fixed(jiff::Timestamp::from_millisecond(1).unwrap()),
        },
        observation: Observation {
            machine: "test-machine".into(),
            host: "test".into(),
            path: db.display().to_string(),
            path_bytes: db.as_os_str().as_encoded_bytes().to_vec(),
            facts: None,
            seen_at_ms: 1,
            import: None,
            container: None,
            database: None,
        },
    };
    let mut databases = Databases::default();
    let (wake, changes) = crossbeam_channel::unbounded();
    databases
        .start(vec![source()], archive.clone(), writer.sender(), Some(wake))
        .unwrap();
    assert!(matches!(changes.recv().unwrap(), LoopMsg::Changed));
    let done = databases.completed(true);
    assert!(done.changed);
    assert_eq!(done.inputs_seen, 1);
    assert!(done.bytes_stored > 0);
    assert!(done.errors.is_empty(), "{:?}", done.errors);
    let reads = ReadPool::open(&archive).unwrap();
    let reader = reads.reader().unwrap();
    let [stored] = done.stored.as_slice() else {
        panic!("one database commit must name one stored input");
    };
    let known = reader.latest_chain("synthetic-input").unwrap().unwrap();
    assert_eq!(stored.path, db);
    assert_eq!(stored.input.input, "synthetic-input");
    assert_eq!(
        (stored.input.chain, stored.input.length),
        (known.chain, known.stored)
    );
    assert_eq!(
        reader
            .query("SELECT count(*) AS n FROM tool_database_row", &[])
            .unwrap()[0]["n"],
        0
    );
    assert_eq!(
        reader
            .query("SELECT count(*) AS n FROM tool_database", &[])
            .unwrap()[0]["n"],
        0
    );
    drop(reader);
    drop(reads);

    // The archive path cannot be opened. Unchanged file facts should finish
    // the interval before trying to open any archive reader.
    databases
        .start(
            vec![source()],
            Archive::at(&dir.path().join("absent")),
            writer.sender(),
            None,
        )
        .unwrap();
    let done = databases.completed(true);
    assert!(!done.changed);
    assert_eq!(done.inputs_seen, 0);
    assert_eq!(done.bytes_stored, 0);
    assert!(done.errors.is_empty(), "{:?}", done.errors);
}

#[test]
fn capture_continues_the_input_at_the_observed_path() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let db = home.join(".codex/state_5.sqlite");
    std::fs::create_dir_all(db.parent().unwrap()).unwrap();
    let source = rusqlite::Connection::open(&db).unwrap();
    source.execute_batch("CREATE TABLE threads(id TEXT PRIMARY KEY,name TEXT); INSERT INTO threads VALUES('00000000-0000-4000-8000-000000000042','Synthetic title');").unwrap();
    let sql: String = source
        .query_row(
            "SELECT sql FROM sqlite_master WHERE name='threads'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    let header = serde_json::json!({"db":"state_5.sqlite","at_ms":1,"schema":{"threads":sql},"source":{"machine":"test-machine","path":"/synthetic/metadata-only/state_5.sqlite"}});
    let row = serde_json::json!({"t":"threads","k":["00000000-0000-4000-8000-000000000042"],"r":{"id":"00000000-0000-4000-8000-000000000042","name":"Synthetic title"},"h":"unused"});
    let bytes = format!("{header}\n{row}\n").into_bytes();
    let (archive, _lock) = Archive::open_or_create(&dir.path().join("archive")).unwrap();
    let initial_chain = {
        let writer = Writer::start(&archive).unwrap();
        let stored = writer
            .store_bytes(
                archive.prepare_bytes(bytes.as_slice()).unwrap(),
                Batch {
                    input: InputKey {
                        id: "stored-database".into(),
                        format: "codex-database".into(),
                        route: polylogue_model::Route::Live,
                    },
                    change: Change::First,
                    observation: Some(Observation {
                        machine: "test-machine".into(),
                        host: "test".into(),
                        path: db.display().to_string(),
                        path_bytes: db.as_os_str().as_encoded_bytes().to_vec(),
                        facts: None,
                        seen_at_ms: 1,
                        import: None,
                        container: None,
                        database: None,
                    }),
                    continues: false,
                    new_blob: None,
                    blobs: vec![],
                    length: bytes.len() as u64,
                    parse: vec![],
                    capture_read: None,
                    release: Default::default(),
                },
            )
            .unwrap();
        writer.summarize().unwrap();
        stored.chain
    };
    let mut config = crate::test_config();
    config.home = home;
    config.tool_dirs.clear();
    config.machine = "test-machine".into();
    config.host = "test".into();
    config.workers = 1;
    let expected_at = config.clock.now().as_millisecond();
    let expected_header = serde_json::json!({
        "db":"state_5.sqlite", "at_ms":expected_at,
        "schema":{"threads":sql},
        "table_metadata":{"threads":{
            "columns":[
                {"cid":0,"name":"id","declared_type":"TEXT","not_null":false,"primary_key":1,"hidden":0},
                {"cid":1,"name":"name","declared_type":"TEXT","not_null":false,"primary_key":0,"hidden":0}
            ], "without_rowid":false
        }},
        "source":{"machine":"test-machine","path":db.to_string_lossy()}
    });
    let expected_suffix_length = serde_json::to_vec(&expected_header).unwrap().len() + 1;
    let mut engine = Engine::new(config, archive).unwrap();
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    assert_eq!(engine.capture.locations[&db].input_id, "stored-database");
    let reads = ReadPool::open(&engine.archive).unwrap();
    let reader = reads.reader().unwrap();
    assert_eq!(
        reader
            .query("SELECT count(*) AS n FROM inputs.input", &[])
            .unwrap()[0]["n"],
        1
    );
    let progress = reader.latest_chain("stored-database").unwrap().unwrap();
    assert_eq!(progress.chain, initial_chain);
    assert_eq!(
        progress.stored,
        (bytes.len() + expected_suffix_length) as u64
    );
    let captured = reader
        .stored_range(
            "stored-database",
            progress.chain,
            0,
            progress.stored,
            &engine.blobs,
        )
        .unwrap();
    // Historical SQL-only metadata receives one current provider header.
    // Its original source-path string remains data, not an input selector.
    assert_eq!(&captured[..bytes.len()], bytes.as_slice());
    let suffix = &captured[bytes.len()..];
    assert_eq!(suffix.len(), expected_suffix_length);
    assert_eq!(suffix.last(), Some(&b'\n'));
    assert_eq!(suffix.iter().filter(|&&byte| byte == b'\n').count(), 1);
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(suffix).unwrap(),
        expected_header
    );
    let known = reader
        .known_watched_input_at("test-machine", db.as_os_str().as_encoded_bytes())
        .unwrap()
        .unwrap();
    assert_eq!(known.input_id, "stored-database");
    assert_eq!(
        known.path_bytes.as_slice(),
        db.as_os_str().as_encoded_bytes()
    );
    assert_eq!(known.chain, Some(initial_chain));
    assert_eq!(
        reader
            .query("SELECT count(*) AS n FROM session", &[])
            .unwrap()[0]["n"],
        1
    );
    let commit = reader.query("SELECT s.id,r.chain,r.commit_number AS committed FROM session_parse r JOIN session s ON s.id=r.session_id JOIN input_key i ON i.pk=r.input_pk WHERE i.id='stored-database'", &[]).unwrap();
    assert_eq!(commit.len(), 1);
    assert_eq!(
        commit[0]["id"],
        "codex:00000000-0000-4000-8000-000000000042"
    );
    assert_eq!(commit[0]["chain"], initial_chain);
    assert!(commit[0]["committed"].as_u64().unwrap() > 0);
    drop(reader);
    let quiet = engine.run_until_idle().unwrap();
    assert!(quiet.errors.is_empty(), "{quiet:?}");
    assert_eq!(quiet.bytes_stored, 0);
    let reader = reads.reader().unwrap();
    assert_eq!(
        reader
            .latest_chain("stored-database")
            .unwrap()
            .unwrap()
            .stored,
        progress.stored
    );
    assert_eq!(reader.query("SELECT s.id,r.chain,r.commit_number AS committed FROM session_parse r JOIN session s ON s.id=r.session_id JOIN input_key i ON i.pk=r.input_pk WHERE i.id='stored-database'", &[]).unwrap(), commit);
}

#[test]
fn a_database_waits_for_the_parse_of_its_stored_rows_and_the_pass_still_ends() {
    let home = polylogue_testkit::ClaudeHome::new();
    let db = home.home.join(".codex/state_5.sqlite");
    std::fs::create_dir_all(db.parent().unwrap()).unwrap();
    rusqlite::Connection::open(&db)
        .unwrap()
        .execute_batch("CREATE TABLE kept(id INTEGER PRIMARY KEY, body TEXT);")
        .unwrap();
    let (mut engine, _lock) = crate::import::tests::engine(&home, 64 << 10);
    let bytes = b"{\"t\":\"kept\"";
    let input = engine.capture.location_id(&db);
    engine
        .writer
        .store_bytes(
            engine.archive.prepare_bytes(bytes.as_slice()).unwrap(),
            Batch {
                input: InputKey {
                    id: input.clone(),
                    format: "codex-database".into(),
                    route: polylogue_model::Route::Live,
                },
                change: Change::First,
                observation: Some(engine.observation(&db, None)),
                continues: false,
                new_blob: None,
                blobs: vec![],
                length: bytes.len() as u64,
                parse: vec![],
                capture_read: None,
                release: Default::default(),
            },
        )
        .unwrap();
    let origin = polylogue_sources::origin::by_name("codex-database").unwrap();
    let mut discovering = Report::default();
    let mut phases = crate::run::Phases::default();
    engine.capture.load(&mut discovering, &mut phases).unwrap();
    engine
        .capture
        .capture_databases(
            &[collect::FoundFile {
                path: db.clone(),
                origin,
            }],
            false,
            &mut discovering,
        )
        .unwrap();
    assert!(engine.capture.deferred_database);
    assert!(
        !engine.capture.captures.pending(),
        "confirmed bytes need their first parse"
    );
    // The stored rows end inside a record: their parse waits for it, and
    // the database, now gone, is not read again in its place.
    std::fs::remove_file(&db).unwrap();
    let parsed = engine.run_until_idle().unwrap();
    assert!(parsed.errors.is_empty(), "{parsed:?}");
    let before = engine
        .reads
        .reader()
        .unwrap()
        .latest_chain(&input)
        .unwrap()
        .unwrap();
    assert_eq!(before.state.parsed_to(), 0);
    assert_eq!(before.state.seen_to(), bytes.len() as u64);
    assert_eq!(before.stored, bytes.len() as u64);
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert!(!pass.more_work);
    assert_eq!(pass.bytes_read, 0);
    assert!(!engine.capture.captures.pending());
    assert_eq!(
        engine
            .reads
            .reader()
            .unwrap()
            .latest_chain(&input)
            .unwrap()
            .unwrap(),
        before
    );
}

#[test]
fn wal_only_change_settles_and_is_captured_without_stamp_suppression() {
    let home = polylogue_testkit::ClaudeHome::new();
    let db = home.home.join(".codex/state_5.sqlite");
    std::fs::create_dir_all(db.parent().unwrap()).unwrap();
    let conn = rusqlite::Connection::open(&db).unwrap();
    conn.execute_batch(
        "PRAGMA journal_mode=WAL;
         CREATE TABLE kept(id INTEGER PRIMARY KEY, body TEXT);
         INSERT INTO kept VALUES (1, 'first');",
    )
    .unwrap();

    let (mut engine, _lock) = crate::import::tests::engine(&home, 64 << 10);
    let first = engine.run_until_idle().unwrap();
    assert!(first.errors.is_empty(), "{first:?}");
    assert!(first.bytes_stored > 0);
    // Once captured at current facts, DatabaseReader reports no check needed.
    assert!(!engine.capture.captures.needs_check(&db));

    // Commit a WAL-only write (no checkpoint, so main file is unchanged).
    conn.execute("INSERT INTO kept VALUES (2, 'second')", [])
        .unwrap();
    assert!(engine.capture.captures.needs_check(&db));

    // First observation records the new WAL facts as settling (defers read).
    let settling = engine.run_until_idle().unwrap();
    assert!(settling.errors.is_empty(), "{settling:?}");
    assert_eq!(settling.bytes_stored, 0);
    // DatabaseReader still knows the DB has not been captured at these facts.
    assert!(engine.capture.captures.needs_check(&db));

    // Second observation sees the same quiet WAL facts and captures the row.
    let captured = engine.run_until_idle().unwrap();
    assert!(captured.errors.is_empty(), "{captured:?}");
    assert!(captured.bytes_stored > 0);
    assert!(!engine.capture.captures.needs_check(&db));
}

#[test]
fn newly_discovered_database_checks_only_itself_beside_unchanged_neighbor() {
    let home = polylogue_testkit::ClaudeHome::new();
    let db1 = home.home.join(".codex/state_5.sqlite");
    std::fs::create_dir_all(db1.parent().unwrap()).unwrap();
    rusqlite::Connection::open(&db1)
        .unwrap()
        .execute_batch("CREATE TABLE kept(id INTEGER PRIMARY KEY, body TEXT); INSERT INTO kept VALUES (1, 'a');")
        .unwrap();

    let (mut engine, _lock) = crate::import::tests::engine(&home, 64 << 10);
    let first = engine.run_until_idle().unwrap();
    assert!(first.errors.is_empty(), "{first:?}");
    assert!(!engine.capture.captures.needs_check(&db1));

    // Add a second database beside the unchanged one.
    let db2 = home.home.join(".codex/state_6.sqlite");
    rusqlite::Connection::open(&db2)
        .unwrap()
        .execute_batch("CREATE TABLE kept(id INTEGER PRIMARY KEY, body TEXT); INSERT INTO kept VALUES (1, 'b');")
        .unwrap();
    assert!(!engine.capture.captures.needs_check(&db1));
    assert!(engine.capture.captures.needs_check(&db2));

    let second = engine.run_until_idle().unwrap();
    assert!(second.errors.is_empty(), "{second:?}");
    // Only the new database was seen/read by the worker.
    assert_eq!(second.inputs_seen, 1);
    assert!(!engine.capture.captures.needs_check(&db1));
    assert!(!engine.capture.captures.needs_check(&db2));
}

#[test]
fn forgotten_failed_database_is_checked_again_without_another_edit() {
    let home = polylogue_testkit::ClaudeHome::new();
    let db = home.home.join(".codex/state_5.sqlite");
    std::fs::create_dir_all(db.parent().unwrap()).unwrap();
    let conn = rusqlite::Connection::open(&db).unwrap();
    conn.execute_batch(
        "CREATE TABLE kept(id INTEGER PRIMARY KEY, body TEXT);
         INSERT INTO kept VALUES (1, 'a');",
    )
    .unwrap();

    let (mut engine, _lock) = crate::import::tests::engine(&home, 64 << 10);
    let first = engine.run_until_idle().unwrap();
    assert!(first.errors.is_empty(), "{first:?}");
    assert!(!engine.capture.captures.needs_check(&db));

    // Edit the database, then simulate a failed write that called
    // DatabaseReader::forget(&db) before any new observation committed.
    conn.execute("INSERT INTO kept VALUES (2, 'b')", [])
        .unwrap();
    engine.capture.captures.reader.as_mut().unwrap().forget(&db);
    assert!(engine.capture.captures.needs_check(&db));

    // Without any further source edit, the next pass recalls the earlier
    // committed facts, sees the newer file facts, and captures row 2.
    let retry = engine.run_until_idle().unwrap();
    assert!(retry.errors.is_empty(), "{retry:?}");
    assert_eq!(retry.inputs_seen, 1);
    assert!(retry.bytes_stored > 0);
    assert!(!engine.capture.captures.needs_check(&db));
}

/// While capture is held for a new index only the results of what runs
/// are taken. A tool-database read that ended is one of them: left
/// untaken it would count as running, and the new index waits for it.
#[test]
fn a_database_read_that_ended_is_taken_with_the_results() {
    let home = polylogue_testkit::ClaudeHome::new();
    let db = home.home.join(".codex/state_5.sqlite");
    std::fs::create_dir_all(db.parent().unwrap()).unwrap();
    let conn = rusqlite::Connection::open(&db).unwrap();
    conn.execute_batch(
        "CREATE TABLE kept(id INTEGER PRIMARY KEY, body TEXT); INSERT INTO kept(body) VALUES ('one');",
    )
    .unwrap();
    let (mut engine, _lock) = crate::import::tests::engine(&home, 64 << 10);
    let first = engine.run_until_idle().unwrap();
    assert!(first.errors.is_empty(), "{:?}", first.errors);
    conn.execute_batch("INSERT INTO kept(body) VALUES ('two');")
        .unwrap();
    let mut report = Report::default();
    engine
        .capture
        .capture_databases(&[], true, &mut report)
        .unwrap();
    assert!(engine.capture.captures.pending(), "a read began");
    let deadline = Instant::now() + Duration::from_secs(30);
    while engine.capture.captures.pending() {
        assert!(
            Instant::now() < deadline,
            "the read that ended was never taken"
        );
        std::thread::sleep(Duration::from_millis(5));
        engine.capture.take_results(&mut report);
    }
    assert!(report.errors.is_empty(), "{:?}", report.errors);
}
