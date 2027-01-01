use super::*;
use crate::source::ArchiveSchema;

#[test]
fn an_unindexed_archive_reopens_without_a_new_evidence_commit() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("home");
    let path = crate::paths::HomePaths::of(&root).inputs_db();
    drop(Archive::open_or_create(&root).unwrap());
    let state = |conn: &Connection| {
        (
            crate::meta_get(conn, "commit_number").unwrap().unwrap(),
            conn.pragma_query_value(None, "user_version", |row| row.get::<_, u32>(0))
                .unwrap(),
        )
    };
    let conn = Connection::open(&path).unwrap();
    let before = state(&conn);
    conn.execute_batch("DROP INDEX extent_long_end").unwrap();
    drop(conn);
    let mut steps = Vec::new();
    drop(
        Archive::open_with_catalog(&root, polylogue_model::Catalog::builtin_shared(), |step| {
            steps.push(step)
        })
        .unwrap(),
    );
    assert!(steps.contains(&"indexing long extents"));
    let conn = Connection::open(&path).unwrap();
    assert_eq!(state(&conn), before);
    conn.execute_batch("DROP INDEX extent_long_end").unwrap();
}

#[test]
fn opening_a_fresh_archive_reports_initial_index_setup_separately() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("archive");
    let mut steps = Vec::new();
    {
        let (_archive, _lock) =
            Archive::open_with_catalog(&root, polylogue_model::Catalog::builtin_shared(), |step| {
                steps.push(step)
            })
            .unwrap();
    }
    assert!(steps.contains(&"indexing long extents"));
    let first_index = [
        "opening and checking the installed index reader",
        "creating an empty index",
        "enabling the empty index's write-ahead log",
        "installing the empty index",
    ];
    assert!(
        steps
            .windows(first_index.len())
            .any(|window| window == first_index),
        "{steps:?}"
    );

    steps.clear();
    let (_archive, _lock) =
        Archive::open_with_catalog(&root, polylogue_model::Catalog::builtin_shared(), |step| {
            steps.push(step)
        })
        .unwrap();
    assert!(!steps.contains(&"indexing long extents"));
    let installed = [
        "opening and checking the installed search files",
        "opening the installed index writer",
        "checking the installed index groups",
    ];
    assert!(
        steps
            .windows(installed.len())
            .any(|window| window == installed),
        "{steps:?}"
    );
    assert!(!steps.contains(&"creating an empty index"), "{steps:?}");
}

/// On a file system with the flag, everything new in a home is without
/// copy-on-write except `authored.db`, which keeps its checksums.
#[test]
fn a_new_home_keeps_checksums_for_what_people_wrote() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("home");
    let (archive, _lock) = Archive::open_or_create(&root).unwrap();
    let off = |path: &Path| {
        let listed = std::process::Command::new("lsattr")
            .arg("-d")
            .arg(path)
            .output();
        let flags = listed.ok().filter(|output| output.status.success())?;
        let flags = String::from_utf8(flags.stdout).unwrap();
        Some(flags.split_whitespace().next()?.contains('C'))
    };
    if off(&root) != Some(true) {
        return; // Not btrfs, or without its tools.
    }
    assert_eq!(off(&archive.paths.inputs_db()), Some(true));
    assert_eq!(off(&archive.paths.authored_db()), Some(false));
}

/// A new home: `archive.json` names every archive file, and every file and
/// the index record the archive's identity.
#[test]
fn a_new_home_creates_every_archive_file_under_one_identity() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("home");
    let (archive, _lock) = Archive::open_or_create(&root).unwrap();
    let json = metadata::read(&archive.paths).unwrap().unwrap();
    assert_eq!(json.mode, Mode::Standalone);
    for file in schema::ARCHIVE_FILES {
        assert!(json.files.contains(&file.schema));
        let conn = Connection::open_in_memory().unwrap();
        crate::source::attach(&conn, &archive.paths, &[file.schema]).unwrap();
        let id: String = conn
            .query_row(
                &format!(
                    "SELECT value FROM {}.meta WHERE key='archive_id'",
                    file.schema.name()
                ),
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(id, json.archive_id.0, "{}", file.schema.name());
        assert_eq!(crate::source::commit_number(&conn, file.schema).unwrap(), 0);
        let mode: String = conn
            .query_row(
                &format!("PRAGMA {}.journal_mode", file.schema.name()),
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(mode, "wal", "{}", file.schema.name());
        // Byte 20 of the header: bytes reserved at the end of each page.
        let header = fs::read(file.schema.path(&archive.paths)).unwrap();
        assert_eq!(
            i32::from(header[20]),
            schema::archive_file::RESERVED_PAGE_BYTES,
            "{}",
            file.schema.name()
        );
    }
    assert!(archive.paths.segments_dir().is_dir());
    let index = open_read(&archive.index_db()).unwrap();
    assert_eq!(
        crate::meta_get(&index, crate::index::file::ARCHIVE_ID)
            .unwrap()
            .as_deref(),
        Some(json.archive_id.0.as_str())
    );
    assert!(archive.index_state().unwrap().serves());
}

/// A file `archive.json` records that is gone is refused, and nothing is made
/// in its place; a file it does not record yet (a first open that stopped
/// before recording it) is created.
#[test]
fn each_archive_file_absent_is_refused_unless_never_recorded() {
    for file in schema::ARCHIVE_FILES {
        let schema = file.schema;
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("home");
        let paths = crate::paths::HomePaths::of(&root);
        drop(Archive::open_or_create(&root).unwrap());
        for suffix in ["", "-wal", "-shm"] {
            if let Err(error) = fs::remove_file(crate::index::file::with_suffix(
                &schema.path(&paths),
                suffix,
            )) {
                assert_eq!(
                    error.kind(),
                    std::io::ErrorKind::NotFound,
                    "removing test database file: {error}"
                );
            }
        }
        let refused = Archive::open_or_create(&root).unwrap_err().to_string();
        assert!(
            refused.contains(&format!(
                "archive.json names {}.db, but the file is missing",
                schema.name()
            )),
            "{refused}"
        );
        assert!(!schema.path(&paths).exists());

        let mut json = metadata::read(&paths).unwrap().unwrap();
        json.files.remove(&schema);
        metadata::write(&paths, &json).unwrap();
        drop(Archive::open_or_create(&root).unwrap());
        assert!(schema.path(&paths).exists());
        let json = metadata::read(&paths).unwrap().unwrap();
        assert!(json.files.contains(&schema));
    }
}

#[test]
fn open_refuses_mode_mismatch_before_creating_files() {
    fn files(root: &Path) -> Vec<(PathBuf, Vec<u8>)> {
        let mut result = Vec::new();
        for entry in fs::read_dir(root).unwrap() {
            let entry = entry.unwrap();
            if entry.file_type().unwrap().is_dir() {
                result.extend(files(&entry.path()));
            } else {
                result.push((entry.path(), fs::read(entry.path()).unwrap()));
            }
        }
        result.sort();
        result
    }
    // An archive recorded as primary: this version opens it in no mode.
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("archive");
    fs::create_dir_all(root.join("archive")).unwrap();
    fs::write(
        root.join("archive/archive.json"),
        "{\"polylogue_archive\":1,\"mode\":\"primary\",\
         \"archive_id\":\"0123456789abcdef0123456789abcdef\",\"files\":[]}\n",
    )
    .unwrap();
    let before = files(&root);
    let expected = format!(
        "archive {} is primary, but configuration requests standalone; select its recorded mode or another archive",
        root.display()
    );
    assert_eq!(
        Archive::open_or_create(&root).unwrap_err().to_string(),
        expected
    );
    // The lock file is the only thing the refused open leaves.
    let after: Vec<_> = files(&root)
        .into_iter()
        .filter(|(path, _)| path != &root.join("lock"))
        .collect();
    assert_eq!(after, before);
}

#[test]
fn a_segment_log_without_its_record_is_refused_and_left_as_it_is() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("archive");
    let paths = crate::paths::HomePaths::of(&root);
    {
        let (_archive, _lock) = Archive::open_or_create(&root).unwrap();
    }
    for suffix in ["", "-wal", "-shm"] {
        if let Err(error) =
            fs::remove_file(crate::index::file::with_suffix(&paths.inputs_db(), suffix))
        {
            assert_eq!(
                error.kind(),
                std::io::ErrorKind::NotFound,
                "removing test database file: {error}"
            );
        }
    }
    let segment = paths.segment(1);
    fs::write(&segment, b"synthetic stored bytes").unwrap();
    let refused = Archive::open_or_create(&root).unwrap_err().to_string();
    assert_eq!(
        refused,
        format!(
            "archive {} has segments but no inputs.db; put archive/ back from the backup it was taken with",
            root.display()
        )
    );
    assert!(!paths.inputs_db().exists());
    assert_eq!(fs::read(&segment).unwrap(), b"synthetic stored bytes");

    // An archive whose first open stopped before it recorded inputs.db and
    // before any bytes were stored opens.
    fs::remove_file(&segment).unwrap();
    let mut json = metadata::read(&paths).unwrap().unwrap();
    json.files.remove(&ArchiveSchema::Inputs);
    metadata::write(&paths, &json).unwrap();
    Archive::open_or_create(&root).unwrap();
}

#[test]
fn a_new_archive_records_standalone_mode() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let json: serde_json::Value =
        serde_json::from_slice(&fs::read(archive.paths.archive_json()).unwrap()).unwrap();
    assert_eq!(json["mode"], "standalone");
}

#[test]
fn a_second_open_is_refused_while_the_lock_is_held() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("a");
    let (_archive, _lock) = Archive::open_or_create(&root).unwrap();
    assert!(matches!(
        Archive::open_or_create(&root),
        Err(StoreError::Locked { .. })
    ));
    drop(_lock);
    Archive::open_or_create(&root).unwrap();
}

#[test]
fn a_write_connection_limits_the_log_file_it_keeps() {
    let dir = tempfile::tempdir().unwrap();
    let conn = open_write(&dir.path().join("x.db"), cache::SETUP).unwrap();
    let limit: i64 = conn
        .query_row("PRAGMA journal_size_limit", [], |row| row.get(0))
        .unwrap();
    assert_eq!(limit, 64 * 1024 * 1024);
}

#[test]
fn a_refused_open_names_the_pid_of_the_holder() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("a");
    let (_archive, _lock) = Archive::open_or_create(&root).unwrap();
    let Err(StoreError::Locked { holder, .. }) = Archive::open_or_create(&root) else {
        panic!("the second open must be refused");
    };
    assert_eq!(holder, Some(std::process::id()));
}

/// A refused archive file is left byte for byte as it was, in its own
/// journal mode: the file is inspected before it is switched to WAL.
#[test]
fn an_archive_file_newer_or_of_another_format_or_shape_is_refused_and_left_as_it_is() {
    let mut cases = Vec::new();
    for file in schema::ARCHIVE_FILES {
        cases.push((
            file,
            format!("PRAGMA user_version = {}", file.version() + 1),
            "newer",
        ));
        cases.push((file, "PRAGMA application_id = 7".to_owned(), "other"));
    }
    cases.push((&schema::INPUTS, "DROP TABLE revision".to_owned(), "differs"));
    for (file, change, expected) in cases {
        let schema = file.schema;
        let dir = tempfile::tempdir().unwrap();
        let (archive, lock) = Archive::open_or_create(dir.path()).unwrap();
        drop(lock);
        let path = schema.path(&archive.paths);
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch(&change).unwrap();
        // A rollback-journal file, as a backup copy can be: the refusal must
        // come before anything switches it to WAL.
        let mode: String = conn
            .query_row("PRAGMA journal_mode=delete", [], |r| r.get(0))
            .unwrap();
        assert_eq!(mode, "delete");
        drop(conn);
        let before = fs::read(&path).unwrap();
        let error = Archive::open_or_create(dir.path()).unwrap_err();
        let name = schema.name();
        let refused = match expected {
            "newer" => matches!(
                error,
                StoreError::NewerSchema { database, found, current }
                    if database == name && current == file.version() && found == current + 1
            ),
            "other" => {
                matches!(error, StoreError::OtherFormat { database, .. } if database == name)
            }
            _ => matches!(error, StoreError::SchemaDiffers { database, .. } if database == name),
        };
        assert!(refused, "{name} {change}: {error}");
        assert_eq!(fs::read(&path).unwrap(), before, "{name} {change}");
        assert!(
            !crate::index::file::with_suffix(&path, "-wal").exists(),
            "{name} {change}"
        );
        // The refusal released the lock: a second try gets the same answer.
        assert_eq!(
            Archive::open_or_create(dir.path()).unwrap_err().to_string(),
            error.to_string()
        );
    }
}

#[test]
fn an_exhausted_counter_refuses_instead_of_reusing_a_position() {
    let mut conn = Connection::open_in_memory().unwrap();
    conn.execute_batch("CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT NOT NULL); INSERT INTO meta VALUES ('commit_number','18446744073709551615')").unwrap();
    let tx = conn.transaction().unwrap();
    let error = bump_counter(&tx).unwrap_err().to_string();
    assert!(error.starts_with("commit number exhausted"), "{error}");
    assert_eq!(
        tx.query_row("SELECT value FROM meta", [], |r| r.get::<_, String>(0))
            .unwrap(),
        "18446744073709551615"
    );
}

mod hash_order;

#[test]
fn a_stopped_process_resumes_its_committed_parse_positions() {
    const CHILD: &str = "POLYLOGUE_TEST_BUILD_RESUME";
    if let Some(path) = std::env::var_os(CHILD) {
        let (archive, _lock) = Archive::open_or_create(Path::new(&path)).unwrap();
        // Committed positions survive a lost process (docs/architecture.md,
        // Durability).
        let writer = crate::Writer::start(&archive).unwrap();
        let output = polylogue_model::Output {
            sessions: vec![polylogue_model::Session::new(
                crate::fixture::writer::sid("resume"),
                polylogue_model::SessionKind::Main,
            )],
            messages: vec![polylogue_model::MessageRow {
                response: None,
                page_text: false,
                id_kind: polylogue_model::IdKind::Native,
                offset: 0,
                end: 1,
                message: crate::fixture::writer::prose("resume", 0, 1, "kept message").remove(0),
                attributes: Default::default(),
            }],
            ..Default::default()
        };
        let mut batch =
            crate::fixture::writer::step("resume-input", "claude-code", "/synthetic", output, 0, 1);
        let mut raw = batch.clone();
        raw.parse.clear();
        let bytes = archive.prepare_bytes(&b"r\n"[..]).unwrap();
        let stored = writer.store_bytes(bytes, raw).unwrap();
        batch.change = crate::Change::Reparse {
            chain: stored.chain,
        };
        batch.observation = None;
        writer.send(batch).unwrap();
        let report = writer.flush().unwrap();
        assert!(report.errors.is_empty(), "{report:?}");
        // Exit without dropping the writer, as a stopped process does.
        std::process::exit(0);
    }
    let dir = tempfile::tempdir().unwrap();
    let status = polylogue_sandbox::die_with_parent(&mut std::process::Command::new(
        std::env::current_exe().unwrap(),
    ))
    .args([
        "--exact",
        "archive::tests::a_stopped_process_resumes_its_committed_parse_positions",
        "--nocapture",
    ])
    .env(CHILD, dir.path())
    .status()
    .unwrap();
    assert!(status.success());
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let pool = crate::ReadPool::open(&archive).unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(reader.status().unwrap().totals.unwrap().messages, 1);
    let position = reader.latest_chain("resume-input").unwrap().unwrap();
    assert_eq!(position.state.parsed_to(), 2);
    drop(reader);
    let writer = crate::Writer::start(&archive).unwrap();
    writer.summarize().unwrap();
    drop(writer);
    let index = open_read(&archive.index_db()).unwrap();
    assert_eq!(
        schema::groups::check_groups(&index).unwrap(),
        schema::groups::GroupCheck::Current
    );
}

/// A group whose rule version moved is dropped, recreated empty and queued
/// with the groups that depend on it; the other groups keep their rows and
/// the index keeps serving.
#[test]
fn a_moved_group_rule_recomputes_only_that_group() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, lock) = Archive::open_or_create(dir.path()).unwrap();
    let index = open_write(&archive.index_db(), cache::SETUP).unwrap();
    index
        .execute_batch(
            "INSERT INTO input_key(pk, id) VALUES (1, 'synthetic');
             INSERT INTO directory_statement(path, input_pk, chain, position, was)
               VALUES ('/synthetic/repo', 1, 0, 0, 'checkout');
             INSERT INTO catch_up_order(input, format, observed_at)
               VALUES ('synthetic', 'synthetic-format', 1);
             INSERT INTO meta VALUES ('index-marker', 'present');",
        )
        .unwrap();
    let generation = crate::meta_get(&index, "index_instance").unwrap();
    let mut versions: serde_json::Value =
        serde_json::from_str(&crate::meta_get(&index, "group_versions").unwrap().unwrap()).unwrap();
    versions["capture_facts"]["rule"] = 0.into();
    crate::meta_set(&index, "group_versions", versions.to_string()).unwrap();
    drop(index);
    drop(lock);

    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let index = open_read(&archive.index_db()).unwrap();
    let count = |sql: &str| index.query_row(sql, [], |r| r.get::<_, i64>(0)).unwrap();
    assert_eq!(count("SELECT count(*) FROM catch_up_order"), 0);
    assert_eq!(count("SELECT count(*) FROM directory_statement"), 1);
    assert_eq!(count("SELECT count(*) FROM input_key"), 1);
    assert_eq!(
        crate::meta_get(&index, schema::groups::RECOMPUTE_QUEUE)
            .unwrap()
            .as_deref(),
        Some("[\"capture_facts\"]")
    );
    for (key, expected) in [
        ("index-marker", Some("present".to_owned())),
        ("index_instance", generation),
    ] {
        assert_eq!(crate::meta_get(&index, key).unwrap(), expected, "{key}");
    }
    assert_eq!(
        schema::groups::check_groups(&index).unwrap(),
        schema::groups::GroupCheck::Current
    );
    assert!(archive.index_state().unwrap().serves());
}

#[test]
fn opening_clears_prepared_output_left_by_a_stop() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, lock) = Archive::open_or_create(dir.path()).unwrap();
    let output = archive.staging_dir().join("unfinished-output");
    std::fs::write(&output, b"synthetic prepared output").unwrap();
    drop(lock);
    let (_archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    assert!(!output.exists());
}

/// Readers that take a snapshot after each commit and finish before the
/// next keep the automatic checkpoint from ever starting the log over; the
/// writer's restart between transactions holds the log near its limit.
#[test]
fn the_log_stays_near_its_limit_while_readers_follow_every_commit() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("log.db");
    let mut writer = open_write(&path, cache::SETUP).unwrap();
    writer
        .execute_batch("CREATE TABLE row(n INTEGER PRIMARY KEY, body BLOB)")
        .unwrap();
    let reader = open_read(&path).unwrap();
    let page: u64 = writer
        .query_row("PRAGMA page_size", [], |r| r.get::<_, i64>(0))
        .unwrap() as u64;
    let limit = 64;
    let wait = std::time::Duration::from_millis(100);
    let log = dir.path().join("log.db-wal");
    let mut largest = 0;
    let mut restarts = 0;
    for n in 0..400 {
        // A reader that started after the last commit is still reading as
        // the next transaction begins.
        reader.execute_batch("BEGIN").unwrap();
        reader
            .query_row("SELECT count(*) FROM row", [], |r| r.get::<_, i64>(0))
            .unwrap();
        writer
            .execute("INSERT INTO row(n, body) VALUES (?1, zeroblob(8192))", [n])
            .unwrap();
        reader.execute_batch("COMMIT").unwrap();
        if restart_full_log(&mut writer, "main", &path, limit, wait).unwrap() {
            restarts += 1;
        }
        largest = largest.max(std::fs::metadata(&log).unwrap().len());
    }
    // One commit past the limit at most: the log header, then frames of a
    // page header plus a page each.
    let frames = limit as u64 + 8;
    assert!(
        largest <= 32 + frames * (24 + page),
        "the log reached {largest} bytes"
    );
    assert!(restarts > 0);
    let rows: i64 = writer
        .query_row("SELECT count(*) FROM row", [], |r| r.get(0))
        .unwrap();
    assert_eq!(rows, 400);
}

/// A reader still in the log keeps it: the restart gives up after its wait
/// and the next one, after the reader finished, starts it over.
#[test]
fn a_log_in_use_is_kept_until_its_reader_finishes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("log.db");
    let mut writer = open_write(&path, cache::SETUP).unwrap();
    writer
        .execute_batch("CREATE TABLE row(n INTEGER PRIMARY KEY, body BLOB)")
        .unwrap();
    writer
        .execute("INSERT INTO row(n, body) VALUES (1, zeroblob(65536))", [])
        .unwrap();
    let reader = open_read(&path).unwrap();
    reader.execute_batch("BEGIN").unwrap();
    reader
        .query_row("SELECT count(*) FROM row", [], |r| r.get::<_, i64>(0))
        .unwrap();
    writer
        .execute("INSERT INTO row(n, body) VALUES (2, zeroblob(65536))", [])
        .unwrap();
    let log = dir.path().join("log.db-wal");
    let before = std::fs::metadata(&log).unwrap().len();
    let wait = std::time::Duration::from_millis(50);
    assert!(!restart_full_log(&mut writer, "main", &path, 4, wait).unwrap());
    assert_eq!(std::fs::metadata(&log).unwrap().len(), before);
    reader.execute_batch("COMMIT").unwrap();
    assert!(restart_full_log(&mut writer, "main", &path, 4, wait).unwrap());
    assert_eq!(std::fs::metadata(&log).unwrap().len(), 0);
    let rows: i64 = reader
        .query_row("SELECT count(*) FROM row", [], |r| r.get(0))
        .unwrap();
    assert_eq!(rows, 2);
}

#[test]
fn runtime_connections_leave_committed_wal_for_reopen_while_setup_finishes_it() {
    for reader_last in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("wal.db");
        let log = dir.path().join("wal.db-wal");
        let writer = open_runtime_writer(&path, cache::SETUP).unwrap();
        writer.pragma_update(None, "synchronous", "full").unwrap();
        writer
            .execute_batch("CREATE TABLE durable(value INTEGER); INSERT INTO durable VALUES(42)")
            .unwrap();
        let before = fs::read(&log).unwrap();
        assert!(!before.is_empty());
        let reader = reader_last.then(|| open_read(&path).unwrap());
        if let Some(reader) = &reader {
            assert_eq!(
                reader
                    .query_row("SELECT value FROM durable", [], |row| row.get::<_, i64>(0))
                    .unwrap(),
                42
            );
        }
        drop(writer);
        drop(reader);
        assert_eq!(fs::read(&log).unwrap(), before);
        let reader = open_read(&path).unwrap();
        assert_eq!(
            reader
                .query_row("SELECT value FROM durable", [], |row| row.get::<_, i64>(0))
                .unwrap(),
            42
        );
        drop(reader);
        assert_eq!(fs::read(&log).unwrap(), before);
        let setup = open_write(&path, cache::SETUP).unwrap();
        assert_eq!(
            setup
                .query_row("SELECT value FROM durable", [], |row| row.get::<_, i64>(0))
                .unwrap(),
            42
        );
        drop(setup);
        match fs::metadata(&log) {
            Ok(metadata) => assert_eq!(metadata.len(), 0),
            Err(error) => assert_eq!(error.kind(), std::io::ErrorKind::NotFound),
        }
        assert_eq!(
            open_read(&path)
                .unwrap()
                .query_row("SELECT value FROM durable", [], |row| row.get::<_, i64>(0))
                .unwrap(),
            42
        );
    }
}

/// Opening an archive checks every archive file on a connection of its own;
/// closing it leaves a serving archive's committed log in place, for the
/// writers' own checkpoints.
#[test]
fn serving_archive_setup_keeps_committed_wal_until_normal_checkpoint() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("archive");
    let paths = crate::paths::HomePaths::of(&root);
    let path = paths.inputs_db();
    let log = crate::index::file::with_suffix(&path, "-wal");
    let key = "fixture_wal_commit";
    let read = |path: &Path| crate::meta_get(&open_read(path).unwrap(), key).unwrap();
    let set = |writer: &mut Connection, value: &str| {
        let tx = writer.transaction().unwrap();
        tx.execute(
            "INSERT INTO inputs.meta(key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            [key, value],
        )
        .unwrap();
        crate::snapshot_lock::commit(tx, &paths, ArchiveSchema::Inputs).unwrap();
    };
    drop(Archive::open_or_create(&root).unwrap());
    let checkpointed = fs::read(&path).unwrap();
    {
        let (archive, _lock) = Archive::open_or_create(&root).unwrap();
        let mut writer = open_archive_writer(&archive, ArchiveSchema::Inputs).unwrap();
        set(&mut writer, "committed");
    }
    let pending = fs::read(&log).unwrap();
    assert!(!pending.is_empty());
    assert_eq!(fs::read(&path).unwrap(), checkpointed);

    for _ in 0..2 {
        let (_archive, _lock) = Archive::open_or_create(&root).unwrap();
        assert_eq!(read(&path).as_deref(), Some("committed"));
        assert!(
            fs::read(&log).unwrap() == pending,
            "setup leaves the existing WAL"
        );
        assert_eq!(fs::read(&path).unwrap(), checkpointed);
    }

    // A stopped file copy keeps the database and its log together.
    let copy = dir.path().join("copy");
    fs::create_dir(&copy).unwrap();
    let copied = copy.join("inputs.db");
    fs::copy(&path, &copied).unwrap();
    fs::copy(&log, copy.join("inputs.db-wal")).unwrap();
    assert_eq!(read(&copied).as_deref(), Some("committed"));

    let (archive, lock) = Archive::open_or_create(&root).unwrap();
    let mut writer = open_archive_writer(&archive, ArchiveSchema::Inputs).unwrap();
    // Exercise the idle writer's byte limit at and just past the boundary
    // without padding the fixture to the production log size.
    let bytes = pending.len() as i64;
    let wait = std::time::Duration::ZERO;
    assert!(!restart_log_over(&mut writer, "inputs", &path, bytes, wait).unwrap());
    assert_eq!(fs::read(&log).unwrap(), pending);
    assert!(restart_log_over(&mut writer, "inputs", &path, bytes - 1, wait).unwrap());
    assert_eq!(fs::metadata(&log).unwrap().len(), 0);
    assert_eq!(read(&path).as_deref(), Some("committed"));

    set(&mut writer, "later commit");
    drop(writer);
    drop(lock);
    assert!(fs::metadata(&log).unwrap().len() > 0);
    assert_eq!(read(&path).as_deref(), Some("later commit"));
}

/// Readers of the index never write: every connection they get is read-only.
#[test]
fn index_readers_are_read_only() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let direct = archive.open_index_read().unwrap();
    assert!(direct.is_readonly(rusqlite::MAIN_DB).unwrap());
    assert!(direct.execute("DELETE FROM meta", []).is_err());
    let pool = crate::ReadPool::open(&archive).unwrap();
    let reader = pool.reader().unwrap();
    assert!(
        reader
            .conn()
            .unwrap()
            .is_readonly(rusqlite::MAIN_DB)
            .unwrap()
    );
    assert!(reader.query("DELETE FROM meta RETURNING key", &[]).is_err());
}

#[test]
fn failed_database_open_keeps_exclusive_ownership_until_release() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let mut lock = Archive::begin_open(root, polylogue_model::Catalog::builtin_shared()).unwrap();
    let scratch = crate::paths::HomePaths::of(root).scratch_dir();
    fs::write(&scratch, b"obstruct scratch setup").unwrap();
    assert!(lock.open(|_| {}).is_err());
    fs::remove_file(&scratch).unwrap();
    assert!(matches!(
        Archive::open_or_create(root),
        Err(StoreError::Locked { .. })
    ));
    drop(lock);
    Archive::open_or_create(root).unwrap();
}
