use super::*;
use crate::fixture::changes::PreparedBatch;
use crate::{Batch, Change, ReadPool, Writer};

struct Test {
    dir: tempfile::TempDir,
    archive: Archive,
    lock: Option<crate::ArchiveLock>,
    writer: Writer,
    db: PathBuf,
    input: InputKey,
    observation: Observation,
    length: u64,
}
impl Test {
    fn new(sql: &str) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("source.sqlite");
        Connection::open(&db).unwrap().execute_batch(sql).unwrap();
        let (archive, lock) = Archive::open_or_create(&dir.path().join("archive")).unwrap();
        let writer = Writer::start(&archive).unwrap();
        Self {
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
            dir,
            archive,
            lock: Some(lock),
            writer,
            db,
            input: InputKey {
                id: "synthetic-db".into(),
                format: "codex-database".into(),
                route: polylogue_model::Route::Live,
            },
            length: 0,
        }
    }
    fn capture(
        &mut self,
        reader: &mut DatabaseReader,
    ) -> Result<Option<ReadReport>, DatabaseError> {
        let archive = &self.archive;
        let input = &self.input;
        let observation = &self.observation;
        let writer = &self.writer;
        let mut length = self.length;
        // As the engine's database reader does: recall the last read, decide
        // from file facts, then read.
        reader.recall(&self.db, archive, input, observation)?;
        let Some(due) = reader.observe(&self.db) else {
            return Ok(None);
        };
        let result = reader.read(
            &self.db,
            archive,
            input,
            observation,
            due,
            |bytes, observation| {
                let first = length == 0;
                length += bytes.len() as u64;
                let files = if bytes.is_empty() {
                    Vec::new()
                } else {
                    vec![archive.prepare_bytes(bytes.as_slice())?]
                };
                let batch = Batch {
                    input: input.clone(),
                    change: if first {
                        Change::First
                    } else if !bytes.is_empty() {
                        Change::Appended {
                            from: length - bytes.len() as u64,
                        }
                    } else {
                        Change::Unchanged
                    },
                    observation: Some(observation.clone()),
                    length,
                    parse: Vec::new(),
                    release: Default::default(),
                };
                for done in writer.store_group(vec![PreparedBatch::new(batch, files)])? {
                    done?;
                }
                Ok(())
            },
        );
        self.length = length;
        let done = result?;
        reader.acknowledged(&self.db)?;
        Ok(Some(done))
    }
    /// Appends `bytes` to the stored chain as they are, as a write that
    /// stopped inside a record would have left them.
    fn append_raw(&mut self, bytes: &[u8]) {
        let file = self.archive.prepare_bytes(bytes).unwrap();
        let from = self.length;
        self.length += bytes.len() as u64;
        let batch = Batch {
            input: self.input.clone(),
            change: Change::Appended { from },
            observation: None,
            length: self.length,
            parse: Vec::new(),
            release: Default::default(),
        };
        for done in self
            .writer
            .store_group(vec![PreparedBatch::new(batch, vec![file])])
            .unwrap()
        {
            done.unwrap();
        }
    }
    fn stored(&self) -> Vec<u8> {
        let pool = ReadPool::open(&self.archive).unwrap();
        let reader = pool.reader().unwrap();
        let p = reader.latest_chain(&self.input.id).unwrap().unwrap();
        reader
            .stored_chain(&self.input.id, p.chain, p.stored)
            .unwrap()
            .read_range(&self.archive.blobs().unwrap(), 0, p.stored)
            .unwrap()
    }
    fn delete_cache(&self) {
        let path = self.archive.paths.tool_database_comparison();
        for suffix in ["", "-journal"] {
            let mut name = path.as_os_str().to_owned();
            name.push(suffix);
            if let Err(error) = fs::remove_file(PathBuf::from(name)) {
                assert_eq!(
                    error.kind(),
                    std::io::ErrorKind::NotFound,
                    "removing test database file: {error}"
                );
            }
        }
    }
    /// Whether the comparison cache holds an entry for the input.
    fn cached(&self) -> bool {
        let path = self.archive.paths.tool_database_comparison();
        path.exists()
            && Connection::open(path)
                .unwrap()
                .query_row(
                    "SELECT count(*) FROM dump WHERE input=?1",
                    [&self.input.id],
                    |r| r.get::<_, i64>(0),
                )
                .unwrap_or(0)
                > 0
    }
    /// The stored records; a line that is not one (a cut record) is left out.
    fn lines(&self) -> Vec<Value> {
        self.stored()
            .split(|b| *b == b'\n')
            .filter_map(|l| serde_json::from_slice(l).ok())
            .collect()
    }
    fn sql(&self, sql: &str) {
        Connection::open(&self.db)
            .unwrap()
            .execute_batch(sql)
            .unwrap();
    }
}
#[test]
fn changed_deleted_and_dropped_rows_keep_their_records_without_an_export_file() {
    let mut t = Test::new(
        "CREATE TABLE threads(id TEXT PRIMARY KEY,title TEXT,data BLOB,n REAL); CREATE TABLE notes(body TEXT); INSERT INTO threads VALUES('a','first',x'00ff',1.5),('b','second',NULL,NULL); INSERT INTO notes VALUES('kept');",
    );
    let mut reader = DatabaseReader::default();
    assert_eq!(t.capture(&mut reader).unwrap().unwrap().changed, 3);
    let rows = t.lines();
    assert_eq!(rows[0]["source"]["machine"], "test-machine");
    assert!(
        rows.iter()
            .any(|row| row["r"]["data"]["base64"] == "AP8=" && row["r"]["n"] == 1.5)
    );
    assert!(t.capture(&mut reader).unwrap().is_none());
    t.sql("UPDATE threads SET title='renamed' WHERE id='a'; DELETE FROM threads WHERE id='b'; DROP TABLE notes;");
    assert!(t.capture(&mut reader).unwrap().is_none());
    let done = t.capture(&mut reader).unwrap().unwrap();
    assert_eq!((done.changed, done.gone), (1, 2));
    assert_eq!(t.lines().iter().filter(|r| r["gone"] == true).count(), 2);
}

#[test]
fn comparison_uses_complete_keys_and_generated_columns() {
    for storage in ["VIRTUAL", "STORED"] {
        for suffix in ["", " WITHOUT /* table option */ ROWID"] {
            let mut t = Test::new(&format!(
                "CREATE TABLE pair(a TEXT,b INTEGER,title TEXT,PRIMARY KEY(a,b)) WITHOUT ROWID; INSERT INTO pair VALUES('x',1,'one'),('x',2,'two'); CREATE TABLE generated(id INTEGER PRIMARY KEY,n INTEGER,twice INTEGER GENERATED ALWAYS AS(n*2) {storage}){suffix}; INSERT INTO generated(id,n) VALUES(1,3); CREATE TABLE shadow(ROWID TEXT,value TEXT DEFAULT 'WITHOUT ROWID'); INSERT INTO shadow VALUES('name','body'); CREATE TABLE sqlitex_kept(value TEXT); INSERT INTO sqlitex_kept VALUES('captured');",
            ));
            t.capture(&mut DatabaseReader::default()).unwrap();
            let rows = t.lines();
            assert!(rows.iter().any(|r| r["k"] == json!(["x", 2])));
            assert!(rows.iter().any(|r| r["r"]["twice"] == 6));
            assert!(
                rows.iter()
                    .any(|r| r["t"] == "shadow" && r["k"] == json!([1]))
            );
            assert!(
                rows.iter()
                    .any(|r| r["t"] == "sqlitex_kept" && r["r"]["value"] == "captured")
            );
        }
    }
}

#[test]
fn nullable_keys_and_every_sqlite_storage_class_keep_their_values() {
    let mut t = Test::new(
        "CREATE TABLE t(k TEXT PRIMARY KEY,body,acquired AS(body)); INSERT INTO t VALUES(NULL,CAST(x'ff00' AS TEXT)),(NULL,1e999),(NULL,-1e999),(NULL,x'ff00'),(NULL,1),(NULL,1.0),(NULL,NULL);",
    );
    t.capture(&mut DatabaseReader::default()).unwrap();
    let rows: Vec<_> = t.lines().into_iter().filter(|r| r["t"] == "t").collect();
    assert_eq!(rows.len(), 7);
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(row["k"], json!({"rowid":i + 1}));
        assert_eq!(row["r"]["body"], row["r"]["acquired"]);
        assert_eq!(row["at_ms"], json!(1));
        assert_eq!(row["encoding"], "sqlite");
    }
    assert_eq!(rows[0]["r"]["body"], json!({"text_base64":"/wA="}));
    assert_eq!(
        rows[1]["r"]["body"],
        json!({"real_bits":"7ff0000000000000"})
    );
    assert_eq!(
        rows[2]["r"]["body"],
        json!({"real_bits":"fff0000000000000"})
    );
    assert_eq!(rows[3]["r"]["body"], json!({"base64":"/wA="}));
    assert_eq!(rows[4]["r"]["body"], json!(1));
    assert_eq!(rows[5]["r"]["body"], json!(1.0));
    assert!(rows[6]["r"]["body"].is_null());
}

#[test]
fn rows_shadowing_every_rowid_alias_keep_their_observed_positions() {
    let mut t = Test::new(
        "CREATE TABLE t(rowid TEXT,_rowid_ TEXT,oid TEXT); INSERT INTO t VALUES('a','b','c'),('a','b','c');",
    );
    t.capture(&mut DatabaseReader::default()).unwrap();
    let rows: Vec<_> = t.lines().into_iter().filter(|r| r["t"] == "t").collect();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["k"], json!({"position":1}));
    assert_eq!(rows[1]["k"], json!({"position":2}));
    assert_eq!(rows[0]["r"], rows[1]["r"]);
}

#[test]
fn restart_after_change_reads_only_changed_rows() {
    let mut t = Test::new(
        "CREATE TABLE items(id INTEGER PRIMARY KEY AUTOINCREMENT,body TEXT); INSERT INTO items(body) VALUES(printf('%02000000d',1));",
    );
    t.capture(&mut DatabaseReader::default()).unwrap();
    let length = t.length;
    t.sql("INSERT INTO items(body) VALUES('new');");
    // A changed database is compared row by row; only the new row is read
    // into the archive.
    let done = t.capture(&mut DatabaseReader::default()).unwrap().unwrap();
    assert_eq!((done.changed, done.visited), (1, 2));
    assert!(t.length - length < 200);
}

#[test]
fn restart_reads_no_unchanged_rows() {
    let mut t = Test::new("CREATE TABLE items(id INTEGER PRIMARY KEY,body TEXT);");
    // A tool keeps its database open in WAL mode, so its log holds the rows.
    let tool = Connection::open(&t.db).unwrap();
    tool.execute_batch(
        "PRAGMA journal_mode=WAL; PRAGMA wal_autocheckpoint=0; INSERT INTO items VALUES(1,'first');",
    )
    .unwrap();
    t.capture(&mut DatabaseReader::default()).unwrap().unwrap();
    // Restarted over the same database and log: nothing is read.
    assert_eq!(t.capture(&mut DatabaseReader::default()).unwrap(), None);
    // A write that leaves every row as it was still changes the log: the
    // restarted read compares the rows, finds none changed, and records that
    // it read the database as it now is.
    tool.execute_batch("INSERT INTO items VALUES(9,'brief'); DELETE FROM items WHERE id=9;")
        .unwrap();
    let done = t.capture(&mut DatabaseReader::default()).unwrap().unwrap();
    assert_eq!((done.changed, done.visited), (0, 1));
    assert_eq!(t.capture(&mut DatabaseReader::default()).unwrap(), None);
    // A new row only in the log is read after a restart.
    tool.execute_batch("INSERT INTO items VALUES(2,'second');")
        .unwrap();
    let done = t.capture(&mut DatabaseReader::default()).unwrap().unwrap();
    assert_eq!((done.changed, done.visited), (1, 2));
    // Another machine's observation of the same path is not this machine's
    // read.
    t.observation.machine = "other-machine".into();
    let done = t.capture(&mut DatabaseReader::default()).unwrap().unwrap();
    assert_eq!((done.changed, done.visited), (0, 2));
}

#[test]
fn a_changed_source_finds_updates_deletions_and_reused_keys() {
    let mut t = Test::new(
        "CREATE TABLE items(id INTEGER PRIMARY KEY,body TEXT); INSERT INTO items VALUES(1,'first'),(2,'second');",
    );
    let mut reader = DatabaseReader::default();
    t.capture(&mut reader).unwrap();
    t.sql("UPDATE items SET body='changed' WHERE id=1; DELETE FROM items WHERE id=2; INSERT INTO items VALUES(3,'third');");
    assert!(t.capture(&mut reader).unwrap().is_none());
    let done = t.capture(&mut reader).unwrap().unwrap();
    assert_eq!((done.changed, done.gone, done.visited), (2, 1, 2));
    t.sql("DELETE FROM items WHERE id=1; INSERT INTO items VALUES(1,'reused');");
    assert!(t.capture(&mut reader).unwrap().is_none());
    let done = t.capture(&mut reader).unwrap().unwrap();
    assert_eq!((done.changed, done.gone), (1, 0));
    assert!(t.lines().iter().any(|row| row["r"]["body"] == "reused"));
}

#[test]
fn replacement_schema_change_and_missing_source_compare_every_row() {
    let mut t = Test::new(
        "CREATE TABLE items(id INTEGER PRIMARY KEY,body TEXT); INSERT INTO items VALUES(1,'first'),(2,'second');",
    );
    t.capture(&mut DatabaseReader::default()).unwrap();
    let replacement = t.dir.path().join("replacement");
    Connection::open(&replacement).unwrap().execute_batch("CREATE TABLE items(id INTEGER PRIMARY KEY,body TEXT); INSERT INTO items VALUES(1,'replacement');").unwrap();
    fs::rename(replacement, &t.db).unwrap();
    let done = t.capture(&mut DatabaseReader::default()).unwrap().unwrap();
    assert_eq!((done.changed, done.gone), (1, 1));
    t.sql("ALTER TABLE items ADD COLUMN tail INTEGER DEFAULT 42;");
    assert_eq!(
        t.capture(&mut DatabaseReader::default())
            .unwrap()
            .unwrap()
            .changed,
        1
    );
    assert!(t.lines().iter().any(|r| r["r"]["tail"] == 42));
    let length = t.length;
    fs::remove_file(&t.db).unwrap();
    assert!(t.capture(&mut DatabaseReader::default()).unwrap().is_none());
    assert_eq!(t.length, length);
}

#[test]
fn an_empty_table_accepts_the_smallest_integer_key() {
    let mut t = Test::new("CREATE TABLE items(id INTEGER PRIMARY KEY,body TEXT);");
    let mut reader = DatabaseReader::default();
    t.capture(&mut reader).unwrap();
    Connection::open(&t.db)
        .unwrap()
        .execute("INSERT INTO items VALUES(?1,'first')", [i64::MIN])
        .unwrap();
    assert!(t.capture(&mut reader).unwrap().is_none());
    assert_eq!(t.capture(&mut reader).unwrap().unwrap().changed, 1);
    assert!(t.lines().iter().any(|r| r["k"] == json!([i64::MIN])));
}

#[test]
fn a_column_order_change_does_not_repeat_unchanged_named_values() {
    let mut t = Test::new(
        "CREATE TABLE items(id INTEGER PRIMARY KEY,body TEXT); INSERT INTO items VALUES(1,'same');",
    );
    t.capture(&mut DatabaseReader::default()).unwrap();
    let replacement = t.dir.path().join("replacement");
    Connection::open(&replacement).unwrap().execute_batch("CREATE TABLE items(body TEXT,id INTEGER PRIMARY KEY); INSERT INTO items VALUES('same',1);").unwrap();
    fs::rename(replacement, &t.db).unwrap();
    let done = t.capture(&mut DatabaseReader::default()).unwrap().unwrap();
    assert_eq!((done.changed, done.gone), (0, 0));
    assert_eq!(t.lines().iter().filter(|r| r.get("r").is_some()).count(), 1);
}

#[test]
fn a_returned_database_compares_updates_and_deletions() {
    let mut t = Test::new(
        "CREATE TABLE items(id INTEGER PRIMARY KEY,body TEXT); INSERT INTO items VALUES(1,'first'),(2,'second');",
    );
    let mut reader = DatabaseReader::default();
    t.capture(&mut reader).unwrap();
    let away = t.dir.path().join("away.sqlite");
    fs::rename(&t.db, &away).unwrap();
    assert!(t.capture(&mut reader).unwrap().is_none());
    Connection::open(&away).unwrap().execute_batch("UPDATE items SET body='changed while absent' WHERE id=1; DELETE FROM items WHERE id=2;").unwrap();
    fs::rename(away, &t.db).unwrap();
    let done = t.capture(&mut reader).unwrap().unwrap();
    assert_eq!((done.changed, done.gone), (1, 1));
}

#[test]
fn a_stopped_read_needs_no_archive_and_can_be_retried() {
    let mut t = Test::new(
        "CREATE TABLE items(id INTEGER PRIMARY KEY,body TEXT); INSERT INTO items VALUES(1,'kept');",
    );
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
    let mut reader = DatabaseReader::default();
    reader.stop_when(std::sync::Arc::clone(&stop));
    let result = reader.recall(
        &t.db,
        &Archive::with_paths(crate::paths::HomePaths::of(&t.dir.path().join("absent"))),
        &t.input,
        &t.observation,
    );
    assert!(matches!(result, Err(DatabaseError::Stopped)));
    stop.store(false, std::sync::atomic::Ordering::Relaxed);
    assert_eq!(t.capture(&mut reader).unwrap().unwrap().changed, 1);
}

#[test]
fn unchanged_sources_do_not_need_a_scheduled_read() {
    let mut t = Test::new(
        "CREATE TABLE items(id INTEGER PRIMARY KEY,body TEXT); INSERT INTO items VALUES(1,'same');",
    );
    let mut reader = DatabaseReader::default();
    t.capture(&mut reader).unwrap();
    reader.dbs.get_mut(&t.db).unwrap().read_at = Some(Instant::now() - BUSY_READ);
    assert!(reader.observe(&t.db).is_none());
}

#[test]
fn row_dump_header_keeps_source_columns_unguessed() {
    let mut t = Test::new(
        "CREATE TABLE empty(a TEXT NOT NULL,b INTEGER DEFAULT 17,PRIMARY KEY(a,b)) WITHOUT ROWID; CREATE TABLE generated(n INTEGER,doubled INTEGER GENERATED ALWAYS AS(n*2) STORED); CREATE VIRTUAL TABLE search USING fts5(body);",
    );
    t.capture(&mut DatabaseReader::default()).unwrap();
    let lines = t.lines();
    let header = &lines[0];
    assert_eq!(
        header["schema"]["empty"],
        "CREATE TABLE empty(a TEXT NOT NULL,b INTEGER DEFAULT 17,PRIMARY KEY(a,b)) WITHOUT ROWID"
    );
    assert_eq!(
        header["table_metadata"]["empty"],
        json!({"without_rowid":true,"columns":[
          {"cid":0,"name":"a","declared_type":"TEXT","not_null":true,"primary_key":1,"hidden":0},
          {"cid":1,"name":"b","declared_type":"INTEGER","not_null":true,"primary_key":2,"hidden":0}
        ]})
    );
    assert_eq!(
        header["table_metadata"]["generated"]["columns"][1]["hidden"],
        3
    );
    assert!(
        header["table_metadata"]["search"]["columns"]
            .as_array()
            .unwrap()
            .iter()
            .any(|column| column["hidden"] == 1)
    );
    let length = t.length;
    t.capture(&mut DatabaseReader::default()).unwrap();
    assert_eq!(t.length, length);
}

/// The comparison is read from the input's stored dump, not from the index:
/// a rebuilt index still stores only the rows that changed.
#[test]
fn a_new_index_stores_only_changed_rows() {
    let mut t = Test::new(
        "CREATE TABLE items(id INTEGER PRIMARY KEY,body TEXT); INSERT INTO items VALUES(1,'first'),(2,'second');",
    );
    t.capture(&mut DatabaseReader::default()).unwrap();
    t.writer.stop();
    t.lock = None;
    fs::remove_dir_all(t.archive.paths.index_dir()).unwrap();
    let (archive, lock) = Archive::open_or_create(&t.dir.path().join("archive")).unwrap();
    t.writer = Writer::start(&archive).unwrap();
    (t.archive, t.lock) = (archive, Some(lock));
    t.sql("UPDATE items SET body='changed' WHERE id=1;");
    let done = t.capture(&mut DatabaseReader::default()).unwrap().unwrap();
    assert_eq!(
        (done.changed, done.gone, done.visited, done.replayed),
        (1, 0, 2, 0)
    );
    let rows: Vec<_> = t
        .lines()
        .into_iter()
        .filter(|r| r["t"] == "items")
        .collect();
    assert_eq!(rows.len(), 3);
}

/// With a current cache a read replays no stored bytes and adds to the cache
/// only what changed; a deleted cache is rebuilt by one replay and the read
/// stores the same records as with the cache.
#[test]
fn a_read_with_a_current_cache_replays_nothing_and_a_deleted_cache_stores_the_same() {
    let rows: String = (1..=50)
        .map(|n| format!("({n},'row {n}')"))
        .collect::<Vec<_>>()
        .join(",");
    let setup = format!(
        "CREATE TABLE items(id INTEGER PRIMARY KEY,body TEXT); INSERT INTO items VALUES{rows};"
    );
    let changes = [
        "UPDATE items SET body='edited' WHERE id=7; DELETE FROM items WHERE id=9;",
        "ALTER TABLE items ADD COLUMN n INTEGER DEFAULT 1; INSERT INTO items(id,body) VALUES(51,'new');",
        "DELETE FROM items WHERE id IN (1,2); UPDATE items SET n=2 WHERE id=3;",
    ];
    let records = |delete_cache: bool| {
        let mut t = Test::new(&setup);
        let first = t.capture(&mut DatabaseReader::default()).unwrap().unwrap();
        assert_eq!((first.changed, first.replayed), (50, 0));
        let mut reports = Vec::new();
        for change in changes {
            t.sql(change);
            if delete_cache {
                t.delete_cache();
            }
            let stored = t.length;
            let done = t.capture(&mut DatabaseReader::default()).unwrap().unwrap();
            assert_eq!(done.replayed > 0, delete_cache);
            if delete_cache {
                assert_eq!(done.replayed, stored);
            }
            reports.push((done.changed, done.gone, done.visited));
        }
        let lines: Vec<Value> = t
            .lines()
            .into_iter()
            .map(|mut line| {
                if let Some(line) = line.as_object_mut() {
                    line.remove("source");
                    line.remove("db");
                }
                line
            })
            .collect();
        (reports, lines)
    };
    let (reports, lines) = records(false);
    // One edit and one deletion; then every row changes by its new column,
    // plus one insert; then two deletions and one edit.
    assert_eq!(reports, [(1, 1, 49), (50, 0, 50), (1, 2, 48)]);
    assert_eq!(records(true), (reports, lines));
}

/// A start over unchanged databases reads no stored dump, with or without
/// its cache; a missing cache is rebuilt by the next read that is due.
#[test]
fn a_start_replays_no_stored_dump() {
    let mut t = Test::new(
        "CREATE TABLE items(id INTEGER PRIMARY KEY,body TEXT); INSERT INTO items VALUES(1,'first'),(2,'second');",
    );
    t.capture(&mut DatabaseReader::default()).unwrap();
    assert!(t.cached());
    t.delete_cache();
    // A new reader is a restarted daemon: it recalls the last read and,
    // the files unchanged, reads nothing; the cache stays missing.
    assert!(t.capture(&mut DatabaseReader::default()).unwrap().is_none());
    assert!(!t.cached());
    t.sql("UPDATE items SET body='changed' WHERE id=2;");
    let done = t.capture(&mut DatabaseReader::default()).unwrap().unwrap();
    assert_eq!((done.changed, done.gone), (1, 0));
    assert!(done.replayed > 0);
    assert!(t.cached());
}

/// A stored chain that ends inside a record is closed by the next read: the
/// cut record stays its own line, later reads still store only changes, and
/// a replay of the whole chain agrees with the database.
#[test]
fn a_chain_cut_inside_a_record_is_still_captured() {
    for cut in [
        &br#"{"t":"items","k":[1],"r":{"id":1,"bo"#[..],
        &br#"{"t":"items","k":[1],"r":{"id":1,"body":"cut"}}"#[..],
    ] {
        let mut t = Test::new(
            "CREATE TABLE items(id INTEGER PRIMARY KEY,body TEXT); INSERT INTO items VALUES(1,'first'),(2,'second');",
        );
        t.capture(&mut DatabaseReader::default()).unwrap();
        t.append_raw(cut);
        let before = t.length;
        t.sql("UPDATE items SET body='changed' WHERE id=2;");
        let done = t.capture(&mut DatabaseReader::default()).unwrap().unwrap();
        // A complete record without its newline states its row, which the
        // read then states again; a cut one states nothing.
        let restated = u64::from(cut.ends_with(b"}"));
        assert_eq!((done.changed, done.gone), (1 + restated, 0));
        let stored = t.stored();
        assert_eq!(stored[before as usize], b'\n');
        t.sql("INSERT INTO items VALUES(3,'third');");
        let done = t.capture(&mut DatabaseReader::default()).unwrap().unwrap();
        assert_eq!((done.changed, done.gone, done.replayed), (1, 0, 0));
        t.delete_cache();
        t.sql("UPDATE items SET body='again' WHERE id=3;");
        let stored = t.length;
        let done = t.capture(&mut DatabaseReader::default()).unwrap().unwrap();
        assert_eq!((done.changed, done.gone, done.replayed), (1, 0, stored));
        let items: Vec<_> = t
            .lines()
            .into_iter()
            .filter(|r| r["t"] == "items" && r["k"] == json!([1]))
            .map(|r| r["r"]["body"].clone())
            .collect();
        assert_eq!(items.last(), Some(&json!("first")));
    }
}

/// A damaged comparison cache never stops capture: a value it cannot read
/// is found when the read opens it and the state is replayed at once; a
/// damaged page met during the read fails that read and deletes the file,
/// and the next read replays. Either way only the changed row is stored.
#[test]
fn a_damaged_comparison_cache_is_replaced_by_a_replay() {
    let rows: String = (1..=2000)
        .map(|n| format!("({n},'row {n} {}')", "x".repeat(40)))
        .collect::<Vec<_>>()
        .join(",");
    let setup = format!(
        "CREATE TABLE items(id INTEGER PRIMARY KEY,body TEXT); INSERT INTO items VALUES{rows};"
    );
    let cache = |t: &Test| Connection::open(t.archive.paths.tool_database_comparison()).unwrap();

    // A header that is not JSON: a restarted reader trusts the recorded
    // file facts and reads nothing; the next read replays.
    let mut t = Test::new(&setup);
    t.capture(&mut DatabaseReader::default()).unwrap();
    cache(&t)
        .execute("UPDATE dump SET header='{not json'", [])
        .unwrap();
    assert!(t.capture(&mut DatabaseReader::default()).unwrap().is_none());
    assert!(!t.cached());
    t.sql("UPDATE items SET body='changed' WHERE id=5;");
    let done = t.capture(&mut DatabaseReader::default()).unwrap().unwrap();
    assert_eq!((done.changed, done.gone), (1, 0));
    assert!(done.replayed > 0);

    // Again with the header damaged only after the restart's recall.
    cache(&t)
        .execute("UPDATE dump SET header='{not json'", [])
        .unwrap();
    t.sql("UPDATE items SET body='again' WHERE id=6;");
    let done = t.capture(&mut DatabaseReader::default()).unwrap().unwrap();
    assert_eq!((done.changed, done.gone), (1, 0));
    assert!(done.replayed > 0);

    // A page of the row hashes overwritten.
    let (page_size, root): (i64, i64) = {
        let conn = cache(&t);
        (
            conn.query_row("PRAGMA page_size", [], |r| r.get(0))
                .unwrap(),
            conn.query_row(
                "SELECT rootpage FROM sqlite_master WHERE name='dump_row'",
                [],
                |r| r.get(0),
            )
            .unwrap(),
        )
    };
    {
        use std::io::{Seek, Write};
        let mut file = fs::OpenOptions::new()
            .write(true)
            .open(t.archive.paths.tool_database_comparison())
            .unwrap();
        file.seek(std::io::SeekFrom::Start(((root - 1) * page_size) as u64))
            .unwrap();
        file.write_all(&vec![0xA5; page_size as usize]).unwrap();
    }
    t.sql("UPDATE items SET body='third' WHERE id=7;");
    let mut reader = DatabaseReader::default();
    let failed = t.capture(&mut reader).unwrap_err();
    assert_eq!(
        polylogue_model::HasCause::cause(&failed),
        polylogue_model::Cause::StoredData,
        "{failed}"
    );
    assert!(!t.archive.paths.tool_database_comparison().exists());
    let done = t.capture(&mut reader).unwrap().unwrap();
    assert_eq!((done.changed, done.gone), (1, 0));
    assert!(done.replayed > 0);
}

#[test]
fn a_stop_ends_the_wait_for_a_tools_database_lock() {
    let t = Test::new(
        "PRAGMA journal_mode=DELETE; CREATE TABLE items(id INTEGER PRIMARY KEY,body TEXT); INSERT INTO items VALUES(1,'held');",
    );
    // The tool holds its database's exclusive lock for as long as the test.
    let tool = Connection::open(&t.db).unwrap();
    tool.execute_batch("BEGIN EXCLUSIVE; UPDATE items SET body='writing' WHERE id=1;")
        .unwrap();
    let stop = std::sync::atomic::AtomicBool::new(true);
    assert!(matches!(
        open_read(&t.db, &t.input.format, Some(&stop)),
        Err(DatabaseError::Stopped)
    ));
    tool.execute_batch("COMMIT").unwrap();
    let (_source, tables) = open_read(&t.db, &t.input.format, Some(&stop)).unwrap();
    assert_eq!(tables.len(), 1);
}

#[test]
fn derived_history_keeps_membership_without_copying_the_transcript() {
    let mut db = Test::new(
        "CREATE TABLE thread_items(thread_id TEXT,item_json TEXT);
        INSERT INTO thread_items VALUES ('a','private body'),('a','second body'),('b','other body');
        CREATE TABLE thread_history_projection_state(thread_id TEXT PRIMARY KEY, token TEXT);
        INSERT INTO thread_history_projection_state VALUES ('a','opaque');
        CREATE TABLE ignored(value TEXT); INSERT INTO ignored VALUES ('ignored body');",
    );
    let path = db.dir.path().join("thread_history_1.sqlite");
    std::fs::rename(&db.db, &path).unwrap();
    db.observation.path = path.display().to_string();
    db.observation.path_bytes = path.as_os_str().as_encoded_bytes().to_vec();
    db.db = path;
    db.capture(&mut DatabaseReader::default()).unwrap().unwrap();
    let lines = db.lines();
    let rows: Vec<_> = lines.iter().filter_map(|line| line.get("r")).collect();
    assert_eq!(rows.len(), 3);
    assert!(rows.iter().all(|row| row.as_object().unwrap().len() == 1));
    assert_eq!(rows.iter().filter(|row| row["thread_id"] == "a").count(), 2);
    assert_eq!(rows.iter().filter(|row| row["thread_id"] == "b").count(), 1);
    let bytes = String::from_utf8(db.stored()).unwrap();
    assert!(!bytes.contains("body") && !bytes.contains("opaque"));
    assert!(
        db.capture(&mut DatabaseReader::default())
            .unwrap()
            .is_none()
    );
    db.sql("DELETE FROM thread_items WHERE thread_id='a'");
    db.capture(&mut DatabaseReader::default()).unwrap().unwrap();
    let lines = db.lines();
    let gone: Vec<_> = lines.iter().filter(|line| line["gone"] == true).collect();
    assert_eq!(gone.len(), 1);
    assert_eq!(gone[0]["t"], "thread_items");
    assert_eq!(gone[0]["k"], json!(["a"]));
}

#[test]
fn codex_capture_reads_committed_rows_while_the_tool_is_writing() {
    let mut db = Test::new(
        "PRAGMA journal_mode=WAL;
         CREATE TABLE threads(id TEXT PRIMARY KEY, rowid TEXT, title TEXT);
         INSERT INTO threads VALUES('a','stated','original');",
    );
    let tool = Connection::open(&db.db).unwrap();
    tool.execute_batch("BEGIN IMMEDIATE; UPDATE threads SET title='later';")
        .unwrap();
    let mut reader = DatabaseReader::default();
    assert_eq!(db.capture(&mut reader).unwrap().unwrap().changed, 1);
    let rows = db.lines();
    let row = rows.iter().find(|r| r["t"] == "threads").unwrap();
    assert_eq!(row["r"]["rowid"], "stated");
    assert_eq!(row["r"]["title"], "original");
    tool.execute_batch("COMMIT").unwrap();
    // Two observations settle a change to an already watched database.
    for _ in 0..2 {
        db.capture(&mut reader).unwrap();
    }
    let titles: Vec<_> = db
        .lines()
        .into_iter()
        .filter(|r| r["t"] == "threads")
        .map(|r| r["r"]["title"].clone())
        .collect();
    assert_eq!(titles, [json!("original"), json!("later")]);
}
