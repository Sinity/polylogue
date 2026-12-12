//! Range delivery reads the current chain, including bytes in several new blobs.
use super::*;
use crate::{Archive, Batch, Change, InputKey, Observation, ReadPool, Writer};
use polylogue_model::BlobHash;

#[test]
fn segmented_asset_ranges_and_hashes_match_and_old_selections_refuse_rewrites() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let writer = Writer::start(&archive).unwrap();
    let input = InputKey {
        id: "synthetic-segmented-asset".into(),
        format: "export-file".into(),
        route: polylogue_model::Route::Live,
    };
    let sender = writer.sender();
    let observation = Observation {
        machine: "synthetic".into(),
        host: "synthetic".into(),
        path: "/synthetic/asset.bin".into(),
        path_bytes: b"/synthetic/asset.bin".to_vec(),
        facts: None,
        seen_at_ms: 1,
        import: None,
        container: None,
        database: None,
    };
    let original = "prefix λ🙂 suffix".as_bytes();
    let split = 8; // Inside the UTF-8 sequence; this API delivers bytes.
    for (start, end, continues) in [(0, split, false), (split, original.len(), true)] {
        let file = archive.prepare_bytes(&original[start..end]).unwrap();
        let mut stored = sender
            .store_group(vec![crate::staging::PreparedBatch::new(
                Batch {
                    input: input.clone(),
                    change: Change::First,
                    observation: Some(observation.clone()),
                    continues,
                    new_blob: None,
                    blobs: vec![],
                    length: end as u64,
                    parse: vec![],
                    capture_read: None,
                    release: Default::default(),
                },
                vec![file],
            )])
            .unwrap();
        stored.pop().expect("one captured source chunk").unwrap();
    }
    assert!(writer.flush().unwrap().errors.is_empty());
    let pool = ReadPool::open(&archive).unwrap();
    let asset = {
        let reader = pool.reader().unwrap();
        let source = reader.asset_source(&input.id).unwrap().unwrap();
        assert!(
            source.blob.is_none(),
            "segmented bytes must not pretend to be one stored blob"
        );
        let asset = AssetMatch {
            input: input.id.clone(),
            chain: source.chain,
            blob: source.blob,
            source_version: source.version,
            size: source.length,
            members: vec![],
            names: vec![],
            media_types: vec![],
            declared_sizes: vec![],
        };
        assert_eq!(
            reader.attachment_hash(&asset).unwrap(),
            BlobHash::of(original)
        );
        assert_eq!(
            reader.attachment_range(&asset, 2..13).unwrap(),
            &original[2..13]
        );
        assert_eq!(
            reader.attachment_range(&asset, 0..asset.size).unwrap(),
            original
        );
        assert!(matches!(
            reader.attachment_range(&asset, asset.size..asset.size + 1),
            Err(StoreError::StoredValue { column: None, reason }) if reason == "attachment range is outside the stored bytes"
        ));
        asset
    };
    let replacement = b"replacement body";
    let file = archive.prepare_bytes(replacement.as_slice()).unwrap();
    let mut stored = sender
        .store_group(vec![crate::staging::PreparedBatch::new(
            Batch {
                input: input.clone(),
                change: Change::Rewritten,
                observation: Some(Observation {
                    seen_at_ms: 2,
                    ..observation
                }),
                continues: false,
                new_blob: None,
                blobs: vec![],
                length: replacement.len() as u64,
                parse: vec![],
                capture_read: None,
                release: Default::default(),
            },
            vec![file],
        )])
        .unwrap();
    stored.pop().expect("one captured rewrite").unwrap();
    assert!(writer.flush().unwrap().errors.is_empty());
    let reader = pool.reader().unwrap();
    assert!(matches!(
        reader.attachment_hash(&asset),
        Err(StoreError::Conflict(_))
    ));
    assert!(matches!(
        reader.attachment_range(&asset, 0..asset.size),
        Err(StoreError::Conflict(_))
    ));
}

// These fixtures exercise source metadata discovery, not byte commits or availability.
// An import's members are its observations; a container is no input, so no
// member is left out as a container's original.
fn member_scan_fixture() -> Connection {
    let conn = Connection::open_in_memory().unwrap();
    conn.execute_batch(
        "ATTACH DATABASE ':memory:' AS inputs;
         CREATE TABLE inputs.observation(id TEXT PRIMARY KEY,input TEXT NOT NULL,details_json TEXT,commit_number INTEGER NOT NULL);
         CREATE TABLE inputs.input(id TEXT PRIMARY KEY,origin TEXT NOT NULL);
         INSERT INTO inputs.input VALUES ('archive','chatgpt'),('asset','export-file'),('other','export-file'),('unrelated','chatgpt');",
    )
    .unwrap();
    for (seq, (id, input, namespace, member)) in [
        ("root-a", "archive", "scope-a", "original.zip"),
        ("member-a", "asset", "scope-a", "assets/a.bin"),
        ("root-b", "archive", "scope-b", "received.zip"),
        ("member-b", "other", "scope-b", "assets/b.bin"),
    ]
    .into_iter()
    .enumerate()
    {
        let details = serde_json::json!({"import":{
            "version":1,"import_id":namespace,"member":member
        }});
        conn.execute(
            "INSERT INTO inputs.observation VALUES (?1,?2,?3,?4)",
            params![id, input, details.to_string(), seq as i64 + 1],
        )
        .unwrap();
    }
    conn.execute(
        "INSERT INTO inputs.observation VALUES ('no-import','unrelated',NULL,5)",
        [],
    )
    .unwrap();
    conn
}

#[test]
fn member_discovery_replays_selected_inputs_without_borrowing_another_import_namespace() {
    let conn = member_scan_fixture();
    let mut all = Vec::new();
    let through = visit_import_members(&conn, 0, None, |source| {
        all.push((
            source.observation,
            source.input,
            source.membership.import_id,
        ));
        Ok(())
    })
    .unwrap();
    assert_eq!(through, Some(5));
    assert_eq!(
        all,
        vec![
            (
                "root-a".to_owned(),
                "archive".to_owned(),
                "scope-a".to_owned()
            ),
            (
                "member-a".to_owned(),
                "asset".to_owned(),
                "scope-a".to_owned()
            ),
            (
                "root-b".to_owned(),
                "archive".to_owned(),
                "scope-b".to_owned()
            ),
            (
                "member-b".to_owned(),
                "other".to_owned(),
                "scope-b".to_owned()
            ),
        ]
    );
    assert_eq!(
        visit_import_members(&conn, 5, None, |_| panic!(
            "nothing is newer than the scan cursor"
        ))
        .unwrap(),
        None
    );
    let mut replayed = Vec::new();
    visit_import_members(&conn, 0, Some("archive"), |source| {
        replayed.push((source.observation, source.membership.import_id));
        Ok(())
    })
    .unwrap();
    assert_eq!(
        replayed,
        vec![
            ("root-a".to_owned(), "scope-a".to_owned()),
            ("root-b".to_owned(), "scope-b".to_owned())
        ]
    );
    let mut replayed = Vec::new();
    visit_import_members(&conn, 0, Some("asset"), |source| {
        replayed.push(source.observation);
        Ok(())
    })
    .unwrap();
    assert_eq!(replayed, vec!["member-a"]);
}

#[test]
fn member_discovery_filters_before_decoding_and_propagates_visitor_refusal() {
    let conn = member_scan_fixture();
    conn.execute(
        "UPDATE inputs.observation SET details_json=?1 WHERE id='member-b'",
        [r#"{"import":{"version":99,"import_id":"scope-b","member":"assets/b.bin"}}"#],
    )
    .unwrap();
    let mut selected = Vec::new();
    visit_import_members(&conn, 0, Some("asset"), |source| {
        selected.push(source.observation);
        Ok(())
    })
    .unwrap();
    assert_eq!(selected, vec!["member-a"]);
    assert!(matches!(
        visit_import_members(&conn, 0, Some("other"), |_| Ok(())),
        Err(StoreError::Internal(_))
    ));
    let mut visited = Vec::new();
    let error = visit_import_members(&conn, 0, None, |source| {
        visited.push(source.observation);
        Err(StoreError::Conflict("synthetic visitor refusal".into()))
    });
    assert!(matches!(error, Err(StoreError::Conflict(_))));
    // The visit stops at the first member it refuses, in commit order.
    assert_eq!(visited, vec!["root-a"]);
}

#[test]
fn import_members_move_their_import_counters() {
    let conn = Connection::open_in_memory().unwrap();
    crate::schema::ensure_index(&conn).unwrap();
    let counter = |import: &str| -> Option<i64> {
        conn.query_row(
            "SELECT commit_number FROM import_change WHERE import_id=?1",
            [import],
            |row| row.get(0),
        )
        .optional()
        .unwrap()
    };
    for (observation, import) in [("one", "import-a"), ("two", "import-b")] {
        let member = ObservedMember {
            observation: observation.into(),
            input: "shared-input".into(),
            origin: "chatgpt".into(),
            membership: crate::ImportMember {
                not_expanded: None,
                version: 1,
                import_id: import.into(),
                member: format!("{observation}.bin"),
                authorship: None,
                format: None,
            },
        };
        project_member(&conn, &member, None, None).unwrap();
    }
    assert_eq!(
        (counter("import-a"), counter("import-b")),
        (Some(1), Some(1))
    );
    count_input_change(&conn, "shared-input").unwrap();
    assert_eq!(
        (counter("import-a"), counter("import-b")),
        (Some(2), Some(2))
    );
    count_input_change(&conn, "unrelated-input").unwrap();
    assert_eq!(
        (counter("import-a"), counter("import-b")),
        (Some(2), Some(2))
    );
}

#[test]
fn an_identical_reimport_is_not_counted_and_asset_rows_report_only_real_changes() {
    let conn = Connection::open_in_memory().unwrap();
    crate::schema::ensure_index(&conn).unwrap();
    let counter = || -> Option<i64> {
        conn.query_row(
            "SELECT commit_number FROM import_change WHERE import_id='import-a'",
            [],
            |row| row.get(0),
        )
        .optional()
        .unwrap()
    };
    let member = ObservedMember {
        observation: "one".into(),
        input: "input-a".into(),
        origin: "chatgpt".into(),
        membership: crate::ImportMember {
            not_expanded: None,
            version: 1,
            import_id: "import-a".into(),
            member: "one.bin".into(),
            authorship: None,
            format: None,
        },
    };
    // First sight counts; seeing the same member again does not.
    project_member(&conn, &member, None, None).unwrap();
    assert_eq!(counter(), Some(1));
    project_member(&conn, &member, None, None).unwrap();
    assert_eq!(counter(), Some(1));
    // Learning a source identity is a real change.
    project_member(&conn, &member, Some("source-1"), None).unwrap();
    assert_eq!(counter(), Some(2));
    project_member(&conn, &member, Some("source-1"), None).unwrap();
    assert_eq!(counter(), Some(2));

    // Asset metadata and sidecars: only a different stored row changes.
    let row = |name: &'static str| MetadataRow {
        input: "input-a",
        sidecar: "sidecar.json",
        ordinal: 0,
        source_id: "source-1",
        name: Some(name),
        media_type: Some("image/png"),
        size: Some("10".into()),
        target: None,
    };
    assert!(put_metadata(&conn, &row("a.png")).unwrap());
    assert!(!put_metadata(&conn, &row("a.png")).unwrap());
    assert!(put_metadata(&conn, &row("b.png")).unwrap());
    assert!(put_sidecar(&conn, "input-a", "sidecar.json", "v1", None).unwrap());
    assert!(!put_sidecar(&conn, "input-a", "sidecar.json", "v1", None).unwrap());
    assert!(put_sidecar(&conn, "input-a", "sidecar.json", "v1", Some("bad json")).unwrap());
    assert!(reset_metadata(&conn, "input-a", "sidecar.json").unwrap());
    assert!(!reset_metadata(&conn, "input-a", "sidecar.json").unwrap());
}

/// The imports of the inputs of a session's messages, walking every message.
const BY_MESSAGES: &str =
    "SELECT DISTINCT im.import_id, coalesce(c.commit_number,0) AS commit_number
     FROM session s JOIN message m ON m.session_pk=s.pk
     JOIN message_parse p ON p.pk=m.statement_pk AND p.message_pk=m.pk
     JOIN input_key i ON i.pk=p.input_pk
     JOIN import_member im ON im.input=i.id
     LEFT JOIN import_change c ON c.import_id=im.import_id
     WHERE s.id=?1 ORDER BY im.import_id";

#[test]
fn a_session_attachment_version_reads_its_inputs_not_its_messages() {
    use crate::fixture::writer::{WriterArchive, message_in};
    use polylogue_model::{Block, Role, SessionId};
    let mut archive = WriterArchive::new();
    for (session, count) in [("small", 2), ("large", 1_200), ("plain", 2)] {
        archive.write(
            session,
            (0..count)
                .map(|n| {
                    message_in(
                        &format!("claude-code:{session}"),
                        &format!("claude-code:{session}-{n}"),
                        Role::Assistant,
                        1_000 + n,
                        vec![Block::Text {
                            text: "answer".into(),
                        }],
                    )
                })
                .collect(),
        );
    }
    let index = crate::archive::open_write(&archive.archive.index_db(), 64).unwrap();
    index
        .execute_batch(
            "INSERT INTO import_member VALUES
               ('observation-small','import-small','input-small','member-small',NULL,NULL),
               ('observation-large','import-large','input-large','member-large',NULL,NULL),
               ('observation-both','import-both','input-small','member-both',NULL,NULL);
             INSERT INTO import_change VALUES ('import-small',3),('import-large',4);",
        )
        .unwrap();
    let pool = archive.reads().unwrap();
    let read = || {
        let reader = pool.reader().unwrap();
        ["small", "large", "plain"].map(|session| {
            let id = format!("claude-code:{session}");
            let by_messages: Vec<(String, i64)> = reader
                .conn()
                .unwrap()
                .prepare(BY_MESSAGES)
                .unwrap()
                .query_map([&id], |row| Ok((row.get(0)?, row.get(1)?)))
                .unwrap()
                .collect::<rusqlite::Result<_>>()
                .unwrap();
            let by_inputs: Vec<(String, i64)> = reader
                .conn()
                .unwrap()
                .all(&ImportChange::OF_SESSION, [&id])
                .unwrap()
                .into_iter()
                .map(|row| (row.import_id, row.commit_number))
                .collect();
            assert_eq!(by_inputs, by_messages, "{id}");
            let session = SessionId::parse(&id).unwrap();
            let conn = reader.conn().unwrap();
            let counted = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
            let count = std::sync::Arc::clone(&counted);
            conn.progress_handler(
                10,
                Some(move || {
                    count.fetch_add(10, std::sync::atomic::Ordering::Relaxed);
                    false
                }),
            )
            .unwrap();
            let version = reader.session_attachment_version(&session).unwrap();
            conn.progress_handler(0, None::<fn() -> bool>).unwrap();
            (version, counted.load(std::sync::atomic::Ordering::Relaxed))
        })
    };
    let [(small, small_steps), (large, large_steps), (plain, _)] = read();
    assert!(small.is_some() && large.is_some() && small != large);
    assert_eq!(plain, None);
    assert!(
        large_steps <= small_steps + 100,
        "1,200 messages took {large_steps} SQLite steps, 2 took {small_steps}"
    );
    index
        .execute(
            "UPDATE import_change SET commit_number=9 WHERE import_id='import-small'",
            [],
        )
        .unwrap();
    let [(changed, _), (unchanged, _), _] = read();
    assert_ne!(changed, small);
    assert_eq!(unchanged, large);
}
