//! Range delivery reads the current chain, including bytes in several new blobs.
use super::*;
use crate::{Archive, Batch, Change, InputKey, Observation, ReadPool, Writer};
use polylogue_model::BlobHash;

#[test]
fn segmented_asset_ranges_and_hashes_match_and_old_selections_refuse_rewrites() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let writer = Writer::start(&archive).unwrap();
    let original = "prefix λ🙂 suffix".as_bytes();
    let input = InputKey {
        id: BlobHash::of(original).to_string(),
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
    // A separate receiving observation names this complete split original.
    let member = ImportMember {
        version: 1,
        import_id: "scope".into(),
        member: "file-Example.dat".into(),
        authorship: None,
        not_expanded: None,
        format: Some(input.format.clone()),
    };
    sender
        .store_group(vec![crate::staging::PreparedBatch::new(
            Batch {
                input: input.clone(),
                change: Change::Observed {
                    revision: 1,
                    chain: 1,
                },
                observation: Some(Observation {
                    import: Some(member),
                    ..observation.clone()
                }),
                continues: false,
                new_blob: None,
                blobs: vec![],
                length: original.len() as u64,
                parse: vec![],
                capture_read: None,
                release: Default::default(),
            },
            vec![],
        )])
        .unwrap()
        .pop()
        .unwrap()
        .unwrap();
    assert!(writer.flush().unwrap().errors.is_empty());
    let pool = ReadPool::open(&archive).unwrap();
    let asset = {
        let reader = pool.reader().unwrap();
        let receipt: String = reader
            .conn()
            .unwrap()
            .scalar(
                "SELECT observation FROM import_member WHERE import_id='scope'",
                [],
            )
            .unwrap();
        let source = received_source(reader.conn().unwrap(), &input.id, &receipt)
            .unwrap()
            .unwrap();
        assert!(
            source.blob.is_none(),
            "segmented bytes must not pretend to be one stored blob"
        );
        let asset = AssetMatch {
            input: input.id.clone(),
            observation: receipt,
            body_offset: None,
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
        Err(StoreError::Refused(
            polylogue_model::Reason::AttachmentChanged { .. }
        ))
    ));
    assert!(matches!(
        reader.attachment_range(&asset, 0..asset.size),
        Err(StoreError::Refused(
            polylogue_model::Reason::AttachmentChanged { .. }
        ))
    ));
}

/// Apply disjoint slices newest first, as the writer does after a restart.
#[test]
fn receiving_observations_are_scoped_and_idempotent_across_follow_slices() {
    let conn = Connection::open_in_memory().unwrap();
    crate::schema::ensure_index(&conn).unwrap();
    conn.execute_batch(
        "ATTACH DATABASE ':memory:' AS inputs;
         CREATE TABLE inputs.observation(id TEXT PRIMARY KEY,input TEXT,details_json TEXT,commit_number INTEGER,
            machine TEXT,path_bytes BLOB,revision INTEGER,chain INTEGER,length INTEGER);
         CREATE TABLE inputs.input(id TEXT PRIMARY KEY,origin TEXT);
         CREATE TABLE inputs.revision(input TEXT,number INTEGER,chain INTEGER,length INTEGER,commit_number INTEGER);
         INSERT INTO inputs.input VALUES ('shared','export-file'),('other','export-file');
         INSERT INTO inputs.revision VALUES ('shared',1,1,0,1),('other',1,1,0,3);"
    ).unwrap();
    for (commit, input, import, member) in [
        (1, "shared", "a", "file-First.dat"),
        (2, "shared", "b", "library_files.json"),
        (3, "other", "c", "other.dat"),
    ] {
        let details = serde_json::json!({"import":{"version":1,"import_id":import,"member":member},"import_format":"export-file"});
        conn.execute(
            "INSERT INTO inputs.observation VALUES (?1,?2,?3,?4,'machine',x'61',1,NULL,0)",
            params![import, input, details.to_string(), commit],
        )
        .unwrap();
    }
    take_in_members(&conn, 1, 2).unwrap();
    let rows = || {
        conn.prepare(
            "SELECT import_id,source_id,sidecar,commit_number FROM import_member
        JOIN import_change USING(import_id) ORDER BY import_id",
        )
        .unwrap()
        .query_map([], |r| {
            <(String, Option<String>, Option<String>, i64)>::try_from(r)
        })
        .unwrap()
        .collect::<rusqlite::Result<Vec<_>>>()
        .unwrap()
    };
    assert_eq!(
        rows(),
        [("b".into(), None, Some("library_files.json".into()), 1)]
    );
    take_in_members(&conn, 0, 2).unwrap();
    take_in_members(&conn, 0, 2).unwrap();
    assert_eq!(
        rows(),
        [
            ("a".into(), Some("file-First".into()), None, 1),
            ("b".into(), None, Some("library_files.json".into()), 1)
        ]
    );
    conn.execute(
        "UPDATE inputs.observation SET details_json=?1 WHERE id='c'",
        [r#"{"import":{"version":99,"import_id":"c","member":"other.dat"}}"#],
    )
    .unwrap();
    assert!(take_in_members(&conn, 2, 3).is_err());
    assert_eq!(rows().len(), 2);
}

#[test]
fn ranged_observations_cover_completion_and_appends_only_at_the_same_location() {
    let conn = Connection::open_in_memory().unwrap();
    conn.execute_batch(
        "ATTACH DATABASE ':memory:' AS inputs;
         CREATE TABLE inputs.revision(input TEXT,number INTEGER,chain INTEGER,length INTEGER,commit_number INTEGER);
         CREATE TABLE inputs.observation(id TEXT,input TEXT,revision INTEGER,chain INTEGER,length INTEGER,
             commit_number INTEGER,kind TEXT,machine TEXT,path_bytes BLOB,file_length INTEGER);
         INSERT INTO inputs.revision VALUES ('body',1,1,10,1),('body',2,1,12,2),('body',3,1,14,4);
         INSERT INTO inputs.observation VALUES
             ('a','body',1,NULL,3,1,'first','machine',x'61',10),
             ('b','body',2,NULL,12,3,'back','machine',x'62',12);"
    ).unwrap();
    assert!(!received::observed_length(&conn, "a", 3).unwrap());
    assert!(received::observed_length(&conn, "a", 10).unwrap());
    assert!(received::observed_length(&conn, "a", 12).unwrap());
    assert!(!received::observed_length(&conn, "a", 14).unwrap());
    assert!(received::observed_length(&conn, "b", 14).unwrap());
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
            "INSERT INTO import_member(observation,import_id,input,member,source_id,sidecar) VALUES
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
                .all(
                    &ImportChange::OF_SESSION,
                    ImportChange::of_session(&id).unwrap(),
                )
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
