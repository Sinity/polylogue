use super::*;
use polylogue_model::{BlobHash, Reference};
use rusqlite::{Connection, params, types::Value};

fn rows(conn: &Connection, sql: &str) -> Vec<Vec<Value>> {
    let mut statement = conn.prepare(sql).unwrap();
    let columns = statement.column_count();
    statement
        .query_map([], |row| (0..columns).map(|index| row.get(index)).collect())
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap()
}

/// Deleting `index/` starts the index empty; authored rows and paid vectors
/// live in their own archive files and stay byte for byte.
#[test]
fn a_deleted_index_keeps_authored_rows_and_vectors() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, lock) = Archive::open_or_create(dir.path()).unwrap();
    let authored = open_archive_writer(&archive, crate::source::ArchiveSchema::Authored).unwrap();
    let stored = BlobHash::of(b"synthetic stored embedded text");
    let removed = BlobHash::of(b"synthetic removed text");
    use polylogue_model::annotation::{AnnotationFact, AnnotationKind, AnnotationLink, LinkRole};
    crate::annotations::apply(
        &authored,
        &[AnnotationFact {
            id: "authored".into(),
            root: "authored".into(),
            kind: AnnotationKind::Note,
            key: None,
            value: Some(serde_json::json!("exact authored value")),
            author: polylogue_model::Author::Operator,
            via: polylogue_model::authorship::Channel::Import,
            machine: "synthetic".into(),
            created_at: Some(polylogue_model::Timestamp::from_unix_ms(1).unwrap()),
            valid_until: None,
            links: vec![AnnotationLink {
                role: LinkRole::About,
                reference: Reference::parse("message:claude-code:stable").unwrap(),
                seen_hash: None,
                quote: None,
                reading_version: None,
            }],
        }],
        1,
    )
    .unwrap();
    let vectors = open_archive_writer(&archive, crate::source::ArchiveSchema::Vectors).unwrap();
    for (hash, value) in [(stored, 1.25f32), (removed, 2.5f32)] {
        vectors
            .execute(
                "INSERT INTO vectors.vector(text_hash,embedding_key,chunk,chunk_chars,dims,vector,embedded_at)
                 VALUES (?1,'synthetic/model/1/document/unit',0,6000,1,?2,5)",
                params![&hash.0[..], value.to_le_bytes().as_slice()],
            )
            .unwrap();
    }
    drop(vectors);
    let index = open_write(&archive.index_db(), cache::SETUP).unwrap();
    index
        .execute("INSERT INTO meta VALUES ('old-index-marker','old')", [])
        .unwrap();
    drop(index);
    let queries = [
        "SELECT * FROM authored.annotation ORDER BY id",
        "SELECT * FROM authored.annotation_link ORDER BY 1,2,3",
        "SELECT * FROM authored.revision_standing ORDER BY kind,id",
    ];
    let before: Vec<_> = queries.iter().map(|sql| rows(&authored, sql)).collect();
    assert_eq!(before[0].len(), 1);
    let read_vectors = || {
        let conn = Connection::open_in_memory().unwrap();
        crate::source::attach(
            &conn,
            &archive.paths,
            &[crate::source::ArchiveSchema::Vectors],
        )
        .unwrap();
        rows(&conn, "SELECT * FROM vectors.vector ORDER BY id")
    };
    let paid = read_vectors();
    assert_eq!(paid.len(), 2);
    drop(authored);
    drop(lock);

    // The test removes the derived index, as a person may.
    std::fs::remove_dir_all(archive.paths.index_dir()).unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let index = open_read(&archive.index_db()).unwrap();
    assert_eq!(
        index
            .query_row(
                "SELECT count(*) FROM meta WHERE key='old-index-marker'",
                [],
                |row| row.get::<_, i64>(0)
            )
            .unwrap(),
        0
    );
    let authored = Connection::open_in_memory().unwrap();
    crate::source::attach(
        &authored,
        &archive.paths,
        &[crate::source::ArchiveSchema::Authored],
    )
    .unwrap();
    let after: Vec<_> = queries.iter().map(|sql| rows(&authored, sql)).collect();
    assert_eq!(after, before, "authored values stay verbatim");
    assert_eq!(
        read_vectors(),
        paid,
        "existing text hash, key, vector bytes and row identity stay unchanged"
    );
    let pool = crate::ReadPool::open(&archive).unwrap();
    let reader = pool.reader().unwrap();
    let annotation = reader
        .annotation(&polylogue_model::RevisionReference::exact(
            "authored".into(),
            "authored".into(),
        ))
        .unwrap()
        .unwrap();
    assert_eq!(annotation.fact.links.len(), 1);
    assert_eq!(annotation.fact.links[0].role, LinkRole::About);
    assert_eq!(
        annotation.fact.links[0].reference,
        Reference::Message(polylogue_model::MessageId::parse("claude-code:stable").unwrap())
    );
    assert_eq!(annotation.fact.text(), Some("exact authored value"));
}
