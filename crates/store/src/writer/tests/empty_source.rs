use super::*;

#[test]
fn empty_source_keeps_its_blob_and_committed_revision() {
    let w = test_archive();
    let mut bytes_only = crate::fixture::writer::step(
        "empty-source",
        "fixture",
        "empty.jsonl",
        Output::default(),
        0,
        0,
    );
    bytes_only.length = 0;
    bytes_only.parse.clear();
    let prepared = w.archive.prepare_bytes(&b""[..]).unwrap();
    let hash = prepared.hash();
    let stored = w.writer.store_bytes(prepared, bytes_only).unwrap();
    assert_eq!(stored.length, 0);
    let archive = Connection::open_in_memory().unwrap();
    crate::source::attach(
        &archive,
        &w.archive.paths,
        &[crate::source::ArchiveSchema::Inputs],
    )
    .unwrap();
    assert_eq!(
        archive
            .query_row("SELECT count(*) FROM inputs.extent", [], |row| row
                .get::<_, i64>(0))
            .unwrap(),
        0
    );
    assert_eq!(
        archive
            .query_row(
                "SELECT count(*) FROM inputs.revision WHERE input='empty-source' AND length=0",
                [],
                |row| row.get::<_, i64>(0)
            )
            .unwrap(),
        1
    );
    assert_eq!(archive.query_row("SELECT count(*) FROM inputs.observation WHERE input='empty-source' AND kind='first' AND length=0", [], |row| row.get::<_, i64>(0)).unwrap(), 1);
    let descriptor: Vec<u8> = archive
        .query_row(
            "SELECT location FROM inputs.blob WHERE hash=?1 AND length=0",
            [&hash.0[..]],
            |row| row.get(0),
        )
        .unwrap();
    let extent = hashed_blobs::Extent::decode(&descriptor).unwrap();
    assert_eq!(extent.decoded_len, 0);
    assert!(extent.len > 0);
    let committed: i64 = archive
        .query_row(
            "SELECT committed_length FROM inputs.segment_file WHERE name=?1",
            [&extent.segment],
            |row| row.get(0),
        )
        .unwrap();
    assert!(u64::try_from(committed).unwrap() >= extent.offset + extent.len);
    assert_eq!(
        crate::blobs::read(&archive, &w.archive.blobs().unwrap(), &hash).unwrap(),
        b""
    );
    let source_commit =
        crate::source::parse_commit(&archive, "empty-source", stored.chain, 0, None).unwrap();
    let committed: i64 = archive
        .query_row(
            "SELECT commit_number FROM inputs.revision WHERE input='empty-source'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert!(committed > 0);
    assert_eq!(source_commit.sequence, committed);
    assert!(source_commit.observation.is_some());
}
