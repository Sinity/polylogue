use super::*;

const KEY: &str = "synthetic/model/2/document/unit";

fn paid(hash: u8, at: i64, values: &[f32]) -> StoredVector {
    StoredVector {
        text_hash: vec![hash],
        model: KEY.into(),
        chunk: 0,
        dims: values.len() as i64,
        vector: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        embedded_at: at,
    }
}

fn import(v: &mut Vectors, purchase: StoredVector) -> VectorRestoreOutcome {
    let hash = polylogue_model::BlobHash::of(&purchase.text_hash);
    v.import_vector(&VectorRecord::new(hash, purchase)).unwrap()
}

#[test]
fn a_vector_that_disagrees_with_its_size_or_with_the_stored_one_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let mut v = Vectors::writer(&archive, 256).unwrap();
    assert_eq!(
        import(&mut v, paid(1, 10, &[1., 0.])),
        VectorRestoreOutcome::Stored
    );
    let mut overflow = paid(1, 30, &[1., 0.]);
    overflow.dims = i64::MAX;
    for (refused, reason) in [
        (
            paid(1, 20, &[0., 1.]),
            "this address holds different vector values",
        ),
        (
            paid(1, 30, &[1., 0., 0.]),
            "this address has another vector dimension under the same embedding key",
        ),
        (
            overflow,
            "it holds 8 bytes, not 9223372036854775807 four-byte values",
        ),
    ] {
        assert_eq!(
            import(&mut v, refused),
            VectorRestoreOutcome::Refused(reason.into())
        );
        assert_eq!(v.revision(KEY).unwrap(), 1);
    }
    // The chunk is part of the address.
    let mut chunk = paid(1, 30, &[0., 1.]);
    chunk.chunk = 1;
    assert_eq!(import(&mut v, chunk), VectorRestoreOutcome::Stored);
    assert_eq!(v.revision(KEY).unwrap(), 2);
}

#[test]
fn seeded_old_revision_and_failed_first_loads_do_not_loop() {
    // Rows already stored under a revision of 1, as a restored vectors.db has.
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let mut v = Vectors::writer(&archive, 256).unwrap();
    for hash in 1..=3u8 {
        v.conn.execute("INSERT INTO vectors.vector(text_hash,embedding_key,chunk,chunk_chars,dims,vector,embedded_at) VALUES(?1,?2,0,6000,2,x'0000803f00000000',10)",params![vec![hash],KEY]).unwrap();
    }
    v.conn
        .execute(
            "INSERT INTO vectors.key_revision(embedding_key, revision) VALUES (?1, 1)",
            [KEY],
        )
        .unwrap();
    assert_eq!(v.revision(KEY).unwrap(), 1);
    let bring = |v: &Vectors, key: &str, held| {
        SearchFile::of(&archive, &v.archive_id().unwrap(), &key.into())
            .bring(v, held)
            .unwrap()
    };
    let base = bring(&v, KEY, None);
    assert_eq!(base.vectors(), 3);
    import(&mut v, paid(4, 20, &[0., 1.]));
    let appended = bring(&v, KEY, Some(base));
    assert_eq!((appended.vectors(), appended.revision), (4, 2));
    let other = "synthetic/failure/2/document/unit";
    v.fail(
        other,
        &[9],
        "refused",
        &polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH),
    )
    .unwrap();
    let empty = bring(&v, other, None);
    assert_eq!(empty.vectors(), 0);
    assert_eq!(empty.revision, 1);
    let mut incoming = paid(8, 20, &[1., 0.]);
    incoming.model = other.into();
    import(&mut v, incoming);
    let loaded = bring(&v, other, Some(empty));
    assert_eq!((loaded.vectors(), loaded.revision), (1, 2));
}

#[test]
fn bundle_with_vectors_round_trips_without_replacing_a_different_purchase() {
    let source = tempfile::tempdir().unwrap();
    let destination = tempfile::tempdir().unwrap();
    let (a, _first) = Archive::open_or_create(source.path()).unwrap();
    let (b, _second) = Archive::open_or_create(destination.path()).unwrap();
    let mut original = Vectors::writer(&a, 256).unwrap();
    let mut restored = Vectors::writer(&b, 256).unwrap();
    let hash = polylogue_model::BlobHash::of(b"sample");
    let mut value = paid(1, 10, &[1., 0.]);
    value.text_hash = hash.0.to_vec();
    import(&mut original, value);
    let records = original.for_text(hash).unwrap();
    assert_eq!(records.len(), 1);
    let encoded = serde_json::to_vec(&polylogue_model::bundle::Record::Vector(Box::new(
        records[0].clone(),
    )))
    .unwrap();
    let polylogue_model::bundle::Record::Vector(record) = serde_json::from_slice(&encoded).unwrap()
    else {
        panic!("vector record")
    };
    assert_eq!(
        restored.import_vector(&record).unwrap(),
        VectorRestoreOutcome::Stored
    );
    assert_eq!(
        restored.import_vector(&record).unwrap(),
        VectorRestoreOutcome::Present
    );
    let mut different = *record;
    different.purchase.vector = paid(1, 11, &[0., 1.]).vector;
    different.purchase.embedded_at = 11;
    assert!(matches!(
        restored.import_vector(&different).unwrap(),
        VectorRestoreOutcome::Refused(_)
    ));
    assert_eq!(restored.for_text(hash).unwrap(), records);
}
