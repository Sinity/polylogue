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

#[derive(Debug, PartialEq)]
struct PaidRow {
    id: i64,
    vector: Vec<u8>,
    paid_at: i64,
}

#[derive(Debug, PartialEq)]
struct State {
    rows: Vec<PaidRow>,
    sequence: i64,
    revision: i64,
}

fn state(v: &Vectors) -> State {
    let rows = v
        .conn
        .prepare("SELECT id,vector,embedded_at FROM vectors.vector ORDER BY id")
        .unwrap()
        .query_map([], |r| {
            Ok(PaidRow {
                id: r.get(0)?,
                vector: r.get(1)?,
                paid_at: r.get(2)?,
            })
        })
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    let sequence = v
        .conn
        .query_row(
            "SELECT coalesce(max(seq),0) FROM vectors.sqlite_sequence WHERE name='vector'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    State {
        rows,
        sequence,
        revision: v.revision(KEY).unwrap(),
    }
}

#[test]
fn every_restore_order_keeps_the_newest_purchase_and_strict_repeat_writes_nothing() {
    for order in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let dir = tempfile::tempdir().unwrap();
        let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
        let mut v = Vectors::writer(&archive, 256).unwrap();
        let versions = [
            paid(1, 10, &[1., 0.]),
            paid(1, 20, &[0., 1.]),
            paid(1, 30, &[-1., 0.]),
        ];
        let batch = order.map(|i| versions[i].clone());
        assert!(
            v.restore(&batch)
                .unwrap()
                .iter()
                .all(|r| !matches!(r, VectorRestoreOutcome::Refused(_)))
        );
        assert_eq!(
            state(&v).rows,
            vec![PaidRow {
                id: 1,
                vector: versions[2].vector.clone(),
                paid_at: 30
            }]
        );
        let before = state(&v);
        let changes = v.conn.total_changes();
        assert_eq!(
            v.restore(&[versions[2].clone(), versions[0].clone()])
                .unwrap(),
            vec![VectorRestoreOutcome::Present; 2]
        );
        assert_eq!(state(&v), before, "order={order:?}");
        assert_eq!(
            v.conn.total_changes(),
            changes,
            "no trigger or row write on repeat/older input"
        );
    }
}

#[test]
fn paid_time_only_changes_are_written_and_ambiguous_or_dimension_conflicts_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let mut v = Vectors::writer(&archive, 256).unwrap();
    let original = paid(1, 10, &[1., 0.]);
    assert_eq!(
        v.restore(std::slice::from_ref(&original)).unwrap(),
        vec![VectorRestoreOutcome::Stored]
    );
    let before = state(&v);
    let newer = paid(1, 20, &[1., 0.]);
    assert_eq!(
        v.restore(std::slice::from_ref(&newer)).unwrap(),
        vec![VectorRestoreOutcome::Stored]
    );
    let after = state(&v);
    assert_eq!(
        after.rows,
        vec![PaidRow {
            id: before.rows[0].id,
            vector: original.vector,
            paid_at: 20
        }]
    );
    assert_eq!(after.sequence, before.sequence);
    assert_eq!(
        after.revision,
        before.revision + 1,
        "actual row trigger advances once"
    );
    for (invalid, reason) in [
        (
            paid(1, 20, &[0., 1.]),
            "this address holds different vector values with the same purchase time",
        ),
        (
            paid(1, 30, &[1., 0., 0.]),
            "this address has another vector dimension under the same embedding key",
        ),
    ] {
        assert_eq!(
            v.restore(&[invalid]).unwrap(),
            vec![VectorRestoreOutcome::Refused(reason.into())]
        );
        assert_eq!(state(&v), after);
    }
    let mut overflow = paid(1, 30, &[1., 0.]);
    overflow.dims = i64::MAX;
    assert_eq!(
        v.restore(&[overflow]).unwrap(),
        vec![VectorRestoreOutcome::Refused(
            "it holds 8 bytes, not 9223372036854775807 four-byte values".into()
        )]
    );
    let mut chunk = paid(1, 30, &[0., 1.]);
    chunk.chunk = 1;
    let mut model = paid(1, 30, &[1., 0., 0.]);
    model.model = "synthetic/model/3/document/unit".into();
    assert_eq!(
        v.restore(&[chunk, model]).unwrap(),
        vec![VectorRestoreOutcome::Stored; 2]
    );
    let addressed: Vec<(i64, i64, String, Vec<u8>, i64)> = v
        .conn
        .prepare("SELECT id,chunk,embedding_key,vector,embedded_at FROM vectors.vector ORDER BY id")
        .unwrap()
        .query_map([], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
        })
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    let bytes =
        |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    assert_eq!(
        addressed,
        vec![
            (1, 0, KEY.to_string(), bytes(&[1., 0.]), 20),
            (2, 1, KEY.to_string(), bytes(&[0., 1.]), 30),
            (
                3,
                0,
                "synthetic/model/3/document/unit".to_string(),
                bytes(&[1., 0., 0.]),
                30
            ),
        ],
        "full model and chunk stay in the address"
    );
}

#[test]
fn mixed_restore_uses_row_revisions_and_refreshes_replacements_in_the_same_snapshot() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let mut v = Vectors::writer(&archive, 256).unwrap();
    v.restore(&[paid(1, 10, &[1., 0.]), paid(2, 10, &[1., 0.])])
        .unwrap();
    let old = Vectors::snapshot(&archive, 256).unwrap();
    let base = old.load(KEY).unwrap();
    let before = state(&v);
    assert_eq!(
        v.restore(&[
            paid(1, 20, &[0., 1.]),
            paid(3, 20, &[-1., 0.]),
            paid(2, 30, &[1., 0.]),
        ])
        .unwrap(),
        vec![VectorRestoreOutcome::Stored; 3]
    );
    let after = state(&v);
    assert_eq!(
        after.revision,
        before.revision + 3,
        "UPDATE + INSERT + paid-time UPDATE each advance the actual model trigger"
    );
    assert_eq!(
        after.sequence,
        before.sequence + 1,
        "updates keep their IDs"
    );
    let fresh = Vectors::snapshot(&archive, 256).unwrap();
    let refreshed = Arc::new(fresh.bring(&base).unwrap());
    assert_eq!(refreshed.vectors(), 3);
    assert_eq!(
        refreshed.rows_read, 4,
        "one appended-row probe plus one three-row reload"
    );
    assert_eq!(refreshed.revision, after.revision);
    let ranked = refreshed.similarity(&[1., 0.]).unwrap();
    assert_eq!(ranked.of(&[1]), Some(0.));
    assert_eq!(ranked.of(&[2]), Some(1.));
    assert_eq!(ranked.of(&[3]), Some(-1.));
    let older = Arc::new(old.bring(&base).unwrap());
    assert_eq!(older.revision, base.revision);
    assert_eq!(older.vectors(), 2);
    assert_eq!(older.similarity(&[1., 0.]).unwrap().of(&[1]), Some(1.));
    // A metadata-only update is also visible without advancing max row ID.
    v.restore(&[paid(1, 40, &[0., 1.])]).unwrap();
    let newest = Vectors::snapshot(&archive, 256).unwrap();
    let metadata = newest.bring(&refreshed).unwrap();
    assert_eq!(metadata.revision, refreshed.revision + 1);
    assert_eq!(metadata.rows_read, 3);
    assert_eq!(state(&v).sequence, after.sequence);
    let held = newest.bring(&metadata).unwrap();
    assert_eq!(
        held.rows_read, 0,
        "unchanged revisions keep incremental no-op behavior"
    );
}

#[test]
fn delete_reinsert_does_not_keep_the_old_run_and_plain_append_stays_incremental() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let mut v = Vectors::writer(&archive, 256).unwrap();
    v.restore(&[paid(1, 10, &[1., 0.]), paid(2, 10, &[0., 1.])])
        .unwrap();
    let base = v.load(KEY).unwrap();
    // Nothing in the product deletes a vector; a delete raises the key's
    // revision by one, as the writer raises it once per changed row.
    v.conn
        .execute_batch(&format!(
            "DELETE FROM vectors.vector WHERE text_hash=x'01' AND embedding_key='{KEY}';
             UPDATE vectors.key_revision SET revision = revision + 1 WHERE embedding_key='{KEY}';"
        ))
        .unwrap();
    v.restore(&[paid(1, 20, &[-1., 0.])]).unwrap();
    let replaced = Arc::new(v.bring(&base).unwrap());
    assert_eq!(replaced.revision, base.revision + 2);
    assert_eq!(replaced.vectors(), 2);
    assert_eq!(replaced.similarity(&[1., 0.]).unwrap().of(&[1]), Some(-1.));
    v.restore(&[paid(3, 30, &[1., 0.])]).unwrap();
    let appended = v.bring(&replaced).unwrap();
    assert_eq!(appended.rows_read, 1);
    assert_eq!(appended.vectors(), 3);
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
    let base = v.load(KEY).unwrap();
    assert_eq!(base.vectors(), 3);
    v.restore(&[paid(4, 20, &[0., 1.])]).unwrap();
    let appended = v.bring(&base).unwrap();
    assert_eq!((appended.vectors(), appended.rows_read), (4, 1));
    let other = "synthetic/failure/2/document/unit";
    v.fail(
        other,
        &[9],
        "refused",
        &polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH),
    )
    .unwrap();
    let empty = v.load(other).unwrap();
    assert_eq!(empty.vectors(), 0);
    assert_eq!(empty.revision, 1);
    let mut incoming = paid(8, 20, &[1., 0.]);
    incoming.model = other.into();
    v.restore(&[incoming]).unwrap();
    let loaded = v.bring(&empty).unwrap();
    assert_eq!((loaded.vectors(), loaded.rows_read), (1, 1));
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
    original.restore(std::slice::from_ref(&value)).unwrap();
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
