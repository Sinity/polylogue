use super::*;

/// Records `b`'s observation as a disappearance.
fn observe(tx: &Connection, b: &Batch, seq: i64) {
    let rows = crate::input_rows::InputRows {
        capture_read: None,
        input: b.input.id.clone(),
        origin: b.input.format.clone(),
        chain: None,
        revision: None,
        extents: Vec::new(),
        observation: crate::archive::writer::captured::observation(
            tx,
            b,
            crate::input_rows::ObservationEffect::Deleted,
            seq,
        )
        .unwrap(),
    };
    rows.insert(tx, seq).unwrap();
}

/// The next inputs.db commit number, raised in `tx`.
fn inputs_commit(tx: &rusqlite::Transaction<'_>) -> i64 {
    crate::archive::bump_file_counter(tx, crate::source::ArchiveSchema::Inputs).unwrap() as i64
}

#[test]
fn the_latest_observation_is_the_last_inserted_despite_earlier_times() {
    let w = test_archive();
    let mut db =
        crate::archive::open_archive_writer(&w.archive, crate::source::ArchiveSchema::Inputs)
            .unwrap();
    db.execute(
        "INSERT INTO inputs.input VALUES ('input','synthetic-text')",
        [],
    )
    .unwrap();
    let tx = db.transaction().unwrap();
    let seq = inputs_commit(&tx);
    for at in [900, 1, 500, 2] {
        let mut b = batch("input", Route::Live, 0, vec![], &[]);
        let observation = b.observation.as_mut().unwrap();
        observation.seen_at_ms = at;
        observation.path = format!("location-{at}");
        observation.path_bytes = format!("location-{at}").into_bytes();
        observe(&tx, &b, seq);
    }
    tx.commit().unwrap();
    assert_eq!(
        db.query_row(
            "SELECT CAST(path_bytes AS TEXT) FROM inputs.observation ORDER BY id DESC LIMIT 1",
            [],
            |r| r.get::<_, String>(0)
        )
        .unwrap(),
        "location-2"
    );
}

#[test]
fn independent_archives_cannot_assign_the_same_observation_identity() {
    let mut ids = Vec::new();
    let mut coordinates = Vec::new();
    for seen_at in [900, 1] {
        let w = test_archive();
        let mut db =
            crate::archive::open_archive_writer(&w.archive, crate::source::ArchiveSchema::Inputs)
                .unwrap();
        db.execute(
            "INSERT INTO inputs.input VALUES ('input','synthetic-text')",
            [],
        )
        .unwrap();
        let tx = db.transaction().unwrap();
        let seq = inputs_commit(&tx);
        let mut b = batch("input", Route::Live, 0, vec![], &[]);
        b.observation.as_mut().unwrap().seen_at_ms = seen_at;
        observe(&tx, &b, seq);
        tx.commit().unwrap();
        ids.push(
            db.query_row("SELECT id FROM inputs.observation", [], |r| {
                r.get::<_, String>(0)
            })
            .unwrap(),
        );
        coordinates.push(
            db.query_row(
                "SELECT commit_number,substr(id,1,33),input,CAST(path_bytes AS TEXT) FROM inputs.observation",
                [],
                |r| {
                    Ok((
                        r.get::<_, i64>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                    ))
                },
            )
            .unwrap(),
        );
    }
    assert_eq!(coordinates[0], coordinates[1]);
    assert_ne!(ids[0], ids[1]);
}
