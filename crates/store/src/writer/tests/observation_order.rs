use super::*;

fn sightings(w: &TestArchive, times: &[i64]) {
    let group = times
        .iter()
        .enumerate()
        .map(|(position, at)| {
            let mut b = batch("input", Route::Live, 0, vec![], &[]);
            b.parse.clear();
            b.length = 1;
            let observation = b.observation.as_mut().unwrap();
            observation.seen_at_ms = *at;
            observation.path = format!("location-{}", if times.len() == 1 { 0 } else { *at });
            observation.path_bytes = observation.path.as_bytes().to_vec();
            let bodies = if position == 0 {
                vec![w.archive.prepare_bytes(&b"x"[..]).unwrap()]
            } else {
                b.change = crate::Change::Unchanged;
                vec![]
            };
            crate::fixture::changes::PreparedBatch::new(b, bodies)
        })
        .collect();
    w.writer
        .archive()
        .commit_batches(group)
        .unwrap()
        .outcome
        .into_iter()
        .collect::<Result<Vec<_>>>()
        .unwrap();
}

#[test]
fn the_latest_observation_is_the_last_inserted_despite_earlier_times() {
    let w = test_archive();
    sightings(&w, &[900, 1, 500, 2]);
    let db = crate::archive::open_read(&w.archive.paths.inputs_db()).unwrap();
    assert_eq!(
        db.query_row(
            "SELECT CAST(path_bytes AS TEXT) FROM observation ORDER BY id DESC LIMIT 1",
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
        sightings(&w, &[seen_at]);
        let db = crate::archive::open_read(&w.archive.paths.inputs_db()).unwrap();
        ids.push(
            db.query_row("SELECT id FROM observation", [], |r| r.get::<_, String>(0))
                .unwrap(),
        );
        coordinates.push(
            db.query_row(
                "SELECT commit_number,substr(id,1,33),input,CAST(path_bytes AS TEXT) FROM observation",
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
