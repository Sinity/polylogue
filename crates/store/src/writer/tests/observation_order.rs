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
