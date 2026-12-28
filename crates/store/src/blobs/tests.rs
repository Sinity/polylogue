use super::*;

/// The segment is cut back to its committed end when a writer opens, so an
/// end recorded behind the one already committed is refused and the stored
/// end stays.
#[test]
fn the_committed_segment_end_only_grows() {
    let conn = rusqlite::Connection::open_in_memory().unwrap();
    crate::authored_records::test_db::attach(
        &conn,
        "inputs",
        &crate::schema::INPUTS.steps.concat(),
    );
    let segment = crate::paths::segment_name(1);
    let end = |conn: &rusqlite::Connection| -> i64 {
        conn.query_row(
            "SELECT committed_length FROM inputs.segment_file WHERE name = ?1",
            [&segment],
            |row| row.get(0),
        )
        .unwrap()
    };
    record_committed_end(&conn, &segment, 100).unwrap();
    record_committed_end(&conn, &segment, 100).unwrap();
    record_committed_end(&conn, &segment, 250).unwrap();
    assert_eq!(end(&conn), 250);
    assert!(matches!(
        record_committed_end(&conn, &segment, 120),
        Err(crate::StoreError::Internal(_))
    ));
    assert_eq!(end(&conn), 250);
    // Each segment keeps its own length.
    let next = crate::paths::segment_name(2);
    record_committed_end(&conn, &next, 10).unwrap();
    assert_eq!(end(&conn), 250);
}
