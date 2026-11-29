use super::*;

fn one(value: &str) -> rusqlite::Connection {
    let conn = rusqlite::Connection::open_in_memory().unwrap();
    conn.execute_batch(&format!(
        "CREATE TABLE t(v); INSERT INTO t VALUES ({value});"
    ))
    .unwrap();
    conn
}

fn read<T>(
    conn: &rusqlite::Connection,
    f: impl Fn(&rusqlite::Row<'_>) -> rusqlite::Result<T>,
) -> rusqlite::Result<T> {
    conn.query_row("SELECT v FROM t", [], |row| f(row))
}

#[test]
fn negative_counter_column_is_refused() {
    let conn = one("-1");
    let error = read(&conn, |row| row.get::<_, u64>(0)).unwrap_err();
    assert!(
        matches!(error, rusqlite::Error::IntegralValueOutOfRange(0, -1)),
        "{error:?}"
    );
}

#[test]
fn stored_values_the_model_cannot_read_are_column_errors() {
    let failure = |error: rusqlite::Error| match error {
        rusqlite::Error::FromSqlConversionFailure(column, _, why) => (column, why.to_string()),
        other => panic!("not a column error: {other:?}"),
    };
    let (column, why) = failure(read(&one("'robot'"), |row| row.name::<Role>(0)).unwrap_err());
    assert_eq!((column, why.as_str()), (0, "unknown stored name \"robot\""));
    let (column, why) =
        failure(read(&one("'no-origin'"), |row| row.id::<SessionId>(0)).unwrap_err());
    assert_eq!(column, 0);
    assert!(
        why.starts_with("stored identity \"no-origin\" does not parse: "),
        "{why}"
    );
    let (column, why) = failure(read(&one("x'0102'"), |row| row.hash(0)).unwrap_err());
    assert_eq!(
        (column, why.as_str()),
        (0, "a stored hash has 2 bytes, not 32")
    );
    let (column, why) =
        failure(read(&one(&i64::MAX.to_string()), |row| row.time_ms(0)).unwrap_err());
    assert_eq!(
        (column, why.as_str()),
        (0, "stored time 9223372036854775807 ms is out of range")
    );
    // A value read as text first decodes the same way.
    let error = decode_name::<Role>(3, "robot".into()).unwrap_err();
    assert_eq!(failure(error), (3, "unknown stored name \"robot\"".into()));
}

#[test]
fn readable_stored_values_decode_and_null_stays_absent() {
    assert_eq!(
        read(&one("'claude-code:s1'"), |row| row.id::<SessionId>(0)).unwrap(),
        SessionId::parse("claude-code:s1").unwrap()
    );
    let null = one("NULL");
    assert_eq!(
        read(&null, |row| row.optional_id::<SessionId>(0)).unwrap(),
        None
    );
    assert_eq!(read(&null, |row| row.optional_time_ms(0)).unwrap(), None);
    assert_eq!(
        read(&one("1700000000000"), |row| row.time_ms(0)).unwrap(),
        Timestamp::from_unix_ms(1_700_000_000_000).unwrap()
    );
}

/// An unreadable stored value is the archive's fault, not a bad request.
#[test]
fn an_unreadable_stored_value_is_a_store_failure_not_a_bad_request() {
    let error = crate::StoreError::from(read(&one("-1"), |row| row.get::<_, u64>(0)).unwrap_err());
    assert!(
        matches!(
            error,
            crate::StoreError::StoredValue {
                column: Some(0),
                ..
            }
        ),
        "{error:?}"
    );
    assert_eq!(error.code(), polylogue_model::Code::Store);
}

/// No stored schema lists a closed set's names, so text a writer holds is
/// checked against the set before it is written.
#[test]
fn text_for_a_closed_set_is_checked_before_it_is_written() {
    assert_eq!(known_name::<Role>("assistant").unwrap(), "assistant");
    let error = known_name::<Role>("robot").unwrap_err();
    assert_eq!(error.code(), polylogue_model::Code::Internal);
    assert!(
        error
            .to_string()
            .contains("\"robot\" is not a stored name of"),
        "{error}"
    );
}

/// A typed value binds its own stored name and reads back as itself.
#[test]
fn a_closed_set_value_binds_its_name_and_reads_back() {
    let conn = rusqlite::Connection::open_in_memory().unwrap();
    conn.execute_batch("CREATE TABLE t(v TEXT)").unwrap();
    let mut insert = conn.prepare("INSERT INTO t VALUES (?1)").unwrap();
    bind(&mut insert, 1, &polylogue_model::SessionKind::Main).unwrap();
    insert.raw_execute().unwrap();
    let stored: String = conn.query_row("SELECT v FROM t", [], |r| r.get(0)).unwrap();
    assert_eq!(
        stored,
        polylogue_model::StoredName::as_str(polylogue_model::SessionKind::Main)
    );
    let back: polylogue_model::SessionKind = conn
        .query_row("SELECT v FROM t", [], |r| crate::row::read(r, 0, "v"))
        .unwrap();
    assert_eq!(back, polylogue_model::SessionKind::Main);
}
