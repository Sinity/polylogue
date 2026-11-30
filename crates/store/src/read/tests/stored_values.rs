//! What a reader makes of stored time accuracy and message production records.

use crate::StoreError;
use crate::fixture::writer::{WriterArchive, message_in};
use polylogue_model::{
    Precision, Role, Session, SessionId, SessionKind, TimeAccuracy, TimeQuality, Timestamp,
};

/// Bounded times a source states come back with their bounds, and the
/// session's last activity is its message's time.
#[test]
fn bounded_times_survive_storage() {
    let id = SessionId::parse("claude-code:clock").unwrap();
    let bounded = TimeAccuracy {
        quality: TimeQuality::Intrinsic,
        precision: Some(Precision::Bounded),
        until: Timestamp::from_unix_ms(10_000),
    };
    let start = Timestamp::from_unix_ms(0).unwrap();
    let mut session = Session::new(id.clone(), SessionKind::Main);
    session.started = Some(start);
    session.started_quality = bounded.quality;
    session.started_precision = bounded.precision;
    session.started_until = bounded.until;
    let at = Timestamp::from_unix_ms(5_000).unwrap();
    let accuracy = TimeAccuracy {
        until: Timestamp::from_unix_ms(9_000),
        ..bounded
    };
    let mut message = message_in(
        "claude-code:clock",
        "claude-code:clock-message",
        Role::Assistant,
        5_000,
        vec![],
    );
    message.at_quality = accuracy.quality;
    message.at_precision = accuracy.precision;
    message.at_until = accuracy.until;
    let mut w = WriterArchive::new();
    w.write_session(session, vec![message]);
    assert_eq!(
        w.rows("SELECT last_active_at FROM session WHERE id = 'claude-code:clock'")[0]["last_active_at"],
        5_000
    );
    let reads = w.reads().unwrap();
    let reader = reads.reader().unwrap();
    let stored = reader.session(&id).unwrap().unwrap();
    assert_eq!(
        (stored.started, stored.time_accuracy()),
        (Some(start), bounded)
    );
    let messages = reader.messages(&id, false).unwrap();
    assert_eq!(
        (messages[0].at, messages[0].time_accuracy()),
        (Some(at), accuracy)
    );
}

/// One stored message whose `column` then holds `value`, read.
fn read_with(column: &str, value: &str) -> StoreError {
    let mut w = WriterArchive::new();
    w.write(
        "decode",
        vec![message_in(
            "claude-code:decode",
            "claude-code:decode-message",
            Role::Assistant,
            1_000,
            vec![],
        )],
    );
    let index = rusqlite::Connection::open(w.archive.paths.index_db()).unwrap();
    assert_eq!(
        index
            .execute(&format!("UPDATE message SET {column} = ?1"), [value])
            .unwrap(),
        1
    );
    let reads = w.reads().unwrap();
    reads
        .reader()
        .unwrap()
        .messages(&SessionId::parse("claude-code:decode").unwrap(), false)
        .unwrap_err()
}

/// A production record, quota or reported cost of a shape its type does not
/// take is a read error, never an empty value. (The columns hold valid JSON
/// only.)
#[test]
fn unparseable_production_columns_fail_the_read() {
    for (column, what) in [
        ("production_json", "an unparseable production record"),
        ("quota_json", "an unparseable quota"),
        ("reported_cost_usd", "an unparseable reported cost"),
    ] {
        let error = read_with(column, "\"not a record\"");
        let wanted = format!("message claude-code:decode-message has {what}");
        assert!(
            matches!(
                &error,
                StoreError::StoredValue { column: Some(0), reason } if *reason == wanted
            ),
            "{column}: {error:?}"
        );
    }
}
