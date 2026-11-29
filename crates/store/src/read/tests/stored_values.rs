//! What a reader makes of stored time accuracy and message attributes.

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

/// One stored message whose attributes `attrs_json` then replaces, read.
fn read_with_attrs(attrs_json: &str) -> StoreError {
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
            .execute("UPDATE message SET attrs_json = ?1", [attrs_json])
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

/// Attributes that do not parse, or an `attrs` entry that is not an object,
/// are a read error, never empty attributes.
#[test]
fn unreadable_message_attrs_fail_the_read() {
    for attrs in ["{not json", "{\"attrs\":[1]}"] {
        let error = read_with_attrs(attrs);
        assert!(
            matches!(
                &error,
                StoreError::StoredValue { column: Some(0), reason }
                    if reason == "message claude-code:decode-message has unparseable attributes"
            ),
            "{attrs}: {error:?}"
        );
    }
}
