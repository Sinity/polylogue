use super::*;

#[test]
fn sqlite_and_io_failures_are_classified_by_what_ends_them() {
    use polylogue_model::{Cause, HasCause as _};
    for (code, cause) in [
        (rusqlite::ffi::SQLITE_BUSY, Cause::Transient),
        (rusqlite::ffi::SQLITE_LOCKED, Cause::Transient),
        (rusqlite::ffi::SQLITE_IOERR, Cause::Transient),
        (rusqlite::ffi::SQLITE_FULL, Cause::Environment),
        (rusqlite::ffi::SQLITE_READONLY, Cause::Environment),
        (rusqlite::ffi::SQLITE_PERM, Cause::Environment),
        (rusqlite::ffi::SQLITE_CORRUPT, Cause::StoredData),
        (rusqlite::ffi::SQLITE_INTERRUPT, Cause::Stopping),
        (rusqlite::ffi::SQLITE_CONSTRAINT, Cause::Bug),
    ] {
        let error = StoreError::Sqlite(rusqlite::Error::SqliteFailure(
            rusqlite::ffi::Error::new(code),
            None,
        ));
        assert_eq!(error.cause(), cause, "{error}");
    }
    for (kind, cause) in [
        (std::io::ErrorKind::PermissionDenied, Cause::Environment),
        (std::io::ErrorKind::ReadOnlyFilesystem, Cause::Environment),
        (std::io::ErrorKind::InvalidInput, Cause::Bug),
        (std::io::ErrorKind::Interrupted, Cause::Transient),
        (std::io::ErrorKind::TimedOut, Cause::Transient),
    ] {
        assert_eq!(StoreError::Io(kind.into()).cause(), cause, "{kind:?}");
    }
    // A stop carried through an I/O error is still a stop.
    assert_eq!(
        StoreError::Io(std::io::Error::other(StoreError::Stopped)).cause(),
        Cause::Stopping
    );
    assert_eq!(
        StoreError::Invalid("refused content".into()).cause(),
        Cause::Request
    );
    assert_eq!(StoreError::internal("broken").cause(), Cause::Bug);
}

#[test]
fn a_group_member_keeps_the_group_failure_cause_and_code() {
    use polylogue_model::{Cause, Code, HasCause as _};
    let busy = StoreError::Sqlite(rusqlite::Error::SqliteFailure(
        rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_BUSY),
        None,
    ));
    let member = busy.for_group_member();
    assert_eq!(
        (member.cause(), member.code()),
        (Cause::Transient, Code::Busy)
    );
    assert!(!member.cause().recurs());
    let bug = StoreError::internal("broken").for_group_member();
    assert_eq!((bug.cause(), bug.code()), (Cause::Bug, Code::Internal));
    assert!(bug.cause().recurs());
    assert!(matches!(
        StoreError::Stopped.for_group_member(),
        StoreError::Stopped
    ));
}

#[test]
fn a_value_longer_than_a_cell_holds_is_a_typed_refusal_of_its_content() {
    use polylogue_model::{Cause, HasCause as _};
    let conn = rusqlite::Connection::open_in_memory().unwrap();
    // Past SQLITE_LIMIT_LENGTH (1,000,000,000 bytes by default); SQLite
    // refuses it before allocating.
    let error: StoreError = conn
        .query_row("SELECT zeroblob(2000000000)", [], |r| {
            r.get::<_, Vec<u8>>(0)
        })
        .unwrap_err()
        .into();
    assert!(matches!(error, StoreError::ValueTooLong), "{error:?}");
    assert!(error.is_refusal());
    assert_eq!(error.cause(), Cause::Content);
    assert_eq!(error.code(), polylogue_model::Code::Refused);
}
