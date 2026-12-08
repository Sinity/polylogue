use super::copy;
use rusqlite::Connection;
use std::time::Duration;

/// A writer, a reader and the copy's own connection on one database in
/// write-ahead-log mode, with no automatic copy.
fn connections() -> (tempfile::TempDir, Connection, Connection, Connection) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("index.db");
    let writer = Connection::open(&path).unwrap();
    writer
        .execute_batch(
            "PRAGMA journal_mode=WAL; PRAGMA wal_autocheckpoint=0;
             CREATE TABLE t(v BLOB);",
        )
        .unwrap();
    let reader = Connection::open(&path).unwrap();
    let copier = Connection::open(&path).unwrap();
    (dir, writer, reader, copier)
}

fn write(writer: &Connection, rows: usize) {
    writer
        .execute(
            "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < ?1)
             INSERT INTO t SELECT randomblob(3000) FROM n",
            [rows as i64],
        )
        .unwrap();
}

/// The present contract of the index log's copy: with no reader it copies
/// the whole log and the next commit starts the log over; a reader on an
/// earlier state of the log stops it at what that reader sees, whether or
/// not the copy waits, and the writer is never held: the log grows by every
/// later commit until the reader ends, and is then copied whole and started
/// over (docs/architecture.md, index commits).
#[test]
fn the_copy_takes_what_no_reader_holds_and_never_holds_the_writer() {
    let (_dir, writer, reader, copier) = connections();
    write(&writer, 50);
    let whole = copy(&copier, Duration::ZERO).unwrap();
    assert!(!whole.busy);
    assert!(whole.log > 0);
    assert_eq!(whole.frames, whole.log);

    // The next commit writes the log from its start.
    write(&writer, 10);
    let restarted = copy(&copier, Duration::ZERO).unwrap();
    assert!(restarted.log < whole.log, "{restarted:?} after {whole:?}");
    assert_eq!(restarted.frames, restarted.log);

    // A reader on this state of the log, then more commits.
    write(&writer, 10);
    reader
        .execute_batch("BEGIN; SELECT count(*) FROM t;")
        .unwrap();
    write(&writer, 50);
    let held = copy(&copier, Duration::ZERO).unwrap();
    assert!(held.busy);
    assert!(held.frames < held.log, "{held:?}");
    // A copy that waits gives up when the wait ends, with the same result.
    let waited = copy(&copier, Duration::from_millis(50)).unwrap();
    assert_eq!(waited, held);
    // The writer goes on, and the log grows.
    write(&writer, 50);
    let grown = copy(&copier, Duration::ZERO).unwrap();
    assert!(grown.busy);
    assert!(grown.log > held.log, "{grown:?} after {held:?}");
    assert_eq!(grown.frames, held.frames);

    reader.execute_batch("COMMIT").unwrap();
    let after = copy(&copier, Duration::ZERO).unwrap();
    assert!(!after.busy);
    assert_eq!((after.log, after.frames), (grown.log, grown.log));
    write(&writer, 10);
    let started_over = copy(&copier, Duration::ZERO).unwrap();
    assert!(started_over.log < after.log, "{started_over:?}");
}
