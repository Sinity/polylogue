use super::{ALL_HELD, AllHeld, Copied, Kept, KeptCounts, copy};
use rusqlite::Connection;
use std::time::{Duration, Instant};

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

fn log_size(dir: &tempfile::TempDir) -> u64 {
    std::fs::metadata(dir.path().join("index.db-wal"))
        .map(|m| m.len())
        .unwrap_or(0)
}

/// The present contract of the index log's copy: with no reader it copies
/// the whole log, which the writer then truncates, so the next commit
/// appends to an empty file; a reader on an earlier state of the log stops it at what that
/// reader sees, whether or not the copy waits, and the writer is never
/// held: the log grows by every later commit until the reader ends, and is
/// then copied whole and truncated (docs/architecture.md, index commits).
#[test]
fn the_copy_takes_what_no_reader_holds_and_never_holds_the_writer() {
    let (dir, mut writer, reader, copier) = connections();
    write(&writer, 50);
    let whole = copy(&copier, Duration::ZERO).unwrap();
    assert!(!whole.busy);
    assert!(whole.log > 0);
    assert!(whole.whole());
    assert!(super::truncate_copied(&mut writer).unwrap());
    assert_eq!(log_size(&dir), 0);

    // The next commit appends to the empty log.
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
    assert!(!held.whole());
    assert!(!held.waited_for_progress);
    // A copy that waits gives up when the wait ends, as far as the other.
    let waited = copy(&copier, Duration::from_millis(50)).unwrap();
    let expected = Copied {
        waited_for_progress: true,
        ..held
    };
    assert_eq!(waited, expected);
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
    assert!(super::truncate_copied(&mut writer).unwrap());
    assert_eq!(log_size(&dir), 0);
}

/// The sync goes through SQLite's own open file. It needs no lock, so an open
/// write and a reader go on, and neither loses the locks it holds.
#[test]
fn a_sync_leaves_the_locks_of_a_writer_and_a_reader_alone() {
    let (dir, mut writer, reader, copier) = connections();
    write(&writer, 50);
    reader
        .execute_batch("BEGIN; SELECT count(*) FROM t;")
        .unwrap();
    writer
        .execute_batch("BEGIN IMMEDIATE; INSERT INTO t VALUES (zeroblob(100));")
        .unwrap();
    copy(&copier, Duration::ZERO).unwrap();
    super::sync(&copier).unwrap();
    let mut other = Connection::open(dir.path().join("index.db")).unwrap();
    other.busy_timeout(Duration::ZERO).unwrap();
    assert!(other.execute_batch("BEGIN IMMEDIATE").is_err());
    writer.execute_batch("COMMIT").unwrap();
    assert!(!super::truncate_copied(&mut other).unwrap());
    reader.execute_batch("COMMIT").unwrap();
    copy(&copier, Duration::ZERO).unwrap();
    assert!(super::truncate_copied(&mut writer).unwrap());
}

/// A reader on the latest state of the log lets the copy take the whole log
/// but keeps the writer from truncating it; the log stays in place,
/// readable, and is truncated once that reader has gone.
#[test]
fn a_wholly_copied_log_a_reader_is_on_is_truncated_once_it_has_gone() {
    let (dir, mut writer, reader, copier) = connections();
    write(&writer, 50);
    reader
        .execute_batch("BEGIN; SELECT count(*) FROM t;")
        .unwrap();
    let copied = copy(&copier, Duration::ZERO).unwrap();
    assert!(!copied.busy);
    assert_eq!(copied.frames, copied.log);
    assert!(copied.whole(), "{copied:?}");
    let size = log_size(&dir);
    assert!(size > 0);
    // While the reader stays, the writer's attempt leaves the log.
    let started = std::time::Instant::now();
    assert!(!super::truncate_copied(&mut writer).unwrap());
    assert!(started.elapsed() < Duration::from_millis(100));
    assert_eq!(log_size(&dir), size);
    write(&writer, 1);
    let count: i64 = reader
        .query_row("SELECT count(*) FROM t", [], |r| r.get(0))
        .unwrap();
    assert_eq!(count, 50);
    reader.execute_batch("COMMIT").unwrap();
    assert!(copy(&copier, Duration::ZERO).unwrap().whole());
    assert!(super::truncate_copied(&mut writer).unwrap());
    assert_eq!(log_size(&dir), 0);
    let count: i64 = reader
        .query_row("SELECT count(*) FROM t", [], |r| r.get(0))
        .unwrap();
    assert_eq!(count, 51);
}

/// Pages the connection read from its files since the last call.
#[allow(unsafe_code)]
fn cache_misses(conn: &Connection) -> i32 {
    let (mut current, mut highest) = (0, 0);
    // SAFETY: the handle is the live connection's, borrowed for the call;
    // SQLite writes two live int outputs.
    let status = unsafe {
        rusqlite::ffi::sqlite3_db_status(
            conn.handle(),
            rusqlite::ffi::SQLITE_DBSTATUS_CACHE_MISS,
            &mut current,
            &mut highest,
            1,
        )
    };
    assert_eq!(status, rusqlite::ffi::SQLITE_OK);
    current
}

/// The writer truncates the copied log on its own connection and keeps its
/// page cache: a truncation by the copy's connection would rewrite the log's
/// header under the writer, which then drops every page it holds.
#[test]
fn the_writer_keeps_its_page_cache_across_the_truncation() {
    let (_dir, mut writer, _reader, mut copier) = connections();
    writer.execute_batch("PRAGMA cache_size = -65536").unwrap();
    write(&writer, 200);
    let scan = |conn: &Connection| -> i64 {
        conn.query_row("SELECT sum(length(v)) FROM t", [], |r| r.get(0))
            .unwrap()
    };
    scan(&writer);
    cache_misses(&writer);
    assert!(copy(&copier, Duration::ZERO).unwrap().whole());
    assert!(super::truncate_copied(&mut writer).unwrap());
    scan(&writer);
    assert_eq!(cache_misses(&writer), 0);

    // Truncated from the copy's connection instead, the writer reads the
    // pages again.
    write(&writer, 1);
    scan(&writer);
    cache_misses(&writer);
    assert!(copy(&copier, Duration::ZERO).unwrap().whole());
    assert!(super::truncate_copied(&mut copier).unwrap());
    scan(&writer);
    assert!(cache_misses(&writer) > 100);
}

#[test]
fn an_open_write_allows_the_committed_prefix_to_be_copied() {
    let (_dir, writer, reader, copier) = connections();
    write(&writer, 10);
    writer.execute_batch("BEGIN IMMEDIATE").unwrap();
    write(&writer, 5);
    let prefix = copy(&copier, Duration::ZERO).unwrap();
    assert!(prefix.whole(), "{prefix:?}");
    let count = || {
        reader
            .query_row("SELECT count(*) FROM t", [], |row| row.get::<_, i64>(0))
            .unwrap()
    };
    assert_eq!(count(), 10);
    writer.execute_batch("COMMIT").unwrap();
    assert_eq!(count(), 15);
    assert!(copy(&copier, Duration::ZERO).unwrap().whole());
}

/// The writer's warning says how often each reason kept the log, so that a
/// reader is blamed only for what a reader did.
#[test]
fn the_warning_counts_each_reason_apart() {
    let mut kept = KeptCounts::default();
    assert_eq!(kept.to_string(), "0 copies");
    for why in [Kept::Written, Kept::Short, Kept::Written, Kept::Batch] {
        kept.add(why);
    }
    assert_eq!(
        kept.to_string(),
        "4 copies (1 stopped short, 2 overtaken by a commit, 1 ended with a batch open)"
    );
}

/// How long a copy and its sync take is up to the drive, so a hold that ended
/// before its copy is followed by one twice as long, until the log is
/// truncated.
#[test]
fn a_hold_doubles_when_its_copy_took_longer() {
    let second = Duration::from_secs(1);
    let mut now = Instant::now();
    let mut held = AllHeld::default();
    let mut lengths = Vec::new();
    for _ in 0..5 {
        assert!(held.can_retry());
        held.begin(now);
        let until = held.until.unwrap();
        lengths.push((until - now).as_millis());
        // Writes it held have not gone on: no second hold catches them.
        held.begin(until + second);
        assert!(held.holds(now) && !held.holds(until));
        held.end();
        assert!(!held.can_retry(), "the expired hold was already a retry");
        now = until + second;
        held.copy_ended(Some(Kept::Written), false, now);
    }
    assert_eq!(lengths, [500, 1_000, 2_000, 4_000, 4_000]);
    held.copy_ended(None, false, now);
    held.begin(now);
    assert_eq!(held.until, Some(now + ALL_HELD));
}

/// A minute in which a reader stops copies short, stays on the end of the
/// log or keeps a copy waiting, and commits overtake others in time.
#[test]
fn a_reader_never_lengthens_a_hold() {
    let ms = Duration::from_millis;
    let start = Instant::now();
    let mut now = start;
    let mut held = AllHeld::default();
    while now < start + Duration::from_secs(60) {
        for (kept, waited, took) in [
            (Kept::Written, true, ms(1_900)),
            (Kept::Short, true, ms(2_000)),
            (Kept::TruncateBusy, false, ms(700)),
            (Kept::Batch, false, ms(100)),
            (Kept::Short, false, ms(20)),
        ] {
            held.begin(now);
            assert_eq!(held.until, Some(now + ALL_HELD));
            now += took;
            held.copy_ended(Some(kept), waited, now);
            if matches!(kept, Kept::Short | Kept::TruncateBusy) {
                assert!(!held.holds(now), "{kept:?}");
            }
            held.end();
            // A copy no write was held for says nothing of the hold.
            now += ms(900);
            held.copy_ended(Some(Kept::Written), false, now);
        }
    }
}
