use super::Unit;
use rusqlite::Connection;

/// A file database shaped like an index table: a keyed upsert target with
/// secondary indexes, filled before the batch so its pages predate it.
fn index_like(dir: &std::path::Path) -> Connection {
    let conn = Connection::open(dir.join("index.db")).unwrap();
    conn.execute_batch(
        "PRAGMA journal_mode=WAL; PRAGMA temp_store=FILE; PRAGMA cache_size=-65536;
         CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT) STRICT;
         CREATE TABLE statement(pk INTEGER PRIMARY KEY AUTOINCREMENT, chain INTEGER NOT NULL,
             id TEXT NOT NULL, session TEXT, hash BLOB NOT NULL CHECK (length(hash) = 16),
             UNIQUE (chain, id)) STRICT;
         CREATE INDEX statement_session ON statement(session);
         CREATE INDEX statement_hash ON statement(hash);",
    )
    .unwrap();
    let unit = Unit::begin(&conn).unwrap();
    for n in 0..20_000_i64 {
        insert(&unit, 0, n);
    }
    unit.commit().unwrap();
    conn
}

fn insert(conn: &Connection, chain: i64, n: i64) -> i64 {
    let hash = blake3::hash(&[chain.to_le_bytes(), n.to_le_bytes()].concat());
    conn.prepare_cached(
        "INSERT INTO statement(chain, id, session, hash) VALUES (?1, ?2, ?3, ?4)
         ON CONFLICT(chain, id) DO UPDATE SET session=excluded.session, hash=excluded.hash
         RETURNING pk",
    )
    .unwrap()
    .query_row(
        rusqlite::params![
            chain,
            format!("message-{n}"),
            format!("session-{}", n.wrapping_mul(7919) % 997),
            &hash.as_bytes()[..16]
        ],
        |row| row.get(0),
    )
    .unwrap()
}

/// Bytes this thread has handed to `write` calls so far.
fn written_by_this_thread() -> u64 {
    std::fs::read_to_string("/proc/thread-self/io")
        .unwrap()
        .lines()
        .find_map(|line| line.strip_prefix("wchar: "))
        .unwrap()
        .parse()
        .unwrap()
}

/// Many units joining one batch write nothing before the batch commits:
/// no statement journal spills to a file however many rows they change.
/// Each unit used to take a savepoint, and the journal it kept grew with
/// every page the batch's statements touched.
#[test]
fn units_joining_a_batch_write_no_journal_before_its_commit() {
    let dir = tempfile::tempdir().unwrap();
    let conn = index_like(dir.path());
    let batch = Unit::begin(&conn).unwrap();
    insert(&batch, 1, 0);
    // One larger statement early in the batch: a journal that spilled to a
    // file would carry every later statement's journal through it.
    batch
        .execute(
            "INSERT INTO statement(chain, id, session, hash)
             SELECT 0, id, session || '+', hash FROM statement WHERE chain = 0 AND pk % 2 = 0
             ON CONFLICT(chain, id) DO UPDATE SET session=excluded.session",
            [],
        )
        .unwrap();
    batch.release_into_batch().unwrap();
    let before = written_by_this_thread();
    for chain in 2..202_i64 {
        let unit = Unit::begin(&conn).unwrap();
        for n in 0..200 {
            insert(&unit, chain, n * 97 % 20_000);
        }
        unit.release_into_batch().unwrap();
    }
    let during = written_by_this_thread() - before;
    conn.execute_batch("COMMIT").unwrap();
    assert!(
        during < 1 << 20,
        "40,000 rows in 200 units wrote {during} bytes before their commit"
    );
    let rows: i64 = conn
        .query_row("SELECT count(*) FROM statement", [], |row| row.get(0))
        .unwrap();
    assert_eq!(rows, 20_000 + 1 + 200 * 200);
}

/// A unit refused before it changed a row leaves its batch as it was.
#[test]
fn a_unit_refused_before_writing_keeps_its_batch() {
    let dir = tempfile::tempdir().unwrap();
    let conn = index_like(dir.path());
    let batch = Unit::begin(&conn).unwrap();
    insert(&batch, 1, 1);
    batch.release_into_batch().unwrap();
    {
        let refused = Unit::begin(&conn).unwrap();
        let _ = refused
            .query_row("SELECT count(*) FROM statement", [], |row| {
                row.get::<_, i64>(0)
            })
            .unwrap();
    }
    assert!(!conn.is_autocommit());
    conn.execute_batch("COMMIT").unwrap();
    let kept: i64 = conn
        .query_row(
            "SELECT count(*) FROM statement WHERE chain = 1",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(kept, 1);
}

/// A unit refused after it changed rows cannot be separated from its
/// batch: the whole batch rolls back, and nothing of either is kept.
#[test]
fn a_unit_refused_after_writing_rolls_its_batch_back() {
    let dir = tempfile::tempdir().unwrap();
    let conn = index_like(dir.path());
    let batch = Unit::begin(&conn).unwrap();
    insert(&batch, 1, 1);
    batch.release_into_batch().unwrap();
    {
        let refused = Unit::begin(&conn).unwrap();
        insert(&refused, 2, 1);
    }
    assert!(conn.is_autocommit());
    let kept: i64 = conn
        .query_row(
            "SELECT count(*) FROM statement WHERE chain > 0",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(kept, 0);
}

/// A statement inside a transaction may change any number of existing
/// pages (here 47 MB). A journal that spills to a file at a limit of a
/// multiple of 128 KiB fails it with `SQLITE_FULL` on a disk with room.
#[test]
fn a_statement_that_changes_many_existing_pages_succeeds() {
    let dir = tempfile::tempdir().unwrap();
    let conn = Connection::open(dir.path().join("index.db")).unwrap();
    conn.execute_batch(
        "PRAGMA journal_mode=WAL; PRAGMA temp_store=FILE;
         CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT) STRICT;
         CREATE TABLE page(pk INTEGER PRIMARY KEY, body BLOB NOT NULL) STRICT;
         WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 12000)
         INSERT INTO page SELECT i, zeroblob(3500) FROM n;",
    )
    .unwrap();
    let unit = Unit::begin(&conn).unwrap();
    let changed = unit
        .execute("UPDATE page SET body = randomblob(3500)", [])
        .unwrap();
    assert_eq!(changed, 12_000);
    unit.commit().unwrap();
}

#[test]
fn writer_profile_counts_outer_lock_attempts_including_refusals() {
    crate::activity::enable_writer_profile();
    std::thread::Builder::new()
        .name(crate::writer::WRITER_THREAD.into())
        .spawn(|| {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("index.db");
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch("CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT)")
                .unwrap();
            let batch = Unit::begin(&conn).unwrap();
            Unit::begin(&conn).unwrap().commit().unwrap();
            batch.commit().unwrap();
            let peer = Connection::open(path).unwrap();
            peer.execute_batch("BEGIN IMMEDIATE").unwrap();
            conn.busy_timeout(std::time::Duration::ZERO).unwrap();
            assert!(Unit::begin(&conn).is_err());
            assert!(conn.is_autocommit());
            peer.execute_batch("ROLLBACK").unwrap();
            Unit::begin(&conn).unwrap().commit().unwrap();
        })
        .unwrap()
        .join()
        .unwrap();
    let h = crate::activity::writer_profile().write_starts;
    assert_eq!(h.failed, 1);
    assert_eq!(
        h.under_1_ms
            + h.from_1_to_10_ms
            + h.from_10_to_100_ms
            + h.from_100_to_1000_ms
            + h.at_least_1_s,
        3
    );
}
