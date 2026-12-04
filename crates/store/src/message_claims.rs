//! One parsed statement of a message lives in the file selected by its
//! message ID. The index commits a generation of those files with the
//! parse positions it covers. SQLite's main transaction owns the pending
//! rows so a rejected unit also rolls back its pending claim changes.

use crate::{ConnExt as _, Result, StoreError};
use rusqlite::{Connection, OpenFlags, TransactionBehavior, params, types::Value};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::JoinHandle;

const FILES: usize = 8;
const SET: &str = "message_claims_set";
const POSITION: &str = "message_claims_position";
const MEMORY: &str = ":memory:";

const SCHEMA: &str = include_str!("schema/message_claims.sql");
const VIEWS: &str = include_str!("schema/message_claim_views.sql");
const COLUMNS: &str = "input_pk,chain,message_id,session_id,source_start,source_length,
     position,record_position,order_time,at,route,finish_state,id_kind,hash,layout,
     response_key,content_name,content_group,content_start,content_length";
const WIDTH: usize = 20;

fn path(conn: &Connection) -> Option<&Path> {
    conn.path().filter(|p| !p.is_empty()).map(Path::new)
}

fn files(index: &Path, set: &str) -> Result<Vec<PathBuf>> {
    let directory = index
        .parent()
        .ok_or_else(|| StoreError::stored_data("the index has no directory"))?;
    if set.len() != 32 || !set.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(StoreError::stored_data("invalid message claims set"));
    }
    let directory = directory.join("message-claims").join(set);
    Ok((0..FILES)
        .map(|number| directory.join(format!("{number}.db")))
        .collect())
}

fn named(conn: &Connection) -> Result<Option<String>> {
    if !conn.exists(
        "SELECT EXISTS(SELECT 1 FROM main.sqlite_schema WHERE type='table' AND name='meta')",
        [],
    )? {
        return Ok(None);
    }
    crate::meta_get(conn, SET)
}

pub(crate) fn create(conn: &Connection) -> Result<()> {
    let Some(index) = path(conn) else {
        return crate::meta_set(conn, SET, MEMORY);
    };
    let set = uuid::Uuid::now_v7().simple().to_string();
    let files = files(index, &set)?;
    let directory = files[0].parent().expect("claims have a directory");
    fs::create_dir_all(directory)?;
    for (number, file) in files.iter().enumerate() {
        let shard = Connection::open(file)?;
        shard.pragma_update(None, "journal_mode", "wal")?;
        let schema = format!(
            "{SCHEMA}\nCREATE TABLE claims_file(set_id TEXT NOT NULL, number INTEGER NOT NULL) STRICT"
        );
        shard.execute_batch(&schema)?;
        shard.execute(
            "INSERT INTO claims_file(set_id, number) VALUES (?1, ?2)",
            params![set, number],
        )?;
        shard.close().map_err(|(_, error)| error)?;
        File::open(file)?.sync_all()?;
    }
    for directory in directory.ancestors().take(3) {
        File::open(directory)?.sync_all()?;
    }
    crate::meta_set(conn, POSITION, 0)?;
    crate::meta_set(conn, SET, set)
}

fn part(number: usize) -> String {
    format!("claims_{number}")
}

/// Connects existing SQL readers to the claims at their main index snapshot.
/// The writer also sees its pending claim changes inside the same savepoint.
pub(crate) fn attach(conn: &Connection, writable: bool) -> Result<()> {
    let Some(set) = named(conn)? else {
        return Ok(());
    };
    let memory = set == MEMORY;
    if conn.exists(
        "SELECT EXISTS(SELECT 1 FROM temp.sqlite_schema WHERE name='message_parse')",
        [],
    )? {
        if memory
            || conn.exists(
                "SELECT EXISTS(SELECT 1 FROM claims_0.claims_file WHERE set_id=?1)",
                [&set],
            )?
        {
            return Ok(());
        }
        conn.execute_batch(
            "DROP VIEW temp.composed_message_parse;
             DROP VIEW temp.current_message_parse;
             DROP VIEW temp.message_parse;
             DROP TABLE IF EXISTS temp.message_parse_pending;",
        )?;
        for number in 0..FILES {
            conn.execute("DETACH DATABASE ?1", [part(number)])?;
        }
    }
    if writable || memory {
        create_pending(conn)?;
    }
    let mut rows = Vec::new();
    if !memory {
        let index =
            path(conn).ok_or_else(|| StoreError::stored_data("memory index names files"))?;
        for (number, file) in files(index, &set)?.iter().enumerate() {
            let name = part(number);
            let uri = format!("file:{}?mode=ro", file.display());
            conn.execute("ATTACH DATABASE ?1 AS ?2", params![uri, name])?;
            conn.pragma_update(Some(&name), "cache_size", -1024)?;
            if !conn.exists(
                &format!(
                    "SELECT EXISTS(SELECT 1 FROM {name}.claims_file WHERE set_id=?1 AND number=?2)"
                ),
                params![set, number],
            )? {
                return Err(StoreError::stored_data(format!(
                    "message claim file {number} belongs to another index"
                )));
            }
            let frontier =
                format!("(SELECT CAST(value AS INTEGER) FROM main.meta WHERE key='{POSITION}')");
            let pending = if writable {
                " AND NOT EXISTS(SELECT 1 FROM temp.message_parse_pending p
                    WHERE p.input_pk=r.input_pk AND p.chain=r.chain AND p.message_id=r.message_id)"
            } else {
                ""
            };
            rows.push(format!(
                "SELECT {COLUMNS} FROM {name}.message_parse r
                 WHERE r.opened<={frontier} AND (r.closed IS NULL OR r.closed>{frontier}){pending}"
            ));
        }
    }
    if writable || memory {
        rows.push(format!(
            "SELECT {COLUMNS} FROM temp.message_parse_pending WHERE removed=0"
        ));
    }
    conn.execute_batch(&format!(
        "CREATE TEMP VIEW message_parse AS {};\n{VIEWS}",
        rows.join(" UNION ALL ")
    ))?;
    if writable || memory {
        // An update or delete in a savepoint shadows that key in the read
        // view. Rolling the savepoint back restores the underlying version.
        let new = COLUMNS
            .split(',')
            .map(|c| format!("NEW.{}", c.trim()))
            .collect::<Vec<_>>()
            .join(",");
        let old = new.replace("NEW.", "OLD.");
        conn.execute_batch(&format!(
            "CREATE TEMP TRIGGER message_parse_change INSTEAD OF UPDATE ON message_parse BEGIN
                INSERT OR REPLACE INTO message_parse_pending({COLUMNS},removed) VALUES ({new},0);
             END;
             CREATE TEMP TRIGGER message_parse_delete INSTEAD OF DELETE ON message_parse BEGIN
                INSERT OR REPLACE INTO message_parse_pending({COLUMNS},removed) VALUES ({old},1);
             END;"
        ))?;
    }
    Ok(())
}

/// Starts the shard snapshots before a reader releases the index read lock.
pub(crate) fn pin(conn: &Connection) -> Result<()> {
    if !conn.exists(
        "SELECT EXISTS(SELECT 1 FROM pragma_database_list WHERE name='claims_0')",
        [],
    )? {
        return Ok(());
    }
    static START: OnceLock<String> = OnceLock::new();
    let start = START.get_or_init(|| {
        let files = (0..FILES)
            .map(|number| format!("(SELECT number FROM {}.claims_file)", part(number)))
            .collect::<Vec<_>>();
        format!("SELECT {}", files.join(", "))
    });
    conn.prepare_cached(start)?.query_row([], |_| Ok(()))?;
    Ok(())
}

/// Reclaims superseded rows at archive open, before any thread owns the
/// index writer. Readers that started earlier still hold SQLite snapshots
/// of the files. A later reader needs only the generation that survived.
pub(crate) fn reclaim(index: &Connection, paths: &crate::paths::HomePaths) -> Result<()> {
    let Some(index_file) = path(index) else {
        return Ok(());
    };
    let Some(set) = named(index)? else {
        return Ok(());
    };
    let generation: i64 = index.scalar(
        "SELECT CAST(value AS INTEGER) FROM main.meta WHERE key=?1",
        [POSITION],
    )?;
    let claims = files(index_file, &set)?;
    let mut dirty = Vec::new();
    for (number, file) in claims.iter().enumerate() {
        let name = part(number);
        if index.exists(
            &format!(
                "SELECT EXISTS(SELECT 1 FROM {name}.message_parse WHERE closed IS NOT NULL)
                     OR EXISTS(SELECT 1 FROM {name}.message_parse WHERE opened>?1)"
            ),
            [generation],
        )? {
            dirty.push(file);
        }
    }
    if dirty.is_empty() {
        return Ok(());
    }
    // Crash recovery cannot need another frontier after these syncs. On a
    // restart in the same boot, SQLite can see an earlier NORMAL commit
    // that has not yet reached disk.
    File::open(index_file)?.sync_data()?;
    let mut log_path = index_file.as_os_str().to_owned();
    log_path.push("-wal");
    match File::open(Path::new(&log_path)) {
        Ok(log) => log.sync_data()?,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    // A reader starting when this lock was requested pins all of its
    // snapshots before we reclaim. Disk frees do not hold the lock.
    drop(crate::write_lock::hold(paths)?);
    for file in dirty {
        let mut shard = Connection::open_with_flags(
            file,
            OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        shard.busy_timeout(crate::archive::BUSY_TIMEOUT)?;
        shard.pragma_update(None, "cache_size", -4096)?;
        let tx = shard.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute(
            "DELETE FROM message_parse WHERE closed<=?1 OR opened>?1",
            [generation],
        )?;
        tx.execute(
            "UPDATE message_parse SET closed=NULL WHERE closed>?1",
            [generation],
        )?;
        tx.commit()?;
    }
    Ok(())
}

fn create_pending(conn: &Connection) -> Result<()> {
    let table = SCHEMA
        .split_once("CREATE INDEX")
        .expect("schema has indexes")
        .0
        .replace(
            "CREATE TABLE message_parse",
            "CREATE TEMP TABLE message_parse_pending",
        )
        .replace(
            "  opened            INTEGER NOT NULL,\n  closed            INTEGER,",
            "  removed           INTEGER NOT NULL DEFAULT 0,",
        )
        .replace(
            "PRIMARY KEY (input_pk, chain, message_id, opened)",
            "PRIMARY KEY (input_pk, chain, message_id)",
        );
    conn.execute_batch(&table)?;
    // The overlay holds only the open batch, so the claim ID and the
    // existing chain key cover its hot paths.
    conn.execute_batch(
        "CREATE INDEX temp.message_parse_pending_id ON message_parse_pending(message_id);
         CREATE INDEX temp.message_parse_pending_session ON message_parse_pending(session_id);",
    )?;
    Ok(())
}

enum Work {
    Prepare {
        opens: i64,
        rows: Vec<Vec<Change>>,
        result: SyncSender<Result<()>>,
    },
    Published,
}

struct Change {
    row: Vec<Value>,
    removed: bool,
}

struct Worker {
    work: Option<SyncSender<Work>>,
    task: Option<JoinHandle<()>>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.work.take();
        if let Some(task) = self.task.take() {
            let _ = task.join();
        }
    }
}

#[derive(Default)]
pub(crate) struct Writers(Vec<Worker>);

impl Writers {
    /// Only the owning index writer opens the claim files for writes.
    pub(crate) fn open(index: &Connection, count: usize) -> Result<Self> {
        let Some(index_file) = path(index) else {
            return Ok(Self::default());
        };
        let set = named(index)?
            .ok_or_else(|| StoreError::stored_data("the index has no message claim files"))?;
        let files = files(index_file, &set)?;
        let count = count.clamp(1, files.len());
        let mut partitions: Vec<Vec<ClaimFile>> = (0..count).map(|_| Vec::new()).collect();
        for (number, file) in files.iter().enumerate() {
            let connection = Connection::open_with_flags(
                file,
                OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX,
            )?;
            connection.busy_timeout(crate::archive::BUSY_TIMEOUT)?;
            connection.pragma_update(None, "synchronous", "full")?;
            connection.pragma_update(None, "cache_size", -4096)?;
            connection.pragma_update(None, "mmap_size", 0)?;
            // The main writer still holds its shard snapshots when these
            // transactions commit. Copy their WAL only after it releases them.
            connection.pragma_update(None, "wal_autocheckpoint", 0)?;
            connection.pragma_update(None, "journal_size_limit", WAL_RETAIN_BYTES)?;
            connection.set_prepared_statement_cache_capacity(32);
            crate::activity::trace_statements(&connection, crate::activity::Connection::Writer);
            partitions[number % count].push(ClaimFile {
                number,
                connection,
                pages: 0,
                checkpoints: 0,
                largest_log: 0,
                most_uncopied: 0,
            });
        }
        let mut workers = Vec::with_capacity(count);
        for (number, partition) in partitions.into_iter().enumerate() {
            let (work, jobs) = sync_channel(1);
            let task =
                polylogue_model::spawn_named(format!("polylogue-claims-{number}"), move || {
                    run(partition, &jobs);
                })?;
            workers.push(Worker {
                work: Some(work),
                task: Some(task),
            });
        }
        Ok(Self(workers))
    }

    /// Prepares independent files in parallel, then adds their generation
    /// to the already-open main commit. An error in any file keeps that
    /// generation unpublished.
    pub(crate) fn prepare(&self, index: &Connection) -> Result<()> {
        if self.0.is_empty() {
            return Ok(());
        }
        let mut statement = index.prepare_cached(&format!(
            "SELECT {COLUMNS},removed FROM temp.message_parse_pending"
        ))?;
        let mut staged = statement.query([])?;
        let mut changes: Vec<Vec<Change>> = (0..FILES).map(|_| Vec::new()).collect();
        while let Some(row) = staged.next()? {
            let id = row.get_ref(2)?.as_str().map_err(StoreError::stored_data)?;
            let owner = shard_of(id);
            let fields = (0..WIDTH)
                .map(|field| row.get(field))
                .collect::<rusqlite::Result<Vec<Value>>>()?;
            changes[owner].push(Change {
                row: fields,
                removed: row.get(WIDTH)?,
            });
        }
        if changes.iter().all(Vec::is_empty) {
            return Ok(());
        }
        let opened: i64 = index.scalar(
            "SELECT CAST(value AS INTEGER) FROM main.meta WHERE key=?1",
            [POSITION],
        )?;
        let opens = opened
            .checked_add(1)
            .ok_or_else(|| StoreError::stored_data("message claim position overflow"))?;

        // Send every worker its turn, even those without current rows. An
        // earlier failed commit can have left work in any of the files.
        let count = self.0.len();
        let mut partitions: Vec<Vec<Vec<Change>>> = (0..count).map(|_| Vec::new()).collect();
        for (number, changes) in changes.into_iter().enumerate() {
            partitions[number % count].push(changes);
        }
        let (result, results) = sync_channel(count);
        for (worker, rows) in self.0.iter().zip(partitions) {
            worker
                .work
                .as_ref()
                .expect("the worker is open")
                .send(Work::Prepare {
                    opens,
                    rows,
                    result: result.clone(),
                })
                .map_err(|_| StoreError::WriterGone)?;
        }
        drop(result);
        let mut failure = None;
        for _ in &self.0 {
            if let Err(error) = results.recv().map_err(|_| StoreError::WriterGone)? {
                failure.get_or_insert(error);
            }
        }
        if let Some(error) = failure {
            return Err(error);
        }
        crate::meta_set(index, POSITION, opens)?;
        index.execute("DELETE FROM temp.message_parse_pending", [])?;
        Ok(())
    }

    /// Lets the workers checkpoint after the main transaction released its
    /// shard snapshots. A full queue already has a publish to process.
    pub(crate) fn published(&self) {
        for worker in &self.0 {
            if let Some(work) = &worker.work {
                let _ = work.try_send(Work::Published);
            }
        }
    }
}

fn shard_of(message: &str) -> usize {
    usize::from(blake3::hash(message.as_bytes()).as_bytes()[0]) % FILES
}

/// With 4 KiB pages, the eight files can accumulate about 32 MiB before a copy.
const COPY_AFTER_PAGES: u64 = 1024;
const WAL_RETAIN_BYTES: u64 = 8 << 20;

struct ClaimFile {
    number: usize,
    connection: Connection,
    pages: u64,
    checkpoints: u64,
    largest_log: u64,
    most_uncopied: u64,
}

impl ClaimFile {
    fn prepare(&mut self, opens: i64, rows: Vec<Change>) -> Result<()> {
        let result = prepare(&mut self.connection, opens, rows);
        self.pages += crate::writer::cache_writes(&self.connection, true).unwrap_or(0);
        result
    }

    fn copy_ready(&mut self) {
        if self.pages < COPY_AFTER_PAGES {
            return;
        }
        self.pages = 0;
        let _copy = crate::activity::doing("copying the message claim log");
        match self
            .connection
            .query_row("PRAGMA main.wal_checkpoint(PASSIVE)", [], |row| {
                Ok((row.get::<_, u64>(1)?, row.get::<_, u64>(2)?))
            }) {
            Ok((frames, copied)) => {
                self.checkpoints += 1;
                self.largest_log = self.largest_log.max(frames);
                self.most_uncopied = self.most_uncopied.max(frames.saturating_sub(copied));
            }
            Err(error) => crate::log!(
                warning,
                "message claims file {}: copying the log: {error}",
                self.number
            ),
        }
    }
}

fn run(mut files: Vec<ClaimFile>, jobs: &Receiver<Work>) {
    while let Ok(work) = jobs.recv() {
        match work {
            Work::Prepare {
                opens,
                rows,
                result,
            } => {
                let _writing = crate::activity::doing("writing message claims");
                let written = files
                    .iter_mut()
                    .zip(rows)
                    .try_for_each(|(file, rows)| file.prepare(opens, rows));
                let _ = result.send(written);
            }
            Work::Published => {
                for file in &mut files {
                    file.copy_ready();
                }
            }
        }
    }
    let steps = crate::activity::writer_statements();
    for file in &files {
        if file.checkpoints > 0 {
            crate::log!(
                info,
                "message claims file {}: {} checkpoints, maximum {} frames and {} uncopied frames",
                file.number,
                file.checkpoints,
                file.largest_log,
                file.most_uncopied,
            );
        }
    }
    if steps.statements > 0 {
        let partitions = files
            .iter()
            .map(|file| file.number.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        crate::log!(
            info,
            "message claims files {partitions}: {} statements, {} VM steps",
            steps.statements,
            steps.vm_steps
        );
    }
}

fn prepare(conn: &mut Connection, opens: i64, rows: Vec<Change>) -> Result<()> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    // The main commit can fail or be interrupted after an earlier attempt
    // reached this file. The abandoned generation is still invisible.
    tx.execute("DELETE FROM message_parse WHERE opened>=?1", [opens])?;
    tx.execute(
        "UPDATE message_parse SET closed=NULL WHERE closed>=?1",
        [opens],
    )?;
    {
        let mut close = tx.prepare_cached(
            "UPDATE message_parse SET closed=?4
             WHERE input_pk=?1 AND chain=?2 AND message_id=?3 AND closed IS NULL",
        )?;
        for change in &rows {
            close.execute(params![change.row[0], change.row[1], change.row[2], opens])?;
        }
    }
    let opened = Value::Integer(opens);
    let inserted = rows
        .into_iter()
        .filter(|change| !change.removed)
        .map(|change| {
            let mut row = change.row;
            row.push(opened.clone());
            row
        })
        .collect::<Vec<_>>();
    crate::writer::parses::insert_rows(
        &tx,
        &format!("INSERT INTO message_parse({COLUMNS},opened)"),
        WIDTH + 1,
        &inserted,
    )?;
    tx.commit()?;
    Ok(())
}

#[cfg(test)]
pub(crate) fn analyze_for_test(index: &Connection) -> Result<()> {
    let (Some(index_file), Some(set)) = (path(index), named(index)?) else {
        return Ok(());
    };
    for file in files(index_file, &set)? {
        let conn = Connection::open_with_flags(file, OpenFlags::SQLITE_OPEN_READ_WRITE)?;
        conn.busy_timeout(crate::archive::BUSY_TIMEOUT)?;
        conn.execute_batch("ANALYZE")?;
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn edit_in_test(
    index: &Connection,
    edit: impl FnOnce(&Connection) -> Result<()>,
) -> Result<()> {
    let writers = Writers::open(index, 1)?;
    let tx = crate::unit::Unit::begin(index)?;
    edit(&tx)?;
    writers.prepare(&tx)?;
    tx.commit()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stage(index: &Connection, message: &str, session: &str, start: i64) {
        index
            .execute(
                "INSERT OR REPLACE INTO message_parse_pending(
                input_pk,chain,message_id,session_id,source_start,source_length,
                position,record_position,route,finish_state,id_kind,hash,layout,
                content_group,content_start,content_length
             ) VALUES (1,1,?1,?2,?3,1,0,0,'native','complete','native',x'00',x'00',1,0,1)",
                params![message, session, start],
            )
            .unwrap();
    }

    fn claims(conn: &Connection) -> Vec<(String, String, i64)> {
        conn.prepare(
            "SELECT message_id,session_id,source_start
             FROM current_message_parse ORDER BY message_id,session_id",
        )
        .unwrap()
        .query_map([], |row| <(String, String, i64)>::try_from(row))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap()
    }

    #[test]
    fn a_ready_log_is_copied_after_its_reader_finishes() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("claims.db");
        let connection = Connection::open(&path).unwrap();
        connection
            .pragma_update(None, "journal_mode", "wal")
            .unwrap();
        connection
            .pragma_update(None, "wal_autocheckpoint", 0)
            .unwrap();
        connection
            .execute_batch("CREATE TABLE test(value); INSERT INTO test VALUES (1);")
            .unwrap();

        let read = Connection::open(&path).unwrap();
        read.execute_batch("BEGIN").unwrap();
        assert_eq!(read.scalar::<i64>("SELECT value FROM test", []).unwrap(), 1);

        connection.execute_batch("UPDATE test SET value=2").unwrap();
        let mut file = ClaimFile {
            number: 0,
            connection,
            pages: COPY_AFTER_PAGES,
            checkpoints: 0,
            largest_log: 0,
            most_uncopied: 0,
        };
        file.copy_ready();
        assert_eq!(file.checkpoints, 1);
        assert!(file.most_uncopied > 0);
        assert_eq!(read.scalar::<i64>("SELECT value FROM test", []).unwrap(), 1);

        read.execute_batch("COMMIT").unwrap();
        file.pages = COPY_AFTER_PAGES;
        file.most_uncopied = 0;
        file.copy_ready();
        assert_eq!(file.checkpoints, 2);
        assert_eq!(file.most_uncopied, 0);
        assert_eq!(read.scalar::<i64>("SELECT value FROM test", []).unwrap(), 2);
    }

    #[test]
    fn reclaim_keeps_the_readers_pinned_main_and_shard_snapshots() {
        let directory = tempfile::tempdir().unwrap();
        let paths = crate::paths::HomePaths::of(directory.path());
        fs::create_dir_all(paths.index_dir()).unwrap();
        fs::create_dir_all(paths.inputs_db().parent().unwrap()).unwrap();
        File::create(paths.inputs_db()).unwrap();
        let path = paths.index_db();
        let index = crate::archive::open_write(&path, 4).unwrap();
        crate::schema::ensure_index(&index).unwrap();
        let writers = Writers::open(&index, 2).unwrap();
        crate::unit::begin_on_main(&index).unwrap();
        stage(&index, "message", "before", 0);
        writers.prepare(&index).unwrap();
        index.execute_batch("COMMIT").unwrap();

        let read = crate::archive::open_read(&path).unwrap();
        read.execute_batch("BEGIN").unwrap();
        read.scalar::<i64>("SELECT count(*) FROM main.meta", [])
            .unwrap();
        pin(&read).unwrap();

        crate::unit::begin_on_main(&index).unwrap();
        stage(&index, "message", "after", 1);
        writers.prepare(&index).unwrap();
        index.execute_batch("COMMIT").unwrap();
        drop(writers);
        reclaim(&index, &paths).unwrap();
        let schema = part(shard_of("message"));
        assert_eq!(
            index
                .scalar::<i64>(&format!("SELECT count(*) FROM {schema}.message_parse"), [])
                .unwrap(),
            1,
        );
        assert_eq!(
            claims(&read),
            [("message".to_owned(), "before".to_owned(), 0)]
        );
        read.execute_batch("ROLLBACK").unwrap();
        assert_eq!(
            claims(&read),
            [("message".to_owned(), "after".to_owned(), 1)]
        );
    }

    #[test]
    fn publishes_across_files_at_the_parse_commit_and_recovers_an_abandoned_generation() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("index.db");
        let index = crate::archive::open_write(&path, 4).unwrap();
        crate::schema::ensure_index(&index).unwrap();
        let writers = Writers::open(&index, FILES).unwrap();
        let ids = (0..64)
            .map(|number| format!("m{number:02}"))
            .collect::<Vec<_>>();
        let first = &ids[0];
        let second = ids
            .iter()
            .find(|id| shard_of(id) != shard_of(first))
            .unwrap();
        let read = crate::archive::open_read(&path).unwrap();

        crate::unit::begin_on_main(&index).unwrap();
        stage(&index, first, "one", 0);
        stage(&index, second, "two", 1);
        let before = claims(&index);
        assert_eq!(before.len(), 2);
        assert!(claims(&read).is_empty());

        writers.prepare(&index).unwrap();
        assert!(claims(&read).is_empty());
        index.execute_batch("COMMIT").unwrap();
        assert_eq!(claims(&read), before);

        // A query can already have pinned the main index even if it has
        // never touched the claims files. Its generations must still agree.
        read.execute_batch("BEGIN").unwrap();
        read.scalar::<i64>("SELECT count(*) FROM main.meta", [])
            .unwrap();
        crate::unit::begin_on_main(&index).unwrap();
        stage(&index, first, "rewritten", 2);
        index
            .execute("DELETE FROM message_parse WHERE message_id=?1", [second])
            .unwrap();
        writers.prepare(&index).unwrap();
        assert_eq!(claims(&read), before);
        index.execute_batch("ROLLBACK").unwrap();
        drop(writers);
        drop(index);
        read.execute_batch("ROLLBACK").unwrap();
        assert_eq!(claims(&read), before);

        let index = crate::archive::open_write(&path, 4).unwrap();
        let writers = Writers::open(&index, 1).unwrap();
        crate::unit::begin_on_main(&index).unwrap();
        stage(&index, first, "replacement", 3);
        {
            let unit = crate::unit::Unit::begin(&index).unwrap();
            unit.execute("DELETE FROM message_parse WHERE message_id=?1", [first])
                .unwrap();
        }
        writers.prepare(&index).unwrap();
        index.execute_batch("COMMIT").unwrap();
        assert_eq!(
            claims(&read),
            vec![
                (first.clone(), "replacement".to_owned(), 3),
                (second.clone(), "two".to_owned(), 1),
            ]
        );
    }
}
