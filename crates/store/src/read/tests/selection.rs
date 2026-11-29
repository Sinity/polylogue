use super::*;
use crate::archive::{cache, open_write};
use std::fs::{File, TryLockError};
use std::sync::mpsc;

mod vfs;

#[test]
fn a_first_read_cannot_see_states_separated_by_two_commits() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(&dir.path().join("archive")).unwrap();
    let registration = vfs::Registration::install();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let (reached, gap) = mpsc::channel();
    let (proceed, resume) = mpsc::channel();
    registration.pause(&reader.opened.borrow().as_ref().unwrap().0, reached, resume);
    let location = fixture.archive.clone();
    let writer = std::thread::spawn(move || {
        // The reader pauses between its index read and its archive reads;
        // a pause that never comes fails the test instead of waiting.
        gap.recv_timeout(std::time::Duration::from_secs(30))
            .expect("the first read paused between the index and inputs.db");
        let probe = File::open(location.paths.inputs_db()).unwrap();
        let guarded = match probe.try_lock() {
            Ok(()) => {
                probe.unlock().unwrap();
                false
            }
            Err(TryLockError::WouldBlock) => true,
            Err(error) => panic!("write lock probe: {error}"),
        };
        // A first read under the shared lock must finish before the writer
        // can go on. Without the lock, finish all four commits before
        // resuming it.
        if guarded {
            proceed.send(()).unwrap();
        }
        let mut inputs = open_write(&location.paths.inputs_db(), cache::SETUP).unwrap();
        let mut index = open_write(&location.index_db(), cache::SETUP).unwrap();
        let mut states = vec![(0, 0)];
        for (inputs_write, counter) in [(true, 1), (false, 1), (true, 2), (false, 2)] {
            let conn = if inputs_write {
                &mut inputs
            } else {
                &mut index
            };
            // As the writers do: only archive file commits take the lock.
            let tx = conn.transaction().unwrap();
            tx.execute("INSERT INTO meta(key,value) VALUES ('commit_number',?1) ON CONFLICT(key) DO UPDATE SET value=excluded.value",[counter.to_string()]).unwrap();
            if inputs_write {
                crate::write_lock::commit(
                    tx,
                    &location.paths,
                    crate::source::ArchiveSchema::Inputs,
                )
                .unwrap();
            } else {
                tx.commit().unwrap();
            }
            let counter = |conn: &Connection| {
                conn.query_row(
                    "SELECT CAST(value AS INTEGER) FROM meta WHERE key='commit_number'",
                    [],
                    |row| row.get::<_, i64>(0),
                )
                .unwrap_or(0)
            };
            states.push((counter(&index), counter(&inputs)));
        }
        if !guarded {
            proceed.send(()).unwrap();
        }
        states
    });
    let position = reader.read_position().unwrap();
    let states = writer.join().unwrap();
    assert_eq!(states, [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2)]);
    assert!(
        states.contains(&(position.index, position.inputs)),
        "mixed pair {:?} was never committed: {states:?}",
        (position.index, position.inputs)
    );
    assert_eq!(reader.read_position().unwrap(), position);
    let current = pool.reader().unwrap().read_position().unwrap();
    assert_eq!((current.index, current.inputs), (2, 2));
    drop(reader);
    drop(pool);
    drop(registration);
}

#[test]
fn started_reads_do_not_hold_the_write_lock() {
    use crate::fixture::writer::{WriterArchive, prose};
    let mut fixture = WriterArchive::new();
    fixture.write("synthetic", prose("synthetic", 1, 1, "before"));
    fixture.writer.flush().unwrap();
    let pool = ReadPool::open(&fixture.archive).unwrap();
    let reader = pool.reader().unwrap();
    let before = reader.read_position().unwrap();
    fixture.write("synthetic", prose("synthetic", 2, 2, "after"));
    fixture.writer.flush().unwrap();
    let after = pool.reader().unwrap().read_position().unwrap();
    assert!(after.inputs > before.inputs);
    assert!(after.index > before.index);
    assert_eq!(reader.read_position().unwrap(), before);
}

#[test]
fn an_unused_slot_refuses_after_close_with_or_without_waiting_for_the_lock() {
    for contended in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let fixture = Fixture::new(&dir.path().join("archive")).unwrap();
        let lock = File::open(fixture.archive.paths.inputs_db()).unwrap();
        if contended {
            lock.lock().unwrap();
        }
        let pool = fixture.reads().unwrap();
        let reader = pool.reader().unwrap();
        pool.close();
        assert!(
            matches!(reader.read_position(), Err(StoreError::ReadPoolClosed)),
            "contended={contended}"
        );
        assert!(
            matches!(
                reader.query("SELECT 42 AS n", &[]),
                Err(StoreError::ReadPoolClosed)
            ),
            "repeat contended={contended}"
        );
    }
}

#[test]
fn an_interrupted_first_read_does_not_wait_for_the_lock() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(&dir.path().join("archive")).unwrap();
    let lock = File::open(fixture.archive.paths.inputs_db()).unwrap();
    lock.lock().unwrap();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    reader
        .opened
        .borrow()
        .as_ref()
        .unwrap()
        .0
        .get_interrupt_handle()
        .interrupt();
    assert!(
        matches!(reader.read_position(),Err(StoreError::Sqlite(rusqlite::Error::SqliteFailure(error,_))) if error.code==rusqlite::ErrorCode::OperationInterrupted)
    );
}

fn rotate_observed_state(archive: &Archive) {
    archive.advance_index_instance_for_test().unwrap();
}

#[test]
fn an_unused_slot_on_a_rotated_generation_refuses_while_idle_connections_refresh() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(&dir.path().join("archive")).unwrap();
    let pool = fixture.reads().unwrap();
    let unused = pool.reader().unwrap();
    rotate_observed_state(&fixture.archive);
    assert!(matches!(
        unused.read_position(),
        Err(StoreError::ScopeChanged)
    ));
    assert!(matches!(
        unused.read_position(),
        Err(StoreError::ScopeChanged)
    ));
    drop(unused);
    let current = pool.reader().unwrap().read_position().unwrap();
    rotate_observed_state(&fixture.archive);
    let refreshed = pool.reader().unwrap().read_position().unwrap();
    assert_ne!(current.index_instance, refreshed.index_instance);
}

#[test]
fn a_started_reader_is_cancelled_when_its_generation_rotates() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(&dir.path().join("archive")).unwrap();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let old = reader.read_position().unwrap();
    rotate_observed_state(&fixture.archive);
    assert!(matches!(
        reader.read_position(),
        Err(StoreError::ScopeChanged)
    ));
    assert!(matches!(
        reader.query("SELECT 42 AS n", &[]),
        Err(StoreError::ScopeChanged)
    ));
    drop(reader);
    let current = pool.reader().unwrap().read_position().unwrap();
    assert_ne!(current.index_instance, old.index_instance);
}

#[test]
fn a_first_read_creates_no_file_in_a_read_only_archive_directory() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(&dir.path().join("archive")).unwrap();
    let paths = &fixture.archive.paths;
    let directories = [
        paths.home().to_path_buf(),
        paths.archive_dir(),
        paths.index_dir(),
    ];
    let names = || {
        let mut names: Vec<_> = directories
            .iter()
            .flat_map(|directory| std::fs::read_dir(directory).unwrap())
            .map(|entry| entry.unwrap().path())
            .collect();
        names.sort();
        names
    };
    let before = names();
    let original: Vec<_> = directories
        .iter()
        .map(|directory| std::fs::metadata(directory).unwrap().permissions())
        .collect();
    for directory in &directories {
        std::fs::set_permissions(directory, std::fs::Permissions::from_mode(0o555)).unwrap();
    }
    let result = (|| -> Result<_> {
        let pool = fixture.reads()?;
        pool.reader()?.read_position()
    })();
    for (directory, permissions) in directories.iter().zip(original) {
        std::fs::set_permissions(directory, permissions).unwrap();
    }
    result.unwrap();
    assert_eq!(names(), before);
}

/// A first collection keeps the writer committing back to back for hours;
/// a read must still start while it works, not after the writer runs dry.
#[test]
fn reads_go_on_while_the_writer_works_through_a_backlog() {
    use crate::fixture::writer::{prose, sid, step};
    use polylogue_model::{MessageRow, Output, Session, SessionKind};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    const MESSAGES_PER_BATCH: u64 = 8_000;
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(&dir.path().join("archive")).unwrap();
    let writer = crate::Writer::start(&archive).unwrap();
    let sender = writer.sender();
    let stop = Arc::new(AtomicBool::new(false));
    let feeding = {
        let stop = Arc::clone(&stop);
        // The writer's queue is short, so this keeps it full: every batch
        // the writer takes is replaced at once.
        std::thread::spawn(move || {
            let mut sent = 0_u64;
            while !stop.load(Ordering::Relaxed) {
                let session = format!("backlog-{sent}");
                let messages = (0..MESSAGES_PER_BATCH)
                    .map(|n| MessageRow { response: None,
                        page_text: false,
                        id_kind: polylogue_model::IdKind::Native,
                        offset: n,
                        end: n + 1,
                        message: prose(
                            &session,
                            n as u32,
                            1_000 + n as i64,
                            &format!("synthetic backlog text {sent} {n}, long enough to cost a page write"),
                        )
                        .remove(0),
                    })
                    .collect();
                let output = Output {
                    sessions: vec![Session::new(sid(&session), SessionKind::Main)],
                    messages,
                    ..Output::default()
                };
                let batch = step(
                    &format!("input-{session}"),
                    "claude-code",
                    &format!("/p/{session}"),
                    output,
                    0,
                    MESSAGES_PER_BATCH,
                );
                sender.send(batch).unwrap();
                sent += 1;
            }
            sent
        })
    };
    let pool = ReadPool::open(&archive).unwrap();
    // Reads go on while the writer commits; each sees a committed state no
    // older than the one before it. nextest's slow timeout ends a read that
    // waits for the writer to run dry.
    let mut positions = Vec::new();
    while positions.len() < 3 {
        let reader = pool.reader().unwrap();
        reader.status(&[]).unwrap();
        let position = reader.read_position().unwrap().inputs;
        drop(reader);
        if let Some(last) = positions.last() {
            assert!(position >= *last, "a later read saw an older commit");
        }
        if positions.last() != Some(&position) {
            positions.push(position);
        }
    }
    stop.store(true, Ordering::Relaxed);
    feeding.join().unwrap();
    drop(writer);
}

#[test]
fn a_read_attaches_the_three_archive_files_and_reports_the_five_part_position() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(&dir.path().join("archive")).unwrap();
    let paths = &fixture.archive.paths;
    for (path, number) in [
        (paths.inputs_db(), 3),
        (paths.authored_db(), 5),
        (paths.queries_db(), 7),
    ] {
        Connection::open(path)
            .unwrap()
            .execute(
                "INSERT INTO meta(key,value) VALUES ('commit_number',?1)
                 ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                [number.to_string()],
            )
            .unwrap();
    }
    let index = Connection::open(fixture.archive.index_db()).unwrap();
    let (instance, commit): (String, i64) = index
        .query_row(
            "SELECT (SELECT value FROM meta WHERE key='index_instance'),
                    coalesce((SELECT CAST(value AS INTEGER) FROM meta WHERE key='commit_number'),0)",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    drop(index);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let position = reader.read_position().unwrap();
    assert_eq!(
        position,
        polylogue_model::ReadPosition {
            index_instance: instance.clone(),
            index: commit,
            inputs: 3,
            authored: 5,
            queries: 7,
        }
    );
    assert_eq!(position.to_string(), format!("{instance}:{commit}:3:5:7"));
    assert_eq!(
        polylogue_model::ReadPosition::parse(&position.to_string()),
        Some(position)
    );
    let conn = reader.conn().unwrap();
    let attached: BTreeMap<String, std::path::PathBuf> = conn
        .prepare("SELECT name, file FROM pragma_database_list")
        .unwrap()
        .query_map([], |row| {
            Ok((
                row.get(0)?,
                std::path::PathBuf::from(row.get::<_, String>(1)?),
            ))
        })
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    let canonical = |path: std::path::PathBuf| std::fs::canonicalize(path).unwrap();
    for (schema, path) in [
        ("inputs", paths.inputs_db()),
        ("authored", paths.authored_db()),
        ("queries", paths.queries_db()),
    ] {
        assert_eq!(
            attached.get(schema).cloned().map(canonical),
            Some(canonical(path)),
            "{schema}"
        );
        assert!(
            conn.execute(&format!("DELETE FROM {schema}.meta"), [])
                .is_err(),
            "{schema} is attached read-only"
        );
    }
}
