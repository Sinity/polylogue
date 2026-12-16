use super::*;
use crate::staging::PreparedBatch;
use rusqlite::hooks::{AuthAction, AuthContext, Authorization};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

fn batch(id: &str, length: u64) -> Batch {
    Batch {
        input: InputKey {
            id: id.into(),
            format: "export-file".into(),
            route: polylogue_model::Route::Export,
        },
        change: Change::First,
        observation: Some(Observation {
            machine: "synthetic-machine".into(),
            host: "synthetic-host".into(),
            path: "/synthetic/export.bin".into(),
            path_bytes: b"/synthetic/export.bin".to_vec(),
            facts: None,
            seen_at_ms: 1,
            import: None,
            container: None,
            database: None,
        }),
        continues: false,
        new_blob: None,
        blobs: Vec::new(),
        length,
        parse: Vec::new(),
        capture_read: None,
        release: Default::default(),
    }
}

#[test]
fn dropped_and_other_preparations_leave_no_named_parts_or_committed_blobs() {
    let first = tempfile::tempdir().unwrap();
    let second = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(first.path()).unwrap();
    let (other, _other_lock) = Archive::open_or_create(second.path()).unwrap();
    let writer = Writer::start(&archive).unwrap();
    let body = b"synthetic private prepared bytes";
    let prepared = archive.prepare_bytes(body.as_slice()).unwrap();
    let hash = prepared.hash();
    let store = archive.blobs().unwrap();
    assert!(matches!(
        store.extent(&hashed_blobs::Hash(hash.0)),
        Err(StoreError::NotFound(_))
    ));
    drop(prepared);
    assert_eq!(std::fs::read_dir(archive.staging_dir()).unwrap().count(), 0);
    let other_bytes = other.prepare_bytes(body.as_slice()).unwrap();
    assert!(matches!(
        writer.store_bytes(other_bytes, batch(&hash.to_string(), body.len() as u64)),
        Err(StoreError::Invalid(_))
    ));
    assert!(matches!(
        store.extent(&hashed_blobs::Hash(hash.0)),
        Err(StoreError::NotFound(_))
    ));
    assert_eq!(std::fs::read_dir(other.staging_dir()).unwrap().count(), 0);
}

#[test]
fn an_unreferenced_private_stage_is_refused_before_any_group_installation() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let writer = Writer::start(&archive).unwrap();
    let store = Arc::new(archive.blobs().unwrap());
    let source = archive
        .prepare_bytes(b"synthetic stored source".as_slice())
        .unwrap();
    let stray = archive
        .prepare_bytes(b"synthetic unreferenced stage".as_slice())
        .unwrap();
    let source_hash = source.hash();
    let stray_hash = stray.hash();
    let batch = batch(&source_hash.to_string(), source.len());

    let result = writer
        .store_group(vec![PreparedBatch::new(batch, vec![source, stray])])
        .unwrap();
    assert!(
        result[0].is_err(),
        "a group with an unreferenced private stage was stored"
    );
    assert!(matches!(
        store.extent(&hashed_blobs::Hash(source_hash.0)),
        Err(StoreError::NotFound(_))
    ));
    assert!(matches!(
        store.extent(&hashed_blobs::Hash(stray_hash.0)),
        Err(StoreError::NotFound(_))
    ));
    let db = crate::archive::open_read(&archive.paths.inputs_db()).unwrap();
    assert_eq!(
        db.query_row("SELECT count(*) FROM blob", [], |r| r.get::<_, i64>(0))
            .unwrap(),
        0
    );
}

#[test]
fn failed_stream_inspection_releases_the_encoded_preparation() {
    let directory = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(directory.path()).unwrap();
    let result: Result<_> = archive.prepare_stream(b"encoded synthetic source".as_slice(), |_| {
        Err::<(), _>(StoreError::Invalid("synthetic inspection refusal".into()))
    });
    assert!(matches!(result, Err(StoreError::Invalid(_))));
    assert_eq!(std::fs::read_dir(archive.staging_dir()).unwrap().count(), 0);
}

#[test]
fn encoded_preparation_crash_child() {
    let Some(root) = std::env::var_os("POLYLOGUE_ENCODED_PREP_ROOT") else {
        return;
    };
    let root = std::path::PathBuf::from(root);
    let path = root.join("archive");
    let (archive, _lock) = Archive::open_or_create(&path).unwrap();
    // Incompressible and past the largest encoding held in memory, so the
    // preparation lives in a staged file.
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let bytes: Vec<u8> = (0..(crate::staging::MEMORY_ENCODING + (1 << 20)))
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 32) as u8
        })
        .collect();
    let _prepared = archive.prepare_bytes(bytes.as_slice()).unwrap();
    std::fs::write(root.join("ready"), b"ready").unwrap();
    loop {
        std::thread::park();
    }
}

#[test]
fn open_releases_encoded_preparations_after_process_death() {
    {
        let directory = tempfile::tempdir_in(polylogue_sandbox::disk_scratch()).unwrap();
        let mut command = std::process::Command::new(std::env::current_exe().unwrap());
        // The child parks until it is killed; it dies with this test's
        // thread if the test ends first.
        polylogue_sandbox::die_with_parent(&mut command)
            .args([
                "--exact",
                "writer::capture::tests::encoded_preparation_crash_child",
                "--nocapture",
            ])
            .env("POLYLOGUE_ENCODED_PREP_ROOT", directory.path())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        let mut child = command.spawn().unwrap();
        let started = std::time::Instant::now();
        while !directory.path().join("ready").exists() {
            if child.try_wait().unwrap().is_some()
                || started.elapsed() > std::time::Duration::from_secs(30)
            {
                child.kill().expect("stop preparation child");
                child.wait().expect("reap preparation child");
                panic!("preparation child did not signal that its bytes were prepared");
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let path = directory.path().join("archive");
        // The live process holds its encoding in one staged file, which its
        // death leaves behind.
        let staging = crate::paths::HomePaths::of(&path).staging_dir();
        assert_eq!(std::fs::read_dir(&staging).unwrap().count(), 1);
        child.kill().unwrap();
        assert!(!child.wait().unwrap().success());
        let (archive, _lock) = Archive::open_or_create(&path).unwrap();
        assert_eq!(std::fs::read_dir(archive.staging_dir()).unwrap().count(), 0);
    }
}

#[test]
fn late_encoding_refusal_spools_no_group_and_reopen_retries() {
    let directory = tempfile::tempdir().unwrap();
    let bodies = [
        b"first synthetic source".as_slice(),
        b"second synthetic source".as_slice(),
    ];
    {
        let (archive, _lock) = Archive::open_or_create(directory.path()).unwrap();
        let writer = Writer::start(&archive).unwrap();
        let mut group = Vec::new();
        for body in bodies {
            let prepared = archive.prepare_bytes(body).unwrap();
            let item = batch(&prepared.hash().to_string(), prepared.len());

            let mut prepared = prepared;
            if !group.is_empty() {
                prepared.replace_encoding(b"synthetic damaged encoding");
            }
            group.push(PreparedBatch::new(item, vec![prepared]));
        }
        let result = writer.store_group(group).unwrap();
        assert_eq!(result.len(), 2);
        assert!(result.iter().all(Result::is_err));
        for body in bodies {
            assert!(matches!(
                archive
                    .blobs()
                    .unwrap()
                    .extent(&hashed_blobs::Hash::of(body)),
                Err(StoreError::NotFound(_))
            ));
        }
    }
    let (archive, _lock) = Archive::open_or_create(directory.path()).unwrap();
    let writer = Writer::start(&archive).unwrap();
    let mut group = Vec::new();
    for body in bodies {
        let prepared = archive.prepare_bytes(body).unwrap();
        let item = batch(&prepared.hash().to_string(), prepared.len());

        group.push(PreparedBatch::new(item, vec![prepared]));
    }
    let results = writer.store_group(group).unwrap();
    assert!(results.iter().all(Result::is_ok));
    for body in bodies {
        let mut reader = archive
            .blobs()
            .unwrap()
            .read(&hashed_blobs::Hash::of(body))
            .unwrap();
        let mut restored = Vec::new();
        std::io::Read::read_to_end(&mut reader, &mut restored).unwrap();
        assert_eq!(restored, body);
    }
}

#[test]
fn an_equal_length_change_to_a_staged_file_is_refused_at_append() {
    let directory = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(directory.path()).unwrap();
    let writer = Writer::start(&archive).unwrap();
    let body = b"synthetic staged source".as_slice();
    let prepared = archive.prepare_bytes(body).unwrap();
    let item = batch(&prepared.hash().to_string(), prepared.len());

    // One encoded byte changes and the length stays: only the append's
    // encoded digest can see it.
    let mut prepared = prepared;
    let mut encoded = prepared.encoding();
    encoded[0] ^= 1;
    prepared.replace_encoding(&encoded);
    let results = writer
        .store_group(vec![PreparedBatch::new(item, vec![prepared])])
        .unwrap();
    assert!(results[0].is_err());
    assert!(matches!(
        archive
            .blobs()
            .unwrap()
            .extent(&hashed_blobs::Hash::of(body)),
        Err(StoreError::NotFound(_))
    ));
    // The same group with its staged bytes intact is stored, so the refusal
    // above comes from the changed byte.
    let control_directory = tempfile::tempdir().unwrap();
    let (control, _control_lock) = Archive::open_or_create(control_directory.path()).unwrap();
    let control_writer = Writer::start(&control).unwrap();
    let prepared = control.prepare_bytes(body).unwrap();
    let item = batch(&prepared.hash().to_string(), prepared.len());

    let results = control_writer
        .store_group(vec![PreparedBatch::new(item, vec![prepared])])
        .unwrap();
    assert!(results[0].is_ok());
    control
        .blobs()
        .unwrap()
        .extent(&hashed_blobs::Hash::of(body))
        .unwrap();
}

fn prepared(input: &str, chain: i64, length: u64) -> PreparedBatch {
    PreparedBatch::new(
        Batch {
            input: InputKey {
                id: input.into(),
                // An imported input can keep export-file as its register
                // format while its parse uses the recognized provider.
                format: "claude-code".into(),
                route: polylogue_model::Route::Live,
            },
            change: Change::Reparse { chain },
            length,
            observation: None,
            new_blob: None,
            blobs: Vec::new(),
            parse: Vec::new(),
            continues: false,
            capture_read: None,
            release: Default::default(),
        },
        Vec::new(),
    )
}

fn kept() -> Connection {
    let conn = Connection::open_in_memory().unwrap();
    crate::authored_records::test_db::attach(&conn, "inputs", crate::schema::INPUTS.base);
    conn.execute("INSERT INTO inputs.input VALUES ('input','synthetic')", [])
        .unwrap();
    conn
}

#[test]
fn stored_reading_validation_uses_logical_lengths_without_archive_writes() {
    let conn = kept();
    // Empty, incomplete-prefix and incomplete-tail inputs are valid register
    // states. Their parser diagnosis must not require full byte coverage.
    for (number, chain, length) in [(1, 1, 0), (2, 2, 100), (3, 2, 200), (4, 4, 10)] {
        conn.execute(
            "INSERT INTO inputs.revision(input,number,kind,chain,length,commit_number) VALUES ('input',?1,'rewritten',?2,?3,1)",
            params![number, chain, length],
        )
        .unwrap();
    }
    conn.authorizer(Some(|context: AuthContext<'_>| match context.action {
        AuthAction::Insert { .. }
        | AuthAction::Update { .. }
        | AuthAction::Delete { .. }
        | AuthAction::Transaction { .. } => Authorization::Deny,
        _ => Authorization::Allow,
    }))
    .unwrap();
    for (chain, length) in [(1, 0), (2, 0), (2, 100), (2, 200), (4, 10)] {
        let stored = replay_result(&conn, prepared("input", chain, length).batch()).unwrap();
        assert_eq!(
            (
                stored.chain,
                stored.length,
                stored.already_stored,
                stored.bytes_written
            ),
            (chain, length, true, 0)
        );
    }
    for item in [
        prepared("other", 2, 100),
        prepared("input", 3, 0),
        prepared("input", 2, 201),
        prepared("input", 4, 200),
        prepared("input", 1, 1),
        prepared("input", 1, u64::MAX),
    ] {
        assert!(matches!(
            replay_result(&conn, item.batch()),
            Err(StoreError::Invalid(_) | StoreError::Internal(_))
        ));
    }
}

fn replay_result(conn: &Connection, batch: &Batch) -> Result<StoredInput> {
    Ok(
        crate::archive::writer::captured::replay_results(conn, std::iter::once(batch))?
            .pop()
            .expect("one replay group member"),
    )
}

fn validation_steps(revisions: usize) -> usize {
    let mut conn = kept();
    {
        let tx = conn.transaction().unwrap();
        for number in 1..=revisions {
            tx.execute(
                "INSERT INTO inputs.revision(input,number,kind,chain,length,commit_number) VALUES ('input',?1,'appended',1,?1,1)",
                [number as i64],
            )
            .unwrap();
        }
        tx.commit().unwrap();
    }
    let count = Arc::new(AtomicUsize::new(0));
    let steps = Arc::clone(&count);
    conn.progress_handler(
        1,
        Some(move || {
            steps.fetch_add(1, Ordering::Relaxed);
            false
        }),
    )
    .unwrap();
    let stored = replay_result(&conn, prepared("input", 1, revisions as u64).batch()).unwrap();
    assert_eq!(stored.length, revisions as u64);
    conn.progress_handler(0, None::<fn() -> bool>).unwrap();
    count.load(Ordering::Relaxed)
}

#[test]
fn replay_validation_does_not_walk_a_growing_current_revision_history() {
    let short = validation_steps(1);
    let long = validation_steps(10_000);
    assert_eq!(
        long, short,
        "SQLite VM work must be independent of append history length"
    );
}

#[test]
fn stored_replay_skips_durable_capture_but_a_mixed_group_keeps_it() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let writer = Writer::start(&archive).unwrap();
    let source = archive
        .prepare_bytes(b"synthetic stored replay".as_slice())
        .unwrap();
    let original = batch(&source.hash().to_string(), source.len());
    let stored = writer.store_bytes(source, original.clone()).unwrap();
    let durable = writer.archive().committed_position().inputs;
    assert!(durable > 0);

    let mut original = original;
    original.change = Change::Reparse {
        chain: stored.chain,
    };
    original.observation = None;
    let replay = || PreparedBatch::new(original.clone(), Vec::new());

    let reads = super::super::open_archive_reads(&archive).unwrap();
    assert!(
        read_replay_results(&reads, durable - 1, &[replay()])
            .unwrap()
            .is_none()
    );
    crate::fault::arm(
        "capture.between_put_and_commit",
        "",
        crate::fault::Action::Fail,
        0,
        1,
    );
    let answer = writer
        .store_group(vec![replay()])
        .unwrap()
        .pop()
        .unwrap()
        .unwrap()
        .stored;
    assert_eq!(answer.input, stored.input);
    assert_eq!(answer.chain, stored.chain);
    assert_eq!(answer.length, stored.length);
    assert!(answer.already_stored);
    assert_eq!(answer.bytes_written, 0);
    assert_eq!(writer.archive().committed_position().inputs, durable);

    let asset = archive
        .prepare_bytes(b"synthetic decoded replay asset".as_slice())
        .unwrap();
    let with_asset = original.clone();
    let mixed = || {
        vec![
            replay(),
            PreparedBatch::new(with_asset.clone(), vec![asset.clone()]),
        ]
    };
    let failed = writer.store_group(mixed()).unwrap();
    assert!(failed.iter().all(Result::is_err));
    assert_eq!(
        crate::fault::recorded("capture.between_put_and_commit").len(),
        1
    );
    let committed = writer
        .store_group(mixed())
        .unwrap()
        .into_iter()
        .collect::<Result<Vec<_>>>()
        .unwrap();
    assert_eq!(committed[0].stored.chain, stored.chain);
    assert_eq!(committed[1].stored.chain, stored.chain);
    let bytes = crate::blobs::read(&reads, &archive.blobs().unwrap(), &asset.hash()).unwrap();
    assert_eq!(bytes, b"synthetic decoded replay asset");
}

#[test]
fn capture_uses_local_commits_for_activity_and_the_last_side_path_in_the_snapshot() {
    use crate::ConnExt as _;

    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let conn = Connection::open(archive.paths.index_db()).unwrap();
    crate::source::attach_writable(&conn, &archive.paths, crate::source::ArchiveSchema::Inputs)
        .unwrap();
    // A restored hook keeps its predecessor's ID. The side file moves twice
    // at the hex boundary, then once beyond the snapshot we're taking in.
    conn.execute_batch(
        "INSERT INTO inputs.input VALUES ('hook','hook-spool'), ('side','tool-context');
         INSERT INTO inputs.observation(id,input,machine,kind,polylogue_version,seen_at,
                                        commit_number,path_bytes) VALUES
            ('00000000000000ff-1','hook','m','imported','v',80,16,x'61'),
            ('000000000000000f-1','side','m','first','v',90,15,CAST('/.claude/todos/a' AS BLOB)),
            ('0000000000000010-1','side','m','back','v',50,16,CAST('/.claude/todos/b' AS BLOB)),
            ('0000000000000010-2','side','m','back','v',10,16,CAST('/.claude/plans/c' AS BLOB)),
            ('0000000000000011-1','side','m','back','v',99,17,CAST('/.claude/todos/d' AS BLOB))",
    )
    .unwrap();
    let activity = |input: &str| {
        conn.scalar::<i64>(
            "SELECT observed_at FROM catch_up_order WHERE input=?1",
            [input],
        )
        .unwrap()
    };
    let kind = || {
        conn.scalar::<String>("SELECT kind FROM side_file WHERE input='side'", [])
            .unwrap()
    };
    take_in_inputs(&conn, 15, 16, 16).unwrap();
    assert_eq!(activity("hook"), 80);
    assert_eq!(activity("side"), 50);
    assert_eq!(kind(), "plan");
    take_in_inputs(&conn, 14, 15, 16).unwrap();
    assert_eq!(activity("side"), 90);
    assert_eq!(kind(), "plan");
    take_in_inputs(&conn, 16, 17, 17).unwrap();
    assert_eq!(kind(), "todo list");
    conn.execute_batch(
        "INSERT INTO inputs.observation(id,input,machine,kind,polylogue_version,seen_at,
                                        commit_number,path_bytes) VALUES
            ('0000000000000012-1','side','m','back','v',101,18,x'61')",
    )
    .unwrap();
    take_in_inputs(&conn, 17, 18, 18).unwrap();
    take_in_inputs(&conn, 14, 17, 18).unwrap();
    assert_eq!(
        conn.scalar::<i64>("SELECT count(*) FROM side_file", [])
            .unwrap(),
        0
    );
    assert_eq!(activity("side"), 101);
}
