use super::*;
use crate::fixture::changes::PreparedBatch;
use crate::staging::StoredInput;

fn append(archive: &Archive, writer: &Writer, input: &str, bytes: &[u8]) -> Result<StoredInput> {
    let file = archive.prepare_bytes(bytes)?;
    let batch = Batch {
        input: InputKey {
            id: input.into(),
            format: "test-bytes".into(),
            route: polylogue_model::Route::Live,
        },
        change: Change::First,
        observation: Some(Observation {
            machine: "test-machine".into(),
            host: "test-host".into(),
            path: format!("/home/op/{input}"),
            path_bytes: format!("/home/op/{input}").into_bytes(),
            facts: None,
            seen_at_ms: 1,
            import: None,
            container: None,
            database: None,
        }),
        length: bytes.len() as u64,
        parse: Vec::new(),
        release: Default::default(),
    };
    writer
        .store_group(vec![PreparedBatch::new(batch, vec![file])])?
        .into_iter()
        .next()
        .expect("one batch")
        .map(|committed| committed.stored)
}

#[test]
fn group_commits_one_sync_and_one_blob_for_equal_bytes() {
    let directory = tempfile::tempdir().unwrap();
    let (archive, _lock) = crate::fixture::writer::open_counting(directory.path()).unwrap();
    let writer = Writer::start(&archive).unwrap();
    let mut group = Vec::new();
    for input in ["first", "second", "third"] {
        let file = archive
            .prepare_bytes(b"the exact source bytes\n".as_slice())
            .unwrap();
        let mut batch = batch(input, Route::Live, 0, vec![], &[]);
        batch.input.format = "test-bytes".into();
        batch.length = file.len();
        batch.parse.clear();
        group.push(PreparedBatch::new(batch, vec![file]));
    }
    let results = writer.store_group(group).unwrap();
    assert!(results.iter().all(Result::is_ok));
    let report = writer.flush_rows().unwrap();
    assert_eq!(
        (
            report.segment_syncs,
            report.blobs_appended,
            report.blobs_deduplicated
        ),
        (1, 1, 2)
    );
    let work = report.archive_write;
    assert_eq!(
        (
            work.blobs_prepared,
            work.decoded_bytes_prepared,
            work.blob_catalog_lookups,
            work.blob_catalog_commits,
            work.capture_commits,
        ),
        (3, 3 * b"the exact source bytes\n".len() as u64, 1, 1, 1)
    );
    assert!(writer.flush_rows().unwrap().archive_write.is_empty());
    let conn = crate::archive::open_read(&archive.paths.inputs_db()).unwrap();
    assert_eq!(
        conn.query_row("SELECT count(*) FROM blob", [], |r| r.get::<_, i64>(0))
            .unwrap(),
        1
    );
    assert_eq!(
        conn.query_row("SELECT count(*) FROM extent", [], |r| r.get::<_, i64>(0))
            .unwrap(),
        3
    );
    assert_eq!(archive.blobs().unwrap().scan().unwrap().len(), 0);
    let stored = archive
        .blobs()
        .unwrap()
        .read(&hashed_blobs::Hash::of(b"the exact source bytes\n"))
        .unwrap();
    let mut bytes = Vec::new();
    std::io::Read::read_to_end(&mut { stored }, &mut bytes).unwrap();
    assert_eq!(bytes, b"the exact source bytes\n");
}

#[test]
fn segment_crash_child() {
    let Some(root) = std::env::var_os("POLYLOGUE_SEGMENT_CRASH_ROOT") else {
        return;
    };
    let point = std::env::var("POLYLOGUE_SEGMENT_CRASH_POINT").unwrap();
    let (archive, _lock) =
        crate::fixture::writer::open_counting(std::path::Path::new(&root)).unwrap();
    if point == "index.after_suffix" {
        crate::fault::arm(&point, "", crate::fault::Action::StopProcess, 0, 1);
        let writer = Writer::start(&archive).unwrap();
        writer.flush_rows().unwrap();
        panic!("the suffix publication boundary was not reached");
    }
    let writer = Writer::start(&archive).unwrap();
    crate::fault::arm(&point, "", crate::fault::Action::StopProcess, 0, 1);
    append(&archive, &writer, "second", b"second immutable source\n").unwrap();
    panic!("the configured durability boundary was not reached");
}

/// The rows an uninterrupted run leaves, apart from observation identities.
fn record(archive: &Archive) -> Vec<String> {
    let conn = crate::archive::open_read(&archive.paths.inputs_db()).unwrap();
    let mut rows = Vec::new();
    for sql in [
        "SELECT 'revision', input, number, chain, length, kind FROM revision ORDER BY input, number",
        "SELECT 'extent', input, chain, chain_offset, length, hex(blob) FROM extent ORDER BY input, chain, chain_offset",
        "SELECT 'blob', hex(hash), length, '', '', '' FROM blob ORDER BY hash",
    ] {
        let mut statement = conn.prepare(sql).unwrap();
        let mut query = statement.query([]).unwrap();
        while let Some(row) = query.next().unwrap() {
            rows.push(
                (0..6)
                    .map(|n| match row.get_ref(n).unwrap() {
                        rusqlite::types::ValueRef::Text(text) => {
                            String::from_utf8_lossy(text).into_owned()
                        }
                        rusqlite::types::ValueRef::Integer(n) => n.to_string(),
                        other => format!("{other:?}"),
                    })
                    .collect::<Vec<_>>()
                    .join(" "),
            );
        }
    }
    rows
}

/// A crash during a put, between a put and the archive commit that cites
/// it, inside that commit or after it restarts to the state of an
/// uninterrupted run: an uncommitted tail is cut. A capture's blob rows
/// commit with its capture rows, so before that commit the synced bytes are
/// an uncommitted tail too, and the resumed write stores them again.
#[test]
fn crash_leaves_only_a_tail_at_each_product_commit_boundary() {
    let first = b"first immutable source\n";
    let second = b"second immutable source\n";
    let uninterrupted = {
        let directory = tempfile::tempdir_in(polylogue_sandbox::disk_scratch()).unwrap();
        let (archive, _lock) = crate::fixture::writer::open_counting(directory.path()).unwrap();
        let writer = Writer::start(&archive).unwrap();
        append(&archive, &writer, "first", first).unwrap();
        append(&archive, &writer, "second", second).unwrap();
        record(&archive)
    };
    for (point, put, committed) in [
        ("segment.after_append", false, false),
        ("segment.after_sync", false, false),
        ("capture.between_put_and_commit", false, false),
        ("write.archive_commit", false, false),
        ("capture.after_commit", true, true),
    ] {
        let directory = tempfile::tempdir_in(polylogue_sandbox::disk_scratch()).unwrap();
        let original = {
            let (archive, _lock) = crate::fixture::writer::open_counting(directory.path()).unwrap();
            let writer = Writer::start(&archive).unwrap();
            append(&archive, &writer, "first", first).unwrap();
            archive
                .blobs()
                .unwrap()
                .extent(&hashed_blobs::Hash::of(first))
                .unwrap()
        };
        kill_at(directory.path(), point);
        let (archive, _lock) = crate::fixture::writer::open_counting(directory.path()).unwrap();
        let writer = Writer::start(&archive).unwrap();
        let blobs = archive.blobs().unwrap();
        assert_eq!(
            blobs.extent(&hashed_blobs::Hash::of(first)).unwrap(),
            original
        );
        let mut reader = blobs.read(&hashed_blobs::Hash::of(first)).unwrap();
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut reader, &mut bytes).unwrap();
        assert_eq!(bytes, first);
        let conn = crate::archive::open_read(&archive.paths.inputs_db()).unwrap();
        let (name, end): (String, i64) = conn
            .query_row(
                "SELECT name, committed_length FROM segment_file",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        let segment = archive.paths.archive_dir().join(name);
        assert_eq!(
            std::fs::metadata(&segment).unwrap().len(),
            end as u64,
            "{point}"
        );
        assert_eq!(
            conn.query_row("SELECT count(*) FROM blob", [], |row| row.get::<_, i64>(0))
                .unwrap(),
            1 + i64::from(put),
            "{point}"
        );
        if !committed {
            // The resumed write finds a blob put before the crash.
            append(&archive, &writer, "second", second).unwrap();
            let report = writer.flush_rows().unwrap();
            assert_eq!(
                (report.blobs_appended, report.blobs_deduplicated),
                (u64::from(!put), u64::from(put)),
                "{point}"
            );
        }
        assert_eq!(record(&archive), uninterrupted, "{point}");
        append(
            &archive,
            &writer,
            "third",
            b"next append after ordinary open\n",
        )
        .unwrap();
        assert!(blobs.scan().unwrap().is_empty());
    }
}

#[allow(unsafe_code)]
fn wait_stopped(pid: libc::pid_t) -> i32 {
    let mut status = 0;
    // This test owns pid; status is a live, uniquely borrowed output cell.
    loop {
        let result = unsafe { libc::waitpid(pid, &mut status, libc::WUNTRACED) };
        if result == pid {
            return status;
        }
        let error = std::io::Error::last_os_error();
        assert_eq!(
            error.kind(),
            std::io::ErrorKind::Interrupted,
            "waitpid: {error}"
        );
    }
}

fn kill_at(root: &std::path::Path, point: &str) {
    let mut child = polylogue_sandbox::die_with_parent(&mut std::process::Command::new(
        std::env::current_exe().unwrap(),
    ))
    .args([
        "--exact",
        "writer::tests::segments::segment_crash_child",
        "--nocapture",
    ])
    .env("POLYLOGUE_SEGMENT_CRASH_ROOT", root)
    .env("POLYLOGUE_SEGMENT_CRASH_POINT", point)
    .stdout(std::process::Stdio::null())
    .stderr(std::process::Stdio::null())
    .spawn()
    .unwrap();
    let pid = child.id() as libc::pid_t;
    let status = wait_stopped(pid);
    assert!(
        libc::WIFSTOPPED(status),
        "child exited before {point}: {status}"
    );
    child.kill().unwrap();
    assert!(!child.wait().unwrap().success());
}

/// The first serving index commits its newest suffix before taking in
/// earlier inputs. A kill there must preserve the advertised suffix and
/// leave the other input due, even when no writer shutdown ran.
#[test]
fn first_fill_resumes_after_kill_at_suffix_publication() {
    let dir = tempfile::tempdir_in(polylogue_sandbox::disk_scratch()).unwrap();
    let paths = crate::paths::HomePaths::of(dir.path());
    {
        let mut w = TestArchive::at(dir.path());
        for id in ["old", "new"] {
            w.write(id, crate::fixture::writer::prose(id, 1, 1000, id));
        }
    }
    std::fs::remove_file(paths.index_db()).unwrap();
    kill_at(dir.path(), "index.after_suffix");
    let (archive, _lock) = crate::fixture::writer::open_counting(dir.path()).unwrap();
    let index = archive.open_index_read().unwrap();
    let inputs = || {
        index
            .prepare("SELECT input FROM catch_up_order ORDER BY input")
            .unwrap()
            .query_map([], |r| r.get::<_, String>(0))
            .unwrap()
            .collect::<rusqlite::Result<Vec<_>>>()
            .unwrap()
    };
    let (through, below) = crate::writer::taking_in(&index).unwrap().unwrap();
    assert_eq!(through, below + 1);
    assert!(below > 0);
    assert_eq!(inputs(), ["input-new"]);
    let writer = Writer::start(&archive).unwrap();
    assert!(writer.flush_rows().unwrap().errors.is_empty());
    assert_eq!(crate::writer::taking_in(&index).unwrap(), None);
    assert_eq!(inputs(), ["input-new", "input-old"]);
}
