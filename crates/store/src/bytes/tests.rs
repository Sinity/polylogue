use crate::{Archive, Writer};
use polylogue_model::BlobHash;
use std::ops::Range;

fn read(archive: &Archive, hash: &BlobHash, range: Range<u64>) -> Vec<u8> {
    archive
        .blobs()
        .unwrap()
        .read_range(
            &hashed_blobs::Hash(hash.0),
            range.start,
            range.end - range.start,
        )
        .unwrap()
}

fn blob_rows(archive: &Archive) -> i64 {
    crate::archive::open_read(&archive.paths.inputs_db())
        .unwrap()
        .query_row("SELECT count(*) FROM blob", [], |row| row.get(0))
        .unwrap()
}

#[test]
fn put_then_open_reads_the_same_bytes_after_restart() {
    let small = b"a synthetic line of captured text\n";
    let large: Vec<u8> = (0..(260 << 10)).map(|n| (n * 7 % 251) as u8).collect();
    let directory = tempfile::tempdir().unwrap();
    let hashes = [BlobHash::of(small), BlobHash::of(&large)];
    for first in [true, false] {
        let (archive, _lock) = Archive::open_or_create(directory.path()).unwrap();
        let writer = Writer::start(&archive).unwrap();
        let mut files = vec![
            archive.prepare_bytes(small.as_slice()).unwrap(),
            archive.prepare_bytes(large.as_slice()).unwrap(),
        ];
        if first {
            files.push(files[0].clone());
        }
        writer.archive().store_blobs(files).unwrap();
        assert_eq!(std::fs::read_dir(archive.staging_dir()).unwrap().count(), 0);
        let report = writer.flush_rows().unwrap();
        assert_eq!(
            (
                report.blobs_appended,
                report.blobs_deduplicated,
                report.segment_syncs
            ),
            if first { (2, 1, 1) } else { (0, 2, 0) }
        );
        let work = report.archive_write;
        assert_eq!((work.blobs_prepared, work.blob_catalog_lookups), (2, 2));
        assert_eq!(work.blob_catalog_commits, u64::from(first));
        assert_eq!(work.capture_commits, 0);
        if !first {
            assert_eq!(
                (
                    work.blob_append_seconds,
                    work.blob_sync_wait_seconds,
                    work.blob_catalog_commit_seconds
                ),
                (0.0, 0.0, 0.0)
            );
        }
        assert_eq!(blob_rows(&archive), 2);
        assert_eq!(read(&archive, &hashes[0], 0..small.len() as u64), small);
        assert_eq!(read(&archive, &hashes[1], 0..large.len() as u64), large);
        assert_eq!(read(&archive, &hashes[1], 10..74), large[10..74]);
    }
}

#[test]
fn puts_waiting_together_share_one_sync() {
    let directory = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(directory.path()).unwrap();
    let writer = Writer::start(&archive).unwrap();
    let files: Vec<_> = (0..8)
        .map(|n| {
            archive
                .prepare_bytes(format!("blob {n}\n").as_bytes())
                .unwrap()
        })
        .collect();
    std::thread::scope(|scope| {
        for file in files {
            let sender = writer.sender();
            scope.spawn(move || sender.store_blob(file).unwrap());
        }
    });
    let report = writer.flush_rows().unwrap();
    assert_eq!(report.blobs_appended, 8);
    assert_eq!(
        report.segment_syncs,
        report.archive_write.blob_catalog_commits
    );
    assert!(report.segment_syncs <= 8);
    assert_eq!(blob_rows(&archive), 8);
}

#[test]
fn reads_use_the_literal_archive_path() {
    let directory = tempfile::tempdir().unwrap();
    let location = directory.path().join("archive%23?#");
    let (archive, _lock) = Archive::open_or_create(&location).unwrap();
    let home = Writer::start(&archive).unwrap();
    let bytes = b"one synthetic blob";
    let hash = home
        .store_blob(archive.prepare_bytes(&bytes[..]).unwrap())
        .unwrap();
    assert_eq!(read(&archive, &hash, 0..bytes.len() as u64), bytes);
    let conn = rusqlite::Connection::open_in_memory().unwrap();
    crate::source::attach(
        &conn,
        &archive.paths,
        &[crate::source::ArchiveSchema::Inputs],
    )
    .unwrap();
    let error = conn
        .execute(
            "CREATE TABLE inputs.should_be_read_only (value INTEGER)",
            [],
        )
        .unwrap_err();
    assert_eq!(
        error.sqlite_error_code(),
        Some(rusqlite::ErrorCode::ReadOnly)
    );
}

#[test]
fn a_segment_past_its_record_from_a_newer_record_stops_the_open() {
    check_older_catalog(false);
}

#[test]
fn damaged_length_record_preserves_later_bytes() {
    check_older_catalog(true);
}

fn check_older_catalog(damaged: bool) {
    let directory = tempfile::tempdir().unwrap();
    let saved = directory.path().join("archive-copy.db");
    {
        let (archive, _lock) = Archive::open_or_create(directory.path()).unwrap();
        let home = Writer::start(&archive).unwrap();
        home.store_blob(
            archive
                .prepare_bytes(&b"first synthetic blob\n"[..])
                .unwrap(),
        )
        .unwrap();
        drop(home);
        // The record as a copy of it was taken here.
        let conn = crate::archive::open_read(&archive.paths.inputs_db()).unwrap();
        conn.execute("VACUUM INTO ?1", [saved.to_str().unwrap()])
            .unwrap();
        let home = Writer::start(&archive).unwrap();
        home.store_blob(
            archive
                .prepare_bytes(&b"second synthetic blob\n"[..])
                .unwrap(),
        )
        .unwrap();
    }
    let paths = crate::paths::HomePaths::of(directory.path());
    if damaged {
        std::fs::write(paths.segment_committed_length(), [1, 2]).unwrap();
    }
    let segment = paths.segment(1);
    let length = std::fs::metadata(&segment).unwrap().len();
    for suffix in ["-wal", "-shm"] {
        if let Err(error) =
            std::fs::remove_file(crate::index::file::with_suffix(&paths.inputs_db(), suffix))
        {
            assert_eq!(
                error.kind(),
                std::io::ErrorKind::NotFound,
                "removing test database file: {error}"
            );
        }
    }
    std::fs::rename(&saved, paths.inputs_db()).unwrap();
    let (archive, _lock) = Archive::open_or_create(directory.path()).unwrap();
    let error = Writer::start(&archive).err().expect("the open stops");
    let message = error.to_string();
    let end: i64 = crate::archive::open_read(&archive.paths.inputs_db())
        .unwrap()
        .query_row("SELECT committed_length FROM segment_file", [], |row| {
            row.get(0)
        })
        .unwrap();
    assert!(
        (damaged && message.contains("committed-length"))
            || message.contains(&format!("holds {length} bytes"))
                && message.contains(&format!("names {end}")),
        "{message}"
    );
    // Nothing was cut off.
    assert_eq!(std::fs::metadata(&segment).unwrap().len(), length);
}

/// Extend the first test segment to its target without writing GiBs.
fn fill_first_segment(archive: &Archive) {
    std::fs::OpenOptions::new()
        .write(true)
        .open(archive.paths.segment(1))
        .unwrap()
        .set_len(crate::paths::SEGMENT_TARGET)
        .unwrap();
    rusqlite::Connection::open(archive.paths.inputs_db())
        .unwrap()
        .execute(
            "UPDATE segment_file SET committed_length=?1 WHERE name=?2",
            rusqlite::params![
                crate::paths::SEGMENT_TARGET as i64,
                crate::paths::segment_name(1)
            ],
        )
        .unwrap();
}

#[test]
fn an_older_catalog_preserves_later_bytes_across_rotation() {
    for save_after_filling_first_segment in [false, true] {
        let directory = tempfile::tempdir().unwrap();
        let saved = directory.path().join("inputs-copy.db");
        {
            let (archive, _lock) = Archive::open_or_create(directory.path()).unwrap();
            let put = |bytes| {
                let home = Writer::start(&archive).unwrap();
                home.store_blob(archive.prepare_bytes(bytes).unwrap())
                    .unwrap();
            };
            put(&b"first synthetic blob\n"[..]);
            if save_after_filling_first_segment {
                fill_first_segment(&archive);
            }
            crate::archive::open_read(&archive.paths.inputs_db())
                .unwrap()
                .execute("VACUUM INTO ?1", [saved.to_str().unwrap()])
                .unwrap();
            put(&b"later committed blob\n"[..]);
            if !save_after_filling_first_segment {
                fill_first_segment(&archive);
                drop(Writer::start(&archive).unwrap());
            }
        }
        let paths = crate::paths::HomePaths::of(directory.path());
        let segment = paths.segment(if save_after_filling_first_segment {
            2
        } else {
            1
        });
        let length = std::fs::metadata(&segment).unwrap().len();
        assert!(length > 0);
        for suffix in ["-wal", "-shm"] {
            if let Err(error) =
                std::fs::remove_file(crate::index::file::with_suffix(&paths.inputs_db(), suffix))
            {
                assert_eq!(
                    error.kind(),
                    std::io::ErrorKind::NotFound,
                    "removing test database file: {error}"
                );
            }
        }
        std::fs::rename(&saved, paths.inputs_db()).unwrap();
        let (archive, _lock) = Archive::open_or_create(directory.path()).unwrap();
        assert!(Writer::start(&archive).is_err());
        assert_eq!(std::fs::metadata(&segment).unwrap().len(), length);
    }
}

/// A segment committed to its target length is complete: the next put goes
/// to the next segment, whose row appears with that put's commit.
#[test]
fn a_full_segment_hands_the_next_put_to_the_next_segment() {
    let directory = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(directory.path()).unwrap();
    {
        let home = Writer::start(&archive).unwrap();
        home.store_blob(
            archive
                .prepare_bytes(&b"a synthetic first blob\n"[..])
                .unwrap(),
        )
        .unwrap();
    }
    fill_first_segment(&archive);
    let home = Writer::start(&archive).unwrap();
    let bytes = b"a synthetic second blob\n".to_vec();
    let hash = home
        .store_blob(archive.prepare_bytes(bytes.as_slice()).unwrap())
        .unwrap();
    let names: Vec<String> = rusqlite::Connection::open(archive.paths.inputs_db())
        .unwrap()
        .prepare("SELECT name FROM segment_file ORDER BY name")
        .unwrap()
        .query_map([], |row| row.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    assert_eq!(
        names,
        [crate::paths::segment_name(1), crate::paths::segment_name(2)]
    );
    assert!(std::fs::metadata(archive.paths.segment(2)).unwrap().len() > 0);
    assert_eq!(read(&archive, &hash, 0..bytes.len() as u64), bytes);
}

#[test]
fn standalone_history_is_published_after_sync_and_only_once() {
    use crate::archive::writer::ArchiveWriter;
    use crate::completion::{CommitEvents, CommittedParts};
    use crate::fault::{self, Action};
    use std::time::Duration;

    let directory = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(directory.path()).unwrap();
    let events = CommitEvents::default();
    let committed = events.subscribe();
    let writer = ArchiveWriter::start(&archive, events.clone()).unwrap();
    let before = writer.committed_position().inputs;
    let body = archive.prepare_bytes(b"standalone".as_slice()).unwrap();
    fault::arm("write.archive_sync", "", Action::Hold, 0, 1);
    let submitting = writer.sender();
    let first = body.clone();
    let put = std::thread::spawn(move || submitting.store_blobs(vec![first]));
    let held = fault::wait_held_within(Duration::from_secs(10));
    let at_sync = (writer.committed_position().inputs, events.made());
    fault::release();
    put.join().unwrap().unwrap();
    fault::clear();
    assert!(held);
    assert_eq!(at_sync, (before, 0));
    assert_eq!(committed.try_recv().unwrap(), CommittedParts::CONTENT);
    assert_eq!(writer.committed_position().inputs, before + 1);
    writer.store_blobs(vec![body]).unwrap();
    assert_eq!(events.made(), 1);
    assert_eq!(writer.committed_position().inputs, before + 1);
    let db = crate::archive::open_read(&archive.paths.inputs_db()).unwrap();
    assert_eq!(
        db.query_row(
            "SELECT length(identity) FROM commit_identity WHERE commit_number=?1",
            [before + 1],
            |row| row.get::<_, i64>(0)
        )
        .unwrap(),
        16
    );
    assert_eq!(
        db.query_row(
            "SELECT count(*) FROM meta WHERE key='capture_commit'",
            [],
            |row| row.get::<_, i64>(0)
        )
        .unwrap(),
        0
    );
}

/// Each commit records how far the segment was committed; a clean stop
/// leaves that record replaced whole, naming the segment's last committed
/// byte, with no staged copy beside it. A commit only overwrites the record
/// in place; the stop's synced replace gives it a new file.
#[test]
fn a_clean_stop_records_the_committed_length() {
    use std::os::unix::fs::MetadataExt as _;
    let directory = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(directory.path()).unwrap();
    let paths = crate::paths::HomePaths::of(directory.path());
    let file = || {
        std::fs::metadata(paths.segment_committed_length())
            .unwrap()
            .ino()
    };
    let store = |blob: &[u8], before_commit: &dyn Fn()| {
        let writer = Writer::start(&archive).unwrap();
        before_commit();
        writer
            .store_blob(archive.prepare_bytes(blob).unwrap())
            .unwrap();
    };
    store(b"synthetic blob\n", &|| {});
    let started = std::cell::Cell::new(None);
    store(b"second synthetic blob\n", &|| started.set(Some(file())));
    assert_ne!(
        started.get().unwrap(),
        file(),
        "the stop replaced the record"
    );
    let recorded = std::fs::read(paths.segment_committed_length()).unwrap();
    let committed: i64 = crate::archive::open_read(&paths.inputs_db())
        .unwrap()
        .query_row("SELECT committed_length FROM segment_file", [], |row| {
            row.get(0)
        })
        .unwrap();
    assert_eq!(
        u64::from_le_bytes(recorded.try_into().unwrap()),
        committed as u64
    );
    assert!(
        !paths
            .segment_committed_length()
            .with_extension("new")
            .exists()
    );
}
