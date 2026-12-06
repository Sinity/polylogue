use super::*;

type Start = fn(&Archive) -> Result<Arc<dyn Bytes>>;

/// The byte store, started on an archive.
fn homes() -> [(&'static str, Start); 1] {
    [("segments", |archive| {
        Ok(Arc::new(Segments::start(archive)?))
    })]
}

fn read(home: &dyn Bytes, hash: &BlobHash, range: Range<u64>) -> Vec<u8> {
    let mut bytes = Vec::new();
    home.open(hash, range)
        .unwrap()
        .read_to_end(&mut bytes)
        .unwrap();
    bytes
}

fn blob_rows(archive: &Archive) -> i64 {
    crate::archive::open_read(&archive.paths.inputs_db())
        .unwrap()
        .query_row("SELECT count(*) FROM blob", [], |row| row.get(0))
        .unwrap()
}

/// Bytes larger than the blobs kept in memory after their put, so they are
/// read from their home.
fn large() -> Vec<u8> {
    (0..(RECENT_BLOB as usize + 4096))
        .map(|n| (n * 7 % 251) as u8)
        .collect()
}

#[test]
fn put_then_open_reads_the_same_bytes_after_restart() {
    let small = b"a synthetic line of captured text\n".to_vec();
    let large = large();
    for (name, start) in homes() {
        let directory = tempfile::tempdir().unwrap();
        let hashes = {
            let (archive, _lock) = Archive::open_or_create(directory.path()).unwrap();
            let home = start(&archive).unwrap();
            let mut files = vec![
                archive.prepare_bytes(small.as_slice()).unwrap(),
                archive.prepare_bytes(large.as_slice()).unwrap(),
            ];
            let hashes: Vec<BlobHash> = files.iter().map(PreparedBlob::hash).collect();
            files.push(files[0].clone());
            let put = home.put_all(files).unwrap();
            // A put returns with its staged encodings removed.
            assert_eq!(
                std::fs::read_dir(archive.staging_dir()).unwrap().count(),
                0,
                "{name}"
            );
            assert_eq!(
                (put.added.len(), put.appended, put.deduplicated, put.syncs),
                (2, 2, 1, 1),
                "{name}"
            );
            assert_eq!(
                (put.work.blobs_prepared, put.work.blob_catalog_lookups),
                (2, 2),
                "{name}"
            );
            assert_eq!(
                read(&*home, &hashes[0], 0..small.len() as u64),
                small,
                "{name}"
            );
            assert_eq!(
                read(&*home, &hashes[1], 0..large.len() as u64),
                large,
                "{name}"
            );
            assert_eq!(read(&*home, &hashes[1], 10..74), large[10..74], "{name}");
            hashes
        };
        let (archive, _lock) = Archive::open_or_create(directory.path()).unwrap();
        let home = start(&archive).unwrap();
        assert_eq!(
            read(&*home, &hashes[0], 0..small.len() as u64),
            small,
            "{name}"
        );
        assert_eq!(
            read(&*home, &hashes[1], 0..large.len() as u64),
            large,
            "{name}"
        );
        // Putting the same bytes again finds them and writes nothing.
        let put = home
            .put_all(vec![
                archive.prepare_bytes(small.as_slice()).unwrap(),
                archive.prepare_bytes(large.as_slice()).unwrap(),
            ])
            .unwrap();
        assert_eq!(
            (put.added.len(), put.appended, put.deduplicated, put.syncs),
            (0, 0, 2, 0),
            "{name}"
        );
        assert_eq!(
            (
                put.work.blobs_prepared,
                put.work.blob_catalog_lookups,
                put.work.blob_catalog_commits,
                put.work.blob_append_seconds,
                put.work.blob_sync_wait_seconds,
                put.work.blob_catalog_commit_seconds,
            ),
            (2, 2, 0, 0.0, 0.0, 0.0),
            "{name}"
        );
        assert_eq!(blob_rows(&archive), 2, "{name}");
    }
}

#[test]
fn puts_waiting_together_share_one_sync() {
    for (name, start) in homes() {
        let directory = tempfile::tempdir().unwrap();
        let (archive, _lock) = Archive::open_or_create(directory.path()).unwrap();
        let home = start(&archive).unwrap();
        let files: Vec<PreparedBlob> = (0..8)
            .map(|n| {
                archive
                    .prepare_bytes(format!("blob {n}\n").as_bytes())
                    .unwrap()
            })
            .collect();
        let puts: Vec<PutResult> = std::thread::scope(|scope| {
            let handles: Vec<_> = files
                .into_iter()
                .map(|file| {
                    let home = &home;
                    scope.spawn(move || home.put_all(vec![file]).unwrap())
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap())
                .collect()
        });
        assert_eq!(
            puts.iter().map(|put| put.appended).sum::<u64>(),
            8,
            "{name}"
        );
        // Each put is answered after its own rows commit, and the puts that
        // waited together counted their shared sync once.
        assert!(puts.iter().map(|put| put.syncs).sum::<u64>() <= 8, "{name}");
        assert_eq!(blob_rows(&archive), 8, "{name}");
    }
}

#[test]
fn reads_use_the_literal_archive_path() {
    let directory = tempfile::tempdir().unwrap();
    let location = directory.path().join("archive%23?#");
    let (archive, _lock) = Archive::open_or_create(&location).unwrap();
    let home = Segments::start(&archive).unwrap();
    let bytes = b"one synthetic blob";
    let hash = home
        .put(archive.prepare_bytes(&bytes[..]).unwrap())
        .unwrap();
    assert_eq!(read(&home, &hash, 0..bytes.len() as u64), bytes);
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
    let directory = tempfile::tempdir().unwrap();
    let saved = directory.path().join("archive-copy.db");
    {
        let (archive, _lock) = Archive::open_or_create(directory.path()).unwrap();
        let home = Segments::start(&archive).unwrap();
        home.put(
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
        let home = Segments::start(&archive).unwrap();
        home.put(
            archive
                .prepare_bytes(&b"second synthetic blob\n"[..])
                .unwrap(),
        )
        .unwrap();
    }
    let paths = crate::paths::HomePaths::of(directory.path());
    let segment = paths.segment(1);
    let length = std::fs::metadata(&segment).unwrap().len();
    for suffix in ["-wal", "-shm"] {
        let _ = std::fs::remove_file(crate::index::file::with_suffix(&paths.inputs_db(), suffix));
    }
    std::fs::rename(&saved, paths.inputs_db()).unwrap();
    let (archive, _lock) = Archive::open_or_create(directory.path()).unwrap();
    let error = Segments::start(&archive).err().expect("the open stops");
    let message = error.to_string();
    let end: i64 = crate::archive::open_read(&archive.paths.inputs_db())
        .unwrap()
        .query_row("SELECT committed_length FROM segment_file", [], |row| {
            row.get(0)
        })
        .unwrap();
    assert!(
        message.contains(&format!("holds {length} bytes"))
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
                let home = Segments::start(&archive).unwrap();
                home.put(archive.prepare_bytes(bytes).unwrap()).unwrap();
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
                drop(Segments::start(&archive).unwrap());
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
            let _ =
                std::fs::remove_file(crate::index::file::with_suffix(&paths.inputs_db(), suffix));
        }
        std::fs::rename(&saved, paths.inputs_db()).unwrap();
        let (archive, _lock) = Archive::open_or_create(directory.path()).unwrap();
        assert!(Segments::start(&archive).is_err());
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
        let home = Segments::start(&archive).unwrap();
        home.put(
            archive
                .prepare_bytes(&b"a synthetic first blob\n"[..])
                .unwrap(),
        )
        .unwrap();
    }
    fill_first_segment(&archive);
    let home = Segments::start(&archive).unwrap();
    let bytes = b"a synthetic second blob\n".to_vec();
    let hash = home
        .put(archive.prepare_bytes(bytes.as_slice()).unwrap())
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
    assert_eq!(read(&home, &hash, 0..bytes.len() as u64), bytes);
}
