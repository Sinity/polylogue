use super::*;
use rusqlite::params;
use std::io::{Read, Seek, SeekFrom};

mod growth;
mod kept_segment;

struct Fixture {
    conn: Connection,
    store: Arc<crate::blobs::Blobs>,
    _dir: tempfile::TempDir,
}
impl Fixture {
    fn new(length: u64) -> Self {
        // The archive directory holds inputs.db and the segments; the
        // catalog connection has it attached as `inputs`, as the capture
        // writer's has.
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("segments")).unwrap();
        let catalog = dir.path().join("inputs.db");
        let created = Connection::open(&catalog).unwrap();
        created.pragma_update(None, "journal_mode", "wal").unwrap();
        created
            .execute_batch(&crate::schema::INPUTS.steps.concat())
            .unwrap();
        drop(created);
        let conn = Connection::open_in_memory().unwrap();
        conn.execute("ATTACH DATABASE ?1 AS inputs", [catalog.to_str().unwrap()])
            .unwrap();
        conn.execute(
            "INSERT INTO inputs.input(id,origin) VALUES ('input','synthetic')",
            [],
        )
        .unwrap();
        conn.execute("INSERT INTO inputs.recorder VALUES (1,'here',1)", [])
            .unwrap();
        conn.execute("INSERT INTO inputs.revision(input,number,kind,chain,length,recorder,sequence,commit_number) VALUES ('input',1,'first',1,?1,1,1,1)", [length as i64]).unwrap();
        let store = Arc::new(crate::blobs::Blobs::new(dir.path().to_owned(), catalog));
        Self {
            conn,
            store,
            _dir: dir,
        }
    }
    fn add(&self, at: u64, length: u64, blob_offset: u64, bytes: &[u8]) -> BlobHash {
        self.add_group([(at, length, blob_offset, bytes)])
            .pop()
            .unwrap()
    }
    fn add_group<'a>(
        &self,
        rows: impl IntoIterator<Item = (u64, u64, u64, &'a [u8])>,
    ) -> Vec<BlobHash> {
        self.add_group_to(1, rows)
    }
    fn add_group_to<'a>(
        &self,
        chain: i64,
        rows: impl IntoIterator<Item = (u64, u64, u64, &'a [u8])>,
    ) -> Vec<BlobHash> {
        let rows: Vec<_> = rows.into_iter().collect();
        let preparation = hashed_blobs::Preparation::new(self._dir.path().join("parts")).unwrap();
        // A prepared blob owns a file descriptor. Let the segment writer
        // consume each one before preparing the next, even for long chains.
        let prepared = rows.iter().map(|(_, _, _, bytes)| {
            preparation.plain_checked(*bytes, crate::blobs::LEVEL, || {
                Ok::<_, hashed_blobs::Error>(())
            })
        });
        let end: i64 = self
            .conn
            .query_row(
                "SELECT coalesce(max(committed_length), 0) FROM inputs.segment_file",
                [],
                |row| row.get(0),
            )
            .unwrap();
        let mut writer = hashed_blobs::SegmentWriter::open(
            self._dir.path(),
            crate::paths::segment_name(1),
            end as u64,
            &[],
            0o600,
        )
        .unwrap();
        let group = writer
            .append_group(prepared, |hash| {
                crate::blobs::load_extent(&self.conn, hash)
                    .map_err(|e| hashed_blobs::Error::Refused(e.to_string()))
            })
            .unwrap()
            .wait()
            .unwrap();
        let tx = self.conn.unchecked_transaction().unwrap();
        for ((at, length, blob_offset, _), extent) in rows.iter().zip(&group.extents) {
            crate::blobs::insert_extent(&tx, extent).unwrap();
            tx.execute("INSERT INTO inputs.extent(input,chain,chain_offset,length,blob,blob_offset,commit_number) VALUES ('input',?5,?1,?2,?3,?4,1)",params![*at as i64,*length as i64,extent.hash.0.as_slice(),*blob_offset as i64,chain]).unwrap();
        }
        crate::blobs::record_committed_end(&tx, &crate::paths::segment_name(1), group.end).unwrap();
        tx.commit().unwrap();
        writer.acknowledge(&group).unwrap();
        group
            .extents
            .iter()
            .map(|extent| BlobHash(extent.hash.0))
            .collect()
    }
    fn catalog(&self) -> std::path::PathBuf {
        self._dir.path().join("inputs.db")
    }

    fn try_load(&self, length: u64) -> Result<StoredChain> {
        StoredChain::load_on(&self.conn, &self.catalog(), "input", 1, 0..length)
    }

    fn load(&self, length: u64) -> StoredChain {
        self.try_load(length).unwrap()
    }
    fn load_chain(&self, chain: i64, length: u64) -> StoredChain {
        StoredChain::load_on(&self.conn, &self.catalog(), "input", chain, 0..length).unwrap()
    }
}

#[test]
fn independent_sequential_and_range_readers_preserve_shared_slices_and_short_reads() {
    let w = Fixture::new(9);
    let mut file = vec![b'x'; 64 << 10];
    file[5..8].copy_from_slice(b"def");
    w.add(0, 3, 1, b"_abc_");
    w.add(3, 3, 5, &file);
    w.add(6, 3, 1, b"_abc_");
    let chain = w.load(9);
    for start in 0..=9 {
        for end in start..=9 {
            assert_eq!(
                chain.read_range(&w.store, start, end).unwrap(),
                &b"abcdefabc"[start as usize..end as usize]
            );
        }
    }
    let mut first = chain.reader(Arc::clone(&w.store));
    let mut second = chain.reader(Arc::clone(&w.store));
    let mut actual = Vec::new();
    for _ in 0..9 {
        let mut one = [0];
        assert_eq!(first.read(&mut one).unwrap(), 1);
        actual.push(one[0]);
        assert_eq!(second.read(&mut one).unwrap(), 1);
        assert_eq!(one[0], *actual.last().unwrap());
    }
    assert_eq!(actual, b"abcdefabc");
    std::thread::scope(|scope| {
        let one = scope.spawn(|| chain.read_range(&w.store, 1, 8).unwrap());
        let two = scope.spawn(|| {
            let mut bytes = Vec::new();
            chain
                .reader(Arc::clone(&w.store))
                .read_to_end(&mut bytes)
                .unwrap();
            bytes
        });
        assert_eq!(one.join().unwrap(), b"bcdefab");
        assert_eq!(two.join().unwrap(), b"abcdefabc");
    });
    assert_eq!(first.read(&mut [0]).unwrap(), 0);
}

#[test]
fn a_chain_captured_on_a_read_snapshot_detects_later_extent_changes() {
    let w = Fixture::new(6);
    w.add(0, 3, 0, b"abc");
    w.add(3, 3, 0, b"def");
    w.load(6);
    let snapshot = Connection::open_in_memory().unwrap();
    snapshot
        .execute(
            "ATTACH DATABASE ?1 AS inputs",
            [w.catalog().to_str().unwrap()],
        )
        .unwrap();
    snapshot.execute_batch("BEGIN").unwrap();
    snapshot
        .query_row("SELECT count(*) FROM inputs.extent", [], |r| {
            r.get::<_, u64>(0)
        })
        .unwrap();
    w.conn
        .execute("DELETE FROM extent WHERE chain_offset=3", [])
        .unwrap();

    let captured = StoredChain::load_on(&snapshot, &w.catalog(), "input", 1, 0..6).unwrap();
    drop(snapshot);
    assert!(matches!(
        captured.read_range(&w.store, 0, 6),
        Err(StoreError::Internal(message)) if message == "stored extents changed since the chain was loaded"
    ));
}

#[test]
fn many_segment_blobs_stay_compressed_and_clones_share_one_extent_view() {
    let w = Fixture::new(512 * 16384);
    let bytes: Vec<_> = (0u64..512)
        .map(|n| {
            let mut bytes = vec![b'x'; 16384];
            bytes[..8].copy_from_slice(&n.to_le_bytes());
            bytes
        })
        .collect();
    w.add_group(
        bytes
            .iter()
            .enumerate()
            .map(|(n, bytes)| (n as u64 * 16384, 16384, 0, bytes.as_slice())),
    );
    let chain = w.load(512 * 16384);
    let clone = chain.clone();
    assert!(Arc::ptr_eq(
        chain.extents.as_ref().unwrap(),
        clone.extents.as_ref().unwrap()
    ));
    let extents = chain.extents.as_ref().unwrap();
    let (new_blobs, compressed): (i64, i64) = w
        .conn
        .query_row("SELECT count(*),sum(stored_length) FROM blob", [], |r| {
            Ok((r.get(0)?, r.get(1)?))
        })
        .unwrap();
    assert_eq!(new_blobs, 512);
    assert!(compressed < (chain.length / 10) as i64);
    assert_eq!(
        chain
            .read_range(&w.store, 500 * 16384, 500 * 16384 + 8)
            .unwrap(),
        500u64.to_le_bytes()
    );
    // Each read checks that the extents are still the ones checked at load.
    w.conn.execute("DELETE FROM extent", []).unwrap();
    let error = chain
        .read_range(&w.store, 500 * 16384, 500 * 16384 + 8)
        .unwrap_err();
    assert!(
        matches!(&error, StoreError::Internal(text) if text == "stored extents changed since the chain was loaded"),
        "{error:?}"
    );
    let weak = Arc::downgrade(extents);
    let reader = clone.reader(Arc::clone(&w.store));
    drop(chain);
    drop(clone);
    assert!(weak.upgrade().is_some());
    drop(reader);
    assert!(weak.upgrade().is_none());
}

#[test]
fn unrelated_corruption_is_not_decoded_but_selected_corruption_and_gaps_refuse() {
    let w = Fixture::new(6);
    let bad = w.add(0, 3, 0, b"abc");
    w.add(3, 3, 0, b"def");
    let extent = w.store.extent(&hashed_blobs::Hash(bad.0)).unwrap();
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(w._dir.path().join(&extent.segment))
        .unwrap();
    use std::os::unix::fs::FileExt;
    let mut byte = [0];
    file.read_exact_at(&mut byte, extent.offset).unwrap();
    byte[0] ^= 1;
    file.write_all_at(&byte, extent.offset).unwrap();
    let chain = w.load(6);
    assert_eq!(chain.read_range(&w.store, 3, 6).unwrap(), b"def");
    assert!(chain.read_range(&w.store, 2, 6).is_err());
    w.conn
        .execute("DELETE FROM extent WHERE chain_offset=3", [])
        .unwrap();
    let gap = w.load(6);
    assert!(gap.read_range(&w.store, 3, 6).is_err());
    assert!(chain.read_range(&w.store, 6, 2).is_err());
}

#[test]
fn invalid_extent_metadata_refuses_capture_without_panicking() {
    for (column, value) in [
        ("blob_offset", -1),
        ("blob_offset", i64::MAX),
        ("length", 4),
        ("length", 0),
    ] {
        let w = Fixture::new(3);
        w.add(0, 3, 0, b"abc");
        w.conn
            .execute(&format!("UPDATE extent SET {column}=?1"), [value])
            .unwrap();
        let result = w.try_load(3);
        match (column, value) {
            // A zero-length extent is skipped, so the range has a gap.
            ("length", 0) => assert!(matches!(
                result.unwrap().read_range(&w.store, 0, 3),
                Err(StoreError::StoredValue { column: None, reason }) if reason == "stored extent gap"
            )),
            // A negative offset does not decode as an unsigned column.
            ("blob_offset", -1) => assert!(
                matches!(
                    result,
                    Err(StoreError::StoredValue {
                        column: Some(3),
                        ..
                    })
                ),
                "{column}={value}"
            ),
            _ => assert!(
                matches!(&result, Err(StoreError::StoredValue { column: None, reason }) if reason == "invalid stored extent bounds"),
                "{column}={value}"
            ),
        }
    }
}

#[test]
fn large_segment_blobs_refuse_changed_catalog_size_before_exposing_ranges() {
    let bytes = vec![b'z'; 2 << 20];
    let w = Fixture::new(bytes.len() as u64);
    w.add(0, bytes.len() as u64, 0, &bytes);
    let chain = w.load(bytes.len() as u64);
    assert_eq!(
        chain.read_range(&w.store, 100, 117).unwrap(),
        vec![b'z'; 17]
    );
    w.conn
        .execute("UPDATE blob SET length=length+1", [])
        .unwrap();
    let changed = w.load(bytes.len() as u64);
    assert!(matches!(
        changed.read_range(&w.store, 100, 117),
        Err(StoreError::BlobCorrupt(_))
    ));
}

#[test]
fn a_selected_blob_descriptor_must_name_the_extent_hash() {
    let w = Fixture::new(6);
    let selected = w.add(0, 3, 0, b"abc");
    let other = w.add(3, 3, 0, b"def");
    w.conn
        .execute(
            "UPDATE blob SET location=(SELECT location FROM blob WHERE hash=?1) WHERE hash=?2",
            params![other.0.as_slice(), selected.0.as_slice()],
        )
        .unwrap();
    let chain = w.load(6);
    assert_eq!(chain.read_range(&w.store, 3, 6).unwrap(), b"def");
    assert!(matches!(
        chain.read_range(&w.store, 0, 3),
        Err(StoreError::BlobCorrupt(hash)) if hash == selected
    ));
}

#[test]
fn single_file_blob_is_some_only_for_a_complete_single_blob() {
    let w = Fixture::new(64 << 10);
    let bytes = vec![b'x'; 64 << 10];
    let hash = w.add(0, bytes.len() as u64, 0, &bytes);
    assert_eq!(w.load(bytes.len() as u64).single_file_blob(), Some(hash));
    assert_eq!(w.load(10).single_file_blob(), None);
}

#[test]
fn overlapping_extents_refuse_instead_of_selecting_a_different_source_by_cursor_order() {
    let w = Fixture::new(6);
    w.add(0, 4, 0, b"abcd");
    w.add(3, 3, 0, b"def");
    assert!(w.try_load(6).is_err());
}

#[test]
fn a_segment_range_decodes_only_its_selected_frame() {
    let size = 2 * hashed_blobs::DEFAULT_FRAME + 1024;
    let bytes: Vec<_> = (0..size).map(|n| (n % 251) as u8).collect();
    let w = Fixture::new(size as u64);
    let hash = w.add(0, size as u64, 0, &bytes);
    let mut reader = w
        .store
        .read_plain(&hashed_blobs::Hash(hash.0), size as u64, || Ok(()))
        .unwrap();
    let start = size - 100;
    reader.seek(SeekFrom::Start(start as u64)).unwrap();
    let mut actual = [0; 37];
    reader.read_exact(&mut actual).unwrap();
    assert_eq!(actual, bytes[start..start + 37]);
    assert_eq!(reader.stats().decoded_bytes, 1024);
    assert_eq!(reader.stats().frames, 1);
}

#[test]
fn comparing_uses_the_validation_pass_and_releases_the_catalog() {
    let w = Fixture::new(6);
    w.add(0, 3, 0, b"abc");
    w.add(3, 3, 1, b"_def");
    let mut conn = extents::open(&w.catalog()).unwrap();
    conn.execute_batch("BEGIN").unwrap();
    let mut listing = Vec::new();
    let chain =
        StoredChain::capture(&conn, &w.catalog(), "input", 1, 0..6, Some(&mut listing)).unwrap();
    // Reject even one more SQL instruction on the checked snapshot.
    conn.progress_handler(1, Some(|| true)).unwrap();
    chain.begin_read(conn, Some(listing));
    let first = chain.extents().unwrap();
    assert_eq!(first.len(), 2);
    assert!(chain.extents.as_ref().unwrap().connection().is_none());
    assert_eq!(first, chain.extents().unwrap());
}

#[test]
fn an_open_file_reader_needs_no_extent_list_lock() {
    let w = Fixture::new(64 << 10);
    let bytes = vec![b'q'; 64 << 10];
    w.add(0, bytes.len() as u64, 0, &bytes);
    let chain = w.load(bytes.len() as u64);
    let mut reader = chain.reader(Arc::clone(&w.store));
    let mut one = [0];
    reader.read_exact(&mut one).unwrap();
    let locked = chain.extents.as_ref().unwrap().connection();
    // Within the open extent no read takes the lock; reading the last byte
    // ends the chain's read transaction, which does.
    let mut rest = vec![0; bytes.len() - 2];
    reader.read_exact(&mut rest).unwrap();
    assert_eq!(rest, bytes[1..bytes.len() - 1]);
    drop(locked);
    reader.read_exact(&mut one).unwrap();
    assert!(chain.extents.as_ref().unwrap().connection().is_none());
}

#[test]
fn a_poisoned_extent_list_returns_a_typed_error() {
    let w = Fixture::new(3);
    w.add(0, 3, 0, b"abc");
    let chain = w.load(3);
    let extents = Arc::clone(chain.extents.as_ref().unwrap());
    assert!(
        std::thread::spawn(move || {
            let _locked: std::sync::MutexGuard<'_, Option<super::extents::Snapshot>> =
                extents.connection();
            panic!("synthetic poisoned lock");
        })
        .join()
        .is_err()
    );
    let error = chain.read_range(&w.store, 0, 3).unwrap_err();
    assert!(matches!(error, StoreError::Internal(text) if text == "stored extents lock poisoned"));
}

#[test]
fn chain_read_creates_no_database() {
    // Enough extents that a copy of the list would spill out of any cache.
    let w = Fixture::new(32768 * 256);
    let bytes: Vec<_> = (0u64..64)
        .flat_map(|n| blake3::hash(&n.to_le_bytes()).as_bytes().to_vec())
        .collect();
    let hash = w.add(0, 256, 0, &bytes[..256]);
    {
        let tx = w.conn.unchecked_transaction().unwrap();
        let mut insert = tx
            .prepare("INSERT INTO inputs.extent(input,chain,chain_offset,length,blob,blob_offset,commit_number) VALUES ('input',1,?1,256,?2,0,1)")
            .unwrap();
        for n in 1u64..32768 {
            insert
                .execute(params![(n * 256) as i64, hash.0.as_slice()])
                .unwrap();
        }
        drop(insert);
        tx.commit().unwrap();
    }
    let chain = w.load(32768 * 256);
    let mut reader = chain.reader(Arc::clone(&w.store));
    let mut all = vec![0; 32768 * 256 - 1];
    reader.read_exact(&mut all).unwrap();
    assert_eq!(&all[256 * 100..256 * 101], &bytes[..256]);
    // The chain reads the archive itself, read-only: no database of its own,
    // and nothing in the temporary one.
    let guard = chain.extents.as_ref().unwrap().connection();
    let handle = &guard.as_ref().expect("open while the chain is read").conn;
    let databases: Vec<(String, String)> = handle
        .prepare("PRAGMA database_list")
        .unwrap()
        .query_map([], |r| Ok((r.get(1)?, r.get(2)?)))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    let inputs = w._dir.path().join("inputs.db").canonicalize().unwrap();
    assert_eq!(
        databases,
        vec![
            ("main".to_owned(), String::new()),
            ("inputs".to_owned(), inputs.display().to_string())
        ]
    );
    assert!(handle.is_readonly("inputs").unwrap());
    let temporary: i64 = handle
        .query_row("PRAGMA temp.page_count", [], |r| r.get(0))
        .unwrap();
    assert_eq!(temporary, 0);
    drop(guard);
    let mut last = Vec::new();
    reader.read_to_end(&mut last).unwrap();
    assert_eq!(last.len(), 1);
    assert!(chain.extents.as_ref().unwrap().connection().is_none());
    // Each of the 32,768 selections has the descriptor already. The
    // standalone hash reader did no extra catalog queries.
    assert!(!w.store.catalog_open());
}

/// The result of a truncating checkpoint on the fixture's archive: whether a
/// reader kept it from completing.
fn checkpoint_blocked(w: &Fixture) -> bool {
    w.conn.busy_timeout(std::time::Duration::ZERO).unwrap();
    let (busy, log): (i64, i64) = w
        .conn
        .query_row("PRAGMA inputs.wal_checkpoint(TRUNCATE)", [], |r| {
            Ok((r.get(0)?, r.get(1)?))
        })
        .unwrap();
    busy != 0 || log != 0
}

#[test]
fn loaded_chains_waiting_to_be_read_let_a_truncating_checkpoint_complete() {
    let w = Fixture::new(3 * 64);
    for n in 0..64u64 {
        w.add(n * 3, 3, 0, format!("{n:03}").as_bytes());
    }
    // As a pass's queued plans: every chain loaded, none read yet.
    let queued: Vec<_> = (1..=64).map(|n| w.load(n * 3)).collect();
    w.conn
        .execute("UPDATE inputs.revision SET kind='rewritten'", [])
        .unwrap();
    assert!(!checkpoint_blocked(&w));
    assert_eq!(queued[9].read_range(&w.store, 27, 30).unwrap(), b"009");
}

#[test]
fn a_released_chain_lets_a_checkpoint_complete_and_reads_on() {
    let w = Fixture::new(6);
    w.add(0, 3, 0, b"abc");
    w.add(3, 3, 0, b"def");
    let chain = w.load(6);
    let mut reader = chain.reader(Arc::clone(&w.store));
    let mut first = [0; 2];
    reader.read_exact(&mut first).unwrap();
    w.conn
        .execute("UPDATE inputs.revision SET kind='rewritten'", [])
        .unwrap();
    assert!(
        checkpoint_blocked(&w),
        "a chain being read holds its snapshot"
    );
    reader.release();
    assert!(!checkpoint_blocked(&w));
    let mut rest = Vec::new();
    reader.read_to_end(&mut rest).unwrap();
    assert_eq!([&first[..], &rest].concat(), b"abcdef");
}

#[test]
fn reverse_windows_share_a_snapshot_only_until_the_scan_ends() {
    let w = Fixture::new(6);
    w.add(0, 3, 0, b"abc");
    w.add(3, 3, 0, b"def");
    let chain = w.load(6);
    {
        let scan = chain.ranges(&w.store);
        assert_eq!(scan.read(4, 6).unwrap(), b"ef");
        w.conn
            .execute("DELETE FROM extent WHERE chain_offset=0", [])
            .unwrap();
        assert_eq!(scan.read(0, 4).unwrap(), b"abcd");
    }
    assert!(!checkpoint_blocked(&w));
    assert!(chain.read_range(&w.store, 4, 6).is_err());
}

#[test]
fn a_sparse_seek_keeps_long_extents_exact_boundaries_and_distant_overlaps() {
    const K: u64 = 262_144;
    let w = Fixture::new(2 * K + 5);
    let bytes = vec![b'x'; K as usize + 2];
    let load = |start, end| StoredChain::load_on(&w.conn, &w.catalog(), "input", 1, start..end);
    w.add(0, K + 2, 0, &bytes);
    w.add(K + 2, K, 0, &bytes);
    w.add(2 * K + 2, 3, 0, b"end");
    let verify = || {
        for start in [0, K, K + 1, K + 2, 2 * K + 1, 2 * K + 2] {
            let chain = load(start, start + 1).unwrap();
            let expected = if start == 2 * K + 2 { b'e' } else { b'x' };
            assert_eq!(
                chain.read_range(&w.store, start, start + 1).unwrap(),
                [expected]
            );
        }
    };
    verify();
    w.conn
        .execute_batch(
            &include_str!("../../schema/long_extent.sql")
                .replace("INDEX extent_long_end", "INDEX inputs.extent_long_end"),
        )
        .unwrap();
    verify();
    // The distant first extent now covers the tail. Looking at just
    // the predecessor or trusting an observed maximum would miss it.
    w.conn
        .execute(
            "UPDATE inputs.extent SET length=?1 WHERE chain_offset=0",
            [2 * K + 5],
        )
        .unwrap();
    assert!(load(2 * K + 3, 2 * K + 5).is_err());
    w.conn
        .execute_batch("DROP INDEX inputs.extent_long_end")
        .unwrap();
    assert!(load(2 * K + 3, 2 * K + 5).is_err());
}

#[test]
fn a_suffix_cannot_hide_an_overlap_behind_its_predecessor() {
    let w = Fixture::new(9);
    w.add(0, 8, 0, b"abcdefgh");
    w.add(3, 3, 0, b"def");
    w.add(6, 3, 0, b"ghi");
    assert!(StoredChain::load_on(&w.conn, &w.catalog(), "input", 1, 7..9).is_err());
}

#[test]
fn releasing_a_fragmented_reader_discards_its_prefetched_extents() {
    let bytes: Vec<_> = (0..1024u32).flat_map(u32::to_le_bytes).collect();
    let w = Fixture::new(bytes.len() as u64);
    for (page, group) in bytes.chunks(128 * 4).enumerate() {
        w.add_group(group.chunks(4).enumerate().map(|(n, part)| {
            let offset = (page * 128 + n) as u64 * 4;
            (offset, 4, 0, part)
        }));
    }
    let chain = w.load(bytes.len() as u64);
    let mut reader = chain.reader(Arc::clone(&w.store));
    let mut first = [0; 4];
    reader.read_exact(&mut first).unwrap();
    assert_eq!(first, bytes[..4]);

    // Change a later extent on disk while the reader is on its old snapshot.
    // The reader must still see its old bytes even when it refills its batch.
    let at = 512 * 4;
    let ahead = at + 4;
    w.conn
        .execute(
            "UPDATE extent SET blob=?1 WHERE chain_offset IN (?2,?3)",
            params![
                BlobHash::of(&bytes[..4]).0.as_slice(),
                at as i64,
                ahead as i64
            ],
        )
        .unwrap();
    let mut through = vec![0; ahead - 4];
    reader.read_exact(&mut through).unwrap();
    assert_eq!(through, bytes[4..ahead]);
    assert!(checkpoint_blocked(&w));

    reader.release();
    assert!(!checkpoint_blocked(&w));
    let error = reader.read_exact(&mut first).unwrap_err();
    assert!(matches!(
        error.get_ref().and_then(|e| e.downcast_ref::<StoreError>()),
        Some(StoreError::Internal(message)) if message == "stored extents changed since the chain was loaded"
    ));
    assert_eq!(
        w.load(bytes.len() as u64)
            .read_range(&w.store, ahead as u64, ahead as u64 + 4)
            .unwrap(),
        bytes[..4]
    );
}
