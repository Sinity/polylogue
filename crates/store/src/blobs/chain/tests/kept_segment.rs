//! A segment kept as bytes by the shared crate, catalogued and read as this
//! archive does: existing archives hold such segments, so a change to how they
//! are written must not change how they are read.
use super::*;
use hashed_blobs::conformance::{self, Placed, Stored};

/// The segment with its first content and the edited one as the two chains of
/// an input.
fn archive() -> (Fixture, Placed) {
    let w = Fixture::new(0);
    let segment = crate::paths::segment_name(1);
    let placed = conformance::place(w._dir.path(), &segment).unwrap();
    let tx = w.conn.unchecked_transaction().unwrap();
    tx.execute(
        "UPDATE inputs.revision SET length=?1",
        [length(&placed.first) as i64],
    )
    .unwrap();
    tx.execute(
        "INSERT INTO inputs.revision(input,number,kind,chain,length,recorder,sequence,commit_number)
         VALUES ('input',2,'rewritten',2,?1,1,2,2)",
        [length(&placed.edited) as i64],
    )
    .unwrap();
    for (chain, stored) in [(1, &placed.first), (2, &placed.edited)] {
        let mut at = 0;
        for extent in &stored.extents {
            crate::blobs::insert_extent(&tx, extent).unwrap();
            tx.execute(
                "INSERT INTO inputs.extent(input,chain,chain_offset,length,blob,blob_offset,commit_number)
                 VALUES ('input',?1,?2,?3,?4,0,?1)",
                params![chain, at, extent.decoded_len as i64, extent.hash.0.as_slice()],
            )
            .unwrap();
            at += extent.decoded_len as i64;
        }
    }
    for stored in [&placed.empty, &placed.sealed] {
        crate::blobs::insert_extent(&tx, &stored.extents[0]).unwrap();
    }
    crate::blobs::record_committed_end(&tx, &segment, placed.end).unwrap();
    tx.commit().unwrap();
    (w, placed)
}

fn length(stored: &Stored) -> u64 {
    stored.bytes.len() as u64
}

fn read(w: &Fixture, chain: i64, stored: &Stored) -> Result<Vec<u8>> {
    let length = length(stored);
    StoredChain::load_on(&w.conn, &w.catalog(), "input", chain, 0..length)?
        .read_range(&w.store, 0, length)
}

#[test]
fn both_revisions_read_back_exactly() {
    let (w, placed) = archive();
    for (chain, stored) in [(1, &placed.first), (2, &placed.edited)] {
        assert_eq!(read(&w, chain, stored).unwrap(), stored.bytes);
        // Across the edge of the first chunk, and one byte at the end.
        let edge = stored.extents[0].decoded_len;
        let end = length(stored);
        let loaded = StoredChain::load_on(&w.conn, &w.catalog(), "input", chain, 0..end).unwrap();
        for (from, to) in [(edge - 1, edge + 1), (end - 1, end)] {
            assert_eq!(
                loaded.read_range(&w.store, from, to).unwrap(),
                stored.bytes[from as usize..to as usize]
            );
        }
    }
    let empty = &placed.empty.extents[0];
    let mut bytes = Vec::new();
    let mut reader = w.store.read_plain(&empty.hash, 0, || Ok(())).unwrap();
    reader.read_to_end(&mut bytes).unwrap();
    assert!(bytes.is_empty());
    assert!(w.store.scan().unwrap().is_empty());
}

/// This archive seals nothing, so a sealed blob is refused, not returned as
/// its stored bytes.
#[test]
fn a_sealed_blob_is_refused() {
    let (w, placed) = archive();
    let sealed = &placed.sealed.extents[0];
    assert!(matches!(
        w.store.read_plain(&sealed.hash, sealed.decoded_len, || Ok(())),
        Err(StoreError::BlobCorrupt(hash)) if hash == BlobHash(sealed.hash.0)
    ));
}

/// Damage in the edited revision's own chunk is reported for that chunk, and
/// the first revision still reads.
#[test]
fn a_changed_chunk_and_a_cut_frame_are_detected() {
    for damage in [Placed::change_chunk, Placed::cut_frame] {
        let (w, placed) = archive();
        damage(&placed).unwrap();
        read(&w, 2, &placed.edited).unwrap_err();
        let damaged: Vec<_> = w
            .store
            .scan()
            .unwrap()
            .into_iter()
            .map(|mismatch| mismatch.extent.hash)
            .collect();
        assert_eq!(damaged, [placed.edited.extents[1].hash]);
        assert_eq!(read(&w, 1, &placed.first).unwrap(), placed.first.bytes);
    }
}
