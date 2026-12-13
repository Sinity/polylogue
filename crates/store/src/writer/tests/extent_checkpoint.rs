use super::*;
use crate::staging::PreparedBatch;
use std::io::Read;
use std::sync::Arc;

fn bytes(archive: &Archive, from: u64, body: &[u8]) -> PreparedBatch {
    let file = archive.prepare_bytes(body).unwrap();
    let mut batch = batch("input", Route::Live, from, vec![], &[]);
    batch.parse.clear();
    batch.length = from + body.len() as u64;
    PreparedBatch::new(batch, vec![file])
}
fn store(w: &TestArchive, bytes: PreparedBatch) -> Result<Committed> {
    w.writer.store_group(vec![bytes]).unwrap().pop().unwrap()
}

#[test]
fn stale_head_cannot_extend_a_restored_chain_at_the_same_length() {
    let w = test_archive();
    let first = store(&w, bytes(&w.archive, 0, b"abc").expect_missing())
        .unwrap()
        .stored;
    assert_eq!((first.revision, first.chain), (Some(1), 1));
    let saved = |body: &[u8], revision, chain| {
        let mut rewrite = bytes(&w.archive, 0, body);
        rewrite.batch_mut().change = Change::Rewritten;
        store(&w, rewrite.with_expected_head(revision, chain, 3))
            .unwrap()
            .stored
    };
    let second = saved(b"xyz", 1, 1);
    assert_eq!((second.revision, second.chain), (Some(2), 2));
    let restored = saved(b"abc", 2, 2);
    assert_eq!((restored.revision, restored.chain), (Some(3), 1));

    let stale_first = bytes(&w.archive, 0, b"new").expect_missing();
    let stale_append = bytes(&w.archive, 3, b"suffix").with_expected_head(1, 1, 3);
    let mut stale_continuation = bytes(&w.archive, 3, b"tail").with_expected_head(1, 1, 3);
    stale_continuation.batch_mut().continues = true;
    stale_continuation.batch_mut().observation = None;
    for stale in [stale_first, stale_append, stale_continuation] {
        assert!(matches!(
            store(&w, stale),
            Err(StoreError::SourceChanged(_))
        ));
    }
    assert_eq!(stored_bytes(&w), b"abc");
    let fresh = bytes(&w.archive, 3, b"def").with_expected_head(3, 1, 3);
    let appended = store(&w, fresh).unwrap().stored;
    assert_eq!((appended.revision, appended.chain), (Some(4), 1));
    assert_eq!(stored_bytes(&w), b"abcdef");
}

#[test]
fn repeated_chunks_keep_order_and_empty_documents_have_a_frame() {
    use crate::source_read::{RawRange, ReadRoute, SourceRead, SourceSelector};
    let mut document = vec![b'x'; (2 << 20) + 17];
    document[1 << 20] = b'y';
    for data in [Vec::new(), document] {
        let w = test_archive();
        let mut request = batch("input", Route::Live, 0, vec![], &[]);
        request.parse.clear();
        request.length = data.len() as u64;
        request.capture_read = Some(SourceRead {
            version: SourceRead::VERSION,
            route: ReadRoute::NativeCapture,
            source: SourceSelector {
                origin: "claude-code".into(),
                machine: "m".into(),
                path_bytes: b"/p/input".to_vec(),
            },
            range: RawRange {
                start: 0,
                end: request.length,
            },
            hash: polylogue_model::BlobHash::of(&data),
            observed_at: polylogue_model::Timestamp::from_unix_ms(1).unwrap(),
            file_state: None,
            raw_total: None,
            chunks: Vec::new(),
        });
        let body = w.archive.prepare_chunked(data.as_slice()).unwrap();
        let stored = store(&w, body.place(request).expect_missing())
            .unwrap()
            .stored;
        assert_eq!(stored_bytes(&w), data);
        if data.is_empty() {
            let blobs = w.archive.blobs().unwrap();
            let mut empty = blobs.read(&hashed_blobs::Hash::of(b"")).unwrap();
            assert_eq!(empty.read(&mut [0; 1]).unwrap(), 0);
        } else {
            assert!(stored.bytes_written < data.len() as u64);
            let conn = crate::archive::open_read(&w.archive.paths.inputs_db()).unwrap();
            let (parts, unique): (u64, u64) = conn
                .query_row(
                    "SELECT count(*), count(DISTINCT blob) FROM extent",
                    [],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .unwrap();
            assert!(parts > unique);
            assert_eq!(
                w.writer.flush_rows().unwrap().archive_write.blobs_prepared,
                unique
            );
        }
    }
}

#[test]
fn extent_writer_refuses_stale_append_without_replacing_prefix() {
    let w = test_archive();
    store(&w, bytes(&w.archive, 0, b"abc")).unwrap();
    store(&w, bytes(&w.archive, 3, b"def")).unwrap();
    // An identical committed retry and a genuine continuation remain valid.
    store(&w, bytes(&w.archive, 3, b"def")).unwrap();
    let mut continuation = bytes(&w.archive, 6, b"ghi");
    continuation.batch_mut().continues = true;
    store(&w, continuation).unwrap();
    let mut stale = bytes(&w.archive, 0, b"abcdefghijkl");
    stale.batch_mut().change = Change::Appended { from: 0 };
    match store(&w, stale) {
        Err(StoreError::Invalid(reason)) => {
            assert_eq!(reason, "an append must start at the stored length");
        }
        other => panic!("expected the stale-append refusal, got {other:?}"),
    }
    assert_eq!(stored_bytes(&w), b"abcdefghi");
}

#[test]
fn a_continued_read_keeps_the_earlier_cut() {
    let w = test_archive();
    let reads = ReadPool::open(&w.archive).unwrap();
    let first = store(&w, bytes(&w.archive, 0, b"abc")).unwrap().stored;
    let contracts = [crate::ParserContract::Expected {
        origin: "claude-code".into(),
        version: "synthetic=1".into(),
    }];
    let reader = reads.reader().unwrap();
    let cut = reader.read_position().unwrap().inputs as u64;
    let census = reader.chain_census_at_position(&contracts).unwrap();
    assert_eq!(census.bytes.values().sum::<u64>(), 3);
    drop(reader);
    let mut continuation = bytes(&w.archive, 3, b"def");
    continuation.batch_mut().continues = true;
    continuation.batch_mut().observation = None;
    let continued = store(&w, continuation.with_expected_head(1, 1, 3))
        .unwrap()
        .stored;
    assert_eq!(first.revision, Some(1));
    assert_eq!(first.revision, continued.revision);
    assert_eq!(first.chain, continued.chain);
    assert_eq!(stored_bytes(&w), b"abcdef");

    let reader = reads.reader().unwrap();
    let through = reader.read_position().unwrap().inputs as u64;
    assert!(through > cut);
    let conn = rusqlite::Connection::open(w.archive.paths.inputs_db()).unwrap();
    let counts: (i64, i64) = conn
        .query_row(
            "SELECT (SELECT count(*) FROM revision), (SELECT count(*) FROM observation)",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    assert_eq!(counts, (1, 1));
    assert_eq!(
        reader.captured_inputs_between(cut, through).unwrap(),
        ["input"]
    );
    let census = reader.chain_census_at_position(&contracts).unwrap();
    assert_eq!(census.bytes.values().sum::<u64>(), 6);
    let conn = reader.conn().unwrap();
    let commit =
        |length| crate::source::committed_through(conn, "input", first.chain, length).unwrap();
    assert_eq!(commit(3), Some(cut));
    assert_eq!(commit(6), Some(through));
}

/// The input's latest revision read back from its stored extents.
fn stored_bytes(w: &TestArchive) -> Vec<u8> {
    let reads = ReadPool::open(&w.archive).unwrap();
    let reader = reads.reader().unwrap();
    let progress = reader.latest_chain("input").unwrap().unwrap();
    let chain = reader
        .stored_chain("input", progress.chain, progress.stored)
        .unwrap();
    let mut actual = Vec::new();
    chain
        .reader(Arc::new(w.archive.blobs().unwrap()))
        .read_to_end(&mut actual)
        .unwrap();
    actual
}

fn assert_refused(result: Result<Committed>, expected: &str) {
    match result {
        Err(StoreError::Invalid(reason)) => assert_eq!(reason, expected),
        other => panic!("expected the refusal {expected:?}, got {other:?}"),
    }
}

/// A step with no bytes of its own at `length`.
fn without_bytes(from: u64, length: u64) -> PreparedBatch {
    let mut batch = batch("input", Route::Live, from, vec![], &[]);
    batch.parse.clear();
    batch.length = length;
    PreparedBatch::new(batch, Vec::new())
}

#[test]
fn a_step_shorter_than_its_stored_chain_is_refused() {
    let w = test_archive();
    store(&w, bytes(&w.archive, 0, b"abc")).unwrap();
    store(&w, bytes(&w.archive, 3, b"def")).unwrap();
    let mut continuing = without_bytes(6, 4);
    continuing.batch_mut().continues = true;
    assert_refused(
        store(&w, continuing),
        "a step cannot make its revision chain shorter",
    );
    assert_refused(
        store(&w, without_bytes(6, 4)),
        "a step cannot make its revision chain shorter",
    );
    assert_eq!(stored_bytes(&w), b"abcdef");
}

#[test]
fn a_step_cannot_place_bytes_over_a_stored_extent() {
    let w = test_archive();
    store(&w, bytes(&w.archive, 0, b"abc")).unwrap();
    store(&w, bytes(&w.archive, 3, b"def")).unwrap();
    store(&w, bytes(&w.archive, 6, b"ghi")).unwrap();
    // Unchanged bytes are named in `blobs`; new bytes at a stored place
    // would replace the extent that is there.
    let mut over = bytes(&w.archive, 3, b"xyzw");
    over.batch_mut().change = Change::Unchanged;
    over.batch_mut().length = 3;
    assert_refused(store(&w, over), "an unchanged step adds no bytes");
    assert_eq!(stored_bytes(&w), b"abcdefghi");
}

/// A step that does not start at the committed parse's position is a
/// stale step from its sender, not a fault of the bytes: the writer keeps
/// the stored bytes and refuses the rows with the refusal's own cause, so
/// the chain is planned again instead of failing until its bytes change
/// (docs/archive.md, parse state).
#[test]
fn a_stale_step_is_refused_for_its_own_cause_not_the_bytes() {
    use polylogue_model::{Cause, HasCause as _};
    let w = test_archive();
    let step = |range: std::ops::Range<u64>| {
        let mut step = ParsePart::new(Output::default(), counts(0), range, false);
        step.parse_version = "synthetic=1".into();
        step
    };
    let mut first = bytes(&w.archive, 0, b"abc");
    first.batch_mut().parse = vec![step(0..3)];
    store(&w, first).unwrap();
    let mut stale = bytes(&w.archive, 3, b"def");
    stale.batch_mut().parse = vec![step(1..4)];
    match store(&w, stale) {
        Err(error @ StoreError::StalePart { .. }) => {
            assert_eq!(
                error.to_string(),
                "the part of input chain 1 starts at byte 1 under synthetic=1, where its stored parse ends at 3 under synthetic=1"
            );
            assert_eq!(error.cause(), Cause::Transient, "{error}");
            assert!(!error.cause().recurs());
        }
        other => panic!("expected the stale step's refusal, got {other:?}"),
    }
}

#[test]
fn an_immediate_suffix_read_uses_the_checked_snapshot_and_rechecks_after_release() {
    let w = test_archive();
    store(&w, bytes(&w.archive, 0, b"abc")).unwrap();
    store(&w, bytes(&w.archive, 3, b"def")).unwrap();
    let blobs = w.archive.blobs().unwrap();
    let (latest, comparing) = w.archive.open_latest_chain("input").unwrap().unwrap();
    let parsing = w
        .archive
        .open_chain("input", latest.chain, latest.stored)
        .unwrap();
    let db = Connection::open(w.archive.paths.inputs_db()).unwrap();
    // Simulate a replaced mapping. Neither open read may splice in the
    // replacement, and neither can silently adopt it on a later lookup.
    db.execute("UPDATE extent SET blob=(SELECT blob FROM extent WHERE chain_offset=0) WHERE chain_offset=3", []).unwrap();
    assert_eq!(comparing.read_range(&blobs, 0, 6).unwrap(), b"abcdef");
    assert_eq!(parsing.read_range(&blobs, 4, 6).unwrap(), b"ef");
    assert!(comparing.extents().is_err());
    assert!(parsing.read_range(&blobs, 4, 6).is_err());
    assert_eq!(stored_bytes(&w), b"abcabc");
}
