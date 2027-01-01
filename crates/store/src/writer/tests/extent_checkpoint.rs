use super::*;
use crate::fixture::changes::PreparedBatch;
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
    assert_eq!((first.revision, first.chain), (1, 1));
    let saved = |body: &[u8], revision, chain| {
        let mut rewrite = bytes(&w.archive, 0, body);
        rewrite.batch_mut().change = Change::Rewritten;
        store(&w, rewrite.with_expected_head(revision, chain, 3))
            .unwrap()
            .stored
    };
    let second = saved(b"xyz", 1, 1);
    assert_eq!((second.revision, second.chain), (2, 2));
    let restored = saved(b"abc", 2, 2);
    assert_eq!((restored.revision, restored.chain), (3, 1));

    let stale_first = bytes(&w.archive, 0, b"new").expect_missing();
    let stale_append = bytes(&w.archive, 3, b"suffix").with_expected_head(1, 1, 3);
    let mut stale_continuation = bytes(&w.archive, 3, b"tail").with_expected_head(1, 1, 3);
    stale_continuation.batch_mut().change = Change::Continued;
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
    assert_eq!((appended.revision, appended.chain), (4, 1));
    assert_eq!(stored_bytes(&w), b"abcdef");
}

#[test]
fn repeated_chunks_keep_order_and_empty_documents_have_a_frame() {
    let mut document = vec![b'x'; (2 << 20) + 17];
    document[1 << 20] = b'y';
    for data in [Vec::new(), document] {
        let w = test_archive();
        let mut request = batch("input", Route::Live, 0, vec![], &[]);
        request.parse.clear();
        request.length = data.len() as u64;
        let body = w.archive.prepare_chunked(data.as_slice()).unwrap();
        let stored = store(&w, PreparedBatch::of(request, body).expect_missing())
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
    // A step read before the last one was stored is planned again, even with
    // the same bytes; a genuine continuation remains valid.
    assert!(matches!(
        store(&w, bytes(&w.archive, 3, b"def")),
        Err(StoreError::SourceChanged(_))
    ));
    let mut continuation = bytes(&w.archive, 6, b"ghi");
    continuation.batch_mut().change = Change::Continued;
    store(&w, continuation).unwrap();
    let mut stale = bytes(&w.archive, 0, b"abcdefghijkl");
    stale.batch_mut().change = Change::Appended { from: 0 };
    assert!(matches!(
        store(&w, stale),
        Err(StoreError::SourceChanged(_))
    ));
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
    let input = batch("input", Route::Live, 0, vec![], &[]).input;
    let plan = reader
        .parse_checkpoint(&input, 1, 3, "synthetic=1")
        .unwrap();
    assert!(plan.current(&reader).unwrap());
    let cut = reader.read_position().unwrap().inputs as u64;
    let counts = reader.file_counts(&contracts).unwrap();
    assert_eq!(counts.counts.iter().map(|c| c.bytes).sum::<u64>(), 3);
    drop(reader);
    let mut continuation = bytes(&w.archive, 3, b"def");
    continuation.batch_mut().change = Change::Continued;
    continuation.batch_mut().observation = None;
    let continued = store(&w, continuation.with_expected_head(1, 1, 3))
        .unwrap()
        .stored;
    // Each stored part is an entry of its own.
    assert_eq!((first.revision, continued.revision), (1, 2));
    assert_eq!(first.chain, continued.chain);
    assert_eq!(stored_bytes(&w), b"abcdef");

    let reader = reads.reader().unwrap();
    let through = reader.read_position().unwrap().inputs as u64;
    assert!(through > cut);
    // The same observation, but the queued parser would read an obsolete
    // end of the chain.
    assert!(!plan.current(&reader).unwrap());
    let conn = rusqlite::Connection::open(w.archive.paths.inputs_db()).unwrap();
    let counts: (i64, i64) = conn
        .query_row(
            "SELECT (SELECT count(*) FROM revision), (SELECT count(*) FROM observation)",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    assert_eq!(counts, (2, 1));
    assert_eq!(
        reader.captured_inputs_between(cut, through).unwrap(),
        ["input"]
    );
    let counts = reader.file_counts(&contracts).unwrap();
    assert_eq!(counts.counts.iter().map(|c| c.bytes).sum::<u64>(), 6);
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
    let (selected, whole) = w.archive.open_latest_comparison("input").unwrap().unwrap();
    assert_eq!(selected, latest);
    let (_, released) = w.archive.open_latest_comparison("input").unwrap().unwrap();
    released.release();
    let expected = comparing.extents().unwrap();
    let (_, comparing) = w.archive.open_latest_chain("input").unwrap().unwrap();
    let parsing = w
        .archive
        .open_chain_range("input", latest.chain, 4..latest.length)
        .unwrap();
    let db = Connection::open(w.archive.paths.inputs_db()).unwrap();
    // Simulate a replaced mapping. Neither open read may splice in the
    // replacement, and neither can silently adopt it on a later lookup.
    db.execute("UPDATE extent SET blob=(SELECT blob FROM extent WHERE chain_offset=0) WHERE chain_offset=3", []).unwrap();
    // Only the immediate comparison can use the original descriptors.
    assert_eq!(whole.extents().unwrap(), expected);
    assert!(whole.extents().is_err());
    assert!(released.extents().is_err());
    assert_eq!(comparing.read_range(&blobs, 0, 6).unwrap(), b"abcdef");
    assert_eq!(parsing.read_range(&blobs, 4, 6).unwrap(), b"ef");
    assert!(comparing.extents().is_err());
    assert!(parsing.read_range(&blobs, 4, 6).is_err());
    assert!(parsing.covering_from(0).is_err());
    assert_eq!(stored_bytes(&w), b"abcabc");
}

/// Grow after every parse starts, before the writer sees its rows. Each
/// accepted prefix must leave just the next range for the next parser.
#[test]
fn an_in_flight_prefix_commits_while_the_same_file_grows() {
    let w = test_archive();
    let reads = ReadPool::open(&w.archive).unwrap();
    let grow = |from, inode| {
        let mut next = bytes(&w.archive, from, &[b'x'; 100]);
        next.batch_mut().observation.as_mut().unwrap().facts = Some(crate::FileFacts {
            device: 1,
            inode,
            size: from + 100,
            mtime_ns: 3,
            ctime_ns: 4,
        });
        store(&w, next).unwrap();
    };
    grow(0, 1);
    for n in 0..17 {
        let start = n * 100;
        let part = batch("input", Route::Live, start, vec![], &[]);
        let checkpoint = reads
            .reader()
            .unwrap()
            .parse_checkpoint(&part.input, 1, start + 100, "synthetic=1")
            .unwrap();
        assert_eq!(checkpoint.parsed_to(), start);
        // A new observation on the final append must still invalidate the plan.
        grow(start + 100, if n == 16 { 2 } else { 1 });
        let result = w
            .writer
            .enqueue_parse(part.parsed(checkpoint), vec![], Waits::Reader)
            .unwrap()
            .recv()
            .unwrap();
        if n == 16 {
            assert!(
                matches!(result, Err(StoreError::SourceChanged(_))),
                "{result:?}"
            );
        } else {
            assert_eq!(result.unwrap().parsed_to(), start + 100);
            assert!(w.writer.flush_rows().unwrap().errors.is_empty());
        }
    }
    assert_eq!(
        reads
            .reader()
            .unwrap()
            .chain_state("input", 1)
            .unwrap()
            .parsed_to(),
        1600
    );
}

#[test]
fn checking_a_parse_after_an_unrelated_append_does_not_walk_previous_revisions() {
    let measure = |length: u64| {
        let w = test_archive();
        store(&w, bytes(&w.archive, 0, b"x")).unwrap();
        // One chain of individual one-byte appends, already present at
        // the checkpoint. Reuse its first blob to isolate catalog work.
        let db = Connection::open(w.archive.paths.inputs_db()).unwrap();
        db.execute(
            "WITH RECURSIVE n(i) AS (SELECT 2 UNION ALL SELECT i+1 FROM n WHERE i<?1)
             INSERT INTO revision(input,number,kind,chain,length,recorder,sequence,commit_number)
             SELECT input,i,'appended',1,i,recorder,i,commit_number FROM n
             CROSS JOIN revision WHERE input='input' AND number=1",
            [length],
        )
        .unwrap();
        db.execute_batch(
            "INSERT INTO extent(input,chain,chain_offset,length,blob,blob_offset,commit_number)
             SELECT r.input,1,r.number-1,1,e.blob,0,r.commit_number FROM revision r
             JOIN extent e ON e.input=r.input AND e.chain=1 AND e.chain_offset=0
             WHERE r.input='input' AND r.number>1;
             UPDATE recorder SET sequence=(SELECT max(sequence) FROM revision) WHERE pk=1",
        )
        .unwrap();
        // A final real append makes the current length visible in the
        // followed index regardless of when the first byte was indexed.
        w.store_step(crate::fixture::writer::SourceStep {
            input: "input",
            format: "claude-code",
            change: Change::Appended { from: length },
            observation: batch("input", Route::Live, length, vec![], &[]).observation,
            bytes: b"x",
            length: length + 1,
        });
        let length = length + 1;
        let reads = ReadPool::open(&w.archive).unwrap();
        let part = batch("input", Route::Live, 0, vec![], &[]);
        let checkpoint = reads
            .reader()
            .unwrap()
            .parse_checkpoint(&part.input, 1, length, "synthetic=1")
            .unwrap();
        let reader = reads.reader().unwrap();
        let versions = [("claude-code".to_owned(), "synthetic=1".to_owned())];
        let (plans, planning) = crate::fixture::steps(reader.conn().unwrap(), |_| {
            reader.pending_chains_for(&["input"], &versions).unwrap()
        });
        assert_eq!(plans.len(), 1);
        assert!(plans[0].current && !plans[0].imported);
        assert_eq!(plans[0].stored, length);
        drop(reader);
        let mut other = bytes(&w.archive, 0, b"y");
        other.batch_mut().input.id = "other".into();
        store(&w, other).unwrap();
        let reader = reads.reader().unwrap();
        let conn = reader.conn().unwrap();
        let ((), steps) = crate::fixture::steps(conn, |_| {
            assert!(checkpoint.current(&reader).unwrap());
            checkpoint.check_source(conn).unwrap();
        });
        drop(reader);
        // More than the bounded number of unrelated changes may precede
        // a real rewrite. The full check must still find it.
        let mut changes = Vec::new();
        for n in 0..40 {
            let mut item = bytes(&w.archive, 0, b"z");
            item.batch_mut().input.id = format!("other-{n}");
            changes.push(item);
        }
        let mut replacement = bytes(&w.archive, 0, b"replacement");
        replacement.batch_mut().change = Change::Rewritten;
        changes.push(replacement);
        w.writer.store_group(changes).unwrap();
        let reader = reads.reader().unwrap();
        assert!(!checkpoint.current(&reader).unwrap());
        assert!(matches!(
            checkpoint.check_source(reader.conn().unwrap()),
            Err(StoreError::SourceChanged(_))
        ));
        [planning, steps]
    };
    let short = measure(32);
    let long = measure(16_384);
    eprintln!("planning and validating checkpoints: {short:?} vs {long:?} VM steps");
    for (small, big) in short.into_iter().zip(long) {
        assert!(big < small * 2, "{small} vs {big}");
    }
}
