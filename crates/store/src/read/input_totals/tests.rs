use super::*;
use crate::fixture::writer::{WriterArchive, step};
use crate::staging::{PreparedBatch, StoredInput};
use crate::{Change, ReadPool, StoreError};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

fn store(archive: &WriterArchive, input: &str, from: u64, bytes: &[u8]) -> StoredInput {
    let mut batch = step(
        input,
        "hook-spool",
        &format!("/p/{input}"),
        Default::default(),
        from,
        bytes.len() as u64 - 1,
    );
    batch.parse.clear();
    archive
        .writer
        .store_bytes(archive.archive.prepare_bytes(bytes).unwrap(), batch)
        .unwrap()
}

fn totals(reader: &Reader<'_>) -> (u64, u64, u64) {
    let status = reader.status(&[]).unwrap();
    (status.inputs, status.revisions, status.stored_bytes)
}

#[test]
fn stored_input_totals_follow_captures_without_changing_pinned_reads() {
    let archive = WriterArchive::new();
    let pool = archive.reads().unwrap();
    assert_eq!(totals(&pool.reader().unwrap()), (0, 0, 0));

    let first = store(&archive, "one", 0, b"first\n");
    let old = pool.reader().unwrap();
    assert_eq!(totals(&old), (1, 1, 6));

    store(&archive, "one", first.length, b"second\n");
    assert_eq!(totals(&pool.reader().unwrap()), (1, 2, 13));
    // A second input can name bytes the archive already stores.
    store(&archive, "two", 0, b"second\n");
    assert_eq!(totals(&pool.reader().unwrap()), (2, 3, 13));
    assert_eq!(totals(&old), (1, 1, 6));
    assert_eq!(totals(&pool.reader().unwrap()), (2, 3, 13));
}

#[test]
fn stored_input_totals_include_blobs_committed_without_a_capture() {
    let archive = WriterArchive::new();
    let pool = archive.reads().unwrap();
    let old = pool.reader().unwrap();
    assert_eq!(totals(&old), (0, 0, 0));
    let before = old.read_position().unwrap();

    let put = || {
        archive
            .writer
            .bytes()
            .put(
                archive
                    .archive
                    .prepare_bytes(&b"uncited bytes\n"[..])
                    .unwrap(),
            )
            .unwrap()
    };
    put();
    let new = pool.reader().unwrap();
    // The byte store can commit independently of the capture writer.
    assert_eq!(new.read_position().unwrap().inputs, before.inputs);
    assert_eq!(totals(&new), (0, 0, 14));
    assert_eq!(totals(&old), (0, 0, 0));
    drop(new);
    put();
    assert_eq!(totals(&pool.reader().unwrap()), (0, 0, 14));
}

/// Stores distinct fixed-size blobs together; the archive size grows without
/// introducing any session rows or changing the per-input parse below.
fn population(archive: &WriterArchive, inputs: usize) -> Vec<StoredInput> {
    let mut group = Vec::with_capacity(inputs);
    for n in 0..inputs {
        let input = format!("hook-{n}");
        let bytes = format!("hook {n:08}\n");
        let (blob, file) = archive.archive.prepare_blob(bytes.as_bytes()).unwrap();
        let mut batch = step(
            &input,
            "hook-spool",
            &format!("/p/{input}"),
            Default::default(),
            0,
            bytes.len() as u64 - 1,
        );
        batch.parse.clear();
        batch.new_blob = Some(blob);
        group.push(PreparedBatch {
            batch,
            files: file.into_iter().collect(),
        });
    }
    archive
        .writer
        .store_group(group)
        .unwrap()
        .into_iter()
        .map(|stored| stored.unwrap().stored)
        .collect()
}

fn counted(reader: &Reader<'_>) -> (InputTotals, usize) {
    let conn = reader.conn().unwrap();
    let steps = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&steps);
    conn.progress_handler(
        1,
        Some(move || {
            counted.fetch_add(1, Ordering::Relaxed);
            false
        }),
    )
    .unwrap();
    let result = reader.input_totals().unwrap();
    conn.progress_handler(0, None::<fn() -> bool>).unwrap();
    (result, steps.load(Ordering::Relaxed))
}

#[test]
fn parsing_stored_hooks_does_not_recount_the_other_stored_inputs() {
    let exercise = |inputs: usize| {
        let archive = WriterArchive::new();
        let stored = population(&archive, inputs);
        let pool = ReadPool::open(&archive.archive).unwrap();
        let old = pool.reader().unwrap();
        assert_eq!(
            totals(&old),
            (inputs as u64, inputs as u64, inputs as u64 * 14)
        );
        let before = old.read_position().unwrap();

        let first = &stored[0];
        let mut parsed = step(
            &first.input,
            "hook-spool",
            "/p/hook-0",
            Default::default(),
            0,
            first.length - 1,
        );
        parsed.change = Change::Reparse { chain: first.chain };
        parsed.observation = None;
        archive.writer.send(parsed).unwrap();
        assert!(archive.writer.flush_rows().unwrap().errors.is_empty());

        let new = pool.reader().unwrap();
        let after = new.read_position().unwrap();
        assert_eq!(after.inputs, before.inputs);
        assert!(after.index > before.index);
        let (found, steps) = counted(&new);
        assert_eq!(
            found,
            InputTotals {
                inputs: inputs as u64,
                revisions: inputs as u64,
                stored_bytes: inputs as u64 * 14,
            }
        );
        steps
    };
    let small = exercise(12);
    let large = exercise(1_200);
    assert!(
        large <= small + 100,
        "SQLite steps after one stored hook was parsed: small {small}, large {large}"
    );
}

#[test]
fn stored_input_totals_are_read_again_after_an_index_replacement() {
    let archive = WriterArchive::new();
    let inputs = 1_200;
    population(&archive, inputs);
    let pool = archive.reads().unwrap();
    let old = pool.reader().unwrap();
    let (expected, cold) = counted(&old);
    let (again, warm) = counted(&old);
    assert_eq!(again, expected);
    assert!(cold > warm + inputs);

    archive.archive.advance_index_instance_for_test().unwrap();
    assert!(matches!(old.input_totals(), Err(StoreError::ScopeChanged)));
    drop(old);
    let new = pool.reader().unwrap();
    let (found, replaced) = counted(&new);
    assert_eq!(found, expected);
    assert!(replaced > warm + inputs);
    assert_eq!(counted(&new), (expected, warm));
}
