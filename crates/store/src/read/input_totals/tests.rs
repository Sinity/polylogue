use super::{InputTotals, Reader};
use crate::fixture::writer::{WriterArchive, step};
use crate::staging::{PreparedBatch, StoredInput};
use crate::{Change, ConnExt as _, ReadPool, Result, StoreError};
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
    let (totals, work) = measured(reader, || reader.input_totals());
    (totals, work.vm)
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

/// The pre-optimization whole-table totals, evaluated independently of the
/// shared cache and its append marks.
fn full_totals(reader: &Reader<'_>) -> Result<InputTotals> {
    let conn = reader.conn()?;
    Ok(InputTotals {
        inputs: conn.scalar("SELECT count(*) FROM inputs.input", [])?,
        revisions: conn.scalar("SELECT count(*) FROM inputs.revision", [])?,
        stored_bytes: conn.scalar("SELECT coalesce(sum(length), 0) FROM inputs.blob", [])?,
    })
}

#[derive(Clone, Copy, Debug)]
struct ReadWork {
    vm: usize,
    pages: u64,
}

fn measured(
    reader: &Reader<'_>,
    read: impl FnOnce() -> Result<InputTotals>,
) -> (InputTotals, ReadWork) {
    let conn = reader.conn().unwrap();
    reader.take_page_reads().unwrap();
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
    let result = read();
    conn.progress_handler(0, None::<fn() -> bool>).unwrap();
    let work = ReadWork {
        vm: steps.load(Ordering::Relaxed),
        pages: reader.take_page_reads().unwrap(),
    };
    (result.unwrap(), work)
}

/// A different pool gives the full-SQL oracle its own cold connection. The
/// measured delta reader has already run, and no source write occurs between
/// the two reads.
fn checked_delta(
    archive: &WriterArchive,
    reader: &Reader<'_>,
    history: usize,
    phase: &str,
    expected: InputTotals,
) -> (ReadWork, ReadWork) {
    let (actual, delta) = measured(reader, || reader.input_totals());
    let oracle_pool = ReadPool::open(&archive.archive).unwrap();
    let oracle = oracle_pool.reader().unwrap();
    let (full, scan) = measured(&oracle, || full_totals(&oracle));
    assert_eq!(actual, expected);
    assert_eq!(full, expected);
    println!(
        "input_total_work {}",
        serde_json::json!({
            "history_inputs": history,
            "phase": phase,
            "delta_vm": delta.vm,
            "delta_pages": delta.pages,
            "full_sql_vm": scan.vm,
            "full_sql_pages": scan.pages,
            "inputs": actual.inputs,
            "revisions": actual.revisions,
            "stored_bytes": actual.stored_bytes,
            "exact_full_sql_match": actual == full,
        })
    );
    (delta, scan)
}

#[test]
fn stored_input_total_deltas_touch_only_new_rows() {
    let exercise = |inputs: usize| {
        let archive = WriterArchive::new();
        let stored = population(&archive, inputs);
        let pool = ReadPool::open(&archive.archive).unwrap();
        // Keep every measured reader alive: a later reader must use another
        // SQLite page cache while sharing the pool's totals cache.
        let old = pool.reader().unwrap();
        let initial = InputTotals {
            inputs: inputs as u64,
            revisions: inputs as u64,
            stored_bytes: inputs as u64 * 14,
        };
        assert_eq!(old.input_totals().unwrap(), initial);
        let before = old.read_position().unwrap();
        let first = &stored[0];

        // A continuation extends an existing revision. Three further capture
        // commits are skipped by the totals reader, including a deduplicated
        // blob and a genuinely new revision of the original input.
        let body = b"continuation\n";
        let mut continuation = step(
            &first.input,
            "hook-spool",
            "/p/hook-0",
            Default::default(),
            first.length,
            body.len() as u64 - 1,
        );
        continuation.parse.clear();
        continuation.continues = true;
        continuation.observation = None;
        // The prepared-batch path accepts a continuation with no new
        // observation; store_bytes requires an observed private file.
        let (blob, file) = archive.archive.prepare_blob(&body[..]).unwrap();
        continuation.new_blob = Some(blob);
        let continued = archive
            .writer
            .store_group(vec![PreparedBatch {
                batch: continuation,
                files: file.into_iter().collect(),
            }])
            .unwrap()
            .pop()
            .unwrap()
            .unwrap()
            .stored;
        let appended = b"a later revision\n";
        store(&archive, &first.input, continued.length, appended);
        store(&archive, "deduplicated", 0, b"hook 00000001\n");
        let fresh = b"a new input\n";
        store(&archive, "fresh", 0, fresh);

        let new = pool.reader().unwrap();
        let expected = InputTotals {
            inputs: initial.inputs + 2,
            revisions: initial.revisions + 3,
            stored_bytes: initial.stored_bytes + (body.len() + appended.len() + fresh.len()) as u64,
        };
        let capture_work = checked_delta(&archive, &new, inputs, "captures", expected);
        let captured = new.read_position().unwrap();
        assert!(captured.inputs > before.inputs + 1);

        let independent = b"an independent blob\n";
        let put = || {
            archive
                .writer
                .bytes()
                .put(archive.archive.prepare_bytes(&independent[..]).unwrap())
                .unwrap()
        };
        put();
        let loose = pool.reader().unwrap();
        let expected = InputTotals {
            stored_bytes: expected.stored_bytes + independent.len() as u64,
            ..expected
        };
        let blob_work = checked_delta(&archive, &loose, inputs, "independent_blob", expected);
        assert_eq!(loose.read_position().unwrap().inputs, captured.inputs);

        // A repeated put stores no new bytes. Reading the old snapshot after
        // publication must neither return newer totals nor evict their cache.
        put();
        let same = pool.reader().unwrap();
        let (deduplicated, warm) = measured(&same, || same.input_totals());
        assert_eq!(deduplicated, expected);
        assert_eq!(old.input_totals().unwrap(), initial);
        let (retained, after_old) = measured(&loose, || loose.input_totals());
        assert_eq!(retained, expected);
        assert!(
            after_old.vm <= warm.vm + 8,
            "an older pinned reader displaced newer totals: warm {warm:?}, after {after_old:?}"
        );
        (capture_work, blob_work)
    };
    let small = exercise(32);
    let large = exercise(4_096);
    for (phase, small, large) in [
        ("captures", small.0, large.0),
        ("independent_blob", small.1, large.1),
    ] {
        assert!(
            large.0.vm <= small.0.vm + 100,
            "{phase} VM work grew with old rows: small {small:?}, large {large:?}"
        );
        assert!(
            large.0.pages <= small.0.pages + 24,
            "{phase} page reads grew with old rows: small {small:?}, large {large:?}"
        );
        assert!(
            large.1.pages > small.1.pages + 32 && large.1.pages > large.0.pages * 3,
            "{phase} fixture did not distinguish a full recount: small {small:?}, large {large:?}"
        );
    }
}

#[test]
fn stored_input_totals_follow_a_segment_rollover() {
    use crate::bytes::Bytes as _;

    let directory = tempfile::tempdir().unwrap();
    let (archive, _lock) = crate::Archive::open_or_create(directory.path()).unwrap();
    let first = b"the first segment\n";
    {
        let home = crate::bytes::Segments::start(&archive).unwrap();
        home.put(archive.prepare_bytes(&first[..]).unwrap())
            .unwrap();
    }
    // The byte-store rollover fixture uses a sparse segment at the real
    // target length, so this exercises rotation without writing gigabytes.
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

    let pool = ReadPool::open(&archive).unwrap();
    let old = pool.reader().unwrap();
    let initial = InputTotals {
        inputs: 0,
        revisions: 0,
        stored_bytes: first.len() as u64,
    };
    assert_eq!(old.input_totals().unwrap(), initial);
    let before = old.read_position().unwrap();
    let home = crate::bytes::Segments::start(&archive).unwrap();
    let second = b"the next segment\n";
    home.put(archive.prepare_bytes(&second[..]).unwrap())
        .unwrap();
    let new = pool.reader().unwrap();
    assert_eq!(
        new.conn()
            .unwrap()
            .scalar::<String>("SELECT max(name) FROM inputs.segment_file", [])
            .unwrap(),
        crate::paths::segment_name(2)
    );
    assert_eq!(new.read_position().unwrap().inputs, before.inputs);
    let expected = InputTotals {
        stored_bytes: initial.stored_bytes + second.len() as u64,
        ..initial
    };
    assert_eq!(new.input_totals().unwrap(), expected);
    assert_eq!(full_totals(&new).unwrap(), expected);
    assert_eq!(old.input_totals().unwrap(), initial);
    assert_eq!(new.input_totals().unwrap(), expected);
}

#[test]
fn stored_input_totals_discard_rowid_marks_after_maintenance() {
    let archive = WriterArchive::new();
    let inputs = 32;
    population(&archive, inputs);
    let conn = crate::archive::open_write(
        &archive.archive.paths.inputs_db(),
        crate::archive::cache::SETUP,
    )
    .unwrap();
    // A one-row hole leaves every logical row intact. After maintenance,
    // two new rows will exceed these old maxima; a max-regression guard alone
    // cannot notice that the first new row reused the old mark.
    conn.execute_batch(
        "UPDATE input SET rowid=rowid+1 WHERE rowid=(SELECT max(rowid) FROM input);
         UPDATE blob SET rowid=rowid+1 WHERE rowid=(SELECT max(rowid) FROM blob);",
    )
    .unwrap();
    let old_input: i64 = conn.scalar("SELECT max(rowid) FROM input", []).unwrap();
    let old_blob: i64 = conn.scalar("SELECT max(rowid) FROM blob", []).unwrap();
    let old_schema: i64 = conn
        .pragma_query_value(None, "schema_version", |row| row.get(0))
        .unwrap();
    let pool = ReadPool::open(&archive.archive).unwrap();
    let initial = InputTotals {
        inputs: inputs as u64,
        revisions: inputs as u64,
        stored_bytes: inputs as u64 * 14,
    };
    assert_eq!(pool.reader().unwrap().input_totals().unwrap(), initial);
    // This SQLite build's VACUUM transfer preserves rowids in indexed tables.
    // Compact the synthetic holes explicitly, then run real VACUUM to advance
    // the schema generation. This models rowid-renumbering maintenance without
    // changing any logical row or claiming VACUUM alone must renumber these.
    conn.execute_batch(
        "UPDATE input SET rowid=rowid-1 WHERE rowid=(SELECT max(rowid) FROM input);
         UPDATE blob SET rowid=rowid-1 WHERE rowid=(SELECT max(rowid) FROM blob);
         VACUUM;",
    )
    .unwrap();
    let new_schema: i64 = conn
        .pragma_query_value(None, "schema_version", |row| row.get(0))
        .unwrap();
    assert_ne!(new_schema, old_schema);
    assert!(
        conn.scalar::<i64>("SELECT max(rowid) FROM input", [])
            .unwrap()
            < old_input
    );
    assert!(
        conn.scalar::<i64>("SELECT max(rowid) FROM blob", [])
            .unwrap()
            < old_blob
    );

    // An exact-position read remains valid after VACUUM, but must not re-label
    // old rowid marks as belonging to the new schema version.
    let vacuumed = pool.reader().unwrap();
    assert_eq!(vacuumed.input_totals().unwrap(), initial);
    let one = b"first after vacuum\n";
    let two = b"second after vacuum\n";
    store(&archive, "after-vacuum-one", 0, one);
    store(&archive, "after-vacuum-two", 0, two);
    assert!(
        conn.scalar::<i64>("SELECT max(rowid) FROM input", [])
            .unwrap()
            > old_input
    );
    assert!(
        conn.scalar::<i64>("SELECT max(rowid) FROM blob", [])
            .unwrap()
            > old_blob
    );

    let new = pool.reader().unwrap();
    let expected = InputTotals {
        inputs: initial.inputs + 2,
        revisions: initial.revisions + 2,
        stored_bytes: initial.stored_bytes + (one.len() + two.len()) as u64,
    };
    assert_eq!(new.input_totals().unwrap(), expected);
    assert_eq!(full_totals(&new).unwrap(), expected);
    assert_eq!(vacuumed.input_totals().unwrap(), initial);
    assert_eq!(new.input_totals().unwrap(), expected);
}

#[test]
fn stored_input_total_overflow_does_not_publish_partial_counts() {
    let archive = WriterArchive::new();
    archive
        .writer
        .bytes()
        .put(archive.archive.prepare_bytes(&b"x"[..]).unwrap())
        .unwrap();
    // Only the synthetic catalog length is large. No blob body is allocated
    // or decoded: both readers are testing the same signed SQLite SUM bound.
    crate::archive::open_write(
        &archive.archive.paths.inputs_db(),
        crate::archive::cache::SETUP,
    )
    .unwrap()
    .execute("UPDATE blob SET length=?1", [i64::MAX - 1])
    .unwrap();
    let pool = ReadPool::open(&archive.archive).unwrap();
    let old = pool.reader().unwrap();
    let initial = InputTotals {
        inputs: 0,
        revisions: 0,
        stored_bytes: (i64::MAX - 1) as u64,
    };
    assert_eq!(old.input_totals().unwrap(), initial);
    assert_eq!(full_totals(&old).unwrap(), initial);

    // Input and revision counts advance before the byte SUM fails. None of
    // those partially computed totals may become a shared cache entry.
    store(&archive, "overflow", 0, b"abc");
    let new = pool.reader().unwrap();
    let failed = new.input_totals().unwrap_err();
    let full_failed = full_totals(&new).unwrap_err();
    assert!(failed.to_string().contains("integer overflow"));
    assert!(full_failed.to_string().contains("integer overflow"));
    assert_eq!(old.input_totals().unwrap(), initial);
    assert!(
        new.input_totals()
            .unwrap_err()
            .to_string()
            .contains("integer overflow")
    );
}
