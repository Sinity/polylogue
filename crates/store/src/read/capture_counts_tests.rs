//! Capture diagnostics follow changes to their stored evidence, not every
//! parse cursor. Real hook parses provide the unchanged-evidence workload.
use super::*;
use crate::fixture::writer::{SourceStep, WriterArchive, step};
use crate::{Batch, Change, InputKey, ParsePart};
use polylogue_model::{Output, RecordCounts, Route};
use std::sync::atomic::{AtomicUsize, Ordering};

type Counts = (u64, Vec<(String, u64)>, Vec<CaptureFault>);

fn counts(reader: &Reader<'_>) -> Counts {
    let counts = reader.capture_counts_at_position().unwrap();
    (counts.fields, counts.top.clone(), counts.faults.clone())
}

fn fields(items: &[(&str, u64)]) -> RecordCounts {
    RecordCounts {
        records: 1,
        used: BTreeMap::from([("record".into(), 1)]),
        unread_fields: items
            .iter()
            .map(|(name, count)| ((*name).into(), *count))
            .collect(),
        ..Default::default()
    }
}

fn batch(input: &str, format: &str, chain: i64, length: u64, mut part: ParsePart) -> Batch {
    let mut batch = step(
        input,
        format,
        "/home/op/source",
        Output::default(),
        0,
        length - 1,
    );
    batch.change = Change::Reparse { chain };
    batch.observation = None;
    part.parse_version = "synthetic=1".into();
    batch.parse = vec![part];
    batch
}

fn commit(fixture: &WriterArchive, batch: Batch) {
    fixture.writer.send(batch).unwrap();
    let report = fixture.writer.flush_rows().unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
}

fn append(fixture: &WriterArchive, input: &str, from: u64, counts: RecordCounts) -> (i64, u64) {
    let bytes = b"record\n";
    let length = from + bytes.len() as u64;
    let stored = fixture.store_step(SourceStep {
        input,
        format: "synthetic",
        change: if from == 0 {
            Change::First
        } else {
            Change::Appended { from }
        },
        observation: None,
        bytes,
        length,
    });
    commit(
        fixture,
        batch(
            input,
            "synthetic",
            stored.chain,
            length,
            ParsePart::new(Output::default(), counts, from..length, true),
        ),
    );
    (stored.chain, length)
}

fn replace(fixture: &WriterArchive, input: &str, chain: i64, length: u64, counts: RecordCounts) {
    let mut part = ParsePart::new(Output::default(), counts, 0..length, true);
    part.parse_version = "synthetic=1".into();
    let mut replacement = crate::writer::Replacement::new().unwrap();
    replacement.push(&mut part).unwrap();
    fixture
        .writer
        .replace_chain(
            InputKey {
                id: input.into(),
                format: "synthetic".into(),
                route: Route::Live,
            },
            chain,
            length,
            replacement,
        )
        .unwrap();
}

/// The actual hook parser emits an event and a used record, while keeping
/// the payload whole instead of reporting its leaves as unused fields.
fn hook(fixture: &WriterArchive, number: usize) {
    let input = format!("hook-{number}");
    let bytes = format!(
        "{{\"event_id\":\"e{number}\",\"event_type\":\"Stop\",\"provider\":\"codex\",\
         \"session_id\":\"synthetic-hooks\",\"observed_at_ms\":{number},\
         \"payload\":{{\"reason\":\"finished\"}}}}\n"
    )
    .into_bytes();
    let parsed = polylogue_sources::parse::run(
        &polylogue_sources::hook_spool::HookSpool::default(),
        &mut polylogue_sources::lines::NoState::default(),
        &bytes,
        0,
    )
    .unwrap();
    assert_eq!(parsed.output.events.len(), 1);
    assert!(parsed.counts.unread_fields.is_empty());
    assert!(parsed.counts.unreadable.is_empty());
    assert!(parsed.counts.skipped.is_empty());
    let length = bytes.len() as u64;
    let stored = fixture.store_step(SourceStep {
        input: &input,
        format: "hook-spool",
        change: Change::First,
        observation: None,
        bytes: &bytes,
        length,
    });
    commit(
        fixture,
        batch(
            &input,
            "hook-spool",
            stored.chain,
            length,
            ParsePart::new(parsed.output, parsed.counts, 0..length, true),
        ),
    );
}

fn measured(reader: &Reader<'_>) -> (Counts, usize) {
    let steps = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&steps);
    reader
        .conn()
        .unwrap()
        .progress_handler(
            1,
            Some(move || {
                observed.fetch_add(1, Ordering::Relaxed);
                false
            }),
        )
        .unwrap();
    let value = counts(reader);
    reader
        .conn()
        .unwrap()
        .progress_handler(0, None::<fn() -> bool>)
        .unwrap();
    (value, steps.load(Ordering::Relaxed))
}

#[test]
fn capture_counts_follow_append_replacement_and_empty_parse() {
    let fixture = WriterArchive::new();
    let (chain, length) = append(&fixture, "evidence", 0, fields(&[("hook.extra", 2)]));
    let pool = fixture.reads().unwrap();
    let pinned = pool.reader().unwrap();
    let initial = counts(&pinned);
    assert_eq!(initial, (1, vec![("field:hook.extra".into(), 2)], vec![]));

    let more = RecordCounts {
        records: 3,
        unreadable: BTreeMap::from([
            ("hook: invalid JSON".into(), 2),
            ("hook: invalid timestamp".into(), 1),
        ]),
        unread_fields: BTreeMap::from([("hook.extra".into(), 3), ("hook.new".into(), 1)]),
        ..Default::default()
    };
    let (_, length) = append(&fixture, "evidence", length, more);
    let latest = pool.reader().unwrap();
    assert_eq!(
        counts(&latest),
        (
            2,
            vec![("field:hook.extra".into(), 5), ("field:hook.new".into(), 1)],
            vec![CaptureFault {
                category: CaptureFaultCategory::UnreadableRecord,
                kind: "hook".into(),
                count: 3,
                most_common_reason: "invalid JSON".into(),
            }],
        )
    );
    assert_eq!(counts(&pinned), initial);

    replace(
        &fixture,
        "evidence",
        chain,
        length,
        fields(&[("replacement.only", 9)]),
    );
    let current = pool.reader().unwrap();
    let replacement = (1, vec![("field:replacement.only".into(), 9)], vec![]);
    assert_eq!(counts(&current), replacement);
    assert_eq!(counts(&pinned), initial);
    // Reading the older snapshot must not replace the already warm newer
    // one; it still answers the old evidence exactly.
    let (again, work) = measured(&current);
    assert_eq!(again, replacement);
    assert!(
        work < 200,
        "a pinned older read displaced current diagnostics: {work}"
    );

    replace(&fixture, "evidence", chain, length, RecordCounts::default());
    assert_eq!(counts(&pool.reader().unwrap()), (0, vec![], vec![]));
}

fn hook_work(unrelated_fields: usize) -> usize {
    let fixture = WriterArchive::new();
    let mut evidence = fields(&[]);
    evidence.unread_fields = (0..unrelated_fields)
        .map(|n| (format!("seed.field-{n:06}"), 1))
        .collect();
    append(&fixture, "unrelated-evidence", 0, evidence);
    let pool = fixture.reads().unwrap();
    let (initial, cold_vm) = measured(&pool.reader().unwrap());
    assert_eq!(initial.0, unrelated_fields as u64);

    let mut hook_vm = Vec::new();
    for number in 1..=3 {
        hook(&fixture, number);
        let (after, work) = measured(&pool.reader().unwrap());
        assert_eq!(after, initial);
        hook_vm.push(work);
    }
    append(&fixture, "changed-evidence", 0, fields(&[("new.field", 7)]));
    let (changed, changed_vm) = measured(&pool.reader().unwrap());
    assert_eq!(changed.0, unrelated_fields as u64 + 1);
    assert_eq!(changed.1[0], ("field:new.field".into(), 7));
    // A fresh pool has no diagnostics cache: its full aggregate is the
    // exact reference for the cache advanced by the writer's notifications.
    let oracle_pool = fixture.reads().unwrap();
    assert_eq!(changed, counts(&oracle_pool.reader().unwrap()));
    let normalized = serde_json::to_vec(&changed).unwrap();
    eprintln!(
        "capture_counts_work {}",
        serde_json::json!({
            "unrelated_fields": unrelated_fields,
            "cold_vm_steps": cold_vm,
            "hook_commit_vm_steps": hook_vm,
            "changed_evidence_vm_steps": changed_vm,
            "normalized_blake3": blake3::hash(&normalized).to_hex().to_string(),
        })
    );
    let hot = *hook_vm.iter().max().unwrap();
    assert!(cold_vm > hot * 10, "cold={cold_vm}, unchanged hook={hot}");
    assert!(
        changed_vm > hot * 10,
        "changed={changed_vm}, unchanged hook={hot}"
    );
    hot
}

#[test]
fn capture_counts_after_hook_commits_do_not_scan_unrelated_evidence() {
    let small = hook_work(32);
    let large = hook_work(4096);
    assert!(
        large <= small + 100,
        "unchanged diagnostics after real hook parse: 32 fields={small}, 4096 fields={large}"
    );
}

#[test]
fn capture_counts_read_existing_evidence_without_a_marker_and_after_index_reset() {
    let mut fixture = WriterArchive::new();
    append(
        &fixture,
        "existing-evidence",
        0,
        fields(&[("kept.extra", 2)]),
    );
    fixture.writer.stop();
    {
        let index = Connection::open(fixture.archive.paths().index_db()).unwrap();
        // An existing archive has the evidence, but no marker from this build.
        index
            .execute("DELETE FROM meta WHERE key=?1", [CAPTURE_COUNTS_POSITION])
            .unwrap();
    }
    fixture.restart();
    let pool = fixture.reads().unwrap();
    let expected = (1, vec![("field:kept.extra".into(), 2)], vec![]);
    assert_eq!(counts(&pool.reader().unwrap()), expected);
    hook(&fixture, 1);
    assert_eq!(counts(&pool.reader().unwrap()), expected);

    fixture.writer.stop();
    {
        // A newly empty index can have the same numeric position. Its
        // distinct instance/scope must force a fresh read.
        let index = Connection::open(fixture.archive.paths().index_db()).unwrap();
        index.execute("DELETE FROM parse_unused", []).unwrap();
    }
    fixture.archive.advance_index_instance_for_test().unwrap();
    assert_eq!(counts(&pool.reader().unwrap()), (0, vec![], vec![]));
}

#[test]
fn capture_counts_rollback_keeps_evidence_and_cache_together() {
    let fixture = WriterArchive::new();
    let (chain, from) = append(
        &fixture,
        "rollback-evidence",
        0,
        fields(&[("hook.extra", 2)]),
    );
    let pool = fixture.reads().unwrap();
    let initial = counts(&pool.reader().unwrap());
    let control = Connection::open(fixture.archive.paths().index_db()).unwrap();
    control
        .execute_batch(
            "CREATE TRIGGER reject_capture_position BEFORE INSERT ON meta
         WHEN new.key='capture_counts_position'
         BEGIN SELECT RAISE(ABORT, 'synthetic capture-count rejection'); END;",
        )
        .unwrap();
    let bytes = b"record\n";
    let length = from + bytes.len() as u64;
    fixture.store_step(SourceStep {
        input: "rollback-evidence",
        format: "synthetic",
        change: Change::Appended { from },
        observation: None,
        bytes,
        length,
    });
    let addition = batch(
        "rollback-evidence",
        "synthetic",
        chain,
        length,
        ParsePart::new(
            Output::default(),
            fields(&[("hook.extra", 3)]),
            from..length,
            true,
        ),
    );
    fixture.writer.send(addition.clone()).unwrap();
    let report = fixture.writer.flush_rows().unwrap();
    assert!(
        !report.errors.is_empty(),
        "the injected transaction failure was not observed"
    );
    assert_eq!(counts(&pool.reader().unwrap()), initial);

    control
        .execute_batch("DROP TRIGGER reject_capture_position")
        .unwrap();
    commit(&fixture, addition);
    assert_eq!(
        counts(&pool.reader().unwrap()),
        (1, vec![("field:hook.extra".into(), 5)], vec![])
    );
}

#[test]
fn capture_counts_keep_zero_row_semantics_without_recounting_zero_additions() {
    let fixture = WriterArchive::new();
    let mut evidence = fields(&[]);
    evidence.unread_fields = (0..128)
        .map(|n| (format!("seed.field-{n:06}"), 1))
        .collect();
    append(&fixture, "unrelated-evidence", 0, evidence);
    let pool = fixture.reads().unwrap();
    let initial = counts(&pool.reader().unwrap());
    let (_, from) = append(&fixture, "zero-evidence", 0, fields(&[("hook.zero", 0)]));
    let (after, inserted_work) = measured(&pool.reader().unwrap());
    assert_eq!(after, initial);
    assert!(
        inserted_work > 200,
        "a newly stored zero row did not invalidate diagnostics"
    );
    let rows = fixture.rows("SELECT count(*) AS n FROM parse_unused WHERE item='field:hook.zero'");
    assert_eq!(rows[0]["n"], 1);
    let (_, from) = append(&fixture, "zero-evidence", from, fields(&[("hook.zero", 0)]));
    let (after, work) = measured(&pool.reader().unwrap());
    assert_eq!(after, initial);
    assert!(
        work < 200,
        "a zero addition invalidated diagnostics: {work}"
    );
    append(&fixture, "zero-evidence", from, fields(&[("hook.zero", 2)]));
    let after = counts(&pool.reader().unwrap());
    assert_eq!(after.0, 129);
    assert_eq!(after.1[0], ("field:hook.zero".into(), 2));
}
