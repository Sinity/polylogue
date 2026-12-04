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
    append_output(fixture, input, from, Output::default(), counts)
}

fn append_output(
    fixture: &WriterArchive,
    input: &str,
    from: u64,
    output: Output,
    counts: RecordCounts,
) -> (i64, u64) {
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
            ParsePart::new(output, counts, from..length, true),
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

/// The actual hook parser keeps the payload whole. Without a session,
/// it records a skipped outcome instead of emitting an event.
fn hook(fixture: &WriterArchive, number: usize) {
    hook_record(fixture, number, Some("synthetic-hooks"));
}

fn hook_record(fixture: &WriterArchive, number: usize, session: Option<&str>) {
    let input = format!("hook-{number}");
    let mut record = serde_json::json!({
        "event_id": format!("e{number}"),
        "event": "Stop",
        "provider": "codex",
        "at_ns": (1_790_531_444_000_000_000_u64 + number as u64).to_string(),
        "payload": {"reason": "finished"},
    });
    if let Some(session) = session {
        record["session_id"] = serde_json::json!(session);
    }
    let mut bytes = serde_json::to_vec(&record).unwrap();
    bytes.push(b'\n');
    let parsed = polylogue_sources::parse::run(
        &polylogue_sources::hook_spool::HookSpool,
        &mut polylogue_sources::lines::NoState::default(),
        &bytes,
        0,
    )
    .unwrap();
    assert_eq!(parsed.output.events.len(), usize::from(session.is_some()));
    assert!(parsed.counts.unread_fields.is_empty());
    assert!(parsed.counts.unreadable.is_empty());
    assert_eq!(
        parsed.counts.skipped,
        session.map_or_else(
            || BTreeMap::from([("Stop: event names no session".into(), 1)]),
            |_| BTreeMap::new(),
        )
    );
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

fn capture_position(fixture: &WriterArchive) -> i64 {
    fixture.rows(
        "SELECT coalesce((SELECT CAST(value AS INTEGER) FROM meta
         WHERE key='capture_counts_position'), 0) AS n",
    )[0]["n"]
        .as_i64()
        .unwrap()
}

fn skipped(n: u64) -> RecordCounts {
    RecordCounts {
        records: n,
        skipped: BTreeMap::from([("Stop: event names no session".into(), n)]),
        ..Default::default()
    }
}

fn skipped_work(unrelated_fields: usize) -> usize {
    let fixture = WriterArchive::new();
    let mut evidence = fields(&[]);
    evidence.unread_fields = (0..unrelated_fields)
        .map(|n| (format!("seed.field-{n:06}"), 1))
        .collect();
    append(&fixture, "unrelated-evidence", 0, evidence);
    let pool = fixture.reads().unwrap();
    let (initial, cold_vm) = measured(&pool.reader().unwrap());
    let position = capture_position(&fixture);
    let mut unchanged_vm = Vec::new();
    let mut unchanged = || {
        assert_eq!(capture_position(&fixture), position);
        let (after, work) = measured(&pool.reader().unwrap());
        assert_eq!(after, initial);
        assert!(work < 200, "skipped-only diagnostics rescanned: {work}");
        unchanged_vm.push(work);
    };
    for number in 1..=3 {
        hook_record(&fixture, number, None);
        unchanged();
    }
    let (chain, length) = append(&fixture, "skip-counter", 0, skipped(1));
    unchanged();
    let (_, length) = append(&fixture, "skip-counter", length, skipped(2));
    unchanged();
    assert_eq!(
        fixture.rows(
            "SELECT count FROM parse_unused WHERE input_pk=
            (SELECT pk FROM input_key WHERE id='skip-counter')"
        )[0]["count"],
        3
    );
    replace(&fixture, "skip-counter", chain, length, skipped(4));
    unchanged();
    assert_eq!(
        fixture.rows(
            "SELECT count FROM parse_unused WHERE input_pk=
            (SELECT pk FROM input_key WHERE id='skip-counter')"
        )[0]["count"],
        4
    );
    replace(
        &fixture,
        "skip-counter",
        chain,
        length,
        RecordCounts::default(),
    );
    unchanged();
    assert_eq!(
        fixture.rows(
            "SELECT count(*) AS n FROM parse_unused WHERE input_pk=
            (SELECT pk FROM input_key WHERE id='skip-counter')"
        )[0]["n"],
        0
    );
    // A new pool executes the full aggregate, independently of the warmed
    // cache whose generation remained unchanged through these writes.
    let oracle = fixture.reads().unwrap();
    assert_eq!(counts(&oracle.reader().unwrap()), initial);
    let hot = *unchanged_vm.iter().max().unwrap();
    assert!(cold_vm > hot * 10, "cold={cold_vm}, skipped={hot}");
    eprintln!(
        "capture_counts_skipped_work {}",
        serde_json::json!({
            "unrelated_fields": unrelated_fields,
            "cold_vm_steps": cold_vm,
            "skipped_insert_update_replace_delete_vm_steps": unchanged_vm,
            "normalized_blake3": blake3::hash(&serde_json::to_vec(&initial).unwrap())
                .to_hex().to_string(),
        })
    );
    hot
}

#[test]
fn capture_counts_after_skipped_hooks_do_not_scan_unrelated_evidence() {
    let small = skipped_work(32);
    let large = skipped_work(4096);
    assert!(
        large <= small + 100,
        "skipped-only diagnostics: 32 fields={small}, 4096 fields={large}"
    );
}

#[test]
fn capture_counts_follow_reportable_zero_unreadable_and_fault_replacements() {
    use crate::fixture::writer::message;
    use polylogue_model::{Attachment, AttachmentFailure, Block, IdKind, MessageRow, Role};

    let fixture = WriterArchive::new();
    let (chain, mut length) = append(&fixture, "changing-evidence", 0, skipped(1));
    let pool = fixture.reads().unwrap();
    let empty = (0, vec![], vec![]);
    assert_eq!(counts(&pool.reader().unwrap()), empty);
    let mut position = capture_position(&fixture);
    let changed = |before: &mut i64, expected: &Counts| {
        let after = capture_position(&fixture);
        assert!(
            after > *before,
            "reportable evidence did not advance its generation"
        );
        *before = after;
        assert_eq!(&counts(&pool.reader().unwrap()), expected);
        let oracle = fixture.reads().unwrap();
        assert_eq!(&counts(&oracle.reader().unwrap()), expected);
    };

    // Storing a reportable zero row remains a change to the stored evidence.
    // Replacing it with only skipped rows must also retract that evidence.
    replace(
        &fixture,
        "changing-evidence",
        chain,
        length,
        fields(&[("zero", 0)]),
    );
    changed(&mut position, &empty);
    replace(&fixture, "changing-evidence", chain, length, skipped(2));
    changed(&mut position, &empty);

    let unreadable = |n| RecordCounts {
        records: n,
        unreadable: BTreeMap::from([("hook: invalid JSON".into(), n)]),
        ..Default::default()
    };
    for (addition, total) in [(2, 2), (3, 5)] {
        (_, length) = append(&fixture, "changing-evidence", length, unreadable(addition));
        changed(
            &mut position,
            &(
                0,
                vec![],
                vec![CaptureFault {
                    category: CaptureFaultCategory::UnreadableRecord,
                    kind: "hook".into(),
                    count: total,
                    most_common_reason: "invalid JSON".into(),
                }],
            ),
        );
    }
    replace(&fixture, "changing-evidence", chain, length, skipped(1));
    changed(&mut position, &empty);

    for total in 1..=2 {
        let output = Output {
            messages: vec![MessageRow {
                offset: length,
                end: length + 7,
                id_kind: IdKind::Native,
                page_text: false,
                response: None,
                message: message(
                    &format!("fault-{total}"),
                    "capture-faults",
                    Role::User,
                    total,
                    vec![Block::Image(Attachment {
                        failure: Some(AttachmentFailure::InvalidBase64),
                        ..Default::default()
                    })],
                ),
            }],
            ..Default::default()
        };
        (_, length) = append_output(&fixture, "changing-evidence", length, output, fields(&[]));
        changed(
            &mut position,
            &(
                0,
                vec![],
                vec![CaptureFault {
                    category: CaptureFaultCategory::FieldFault,
                    kind: "attachment".into(),
                    count: total as u64,
                    most_common_reason: "invalid inline base64".into(),
                }],
            ),
        );
    }
    replace(&fixture, "changing-evidence", chain, length, skipped(1));
    changed(&mut position, &empty);
    replace(
        &fixture,
        "changing-evidence",
        chain,
        length,
        RecordCounts::default(),
    );
    assert_eq!(capture_position(&fixture), position);
    assert_eq!(counts(&pool.reader().unwrap()), empty);
}

#[test]
fn capture_counts_classify_retractions_by_item_instead_of_counted_only() {
    let mut fixture = WriterArchive::new();
    append(&fixture, "kept-evidence", 0, fields(&[("kept", 9)]));
    let (chain, length) = append(&fixture, "opaque-evidence", 0, skipped(1));
    fixture.writer.stop();
    {
        let index = Connection::open(fixture.archive.paths().index_db()).unwrap();
        index
            .execute(
                "DELETE FROM parse_unused WHERE input_pk=
             (SELECT pk FROM input_key WHERE id='opaque-evidence')",
                [],
            )
            .unwrap();
        // Future or unrecognized item kinds need not use skipped's current
        // counted_only value. None of these prefixes feeds capture counts.
        for item in [
            "skipped:future",
            "future:opaque",
            "Field:case",
            "fieldish:near",
        ] {
            index
                .execute(
                    "INSERT INTO parse_unused(input_pk, chain, origin, item, count, counted_only)
                 SELECT pk, ?1, origin, ?2, 1, 0 FROM input_key WHERE id='opaque-evidence'",
                    rusqlite::params![chain, item],
                )
                .unwrap();
        }
    }
    fixture.restart();
    let pool = fixture.reads().unwrap();
    let expected = (1, vec![("field:kept".into(), 9)], vec![]);
    assert_eq!(counts(&pool.reader().unwrap()), expected);
    let position = capture_position(&fixture);
    replace(
        &fixture,
        "opaque-evidence",
        chain,
        length,
        RecordCounts::default(),
    );
    assert_eq!(capture_position(&fixture), position);
    let (after, work) = measured(&pool.reader().unwrap());
    assert_eq!(after, expected);
    assert!(work < 200, "excluded kinds invalidated diagnostics: {work}");
    assert_eq!(
        fixture.rows(
            "SELECT count(*) AS n FROM parse_unused WHERE input_pk=
            (SELECT pk FROM input_key WHERE id='opaque-evidence')"
        )[0]["n"],
        0
    );

    let (chain, length) = append(&fixture, "flagged-field", 0, fields(&[("flagged", 7)]));
    fixture.writer.stop();
    {
        let index = Connection::open(fixture.archive.paths().index_db()).unwrap();
        index
            .execute(
                "UPDATE parse_unused SET counted_only=1 WHERE input_pk=
             (SELECT pk FROM input_key WHERE id='flagged-field')",
                [],
            )
            .unwrap();
    }
    fixture.restart();
    let pool = fixture.reads().unwrap();
    assert_eq!(
        counts(&pool.reader().unwrap()),
        (
            2,
            vec![("field:kept".into(), 9), ("field:flagged".into(), 7)],
            vec![]
        )
    );
    let position = capture_position(&fixture);
    replace(
        &fixture,
        "flagged-field",
        chain,
        length,
        RecordCounts::default(),
    );
    assert!(capture_position(&fixture) > position);
    assert_eq!(counts(&pool.reader().unwrap()), expected);
}

#[test]
fn changed_diagnostics_read_the_distinct_items_across_chains() {
    let fixture = WriterArchive::new();
    append(&fixture, "logs", 0, fields(&[("envelope.extra", 1)]));
    let conn = Connection::open(fixture.archive.paths().index_db()).unwrap();
    conn.execute_batch(
        "WITH RECURSIVE n(x) AS (VALUES(100) UNION ALL SELECT x+1 FROM n WHERE x<1099)
         INSERT INTO parse_unused(input_pk, chain, origin, item, count)
         SELECT k.pk, n.x, 'synthetic', 'field:envelope.extra', 3
           FROM input_key k CROSS JOIN n WHERE k.id='logs'",
    )
    .unwrap();
    drop(conn);
    let pool = fixture.reads().unwrap();
    let before = pool.reader().unwrap();
    assert_eq!(counts(&before).1, [("field:envelope.extra".into(), 3001)]);
    append(&fixture, "other", 0, fields(&[("event.extra", 2)]));
    let (after, steps) = measured(&pool.reader().unwrap());
    assert_eq!(
        after.1,
        [
            ("field:envelope.extra".into(), 3001),
            ("field:event.extra".into(), 2)
        ]
    );
    assert!(steps < 400, "refreshed diagnostics used {steps} steps");
    assert_eq!(counts(&before).1, [("field:envelope.extra".into(), 3001)]);
}
