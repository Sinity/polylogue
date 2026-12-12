//! Capture diagnostics follow changes to their stored evidence, not every
//! parse cursor. Real hook parses provide the unchanged-evidence workload.
use super::*;
use crate::fixture::writer::{SourceStep, WriterArchive, step};
use crate::{Batch, Change, InputKey, ParsePart};
use polylogue_model::{Output, RecordCounts, Route};
use std::sync::atomic::{AtomicUsize, Ordering};

type Counts = (u64, Vec<(String, u64)>, Vec<CaptureFault>);

fn counts(reader: &Reader<'_>) -> Counts {
    let counts = reader.read_capture_counts().unwrap();
    (counts.fields, counts.top, counts.faults)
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
        &polylogue_sources::hook_spool::HookSpool::default(),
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

fn measured<T>(reader: &Reader<'_>, read: impl FnOnce(&Reader<'_>) -> T) -> (T, usize) {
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
    let value = read(reader);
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
    assert_eq!(counts(&current), replacement);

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
    let (initial, mut work) = measured(&pool.reader().unwrap(), counts);
    assert_eq!(initial.0, unrelated_fields as u64);
    assert_eq!(
        initial.1,
        (0..20)
            .map(|n| (format!("field:seed.field-{n:06}"), 1))
            .collect::<Vec<_>>()
    );
    for (number, session) in [Some("synthetic-hooks"), None].into_iter().enumerate() {
        hook_record(&fixture, number + 1, session);
        let (after, steps) = measured(&pool.reader().unwrap(), counts);
        assert_eq!(after, initial);
        work = work.max(steps);
    }
    append(&fixture, "changed-evidence", 0, fields(&[("new.field", 7)]));
    let (changed, steps) = measured(&pool.reader().unwrap(), counts);
    assert_eq!(changed.0, unrelated_fields as u64 + 1);
    assert_eq!(changed.1[0], ("field:new.field".into(), 7));
    assert_eq!(changed.1[1..], initial.1[..19]);
    work.max(steps)
}

#[test]
fn capture_counts_after_hooks_and_changes_do_not_scan_unrelated_evidence() {
    let small = hook_work(32);
    let large = hook_work(4096);
    assert!(
        large <= small + 100,
        "diagnostic VM steps: 32 fields={small}, 4096 fields={large}"
    );
}

#[test]
fn capture_counts_rank_shared_items_after_a_change_and_reopen() {
    let mut fixture = WriterArchive::new();
    let (chain, length) = append(&fixture, "first", 0, fields(&[("shared", 1)]));
    fixture.writer.stop();
    {
        // Many chains state the same items. Keep the writer's actual
        // append, replacement and status reads on either side of the seed.
        let index = Connection::open(fixture.archive.paths().index_db()).unwrap();
        index.execute_batch(
            "WITH RECURSIVE chains(n) AS (VALUES(2) UNION ALL SELECT n+1 FROM chains WHERE n<4097),
                items(i) AS (VALUES(0) UNION ALL SELECT i+1 FROM items WHERE i<23)
             INSERT INTO parse_unused(input_pk,chain,origin,item,count)
             SELECT pk, n, origin, CASE i
                WHEN 0 THEN 'field:shared' WHEN 1 THEN 'skipped:ignored'
                WHEN 2 THEN 'unreadable:hook: z' WHEN 3 THEN 'unreadable:hook: a'
                ELSE printf('field:extra%02d',i) END, 1
             FROM input_key,chains,items WHERE id='first';",
        ).unwrap();
    }
    fixture.restart();
    let pool = fixture.reads().unwrap();
    let pinned = pool.reader().unwrap();
    let before = counts(&pinned);
    assert_eq!(before.1[0], ("field:shared".into(), 4097));
    replace(&fixture, "first", chain, length, fields(&[("extra23", 3)]));
    let reader = pool.reader().unwrap();
    let (after, steps) = measured(&reader, counts);
    let (baseline, scan_steps) = measured(&reader, |r| {
        r.query(
            "SELECT item, sum(count) AS n FROM parse_unused
             WHERE item GLOB 'field:*' OR item GLOB 'unreadable:*' OR item GLOB 'fault:*'
             GROUP BY item HAVING sum(count) > 0 ORDER BY n DESC, item",
            &[],
        )
        .unwrap()
    });
    assert_eq!(
        reader
            .query(
                "SELECT item, count AS n FROM capture_total ORDER BY n DESC, item",
                &[]
            )
            .unwrap(),
        baseline
    );
    eprintln!("98,305 evidence rows: {steps} diagnostic VM steps, full aggregate {scan_steps}");
    assert!(steps < 500, "diagnostic VM steps: {steps}");
    assert_eq!(after.0, 21);
    assert_eq!(after.1[0], ("field:extra23".into(), 4099));
    assert_eq!(
        after.1[1..],
        (4..23)
            .map(|n| (format!("field:extra{n:02}"), 4096))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        after.2,
        vec![CaptureFault {
            category: CaptureFaultCategory::UnreadableRecord,
            kind: "hook".into(),
            count: 8192,
            most_common_reason: "a".into(),
        }]
    );
    let status = reader.status(&[]).unwrap();
    assert_eq!(
        (status.unused_fields, status.unused, status.capture_faults),
        after
    );
    assert_eq!(counts(&pinned), before);
    drop(reader);
    drop(pinned);
    drop(pool);
    fixture.restart();
    assert_eq!(counts(&fixture.reads().unwrap().reader().unwrap()), after);
}

#[test]
fn capture_counts_rollback_keeps_evidence_and_totals_together() {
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
            "CREATE TRIGGER reject_total AFTER UPDATE ON capture_total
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

    assert_eq!(
        fixture.rows("SELECT count FROM parse_unused")[0]["count"],
        2
    );
    control.execute_batch("DROP TRIGGER reject_total").unwrap();
    commit(&fixture, addition);
    assert_eq!(
        counts(&pool.reader().unwrap()),
        (1, vec![("field:hook.extra".into(), 5)], vec![])
    );
}

#[test]
fn capture_counts_remove_only_the_last_positive_contribution() {
    let mut fixture = WriterArchive::new();
    let (chain, length) = append(&fixture, "first", 0, fields(&[("shared", 2)]));
    let (_, from) = append(&fixture, "second", 0, fields(&[("shared", 0)]));
    let (_, from) = append(&fixture, "second", from, fields(&[("shared", 0)]));
    let pool = fixture.reads().unwrap();
    let shared = |n| (1, vec![("field:shared".into(), n)], vec![]);
    assert_eq!(counts(&pool.reader().unwrap()), shared(2));
    assert_eq!(
        fixture.rows("SELECT count(*) AS n FROM parse_unused")[0]["n"],
        2
    );
    append(&fixture, "second", from, fields(&[("shared", 3)]));
    assert_eq!(counts(&pool.reader().unwrap()), shared(5));
    replace(&fixture, "first", chain, length, RecordCounts::default());
    assert_eq!(counts(&pool.reader().unwrap()), shared(3));
    fixture.writer.stop();
    let index = Connection::open(fixture.archive.paths().index_db()).unwrap();
    let check = |sql, expected| {
        assert_eq!(index.execute(sql, []).unwrap(), 1);
        assert_eq!(counts(&pool.reader().unwrap()), expected);
    };
    let empty = || (0, vec![], vec![]);
    check("UPDATE parse_unused SET count=0", empty());
    check(
        "UPDATE parse_unused SET item='skipped:ignored', count=4",
        empty(),
    );
    check("UPDATE parse_unused SET item='field:shared'", shared(4));
    check("UPDATE parse_unused SET count=1", shared(1));
    check("DELETE FROM parse_unused", empty());
}

fn skipped(n: u64) -> RecordCounts {
    RecordCounts {
        records: n,
        skipped: BTreeMap::from([("Stop: event names no session".into(), n)]),
        ..Default::default()
    }
}

#[test]
fn capture_counts_ignore_skips_but_preserve_chain_evidence() {
    let fixture = WriterArchive::new();
    let pool = fixture.reads().unwrap();
    let (chain, length) = append(&fixture, "skip-counter", 0, skipped(1));
    let check = |expected: u64| {
        let reader = pool.reader().unwrap();
        assert_eq!(counts(&reader), (0, vec![], vec![]));
        let stored = reader.chain_state("skip-counter", chain).unwrap().counts();
        let evidence = reader
            .import_record_outcomes("skip-counter", chain, stored)
            .unwrap();
        assert_eq!(
            evidence.skipped_reasons["Stop: event names no session"],
            expected
        );
    };
    check(1);
    let (_, length) = append(&fixture, "skip-counter", length, skipped(2));
    check(3);
    replace(&fixture, "skip-counter", chain, length, skipped(4));
    check(4);
    replace(
        &fixture,
        "skip-counter",
        chain,
        length,
        RecordCounts::default(),
    );
    assert_eq!(counts(&pool.reader().unwrap()), (0, vec![], vec![]));
    assert_eq!(
        fixture.rows(
            "SELECT count(*) AS n FROM parse_unused WHERE input_pk=
            (SELECT pk FROM input_key WHERE id='skip-counter')"
        )[0]["n"],
        0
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
    let check = |expected: &Counts| assert_eq!(&counts(&pool.reader().unwrap()), expected);

    // Storing a reportable zero row remains a change to the stored evidence.
    // Replacing it with only skipped rows must also retract that evidence.
    replace(
        &fixture,
        "changing-evidence",
        chain,
        length,
        fields(&[("zero", 0)]),
    );
    check(&empty);
    replace(&fixture, "changing-evidence", chain, length, skipped(2));
    check(&empty);

    let unreadable = |n| RecordCounts {
        records: n,
        unreadable: BTreeMap::from([("hook: invalid JSON".into(), n)]),
        ..Default::default()
    };
    for (addition, total) in [(2, 2), (3, 5)] {
        (_, length) = append(&fixture, "changing-evidence", length, unreadable(addition));
        check(&(
            0,
            vec![],
            vec![CaptureFault {
                category: CaptureFaultCategory::UnreadableRecord,
                kind: "hook".into(),
                count: total,
                most_common_reason: "invalid JSON".into(),
            }],
        ));
    }
    replace(&fixture, "changing-evidence", chain, length, skipped(1));
    check(&empty);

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
                attributes: Default::default(),
            }],
            ..Default::default()
        };
        (_, length) = append_output(&fixture, "changing-evidence", length, output, fields(&[]));
        check(&(
            0,
            vec![],
            vec![CaptureFault {
                category: CaptureFaultCategory::FieldFault,
                kind: "attachment".into(),
                count: total as u64,
                most_common_reason: "invalid inline base64".into(),
            }],
        ));
    }
    replace(&fixture, "changing-evidence", chain, length, skipped(1));
    check(&empty);
    replace(
        &fixture,
        "changing-evidence",
        chain,
        length,
        RecordCounts::default(),
    );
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
    replace(
        &fixture,
        "opaque-evidence",
        chain,
        length,
        RecordCounts::default(),
    );
    assert_eq!(counts(&pool.reader().unwrap()), expected);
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
    replace(
        &fixture,
        "flagged-field",
        chain,
        length,
        RecordCounts::default(),
    );
    assert_eq!(counts(&pool.reader().unwrap()), expected);
}
