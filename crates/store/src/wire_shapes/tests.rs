use super::*;
use polylogue_model::{Output, RecordCounts};
fn database() -> Connection {
    let conn = Connection::open_in_memory().unwrap();
    crate::schema::create_index(&conn).unwrap();
    conn.execute_batch("PRAGMA foreign_keys=ON; INSERT INTO input_key(pk,id,origin) VALUES(1,'first','fixture'),(2,'second','fixture'),(3,'third','other');").unwrap();
    conn
}
fn source(input_pk: i64, chain: i64, length: u64, occurrence: i64) -> Source<'static> {
    Source {
        input_pk,
        input: match input_pk {
            1 => "first",
            2 => "second",
            _ => "third",
        },
        format: if input_pk == 3 { "other" } else { "fixture" },
        chain,
        length,
        commit_sequence: occurrence,
        commit_id: Some("reading-occurrence"),
        observation: Some(match occurrence {
            1 => "observation-first",
            2 => "observation-second",
            _ => "observation-later",
        }),
        observed_at_ms: Some(1000 - occurrence),
    }
}

#[test]
fn occurrence_lookup_does_not_scan_earlier_positions() {
    use rusqlite::StatementStatus::VmStep;

    let conn = database();
    let from = source(1, 1, 100, 1);
    apply(&conn, from, &step("v1", 0..50, false, vec![root()])).unwrap();
    conn.execute_batch(
        "WITH RECURSIVE positions(n) AS (
            SELECT 2 UNION ALL SELECT n+1 FROM positions WHERE n<4096
         )
         INSERT INTO field_shape_occurrence
         SELECT 1,1,'v1',n,json_object('fixture_position',n) FROM positions;",
    )
    .unwrap();

    conn.prepare_cached(FIND_OCCURRENCE)
        .unwrap()
        .reset_status(VmStep);
    let occurrence = Occurrence::from(source(1, 1, 100, 2));
    assert_eq!(
        occurrence_number(&conn, from, "v1", &occurrence).unwrap(),
        4097
    );
    assert_eq!(
        occurrence_number(&conn, from, "v1", &occurrence).unwrap(),
        4097
    );
    let instructions = conn
        .prepare_cached(FIND_OCCURRENCE)
        .unwrap()
        .get_status(VmStep);
    assert!(
        instructions < 100,
        "two lookups took {instructions} SQLite instructions"
    );
}

fn shape(path: &str, kind: &str, expected: &[&str]) -> WireShape {
    WireShape {
        record_kind: "message".into(),
        path: path.into(),
        types: BTreeMap::from([(kind.into(), 1)]),
        expected: expected.iter().map(|s| (*s).into()).collect(),
        ..WireShape::default()
    }
}
fn step(
    version: &str,
    range: std::ops::Range<u64>,
    at_end: bool,
    shapes: Vec<WireShape>,
) -> ParsePart {
    let mut counts = RecordCounts {
        records: 1,
        used: BTreeMap::from([("message".into(), 1)]),
        ..RecordCounts::default()
    };
    for shape in shapes {
        counts.wire_shapes.insert(
            if let Some(table) = &shape.table {
                serde_json::to_string(&(&shape.record_kind, table, &shape.path)).unwrap()
            } else {
                serde_json::to_string(&(&shape.record_kind, &shape.path)).unwrap()
            },
            shape,
        );
    }
    let mut step = ParsePart::new(Output::default(), counts, range, at_end);
    step.parse_version = version.into();
    step
}
fn root() -> WireShape {
    shape("", "object", &["object"])
}
fn store(conn: &mut Connection, source: Source<'_>, step: &ParsePart) {
    let tx = conn.transaction().unwrap();
    apply(&tx, source, step).unwrap();
    tx.commit().unwrap();
}
fn at<'a>(report: &'a Report, path: &str) -> &'a PathShape {
    report
        .shapes
        .iter()
        .find(|shape| shape.format == "fixture" && shape.path == path)
        .unwrap()
}
#[test]
fn partial_retry_is_idempotent_and_keeps_first_last() {
    let mut conn = database();
    let first = step(
        "v1",
        0..10,
        false,
        vec![root(), shape("/body", "string", &["string"])],
    );
    store(&mut conn, source(1, 1, 20, 1), &first);
    let before = read(&conn, Scope::current(None)).unwrap();
    store(&mut conn, source(1, 1, 20, 99), &first);
    assert_eq!(read(&conn, Scope::current(None)).unwrap(), before);
    store(
        &mut conn,
        source(1, 1, 20, 2),
        &step(
            "v1",
            10..20,
            true,
            vec![root(), shape("/body", "number", &["string"])],
        ),
    );
    let report = read(&conn, Scope::current(None)).unwrap();
    let body = at(&report, "/body");
    assert_eq!(body.types["string"].count, 1);
    assert_eq!(body.types["number"].count, 1);
    assert_eq!(body.first.commit_number, 1);
    assert_eq!(body.last.commit_number, 2);
    assert!(body.first.observed_at > body.last.observed_at);
    assert_eq!(report.coverage[0].status(), ParseStatus::Complete);
    assert!(
        report
            .drift
            .iter()
            .any(|row| row.kind == Kind::TypeChanged && row.shape.path == "/body")
    );
}
#[test]
fn an_incomplete_append_advances_wire_length_and_keeps_past_completion() {
    let mut incremental = database();
    let mut rebuilt = database();
    let complete = step("v1", 0..10, true, vec![root()]);
    store(&mut incremental, source(1, 1, 10, 1), &complete);

    let mut pending = ParsePart::new(Output::default(), RecordCounts::default(), 10..10, true);
    pending.parse_version = "v1".into();
    store(&mut incremental, source(1, 1, 15, 2), &pending);
    store(&mut rebuilt, source(1, 1, 15, 1), &complete);

    let report = |conn: &Connection| read(conn, Scope::current(None)).unwrap();
    let before = report(&incremental);
    for observed in [&before, &report(&rebuilt)] {
        let coverage = &observed.coverage[0];
        assert_eq!(coverage.status(), ParseStatus::Partial);
        assert_eq!(coverage.parsed_bytes, 10);
        assert_eq!(coverage.known_source_bytes, 15);
        assert_eq!(at(observed, "").types["object"].count, 1);
    }
    assert_eq!(
        at(&before, "").complete_presence,
        Some(Occurrence::from(source(1, 1, 10, 1)))
    );
    assert_eq!(at(&report(&rebuilt), "").complete_presence, None);

    // Replaying the old complete range cannot shrink the inspected length.
    store(&mut incremental, source(1, 1, 10, 1), &complete);
    assert_eq!(report(&incremental), before);

    let rest = step("v1", 10..15, true, vec![root()]);
    for conn in [&mut incremental, &mut rebuilt] {
        store(conn, source(1, 1, 15, 3), &rest);
        let observed = report(conn);
        assert_eq!(observed.coverage[0].status(), ParseStatus::Complete);
        assert_eq!(at(&observed, "").types["object"].count, 2);
        assert_eq!(
            at(&observed, "").complete_presence,
            Some(Occurrence::from(source(1, 1, 15, 3)))
        );
    }
}

#[test]
fn wire_shape_completed_chain_includes_earlier_chunks_in_presence() {
    let mut conn = database();
    store(
        &mut conn,
        source(1, 1, 20, 1),
        &step(
            "v1",
            0..10,
            false,
            vec![root(), shape("/earlier", "string", &["string"])],
        ),
    );
    store(
        &mut conn,
        source(1, 1, 20, 2),
        &step(
            "v1",
            10..20,
            true,
            vec![root(), shape("/later", "number", &["number"])],
        ),
    );
    let report = read(&conn, Scope::current(None)).unwrap();
    assert!(
        !report
            .drift
            .iter()
            .any(|row| row.kind == Kind::StoppedField)
    );
    assert_eq!(
        at(&report, "/earlier")
            .complete_presence
            .as_ref()
            .unwrap()
            .commit_number,
        2
    );
}
#[test]
fn drift_reported_new_path_changed_type_and_stopped_optional_field() {
    let mut conn = database();
    store(
        &mut conn,
        source(1, 1, 10, 1),
        &step(
            "v1",
            0..10,
            true,
            vec![
                root(),
                shape("/gone", "string", &["string"]),
                shape("/body", "string", &["string"]),
            ],
        ),
    );
    store(
        &mut conn,
        source(2, 1, 10, 2),
        &step(
            "v1",
            0..10,
            true,
            vec![
                root(),
                shape("/body", "number", &["string"]),
                shape("/new", "boolean", &[]),
            ],
        ),
    );
    let report = read(&conn, Scope::current(Some("fixture"))).unwrap();
    assert_eq!(
        report
            .drift
            .iter()
            .map(|row| (row.kind, row.shape.path.clone()))
            .collect::<std::collections::BTreeSet<_>>(),
        std::collections::BTreeSet::from([
            (Kind::NewPath, "/new".to_string()),
            (Kind::TypeChanged, "/body".to_string()),
            (Kind::StoppedField, "/gone".to_string()),
        ])
    );
    assert_eq!(report.drift.len(), 3);
    let stopped = report
        .drift
        .iter()
        .find(|row| row.kind == Kind::StoppedField && row.shape.path == "/gone")
        .unwrap();
    assert_eq!(stopped.reason, DriftReason::MaybeOptional);
    assert_eq!(stopped.compared_with.len(), 1);
    assert_eq!(
        stopped.compared_with[0].last.as_ref().unwrap().input,
        "second"
    );
    assert_eq!(stopped.coverage, ParseStatus::Complete);
}
/// A stored type whose shape has lost its declaration row is reported as
/// stored-data damage rather than taking the report down.
#[test]
fn a_type_without_a_declared_shape_is_a_stored_data_error() {
    let mut conn = database();
    store(
        &mut conn,
        source(1, 1, 10, 1),
        &step(
            "v1",
            0..10,
            true,
            vec![root(), shape("/body", "string", &["string"])],
        ),
    );
    conn.execute(
        "DELETE FROM field_shape_declaration WHERE path = '/body'",
        [],
    )
    .unwrap();
    let error = read(&conn, Scope::current(Some("fixture"))).unwrap_err();
    assert!(
        matches!(&error, StoreError::StoredValue { reason, .. } if reason.contains("no declared shape")),
        "{error:?}"
    );
}

#[test]
fn wire_shape_incomplete_or_unreadable_population_never_establishes_absence() {
    let mut conn = database();
    store(
        &mut conn,
        source(1, 1, 10, 1),
        &step(
            "v1",
            0..10,
            true,
            vec![root(), shape("/optional", "string", &["string"])],
        ),
    );
    let mut later = step("v1", 0..10, false, vec![root()]);
    store(&mut conn, source(2, 1, 20, 2), &later);
    let report = read(&conn, Scope::current(None)).unwrap();
    assert!(
        !report
            .drift
            .iter()
            .any(|row| row.kind == Kind::StoppedField)
    );
    assert!(
        report
            .coverage
            .iter()
            .any(|row| row.states.contains_key(&ParseStatus::Partial))
    );
    later = step("v1", 10..20, true, vec![root()]);
    later.counts.used.clear();
    later
        .counts
        .unreadable
        .insert("message: invalid record".into(), 1);
    store(&mut conn, source(2, 1, 20, 3), &later);
    let report = read(&conn, Scope::current(None)).unwrap();
    assert!(
        report
            .coverage
            .iter()
            .any(|row| row.states.contains_key(&ParseStatus::Unreadable))
    );
    assert!(
        !report
            .drift
            .iter()
            .any(|row| row.kind == Kind::StoppedField)
    );
}
#[test]
fn wire_shape_parse_versions_and_input_chains_keep_their_history() {
    let mut conn = database();
    store(
        &mut conn,
        source(1, 1, 10, 1),
        &step(
            "v1",
            0..10,
            true,
            vec![root(), shape("/old", "number", &["string"])],
        ),
    );
    store(
        &mut conn,
        source(1, 2, 10, 2),
        &step(
            "v1",
            0..10,
            true,
            vec![root(), shape("/chain-two", "string", &["string"])],
        ),
    );
    store(
        &mut conn,
        source(1, 1, 10, 3),
        &step(
            "v2",
            0..10,
            true,
            vec![root(), shape("/old", "number", &["number"])],
        ),
    );
    let report = read(&conn, Scope::current(None)).unwrap();
    assert!(
        !report
            .shapes
            .iter()
            .any(|row| row.parse_version == "v1" && row.path == "/old")
    );
    assert!(
        report
            .shapes
            .iter()
            .any(|row| row.parse_version == "v1" && row.path == "/chain-two")
    );
    assert!(
        !report
            .drift
            .iter()
            .any(|row| row.kind == Kind::TypeChanged && row.shape.path == "/old")
    );
    let history = read(&conn, Scope::history(Some("fixture"), Some("v1"))).unwrap();
    assert_eq!(at(&history, "/old").types.len(), 1);
    assert_eq!(at(&history, "/old").types["number"].count, 1);
    assert_eq!(history.coverage[0].parses, 2);
    assert_eq!(history.coverage[0].current_parses, 1);
}
#[test]
fn reset_replaces_counts_keeping_complete_presence() {
    let mut conn = database();
    store(
        &mut conn,
        source(1, 1, 10, 1),
        &step(
            "v1",
            0..10,
            true,
            vec![root(), shape("/gone", "string", &["string"])],
        ),
    );
    let mut later = step(
        "v1",
        10..20,
        true,
        vec![root(), shape("/new", "string", &["string"])],
    );
    later.reset = true;
    store(&mut conn, source(1, 1, 20, 2), &later);
    let report = read(&conn, Scope::current(None)).unwrap();
    assert_eq!(at(&report, "").types["object"].count, 1);
    let gone = at(&report, "/gone");
    assert_eq!(gone.types["string"].count, 0);
    assert_eq!(gone.last.commit_number, 1);
    assert_eq!(gone.complete_presence.as_ref().unwrap().commit_number, 1);
    assert!(
        report
            .drift
            .iter()
            .any(|row| row.kind == Kind::StoppedField && row.shape.path == "/gone")
    );
    store(&mut conn, source(1, 1, 20, 3), &later);
    assert_eq!(read(&conn, Scope::current(None)).unwrap(), report);
}
/// A file tailed to each end it had, then read again from its first byte in
/// ranges that end elsewhere, starts its observations again with its rows:
/// the row writer takes the chain's parse position back to the first range's
/// end, so the parse's position goes back with it and the range that
/// passes the earlier end continues the parse.
#[test]
fn a_chain_read_again_from_its_start_in_other_ranges_starts_its_observations_again() {
    let mut conn = database();
    let seen = |path| vec![root(), shape(path, "string", &["string"])];
    store(
        &mut conn,
        source(1, 1, 30, 1),
        &step("v1", 0..30, true, seen("/first")),
    );
    store(
        &mut conn,
        source(1, 1, 50, 2),
        &step("v1", 30..50, true, seen("/second")),
    );
    store(
        &mut conn,
        source(1, 1, 50, 3),
        &step("v1", 0..40, false, seen("/first")),
    );
    store(
        &mut conn,
        source(1, 1, 70, 4),
        &step("v1", 40..70, true, seen("/second")),
    );
    let report = read(&conn, Scope::current(None)).unwrap();
    assert_eq!(report.coverage[0].parsed_bytes, 70);
    assert_eq!(report.coverage[0].status(), ParseStatus::Complete);
    assert_eq!(at(&report, "").types["object"].count, 2);
    assert_eq!(at(&report, "/first").types["string"].count, 1);
    assert_eq!(at(&report, "/second").types["string"].count, 1);
    // Where each path was first seen stays through the restart.
    assert_eq!(at(&report, "/first").first.commit_number, 1);
}

/// The row writer decides whether a step continues its chain's parse; the
/// observations never refuse a step it took. Where they already reach past
/// the step's start (an index whose observations were left ahead of its
/// rows), the step is counted and the chain's coverage says its earlier part
/// is not what these counts describe, as for a step that starts after them.
#[test]
fn a_step_that_starts_inside_what_was_observed_is_counted_with_partial_coverage() {
    let mut conn = database();
    let seen = |path| vec![root(), shape(path, "string", &["string"])];
    store(
        &mut conn,
        source(1, 1, 50, 1),
        &step("v1", 0..50, true, seen("/first")),
    );
    let mut later = step("v1", 40..70, true, seen("/second"));
    later.reset = false;
    store(&mut conn, source(1, 1, 70, 2), &later);
    let report = read(&conn, Scope::current(None)).unwrap();
    assert_eq!(report.coverage[0].parsed_bytes, 70);
    assert_eq!(report.coverage[0].status(), ParseStatus::Partial);
    assert_eq!(at(&report, "/first").types["string"].count, 1);
    assert_eq!(at(&report, "/second").types["string"].count, 1);
}

#[test]
fn wire_shape_empty_eof_finishes_coverage_without_recounting() {
    let mut conn = database();
    store(
        &mut conn,
        source(1, 1, 10, 1),
        &step("v1", 0..10, false, vec![root()]),
    );
    let mut eof = step("v1", 10..10, true, vec![]);
    eof.counts = RecordCounts::default();
    store(&mut conn, source(1, 1, 10, 2), &eof);
    let report = read(&conn, Scope::current(None)).unwrap();
    assert_eq!(report.coverage[0].status(), ParseStatus::Complete);
    assert_eq!(at(&report, "").types["object"].count, 1);
}
#[test]
fn wire_shape_missing_prefix_remains_incomplete_after_later_eof() {
    let mut conn = database();
    store(
        &mut conn,
        source(1, 1, 30, 1),
        &step("v1", 10..20, false, vec![root()]),
    );
    store(
        &mut conn,
        source(1, 1, 30, 2),
        &step("v1", 20..30, true, vec![root()]),
    );
    assert_eq!(
        read(&conn, Scope::current(None)).unwrap().coverage[0].status(),
        ParseStatus::Partial
    );
}
#[test]
fn wire_shape_unknown_kinds_and_tables_are_counted() {
    let mut conn = database();
    let mut kind = shape("/type", "string", &["string"]);
    kind.known_kinds = vec!["message".into()];
    kind.unknown_kind_count = 1;
    let mut table = root();
    table.table = Some("new_schema_table".into());
    table.unknown_table_count = 1;
    let parsed = step("v1", 0..10, true, vec![table, kind]);
    store(&mut conn, source(1, 1, 10, 1), &parsed);
    let report = read(&conn, Scope::current(None)).unwrap();
    assert_eq!(report.drift.len(), 2);
    assert!(
        report
            .drift
            .iter()
            .any(|row| row.kind == Kind::UnknownKind && row.shape.unknown_kind_count == 1)
    );
    assert!(report.drift.iter().any(|row| row.kind == Kind::UnknownTable
        && row.shape.table.as_deref() == Some("new_schema_table")));
}
#[test]
fn wire_shape_failed_and_refused_coverage_are_visible() {
    let conn = database();
    conn.execute_batch(
        "INSERT INTO parse_state(input_pk,chain,parser_version,state,parsed_length,waiting,failure_kind,failure_detail) VALUES(2,1,'v1','failed',0,0,'malformed','synthetic malformed record'),(3,1,'v1','failed',0,0,'refused','synthetic refusal');",
    )
    .unwrap();
    let report = read(&conn, Scope::current(None)).unwrap();
    assert!(
        report
            .coverage
            .iter()
            .any(|row| row.states.contains_key(&ParseStatus::Failed))
    );
    assert!(
        report
            .coverage
            .iter()
            .any(|row| row.states.contains_key(&ParseStatus::Refused))
    );
    assert!(report.drift.is_empty());
}
#[test]
fn wire_shape_tuple_paths_remain_distinct_and_transaction_rollback_is_atomic() {
    let mut conn = database();
    let parsed = step(
        "v1",
        0..10,
        true,
        vec![
            root(),
            shape("/a~1b/~2/~3/~0", "string", &["string"]),
            shape("/a/b", "number", &["number"]),
        ],
    );
    {
        let tx = conn.transaction().unwrap();
        apply(&tx, source(1, 1, 10, 1), &parsed).unwrap();
    }
    assert!(read(&conn, Scope::current(None)).unwrap().shapes.is_empty());
    store(&mut conn, source(1, 1, 10, 1), &parsed);
    let report = read(&conn, Scope::current(None)).unwrap();
    assert_eq!(report.shapes.len(), 3);
    assert_eq!(at(&report, "/a~1b/~2/~3/~0").types.len(), 1);
    assert_eq!(at(&report, "/a~1b/~2/~3/~0").types["string"].count, 1);
    assert_eq!(at(&report, "/a/b").types.len(), 1);
    assert_eq!(at(&report, "/a/b").types["number"].count, 1);
    let mut conflict = parsed;
    conflict
        .counts
        .wire_shapes
        .values_mut()
        .next()
        .unwrap()
        .dynamic_map = true;
    let tx = conn.transaction().unwrap();
    assert!(apply(&tx, source(1, 1, 10, 2), &conflict).is_err());
    drop(tx);
    assert_eq!(read(&conn, Scope::current(None)).unwrap(), report);
}

#[test]
fn wire_shape_unknown_observation_times_remain_unknown_and_formats_stay_distinct() {
    let mut conn = database();
    let mut identity = source(1, 1, 10, 1);
    identity.observation = None;
    identity.observed_at_ms = None;
    store(
        &mut conn,
        identity,
        &step(
            "v1",
            0..10,
            true,
            vec![root(), shape("/old", "string", &["string"])],
        ),
    );
    store(
        &mut conn,
        source(3, 1, 10, 9),
        &step(
            "v1",
            0..10,
            true,
            vec![root(), shape("/new", "boolean", &[])],
        ),
    );
    let report = read(&conn, Scope::current(None)).unwrap();
    assert_eq!(at(&report, "/old").first.observed_at, None);
    assert_eq!(at(&report, "/old").first.observation, None);
    assert!(
        !report
            .drift
            .iter()
            .any(|row| row.kind == Kind::StoppedField)
    );
    assert_eq!(report.drift.len(), 1);
    assert_eq!(report.drift[0].kind, Kind::NewPath);
    assert_eq!(report.drift[0].shape.path, "/new");
    assert_eq!(report.drift[0].shape.format, "other");
    assert!(
        read(&conn, Scope::current(Some("fixture")))
            .unwrap()
            .drift
            .is_empty()
    );
}

#[test]
fn wire_shape_sql_aggregation_returns_schema_rows_and_exact_counts() {
    let mut conn = database();
    for index in 10..210 {
        let input = format!("input-{index}");
        conn.execute(
            "INSERT INTO input_key(pk,id,origin) VALUES(?1,?2,'fixture')",
            params![index, input],
        )
        .unwrap();
        let identity = Source {
            input_pk: index,
            input: &input,
            format: "fixture",
            chain: 1,
            length: 10,
            commit_sequence: index,
            commit_id: None,
            observation: None,
            observed_at_ms: None,
        };
        store(
            &mut conn,
            identity,
            &step(
                "v1",
                0..10,
                true,
                vec![root(), shape("/unrecognized", "string", &[])],
            ),
        );
    }
    let report = read(&conn, Scope::current(Some("fixture"))).unwrap();
    assert_eq!(report.shapes.len(), 2);
    assert_eq!(report.coverage[0].parses, 200);
    assert_eq!(report.coverage[0].inputs, 200);
    assert_eq!(report.coverage[0].parsed_bytes, 2000);
    assert_eq!(report.drift.len(), 1);
    let row = &report.drift[0];
    assert_eq!(row.shape.types["string"].count, 200);
    assert_eq!(row.shape.first.commit_number, 10);
    assert_eq!(row.shape.last.commit_number, 209);
}
#[test]
fn source_tables_stay_distinct_and_unused_counted() {
    let mut conn = database();
    let mut shapes = Vec::new();
    for table in ["table_a", "table_b"] {
        let mut header = root();
        header.record_kind = "row".into();
        header.table = Some(table.into());
        header.unknown_table_count = 1;
        shapes.push(header);
        let mut column = shape("/value", "string", &[]);
        column.record_kind = "row".into();
        column.table = Some(table.into());
        column.unused_count = 1;
        shapes.push(column);
    }
    store(
        &mut conn,
        source(1, 1, 10, 1),
        &step("v1", 0..10, true, shapes),
    );
    let report = read(&conn, Scope::current(None)).unwrap();
    assert_eq!(report.shapes.len(), 4);
    assert_eq!(
        report
            .drift
            .iter()
            .filter(|row| row.kind == Kind::UnknownTable)
            .count(),
        2
    );
    assert_eq!(
        report
            .shapes
            .iter()
            .filter(|row| row.unused_count == 1)
            .count(),
        2
    );
}

#[test]
fn writer_stores_occurrences_and_reparse_versions() {
    let archive = crate::fixture::writer::WriterArchive::new();
    let mut batch = crate::fixture::writer::step(
        "wire-input",
        "fixture",
        "wire.json",
        Output::default(),
        0,
        1,
    );
    batch.parse = vec![step(
        "v1",
        0..2,
        true,
        vec![root(), shape("/new", "number", &[])],
    )];
    let mut bytes = batch.clone();
    bytes.parse.clear();
    let prepared = archive.archive.prepare_bytes(&b"{}"[..]).unwrap();
    let stored = archive.writer.store_bytes(prepared, bytes).unwrap();
    batch.change = crate::Change::Reparse {
        chain: stored.chain,
    };
    batch.observation = None;
    archive.writer.send(batch.clone()).unwrap();
    let report = archive.writer.flush().unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let before = pool
        .reader()
        .unwrap()
        .wire_shapes(Scope::current(Some("fixture")))
        .unwrap();
    assert_eq!(before.shapes.len(), 2);
    let observed = at(&before, "/new");
    assert_eq!(observed.types["number"].count, 1);
    assert!(observed.last.id.is_none());
    assert!(observed.last.observation.is_some());
    assert_eq!(observed.last.observed_at, Some(1));
    let source = Connection::open_in_memory().unwrap();
    crate::source::attach(
        &source,
        &archive.archive.paths,
        &[crate::source::ArchiveSchema::Inputs],
    )
    .unwrap();
    let commit_number: i64 = source
        .query_row(
            "SELECT commit_number FROM inputs.revision WHERE input='wire-input'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(observed.last.commit_number, commit_number);
    archive.writer.send(batch.clone()).unwrap();
    let report = archive.writer.flush().unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(
        pool.reader()
            .unwrap()
            .wire_shapes(Scope::current(Some("fixture")))
            .unwrap(),
        before
    );
    let chain = pool
        .reader()
        .unwrap()
        .latest_chain("wire-input")
        .unwrap()
        .unwrap()
        .chain;
    batch.change = crate::Change::Reparse { chain };
    batch.observation = None;
    batch.parse[0] = step(
        "v2",
        0..2,
        true,
        vec![root(), shape("/new", "number", &["number"])],
    );
    archive.writer.send(batch).unwrap();
    let report = archive.writer.flush().unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    let current = pool
        .reader()
        .unwrap()
        .wire_shapes(Scope::current(Some("fixture")))
        .unwrap();
    assert_eq!(current.shapes.len(), 2);
    assert!(current.drift.is_empty());
    assert_eq!(current.shapes[0].parse_version, "v2");
    assert_eq!(current.shapes[0].last.commit_number, commit_number);
    let history = pool
        .reader()
        .unwrap()
        .wire_shapes(Scope::history(Some("fixture"), None))
        .unwrap();
    assert_eq!(history.shapes.len(), 4);
    assert!(
        history
            .drift
            .iter()
            .any(|drift| drift.kind == Kind::NewPath && drift.shape.parse_version == "v1")
    );
}

#[test]
fn complete_chain_replacement_rebuilds_chunk_counts_and_rolls_back_overlaps() {
    let archive = crate::fixture::writer::WriterArchive::new();
    let mut batch = crate::fixture::writer::step(
        "replacement-input",
        "fixture",
        "harness.json",
        Output::default(),
        0,
        3,
    );
    batch.parse.clear();
    let prepared = archive.archive.prepare_bytes(&b"{}{}"[..]).unwrap();
    let stored = archive.writer.store_bytes(prepared, batch.clone()).unwrap();
    batch.change = crate::Change::Reparse {
        chain: stored.chain,
    };
    batch.observation = None;
    batch.parse = vec![step(
        "v1",
        0..4,
        true,
        vec![root(), shape("/gone", "string", &["string"])],
    )];
    archive.writer.send(batch.clone()).unwrap();
    assert!(archive.writer.flush_rows().unwrap().errors.is_empty());
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let report = || {
        pool.reader()
            .unwrap()
            .wire_shapes(Scope::current(Some("fixture")))
            .unwrap()
    };
    let before = report();
    let original_occurrence = at(&before, "").first.clone();
    let replacement = |tail_start, at_end| {
        let mut replacement = crate::writer::Replacement::new().unwrap();
        let first = step(
            "v1",
            0..2,
            false,
            vec![root(), shape("/kept", "number", &["number"])],
        );
        let tail = step(
            "v1",
            tail_start..4,
            at_end,
            vec![root(), shape("/new", "boolean", &["boolean"])],
        );
        replacement.push(first).unwrap();
        replacement.push(tail).unwrap();
        replacement
    };
    let sender = archive.writer.sender();
    sender
        .replace_chain(batch.input.clone(), stored.chain, 4, replacement(2, true))
        .unwrap();
    let after = report();
    assert_eq!(at(&after, "").types["object"].count, 2);
    assert_eq!(at(&after, "/kept").types["number"].count, 1);
    assert_eq!(at(&after, "/new").types["boolean"].count, 1);
    assert_eq!(at(&after, "/gone").types["string"].count, 0);
    assert_eq!(at(&after, "").first, original_occurrence);
    assert_eq!(at(&after, "/gone").last, at(&before, "/gone").last);
    assert_eq!(
        at(&after, "/gone").complete_presence,
        at(&before, "/gone").complete_presence
    );
    assert_eq!(after.coverage[0].status(), ParseStatus::Complete);
    assert_eq!(after.coverage[0].parsed_bytes, 4);
    assert_eq!(after.coverage[0].known_source_bytes, 4);
    sender
        .replace_chain(batch.input.clone(), stored.chain, 4, replacement(2, true))
        .unwrap();
    assert_eq!(report(), after);
    assert!(
        sender
            .replace_chain(batch.input.clone(), stored.chain, 4, replacement(1, true))
            .is_err()
    );
    assert_eq!(report(), after);
    assert!(
        sender
            .replace_chain(batch.input, stored.chain, 4, replacement(2, false))
            .is_err()
    );
    assert_eq!(report(), after);
}

#[test]
fn wire_coverage_survives_parser_status_changes() {
    for wire in [
        ParseStatus::Unreadable,
        ParseStatus::Complete,
        ParseStatus::Partial,
    ] {
        let mut conn = database();
        let version = "v1";
        let end = if wire == ParseStatus::Partial { 0 } else { 10 };
        let mut replacement = step(version, 0..end, end == 10, vec![]);
        replacement.counts = RecordCounts::default();
        if wire == ParseStatus::Unreadable {
            replacement.counts.records = 1;
            replacement.counts.add(
                "record",
                &polylogue_model::RecordOutcome::unreadable("stored source diagnostic"),
            );
        }
        store(&mut conn, source(1, 1, 10, 1), &replacement);
        let original: String = conn
            .query_row("SELECT state FROM field_shape_parse", [], |row| row.get(0))
            .unwrap();
        for (status, state, waiting, failure) in [
            ("waiting", "parsed", 5, None),
            ("done", "parsed", 0, None),
            ("failed", "failed", 0, Some("malformed")),
            ("refused", "failed", 0, Some("refused")),
        ] {
            conn.execute("DELETE FROM parse_state", []).unwrap();
            conn.execute(
                "INSERT INTO parse_state(input_pk,chain,parser_version,state,parsed_length,waiting,failure_kind,failure_detail) VALUES(1,1,?1,?2,?3,?4,?5,?6)",
                params![
                    version,
                    state,
                    i64::try_from(end).unwrap(),
                    waiting,
                    failure,
                    failure.map(|kind| format!("synthetic {kind} failure"))
                ],
            )
            .unwrap();
            let expected = match status {
                "failed" => ParseStatus::Failed,
                "refused" => ParseStatus::Refused,
                "waiting" if wire == ParseStatus::Complete => ParseStatus::Partial,
                _ => wire,
            };
            let report = read(&conn, Scope::current(Some("fixture"))).unwrap();
            assert_eq!(
                report.coverage[0].states,
                BTreeMap::from([(expected, 1)]),
                "{wire:?} with parser {status}"
            );
            assert_eq!(report.coverage[0].status(), expected);
            assert_eq!(report.coverage[0].parsed_bytes, end);
            assert_eq!(report.coverage[0].known_source_bytes, 10);
            assert_eq!(
                conn.query_row("SELECT state FROM field_shape_parse", [], |row| row
                    .get::<_, String>(0))
                    .unwrap(),
                original
            );
        }
    }
}
/// A parse's shapes cite its occurrences by number, each occurrence stored once
/// (docs/archive.md, format drift): two ranges of one chain over five paths
/// store the two ranges' occurrences and the whole chain's, and a read gives
/// every shape its own occurrences back.
#[test]
fn occurrences_are_stored_once_and_read_back_whole() {
    let mut conn = database();
    let paths = ["/a", "/b", "/c", "/d"];
    let shapes = || {
        std::iter::once(root())
            .chain(paths.iter().map(|path| shape(path, "string", &["string"])))
            .collect::<Vec<_>>()
    };
    store(
        &mut conn,
        source(1, 1, 20, 1),
        &step("v1", 0..10, false, shapes()),
    );
    store(
        &mut conn,
        source(1, 1, 20, 2),
        &step("v1", 10..20, true, shapes()),
    );
    let occurrences: Vec<String> = conn
        .prepare("SELECT occurrence FROM field_shape_occurrence ORDER BY position")
        .unwrap()
        .query_map([], |row| row.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    let occurrences: Vec<Occurrence> = occurrences
        .iter()
        .map(|json| serde_json::from_str(json).unwrap())
        .collect();
    let range = |occurrence: i64, start: u64, end: u64| Occurrence {
        covered: ReadRange::Bytes { start, end },
        ..Occurrence::from(source(1, 1, 20, occurrence))
    };
    assert_eq!(occurrences, [range(1, 0, 10), range(2, 10, 20)]);
    let stored: i64 = conn
        .query_row("SELECT count(*) FROM field_shape", [], |row| row.get(0))
        .unwrap();
    assert_eq!(stored, 5);
    let report = read(&conn, Scope::current(Some("fixture"))).unwrap();
    for path in paths {
        let shape = at(&report, path);
        assert_eq!(shape.first, range(1, 0, 10));
        assert_eq!(shape.last, range(2, 10, 20));
        assert_eq!(
            shape.complete_presence,
            Some(Occurrence::from(source(1, 1, 20, 2)))
        );
        assert_eq!(shape.types["string"].count, 2);
        assert_eq!(shape.types["string"].first, range(1, 0, 10));
        assert_eq!(shape.types["string"].last, range(2, 10, 20));
    }
}

/// A live append writes its chain's packed shapes once, whatever paths its
/// records held, and the parse's other paths keep their counts.
#[test]
fn live_append_writes_one_packed_row() {
    let mut conn = database();
    store(
        &mut conn,
        source(1, 1, 30, 1),
        &step(
            "v1",
            0..10,
            false,
            vec![
                root(),
                shape("/a", "string", &["string"]),
                shape("/b", "number", &["number"]),
                shape("/c", "boolean", &["boolean"]),
            ],
        ),
    );
    conn.execute_batch(
        "CREATE TEMP TABLE written(input_pk INTEGER NOT NULL);
         CREATE TEMP TRIGGER shapes_written AFTER UPDATE OF shapes ON main.field_shape_parse
         BEGIN INSERT INTO written VALUES (new.input_pk); END;",
    )
    .unwrap();
    store(
        &mut conn,
        source(1, 1, 30, 2),
        &step(
            "v1",
            10..20,
            false,
            vec![root(), shape("/a", "string", &["string"])],
        ),
    );
    let written: i64 = conn
        .query_row("SELECT count(*) FROM written", [], |row| row.get(0))
        .unwrap();
    assert_eq!(written, 1);
    let report = read(&conn, Scope::current(None)).unwrap();
    assert_eq!(at(&report, "/a").types["string"].count, 2);
    assert_eq!(at(&report, "/b").types["number"].count, 1);
}

type DeclarationRow = (String, String, String, String, bool, String);

// The previous declaration read is an independent catalog oracle and work baseline.
fn declaration_rows(conn: &Connection, format: &str, version: &str) -> Vec<DeclarationRow> {
    let mut statement = conn
        .prepare(
            "SELECT record_kind,path,table_key,expected,dynamic_map,known_kinds
             FROM field_shape_declaration WHERE origin=?1 AND parser_version=?2",
        )
        .unwrap();
    let mut rows = statement
        .query_map(params![format, version], |row| {
            Ok((
                row.get(0)?,
                row.get(1)?,
                row.get(2)?,
                row.get(3)?,
                row.get(4)?,
                row.get(5)?,
            ))
        })
        .unwrap()
        .collect::<rusqlite::Result<Vec<DeclarationRow>>>()
        .unwrap();
    rows.sort();
    rows
}

fn declaration_work<T>(
    conn: &mut Connection,
    operation: impl FnOnce(&mut Connection) -> T,
) -> (T, usize) {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let steps = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&steps);
    conn.progress_handler(
        1,
        Some(move || {
            observed.fetch_add(1, Ordering::Relaxed);
            false
        }),
    )
    .unwrap();
    let result = operation(conn);
    conn.progress_handler(0, None::<fn() -> bool>).unwrap();
    (result, steps.load(Ordering::Relaxed))
}

#[test]
fn wire_declaration_work_is_bounded_by_observed_keys() {
    let mut work = Vec::new();
    for unrelated in [32, 24_248] {
        let mut conn = database();
        {
            let tx = conn.transaction().unwrap();
            {
                let mut insert = tx
                    .prepare(
                        "INSERT INTO field_shape_declaration
                         (origin,parser_version,record_kind,path,table_key,expected,dynamic_map,known_kinds)
                         VALUES('fixture','v1',?1,?2,?3,'[\"number\"]',1,'[\"catalog-kind\"]')",
                    )
                    .unwrap();
                for index in 0..unrelated {
                    let key = match index % 3 {
                        0 => (
                            "message".into(),
                            format!("/unrelated-{index:05}"),
                            "null".into(),
                        ),
                        1 => (format!("other-{index:05}"), "/body".into(), "null".into()),
                        _ => (
                            "message".into(),
                            "/body".into(),
                            serde_json::to_string(&format!("table-{index:05}")).unwrap(),
                        ),
                    };
                    insert.execute(params![key.0, key.1, key.2]).unwrap();
                }
            }
            tx.commit().unwrap();
        }
        store(
            &mut conn,
            source(1, 1, 10, 1),
            &step(
                "v1",
                0..10,
                true,
                vec![root(), shape("/body", "string", &["string"])],
            ),
        );
        let (before, old_vm) =
            declaration_work(&mut conn, |conn| declaration_rows(conn, "fixture", "v1"));
        assert_eq!(before.len(), unrelated + 2);
        let parsed = step(
            "v1",
            0..10,
            true,
            vec![
                root(),
                shape("/body", "string", &["string"]),
                shape("/created", "number", &["number"]),
            ],
        );
        let (_, new_vm) = declaration_work(&mut conn, |conn| {
            store(conn, source(2, 1, 10, 2), &parsed);
        });
        let mut expected = before;
        expected.push((
            "message".into(),
            "/created".into(),
            "null".into(),
            r#"["number"]"#.into(),
            false,
            "[]".into(),
        ));
        expected.sort();
        let after = declaration_rows(&conn, "fixture", "v1");
        assert_eq!(after, expected);
        let (_, repeat_vm) = declaration_work(&mut conn, |conn| {
            store(conn, source(2, 2, 10, 3), &parsed);
        });
        assert_eq!(declaration_rows(&conn, "fixture", "v1"), expected);
        let digest = blake3::hash(&serde_json::to_vec(&after).unwrap())
            .to_hex()
            .to_string();
        println!(
            "{}",
            serde_json::json!({
                "unrelated_declarations": unrelated,
                "observed_declarations": 3,
                "old_full_catalog_vm_steps": old_vm,
                "new_apply_vm_steps": new_vm,
                "repeat_apply_vm_steps": repeat_vm,
                "catalog_rows": after.len(),
                "normalized_blake3": digest,
            })
        );
        work.push((old_vm, new_vm, repeat_vm));
    }
    let (small, large) = (work[0], work[1]);
    assert!(large.0 > small.0 * 100, "{work:?}");
    assert!(large.1 <= small.1 * 2, "{work:?}");
    assert!(large.2 <= small.2 * 2, "{work:?}");
    assert!(large.1 < large.0 / 10, "{work:?}");
    assert!(large.2 < large.0 / 10, "{work:?}");
}

#[test]
fn wire_declarations_keep_all_key_components_distinct() {
    let mut conn = database();
    store(
        &mut conn,
        source(1, 1, 10, 1),
        &step(
            "v1",
            0..10,
            true,
            vec![shape("/untouched", "null", &["null"])],
        ),
    );
    let declared = [
        ("message", "/value", None, "string"),
        ("event", "/value", None, "number"),
        ("message", "/other", None, "boolean"),
        ("message", "/value", Some("null"), "object"),
        ("message", "/value", Some(""), "null"),
        (
            "message",
            "/quoted\"/nul\0tail",
            Some("table\"\\name\0雪"),
            "array",
        ),
    ];
    let observed = || {
        declared
            .iter()
            .map(|(kind, path, table, json_type)| {
                let mut observed = shape(path, json_type, &[*json_type]);
                observed.record_kind = (*kind).into();
                observed.table = table.map(str::to_owned);
                observed
            })
            .collect()
    };
    store(
        &mut conn,
        source(2, 1, 10, 2),
        &step("v1", 0..10, true, observed()),
    );
    let mut expected: Vec<DeclarationRow> = [
        ("message", "/untouched", "null", r#"["null"]"#),
        ("message", "/value", "null", r#"["string"]"#),
        ("event", "/value", "null", r#"["number"]"#),
        ("message", "/other", "null", r#"["boolean"]"#),
        ("message", "/value", r#""null""#, r#"["object"]"#),
        ("message", "/value", r#""""#, r#"["null"]"#),
        (
            "message",
            "/quoted\"/nul\0tail",
            r#""table\"\\name\u0000雪""#,
            r#"["array"]"#,
        ),
    ]
    .into_iter()
    .map(|(kind, path, table, expected)| {
        (
            kind.into(),
            path.into(),
            table.into(),
            expected.into(),
            false,
            "[]".into(),
        )
    })
    .collect();
    expected.sort();
    assert_eq!(declaration_rows(&conn, "fixture", "v1"), expected);

    // Re-observation must find every exact tuple, including JSON text "null".
    store(
        &mut conn,
        source(2, 2, 10, 3),
        &step("v1", 0..10, true, observed()),
    );
    assert_eq!(declaration_rows(&conn, "fixture", "v1"), expected);
    store(
        &mut conn,
        source(3, 1, 10, 4),
        &step(
            "v1",
            0..10,
            true,
            vec![shape("/value", "boolean", &["boolean"])],
        ),
    );
    store(
        &mut conn,
        source(1, 2, 10, 5),
        &step(
            "v2",
            0..10,
            true,
            vec![shape("/value", "number", &["number"])],
        ),
    );
    assert_eq!(declaration_rows(&conn, "fixture", "v1"), expected);
    for (format, version, expected_type) in [
        ("other", "v1", r#"["boolean"]"#),
        ("fixture", "v2", r#"["number"]"#),
    ] {
        assert_eq!(
            declaration_rows(&conn, format, version),
            vec![(
                "message".into(),
                "/value".into(),
                "null".into(),
                expected_type.into(),
                false,
                "[]".into(),
            )]
        );
    }
}

fn changed_contracts(original: &WireShape) -> [WireShape; 3] {
    [
        WireShape {
            expected: vec!["number".into()],
            ..original.clone()
        },
        WireShape {
            dynamic_map: true,
            ..original.clone()
        },
        WireShape {
            known_kinds: vec!["message".into(), "tool".into()],
            ..original.clone()
        },
    ]
}

fn declaration_conflict(error: StoreError) {
    let StoreError::Internal(message) = error else {
        panic!("expected declaration conflict, got {error:?}");
    };
    assert_eq!(
        message,
        "wire declarations changed without a parse version change: fixture v1 \
         declares message /contract null otherwise"
    );
}

#[test]
fn wire_declarations_refuse_changed_contracts_in_one_version() {
    let mut original = shape("/contract", "string", &["string"]);
    original.known_kinds = vec!["message".into()];
    for changed in changed_contracts(&original) {
        let mut conn = database();
        store(
            &mut conn,
            source(1, 1, 10, 1),
            &step("v1", 0..10, true, vec![original.clone()]),
        );
        let before = read(&conn, Scope::current(None)).unwrap();
        let before_rows = declaration_rows(&conn, "fixture", "v1");
        {
            let tx = conn.transaction().unwrap();
            declaration_conflict(
                apply(
                    &tx,
                    source(2, 1, 10, 2),
                    &step("v1", 0..10, true, vec![changed.clone()]),
                )
                .unwrap_err(),
            );
        }
        assert_eq!(read(&conn, Scope::current(None)).unwrap(), before);
        assert_eq!(declaration_rows(&conn, "fixture", "v1"), before_rows);
        store(
            &mut conn,
            source(2, 1, 10, 3),
            &step("v2", 0..10, true, vec![changed.clone()]),
        );
        assert_eq!(declaration_rows(&conn, "fixture", "v1"), before_rows);
        let row = &declaration_rows(&conn, "fixture", "v2")[0];
        assert_eq!(
            serde_json::from_str::<Vec<String>>(&row.3).unwrap(),
            changed.expected
        );
        assert_eq!(row.4, changed.dynamic_map);
        assert_eq!(
            serde_json::from_str::<Vec<String>>(&row.5).unwrap(),
            changed.known_kinds
        );
    }
}

#[test]
fn wire_declarations_refuse_conflicting_duplicates_within_a_step() {
    let mut original = shape("/contract", "string", &["string"]);
    original.known_kinds = vec!["message".into()];
    for existing in [false, true] {
        for changed in changed_contracts(&original) {
            let mut conn = database();
            if existing {
                store(
                    &mut conn,
                    source(1, 1, 10, 1),
                    &step("v1", 0..10, true, vec![original.clone()]),
                );
            }
            let before = read(&conn, Scope::current(None)).unwrap();
            let before_rows = declaration_rows(&conn, "fixture", "v1");
            let mut parsed = step("v1", 0..10, true, Vec::new());
            parsed.counts.wire_shapes = BTreeMap::from([
                (
                    "0-new".into(),
                    shape("/new-in-step", "boolean", &["boolean"]),
                ),
                ("1-first".into(), original.clone()),
                ("2-conflict".into(), changed),
            ]);
            {
                let tx = conn.transaction().unwrap();
                declaration_conflict(apply(&tx, source(2, 1, 10, 2), &parsed).unwrap_err());
            }
            assert_eq!(read(&conn, Scope::current(None)).unwrap(), before);
            assert_eq!(declaration_rows(&conn, "fixture", "v1"), before_rows);

            // Equal duplicates agree on one declaration and both keep their observations.
            parsed.counts.wire_shapes = BTreeMap::from([
                ("first".into(), original.clone()),
                ("second".into(), original.clone()),
            ]);
            store(&mut conn, source(2, 1, 10, 3), &parsed);
            assert_eq!(
                declaration_rows(&conn, "fixture", "v1"),
                vec![(
                    "message".into(),
                    "/contract".into(),
                    "null".into(),
                    r#"["string"]"#.into(),
                    false,
                    r#"["message"]"#.into(),
                )]
            );
            assert_eq!(
                at(&read(&conn, Scope::current(None)).unwrap(), "/contract").types["string"].count,
                if existing { 3 } else { 2 }
            );
        }
    }
}
