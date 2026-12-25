mod history;
mod object_reads;
mod parent_check;

use super::*;
use crate::fixture::writer::WriterArchive;
use polylogue_model::{
    ReadPosition, SessionId, Timestamp,
    authorship::{Author, Authorship, Channel},
    query_objects::{
        ExecutionBinding, ExecutionPresentation, QueryExecutionOptions, QueryRunOutcome,
        RerunBinding, RunBinding, RunOutcome,
    },
};
use query_language::{
    cursor::CursorContext,
    time::{Clock, DaySetting},
};

pub(crate) fn sample_object(text: &str) -> QueryObject {
    polylogue_query::plan::prepare(text, &polylogue_query::Bindings::default())
        .unwrap()
        .query_object()
        .unwrap()
}

/// The binding of a run that names its own execution.
pub(crate) fn original_mut(binding: &mut RunBinding) -> &mut ExecutionBinding {
    let RunBinding::Original { execution } = binding else {
        panic!("the run names no execution of its own");
    };
    execution
}

fn run_id(label: &str) -> polylogue_model::RunId {
    let hash = polylogue_model::BlobHash::of(label.as_bytes()).to_string();
    polylogue_model::RunId::parse(&format!(
        "{}-{}-{}-{}-{}",
        &hash[..8],
        &hash[8..12],
        &hash[12..16],
        &hash[16..20],
        &hash[20..32]
    ))
    .unwrap()
}

pub(crate) fn run(object: &QueryObject, id: &str, at: i64, position: ReadPosition) -> QueryRun {
    let clock = Clock::new(
        jiff::Timestamp::from_millisecond(at).unwrap(),
        DaySetting::new(
            jiff::tz::TimeZone::get("UTC").unwrap(),
            jiff::civil::time(4, 0, 0, 0),
        )
        .unwrap(),
    );
    let authorship = Authorship {
        author: Author::Agent(Some(
            SessionId::parse("codex:synthetic-query-agent").unwrap(),
        )),
        via: Channel::Mcp,
    };
    QueryRun {
        id: run_id(id),
        query_id: Some(object.id),
        at: Timestamp::from_unix_ms(at).unwrap(),
        read_position: position.clone(),
        machine: "synthetic-machine".into(),
        authorship,
        binding: RunBinding::Original {
            execution: Box::new(ExecutionBinding {
                query_options: QueryExecutionOptions {
                    references: None,
                    fields: vec![],
                    self_session: None,
                    here: None,
                    seen_marks_of: None,
                    embeddings: false,
                    why: false,
                    ranking_identity: None,
                },
                presentation: ExecutionPresentation::Query,
                accepted_request: Some(
                    serde_json::json!({"id":"accepted-request-id","operation":"rows","arguments":{"selection":"sessions"}}),
                ),
                replay: RerunBinding {
                    bound_ast: object.query.clone(),
                    source_outputs: object.source_outputs.clone(),
                    definitions: vec![],
                    context: CursorContext {
                        query: object.id,
                        clock: clock.wire(),
                        resolved_times: vec![],
                        random_seed: 7,
                        read_positions: BTreeMap::from([
                            ("index_instance".into(), position.index_instance),
                            ("index".into(), position.index.to_string()),
                            ("inputs".into(), position.inputs.to_string()),
                            ("authored".into(), position.authored.to_string()),
                            ("queries".into(), position.queries.to_string()),
                        ]),
                        versions: BTreeMap::from([("compiler".into(), "shared-query-v1".into())]),
                    },
                    access_fingerprint: None,
                    original_text: "sessions".into(),
                    asked: Default::default(),
                },
            }),
        },
    }
}

pub(crate) fn outcome(run: &QueryRun, count: u64) -> QueryRunOutcome {
    QueryRunOutcome {
        run: run.id.clone(),
        binding_hash: run.binding_hash().unwrap(),
        run_hash: run.record_hash().unwrap(),
        at: run.at,
        outcome: RunOutcome::Ok,
        count: Some(count),
        exact: true,
        next: None,
    }
}

#[test]
fn query_objects_keep_one_body_and_reject_forged_identity() {
    let archive = WriterArchive::new();
    let first = sample_object("sessions where title:focus | limit 5");
    archive
        .writer
        .archive()
        .query_object(first.clone(), None)
        .unwrap();
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let position = pool.reader().unwrap().read_position().unwrap();
    archive
        .writer
        .archive()
        .query_object(first.clone(), None)
        .unwrap();
    assert_eq!(pool.reader().unwrap().read_position().unwrap(), position);
    let read = pool
        .reader()
        .unwrap()
        .query_object(&first.id.to_string()[..8])
        .unwrap()
        .unwrap();
    assert_eq!(read, first);
    assert!(
        pool.reader()
            .unwrap()
            .query_object(&first.id.to_string()[..7])
            .is_err()
    );
    let equivalent = sample_object("sessions  where title:focus | limit 5");
    assert_eq!(equivalent.id, first.id);
    archive
        .writer
        .archive()
        .query_object(equivalent, None)
        .unwrap();
    assert_eq!(pool.reader().unwrap().read_position().unwrap(), position);
    let mut forged = sample_object("sessions where title:focus | limit 6");
    forged.id = first.id;
    assert!(archive.writer.archive().query_object(forged, None).is_err());
    assert_eq!(
        pool.reader()
            .unwrap()
            .query_object(&first.id.to_string())
            .unwrap()
            .unwrap(),
        first
    );
}

#[test]
fn run_begin_is_visible_before_completion_and_both_facts_are_immutable() {
    let archive = WriterArchive::new();
    let object = sample_object("sessions where since:7d");
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let before = pool.reader().unwrap().read_position().unwrap();
    let run_label = "run:opaque:one";
    let expected = run(&object, run_label, 123_456, before.clone());
    archive
        .writer
        .archive()
        .begin_query_run(Some(object.clone()), expected.clone(), None)
        .unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(
        reader.query_object(&object.id.to_string()).unwrap(),
        Some(object.clone())
    );
    assert_eq!(reader.query_run(&expected.id).unwrap().unwrap(), expected);
    assert!(reader.query_run_outcome(&expected.id).unwrap().is_none());
    let position = reader.read_position().unwrap();
    assert_eq!(position.queries, before.queries + 1);
    drop(reader);
    archive
        .writer
        .archive()
        .begin_query_run(Some(object.clone()), expected.clone(), None)
        .unwrap();
    assert_eq!(pool.reader().unwrap().read_position().unwrap(), position);
    let mut reordered = expected.binding.original().unwrap().clone();
    let mut envelope = serde_json::Map::new();
    envelope.insert("operation".into(), serde_json::json!("rows"));
    envelope.insert(
        "arguments".into(),
        serde_json::json!({"selection":"sessions"}),
    );
    envelope.insert("id".into(), serde_json::json!("accepted-request-id"));
    reordered.accepted_request = Some(serde_json::Value::Object(envelope));
    assert_eq!(reordered.hash().unwrap(), expected.binding_hash().unwrap());
    let completed = outcome(&expected, 3);
    // The outcome is written by the query writer; wait for its answer.
    archive
        .writer
        .archive()
        .finish_query_run(completed.clone())
        .unwrap()
        .recv()
        .unwrap()
        .unwrap();
    assert!(archive.writer.flush_rows().unwrap().errors.is_empty());
    let reader = pool.reader().unwrap();
    assert_eq!(
        reader.query_run_outcome(&expected.id).unwrap().unwrap(),
        completed
    );
    assert_eq!(reader.query_run(&expected.id).unwrap().unwrap(), expected);
    let position = reader.read_position().unwrap();
    drop(reader);
    let other = sample_object("sessions where since:8d");
    let conflicting = run(&other, run_label, 123_456, position.clone());
    let rejected = archive
        .writer
        .archive()
        .begin_query_run(Some(other.clone()), conflicting, None);
    assert!(
        matches!(rejected, Err(StoreError::Conflict(_))),
        "{rejected:?}"
    );
    let reader = pool.reader().unwrap();
    assert_eq!(reader.read_position().unwrap(), position);
    assert!(
        reader
            .query_object(&other.id.to_string())
            .unwrap()
            .is_none()
    );
    drop(reader);
    let mut contradictory = expected.clone();
    contradictory.id = run_id("contradictory-context");
    original_mut(&mut contradictory.binding)
        .replay
        .context
        .read_positions
        .insert("inputs".into(), "999".into());
    assert!(
        archive
            .writer
            .archive()
            .begin_query_run(None, contradictory, None)
            .is_err()
    );
    let mut conflicting = expected.clone();
    original_mut(&mut conflicting.binding)
        .query_options
        .fields
        .push("changed".into());
    assert!(
        archive
            .writer
            .archive()
            .begin_query_run(None, conflicting, None)
            .is_err()
    );
    let mut conflicting = completed.clone();
    conflicting.count = Some(4);
    assert!(
        archive
            .writer
            .archive()
            .finish_query_run(conflicting)
            .unwrap()
            .recv()
            .unwrap()
            .is_err()
    );
    let mut mismatched = completed.clone();
    mismatched.binding_hash = polylogue_model::BlobHash::of(b"another-binding");
    assert!(
        archive
            .writer
            .archive()
            .finish_query_run(mismatched)
            .unwrap()
            .recv()
            .unwrap()
            .is_err()
    );
}

#[test]
fn a_large_question_and_replay_body_survive_writer_restart_whole() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("archive");
    let text = format!(
        "sessions where title:\"{}\"",
        "synthetic-word ".repeat(3_000)
    );
    assert!(text.len() > 25_000);
    let object = sample_object(&text);
    let expected;
    {
        let (archive, _lock) = crate::Archive::open_or_create(&path).unwrap();
        let writer = crate::Writer::start(&archive).unwrap();
        writer.archive().query_object(object.clone(), None).unwrap();
        let pool = crate::ReadPool::open(&archive).unwrap();
        let mut binding = run(
            &object,
            "large-question",
            42,
            pool.reader().unwrap().read_position().unwrap(),
        );
        original_mut(&mut binding.binding).replay.original_text = text.clone();
        original_mut(&mut binding.binding)
            .query_options
            .self_session =
            Some(SessionId::parse(&format!("codex:{}", "synthetic-session".repeat(3000))).unwrap());
        original_mut(&mut binding.binding).presentation = ExecutionPresentation::Read {
            options: Default::default(),
            delivery: polylogue_model::read::ReadDelivery::Page,
            format: polylogue_model::read::Format::Json,
            page_budget: Some(Default::default()),
        };
        original_mut(&mut binding.binding).accepted_request = Some(
            serde_json::json!({"id":"caller".repeat(10000),"operation":"read","arguments":{"target":text}}),
        );
        writer
            .archive()
            .begin_query_run(None, binding.clone(), None)
            .unwrap();
        expected = binding;
    }
    let (archive, _lock) = crate::Archive::open_or_create(&path).unwrap();
    let pool = crate::ReadPool::open(&archive).unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(
        reader
            .query_object(&object.id.to_string())
            .unwrap()
            .unwrap(),
        object
    );
    assert_eq!(reader.query_run(&expected.id).unwrap().unwrap(), expected);
}

#[test]
fn result_output_schemas_require_the_kept_columns() {
    let archive = WriterArchive::new();
    let columns = vec![polylogue_query::Column {
        name: "title".into(),
        kind: polylogue_query::ColKind::Text,
        reference: None,
    }];
    let request = polylogue_model::user::UserRequest {
        id: "kept".into(),
        machine: "synthetic-machine".into(),
        at: Timestamp::from_unix_ms(1).unwrap(),
        authorship: Authorship { author: Author::Unattributed, via: Channel::Cli },
        write: polylogue_model::user::UserWrite::Save(Box::new(polylogue_model::user::Save {
            origin: None,
            name: None,
            query: "sessions | select title".into(),
            read_position: "synthetic-read".into(),
            rows_json: serde_json::json!({"unit":"sessions","columns":columns,"rows":[{"title":"synthetic"}]}).to_string(),
            denominator: None,
            watch: None,
            outcomes: None,
        })),
    };
    archive.writer.archive().user(request).unwrap();
    let mut bindings = polylogue_query::Bindings::default();
    bindings.saved_results.insert(
        "kept".into(),
        polylogue_query::SavedResultSource {
            output_metadata: Default::default(),
            shape: None,
            row_identity: false,
            unit: "sessions".into(),
            columns: columns.clone(),
            match_columns: vec![],
        },
    );
    let genuine = polylogue_query::plan::prepare("result:kept", &bindings)
        .unwrap()
        .query_object()
        .unwrap();
    bindings.saved_results.get_mut("kept").unwrap().columns[0].name = "invented".into();
    let forged = polylogue_query::plan::prepare("result:kept", &bindings)
        .unwrap()
        .query_object()
        .unwrap();
    assert_eq!(forged.id, genuine.id);
    assert!(
        archive
            .writer
            .archive()
            .query_object(forged.clone(), None)
            .is_err()
    );
    archive
        .writer
        .archive()
        .query_object(genuine.clone(), None)
        .unwrap();
    assert!(
        archive
            .writer
            .archive()
            .query_object(forged.clone(), None)
            .is_err()
    );
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    assert_eq!(
        pool.reader()
            .unwrap()
            .query_object(&genuine.id.to_string())
            .unwrap()
            .unwrap(),
        genuine
    );

    // Simulate a previously stored query with the same normal form but a
    // different stored result. Checking the proposed question alone passes.
    let db = crate::authored_records::test_db::writer(&archive.archive.paths);
    db.execute(
        "UPDATE queries.query SET definition=?1 WHERE hash=?2",
        params![pack(&forged).unwrap(), genuine.id.to_string()],
    )
    .unwrap();
    let before = archive.writer.archive().committed_position();
    let request = crate::fixture::authored::operator_request(
        "dependent".into(),
        polylogue_model::user::UserWrite::Save(Box::new(polylogue_model::user::Save {
            origin: None,
            name: Some("dependent".into()),
            query: "result:kept".into(),
            read_position: "synthetic-read".into(),
            rows_json: r#"{"unit":"sessions","columns":[],"rows":[]}"#.into(),
            denominator: Some("sessions".into()),
            watch: None,
            outcomes: None,
        })),
    );
    let result = archive.writer.archive().submit(
        crate::writer::CheckedRequest {
            request,
            scope: None,
            preparation: Some(crate::user_writes::PreparationContext::new(vec![])),
            parent: None,
        },
        None,
    );
    assert!(matches!(result, Err(StoreError::Conflict(_))), "{result:?}");
    assert_eq!(archive.writer.archive().committed_position(), before);
    assert!(
        archive
            .writer
            .archive()
            .committed_for("dependent")
            .unwrap()
            .is_none()
    );
}

#[test]
fn executed_selection_records_its_clock_resolution_and_read_context() {
    let archive = WriterArchive::new();
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let expected;
    {
        let reader = pool.reader().unwrap();
        let options = polylogue_query::Options {
            page_size: Some(20),
            random_seed: Some(91),
            ..crate::fixture::options::query_options(
                "2026-10-29T12:00:00.123456789Z",
                "Europe/Warsaw",
                4,
                &[],
            )
        };
        let text = "sessions where since:7d";
        let selection = reader.prepare_query_selection(text, &options).unwrap();
        let object = selection.query_object().unwrap();
        let read_position = reader.read_position().unwrap();
        archive
            .writer
            .archive()
            .query_object(object.clone(), None)
            .unwrap();
        let mut count = 0;
        reader
            .visit_selection::<crate::StoreError>(
                &selection,
                crate::read::VisitFrom::First,
                None,
                |_| {
                    count += 1;
                    Ok(std::ops::ControlFlow::Continue(()))
                },
            )
            .unwrap();
        assert_eq!(count, 0);
        let context = selection.cursor_context();
        assert!(context.resolved_times.is_empty());
        assert!(context.versions.contains_key("resolved_times"));
        let mut execution = run(&object, "execution", 1, read_position);
        execution.at = Timestamp::from_unix_ns(options.clock.now.as_nanosecond()).unwrap();
        let original = execution.binding.original().unwrap();
        let binding = selection
            .execution_binding(
                original.query_options.clone(),
                ExecutionPresentation::Query,
                original.accepted_request.clone(),
            )
            .unwrap();
        assert!(!binding.replay.context.resolved_times.is_empty());
        assert_eq!(binding.replay.context.clock, options.clock.wire());
        assert_eq!(binding.replay.context.random_seed, 91);
        assert_eq!(
            binding.replay.context.read_positions,
            context.read_positions
        );
        assert_eq!(binding.replay.access_fingerprint, None);
        assert_eq!(binding.replay.original_text, text);
        let restored = polylogue_query::plan::rerun_binding(&binding.replay).unwrap();
        assert_eq!(restored.query_id(), object.id);
        assert_eq!(restored.query_object().unwrap(), object);
        let rerun_options = crate::query::execute::options_from_snapshot(
            &binding.query_options,
            options.clock.clone(),
            binding.replay.context.random_seed,
            None,
        );
        let rerun_program = reader.lower_plan(&restored, &rerun_options).unwrap();
        assert_eq!(
            rerun_program.resolved_times,
            selection.program().resolved_times
        );

        crate::query::continuation::check_resolved_times(
            context,
            &binding.replay.context.resolved_times,
        )
        .unwrap();
        execution.binding = RunBinding::Original {
            execution: Box::new(binding),
        };
        archive
            .writer
            .archive()
            .begin_query_run(None, execution.clone(), None)
            .unwrap();
        archive
            .writer
            .archive()
            .finish_query_run(outcome(&execution, count))
            .unwrap()
            .recv()
            .unwrap()
            .unwrap();
        expected = execution;
    }
    let stored = pool
        .reader()
        .unwrap()
        .query_run(&expected.id)
        .unwrap()
        .unwrap();
    assert_eq!(stored, expected);
}

#[test]
fn recorded_span_read_keeps_the_canonical_run_and_binding_hashes() {
    use polylogue_model::BlobHash;
    use serde_json::json;

    let archive = WriterArchive::new();
    let object = sample_object("messages");
    archive
        .writer
        .archive()
        .query_object(object.clone(), None)
        .unwrap();
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let mut execution = run(
        &object,
        "span-read",
        1,
        pool.reader().unwrap().read_position().unwrap(),
    );
    let inputs = original_mut(&mut execution.binding);
    inputs.query_options.references = Some(vec![
        polylogue_model::Reference::parse("span:message:codex:synthetic#c=1-3").unwrap(),
    ]);
    inputs.accepted_request = Some(json!({
        "operation": "rows",
        "arguments": {
            "selection": "span:message:codex:synthetic#c=1-3",
            "steps": [{"verb":"read","view":"transcript","format":"json"}]
        }
    }));
    let mut recorded = serde_json::to_value(execution).unwrap();
    recorded["binding"]["execution"]["presentation"] = json!({
        "kind": "read",
        "options": {"view":"transcript"},
        "delivery": "page",
        "format": "json",
        "page_budget": {"items":50,"tokens":4000,"bytes":21000}
    });
    let run: QueryRun = serde_json::from_value(recorded.clone()).unwrap();
    archive
        .writer
        .archive()
        .begin_query_run(None, run.clone(), None)
        .unwrap();
    let stored = pool.reader().unwrap().query_run(&run.id).unwrap().unwrap();
    let run_domain = "polylogue-query-run-begin-v1";
    let binding_domain = "polylogue-execution-binding-v1";
    let bytes = canonical_json::canonical_bytes(run_domain, &recorded).unwrap();
    assert_eq!(
        canonical_json::canonical_bytes(run_domain, &stored).unwrap(),
        bytes
    );
    assert_eq!(stored.record_hash().unwrap(), BlobHash::of(&bytes));
    let bytes =
        canonical_json::canonical_bytes(binding_domain, &recorded["binding"]["execution"]).unwrap();
    assert_eq!(stored.binding_hash().unwrap(), BlobHash::of(&bytes));

    recorded["binding"]["execution"]["presentation"]["direct_source"] = json!({"kind":"native"});
    assert!(
        serde_json::from_value::<QueryRun>(recorded)
            .unwrap_err()
            .to_string()
            .contains("unknown field")
    );
}

#[test]
fn object_run_has_no_question_and_query_run_cannot_omit_one() {
    use polylogue_model::query_objects::ObjectExecutionBinding;
    let object = sample_object("sessions");
    let position = ReadPosition {
        index_instance: "synthetic".into(),
        index: 1,
        inputs: 1,
        authored: 1,
        queries: 1,
    };
    let mut original = run(&object, "query", 1, position.clone());
    assert!(validate_run(&original).is_ok());
    original.query_id = None;
    assert!(validate_run(&original).is_err());
    let mut object_run = run(&object, "object", 1, position);
    object_run.query_id = None;
    object_run.binding = RunBinding::OriginalObject {
        execution: Box::new(ObjectExecutionBinding {
            reference: polylogue_model::Reference::Request("accepted:opaque@#..id".into()),
            content_hash: polylogue_model::BlobHash::of(b"stored original record and source"),
            access_fingerprint: None,
            versions: Default::default(),
            presentation: ExecutionPresentation::Read {
                options: Default::default(),
                delivery: polylogue_model::read::ReadDelivery::Stream,
                format: polylogue_model::read::Format::Jsonl,
                page_budget: None,
            },
            accepted_request: None,
        }),
    };
    validate_run(&object_run).unwrap();
    let conn = crate::authored_records::test_db::archive();
    apply_run(&conn, &object_run, 1).unwrap();
    assert_eq!(
        conn.query_row("SELECT count(*) FROM queries.query", [], |row| row
            .get::<_, i64>(0))
            .unwrap(),
        0
    );
    let stored: (Option<String>, String) = conn
        .query_row(
            "SELECT query,query_reference FROM queries.query_run",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    assert_eq!(stored, (None, "request:accepted:opaque@#..id".into()));
    let mut invalid = object_run.clone();
    invalid.query_id = Some(object.id);
    assert!(validate_run(&invalid).is_err());
    let fetched = lookup_run(&conn, &object_run.id).unwrap().unwrap();
    assert_eq!(fetched, object_run);
}

#[test]
fn query_commit_positions_share_the_source_cursor() {
    let archive = WriterArchive::new();
    let reads = crate::ReadPool::open(&archive.archive).unwrap();
    let subscription = archive.writer.completion_commits();
    let first = sample_object("sessions");
    let before = reads.reader().unwrap().read_position().unwrap();
    archive
        .writer
        .archive()
        .query_object(first.clone(), None)
        .unwrap();
    subscription.try_recv().unwrap();
    let reader = reads.reader().unwrap();
    let after = reader.read_position().unwrap();
    assert!(after.queries > before.queries);
    drop(reader);
    // A repeat keeps its first position and emits no new commit cue.
    archive
        .writer
        .archive()
        .query_object(first.clone(), None)
        .unwrap();
    assert!(matches!(
        subscription.try_recv(),
        Err(std::sync::mpsc::TryRecvError::Empty)
    ));
    assert_eq!(reads.reader().unwrap().read_position().unwrap(), after);
    let conn = Connection::open(archive.archive.paths.queries_db()).unwrap();
    assert_eq!(
        conn.query_row(
            "SELECT commit_number FROM query WHERE hash=?1",
            [first.id.to_string()],
            |row| row.get::<_, i64>(0)
        )
        .unwrap(),
        after.queries
    );
    conn.execute_batch("CREATE TRIGGER stop_query BEFORE INSERT ON query BEGIN SELECT raise(ABORT,'stop query'); END").unwrap();
    let second = sample_object("messages");
    let error = archive
        .writer
        .archive()
        .query_object(second.clone(), None)
        .unwrap_err();
    assert!(
        matches!(&error,StoreError::Sqlite(rusqlite::Error::SqliteFailure(code,Some(message))) if code.extended_code==rusqlite::ffi::SQLITE_CONSTRAINT_TRIGGER && message=="stop query"),
        "{error:?}"
    );
    assert_eq!(reads.reader().unwrap().read_position().unwrap(), after);
    assert!(matches!(
        subscription.try_recv(),
        Err(std::sync::mpsc::TryRecvError::Empty)
    ));
    conn.execute_batch("DROP TRIGGER stop_query").unwrap();
    archive
        .writer
        .archive()
        .query_object(second.clone(), None)
        .unwrap();
    subscription.try_recv().unwrap();
    let reader = reads.reader().unwrap();
    assert_eq!(
        conn.query_row(
            "SELECT commit_number FROM query WHERE hash=?1",
            [second.id.to_string()],
            |row| row.get::<_, i64>(0)
        )
        .unwrap(),
        reader.read_position().unwrap().queries
    );
}

#[test]
fn composition_edges_are_read_from_the_stored_source() {
    let archive = WriterArchive::new();
    let mut bindings = polylogue_query::Bindings::default();
    let definition =
        polylogue_query::plan::prepare("sessions where title:focus", &bindings).unwrap();
    bindings
        .add_saved("focus", &definition, "revision-one", "definition-root")
        .unwrap();
    let object = polylogue_query::plan::prepare("query:focus", &bindings)
        .unwrap()
        .query_object()
        .unwrap();
    assert!(
        object
            .edges
            .iter()
            .any(|edge| matches!(edge, QueryEdge::Saved { .. }))
    );
    archive
        .writer
        .archive()
        .query_object(object.clone(), None)
        .unwrap();
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let mut expected = object.edges.clone();
    expected.sort_by_key(|edge| serde_json::to_string(edge).unwrap());
    let mut stored = pool
        .reader()
        .unwrap()
        .query_object(&object.id.to_string())
        .unwrap()
        .unwrap()
        .edges;
    stored.sort_by_key(|edge| serde_json::to_string(edge).unwrap());
    assert_eq!(stored, expected);
}

#[test]
fn question_saved_before_first_run_is_pre_registered() {
    let archive = WriterArchive::new();
    let pool = archive.reads().unwrap();
    let plan =
        polylogue_query::plan::prepare("sessions", &polylogue_query::Bindings::default()).unwrap();
    let object = plan.query_object().unwrap();
    let witness = archive.restore_saved_query("population", &plan);
    let position = pool.reader().unwrap().read_position().unwrap();
    let begin = |id, at| {
        archive
            .writer
            .archive()
            .begin_query_run(
                Some(object.clone()),
                run(&object, id, at, position.clone()),
                None,
            )
            .unwrap()
    };
    begin("later", 12);
    let at = Timestamp::from_unix_ms(20).unwrap();
    let observed = pool.reader().unwrap().registration(object.id, at).unwrap();
    assert_eq!(
        observed.registered_by.as_ref().unwrap().to_string(),
        format!("annotation:{witness}@{witness}")
    );
    assert!(observed.pre_registered());
    let unrelated = sample_object("messages");
    assert!(
        !pool
            .reader()
            .unwrap()
            .registration(unrelated.id, at)
            .unwrap()
            .pre_registered()
    );
    begin("first", 1);
    assert!(
        !pool
            .reader()
            .unwrap()
            .registration(object.id, at)
            .unwrap()
            .pre_registered()
    );
}

/// A question first stored by a build whose catalog described a saved
/// source differently (a field's help reworded, as a later build may) is
/// the same question: storing it again keeps the first record and is no
/// conflict, so a later build can run it.
#[test]
fn a_question_stored_under_an_earlier_catalog_is_asked_again() {
    let mut bindings = polylogue_query::Bindings::default();
    let saved = polylogue_query::plan::prepare("sessions where title:focus", &bindings).unwrap();
    bindings
        .add_saved("focus", &saved, "revision", "root")
        .unwrap();
    let current = polylogue_query::plan::prepare("query:focus | limit 5", &bindings)
        .unwrap()
        .query_object()
        .unwrap();
    assert!(!current.source_outputs.is_empty());
    let mut earlier = current.clone();
    for output in &mut earlier.source_outputs {
        for field in &mut output.schema.fields {
            field.help = format!("{} (as an earlier build put it)", field.help);
        }
    }
    let conn = crate::authored_records::test_db::archive();
    assert_eq!(apply_object(&conn, &earlier, 1).unwrap(), None);
    assert_eq!(apply_object(&conn, &current, 2).unwrap(), None);
    let stored: Vec<u8> = conn
        .query_row(
            "SELECT definition FROM queries.query WHERE hash=?1",
            [current.id.to_string()],
            |row| row.get(0),
        )
        .unwrap();
    let stored: QueryObject = crate::encoding::unpack_json(&stored).unwrap();
    assert_eq!(stored, earlier);
}
