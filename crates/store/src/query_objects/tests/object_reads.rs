use super::*;
use crate::read::ObjectRecord;
use polylogue_model::Reference;

#[test]
fn run_objects_distinguish_missing_pending_and_complete_records() {
    let archive = WriterArchive::new();
    let object = sample_object("sessions");
    archive
        .writer
        .archive()
        .query_objects(vec![object.clone()], None)
        .unwrap();
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let position = pool.reader().unwrap().read_position().unwrap();
    let mut recorded = serde_json::to_value(run(&object, "object-run", 1, position)).unwrap();
    recorded["binding"]["execution"]["query_options"]["references"] = serde_json::json!([
        "message:codex:a%2E..codex:b%2E.c",
        "span:tool:ai-studio:head%23branch#call#part#u16=0-4",
        "span:alternate:r%231@v%232#3#b=0-1",
        "query:scope(repo=a%2Cb)",
        "result:kept%23source.matches",
    ]);
    let recorded_run_hash =
        canonical_json::canonical_hash("polylogue-query-run-begin-v1", &recorded).unwrap();
    let recorded_binding_hash = canonical_json::canonical_hash(
        "polylogue-execution-binding-v1",
        &recorded["binding"]["execution"],
    )
    .unwrap();
    let beginning: QueryRun = serde_json::from_value(recorded.clone()).unwrap();
    let target = Reference::parse(&format!("run:{}", beginning.id)).unwrap();
    assert!(matches!(
        pool.reader().unwrap().prepare_object_read(&target),
        Err(StoreError::NotFound(_))
    ));
    archive
        .writer
        .archive()
        .begin_query_run(vec![], beginning.clone(), None)
        .unwrap();
    let pending_hash = {
        let reader = pool.reader().unwrap();
        let prepared = reader.prepare_object_read(&target).unwrap();
        let ObjectRecord::Run(record) = prepared.record().unwrap() else {
            panic!("run object")
        };
        assert_eq!(record.run, beginning);
        assert_eq!(record.outcome, None);
        prepared.content_hash()
    };
    let completed = outcome(&beginning, 0);
    archive
        .writer
        .archive()
        .finish_query_run(completed.clone())
        .unwrap()
        .recv()
        .unwrap()
        .unwrap();
    let reader = pool.reader().unwrap();
    let prepared = reader.prepare_object_read(&target).unwrap();
    assert_ne!(prepared.content_hash(), pending_hash);
    let ObjectRecord::Run(record) = prepared.into_record().unwrap() else {
        panic!("run object")
    };
    assert_eq!(record.run, beginning);
    assert_eq!(serde_json::to_value(&record.run).unwrap(), recorded);
    assert_eq!(
        record.run.record_hash().unwrap().0,
        *recorded_run_hash.as_bytes()
    );
    assert_eq!(
        record.run.binding_hash().unwrap().0,
        *recorded_binding_hash.as_bytes()
    );
    assert_eq!(record.outcome, Some(completed));
}

#[test]
fn run_completion_without_its_beginning_is_incomplete() {
    let archive = WriterArchive::new();
    let object = sample_object("sessions");
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let position = pool.reader().unwrap().read_position().unwrap();
    let beginning = run(&object, "completion-before-begin", 1, position);
    archive
        .writer
        .archive()
        .finish_query_run(outcome(&beginning, 7))
        .unwrap()
        .recv()
        .unwrap()
        .unwrap();
    let reader = pool.reader().unwrap();
    assert!(
        matches!(reader.prepare_object_read(&Reference::Run(beginning.id)), Err(StoreError::ReferenceUnavailable {reason,..}) if reason == "the run completion is recorded but its beginning is unavailable")
    );
}

#[test]
fn run_object_read_checks_the_completion_identity() {
    let archive = WriterArchive::new();
    let object = sample_object("sessions");
    archive
        .writer
        .archive()
        .query_objects(vec![object.clone()], None)
        .unwrap();
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let position = pool.reader().unwrap().read_position().unwrap();
    let beginning = run(&object, "checked-object", 1, position);
    archive
        .writer
        .archive()
        .begin_query_run(vec![], beginning.clone(), None)
        .unwrap();
    let mut completion = outcome(&beginning, 1);
    archive
        .writer
        .archive()
        .finish_query_run(completion.clone())
        .unwrap()
        .recv()
        .unwrap()
        .unwrap();
    completion.binding_hash = polylogue_model::BlobHash::of(b"another binding");
    let conn = crate::archive::open_write(&archive.archive.paths.queries_db(), 1).unwrap();
    conn.execute(
        "UPDATE query_run SET outcome_record=?1 WHERE id=?2",
        rusqlite::params![
            crate::encoding::pack_json(&completion).unwrap(),
            beginning.id.as_str()
        ],
    )
    .unwrap();
    drop(conn);
    let reader = pool.reader().unwrap();
    assert!(
        matches!(reader.prepare_object_read(&Reference::Run(beginning.id)), Err(StoreError::StoredValue { column: None, reason }) if reason == "stored run completion belongs to another execution")
    );
}
