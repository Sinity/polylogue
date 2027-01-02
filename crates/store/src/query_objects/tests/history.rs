use super::*;

#[test]
fn recorded_run_checks_both_identities_and_keeps_a_pending_beginning() {
    let beginning = run(
        &sample_object("sessions"),
        "listing",
        1,
        ReadPosition {
            index_instance: "synthetic".into(),
            index: 1,
            inputs: 1,
            authored: 1,
            queries: 1,
        },
    );
    let mut completed = outcome(&beginning, 3);
    let mut row = RunRow {
        binding_hash: completed.binding_hash.to_string(),
        run_hash: completed.run_hash.to_string(),
        begin_record: Some(crate::encoding::pack_json(&beginning).unwrap()),
        outcome_record: None,
    };
    let id = beginning.id.as_str();
    assert_eq!(row.records(id).unwrap(), (Some(beginning.clone()), None));
    let other = run_id("other");
    assert!(row.records(other.as_str()).is_err());
    // Matching binding and run hashes alone do not authenticate the outcome's ID.
    completed.run = other;
    row.outcome_record = Some(crate::encoding::pack_json(&completed).unwrap());
    assert!(row.records(id).is_err());
}

#[test]
fn completed_history_acknowledges_one_committed_record() {
    let archive = WriterArchive::new();
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let object = sample_object("sessions");
    let expected = run(
        &object,
        "acknowledged-history",
        123,
        pool.reader().unwrap().read_position().unwrap(),
    );
    let completed = outcome(&expected, 3);
    let sender = archive.writer.sender();
    let pause = crate::fault::pause("write.user_queued", expected.id.as_str());
    let slot = sender.archive().reserve_history().unwrap();
    let limit = crate::read::limit::ReadLimit::without_deadline(Default::default());
    let recorded = std::thread::scope(|scope| {
        let (reply, result) = std::sync::mpsc::channel();
        let (write_object, write_run, write_outcome) =
            (object.clone(), expected.clone(), completed.clone());
        let writer_limit = limit.clone();
        scope.spawn(move || {
            reply
                .send(
                    writer_limit
                        .scope(|| slot.record(vec![write_object], write_run, write_outcome)),
                )
                .unwrap();
        });
        pause.wait().unwrap();
        let phase_while_blocked = limit.stage();
        assert!(matches!(
            result.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Empty)
        ));
        let reader = pool.reader().unwrap();
        assert!(
            reader
                .query_object(&object.id.to_string())
                .unwrap()
                .is_none()
        );
        assert!(reader.query_run(&expected.id).unwrap().is_none());
        assert!(reader.query_run_outcome(&expected.id).unwrap().is_none());
        drop(reader);
        pause.release();
        assert_eq!(phase_while_blocked, Some("query history acknowledgement"));
        result.recv().unwrap()
    });
    recorded.unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(
        reader
            .query_object(&object.id.to_string())
            .unwrap()
            .unwrap(),
        object
    );
    assert_eq!(
        reader.recorded_run(&expected.id).unwrap(),
        (Some(expected), Some(completed))
    );
}

#[test]
fn conflicting_history_rolls_back_its_question_and_run() {
    let archive = WriterArchive::new();
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let object = sample_object("sessions where since:7d");
    let expected = run(
        &object,
        "conflicting-history",
        123,
        pool.reader().unwrap().read_position().unwrap(),
    );
    let completed = outcome(&expected, 3);
    let mut previous = completed.clone();
    previous.binding_hash = polylogue_model::BlobHash::of(b"a different accepted binding");
    archive
        .writer
        .archive()
        .finish_query_run(previous.clone())
        .unwrap()
        .recv()
        .unwrap()
        .unwrap();
    assert!(
        archive
            .writer
            .archive()
            .reserve_history()
            .unwrap()
            .record(vec![object.clone()], expected.clone(), completed)
            .is_err()
    );
    let report = archive.writer.flush_rows().unwrap();
    assert!(
        report
            .errors
            .iter()
            .any(|error| error.subject.starts_with("query history")),
        "{:?}",
        report.errors
    );
    let reader = pool.reader().unwrap();
    assert!(
        reader
            .query_object(&object.id.to_string())
            .unwrap()
            .is_none()
    );
    assert!(reader.query_run(&expected.id).unwrap().is_none());
    assert_eq!(
        reader.query_run_outcome(&expected.id).unwrap().unwrap(),
        previous
    );
}

#[test]
fn idle_query_history_stays_in_the_log_and_survives_reopen_and_later_writes() {
    let archive = WriterArchive::new();
    let object = sample_object("sessions");
    let log = crate::index::file::with_suffix(&archive.archive.paths.queries_db(), "-wal");
    let record = |archive: &WriterArchive, id: &str| {
        let pool = crate::ReadPool::open(&archive.archive).unwrap();
        let run = run(
            &object,
            id,
            123,
            pool.reader().unwrap().read_position().unwrap(),
        );
        let done = outcome(&run, 3);
        archive
            .writer
            .archive()
            .reserve_history()
            .unwrap()
            .record(vec![object.clone()], run.clone(), done.clone())
            .unwrap();
        (run, done)
    };
    let first = record(&archive, "before-idle");
    let frames = std::fs::read(&log).unwrap();
    assert!(!frames.is_empty());
    std::thread::sleep(crate::archive::IDLE_AFTER + std::time::Duration::from_millis(500));
    assert!(std::fs::read(&log).unwrap() == frames);
    let archive = archive.reopen_after(|_| {});
    let second = record(&archive, "after-idle");
    let archive = archive.reopen_after(|_| {});
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let reader = pool.reader().unwrap();
    for (run, done) in [first, second] {
        assert_eq!(reader.query_run(&run.id).unwrap().unwrap(), run);
        assert_eq!(reader.query_run_outcome(&run.id).unwrap().unwrap(), done);
    }
}
