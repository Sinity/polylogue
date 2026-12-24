//! The actual two writers, with no daemon run that could pre-store a question.
use super::*;
use crate::fault::{self, Action};
use crate::query_objects::tests::{outcome, run, sample_object};
use crate::user_writes::PreparationContext;
use std::time::Duration;

struct Store {
    writer: ArchiveWriter,
    db: Connection,
    archive: Archive,
    _lock: crate::archive::ArchiveLock,
    _root: tempfile::TempDir,
}

impl Store {
    fn new(authored: u64, queries: u64) -> Self {
        let root = tempfile::tempdir().unwrap();
        let (archive, lock) = Archive::open_or_create(root.path()).unwrap();
        for (schema, count) in [
            (ArchiveSchema::Authored, authored),
            (ArchiveSchema::Queries, queries),
        ] {
            let mut conn = crate::archive::open_archive_writer(&archive, schema).unwrap();
            let tx = conn.transaction().unwrap();
            for _ in 0..count {
                crate::archive::bump_file_counter(&tx, schema).unwrap();
            }
            tx.commit().unwrap();
        }
        let db = crate::authored_records::test_db::writer(&archive.paths);
        let writer = ArchiveWriter::start(&archive, Default::default()).unwrap();
        Self {
            writer,
            db,
            archive,
            _lock: lock,
            _root: root,
        }
    }

    fn check(&self, authored: u64, queries: u64, definitions: u64, saves: u64) {
        let position = Position {
            inputs: 0,
            authored,
            queries,
        };
        assert_eq!(self.writer.sender().committed_position(), position);
        assert_eq!(crate::source::pin(&self.db).unwrap(), position);
        for (table, expected) in [
            ("queries.query", definitions),
            ("authored.request", saves),
            ("authored.annotation", saves),
            ("authored.saved_result", saves),
            ("authored.saved_result_row", saves * 2),
        ] {
            let count: u64 = self
                .db
                .query_row(&format!("SELECT count(*) FROM {table}"), [], |row| {
                    row.get(0)
                })
                .unwrap();
            assert_eq!(count, expected, "{table}");
        }
    }

    fn queue(&self, request: CheckedRequest) -> Receiver<WriteOutcome> {
        let SubmitOutcome::Committing(reply) = self.writer.sender().try_submit(request).unwrap()
        else {
            panic!("fresh writer queue was full");
        };
        reply
    }

    fn save(&self) -> CheckedRequest {
        self.question("sessions where repo:sample", "sessions")
    }

    fn question(&self, text: &str, denominator: &str) -> CheckedRequest {
        CheckedRequest {
            request: crate::fixture::authored::operator_request(
                "kept".into(),
                UserWrite::Save(Box::new(polylogue_model::user::Save {
                    origin: None,
                    name: Some("focus".into()),
                    query: text.into(),
                    denominator: Some(denominator.into()),
                    rows_json: r#"{"unit":"sessions","columns":[],"rows":[{},{}]}"#.into(),
                    read_position: "{}".into(),
                    watch: None,
                    outcomes: None,
                })),
            ),
            parent: None,
            scope: Some(self.archive.scope_token().unwrap()),
            preparation: Some(PreparationContext::new(vec!["codex".into()])),
        }
    }
}

#[test]
fn siblings_commit_once_and_a_disconnected_caller_recovers_the_original_receipt() {
    let store = Store::new(41, 71);
    fault::arm("write.source_pinned", "kept", Action::Record, 0, 2);
    drop(store.queue(store.save()));
    let sender = store.writer.sender();
    let mut retry = store.save();
    retry.preparation = None;
    let recovered = sender.submit(retry, None).unwrap();
    assert!(recovered.outcome.outcome.repeat);
    assert_eq!(fault::recorded("write.source_pinned").len(), 1);
    let original = sender.committed_for("kept").unwrap().unwrap();
    let UserWrite::Save(original) = original.request.write else {
        panic!("the receipt must be a Save");
    };
    assert_eq!(recovered.outcome.save, original.outcomes);
    assert_eq!(original.outcomes.unwrap().saved_rows.rows, 2);
    assert_eq!(recovered.position.authored, 42);
    store.check(42, 72, 2, 1);
    let positions = store
        .db
        .prepare("SELECT commit_number FROM queries.query")
        .unwrap()
        .query_map([], |row| row.get::<_, i64>(0))
        .unwrap()
        .collect::<rusqlite::Result<Vec<_>>>()
        .unwrap();
    assert_eq!(positions, [72, 72]);
    let mut changed = store.save();
    changed.request.machine = "another-machine".into();
    assert!(matches!(
        sender.submit(changed, None),
        Err(StoreError::Conflict(_))
    ));
    store.check(42, 72, 2, 1);
}

#[test]
fn a_refused_step_binding_publishes_neither_questions_nor_child_receipt() {
    let store = Store::new(40, 71);
    let sender = store.writer.sender();
    sender.user(crate::fixture::authored::operator_request("line".into(), UserWrite::ResolveLine {
        request: serde_json::json!({"operation":"rows", "arguments":{"steps":[{"verb":"save"}]}}),
        session: None,
        resolved: None,
        retained: None,
    })).unwrap();
    let step = polylogue_model::authored::LineStep {
        line: "line".into(),
        ordinal: 1,
    };
    let submit = || {
        let mut child = store.save();
        child.request.id = step.request_id();
        sender.submit_step(child.map_write(StepWrite::Ready), step.clone())
    };
    store
        .db
        .execute_batch(
            "CREATE TRIGGER authored.reject_binding BEFORE INSERT ON line_step_receipt
        BEGIN SELECT RAISE(ABORT,'refused binding'); END;",
        )
        .unwrap();
    let error = submit().unwrap_err();
    assert!(error.to_string().contains("refused binding"), "{error:?}");
    assert!(sender.committed_for(&step.request_id()).unwrap().is_none());
    assert_eq!(
        sender.committed_position(),
        Position {
            inputs: 0,
            authored: 41,
            queries: 71
        }
    );
    store
        .db
        .execute_batch("DROP TRIGGER authored.reject_binding")
        .unwrap();
    let accepted = submit().unwrap();
    assert_eq!(
        accepted.position,
        Position {
            inputs: 0,
            authored: 42,
            queries: 72
        }
    );
    let replay = submit().unwrap();
    assert!(replay.outcome.outcome.repeat);
    assert_eq!(replay.outcome.save, accepted.outcome.save);
    assert_eq!(sender.committed_position(), accepted.position);
}

#[test]
fn failure_on_second_definition_rolls_back_both_files() {
    let store = Store::new(41, 71);
    fault::arm("write.definition", "", Action::Fail, 1, 1);
    let result = store.writer.sender().submit(store.save(), None);
    assert!(matches!(result, Err(StoreError::Io(_))), "{result:?}");
    store.check(41, 71, 0, 0);
}

fn reset_while_waiting(schema: ArchiveSchema, expected: u64) {
    let store = Store::new(41, 71);
    fault::arm(
        "write.before_publication",
        schema.name(),
        Action::Hold,
        0,
        1,
    );
    fault::arm(
        "write.wait_snapshot_lock",
        schema.name(),
        Action::Record,
        0,
        1,
    );
    let reply = store.queue(store.save());
    fault::wait_held();
    let lock = crate::snapshot_lock::hold(&store.archive.paths).unwrap();
    fault::release();
    fault::wait_recorded("write.wait_snapshot_lock");
    store.archive.state.scope.begin_reset().unwrap();
    store.archive.state.scope.finish_reset();
    drop(lock);
    let result = reply.recv_timeout(Duration::from_secs(10)).unwrap();
    assert!(
        matches!(result, Err(StoreError::ScopeChanged)),
        "{result:?}"
    );
    store.check(41, expected, (expected - 71) * 2, 0);
    let retry = store.writer.sender().submit(store.save(), None).unwrap();
    assert!(!retry.outcome.outcome.repeat);
    store.check(42, 72, 2, 1);
}

#[test]
fn reset_while_the_query_writer_waits_for_publication_refuses_the_batch() {
    reset_while_waiting(ArchiveSchema::Queries, 71);
}

#[test]
fn reset_after_query_ack_leaves_only_the_closed_batch_until_retry() {
    reset_while_waiting(ArchiveSchema::Authored, 72);
}

#[test]
fn replacement_without_an_epoch_reset_invalidates_the_supplying_index() {
    let store = Store::new(0, 0);
    let replacement = store.archive.prepare_replacement().unwrap();
    let ready = store
        .archive
        .prepare_selection(replacement.clone(), Position::default())
        .unwrap()
        .unwrap();
    let scope = store.archive.scope_token().unwrap();
    fault::arm("write.before_definitions", "kept", Action::Hold, 0, 1);
    let reply = store.queue(store.save());
    fault::wait_held();
    let selection = store.archive.select_ready(&replacement, ready, None, || {});
    fault::release();
    assert!(matches!(
        selection.unwrap(),
        crate::archive::index_build::Selection::Selected(Ok(()))
    ));
    scope.check().unwrap();
    assert!(matches!(
        reply.recv_timeout(Duration::from_secs(10)).unwrap(),
        Err(StoreError::ScopeChanged)
    ));
    store.check(0, 0, 0, 0);
}

#[test]
fn stop_before_query_commit_refuses_the_pending_authored_write() {
    let store = Store::new(41, 71);
    fault::arm("write.before_definitions", "kept", Action::Hold, 0, 1);
    let reply = store.queue(store.save());
    fault::wait_held();
    store.writer.sender().close();
    fault::release();
    assert!(matches!(
        reply.recv_timeout(Duration::from_secs(10)).unwrap(),
        Err(StoreError::WriterGone)
    ));
    store.check(41, 71, 0, 0);
}

#[test]
fn stop_during_query_sync_drains_the_owned_save_before_shutdown() {
    let store = Store::new(41, 71);
    fault::arm("write.archive_sync", "", Action::Hold, 0, 1);
    let reply = store.queue(store.save());
    fault::wait_held();
    store.writer.sender().close();
    let pending = reply.try_recv();
    fault::release();
    assert!(matches!(pending, Err(std::sync::mpsc::TryRecvError::Empty)));
    reply
        .recv_timeout(Duration::from_secs(10))
        .unwrap()
        .unwrap();
    store.check(42, 72, 2, 1);
}

#[test]
fn query_sync_failure_disconnects_the_batch_and_refuses_the_authored_write() {
    let store = Store::new(41, 71);
    fail_next_sync();
    let reply = store
        .queue(store.save())
        .recv_timeout(Duration::from_secs(10))
        .unwrap();
    assert!(
        matches!(reply, Err(StoreError::StorageFailed(_))),
        "{reply:?}"
    );
    assert!(
        crate::authored_records::stored_request(&store.db, "kept")
            .unwrap()
            .is_none()
    );
    assert_eq!(
        crate::source::commit_number(&store.db, ArchiveSchema::Authored).unwrap(),
        41
    );
    assert_refused_start(&store.archive, ArchiveSchema::Queries);
}

const FIRST: &str = "sessions | limit 27438";
const SECOND: &str = "sessions | limit 90630";
const PREFIX: &str = "query:de3cc785";

#[test]
fn a_stored_and_an_earlier_pending_question_make_the_prefix_ambiguous() {
    let store = Store::new(0, 0);
    let sender = store.writer.sender();
    let stored = sample_object(FIRST);
    let exact = format!("query:{}", stored.id);
    sender.query_objects(vec![stored], None).unwrap();
    let error = sender
        .submit(store.question(SECOND, PREFIX), None)
        .unwrap_err();
    assert_eq!(error.code(), polylogue_model::Code::Ambiguous);
    store.check(0, 1, 1, 0);
    sender.submit(store.question(SECOND, &exact), None).unwrap();
    store.check(1, 2, 3, 1);
}

#[test]
fn a_later_matching_denominator_cannot_rebind_the_accepted_question() {
    let store = Store::new(0, 0);
    let sender = store.writer.sender();
    sender
        .query_objects(vec![sample_object(FIRST)], None)
        .unwrap();
    sender.submit(store.question(PREFIX, SECOND), None).unwrap();
    store.check(1, 2, 3, 1);
}

#[test]
fn concurrent_history_does_not_rebind_a_prefix_or_wait_for_the_authored_writer() {
    let store = Store::new(0, 0);
    let sender = store.writer.sender();
    let first = sample_object(FIRST);
    sender.query_objects(vec![first.clone()], None).unwrap();
    let pool = crate::ReadPool::open(&store.archive).unwrap();
    let position = pool.reader().unwrap().read_position().unwrap();
    let second = sample_object(SECOND);
    let recorded = run(&second, "concurrent", 100, position.clone());
    let detached = run(&second, "detached", 200, position);
    fault::arm("write.source_pinned", "kept", Action::Hold, 0, 1);
    let reply = store.queue(store.question(PREFIX, "sessions"));
    fault::wait_held();
    let recorded_id = recorded.id.clone();
    let detached_id = detached.id.clone();
    let handoff = sender.clone();
    let (send, wait) = sync_channel(1);
    let history = std::thread::spawn(move || {
        let result = (|| -> Result<()> {
            handoff.reserve_history()?.record(
                vec![second],
                recorded.clone(),
                outcome(&recorded, 3),
            )?;
            handoff
                .finish_query_run(outcome(&detached, 7))?
                .recv()
                .unwrap()?;
            handoff.begin_query_run(vec![], detached, None)
        })();
        send.send(result).unwrap();
    });
    let completed = wait.recv_timeout(Duration::from_secs(10));
    fault::release();
    history.join().unwrap();
    completed.unwrap().unwrap();
    reply
        .recv_timeout(Duration::from_secs(10))
        .unwrap()
        .unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(
        reader
            .query_run_outcome(&recorded_id)
            .unwrap()
            .unwrap()
            .count,
        Some(3)
    );
    assert_eq!(
        reader
            .query_run_outcome(&detached_id)
            .unwrap()
            .unwrap()
            .count,
        Some(7)
    );
    let saved = reader.query_object(&first.id.to_string()).unwrap().unwrap();
    assert_eq!(saved, first);
    let dependencies: Vec<String> = store
        .db
        .prepare("SELECT depends_on FROM queries.query_dependency")
        .unwrap()
        .query_map([], |row| row.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    assert_eq!(dependencies, [format!("query:{}", first.id)]);
    assert_eq!(sender.committed_position().authored, 1);
}
