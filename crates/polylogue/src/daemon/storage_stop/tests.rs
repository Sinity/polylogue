use super::*;
use crate::daemon::phase::{path as phase_path, publish};
use polylogue_store::storage_failure::StorageFailure;

fn failure(root: &Path) -> StorageFailure {
    StorageFailure {
        path: root.join("archive.db-wal"),
        message: "Input/output error (os error 5)".into(),
        errno: Some(5),
    }
}

#[test]
fn a_remembered_failure_refuses_this_boot_and_names_the_file_and_errno() {
    let root = tempfile::tempdir().unwrap();
    let path = phase_path(&root.path().join("daemon.sock"));
    assert!(previous(&path).is_ok());
    publish(
        &path,
        Phase::StoppedForStorage {
            failure: failure(root.path()).to_string(),
        },
    )
    .unwrap();
    let stopped = previous(&path).expect_err("the failure is kept for this boot");
    assert!(stopped.0.contains("archive.db-wal"), "{}", stopped.0);
    assert!(stopped.0.contains("errno 5"), "{}", stopped.0);
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_failure_from_another_boot_does_not_refuse() {
    let root = tempfile::tempdir().unwrap();
    let path = phase_path(&root.path().join("daemon.sock"));
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let record = super::super::phase::Record {
        phase: Phase::StoppedForStorage {
            failure: failure(root.path()).to_string(),
        },
        process: polylogue_model::live::ProcessIdentity {
            boot: "another-boot".into(),
            pid: std::process::id(),
            start: 1,
        },
    };
    std::fs::write(&path, serde_json::to_vec(&record).unwrap()).unwrap();
    assert!(previous(&path).is_ok());
    std::fs::remove_file(path).unwrap();
}

/// Only a missing record means no failure: one that cannot be read may hide
/// a failure of this boot.
#[test]
fn an_unreadable_record_refuses_to_start() {
    let root = tempfile::tempdir().unwrap();
    let path = phase_path(&root.path().join("daemon.sock"));
    // A directory in the record's place cannot be read.
    std::fs::create_dir_all(&path).unwrap();
    let stopped = previous(&path).expect_err("an unreadable record refuses");
    assert!(stopped.0.contains("could not be read"), "{}", stopped.0);
}

/// The writer's failed sync reaches the daemon as a worker failure, which
/// stops it; the failure names the archive's log.
#[test]
fn a_failed_register_sync_stops_the_daemon_and_names_the_log() {
    use polylogue_model::user::UserWrite;
    let daemon = crate::test_daemon::start("synthetic");
    let mut events = daemon.worker_events();
    polylogue_store::fault::arm(
        "write.archive_sync",
        "",
        polylogue_store::fault::Action::Fail,
        0,
        1,
    );
    let context = daemon
        .daemon
        .operation_context(&polylogue_reading::operation::Context::worker_authorship(
            "storage-test",
        ))
        .unwrap();
    let write = UserWrite::Assert {
        annotations: vec![polylogue_model::annotation::NewAnnotation {
            kind: polylogue_model::annotation::AnnotationKind::Signal,
            key: Some("storage-test".into()),
            value: Some(serde_json::json!({"name": "storage-test", "query": "sessions"})),
            valid_until: None,
            links: vec![],
        }],
    };
    let writes = &daemon.daemon.writer();
    // The write commits, its sync fails, and the writer stops before
    // answering: the caller hears of the failed sync, not of a stop.
    let answer = writes
        .archive()
        .user(context.invocation().request("storage-test".into(), write));
    assert!(
        matches!(answer, Err(polylogue_store::StoreError::StorageFailed(_))),
        "{answer:?}"
    );
    let stopped = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap()
        .block_on(async {
            loop {
                if let Some(reason) = *events.borrow_and_update() {
                    return reason;
                }
                events.changed().await.unwrap();
            }
        });
    assert_eq!(stopped, "the register failed a disk sync");
    let failure = polylogue_store::storage_failure::recorded().unwrap();
    assert!(
        failure.path.ends_with("archive/authored.db-wal"),
        "{failure}"
    );
    polylogue_store::fault::clear();
}
