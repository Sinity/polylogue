use super::super::DaemonEnd;
use crate::daemon::server::ServeFailure;
use polylogue_store::storage_failure::StorageFailure;

fn failure() -> StorageFailure {
    StorageFailure {
        path: "/home/op/archive/archive.db-wal".into(),
        message: "Input/output error (os error 5)".into(),
        errno: Some(5),
    }
}

fn idle(errors: &[&str]) -> polylogue_engine::RunSummary {
    let mut summary = polylogue_engine::RunSummary::default();
    summary.work.errors = errors
        .iter()
        .map(|error| {
            polylogue_model::Failure::stated(
                "",
                polylogue_model::Cause::Environment,
                polylogue_model::Code::Io,
                *error,
            )
        })
        .collect();
    summary
}

/// Exit statuses of docs/operations.md: 0 clean stop, 1 a failed run or a
/// held lock, 74 storage failure, 78 refused archive, and a start that
/// failed for another reason by the failure table.
#[test]
fn each_way_a_run_ends_has_its_exit_status() {
    let ends = [
        (Ok(None), DaemonEnd::Stopped, 0),
        (Ok(Some(idle(&[]))), DaemonEnd::Idle { complete: true }, 0),
        (
            Ok(Some(idle(&["read input: synthetic"]))),
            DaemonEnd::Idle { complete: false },
            1,
        ),
        (
            Err(ServeFailure::Run(std::io::Error::other(
                "synthetic worker failure",
            ))),
            DaemonEnd::Failed,
            1,
        ),
        (
            Err(ServeFailure::Start(std::io::Error::other(
                crate::daemon::storage_stop::StorageStopped("refusing to start".into()),
            ))),
            DaemonEnd::StorageFailedEarlier,
            74,
        ),
        (
            Err(ServeFailure::Start(std::io::Error::other(
                polylogue_store::StoreError::OtherFormat {
                    database: "inputs",
                    found: 1,
                },
            ))),
            DaemonEnd::ArchiveRefused,
            78,
        ),
        (
            Err(ServeFailure::Start(std::io::Error::other(
                polylogue_store::StoreError::Locked {
                    path: "/home/op/archive".into(),
                    holder: Some(41),
                },
            ))),
            DaemonEnd::Locked,
            1,
        ),
        (
            Err(ServeFailure::Start(std::io::Error::other(
                crate::daemon::state_lock::StateInUse {
                    state: "/home/op/.local/state/polylogue".into(),
                    holder: Some("/home/op/live/polylogue".into()),
                },
            ))),
            DaemonEnd::Locked,
            1,
        ),
        (
            Err(ServeFailure::Start(std::io::Error::other(
                polylogue_store::StoreError::Io(std::io::Error::from_raw_os_error(20)),
            ))),
            DaemonEnd::StartFailed(command_surface::FailureKind::Io),
            4,
        ),
        (
            Err(ServeFailure::Start(std::io::Error::from_raw_os_error(13))),
            DaemonEnd::StartFailed(command_surface::FailureKind::Io),
            4,
        ),
    ];
    for (served, end, exit) in ends {
        let found = DaemonEnd::of(&served, None);
        assert_eq!(found, end);
        assert_eq!(found.exit_code(), exit);
    }
}

/// A failed sync stops writing for the rest of the boot, so it decides the
/// exit however the run ended: a stop signal or an idle end that arrives
/// with the failure must not read as a clean stop.
#[test]
fn a_recorded_storage_failure_decides_the_exit_however_the_run_ended() {
    let ways = [
        Ok(None),
        Ok(Some(idle(&[]))),
        Ok(Some(idle(&["read input: synthetic"]))),
        Err(ServeFailure::Run(std::io::Error::other(
            "the register failed a disk sync",
        ))),
    ];
    for served in ways {
        let end = DaemonEnd::of(&served, Some(failure()));
        assert_eq!(end, DaemonEnd::StorageFailed(failure()));
        assert_eq!(end.exit_code(), 74);
    }
}

/// How each way a run ends is recorded for the next start's status
/// (docs/operations.md, how each run ended): nothing where another daemon
/// runs or a storage failure is kept for the boot.
#[test]
fn each_way_a_run_ends_is_recorded_for_the_next_start() {
    use crate::protocol::status::RunEnd;
    let refused = polylogue_store::StoreError::OtherFormat {
        database: "inputs",
        found: 1,
    };
    let refused_text = refused.to_string();
    let ways = [
        (Ok(None), Some(RunEnd::Clean)),
        (
            Ok(Some(idle(&["read input: synthetic"]))),
            Some(RunEnd::Clean),
        ),
        (
            Err(ServeFailure::Run(std::io::Error::other(
                "synthetic worker failure",
            ))),
            Some(RunEnd::Failed {
                kind: "io".into(),
                message: "synthetic worker failure".into(),
            }),
        ),
        (
            Err(ServeFailure::Start(std::io::Error::other(refused))),
            Some(RunEnd::Refused {
                reason: refused_text,
            }),
        ),
        (
            Err(ServeFailure::Start(std::io::Error::other(
                polylogue_store::StoreError::Locked {
                    path: "/home/op/archive".into(),
                    holder: Some(41),
                },
            ))),
            None,
        ),
        (
            Err(ServeFailure::Start(std::io::Error::other(
                crate::daemon::storage_stop::StorageStopped("refusing to start".into()),
            ))),
            None,
        ),
    ];
    for (served, recorded) in ways {
        assert_eq!(DaemonEnd::of(&served, None).recorded(&served), recorded);
    }
    let stopped = Ok(None);
    assert_eq!(
        DaemonEnd::of(&stopped, Some(failure())).recorded(&stopped),
        None
    );
}
