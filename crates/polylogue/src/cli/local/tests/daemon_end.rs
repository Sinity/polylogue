use crate::daemon::server::ServeFailure;
use crate::daemon::{phase::Phase, server::classify};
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
        (Ok(None), 0),
        (Ok(Some(idle(&[]))), 0),
        (Ok(Some(idle(&["read input: synthetic"]))), 1),
        (
            Err(ServeFailure::Run(std::io::Error::other(
                "synthetic worker failure",
            ))),
            1,
        ),
        (
            Err(ServeFailure::Start(std::io::Error::other(
                crate::daemon::storage_stop::StorageStopped("refusing to start".into()),
            ))),
            74,
        ),
        (
            Err(ServeFailure::Start(std::io::Error::other(
                polylogue_store::StoreError::OtherFormat {
                    database: "inputs",
                    found: 1,
                },
            ))),
            78,
        ),
        (
            Err(ServeFailure::Start(std::io::Error::other(
                polylogue_store::StoreError::Locked {
                    path: "/home/op/archive".into(),
                    holder: Some(41),
                },
            ))),
            1,
        ),
        (
            Err(ServeFailure::Start(std::io::Error::other(
                crate::daemon::state_lock::StateInUse {
                    state: "/home/op/.local/state/polylogue".into(),
                    holder: Some("/home/op/live/polylogue".into()),
                },
            ))),
            1,
        ),
        (
            Err(ServeFailure::Start(std::io::Error::other(
                polylogue_store::StoreError::Io(std::io::Error::from_raw_os_error(20)),
            ))),
            4,
        ),
        (
            Err(ServeFailure::Start(std::io::Error::from_raw_os_error(13))),
            4,
        ),
    ];
    for (served, exit) in ends {
        assert_eq!(classify(served, None).0.exit, exit);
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
        let (outcome, phase) = classify(served, Some(failure()));
        assert_eq!(outcome.exit, 74);
        assert_eq!(
            phase,
            Phase::StoppedForStorage {
                failure: failure().to_string()
            }
        );
    }
}

/// How each way a run ends is recorded for the next start's status
/// (docs/operations.md, how each run ended).
#[test]
fn each_way_a_run_ends_is_recorded_for_the_next_start() {
    use crate::protocol::status::RunEnd;
    let refused = polylogue_store::StoreError::OtherFormat {
        database: "inputs",
        found: 1,
    };
    let refused_text = refused.to_string();
    let ways = [
        (Ok(None), RunEnd::Clean),
        (Ok(Some(idle(&["read input: synthetic"]))), RunEnd::Clean),
        (
            Err(ServeFailure::Run(std::io::Error::other(
                "synthetic worker failure",
            ))),
            RunEnd::Failed {
                kind: "io".into(),
                message: "synthetic worker failure".into(),
            },
        ),
        (
            Err(ServeFailure::Start(std::io::Error::other(refused))),
            RunEnd::Refused {
                reason: refused_text,
            },
        ),
    ];
    for (served, recorded) in ways {
        assert_eq!(classify(served, None).1, Phase::Ended { end: recorded });
    }
}
