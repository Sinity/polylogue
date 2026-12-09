use super::*;
use polylogue_model::Reason;

fn record(phase: Phase, process: ProcessIdentity, failure: Option<&str>) -> Record {
    Record {
        phase,
        step: Some("opening the readers".into()),
        process,
        failure: failure.map(str::to_owned),
        end: None,
    }
}

fn write(socket: &Path, record: &Record) {
    std::fs::write(path(socket), serde_json::to_vec(record).unwrap()).unwrap();
}

fn this_process() -> ProcessIdentity {
    crate::live_events::identity(std::process::id()).unwrap()
}

/// Every client reports an unreachable daemon by what its published phase
/// says, and only while the process that published it runs; a storage
/// failure holds for the boot it happened in (operations.md, the daemon's
/// states).
#[test]
fn a_down_socket_is_reported_by_the_phase_its_running_daemon_published() {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("daemon.sock");
    assert_eq!(
        not_running(&socket),
        Reason::DaemonNotRunning {
            socket: socket.display().to_string()
        }
    );
    write(&socket, &record(Phase::Opening, this_process(), None));
    assert_eq!(
        not_running(&socket),
        Reason::DaemonOpening {
            step: "opening the readers".into()
        }
    );
    write(&socket, &record(Phase::Stopping, this_process(), None));
    assert_eq!(
        not_running(&socket),
        Reason::DaemonStopping {
            step: "opening the readers".into()
        }
    );
    // A daemon that died leaves its record behind: it claims nothing.
    let gone = ProcessIdentity {
        start: this_process().start + 1,
        ..this_process()
    };
    write(&socket, &record(Phase::Opening, gone.clone(), None));
    assert_eq!(
        not_running(&socket),
        Reason::DaemonNotRunning {
            socket: socket.display().to_string()
        }
    );
    write(
        &socket,
        &record(
            Phase::StoppedForStorage,
            gone,
            Some("errno 5 syncing authored.db-wal"),
        ),
    );
    assert_eq!(
        not_running(&socket),
        Reason::DaemonStoppedForStorage {
            failure: "errno 5 syncing authored.db-wal".into()
        }
    );
    let earlier_boot = ProcessIdentity {
        boot: "an-earlier-boot".into(),
        ..this_process()
    };
    write(
        &socket,
        &record(Phase::StoppedForStorage, earlier_boot, Some("errno 5")),
    );
    assert_eq!(
        not_running(&socket),
        Reason::DaemonNotRunning {
            socket: socket.display().to_string()
        }
    );
}

#[test]
fn a_published_phase_is_read_back_whole() {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("daemon.sock");
    publish(
        &path(&socket),
        Phase::Opening,
        Some("starting the writers"),
        None,
        None,
    )
    .unwrap();
    let read = current(&path(&socket)).unwrap().unwrap();
    assert_eq!(read.phase, Phase::Opening);
    assert_eq!(read.step.as_deref(), Some("starting the writers"));
    assert_eq!(read.process, this_process());
}

/// The next start reads how the previous run ended from what it last
/// published: its recorded end, a storage failure, or, for a run that
/// claimed a phase and recorded no end, `unknown`; nothing when nothing was
/// published (operations.md, how each run ended).
#[test]
fn the_previous_run_ended_as_its_last_record_says() {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("daemon.sock");
    assert_eq!(ended(&path(&socket)), None);
    let gone = ProcessIdentity {
        start: this_process().start + 1,
        ..this_process()
    };
    write(&socket, &record(Phase::Serving, gone.clone(), None));
    assert_eq!(ended(&path(&socket)), Some(RunEnd::Unknown));
    write(
        &socket,
        &record(
            Phase::StoppedForStorage,
            gone.clone(),
            Some("disk sync failed"),
        ),
    );
    assert_eq!(
        ended(&path(&socket)),
        Some(RunEnd::Failed {
            kind: "io".into(),
            message: "disk sync failed".into()
        })
    );
    let refused = RunEnd::Refused {
        reason: "authored.db is format 4".into(),
    };
    write(
        &socket,
        &Record {
            end: Some(refused.clone()),
            ..record(Phase::Ended, gone, None)
        },
    );
    assert_eq!(ended(&path(&socket)), Some(refused));
}
