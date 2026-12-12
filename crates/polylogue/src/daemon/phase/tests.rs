use super::*;
use polylogue_model::Reason;

fn record(phase: Phase, process: ProcessIdentity) -> Record {
    Record { phase, process }
}

fn opening() -> Phase {
    Phase::Opening {
        step: "opening the readers".into(),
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
    write(&socket, &record(opening(), this_process()));
    assert_eq!(
        not_running(&socket),
        Reason::DaemonOpening {
            step: "opening the readers".into()
        }
    );
    write(
        &socket,
        &record(
            Phase::Stopping {
                step: "opening the readers".into(),
            },
            this_process(),
        ),
    );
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
    write(&socket, &record(opening(), gone.clone()));
    assert_eq!(
        not_running(&socket),
        Reason::DaemonNotRunning {
            socket: socket.display().to_string()
        }
    );
    write(
        &socket,
        &record(
            Phase::StoppedForStorage {
                failure: "errno 5 syncing authored.db-wal".into(),
            },
            gone,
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
        &record(
            Phase::StoppedForStorage {
                failure: "errno 5".into(),
            },
            earlier_boot,
        ),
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
    publish(&path(&socket), opening()).unwrap();
    let read = current(&path(&socket)).unwrap().unwrap();
    assert_eq!(read.phase, opening());
    assert_eq!(read.process, this_process());
}

#[test]
fn stale_stage_cannot_replace_a_terminal_report_or_the_next_run() {
    use crate::daemon::{lifecycle::Progress, storage_stop::previous};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("phase");
    assert_eq!(previous(&path).unwrap(), None);
    let first = Progress::default().reporting(path.clone());
    let late = first.clone();
    first.publish(Phase::Serving);
    assert_eq!(previous(&path).unwrap(), Some(RunEnd::Unknown));
    first.close(Some(Phase::Ended { end: RunEnd::Clean }));
    late.publish(opening());
    assert_eq!(previous(&path).unwrap(), Some(RunEnd::Clean));
    let next = Progress::default().reporting(path.clone());
    next.publish(Phase::Serving);
    late.close(Some(Phase::StoppedForStorage {
        failure: "stale".into(),
    }));
    late.publish(opening());
    assert_eq!(current(&path).unwrap().unwrap().phase, Phase::Serving);
    let end = RunEnd::Refused {
        reason: "authored.db is format 4".into(),
    };
    next.close(Some(Phase::Ended { end: end.clone() }));
    assert_eq!(previous(&path).unwrap(), Some(end));
}
