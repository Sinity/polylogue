use super::*;
use std::{
    io::{BufRead, BufReader, Write},
    process::{Child, Command, Stdio},
};

fn inputs(values: &[(&str, &str)], pid: u32) -> Result<Inputs, Error> {
    Inputs::from_environment(
        &EnvSnapshot::from_values(
            values
                .iter()
                .map(|(key, value)| ((*key).into(), (*value).into())),
        ),
        pid,
    )
}

#[cfg(target_os = "linux")]
#[test]
fn service_inputs_keep_watchdog_and_raw_socket_names() {
    assert!(inputs(&[], 7).unwrap().notify.is_none());
    let configured = inputs(
        &[
            ("NOTIFY_SOCKET", "@synthetic-notify"),
            ("WATCHDOG_USEC", "1000000"),
            ("WATCHDOG_PID", "7"),
        ],
        7,
    )
    .unwrap();
    assert_eq!(configured.watchdog, Some(Duration::from_secs(1)));
    assert_eq!(
        configured.notify.unwrap().as_abstract_name(),
        Some(b"synthetic-notify".as_slice())
    );
    assert!(
        inputs(
            &[
                ("NOTIFY_SOCKET", "@synthetic-notify"),
                ("WATCHDOG_USEC", "1000000"),
                ("WATCHDOG_PID", "8")
            ],
            7
        )
        .unwrap()
        .watchdog
        .is_none()
    );
    for (values, message) in [
        (
            vec![("NOTIFY_SOCKET", "relative")],
            "configuration NOTIFY_SOCKET: socket path must be absolute or abstract",
        ),
        (
            vec![("NOTIFY_SOCKET", "@")],
            "configuration NOTIFY_SOCKET: abstract socket name is empty",
        ),
        (
            vec![("WATCHDOG_USEC", "many")],
            "configuration WATCHDOG_USEC must be an unsigned integer",
        ),
        (
            vec![("WATCHDOG_USEC", "1000000")],
            "configuration WATCHDOG_USEC requires NOTIFY_SOCKET",
        ),
        (
            vec![("WATCHDOG_USEC", "18446744073709551616")],
            "configuration WATCHDOG_USEC exceeds 18446744073709551615",
        ),
        (
            vec![("WATCHDOG_PID", "4294967296")],
            "configuration WATCHDOG_PID exceeds 4294967295",
        ),
        (
            vec![("WATCHDOG_PID", "other")],
            "configuration WATCHDOG_PID must be a process ID",
        ),
    ] {
        assert_eq!(
            inputs(&values, 7).unwrap_err().to_string(),
            message,
            "{values:?}"
        );
    }
}

#[test]
fn notifications_go_to_the_captured_socket() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("notify");
    let receiver = UnixDatagram::bind(&path).unwrap();
    receiver
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let configured = Inputs::from_environment(
        &EnvSnapshot::from_values([("NOTIFY_SOCKET".into(), path.into_os_string())]),
        7,
    )
    .unwrap();
    let sender = Notifications::new(configured.notify.unwrap()).unwrap();
    sender.send(b"READY=1").unwrap();
    let mut bytes = [0; 128];
    let n = receiver.recv(&mut bytes).unwrap();
    assert_eq!(&bytes[..n], b"READY=1");
}

struct Process(Child);
impl Drop for Process {
    fn drop(&mut self) {
        // Most tests have already waited for the child. Never panic again
        // while cleaning up after a failed assertion.
        if let Err(error) = self.0.kill()
            && error.kind() != std::io::ErrorKind::InvalidInput
        {
            eprintln!("stopping lifecycle fixture: {error}");
        }
        if let Err(error) = self.0.wait() {
            eprintln!("reaping lifecycle fixture: {error}");
        }
    }
}
/// Where the daemon `spawn` starts for `root` answers: the runtime
/// directory of the configuration `isolated_signal_child` builds.
fn daemon_address(root: &Path) -> crate::client::Address {
    let home = root.parent().unwrap().join("home");
    let engine = crate::test_daemon::engine_config(home);
    let config = crate::config::Config::for_test(&engine, root);
    crate::client::Address::of(&config.paths, root)
}

fn spawn(mode: &str, root: &Path, notify: Option<&Path>, watchdog: Option<Duration>) -> Process {
    let mut command = Command::new(std::env::current_exe().unwrap());
    command
        .args([
            "--exact",
            "daemon::lifecycle::tests::isolated_signal_child",
            "--ignored",
            "--nocapture",
        ])
        .env("POLYLOGUE_LIFECYCLE_TEST", mode)
        .env("POLYLOGUE_LIFECYCLE_ROOT", root)
        .env_remove("WATCHDOG_PID")
        .env_remove("WATCHDOG_USEC")
        .env_remove("NOTIFY_SOCKET")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(notify) = notify {
        command.env("NOTIFY_SOCKET", notify);
    }
    if let Some(period) = watchdog {
        command.env("WATCHDOG_USEC", period.as_micros().to_string());
    }
    Process(polylogue_sandbox::spawn_daemon(&mut command).unwrap())
}
fn send(process: &Process, signal: rustix::process::Signal) {
    let pid = rustix::process::Pid::from_raw(process.0.id().try_into().unwrap()).unwrap();
    rustix::process::kill_process(pid, signal).unwrap();
}
fn notification(receiver: &UnixDatagram) -> io::Result<String> {
    let mut bytes = [0; 128];
    receiver
        .recv(&mut bytes)
        .map(|n| String::from_utf8(bytes[..n].to_vec()).unwrap())
}
fn until(receiver: &UnixDatagram, expected: &str) {
    loop {
        if notification(receiver).unwrap() == expected {
            return;
        }
    }
}

#[test]
fn sigterm_and_sigint_drain_daemons_keeping_accepted_writes() {
    for signal in [rustix::process::Signal::TERM, rustix::process::Signal::INT] {
        let dir = tempfile::tempdir().unwrap();
        let notify = dir.path().join("notify");
        let receiver = UnixDatagram::bind(&notify).unwrap();
        receiver
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        let root = dir.path().join("archive");
        let mut process = spawn("daemon", &root, Some(&notify), None);
        let stderr = process.0.stderr.take().unwrap();
        let log = std::thread::spawn(move || std::io::read_to_string(stderr).unwrap());
        until(&receiver, "READY=1");
        let daemon = daemon_address(&root);
        let call = command_surface::Request {
            operation: "set".into(),
            // A setting any author may write.
            arguments: serde_json::json!({"key":"drive.client_id", "value":"synthetic-client"}),
            request_id: "accepted-before-signal".into(),
            deadline: command_surface::Deadline::Milliseconds(5000),
            budget_tokens: Default::default(),
            cursor: None,
            fresh: false,
            format: Default::default(),
        };
        let answer = crate::client::call_ready(&daemon, &call).unwrap();
        assert!(
            matches!(
                answer,
                command_surface::Answer {
                    outcome: command_surface::Outcome::Ok(_),
                    ..
                }
            ),
            "{answer:?}"
        );
        let stopping = std::time::Instant::now();
        send(&process, signal);
        until(&receiver, "STOPPING=1");
        assert!(process.0.wait().unwrap().success());
        let log = log.join().unwrap();
        let position = |line| {
            log.find(line)
                .unwrap_or_else(|| panic!("missing {line:?} in {log}"))
        };
        let writer = position("stopping: writer drain took ");
        let readers = position("stopping: closing readers took ");
        let resources = position("stopping: releasing daemon resources took ");
        let stopped = position("stopped in ");
        assert!(
            writer < readers && readers < resources && resources < stopped,
            "{log}"
        );
        assert!(log.rfind("stopping: started").unwrap() < writer, "{log}");
        polylogue_store::log!(
            info,
            "{signal:?} shutdown_seconds={:.6}",
            stopping.elapsed().as_secs_f64()
        );
        let (archive, lock) = polylogue_store::Archive::open_or_create(&root).unwrap();
        assert_eq!(
            super::super::storage_stop::previous(&super::super::phase::path(&daemon.socket))
                .unwrap(),
            Some(crate::protocol::status::RunEnd::Clean)
        );
        let reads = polylogue_store::ReadPool::open(&archive).unwrap();
        let reader = reads.reader().unwrap();
        assert_eq!(
            reader
                .setting_value("drive.client_id", "synthetic-machine")
                .unwrap(),
            Some(polylogue_model::settings::Value::Text(
                "synthetic-client".into()
            ))
        );
        let request = reader
            .user_request("accepted-before-signal")
            .unwrap()
            .expect("the accepted write's request is stored");
        assert_eq!(request.id, "accepted-before-signal");
        assert!(
            matches!(
                &request.write,
                polylogue_model::user::UserWrite::SetSetting { key, .. } if key == "drive.client_id"
            ),
            "{request:?}"
        );
        drop(reader);
        drop(reads);
        drop(lock);
    }
}

/// Every notification until the process stops sending, in order.
fn notifications_until(receiver: &UnixDatagram, last: &str) -> Vec<String> {
    let mut seen = Vec::new();
    loop {
        let message = notification(receiver).unwrap();
        let done = message == last;
        seen.push(message);
        if done {
            return seen;
        }
    }
}

#[test]
fn the_service_manager_sees_each_phase_and_its_steps() {
    let dir = tempfile::tempdir().unwrap();
    let notify = dir.path().join("notify");
    let receiver = UnixDatagram::bind(&notify).unwrap();
    receiver
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let root = dir.path().join("archive");
    drop(polylogue_store::Archive::open_or_create(&root).unwrap());
    // An index generation an earlier run left unselected: the serving loop
    // collects it, not the opening.
    let unused = root.join("index/generation-Unused0000000000");
    std::fs::create_dir_all(&unused).unwrap();
    std::fs::write(unused.join("index.db"), b"left over").unwrap();
    let mut process = spawn("daemon", &root, Some(&notify), None);
    let opening = notifications_until(&receiver, "READY=1");
    // The start timeout is extended before the first step can run long.
    assert_eq!(
        opening
            .iter()
            .position(|m| m == "EXTEND_TIMEOUT_USEC=60000000"),
        Some(0),
        "{opening:?}"
    );
    // The status line shows the step in progress; a step that ended before
    // the supervisor read it is not shown.
    let steps = &opening[1..opening.len() - 2];
    assert!(!steps.is_empty(), "{opening:?}");
    assert!(
        steps
            .iter()
            .all(|message| message.starts_with("STATUS=Opening: ")),
        "{opening:?}"
    );
    assert_eq!(
        &opening[opening.len() - 2..],
        [
            "STATUS=Opening: waiting for the socket to answer",
            "READY=1"
        ]
    );
    let serving = notification(&receiver).unwrap();
    assert!(serving.starts_with("STATUS=Serving"), "{serving}");
    let until = std::time::Instant::now() + Duration::from_secs(10);
    while unused.exists() {
        assert!(
            std::time::Instant::now() < until,
            "the unused generation stayed"
        );
        std::thread::sleep(Duration::from_millis(20));
    }

    let status = crate::client::call_ready(
        &daemon_address(&root),
        &command_surface::Request {
            operation: "status".into(),
            arguments: serde_json::json!({"log": true}),
            request_id: "startup-log".into(),
            deadline: command_surface::Deadline::Milliseconds(5000),
            budget_tokens: Default::default(),
            cursor: None,
            fresh: false,
            format: Default::default(),
        },
    )
    .unwrap();
    let status =
        serde_json::from_value::<crate::protocol::status::Answer>(status.value().unwrap().clone())
            .unwrap();
    let opening_stage = status
        .work
        .iter()
        .rfind(|stage| stage.name == polylogue_store::activity::names::OPENING)
        .expect("status reports the completed opening stage");
    assert!(opening_stage.ended.is_some());
    let opening = status
        .recent_log
        .iter()
        .filter_map(|record| record.text.strip_prefix("opening: "))
        .filter_map(|text| text.split_once(" took "))
        .map(|(step, elapsed)| {
            let seconds: f64 = elapsed.strip_suffix(" s").unwrap().parse().unwrap();
            assert!(seconds.is_finite() && seconds >= 0.0);
            step
        })
        .take_while(|step| *step != "starting the writers")
        .collect::<Vec<_>>();
    assert_eq!(
        opening,
        [
            "checking archive startup settings",
            "clearing scratch",
            // inputs.db, authored.db, queries.db and vectors.db
            "opening and checking an archive file",
            "opening and checking an archive file",
            "opening and checking an archive file",
            "opening and checking an archive file",
            "reading the archive position",
            "opening and checking the installed index reader",
            "opening and checking the installed search files",
            "opening the installed index writer",
            "checking the installed index groups",
            "checking the index read generation",
        ]
    );

    send(&process, rustix::process::Signal::TERM);
    let mut stopping = notifications_until(&receiver, "STOPPING=1");
    stopping.clear();
    receiver
        .set_read_timeout(Some(Duration::from_millis(500)))
        .unwrap();
    while let Ok(message) = notification(&receiver) {
        stopping.push(message);
    }
    assert!(process.0.wait().unwrap().success());
    assert_eq!(
        stopping.first().map(String::as_str),
        Some("STATUS=Stopping")
    );
    assert!(
        stopping[1..]
            .iter()
            .all(|message| message.starts_with("STATUS=Stopping: ")),
        "{stopping:?}"
    );
}

/// Readiness means the socket answers, never that catch-up has finished
/// (docs/operations.md, The daemon): a home with many sessions to read is
/// still being read when the service manager hears READY=1.
#[test]
fn ready_is_sent_once_the_socket_answers() {
    let dir = tempfile::tempdir().unwrap();
    let notify = dir.path().join("notify");
    let receiver = UnixDatagram::bind(&notify).unwrap();
    receiver
        .set_read_timeout(Some(Duration::from_secs(30)))
        .unwrap();
    let root = dir.path().join("archive");
    let projects = dir.path().join("home/.claude/projects");
    let session = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/morrow/claude-code/projects/-home-op-morrow/7f3a2c10-0001-4000-8000-000000000001.jsonl"
    ))
    .unwrap();
    for project in 0..400 {
        let directory = projects.join(format!("-home-op-project-{project}"));
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(
            directory.join(format!("7f3a2c10-0001-4000-8000-{project:012}.jsonl")),
            &session,
        )
        .unwrap();
    }
    let mut process = spawn("daemon", &root, Some(&notify), None);
    let opening = notifications_until(&receiver, "READY=1");
    assert_eq!(
        opening[opening.len() - 2],
        "STATUS=Opening: waiting for the socket to answer",
        "{opening:?}"
    );
    let status = crate::client::call_ready(
        &daemon_address(&root),
        &command_surface::Request {
            operation: "status".into(),
            arguments: serde_json::json!({}),
            request_id: "ready".into(),
            deadline: command_surface::Deadline::Milliseconds(5000),
            budget_tokens: Default::default(),
            cursor: None,
            fresh: false,
            format: Default::default(),
        },
    )
    .unwrap();
    let status =
        serde_json::from_value::<crate::protocol::status::Answer>(status.value().unwrap().clone())
            .unwrap();
    assert!(!status.caught_up, "readiness waited for catch-up");
    send(&process, rustix::process::Signal::TERM);
    assert!(process.0.wait().unwrap().success());
}

#[test]
fn finishing_a_step_only_clears_its_own_progress() {
    let progress = Progress::default();
    let mut watched = progress.subscribe();
    let mut first = progress.steps(LifecycleStage::Stopping);
    first.next("writer drain");
    let step = watched.borrow_and_update().clone().unwrap();
    assert!(slow_stage(&step, step.since + REPORT_EVERY, &[]).is_some());
    first.finish();
    assert!(watched.has_changed().unwrap());
    assert!(watched.borrow_and_update().is_none());

    first.next("writer drain");
    let mut second = progress.steps(LifecycleStage::Stopping);
    second.next("writer drain");
    let later = watched.borrow_and_update().clone().unwrap();
    drop(first);
    assert!(!watched.has_changed().unwrap());
    assert!(Arc::ptr_eq(watched.borrow().as_ref().unwrap(), &later));
    drop(second);
    assert!(watched.borrow().is_none());
}

#[test]
fn a_long_step_names_what_each_busy_thread_is_doing() {
    use polylogue_store::activity::{Statement, Thread, ThreadActivity};
    let start = Instant::now();
    let step = StageInProgress {
        phase: LifecycleStage::Stopping,
        what: "engine drain",
        since: start,
    };
    let loop_thread = Thread {
        name: "polylogue-loop".into(),
        doing: vec![
            ThreadActivity {
                what: "running a pass".into(),
                subject: None,
                seconds: 212.5,
            },
            ThreadActivity {
                what: "building the index".into(),
                subject: Some("derived rows".into()),
                seconds: 40.25,
            },
        ],
        seconds_since_progress: Some(1.5),
        statements: vec![Statement {
            connection: "writer".into(),
            sql: "CREATE INDEX messages_by_time ON messages(time)".into(),
            seconds: 30.0,
        }],
        worker: None,
    };
    assert_eq!(slow_stage(&step, start + Duration::from_secs(9), &[]), None);
    assert_eq!(
        slow_stage(&step, start + Duration::from_secs(25), &[loop_thread]).unwrap(),
        "stopping: still engine drain after 25.000 s; waiting on polylogue-loop: \
         running a pass > building the index (derived rows) for 212.500 s, \
         last progress 1.500 s ago, running `CREATE INDEX messages_by_time ON \
         messages(time)` on the writer for 30.000 s"
    );
    assert_eq!(
        slow_stage(&step, start + Duration::from_secs(10), &[]).unwrap(),
        "stopping: still engine drain after 10.000 s; no thread reports what it is doing"
    );
}

#[test]
fn a_second_signal_ends_the_process_while_startup_is_blocked() {
    let dir = tempfile::tempdir().unwrap();
    let mut process = spawn("blocked-startup", dir.path(), None, None);
    let mut output = BufReader::new(process.0.stdout.take().unwrap());
    let mut line = String::new();
    loop {
        assert_ne!(output.read_line(&mut line).unwrap(), 0);
        if line.contains("signal-supervisor-ready") {
            break;
        }
        line.clear();
    }
    send(&process, rustix::process::Signal::TERM);
    let mut errors = BufReader::new(process.0.stderr.take().unwrap());
    line.clear();
    loop {
        assert_ne!(errors.read_line(&mut line).unwrap(), 0);
        if line.contains("stopping on SIGTERM") {
            break;
        }
        line.clear();
    }
    // `Child::wait` closes the child's stdin, and end of input ends the
    // blocked startup normally. Holding stdin leaves the second signal as
    // the only way the child can exit.
    let _blocked_startup = process.0.stdin.take().unwrap();
    send(&process, rustix::process::Signal::INT);
    assert_eq!(process.0.wait().unwrap().code(), Some(128 + libc::SIGINT));
}

#[test]
fn watchdog_and_serving_status_both_report_on_the_first_tick() {
    let dir = tempfile::tempdir().unwrap();
    let notify = dir.path().join("notify");
    let receiver = UnixDatagram::bind(&notify).unwrap();
    let period = Duration::from_secs(30);
    receiver.set_read_timeout(Some(period / 4)).unwrap();
    let root = dir.path().join("archive");
    let mut process = spawn("daemon", &root, Some(&notify), Some(period));
    until(&receiver, "READY=1");
    // Both intervals tick immediately. The second probe is not due until
    // half a period, so it cannot make up for a lost first answer.
    let first = notification(&receiver).unwrap();
    let second = notification(&receiver)
        .unwrap_or_else(|error| panic!("only {first} arrived on the first tick: {error}"));
    let reports = [first, second];
    assert!(reports.iter().any(|m| m == "WATCHDOG=1"), "{reports:?}");
    assert!(
        reports.iter().any(|m| m.starts_with("STATUS=Serving")),
        "{reports:?}"
    );
    send(&process, rustix::process::Signal::TERM);
    assert!(process.0.wait().unwrap().success());
}

#[test]
fn watchdog_and_stop_do_not_wait_for_the_serving_headline() {
    let dir = tempfile::tempdir().unwrap();
    let notify = dir.path().join("notify");
    let receiver = UnixDatagram::bind(&notify).unwrap();
    receiver
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let mut process = spawn(
        "blocked-status",
        &dir.path().join("archive"),
        Some(&notify),
        Some(Duration::from_secs(2)),
    );
    until(&receiver, "READY=1");
    // The child holds a lock needed by the first status report. Both
    // the initial probe and a later one must reach the service manager.
    for _ in 0..2 {
        assert_eq!(notification(&receiver).unwrap(), "WATCHDOG=1");
    }
    send(&process, rustix::process::Signal::TERM);
    until(&receiver, "STOPPING=1");
    // The child releases the lock only after supervision has returned.
    assert!(process.0.wait().unwrap().success());
}

#[test]
fn watchdog_requires_a_response_from_the_request_path() {
    let dir = tempfile::tempdir().unwrap();
    let notify = dir.path().join("notify");
    let receiver = UnixDatagram::bind(&notify).unwrap();
    receiver
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let root = dir.path().join("archive");
    let mut process = spawn("daemon", &root, Some(&notify), Some(Duration::from_secs(2)));
    until(&receiver, "READY=1");
    until(&receiver, "WATCHDOG=1");
    until(&receiver, "WATCHDOG=1");
    let socket = daemon_address(&root).socket;
    std::fs::rename(&socket, dir.path().join("responding-socket")).unwrap();
    let blackhole = crate::socket::bind(&socket).unwrap();
    receiver.set_nonblocking(true).unwrap();
    while notification(&receiver).is_ok() {}
    receiver.set_nonblocking(false).unwrap();
    receiver
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    // At most one probe already in flight may have answered before the path changed.
    let quiet = (0..2).any(|_| match notification(&receiver) {
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
            ) =>
        {
            true
        }
        Ok(message) if message == "WATCHDOG=1" => false,
        other => panic!("unexpected watchdog observation: {other:?}"),
    });
    assert!(quiet, "watchdog was fed without request responses");
    drop(blackhole);
    send(&process, rustix::process::Signal::TERM);
    assert!(process.0.wait().unwrap().success());
}

#[test]
fn continuous_worker_exit_wakes_supervision_without_a_watchdog() {
    for notify_enabled in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let notify = dir.path().join("notify");
        let _receiver: Option<UnixDatagram> =
            notify_enabled.then(|| UnixDatagram::bind(&notify).unwrap());
        let mut process = spawn(
            "worker-exit",
            &dir.path().join("archive"),
            notify_enabled.then_some(notify.as_path()),
            None,
        );
        assert!(process.0.wait().unwrap().success());
        let mut output = String::new();
        std::io::Read::read_to_string(process.0.stdout.as_mut().unwrap(), &mut output).unwrap();
        assert!(
            output
                .lines()
                .any(|line| line == "observed:signal worker terminated"),
            "{output}"
        );
    }
}

#[test]
fn exit_events_are_kept_and_report_panics() {
    let (events, mut received) = tokio::sync::watch::channel(None);
    let worker_events = events.clone();
    assert!(
        std::thread::spawn(move || {
            let _exit: WorkerExit =
                WorkerExit::new(worker_events, "synthetic worker terminated", None);
            panic!("synthetic worker panic");
        })
        .join()
        .is_err()
    );
    assert_eq!(
        *received.borrow_and_update(),
        Some("synthetic worker terminated")
    );
    let (events, received) = tokio::sync::watch::channel(None);
    let expected = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
    drop(WorkerExit::new(
        events,
        "finite worker terminated",
        Some(expected),
    ));
    assert_eq!(*received.borrow(), None);
}

#[test]
fn busy_workers_remain_live_until_their_return() {
    let (events, received) = tokio::sync::watch::channel(None);
    let (entered, active) = std::sync::mpsc::sync_channel(0);
    let (release, blocked) = std::sync::mpsc::sync_channel(0);
    let thread = std::thread::spawn(move || {
        let _exit: WorkerExit = WorkerExit::new(events, "synthetic worker terminated", None);
        entered.send(()).unwrap();
        blocked.recv().unwrap();
    });
    active.recv().unwrap();
    assert_eq!(*received.borrow(), None);
    assert!(!received.has_changed().unwrap());
    release.send(()).unwrap();
    thread.join().unwrap();
    assert_eq!(*received.borrow(), Some("synthetic worker terminated"));
}

#[test]
#[ignore = "isolated subprocess helper"]
fn isolated_signal_child() {
    let mode = std::env::var("POLYLOGUE_LIFECYCLE_TEST").unwrap();
    let inputs = Inputs::from_environment(&EnvSnapshot::capture(), std::process::id()).unwrap();
    if mode == "blocked-startup" {
        let _supervisor = Supervisor::start(&inputs).unwrap();
        println!("signal-supervisor-ready");
        std::io::stdout().flush().unwrap();
        let mut line = String::new();
        std::io::stdin().read_line(&mut line).unwrap();
        return;
    }
    let root = std::path::PathBuf::from(std::env::var_os("POLYLOGUE_LIFECYCLE_ROOT").unwrap());
    let home = root.parent().unwrap().join("home");
    std::fs::create_dir_all(&home).unwrap();
    let engine = crate::test_daemon::empty_home(home, 1);
    let mut startup = crate::config::Startup::for_test(engine, &root);
    startup.lifecycle = inputs;
    if matches!(mode.as_str(), "worker-exit" | "blocked-status") {
        let runtime = super::super::service::start(
            std::sync::Arc::clone(&startup.config),
            startup.engine.clone(),
            polylogue_engine::Lifetime::UntilStopped,
            startup.client.programs.clone(),
            &Progress::default(),
        )
        .unwrap();
        let socket = Server::start(std::sync::Arc::clone(&runtime.daemon)).unwrap();
        if mode == "blocked-status" {
            let web = Arc::clone(&runtime.daemon.web);
            let _held = web.lock().unwrap();
            let supervisor = Supervisor::start(&startup.lifecycle).unwrap();
            supervisor.run(runtime, socket, None).unwrap();
            return;
        }
        let stop_worker = runtime.signal_stop_for_test();
        let mut app = StartedServers {
            socket,
            web: None,
            runtime,
        };
        let mut listener_ended = app.socket.take_listener_stopped().unwrap();
        let executor = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let stop = executor.block_on(async {
            let mut signals = Signals::new().unwrap();
            let notifications = startup
                .lifecycle
                .notify
                .clone()
                .map(Notifications::new)
                .transpose()
                .unwrap();
            let monitored = monitor(
                &app,
                &mut signals,
                &mut listener_ended,
                notifications.as_ref(),
                None,
            );
            tokio::pin!(monitored);
            // Poll until supervision waits on events, then terminate a real
            // continuous worker. No watchdog tick can discover this exit.
            std::future::poll_fn(
                |cx| match std::future::Future::poll(monitored.as_mut(), cx) {
                    std::task::Poll::Pending => std::task::Poll::Ready(()),
                    std::task::Poll::Ready(_) => panic!("supervision stopped before the worker"),
                },
            )
            .await;
            stop_worker.cancel();
            tokio::time::timeout(Duration::from_secs(5), monitored)
                .await
                .expect("worker exit did not wake supervision")
        });
        let Stop::Failed(error) = stop else {
            panic!("worker exit was not a failure")
        };
        assert_eq!(error.to_string(), "signal worker terminated");
        drain(app, false).unwrap();
        println!("observed:{error}");
        return;
    }
    super::super::server::serve(
        &startup,
        super::super::server::DaemonRun {
            prepared_index: None,
            captures: true,
            lifetime: polylogue_engine::Lifetime::UntilStopped,
        },
    )
    .result
    .unwrap();
}

use crate::test_daemon::embeddings::VectorLoad;

fn probe_now(daemon: &crate::client::Address, budget: Duration) -> bool {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(probe(daemon, budget))
}

#[test]
fn readiness_succeeds_during_a_vector_load() {
    let daemon = crate::test_daemon::start("readiness during a vector load");
    let _load: VectorLoad = VectorLoad::start(&daemon);
    assert!(probe_now(&daemon.daemon.address(), READINESS_BUDGET));
}

#[test]
fn probe_fits_the_watchdog_budget_during_a_vector_load() {
    let daemon = crate::test_daemon::start("watchdog during a vector load");
    let _load: VectorLoad = VectorLoad::start(&daemon);
    // The watchdog budget is a quarter of the period; 2 s is the shortest
    // WatchdogSec the tests above use.
    for _ in 0..3 {
        assert!(probe_now(
            &daemon.daemon.address(),
            Duration::from_millis(500)
        ));
    }
}

#[test]
fn handoff_finishes_an_admitted_reader_before_releasing_the_archive() {
    let directory = tempfile::tempdir().unwrap();
    let config = crate::test_daemon::empty_home(directory.path().to_owned(), 1);
    let runtime =
        crate::test_daemon::start_runtime(&directory.path().join("archive"), config).unwrap();
    let daemon = std::sync::Arc::clone(&runtime.daemon);
    let socket = Server::start(std::sync::Arc::clone(&daemon)).unwrap();
    let admitted = daemon.requests.enter().unwrap();
    let reader = daemon.reads.reader().unwrap();
    let position = reader.read_position().unwrap();
    let stopping = std::thread::spawn(move || {
        drain(
            StartedServers {
                socket,
                web: None,
                runtime,
            },
            true,
        )
    });
    let until = Instant::now() + Duration::from_secs(5);
    while !daemon.is_stopping() {
        assert!(Instant::now() < until, "handoff did not stop admission");
        std::thread::yield_now();
    }
    assert!(daemon.requests.enter().is_err());
    assert!(daemon.archive.paths().lock_held());
    assert_eq!(reader.read_position().unwrap(), position);
    drop((reader, admitted));
    stopping.join().unwrap().unwrap();
    assert!(!daemon.archive.paths().lock_held());
}

#[cfg(target_os = "linux")]
#[test]
fn watchdog_cannot_block_on_a_saturated_accept_queue() {
    let dir = tempfile::tempdir().unwrap();
    let address = daemon_address(&dir.path().join("archive"));
    std::fs::create_dir_all(address.socket.parent().unwrap()).unwrap();
    let listener = crate::socket::bind(&address.socket).unwrap();
    rustix::net::listen(&listener, 1).unwrap();
    let _first = crate::socket::connect(&address.socket).unwrap();
    let _second = crate::socket::connect(&address.socket).unwrap();
    let started = Instant::now();
    assert!(!probe_now(&address, Duration::from_millis(100)));
    assert!(started.elapsed() < Duration::from_secs(2));
}
