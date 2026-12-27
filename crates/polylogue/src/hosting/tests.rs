use super::*;
use std::os::unix::fs::PermissionsExt;

use super::fixture::ACP_AGENT;
use super::wire::HostHello;
use crate::live_acts::Report;
use std::sync::mpsc;

fn question(client: &HostedStdio) -> Question {
    wait_until("the native permission", || {
        client.request().unwrap().is_some()
    });
    client.request().unwrap().unwrap()
}

fn first_prompt(client: &HostedStdio) -> Result<Reply, SendFailure> {
    client.exchange(
        Call::Send {
            delivery: "first-delivery".into(),
            text: "first turn".into(),
            first: true,
            before: None,
        },
        None,
    )
}

/// A fixture Claude Code in stream-json mode: each user message asks to
/// run a tool; an allowed tool finishes the turn; an interrupt is noted.
const CLAUDE_AGENT: &str = r#"#!/bin/sh
log="$1"
n=0
while IFS= read -r line; do
  case "$line" in
    *'"type":"user"'*)
      n=$((n+1))
      printf '{"type":"control_request","request_id":"r%s","request":{"subtype":"can_use_tool","tool_name":"Bash","input":{"command":"ls"}}}\n' "$n" ;;
    *'"behavior":"allow"'*) echo "$line" >> "$log"; printf '{"type":"result","subtype":"success"}\n' ;;
    *'"behavior":"deny"'*) echo "$line" >> "$log"; printf '{"type":"result","subtype":"success"}\n' ;;
    *'"subtype":"interrupt"'*) echo interrupted >> "$log" ;;
  esac
done
"#;

fn script(dir: &Path, name: &str, body: &str) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, body).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    path
}

#[test]
fn hosted_statuses_survive_a_failed_spool_and_are_written_once_after_recovery() {
    let mut hosting = Hosting::start(
        "claude-code",
        StdioProtocol::ClaudeStreamJson,
        CLAUDE_AGENT,
        Some("s1"),
    );
    std::fs::write(hosting.spool(), b"blocked").unwrap();
    let client = hosting.connect().0;
    client
        .send_before("synthetic turn", "synthetic turn", None)
        .unwrap();
    wait_until("the permission after failed status writes", || {
        client.request().unwrap().is_some()
    });
    assert!(status_lines(hosting.spool()).is_empty());
    std::fs::remove_file(hosting.spool()).unwrap();
    client.answer(&question(&client), true, None).unwrap();
    wait_until("the recovered status writes", || {
        status_lines(hosting.spool())
            .iter()
            .any(|(_, word)| word.as_deref() == Some("idle"))
    });
    hosting.quit();
    let lines = status_lines(hosting.spool());
    let words: Vec<_> = lines
        .iter()
        .filter_map(|(_, word)| word.as_deref())
        .collect();
    assert_eq!(words, ["busy", "blocked", "busy", "idle"]);
    assert_eq!(
        lines
            .iter()
            .filter(|(event, _)| event == "HostedEnded")
            .count(),
        1
    );
}

#[test]
fn a_host_reports_a_failed_final_spool_flush_after_stopping_its_producers() {
    let mut hosting = Hosting::start(
        "claude-code",
        StdioProtocol::ClaudeStreamJson,
        CLAUDE_AGENT,
        Some("s1"),
    );
    std::fs::write(hosting.spool(), b"blocked").unwrap();
    let client = hosting.connect().0;
    client
        .send_before("synthetic turn", "synthetic turn", None)
        .unwrap();
    wait_until("the permission after failed status writes", || {
        client.request().unwrap().is_some()
    });
    hosting.stop_agent();
    let error = hosting.server.take().unwrap().join().unwrap().unwrap_err();
    assert!(
        error.to_string().contains("host live event spool drain"),
        "{error}"
    );
    assert!(status_lines(hosting.spool()).is_empty());
    assert!(!hosting.config.socket.exists());
}

#[test]
fn an_agent_descendant_holding_stdin_does_not_delay_the_hosts_final_status() {
    struct Holder(i32);
    impl Drop for Holder {
        fn drop(&mut self) {
            // SAFETY: this exact PID was returned by the synthetic agent below.
            #[allow(unsafe_code)]
            unsafe {
                libc::kill(self.0, libc::SIGKILL);
            }
        }
    }
    let mut hosting = Hosting::start(
        "claude-code",
        StdioProtocol::ClaudeStreamJson,
        r#"#!/bin/sh
sleep 60 <&0 >/dev/null 2>&1 &
echo "$!" > "$1.holder"
dd bs=1 count=1 of="$1.started" 2>/dev/null
while [ ! -f "$1.exit" ]; do sleep 0.01; done
"#,
        Some("s1"),
    );
    let log = hosting.dir.path().join("log");
    let holder_file = log.with_extension("holder");
    wait_until("the agent's stdin holder", || {
        std::fs::read_to_string(&holder_file).is_ok_and(|text| text.trim().parse::<i32>().is_ok())
    });
    let holder = Holder(
        std::fs::read_to_string(holder_file)
            .unwrap()
            .trim()
            .parse()
            .unwrap(),
    );
    let client = hosting.connect().0;
    let sending =
        std::thread::spawn(move || client.send_before(&"x".repeat(256 * 1024), "large", None));
    // One byte read by the agent proves the producer has reached the pipe.
    // Its remaining payload exceeds the pipe capacity; the holder reads none.
    wait_until("the blocked pipe write", || {
        std::fs::metadata(log.with_extension("started")).is_ok_and(|metadata| metadata.len() == 1)
    });
    std::fs::write(log.with_extension("exit"), b"exit").unwrap();
    let server = hosting.server.take().unwrap();
    let (finished, outcome) = std::sync::mpsc::channel();
    let waiter = std::thread::spawn(move || {
        assert!(finished.send(server.join()).is_ok());
    });
    let result = outcome.recv_timeout(std::time::Duration::from_secs(5));
    // Release the pipe before asserting, including when the old joining path hung.
    drop(holder);
    waiter.join().unwrap();
    result
        .expect("host final status waited for a descendant's unrelated stdin pipe")
        .unwrap()
        .unwrap();
    let lines = status_lines(hosting.spool());
    assert_eq!(
        lines
            .iter()
            .filter(|(event, _)| event == "HostedEnded")
            .count(),
        1
    );
    assert_eq!(lines.last().unwrap().0, "HostedEnded");
    assert!(!hosting.config.socket.exists());
    assert!(matches!(
        sending.join().unwrap(),
        Err(SendFailure::Unknown(_))
    ));
}

#[test]
fn a_stopped_host_appends_neither_late_status_nor_a_late_retry() {
    let directory = tempfile::tempdir().unwrap();
    let config = HostConfig {
        harness: "claude-code".into(),
        protocol: StdioProtocol::ClaudeStreamJson,
        argv: vec![],
        cwd: directory.path().into(),
        socket: directory.path().join("host.sock"),
        spool: Some(directory.path().join("spool")),
        session_id: Some("s1".into()),
    };
    let session = SessionId::parse("claude-code:s1").unwrap();
    let relay = Mutex::new(Status {
        spool: crate::live_events::PendingLines::new("registry", "host", Default::default()),
        boot: "synthetic-boot".into(),
        stopping: Arc::new(AtomicBool::new(false)),
    });
    std::fs::write(config.spool.as_deref().unwrap(), b"blocked").unwrap();
    status_line(
        &mut relay.locked(),
        &config,
        &session,
        None,
        "HostedStatus",
        Some("busy"),
        None,
    );
    {
        let relay = relay.locked();
        relay.stopping.store(true, Ordering::Release);
    }
    std::fs::remove_file(config.spool.as_deref().unwrap()).unwrap();
    retry_status(&mut relay.locked(), &config);
    assert!(
        !config.spool.as_deref().unwrap().exists(),
        "a stopped producer retried after handing over final flush"
    );
    status_line(
        &mut relay.locked(),
        &config,
        &session,
        None,
        "HostedEnded",
        None,
        None,
    );
    let expected = status_lines(config.spool.as_deref().unwrap());
    assert_eq!(
        expected,
        [
            ("HostedStatus".into(), Some("busy".into())),
            ("HostedEnded".into(), None)
        ]
    );
    status_line(
        &mut relay.locked(),
        &config,
        &session,
        None,
        "HostedStatus",
        Some("idle"),
        None,
    );
    retry_status(&mut relay.locked(), &config);
    assert_eq!(status_lines(config.spool.as_deref().unwrap()), expected);
}

fn wait_until(what: &str, ok: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !ok() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn host_startup_reports_a_child_exit_before_socket_publication() {
    let dir = tempfile::tempdir().unwrap();
    let mut command = std::process::Command::new("sh");
    command.args(["-c", "exit 7"]);
    let error = start_host(
        &mut command,
        &dir.path().join("host.sock"),
        Instant::now() + Duration::from_secs(10),
    )
    .unwrap_err();
    assert_eq!(
        error.to_string(),
        "polylogue internal host exited at start (exit status: 7)"
    );
}

#[test]
fn host_startup_returns_after_publication_and_keeps_the_child_running() {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("host.sock");
    let entered = dir.path().join("child.pid");
    let starting = {
        let socket = socket.clone();
        let entered = entered.clone();
        std::thread::spawn(move || {
            let mut command = std::process::Command::new("sh");
            command
                .args([
                    "-c",
                    "printf '%s' $$ > \"$1.pending\"; mv \"$1.pending\" \"$1\"; exec sleep 60",
                    "synthetic-host",
                ])
                .arg(entered);
            start_host(
                &mut command,
                &socket,
                Instant::now() + Duration::from_secs(10),
            )
        })
    };
    wait_until("the child starting", || entered.exists());
    let _listener = crate::socket::bind(&socket).unwrap();
    let result = starting.join().unwrap();
    let pid: u32 = std::fs::read_to_string(entered).unwrap().parse().unwrap();
    let running = crate::live_events::identity(pid).is_some();
    stop_host(pid);
    assert_eq!(result.unwrap().0, pid);
    assert!(
        running,
        "socket readiness must keep the hosted process alive"
    );
}

#[test]
fn host_startup_observes_reaper_pipe_exit_without_a_pidfd() {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("host.sock");
    let watch = crate::socket::Watch::new(&socket).unwrap();
    let (exited, notify_exit) = UnixStream::pair().unwrap();
    let mut child = std::process::Command::new("sh")
        .args(["-c", "exit 9"])
        .spawn()
        .unwrap();
    let reaper = std::thread::spawn(move || {
        let status = child.wait().unwrap();
        drop(notify_exit);
        status
    });
    let status = reaper.join().unwrap();
    let _listener = crate::socket::bind(&socket).unwrap();
    let outcome = wait_for_host_socket(
        &watch,
        &socket,
        &exited.into(),
        Instant::now() + Duration::from_secs(10),
    )
    .unwrap();
    assert!(matches!(outcome, HostSocket::Exited));
    assert_eq!(status.code(), Some(9));
}

#[test]
fn host_socket_wait_honours_its_deadline() {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("host.sock");
    let watch = crate::socket::Watch::new(&socket).unwrap();
    let (exited, running) = UnixStream::pair().unwrap();
    let (answer, answered) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        answer
            .send(wait_for_host_socket(
                &watch,
                &socket,
                &exited.into(),
                Instant::now() + Duration::from_millis(50),
            ))
            .unwrap();
    });
    let result = answered.recv_timeout(Duration::from_secs(2));
    // Release a broken deadline wait before asserting its observed result.
    drop(running);
    worker.join().unwrap();
    let error = result.unwrap().unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::TimedOut);
}

/// The registry lines the host wrote: (event, status word).
fn status_lines(spool: &Path) -> Vec<(String, Option<String>)> {
    let Ok(entries) = std::fs::read_dir(spool.join("registry")) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        for line in std::fs::read_to_string(entry.path()).unwrap().lines() {
            let v: Value = serde_json::from_str(line).unwrap();
            out.push((
                v["event"].as_str().unwrap().to_owned(),
                v["payload"]["status"].as_str().map(str::to_owned),
            ));
        }
    }
    out
}

/// The lines of the `stream` route, in writing order.
fn stream_lines(spool: &Path) -> Vec<Value> {
    let Ok(entries) = std::fs::read_dir(spool.join("stream")) else {
        return Vec::new();
    };
    entries
        .flatten()
        .flat_map(|entry| {
            let text = std::fs::read_to_string(entry.path()).unwrap();
            text.lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect::<Vec<Value>>()
        })
        .collect()
}

/// The agent's stream is spooled with its turn and process: finished
/// messages whole, ticks as counts, a line that is no message as a stated
/// gap, and the end with the turn it left open.
#[test]
fn a_hosted_stream_records_its_own_facts_once_and_states_its_gaps() {
    let agent = r#"#!/bin/sh
n=0
while IFS= read -r line; do
  case "$line" in
    *'"type":"user"'*)
      n=$((n+1))
      printf '{"type":"system","subtype":"init","uuid":"i%s","model":"synthetic"}\n' "$n"
      printf 'not a message\n'
      printf '{"type":"stream_event","uuid":"t%s","event":{"delta":"spo"}}\n' "$n"
      printf '{"type":"assistant","uuid":"a%s","message":{"content":"spoken text"}}\n' "$n"
      [ "$n" -eq 2 ] || printf '{"type":"control_request","request_id":"r1","request":{"subtype":"can_use_tool","tool_name":"Bash","tool_use_id":"c1","input":{"command":"ls"}}}\n' ;;
    *'"behavior":"allow"'*) printf '{"type":"result","subtype":"success","uuid":"e1","result":"spoken text","num_turns":1}\n' ;;
  esac
done
"#;
    let protocol = StdioProtocol::ClaudeStreamJson;
    let mut hosting = Hosting::start("claude-code", protocol, agent, Some("s1"));
    let (client, hello) = hosting.connect();
    client.send_before("private words", "d1", None).unwrap();
    wait_until("the permission", || client.request().unwrap().is_some());
    client.answer(&question(&client), true, None).unwrap();
    let recorded = |event: &str| {
        let lines = stream_lines(hosting.spool());
        lines.iter().filter(|line| line["event"] == event).count()
    };
    wait_until("the first turn's result", || recorded("result") == 1);
    client.send_before("more", "d2", None).unwrap();
    wait_until("the second turn's output", || recorded("message") == 2);
    hosting.quit();

    let lines = stream_lines(hosting.spool());
    let said: Vec<_> = lines
        .iter()
        .map(|line| {
            let turn = line["payload"]["turn_ref"].as_str().unwrap_or("-");
            let turn = turn.rsplit('.').next().unwrap();
            (line["event"].as_str().unwrap(), turn)
        })
        .collect();
    assert_eq!(
        said,
        [
            ("prompt", "1"),
            ("init", "1"),
            ("unreadable_output", "1"),
            ("message", "1"),
            ("control_request", "1"),
            ("answer", "1"),
            ("result", "1"),
            ("prompt", "2"),
            ("unreadable_output", "2"),
            ("message", "2"),
            ("closed", "2"),
        ]
    );
    assert_eq!(lines[0]["payload"]["delivery"], "d1");
    assert_eq!(lines[0]["payload"]["text"], "private words");
    assert_eq!(lines[2]["payload"]["bytes"], 13);
    assert_eq!(lines[3]["event_id"], "a1");
    let said = &lines[3]["payload"]["message"]["message"]["content"];
    assert_eq!(said, "spoken text");
    assert_eq!(lines[6]["event_id"], "e1");
    let counted = &lines[6]["payload"]["not_recorded"];
    assert_eq!(*counted, json!({"stream_event": 1}));
    assert_eq!(lines[10]["payload"]["turn_open"], true);
    assert_eq!(
        lines[10]["payload"]["not_recorded"],
        json!({"init_unchanged": 1, "stream_event": 1})
    );
    let process = crate::live_events::boot_id();
    for line in &lines {
        assert_eq!(line["route"], "stream");
        assert_eq!(line["session_id"], "s1");
        assert_eq!(line["payload"]["connection"], json!(hello.incarnation));
        assert_eq!(line["payload"]["boot_id"], json!(process));
        assert!(line["payload"]["pid"].is_u64());
    }
}

struct Hosting {
    dir: tempfile::TempDir,
    config: HostConfig,
    server: Option<std::thread::JoinHandle<std::io::Result<()>>>,
    reports: Reports,
    events: mpsc::Receiver<Report>,
}

impl Hosting {
    fn spool(&self) -> &Path {
        self.config.spool.as_deref().unwrap()
    }

    fn start(harness: &str, protocol: StdioProtocol, agent: &str, session: Option<&str>) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let program = script(
            dir.path(),
            "agent",
            &agent.replacen("#!/bin/sh", "#!/bin/sh\necho $$ > agent.pid", 1),
        );
        let (tx, events) = mpsc::channel();
        let config = HostConfig {
            harness: harness.into(),
            protocol,
            argv: vec![
                program.to_string_lossy().into_owned(),
                dir.path().join("log").to_string_lossy().into_owned(),
            ],
            cwd: dir.path().to_owned(),
            socket: dir.path().join("hosts").join("key.sock"),
            spool: Some(dir.path().join("spool")),
            session_id: session.map(str::to_owned),
        };
        let server = {
            let config = config.clone();
            std::thread::spawn(move || serve(&config))
        };
        wait_until("the host's socket", || {
            config.socket.exists() && dir.path().join("agent.pid").exists()
        });
        Self {
            dir,
            config,
            server: Some(server),
            reports: Reports::new(tx),
            events,
        }
    }

    fn log(&self) -> String {
        std::fs::read_to_string(self.dir.path().join("log")).unwrap_or_default()
    }

    fn connect(&self) -> (HostedStdio, HostHello) {
        HostedStdio::connected(
            crate::socket::connect(&self.config.socket).unwrap(),
            Join {
                protocol: self.config.protocol,
                resume: None,
            },
            self.reports.clone(),
            Instant::now() + HOST_WAIT,
        )
        .unwrap()
    }

    fn record(&self, hello: &HostHello) -> Record {
        Record {
            session: hello.session.clone(),
            protocol: self.config.protocol.host(),
            incarnation: Some(hello.incarnation.clone()),
            started_by: polylogue_model::Author::Operator,
            start_request: None,
        }
    }

    fn reconnect(&self, hello: &HostHello) -> (HostedStdio, HostHello) {
        HostedStdio::reattach(
            &self.config.socket,
            &self.record(hello),
            self.reports.clone(),
        )
        .unwrap()
    }

    fn stop_agent(&self) {
        let pid = std::fs::read_to_string(self.dir.path().join("agent.pid"))
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        stop_agent(pid);
    }

    fn quit(&mut self) {
        self.stop_agent();
        self.server.take().unwrap().join().unwrap().unwrap();
    }

    fn outcome(&self) -> (String, Result<(), SendFailure>) {
        let Report::Sent { delivery, sent } = self.events.recv_timeout(HOST_WAIT).unwrap() else {
            panic!("expected a queued prompt outcome")
        };
        (delivery, sent)
    }

    fn failure(&self, expected: &str) {
        let Report::Failed { delivery, detail } = self.events.recv_timeout(HOST_WAIT).unwrap()
        else {
            panic!("expected a failed prompt")
        };
        assert_eq!(delivery, expected);
        assert!(detail.contains("prompt failed"), "{detail}");
    }
}

/// A daemon connection that goes away leaves the hosted agent running: a
/// new connection reattaches within 2 s, gets the permission request the
/// first connection never answered, answers it, and the turn finishes;
/// the next prompt runs too. The agent counts every prompt: none is lost
/// and none is sent twice.
#[test]
fn a_hosted_session_survives_its_daemon_connection() {
    finish_prompt(true, true);
}

#[test]
fn a_reattached_hosted_session_accepts_the_next_prompt_after_an_error() {
    finish_prompt(false, true);
}

#[test]
fn an_attached_acp_session_accepts_the_next_prompt_after_a_result_or_error() {
    finish_prompt(true, false);
    finish_prompt(false, false);
}

fn finish_prompt(first_succeeds: bool, reattach: bool) {
    let mut hosting = Hosting::start("gemini-cli", StdioProtocol::Acp, ACP_AGENT, None);
    let (first, start) = hosting.connect();
    assert_eq!(start.session, "gemini-cli:s1");
    assert!(matches!(first_prompt(&first), Ok(Reply::Sent(true))));
    let shown = question(&first);
    let turn = first.turn().unwrap().unwrap();
    let second = if reattach {
        assert!(
            !first
                .send_before("drop on disconnect", "discard", None)
                .unwrap()
        );
        drop(first);
        let (second, hello) = hosting.reconnect(&start);
        assert_eq!(hello.active.as_deref(), Some("first-delivery"));
        assert_eq!(hello.submitted, 1);
        assert_eq!(hello.view.question.as_ref(), Some(&shown));
        assert_eq!(hello.view.waiting, 0);
        assert!(!second.queued("discard"));
        second
    } else {
        first
    };
    assert_eq!(question(&second), shown);
    assert!(
        !second
            .send_before("second turn", "queued-success", None)
            .unwrap()
    );
    assert!(second.queued("queued-success"));
    second.answer(&shown, first_succeeds, None).unwrap();
    // The first prompt finishes and the queued one is sent.
    wait_until("the second prompt", || {
        std::fs::read_to_string(hosting.dir.path().join("log")).is_ok_and(|n| n.trim() == "2")
    });
    let next = question(&second);
    if !first_succeeds {
        hosting.failure("first-delivery");
    }
    assert_eq!(hosting.outcome(), ("queued-success".into(), Ok(())));
    assert!(matches!(
        second.interrupt(Some(turn)),
        Err(SendFailure::NotSent(_))
    ));
    assert_eq!(question(&second), next);
    second.answer(&next, true, None).unwrap();
    wait_until("the second turn's end", || !second.view().unwrap().busy);
    assert_eq!(hosting.log().trim(), "2", "every prompt ran exactly once");
    hosting.quit();
    wait_until("the closed host connection", || !second.open());
    assert!(hosting.events.try_recv().is_err());
    // The host wrote the session's statuses, then its end, and left.
    let lines = status_lines(hosting.spool());
    let words: Vec<&str> = lines.iter().filter_map(|(_, w)| w.as_deref()).collect();
    assert_eq!(
        words,
        [
            "busy", "blocked", "busy", "idle", "busy", "blocked", "busy", "idle"
        ]
    );
    assert_eq!(lines.last().unwrap().0, "HostedEnded");
    assert!(!hosting.config.socket.exists());
}

/// A host that exits during a prompt never receives the local waiting
/// prompts. Each waiting delivery gets one drop outcome; a prompt already
/// written keeps its outcome and is never resent.
#[test]
fn acp_eof_reports_unsent_queued_deliveries_once() {
    let mut hosting = Hosting::start("gemini-cli", StdioProtocol::Acp, ACP_AGENT, None);
    let client = hosting.connect().0;
    assert!(
        client
            .send_before("running turn", "already-written", None)
            .unwrap()
    );
    let _ = question(&client);
    assert!(
        !client
            .send_before("waiting one", "queued-one", None)
            .unwrap()
    );
    assert!(
        !client
            .send_before("waiting two", "queued-two", None)
            .unwrap()
    );
    hosting.quit();
    wait_until("EOF from the host", || !client.open());
    assert_eq!(hosting.log().trim(), "1");
    for expected in ["queued-one", "queued-two"] {
        let (id, result) = hosting.outcome();
        assert_eq!(id, expected);
        assert!(matches!(result, Err(SendFailure::NotSent(_))));
    }
    assert!(matches!(
        client.send_before("after EOF", "rejected", None),
        Err(SendFailure::NotSent(_))
    ));
    assert!(hosting.events.try_recv().is_err());
}

/// Messages waiting behind a running prompt are counted as they join the
/// queue, and the count drops to zero when an interrupt drops them.
#[test]
fn the_waiting_messages_are_reported_each_time_their_number_changes() {
    let mut hosting = Hosting::start("gemini-cli", StdioProtocol::Acp, ACP_AGENT, None);
    let client = hosting.connect().0;
    assert!(client.send_before("running turn", "running", None).unwrap());
    assert!(!client.send_before("waiting one", "one", None).unwrap());
    assert!(!client.send_before("waiting two", "two", None).unwrap());
    client.interrupt(None).unwrap();
    for id in ["one", "two"] {
        let (delivery, result) = hosting.outcome();
        assert_eq!(delivery, id);
        assert!(matches!(result, Err(SendFailure::NotSent(_))));
    }
    hosting.quit();
    let counts: Vec<_> = std::fs::read_dir(hosting.spool().join("registry"))
        .unwrap()
        .flatten()
        .flat_map(|entry| {
            std::fs::read_to_string(entry.path())
                .unwrap()
                .lines()
                .filter_map(|line| {
                    let event: Value = serde_json::from_str(line).unwrap();
                    event["payload"]["queued"].as_u64()
                })
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(counts, [1, 2, 0]);
}

/// ACP round trips: a message prompts an idle agent, an interrupt cancels the
/// running prompt, and a denial selects the reject option.
#[test]
fn acp_prompts_cancels_and_answers_through_the_protocol() {
    let mut hosting = Hosting::start("gemini-cli", StdioProtocol::Acp, ACP_AGENT, None);
    let client = hosting.connect().0;
    assert_eq!(
        client.interrupt(None).unwrap_err().to_string(),
        "no prompt is running"
    );
    client.send_before("work", "work", None).unwrap();
    wait_until("the permission request", || {
        client.request().unwrap().is_some()
    });
    client.interrupt(None).unwrap();
    wait_until("the cancelled prompt's end", || {
        !client.view().unwrap().busy
    });
    // The cancel came first, then the pending permission was answered
    // `cancelled`, and only then did the agent end the prompt.
    assert_eq!(
        std::fs::read_to_string(hosting.dir.path().join("log.cancel")).unwrap(),
        "cancel\ncancelled\n"
    );
    assert!(client.request().unwrap().is_none());
    let request = json!({"id": 7, "params": {"options": [
        {"optionId": "always", "kind": "allow_always"},
        {"optionId": "never", "kind": "reject_once"}]}});
    assert_eq!(
        answer_message(StdioProtocol::Acp, &request, false, None),
        json!({"jsonrpc": "2.0", "id": 7, "result": {"outcome": {"outcome": "selected", "optionId": "never"}}})
    );
    assert_eq!(
        answer_message(
            StdioProtocol::Acp,
            &json!({"id": 8, "params": {"options": []}}),
            true,
            None
        ),
        json!({"jsonrpc": "2.0", "id": 8, "result": {"outcome": {"outcome": "cancelled"}}})
    );
    hosting.quit();
}

/// Claude Code stream-json round trips: a message is a user message, the
/// tool permission the agent asks is answered with its input, a denial
/// carries its reason, and an interrupt is a control request; the host
/// writes busy, blocked and idle for the session it was started with.
#[test]
fn claude_stream_json_steers_answers_and_interrupts() {
    let id = "0199a1b2-3c4d-7e8f-9012-345678901234";
    let mut hosting = Hosting::start(
        "claude-code",
        StdioProtocol::ClaudeStreamJson,
        CLAUDE_AGENT,
        Some(id),
    );
    let client = hosting.connect().0;
    client
        .send_before("look around", "look around", None)
        .unwrap();
    wait_until("the tool permission", || {
        client.request().unwrap().is_some()
    });

    client.answer(&question(&client), true, None).unwrap();
    wait_until("the approval", || hosting.log().contains("allow"));
    let approval: Value = serde_json::from_str(hosting.log().lines().next().unwrap()).unwrap();
    assert_eq!(approval["response"]["request_id"], "r1");
    assert_eq!(
        approval["response"]["response"]["updatedInput"],
        json!({"command": "ls"})
    );
    // The second message starts a second turn only after the first ended.
    wait_until("the first turn's end", || {
        status_lines(hosting.spool())
            .iter()
            .any(|(_, word)| word.as_deref() == Some("idle"))
    });
    client.send_before("and again", "and again", None).unwrap();
    wait_until("the second permission", || {
        client.request().unwrap().is_some()
    });
    client
        .answer(&question(&client), false, Some("not now"))
        .unwrap();
    wait_until("the denial", || hosting.log().contains("not now"));
    client.interrupt(None).unwrap();
    wait_until("the interrupt", || hosting.log().contains("interrupted"));
    hosting.quit();
    let lines = status_lines(hosting.spool());
    let words: Vec<&str> = lines.iter().filter_map(|(_, w)| w.as_deref()).collect();
    assert_eq!(
        words,
        [
            "busy", "blocked", "busy", "idle", "busy", "blocked", "busy", "idle"
        ]
    );
    let rows: Vec<Value> = std::fs::read_dir(hosting.spool().join("registry"))
        .unwrap()
        .flatten()
        .flat_map(|e| {
            std::fs::read_to_string(e.path())
                .unwrap()
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect::<Vec<Value>>()
        })
        .collect();
    for row in &rows {
        assert_eq!(row["session_id"], id);
        assert_eq!(row["provider"], "claude-code");
    }
}

#[test]
fn claude_reattachment_keeps_the_current_permission_after_an_earlier_result() {
    let id = "0199a1b2-3c4d-7e8f-9012-345678901234";
    let agent = r#"#!/bin/sh
n=0
while IFS= read -r line; do
  case "$line" in
    *'"type":"user"'*)
      n=$((n+1))
      if [ "$n" -eq 2 ]; then
        tries=0
        while [ ! -f finish-first ]; do
          tries=$((tries+1))
          [ "$tries" -lt 1000 ] || exit 4
          sleep 0.01
        done
        printf '{"type":"result","subtype":"success"}\n'
      fi
      printf '{"type":"control_request","request_id":"r%s","request":{"subtype":"can_use_tool","tool_name":"Bash","input":{"command":"ls"}}}\n' "$n" ;;
    *'"behavior":"allow"'*) echo "$line" >> "$1"; printf '{"type":"result","subtype":"success"}\n' ;;
  esac
done
"#;
    let mut hosting = Hosting::start(
        "claude-code",
        StdioProtocol::ClaudeStreamJson,
        agent,
        Some(id),
    );
    let (first, start) = hosting.connect();
    first.send_before("first turn", "a", None).unwrap();
    let old = question(&first);
    first.send_before("second turn", "b", None).unwrap();
    assert_eq!(first.view().unwrap().waiting, 1);
    drop(first);
    std::fs::write(hosting.dir.path().join("finish-first"), "").unwrap();
    wait_until("the current permission", || {
        status_lines(hosting.spool())
            .iter()
            .filter(|(_, word)| word.as_deref() == Some("blocked"))
            .count()
            == 2
    });

    let (second, hello) = hosting.reconnect(&start);
    assert!(hello.active.is_none());
    assert_eq!(hello.submitted, 2);
    let current = question(&second);
    assert_ne!(current, old);
    assert!(matches!(
        second.answer(&old, true, None),
        Err(SendFailure::NotSent(_))
    ));
    second.answer(&current, true, None).unwrap();
    wait_until("the current approval", || hosting.log().contains("r2"));
    hosting.quit();
}

/// Records round-trip, and removing one takes its socket with it.
#[test]
fn records_list_every_hosted_session() {
    let dir = tempfile::tempdir().unwrap();
    let codex = Record {
        session: "codex:t1".into(),
        protocol: HostProtocol::CodexAppServer,
        incarnation: None,
        started_by: polylogue_model::Author::Operator,
        start_request: None,
    };
    write_record(dir.path(), "codex-t1", &codex).unwrap();
    std::fs::write(dir.path().join("hermes-x.sock"), b"").unwrap();
    let hermes = Record {
        session: "hermes:x".into(),
        protocol: HostProtocol::Acp,
        incarnation: Some("launch".into()),
        started_by: polylogue_model::Author::Unattributed,
        start_request: None,
    };
    write_record(dir.path(), "hermes-x", &hermes).unwrap();
    assert_eq!(
        records(dir.path())
            .into_iter()
            .collect::<std::io::Result<Vec<_>>>()
            .unwrap(),
        [
            (String::from("codex-t1"), codex),
            (String::from("hermes-x"), hermes)
        ]
    );
    remove(dir.path(), "hermes-x");
    assert!(!dir.path().join("hermes-x.sock").exists());
    assert_eq!(records(dir.path()).len(), 1);
    assert_eq!(
        agent_command("claude-code", Some("7f3a2c10-0002-4000-8000-000000000002"))
            .unwrap()
            .unwrap(),
        [
            "claude",
            "-p",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--include-hook-events",
            "--permission-prompts",
            "host",
            "--session-id=7f3a2c10-0002-4000-8000-000000000002",
        ]
    );
    assert!(agent_command("claude-code", Some("--settings={}")).is_err());
    assert_eq!(agent_command("claude-code", None), Ok(None));
    assert_eq!(
        agent_command("hermes", None).unwrap().unwrap(),
        ["hermes", "acp"]
    );
}

#[test]
fn a_cancelled_claude_question_cannot_answer_a_reused_wire_id_or_another_host() {
    let agent = r#"#!/bin/sh
ask() {
  printf '%s\n' '{"type":"control_request","request_id":"same","request":{"subtype":"can_use_tool","input":{"command":"ls"}}}'
}
while IFS= read -r line; do
  case "$line" in
    *'"type":"user"'*) ask ;;
    *'"subtype":"interrupt"'*)
      printf '%s\n' '{"type":"control_cancel_request","request_id":"same"}'
      ask ;;
    *'"type":"control_response"'*) echo "$line" >> "$1" ;;
  esac
done
"#;
    let start = || {
        Hosting::start(
            "claude-code",
            StdioProtocol::ClaudeStreamJson,
            agent,
            Some("s1"),
        )
    };
    let mut one = start();
    let (first, hello) = one.connect();
    assert!(matches!(first_prompt(&first), Ok(Reply::Sent(true))));
    let old = question(&first);
    first.interrupt(None).unwrap();
    wait_until("the replacement request", || {
        first.request().unwrap().is_some_and(|id| id != old)
    });
    let replacement = question(&first);
    let (client, view) = one.reconnect(&hello);
    assert_eq!(view.view.question.as_ref(), Some(&replacement));
    assert!(matches!(
        client.answer(&old, true, None),
        Err(SendFailure::NotSent(_))
    ));
    assert_eq!(question(&client), replacement);
    assert!(one.log().is_empty());
    client
        .answer(&replacement, false, Some("deny replacement"))
        .unwrap();
    assert!(matches!(
        client.answer(&replacement, true, None),
        Err(SendFailure::NotSent(_))
    ));
    wait_until("the exact answer", || {
        one.log().contains("deny replacement")
    });
    assert_eq!(one.log().lines().count(), 1);
    one.quit();

    let mut two = start();
    let (second, new) = two.connect();
    assert_ne!(new.incarnation, hello.incarnation);
    assert!(
        HostedStdio::reattach(&two.config.socket, &one.record(&hello), two.reports.clone())
            .is_err()
    );
    assert!(matches!(first_prompt(&second), Ok(Reply::Sent(true))));
    assert!(matches!(
        second.answer(&old, true, None),
        Err(SendFailure::NotSent(_))
    ));
    assert!(second.request().unwrap().is_some());
    assert!(two.log().is_empty());
    two.quit();
}

#[test]
fn acp_lost_reply_after_handoff_retains_only_active_submission_evidence() {
    let mut hosting = Hosting::start("gemini-cli", StdioProtocol::Acp, ACP_AGENT, None);
    let (client, hello) = hosting.connect();
    let (next, empty) = hosting.reconnect(&hello);
    wait_until("old connection was fenced", || !client.open());
    assert_eq!(empty.submitted, 0);
    assert!(matches!(
        client.send_before("stale", "never", None),
        Err(SendFailure::NotSent(_))
    ));
    let expired = polylogue_model::Timestamp::from_unix_ms(0).unwrap();
    assert!(matches!(
        next.send_before("late", "late", Some((expired, &|| Ok(())))),
        Err(SendFailure::NotSent(_))
    ));
    drop(next);

    // Write a complete call but never read its reply. The actual harness
    // log proves the handoff occurred before the socket was dropped.
    let socket = crate::socket::connect(&hosting.config.socket).unwrap();
    let send = |bytes: Vec<u8>| {
        crate::socket::send_until(&socket, &bytes, Instant::now() + HOST_WAIT).unwrap()
    };
    send(
        wire::frame(&Join {
            protocol: StdioProtocol::Acp,
            resume: Some((hello.session.clone(), hello.incarnation.clone())),
        })
        .unwrap(),
    );
    assert!(matches!(
        wire::receive::<Event>(&socket, Some(Instant::now() + HOST_WAIT)),
        Ok(Event::Hello(_))
    ));
    send(
        wire::frame(&Call::Send {
            delivery: "lost".into(),
            text: "one".into(),
            first: true,
            before: None,
        })
        .unwrap(),
    );
    wait_until("the issued prompt", || hosting.log().trim() == "1");
    drop(socket);
    let (last, proof) = hosting.reconnect(&hello);
    assert_eq!(proof.submitted, 1);
    assert_eq!(proof.active.as_deref(), Some("lost"));
    last.answer(&question(&last), true, None).unwrap();
    wait_until("the completed prompt", || !last.view().unwrap().busy);
    let (_, finished) = hosting.reconnect(&hello);
    assert_eq!(finished.submitted, 1);
    assert_eq!(finished.active, None);
    assert_eq!(hosting.log().trim(), "1");
    hosting.quit();
}

#[test]
fn acp_rejects_an_unsupported_method_and_distinguishes_first_from_late_errors() {
    let agent = r#"#!/bin/sh
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\("[^"]*"\).*/\1/p')
  case "$line" in
    *'"method":"initialize"'*) printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":1}}\n' "$id" ;;
    *'"method":"session/new"'*) printf '{"jsonrpc":"2.0","id":%s,"result":{"sessionId":"s1"}}\n' "$id" ;;
    *'"method":"session/prompt"'*)
      prompt=$id
      printf '%s\n' '{"jsonrpc":"2.0","id":7,"method":"fs/read_text_file","params":{}}' ;;
    *'-32601'*)
      echo "$line" >> "$1"
      printf '%s\n' '{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"another"}}'
      printf '{"jsonrpc":"2.0","id":%s,"error":{"code":-32603,"message":"prompt failed"}}\n' "$prompt" ;;
  esac
done
"#;
    for update in [false, true] {
        let agent = if update {
            agent.replace("another", "s1")
        } else {
            agent.into()
        };
        let mut hosting = Hosting::start("gemini-cli", StdioProtocol::Acp, &agent, None);
        let (client, _) = hosting.connect();
        let reply = first_prompt(&client).unwrap();
        if update {
            assert!(matches!(reply, Reply::Sent(true)));
            hosting.failure("first-delivery");
        } else {
            assert!(matches!(reply,Reply::FirstFailed(detail) if detail.contains("prompt failed")));
        }
        assert_eq!(client.request().unwrap(), None);
        let refusal: Value = serde_json::from_str(&hosting.log()).unwrap();
        assert_eq!(refusal["id"], 7);
        assert_eq!(refusal["error"]["code"], -32601);
        hosting.quit();
    }
}

#[test]
fn a_first_output_stands_even_when_the_agent_exits_immediately_after_it() {
    let mut hosting = Hosting::start(
        "claude-code",
        StdioProtocol::ClaudeStreamJson,
        r#"#!/bin/sh
IFS= read -r line
printf '%s\n' '{"type":"system","subtype":"init"}'
echo 'later error' >&2
exit 3
"#,
        Some("s1"),
    );
    let (client, _) = hosting.connect();
    assert!(matches!(first_prompt(&client), Ok(Reply::Sent(true))));
    hosting.server.take().unwrap().join().unwrap().unwrap();
    wait_until("the host exit", || !client.open());
    assert_eq!(
        status_lines(hosting.spool()).last().unwrap().0,
        "HostedEnded"
    );
}

#[test]
fn incomplete_frames_expire_and_cannot_be_used_as_calls() {
    let (mut writer, reader) = UnixStream::pair().unwrap();
    writer.write_all(&u32::MAX.to_be_bytes()).unwrap();
    writer.write_all(b"{").unwrap();
    let now = Instant::now();
    let error =
        wire::receive::<Event>(&reader, Some(now + Duration::from_millis(100))).unwrap_err();
    assert!(matches!(
        error.kind(),
        std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
    ));
}

#[test]
fn an_old_readers_late_receipt_cannot_reach_the_next_run() {
    let mut hosting = Hosting::start("gemini-cli", StdioProtocol::Acp, ACP_AGENT, None);
    let (first, start) = hosting.connect();
    assert!(matches!(first_prompt(&first), Ok(Reply::Sent(true))));
    let pending = question(&first);
    assert!(!first.send_before("queued", "after-first", None).unwrap());
    // A call that already holds the connection can finish across the
    // cutoff. Neither its queued handoff nor the subsequent failure can
    // enter the old run after report admission closes.
    hosting.reports.close();
    first.answer(&pending, false, None).unwrap();
    let next = question(&first);
    assert!(matches!(
        hosting.events.try_recv(),
        Err(mpsc::TryRecvError::Disconnected)
    ));
    let (tx, events) = mpsc::channel();
    hosting.reports = Reports::new(tx);
    hosting.events = events;
    let (second, hello) = hosting.reconnect(&start);
    assert_eq!(hello.active.as_deref(), Some("after-first"));
    assert_eq!(hello.submitted, 2);
    assert!(hosting.events.try_recv().is_err());
    second.answer(&next, false, None).unwrap();
    hosting.failure("after-first");
    assert_eq!(hosting.log().trim(), "2");
    hosting.quit();
}

#[test]
fn an_empty_host_can_be_retired_but_a_submitted_turn_cannot() {
    let mut empty = Hosting::start("gemini-cli", StdioProtocol::Acp, ACP_AGENT, None);
    let (client, start) = empty.connect();
    let (replacement, hello) = empty.reconnect(&start);
    assert_eq!(hello.submitted, 0);
    replacement.stop();
    empty.server.take().unwrap().join().unwrap().unwrap();
    assert!(empty.log().is_empty());
    assert!(!empty.config.socket.exists());
    drop(client);

    let mut running = Hosting::start("gemini-cli", StdioProtocol::Acp, ACP_AGENT, None);
    let (client, _) = running.connect();
    assert!(matches!(first_prompt(&client), Ok(Reply::Sent(true))));
    let pending = question(&client);
    assert!(matches!(
        client.exchange(Call::StopEmpty, None),
        Err(SendFailure::NotSent(_))
    ));
    assert_eq!(question(&client), pending);
    running.quit();
}
