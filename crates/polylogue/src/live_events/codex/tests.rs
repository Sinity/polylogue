use super::*;

fn now() -> jiff::Timestamp {
    jiff::Timestamp::from_second(1_790_000_000).unwrap()
}

/// A Codex app-server that answers `thread/loaded/list` from the file
/// `threads` and `thread/read` from the file `status` in `dir`, every other
/// request with an empty result, and sends `notifications` once a client is
/// initialized.
fn fake_codex(dir: &Path, notifications: Vec<Value>) -> crate::live_events::fake_codex::FakeCodex {
    use crate::live_events::fake_codex::FakeCodex;
    let files = dir.to_owned();
    let read = move |name: &str| -> Value {
        serde_json::from_str(&std::fs::read_to_string(files.join(name)).unwrap()).unwrap()
    };
    FakeCodex::start(
        &dir.join("app-server-control.sock"),
        notifications,
        move |request| match request["method"].as_str() {
            Some("thread/loaded/list") => json!({"data": read("threads"), "nextCursor": null}),
            Some("thread/read") => {
                json!({"thread": {"id":request["params"]["threadId"], "status": read("status")}})
            }
            _ => json!({}),
        },
    )
}

#[test]
fn closing_signals_the_reader_before_waiting_for_its_socket() {
    use std::sync::atomic::Ordering;
    let dir = tempfile::tempdir().unwrap();
    let _server: crate::live_events::fake_codex::FakeCodex = fake_codex(dir.path(), Vec::new());
    let connection = CodexConnection::open(&dir.path().join("app-server-control.sock")).unwrap();
    let socket = std::sync::Arc::clone(&connection.socket);
    let open = std::sync::Arc::clone(&connection.open);
    // Stand in for a read which has not yet returned. The close handshake
    // must wait for the socket, but requesting the reader's exit must not.
    connection.writers.fetch_add(1, Ordering::AcqRel);
    let reading = socket.lock().unwrap();
    connection.writers.fetch_sub(1, Ordering::AcqRel);
    assert!(open.load(Ordering::Acquire));
    let closing = std::thread::spawn(move || drop(connection));
    let deadline = Instant::now() + Duration::from_secs(2);
    while open.load(Ordering::Acquire) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    let signalled = !open.load(Ordering::Acquire);
    drop(reading);
    closing.join().unwrap();
    assert!(signalled);
}

/// The Codex status reader writes one registry line per thread status
/// change, the status object whole, `notLoaded` when a thread leaves the
/// loaded list, and nothing while the control socket is absent.
#[test]
fn the_codex_reader_writes_each_thread_status_change_once() {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("app-server-control.sock");
    let thread = "0199a1b2-3c4d-7e8f-9012-345678901234";
    let set = |threads: &str, status: &str| {
        std::fs::write(dir.path().join("threads"), threads).unwrap();
        std::fs::write(dir.path().join("status"), status).unwrap();
    };
    let words = |lines: &[Value]| -> Vec<(String, String)> {
        lines
            .iter()
            .map(|l| {
                assert_eq!(l["route"], "registry");
                assert_eq!(l["provider"], "codex");
                (
                    l["session_id"].as_str().unwrap().to_owned(),
                    l["payload"]["status"].as_str().unwrap().to_owned(),
                )
            })
            .collect()
    };
    let mut reader = CodexStatus::new(socket.clone(), Default::default());
    set(&format!(r#"["{thread}"]"#), r#"{"type":"idle"}"#);
    // No control socket: no connection and no lines.
    assert!(
        reader
            .read(now(), &crossbeam_channel::never())
            .unwrap()
            .is_empty()
    );
    let server = fake_codex(dir.path(), Vec::new());
    assert_eq!(
        words(&reader.read(now(), &crossbeam_channel::never()).unwrap()),
        vec![(thread.to_owned(), "idle".to_owned())]
    );
    assert!(
        reader
            .read(now(), &crossbeam_channel::never())
            .unwrap()
            .is_empty(),
        "no change, no line"
    );
    set(
        &format!(r#"["{thread}"]"#),
        r#"{"type":"active","activeFlags":["waitingOnApproval"]}"#,
    );
    let lines = reader.read(now(), &crossbeam_channel::never()).unwrap();
    assert_eq!(
        words(&lines),
        vec![(thread.to_owned(), "waitingOnApproval".to_owned())]
    );
    assert_eq!(
        lines[0]["payload"]["registry"]["status"]["activeFlags"][0],
        "waitingOnApproval"
    );
    set("[null]", r#"{"type":"idle"}"#);
    assert!(
        reader
            .read(now(), &crossbeam_channel::never())
            .unwrap()
            .is_empty()
    );
    assert!(reader.retry_at.take().is_some());
    // An invalid page must not have cleared the last complete observation.
    set("[]", r#"{"type":"idle"}"#);
    assert_eq!(
        words(&reader.read(now(), &crossbeam_channel::never()).unwrap()),
        vec![(thread.to_owned(), "notLoaded".to_owned())]
    );
    drop(server);
    std::fs::remove_file(&socket).unwrap();
    assert!(
        reader
            .read(now(), &crossbeam_channel::never())
            .unwrap()
            .is_empty()
    );
}

/// A `thread/status/changed` notification becomes one line, unless the status
/// is the one already seen; other notifications are ignored.
#[test]
fn the_codex_reader_turns_status_notifications_into_lines() {
    let dir = tempfile::tempdir().unwrap();
    let thread = "0199a1b2-3c4d-7e8f-9012-345678901234";
    let changed = json!({"method": "thread/status/changed", "params": {"threadId": thread,
        "status": {"type": "active", "activeFlags": ["waitingOnUserInput"]}}});
    let other = json!({"method": "thread/started", "params": {}});
    let server = fake_codex(dir.path(), vec![changed.clone(), changed, other]);
    let mut reader = CodexStatus::new(server.socket.clone(), Default::default());
    reader.connection = Some(CodexConnection::open(&server.socket).unwrap());
    let wait = Duration::from_secs(5);
    let running = crossbeam_channel::never();
    let WaitOutcome::Arrived(line) = reader.next_change(wait, now(), &running) else {
        panic!("the status change is a line");
    };
    assert_eq!(line["event"], "ThreadStatus");
    assert_eq!(line["session_id"], thread);
    assert_eq!(line["payload"]["status"], "waitingOnUserInput");
    assert_eq!(
        reader.next_change(wait, now(), &running),
        WaitOutcome::Quiet,
        "same status again"
    );
    assert_eq!(
        reader.next_change(wait, now(), &running),
        WaitOutcome::Quiet,
        "another method"
    );
    assert_eq!(
        reader.next_change(Duration::from_millis(50), now(), &running),
        WaitOutcome::Quiet
    );
}

#[test]
fn stopping_during_a_loaded_page_neither_reads_more_nor_publishes_partial_status() {
    use crate::live_events::fake_codex::FakeCodex;
    let dir = tempfile::tempdir().unwrap();
    let (stop, stopped) = crossbeam_channel::bounded(1);
    let (requested, requests) = crossbeam_channel::unbounded();
    let server = FakeCodex::start(&dir.path().join("control.sock"), vec![], move |request| {
        let method = request["method"].as_str().unwrap();
        requested.send(method.to_owned()).unwrap();
        match method {
            "thread/loaded/list" if request["params"]["cursor"].is_null() => {
                stop.send(()).unwrap();
                json!({"data": ["first"], "nextCursor": "more"})
            }
            "thread/loaded/list" => json!({"data": [], "nextCursor": null}),
            _ => json!({}),
        }
    });
    let mut reader = CodexStatus::new(server.socket.clone(), Default::default());
    assert_eq!(reader.read(now(), &stopped), None);
    assert_eq!(
        requests.try_iter().collect::<Vec<_>>(),
        ["initialize", "thread/loaded/list"]
    );
    assert_eq!(reader.reach.reason(), None);
}

#[test]
fn codex_reuses_a_healthy_connection_and_resumes_after_a_disconnect() {
    use crate::live_events::fake_codex::FakeCodex;
    let dir = tempfile::tempdir().unwrap();
    let (opened, connections) = crossbeam_channel::unbounded();
    let server = FakeCodex::start(&dir.path().join("control.sock"), vec![], move |request| {
        match request["method"].as_str() {
            Some("initialize") => {
                opened.send(()).unwrap();
                json!({})
            }
            Some("thread/loaded/list") => {
                json!({"data": ["0199a1b2-3c4d-7e8f-9012-345678901234"], "nextCursor": null})
            }
            _ => {
                json!({"thread": {"id":request["params"]["threadId"], "status": {"type": "idle"}}})
            }
        }
    });
    let mut reader = CodexStatus::new(server.socket.clone(), Default::default());
    let running = crossbeam_channel::never();
    assert_eq!(reader.read(now(), &running).unwrap().len(), 1);
    assert!(reader.read(now(), &running).unwrap().is_empty());
    assert_eq!(connections.try_iter().count(), 1);
    server.close_connections();
    assert_eq!(
        reader.next_change(Duration::from_secs(5), now(), &running),
        WaitOutcome::Closed
    );
    assert!(reader.reach.reason().is_some());
    reader.retry_at = Some(Instant::now() + Duration::from_secs(60));
    assert!(reader.read(now(), &running).unwrap().is_empty());
    assert_eq!(connections.try_iter().count(), 0);
    reader.retry_at = Some(Instant::now());
    assert!(reader.read(now(), &running).unwrap().is_empty());
    assert_eq!(connections.try_iter().count(), 1);
    assert_eq!(reader.reach.reason(), None);
}

/// A stop ends the reader's wait for a status change at once, connected or
/// not: the wait is given an hour and the stop is already signalled.
#[test]
fn a_stop_ends_the_codex_readers_wait() {
    let dir = tempfile::tempdir().unwrap();
    let server = fake_codex(dir.path(), Vec::new());
    let hour = Duration::from_secs(3600);
    let (stop, stopped) = crossbeam_channel::bounded::<()>(0);
    drop(stop);
    let mut reader = CodexStatus::new(server.socket.clone(), Default::default());
    assert_eq!(
        reader.next_change(hour, now(), &stopped),
        WaitOutcome::Stopped
    );
    reader.connection = Some(CodexConnection::open(&server.socket).unwrap());
    assert_eq!(
        reader.next_change(hour, now(), &stopped),
        WaitOutcome::Stopped
    );
}

/// A control socket that speaks another transport than the WebSocket
/// JSON-RPC of Codex's app-server is refused at once with an error that
/// names the transport, and the status reader records that the app-server
/// does not answer, which acts then report; a working connection clears it.
#[test]
fn a_codex_socket_of_another_transport_is_refused_by_name() {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("app-server-control.sock");
    crate::live_events::fake_codex::json_lines_server(&socket);
    let error = match CodexConnection::open(&socket) {
        Ok(_) => panic!("a JSON-lines socket was taken for the app-server"),
        Err(error) => error,
    };
    assert!(
        error
            .get_ref()
            .is_some_and(|cause| cause.is::<CodexTransport>()),
        "{error}"
    );
    assert!(
        error
            .to_string()
            .contains("did not accept a WebSocket JSON-RPC connection"),
        "{error}"
    );
    let reach = CodexReach::default();
    let mut reader = CodexStatus::new(socket.clone(), reach.clone());
    assert!(
        reader
            .read(now(), &crossbeam_channel::never())
            .unwrap()
            .is_empty()
    );
    let reason = reach.unavailable(&socket).expect("the failure is recorded");
    assert!(reason.contains("WebSocket"), "{reason}");
    assert_eq!(reach.unavailable(&dir.path().join("other.sock")), None);
    std::fs::remove_file(&socket).unwrap();
    let server = fake_codex(dir.path(), Vec::new());
    std::fs::write(dir.path().join("threads"), "[]").unwrap();
    reader.backoff = Duration::ZERO;
    reader.retry_at = None;
    assert!(
        reader
            .read(now(), &crossbeam_channel::never())
            .unwrap()
            .is_empty()
    );
    assert_eq!(reach.reason(), None);
    drop(server);
}

#[test]
fn a_failed_codex_connection_waits_longer_each_time_up_to_a_minute() {
    let mut waits = Vec::new();
    let mut wait = Duration::ZERO;
    for _ in 0..9 {
        wait = next_codex_backoff(wait);
        waits.push(wait.as_secs());
    }
    assert_eq!(waits, [1, 2, 4, 8, 16, 32, 60, 60, 60]);
}

/// A message that does not go out whole, because the app-server stopped
/// reading, is never sent later: the next act and the close write nothing
/// more on that connection, so the app-server never receives the message
/// whose send was reported failed. The failure says the message may have
/// reached it, and the connection reports itself dropped by this side.
#[test]
fn a_message_that_did_not_go_out_whole_is_never_sent_later() {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("codex.sock");
    let server = crate::live_events::fake_codex::StallingServer::start(&socket);
    let mut connection = CodexConnection::open(&socket).unwrap();
    assert_eq!(server.received.recv().unwrap(), "initialized");
    // Larger than the socket's buffers, so the write waits and times out.
    let first = connection.notify("first", json!({"text": "x".repeat(8 << 20)}));
    let first = first.unwrap_err();
    assert!(
        first
            .get_ref()
            .is_some_and(|cause| cause.is::<super::CodexUnsure>()),
        "{first}"
    );
    assert!(connection.abandoned());
    server.resume();
    let second = connection.notify("second", Value::Null).unwrap_err();
    assert_eq!(second.kind(), std::io::ErrorKind::NotConnected);
    drop(connection);
    assert_eq!(
        server.received.iter().collect::<Vec<_>>(),
        Vec::<String>::new()
    );
}

/// A connect to an app-server that accepts no connection is bounded like
/// the handshake and reads: a listener whose accept queue is full refuses
/// the open within the answer time rather than holding it forever.
#[test]
fn a_connect_to_an_app_server_that_accepts_nothing_is_bounded() {
    use rustix::net::{AddressFamily, SocketAddrUnix, SocketType};
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("codex.sock");
    let listener = rustix::net::socket(AddressFamily::UNIX, SocketType::STREAM, None).unwrap();
    rustix::net::bind(&listener, &SocketAddrUnix::new(&socket).unwrap()).unwrap();
    rustix::net::listen(&listener, 0).unwrap();
    // Fills the accept queue: nothing accepts it.
    let _waiting = std::os::unix::net::UnixStream::connect(&socket).unwrap();
    let (opened, open) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        opened
            .send(CodexConnection::open(&socket).is_err())
            .unwrap();
    });
    assert_eq!(open.recv_timeout(Duration::from_secs(10)), Ok(true));
}

/// A frame whose header declares more than Polylogue reads ends the
/// connection with a reason naming the limit, before anything of that size
/// is reserved.
#[test]
fn a_frame_larger_than_the_limit_is_refused_by_name() {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("codex.sock");
    // A binary frame declaring 2^40 bytes, of which none follow.
    let header = vec![0x82, 127, 0, 0, 1, 0, 0, 0, 0, 0];
    let _server: crate::live_events::fake_codex::ScriptedServer =
        crate::live_events::fake_codex::ScriptedServer::start(
            &socket,
            vec![crate::live_events::fake_codex::Script {
                raw: header,
                ..Default::default()
            }],
            |_| json!({}),
        );
    let mut connection = CodexConnection::open(&socket).unwrap();
    let error = connection.call("thread/read", json!({})).unwrap_err();
    assert!(error.to_string().contains("larger than"), "{error}");
    assert!(!connection.is_running());
}

/// The workstation's own Codex app-server answers this connection: run by
/// hand with `--ignored` where one runs (read-only: `initialize`,
/// `thread/loaded/list`).
#[test]
#[ignore = "needs a running Codex app-server at the user's control socket"]
fn the_workstations_codex_app_server_answers() {
    let home = std::env::var_os("HOME").unwrap();
    let socket = Path::new(&home).join(".codex/app-server-control/app-server-control.sock");
    let mut connection = CodexConnection::open(&socket).unwrap();
    assert!(!connection.user_agent.is_empty());
    let loaded = connection.call("thread/loaded/list", json!({})).unwrap();
    assert!(loaded["data"].is_array(), "{loaded}");
}

/// No account, turns or user sessions. Disconnect only the test client's socket.
#[test]
#[ignore = "requires POLYLOGUE_TEST_CODEX pointing to a native codex with app-server --listen unix://"]
fn a_disposable_codex_app_server_reconnects_and_stops() {
    use std::process::{Child, Command, Stdio};
    struct Server(Child);
    impl Drop for Server {
        fn drop(&mut self) {
            if let Err(error) = self.0.kill() {
                eprintln!("could not stop the disposable app-server: {error}");
            }
            if let Err(error) = self.0.wait() {
                eprintln!("could not reap the disposable app-server: {error}");
            }
        }
    }

    let home = tempfile::tempdir().unwrap();
    let socket = home.path().join("control.sock");
    let mut server = Server(
        Command::new(std::env::var_os("POLYLOGUE_TEST_CODEX").expect("native codex executable"))
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap())
            .env("HOME", home.path())
            .env("CODEX_HOME", home.path())
            .current_dir(home.path())
            .args(["app-server", "--listen"])
            .arg(format!("unix://{}", socket.display()))
            .stdin(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let deadline = Instant::now() + Duration::from_secs(15);
    while !socket.exists() {
        assert_eq!(server.0.try_wait().unwrap(), None);
        assert!(Instant::now() < deadline, "no app-server socket");
        std::thread::sleep(Duration::from_millis(20));
    }
    let mut reader = CodexStatus::new(socket, Default::default());
    let (stop, stopped) = crossbeam_channel::bounded(0);
    assert_eq!(reader.read(now(), &stopped), Some(vec![]));
    let first = reader.connection.as_ref().expect("connected");
    // The agent string can identify the initializing client. The server
    // must answer the protocol again on a distinct socket after reconnect.
    let agent = first.user_agent.clone();
    assert!(!agent.is_empty());
    let handle = std::sync::Arc::clone(&first.socket);
    assert_eq!(reader.read(now(), &stopped), Some(vec![]));
    assert!(std::sync::Arc::ptr_eq(
        &handle,
        &reader.connection.as_ref().unwrap().socket
    ));
    polylogue_model::unpoisoned(handle.lock())
        .get_ref()
        .shutdown(std::net::Shutdown::Both)
        .unwrap();
    assert_eq!(
        reader.next_change(Duration::from_secs(5), now(), &stopped),
        WaitOutcome::Closed
    );
    let retry = reader.retry_at.unwrap();
    std::thread::sleep(retry.saturating_duration_since(Instant::now()));
    assert_eq!(reader.read(now(), &stopped), Some(vec![]));
    let reconnected = reader.connection.as_ref().expect("reconnected");
    assert_eq!(reconnected.user_agent, agent);
    assert!(!std::sync::Arc::ptr_eq(&handle, &reconnected.socket));
    assert!(reader.reach.reason().is_none());
    drop(stop);
    assert_eq!(reader.read(now(), &stopped), None);
}
