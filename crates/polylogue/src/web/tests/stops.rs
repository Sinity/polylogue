//! A deadline and a client's hang-up each stop a read in progress, on the
//! socket and on HTTP, through the requests a client sends; a stream the
//! daemon's stop cuts ends with `shutting_down` (docs/latency.md,
//! docs/operations.md).
use super::*;
use std::io::{Read, Write};
use std::time::Duration;

/// A statement that reads until something stops it.
const ENDLESS: &str = "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n WHERE x<2000000000) SELECT count(*) FROM n";

fn sql(id: &str, deadline: command_surface::Deadline) -> command_surface::RunnableRequest {
    command_surface::Request {
        deadline,
        ..command_surface::RunnableRequest::new(
            "dev sql",
            serde_json::json!({ "statement": ENDLESS }),
            id,
        )
    }
}

/// The deadline refusal of a read, offering the same request without one.
fn assert_deadline_refusal(answer: &command_surface::Answer<serde_json::Value>) {
    let failure = answer.failure().unwrap_or_else(|| panic!("{answer:?}"));
    assert_eq!(
        failure.code.as_deref(),
        Some("deadline_exceeded"),
        "{answer:?}"
    );
    let lifted = answer
        .envelope
        .next
        .iter()
        .find(|next| next.label == "complete without a deadline")
        .unwrap_or_else(|| panic!("no lifted call: {answer:?}"));
    assert_eq!(lifted.request.deadline, command_surface::Deadline::None);
    assert_eq!(lifted.request.arguments["statement"], ENDLESS);
}

#[test]
fn a_deadline_stops_a_read_on_the_socket() {
    let daemon = test_daemon::start("socket deadline stop");
    let answer = crate::client::call(
        &daemon.daemon.address().socket,
        &sql(
            "socket-deadline",
            command_surface::Deadline::Milliseconds(200),
        ),
    )
    .unwrap();
    assert_deadline_refusal(&answer);
    daemon.assert_reads_released();
}

#[test]
fn a_hang_up_stops_a_read_on_the_socket() {
    let daemon = test_daemon::start("socket hang-up stop");
    let mut socket =
        std::os::unix::net::UnixStream::connect(daemon.daemon.address().socket).unwrap();
    writeln!(
        socket,
        "{}",
        crate::test_daemon::request_line(&sql("socket-hang-up", command_surface::Deadline::None))
    )
    .unwrap();
    daemon.wait_for_a_read();
    drop(socket);
    daemon.assert_reads_released();
}

/// The daemon's HTTP port for `daemon` and a raw GET on it.
fn http_get(server: &crate::web::Server, path: &str) -> std::net::TcpStream {
    let mut peer = std::net::TcpStream::connect(("127.0.0.1", server.origin.port)).unwrap();
    write!(
        peer,
        "GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nConnection: close\r\n\r\n",
        server.origin.port, server.token
    )
    .unwrap();
    peer
}

fn sql_path(deadline: &str) -> String {
    format!(
        "/api/v1/dev/sql?statement={}&deadline={deadline}",
        web_shell::encode_url_component(ENDLESS)
    )
}

#[test]
fn a_deadline_stops_a_read_on_http() {
    let daemon = test_daemon::start("HTTP deadline stop");
    let mut server = start_on(Arc::clone(&daemon.daemon), 0).unwrap();
    let mut peer = http_get(&server, &sql_path("200"));
    peer.set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let mut response = String::new();
    peer.read_to_string(&mut response).unwrap();
    let (head, body) = response.split_once("\r\n\r\n").unwrap();
    assert!(head.starts_with("HTTP/1.1 504"), "{head}");
    assert!(head.contains("content-type: application/json"), "{head}");
    assert_deadline_refusal(&serde_json::from_str(body).unwrap());
    daemon.assert_reads_released();
    server.shutdown().unwrap();
}

#[test]
fn a_hang_up_stops_a_read_on_http() {
    let daemon = test_daemon::start("HTTP hang-up stop");
    let mut server = start_on(Arc::clone(&daemon.daemon), 0).unwrap();
    let peer = http_get(&server, &sql_path("null"));
    daemon.wait_for_a_read();
    drop(peer);
    daemon.assert_reads_released();
    server.shutdown().unwrap();
}

/// A follow the daemon's stop cuts ends with the stop as its final answer,
/// not with a stream that merely closes.
#[test]
fn a_stream_cut_by_the_daemon_stopping_ends_with_shutting_down() {
    let mut daemon = test_daemon::start("stream cut by a stop");
    let request = command_surface::RunnableRequest::new(
        "rows",
        serde_json::json!({"selection":"session:claude-code:s1","steps":[{"verb":"read","follow":true}]}),
        "cut-by-stop",
    );
    let archive = daemon.daemon.address();
    let (first, began) = std::sync::mpsc::channel();
    let reply = std::thread::spawn(move || {
        let mut first = Some(first);
        crate::client::call_streaming(&archive, &request, None, |event| {
            if let Some(first) = first.take() {
                first.send(event.event).unwrap();
            }
            Ok(false)
        })
    });
    assert_eq!(
        began.recv_timeout(Duration::from_secs(10)).unwrap(),
        "record"
    );
    daemon.stop().unwrap();
    let answer = reply.join().unwrap().unwrap().expect("the stream answers");
    assert_eq!(
        answer.failure().and_then(|failure| failure.code.as_deref()),
        Some("shutting_down"),
        "{answer:?}"
    );
}

/// A stop does not wait for the listener's record, which `status` reads: a
/// request that ignored cancellation while holding it is left behind, and
/// the HTTP drain ends.
#[test]
fn http_drain_ends_while_a_request_holds_the_listeners_record() {
    let daemon = test_daemon::start("Web shutdown");
    let mut server = start_on(Arc::clone(&daemon.daemon), 0).unwrap();
    let held = daemon.daemon.web.lock().unwrap();
    let (done, finished) = std::sync::mpsc::channel();
    let stopping = std::thread::spawn(move || {
        let stopped = server.shutdown().is_ok();
        let _ = done.send(stopped);
        server
    });
    let stopped = finished.recv_timeout(Duration::from_secs(20));
    drop(held);
    assert_eq!(
        stopped,
        Ok(true),
        "the HTTP drain waited for the listener's record"
    );
    drop(stopping.join().unwrap());
}
