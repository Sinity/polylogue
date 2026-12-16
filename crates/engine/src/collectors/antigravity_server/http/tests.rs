use super::super::{Server, conversion_state, sync_paths};
use super::*;
use std::fs;
use std::net::TcpListener;
use std::sync::Arc;
use std::thread;

/// A server that accepts each connection and never answers.
fn silent() -> (u16, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let task = thread::spawn(move || {
        let (_socket, _) = listener.accept().unwrap();
        thread::sleep(Duration::from_secs(30));
    });
    (port, task)
}

fn stop_after(delay: Duration) -> Arc<AtomicBool> {
    let stop = Arc::new(AtomicBool::new(false));
    let setter = Arc::clone(&stop);
    thread::spawn(move || {
        thread::sleep(delay);
        setter.store(true, Ordering::Relaxed);
    });
    stop
}

#[test]
fn a_stop_ends_a_request_the_server_never_answers() {
    let (port, _task) = silent();
    let stop = stop_after(Duration::from_millis(200));
    let started = Instant::now();
    let result = post(port, "/x", &[], b"{}", Duration::from_secs(60), &stop);
    assert!(matches!(result, Err(Error::Stopped)), "{result:?}");
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "{:?}",
        started.elapsed()
    );
}

/// A stopped conversion records nothing, so the next pass retries it.
#[test]
fn a_stopped_conversion_leaves_no_status() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("one.pb");
    fs::write(&path, b"opaque").unwrap();
    let (port, _task) = silent();
    let server = Server::new(42, port, "synthetic-token".into());
    let spool = temp.path().join("spool");
    let stop = stop_after(Duration::from_millis(200));
    let started = Instant::now();
    let errors = sync_paths(std::slice::from_ref(&path), &spool, &[server], &stop);
    assert!(errors.is_empty(), "{errors:?}");
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "{:?}",
        started.elapsed()
    );
    assert!(conversion_state(&path, &spool).is_none());
}

#[test]
fn a_silent_server_times_out_as_unavailable() {
    let (port, _task) = silent();
    let result = post(
        port,
        "/x",
        &[],
        b"{}",
        Duration::from_millis(300),
        &AtomicBool::new(false),
    );
    assert!(
        matches!(&result, Err(Error::Unavailable(e)) if e == "timeout"),
        "{result:?}"
    );
}

#[test]
fn chunked_and_close_delimited_bodies_are_read() {
    for reply in [
        &b"HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\n{\"a\"\r\n3\r\n:1}\r\n0\r\n\r\n"[..],
        &b"HTTP/1.1 200 OK\r\n\r\n{\"a\":1}"[..],
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let task = thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut seen = Vec::new();
            let mut buf = [0; 1024];
            while !seen.ends_with(b"{}") {
                let n = socket.read(&mut buf).unwrap();
                seen.extend_from_slice(&buf[..n]);
            }
            socket.write_all(reply).unwrap();
        });
        let body = post(port, "/x", &[], b"{}", Duration::from_secs(5), &AtomicBool::new(false)).unwrap();
        assert_eq!(body, br#"{"a":1}"#);
        task.join().unwrap();
    }
}

#[test]
fn an_error_status_is_refused() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let task = thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let mut buf = [0; 1024];
        let _disconnected = socket.read(&mut buf).unwrap();
        socket
            .write_all(b"HTTP/1.1 500 Oops\r\nContent-Length: 0\r\n\r\n")
            .unwrap();
    });
    let result = post(
        port,
        "/x",
        &[],
        b"{}",
        Duration::from_secs(5),
        &AtomicBool::new(false),
    );
    assert!(
        matches!(&result, Err(Error::Refused(e)) if e.contains("500")),
        "{result:?}"
    );
    task.join().unwrap();
}
