use super::*;

/// What the `antigravity-exports` origin reads from a spooled file.
fn read_export(bytes: &[u8]) -> polylogue_sources::ParseStep {
    polylogue_sources::antigravity::open(Path::new("polylogue/antigravity/one.json"))
        .expect("an Antigravity export")
        .steps(None, bytes, 0, false)
        .unwrap()
        .0
        .remove(0)
}
use serde_json::json;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::thread;

fn server(replies: Vec<(String, Json, u16, Json)>) -> (Server, thread::JoinHandle<()>) {
    server_with_change(replies, None, None)
}

fn server_with_change(
    replies: Vec<(String, Json, u16, Json)>,
    change: Option<PathBuf>,
    stop: Option<std::sync::Arc<AtomicBool>>,
) -> (Server, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let task = thread::spawn(move || {
        for (method, expected, status, reply) in replies {
            let (mut socket, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(socket.try_clone().unwrap());
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            assert!(
                line.starts_with(&format!("POST /{SERVICE}/{method} HTTP/1.1")),
                "{line}"
            );
            let mut length = None;
            let mut token = false;
            loop {
                line.clear();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" {
                    break;
                }
                let lower = line.to_ascii_lowercase();
                if let Some(value) = lower.strip_prefix("content-length:") {
                    length = Some(value.trim().parse::<usize>().unwrap());
                }
                if lower.trim() == "x-codeium-csrf-token: synthetic-token" {
                    token = true;
                }
            }
            assert!(token);
            let mut body = vec![0; length.unwrap()];
            reader.read_exact(&mut body).unwrap();
            assert_eq!(serde_json::from_slice::<Json>(&body).unwrap(), expected);
            if method == "ConvertTrajectoryToMarkdown"
                && let Some(path) = &change
            {
                fs::write(path, b"changed during conversion").unwrap();
            }
            if method == "ConvertTrajectoryToMarkdown"
                && let Some(stop) = &stop
            {
                stop.store(true, Ordering::Relaxed);
            }
            let body = serde_json::to_vec(&reply).unwrap();
            write!(socket,"HTTP/1.1 {status} Reply\r\nContent-Length: {}\r\nConnection: close\r\nContent-Type: application/json\r\n\r\n",body.len()).unwrap();
            socket.write_all(&body).unwrap();
        }
    });
    (Server::new(42, port, "synthetic-token".into()), task)
}

fn search(limit: usize) -> (String, Json, u16, Json) {
    (
        "SearchConversations".into(),
        json!({"query":"","limit":limit}),
        200,
        json!({"results":[{"cascadeId":"one","title":"Synthetic title"}]}),
    )
}
fn markdown(id: &str, value: Json) -> (String, Json, u16, Json) {
    (
        "ConvertTrajectoryToMarkdown".into(),
        json!({"conversationId":id}),
        200,
        value,
    )
}

#[test]
fn converts_vendor_markdown_and_keeps_it_for_offline_rebuild() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("one.pb");
    fs::write(&path, b"synthetic opaque bytes").unwrap();
    let spool = temp.path().join("spool");
    let (client, task) = server(vec![
        search(1),
        markdown(
            "one",
            json!({"markdown":"### User Input\nQuestion\n### Planner Response\nAnswer"}),
        ),
    ]);
    assert!(collect(std::slice::from_ref(&path), &spool, &[client]).is_empty());
    task.join().unwrap();
    let bytes = fs::read(destination(&path, &spool)).unwrap();
    let parsed = read_export(&bytes);
    assert_eq!(parsed.output.messages.len(), 2);
    assert_eq!(
        parsed.output.sessions[0]
            .title
            .as_ref()
            .map(|t| t.text.as_str()),
        Some("Synthetic title")
    );
    assert!(
        !String::from_utf8(bytes)
            .unwrap()
            .contains("synthetic-token")
    );
    assert!(collect(std::slice::from_ref(&path), &spool, &[]).is_empty());
    let second = temp.path().join("two.pb");
    fs::write(&second, b"another conversation file").unwrap();
    let (client, task) = server(vec![
        search(2),
        markdown(
            "two",
            json!({"markdown":"### User Input\nAnother question"}),
        ),
    ]);
    assert!(collect(&[path, second], &spool, &[client]).is_empty());
    task.join().unwrap();
}

#[test]
fn isolates_failed_and_partial_conversions() {
    let temp = tempfile::tempdir().unwrap();
    let paths: Vec<_> = ["bad", "empty", "good"]
        .iter()
        .map(|id| {
            let p = temp.path().join(format!("{id}.pb"));
            fs::write(&p, b"opaque").unwrap();
            p
        })
        .collect();
    let (server, task) = server(vec![
        search(3),
        (
            "ConvertTrajectoryToMarkdown".into(),
            json!({"conversationId":"bad"}),
            500,
            json!({}),
        ),
        markdown("empty", json!({"markdown":"### User Input\n"})),
        markdown("good", json!({"markdown":"### Planner Response\nAnswer"})),
    ]);
    let spool = temp.path().join("spool");
    let errors = collect(&paths, &spool, &[server]);
    task.join().unwrap();
    assert_eq!(errors.len(), 2);
    assert!(
        errors[0].starts_with(&format!(
            "Antigravity conversation file {} not converted: ",
            paths[0].display()
        )),
        "{errors:?}"
    );
    assert_eq!(
        errors[1],
        format!(
            "Antigravity conversation file {} not converted: empty or partial conversation export",
            paths[1].display()
        )
    );
    assert!(destination(&paths[2], &spool).exists());
    assert!(!destination(&paths[0], &spool).exists());
    assert!(!destination(&paths[1], &spool).exists());
}

#[test]
fn unavailable_server_is_a_session_event_written_once_and_conversion_replaces_it() {
    let temp = tempfile::tempdir().unwrap();
    let spool = temp.path().join("spool");
    let path = temp.path().join("one.pb");
    fs::write(&path, b"opaque").unwrap();
    assert!(collect(std::slice::from_ref(&path), &spool, &[]).is_empty());
    let status_path = destination(&path, &spool).with_extension("conversion-state.json");
    let before = fs::metadata(&status_path).unwrap().modified().unwrap();
    let bytes = fs::read(&status_path).unwrap();
    let parsed = read_export(&bytes);
    assert_eq!(parsed.output.events[0].event.kind, "antigravity_conversion");
    assert_eq!(
        parsed.output.events[0].event.data["status"],
        "server_unavailable"
    );
    assert_eq!(
        parsed.output.events[0]
            .event
            .session
            .as_ref()
            .unwrap()
            .to_string(),
        "antigravity:one"
    );
    assert!(collect(std::slice::from_ref(&path), &spool, &[]).is_empty());
    assert_eq!(
        before,
        fs::metadata(status_path).unwrap().modified().unwrap()
    );
    let (client, task) = server(vec![
        search(1),
        markdown("one", json!({"markdown":"### User Input\nQuestion"})),
    ]);
    assert!(collect(std::slice::from_ref(&path), &spool, &[client]).is_empty());
    task.join().unwrap();
    let status: Json = serde_json::from_slice(
        &fs::read(destination(&path, &spool).with_extension("conversion-state.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(status["status"], "converted");
}

#[test]
fn discovery_reads_only_the_named_language_server_process() {
    let temp = tempfile::tempdir().unwrap();
    let daemon = temp.path().join("daemon");
    fs::create_dir(&daemon).unwrap();
    let proc = temp.path().join("processes");
    fs::create_dir_all(proc.join("42")).unwrap();
    fs::write(
        daemon.join("ls_test.json"),
        br#"{"pid":42,"httpPort":12345}"#,
    )
    .unwrap();
    fs::write(
        proc.join("42/cmdline"),
        b"/vendor/language_server_linux_x64\0-csrf_token=synthetic-token\0",
    )
    .unwrap();
    let found = discover(temp.path(), &proc);
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].port, 12345);
    assert_eq!(found[0].token, "synthetic-token");
    fs::write(
        proc.join("42/cmdline"),
        b"/other/process\0-csrf_token=synthetic-token\0",
    )
    .unwrap();
    assert!(discover(temp.path(), &proc).is_empty());
}

#[test]
fn duplicate_conversation_ids_are_reported_without_conversion() {
    let temp = tempfile::tempdir().unwrap();
    let paths = [temp.path().join("a/same.pb"), temp.path().join("b/same.pb")];
    for path in &paths {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, b"opaque").unwrap();
    }
    // The server has stopped listening: converting a duplicate would add an
    // unavailable-server error.
    let (client, task) = server(vec![]);
    task.join().unwrap();
    let errors = collect(&paths, &temp.path().join("spool"), &[client]);
    assert_eq!(
        errors,
        paths.map(|path| format!(
            "Antigravity conversation file {} not converted: duplicate conversation identity",
            path.display()
        ))
    );
}

#[test]
fn refuses_an_export_if_the_conversation_file_changes_during_conversion() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("one.pb");
    fs::write(&path, b"original conversation file").unwrap();
    let spool = temp.path().join("spool");
    let (client, task) = server_with_change(
        vec![
            search(1),
            markdown("one", json!({"markdown":"### Planner Response\nAnswer"})),
        ],
        Some(path.clone()),
        None,
    );
    let errors = collect(std::slice::from_ref(&path), &spool, &[client]);
    task.join().unwrap();
    assert_eq!(errors.len(), 1);
    assert!(errors[0].contains("conversation file changed during conversion"));
    assert!(!destination(&path, &spool).exists());
}

#[test]
fn conversion_uses_size_and_nanosecond_mtime_without_reading_source_bytes() {
    use std::os::unix::fs::PermissionsExt;
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("one.pb");
    fs::write(&path, b"opaque").unwrap();
    // Metadata stays accessible while the conversation file content cannot be read.
    fs::set_permissions(&path, fs::Permissions::from_mode(0o000)).unwrap();
    let spool = temp.path().join("spool");
    let (client, task) = server(vec![
        search(1),
        markdown("one", json!({"markdown":"### User Input\nQuestion"})),
    ]);
    assert!(collect(std::slice::from_ref(&path), &spool, &[client]).is_empty());
    task.join().unwrap();
    assert!(collect(std::slice::from_ref(&path), &spool, &[]).is_empty());
    let first = FileState::read(&path).unwrap();
    assert!(converted(&path, &spool, first));
    assert!(!converted(
        &path,
        &spool,
        FileState {
            size: first.size + 1,
            ..first
        }
    ));
    assert!(!converted(
        &path,
        &spool,
        FileState {
            modified_nanoseconds: first.modified_nanoseconds + 1,
            ..first
        }
    ));
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    // Other bytes with the same size and modification time are the same file
    // state: conversion never reads the bytes.
    let modified = fs::metadata(&path).unwrap().modified().unwrap();
    fs::write(&path, b"OPAQUE").unwrap();
    let file = fs::OpenOptions::new().write(true).open(&path).unwrap();
    file.set_times(std::fs::FileTimes::new().set_modified(modified))
        .unwrap();
    assert!(converted(&path, &spool, FileState::read(&path).unwrap()));
    file.set_times(
        std::fs::FileTimes::new().set_modified(std::time::UNIX_EPOCH + Duration::from_secs(123)),
    )
    .unwrap();
    assert!(!converted(&path, &spool, FileState::read(&path).unwrap()));
    let (client, task) = server(vec![
        search(1),
        markdown(
            "one",
            json!({"markdown":"### User Input\nChanged question"}),
        ),
    ]);
    assert!(collect(std::slice::from_ref(&path), &spool, &[client]).is_empty());
    task.join().unwrap();
    assert!(converted(&path, &spool, FileState::read(&path).unwrap()));
}

fn collect(paths: &[PathBuf], spool: &Path, servers: &[Server]) -> Vec<String> {
    sync_paths(paths, spool, servers, &AtomicBool::new(false))
}

#[test]
fn failed_conversions_wait_for_a_file_change_or_a_different_server_process() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("one.pb");
    let spool = temp.path().join("spool");
    fs::write(&path, b"opaque").unwrap();
    let (client, task) = server(vec![
        search(1),
        markdown("one", json!({"markdown":"### User Input\n"})),
        search(1),
        markdown("one", json!({"markdown":"### User Input\n"})),
    ]);
    let servers = std::slice::from_ref(&client);
    assert_eq!(
        collect(std::slice::from_ref(&path), &spool, servers).len(),
        1
    );
    let state_path = destination(&path, &spool).with_extension("conversion-state.json");
    let before = fs::metadata(&state_path).unwrap().modified().unwrap();
    assert!(collect(std::slice::from_ref(&path), &spool, servers).is_empty());
    assert_eq!(
        fs::metadata(&state_path).unwrap().modified().unwrap(),
        before
    );
    assert_eq!(
        conversion_state(&path, &spool).unwrap().server_pid,
        Some(42)
    );
    fs::write(&path, b"changed opaque bytes").unwrap();
    assert_eq!(
        collect(std::slice::from_ref(&path), &spool, servers).len(),
        1
    );
    task.join().unwrap();
    let (mut client, task) = server(vec![
        search(1),
        markdown("one", json!({"markdown":"### User Input\nQuestion"})),
    ]);
    client.pid = 43;
    assert!(collect(std::slice::from_ref(&path), &spool, &[client]).is_empty());
    task.join().unwrap();
    assert!(converted(&path, &spool, FileState::read(&path).unwrap()));
    assert_eq!(
        conversion_state(&path, &spool).unwrap().server_pid,
        Some(43)
    );
}

#[test]
fn an_unresponsive_server_times_out_once_for_the_whole_conversion_pass() {
    let temp = tempfile::tempdir().unwrap();
    let paths: Vec<_> = ["one", "two", "three"]
        .iter()
        .map(|id| {
            let path = temp.path().join(format!("{id}.pb"));
            fs::write(&path, b"opaque").unwrap();
            path
        })
        .collect();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let (stop, wait) = std::sync::mpsc::channel::<()>();
    let task = thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let mut request = BufReader::new(socket.try_clone().unwrap());
        let mut line = String::new();
        let mut length = 0;
        loop {
            line.clear();
            request.read_line(&mut line).unwrap();
            if line == "\r\n" {
                break;
            }
            if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                length = value.trim().parse().unwrap();
            }
        }
        request.read_exact(&mut vec![0; length]).unwrap();
        let body = br#"{"results":[]}"#;
        write!(
            socket,
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )
        .unwrap();
        socket.write_all(body).unwrap();
        drop(socket);
        drop(request);
        let (_socket, _) = listener.accept().unwrap();
        // The production client must end this stalled conversion by its own timeout.
        wait.recv()
            .expect("test or watchdog releases the connection");
        listener.set_nonblocking(true).unwrap();
        assert!(matches!(listener.accept(), Err(e) if e.kind() == std::io::ErrorKind::WouldBlock));
    });
    // The same client with a short timeout: the stall ends the pass the same
    // way without the test waiting a minute.
    let client = Server::with_timeout(42, port, "synthetic-token".into(), Duration::from_secs(2));
    let spool = temp.path().join("spool");
    // A regression that loses the client timeout ends here by closing the
    // stalled connection, so the annotations below fail instead of hanging.
    let watchdog = stop.clone();
    thread::spawn(move || {
        thread::sleep(Duration::from_secs(20));
        // Normally the test has already released and joined the server.
        watchdog.send(()).ok();
    });
    let errors = collect(&paths, &spool, &[client]);
    stop.send(()).expect("client timed out before the watchdog");
    task.join().unwrap();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(
        errors[0].to_ascii_lowercase().contains("timeout"),
        "{errors:?}"
    );
    for path in &paths {
        let state = conversion_state(path, &spool).unwrap();
        assert_eq!(state.status, "server_unavailable");
        assert_eq!(state.server_pid, Some(42));
        assert!(!destination(path, &spool).exists());
    }
}

#[test]
fn a_connection_failure_stops_before_trying_other_servers() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("one.pb");
    fs::write(&path, b"opaque").unwrap();
    let closed = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = closed.local_addr().unwrap().port();
    drop(closed);
    let other = TcpListener::bind("127.0.0.1:0").unwrap();
    other.set_nonblocking(true).unwrap();
    let spool = temp.path().join("spool");
    let clients = [
        Server::new(42, port, "synthetic-token".into()),
        Server::new(
            43,
            other.local_addr().unwrap().port(),
            "synthetic-token".into(),
        ),
    ];
    assert!(collect(std::slice::from_ref(&path), &spool, &clients).is_empty());
    assert!(matches!(other.accept(), Err(e) if e.kind() == std::io::ErrorKind::WouldBlock));
    assert_eq!(
        conversion_state(&path, &spool).unwrap().status,
        "server_unavailable"
    );
}

#[test]
fn a_stopped_collector_leaves_pending_files_for_the_next_pass() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("one.pb");
    fs::write(&path, b"opaque").unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let client = Server::new(
        42,
        listener.local_addr().unwrap().port(),
        "synthetic-token".into(),
    );
    let spool = temp.path().join("spool");
    assert!(sync_paths(&[path], &spool, &[client], &AtomicBool::new(true)).is_empty());
    assert!(!spool.exists());
    assert!(matches!(listener.accept(), Err(e) if e.kind() == std::io::ErrorKind::WouldBlock));
}

#[test]
fn shutdown_between_files_leaves_the_rest_unattempted() {
    let temp = tempfile::tempdir().unwrap();
    let paths: Vec<_> = ["one", "two"]
        .iter()
        .map(|id| {
            let path = temp.path().join(format!("{id}.pb"));
            fs::write(&path, b"opaque").unwrap();
            path
        })
        .collect();
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let (client, task) = server_with_change(
        vec![
            search(2),
            markdown("one", json!({"markdown":"### User Input\nQuestion"})),
        ],
        None,
        Some(std::sync::Arc::clone(&stop)),
    );
    let spool = temp.path().join("spool");
    assert!(sync_paths(&paths, &spool, &[client], &stop).is_empty());
    task.join().unwrap();
    assert!(converted(
        &paths[0],
        &spool,
        FileState::read(&paths[0]).unwrap()
    ));
    assert!(conversion_state(&paths[1], &spool).is_none());
}

/// The IDE's language server tied to its window writes no discovery file;
/// it is found by its command line and the loopback ports it listens on.
#[test]
fn a_window_bound_language_server_is_found_by_its_process() {
    let temp = tempfile::tempdir().unwrap();
    let proc = temp.path();
    let write_process = |pid: &str, cmdline: &[u8], sockets: &[&str]| {
        let dir = proc.join(pid);
        fs::create_dir_all(dir.join("fd")).unwrap();
        fs::create_dir_all(dir.join("net")).unwrap();
        fs::write(dir.join("cmdline"), cmdline).unwrap();
        for (n, inode) in sockets.iter().enumerate() {
            std::os::unix::fs::symlink(
                format!("socket:[{inode}]"),
                dir.join("fd").join(n.to_string()),
            )
            .unwrap();
        }
        // 127.0.0.1:40001 and :40002 listening, :40003 an outgoing connection.
        fs::write(
            dir.join("net/tcp"),
            "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n\
             0: 0100007F:9C41 00000000:0000 0A 00000000:00000000 00:00000000 00000000 1000 0 111 1\n\
             1: 0100007F:9C42 00000000:0000 0A 00000000:00000000 00:00000000 00000000 1000 0 222 1\n\
             2: 0100007F:9C43 0100007F:1F90 01 00000000:00000000 00:00000000 00000000 1000 0 333 1\n",
        )
        .unwrap();
    };
    write_process(
        "42",
        b"/opt/ide/language_server_linux_x64\0--enable_lsp\0--csrf_token\0synthetic-token\0--app_data_dir\0antigravity\0",
        &["111", "222", "333"],
    );
    // The CLI's own server, another data directory.
    write_process(
        "43",
        b"/opt/cli/language_server_linux_x64\0--csrf_token\0other\0--app_data_dir\0antigravity-cli\0",
        &["111"],
    );
    write_process(
        "44",
        b"/usr/bin/editor\0--csrf_token\0x\0--app_data_dir\0antigravity\0",
        &["111"],
    );
    assert_eq!(
        running(proc, &[], "antigravity"),
        [(42, "synthetic-token".to_owned(), vec![0x9C41, 0x9C42])]
    );
    assert!(running(proc, &[42], "antigravity").is_empty());
}

#[test]
fn command_line_flags_take_either_spelling() {
    let args = [
        "/x/language_server",
        "-csrf_token=a",
        "--app_data_dir",
        "antigravity",
    ];
    assert_eq!(csrf_token(&args), Some("a"));
    assert_eq!(flag(&args, "app_data_dir"), Some("antigravity"));
    let args = [
        "/x/language_server",
        "--extension_server_csrf_token",
        "b",
        "--csrf_token",
        "c",
    ];
    assert_eq!(csrf_token(&args), Some("c"));
    assert_eq!(csrf_token(&["/x/language_server", "--csrf_token="]), None);
}

/// Of a running server's ports, the one answering the conversation listing
/// over HTTP is used; a port that refuses or speaks something else is not.
#[test]
fn the_answering_port_of_a_running_server_is_used() {
    let closed = TcpListener::bind("127.0.0.1:0").unwrap();
    let refused = closed.local_addr().unwrap().port();
    drop(closed);
    let (good, task) = server(vec![search(1)]);
    let found = answering(
        vec![(42, "synthetic-token".into(), vec![refused, good.port])],
        &AtomicBool::new(false),
    );
    task.join().unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].port, good.port);
}

/// The installed IDE's server reads only its own data folder
/// (`--app_data_dir antigravity-ide`), and its listing of no conversations
/// is `{}`: it is still the server that answers, and conversations of the
/// earlier app's folder are not sent to it.
#[test]
fn a_server_is_matched_to_its_own_data_folder_and_an_empty_listing_answers() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path().join("7");
    fs::create_dir_all(dir.join("fd")).unwrap();
    fs::create_dir_all(dir.join("net")).unwrap();
    fs::write(
        dir.join("cmdline"),
        b"/opt/ide/language_server_linux_x64\0--csrf_token\0synthetic-token\0--extension_server_port\x001\0--app_data_dir\0antigravity-ide\0--subclient_type\0ide\0",
    )
    .unwrap();
    std::os::unix::fs::symlink("socket:[555]", dir.join("fd/0")).unwrap();
    fs::write(
        dir.join("net/tcp"),
        "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n\
         0: 0100007F:851F 00000000:0000 0A 00000000:00000000 00:00000000 00000000 1000 0 555 1\n",
    )
    .unwrap();
    assert_eq!(running(temp.path(), &[], "antigravity-ide").len(), 1);
    assert!(running(temp.path(), &[], "antigravity").is_empty());
    let (empty, task) = server(vec![(
        "SearchConversations".into(),
        json!({"query":"","limit":1}),
        200,
        json!({}),
    )]);
    let found = answering(
        vec![(7, "synthetic-token".into(), vec![empty.port])],
        &AtomicBool::new(false),
    );
    task.join().unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(
        data_dir(Path::new(
            "/home/op/.gemini/antigravity-ide/conversations/one.pb"
        )),
        Some("antigravity-ide")
    );
}

#[test]
fn refused_listing_keeps_the_server_reason() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("one.pb");
    fs::write(&path, b"synthetic opaque bytes").unwrap();
    let spool = temp.path().join("spool");
    let mut refusal = search(1);
    refusal.2 = 403;
    let (client, task) = server(vec![refusal]);
    collect(std::slice::from_ref(&path), &spool, &[client]);
    task.join().unwrap();
    let bytes =
        fs::read(destination(&path, &spool).with_extension("conversion-state.json")).unwrap();
    let state: Json = serde_json::from_slice(&bytes).unwrap();
    assert!(
        state["error"]
            .as_str()
            .is_some_and(|text| text.contains("403")),
        "{state}"
    );
}
