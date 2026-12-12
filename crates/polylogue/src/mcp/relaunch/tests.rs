use super::*;

#[test]
fn handoff_file_is_unlinked_and_starts_at_the_first_byte() {
    use std::io::Read as _;
    use std::os::unix::fs::MetadataExt as _;

    #[cfg(not(target_os = "linux"))]
    let directory = tempfile::tempdir().unwrap();
    let relaunch = Relaunch {
        #[cfg(not(target_os = "linux"))]
        scratch: Some(directory.path().join("runtime")),
        ..Relaunch::default()
    };
    let pending_input = vec![b'x'; 128 * 1024];
    let session = Session {
        unread: pending_input.clone(),
        ..Default::default()
    };
    let mut file = prepare_handoff(&relaunch, &session).unwrap();
    assert_eq!(file.metadata().unwrap().nlink(), 0);
    assert!(
        rustix::io::fcntl_getfd(&file)
            .unwrap()
            .contains(rustix::io::FdFlags::CLOEXEC)
    );
    let mut inherited_input = Vec::new();
    file.read_to_end(&mut inherited_input).unwrap();
    assert_eq!(inherited_input, pending_input);
}

/// What a relaunched process reads first continues the session: the
/// client's original initialize, `initialized`, the requests
/// not answered in arrival order, then the bytes of a line not yet ended.
#[test]
fn the_handoff_continues_the_session_where_the_client_is() {
    let mut session = Session::default();
    for line in [
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"c","version":"1"}}}"#,
        r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"polylogue_read","arguments":{}}}"#,
        r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"polylogue_write","arguments":{}}}"#,
        r#"{"jsonrpc":"2.0","id":"4","method":"tools/list"}"#,
        r#"{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":3}}"#,
    ] {
        session.line(format!("{line}\n").into_bytes());
    }
    // tools/list was answered.
    let session = Mutex::new(session);
    answered(&session, &Value::from("4"));
    let mut session = session.into_inner().unwrap();
    session.partial = br#"{"jsonrpc":"2.0","id":5,"me"#.to_vec();
    session.unread = br#"thod":"ping"}"#.to_vec();
    let mut bytes = Vec::new();
    session.handoff(&mut bytes).unwrap();
    let handoff = String::from_utf8(bytes).unwrap();
    assert_eq!(
        handoff,
        concat!(
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"c","version":"1"}}}"#,
            "\n",
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
            "\n",
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"polylogue_read","arguments":{}}}"#,
            "\n",
            r#"{"jsonrpc":"2.0","id":5,"method":"ping"}"#,
        )
    );
}

/// A cancelled inline call does not accompany the next call on handoff.
#[test]
fn inline_handoff_preserves_only_unanswered_requests() {
    let mut session = Session::default();
    let mut retained = Vec::new();
    for id in [1, 2] {
        let line = serde_json::json!({"jsonrpc":"2.0", "id":id, "method":"tools/call",
            "params":{"name":"polylogue_read","_meta":{
                "io.modelcontextprotocol/protocolVersion":"2026-07-28",
                "io.modelcontextprotocol/clientCapabilities":{}}}});
        retained = format!("{line}\n").into_bytes();
        session.line(retained.clone());
    }
    session.line(
        br#"{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":1}}"#
            .to_vec(),
    );
    let mut bytes = Vec::new();
    session.handoff(&mut bytes).unwrap();
    assert_eq!(bytes, retained);
}

/// The relaunch target is the command the environment names, else
/// `polylogue` on `PATH` with this process's arguments; one that is not an
/// executable file is no target.
#[test]
fn the_target_is_found_on_path_and_must_be_executable() {
    use std::os::unix::fs::PermissionsExt as _;
    let dir = tempfile::tempdir().unwrap();
    let empty = dir.path().join("empty");
    let bin = dir.path().join("bin");
    std::fs::create_dir_all(&empty).unwrap();
    std::fs::create_dir_all(&bin).unwrap();
    let program = bin.join("polylogue");
    std::fs::write(&program, "").unwrap();
    let relaunch = |path: &[&std::path::Path], command: Option<&str>| Relaunch {
        command: command.map(Into::into),
        arguments: vec!["mcp".into()],
        path: Some(std::env::join_paths(path).unwrap()),
        handoff: None,
        relaunched: false,
        #[cfg(not(target_os = "linux"))]
        scratch: None,
    };
    // Not executable yet.
    assert_eq!(relaunch(&[&empty, &bin], None).target(), None);
    std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
    assert_eq!(
        relaunch(&[&empty, &bin], None).target(),
        Some((program.clone(), vec!["mcp".into()]))
    );
    assert_eq!(relaunch(&[&empty], None).target(), None);
    assert_eq!(
        relaunch(&[&empty], Some(program.to_str().unwrap())).target(),
        Some((program.clone(), Vec::new()))
    );
}

/// Polls `future` once.
fn poll_once<F: std::future::Future>(future: std::pin::Pin<&mut F>) -> Poll<F::Output> {
    future.poll(&mut Context::from_waker(std::task::Waker::noop()))
}

/// A relaunch begins only once every admitted reply is written, and from
/// then no reply is admitted: one that comes between the last write and
/// the exec waits, so this process never writes it and its request is
/// handed over unanswered. If the relaunch does not happen, it is admitted.
#[test]
fn no_reply_is_admitted_between_the_last_write_and_the_relaunch() {
    let writes = Arc::new(Writes::default());
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let _entered = runtime.enter();
    let written = std::pin::pin!(writes.admit());
    let Poll::Ready(writing) = poll_once(written) else {
        panic!("a reply is admitted while no relaunch is under way");
    };
    let mut hold = std::pin::pin!(writes.hold_for_relaunch());
    assert!(
        poll_once(hold.as_mut()).is_pending(),
        "the relaunch waits for the reply being written"
    );
    drop(writing);
    assert!(
        poll_once(hold.as_mut()).is_ready(),
        "the relaunch holds once the reply is written"
    );
    // A reply handed over now, before the exec.
    let mut late = std::pin::pin!(writes.admit());
    assert!(
        poll_once(late.as_mut()).is_pending(),
        "no reply is admitted while the relaunch is under way"
    );
    writes.abandon_relaunch();
    assert!(
        poll_once(late.as_mut()).is_ready(),
        "an abandoned relaunch admits the waiting reply"
    );
}
