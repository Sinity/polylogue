use super::*;

/// What a relaunched process reads first continues the session: the
/// client's initialize under the relaunch id, `initialized`, the requests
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
    let handoff = String::from_utf8(session.handoff().unwrap()).unwrap();
    assert_eq!(
        handoff,
        concat!(
            r#"{"jsonrpc":"2.0","id":"polylogue-relaunch","method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"c","version":"1"}}}"#,
            "\n",
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
            "\n",
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"polylogue_read","arguments":{}}}"#,
            "\n",
            r#"{"jsonrpc":"2.0","id":5,"method":"ping"}"#,
        )
    );
}

/// A session that never initialized has nothing to hand over.
#[test]
fn a_session_without_initialize_hands_over_nothing() {
    let mut session = Session::default();
    session.line(br#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#.to_vec());
    assert_eq!(session.handoff(), None);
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
