//! Who writes over HTTP: the process at the connection's other end, as
//! `author_of` decides from its evidence (docs/annotations.md#how-each-channel-decides).
use super::*;

/// A request posted to the real listener by a child process with `variables`
/// as its whole environment beside `PATH`. It is not a browser: it sends no
/// origin and, on loopback, no credential.
pub(super) fn post_from(server: &Server, body: serde_json::Value, variables: &[(&str, &str)]) {
    let script = "import sys, urllib.request\n\
        request = urllib.request.Request(sys.argv[1], data=sys.argv[2].encode(), headers={\n\
            'Content-Type': 'application/json'})\n\
        sys.exit(0 if urllib.request.urlopen(request).status == 200 else 1)\n";
    let status = std::process::Command::new("python3")
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .envs(variables.iter().copied())
        .args([
            "-c",
            script,
            &format!("http://127.0.0.1:{}/api/v1/rows", server.origin.port),
            &body.to_string(),
        ])
        .status()
        .unwrap();
    assert!(status.success(), "{body}: {status}");
}

fn post_note_from(server: &Server, id: &str, variables: &[(&str, &str)]) {
    let body = serde_json::json!({
        "operation": "rows",
        "request_id": id,
        "arguments": {
            "references": ["repo:morrow"],
            "steps": [{"verb": "note", "as": "note", "text": "written over http"}],
        },
    });
    post_from(server, body, variables);
}

/// The stored author and channel of the note request `id` wrote.
fn stored(daemon: &crate::test_daemon::TestDaemon, id: &str) -> (String, String) {
    daemon.wait_for(|_| true);
    let rows = daemon
        .daemon
        .reads
        .reader()
        .unwrap()
        .query(
            "SELECT author, via FROM authored.annotation WHERE id = ?1",
            &[polylogue_store::SqlValue::Text(format!("{id}-1"))],
        )
        .unwrap();
    let row = &rows[0];
    (
        row["author"].as_str().unwrap().to_owned(),
        row["via"].as_str().unwrap().to_owned(),
    )
}

#[test]
fn a_write_over_http_is_its_peer_process_s() {
    let daemon = crate::test_daemon::start("synthetic http authorship");
    let mut server = start_on(Arc::clone(&daemon.daemon), 0).unwrap();
    // A process with a harness session's variables is that agent.
    post_note_from(
        &server,
        "http-agent",
        &[("CODEX_THREAD_ID", "http-agent-thread")],
    );
    let agent = polylogue_model::Author::Agent(Some(
        polylogue_model::SessionId::parse("codex:http-agent-thread").unwrap(),
    ));
    assert_eq!(
        stored(&daemon, "http-agent"),
        (agent.to_string(), "web".to_owned())
    );
    // A process with no harness identity, as a browser has, is the operator.
    post_note_from(&server, "http-plain", &[]);
    assert_eq!(
        stored(&daemon, "http-plain"),
        ("operator".to_owned(), "web".to_owned())
    );
    server.shutdown().unwrap();
}

/// A peer whose process cannot be found is unattributed, and a request
/// that only reads looks for none.
#[test]
fn an_unidentified_peer_is_unattributed() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let client = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (accepted, peer) = listener.accept().unwrap();
    let ends = Some((peer, accepted.local_addr().unwrap()));
    let lifetime = Lifetime {
        stop: Default::default(),
        outer_deadline: None,
        ends,
    };
    let spool = tempfile::tempdir().unwrap();
    let callers = crate::hook::open_calls::OpenCalls::new(spool.path().into());
    let unattributed = command_surface::Authorship {
        author: command_surface::Author::Unattributed,
        via: command_surface::Via::Web,
    };
    assert_eq!(lifetime.authorship(&callers, false), unattributed);
    drop(client);
    assert_eq!(lifetime.authorship(&callers, true), unattributed);
    let without_ends = Lifetime {
        ends: None,
        ..lifetime
    };
    assert_eq!(without_ends.authorship(&callers, true), unattributed);
}
