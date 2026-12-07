use super::*;

/// A harness configuration directory with a registry and a socket
/// directory, and the host description that checks records against this
/// process.
struct Fixture {
    dir: tempfile::TempDir,
    me: ProcessIdentity,
}

impl Fixture {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        for sub in ["sessions", "cc-socks", "projects/-home-op"] {
            std::fs::create_dir_all(dir.path().join(sub)).unwrap();
        }
        let me = crate::live_events::identity(std::process::id()).unwrap();
        Self { dir, me }
    }

    fn registry(&self) -> PathBuf {
        self.dir.path().join("sessions")
    }

    fn socket(&self, name: &str) -> PathBuf {
        self.dir.path().join("cc-socks").join(name)
    }

    fn record(&self, file: &str, value: Value) {
        std::fs::write(self.registry().join(file), value.to_string()).unwrap();
    }

    /// A record of this process running `session`, with its socket.
    fn live_record(&self, session: &str, socket: &Path, status: &str) -> Value {
        serde_json::json!({
            "pid": self.me.pid, "sessionId": session, "procStart": self.me.start.to_string(),
            "updatedAt": 2_000, "status": status, "messagingSocketPath": socket,
        })
    }

    fn host<'a>(&self, identity: &'a dyn Fn(u32) -> Option<ProcessIdentity>) -> Host<'a> {
        Host {
            identity,
            booted_ms: Some(1_000),
            uid: rustix::process::geteuid().as_raw(),
            socket_dirs: vec![self.dir.path().join("cc-socks")],
        }
    }
}

fn session(native: &str) -> SessionId {
    SessionId::parse(&format!("claude-code:{native}")).unwrap()
}

/// The inbox is found from the record of the live process running the
/// session, with the harness's word on whether it is idle and the
/// session's transcript; a record of another session, of a process that
/// started at another time, from before this boot, or naming a socket the
/// harness would not bind, names no inbox.
#[test]
fn an_inbox_is_the_live_processs_own() {
    let f = Fixture::new();
    let identity = |pid: u32| crate::live_events::identity(pid);
    let host = f.host(&identity);
    let socket = f.socket(&format!("{}.sock", f.me.pid));
    let _listener = std::os::unix::net::UnixListener::bind(&socket).unwrap();
    std::fs::write(f.dir.path().join("projects/-home-op/s1.jsonl"), "").unwrap();
    f.record("a.json", f.live_record("s1", &socket, "idle"));
    let found = find(&f.registry(), &session("s1"), &host).unwrap();
    assert_eq!(found.socket, socket);
    assert_eq!(found.process, f.me);
    assert_eq!(found.idle, Some(true));
    assert_eq!(
        found.transcript,
        Some(f.dir.path().join("projects/-home-op/s1.jsonl"))
    );
    assert_eq!(find(&f.registry(), &session("s2"), &host), None);

    let refused = |record: Value| {
        f.record("a.json", record);
        find(&f.registry(), &session("s1"), &host)
    };
    let mut other_start = f.live_record("s1", &socket, "busy");
    other_start["procStart"] = serde_json::json!((f.me.start + 1).to_string());
    assert_eq!(refused(other_start), None, "a reused pid");
    let mut before_boot = f.live_record("s1", &socket, "busy");
    before_boot["updatedAt"] = serde_json::json!(500);
    assert_eq!(refused(before_boot), None, "a record from an earlier boot");
    let elsewhere = f.dir.path().join(format!("{}.sock", f.me.pid));
    let _other = std::os::unix::net::UnixListener::bind(&elsewhere).unwrap();
    assert_eq!(
        refused(f.live_record("s1", &elsewhere, "busy")),
        None,
        "a socket outside the harness's directory"
    );
    let misnamed = f.socket("9.sock");
    let _misnamed = std::os::unix::net::UnixListener::bind(&misnamed).unwrap();
    assert_eq!(
        refused(f.live_record("s1", &misnamed, "busy")),
        None,
        "a socket named for another process"
    );
    let busy = refused(f.live_record("s1", &socket, "busy")).unwrap();
    assert_eq!(busy.idle, Some(false));
}

/// A message is written only to a socket whose peer is the session's
/// process; to any other, nothing is written and it is known not sent.
#[test]
fn a_message_goes_only_to_the_sessions_own_process() {
    use std::io::Read as _;
    let f = Fixture::new();
    let socket = f.socket(&format!("{}.sock", f.me.pid));
    let listener = std::os::unix::net::UnixListener::bind(&socket).unwrap();
    let inbox = Inbox {
        socket: socket.clone(),
        process: f.me.clone(),
        idle: Some(true),
        transcript: None,
    };
    let reader = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut text = String::new();
        stream.read_to_string(&mut text).unwrap();
        text
    });
    send(&inbox, "rebase first").unwrap();
    let written: Value = serde_json::from_str(reader.join().unwrap().trim()).unwrap();
    assert_eq!(
        written,
        serde_json::json!({"type": "user", "message": {"role": "user", "content": "rebase first"}})
    );
    let _listener = std::os::unix::net::UnixListener::bind(f.socket("x.sock")).unwrap();
    let impostor = Inbox {
        socket: f.socket("x.sock"),
        process: ProcessIdentity {
            pid: f.me.pid + 1,
            ..f.me.clone()
        },
        ..inbox
    };
    assert!(matches!(
        send(&impostor, "rebase first"),
        Err(SendError::NotSent(message)) if message.contains("not the session's process")
    ));
}
