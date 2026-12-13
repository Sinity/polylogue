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
        let me = crate::live_events::live_identity(std::process::id()).unwrap();
        Self { dir, me }
    }

    fn registry(&self) -> PathBuf {
        self.dir.path().join("sessions")
    }

    fn socket(&self, name: &str) -> PathBuf {
        self.dir.path().join("cc-socks").join(name)
    }

    /// Writes `value` as the registry record of process `pid`.
    fn record(&self, pid: u32, value: Value) {
        std::fs::write(
            self.registry().join(format!("{pid}.json")),
            value.to_string(),
        )
        .unwrap();
    }

    /// A record of `process` running `session`, with its socket.
    fn record_of(process: &ProcessIdentity, session: &str, socket: &Path, status: &str) -> Value {
        serde_json::json!({
            "pid": process.pid, "sessionId": session, "procStart": process.start.to_string(),
            "updatedAt": 2_000, "status": status, "messagingSocketPath": socket,
        })
    }

    fn live_record(&self, session: &str, socket: &Path, status: &str) -> Value {
        Self::record_of(&self.me, session, socket, status)
    }

    fn host<'a>(&self, identity: &'a dyn Fn(u32) -> Option<ProcessIdentity>) -> Host<'a> {
        Host {
            identity,
            booted_ms: Some(1_000),
            uid: rustix::process::geteuid().as_raw(),
            socket_dirs: vec![self.dir.path().join("cc-socks")],
            deadline: Duration::from_millis(300),
        }
    }
}

fn session(native: &str) -> SessionId {
    SessionId::parse(&format!("claude-code:{native}")).unwrap()
}

fn live(pid: u32) -> Option<ProcessIdentity> {
    crate::live_events::live_identity(pid)
}

/// The inbox is found from the record of the live process running the
/// session, with the harness's word on whether it is idle and the
/// session's transcript; a record of another session, of a process that
/// started at another time, from before this boot (or any record when the
/// boot time cannot be read), or naming a socket the harness would not
/// bind, names no inbox.
#[test]
fn an_inbox_is_the_live_processs_own() {
    let f = Fixture::new();
    let host = f.host(&live);
    let socket = f.socket(&format!("{}.sock", f.me.pid));
    let _listener = std::os::unix::net::UnixListener::bind(&socket).unwrap();
    std::fs::write(f.dir.path().join("projects/-home-op/s1.jsonl"), "").unwrap();
    let mut registered = f.live_record("s1", &socket, "idle");
    f.record(f.me.pid, registered.clone());
    assert!(
        find(&f.registry(), &session("s1"), &host)
            .unwrap()
            .transcript
            .is_none(),
        "a basename alone cannot identify the source"
    );
    let path = f.dir.path().join("projects/-home-op/s1.jsonl");
    std::fs::write(&path, b"{\"sessionId\":\"s1\"}\n").unwrap();
    assert_eq!(
        find(&f.registry(), &session("s1"), &host)
            .unwrap()
            .transcript,
        Some(path)
    );
    registered["cwd"] = serde_json::json!("/home/op");
    f.record(f.me.pid, registered);
    let found = find(&f.registry(), &session("s1"), &host).unwrap();
    assert_eq!(found.socket, socket);
    assert_eq!(found.process, f.me);
    assert_eq!(found.idle, Some(true));
    assert_eq!(
        found.transcript,
        Some(f.dir.path().join("projects/-home-op/s1.jsonl"))
    );
    assert_eq!(find(&f.registry(), &session("s2"), &host), None);
    let unbooted = Host {
        booted_ms: None,
        ..f.host(&live)
    };
    assert_eq!(
        find(&f.registry(), &session("s1"), &unbooted),
        None,
        "no boot time, no record known to be this boot's"
    );

    let refused = |record: Value| {
        f.record(f.me.pid, record);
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

/// A socket directory that others may write to, or that is a symlink, is
/// not the harness's own.
#[test]
fn a_socket_directory_others_control_is_refused() {
    use std::os::unix::fs::PermissionsExt as _;
    let f = Fixture::new();
    let host = f.host(&live);
    let dir = f.dir.path().join("cc-socks");
    let socket = f.socket(&format!("{}.sock", f.me.pid));
    let _listener = std::os::unix::net::UnixListener::bind(&socket).unwrap();
    f.record(f.me.pid, f.live_record("s1", &socket, "idle"));
    assert!(find(&f.registry(), &session("s1"), &host).is_some());
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o777)).unwrap();
    assert_eq!(find(&f.registry(), &session("s1"), &host), None);
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
    let real = f.dir.path().join("real-socks");
    std::fs::rename(&dir, &real).unwrap();
    std::os::unix::fs::symlink(&real, &dir).unwrap();
    assert_eq!(find(&f.registry(), &session("s1"), &host), None);
}

/// Of two live processes whose records name one session, the newer record
/// is the session's inbox; a zombie has no live record.
#[test]
fn the_newest_live_record_names_the_inbox_and_a_zombie_none() {
    let f = Fixture::new();
    let host = f.host(&live);
    let mut child = std::process::Command::new("sleep")
        .arg("30")
        .spawn()
        .unwrap();
    let other = live(child.id()).unwrap();
    let mine = f.socket(&format!("{}.sock", f.me.pid));
    let theirs = f.socket(&format!("{}.sock", other.pid));
    let _a = std::os::unix::net::UnixListener::bind(&mine).unwrap();
    let _b = std::os::unix::net::UnixListener::bind(&theirs).unwrap();
    let mut older = f.live_record("s1", &mine, "idle");
    older["updatedAt"] = serde_json::json!(3_000);
    let mut newer = Fixture::record_of(&other, "s1", &theirs, "idle");
    newer["updatedAt"] = serde_json::json!(4_000);
    f.record(f.me.pid, older);
    f.record(other.pid, newer);
    assert_eq!(
        find(&f.registry(), &session("s1"), &host).unwrap().socket,
        theirs
    );
    child.kill().unwrap();
    // Not reaped yet: a zombie until `wait`.
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while live(other.pid).is_some() {
        assert!(
            std::time::Instant::now() < deadline,
            "the child never became a zombie"
        );
        std::thread::yield_now();
    }
    assert!(
        crate::live_events::identity(other.pid).is_some(),
        "still a zombie"
    );
    assert_eq!(
        find(&f.registry(), &session("s1"), &host).unwrap().socket,
        mine
    );
    child.wait().unwrap();
}

/// A message is written only to a socket whose peer is the session's
/// process and user, while the process and its record are still the ones
/// found and, when asked, the session is still idle; otherwise nothing is
/// written and it is known not sent.
#[test]
fn a_message_goes_only_to_the_sessions_own_process() {
    use std::io::Read as _;
    let f = Fixture::new();
    let host = f.host(&live);
    let socket = f.socket(&format!("{}.sock", f.me.pid));
    let listener = std::os::unix::net::UnixListener::bind(&socket).unwrap();
    f.record(f.me.pid, f.live_record("s1", &socket, "idle"));
    let inbox = find(&f.registry(), &session("s1"), &host).unwrap();
    let reader = std::thread::spawn(move || {
        let mut written = Vec::new();
        for stream in listener.incoming() {
            let mut text = String::new();
            stream.unwrap().read_to_string(&mut text).unwrap();
            if text.is_empty() {
                continue;
            }
            written.push(text);
            if written.len() == 2 {
                return written;
            }
        }
        written
    });
    send(
        &inbox,
        &f.registry(),
        &session("s1"),
        &host,
        true,
        "rebase first",
        || Ok(()),
    )
    .unwrap();
    let not_sent = |result: Result<(), SendError>, what: &str| {
        assert!(
            matches!(&result, Err(SendError::NotSent(message)) if message.contains(what)),
            "{result:?}"
        );
    };
    // A lost or refused durable claim grants no write to a verified peer.
    assert!(matches!(
        send(
            &inbox,
            &f.registry(),
            &session("s1"),
            &host,
            true,
            "must not arrive",
            || Err(crate::daemon::Failure::internal("claim failed"))
        ),
        Err(SendError::Unclaimed(_))
    ));
    // The process switched session after the inbox was found.
    f.record(f.me.pid, f.live_record("s2", &socket, "idle"));
    not_sent(
        send(
            &inbox,
            &f.registry(),
            &session("s1"),
            &host,
            false,
            "x",
            || Ok(()),
        ),
        "changed while connecting",
    );
    // The session started a turn: a write that needs it idle is refused,
    // one that does not goes through.
    f.record(f.me.pid, f.live_record("s1", &socket, "busy"));
    not_sent(
        send(
            &inbox,
            &f.registry(),
            &session("s1"),
            &host,
            true,
            "x",
            || Ok(()),
        ),
        "no longer idle",
    );
    send(
        &inbox,
        &f.registry(),
        &session("s1"),
        &host,
        false,
        "between tools",
        || Ok(()),
    )
    .unwrap();
    let written: Vec<Value> = reader
        .join()
        .unwrap()
        .iter()
        .map(|text| serde_json::from_str(text.trim()).unwrap())
        .collect();
    assert_eq!(
        written,
        [
            serde_json::json!({"type": "user", "message": {"role": "user", "content": "rebase first"}}),
            serde_json::json!({"type": "user", "message": {"role": "user", "content": "between tools"}}),
        ]
    );
    // A socket whose listener is another process.
    let _listener = std::os::unix::net::UnixListener::bind(f.socket("x.sock")).unwrap();
    let impostor = Inbox {
        socket: f.socket("x.sock"),
        process: ProcessIdentity {
            pid: f.me.pid + 1,
            ..f.me.clone()
        },
        ..inbox
    };
    not_sent(
        send(
            &impostor,
            &f.registry(),
            &session("s1"),
            &host,
            false,
            "x",
            || Ok(()),
        ),
        "not the session's process",
    );
}

/// A harness process that accepts no connection (stopped, or its queue
/// full) costs the send its deadline, not the daemon a thread.
#[test]
fn a_connection_nobody_accepts_is_given_up() {
    use rustix::net::{AddressFamily, SocketAddrUnix, SocketFlags, SocketType};
    let f = Fixture::new();
    let host = f.host(&live);
    let socket = f.socket(&format!("{}.sock", f.me.pid));
    let listener = rustix::net::socket_with(
        AddressFamily::UNIX,
        SocketType::STREAM,
        SocketFlags::CLOEXEC,
        None,
    )
    .unwrap();
    rustix::net::bind(&listener, &SocketAddrUnix::new(&socket).unwrap()).unwrap();
    rustix::net::listen(&listener, 0).unwrap();
    f.record(f.me.pid, f.live_record("s1", &socket, "idle"));
    let inbox = find(&f.registry(), &session("s1"), &host).unwrap();
    // Fill the accept queue.
    let mut held = Vec::new();
    while let Ok(stream) = crate::socket::connect_within(&socket, Duration::from_millis(50)) {
        held.push(stream);
        assert!(held.len() < 64, "the queue never filled");
    }
    assert!(matches!(
        send(&inbox, &f.registry(), &session("s1"), &host, false, "x", ||Ok(())),
        Err(SendError::NotSent(message)) if message.contains("accepted no connection")
    ));
}

/// A session that has not written its transcript yet is watched where the
/// harness will write it: under the project directory named after the
/// working directory its record names.
#[test]
fn a_fresh_sessions_transcript_is_where_the_harness_will_write_it() {
    let f = Fixture::new();
    let host = f.host(&live);
    let socket = f.socket(&format!("{}.sock", f.me.pid));
    let _listener = std::os::unix::net::UnixListener::bind(&socket).unwrap();
    let mut record = f.live_record("s3", &socket, "idle");
    record["cwd"] = serde_json::json!("/home/op/work.tree_2");
    f.record(f.me.pid, record);
    let found = find(&f.registry(), &session("s3"), &host).unwrap();
    assert_eq!(
        found.transcript,
        Some(f.dir.path().join("projects/-home-op-work-tree-2/s3.jsonl"))
    );
}
