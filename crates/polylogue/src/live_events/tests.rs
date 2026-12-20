use super::*;
use polylogue_store::LiveRoot;

fn now() -> jiff::Timestamp {
    jiff::Timestamp::from_second(1_790_000_000).unwrap()
}

/// A fake `/proc` with processes `(pid, ppid, start, comm)`; each process's
/// children are listed in its one task's `children` file.
fn fake_proc(dir: &Path, processes: &[(u32, u32, u64, &str)]) {
    if let Err(error) = std::fs::remove_dir_all(dir) {
        assert_eq!(error.kind(), std::io::ErrorKind::NotFound);
    }
    for (pid, ppid, start, comm) in processes {
        let base = dir.join(pid.to_string());
        std::fs::create_dir_all(base.join("task").join(pid.to_string())).unwrap();
        let mut fields = vec!["S".to_owned(), ppid.to_string()];
        fields.extend((5..22).map(|_| "0".to_owned()));
        fields.push(start.to_string());
        std::fs::write(
            base.join("stat"),
            format!("{pid} ({comm}) {}", fields.join(" ")),
        )
        .unwrap();
        let children: Vec<String> = processes
            .iter()
            .filter(|p| p.1 == *pid)
            .map(|p| p.0.to_string())
            .collect();
        std::fs::write(
            base.join("task").join(pid.to_string()).join("children"),
            children.join(" "),
        )
        .unwrap();
        std::fs::write(base.join("cmdline"), format!("{comm}\0--flag\0")).unwrap();
    }
}

fn root(session: &str, pid: u32, start: u64, boot: &str) -> LiveRoot {
    LiveRoot {
        session: format!("claude-code:{session}"),
        root: ProcessIdentity {
            boot: boot.into(),
            pid,
            start,
        },
        open_call: true,
    }
}

fn events(lines: &[Value]) -> Vec<(String, u64)> {
    lines
        .iter()
        .map(|l| {
            (
                l["event"].as_str().unwrap().to_owned(),
                l["payload"]["pid"].as_u64().unwrap(),
            )
        })
        .collect()
}

#[test]
fn stat_lines_with_spaces_and_parentheses_in_the_name_parse() {
    let line = "41 (tmux: server (1)) S 7 41 41 0 -1 4194560 1 0 0 0 0 0 0 0 20 0 1 0 98765 0 0";
    assert_eq!(
        parse_stat(line),
        Some(Stat {
            ppid: 7,
            start: 98765,
            comm: "tmux: server (1)".into(),
            zombie: false,
        })
    );
}

#[test]
fn the_watcher_writes_only_changes_and_nothing_without_roots() {
    let dir = tempfile::tempdir().unwrap();
    let proc_root = dir.path().join("proc");
    // No roots: nothing is written.
    let mut w = Watcher::new(
        Some(dir.path().join("absent")),
        "b1".into(),
        Some(0),
        Default::default(),
    );
    assert!(w.update_roots(&[], now()).is_empty());
    assert!(w.sample(now(), Instant::now()).is_empty());
    fake_proc(
        &proc_root,
        &[
            (10, 1, 500, "claude"),
            (11, 10, 600, "bash"),
            (12, 11, 700, "cargo"),
        ],
    );
    let mut w = Watcher::new(
        Some(proc_root.clone()),
        "b1".into(),
        Some(0),
        Default::default(),
    );
    let roots = [root("s", 10, 500, "b1")];
    assert_eq!(
        events(&w.update_roots(&roots, now())),
        [("Started".into(), 10)]
    );
    let instant = Instant::now();
    let started = w.sample(now(), instant);
    assert_eq!(
        events(&started),
        [("Started".into(), 11), ("Started".into(), 12)]
    );
    // The child carries argv as read and no cwd, since the fake process has
    // none; environment is never read.
    assert_eq!(started[0]["payload"]["argv"], json!(["bash", "--flag"]));
    assert_eq!(started[0]["payload"]["cwd"], Value::Null);
    assert_eq!(started[0]["payload"]["ppid"], 10);
    assert_eq!(started[1]["payload"]["comm"], "cargo");
    // A sample with no change writes nothing.
    assert_eq!(
        w.sample(now(), instant + Duration::from_secs(1)),
        Vec::<Value>::new()
    );
    // A child that exits is written once.
    fake_proc(&proc_root, &[(10, 1, 500, "claude"), (11, 10, 600, "bash")]);
    assert_eq!(
        events(&w.sample(now(), instant + Duration::from_secs(2))),
        [("Ended".into(), 12)]
    );
    // The same roots again add nothing.
    assert!(w.update_roots(&roots, now()).is_empty());
}

#[test]
fn descendants_are_sampled_each_second_during_a_tool_call_and_each_fifteen_seconds_otherwise() {
    let dir = tempfile::tempdir().unwrap();
    let proc_root = dir.path().join("proc");
    fake_proc(&proc_root, &[(10, 1, 500, "claude")]);
    let mut watcher = Watcher::new(
        Some(proc_root.clone()),
        "b1".into(),
        Some(0),
        Default::default(),
    );
    let mut live_root = root("s", 10, 500, "b1");
    live_root.open_call = false;
    assert_eq!(
        events(&watcher.update_roots(&[live_root.clone()], now())),
        [("Started".into(), 10)]
    );
    let instant = Instant::now();
    assert_eq!(watcher.sample(now(), instant), Vec::<Value>::new());

    fake_proc(&proc_root, &[(10, 1, 500, "claude"), (11, 10, 600, "bash")]);
    assert_eq!(
        watcher.sample(now(), instant + Duration::from_secs(14)),
        Vec::<Value>::new()
    );
    live_root.open_call = true;
    assert_eq!(
        watcher.update_roots(&[live_root.clone()], now()),
        Vec::<Value>::new()
    );
    assert_eq!(
        events(&watcher.sample(now(), instant + Duration::from_secs(15))),
        [("Started".into(), 11)]
    );
    fake_proc(&proc_root, &[(10, 1, 500, "claude")]);
    assert_eq!(
        events(&watcher.sample(now(), instant + Duration::from_secs(16))),
        [("Ended".into(), 11)]
    );

    live_root.open_call = false;
    assert_eq!(
        watcher.update_roots(&[live_root], now()),
        Vec::<Value>::new()
    );
    assert_eq!(
        watcher.sample(now(), instant + Duration::from_secs(17)),
        Vec::<Value>::new()
    );
    fake_proc(
        &proc_root,
        &[(10, 1, 500, "claude"), (12, 10, 700, "cargo")],
    );
    assert_eq!(
        watcher.sample(now(), instant + Duration::from_secs(31)),
        Vec::<Value>::new()
    );
    assert_eq!(
        events(&watcher.sample(now(), instant + Duration::from_secs(32))),
        [("Started".into(), 12)]
    );
}

#[test]
fn a_root_from_another_boot_or_start_time_is_written_gone() {
    let dir = tempfile::tempdir().unwrap();
    let proc_root = dir.path().join("proc");
    fake_proc(&proc_root, &[(10, 1, 999, "other")]);
    let mut w = Watcher::new(
        Some(proc_root),
        "b2".into(),
        Some(1_700_000_000_000),
        Default::default(),
    );
    let lines = w.update_roots(
        &[root("old", 10, 500, "b1"), root("reused", 10, 500, "b2")],
        now(),
    );
    assert_eq!(
        events(&lines),
        [("RootGone".into(), 10), ("RootGone".into(), 10)]
    );
    // An earlier boot's root ended at that boot's end, not now.
    assert_eq!(lines[0]["at_ns"], "1700000000000000000");
    assert_eq!(lines[0]["route"], "process");
    assert_eq!(lines[0]["session_id"], "old");
    // A root of this boot with another start time is gone as of now.
    assert_eq!(lines[1]["at_ns"], "1790000000000000000");
    assert_eq!(lines[1]["route"], "process");
    assert_eq!(lines[1]["session_id"], "reused");
    assert!(w.watched.is_empty());
    // Until the live events stop naming them, gone roots are not written again.
    assert!(
        w.update_roots(
            &[root("old", 10, 500, "b1"), root("reused", 10, 500, "b2")],
            now()
        )
        .is_empty()
    );
}

#[test]
fn an_exited_root_waiting_to_be_reaped_is_gone() {
    let dir = tempfile::tempdir().unwrap();
    let proc_root = dir.path().join("proc");
    fake_proc(&proc_root, &[(10, 1, 500, "claude")]);
    let stat = proc_root.join("10").join("stat");
    let text = std::fs::read_to_string(&stat)
        .unwrap()
        .replace(") S ", ") Z ");
    std::fs::write(&stat, text).unwrap();
    let mut w = Watcher::new(Some(proc_root), "b1".into(), None, Default::default());
    let roots = [root("s", 10, 500, "b1")];
    assert_eq!(
        events(&w.update_roots(&roots, now())),
        [("RootGone".into(), 10)]
    );
    assert!(w.update_roots(&roots, now()).is_empty());
}

/// A failed spool open must not consume an exit observation or change its time.
#[test]
fn root_gone_retries_after_the_process_spool_becomes_writable() {
    for already_gone in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let proc_root = dir.path().join("proc");
        let spool = dir.path().join("spool");
        fake_proc(&proc_root, &[(10, 1, 500, "claude")]);
        let mut watcher = Watcher::new(
            Some(proc_root.clone()),
            "b1".into(),
            None,
            Default::default(),
        );
        let roots = [root("s", 10, 500, "b1")];
        if !already_gone {
            let started = watcher.update_roots(&roots, now());
            watcher.append_process(&spool, &started).unwrap();
        }
        fake_proc(&proc_root, &[]);
        let observed = if already_gone {
            watcher.update_roots(&roots, now())
        } else {
            watcher.exited(&BTreeSet::from(["claude-code:s".into()]), now())
        };
        assert_eq!(events(&observed), [("RootGone".into(), 10)]);
        let process = spool.join("process");
        std::fs::create_dir_all(&spool).unwrap();
        if !already_gone {
            std::fs::rename(&process, spool.join("saved-process")).unwrap();
        }
        std::fs::write(&process, b"blocked").unwrap();
        assert_eq!(
            watcher
                .append_process(&spool, &observed)
                .unwrap_err()
                .kind(),
            std::io::ErrorKind::AlreadyExists
        );
        assert!(!watcher.pending.bytes.is_empty());
        std::fs::remove_file(&process).unwrap();
        let later = jiff::Timestamp::from_second(now().as_second() + 10).unwrap();
        let repeated = watcher.update_roots(&roots, later);
        assert!(repeated.is_empty());
        watcher.append_process(&spool, &repeated).unwrap();
        assert!(watcher.pending.bytes.is_empty());
        assert!(watcher.exited(&BTreeSet::new(), later).is_empty());
        watcher.append_process(&spool, &[]).unwrap();
        let bytes = std::fs::read(watcher.pending.path(&spool, "b1")).unwrap();
        let lines: Vec<Value> = serde_json::Deserializer::from_slice(&bytes)
            .into_iter()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(lines, observed);
    }
}

#[test]
fn a_partial_process_spool_write_retries_only_its_unwritten_suffix() {
    struct FullAfterPrefix {
        file: std::fs::File,
        remaining: usize,
        interrupted: bool,
    }
    impl Write for FullAfterPrefix {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            if std::mem::take(&mut self.interrupted) {
                return Err(std::io::ErrorKind::Interrupted.into());
            }
            if self.remaining == 0 {
                return Err(std::io::Error::from_raw_os_error(28));
            }
            let n = self.file.write(&bytes[..bytes.len().min(self.remaining)])?;
            self.remaining -= n;
            Ok(n)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            self.file.flush()
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let spool = dir.path().join("spool");
    std::fs::write(&spool, b"blocked").unwrap();
    let mut watcher = Watcher::new(
        Some(dir.path().join("absent")),
        "b1".into(),
        None,
        Default::default(),
    );
    let observed = watcher.update_roots(&[root("s", 10, 500, "b1")], now());
    assert_eq!(
        watcher
            .append_process(&spool, &observed)
            .unwrap_err()
            .kind(),
        std::io::ErrorKind::NotADirectory
    );
    let expected = watcher.pending.bytes.clone();
    std::fs::remove_file(&spool).unwrap();
    let mut writer = FullAfterPrefix {
        file: spool_file(&spool, "process", &watcher.pending.file_name("b1")).unwrap(),
        remaining: 13,
        interrupted: true,
    };
    assert_eq!(
        write_pending(&mut watcher.pending.bytes, &mut writer)
            .unwrap_err()
            .kind(),
        std::io::ErrorKind::StorageFull
    );
    assert_eq!(watcher.pending.bytes, expected[13..]);
    drop(writer);
    let suffix = watcher.pending.bytes.clone();
    let mut full: &mut [u8] = &mut [];
    let error = write_pending(&mut watcher.pending.bytes, &mut full).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::WriteZero);
    assert_eq!(watcher.pending.bytes, suffix);
    watcher.append_process(&spool, &[]).unwrap();
    watcher.append_process(&spool, &[]).unwrap();
    let bytes = std::fs::read(watcher.pending.path(&spool, "b1")).unwrap();
    assert_eq!(bytes, expected);
    let lines: Vec<Value> = serde_json::Deserializer::from_slice(&bytes)
        .into_iter()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(lines, observed);
}

#[cfg(target_os = "linux")]
#[test]
fn a_root_exit_is_seen_through_its_pidfd() {
    let mut child = std::process::Command::new("sleep")
        .arg("30")
        .spawn()
        .unwrap();
    let pid = child.id();
    let me = identity(pid).expect("a live child has an identity");
    let mut w = Watcher::new(
        Some(PathBuf::from("/proc")),
        me.boot.clone(),
        None,
        Default::default(),
    );
    let roots = [LiveRoot {
        session: "claude-code:child".into(),
        root: me,
        open_call: false,
    }];
    assert_eq!(
        events(&w.update_roots(&roots, now())),
        [("Started".into(), u64::from(pid))]
    );
    assert!(w.wait(Duration::from_millis(20)).is_empty());
    child.kill().unwrap();
    let ready = w.wait(Duration::from_secs(5));
    child.wait().unwrap();
    let gone = w.exited(&ready, now());
    assert_eq!(events(&gone), [("RootGone".into(), u64::from(pid))]);
}

#[cfg(target_os = "macos")]
#[test]
fn a_native_process_identity_matches_until_the_process_exits() {
    let own = live_identity(std::process::id()).expect("current native process");
    let uuid = uuid::Uuid::parse_str(&own.boot).expect("boot session UUID");
    assert!(!uuid.is_nil());

    let mut child = std::process::Command::new("sleep")
        .arg("30")
        .spawn()
        .unwrap();
    let pid = child.id();
    let running = live_identity(pid);
    let identity = identity(pid);
    let mut watcher = Watcher::new(None, own.boot.clone(), None, Default::default());
    let roots = [root(
        "child",
        pid,
        running.as_ref().map_or(0, |process| process.start),
        &own.boot,
    )];
    let started = watcher.update_roots(&roots, now());
    let sampled = watcher.sample(now(), Instant::now());
    child.kill().unwrap();
    child.wait().unwrap();

    let running = running.expect("live child has a native process identity");
    assert_eq!(identity, Some(running.clone()));
    assert_eq!(running.boot, own.boot);
    assert_eq!(running.pid, pid);
    assert!(running.start > 0);
    assert_eq!(events(&started), [("Started".into(), u64::from(pid))]);
    assert!(sampled.is_empty());
    assert!(live_identity(pid).is_none());
    let exited = watcher.exited(&BTreeSet::new(), now());
    assert_eq!(events(&exited), [("RootGone".into(), u64::from(pid))]);
    assert!(watcher.update_roots(&roots, now()).is_empty());
}

#[test]
fn the_registry_reader_writes_each_change_once_with_the_file_whole() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("4242.json");
    let write = |status: &str| {
        std::fs::write(
            &file,
            serde_json::to_vec(
                &json!({"pid": 4242, "sessionId": "s9", "status": status, "kind": "interactive"}),
            )
            .unwrap(),
        )
        .unwrap();
        // A distinct modification time for each write.
        let f = std::fs::File::options().write(true).open(&file).unwrap();
        let later = SystemTime::now()
            + Duration::from_secs(match status {
                "busy" => 1,
                _ => 2,
            });
        f.set_modified(later).unwrap();
    };
    let mut r = Registry::new(dir.path().to_path_buf());
    let identity = |pid| {
        Some(ProcessIdentity {
            boot: "b1".into(),
            pid,
            start: 77,
        })
    };
    write("busy");
    let lines = r.read(now(), identity);
    assert_eq!(lines.len(), 1);
    assert_eq!(lines[0]["route"], "registry");
    assert_eq!(lines[0]["provider"], "claude-code");
    assert_eq!(lines[0]["session_id"], "s9");
    assert_eq!(lines[0]["payload"]["status"], "busy");
    assert_eq!(lines[0]["payload"]["start"], 77);
    assert_eq!(lines[0]["payload"]["registry"]["kind"], "interactive");
    assert!(r.read(now(), identity).is_empty(), "no change, no line");
    write("blocked");
    assert_eq!(r.read(now(), identity)[0]["payload"]["status"], "blocked");
}

#[test]
fn a_registry_change_is_preserved_after_its_reader_has_advanced() {
    let directory = tempfile::tempdir().unwrap();
    let registry = directory.path().join("sessions");
    let spool = directory.path().join("spool");
    std::fs::create_dir(&registry).unwrap();
    std::fs::write(
        registry.join("4242.json"),
        br#"{"pid":4242,"sessionId":"s9","status":"busy"}"#,
    )
    .unwrap();
    std::fs::write(&spool, b"blocked").unwrap();
    let mut reader = Registry::new(registry);
    let lines = reader.read(now(), |_| None);
    assert_eq!(lines.len(), 1);
    let mut pending = PendingLines::new("registry", "claude-registry", Default::default());
    assert_eq!(
        pending.append(&spool, "boot", &lines).unwrap_err().kind(),
        std::io::ErrorKind::NotADirectory
    );
    let repeated = reader.read(now(), |_| None);
    assert!(repeated.is_empty(), "the reader has consumed the change");
    std::fs::remove_file(&spool).unwrap();
    pending.append(&spool, "boot", &repeated).unwrap();
    let files: Vec<_> = std::fs::read_dir(spool.join("registry")).unwrap().collect();
    assert_eq!(files.len(), 1);
    let bytes = std::fs::read(files[0].as_ref().unwrap().path()).unwrap();
    let actual: Vec<Value> = serde_json::Deserializer::from_slice(&bytes)
        .into_iter()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(actual, lines);
}

/// A Codex app-server that answers `thread/loaded/list` from the file
/// `threads` and `thread/read` from the file `status` in `dir`, every other
/// request with an empty result, and sends `notifications` once a client is
/// initialized.
fn fake_codex(dir: &Path, notifications: Vec<Value>) -> super::fake_codex::FakeCodex {
    use super::fake_codex::FakeCodex;
    let files = dir.to_owned();
    let read = move |name: &str| -> Value {
        serde_json::from_str(&std::fs::read_to_string(files.join(name)).unwrap()).unwrap()
    };
    FakeCodex::start(
        &dir.join("app-server-control.sock"),
        notifications,
        move |request| match request["method"].as_str() {
            Some("thread/loaded/list") => json!({"data": read("threads"), "nextCursor": null}),
            Some("thread/read") => json!({"thread": {"status": read("status")}}),
            _ => json!({}),
        },
    )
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
    use super::fake_codex::FakeCodex;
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
    use super::fake_codex::FakeCodex;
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
            _ => json!({"thread": {"status": {"type": "idle"}}}),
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
    super::fake_codex::json_lines_server(&socket);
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

/// The live clock announces a session once its instant from the previous
/// reading has passed. The readings come from the real view, which only
/// ever gives instants after the time it is read at.
#[test]
fn the_live_clock_announces_each_transition_once() {
    use polylogue_model::live::{LIVE_WINDOW_MS, LiveFacts, apply_live_event, view};
    let mut facts = LiveFacts::default();
    // A hook event with no process: working for the live window, then stale.
    apply_live_event(&mut facts, "hook_user_prompt_submit", 0, &json!({}));
    let reading = |now: i64| -> Vec<(String, i64)> {
        view(Some(&facts), None, now)
            .until
            .map(|u| ("claude-code:a".to_owned(), u))
            .into_iter()
            .collect()
    };
    // One step of the worker: take what passed, then remember a reading.
    let mut clock = LiveClock::default();
    let mut step = |now: i64| {
        let due = clock.take_due(now);
        clock.remember(&reading(now));
        (due, clock.wait(now))
    };
    let (due, wait) = step(1_000);
    assert!(due.is_empty());
    assert_eq!(
        wait,
        Some(Duration::from_millis((LIVE_WINDOW_MS + 1 - 1_000) as u64))
    );
    // Before the instant: nothing.
    assert!(step(LIVE_WINDOW_MS).0.is_empty());
    // After it: the session is announced once.
    let after = LIVE_WINDOW_MS + 5;
    assert_eq!(step(after).0, ["claude-code:a"]);
    assert!(step(after + 10).0.is_empty());
}

fn git_in(repo: &Path, args: &[&str]) {
    let output = std::process::Command::new("git")
        .arg("-C")
        .arg(repo)
        .args([
            "-c",
            "user.name=Example",
            "-c",
            "user.email=example@example.invalid",
            "-c",
            "commit.gpgsign=false",
        ])
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// A commit in a session's worktree that contains files the session edited
/// writes one line naming exactly those files; a file the commit does not
/// contain stays, and a step with no commit writes nothing.
#[test]
fn commit_in_the_worktree_names_its_edited_files() {
    let dir = tempfile::tempdir().unwrap();
    let repo = dir.path().join("repo");
    std::fs::create_dir_all(repo.join("src")).unwrap();
    git_in(&repo, &["init", "--initial-branch=main"]);
    git_in(&repo, &["commit", "--allow-empty", "-m", "root"]);
    let a = repo.join("src/a.rs");
    let b = repo.join("src/b.rs");
    std::fs::write(&a, "a").unwrap();
    std::fs::write(&b, "b").unwrap();
    let edited = polylogue_store::LiveEditedFiles {
        session: "claude-code:edits".into(),
        cwd: repo.join("src").display().to_string(),
        // One absolute path, one relative to the working directory.
        files: vec![a.display().to_string(), "b.rs".into()],
    };
    let mut watcher = CommitWatcher::default();
    // First sight records HEAD; nothing has been committed since.
    assert!(
        watcher
            .read(std::slice::from_ref(&edited), now())
            .is_empty()
    );
    assert!(
        watcher
            .read(std::slice::from_ref(&edited), now())
            .is_empty()
    );
    git_in(&repo, &["add", "src/a.rs"]);
    git_in(&repo, &["commit", "-m", "a"]);
    let lines = watcher.read(std::slice::from_ref(&edited), now());
    assert_eq!(lines.len(), 1);
    assert_eq!(lines[0]["route"], "git");
    assert_eq!(lines[0]["event"], "Commit");
    assert_eq!(
        lines[0]["payload"]["files"],
        json!([a.display().to_string()])
    );
    assert!(
        watcher
            .read(std::slice::from_ref(&edited), now())
            .is_empty()
    );
    git_in(&repo, &["add", "src/b.rs"]);
    git_in(&repo, &["commit", "-m", "b"]);
    let lines = watcher.read(std::slice::from_ref(&edited), now());
    assert_eq!(lines[0]["payload"]["files"], json!(["b.rs"]));
    // Applying the line removes the named files from the edited files.
    let mut facts = polylogue_model::live::LiveFacts::default();
    facts.edited_files.insert("b.rs".into());
    facts.edited_files.insert("c.rs".into());
    polylogue_model::live::apply_live_event(&mut facts, "git_commit", 1, &lines[0]["payload"]);
    assert_eq!(facts.edited_files.into_iter().collect::<Vec<_>>(), ["c.rs"]);
}

#[test]
fn commit_lists_parse_into_commits_and_files() {
    // The raw-byte path in the first commit is skipped; its other paths stay.
    let output =
        b"\x01aaa 1790000000\0\nsrc/a.rs\0src/raw-\xff.rs\0src/b \"c\".rs\0\x01bbb 1790000060\0";
    assert_eq!(
        parse_commits(output),
        vec![
            (
                "aaa".to_owned(),
                1_790_000_000,
                vec!["src/a.rs".to_owned(), "src/b \"c\".rs".to_owned()]
            ),
            ("bbb".to_owned(), 1_790_000_060, vec![])
        ]
    );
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
    let server = super::fake_codex::StallingServer::start(&socket);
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
    let _server: super::fake_codex::ScriptedServer = super::fake_codex::ScriptedServer::start(
        &socket,
        vec![super::fake_codex::Script {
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

/// A commit that also touches a filename that is not UTF-8 still names the
/// session's edited file, and a range Git cannot read yet is applied once
/// it can be, rather than skipped.
#[test]
fn raw_byte_paths_and_failed_reads_keep_the_commit_range() {
    use std::os::unix::ffi::OsStrExt;
    let dir = tempfile::tempdir().unwrap();
    let repo = dir.path().join("repo");
    std::fs::create_dir_all(&repo).unwrap();
    git_in(&repo, &["init", "--initial-branch=main"]);
    git_in(&repo, &["commit", "--allow-empty", "-m", "root"]);
    let a = repo.join("a.rs");
    let edited = polylogue_store::LiveEditedFiles {
        session: "claude-code:edits".into(),
        cwd: repo.display().to_string(),
        files: vec![a.display().to_string()],
    };
    let mut watcher = CommitWatcher::default();
    assert!(
        watcher
            .read(std::slice::from_ref(&edited), now())
            .is_empty()
    );

    std::fs::write(&a, "a").unwrap();
    std::fs::write(repo.join(std::ffi::OsStr::from_bytes(b"raw-\xff.rs")), "r").unwrap();
    git_in(&repo, &["add", "-A"]);
    git_in(&repo, &["commit", "-m", "a and a raw-byte name"]);
    let lines = watcher.read(std::slice::from_ref(&edited), now());
    assert_eq!(lines.len(), 1);
    assert_eq!(
        lines[0]["payload"]["files"],
        json!([a.display().to_string()])
    );

    // The new commit's object is briefly unreadable: HEAD still names it,
    // but listing the range fails.
    std::fs::write(&a, "b").unwrap();
    git_in(&repo, &["commit", "-am", "b"]);
    let head = String::from_utf8(
        std::process::Command::new("git")
            .arg("-C")
            .arg(&repo)
            .args(["rev-parse", "HEAD"])
            .output()
            .unwrap()
            .stdout,
    )
    .unwrap();
    let head = head.trim();
    let object = repo.join(".git/objects").join(&head[..2]).join(&head[2..]);
    let aside = dir.path().join("object");
    std::fs::rename(&object, &aside).unwrap();
    assert!(
        watcher
            .read(std::slice::from_ref(&edited), now())
            .is_empty()
    );
    std::fs::rename(&aside, &object).unwrap();
    let lines = watcher.read(std::slice::from_ref(&edited), now());
    assert_eq!(lines.len(), 1);
    assert_eq!(lines[0]["payload"]["commit"], head);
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

#[test]
fn repository_instructions_follow_a_verified_live_root_not_an_old_pid() {
    let temp = tempfile::tempdir().unwrap();
    let proc_root = temp.path().join("proc");
    let repo = temp.path().join("repo");
    let cwd = repo.join("nested/child");
    std::fs::create_dir_all(repo.join(".git")).unwrap();
    std::fs::create_dir_all(&cwd).unwrap();
    for path in [
        repo.join("CLAUDE.md"),
        repo.join("nested/CLAUDE.md"),
        temp.path().join("CLAUDE.md"),
        cwd.join("AGENTS.md"),
    ] {
        std::fs::write(path, "instruction").unwrap();
    }
    fake_proc(&proc_root, &[(10, 1, 500, "claude")]);
    std::os::unix::fs::symlink(&cwd, proc_root.join("10/cwd")).unwrap();
    let mut watcher = Watcher::new(
        Some(proc_root.clone()),
        "b1".into(),
        Some(0),
        Default::default(),
    );
    let roots = [root("s", 10, 500, "b1")];
    assert_eq!(watcher.update_roots(&roots, now()).len(), 1);
    assert_eq!(
        watcher.instructions(),
        BTreeSet::from([repo.join("CLAUDE.md"), repo.join("nested/CLAUDE.md")])
    );
    fake_proc(&proc_root, &[(10, 1, 700, "other")]);
    std::os::unix::fs::symlink(&cwd, proc_root.join("10/cwd")).unwrap();
    assert!(watcher.instructions().is_empty());
}
