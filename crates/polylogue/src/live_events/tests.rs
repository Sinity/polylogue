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
            cpu_ticks: Some(0),
            resident_pages: Some(0),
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
    std::fs::remove_file(proc_root.join("12/cmdline")).unwrap();
    let started = w.sample(now(), instant);
    assert!(started[1]["payload"]["argv"].is_null());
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
fn a_call_that_opens_or_ends_is_sampled_without_waiting_for_the_quiet_interval() {
    let dir = tempfile::tempdir().unwrap();
    let proc_root = dir.path().join("proc");
    fake_proc(&proc_root, &[(10, 1, 500, "claude")]);
    let mut watcher = Watcher::new(
        Some(proc_root.clone()),
        "b1".into(),
        None,
        Default::default(),
    );
    let mut live_root = root("s", 10, 500, "b1");
    live_root.open_call = false;
    watcher.update_roots(&[live_root.clone()], now());
    watcher.sample(now(), Instant::now());
    for (open, pid) in [(true, 11), (false, 12)] {
        fake_proc(&proc_root, &[(10, 1, 500, "claude"), (pid, 10, 600, "cat")]);
        live_root.open_call = open;
        watcher.update_roots(&[live_root.clone()], now());
        let lines = watcher.sample(now(), Instant::now());
        assert!(
            events(&lines).contains(&("Started".into(), u64::from(pid))),
            "{lines:?}"
        );
    }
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

#[test]
fn shutdown_wakes_a_watcher_even_without_processes() {
    let watcher = Watcher::new(None, "test".into(), None, Default::default());
    let (wake, stop) = UnixStream::pair().unwrap();
    drop(wake);
    assert_eq!(
        watcher.wait(&stop, Duration::from_secs(5)),
        (true, BTreeSet::new())
    );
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
    let (wake, stop) = UnixStream::pair().unwrap();
    assert_eq!(
        w.wait(&stop, Duration::from_millis(20)),
        (false, BTreeSet::new())
    );
    child.kill().unwrap();
    let (stopping, ready) = w.wait(&stop, Duration::from_secs(5));
    child.wait().unwrap();
    assert!(!stopping);
    assert!(ready.contains("claude-code:child"));
    drop(wake);
    assert_eq!(w.wait(&stop, Duration::ZERO), (true, ready.clone()));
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
        clock.unacknowledged.clear();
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

#[test]
fn failed_clock_write_survives_a_fresh_snapshot() {
    let mut clock = LiveClock::default();
    clock.remember(&[("expired".to_owned(), 10)]);
    assert_eq!(clock.take_due(10), ["expired"]);
    // No acknowledgement from the writer, and the next snapshot has
    // already stopped reporting the expired session.
    clock.remember(&[]);
    assert_eq!(clock.take_due(12), ["expired"]);
}

fn reading(proc_root: &Path, pid: u32, rchar: u64, read_bytes: u64) {
    std::fs::write(
        proc_root.join(pid.to_string()).join("io"),
        format!(
            "rchar: {rchar}\nwchar: 2\nsyscr: 3\nsyscw: 4\nread_bytes: {read_bytes}\n\
             write_bytes: 6\ncancelled_write_bytes: 7\n"
        ),
    )
    .unwrap();
}

#[test]
fn a_reused_pid_is_another_process_and_its_reading_never_joins_the_first() {
    let dir = tempfile::tempdir().unwrap();
    let proc_root = dir.path().join("proc");
    fake_proc(&proc_root, &[(10, 1, 500, "claude"), (11, 10, 600, "cat")]);
    reading(&proc_root, 11, 100, 4096);
    let mut w = Watcher::new(
        Some(proc_root.clone()),
        "b1".into(),
        None,
        Default::default(),
    );
    w.update_roots(&[root("s", 10, 500, "b1")], now());
    let instant = Instant::now();
    let first = w.sample(now(), instant);
    assert_eq!(
        first[0]["payload"]["usage"],
        json!({"logical_read_bytes": 100, "logical_write_bytes": 2, "read_calls": 3,
               "write_calls": 4, "storage_read_bytes": 4096, "storage_write_bytes": 6,
               "cancelled_write_bytes": 7, "cpu_ms": 0})
    );
    fake_proc(&proc_root, &[(10, 1, 500, "claude"), (11, 10, 900, "cp")]);
    reading(&proc_root, 11, 5, 0);
    let later = jiff::Timestamp::from_second(now().as_second() + 1).unwrap();
    let next = w.sample(later, instant + Duration::from_secs(1));
    assert_eq!(
        events(&next),
        [("Started".into(), 11), ("Ended".into(), 11)]
    );
    assert_eq!(next[0]["payload"]["start"], 900);
    assert_eq!(next[0]["payload"]["usage"]["logical_read_bytes"], 5);
    // The end carries the last reading of the process that ended, and when.
    assert_eq!(next[1]["payload"]["start"], 600);
    assert_eq!(next[1]["payload"]["usage"]["logical_read_bytes"], 100);
    assert_eq!(
        next[1]["payload"]["usage"]["read_at_ms"],
        now().as_millisecond()
    );
    // Its counters asked for by the first identity are not the second's.
    let (gone, status) = usage::read(&proc_root, 11, 600);
    assert!(gone.unavailable.is_some() && status.is_none());
    assert_eq!(gone.counters.logical_read_bytes, None);
}

#[test]
fn a_process_that_became_another_program_is_written_with_its_new_arguments() {
    let dir = tempfile::tempdir().unwrap();
    let proc_root = dir.path().join("proc");
    fake_proc(&proc_root, &[(10, 1, 500, "claude"), (11, 10, 600, "bash")]);
    let mut w = Watcher::new(
        Some(proc_root.clone()),
        "b1".into(),
        None,
        Default::default(),
    );
    w.update_roots(&[root("s", 10, 500, "b1")], now());
    let instant = Instant::now();
    w.sample(now(), instant);
    fake_proc(
        &proc_root,
        &[(10, 1, 500, "claude"), (11, 10, 600, "cargo")],
    );
    let lines = w.sample(now(), instant + Duration::from_secs(1));
    assert_eq!(events(&lines), [("Started".into(), 11)]);
    assert_eq!(lines[0]["payload"]["argv"], json!(["cargo", "--flag"]));
    assert!(
        w.sample(now(), instant + Duration::from_secs(2)).is_empty(),
        "written once"
    );
}

#[test]
fn a_running_process_is_written_again_only_after_it_used_much_more() {
    let dir = tempfile::tempdir().unwrap();
    let proc_root = dir.path().join("proc");
    fake_proc(&proc_root, &[(10, 1, 500, "claude"), (11, 10, 600, "cat")]);
    let mut w = Watcher::new(
        Some(proc_root.clone()),
        "b1".into(),
        None,
        Default::default(),
    );
    reading(&proc_root, 10, 0, 0);
    reading(&proc_root, 11, 100 << 20, 0);
    w.update_roots(&[root("s", 10, 500, "b1")], now());
    let instant = Instant::now();
    w.sample(now(), instant);
    let mut at = |seconds: u64, rchar: u64| {
        reading(&proc_root, 11, rchar, 0);
        events(&w.sample(now(), instant + Duration::from_secs(seconds)))
    };
    assert_eq!(at(30, 200 << 20), [], "too soon");
    assert_eq!(at(60, 110 << 20), [], "a tenth more");
    assert_eq!(at(61, 125 << 20), [("Usage".into(), 11)]);
    assert_eq!(at(130, 126 << 20), []);
}

/// Real processes, read from the kernel.
#[cfg(target_os = "linux")]
mod kernel {
    use super::*;
    use std::process::{Child, Command, Stdio};

    struct Shell(Child, std::io::BufReader<std::process::ChildStdout>);

    impl Shell {
        /// A shell standing in for a harness, taking commands on its input.
        fn start() -> Self {
            let mut child = Command::new("sh")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .unwrap();
            let output = std::io::BufReader::new(child.stdout.take().unwrap());
            Self(child, output)
        }

        /// Runs `command` and gives the line it prints.
        fn run(&mut self, command: &str) -> String {
            use std::io::BufRead as _;
            writeln!(self.0.stdin.as_mut().unwrap(), "{command}").unwrap();
            let mut line = String::new();
            self.1.read_line(&mut line).unwrap();
            line.trim_end().to_owned()
        }

        fn identity(&self) -> ProcessIdentity {
            identity(self.0.id()).unwrap()
        }
    }

    impl Drop for Shell {
        fn drop(&mut self) {
            self.0.kill().ok();
            self.0.wait().ok();
        }
    }

    #[test]
    fn a_command_that_came_and_went_is_counted_in_the_process_that_waited_for_it() {
        const MOVED: u64 = 5 << 20;
        let mut shell = Shell::start();
        let harness = shell.identity();
        let before = read_usage(&harness);
        shell.run("dd if=/dev/zero of=/dev/null bs=1048576 count=5 2>/dev/null; echo done");
        let used = read_usage(&harness).counters.since(&before.counters);
        let (read, written) = (used.logical_read_bytes, used.logical_write_bytes);
        assert!(read.is_some_and(|n| n >= MOVED), "{used:?}");
        assert!(written.is_some_and(|n| n >= MOVED), "{used:?}");
        // Neither device is storage: only what loading `dd` took can show.
        assert!(used.storage_write_bytes.is_some_and(|n| n < MOVED));
    }

    #[test]
    fn a_background_command_is_followed_past_its_parent_and_left_running_with_the_harness_gone() {
        let mut shell = Shell::start();
        let harness = shell.identity();
        let boot = harness.boot.clone();
        let mut w = Watcher::new(Some("/proc".into()), boot, None, Default::default());
        w.update_roots(
            &[LiveRoot {
                session: "claude-code:s".into(),
                root: harness.clone(),
                open_call: true,
            }],
            now(),
        );
        // A second shell starts the command and waits to be told to leave.
        let pid: u32 = shell
            .run("(sleep 600 >/dev/null & echo $!; read go) <&0")
            .parse()
            .unwrap();
        // The shell prints the ID once it has forked; until the child runs
        // `sleep` it would be seen as a shell, and then as another program.
        while std::fs::read_to_string(format!("/proc/{pid}/comm")).unwrap() != "sleep\n" {
            std::thread::yield_now();
        }
        let instant = Instant::now();
        let of = |lines: Vec<Value>| -> Vec<Value> {
            lines
                .into_iter()
                .filter(|line| line["payload"]["pid"] == pid)
                .collect()
        };
        let found = of(w.sample(now(), instant));
        let kill = || {
            let pid = rustix::process::Pid::from_raw(i32::try_from(pid).unwrap()).unwrap();
            rustix::process::kill_process(pid, rustix::process::Signal::KILL).unwrap();
        };
        assert_eq!(events(&found), [("Started".into(), u64::from(pid))]);
        assert!(found[0]["payload"]["usage"]["logical_read_bytes"].is_u64());
        assert!(found[0]["payload"].get("environ").is_none());
        // The second shell leaves: the kernel gives the command another
        // parent, outside the harness.
        assert_eq!(shell.run("go\necho left"), "left");
        assert!(!descendants(Path::new("/proc"), harness.pid).contains_key(&pid));
        let after = of(w.sample(now(), instant + Duration::from_secs(1)));
        assert_eq!(events(&after), []);
        drop(shell);
        let left = of(w.exited(&BTreeSet::from(["claude-code:s".into()]), now()));
        kill();
        assert_eq!(events(&left), [("Unwatched".into(), u64::from(pid))]);
    }
}
