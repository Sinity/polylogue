use super::*;
use command_surface::{Answer, Outcome};

/// A rollback keeps later writes, including the only copy of a prompt.
/// Replaying its pack must neither send the queued action nor buy again.
#[test]
fn a_pack_restores_later_writes_once_without_repeating_their_effects() {
    let dir = tempfile::tempdir().unwrap();
    let first = crate::Fixture::under(&dir.path().join("first"));
    let second = crate::Fixture::under(&dir.path().join("second"));
    let project = dir.path().join("export/.claude/projects/-p");
    std::fs::create_dir_all(&project).unwrap();
    let transcript = project.join("moved.jsonl");
    std::fs::write(&transcript, line("u1", "moved", "the tide tables")).unwrap();
    let pack = dir.path().join("evidence.pack");
    let file = pack.to_str().unwrap();

    let daemon = start_daemon(&first);
    for args in [
        &["import", transcript.to_str().unwrap()][..],
        &["claude-code:moved", "note", "Ask the harbour office"],
        &["claude-code:moved", "tag", "tides"],
    ] {
        let out = cli(&first, args);
        assert_eq!(out.status.code(), Some(0), "{args:?}: {out:?}");
    }
    drop(daemon);
    std::fs::remove_file(transcript).unwrap();
    later_effects(first.archive(), "tides");
    let daemon = start_daemon(&first);
    let out = cli(&first, &["dev", "pack", file]);
    assert!(out.status.success(), "{out:?}");
    let again = cli(&first, &["dev", "pack", file]);
    assert_eq!(again.status.code(), Some(2), "{again:?}");
    drop(daemon);

    let daemon = start_daemon(&second);
    let damaged = dir.path().join("damaged.pack");
    let mut bytes = std::fs::read(&pack).unwrap();
    let middle = bytes.len() / 2;
    bytes[middle] ^= 1;
    std::fs::write(&damaged, bytes).unwrap();
    let out = cli(&second, &["import", damaged.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(2), "{out:?}");
    let import = |args: &[&str]| -> polylogue_engine::ImportReport {
        let out = cli(&second, &[&["--json", "import", file], args].concat());
        let answer: Answer<polylogue_engine::ImportReport> =
            serde_json::from_slice(&out.stdout).unwrap();
        match answer.outcome {
            Outcome::Ok(report) => report,
            Outcome::Degraded { value, .. } => value,
            other => panic!("{other:?}"),
        }
    };
    let checked = import(&["--dry-run"]);
    assert!(checked.imported.is_empty() && checked.packs[0].outcomes.is_empty());
    let (before, empty) = live_acts::delivery_feed(&second, None);
    assert!(empty.is_empty());
    let report = import(&[]);
    assert_eq!(report.imported, std::slice::from_ref(&pack));
    assert_eq!(report.packs[0].records, checked.packs[0].records);
    assert_eq!(report.packs[0].records["entry"], 1);
    // Two command lines with one write each, and two deliveries.
    assert_eq!(report.packs[0].records["request"], 6);
    assert_eq!(report.packs[0].records["provider_call"], 1);
    assert_eq!(report.packs[0].records["query_vector"], 1);
    assert_eq!(
        report.packs[0].outcomes.keys().collect::<Vec<_>>(),
        ["accepted"]
    );
    // Resume from this archive's own position, never a cursor from the
    // other side of a rollback with a different commit history.
    wait_caught_up(&second);
    let (position, deliveries) = live_acts::delivery_feed(&second, Some(&before));
    assert_eq!(deliveries.len(), 2);
    assert_ne!(deliveries[0], deliveries[1]);
    let repeated = import(&[]);
    assert_eq!(repeated.already_stored, [pack]);
    assert_eq!(
        repeated.packs[0].outcomes.keys().collect::<Vec<_>>(),
        ["repeated"]
    );
    drop(daemon);
    let daemon = start_daemon(&second);
    wait_caught_up(&second);
    let (_, new) = live_acts::delivery_feed(&second, Some(&position));
    assert!(new.is_empty(), "{new:?}");
    let out = cli(&second, &["claude-code:moved", "read"]);
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("the tide tables"), "{text}");
    let out = cli(&second, &["annotations", "read"]);
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("Ask the harbour office"), "{text}");
    assert!(text.contains("tides"), "{text}");
    let live = json(&cli(&second, &["status", "--verify", "--json"]));
    let live = &live["verification"]["recovery"];
    assert_eq!(live["complete"], true, "{live}");
    drop(daemon);
    // A rescue machine need not have the service's time zone, client
    // directory, daemon or index.
    let out = command(&second)
        .env("TZ", "UTC0")
        .env_remove("XDG_RUNTIME_DIR")
        .args([
            "dev",
            "verify",
            second.archive().to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let verified: polylogue_store::verify::Verification =
        serde_json::from_slice(&out.stdout).unwrap();
    let recovered = verified.recovery.unwrap();
    assert!(recovered.complete);
    assert_eq!(recovered.annotations, 2);
    assert_eq!(recovered.packs, 1);
    assert_eq!(recovered.purchases, 1);
    assert_eq!(recovered.query_vectors, 1);
    assert_eq!(recovered.deliveries, 2);
    assert_eq!(verified.counts.revisions, 1);
    let paths = polylogue_store::paths::HomePaths::of(second.archive());
    let db = polylogue_store::archive::open_read(&paths.authored_db()).unwrap();
    let counts: (i64, i64) = db.query_row(
        "SELECT count(*) FILTER (WHERE execution='historical'), (SELECT count(*) FROM delivery_event) FROM delivery",
        [], |row| Ok((row.get(0)?, row.get(1)?))).unwrap();
    assert_eq!(counts, (2, 1));
    let db = polylogue_store::archive::open_read(&paths.vectors_db()).unwrap();
    let paid: (i64, Vec<u8>) = db
        .query_row(
            "SELECT cost_nusd, vector FROM provider_call CROSS JOIN query_vector",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    assert_eq!(paid, (140, vec![0, 0, 128, 63, 0, 0, 0, 0]));
    drop(db);

    let db = polylogue_store::archive::open_write(&paths.authored_db(), 1).unwrap();
    assert!(
        db.execute("UPDATE line_step_receipt SET digest=zeroblob(32)", [])
            .unwrap()
            > 0
    );
    drop(db);
    // Every original blob is still readable. The pack cannot be called
    // complete once an outcome and its independent purchase are lost.
    for (path, table) in [
        (paths.authored_db(), "delivery_event"),
        (paths.vectors_db(), "provider_call"),
    ] {
        let db = polylogue_store::archive::open_write(&path, 1).unwrap();
        assert_eq!(db.execute(&format!("DELETE FROM {table}"), []).unwrap(), 1);
    }
    let out = cli(
        &second,
        &[
            "dev",
            "verify",
            second.archive().to_str().unwrap(),
            "--json",
        ],
    );
    assert_eq!(out.status.code(), Some(5), "{out:?}");
    let lost: polylogue_store::verify::Verification = serde_json::from_slice(&out.stdout).unwrap();
    assert!(!lost.recovery.unwrap().complete);
    assert!(
        lost.problems
            .iter()
            .any(|p| p.detail.contains("step receipt"))
    );
    assert!(lost.problems.iter().any(|p| p.detail.contains("delivery")));
    assert!(lost.problems.iter().any(|p| p.subject == "provider_call"));
}

/// Use the production writers with a synthetic provider response. The
/// sending archive is stopped, so no network endpoint or credential exists.
fn later_effects(root: &Path, term: &str) {
    use polylogue_model::user::{Delivery, UserWrite};
    use polylogue_store::vectors::{ProviderCall, Vectors};

    let (archive, _lock) = polylogue_store::Archive::open_or_create(root).unwrap();
    let writer = polylogue_store::Writer::start(&archive).unwrap();
    for complete in [false, true] {
        let body = Delivery {
            recipient_kind: "operator".into(),
            recipient_id: None,
            sender: polylogue_model::DeliverySender::Hook,
            event: polylogue_model::DeliveryEvent::Advice,
            cwd: None,
            text: format!("Later advice, delivered {complete}"),
            refs: vec![],
            left_out: vec![],
            read_position: None,
            channel: None,
            control: None,
            chat: None,
        };
        let request = polylogue_store::fixture::authored::operator_request(
            polylogue_store::user_writes::new_request_id(),
            if complete {
                UserWrite::Delivered(body)
            } else {
                UserWrite::Deliver(body)
            },
        );
        writer.sender().archive().user(request).unwrap();
    }
    let vectors = Vectors::writer(&archive, 256).unwrap();
    let receipt = ProviderCall {
        provider: "synthetic".into(),
        model: "model".into(),
        query: true,
        inputs: 1,
        tokens: 7,
        reported: true,
        free_allowance: 0,
        pico_usd_per_token: 20_000,
    };
    vectors
        .put_bought_query_vector(
            "synthetic/model/2/query/unit",
            term,
            &[1., 0.],
            Some(&receipt),
            &polylogue_model::WallClock::fixed(jiff::Timestamp::from_millisecond(6).unwrap()),
        )
        .unwrap();
}

/// Both writers were started from the same stopped archive, with no
/// declaration that either was a restore. Only the packs retain the sources.
#[test]
fn copies_that_kept_recording_can_exchange_their_later_writes() {
    fn copy(from: &Path, to: &Path) {
        std::fs::create_dir_all(to).unwrap();
        for entry in std::fs::read_dir(from).unwrap() {
            let entry = entry.unwrap();
            let target = to.join(entry.file_name());
            if entry.file_type().unwrap().is_dir() {
                copy(&entry.path(), &target);
            } else {
                std::fs::copy(entry.path(), target).unwrap();
            }
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let home = root.join("home");
    let env = |name: &str| crate::Fixture::new(&root.join(name), &home, &root.join("config"));
    let project = home.join(".claude/projects/-p");
    std::fs::create_dir_all(&project).unwrap();
    let shared = project.join("log.jsonl");
    let prefix = line("base", "log", "common start");
    std::fs::write(&shared, &prefix).unwrap();
    let base = env("base");
    let daemon = start_daemon(&base);
    wait_status(&base, |s| s["store"]["messages"].as_u64() == Some(1));
    drop(daemon);

    let left = env("left");
    let right = env("right");
    let output = |env: &crate::Fixture, args: &[&str]| {
        let out = cli(env, args);
        assert!(out.status.success(), "{args:?}: {out:?}");
        String::from_utf8(out.stdout).unwrap()
    };
    let branch = |env: &crate::Fixture, side: &str| {
        copy(
            &base.archive().join("archive"),
            &env.archive().join("archive"),
        );
        std::fs::write(
            &shared,
            format!(
                "{prefix}{}",
                line(&format!("{side}-log"), "log", &format!("continued {side}"))
            ),
        )
        .unwrap();
        std::fs::write(
            project.join("both.jsonl"),
            line(&format!("{side}-both"), "both", &format!("new {side}")),
        )
        .unwrap();
        std::fs::write(
            project.join("equal.jsonl"),
            line("equal", "equal", "same words"),
        )
        .unwrap();
        std::fs::write(
            project.join(format!("{side}.jsonl")),
            line(side, side, &format!("vanished {side}")),
        )
        .unwrap();
        let daemon = start_daemon(env);
        wait_status(env, |s| s["store"]["messages"].as_u64() == Some(5));
        output(
            env,
            &["claude-code:log", "note", &format!("note from {side}")],
        );
        drop(daemon);
        std::fs::remove_file(project.join(format!("{side}.jsonl"))).unwrap();
        later_effects(env.archive(), side);
        let pack = root.join(format!("{side}.pack"));
        let daemon = serving(command(env), &["--no-sources"]);
        wait_caught_up(env);
        output(env, &["dev", "pack", pack.to_str().unwrap()]);
        drop(daemon);
        pack
    };
    let a = branch(&left, "left");
    let b = branch(&right, "right");
    std::fs::remove_dir_all(&project).unwrap();
    let ab = env("ab");
    let ba = env("ba");
    for (receiver, packs) in [
        (&left, vec![&b]),
        (&right, vec![&a]),
        (&ab, vec![&a, &b]),
        (&ba, vec![&b, &a]),
    ] {
        let daemon = serving(command(receiver), &["--no-sources"]);
        wait_caught_up(receiver);
        for pack in &packs {
            for repeat in [false, true] {
                let report = json(&cli(
                    receiver,
                    &["--json", "import", pack.to_str().unwrap()],
                ));
                let imported = &report["packs"][0];
                assert!(
                    imported.is_object() && imported.get("conflicts").is_none(),
                    "{report}"
                );
                if repeat {
                    assert_eq!(report["already_stored"], serde_json::json!([pack]));
                }
            }
        }
        drop(daemon);
        std::fs::remove_dir_all(receiver.archive().join("index")).unwrap();
        let _daemon: Daemon = start_daemon(receiver);
        for (session, prompts) in [
            (
                "log",
                vec!["common start", "continued left", "continued right"],
            ),
            ("both", vec!["new left", "new right"]),
            ("left", vec!["vanished left"]),
            ("right", vec!["vanished right"]),
            ("equal", vec!["same words"]),
        ] {
            let page = read_page(json(&cli(
                receiver,
                &["--json", &format!("claude-code:{session}"), "read"],
            )));
            let text = read_text(&page.document.items);
            for prompt in prompts {
                assert_eq!(text.matches(prompt).count(), 1, "{session}: {text}");
            }
        }
        let notes = output(receiver, &["annotations", "read"]);
        for side in ["left", "right"] {
            assert_eq!(
                notes.matches(&format!("note from {side}")).count(),
                1,
                "{notes}"
            );
        }
        let verified = json(&cli(receiver, &["status", "--verify", "--json"]));
        let recovered = &verified["verification"]["recovery"];
        assert_eq!(recovered["complete"], true, "{verified}");
        assert_eq!(recovered["annotations"], 2);
        assert_eq!(recovered["purchases"], 2);
        assert_eq!(recovered["query_vectors"], 2);
        assert_eq!(recovered["deliveries"], 4);
    }
}

/// Has the kernel end `command`, and whatever it starts, at its first network
/// socket. Local sockets stay allowed.
#[allow(unsafe_code)]
fn without_network(mut command: Command) -> Command {
    use std::os::unix::process::CommandExt as _;
    let op = |code: u32, jt, jf, k| libc::sock_filter {
        code: code as u16,
        jt,
        jf,
        k,
    };
    let load = libc::BPF_LD | libc::BPF_W | libc::BPF_ABS;
    let equal = libc::BPF_JMP | libc::BPF_JEQ | libc::BPF_K;
    let answer = libc::BPF_RET | libc::BPF_K;
    // The number of the call, then its first argument: the address family.
    let filter = [
        op(load, 0, 0, 0),
        op(equal, 0, 3, libc::SYS_socket as u32),
        op(load, 0, 0, 16),
        op(equal, 2, 0, libc::AF_INET as u32),
        op(equal, 1, 0, libc::AF_INET6 as u32),
        op(answer, 0, 0, libc::SECCOMP_RET_ALLOW),
        op(answer, 0, 0, libc::SECCOMP_RET_KILL_PROCESS),
    ];
    // SAFETY: between fork and exec only prctl is called, which allocates
    // nothing. The program points at `filter`, which the closure owns.
    unsafe {
        command.pre_exec(move || {
            let program = libc::sock_fprog {
                len: filter.len() as u16,
                filter: filter.as_ptr().cast_mut(),
            };
            if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0
                || libc::prctl(
                    libc::PR_SET_SECCOMP,
                    libc::SECCOMP_MODE_FILTER,
                    &raw const program,
                ) != 0
            {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    command
}

#[test]
fn a_network_socket_ends_a_program_without_network() {
    use std::os::unix::process::ExitStatusExt as _;
    let run = |family: &str| {
        let script = format!("import socket; socket.socket(socket.{family}).close()");
        let mut python = Command::new("python3");
        python.args(["-I", "-c", &script]);
        without_network(python).status().unwrap()
    };
    assert!(run("AF_UNIX").success());
    for family in ["AF_INET", "AF_INET6"] {
        assert_eq!(run(family).signal(), Some(libc::SIGSYS), "{family}");
    }
}

/// Into an empty home without a network: the later pack first, then both,
/// twice, with the archive they came from gone, a session of this home
/// growing all the time, and the service killed before and in the middle of
/// what it admits. Everything is there once, and nothing is sent or bought.
#[test]
fn an_archive_comes_back_into_an_empty_home_that_captures_without_a_network() {
    use polylogue_store::verify::{ProblemKind, Verification};
    use std::sync::atomic::{AtomicBool, Ordering};
    // More than one commit of entries, so that a kill can fall between two.
    const SESSIONS: usize = 1_100;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let old = crate::Fixture::under(&root.join("old"));
    let project = root.join("old/home/.claude/projects/-p");
    std::fs::create_dir_all(&project).unwrap();
    let session = |n: usize| {
        let id = format!("old-{n}");
        std::fs::write(
            project.join(format!("{id}.jsonl")),
            line(&id, &id, &format!("restored words {n}")),
        )
        .unwrap();
    };
    let ran = |env: &crate::Fixture, args: &[&str]| {
        let out = cli(env, args);
        assert!(out.status.success(), "{args:?}: {out:?}");
    };
    (0..SESSIONS).for_each(session);
    use base64::Engine as _;
    let image = b"synthetic picture of the harbour";
    let encoded = base64::engine::general_purpose::STANDARD.encode(image);
    let shown = serde_json::json!({
        "type": "user", "uuid": "image", "sessionId": "old-image",
        "timestamp": "2026-03-01T10:00:00Z",
        "message": {"role": "user", "content": [{"type": "image", "source":
            {"type": "base64", "media_type": "image/png", "data": encoded}}]}
    });
    std::fs::write(project.join("old-image.jsonl"), format!("{shown}\n")).unwrap();
    const OLD: usize = SESSIONS + 1;
    let daemon = start_daemon(&old);
    wait_status(&old, |s| s["store"]["messages"] == OLD);
    let [base, later] = ["base.pack", "later.pack"].map(|name| root.join(name));
    let [first, second] = [&base, &later].map(|path| path.to_str().unwrap());
    ran(&old, &["dev", "pack", first]);
    session(SESSIONS);
    wait_status(&old, |s| s["store"]["messages"] == OLD + 1);
    ran(
        &old,
        &["claude-code:old-0", "note", "written before the loss"],
    );
    drop(daemon);
    // An accepted and a completed delivery, and a vector that was paid for.
    later_effects(old.archive(), "harbour");
    let daemon = start_daemon(&old);
    ran(&old, &["dev", "pack", second, "--since", first]);
    drop(daemon);
    let revisions = |home: &Path| -> std::collections::BTreeSet<(String, i64, i64)> {
        let paths = polylogue_store::paths::HomePaths::of(home);
        let db = polylogue_store::archive::open_read(&paths.inputs_db()).unwrap();
        db.prepare("SELECT input, number, length FROM revision")
            .unwrap()
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap()
    };
    let known = revisions(old.archive());
    std::fs::remove_dir_all(root.join("old")).unwrap();

    let new = crate::Fixture::under(&root.join("new"));
    let project = root.join("new/home/.claude/projects/-p");
    std::fs::create_dir_all(&project).unwrap();
    let mut tail = std::fs::File::create(project.join("tail.jsonl")).unwrap();
    let paths = polylogue_store::paths::HomePaths::of(new.archive());
    let offline = || {
        let mut command = without_network(command(&new));
        command.env("POLYLOGUE_LISTEN", "off");
        command
    };
    let stop = AtomicBool::new(false);
    let verify = || -> Verification {
        let home = new.archive().to_str().unwrap();
        let out = cli(&new, &["dev", "verify", home, "--json"]);
        serde_json::from_slice(&out.stdout).unwrap_or_else(|e| panic!("{e}: {out:?}"))
    };
    let written = std::thread::scope(|threads| {
        let writer = threads.spawn(|| {
            let mut written = 0;
            while !stop.load(Ordering::Relaxed) {
                let text = format!("live words {written}");
                tail.write_all(line(&format!("t{written}"), "tail", &text).as_bytes())
                    .unwrap();
                written += 1;
                std::thread::sleep(Duration::from_millis(10));
            }
            written
        });
        // Ends the writer also when an assertion below fails.
        struct Stop<'a>(&'a AtomicBool);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Relaxed);
            }
        }
        let stopping = Stop(&stop);
        let mut daemon = serving(offline(), &[]);
        let early = cli(&new, &["import", second]);
        assert_eq!(early.status.code(), Some(4), "{early:?}");
        let said = format!("{early:?}");
        assert!(said.contains("import that one first"), "{said}");

        for in_the_middle in [false, true] {
            let mut client = command(&new)
                .args(["import", first])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .unwrap();
            if in_the_middle {
                let db = polylogue_store::archive::open_read(&paths.inputs_db()).unwrap();
                let until = Instant::now() + READY_DEADLINE;
                while db
                    .query_row("SELECT count(*) FROM pack", [], |row| row.get::<_, i64>(0))
                    .unwrap()
                    == 0
                {
                    assert!(Instant::now() < until, "no record of the pack was admitted");
                    std::thread::yield_now();
                }
            } else {
                std::thread::sleep(Duration::from_millis(20));
            }
            daemon.signal(libc::SIGKILL).unwrap();
            daemon.wait().unwrap();
            client.wait().unwrap();
            // What is there is true, and what is missing is named.
            let partial = verify();
            let of_pack = [ProblemKind::Incomplete];
            assert!(
                partial.problems.iter().all(|p| of_pack.contains(&p.kind)),
                "{:?}",
                partial.problems
            );
            assert_eq!(
                partial.recovery.unwrap().complete,
                partial.problems.is_empty()
            );
            if in_the_middle {
                assert!(
                    partial
                        .problems
                        .iter()
                        .any(|p| p.detail == "pack import did not finish"),
                    "{:?}",
                    partial.problems
                );
            }
            daemon = serving(offline(), &[]);
        }
        for pack in [first, second, second, first] {
            let out = cli(&new, &["import", pack]);
            // 5: stored, and not all of it is indexed yet.
            assert!(matches!(out.status.code(), Some(0 | 5)), "{out:?}");
            let said = String::from_utf8_lossy(&out.stdout).into_owned();
            assert!(!said.contains("conflict"), "{said}");
        }
        drop(stopping);
        let written: usize = writer.join().unwrap();
        wait_status(&new, |s| s["store"]["messages"] == OLD + 1 + written);
        let read = |session: &str| {
            let out = cli(&new, &["--json", &format!("claude-code:{session}"), "read"]);
            read_text(&read_page(json(&out)).document.items)
        };
        for n in [0, SESSIONS / 2, SESSIONS] {
            let text = read(&format!("old-{n}"));
            let words = format!("restored words {n}");
            assert_eq!(text.matches(&words).count(), 1, "{text}");
        }
        let notes = cli(&new, &["annotations", "read"]);
        let notes = String::from_utf8_lossy(&notes.stdout).into_owned();
        assert_eq!(notes.matches("written before the loss").count(), 1);
        let out = cli(&new, &["--json", "claude-code:old-image", "read"]);
        let items = read_page(json(&out)).document.items;
        let open = items
            .iter()
            .find_map(|item| match &item.kind {
                polylogue_model::read::ItemKind::Attachment { open, .. } => open.as_deref(),
                _ => None,
            })
            .expect("the picture can be opened");
        let answer = follow(&new, open);
        let page = attachment_page(answer.value().unwrap());
        assert_eq!(page["content_base64"], encoded);
        // The whole archive, with the bodies its messages show.
        let live = json(&cli(&new, &["status", "--verify", "--json"]));
        assert_eq!(live["verification"]["recovery"]["complete"], true, "{live}");
        drop(daemon);
        written
    });
    assert!(written > 0);
    let restored = revisions(new.archive());
    assert!(restored.is_superset(&known));
    let whole = verify();
    assert!(whole.problems.is_empty(), "{:?}", whole.problems);
    let recovered = whole.recovery.unwrap();
    assert!(recovered.complete);
    assert_eq!(recovered.packs, 2);
    assert_eq!(recovered.purchases, 1);
    assert_eq!(recovered.query_vectors, 1);
    assert_eq!(recovered.deliveries, 2);
    let db = polylogue_store::archive::open_read(&paths.authored_db()).unwrap();
    let sent: (i64, i64) = db
        .query_row(
            "SELECT count(*) FILTER (WHERE execution <> 'historical'),
                 (SELECT count(*) FROM delivery_event) FROM delivery",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    assert_eq!(
        sent,
        (0, 1),
        "both are history, with the one outcome they had"
    );
    // Nothing of the old archive was entered as this home's own.
    let db = polylogue_store::archive::open_read(&paths.inputs_db()).unwrap();
    let foreign: i64 = db
        .query_row(
            "SELECT count(*) FROM revision WHERE recorder = 1 AND input IN
                 (SELECT input FROM revision WHERE recorder <> 1)",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(foreign, 0);
}

#[test]
fn an_offline_restore_uses_ordinary_backups_before_the_selective_pack() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let old = crate::Fixture::under(&root.join("old"));
    let ordinary = crate::Fixture::under(&root.join("ordinary"));
    let recovered = crate::Fixture::under(&root.join("recovered"));
    let offline = |env: &crate::Fixture| {
        let mut cmd = without_network(command(env));
        cmd.env("POLYLOGUE_LISTEN", "off");
        serving(cmd, &["--no-sources"])
    };
    let run = |env: &crate::Fixture, args: &[&str]| {
        let output = cli(env, args);
        assert!(output.status.success(), "{args:?}: {output:?}");
        String::from_utf8(output.stdout).unwrap()
    };
    let project = root.join("source/.claude/projects/-p");
    std::fs::create_dir_all(&project).unwrap();
    let common = project.join("ordinary.jsonl");
    let unique = project.join("vanished.jsonl");
    std::fs::write(&common, line("m1", "ordinary", "from ordinary backup")).unwrap();
    std::fs::write(&unique, line("m2", "vanished", "only the pack knows")).unwrap();
    let file = root.join("unique.pack");
    let pack = file.to_str().unwrap();
    let old_daemon = offline(&old);
    run(
        &old,
        &["import", common.to_str().unwrap(), unique.to_str().unwrap()],
    );
    run(&old, &["claude-code:vanished", "note", "a retained note"]);
    std::fs::remove_file(unique).unwrap();
    let backup = offline(&ordinary);
    run(&ordinary, &["import", common.to_str().unwrap()]);
    drop(backup);
    let output = run(
        &old,
        &[
            "--json",
            "dev",
            "pack",
            pack,
            "--external-from",
            ordinary.archive().to_str().unwrap(),
        ],
    );
    let report: serde_json::Value = serde_json::from_str(&output).unwrap();
    assert_eq!(report["value"]["records"]["external"], 1, "{report}");
    assert_eq!(report["value"]["records"]["blob"], 1, "{report}");
    let live_manifest = root.join("live.tsv");
    run(
        &old,
        &[
            "status",
            "--verify",
            "--manifest",
            live_manifest.to_str().unwrap(),
        ],
    );
    let portable = root.join("stopped.pack");
    let pack = portable.to_str().unwrap();
    let export = |source: &Path| {
        cli(
            &old,
            &[
                "dev",
                "pack-stopped",
                source.to_str().unwrap(),
                pack,
                "--external-from",
                ordinary.archive().to_str().unwrap(),
                "--json",
            ],
        )
    };
    let busy = export(old.archive());
    assert!(!busy.status.success() && !portable.exists(), "{busy:?}");
    drop(old_daemon);
    // A physical backup contains only archive/. No index, scratch or
    // service files survive, and no daemon can be contacted.
    let stopped = root.join("snapshot");
    std::fs::create_dir(&stopped).unwrap();
    std::fs::rename(old.archive().join("archive"), stopped.join("archive")).unwrap();
    std::fs::remove_dir_all(old.archive()).unwrap();
    let durable = || {
        [
            "archive.json",
            "inputs.db",
            "queries.db",
            "authored.db",
            "vectors.db",
        ]
        .map(|file| std::fs::read(stopped.join("archive").join(file)).unwrap())
    };
    let before = durable();
    let alias = root.join("alias");
    std::os::unix::fs::symlink(stopped.join("archive"), &alias).unwrap();
    let forbidden = alias.join("inside.pack");
    let refused = cli(
        &old,
        &[
            "dev",
            "pack-stopped",
            stopped.to_str().unwrap(),
            forbidden.to_str().unwrap(),
        ],
    );
    assert!(!refused.status.success() && !forbidden.exists());
    let manifest = root.join("stopped.tsv");
    let check = [
        "dev",
        "verify",
        stopped.to_str().unwrap(),
        "--manifest",
        manifest.to_str().unwrap(),
        "--json",
    ];
    run(&old, &check);
    assert!(!cli(&old, &check).status.success());
    assert_eq!(
        std::fs::read(manifest).unwrap(),
        std::fs::read(live_manifest).unwrap()
    );
    let output = export(&stopped);
    assert!(output.status.success(), "{output:?}");
    let written: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(written["records"], report["value"]["records"]);
    assert!(!export(&stopped).status.success());
    assert!(before == durable());
    assert!(!stopped.join("scratch").exists() && !stopped.join("index").exists());
    std::fs::remove_dir_all(&stopped).unwrap();
    std::fs::remove_file(file).unwrap();
    std::fs::remove_dir_all(ordinary.archive()).unwrap();

    let daemon = offline(&recovered);
    let absent = cli(&recovered, &["import", pack]);
    assert!(!absent.status.success(), "{absent:?}");
    run(&recovered, &["import", common.to_str().unwrap()]);
    std::fs::remove_file(common).unwrap();
    for _ in 0..2 {
        let report = json(&cli(&recovered, &["--json", "import", pack]));
        assert!(report["packs"][0].is_object(), "{report}");
        assert!(report["packs"][0].get("conflicts").is_none(), "{report}");
        wait_caught_up(&recovered);
    }
    drop(daemon);
    let checked = polylogue_store::verify::restored(recovered.archive(), None).unwrap();
    assert!(checked.problems.is_empty(), "{:?}", checked.problems);
    let _daemon: Daemon = offline(&recovered);
    wait_caught_up(&recovered);
    for (session, message) in [("ordinary", "m1"), ("vanished", "m2")] {
        let text = run(&recovered, &[&format!("claude-code:{session}"), "read"]);
        assert_eq!(
            text.matches(&format!("message:claude-code:{message}"))
                .count(),
            1,
            "{text}"
        );
    }
    assert_eq!(
        run(&recovered, &["annotations", "read"])
            .matches("a retained note")
            .count(),
        1
    );
}
