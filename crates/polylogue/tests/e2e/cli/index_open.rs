use super::*;

#[test]
fn the_daemon_reopens_the_archive_after_sigterm_and_sigkill() {
    use rustix::process::{Pid, Signal, kill_process};
    use serde_json::json;
    use std::os::unix::process::ExitStatusExt;

    for signal in [Signal::TERM, Signal::KILL] {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join("home");
        let project = home.join(".claude/projects/-restart");
        std::fs::create_dir_all(&project).unwrap();
        let first_file = project.join("first.jsonl");
        std::fs::write(&first_file, line("u1", "first", "Plan the garden.")).unwrap();
        let env = crate::Fixture::new(
            &dir.path().join("archive"),
            &home,
            &dir.path().join("config"),
        );

        for (messages, expected_rows) in [
            (1, json!([{"id": "claude-code:first"}])),
            (
                2,
                json!([{"id": "claude-code:first"}, {"id": "claude-code:second"}]),
            ),
        ] {
            let mut daemon = start_daemon(&env);
            wait_status(&env, |status| status["store"]["messages"] == messages);

            let rows = query_rows(&env, &["--json", "sessions | sort by id", "--fields", "id"]);
            assert_eq!(rows["rows"], expected_rows, "{signal:?}: {rows}");

            let out = cli(&env, &["--json", "session:claude-code:first", "read"]);
            assert!(out.status.success(), "{signal:?}: {out:?}");
            let page = read_page(json(&out));
            assert!(page.document.footer.next.is_none(), "{signal:?}: {page:?}");
            assert_eq!(
                stored_text::texts(&page),
                ["Plan the garden."],
                "{signal:?}"
            );

            if messages == 1 {
                let pid = Pid::from_raw(daemon.0.id().try_into().unwrap()).unwrap();
                kill_process(pid, signal).unwrap();
                let exit = daemon.0.wait().unwrap();
                if signal == Signal::TERM {
                    assert!(exit.success(), "{exit}");
                } else {
                    assert_eq!(exit.signal(), Some(libc::SIGKILL), "{exit}");
                }
                // The reopened daemon must read the first session from the archive.
                std::fs::remove_file(&first_file).unwrap();
                std::fs::write(
                    project.join("second.jsonl"),
                    line("u2", "second", "Plant the rosemary."),
                )
                .unwrap();
            }
        }
    }
}

/// An index file this layout did not make (another format id, or a
/// `user_version` this layout never sets) is replaced by an empty one. A
/// table no group declares is not a reason: the groups' identities in meta
/// decide (`schema::groups::check_groups`), and the next group recompute drops it.
#[test]
fn the_daemon_starts_an_empty_index_over_one_from_another_schema_and_serves() {
    for change in ["PRAGMA user_version=999", "PRAGMA application_id=0"] {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("archive");
        let home = dir.path().join("home");
        std::fs::create_dir_all(&home).unwrap();
        // The open installs an empty index when there is none.
        let (archive, lock) = polylogue_store::Archive::open_or_create(&root).unwrap();
        let conn = rusqlite::Connection::open(archive.index_db()).unwrap();
        conn.execute("INSERT INTO meta VALUES ('kept-marker','present')", [])
            .unwrap();
        conn.execute_batch(change).unwrap();
        drop(conn);
        drop(lock);
        let env = crate::Fixture::new(&root, &home, &dir.path().join("config"));
        let _daemon: crate::cli::Daemon = start_daemon(&env);
        // The empty home fills at once, and the record of why the index
        // started empty goes when the fill ends (docs/operations.md, What
        // it shows); the log keeps why.
        wait_status(&env, |s| {
            s["index"]["installed"]["state"] == "current" && s["store"]["index_start"].is_null()
        });
        let logged = json(&cli(&env, &["--json", "status", "--log"]));
        let started: Vec<&str> = logged["recent_log"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|record| record["text"].as_str())
            .filter(|text| text.starts_with("index: starting an empty index"))
            .collect();
        assert_eq!(
            started,
            ["index: starting an empty index: its base or parse tables changed in this version"],
            "{change}"
        );
        let conn = rusqlite::Connection::open(archive.index_db()).unwrap();
        let marker: Option<String> = conn
            .query_row("SELECT value FROM meta WHERE key='kept-marker'", [], |r| {
                r.get(0)
            })
            .ok();
        assert_eq!(marker, None, "{change}");
    }
}

/// Changes `inputs.db` of a fresh archive with `change`, starts the daemon
/// over it and returns its standard error once it has refused: exit 78,
/// no socket, the file unchanged.
fn daemon_refusal_of_inputs(change: impl FnOnce(&rusqlite::Connection)) -> String {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    std::fs::create_dir_all(&home).unwrap();
    let (archive, lock) =
        polylogue_store::Archive::open_or_create(&dir.path().join("archive")).unwrap();
    drop(lock);
    let inputs = archive.paths.inputs_db();
    let conn = rusqlite::Connection::open(&inputs).unwrap();
    change(&conn);
    conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(()))
        .unwrap();
    drop(conn);
    let before = std::fs::read(&inputs).unwrap();
    let mut command = crate::command(dir.path());
    command
        .arg("daemon")
        .env("XDG_CONFIG_HOME", dir.path().join("config"))
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    let mut daemon = Daemon(polylogue_sandbox::spawn_daemon(&mut command).unwrap());
    let mut stderr = String::new();
    daemon
        .0
        .stderr
        .take()
        .unwrap()
        .read_to_string(&mut stderr)
        .unwrap();
    assert_eq!(daemon.0.wait().unwrap().code(), Some(78), "{stderr}");
    assert!(!stderr.contains("serving"), "{stderr}");
    let socket = crate::Fixture::new(
        &dir.path().join("archive"),
        &home,
        &dir.path().join("config"),
    )
    .socket();
    assert!(!socket.exists());
    assert_eq!(std::fs::read(&inputs).unwrap(), before);
    stderr
}

#[test]
fn the_daemon_refuses_an_archive_in_another_format_and_leaves_it_unchanged() {
    let stderr =
        daemon_refusal_of_inputs(|conn| conn.execute_batch("DROP TABLE revision").unwrap());
    assert!(
        stderr
            .contains("inputs.db has a schema this Polylogue build cannot reach by adding tables"),
        "{stderr}"
    );
}

/// An archive a newer build has written is refused, not converted, and
/// the refusal says to run a build at least as new.
#[test]
fn the_daemon_refuses_an_archive_from_a_newer_build_and_leaves_it_unchanged() {
    let mut current = 0;
    let stderr = daemon_refusal_of_inputs(|conn| {
        current = conn
            .query_row("PRAGMA user_version", [], |r| r.get::<_, u32>(0))
            .unwrap();
        conn.pragma_update(None, "user_version", current + 1)
            .unwrap();
    });
    let newer = current + 1;
    assert!(
        stderr.contains(&format!(
            "inputs.db is at version {newer}, newer than this Polylogue build's {current}; run a build at least as new"
        )),
        "{stderr}"
    );
}
