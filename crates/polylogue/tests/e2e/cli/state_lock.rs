//! The state directory's lock between daemons of different archives
//! (docs/installing.md, several archives on one machine).
use super::{serving, start_daemon};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Two archives in one sandbox: one home, one configuration, one state
/// directory.
fn two_archives(dir: &Path) -> (crate::Fixture, crate::Fixture) {
    let (home, config) = (dir.join("home"), dir.join("config"));
    (
        crate::Fixture::new(&dir.join("live"), &home, &config),
        crate::Fixture::new(&dir.join("scratch"), &home, &config),
    )
}

fn state(fixture: &crate::Fixture) -> PathBuf {
    fixture.sandbox().root().join("state")
}

fn holder(state_home: &Path) -> String {
    std::fs::read_to_string(state_home.join("polylogue/daemon.lock"))
        .unwrap()
        .lines()
        .nth(1)
        .unwrap()
        .to_owned()
}

/// Every spool line file under `root`.
fn spool_files(root: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(dir) = pending.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                pending.push(path);
            } else if path.extension().is_some_and(|e| e == "ndjson") {
                found.push(path);
            }
        }
    }
    found
}

#[test]
fn another_archives_daemon_is_refused_the_held_state_directory_and_starts_with_its_own_state_home()
{
    let dir = tempfile::tempdir().unwrap();
    let (live, scratch) = two_archives(dir.path());
    let _live = start_daemon(&live);
    assert_eq!(holder(&state(&live)), live.archive().display().to_string());

    let refused = scratch.command().arg("daemon").output().unwrap();
    assert_eq!(refused.status.code(), Some(1), "{refused:?}");
    let message = format!(
        "{}: the daemon of {} reads its sources from this state directory; start this daemon with --state-home set to a directory of its own, or with --no-sources",
        state(&live).join("polylogue").display(),
        live.archive().display()
    );
    assert!(
        String::from_utf8_lossy(&refused.stderr).contains(&message),
        "{refused:?}"
    );
    assert!(
        !scratch.archive().exists(),
        "the refused start opened its archive"
    );

    let own = dir.path().join("scratch-state");
    let mut command = scratch.command();
    command.arg("--state-home").arg(&own);
    let _scratch = serving(command, &[]);
    assert_eq!(holder(&own), scratch.archive().display().to_string());
    assert_eq!(holder(&state(&live)), live.archive().display().to_string());
}

#[test]
fn a_killed_holder_leaves_the_state_directory_free() {
    let dir = tempfile::tempdir().unwrap();
    let (live, scratch) = two_archives(dir.path());
    let mut killed = start_daemon(&live);
    killed.0.kill().unwrap();
    killed.0.wait().unwrap();
    // The lock file stays, naming the dead holder; its lock went with it.
    assert_eq!(holder(&state(&live)), live.archive().display().to_string());
    let _scratch = serving(scratch.command(), &[]);
    assert_eq!(
        holder(&state(&live)),
        scratch.archive().display().to_string()
    );
}

#[test]
fn a_daemon_without_sources_takes_no_lock_and_writes_nothing_into_the_spool() {
    let dir = tempfile::tempdir().unwrap();
    let (live, scratch) = two_archives(dir.path());
    // A harness registry entry the live event writers record when they run.
    let sessions = live.sandbox().home().join(".claude/sessions");
    std::fs::create_dir_all(&sessions).unwrap();
    std::fs::write(
        sessions.join(format!("{}.json", std::process::id())),
        serde_json::json!({
            "pid": std::process::id(),
            "sessionId": "3f8e2c1a-7b4d-4c9e-9a1f-5d6e7f8a9b0c",
            "status": "busy",
        })
        .to_string(),
    )
    .unwrap();

    let _scratch = serving(scratch.command(), &["--no-sources"]);
    // The writers sample every second; three seconds see several passes.
    let until = Instant::now() + Duration::from_secs(3);
    while Instant::now() < until {
        assert_eq!(spool_files(&state(&live)), Vec::<PathBuf>::new());
        std::thread::sleep(Duration::from_millis(100));
    }
    assert!(!state(&live).join("polylogue/daemon.lock").exists());

    // The directory is free for a daemon that reads sources, whose writers
    // record the same entry.
    let _live = start_daemon(&live);
    assert_eq!(holder(&state(&live)), live.archive().display().to_string());
    let until = Instant::now() + Duration::from_secs(30);
    while spool_files(&state(&live)).is_empty() {
        assert!(
            Instant::now() < until,
            "the reading daemon recorded nothing"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}
