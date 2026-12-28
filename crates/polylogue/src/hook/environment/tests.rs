use super::*;
use std::process::Command;
use std::time::Duration;

#[test]
fn terminal_identity_needs_adapter_process_and_window() {
    let dir = tempfile::tempdir().unwrap();
    let environment = Environment {
        host: "synthetic-host".into(),
        boot: Some("synthetic-boot".into()),
        kitty_pid: Some(std::process::id()),
        kitty_window: Some("42".into()),
    };
    let captured = snapshot(
        Some(HookRole::TurnEnd),
        &json!({"cwd":"/synthetic"}),
        &environment,
        &paths(dir.path()),
        Instant::now() + Duration::from_secs(10),
    );
    assert_eq!(captured["terminal_identity"]["host"], "synthetic-host");
    assert_eq!(captured["terminal_identity"]["adapter"], "kitty");
    assert_eq!(
        captured["terminal_identity"]["process_id"],
        std::process::id()
    );
    assert_eq!(captured["terminal_identity"]["window_id"], "42");
    assert_eq!(captured["terminal_identity"]["boot_id"], "synthetic-boot");
    let incomplete = |host: &str, process: Option<u32>, window: Option<&str>| Environment {
        host: host.into(),
        boot: Some("synthetic-boot".into()),
        kitty_pid: process,
        kitty_window: window.map(str::to_owned),
    };
    for missing in [
        incomplete("synthetic-host", None, Some("42")),
        incomplete("synthetic-host", Some(std::process::id()), None),
        incomplete("", Some(std::process::id()), Some("42")),
    ] {
        assert!(
            snapshot(
                Some(HookRole::TurnEnd),
                &json!({}),
                &missing,
                &paths(dir.path()),
                Instant::now() + Duration::from_secs(10)
            )
            .get("terminal_identity")
            .is_none()
        );
    }
}

#[test]
fn git_snapshot_records_common_directory_roots_and_head_from_git() {
    let dir = tempfile::tempdir().unwrap();
    let git = |args: &[&str]| {
        let output = Command::new("git")
            .arg("-C")
            .arg(dir.path())
            .args(args)
            .env("GIT_AUTHOR_DATE", "2026-01-01T00:00:00+00:00")
            .env("GIT_COMMITTER_DATE", "2026-01-01T00:00:00+00:00")
            .output()
            .unwrap();
        assert!(output.status.success(), "fixture command failed");
        String::from_utf8(output.stdout)
            .unwrap()
            .trim_end_matches('\n')
            .to_owned()
    };
    git(&["init", "--initial-branch=topic"]);
    git(&[
        "-c",
        "user.name=Synthetic",
        "-c",
        "user.email=synthetic@example.test",
        "commit",
        "--allow-empty",
        "-m",
        "root",
    ]);
    git(&[
        "remote",
        "add",
        "origin",
        "https://example.test/synthetic.git",
    ]);
    let head = git(&["rev-parse", "HEAD"]);
    let common = git(&["rev-parse", "--path-format=absolute", "--git-common-dir"]);
    let (identity, repository, unavailable) = git_identity(
        dir.path(),
        &paths(dir.path()),
        Instant::now() + Duration::from_secs(10),
    )
    .unwrap();
    assert!(unavailable.is_empty());
    assert_eq!(identity["common_dir"], common);
    assert_eq!(identity["root_commits"], json!([head]));
    assert_eq!(identity["head"], head);
    assert_eq!(identity["branch"], "topic");
    assert_eq!(
        repository.as_deref(),
        Some("https://example.test/synthetic.git")
    );
}

/// A remote Git refuses to print is recorded as unavailable with Git's
/// reason, not as a repository without an origin.
#[test]
fn a_refused_remote_is_unavailable_rather_than_absent() {
    let dir = tempfile::tempdir().unwrap();
    let git = |args: &[&str]| {
        let output = Command::new("git")
            .arg("-C")
            .arg(dir.path())
            .args(args)
            .output()
            .unwrap();
        assert!(output.status.success(), "fixture command failed");
    };
    git(&["init", "--initial-branch=topic"]);
    git(&[
        "-c",
        "user.name=Synthetic",
        "-c",
        "user.email=synthetic@example.test",
        "commit",
        "--allow-empty",
        "-m",
        "root",
    ]);
    git(&["remote", "add", "origin", "https://u:p@example.test/r.git"]);
    git(&["config", "transfer.credentialsInUrl", "die"]);
    let (identity, repository, unavailable) = git_identity(
        dir.path(),
        &paths(dir.path()),
        Instant::now() + Duration::from_secs(10),
    )
    .unwrap();
    assert_eq!(identity["root_commits"].as_array().unwrap().len(), 1);
    assert_eq!(repository, None);
    assert_eq!(unavailable.len(), 1, "{unavailable:?}");
    assert!(
        unavailable[0].starts_with("repository: remote unavailable: git failed"),
        "{unavailable:?}"
    );
    assert!(!unavailable[0].contains(":p@"), "{unavailable:?}");
}

#[test]
fn the_session_start_snapshot_never_stores_remote_credentials() {
    let dir = tempfile::tempdir().unwrap();
    let git = |args: &[&str]| {
        let output = Command::new("git")
            .arg("-C")
            .arg(dir.path())
            .args(args)
            .output()
            .unwrap();
        assert!(output.status.success(), "fixture command failed");
    };
    git(&["init", "--initial-branch=topic"]);
    git(&[
        "-c",
        "user.name=Synthetic",
        "-c",
        "user.email=synthetic@example.test",
        "commit",
        "--allow-empty",
        "-m",
        "root",
    ]);
    git(&[
        "remote",
        "add",
        "origin",
        "https://user:secret@example.test/synthetic.git",
    ]);
    let captured = snapshot(
        Some(HookRole::SessionStart),
        &json!({"cwd":dir.path()}),
        &Environment {
            host: "synthetic".into(),
            boot: None,
            kitty_pid: None,
            kitty_window: None,
        },
        &paths(dir.path()),
        Instant::now() + Duration::from_secs(10),
    );
    assert_eq!(captured["repository"], "https://example.test/synthetic.git");
    assert!(!captured.to_string().contains("secret"), "{captured}");
}

#[test]
fn an_elapsed_budget_starts_no_git_probe() {
    let dir = tempfile::tempdir().unwrap();
    assert_eq!(
        git_identity(dir.path(), &paths(dir.path()), Instant::now()).unwrap_err(),
        "git identity: git did not answer before the deadline"
    );
}

#[test]
fn a_directory_outside_any_repository_leaves_git_identity_unknown() {
    let dir = tempfile::tempdir().unwrap();
    let captured = snapshot(
        Some(HookRole::SessionStart),
        &json!({"cwd":dir.path()}),
        &Environment {
            host: "synthetic".into(),
            boot: None,
            kitty_pid: None,
            kitty_window: None,
        },
        &paths(dir.path()),
        Instant::now() + Duration::from_secs(10),
    );
    assert!(captured.get("git_identity").is_none());
    assert_eq!(
        captured["unstated"],
        json!(["git identity: not in a repository with a commit"])
    );
}

#[test]
fn captured_stated_facts_survive_spooling_and_parsing() {
    use polylogue_sources::hook_spool::HookSpool;
    use polylogue_sources::lines::NoState;
    let dir = tempfile::tempdir().unwrap();
    let payload = json!({"session_id":"synthetic", "objectives":[{"kind":"task","reference":"task-1","repository":"https://example.test/project.git"}]});
    let captured = snapshot(
        Some(HookRole::TurnEnd),
        &payload,
        &Environment {
            host: "synthetic-host".into(),
            boot: Some("synthetic-boot".into()),
            kitty_pid: Some(std::process::id()),
            kitty_window: Some("42".into()),
        },
        &paths(dir.path()),
        Instant::now() + Duration::from_secs(10),
    );
    super::super::append_to_spool(
        dir.path(),
        super::super::Harness::Codex,
        "Stop",
        &payload,
        &captured,
        &super::super::tests::setup(),
    )
    .unwrap();
    let path = super::super::tests::one_spool_file(dir.path());
    let bytes = std::fs::read(path).unwrap();
    let parsed =
        polylogue_sources::parse::run(&HookSpool::default(), &mut NoState::default(), &bytes, 0)
            .unwrap();
    let event = &parsed.output.events[0];
    assert_eq!(event.event.range, Some((0, bytes.len() as u64 - 1)));
    assert_eq!(
        event.event.data["terminal_identity"],
        captured["terminal_identity"]
    );
    assert_eq!(event.event.data["boot_id"], "synthetic-boot");
    assert_eq!(event.event.data["objectives"], payload["objectives"]);
    assert!(parsed.output.sessions.is_empty());
}

/// The same fixture Sinex's shell-session capture asserts: a repository whose
/// history merges two unrelated roots. Both products read it through
/// common's `git-identity`, so both record the sorted pair.
#[test]
fn git_identity_roots_equal_across_products() {
    let dir = tempfile::tempdir().unwrap();
    let git = |args: &[&str]| {
        let output = Command::new("git")
            .arg("-C")
            .arg(dir.path())
            .args(["-c", "user.name=t", "-c", "user.email=t@example.invalid"])
            .args(args)
            .output()
            .unwrap();
        assert!(output.status.success(), "git {args:?}");
        String::from_utf8(output.stdout).unwrap().trim().to_owned()
    };
    git(&["init", "-q", "-b", "main"]);
    git(&["commit", "-q", "--allow-empty", "-m", "first"]);
    let first = git(&["rev-parse", "HEAD"]);
    git(&["checkout", "-q", "--orphan", "other"]);
    git(&["commit", "-q", "--allow-empty", "-m", "second"]);
    let second = git(&["rev-parse", "HEAD"]);
    git(&["checkout", "-q", "main"]);
    git(&[
        "merge",
        "-q",
        "--allow-unrelated-histories",
        "--no-edit",
        "other",
    ]);
    let mut both = vec![first, second];
    both.sort();
    let (identity, _, _) = git_identity(
        dir.path(),
        &paths(dir.path()),
        Instant::now() + Duration::from_secs(20),
    )
    .unwrap();
    assert_eq!(identity["root_commits"], json!(both));
}

fn paths(root: &Path) -> Paths {
    Paths {
        corpus: None,
        home: root.into(),
        config: root.join("config"),
        data: root.join("data"),
        state: root.join("state"),
        cache: root.join("cache"),
        runtime: root.join("runtime"),
    }
}

#[test]
fn known_roots_are_reused_from_the_working_tree_cache() {
    let dir = tempfile::tempdir().unwrap();
    let paths = paths(dir.path());
    let git = |args: &[&str]| {
        let output = Command::new("git")
            .arg("-C")
            .arg(dir.path())
            .args(args)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout).unwrap().trim().to_owned()
    };
    git(&["init", "--initial-branch=main"]);
    let commit = || {
        git(&[
            "-c",
            "user.name=Synthetic",
            "-c",
            "user.email=synthetic@example.test",
            "commit",
            "--allow-empty",
            "-m",
            "synthetic",
        ])
    };
    commit();
    let observe = || {
        git_identity(dir.path(), &paths, Instant::now() + Duration::from_secs(10))
            .unwrap()
            .0
    };
    let first = observe();
    let file = paths.git_roots(dir.path());
    let mut known: ::git_identity::KnownRoots =
        serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
    known.root_commits.push("known-root-sentinel".into());
    std::fs::write(&file, serde_json::to_vec(&known).unwrap()).unwrap();
    let reused = observe();
    assert!(
        reused["root_commits"]
            .as_array()
            .unwrap()
            .contains(&json!("known-root-sentinel"))
    );
    git(&["branch", "-m", "renamed"]);
    assert_eq!(observe()["branch"], "renamed");
    commit();
    let moved = observe();
    assert_ne!(moved["head"], first["head"]);
    assert_eq!(moved["root_commits"], reused["root_commits"]);
    git(&["checkout", "--orphan", "unrelated"]);
    git(&[
        "-c",
        "user.name=Synthetic",
        "-c",
        "user.email=synthetic@example.test",
        "commit",
        "--allow-empty",
        "-m",
        "unrelated root",
    ]);
    let unrelated = observe();
    assert_eq!(
        unrelated["root_commits"],
        json!([git(&["rev-parse", "HEAD"])])
    );
    std::fs::write(&file, b"partial cache").unwrap();
    assert_eq!(observe(), unrelated);
    let restored: ::git_identity::KnownRoots =
        serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
    assert_eq!(json!(restored.root_commits), unrelated["root_commits"]);
}

#[test]
fn an_unwritable_derived_cache_keeps_the_observed_identity() {
    let dir = tempfile::tempdir().unwrap();
    let mut paths = paths(dir.path());
    paths.cache = dir.path().join("not-a-directory");
    std::fs::write(&paths.cache, b"synthetic").unwrap();
    let status = Command::new("git")
        .arg("-C")
        .arg(dir.path())
        .args(["init", "--initial-branch=main"])
        .status()
        .unwrap();
    assert!(status.success());
    let status = Command::new("git")
        .arg("-C")
        .arg(dir.path())
        .args([
            "-c",
            "user.name=Synthetic",
            "-c",
            "user.email=synthetic@example.test",
            "commit",
            "--allow-empty",
            "-m",
            "root",
        ])
        .status()
        .unwrap();
    assert!(status.success());
    let observed = git_identity(dir.path(), &paths, Instant::now() + Duration::from_secs(10));
    assert!(
        matches!(&observed, Ok((identity, _, _))
        if identity["branch"] == "main" && identity["root_commits"] == json!([identity["head"]])),
        "{observed:?}"
    );
}

/// A scratch repository on branch `work` with one commit of `tracked.txt`,
/// that file then modified, and `new file.txt` untracked. Returns HEAD.
fn repo_with_changes(dir: &Path) -> String {
    let git = |args: &[&str]| {
        let output = Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .env("GIT_AUTHOR_DATE", "2026-01-01T00:00:00+00:00")
            .env("GIT_COMMITTER_DATE", "2026-01-01T00:00:00+00:00")
            .output()
            .unwrap();
        assert!(output.status.success(), "fixture command failed");
        String::from_utf8(output.stdout).unwrap().trim().to_owned()
    };
    git(&["init", "--initial-branch=work"]);
    std::fs::write(dir.join("tracked.txt"), "one\n").unwrap();
    git(&["add", "tracked.txt"]);
    git(&[
        "-c",
        "user.name=Synthetic",
        "-c",
        "user.email=synthetic@example.test",
        "commit",
        "-m",
        "first",
    ]);
    std::fs::write(dir.join("tracked.txt"), "two\n").unwrap();
    std::fs::write(dir.join("new file.txt"), "untracked\n").unwrap();
    git(&["rev-parse", "HEAD"])
}

fn plain_environment() -> Environment {
    Environment {
        host: "synthetic".into(),
        boot: None,
        kitty_pid: None,
        kitty_window: None,
    }
}

#[test]
fn prompt_and_stop_lines_carry_repo_state() {
    let dir = tempfile::tempdir().unwrap();
    let repo = dir.path().join("repo");
    std::fs::create_dir(&repo).unwrap();
    let head = repo_with_changes(&repo);
    for role in [HookRole::Prompt, HookRole::TurnEnd] {
        let captured = snapshot(
            Some(role),
            &json!({"cwd": repo}),
            &plain_environment(),
            &paths(dir.path()),
            Instant::now() + Duration::from_secs(10),
        );
        let state = &captured["repo_state"];
        assert_eq!(state["head"], head, "{role:?}: {captured}");
        assert_eq!(state["branch"], "work");
        assert_eq!(
            state["changed_paths"],
            json!(["tracked.txt", "new file.txt"])
        );
        let digest = state["status_digest"].as_str().unwrap();
        assert_eq!(digest.len(), 64);
        assert!(digest.bytes().all(|byte| byte.is_ascii_hexdigit()));
        assert!(captured.get("unstated").is_none(), "{captured}");
    }
    // Tool events carry no repository state.
    let captured = snapshot(
        Some(HookRole::ToolStart),
        &json!({"cwd": repo}),
        &plain_environment(),
        &paths(dir.path()),
        Instant::now() + Duration::from_secs(10),
    );
    assert!(captured.get("repo_state").is_none());
}

#[test]
fn repo_state_read_writes_nothing_to_the_repository() {
    let dir = tempfile::tempdir().unwrap();
    let repo = dir.path().join("repo");
    std::fs::create_dir(&repo).unwrap();
    repo_with_changes(&repo);
    // Make the index older than the modified file, so a status that may
    // refresh the index would rewrite it.
    let index = repo.join(".git/index");
    let past = std::time::SystemTime::now() - Duration::from_secs(3600);
    std::fs::File::options()
        .write(true)
        .open(&index)
        .unwrap()
        .set_modified(past)
        .unwrap();
    let listing = |root: &Path| {
        let mut found = Vec::new();
        let mut pending = vec![root.to_path_buf()];
        while let Some(dir) = pending.pop() {
            for entry in std::fs::read_dir(&dir).unwrap() {
                let entry = entry.unwrap();
                let metadata = entry.metadata().unwrap();
                if metadata.is_dir() {
                    pending.push(entry.path());
                }
                found.push((entry.path(), metadata.modified().unwrap(), metadata.len()));
            }
        }
        found.sort();
        found
    };
    let before = listing(&repo.join(".git"));
    let captured = snapshot(
        Some(HookRole::Prompt),
        &json!({"cwd": repo}),
        &plain_environment(),
        &paths(dir.path()),
        Instant::now() + Duration::from_secs(10),
    );
    assert!(captured.get("repo_state").is_some(), "{captured}");
    assert_eq!(listing(&repo.join(".git")), before);
}

#[test]
fn repo_state_deadline_records_reason() {
    let dir = tempfile::tempdir().unwrap();
    let repo = dir.path().join("repo");
    std::fs::create_dir(&repo).unwrap();
    repo_with_changes(&repo);
    let captured = snapshot(
        Some(HookRole::TurnEnd),
        &json!({"cwd": repo}),
        &plain_environment(),
        &paths(dir.path()),
        Instant::now(),
    );
    assert_eq!(
        captured["repo_state"]["unavailable"],
        "repository state: git did not answer before the deadline"
    );
}

/// Status entries of every kind: the path is the last field and may hold
/// spaces; a rename's original path follows it; headers set HEAD and branch.
#[test]
fn status_output_parses_into_head_branch_and_paths() {
    let output =
        b"# branch.oid 1111111111111111111111111111111111111111\0# branch.head (detached)\0\
1 .M N... 100644 100644 100644 aaaa aaaa src/a b.rs\0\
2 R. N... 100644 100644 100644 bbbb bbbb R100 src/new.rs\0src/old.rs\0\
u UU N... 100644 100644 100644 100644 cccc dddd eeee conflict.rs\0\
? untracked dir/\0";
    let state = parse_status(output);
    assert_eq!(state["head"], "1111111111111111111111111111111111111111");
    assert_eq!(state["branch"], Value::Null);
    assert_eq!(
        state["changed_paths"],
        json!(["src/a b.rs", "src/new.rs", "conflict.rs", "untracked dir/"])
    );
    // The digest covers the entries, not the headers.
    let entries_only = parse_status(
        b"# branch.oid (initial)\0# branch.head main\0\
1 .M N... 100644 100644 100644 aaaa aaaa src/a b.rs\0\
2 R. N... 100644 100644 100644 bbbb bbbb R100 src/new.rs\0src/old.rs\0\
u UU N... 100644 100644 100644 100644 cccc dddd eeee conflict.rs\0\
? untracked dir/\0",
    );
    assert_eq!(entries_only["head"], Value::Null);
    assert_eq!(entries_only["branch"], "main");
    assert_eq!(state["status_digest"], entries_only["status_digest"]);
}

/// A reading that never returns, as from a disk that does not answer, is
/// given up soon after its deadline.
#[test]
fn a_reading_that_never_returns_is_given_up() {
    let (_open, never) = std::sync::mpsc::channel::<()>();
    let started = Instant::now();
    let read = within(started + Duration::from_millis(20), move || never.recv());
    assert!(read.is_none());
    assert!(started.elapsed() < Duration::from_secs(2));
    assert_eq!(within(Instant::now(), || 7), Some(7));
}
