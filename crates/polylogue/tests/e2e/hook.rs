//! `polylogue internal hook` never blocks the harness: a hook that cannot start
//! writes nothing to stdout, one line to stderr and exits 0.

use base64::Engine as _;
use std::process::{Output, Stdio};

fn run(command: std::process::Command) -> Output {
    run_with_payload(command, br#"{"session_id": "s1"}"#)
}

fn run_with_payload(mut command: std::process::Command, payload: &[u8]) -> Output {
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    std::io::Write::write_all(child.stdin.as_mut().unwrap(), payload).unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn hook_with_lone_surrogate_payload_keeps_its_bytes() {
    for payload in [
        br#"{"session_id":"s1","prompt":"\uD800"}"#.as_slice(),
        b"{\"session_id\":\"s1\",\"prompt\":\"\xff\"}\n",
    ] {
        let dir = tempfile::tempdir().unwrap();
        let mut command = crate::command(dir.path());
        let state = dir.path().join("state");
        command.env("XDG_STATE_HOME", &state);
        command.args(["internal", "hook", "UserPromptSubmit"]);
        let output = run_with_payload(command, payload);
        assert_quiet_success(&output);
        let paths: Vec<_> = std::fs::read_dir(state.join("polylogue/hooks"))
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "ndjson"))
            .collect();
        let [path] = &paths[..] else {
            panic!("unexpected spool files: {paths:?}")
        };
        let record: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(record["event"], "UserPromptSubmit");
        assert_eq!(record["provider"], "claude-code");
        let unreadable = &record["unreadable_payload"];
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(unreadable["bytes_base64"].as_str().unwrap())
            .unwrap();
        assert_eq!(bytes, payload);
        assert!(
            unreadable["reason"]
                .as_str()
                .unwrap()
                .starts_with("hook payload is not JSON:")
        );
        assert!(record.get("payload").is_none());
        assert!(record.get("session_id").is_none());
    }
}

fn assert_quiet_success(output: &Output) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(0), "stderr: {stderr}");
    assert!(output.stdout.is_empty(), "stdout: {:?}", output.stdout);
    assert_eq!(stderr.lines().count(), 1, "stderr: {stderr}");
    assert!(stderr.starts_with("polylogue hook: "), "stderr: {stderr}");
}

#[test]
fn malformed_config_exits_zero_with_empty_stdout() {
    let dir = tempfile::tempdir().unwrap();
    let deployment = dir.path().join("config/polylogue/polylogue.toml");
    std::fs::create_dir_all(deployment.parent().unwrap()).unwrap();
    std::fs::write(&deployment, "archive = [unterminated\n").unwrap();
    let mut command = crate::command(dir.path());
    command.args(["internal", "hook", "SessionStart"]);
    assert_quiet_success(&run(command));
}

/// Files only the daemon reads cannot keep an event from being recorded.
#[test]
fn a_broken_file_of_the_daemon_does_not_stop_recording() {
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("config/polylogue");
    std::fs::create_dir_all(&config).unwrap();
    for file in ["notices.toml", "prices.toml"] {
        std::fs::write(config.join(file), "broken = [").unwrap();
    }
    let state = dir.path().join("state");
    let mut command = crate::command(dir.path());
    command
        .env("XDG_STATE_HOME", &state)
        .env("POLYLOGUE_AUTH_TOKEN_FILE", dir.path().join("missing"))
        .args(["internal", "hook", "PreToolUse"]);
    let output = run(command);
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    assert!(output.stderr.is_empty(), "{output:?}");
    let lines = std::fs::read_dir(state.join("polylogue/hooks"))
        .unwrap()
        .map(|entry| std::fs::read_to_string(entry.unwrap().path()).unwrap())
        .collect::<String>();
    assert_eq!(lines.lines().count(), 1, "{lines}");
}

/// A Git that does not end costs the line its repository state, not the line.
#[cfg(unix)]
#[test]
fn a_git_that_does_not_end_cannot_hold_the_line() {
    use std::os::unix::fs::PermissionsExt as _;
    let dir = tempfile::tempdir().unwrap();
    let programs = dir.path().join("programs");
    std::fs::create_dir(&programs).unwrap();
    let git = programs.join("git");
    std::fs::write(&git, "#!/bin/sh\nwhile :; do :; done\n").unwrap();
    std::fs::set_permissions(&git, std::fs::Permissions::from_mode(0o755)).unwrap();
    let state = dir.path().join("state");
    let mut command = crate::command(dir.path());
    command
        .env("XDG_STATE_HOME", &state)
        .env("PATH", &programs)
        .args(["internal", "hook", "Stop"]);
    let payload = serde_json::json!({"session_id": "s1", "cwd": dir.path()}).to_string();
    let started = std::time::Instant::now();
    let output = run_with_payload(command, payload.as_bytes());
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    assert!(started.elapsed() < std::time::Duration::from_secs(10));
    let spool = std::fs::read_dir(state.join("polylogue/hooks")).unwrap();
    let paths: Vec<_> = spool.map(|entry| entry.unwrap().path()).collect();
    let [path] = &paths[..] else {
        panic!("unexpected spool files: {paths:?}")
    };
    let record: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(record["event"], "Stop");
    let reason = record["repo_state"]["unavailable"].as_str().unwrap();
    assert!(reason.contains("before the deadline"), "{reason}");
}

#[test]
fn deleted_cwd_exits_zero() {
    let dir = tempfile::tempdir().unwrap();
    let gone = dir.path().join("gone");
    std::fs::create_dir(&gone).unwrap();
    let hook = crate::command(dir.path());
    let mut command = std::process::Command::new("sh");
    command
        .env_clear()
        .envs(hook.get_envs().filter_map(|(k, v)| Some((k, v?))))
        .arg("-c")
        .arg(r#"cd "$1" && rmdir "$1" && shift && exec "$@""#)
        .arg("sh")
        .arg(&gone)
        .arg(hook.get_program())
        .args(hook.get_args())
        .args(["internal", "hook", "Stop"]);
    assert_quiet_success(&run(command));
}

#[test]
fn unknown_harness_exits_zero() {
    let dir = tempfile::tempdir().unwrap();
    let mut command = crate::command(dir.path());
    command.args(["internal", "hook", "Stop", "--harness", "no-such-harness"]);
    assert_quiet_success(&run(command));
}

#[cfg(target_os = "linux")]
#[test]
fn the_hook_receipt_keeps_the_context_the_harness_read() {
    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::under(dir.path());
    let _daemon: crate::cli::Daemon = crate::cli::start_daemon(&env);
    let mut command = env.command();
    command.args(["internal", "hook", "SessionStart", "--harness", "codex"]);
    let output = run_with_payload(
        command,
        serde_json::json!({
            "session_id": "synthetic-hook",
            "cwd": "/synthetic/c1\u{85}-bidi\u{202e}",
            "source": "startup",
        })
        .to_string()
        .as_bytes(),
    );
    assert!(output.status.success(), "{output:?}");
    let harness_output: serde_json::Value = serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|error| panic!("invalid hook output: {error}: {output:?}"));
    let context = harness_output["hookSpecificOutput"]["additionalContext"]
        .as_str()
        .unwrap();
    assert!(context.contains(r"Polylogue brief for /synthetic/c1\x85-bidi\u{202e} "));
    let delivery = context
        .lines()
        .next()
        .and_then(|line| line.strip_prefix("[polylogue brief delivery:"))
        .and_then(|line| line.strip_suffix(": refs in entry map]"))
        .expect("hook brief names its delivery");

    // A synchronous authored write completes after the hook's queued receipt.
    let barrier = env.operator_output(&["set", "drive.client_id", "synthetic-client"]);
    assert!(barrier.status.success(), "{barrier:?}");
    let reads =
        polylogue_store::ReadPool::observe(&polylogue_store::paths::HomePaths::of(env.archive()))
            .unwrap();
    let (record, body) = reads
        .reader()
        .unwrap()
        .delivery(delivery)
        .unwrap()
        .expect("the hook receipt is committed");
    assert_eq!(record.recipient_id.as_deref(), Some("codex:synthetic-hook"));
    assert_eq!(record.events, ["delivered"]);
    assert_eq!(body, context);
}

/// `POLYLOGUE_HOOK_CONTEXT=off` records the event and asks no daemon for
/// context, so the missing daemon is not reported.
#[test]
fn hook_context_off_records_without_asking_for_context() {
    for (value, asks) in [(None, true), (Some("off"), false)] {
        let dir = tempfile::tempdir().unwrap();
        let mut command = crate::command(dir.path());
        let state = dir.path().join("state");
        command.env("XDG_STATE_HOME", &state);
        if let Some(value) = value {
            command.env("POLYLOGUE_HOOK_CONTEXT", value);
        }
        command.args(["internal", "hook", "SessionStart"]);
        let output = run_with_payload(
            command,
            br#"{"session_id":"s1","cwd":"/tmp","source":"startup"}"#,
        );
        assert_eq!(output.status.code(), Some(0));
        let said = !output.stdout.is_empty() || !output.stderr.is_empty();
        assert_eq!(said, asks, "{output:?}");
        assert!(state.join("polylogue/hooks").read_dir().unwrap().count() > 0);
    }
}
