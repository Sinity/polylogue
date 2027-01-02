//! How the binary exits before any command runs, by the failure table of
//! docs/interfaces.md#exit-codes.

use std::process::Stdio;

#[test]
fn malformed_utf8_in_cli_lookaheads_is_a_bad_request() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    let dir = tempfile::tempdir().unwrap();
    for (prefix, invalid) in [
        (
            &["sessions", "read", "--request-id"][..],
            b"id\xff".as_slice(),
        ),
        (
            &["sessions", "read", "--request-id"][..],
            b"id\xfe".as_slice(),
        ),
        (&["sessions", "note", "--"][..], b"note\xff".as_slice()),
    ] {
        let out = crate::command(dir.path())
            .args(prefix)
            .arg(OsStr::from_bytes(invalid))
            .args(["--explain", "--json"])
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2), "{prefix:?}: {out:?}");
        let answer: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(answer["outcome"], "error", "{answer}");
        assert_eq!(answer["error"]["kind"], "bad_request", "{answer}");
        assert_eq!(
            answer["error"]["message"], "command arguments must be UTF-8",
            "{answer}"
        );
    }
}

#[test]
fn startup_without_working_directory_exits_4() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = crate::Fixture::under(dir.path());
    let gone = dir.path().join("gone");
    std::fs::create_dir(&gone).unwrap();
    // The process starts in a directory removed under it.
    let mut command = std::process::Command::new("sh");
    fixture.environment(&mut command);
    let out = command
        .args([
            "-c",
            "cd \"$1\" && rmdir \"$1\" && exec \"$2\" status",
            "sh",
        ])
        .arg(&gone)
        .arg(crate::BIN)
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(4), "{stderr}");
    assert!(
        stderr.contains("the current directory is unavailable"),
        "{stderr}"
    );
}

#[test]
fn daemon_startup_io_failure_exits_4() {
    let dir = tempfile::tempdir().unwrap();
    // The archive path names a file, so no archive can be opened there.
    std::fs::write(dir.path().join("archive"), b"not an archive").unwrap();
    let out = crate::command(dir.path())
        .args(["daemon", "--until-idle", "--no-sources"])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(4), "{stderr}");
    assert_eq!(
        std::fs::read(dir.path().join("archive")).unwrap(),
        b"not an archive"
    );
}

#[test]
fn an_empty_daemon_exits_successfully_after_its_idle_drain() {
    let dir = tempfile::tempdir().unwrap();
    let out = crate::command(dir.path())
        .args(["--json", "daemon", "--until-idle", "--no-sources"])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "{stderr}");
    let summary: polylogue_engine::RunSummary = serde_json::from_slice(&out.stdout).unwrap();
    assert!(summary.work.errors.is_empty(), "{summary:?}");
}

/// Off loopback the daemon needs a token and a TLS pair; with the token
/// alone, or half a pair, it refuses to start and names what is missing.
#[test]
fn an_off_loopback_daemon_without_a_tls_pair_refuses_to_start() {
    let dir = tempfile::tempdir().unwrap();
    let token = dir.path().join("token");
    std::fs::write(&token, "synthetic-token\n").unwrap();
    let run = |extra: &[&str]| {
        // The sandbox names a loopback port in the environment, which
        // overrides `--listen`.
        let out = crate::command(dir.path())
            .env("POLYLOGUE_LISTEN", "0.0.0.0:0")
            .arg("--auth-token-file")
            .arg(&token)
            .args(extra)
            .args(["daemon", "--until-idle", "--no-sources"])
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert_ne!(out.status.code(), Some(0));
        String::from_utf8_lossy(&out.stderr).into_owned()
    };
    let stderr = run(&[]);
    for named in ["auth_token_file", "tls_cert", "tls_key", "tailscale cert"] {
        assert!(stderr.contains(named), "{named}: {stderr}");
    }
    let cert = dir.path().join("cert.pem").display().to_string();
    let stderr = run(&["--tls-cert", &cert]);
    assert!(
        stderr.contains("tls_cert is set without tls_key"),
        "{stderr}"
    );
}

#[test]
fn hook_with_unusable_configuration_exits_0_after_valued_globals() {
    let dir = tempfile::tempdir().unwrap();
    let out = crate::command(dir.path())
        .args(["--deadline", "100", "--auth-token-file"])
        .arg(dir.path().join("missing-token"))
        .args(["internal", "hook", "--harness", "claude-code", "Stop"])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    // A hook reads no token, so a missing one does not stop it; the empty
    // input is what it reports.
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "{stderr}");
    assert!(stderr.contains("payload is not JSON"), "{stderr}");
    let out = crate::command(dir.path())
        .args(["--deadline", "100", "--config"])
        .arg(dir.path().join("missing-deployment.toml"))
        .args(["internal", "hook", "--harness", "claude-code", "Stop"])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "{stderr}");
    assert!(stderr.starts_with("polylogue hook: "), "{stderr}");
    assert!(stderr.contains("missing-deployment.toml"), "{stderr}");
}

/// Help and the version are what a person runs when the configuration is
/// broken: they answer with an unparsable file at the default location and
/// at `--config`, with no archive and no daemon.
#[test]
fn help_and_version_answer_with_an_unreadable_configuration() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = crate::Fixture::under(dir.path());
    let explicit = dir.path().join("deployment.toml");
    for args in [&["--version"][..], &["--help"], &["help"]] {
        let mut command = std::process::Command::new(crate::BIN);
        fixture.environment(&mut command);
        // The environment writes a valid default file; both are broken now.
        std::fs::write(fixture.sandbox().deployment(), "invalid = [").unwrap();
        std::fs::write(&explicit, "invalid = [").unwrap();
        let out = command
            .arg("--archive")
            .arg(fixture.archive())
            .arg("--config")
            .arg(&explicit)
            .args(args)
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(0), "{args:?}: {out:?}");
        assert!(!out.stdout.is_empty(), "{args:?}: {out:?}");
    }
}

#[test]
fn command_help_uses_the_topic_with_examples_offline() {
    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::under(dir.path());
    let reference = super::cli(&env, &["help", "--all"]);
    assert!(reference.status.success(), "{reference:?}");
    let manual = std::str::from_utf8(&reference.stdout).unwrap();
    // The full reference prints the command name flush left before its
    // options and examples.
    let commands = manual
        .lines()
        .filter_map(|line| line.strip_prefix("polylogue "));
    let mut checked = Vec::new();
    for name in commands {
        let topic = super::cli(&env, &["help", name]);
        assert!(topic.status.success(), "{topic:?}");
        let text = std::str::from_utf8(&topic.stdout).unwrap();
        assert!(text.contains("Examples:"), "{name}: {text}");
        assert!(
            text.lines()
                .any(|line| line.strip_prefix("polylogue ") == Some(name)),
            "{name}: {text}"
        );
        checked.push(name);
        for flag in ["--help", "-h"] {
            let mut args = name.split(' ').collect::<Vec<_>>();
            args.push(flag);
            let output = super::cli(&env, &args);
            assert!(output.status.success(), "{output:?}");
            assert_eq!(output.stdout, topic.stdout, "{args:?}");
        }
    }
    assert!(
        checked.contains(&"status")
            && checked.contains(&"dev schema infer")
            && checked.contains(&"set")
    );
}

#[test]
fn help_and_refusals_use_the_declared_topic_and_machine_envelope() {
    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::under(dir.path());
    for topic in ["read", "rows", "search", "status"] {
        let expected = super::cli(&env, &["help", topic]);
        assert!(expected.status.success(), "{expected:?}");
        for args in [[topic, "--help"], [topic, "-h"], ["--help", topic]] {
            let out = super::cli(&env, &args);
            assert!(out.status.success(), "{out:?}");
            assert_eq!(out.stdout, expected.stdout, "{args:?}");
        }
        let output = super::cli(&env, &["--json", topic, "--help"]);
        assert!(
            output.status.success() && super::json(&output).is_object(),
            "{output:?}"
        );
    }
    let syntax = super::cli(&env, &["help", "query"]);
    let text = std::str::from_utf8(&syntax.stdout).unwrap();
    assert!(
        text.contains("NOT title:unknown")
            && text.contains("query:recent")
            && !text.contains("keywords"),
        "{text}"
    );
    let machine = super::cli(&env, &["--json", "help", "query"]);
    assert!(super::json(&machine)["entries"][0]["keywords"].is_array());
    for args in [
        ["--json", "status", "--misspelt"],
        ["status", "--misspelt", "--json"],
        ["--json", "help", "raed"],
    ] {
        let output = super::cli(&env, &args);
        assert_eq!(output.status.code(), Some(2), "{args:?}: {output:?}");
        let failure = super::json(&output);
        assert_eq!(failure["outcome"], "error", "{failure}");
        assert!(failure["error"]["kind"].is_string());
    }
}
