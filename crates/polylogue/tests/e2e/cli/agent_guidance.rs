use super::*;
use serde_json::{Value, json};
use std::io::Write;
use std::os::unix::net::UnixListener;

#[test]
fn gemini_hooks_install_and_uninstall_through_the_public_command() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.json");
    let original = json!({"model":"synthetic", "hooks":{"BeforeAgent":[{"hooks":[{"type":"command","command":"other"}]}]}});
    std::fs::write(&path, serde_json::to_vec(&original).unwrap()).unwrap();
    let mut installed = None;
    for remove in [false, false, true] {
        let mut command = crate::command(dir.path());
        command.args([
            "install",
            "gemini-cli",
            "--settings",
            path.to_str().unwrap(),
        ]);
        if remove {
            command.arg("--remove");
        }
        let out = command.output().unwrap();
        assert!(out.status.success(), "{out:?}");
        let value: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        if !remove {
            assert_eq!(value["model"], "synthetic");
            assert_eq!(
                value["hooks"]["SessionStart"][0]["hooks"][0]["command"],
                "polylogue internal hook SessionStart --harness gemini-cli"
            );
            assert_eq!(
                value["hooks"]["SessionStart"][0]["hooks"][0]["timeout"],
                10000
            );
            if let Some(previous) = installed.replace(value.clone()) {
                assert_eq!(value, previous);
            }
        } else {
            assert_eq!(value, original);
        }
    }
}

#[test]
fn help_runs_offline_and_the_daemon_serves_the_full_manual() {
    let dir = tempfile::tempdir().unwrap();
    let archive = dir.path().join("archive");
    let fixture = crate::Fixture::under(dir.path());
    let plain = cli(&fixture, &["help"]);
    assert!(plain.status.success(), "{plain:?}");
    let text = String::from_utf8(plain.stdout).unwrap();
    assert!(text.contains("polylogue"));
    assert!(text.contains("read") && text.contains("save"));
    let structured = cli(&fixture, &["help", "--json"]);
    assert!(structured.status.success(), "{structured:?}");
    assert_eq!(json(&structured)["manual"], text);
    for flag in ["--help", "-h"] {
        let alias = cli(&fixture, &[flag]);
        assert!(alias.status.success(), "{alias:?}");
        assert_eq!(alias.stdout, text.as_bytes());
    }
    assert!(!archive.exists());
    let _daemon: crate::cli::Daemon = start_daemon(&fixture);
    let full = cli(&fixture, &["help", "--all"]);
    assert!(full.status.success(), "{full:?}");
    let text = String::from_utf8(full.stdout).unwrap();
    assert!(text.contains("sessions where"));
    // The operation reference follows the guide (docs/agents.md, The skill
    // file): each tool, its operations with their CLI spelling, its steps.
    for heading in [
        "\n### `polylogue_read`\n",
        "\n### `polylogue_write`\n",
        "\n### `polylogue_act`\n",
    ] {
        assert!(text.contains(heading), "{heading}");
    }
    assert!(
        text.contains("- `status` (CLI `polylogue status`): "),
        "{text}"
    );
    assert!(
        text.contains("- `dev sql` (CLI `polylogue dev sql`): "),
        "{text}"
    );
    assert!(
        text.contains("- step `tag(name)`: label each row."),
        "{text}"
    );
    let structured = cli(&fixture, &["--json", "help", "--all"]);
    assert!(structured.status.success(), "{structured:?}");
    assert_eq!(
        json(&structured)["manual"].as_str().unwrap().trim_end(),
        text.trim_end()
    );
}

/// The hook's real limit, from the start of its process: a daemon that
/// takes the request and never answers leaves Gemini the notice, and is
/// told of no delivery. On a busy host the hook may not get as far as the
/// daemon; its answer is the same. What a daemon's answer becomes is
/// checked where the hook's time can be given
/// (`daemon_answers_reach_gemini`, in the hook's own tests).
#[test]
fn a_daemon_that_never_answers_leaves_gemini_the_timeout_notice() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join("archive")).unwrap();
    let socket = crate::Fixture::under(dir.path()).socket();
    std::fs::create_dir_all(socket.parent().unwrap()).unwrap();
    let listener = UnixListener::bind(socket).unwrap();
    listener.set_nonblocking(true).unwrap();
    let ended = AtomicBool::new(false);
    let (requests, out, took) = std::thread::scope(|scope| {
        // Holds each connection until the hook leaves it. Ends with the hook.
        let silent = scope.spawn(|| -> std::io::Result<Vec<String>> {
            let mut requests = Vec::new();
            loop {
                let last = ended.load(Ordering::Acquire);
                match listener.accept() {
                    Ok((stream, _)) => {
                        stream.set_nonblocking(false)?;
                        stream.set_read_timeout(Some(Duration::from_secs(30)))?;
                        let mut request = String::new();
                        BufReader::new(stream).read_to_string(&mut request)?;
                        // Its time can run out before it has asked.
                        if !request.is_empty() {
                            requests.push(request);
                        }
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        if last {
                            return Ok(requests);
                        }
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    Err(error) => return Err(error),
                }
            }
        });
        let started = Instant::now();
        let hook = || -> std::io::Result<Output> {
            let mut child = crate::command(dir.path())
                .args([
                    "internal",
                    "hook",
                    "SessionStart",
                    "--harness",
                    "gemini-cli",
                ])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()?;
            let payload =
                json!({"session_id":"current","cwd":"/synthetic/project","source":"resume"});
            let mut stdin = child.stdin.take().ok_or(std::io::ErrorKind::BrokenPipe)?;
            let written = stdin.write_all(payload.to_string().as_bytes());
            drop(stdin);
            let out = child.wait_with_output()?;
            written.map(|()| out)
        };
        let out = hook();
        let took = started.elapsed();
        ended.store(true, Ordering::Release);
        (silent.join(), out, took)
    });
    let requests = requests.unwrap().unwrap();
    let out = out.unwrap();
    assert_eq!(
        gemini_hook_output(&out),
        json!({"hookSpecificOutput":{
            "hookEventName":"SessionStart",
            "additionalContext":"Polylogue context timed out; continue with the current task and local instructions."
        }}),
        "{out:?}"
    );
    assert!(
        took >= Duration::from_millis(1_400),
        "gave up after {took:?}"
    );
    assert!(requests.len() <= 1, "{requests:?}");
    for request in requests {
        let request: Value = serde_json::from_str(&request).unwrap();
        assert_eq!(request["operation"], "rows");
        assert!(
            request["deadline"]
                .as_u64()
                .is_some_and(|milliseconds| (1..1_500).contains(&milliseconds)),
            "{request}"
        );
    }
}

/// Hook output follows the harness's own protocol, not a command Answer.
fn gemini_hook_output(output: &Output) -> Value {
    assert!(output.status.success(), "{output:?}");
    let value: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(value.get("hookSpecificOutput").is_some(), "{value}");
    value
}
