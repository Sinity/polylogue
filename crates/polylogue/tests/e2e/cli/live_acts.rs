use super::{json, line, query_rows, start_daemon_with, wait_status};
use serde_json::{Value, json};
use std::os::unix::fs::PermissionsExt as _;
use std::path::Path;
use std::process::{Command, Output};

/// The session these commands run in: waking and starting sessions is for
/// the operator's terminal and identified local agent sessions, so they run
/// as a tool call of an agent session whose harness process this test
/// process stands for, with the registry record Claude Code keeps for it
/// (pid, start time, session, written now).
pub(super) const CALLER: &str = "e2e-caller";

pub(super) fn as_agent(env: &crate::Fixture, command: &mut Command) {
    let pid = std::process::id();
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap();
    let start = stat
        .rsplit_once(')')
        .and_then(|(_, fields)| fields.split_whitespace().nth(19))
        .unwrap()
        .to_owned();
    let registry = env.sandbox().home().join(".claude/sessions");
    std::fs::create_dir_all(&registry).unwrap();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis();
    std::fs::write(
        registry.join(format!("{pid}.json")),
        json!({"pid": pid, "sessionId": CALLER, "procStart": start, "updatedAt": now as u64})
            .to_string(),
    )
    .unwrap();
    command
        .env("CLAUDECODE", "1")
        .env("CLAUDE_CODE_SESSION_ID", CALLER);
}

fn cli(env: &crate::Fixture, args: &[&str]) -> Output {
    let mut command = env.command();
    as_agent(env, &mut command);
    command.args(args).output().unwrap()
}

pub(super) fn printed_cli(env: &crate::Fixture, line: &str) -> Output {
    let mut shell = Command::new("sh");
    env.environment(&mut shell);
    as_agent(env, &mut shell);
    let script = format!("polylogue() {{ \"$POLYLOGUE_TEST_BINARY\" \"$@\"; }}\n{line}");
    shell
        .env("POLYLOGUE_TEST_BINARY", crate::BIN)
        .args(["-c", &script])
        .output()
        .unwrap()
}

fn fake_harness(root: &Path, name: &str, script: &str) -> std::path::PathBuf {
    let bin = root.join("bin");
    std::fs::create_dir(&bin).unwrap();
    let program = bin.join(name);
    std::fs::write(&program, script).unwrap();
    std::fs::set_permissions(program, std::fs::Permissions::from_mode(0o755)).unwrap();
    bin
}

fn fixture(root: &Path, harness: &str, script: &str) -> (crate::Fixture, super::Daemon) {
    let home = root.join("home");
    let sessions = home.join(".claude/projects/-morrow");
    std::fs::create_dir_all(&sessions).unwrap();
    let mut message: Value = serde_json::from_str(&line("u1", "s1", "Plan the release")).unwrap();
    message["cwd"] = json!(root.join("missing-checkout"));
    std::fs::write(sessions.join("s1.jsonl"), format!("{message}\n")).unwrap();

    let bin = fake_harness(root, harness, script);
    // A runtime directory too long for a socket address, shared by the
    // daemon and its clients.
    let env = crate::Fixture::under(root).with_runtime(root.join("runtime").join("r".repeat(108)));
    let mut command = env.command();
    command.env("PATH", env.path_with(&bin));
    let daemon = start_daemon_with(&env, command);
    wait_status(&env, |status| status["store"]["messages"] == 1);
    (env, daemon)
}

fn step(value: &Value) -> &Value {
    let outcome = &value["reply"]["steps"][0]["outcome"];
    assert_eq!(outcome["status"], "done", "{value}");
    &outcome["reply"]["reply"]
}

#[test]
fn hosted_start_reports_the_harness_exit_and_records_why_it_ended() {
    let root = tempfile::tempdir().unwrap();
    let default = polylogue_sandbox::Sandbox::new(root.path()).unwrap();
    default
        .write_deployment(&root.path().join("default-archive"))
        .unwrap();
    let (env, _daemon) = fixture(
        root.path(),
        "claude",
        "#!/bin/sh\nprintf '%s\\n' 'sign-in required' >&2\nexit 3\n",
    );
    let out = cli(
        &env,
        &["--json", "start", "Plan the release", "--in", "claude-code"],
    );
    assert_eq!(out.status.code(), Some(4), "{out:?}");
    let failure = json(&out);
    assert_eq!(failure["error"]["kind"], "io");
    assert_eq!(
        failure["error"]["message"],
        "claude_stream_json: exit status: 3: sign-in required"
    );

    let ended = || {
        query_rows(
            &env,
            &[
                "--json",
                "--fields",
                "session,kind,data",
                "events where kind:registry_hosted_ended",
            ],
        )
    };
    wait_status(&env, |_| ended()["count"] == 1);
    let events = ended();
    let event = &events["rows"][0];
    assert_eq!(event["kind"], "registry_hosted_ended");
    assert_eq!(event["data"]["detail"], "exit status: 3: sign-in required");
    assert!(!root.path().join("state/polylogue").exists());
    let sessions = query_rows(&env, &["--json", "sessions", "--fields", "id"]);
    assert_eq!(sessions["rows"], json!([{"id": "claude-code:s1"}]));
    let session = format!("session:{}", event["session"].as_str().unwrap());
    hosted_read(
        &env,
        &[&session, "read", "--view", "live"],
        "exit status: 3: sign-in required",
    );
}

/// A visible event can precede its session fold. A later receipt can also
/// make a read incomplete after status reported that parsing caught up.
/// As in query_rows, let the daemon signal progress between attempts.
fn hosted_read(env: &crate::Fixture, args: &[&str], expected: &str) -> String {
    let until = std::time::Instant::now() + super::READY_DEADLINE;
    let mut after = None;
    loop {
        let out = cli(env, args);
        if out.status.success() && String::from_utf8_lossy(&out.stdout).contains(expected) {
            return String::from_utf8(out.stdout).unwrap();
        }
        assert!(
            matches!(out.status.code(), Some(0 | 1 | 5)) && std::time::Instant::now() < until,
            "expected a complete {args:?} showing {expected:?}: {out:?}"
        );
        after = super::caught_up_status(env, after)["changes"].as_u64();
    }
}

/// A hosted session whose harness writes no transcript reads from its
/// native stream, over the CLI and MCP; the transcript that appears later
/// supplies the same messages and adds only what it alone holds.
#[test]
fn a_hosted_session_reads_from_its_stream_before_any_transcript_exists() {
    let root = tempfile::tempdir().unwrap();
    let (env, _daemon) = fixture(
        root.path(),
        "claude",
        r#"#!/bin/sh
while [ "$#" -gt 0 ]; do
  [ "$1" = --session-id ] && id="$2"
  shift
done
while IFS= read -r line; do
  case "$line" in
    *'"type":"user"'*)
      printf '{"type":"system","subtype":"init","cwd":"/work/kettle","uuid":"e1","session_id":"%s"}\n' "$id"
      printf '{"type":"assistant","uuid":"a1","session_id":"%s","timestamp":"2026-02-01T08:00:00Z","message":{"id":"m1","role":"assistant","model":"synthetic","content":[{"type":"tool_use","id":"t1","name":"Bash","input":{"command":"ls kettle"}}]}}\n' "$id"
      printf '{"type":"user","uuid":"a2","session_id":"%s","timestamp":"2026-02-01T08:00:01Z","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"kettle.toml"}]}}\n' "$id"
      printf '{"type":"assistant","uuid":"a3","session_id":"%s","timestamp":"2026-02-01T08:00:02Z","message":{"id":"m2","role":"assistant","model":"synthetic","content":[{"type":"text","text":"The kettle has one file."}]}}\n' "$id"
      printf '{"type":"result","subtype":"success","uuid":"e2","session_id":"%s","result":"The kettle has one file.","num_turns":2}\n' "$id" ;;
  esac
done
"#,
    );
    let started = cli(
        &env,
        &["--json", "start", "List the kettle", "--in", "claude-code"],
    );
    assert!(started.status.success(), "{started:?}");
    let results = |kind: &str| {
        let query = format!("events where kind:{kind}");
        query_rows(&env, &["--json", "--fields", "session,kind,data", &query])
    };
    wait_status(&env, |status| {
        status["store"]["messages"] == 4 && results("stream_result")["count"] == 1
    });
    let result = results("stream_result");
    let session = result["rows"][0]["session"].as_str().unwrap().to_owned();
    assert_eq!(result["rows"][0]["data"]["result_bytes"], 24);
    let prompt = results("stream_prompt");
    assert_eq!(prompt["rows"][0]["session"], session.as_str());
    assert!(prompt.to_string().contains("List the kettle"));
    let read = || {
        hosted_read(
            &env,
            &[&format!("session:{session}"), "read"],
            "The kettle has one file.",
        )
    };
    let alone = read();
    assert!(alone.contains("ls kettle"), "{alone}");

    let mut mcp = super::query_surfaces::Mcp::start(&env);
    let reply = mcp.request(
        "tools/call",
        json!({"name": "polylogue_read", "arguments": {"operation": "rows", "format": "json",
            "arguments": {"selection": "events where kind:stream_result",
                "fields": ["session", "data"]}}}),
    );
    let rows = reply["result"]["structuredContent"].to_string();
    assert!(
        rows.contains(&session) && rows.contains("num_turns"),
        "{reply}"
    );

    let native = session.strip_prefix("claude-code:").unwrap();
    let mut late = line("p1", native, "List the kettle") + "\n";
    for (ty, id, message) in [
        (
            "assistant",
            "a1",
            json!({"id": "m1", "role": "assistant", "model": "synthetic",
            "stop_reason": "tool_use", "content": [{"type": "tool_use", "id": "t1",
                "name": "Bash", "input": {"command": "ls kettle"}}]}),
        ),
        (
            "user",
            "a2",
            json!({"role": "user", "content": [{"type": "tool_result",
            "tool_use_id": "t1", "content": "kettle.toml"}]}),
        ),
        (
            "assistant",
            "a3",
            json!({"id": "m2", "role": "assistant", "model": "synthetic",
            "stop_reason": "end_turn", "content": [{"type": "text",
                "text": "The kettle has one file."}]}),
        ),
    ] {
        let record = json!({"type": ty, "uuid": id, "sessionId": native, "cwd": "/work/kettle",
            "timestamp": "2026-02-01T08:00:02Z", "message": message});
        late += &format!("{record}\n");
    }
    let transcripts = root.path().join("home/.claude/projects/-morrow");
    std::fs::write(transcripts.join(format!("{native}.jsonl")), late).unwrap();
    // Three messages were already there; the prompt is the one it adds.
    wait_status(&env, |status| status["store"]["messages"] == 5);
    let both = read();
    assert_eq!(
        both.matches("The kettle has one file.").count(),
        1,
        "{both}"
    );
    assert_eq!(results("stream_result")["count"], 1);
}

#[test]
fn a_host_started_without_capture_leaves_the_spool_untouched() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path();
    let env = crate::Fixture::under(dir);
    let bin = fake_harness(
        dir,
        "claude",
        "#!/bin/sh\nprintf '%s\\n' 'fixture exit' >&2\nexit 3\n",
    );
    let mut command = env.command();
    command.env("PATH", env.path_with(&bin));
    let _daemon: crate::cli::Daemon = super::serving(command, &["--no-sources"]);

    let out = cli(
        &env,
        &["--json", "start", "Try the fixture", "--in", "claude-code"],
    );
    assert_eq!(out.status.code(), Some(4), "{out:?}");
    assert_eq!(
        json(&out)["error"]["message"],
        "claude_stream_json: exit status: 3: fixture exit"
    );
    assert!(!dir.join("state/polylogue").exists());
}

#[test]
fn send_to_a_gone_directory_reports_not_sent_and_exits_five() {
    let root = tempfile::tempdir().unwrap();
    let (env, _daemon) = fixture(root.path(), "claude", "#!/bin/sh\nexit 99\n");
    let out = cli(
        &env,
        &["--json", "session:claude-code:s1", "send", "continue"],
    );
    assert_eq!(out.status.code(), Some(5), "{out:?}");
    let value = json(&out);
    let row = &step(&value)["reached"][0]["deliveries"][0];
    assert_eq!(row["session"], "claude-code:s1");
    assert_eq!(row["outcome"], "not_sent");
    assert_eq!(row["channel"], "resume");
    assert_eq!(
        row["reason"],
        json!({"kind": "directory_missing", "path": root.path().join("missing-checkout")})
    );
}

#[test]
fn send_to_two_sessions_reports_the_skipped_state_and_exits_five() {
    let root = tempfile::tempdir().unwrap();
    let (env, _daemon) = fixture(
        root.path(),
        "claude",
        r#"#!/bin/sh
IFS= read -r line || exit 1
printf '%s\n' '{"type":"system","subtype":"init"}'
IFS= read -r line || exit 1
printf '%s\n' '{"type":"result"}'
"#,
    );
    let started = cli(&env, &["--json", "start", "Begin", "--in", "claude-code"]);
    assert_eq!(started.status.code(), Some(0), "{started:?}");
    let started = json(&started);
    let hosted = started["session"].as_str().unwrap();
    // HostedStatus can put the session in the running list before the
    // process watcher records its harness. While that new input is unread,
    // even s1 is unsettled. Wait for the indexed process event too.
    let process_started = format!("events where session:{hosted} kind:process_started");
    wait_status(&env, |status| {
        status["running"]["sessions"]
            .as_array()
            .is_some_and(|sessions| sessions.iter().any(|session| session["session"] == hosted))
            && query_rows(&env, &["--json", &process_started])["count"] == 1
    });
    let out = printed_cli(
        &env,
        &format!(
            "printf '%s\\n' session:claude-code:s1 {} | polylogue --json - send continue",
            polylogue_render::shell_quote(&format!("session:{hosted}"))
        ),
    );
    assert_eq!(out.status.code(), Some(5), "{out:?}");
    let value = json(&out);
    assert_eq!(value["reply"]["resolved"]["count"], 2);
    let report = step(&value);
    assert_eq!(
        report["skipped"],
        json!([{
            "session": "claude-code:s1",
            "reason": {"kind": "session_not_running", "state": "ended"},
            "line": "polylogue claude-code:s1 send continue"
        }]),
        "{report}"
    );
    assert_eq!(report["reached"].as_array().unwrap().len(), 1);
    assert_eq!(report["reached"][0]["deliveries"][0]["session"], hosted);
    assert_eq!(
        report["reached"][0]["deliveries"][0]["outcome"],
        "delivered"
    );
}

fn permission_host(row: &Value, ordinal: usize) -> &str {
    let (host, number) = row["request"]
        .as_str()
        .unwrap()
        .strip_prefix("request:gemini-cli:morrow#")
        .unwrap()
        .rsplit_once('.')
        .unwrap();
    assert!(uuid::Uuid::parse_str(host).is_ok(), "{row}");
    assert_eq!(number, ordinal.to_string());
    host
}

#[test]
fn an_answer_without_a_matching_option_reports_cancellation() {
    let root = tempfile::tempdir().unwrap();
    let (env, mut daemon) = fixture(
        root.path(),
        "gemini",
        r#"#!/bin/sh
while IFS= read -r line; do
    id=$(printf '%s' "$line" | sed -n 's/.*"id":"\([^"]*\)".*/\1/p')
    case "$line" in
        *'"initialize"'*) printf '{"jsonrpc":"2.0","id":"%s","result":{"protocolVersion":1}}\n' "$id" ;;
        *'"session/new"'*) printf '{"jsonrpc":"2.0","id":"%s","result":{"sessionId":"morrow"}}\n' "$id" ;;
        *'"session/prompt"'*)
            printf '%s\n' '{"jsonrpc":"2.0","id":7,"method":"session/request_permission","params":{"sessionId":"morrow","options":[{"optionId":"no","kind":"reject_once"}]}}' ;;
        *'"outcome":"cancelled"'*)
            printf '%s\n' "$line" > cancelled.json
            exit 0 ;;
    esac
done
"#,
    );
    let started = cli(
        &env,
        &[
            "--json",
            "start",
            "Begin",
            "--in",
            "gemini-cli",
            "--cwd",
            root.path().to_str().unwrap(),
        ],
    );
    assert_eq!(started.status.code(), Some(0), "{started:?}");
    assert_eq!(json(&started)["session"], "gemini-cli:morrow");
    // Allowing is the operator's (or the starter's, here a script).
    let answer = || {
        let out = env.operator_output(&[
            "--json",
            "--request-id",
            "cancelled-answer",
            "session:gemini-cli:morrow",
            "answer",
            "allow",
        ]);
        assert_eq!(out.status.code(), Some(0), "{out:?}");
        step(&json(&out))[0].clone()
    };
    let row = answer();
    permission_host(&row, 1);
    assert_eq!(row["channel"], "protocol");
    assert_eq!(row["outcome"], "cancelled");
    assert_eq!(row["cancellation"], json!({"options": ["reject_once"]}));
    // The same accepted request repeats the same record, cancellation
    // included, and answers nothing again (session-control.md, One accepted
    // act).
    let mut repeated = answer();
    assert!(
        repeated["note"]
            .as_str()
            .is_some_and(|note| note.starts_with("repeats the act")),
        "{repeated}"
    );
    repeated.as_object_mut().unwrap().remove("note");
    assert_eq!(repeated, row);
    wait_status(&env, |_| root.path().join("cancelled.json").exists());
    let sent: Value =
        serde_json::from_slice(&std::fs::read(root.path().join("cancelled.json")).unwrap())
            .unwrap();
    assert_eq!(
        sent,
        json!({"jsonrpc":"2.0","id":7,"result":{"outcome":{"outcome":"cancelled"}}})
    );
    // A restarted daemon reads the same stored record and repeats the same
    // reply, cancellation included.
    kill_daemon(&mut daemon);
    let _daemon: crate::cli::Daemon = start_daemon_with(&env, env.command());
    let mut after_restart = answer();
    after_restart.as_object_mut().unwrap().remove("note");
    assert_eq!(after_restart, row);
}

#[test]
fn retrying_a_continuation_with_a_failed_interrupt_starts_one_session() {
    let root = tempfile::tempdir().unwrap();
    let (env, _daemon) = fixture(
        root.path(),
        "claude",
        r#"#!/bin/sh
IFS= read -r line || exit 1
printf '%s\n' "$line" >> first-turns.jsonl
printf '%s\n' '{"type":"result"}'
"#,
    );
    let args = [
        "--json",
        "--request-id",
        "morrow-continue",
        "session:claude-code:s1",
        "resume",
        "--in",
        "claude-code",
        "--cwd",
        root.path().to_str().unwrap(),
        "--stop-source",
    ];
    let mut replies = Vec::new();
    for _ in 0..2 {
        let out = cli(&env, &args);
        assert_eq!(out.status.code(), Some(0), "{out:?}");
        let value = json(&out);
        let reply = &step(&value)[0];
        assert_eq!(reply["briefed_from"], "claude-code:s1");
        assert_eq!(reply["stop_source"]["error"]["kind"], "refused");
        replies.push(reply["session"].clone());
    }
    assert_eq!(replies[0], replies[1]);
    assert_eq!(
        std::fs::read_to_string(root.path().join("first-turns.jsonl"))
            .unwrap()
            .lines()
            .count(),
        1
    );
}

#[test]
fn hosted_send_replays_the_receipt_and_submits_each_request_once() {
    use std::io::Write as _;

    let root = tempfile::tempdir().unwrap();
    let gate = root.path().join("release-first-prompt");
    let created = Command::new("mkfifo").arg(&gate).output().unwrap();
    assert!(created.status.success(), "{created:?}");
    // Opening both ends lets the fixture signal even if the harness has
    // not yet reached its read.
    let mut release = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(gate)
        .unwrap();
    let (env, daemon) = fixture(
        root.path(),
        "gemini",
        r#"#!/bin/sh
n=0
while IFS= read -r line; do
    id=$(printf '%s' "$line" | sed -n 's/.*"id":"\([^"]*\)".*/\1/p')
    case "$line" in
        *'"initialize"'*) printf '{"jsonrpc":"2.0","id":"%s","result":{"protocolVersion":1}}\n' "$id" ;;
        *'"session/new"'*) printf '{"jsonrpc":"2.0","id":"%s","result":{"sessionId":"morrow"}}\n' "$id" ;;
        *'"session/prompt"'*)
            case "$line" in *'finish the fixture'*) exit 0 ;; esac
            printf '%s\n' "$line" >> prompts.jsonl
            n=$((n+1)); prompt=$id
            printf '{"jsonrpc":"2.0","id":7,"method":"session/request_permission","params":{"sessionId":"morrow","options":[{"optionId":"yes","kind":"allow_once"}]}}\n' ;;
        *'"optionId":"yes"'*)
            if [ "$n" -eq 1 ]; then
                IFS= read -r release < release-first-prompt || exit 4
            fi
            printf '{"jsonrpc":"2.0","id":"%s","result":{"stopReason":"end_turn"}}\n' "$prompt" ;;
    esac
done
"#,
    );
    let started = cli(
        &env,
        &[
            "--json",
            "start",
            "Begin",
            "--in",
            "gemini-cli",
            "--cwd",
            root.path().to_str().unwrap(),
        ],
    );
    assert_eq!(started.status.code(), Some(0), "{started:?}");

    let sent = |id: &str, expected_exit: i32| {
        let out = cli(
            &env,
            &[
                "--json",
                "--request-id",
                id,
                "session:gemini-cli:morrow",
                "send",
                "continue the work",
            ],
        );
        assert_eq!(out.status.code(), Some(expected_exit), "{out:?}");
        step(&json(&out))["reached"][0]["deliveries"][0].clone()
    };
    let before = (jiff::Timestamp::now() + std::time::Duration::from_secs(300)).to_string();
    let hosted = |id: &str, target: &str, deadline: &str, expected_exit: i32| {
        let out = cli(
            &env,
            &[
                "--json",
                "--request-id",
                id,
                target,
                "send",
                "continue immediately",
                "--hosted-before",
                deadline,
            ],
        );
        assert_eq!(out.status.code(), Some(expected_exit), "{out:?}");
        json(&out)
    };
    let exact = "session:gemini-cli:morrow";
    let no_send = |answer: Value| {
        let row = &step(&answer)["reached"][0]["deliveries"][0];
        assert_eq!(row["outcome"], "not_sent", "{row}");
        row["reason"].clone()
    };
    // The agent reuses ID 7 each turn. The host occurrence survives the
    // reconnect and distinguishes each of these accepted answers.
    let host = std::cell::OnceCell::new();
    let release_prompt = |n| {
        wait_for("the permission request to reach the daemon", || {
            let out = env.operator_output(&["--json", "--dry-run", exact, "answer", "allow"]);
            assert!(out.status.success(), "{out:?}");
            json(&out)["reply"]["steps"][0]["outcome"]["would"]
                .as_str()
                .is_some_and(|would| would.ends_with(": waiting on a permission"))
        });
        let result = env.operator_output(&["--json", exact, "answer", "allow"]);
        assert_eq!(result.status.code(), Some(0), "{result:?}");
        let answer = json(&result);
        let incarnation = permission_host(&step(&answer)[0], n);
        assert_eq!(host.get_or_init(|| incarnation.to_owned()), incarnation);
    };
    let log = root.path().join("prompts.jsonl");
    let prompt_count = || std::fs::read_to_string(&log).unwrap().lines().count();
    let wait_for_state = |wanted: &str, prompts: usize| {
        // The prompt is deliberately held open. Its permission and delivery
        // state can change without an archive commit or a catch-up boundary.
        wait_for(&format!("hosted prompt {prompts} to be {wanted}"), || {
            let status = json(&cli(&env, &["--json", "status"]));
            prompt_count() == prompts
                && status["pending_writes"]["delivery_outcomes"] == 0
                && status["running"]["sessions"]
                    .as_array()
                    .is_some_and(|sessions| {
                        sessions.iter().any(|session| {
                            session["session"] == "gemini-cli:morrow" && session["state"] == wanted
                        })
                    })
        });
        // Status can show "waiting" before the daemon has folded later
        // process events for the hosted root. Use the read-only admission
        // check before testing the actual submission and its receipt.
        wait_for("the live state to settle for hosted admission", || {
            let out = cli(
                &env,
                &[
                    "--json",
                    "--dry-run",
                    exact,
                    "send",
                    "continue immediately",
                    "--hosted-before",
                    &before,
                ],
            );
            assert!(out.status.success(), "{out:?}");
            json(&out)["reply"]["steps"][0]["outcome"]["would"]
                .as_str()
                .is_some_and(|would| would.ends_with(": hosted (immediate submission required)"))
        });
    };

    wait_for_state("waiting", 1);
    let busy = json!({
        "kind": "failed",
        "message": "the hosted session cannot accept an immediate prompt"
    });
    // A new process event may unsettle the session between preview and
    // submission. Each known refusal belongs to its own request ID. Keep
    // the busy refusal's ID for the replay across restart below.
    let settled_refusal = |request: &str, target: &str, expected: &Value| {
        let mut attempt = 0;
        wait_for(&format!("a settled refusal for {target}"), || {
            attempt += 1;
            let id = format!("{request}-{attempt}");
            let reason = no_send(hosted(&id, target, &before, 5));
            assert_eq!(prompt_count(), 1);
            if reason == json!({"kind": "session_unsettled"}) {
                return false;
            }
            assert_eq!(&reason, expected);
            true
        });
        format!("{request}-{attempt}")
    };
    let busy_id = settled_refusal("busy-immediate", exact, &busy);
    assert_eq!(
        no_send(hosted(
            "expired-immediate",
            exact,
            "2000-01-01T00:00:00Z",
            5
        ))["message"],
        "hosted send deadline expired"
    );
    settled_refusal(
        "prefix-immediate",
        "session:gemini-cli:morr",
        &json!({"kind": "session_missing"}),
    );

    let queued = sent("queued", 0);
    assert_eq!(queued["outcome"], "prepared");
    let repeated = sent("queued", 0);
    assert_eq!(
        (
            &repeated["delivery"],
            &repeated["outcome"],
            &repeated["channel"]
        ),
        (&queued["delivery"], &queued["outcome"], &queued["channel"])
    );
    assert!(
        repeated["note"]
            .as_str()
            .unwrap()
            .contains("repeats the act"),
        "{repeated}"
    );
    assert_eq!(prompt_count(), 1);
    let lost = sent("lost", 0);
    assert_eq!(lost["outcome"], "prepared");

    release_prompt(1);
    // The relay can receive the queued prompt, but the daemon cannot commit
    // its outcome while this connection holds the archive's write lock.
    let mut archive =
        rusqlite::Connection::open(env.archive().join("archive/authored.db")).unwrap();
    let locked = archive
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
        .unwrap();
    writeln!(release, "continue").unwrap();
    let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while prompt_count() != 2 {
        assert!(
            std::time::Instant::now() < until,
            "relay did not receive the queued prompt"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    drop(daemon);
    drop(locked);
    let daemon = start_daemon_with(&env, env.command());
    let replay = sent("lost", 5);
    assert_eq!(replay["outcome"], "unknown");
    assert_eq!(replay["delivery"], lost["delivery"]);
    assert_eq!(prompt_count(), 2);

    // Only a session's own hook takes its mail; a command line cannot.
    let claim = cli(
        &env,
        &[
            "--json",
            "internal",
            "mail-claim",
            "--session",
            "gemini-cli:morrow",
        ],
    );
    assert_eq!(claim.status.code(), Some(3), "{claim:?}");

    release_prompt(2);
    wait_for_state("idle", 2);
    let completed = sent("queued", 0);
    assert_eq!(completed["outcome"], "delivered");
    assert_eq!(completed["delivery"], queued["delivery"]);
    // Lose the daemon's outcome after transport submission. The running
    // ACP prompt retains the delivery ID in its relay's reattach hello.
    archive
        .execute_batch(
            "CREATE TRIGGER lose_scoped_outcome BEFORE INSERT ON delivery_event
             WHEN NEW.delivery GLOB 'new-*'
             BEGIN SELECT RAISE(ABORT, 'fixture lost the scoped outcome'); END;",
        )
        .unwrap();
    let lost_response = cli(
        &env,
        &[
            "--json",
            "--request-id",
            "new",
            exact,
            "send",
            "continue immediately",
            "--hosted-before",
            &before,
        ],
    );
    assert!(!lost_response.status.success(), "{lost_response:?}");
    assert!(
        String::from_utf8_lossy(&lost_response.stdout).contains("fixture lost the scoped outcome"),
        "{lost_response:?}"
    );
    wait_for_state("waiting", 3);
    assert_eq!(prompt_count(), 3);
    drop(daemon);
    archive
        .execute_batch("DROP TRIGGER lose_scoped_outcome")
        .unwrap();
    let _daemon: crate::cli::Daemon = start_daemon_with(&env, env.command());
    let replay = hosted("new", exact, &before, 0);
    let intentional = &step(&replay)["reached"][0]["deliveries"][0];
    assert_eq!(intentional["outcome"], "delivered");
    assert_ne!(intentional["delivery"], completed["delivery"]);
    assert!(
        intentional["note"]
            .as_str()
            .unwrap()
            .contains("repeats the act"),
        "{intentional}"
    );
    let evidence: String = archive
        .query_row(
            "SELECT detail FROM delivery_event WHERE delivery = ?1 AND outcome = 'delivered'",
            [intentional["delivery"].as_str().unwrap()],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(
        evidence,
        "the reattached host identified the accepted delivery"
    );
    let conflict = hosted("new", exact, "2000-01-01T00:00:00Z", 4);
    assert!(
        conflict.to_string().contains("\"kind\":\"conflict\""),
        "{conflict}"
    );
    wait_for_state("waiting", 3);
    let repeated = hosted(&busy_id, exact, &before, 5);
    assert_eq!(no_send(repeated), busy);
    release_prompt(3);
    wait_for_state("idle", 3);

    let stopped = cli(
        &env,
        &[
            "--json",
            "session:gemini-cli:morrow",
            "send",
            "finish the fixture",
        ],
    );
    assert_eq!(stopped.status.code(), Some(0), "{stopped:?}");
    wait_status(&env, |_| {
        query_rows(&env, &["--json", "events where kind:registry_hosted_ended"])["count"] == 1
    });
}

/// Runs the Claude Code hook for `event` with `payload` and returns what it
/// printed for the harness.
fn claude_code_hook(env: &crate::Fixture, event: &str, payload: &Value) -> std::process::Output {
    run_hook(env, "claude-code", event, payload)
}

fn run_hook(env: &crate::Fixture, harness: &str, event: &str, payload: &Value) -> Output {
    use std::io::Write as _;
    let mut hook = env.command();
    hook.args(["internal", "hook", event, "--harness", harness])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    let mut child = hook.spawn().unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(payload.to_string().as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "{out:?}");
    out
}

/// Makes s1 a running Claude Code session with a hook, sends it a message,
/// and returns the message's delivery ID, which waits in the mailbox.
fn message_waiting_for_s1(root: &Path, env: &crate::Fixture) -> String {
    let started = claude_code_hook(
        env,
        "SessionStart",
        &json!({"session_id": "s1", "cwd": root, "hook_event_name": "SessionStart", "source": "startup"}),
    );
    let until = std::time::Instant::now() + std::time::Duration::from_secs(30);
    wait_status(env, |status| {
        let running = status["running"]["sessions"]
            .as_array()
            .is_some_and(|sessions| {
                sessions
                    .iter()
                    .any(|session| session["session"] == "claude-code:s1")
            });
        assert!(
            running || std::time::Instant::now() < until,
            "s1 never ran after its hook: {started:?}; status: {status}"
        );
        running
    });
    let sent = cli(
        env,
        &[
            "--json",
            "session:claude-code:s1",
            "send",
            "pick up the release notes",
        ],
    );
    assert_eq!(sent.status.code(), Some(0), "{sent:?}");
    let row = step(&json(&sent))["reached"][0]["deliveries"][0].clone();
    assert_eq!(row["channel"], "hook", "{row}");
    assert_eq!(row["outcome"], "prepared", "{row}");
    row["delivery"].as_str().unwrap().to_owned()
}

/// The delivery's `deliveries` row (`id`, `outcome`) once no outcome write
/// is pending.
fn delivery_outcome(env: &crate::Fixture, delivery: &str) -> Value {
    let mut rows = None;
    wait_status(env, |status| {
        if status["pending_writes"]["delivery_outcomes"] != 0 {
            return false;
        }
        let query = format!("deliveries where id:{delivery}");
        rows = Some(query_rows(env, &["--json", &query, "--fields", "id,outcome"])["rows"].clone());
        true
    });
    rows.unwrap()
}

/// Claude Code runs a subagent's hooks with its parent's `session_id` and
/// adds `agent_id`. A message to the parent waits through its subagents'
/// tool results and is handed over at the parent's own (session-control.md,
/// The mailbox).
#[test]
fn a_subagents_hook_leaves_mail_for_its_parent_session() {
    let root = tempfile::tempdir().unwrap();
    let (env, _daemon) = fixture(root.path(), "claude", "#!/bin/sh\nexit 99\n");
    let delivery = message_waiting_for_s1(root.path(), &env);
    // Two subagents of s1 run tools; neither takes s1's message.
    assert_eq!(tool_result(&env, root.path(), Some("a1")), "");
    assert_eq!(tool_result(&env, root.path(), Some("a2")), "");
    assert_eq!(
        delivery_outcome(&env, &delivery),
        json!([{"id": delivery, "outcome": "prepared"}])
    );

    let context = tool_result(&env, root.path(), None);
    assert!(
        context.contains(&format!("delivery:{delivery}")),
        "{context}"
    );
    assert!(context.contains("pick up the release notes"), "{context}");
    assert_eq!(
        delivery_outcome(&env, &delivery),
        json!([{"id": delivery, "outcome": "delivered"}])
    );
}

/// A Claude Code harness for the hosted start tests: it logs the first turn
/// it reads, waits for `release-first-turn`, then answers with one protocol
/// line.
const FIRST_TURN_HARNESS: &str = r#"#!/bin/sh
IFS= read -r line || exit 1
printf '%s\n' "$line" >> first-turns.jsonl
tries=0
while [ ! -f release-first-turn ]; do
    tries=$((tries+1))
    [ "$tries" -lt 3000 ] || exit 4
    sleep 0.01
done
printf '%s\n' '{"type":"system","subtype":"init"}'
sleep 30
"#;

fn first_turns(root: &Path) -> usize {
    std::fs::read_to_string(root.join("first-turns.jsonl"))
        .map(|text| text.lines().count())
        .unwrap_or(0)
}

/// Starts `start --request-id ID` without waiting for its answer.
fn start_in_background(env: &crate::Fixture, root: &Path, id: &str) -> std::process::Child {
    let mut command = env.command();
    as_agent(env, &mut command);
    command
        .args([
            "--json",
            "--request-id",
            id,
            "start",
            "Plan the release",
            "--in",
            "claude-code",
            "--cwd",
            root.to_str().unwrap(),
        ])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap()
}

fn wait_for(what: &str, mut ready: impl FnMut() -> bool) {
    let until = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while !ready() {
        assert!(std::time::Instant::now() < until, "{what} never happened");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

fn kill_daemon(daemon: &mut super::Daemon) {
    daemon.kill().unwrap();
    daemon.wait().unwrap();
}

/// The start act is accepted before its first turn reaches the harness. The
/// daemon dies after the harness took the turn and before it answered: the
/// restarted daemon holds the accepted first turn with no outcome, and the
/// same request repeats that record as `unknown` (a degraded reply, exit 5)
/// with no second turn and no second session (session-control.md, Start).
#[test]
fn a_start_retried_after_a_crash_before_its_answer_submits_no_second_turn() {
    let root = tempfile::tempdir().unwrap();
    let (env, mut daemon) = fixture(root.path(), "claude", FIRST_TURN_HARNESS);
    let mut first = start_in_background(&env, root.path(), "morrow-start");
    wait_for("the first turn", || first_turns(root.path()) == 1);
    kill_daemon(&mut daemon);
    first
        .wait()
        .expect("first client exited after daemon shutdown");
    let _daemon: crate::cli::Daemon = start_daemon_with(&env, env.command());

    let retried = cli(
        &env,
        &[
            "--json",
            "--request-id",
            "morrow-start",
            "start",
            "Plan the release",
            "--in",
            "claude-code",
            "--cwd",
            root.path().to_str().unwrap(),
        ],
    );
    assert_eq!(retried.status.code(), Some(5), "{retried:?}");
    let reply = json(&retried);
    assert_eq!(reply["delivery"], "morrow-start", "{reply}");
    assert_eq!(reply["outcome"], "unknown", "{reply}");
    assert!(
        reply["note"]
            .as_str()
            .unwrap()
            .starts_with("accepted and handed toward the harness, but no outcome was recorded"),
        "{reply}"
    );
    std::fs::write(root.path().join("release-first-turn"), "").unwrap();
    assert_eq!(first_turns(root.path()), 1);
    let rows = query_rows(
        &env,
        &[
            "--json",
            "deliveries where event:first_turn",
            "--fields",
            "id,recipient",
        ],
    )["rows"]
        .clone();
    assert_eq!(rows.as_array().unwrap().len(), 1, "{rows}");
    assert_eq!(rows[0]["recipient"], reply["session"], "{rows}");
}

/// A start answers only once its outcome is committed: while the archive
/// cannot take the outcome, the caller is not told `delivered`; the daemon
/// dies before it commits, and the retry reports `unknown` and submits
/// nothing (session-control.md, Start).
#[test]
fn a_start_whose_outcome_cannot_commit_is_never_reported_delivered() {
    let root = tempfile::tempdir().unwrap();
    let (env, mut daemon) = fixture(root.path(), "claude", FIRST_TURN_HARNESS);
    let first = start_in_background(&env, root.path(), "morrow-lost");
    wait_for("the first turn", || first_turns(root.path()) == 1);
    // The outcome cannot commit while this connection holds the write lock.
    let mut archive =
        rusqlite::Connection::open(env.archive().join("archive/authored.db")).unwrap();
    let locked = archive
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
        .unwrap();
    std::fs::write(root.path().join("release-first-turn"), "").unwrap();
    std::thread::sleep(std::time::Duration::from_millis(200));
    kill_daemon(&mut daemon);
    let answered = first.wait_with_output().unwrap();
    assert_ne!(answered.status.code(), Some(0), "{answered:?}");
    assert!(
        !String::from_utf8_lossy(&answered.stdout).contains("\"delivered\""),
        "{answered:?}"
    );
    drop(locked);
    let _daemon: crate::cli::Daemon = start_daemon_with(&env, env.command());

    let retried = cli(
        &env,
        &[
            "--json",
            "--request-id",
            "morrow-lost",
            "start",
            "Plan the release",
            "--in",
            "claude-code",
            "--cwd",
            root.path().to_str().unwrap(),
        ],
    );
    assert_eq!(retried.status.code(), Some(5), "{retried:?}");
    assert_eq!(json(&retried)["outcome"], "unknown");
    assert_eq!(first_turns(root.path()), 1);
}

/// A tool-result hook event of a running Claude Code session, optionally
/// from inside one of its subagents; returns what the hook printed.
fn tool_result(env: &crate::Fixture, root: &Path, agent: Option<&str>) -> String {
    let mut payload = json!({
        "session_id": "s1",
        "cwd": root,
        "hook_event_name": "PostToolUse",
        "tool_name": "Bash",
        "tool_input": {"command": "true"},
        "tool_response": {"stdout": "", "stderr": ""},
        "tool_use_id": "t1",
    });
    if let Some(agent) = agent {
        payload["agent_id"] = json!(agent);
        payload["agent_type"] = json!("implementer");
    }
    String::from_utf8(claude_code_hook(env, "PostToolUse", &payload).stdout).unwrap()
}

/// A session with no subagents takes its mail at its next tool result, and
/// only once.
#[test]
fn a_session_without_subagents_takes_its_mail_once() {
    let root = tempfile::tempdir().unwrap();
    let (env, _daemon) = fixture(root.path(), "claude", "#!/bin/sh\nexit 99\n");
    let delivery = message_waiting_for_s1(root.path(), &env);
    let printed = tool_result(&env, root.path(), None);
    assert!(
        printed.contains(&format!("delivery:{delivery}")),
        "{printed}"
    );
    assert_eq!(tool_result(&env, root.path(), None), "");
    assert_eq!(
        delivery_outcome(&env, &delivery),
        json!([{"id": delivery, "outcome": "delivered"}])
    );
}

/// One Claude Code hook event of s1 whose transcript is `transcript`;
/// returns what the hook printed.
fn hook_with_transcript(
    env: &crate::Fixture,
    root: &Path,
    event: &str,
    transcript: &Path,
    agent: Option<&str>,
) -> String {
    let mut payload = json!({
        "session_id": "s1",
        "cwd": root,
        "hook_event_name": event,
        "transcript_path": transcript,
        "tool_name": "Bash",
        "tool_input": {"command": "true"},
        "tool_response": {"stdout": "", "stderr": ""},
        "tool_use_id": "t1",
    });
    if let Some(agent) = agent {
        payload["agent_id"] = json!(agent);
        payload["agent_type"] = json!("implementer");
    }
    String::from_utf8(claude_code_hook(env, event, &payload).stdout).unwrap()
}

fn append(path: &Path, line: &str) {
    use std::io::Write as _;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .unwrap();
    writeln!(file, "{line}").unwrap();
}

/// A message handed to the session's hook is `delivered`; once its
/// reference appears in the session's own transcript after the hand-over,
/// a later hook event waits for the daemon to commit `in_conversation`
/// (agent-context.md, Deliveries). A reference that appears only in a
/// subagent's transcript is not the session's.
#[test]
fn a_delivery_seen_in_the_recipients_own_transcript_is_in_conversation() {
    let root = tempfile::tempdir().unwrap();
    let (env, _daemon) = fixture(root.path(), "claude", "#!/bin/sh\nexit 99\n");
    let transcripts = root.path().join("transcripts");
    let subagents = transcripts.join("s1/subagents");
    std::fs::create_dir_all(&subagents).unwrap();
    let main = transcripts.join("s1.jsonl");
    let child = subagents.join("agent-a1.jsonl");
    append(
        &main,
        r#"{"type":"user","message":{"content":"Plan the release"}}"#,
    );
    append(
        &child,
        r#"{"type":"user","message":{"content":"Look at one part"}}"#,
    );

    let delivery = message_waiting_for_s1(root.path(), &env);
    let printed = hook_with_transcript(&env, root.path(), "PostToolUse", &main, None);
    assert!(
        printed.contains(&format!("delivery:{delivery}")),
        "{printed}"
    );
    let outcome = || delivery_outcome(&env, &delivery)[0]["outcome"].clone();
    assert_eq!(outcome(), "delivered");

    let context = serde_json::from_str::<Value>(printed.trim()).unwrap()["hookSpecificOutput"]
        ["additionalContext"]
        .as_str()
        .unwrap()
        .to_owned();
    // The context in a subagent's transcript, then an event of the
    // subagent and one of s1 itself: neither is evidence for s1.
    append(
        &child,
        &json!({"type": "attachment", "attachment": {"type": "hook_additional_context",
            "content": [&context]}})
        .to_string(),
    );
    hook_with_transcript(&env, root.path(), "PreToolUse", &main, Some("a1"));
    hook_with_transcript(&env, root.path(), "PreToolUse", &main, None);
    assert_eq!(outcome(), "delivered");

    // A peer turn is the wrong route for a hook delivery. An attachment
    // attributed to another native session is not evidence either.
    append(
        &main,
        &json!({"type":"user","sessionId":"s1",
        "origin":{"kind":"peer","verifiedPeerPid":42,"body":context}})
        .to_string(),
    );
    append(
        &main,
        &json!({"type":"attachment","sessionId":"s2",
        "attachment":{"type":"hook_additional_context","content":[&context]}})
        .to_string(),
    );
    hook_with_transcript(&env, root.path(), "PreToolUse", &main, None);
    assert_eq!(outcome(), "delivered");

    // The harness writes the hook's context into s1's transcript.
    append(
        &main,
        &json!({"type": "attachment", "attachment": {"type": "hook_additional_context",
            "content": [&context]}})
        .to_string(),
    );
    hook_with_transcript(&env, root.path(), "PreToolUse", &main, None);
    assert_eq!(outcome(), "in_conversation");
}

pub(super) fn delivery_feed(env: &crate::Fixture, after: Option<&str>) -> (String, Vec<String>) {
    let mut args = vec!["--json", "dev", "feed"];
    if let Some(after) = after {
        args.extend(["--after", after]);
    }
    let out = super::cli(env, &args);
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    let lines: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect();
    let position = lines
        .iter()
        .find_map(|line| {
            line.pointer("/position")
                .filter(|_| line["type"] == "complete")
                .and_then(Value::as_str)
        })
        .unwrap_or_else(|| panic!("no complete line in {lines:?}"))
        .to_owned();
    let deliveries: Vec<String> = lines
        .iter()
        .filter(|line| line["type"] == "change" && line["change"]["kind"] == "delivery")
        .map(|line| line["change"]["ref"].as_str().unwrap().to_owned())
        .collect();
    (position, deliveries)
}

/// Deliveries are changes on the archive side of the change feed: a
/// program following it by position sees a message when it is recorded and
/// again when its outcome changes (operations.md, The change feed).
#[test]
fn the_change_feed_carries_deliveries_and_their_outcomes() {
    let root = tempfile::tempdir().unwrap();
    let (env, _daemon) = fixture(root.path(), "claude", "#!/bin/sh\nexit 99\n");
    let feed = |after: Option<&str>| delivery_feed(&env, after);
    let (before, _) = feed(None);
    let delivery = message_waiting_for_s1(root.path(), &env);
    let (recorded, changed) = feed(Some(&before));
    assert!(changed.contains(&delivery), "{changed:?}");
    let (_, unchanged) = feed(Some(&recorded));
    assert!(!unchanged.contains(&delivery), "{unchanged:?}");
    tool_result(&env, root.path(), None);
    assert_eq!(
        delivery_outcome(&env, &delivery),
        json!([{"id": delivery, "outcome": "delivered"}])
    );
    let (_, after_outcome) = feed(Some(&recorded));
    assert!(after_outcome.contains(&delivery), "{after_outcome:?}");
}

/// A command line with no terminal and no harness behind it (a script)
/// starts no session, while the same command from an identified local
/// agent session does (session-control.md, who may wake a session).
#[test]
fn a_script_starts_no_session() {
    let root = tempfile::tempdir().unwrap();
    let (env, _daemon) = fixture(root.path(), "claude", "#!/bin/sh\nexit 3\n");
    let args = ["--json", "start", "Plan the release", "--in", "claude-code"];
    let script = super::cli(&env, &args);
    assert_eq!(script.status.code(), Some(3), "{script:?}");
    let refused = json(&script);
    assert_eq!(refused["error"]["kind"], "refused", "{refused}");
    assert!(
        refused["error"]["message"]
            .as_str()
            .unwrap()
            .starts_with("unsupported: waking or starting a session is for"),
        "{refused}"
    );
    // The agent's start gets as far as the harness, which exits.
    assert_eq!(cli(&env, &args).status.code(), Some(4));
}

/// A fixture's processes find by name only the tools it lists and the
/// harnesses it stands in for. Starting a harness with no stand-in fails as
/// not found: it can never reach a harness installed on the host, with its
/// real sessions and quota. A change that lets the host's `PATH` in makes
/// this start succeed, or fail some other way, on a host that has `codex`.
#[test]
fn a_harness_the_fixture_does_not_stand_in_for_is_not_found() {
    let root = tempfile::tempdir().unwrap();
    // The stand-in is for `claude`; `codex` has none.
    let (env, _daemon) = fixture(root.path(), "claude", "#!/bin/sh\nexit 0\n");
    for tool in ["claude", "codex", "gemini"] {
        assert!(
            !env.tools().join(tool).exists(),
            "{tool} is among the fixture's tools"
        );
    }
    let out = cli(&env, &["--json", "start", "Begin", "--in", "codex"]);
    assert_eq!(out.status.code(), Some(4), "{out:?}");
    let error = &json(&out)["error"];
    assert_eq!(error["kind"], "io", "{out:?}");
    assert_eq!(
        error["message"],
        "codex_app_server: No such file or directory (os error 2)"
    );
}

/// A send naming one ended session alone resumes it: the harness's own
/// headless resume runs once, in the session's recorded directory, with the
/// message; a repeat of the request repeats the record and runs nothing
/// (session-control.md, send).
#[test]
fn a_send_to_an_ended_session_alone_resumes_it_once() {
    let root = tempfile::tempdir().unwrap();
    let checkout = root.path().join("checkout");
    std::fs::create_dir(&checkout).unwrap();
    let log = root.path().join("resumed.log");
    let script = format!(
        "#!/bin/sh\nprintf '%s|%s\\n' \"$PWD\" \"$*\" >> '{}'\n",
        log.display()
    );
    let (env, _daemon) = fixture(root.path(), "claude", &script);
    let id = "0199a1b2-3c4d-7e8f-9012-345678901234";
    let mut message: Value = serde_json::from_str(&line("u2", id, "Plan the otter")).unwrap();
    message["cwd"] = json!(checkout);
    std::fs::write(
        env.sandbox()
            .home()
            .join(format!(".claude/projects/-morrow/{id}.jsonl")),
        format!("{message}\n"),
    )
    .unwrap();
    wait_status(&env, |status| status["store"]["messages"] == 2);
    let send = || {
        let out = cli(
            &env,
            &[
                "--json",
                "--request-id",
                "resume-once",
                &format!("session:claude-code:{id}"),
                "send",
                "continue the otter",
            ],
        );
        let value = json(&out);
        step(&value)["reached"][0]["deliveries"][0].clone()
    };
    let row = send();
    assert_eq!(row["channel"], "resume", "{row}");
    assert_ne!(row["outcome"], "not_sent", "{row}");
    // The log also holds the daemon's `--version` probes; a resume run's
    // text spans several lines after its arguments.
    let prefix = format!(
        "{}|--resume={id} -p -- ",
        checkout.canonicalize().unwrap().display()
    );
    let runs = || {
        let log = std::fs::read_to_string(&log).unwrap_or_default();
        let resumed = log.matches(&prefix).count();
        (log, resumed)
    };
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while runs().1 == 0 {
        assert!(
            std::time::Instant::now() < deadline,
            "no resume run: {row}\n{}",
            runs().0
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let (text, _) = runs();
    assert!(text.contains("continue the otter"), "{text}");
    let repeated = send();
    assert_eq!(repeated["delivery"], row["delivery"], "{repeated}");
    assert_eq!(runs().1, 1, "{}", runs().0);
}

#[test]
fn cli_and_mcp_reach_a_standalone_codex_hook_once_each() {
    let root = tempfile::tempdir().unwrap();
    let (env, _daemon) = fixture(root.path(), "codex", "#!/bin/sh\nexit 99\n");
    let hook = |event: &str| {
        let payload = json!({"session_id":"standalone","cwd":root.path(),"hook_event_name":event,
            "tool_name":"shell","tool_input":{"command":"true"},"tool_use_id":"tool"});
        String::from_utf8(run_hook(&env, "codex", event, &payload).stdout).unwrap()
    };
    hook("PreToolUse");
    let target = "session:codex:standalone";
    let sent = cli(&env, &["--json", target, "send", "first handoff"]);
    assert!(sent.status.success(), "{sent:?}");
    let row = step(&json(&sent))["reached"][0]["deliveries"][0].clone();
    assert_eq!(row["channel"], "hook", "{row}");
    assert_eq!(row["outcome"], "prepared", "{row}");
    let first = hook("PostToolUse");
    assert_eq!(first.matches("first handoff").count(), 1, "{first}");
    let mut mcp = super::query_surfaces::Mcp::start(&env);
    let reply = mcp.request(
        "tools/call",
        json!({"name":"polylogue_act","arguments":{"arguments":{
        "selection":target,"steps":[{"verb":"send","text":"second handoff"}]},"format":"json"}}),
    );
    assert_ne!(reply["result"]["isError"], true, "{reply}");
    let second = hook("PostToolUse");
    assert_eq!(
        second.matches("second handoff").count(),
        1,
        "{second} {reply}"
    );
    assert!(!second.contains("first handoff"));
    assert!(!hook("PostToolUse").contains("handoff"));
}
