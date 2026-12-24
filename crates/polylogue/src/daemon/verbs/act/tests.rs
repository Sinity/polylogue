use crate::test_daemon::{self, Call};
use serde_json::{Value, json};

#[test]
fn send_many_reaches_running_only() {
    let d = test_daemon::start_with_sources_and_workers(
        "running session",
        &|home| {
            std::fs::write(
                home.join(".claude/projects/-p/s2.jsonl"),
                polylogue_testkit::claude_user("u2", "s2", "ended session"),
            )
            .unwrap();
            let spool = test_daemon::engine_config(home.to_owned())
                .spool_dir(polylogue_sources::hook_spool::ORIGIN);
            std::fs::create_dir_all(&spool).unwrap();
            let now = jiff::Timestamp::now().as_nanosecond().to_string();
            let events = [
                json!({"at_ns": now, "event": "PreToolUse", "provider": "claude-code", "session_id": "s1", "payload": {"tool_name": "Read", "tool_input": {"file_path": "/home/op/project/lib.rs"}}}),
                json!({"at_ns": now, "event": "SessionEnd", "provider": "claude-code", "session_id": "s2", "payload": {}}),
            ];
            std::fs::write(
                spool.join("session-events.ndjson"),
                events
                    .iter()
                    .map(|event| format!("{event}\n"))
                    .collect::<String>(),
            )
            .unwrap();
        },
        1,
        2,
    );
    let scoped = Call::new(
        "rows",
        json!({
            "selection": "session:claude-code:s",
            "steps": [{
                "verb": "send", "text": "continue", "hosted_before": "2099-01-01T00:00:00Z"
            }],
        }),
    )
    .answer(&d.daemon);
    let (reply, _) = crate::test_answers::degraded(scoped);
    let row =
        &reply["reply"]["steps"][0]["outcome"]["reply"]["reply"]["reached"][0]["deliveries"][0];
    assert_eq!(row["session"], "claude-code:s");
    assert_eq!(row["reason"]["kind"], "session_missing", "{row}");

    let answer = Call::new(
        "rows",
        json!({
            "references": ["session:claude-code:s1", "session:claude-code:s2"],
            "steps": [{"verb": "send", "text": "read the 'clock' file"}],
        }),
    )
    .id("group-send")
    .answer(&d.daemon);
    assert_eq!(answer.exit_code(), 5);
    let (report, missing) = crate::test_answers::degraded(answer);
    assert_eq!(missing, ["message to claude-code:s2"]);
    let sent = &report["reply"]["steps"][0]["outcome"];
    assert_eq!(sent["status"], "done", "{report}");
    assert_eq!(
        sent["reply"]["reply"]["reached"].as_array().unwrap().len(),
        1
    );
    assert_eq!(
        sent["reply"]["reply"]["reached"][0]["deliveries"][0]["session"],
        "claude-code:s1"
    );
    assert_eq!(
        sent["reply"]["reply"]["reached"][0]["deliveries"][0]["channel"],
        "hook"
    );
    assert_eq!(
        sent["reply"]["reply"]["skipped"],
        json!([{
            "session": "claude-code:s2",
            "reason": {"kind": "session_not_running", "state": "ended"},
            "line": format!("polylogue claude-code:s2 send {}", polylogue_render::shell_quote("read the 'clock' file")),
        }])
    );
    // The skip is part of the accepted act, so a repeat repeats it: the
    // ended recipient's delivery is recorded `not_sent`, and nothing resumed
    // it (session-control.md, Send).
    let listed = crate::test_answers::ok(
        Call::new(
            "rows",
            json!({"selection": "deliveries where recipient:claude-code:s2", "fields": ["outcome"]}),
        )
        .answer(&d.daemon),
    );
    assert_eq!(listed["reply"]["rows"], json!([{"outcome": "not_sent"}]));
    assert_eq!(d.daemon.acts.hosted_sessions().len(), 0);
    // The sender among the targets is left out, and the rest are still a
    // group: the ended session is skipped, never resumed as if named alone.
    let me = polylogue_model::authorship::Authorship {
        author: polylogue_model::Author::Agent(Some(
            polylogue_model::SessionId::parse("claude-code:s1").unwrap(),
        )),
        via: polylogue_model::authorship::Channel::Cli,
    };
    let answer = Call::new(
        "rows",
        json!({
            "references": ["session:claude-code:s1", "session:claude-code:s2"],
            "steps": [{"verb": "send", "text": "pause"}],
        }),
    )
    .id("self-group")
    .authorship(me)
    .answer(&d.daemon);
    let (report, _) = crate::test_answers::degraded(answer);
    let sent = &report["reply"]["steps"][0]["outcome"]["reply"]["reply"];
    assert_eq!(sent["reached"], json!([]), "{report}");
    assert_eq!(sent["skipped"][0]["session"], "claude-code:s2", "{report}");
}

#[test]
fn acts_dry_run_reports_channels_and_permissions() {
    let d = test_daemon::start_with_clock(
        "ended session",
        polylogue_model::WallClock::fixed("2026-03-02T10:00:00Z".parse().unwrap()),
    );
    let report = crate::test_answers::ok(Call::new("rows", json!({
        "selection": "session:claude-code:s1", "dry_run": true,
        "steps": [{"verb": "send", "text": "continue"}, {"verb": "answer", "value": "allow"}, {"verb": "interrupt"}],
    })).id("acts-dry").wake(polylogue_reading::operation::Wake::Operator).answer(&d.daemon));
    let steps = report["reply"]["steps"].as_array().unwrap();
    assert_eq!(
        steps[0]["outcome"]["would"],
        "would send \"continue\" to claude-code:s1: resumed headlessly"
    );
    // A caller that may not wake a session is told so before it sends.
    let refused = crate::test_answers::ok(
        Call::new(
            "rows",
            json!({"selection": "session:claude-code:s1", "dry_run": true,
                "steps": [{"verb": "send", "text": "continue"}]}),
        )
        .id("acts-dry-refused")
        .answer(&d.daemon),
    );
    assert_eq!(
        refused["reply"]["steps"][0]["outcome"]["would"],
        "would send \"continue\" to claude-code:s1: refused: unsupported: waking or starting a session is for the operator's command line and agent sessions on this machine: no calling process was identified"
    );
    assert_eq!(
        steps[1]["outcome"]["would"],
        "would answer allow for claude-code:s1: refused: session_not_live: the session is ended; nothing waits for an answer"
    );
    assert_eq!(
        steps[2]["outcome"]["would"],
        "would interrupt claude-code:s1: refused: session_not_live: the session is ended; no turn runs"
    );
    let deliveries = crate::test_answers::empty(
        Call::new("rows", json!({"selection": "deliveries"})).answer(&d.daemon),
    );
    assert_eq!(deliveries["reply"]["count"], Value::from(0));
}

/// The sender is never its own recipient, and a dry run says so: among
/// several it is left out, alone it is refused.
#[test]
fn a_dry_run_leaves_the_sender_out_as_the_send_does() {
    let d = test_daemon::start("sender in a dry run");
    let me = polylogue_model::authorship::Authorship {
        author: polylogue_model::Author::Agent(Some(
            polylogue_model::SessionId::parse("claude-code:s1").unwrap(),
        )),
        via: polylogue_model::authorship::Channel::Cli,
    };
    let would = |references: &[&str]| {
        let report = crate::test_answers::ok(
            Call::new(
                "rows",
                json!({"references": references, "dry_run": true,
                    "steps": [{"verb": "send", "text": "continue"}]}),
            )
            .id("dry-self")
            .authorship(me.clone())
            .answer(&d.daemon),
        );
        report["reply"]["steps"][0]["outcome"]["would"]
            .as_str()
            .unwrap()
            .to_owned()
    };
    assert_eq!(
        would(&["session:claude-code:s1", "session:claude-code:ghost"]),
        "would send \"continue\" to claude-code:ghost: skipped: session missing"
    );
    assert_eq!(
        would(&["session:claude-code:s1"]),
        "would send \"continue\" to claude-code:s1: refused: the sender is never its own recipient"
    );
}
