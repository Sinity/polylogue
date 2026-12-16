use super::*;

#[test]
fn resume_runs_each_harness_command() {
    let id = "7f3a2c10-0001-4000-8000-000000000001";
    let s = SessionId::parse(&format!("claude-code:{id}")).unwrap();
    let c = harness_resume(&s, Some("/workspace/project x/repo"), Reopen::Session)
        .unwrap()
        .unwrap();
    assert_eq!(
        (c.program.as_str(), c.args.as_slice(), c.cwd.as_deref()),
        (
            "claude",
            &[format!("--resume={id}")][..],
            Some("/workspace/project x/repo")
        )
    );
    let c = harness_resume(
        &SessionId::parse(&format!("codex:{id}")).unwrap(),
        None,
        Reopen::Session,
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        (c.program.as_str(), c.args.as_slice(), c.cwd.as_deref()),
        (
            "codex",
            &["resume".to_owned(), "--".to_owned(), id.to_owned()][..],
            None
        )
    );
    let c = harness_resume(
        &SessionId::parse(&format!("gemini-cli:{id}")).unwrap(),
        None,
        Reopen::Session,
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        (c.program.as_str(), c.args.as_slice(), c.cwd.as_deref()),
        ("gemini", &[format!("--resume={id}")][..], None)
    );
    // An ID from an imported file that is not the harness's own form gets
    // no command, and says why.
    for hostile in [
        "claude-code:--settings={}",
        "codex:--config=x",
        "codex:0199",
        "gemini-cli:latest",
        "gemini-cli:5",
    ] {
        let s = SessionId::parse(hostile).unwrap();
        assert!(
            harness_resume(&s, Some("/w"), Reopen::Session).is_err(),
            "{hostile}"
        );
        assert!(unsafe_native_id(&s).is_some(), "{hostile}");
    }
    // A session with no resume command of its own is not an unsafe ID: a
    // Claude Code subagent resumes through its main session, and Hermes has
    // no resume command.
    for none in [
        "claude-code:agent-a1",
        "claude-code:7f3a2c10-0002~side-1",
        "hermes:20260506_061005_d5a35b@profile-default",
        "chatgpt:abc",
    ] {
        let s = SessionId::parse(none).unwrap();
        assert_eq!(
            harness_resume(&s, None, Reopen::Session),
            Ok(None),
            "{none}"
        );
        assert!(unsafe_native_id(&s).is_none(), "{none}");
    }
}

#[test]
fn resume_fork_uses_harness_fork() {
    let id = "7f3a2c10-0001-4000-8000-000000000001";
    let fork = |origin: &str| {
        harness_resume(
            &SessionId::parse(&format!("{origin}:{id}")).unwrap(),
            Some("/w"),
            Reopen::Fork,
        )
    };
    let c = fork("claude-code").unwrap().unwrap();
    assert_eq!(
        (c.program.as_str(), c.args.as_slice(), c.cwd.as_deref()),
        (
            "claude",
            &[format!("--resume={id}"), "--fork-session".to_owned()][..],
            Some("/w")
        )
    );
    let c = fork("codex").unwrap().unwrap();
    assert_eq!(
        (c.program.as_str(), c.args.as_slice()),
        (
            "codex",
            &["fork".to_owned(), "--".to_owned(), id.to_owned()][..]
        )
    );
    // Gemini CLI has no fork of its own: no command, and not an unsafe ID.
    assert_eq!(fork("gemini-cli"), Ok(None));
    // A hostile ID is refused for a fork as for a resume.
    let hostile = SessionId::parse("claude-code:--settings={}").unwrap();
    assert!(harness_resume(&hostile, Some("/w"), Reopen::Fork).is_err());
}

#[test]
fn resume_uses_launch_directory_not_last_used() {
    const S1: &str = "7f3a2c10-0001-4000-8000-000000000001";
    let home = polylogue_testkit::ClaudeHome::new();
    let record = |uuid: &str, cwd: &str| {
        format!(
            "{}\n",
            serde_json::json!({
                "type": "user", "uuid": uuid, "sessionId": S1, "cwd": cwd,
                "timestamp": "2026-03-01T10:00:00Z",
                "message": {"role": "user", "content": uuid}
            })
        )
    };
    home.append(
        &format!("{S1}.jsonl"),
        &(record("u1", "/home/op/launch") + &record("u2", "/home/op/launch/crates/sub")),
    );
    let session = SessionId::parse(&format!("claude-code:{S1}")).unwrap();
    let directory = |home: &polylogue_testkit::ClaudeHome| {
        let (mut engine, _lock) = home.engine(64 << 20);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{pass:?}");
        let reads = home.reads();
        let reader = reads.reader().unwrap();
        let last = reader
            .session(&session)
            .unwrap()
            .unwrap()
            .cwd
            .last()
            .cloned();
        let plan = plan(&reader, &session, Reopen::Session).unwrap();
        (plan.harness_command.unwrap().cwd, last)
    };
    // The last directory used stays recorded; resume uses the launch one.
    assert_eq!(
        directory(&home),
        (
            Some("/home/op/launch".to_owned()),
            Some("/home/op/launch/crates/sub".to_owned())
        )
    );
    // A relocation by the tool moves where the session resumes.
    home.append(
        &format!("{S1}.jsonl"),
        &format!(
            "{}\n{}",
            serde_json::json!({"type": "relocated", "sessionId": S1,
                               "relocatedCwd": "/home/op/moved",
                               "timestamp": "2026-03-01T10:01:00Z"}),
            record("u3", "/home/op/moved/crates/sub")
        ),
    );
    assert_eq!(
        directory(&home),
        (
            Some("/home/op/moved".to_owned()),
            Some("/home/op/moved/crates/sub".to_owned())
        )
    );
}
