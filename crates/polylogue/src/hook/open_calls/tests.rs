use super::*;
use command_surface::{Via, author_of};
use serde_json::json;
use std::io::Write;

fn caller_details(tool: Option<&str>) -> CallerEvidence {
    CallerEvidence {
        harness: Harness::new("claude-code"),
        session: AgentSession::parse("claude-code:stale-startup"),
        harness_pid: Some(17),
        tool_call_id: tool.map(str::to_owned),
        ..Default::default()
    }
}
fn append(path: &std::path::Path, event: serde_json::Value) {
    let mut output = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .unwrap();
    serde_json::to_writer(&mut output, &event).unwrap();
    output.write_all(b"\n").unwrap();
}
fn event(kind: &str, session: &str, tool: Option<&str>, agent: Option<&str>) -> serde_json::Value {
    json!({"harness_pid":17,"at_ns":now_ns(),"provider":"claude-code","event":kind,"session_id":session,"payload":{"tool_use_id":tool,"agent_id":agent,"tool_name":"Bash","tool_input":{"command":"polylogue status"}}})
}
/// Now, as a hook records it: on a host where PID 17 runs, a line without
/// its start time must be later than that process's start to be its.
fn now_ns() -> String {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos()
        .to_string()
}

#[test]
fn an_unreadable_spool_cannot_attribute_an_mcp_write_to_the_startup_session() {
    let directory = tempfile::tempdir().unwrap();
    let pid = std::process::id();
    let path = spool::path(directory.path(), &ProcessKey::for_pid(pid));
    std::fs::create_dir_all(path).unwrap();
    let registry = OpenCalls::new(directory.path().into());
    let mut caller = caller_details(Some("read"));
    caller.harness_pid = Some(pid);
    let author = registry.author(&caller, Via::Mcp);
    assert!(author.session.is_none());
    assert_eq!(author.authorship.author.to_string(), "agent:claude-code");
}

#[test]
fn a_persistent_mcp_connection_follows_the_latest_start_of_its_parent() {
    let directory = tempfile::tempdir().unwrap();
    let pid = std::process::id();
    let key = ProcessKey::for_pid(pid);
    let path = spool::path(directory.path(), &key);
    let registry = OpenCalls::new(directory.path().into());
    let mut caller = caller_details(None);
    caller.harness_pid = Some(pid);
    let observe = |kind, session| {
        let mut row = event(kind, session, None, None);
        row["harness_pid"] = json!(pid);
        row["harness_start"] = json!(key.start());
        append(&path, row);
    };
    for session in ["first", "resumed"] {
        observe("SessionStart", session);
        let author = registry.author(&caller, Via::Mcp);
        assert_eq!(
            author.session,
            AgentSession::parse(&format!("claude-code:{session}"))
        );
        assert_eq!(
            author.authorship.author.to_string(),
            format!("agent:claude-code:{session}")
        );
        assert!(author.hook.is_none());
    }
    observe("SessionEnd", "resumed");
    assert!(registry.author(&caller, Via::Mcp).session.is_none());
}

#[test]
fn caller_tool_call_selects_the_worker_session() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("17.ndjson");
    let registry = OpenCalls::new(directory.path().into());
    append(&path, event("SessionStart", "resumed", None, None));
    append(
        &path,
        event(
            "PreToolUse",
            "resumed",
            Some("call-one"),
            Some("worker-one"),
        ),
    );
    append(
        &path,
        event(
            "PreToolUse",
            "resumed",
            Some("call-two"),
            Some("worker-two"),
        ),
    );
    let caller = caller_details(Some("call-two"));
    let selected = registry.identity(&caller).unwrap();
    let accepted = author_of(&caller, Via::Mcp, Some(&selected));
    assert_eq!(
        accepted.author.to_string(),
        "agent:claude-code:agent-worker-two"
    );
    let caller = caller_details(None);
    assert!(registry.identity(&caller).is_none());
    append(
        &path,
        event("PostToolUse", "resumed", Some("call-two"), None),
    );
    assert!(
        registry.identity(&caller).is_none(),
        "a unique remaining call does not identify the caller"
    );
    assert!(
        registry
            .identity(&caller_details(Some("call-two")))
            .is_none()
    );
    let session_only = CallerEvidence {
        session: AgentSession::parse("claude-code:explicit-session"),
        ..caller
    };
    assert_eq!(
        author_of(&session_only, Via::Cli, None).author.to_string(),
        "agent:claude-code:explicit-session"
    );
}

#[test]
fn partial_hook_record_is_observed_only_after_its_newline_and_file_replacement_resets_identity() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("17.ndjson");
    let registry = OpenCalls::new(directory.path().into());
    let caller = caller_details(Some("call-one"));
    let next = serde_json::to_vec(&event("PreToolUse", "first", Some("call-one"), None)).unwrap();
    let mut output = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .unwrap();
    output.write_all(&next).unwrap();
    assert!(registry.identity(&caller).is_none());
    output.write_all(b"\n").unwrap();
    assert_eq!(
        registry.identity(&caller).unwrap().session.to_string(),
        "claude-code:first"
    );
    let replacement = directory.path().join("replacement");
    append(
        &replacement,
        event("PreToolUse", "replacement", Some("other-call"), None),
    );
    std::fs::rename(&replacement, &path).unwrap();
    assert!(registry.identity(&caller).is_none());
    assert_eq!(
        registry
            .identity(&caller_details(Some("other-call")))
            .unwrap()
            .session
            .to_string(),
        "claude-code:replacement"
    );
}

#[test]
fn a_reused_pid_never_applies_another_harnesses_hook_identity() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("17.ndjson");
    let registry = OpenCalls::new(directory.path().into());
    append(&path, event("PreToolUse", "old", Some("call-one"), None));
    assert!(
        registry
            .identity(&caller_details(Some("call-one")))
            .is_some()
    );
    let caller = CallerEvidence {
        harness: Harness::new("codex"),
        harness_pid: Some(17),
        tool_call_id: Some("call-one".into()),
        ..Default::default()
    };
    assert!(registry.identity(&caller).is_none());
}

#[test]
fn a_torn_last_line_preserves_open_call_attribution() {
    let directory = tempfile::tempdir().unwrap();
    let key = spool::ProcessKey::Identified {
        boot: "boot-test".into(),
        pid: 17,
        start: 100,
    };
    let registry = OpenCalls::new(directory.path().into());
    let caller = caller_details(Some("call"));

    let mut start = event("PreToolUse", "old", Some("call"), Some("old-worker"));
    start["at_ns"] = json!("100");
    start["harness_start"] = json!(100);
    spool::append(directory.path(), &key, format!("{start}\n").as_bytes()).unwrap();
    assert_eq!(
        registry
            .identity_for_key(&key, &caller)
            .unwrap()
            .session
            .native
            .as_str(),
        "agent-old-worker"
    );

    // A large (> 64 KiB) event continues the same file.
    let mut large = event("Notification", "old", None, None);
    large["at_ns"] = json!("200");
    large["harness_start"] = json!(100);
    large["payload"]["body"] = json!("x".repeat(80 << 10));
    spool::append(directory.path(), &key, format!("{large}\n").as_bytes()).unwrap();
    assert_eq!(
        registry
            .identity_for_key(&key, &caller)
            .unwrap()
            .session
            .native
            .as_str(),
        "agent-old-worker"
    );

    // Simulate a torn last line in the new spool, followed by a clean PostToolUse.
    {
        use std::io::Write as _;
        let mut f = std::fs::OpenOptions::new()
            .append(true)
            .open(spool::path(directory.path(), &key))
            .unwrap();
        f.write_all(b"{\"event\":\"Notification\",\"torn\":")
            .unwrap();
    }
    let mut finished = event("PostToolUse", "old", Some("call"), None);
    finished["at_ns"] = json!("300");
    finished["harness_start"] = json!(100);
    spool::append(directory.path(), &key, format!("{finished}\n").as_bytes()).unwrap();
    assert!(registry.identity_for_key(&key, &caller).is_none());

    // A new call opened after recovery is visible on both warm and cold readers.
    let mut reopened = event("PreToolUse", "new", Some("call"), Some("new-worker"));
    reopened["at_ns"] = json!("400");
    reopened["harness_start"] = json!(100);
    spool::append(directory.path(), &key, format!("{reopened}\n").as_bytes()).unwrap();
    for installed in [registry, OpenCalls::new(directory.path().into())] {
        assert_eq!(
            installed
                .identity_for_key(&key, &caller)
                .unwrap()
                .session
                .native
                .as_str(),
            "agent-new-worker"
        );
    }
}

#[test]
fn pid_reuse_with_different_start_time_never_inherits_prior_open_calls() {
    let directory = tempfile::tempdir().unwrap();
    let old_key = spool::ProcessKey::Identified {
        boot: "boot-reuse".into(),
        pid: 17,
        start: 100,
    };
    let new_key = spool::ProcessKey::Identified {
        boot: "boot-reuse".into(),
        pid: 17,
        start: 200,
    };
    let registry = OpenCalls::new(directory.path().into());
    let caller = caller_details(Some("call"));

    let mut old = event("PreToolUse", "old-sess", Some("call"), Some("old-agent"));
    old["at_ns"] = json!("100");
    old["harness_start"] = json!(100);
    append(
        &spool::path(directory.path(), &spool::ProcessKey::Fallback(17)),
        old.clone(),
    );
    spool::append(directory.path(), &old_key, format!("{old}\n").as_bytes()).unwrap();

    assert_eq!(
        registry
            .identity_for_key(&old_key, &caller)
            .unwrap()
            .session
            .native
            .as_str(),
        "agent-old-agent"
    );
    // Reused PID with a new start time must not see the prior process's open call.
    assert!(registry.identity_for_key(&new_key, &caller).is_none());

    // Once the new process opens its own call, it resolves only its own session.
    let mut fresh = event("PreToolUse", "new-sess", Some("call"), Some("new-agent"));
    fresh["at_ns"] = json!("200");
    fresh["harness_start"] = json!(200);
    spool::append(directory.path(), &new_key, format!("{fresh}\n").as_bytes()).unwrap();
    assert_eq!(
        registry
            .identity_for_key(&new_key, &caller)
            .unwrap()
            .session
            .native
            .as_str(),
        "agent-new-agent"
    );
}

/// A Codex subagent's tool call is the subagent thread's own: Codex names a
/// subagent's session by its thread ID, which the hook's `agent_id` carries.
#[test]
fn a_codex_subagent_call_is_the_subagent_threads() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("17.ndjson");
    let registry = OpenCalls::new(directory.path().into());
    append(
        &path,
        json!({"harness_pid":17,"at_ns":now_ns(),"provider":"codex","event":"PreToolUse","session_id":"parent-thread",
            "payload":{"tool_use_id":"call-one","agent_id":"child-thread"}}),
    );
    let caller = CallerEvidence {
        harness: Harness::new("codex"),
        session: AgentSession::parse("codex:parent-thread"),
        harness_pid: Some(17),
        tool_call_id: Some("call-one".into()),
        ..Default::default()
    };
    let selected = registry.identity(&caller).unwrap();
    assert_eq!(
        author_of(&caller, Via::Mcp, Some(&selected))
            .author
            .to_string(),
        "agent:codex:child-thread"
    );
}

/// A tool call whose session no rule decides (a subagent of a harness with
/// no subagent rule) names the agent of its harness, session unknown: never
/// the parent session its process started under, never the operator, and
/// `self` names no session (annotations.md, authorship).
#[test]
fn an_undecided_subagent_call_is_the_harnesss_agent_and_not_its_parents() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("17.ndjson");
    let registry = OpenCalls::new(directory.path().into());
    for (provider, parent, event) in [("gemini-cli", "gemini-cli:p1", "BeforeTool")] {
        append(
            &path,
            json!({"harness_pid":17,"at_ns":now_ns(),"provider":provider,"event":event,"session_id":"p1",
                "payload":{"tool_use_id":"t9","agent_id":"sub1"}}),
        );
        for (via, terminal) in [(Via::Mcp, false), (Via::Cli, true), (Via::Web, false)] {
            let caller = CallerEvidence {
                harness: Harness::new(provider),
                session: AgentSession::parse(parent),
                harness_pid: Some(17),
                tool_call_id: Some("t9".into()),
                controlling_terminal: terminal,
                process_identified: true,
                ..Default::default()
            };
            let call = crate::operation::Caller::from_peer(
                &crate::wake::Checks {
                    calling_process: None,
                    registry: std::path::Path::new("/nonexistent"),
                    host: &crate::inbox::Host::this(),
                    calls: &registry,
                },
                &caller,
                via,
                polylogue_store::cancellation::Cancellation::default(),
            );
            assert_eq!(
                call.authorship.author.to_string(),
                format!("agent:{provider}"),
                "{provider} over {via:?}"
            );
            assert_eq!(call.calling_session, None, "{provider} over {via:?}");
        }
    }
}

/// A hook that could not identify its process writes to the PID's fallback
/// spool. Such an event joins an identified process only when it was
/// recorded after that process started.
#[test]
fn an_unidentified_event_from_before_the_process_started_is_not_its() {
    let directory = tempfile::tempdir().unwrap();
    let key = spool::ProcessKey::Identified {
        boot: "boot-fallback".into(),
        pid: 17,
        start: 200,
    };
    let fallback = spool::path(directory.path(), &spool::ProcessKey::Fallback(17));
    let caller = caller_details(Some("call"));
    let mut earlier = event("PreToolUse", "old-sess", Some("call"), Some("old-agent"));
    earlier["at_ns"] = json!("100");
    append(&fallback, earlier);
    assert!(
        OpenCalls::new(directory.path().into())
            .identity_for_key(&key, &caller)
            .is_none()
    );

    let started = crate::live_events::started_ns(200).expect("this host reports its boot time");
    let mut later = event("PreToolUse", "new-sess", Some("later"), Some("new-agent"));
    later["at_ns"] = json!((started + 1).to_string());
    append(&fallback, later);
    let caller = caller_details(Some("later"));
    assert_eq!(
        OpenCalls::new(directory.path().into())
            .identity_for_key(&key, &caller)
            .unwrap()
            .session
            .native
            .as_str(),
        "agent-new-agent"
    );
}

/// A command line run from a Claude Code subagent's shell carries no
/// tool-call ID and the parent session's variables. Its command, read from
/// the harness's shell, names the subagent whose open Bash call runs it;
/// when two open calls run the same command, nothing tells them apart and
/// the parent session stays the author.
#[test]
fn a_subagent_command_line_is_the_subagents_by_its_command() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("17.ndjson");
    let registry = OpenCalls::new(directory.path().into());
    let call = |tool: &str, agent: Option<&str>, name: &str, input: serde_json::Value| {
        json!({"harness_pid":17,"at_ns":now_ns(),"provider":"claude-code","event":"PreToolUse","session_id":"main",
            "payload":{"tool_use_id":tool,"agent_id":agent,"tool_name":name,"tool_input":input}})
    };
    append(&path, event("SessionStart", "main", None, None));
    append(
        &path,
        call(
            "agent-call",
            None,
            "Agent",
            json!({"prompt": "polylogue send"}),
        ),
    );
    append(
        &path,
        call(
            "one",
            Some("first"),
            "Bash",
            json!({"command": "polylogue send a"}),
        ),
    );
    append(
        &path,
        call(
            "two",
            Some("second"),
            "Bash",
            json!({"command": "polylogue send b"}),
        ),
    );
    let by_command = |command: &str| CallerEvidence {
        session: AgentSession::parse("claude-code:main"),
        tool_command: Some(command.into()),
        ..caller_details(None)
    };
    let author = |command: &str| {
        registry
            .author(&by_command(command), Via::Cli)
            .authorship
            .author
            .to_string()
    };
    assert_eq!(author("polylogue send a"), "agent:claude-code:agent-first");
    assert_eq!(author("polylogue send b"), "agent:claude-code:agent-second");
    assert_eq!(
        author("polylogue send"),
        "agent:claude-code:main",
        "the Agent call's input is not a shell command"
    );
    append(
        &path,
        call(
            "three",
            Some("third"),
            "Bash",
            json!({"command": "polylogue send b"}),
        ),
    );
    assert_eq!(author("polylogue send b"), "agent:claude-code:main");
    append(&path, event("PostToolUse", "main", Some("three"), None));
    assert_eq!(author("polylogue send b"), "agent:claude-code:agent-second");
}

#[test]
fn only_the_current_main_session_of_a_live_codex_process_can_take_mail() {
    let dir = tempfile::tempdir().unwrap();
    let calls = OpenCalls::new(dir.path().into());
    let key = ProcessKey::for_pid(std::process::id());
    let path = spool::path(dir.path(), &key);
    let target = polylogue_model::SessionId::parse("codex:main").unwrap();
    let available = || calls.current_hook(&target) == HookPresence::Main;
    let record = json!({"harness_pid":key.pid(),"harness_start":key.start(),"provider":"codex","event":"PreToolUse","session_id":"main","payload":{"session_id":"main"}});
    append(
        &spool::path(dir.path(), &ProcessKey::Fallback(key.pid())),
        record.clone(),
    );
    assert!(!available());
    let fallback = spool::path(dir.path(), &ProcessKey::Fallback(key.pid()));
    std::fs::remove_file(&fallback).unwrap();
    append(&path, record.clone());
    assert!(available());
    let mut context = record.clone();
    context["event"] = json!(polylogue_sources::hook_spool::CONTEXT_EMITTED);
    append(&path, context);
    assert!(available());
    for (field, value) in [
        ("harness_pid", json!(1)),
        ("harness_start", json!(0)),
        ("event", json!("SessionEnd")),
        ("agent_id", json!("child")),
        ("payload", json!({"session_id":"other"})),
    ] {
        let mut bad = record.clone();
        bad[field] = value;
        append(&path, bad);
        assert_eq!(
            calls.current_hook(&target),
            if field == "agent_id" {
                HookPresence::Subagent
            } else {
                HookPresence::Absent
            },
            "{field}"
        );
        append(&path, record.clone());
        assert!(available());
    }
    append(&fallback, record.clone());
    assert!(!available());
    std::fs::remove_file(fallback).unwrap();
    let mut switched = record;
    switched["session_id"] = json!("other");
    switched["payload"]["session_id"] = json!("other");
    append(&path, switched);
    assert!(!available());
    let other = polylogue_model::SessionId::parse("codex:other").unwrap();
    assert_eq!(calls.current_hook(&other), HookPresence::Main);
    std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap()
        .write_all(b"{")
        .unwrap();
    assert_eq!(calls.current_hook(&other), HookPresence::Absent);
}

#[test]
fn untimed_close_stays_after_its_open_in_the_same_spool() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("17.ndjson");
    let registry = OpenCalls::new(dir.path().into());
    append(&path, event("PreToolUse", "s", Some("call"), None));
    let mut close = event("PostToolUse", "s", Some("call"), None);
    close.as_object_mut().unwrap().remove("at_ns");
    append(&path, close);
    assert!(
        registry
            .identity_for_key(&ProcessKey::Fallback(17), &caller_details(Some("call")))
            .is_none()
    );
}

#[test]
fn malformed_hook_line_reports_the_fault_without_its_payload() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("17.ndjson");
    let registry = OpenCalls::new(dir.path().into());
    append(
        &path,
        json!({"event":"PreToolUse","session_id":"private-fixture"}),
    );
    assert!(
        registry
            .identity_for_key(&ProcessKey::Fallback(17), &caller_details(Some("call")))
            .is_none()
    );
    assert!(
        polylogue_store::log::recent(20)
            .iter()
            .any(|r| r.text.contains("invalid hook record for process 17")
                && !r.text.contains("private-fixture"))
    );
}
