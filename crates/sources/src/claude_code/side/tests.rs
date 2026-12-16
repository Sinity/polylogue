use super::*;
use crate::parse::{run, run_document};

fn side(path: &str) -> SideFileKind {
    SideFileKind::from_path(Path::new(path)).unwrap_or_else(|| panic!("{path}"))
}

#[test]
fn paths_name_their_side_file() {
    assert_eq!(
        side("/h/.claude/todos/s1-agent-a2.json"),
        SideFileKind::Todos {
            session: "s1".into(),
            agent: Some("a2".into())
        }
    );
    assert_eq!(
        side("/h/.claude/todos/s1-agent-s1.json"),
        SideFileKind::Todos {
            session: "s1".into(),
            agent: None
        }
    );
    assert_eq!(
        side("/h/.claude/tasks/s1/3.json"),
        SideFileKind::Task {
            session: "s1".into()
        }
    );
    assert_eq!(
        side("/h/.claude/projects/p/s1/subagents/agent-x.meta.json"),
        SideFileKind::Meta {
            stem: "agent-x".into(),
            session: Some("s1".into())
        }
    );
    assert_eq!(
        side("/h/.claude/projects/p/s1/subagents/workflows/r/agent-y.meta.json"),
        SideFileKind::Meta {
            stem: "agent-y".into(),
            session: Some("s1".into())
        }
    );
    assert_eq!(
        side("/h/.claude/jobs/60eac085/state.json"),
        SideFileKind::JobState
    );
    assert_eq!(
        side("/h/.claude/jobs/60eac085/timeline.jsonl"),
        SideFileKind::JobTimeline
    );
    assert_eq!(
        side("/h/.claude/file-history/s1/abc@v2"),
        SideFileKind::FileSnapshot {
            session: "s1".into(),
            name: "abc@v2".into()
        }
    );
    assert_eq!(
        side("/h/.claude/projects/p/s1/tool-results/toolu_1.txt"),
        SideFileKind::ToolResult {
            session: "s1".into(),
            name: "toolu_1.txt".into()
        }
    );
    assert_eq!(side("/h/.claude/plans/quiet-river.md"), SideFileKind::Plan);
    assert_eq!(
        side("/h/.claude/projects/p/memory/MEMORY.md"),
        SideFileKind::Memory
    );
    assert!(SideFileKind::from_path(Path::new("/h/.claude/projects/p/s1.jsonl")).is_none());
}

fn doc(path: &str, bytes: &[u8]) -> Output {
    let step = run_document(&SideFile { side: side(path) }, bytes).unwrap();
    assert_eq!(step.counts.records, 1);
    step.output
}

#[test]
fn a_subagent_todo_list_belongs_to_the_subagent() {
    let out = doc(
        "/h/.claude/todos/s1-agent-a2.json",
        br#"[{"content":"x","status":"pending"}]"#,
    );
    assert_eq!(
        out.events[0].event.session.as_ref().unwrap().to_string(),
        "claude-code:agent-a2"
    );
    assert_eq!(out.events[0].event.kind, "todo_list");
    assert_eq!(out.events[0].event.range, Some((0, 36)));
}

#[test]
fn meta_is_an_event_on_the_subagent() {
    let out = doc(
        "/h/.claude/projects/p/s1/subagents/agent-x.meta.json",
        br#"{"agentType":"Explore","description":"Find callers"}"#,
    );
    assert!(out.sessions.is_empty());
    assert_eq!(
        out.events[0].event.session.as_ref().unwrap().to_string(),
        "claude-code:agent-x"
    );
    assert_eq!(out.events[0].event.data["agentType"], "Explore");
    assert!(out.links.is_empty(), "no toolUseId, no link");
}

#[test]
fn meta_links_the_subagent_to_the_call_that_spawned_it() {
    let out = doc(
        "/h/.claude/projects/p/s1/subagents/agent-x.meta.json",
        br#"{"agentType":"Explore","toolUseId":"toolu_1"}"#,
    );
    let l = &out.links[0];
    assert_eq!(l.kind, LinkKind::Spawn);
    assert_eq!(l.parent.to_string(), "claude-code:s1");
    assert_eq!(l.child.to_string(), "claude-code:agent-x");
    assert_eq!(l.call_id.as_deref(), Some("toolu_1"));
    // A nested agent's parent is the agent that spawned it.
    let out = doc(
        "/h/.claude/projects/p/s1/subagents/workflows/r/agent-y.meta.json",
        br#"{"toolUseId":"toolu_2","parentAgentId":"x"}"#,
    );
    assert_eq!(out.links[0].parent.to_string(), "claude-code:agent-x");
}

#[test]
fn a_job_names_its_session_and_the_one_it_resumed() {
    let out = doc(
        "/h/.claude/jobs/60eac085/state.json",
        br#"{"sessionId":"s2","resumeSessionId":"s1","name":"Grok","nameSource":"user","cwd":"/r","cliVersion":"2.1"}"#,
    );
    assert_eq!(out.sessions[0].mode.as_deref(), Some("bg"));
    assert_eq!(out.links[0].kind, LinkKind::Resume);
    assert_eq!(out.links[0].parent.to_string(), "claude-code:s1");
    assert_eq!(out.events[0].event.kind, "background_job");
}

#[test]
fn tool_results_and_file_snapshots_cite_their_bytes() {
    let out = doc(
        "/h/.claude/projects/p/s1/tool-results/toolu_9.txt",
        b"big output",
    );
    assert_eq!(out.events[0].event.kind, "tool_output_file");
    assert_eq!(out.events[0].event.data["ref"], "toolu_9");
    assert_eq!(out.events[0].event.data["call_id"], "toolu_9");
    assert_eq!(out.events[0].event.data["file"], "toolu_9.txt");
    // A background task's output names no call.
    let out = doc("/h/.claude/projects/p/s1/tool-results/b6pq.txt", b"log");
    assert_eq!(out.events[0].event.data["call_id"], serde_json::Value::Null);
    let out = doc("/h/.claude/file-history/s1/ab12@v3", b"old text");
    assert_eq!(out.events[0].event.data["path_hash"], "ab12");
    assert_eq!(out.events[0].event.data["version"], "3");
}

#[test]
fn plans_and_memory_are_kept_with_a_reason() {
    let step = run_document(
        &SideFile {
            side: SideFileKind::Plan,
        },
        b"# plan",
    )
    .unwrap();
    assert!(step.output.events.is_empty());
    assert_eq!(step.counts.records, 1);
    assert_eq!(
        step.counts.skipped.iter().collect::<Vec<_>>(),
        [(
            &"plan: a plan names no session; sessions name their plan by slug (plan event)"
                .to_owned(),
            &1
        )]
    );
    assert!(step.counts.unreadable.is_empty());
    let step = run_document(
        &SideFile {
            side: SideFileKind::Memory,
        },
        b"# memory",
    )
    .unwrap();
    assert!(step.output.events.is_empty());
    assert_eq!(step.counts.records, 1);
    assert_eq!(
        step.counts.skipped.iter().collect::<Vec<_>>(),
        [(
            &"memory: project memory belongs to the project directory, not a session".to_owned(),
            &1
        )]
    );
    assert!(step.counts.unreadable.is_empty());
}

#[test]
fn malformed_json_is_refused_not_dropped() {
    let step = run_document(
        &SideFile {
            side: SideFileKind::Task {
                session: "s1".into(),
            },
        },
        b"{not json",
    )
    .unwrap();
    assert_eq!(step.counts.records, 1);
    assert!(step.output.events.is_empty());
    assert!(step.counts.skipped.is_empty());
    assert_eq!(step.counts.unreadable.len(), 1);
    let (reason, count) = step.counts.unreadable.iter().next().unwrap();
    assert!(reason.starts_with("task: malformed JSON: "), "{reason}");
    assert_eq!(*count, 1);
}

#[test]
fn history_lines_with_a_session_become_events() {
    let bytes = b"{\"display\":\"a\",\"timestamp\":1760892079968,\"project\":\"/p\"}\n{\"display\":\"b\",\"timestamp\":1760892079969,\"project\":\"/p\",\"sessionId\":\"s1\"}\n";
    let step = run(&History, &mut (), bytes, 0).unwrap();
    assert_eq!(step.counts.records, 2);
    assert_eq!(step.output.events.len(), 1);
    assert_eq!(step.output.events[0].event.kind, "prompt_history");
    assert!(step.output.events[0].event.at.is_some());
}

#[test]
fn history_lines_that_are_not_prompts_with_readable_sessions_are_unreadable() {
    let bytes = b"null\n{\"display\":\"a\",\"sessionId\":42}\n{\"display\":\"b\"}\n";
    let step = run(&History, &mut (), bytes, 0).unwrap();
    assert_eq!(step.counts.records, 3);
    assert_eq!(step.counts.unreadable.values().sum::<u64>(), 2);
    assert_eq!(step.counts.skipped.values().sum::<u64>(), 1);
    assert!(step.output.events.is_empty());
}

/// A byte order mark is part of the stored file: the event cites every
/// byte, and a snapshot's or tool result's size is the file's size.
#[test]
fn a_byte_order_mark_is_inside_the_cited_range_and_size() {
    for (path, body) in [
        ("/h/.claude/todos/s1-agent-s1.json", &b"{}"[..]),
        ("/h/.claude/file-history/s1/ab12@v3", b"old text"),
        (
            "/h/.claude/projects/p/s1/tool-results/toolu_9.txt",
            b"output",
        ),
    ] {
        let mut bytes = b"\xEF\xBB\xBF".to_vec();
        bytes.extend(body);
        let step = run_document(&SideFile { side: side(path) }, &bytes).unwrap();
        let event = &step.output.events[0].event;
        assert_eq!(event.range, Some((0, bytes.len() as u64)), "{path}");
        if let Some(size) = event.data.get("size") {
            assert_eq!(size, &serde_json::json!(bytes.len()), "{path}");
        }
    }
}
