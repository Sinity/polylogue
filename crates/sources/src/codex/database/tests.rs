use super::*;
use crate::parse::run;
use serde_json::json;

/// The rule as a file found at a location meets it: its first bytes alone.
fn recognize(path: &std::path::Path, head: &[u8]) -> bool {
    super::recognize(path, &crate::document::Head::new(head))
}

#[test]
fn names_its_databases_and_their_exports() {
    assert!(is_database(Path::new("/h/.codex/state_5.sqlite")));
    assert!(is_database(Path::new("/h/.codex/queue_1.sqlite")));
    assert!(is_database(Path::new("/h/.codex/thread_history_1.sqlite")));
    assert!(!is_database(Path::new("/h/.codex/logs_2.sqlite")));
    assert!(!is_database(Path::new("/h/.codex/state_5.sqlite-wal")));
    assert!(recognize(
        Path::new("/a/exports/codex-database/goals_1.sqlite.jsonl"),
        b"{"
    ));
    assert!(!recognize(
        Path::new("/a/exports/codex-database/logs_2.sqlite.jsonl"),
        b"{"
    ));
}

#[test]
fn rows_become_sessions_links_and_events() {
    let lines = [
        json!({"db": "state_5.sqlite", "at_ms": 1, "schema": {"threads": "CREATE TABLE threads (...)"}}),
        json!({"t": "threads", "k": ["019a0000-0000-7000-8000-000000000001"], "h": "00",
               "r": {"id": "019a0000-0000-7000-8000-000000000001", "name": "Fix the build", "cwd": "/w",
                     "thread_source": "user", "source": "cli", "created_at": 1_772_359_200,
                     "created_at_ms": 1_772_359_200_123_i64, "cli_version": "0.160.0", "git_branch": null}}),
        json!({"t": "thread_spawn_edges", "k": ["019a0000-0000-7000-8000-000000000002"], "h": "01",
               "r": {"parent_thread_id": "019a0000-0000-7000-8000-000000000001",
                     "child_thread_id": "019a0000-0000-7000-8000-000000000002", "status": "closed"}}),
        json!({"t": "thread_goals", "k": ["019a0000-0000-7000-8000-000000000001"], "h": "02",
               "r": {"thread_id": "019a0000-0000-7000-8000-000000000001", "objective": "ship it",
                     "status": "complete", "updated_at_ms": 1_772_359_300_000_i64}}),
        json!({"t": "thread_items", "k": ["x"], "h": "03", "r": {"thread_id":"history-only","item_json": "{}"}}),
        json!({"t": "threads", "k": ["gone-one"], "gone": true}),
    ];
    let mut bytes = Vec::new();
    for l in &lines {
        bytes.extend(serde_json::to_vec(l).unwrap());
        bytes.push(b'\n');
    }
    let step = run(&Database, &mut NoState::default(), &bytes, 0).unwrap();
    let s = &step.output.sessions[0];
    assert_eq!(s.title.as_ref().unwrap().text, "Fix the build");
    assert_eq!(s.started.unwrap().unix_ms(), 1_772_359_200_123);
    assert_eq!(step.output.links.len(), 1);
    let link = &step.output.links[0];
    assert_eq!(link.kind, LinkKind::Spawn);
    assert_eq!(
        link.parent.to_string(),
        "codex:019a0000-0000-7000-8000-000000000001"
    );
    assert_eq!(
        link.child.to_string(),
        "codex:019a0000-0000-7000-8000-000000000002"
    );
    assert_eq!(link.evidence, "thread_spawn_edges");
    assert_eq!(step.output.events.len(), 3);
    let membership = &step.output.events[2].event;
    assert_eq!(membership.kind, "thread_history");
    assert_eq!(
        membership.session.as_ref().unwrap().to_string(),
        "codex:history-only"
    );
    assert_eq!(
        membership.data,
        json!({"table":"thread_items","thread_id":"history-only"})
    );
    let goal = &step.output.events[1];
    assert_eq!(goal.event.kind, "goal");
    assert_eq!(
        goal.event.session.as_ref().unwrap().to_string(),
        "codex:019a0000-0000-7000-8000-000000000001"
    );
    assert_eq!(goal.event.at.unwrap().unix_ms(), 1_772_359_300_000);
    assert_eq!(goal.event.data["objective"], "ship it");
    assert_eq!(goal.event.data["status"], "complete");
    assert_eq!(step.counts.skipped.values().sum::<u64>(), 1);
    assert_eq!(step.counts.used.values().sum::<u64>(), 5);
}

#[test]
fn unknown_database_table_has_explicit_schema_identity_without_row_values() {
    let step = crate::parse::run(
        &Database,
        &mut NoState::default(),
        b"{\"t\":\"future_facts\",\"k\":1,\"r\":{\"body\":\"distinctive-private-body\"}}\n",
        0,
    )
    .unwrap();
    let key = serde_json::to_string(&("row", "future_facts", "")).unwrap();
    let shape = &step.counts.wire_shapes[&key];
    assert_eq!(shape.table.as_deref(), Some("future_facts"));
    assert_eq!(shape.unknown_table_count, 1);
    assert_eq!(step.counts.unread_fields["future_facts.body"], 1);
    assert!(
        !serde_json::to_string(&step.counts.wire_shapes)
            .unwrap()
            .contains("distinctive-private-body")
    );
}

#[test]
fn read_thread_fields_are_declared_and_new_ones_shown() {
    let step = run(&Database, &mut NoState::default(), br#"{"t":"threads","k":["s"],"r":{"id":"s","name":"Clock","cwd":"/work/project","thread_source":"user","created_at_ms":1700000000000,"future":{"flag":true}},"at_ms":1,"encoding":"sqlite"}
"#, 0).unwrap();
    // The envelope the store writes is declared; only the new column is unread.
    assert_eq!(step.counts.unread_fields.len(), 1);
    assert_eq!(step.counts.unread_fields["threads.future.flag"], 1);
    let session = &step.output.sessions[0];
    assert_eq!(
        session.started_quality,
        polylogue_model::TimeQuality::Intrinsic
    );
    assert_eq!(
        session.started_precision,
        Some(polylogue_model::Precision::Instant)
    );
}

#[test]
fn a_thread_row_keeps_its_model_effort_tokens_commit_role_and_archived_state() {
    let line = json!({"t": "threads", "k": ["t1"],
        "r": {"id": "t1", "cwd": "/w", "model": "gpt-6.1-sol", "reasoning_effort": "high",
              "tokens_used": 4200, "git_sha": "0123abcd", "agent_role": "worker","agent_path":"/root/check","agent_nickname":"Volta",
              "rollout_path": "/h/.codex/sessions/rollout-t1.jsonl", "archived": 1}});
    let mut bytes = serde_json::to_vec(&line).unwrap();
    bytes.push(b'\n');
    let step = run(&Database, &mut NoState::default(), &bytes, 0).unwrap();
    assert!(
        step.counts.unread_fields.is_empty(),
        "{:?}",
        step.counts.unread_fields
    );
    assert_eq!(
        step.output.sessions[0].git_commit.as_deref(),
        Some("0123abcd")
    );
    let facts = &step.output.events[0].event;
    assert_eq!(facts.kind, "thread_facts");
    assert_eq!(
        facts.data,
        json!({"thread_id":"t1","model": "gpt-6.1-sol", "reasoning_effort": "high", "tokens_used": 4200,
               "agent_role": "worker","agent_path":"/root/check","agent_nickname":"Volta", "rollout_path": "/h/.codex/sessions/rollout-t1.jsonl",
               "archived": true})
    );
}
