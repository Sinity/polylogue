use super::*;
use crate::ParseStep;
use polylogue_model::{Block, ErrorReason, PromptKind, Role, ToolOutcome, UnknownReason};
use serde_json::json;
use std::ops::Range;

fn header(profile: &str) -> Json {
    json!({"db":"state.db","at_ms":9,"schema":{"sessions":"CREATE TABLE sessions(id TEXT PRIMARY KEY)","messages":"CREATE TABLE messages(id INTEGER PRIMARY KEY)"},"source":{"machine":"synthetic-machine","path":format!("/synthetic/.hermes/profiles/{profile}/state.db")}})
}
fn session(id: &str, parent: Option<&str>, end: Option<&str>) -> Json {
    json!({"t":"sessions","k":[id],"r":{"id":id,"source":"cli","model":"supplied-model","model_config":"{}","parent_session_id":parent,"end_reason":end,"started_at":0,"title":"Native title"}})
}
fn message(id: i64, session: &str, role: &str, content: &str) -> Json {
    json!({"t":"messages","k":[id],"r":{"id":id,"session_id":session,"role":role,"content":content,"timestamp":1,"active":1,"compacted":0}})
}
fn parse(records: Vec<Json>) -> ParseStep {
    let input = records
        .into_iter()
        .map(|record| format!("{record}\n"))
        .collect::<String>();
    crate::export::fixture::parse(
        &mut open(Path::new("state.db.jsonl")).unwrap(),
        input.as_bytes(),
    )
    .unwrap()
}

#[test]
fn snapshot_uses_the_database_profile_and_the_same_native_message_ids() {
    let mut request = message(1, "s", "user", "brief request");
    request["r"]["platform_message_id"] = json!("app:prompt");
    let database = parse(vec![header("test"), session("s", None, None), request]);
    let bytes = br#"{"messages":[{"role":"user","content":"brief request","message_id":"app:prompt"},{"role":"assistant","content":[{"type":"text","text":"first reply"}]},{"role":"assistant","content":"first reply"}],"session_id":"s","session_start":"2026-01-02T03:04:05"}"#;
    for name in ["sessions/session_s.json", "sessions/saved/a.json"] {
        let path = Path::new("/synthetic/moved/profiles/test/").join(name);
        let mut parser = snapshot::open(&path).unwrap();
        let result = crate::export::fixture::parse(&mut parser, bytes).unwrap();
        assert_eq!(result.output.sessions[0].id, database.output.sessions[0].id);
        assert_eq!(result.output.sessions[0].started, None);
        let rows = result.output.messages;
        assert_eq!(rows[0].message.id, database.output.messages[0].message.id);
        assert_eq!(rows[1].message.parent, Some(rows[0].message.id.clone()));
        assert_eq!(rows[1].message.text(), "first reply");
        assert_eq!(rows[2].message.parent, Some(rows[1].message.id.clone()));
        assert_ne!(rows[1].message.id, rows[2].message.id);
        let original: Json =
            serde_json::from_slice(&bytes[rows[1].offset as usize..rows[1].end as usize]).unwrap();
        assert_eq!(original["content"][0]["text"], "first reply");
    }
}

#[test]
fn source_order_is_insertion_id_not_export_or_time() {
    let mut second = message(2, "s", "assistant", "second");
    second["r"]["timestamp"] = json!(0);
    let parsed = parse(vec![
        header("a"),
        second,
        message(1, "s", "user", "first"),
        session("s", None, None),
    ]);
    assert_eq!(
        parsed
            .output
            .messages
            .iter()
            .map(|row| row.message.text())
            .collect::<Vec<_>>(),
        ["first", "second"]
    );
    assert_eq!(parsed.output.messages[0].message.role, Role::User);
    assert_eq!(
        parsed.output.messages[1].message.model.as_deref(),
        Some("supplied-model")
    );
    assert_eq!(
        parsed.output.messages[1].message.at.unwrap().to_string(),
        "1970-01-01T00:00:00Z"
    );
    assert_eq!(
        parsed.output.messages[1].message.parent.as_ref(),
        Some(&parsed.output.messages[0].message.id)
    );
}

#[test]
fn rowid_reinsertion_keeps_content_identity_and_equal_turns_keep_occurrences() {
    let first = parse(vec![
        header("a"),
        session("s", None, None),
        message(1, "s", "user", "same"),
    ]);
    let replaced = parse(vec![
        header("a"),
        session("s", None, None),
        message(99, "s", "user", "same"),
    ]);
    assert_eq!(
        first.output.messages[0].message.id,
        replaced.output.messages[0].message.id
    );
    let repeated = parse(vec![
        header("a"),
        session("s", None, None),
        message(1, "s", "user", "same"),
        message(2, "s", "user", "same"),
    ]);
    assert_eq!(repeated.output.messages.len(), 2);
    assert_ne!(
        repeated.output.messages[0].message.id,
        repeated.output.messages[1].message.id
    );
    let first = repeated.output.messages[0].message.id.native().as_str();
    let second = repeated.output.messages[1].message.id.native().as_str();
    let (first_seed, first_occurrence) = first.rsplit_once('-').unwrap();
    let (second_seed, second_occurrence) = second.rsplit_once('-').unwrap();
    assert_eq!(first_seed, second_seed);
    assert!(first_seed.contains(":~"));
    assert_eq!((first_occurrence, second_occurrence), ("0", "1"));
}

#[test]
fn profiles_bind_exports_and_unbound_or_conflicting_exports_do_not_guess() {
    let records = vec![session("s", None, None), message(1, "s", "user", "body")];
    let a = parse([vec![header("a")], records.clone()].concat());
    let b = parse([vec![header("b")], records.clone()].concat());
    assert_eq!(a.output.sessions[0].id.to_string(), "hermes:s@profile-a");
    assert_eq!(b.output.sessions[0].id.to_string(), "hermes:s@profile-b");
    assert_ne!(
        a.output.messages[0].message.id,
        b.output.messages[0].message.id
    );
    let mut unbound = header("a");
    unbound.as_object_mut().unwrap().remove("source");
    let without_source = parse([vec![unbound], records.clone()].concat());
    assert!(without_source.output.sessions.is_empty());
    let no_profile = "Hermes row dump names no profile; original rows stay unbound";
    assert_eq!(
        without_source.counts.skipped,
        std::collections::BTreeMap::from([
            (format!("?: {no_profile}"), 1),
            (format!("sessions: {no_profile}"), 1),
            (format!("messages: {no_profile}"), 1),
        ])
    );
    let refused = "Hermes export has conflicting, invalid or historically unbound source bindings";
    let conflicting = parse([vec![header("a"), header("b")], records.clone()].concat());
    assert!(conflicting.output.messages.is_empty());
    assert_eq!(
        conflicting.counts.skipped,
        std::collections::BTreeMap::from([
            (format!("?: {refused}"), 2),
            (format!("sessions: {refused}"), 1),
            (format!("messages: {refused}"), 1),
        ])
    );
    let mut unbound_first = header("a");
    unbound_first.as_object_mut().unwrap().remove("source");
    let late_binding = parse([vec![unbound_first, header("a")], records].concat());
    assert!(late_binding.output.sessions.is_empty());
    assert_eq!(
        late_binding.counts.skipped,
        std::collections::BTreeMap::from([
            (format!("?: {refused}"), 2),
            (format!("sessions: {refused}"), 1),
            (format!("messages: {refused}"), 1),
        ])
    );
}

#[test]
fn hermes_home_move_keeps_session_ids() {
    let records = vec![session("s", None, None), message(1, "s", "user", "body")];
    let at = |machine: &str, path: &str| {
        let mut header = header("unused");
        header["source"] = json!({"machine": machine, "path": path});
        parse([vec![header], records.clone()].concat())
    };
    let before = at("first-machine", "/home/one/.hermes/profiles/work/state.db");
    let moved = at("second-machine", "/srv/hermes-home/profiles/work/state.db");
    assert_eq!(before.output.sessions[0].id, moved.output.sessions[0].id);
    assert_eq!(
        before.output.sessions[0].id.to_string(),
        "hermes:s@profile-work"
    );
    assert_eq!(
        before.output.messages[0].message.id,
        moved.output.messages[0].message.id
    );
    let home = at("first-machine", "/home/one/.hermes/state.db");
    let other_home = at("first-machine", "/elsewhere/hermes/state.db");
    assert_eq!(
        home.output.sessions[0].id.to_string(),
        "hermes:s@profile-default"
    );
    assert_eq!(home.output.sessions[0].id, other_home.output.sessions[0].id);
}

#[test]
fn latest_positive_rows_and_gone_keep_the_last_known_message() {
    let parsed = parse(vec![
        header("a"),
        session("s", None, None),
        message(1, "s", "user", "old"),
        message(1, "s", "user", "new"),
        json!({"t":"messages","k":[1],"gone":true}),
    ]);
    assert_eq!(parsed.output.messages.len(), 1);
    assert_eq!(parsed.output.messages[0].message.text(), "new");
    assert_eq!(parsed.counts.records, 5);
    assert_eq!(parsed.counts.skipped.values().sum::<u64>(), 2);
}

#[test]
fn compression_parents_use_nonempty_ancestor_and_its_leaf() {
    let parsed = parse(vec![
        header("a"),
        session("child", Some("empty"), None),
        session("empty", Some("parent"), Some("compression")),
        session("parent", None, Some("compression")),
        message(1, "parent", "user", "stored ancestor"),
        message(2, "child", "assistant", "own tail"),
    ]);
    assert_eq!(parsed.output.sessions.len(), 2);
    let link = parsed
        .output
        .links
        .iter()
        .find(|link| link.child.native().as_str().starts_with("child@"))
        .unwrap();
    assert_eq!(link.kind, LinkKind::Continuation);
    assert!(link.parent.native().as_str().starts_with("parent@"));
    assert_eq!(
        link.branch_point.as_ref(),
        Some(&parsed.output.messages[0].message.id)
    );
}

#[test]
fn compression_cycle_through_empty_session_does_not_link_a_session_to_itself() {
    let parsed = parse(vec![
        header("a"),
        session("a", Some("b"), None),
        session("b", Some("a"), Some("compression")),
        message(1, "a", "user", "body"),
    ]);
    assert!(parsed.output.links.is_empty());
}

#[test]
fn profile_names_are_escaped_into_distinct_session_ids() {
    let id = |path: &str| session_at(Path::new(path), "s").map(|id| id.to_string());
    assert_eq!(
        id("/h/.hermes/profiles/a:b/state.db").as_deref(),
        Some("hermes:s@profile-a%3Ab")
    );
    assert_eq!(
        id("/h/.hermes/profiles/a%3Ab/state.db").as_deref(),
        Some("hermes:s@profile-a%253Ab")
    );
    assert_eq!(
        id("/h/.hermes/profiles/x/../y/state.db").as_deref(),
        Some("hermes:s@profile-y")
    );
    assert_eq!(id("profiles/a/state.db"), None);
}

#[test]
fn prose_and_reasoning_reach_blocks_without_duplicates() {
    let mut row = message(1, "s", "assistant", "");
    row["r"]["reasoning_content"] = json!("primary reasoning");
    row["r"]["codex_message_items"]=json!(json!([{"type":"message","content":[{"type":"output_text","text":"only native item prose"}]}]).to_string());
    row["r"]["codex_reasoning_items"]=json!(json!([{"type":"reasoning","summary":[{"type":"summary_text","text":"native summary"}],"content":[{"type":"reasoning_text","text":"native detail"}],"encrypted_content":"opaque encrypted evidence"}]).to_string());
    let parsed = parse(vec![header("a"), session("s", None, None), row.clone()]);
    let blocks = &parsed.output.messages[0].message.blocks;
    assert!(
        blocks
            .iter()
            .any(|block| matches!(block,Block::Text{text} if text=="only native item prose"))
    );
    assert!(blocks.contains(&Block::Thinking {
        summary: None,
        text: Some("native summary\n\nnative detail".into()),
        signature: Some("opaque encrypted evidence".into()),
        redacted: true,
    }));
    row["r"]["content"] = json!("only native item prose");
    let parsed = parse(vec![header("a"), session("s", None, None), row]);
    assert_eq!(
        parsed.output.messages[0]
            .message
            .blocks
            .iter()
            .filter(|block| matches!(block, Block::Text { .. }))
            .count(),
        1
    );
    assert!(
        parsed.output.events.iter().all(|event| !event
            .event
            .data
            .to_string()
            .contains("only native item prose")),
        "ordered text blocks must not be duplicated into independent event masking"
    );
}

#[test]
fn empty_reasoning_content_does_not_hide_reasoning() {
    let mut row = message(1, "s", "assistant", "answer");
    row["r"]["reasoning_content"] = json!("");
    row["r"]["reasoning"] = json!("worked through the plan");
    let parsed = parse(vec![header("a"), session("s", None, None), row]);
    assert!(
        parsed.output.messages[0]
            .message
            .blocks
            .iter()
            .any(|block| matches!(
                block,
                Block::Thinking { text: Some(text), .. } if text == "worked through the plan"
            ))
    );
}

#[test]
fn a_subagents_rows_keep_its_facts_reasoning_and_tool_outcomes() {
    let mut facts = session("s", None, None);
    facts["r"]["source"] = json!("subagent");
    facts["r"]["cwd"] = json!("/synthetic/work");
    let mut answer = message(2, "s", "assistant", "answer");
    answer["r"]["reasoning_content"] = json!("native reasoning");
    let mut result = message(3, "s", "tool", r#"{"output":"done","exit_code":0}"#);
    result["r"]["tool_call_id"] = json!("call");
    let parsed = parse(vec![
        header("a"),
        facts,
        message(1, "s", "user", "question"),
        answer,
        result,
    ]);
    let session = &parsed.output.sessions[0];
    assert_eq!(session.kind, SessionKind::Subagent);
    assert_eq!(session.title.as_ref().unwrap().text, "Native title");
    assert_eq!(session.cwd, ["/synthetic/work"]);
    let [prompt, answer, result] = &parsed.output.messages[..] else {
        panic!("{:?}", parsed.output.messages);
    };
    assert_eq!(prompt.message.prompt_kind, Some(PromptKind::Prose));
    assert!(answer.message.blocks.iter().any(
        |block| matches!(block, Block::Thinking { text: Some(text), .. } if text == "native reasoning")
    ));
    assert_eq!(result.message.role, Role::System);
    assert_eq!(result.message.prompt_kind, Some(PromptKind::Harness));
    assert!(matches!(
        &result.message.blocks[0],
        Block::ToolResult { call_id: Some(call), outcome: ToolOutcome::Ok, output: Some(output), .. }
            if call == "call" && output == "done"
    ));
}

#[test]
fn json_tool_outputs_keep_status_and_unknown_limits() {
    for (raw, expected) in [
        (r#"{"output":"ok","exit_code":0}"#, ToolOutcome::Ok),
        (
            r#"{"output":"bad","exit_code":7}"#,
            ToolOutcome::Error {
                reason: Some(ErrorReason::ExitCode(7)),
            },
        ),
        (
            r#"{"output":"unknown","error":false,"exit_code":0}"#,
            ToolOutcome::Unknown {
                reason: UnknownReason::StatusFieldUnreadable,
            },
        ),
        (
            r#"{"output":"waiting","status":"running"}"#,
            ToolOutcome::Unknown {
                reason: UnknownReason::RunningInBackground,
            },
        ),
        (
            r#"{"output":"partial","exit_code":null,"status":"timeout"}"#,
            ToolOutcome::Error {
                reason: Some(ErrorReason::TimedOut),
            },
        ),
        (
            r#"{"output":"denied","status":"blocked"}"#,
            ToolOutcome::Error {
                reason: Some(ErrorReason::Denied("blocked".into())),
            },
        ),
        (
            r#"{"output":"none"}"#,
            ToolOutcome::Unknown {
                reason: UnknownReason::StatusFieldUnreadable,
            },
        ),
    ] {
        let (blocks, _) = outcome::result(Some(&json!(raw)), Some("call".into()));
        let Block::ToolResult { outcome, data, .. } = &blocks[0] else {
            panic!("not a result")
        };
        assert_eq!(outcome, &expected);
        assert_eq!(
            data.as_ref(),
            Some(&serde_json::from_str::<Json>(raw).unwrap())
        );
    }
    let (blocks, _) = outcome::result(
        Some(&json!(
            "\0json:{\"output\":\"kept\",\"exit_code\":0}\n[Hint: synthetic note]"
        )),
        None,
    );
    assert!(matches!(&blocks[1],Block::Text{text} if text=="\n[Hint: synthetic note]"));
    let (_, reason) = outcome::result(Some(&json!("\0json:{broken")), None);
    assert_eq!(reason, Some("json_marker_not_decoded"));
}

#[test]
fn unknown_authorship_and_unreadable_times_remain_explicit_without_guesses() {
    let mut facts = session("s", None, None);
    facts["r"]["model"] = json!(7);
    facts["r"]["started_at"] = json!("not a time");
    let mut invalid_time = message(2, "s", "assistant", "kept");
    invalid_time["r"]["timestamp"] = json!(true);
    let parsed = parse(vec![
        header("a"),
        facts,
        message(1, "s", "alien", "raw unknown authorship"),
        invalid_time,
    ]);
    assert_eq!(parsed.output.messages.len(), 1);
    assert_eq!(parsed.output.messages[0].message.role, Role::Assistant);
    assert!(parsed.output.messages[0].message.model.is_none());
    assert!(parsed.output.messages[0].message.at.is_none());
    assert!(parsed.output.sessions[0].started.is_none());
    assert_eq!(
        parsed.counts.unreadable.get("messages: unknown role alien"),
        Some(&1)
    );
    assert!(
        parsed
            .output
            .events
            .iter()
            .any(|row| row.event.kind == "hermes_session_diagnostic")
    );
    assert!(
        parsed
            .output
            .events
            .iter()
            .any(|row| row.event.kind == "hermes_message_diagnostic")
    );
}

#[test]
fn inactive_positive_rows_are_not_empty_compression_intermediaries() {
    let mut row = message(1, "s", "user", "stored inactive source");
    row["r"]["active"] = json!(0);
    let parsed = parse(vec![
        header("a"),
        session("s", Some("parent"), None),
        session("parent", None, Some("compression")),
        row,
    ]);
    assert_eq!(parsed.output.sessions.len(), 2);
    assert_eq!(parsed.output.messages.len(), 1);
    assert!(
        parsed
            .output
            .events
            .iter()
            .any(|row| row.event.kind == "active_path_empty"
                && row.event.after.is_none()
                && row.event.data.is_null())
    );
}

#[test]
fn function_calls_reuse_known_ids_and_keep_others() {
    let mut row = message(1, "s", "assistant", "");
    row["r"]["tool_calls"] =
        json!(json!([{"id":"same","function":{"name":"terminal","arguments":"{}"}}]).to_string());
    row["r"]["codex_message_items"]=json!(json!([{"type":"function_call","call_id":"same","name":"terminal","arguments":"{}"},{"type":"function_call","call_id":"other","name":"read_file","arguments":"{\"path\":\"synthetic.txt\"}"},{"type":"function_call","call_id":"same","name":"terminal","arguments":"{\"command\":\"different supplied input\"}"}]).to_string());
    let parsed = parse(vec![header("a"), session("s", None, None), row]);
    let calls = parsed.output.messages[0]
        .message
        .blocks
        .iter()
        .filter_map(|block| {
            if let Block::ToolCall { call_id, .. } = block {
                call_id.as_deref()
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    assert_eq!(calls, ["same", "other", "same"]);
}

#[test]
fn fork_marker_does_not_invent_a_branch_point() {
    let mut child = session("child", Some("parent"), None);
    child["r"]["model_config"] = json!("{\"_branched_from\":\"parent\"}");
    let parsed = parse(vec![
        header("a"),
        session("parent", None, None),
        child,
        message(1, "parent", "user", "earlier parent"),
        message(2, "child", "assistant", "own fork tail"),
        message(3, "parent", "assistant", "parent continued later"),
    ]);
    assert_eq!(parsed.output.links.len(), 1);
    assert_eq!(parsed.output.links[0].kind, LinkKind::Fork);
    assert!(parsed.output.links[0].branch_point.is_none());
    assert_eq!(parsed.output.messages.len(), 3);
}

#[test]
fn missing_or_malformed_activity_does_not_assert_an_empty_path() {
    for flags in [
        json!({}),
        json!({"active":null,"compacted":null}),
        json!({"active":false,"compacted":false}),
        json!({"active":"0","compacted":0}),
    ] {
        let mut row = message(1, "s", "user", "stored unknown source");
        row["r"].as_object_mut().unwrap().remove("active");
        row["r"].as_object_mut().unwrap().remove("compacted");
        row["r"]
            .as_object_mut()
            .unwrap()
            .extend(flags.as_object().unwrap().clone());
        let parsed = parse(vec![header("a"), session("s", None, None), row]);
        assert_eq!(parsed.output.messages.len(), 1);
        assert!(
            parsed
                .output
                .events
                .iter()
                .any(|e| e.event.kind == "active_path_unknown" && e.event.after.is_none())
        );
        assert!(
            !parsed
                .output
                .events
                .iter()
                .any(|e| matches!(e.event.kind.as_str(), "active_leaf" | "active_path_empty"))
        );
    }
}

#[test]
fn later_rows_replace_earlier_rows_and_keep_message_ranges() {
    let records = vec![
        header("a"),
        session("s", None, None),
        message(1, "s", "user", "old row"),
        json!({"t":"auxiliary","k":[1],"r":{"note":"later observation"}}),
    ];
    let raw = records.iter().map(|r| format!("{r}\n")).collect::<String>();
    let last_start = raw[..raw.len() - 1].rfind('\n').unwrap() + 1;
    let mut parser = Database::default();
    let mut count = 0;
    parser
        .scan(
            "stored-input",
            &mut std::io::Cursor::new(raw.as_bytes()),
            &mut |_: Range<u64>, _: ItemOrder<'_>, _: &[u8]| {
                count += 1;
                Ok(())
            },
        )
        .unwrap();
    assert!(
        crate::export::parse_header(&mut parser, raw.len() as u64, None)
            .unwrap()
            .unwrap()
            .repeats_whole_conversations
    );
    assert_eq!(count, records.len());
    let parsed = parse(records);
    let row = &parsed.output.messages[0];
    assert!(row.end <= last_start as u64);
    let source: Json = serde_json::from_str(&raw[row.offset as usize..row.end as usize]).unwrap();
    assert_eq!(source["r"]["content"], "old row");
}

#[test]
fn row_dump_keeps_sessions_on_both_sides_of_a_malformed_line() {
    let raw = format!(
        "{}\n{}\n{}\n{{bad json}}\n{}\n{}",
        header("test"),
        session("before", None, None),
        message(1, "before", "user", "first prompt"),
        session("after", None, None),
        message(2, "after", "user", "second prompt"),
    );
    let read = |raw: &str| {
        crate::export::fixture::parse(
            &mut open(Path::new("state.db.jsonl")).unwrap(),
            raw.as_bytes(),
        )
        .unwrap()
    };
    for (input, unreadable) in [(&raw, 1), (&format!("{raw}\n{{\"t\":"), 2)] {
        let parsed = read(input);
        let mut sessions: Vec<_> = parsed
            .output
            .sessions
            .iter()
            .map(|session| session.id.native().as_str())
            .collect();
        sessions.sort_unstable();
        assert_eq!(sessions, ["after@profile-test", "before@profile-test"]);
        let mut prompts: Vec<_> = parsed
            .output
            .messages
            .iter()
            .map(|row| row.message.text())
            .collect();
        prompts.sort_unstable();
        assert_eq!(prompts, ["first prompt", "second prompt"]);
        assert_eq!(parsed.counts.records, 5 + unreadable);
        assert_eq!(parsed.counts.unreadable.values().sum::<u64>(), unreadable);
    }
}

fn atof(path: &str, records: &[Json]) -> ParseStep {
    let input: String = records.iter().map(|r| format!("{r}\n")).collect();
    crate::export::fixture::parse(&mut open(Path::new(path)).unwrap(), input.as_bytes()).unwrap()
}

fn span(uuid: &str, parent: Option<&str>, name: &str, metadata: Json) -> Json {
    json!({"atof_version":"0.1","kind":"mark","category":"agent","uuid":uuid,
           "parent_uuid":parent,"timestamp":"2026-01-02T03:04:05Z","name":name,
           "metadata":metadata,"data":{}})
}

/// The relay writes the Hermes session a record belongs to; with the
/// profile of the home holding the file it is the session `state.db` names.
/// A record that names none stays session-less, as does a file outside a
/// Hermes home.
#[test]
fn spans_attach_to_the_session_their_record_names() {
    let records = [
        span("u1", None, "hermes.turn.start", json!({"session_id":"s"})),
        span("u2", None, "hermes.turn.start", json!({})),
    ];
    let step = atof(
        "/synthetic/.hermes/profiles/work/observability/nemo-relay/atof/events.jsonl",
        &records,
    );
    let sessions: Vec<_> = step
        .output
        .events
        .iter()
        .map(|row| row.event.session.as_ref().map(ToString::to_string))
        .collect();
    assert_eq!(sessions, [Some("hermes:s@profile-work".to_owned()), None]);
    assert_eq!(
        hermes_session_at_state_db("work", "s"),
        sessions[0].clone().unwrap()
    );

    let elsewhere = atof("/synthetic/run.atof.jsonl", &records);
    assert!(
        elsewhere
            .output
            .events
            .iter()
            .all(|row| row.event.session.is_none())
    );
}

fn hermes_session_at_state_db(profile: &str, native: &str) -> String {
    session_at(
        Path::new(&format!("/synthetic/.hermes/profiles/{profile}/state.db")),
        native,
    )
    .unwrap()
    .to_string()
}

/// A subagent's start names its child session, and the child's records
/// name their parent: one spawn link from the parent to the child, with the
/// spawning call. Span nesting stays in each event's data.
#[test]
fn delegation_and_parent_links_recorded() {
    let step = atof(
        "/synthetic/.hermes/observability/nemo-relay/atof/events.jsonl",
        &[
            span(
                "p1",
                None,
                "hermes.subagent.start",
                json!({"session_id":"parent","child_session_id":"child","tool_call_id":"call-1"}),
            ),
            span(
                "c1",
                Some("p1"),
                "hermes.turn.start",
                json!({"session_id":"child","parent_session_id":"parent"}),
            ),
            span(
                "c2",
                Some("c1"),
                "hermes.turn.end",
                json!({"session_id":"child","parent_session_id":"parent"}),
            ),
        ],
    );
    assert_eq!(step.output.links.len(), 1);
    let link = &step.output.links[0];
    assert_eq!(link.kind, LinkKind::Spawn);
    assert_eq!(link.parent.to_string(), "hermes:parent@profile-default");
    assert_eq!(link.child.to_string(), "hermes:child@profile-default");
    assert_eq!(link.call_id.as_deref(), Some("call-1"));
    assert_eq!(step.output.events[1].event.data["parent_uuid"], "p1");
}

#[test]
fn scope_markers_preserve_correlation_despite_clock_skew_and_duplicates() {
    let marker = |id: &str, phase: &str, time: &str| {
        json!({
            "atof_version":"0.1","kind":"scope","category":"tool","scope_category":phase,
            "uuid":id,"timestamp":time,"name":"terminal","metadata":{"session_id":"s"},"data":{}
        })
    };
    let start = marker("a", "start", "2026-01-02T03:04:06Z");
    let end = marker("a", "end", "2026-01-02T03:04:05Z");
    let open = marker("b", "start", "2026-01-02T03:04:07Z");
    let step = atof(
        "/synthetic/.hermes/observability/nemo-relay/atof/events.jsonl",
        &[start, end.clone(), end, open],
    );
    let markers: Vec<_> = step
        .output
        .events
        .iter()
        .map(|row| {
            (
                row.event.data["uuid"].as_str().unwrap(),
                row.event.kind.as_str(),
            )
        })
        .collect();
    assert_eq!(
        markers,
        [
            ("a", "hermes_tool_start"),
            ("a", "hermes_tool_end"),
            ("a", "hermes_tool_end"),
            ("b", "hermes_tool_start")
        ]
    );
    assert!(step.output.events[1].event.at < step.output.events[0].event.at);
}

#[test]
fn integer_parent_keys_bind_but_fractional_session_keys_are_unreadable() {
    let step = parse(vec![
        header("work"),
        json!({"t":"sessions","k":[8],"r":{"id":8,"source":"cli"}}),
        json!({"t":"sessions","k":[9],"r":{"id":9,"source":"tool","parent_session_id":8}}),
        json!({"t":"sessions","k":[9.5],"r":{"id":9.5,"source":"cli"}}),
        json!({"t":"messages","k":[2],"r":{"id":2,"session_id":9,"role":"user","content":"Task","active":1}}),
    ]);
    assert_eq!(step.counts.unreadable.values().sum::<u64>(), 1);
    let link = &step.output.links[0];
    assert_eq!(link.kind, LinkKind::Spawn);
    assert_eq!(link.parent.to_string(), "hermes:8@profile-work");
    assert_eq!(link.child.to_string(), "hermes:9@profile-work");
    assert_eq!(step.output.messages[0].message.session, link.child);
}

#[test]
fn hazard_unreadable_branch_config_keeps_a_diagnostic() {
    let mut row = session("a", None, None);
    row["r"]["model_config"] = json!("{");
    let step = parse(vec![
        header("default"),
        row,
        message(1, "a", "user", "hello"),
    ]);
    assert_eq!(step.output.messages.len(), 1);
    assert_eq!(step.counts.field_faults.values().sum::<u64>(), 1);
}
