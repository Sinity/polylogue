use super::*;
use polylogue_model::ErrorReason;
use serde_json::json;

fn parse(rounds: &[Json]) -> crate::parse::ParseStep {
    let lines: String = rounds.iter().map(|round| format!("{round}\n")).collect();
    let state = &mut ParserState::default();
    crate::parse::run(&TraceLab, state, lines.as_bytes(), 0).unwrap()
}

fn round(session: &str, id: &str, at: &str, tool: Json) -> Json {
    json!({"provider": "codex", "session_id": session, "round_id": id,
        "timing_events": [{"event_type": "text", "timestamp": at, "content_chars": 5}],
        "tools": [tool]})
}

fn tool(status: Json) -> Json {
    let mut tool = json!({"tool_index": 0, "tool_name": "exec_command", "tool_call_id": "c",
        "input_chars": 3, "result_at": "2026-02-01T08:00:06Z", "result_chars": 9});
    tool.as_object_mut()
        .unwrap()
        .extend(status.as_object().unwrap().clone());
    tool
}

fn outcome(status: Json) -> ToolOutcome {
    let step = parse(&[round("s", "r", "2026-02-01T08:00:00Z", tool(status))]);
    match &step.output.messages[1].message.blocks[0] {
        Block::ToolResult { outcome, .. } => outcome.clone(),
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_tool_without_its_timing_event_is_still_called_and_its_status_is_not_guessed() {
    assert_eq!(outcome(json!({"is_error": false})), ToolOutcome::Ok);
    assert_eq!(
        outcome(json!({"is_error": null, "command_exit_code": 3})),
        ToolOutcome::Error {
            reason: Some(ErrorReason::ExitCode(3))
        }
    );
    assert!(matches!(
        outcome(json!({"is_error": null})),
        ToolOutcome::Unknown { .. }
    ));
}

#[test]
fn interleaved_sessions_keep_their_earliest_start() {
    let none = tool(json!({}));
    let step = parse(&[
        round("a", "1", "2026-02-01T08:00:00Z", none.clone()),
        round("b", "1", "2026-02-01T07:00:00Z", none.clone()),
        round("a", "2", "2026-02-01T06:00:00Z", none.clone()),
        round("a", "3", "2026-02-01T09:00:00Z", none),
    ]);
    let stated: Vec<_> = step
        .output
        .sessions
        .iter()
        .map(|session| session.id.to_string())
        .collect();
    assert_eq!(stated, ["tracelab:a", "tracelab:b", "tracelab:a"]);
    let ids: std::collections::BTreeSet<_> = step
        .output
        .messages
        .iter()
        .map(|row| row.message.id.to_string())
        .collect();
    assert_eq!(ids.len(), step.output.messages.len());
}

#[test]
fn a_round_without_its_names_is_unreadable_and_the_next_is_read() {
    let step = parse(&[
        json!({"timing_events": [], "tools": []}),
        round("a", "1", "2026-02-01T08:00:00Z", tool(json!({}))),
    ]);
    assert_eq!(step.counts.unreadable.values().sum::<u64>(), 1);
    assert_eq!(step.output.sessions.len(), 1);
}
