//! A `tool:<session>#<call id>` reference selects that one call in the
//! `tool_calls` unit (docs/references.md).
use super::*;
use serde_json::{Value, json};

fn rows(fixture: &WriterArchive, text: &str) -> Vec<Value> {
    let program = compile(text, &opts(&[])).unwrap_or_else(|error| panic!("{text}: {error}"));
    let reads = fixture.reads().unwrap();
    let reader = reads.reader().unwrap();
    let mut rows = reader.query_rows(&program).unwrap();
    for row in &mut rows {
        polylogue_store::query::execute::present(&program, row).unwrap();
    }
    rows
}

#[test]
fn a_tool_call_reference_selects_its_call() {
    let mut call_ids = vec![];
    let mut sessions = vec![];
    for (id, commands) in [
        ("claude-code:a#native", ["first", "second"]),
        ("claude-code:b", ["third", "fourth"]),
    ] {
        let message = format!("{id}-m");
        call_ids.extend((0..commands.len()).map(|n| format!("{message}-{n}")));
        sessions.push((session_of(id), shell_turn(id, &message, &commands)));
    }
    let fixture = written(sessions);
    assert_eq!(
        rows(
            &fixture,
            &format!(
                "tool_calls where tool:claude-code:a%23native#{} | fields command",
                call_ids[1]
            )
        ),
        [json!({"command": "second"})]
    );
    assert_eq!(
        rows(
            &fixture,
            &format!(
                "tool_calls where tool:claude-code:b#{} | fields command",
                call_ids[2]
            )
        ),
        [json!({"command": "third"})]
    );
    // A call of another session is not selected by this session's reference.
    assert!(
        rows(
            &fixture,
            &format!(
                "tool_calls where tool:claude-code:a%23native#{}",
                call_ids[2]
            )
        )
        .is_empty()
    );
    // A tool's name still matches by name.
    assert_eq!(rows(&fixture, "tool_calls where tool:Bash").len(), 4);
}

/// A call ID holding the reference's own separators, as AI Studio writes
/// them (`5:abcde#code:1:x`), is found again by the reference Polylogue
/// prints for it, and the printed text names no other call.
#[test]
fn a_printed_reference_to_a_call_with_separators_selects_that_call() {
    let session = "claude-code:s";
    let message = format!("{session}#id:5:abcde");
    let fixture = written(vec![(
        session_of(session),
        shell_turn(session, &message, &["first", "second"]),
    )]);
    let call = format!("{message}-1");
    let printed = polylogue_model::Reference::ToolCall(
        polylogue_model::SessionId::parse(session).unwrap(),
        call.clone(),
    )
    .to_string();
    assert_eq!(
        printed
            .parse::<polylogue_model::Reference>()
            .unwrap()
            .to_string(),
        printed
    );
    let body = printed.strip_prefix("tool:").unwrap();
    assert_eq!(
        rows(
            &fixture,
            &format!("tool_calls where tool:{body} | fields command")
        ),
        [json!({"command": "second"})]
    );
}

/// IDs are opaque and case-exact: a session reference spelled in another
/// case names nothing, in a reference and in an ID condition alike.
#[test]
fn a_reference_in_another_case_names_no_session() {
    let fixture = written(vec![(
        session_of("claude-code:1ABCdef0-0000"),
        shell_turn(
            "claude-code:1ABCdef0-0000",
            "claude-code:1ABCdef0-0000-m",
            &["first"],
        ),
    )]);
    let ids = |text: &str| -> Vec<Value> {
        rows(&fixture, &format!("{text} | fields id"))
            .into_iter()
            .map(|row| row["id"].clone())
            .collect()
    };
    for text in [
        "sessions where session:claude-code:1ABCdef0-0000",
        "sessions where id:claude-code:1ABCdef0-0000",
    ] {
        assert_eq!(ids(text), [json!("claude-code:1ABCdef0-0000")], "{text}");
        let other_case = text.replace("1ABC", "1abc");
        let program = compile(&other_case, &opts(&[])).unwrap();
        let reads = fixture.reads().unwrap();
        let reader = reads.reader().unwrap();
        // A reference is refused as naming nothing; a condition matches nothing.
        match reader.query_rows(&program) {
            Ok(rows) => assert!(rows.is_empty(), "{other_case}: {rows:?}"),
            Err(refused) => assert!(
                matches!(
                    &refused,
                    polylogue_store::StoreError::Selection {
                        code: polylogue_model::Code::NotFound,
                        ..
                    }
                ),
                "{other_case}: {refused:?}"
            ),
        }
    }
}
