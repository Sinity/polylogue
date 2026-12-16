use super::*;
use crate::parse::run_document;
use serde_json::json;

fn parse(markdown: &str) -> crate::ParseStep {
    let value = json!({"source":"antigravity_language_server", "cascadeId":"cascade-1", "title":"Checks", "markdown":markdown,
        "workspaceName":"example", "lastModifiedTime":"2026-03-05T04:21:34Z"});
    run_document(&Antigravity, &serde_json::to_vec(&value).unwrap()).unwrap()
}

#[test]
fn headings_preserve_authorship_and_unknown_times() {
    let result = parse(
        "# Chat Session\nNote: exported\n\n### User Input\n\nRun checks.\n\n### Planner Response\n\nDone.\n",
    );
    assert_eq!(
        result.output.sessions[0].id.to_string(),
        "antigravity:cascade-1"
    );
    assert_eq!(
        result.output.sessions[0].title.as_ref().unwrap().text,
        "Checks"
    );
    assert_eq!(result.output.messages.len(), 2);
    assert_eq!(result.output.messages[0].message.role, Role::User);
    assert_eq!(
        result.output.messages[0].message.prompt_kind,
        Some(PromptKind::Prose)
    );
    assert_eq!(result.output.messages[1].message.role, Role::Assistant);
    assert!(
        result
            .output
            .messages
            .iter()
            .all(|m| m.message.at.is_none())
    );
    assert_eq!(result.counts.records, 3);
}

#[test]
fn activity_inside_user_sections_is_an_assistant_action() {
    let result = parse(
        "### User Input\nPrompt\n\n*Viewed [file](src/main.rs)*\n\n*Edited relevant file*\n\nMore prose\n*I think this is useful*\n",
    );
    let messages: Vec<_> = result.output.messages.iter().map(|r| &r.message).collect();
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[1].role, Role::Assistant);
    assert!(
        matches!(&messages[1].blocks[0], Block::ToolCall {tool:Some(t), path:Some(p), ..} if t=="viewed_file" && p=="src/main.rs")
    );
    assert_eq!(messages[1].blocks.len(), 2);
    assert!(matches!(&messages[2].blocks[0], Block::Text {text} if text.contains("*I think")));
}

#[test]
fn command_markers_accept_heredocs_and_incomplete_markers_stay_prose() {
    let result = parse(
        "### Planner Response\n*User accepted the command `cat <<EOF\nhello\nEOF`*\n\n*User accepted the command `unfinished\nrest",
    );
    assert!(
        matches!(&result.output.messages[0].message.blocks[0], Block::ToolCall {command:Some(c), ..} if c=="cat <<EOF\nhello\nEOF")
    );
    assert!(
        matches!(&result.output.messages[1].message.blocks[0], Block::Text{text} if text.contains("unfinished\nrest"))
    );
}

#[test]
fn identical_runs_have_distinct_ids_stable_after_unrelated_insertions() {
    let first = parse("### Planner Response\nA\n*Edited relevant file*\nB\n*Edited relevant file*");
    let second = parse(
        "### Planner Response\nNew\n*Checked command status*\nA\n*Edited relevant file*\nB\n*Edited relevant file*",
    );
    let edits = |s: &crate::ParseStep| {
        s.output.messages.iter().filter(|r| matches!(&r.message.blocks[0], Block::ToolCall {tool:Some(t), ..} if t=="edited_file")).map(|r| r.message.id.clone()).collect::<Vec<_>>()
    };
    let ids = edits(&first);
    assert_eq!(ids, edits(&second));
    assert_ne!(ids[0], ids[1]);
}

#[test]
fn unstructured_exports_and_empty_exports_keep_their_meaning() {
    let result = parse("# Chat Session\n\nNote: generated export\n\nUnstructured transcript body.");
    assert_eq!(result.output.messages.len(), 1);
    assert!(
        matches!(&result.output.messages[0].message.blocks[0], Block::Text{text} if text=="Unstructured transcript body.")
    );
    assert!(parse("# Chat Session\n\n").output.messages.is_empty());
    let invalid = run_document(&Antigravity, b"{\"markdown\":\"text\"}").unwrap();
    assert!(invalid.output.sessions.is_empty());
}

#[test]
fn an_unclosed_command_does_not_swallow_later_activity() {
    let result = parse(
        "### Planner Response\n*User accepted the command `unfinished\n*Edited relevant file*\n",
    );
    assert_eq!(result.output.messages.len(), 2);
    assert!(
        matches!(&result.output.messages[1].message.blocks[0],Block::ToolCall {tool:Some(t),..} if t=="edited_file")
    );
}

#[test]
fn source_update_time_belongs_to_metadata_without_inventing_message_times() {
    let parsed = parse("### User Input\nQuestion\n");
    let event = parsed
        .output
        .events
        .iter()
        .find(|e| e.event.kind == "antigravity_session")
        .unwrap();
    assert_eq!(
        event.event.at,
        crate::time::rfc3339(&json!("2026-03-05T04:21:34Z"))
            .map(crate::time::SourceTime::timestamp)
    );
    assert_eq!(event.event.data["workspaceName"], "example");
    assert!(event.event.data.get("markdown").is_none());
    assert!(
        parsed
            .output
            .messages
            .iter()
            .all(|row| row.message.at.is_none())
    );
    let value = json!({"source":"antigravity_language_server","cascadeId":"one","markdown":"### User Input\nQuestion","lastModifiedTime":"unreadable"});
    let parsed = run_document(&Antigravity, &serde_json::to_vec(&value).unwrap()).unwrap();
    assert!(parsed.output.events[0].event.at.is_none());
    assert_eq!(
        parsed.output.events[0].event.data["lastModifiedTime"],
        "unreadable"
    );
}

#[test]
fn opaque_bytes_and_the_export_share_the_named_session() {
    let parser = open(Path::new(
        "/synthetic/.gemini/antigravity/conversations/one.pb",
    ))
    .unwrap();
    let ([parsed], _) = parser
        .steps(None, b"opaque bytes", 0, false)
        .map(|(steps, state)| (<[_; 1]>::try_from(steps).expect("one step"), state))
        .unwrap();
    assert_eq!(parsed.output.sessions[0].id.to_string(), "antigravity:one");
    assert_eq!(
        parsed.output.events[0].event.session,
        Some(parsed.output.sessions[0].id.clone())
    );
    assert!(parsed.output.messages.is_empty());
}

#[test]
fn large_multiline_commands_and_unclosed_markers_keep_all_their_content() {
    let command = format!("cat <<EOF\n{}EOF", "body\n".repeat(50_000));
    for closed in [false, true] {
        let body = format!(
            "*User accepted the command `{command}{}",
            if closed { "`*" } else { "" }
        );
        let parsed = parse(&format!("### Planner Response\n{body}"));
        assert_eq!(parsed.output.messages.len(), 1);
        let blocks = &parsed.output.messages[0].message.blocks;
        assert_eq!(blocks.len(), 1);
        if closed {
            assert!(
                matches!(&blocks[0], Block::ToolCall { command: Some(found), .. } if found == &command)
            );
        } else {
            assert!(matches!(&blocks[0], Block::Text { text } if text == &body));
        }
    }
}

/// A conversation waiting for conversion is counted with the reason a
/// person can act on; a converted one is used; the encrypted file itself is
/// set aside with its reason, not shown as read.
#[test]
fn conversion_records_say_why_a_conversation_has_no_transcript_yet() {
    let record = |status: &str, error: Option<&str>| {
        let bytes = serde_json::to_vec(&serde_json::json!({
            "source": "antigravity_conversion", "cascadeId": "one",
            "conversationFile": {"size": 6, "modified_seconds": 1, "modified_nanoseconds": 2},
            "server_pid": null, "status": status, "error": error,
        }))
        .unwrap();
        crate::parse::run_document(&Antigravity, &bytes).unwrap()
    };
    let waiting = record("server_unavailable", None);
    assert_eq!(waiting.counts.records, 1);
    let reasons: Vec<_> = waiting.counts.unreadable.keys().cloned().collect();
    assert_eq!(reasons.len(), 1);
    assert!(
        reasons[0].contains(
            "waits for the language server of the Antigravity app that keeps ~/.gemini/antigravity,"
        ),
        "{reasons:?}"
    );
    assert!(
        waiting.counts.unread_fields.is_empty(),
        "{:?}",
        waiting.counts.unread_fields
    );
    let refused = record(
        "not_converted",
        Some("ConvertTrajectoryToMarkdown: missing Markdown"),
    );
    assert!(
        refused
            .counts
            .unreadable
            .keys()
            .any(|r| r.contains("missing Markdown")),
        "{:?}",
        refused.counts.unreadable
    );
    let converted = record("converted", None);
    assert!(converted.counts.unreadable.is_empty());
    let file = crate::parse::run_document(
        &ConversationFile {
            session: polylogue_model::SessionId::parse("antigravity:one").unwrap(),
        },
        b"\x92\xa1opaque",
    )
    .unwrap();
    assert!(
        file.counts.skipped.keys().any(|r| r.contains("encrypted")),
        "{:?}",
        file.counts.skipped
    );
}

#[test]
fn fenced_examples_stay_the_speakers_text() {
    let example = "~~~~markdown\n### User Input\n\nfake\n\n```\n*Edited relevant file*\n```\n~~~~";
    let result = parse(&format!(
        "### User Input\n\nShow the format.\n\n### Planner Response\n\nIt looks like:\n\n{example}\n\n*Edited relevant file*\n"
    ));
    let rows: Vec<_> = result.output.messages.iter().map(|r| &r.message).collect();
    assert_eq!(rows.len(), 3, "{rows:#?}");
    assert_eq!(rows[0].role, Role::User);
    assert_eq!(rows[1].role, Role::Assistant);
    assert_eq!(rows[1].text(), format!("It looks like:\n\n{example}"));
    // Only the marker outside the fence is activity.
    assert!(matches!(&rows[2].blocks[..], [Block::ToolCall { .. }]));
}
