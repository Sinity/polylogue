use super::*;
use crate::parse::run_document;
use serde_json::json;

/// The rule as a file found at a location meets it: its first bytes alone.
fn recognize(path: &std::path::Path, head: &[u8]) -> bool {
    super::recognize(path, &crate::document::Head::new(head))
}

/// The rule as a file found at a location meets it: its first bytes alone.
fn recognize_design(path: &std::path::Path, head: &[u8]) -> bool {
    super::recognize_design(path, &crate::document::Head::new(head))
}

fn conv(messages: Vec<Json>) -> Json {
    json!({"uuid": "c1", "name": "Named", "summary": "", "created_at": "2026-01-01T00:00:00Z",
           "updated_at": "2026-01-01T00:10:00Z", "account": {"uuid": "acc"},
           "chat_messages": messages})
}

fn m(uuid: &str, sender: &str, parent: &str, at: &str, content: Json) -> Json {
    json!({"uuid": uuid, "text": "", "content": content, "sender": sender,
           "created_at": at, "updated_at": at, "attachments": [], "files": [],
           "parent_message_uuid": parent})
}

fn run(convs: Vec<Json>) -> crate::parse::ParseStep {
    crate::export::fixture::parse(
        &mut Parse::Export(Box::new(Export)),
        &serde_json::to_vec(&convs).unwrap(),
    )
    .unwrap()
}

/// docs/capture.md: a sender the reader does not know is an unreadable
/// record, and the conversation's other messages are read.
#[test]
fn an_unknown_sender_is_an_unreadable_message() {
    let step = run(vec![conv(vec![
        m(
            "u1",
            "human",
            ROOT_PARENT,
            "2026-01-01T00:00:00Z",
            json!([{"type": "text", "text": "hello"}]),
        ),
        m(
            "u2",
            "narrator",
            "u1",
            "2026-01-01T00:00:01Z",
            json!([{"type": "text", "text": "aside"}]),
        ),
    ])]);
    assert_eq!(step.output.messages.len(), 1);
    assert_eq!(
        step.counts
            .unreadable
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        ["narrator: unknown role narrator"]
    );
}

#[test]
fn a_turn_with_a_server_tool_keeps_call_and_result_together() {
    let step = run(vec![conv(vec![
        m(
            "u1",
            "human",
            ROOT_PARENT,
            "2026-01-01T00:00:00Z",
            json!([{"type": "text", "text": "search it"}]),
        ),
        m(
            "a1",
            "assistant",
            "u1",
            "2026-01-01T00:00:05Z",
            json!([
                {"type": "thinking", "thinking": "", "summaries": [{"summary": "planning"}],
                 "thinking_hidden": true, "signature": "sig"},
                {"type": "tool_use", "id": "t1", "name": "web_search", "input": {"query": "q"}},
                {"type": "tool_result", "tool_use_id": "t1", "name": "web_search", "is_error": false,
                 "content": [{"type": "text", "text": "found"}]},
                {"type": "token_budget", "remaining": 1000},
                {"type": "text", "text": "Here it is."}
            ]),
        ),
    ])]);
    let msgs: Vec<&Message> = step.output.messages.iter().map(|r| &r.message).collect();
    assert_eq!(msgs.len(), 2);
    assert_eq!(msgs[0].parent, None, "the root placeholder is no parent");
    assert_eq!(msgs[1].parent.as_ref().unwrap().native().as_str(), "u1");
    let kinds: Vec<&str> = msgs[1]
        .blocks
        .iter()
        .map(|b| match b {
            Block::Thinking { .. } => "thinking",
            Block::ToolCall { .. } => "call",
            Block::ToolResult { .. } => "result",
            Block::Text { .. } => "text",
            _ => "other",
        })
        .collect();
    assert_eq!(kinds, ["thinking", "call", "result", "other", "text"]);
    match &msgs[1].blocks[1] {
        Block::ToolCall {
            call_id,
            tool,
            action,
            input,
            ..
        } => {
            assert_eq!(call_id.as_deref(), Some("t1"));
            assert_eq!(tool.as_deref(), Some("web_search"));
            assert_eq!(*action, polylogue_model::ToolAction::Web);
            assert_eq!(*input, json!({"query": "q"}));
        }
        other => panic!("{other:?}"),
    }
    match &msgs[1].blocks[2] {
        Block::ToolResult {
            call_id,
            outcome,
            output,
            ..
        } => {
            assert_eq!(call_id.as_deref(), Some("t1"));
            assert_eq!(*outcome, polylogue_model::ToolOutcome::Ok);
            assert_eq!(output.as_deref(), Some("found"));
        }
        other => panic!("{other:?}"),
    }
    match &msgs[1].blocks[0] {
        Block::Thinking { text, redacted, .. } => {
            assert_eq!(text.as_deref(), Some("planning"));
            assert!(*redacted);
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(step.counts.records, 3);
}

#[test]
fn branches_are_kept_and_old_flat_text_is_read() {
    let mut old = m(
        "u0",
        "human",
        ROOT_PARENT,
        "2026-01-01T00:00:00Z",
        json!([]),
    );
    old["text"] = json!("plain old text");
    let step = run(vec![conv(vec![
        old,
        m(
            "a1",
            "assistant",
            "u0",
            "2026-01-01T00:00:01Z",
            json!([{"type": "text", "text": "first answer"}]),
        ),
        m(
            "a2",
            "assistant",
            "u0",
            "2026-01-01T00:00:02Z",
            json!([{"type": "text", "text": "retried answer"}]),
        ),
    ])]);
    let texts: Vec<String> = step
        .output
        .messages
        .iter()
        .map(|r| r.message.text())
        .collect();
    assert_eq!(texts, ["plain old text", "first answer", "retried answer"]);
    assert!(
        step.output.messages[1..].iter().all(|r| r
            .message
            .parent
            .as_ref()
            .unwrap()
            .native()
            .as_str()
            == "u0")
    );
}

#[test]
fn uploads_keep_name_size_and_extracted_text() {
    let mut u = m(
        "u1",
        "human",
        ROOT_PARENT,
        "2026-01-01T00:00:00Z",
        json!([{"type": "text", "text": "read this"}]),
    );
    u["attachments"] = json!([{"id": "file-text", "file_name": "a.txt", "file_size": 5, "file_type": "text/plain",
                               "extracted_content": "hello"}]);
    u["files"] = json!([{"file_uuid": "f-1", "file_name": "pic.png", "file_kind": "image"}]);
    u["files_v2"] = json!([{"uuid": "file-pdf", "file_name": "sheet.pdf", "size_bytes": 128}]);
    let step = run(vec![conv(vec![u])]);
    let blocks = &step.output.messages[0].message.blocks;
    assert!(
        matches!(&blocks[1], Block::File(a) if a.name.as_deref() == Some("a.txt") && a.size == Some(5)
            && a.source_id.as_deref() == Some("file-text") && a.blob.is_none())
    );
    assert!(matches!(&blocks[2], Block::Image(a) if a.source_id.as_deref() == Some("f-1")));
    assert!(
        matches!(&blocks[3], Block::File(a) if a.source_id.as_deref() == Some("file-pdf")
            && a.size == Some(128) && a.blob.is_none())
    );
    let [row] = step.output.documents.as_slice() else {
        panic!("the uploaded file has one supplied extraction");
    };
    assert_eq!(row.document.title.as_deref(), Some("a.txt"));
    assert_eq!(
        row.document.blocks,
        vec![Block::Text {
            text: "hello".into()
        }]
    );
    assert_eq!(row.document.metadata["message"], "claude-ai:u1");
    assert_eq!(row.document.metadata["attachment_position"], 0);
}

#[test]
fn messages_without_uuids_keep_content_ids_and_source_order() {
    let at = |text: &str, time: &str| {
        let mut x = m("", "human", ROOT_PARENT, time, json!([]));
        x.as_object_mut().unwrap().remove("uuid");
        x["text"] = json!(text);
        x
    };
    let later = "2026-01-01T00:01:00Z";
    let earlier = "2026-01-01T00:00:00Z";
    let before = run(vec![conv(vec![at("draft", later), at("repeat", earlier)])]);
    let after = run(vec![conv(vec![
        at("edited draft", later),
        at("repeat", earlier),
        at("repeat", later),
    ])]);
    let before = before.output.messages;
    let after = after.output.messages;
    assert_eq!(before[0].message.text(), "draft");
    assert_eq!(before[1].message.text(), "repeat");
    assert_ne!(before[0].message.id, after[0].message.id);
    assert_eq!(before[1].message.id, after[1].message.id);
    let first = after[1]
        .message
        .id
        .native()
        .as_str()
        .strip_suffix("-0")
        .unwrap();
    assert_eq!(after[2].message.id.native().as_str(), format!("{first}-1"));
    assert!(after.iter().all(|row| row.id_kind == IdKind::Content));
}

#[test]
fn recognizers_tell_the_exports_apart() {
    let claude = b"[{\"uuid\": \"3b33\", \"name\": \"x\"";
    let chatgpt = b"[{\"title\": \"Draft\", \"create_time\": 1";
    let p = Path::new("/x.zip!/conversations.json");
    assert!(recognize(p, claude));
    assert!(!recognize(p, chatgpt));
    assert!(!crate::chatgpt::recognize(
        p,
        &crate::document::Head::new(claude)
    ));
    assert!(crate::chatgpt::recognize(
        p,
        &crate::document::Head::new(chatgpt)
    ));
    let d = Path::new("/x.zip!/design_chats/05c0.json");
    assert!(recognize_design(d, b"{\"uuid\": \"05c0\""));
    assert!(!recognize_design(
        Path::new("/x/projects/1.json"),
        b"{\"uuid\": \"1\""
    ));
}

#[test]
fn a_design_chat_is_a_linear_session() {
    let chat = json!({"uuid": "d1", "title": "Landing page", "project": {"uuid": "p", "name": "P"},
    "created_at": "2026-01-01T00:00:00Z", "updated_at": "2026-01-01T00:01:00Z",
    "messages": [
        {"uuid": "m1", "role": "user", "created_at": "2026-01-01T00:00:00Z",
         "content": {"role": "user", "content": "make it blue", "attachments": [],
                     "authorName": "O", "id": "x", "timestamp": "2026-01-01T00:00:00Z"}},
        {"uuid": "m2", "role": "assistant", "created_at": "2026-01-01T00:00:30Z",
         "content": {"role": "assistant", "content": "Done.", "attachments": []}}
    ]});
    let step = run_document(&Design, &serde_json::to_vec(&chat).unwrap()).unwrap();
    let msgs: Vec<&Message> = step.output.messages.iter().map(|r| &r.message).collect();
    assert_eq!(msgs[0].session.to_string(), "claude-design:d1");
    assert_eq!(msgs[1].parent.as_ref().unwrap().native().as_str(), "m1");
    assert_eq!(msgs[1].text(), "Done.");
    assert_eq!(step.counts.records, 3);
}

#[test]
fn a_design_chat_delivers_the_bytes_of_its_inline_images() {
    // "AQID" is base64 for the bytes 1, 2, 3.
    let chat = json!({"uuid": "d1", "created_at": "2026-01-01T00:00:00Z",
    "messages": [
        {"uuid": "m1", "role": "assistant", "created_at": "2026-01-01T00:00:30Z",
         "content": {"role": "assistant", "attachments": [], "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AQID"}},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "invalid!!"}}
         ]}}
    ]});
    let step = run_document(&Design, &serde_json::to_vec(&chat).unwrap()).unwrap();
    assert_eq!(step.output.blobs.len(), 1);
    assert_eq!(step.output.blobs[0].bytes, vec![1, 2, 3]);
    assert_eq!(step.output.blobs[0].hash, BlobHash::of(&[1, 2, 3]));
    let blocks = &step.output.messages[0].message.blocks;
    assert!(matches!(&blocks[1], Block::Image(a)
        if a.failure == Some(polylogue_model::AttachmentFailure::InvalidBase64) && a.blob.is_none()));
}

#[test]
fn a_compaction_summary_marks_the_discontinuity_before_its_message() {
    let mut later = m(
        "u2",
        "human",
        "a1",
        "2026-01-01T00:05:00Z",
        json!([{"type": "text", "text": "go on"}]),
    );
    later["compaction_summary"] = json!([{"type": "text", "text": "Summary of earlier turns.",
                                          "citations": []}]);
    let step = run(vec![conv(vec![
        m(
            "u1",
            "human",
            ROOT_PARENT,
            "2026-01-01T00:00:00Z",
            json!([{"type": "text", "text": "hi"}]),
        ),
        m(
            "a1",
            "assistant",
            "u1",
            "2026-01-01T00:00:05Z",
            json!([{"type": "text", "text": "hello"}]),
        ),
        later,
    ])]);
    let event = step
        .output
        .events
        .iter()
        .find(|e| e.event.kind == "compaction")
        .unwrap();
    assert_eq!(event.event.after.as_ref().unwrap().native().as_str(), "a1");
    let boundary: polylogue_model::CompactionBoundary =
        serde_json::from_value(event.event.data.clone()).unwrap();
    let summary = step
        .output
        .messages
        .iter()
        .find(|row| Some(&row.message.id) == boundary.summary.as_ref())
        .unwrap();
    assert_eq!(summary.message.text(), "Summary of earlier turns.");
    assert_eq!(
        summary.message.prompt_kind,
        Some(PromptKind::CompactionSummary)
    );
    assert_eq!(
        polylogue_model::WrittenBy::of(&summary.message),
        polylogue_model::WrittenBy::Harness
    );
    assert_eq!(step.output.messages.len(), 4);
    assert_eq!(step.output.messages[2].message.id, summary.message.id);
    assert_eq!(
        summary.message.attrs["content"][0]["fields"]["citations"],
        json!([])
    );
    assert!(
        !step
            .counts
            .unread_fields
            .keys()
            .any(|k| k.contains("compaction_summary")),
        "{:?}",
        step.counts.unread_fields
    );
}

#[test]
fn unknown_summary_parts_leave_an_explicit_boundary_without_an_empty_message() {
    let mut next = m(
        "next",
        "human",
        ROOT_PARENT,
        "2026-01-01T00:05:00Z",
        json!([{"type":"text","text":"continue"}]),
    );
    next["compaction_summary"] =
        json!([{"type":"future_summary","payload":"kept in original input"}]);
    let step = run(vec![conv(vec![next])]);
    assert_eq!(step.output.messages.len(), 1);
    assert_eq!(step.output.messages[0].message.text(), "continue");
    let boundary = step
        .output
        .events
        .iter()
        .find(|row| row.event.kind == "compaction")
        .unwrap();
    assert!(boundary.event.data["summary"].is_null());
}

#[test]
fn a_message_without_a_time_stays_after_the_message_before_it() {
    let mut untimed = m(
        "b",
        "assistant",
        "a",
        "2026-01-01T00:00:00Z",
        json!([{"type": "text", "text": "b"}]),
    );
    untimed["created_at"] = Json::Null;
    let step = run(vec![conv(vec![
        m(
            "a",
            "human",
            ROOT_PARENT,
            "2026-01-01T00:00:10Z",
            json!([{"type": "text", "text": "a"}]),
        ),
        untimed,
        m(
            "c",
            "human",
            "b",
            "2026-01-01T00:00:20Z",
            json!([{"type": "text", "text": "c"}]),
        ),
    ])]);
    let texts: Vec<_> = step
        .output
        .messages
        .iter()
        .map(|r| r.message.text())
        .collect();
    assert_eq!(texts, ["a", "b", "c"]);
}
