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
        Block::Thinking {
            text,
            summary,
            redacted,
            ..
        } => {
            assert_eq!(text.as_deref(), None);
            assert_eq!(summary.as_deref(), Some("planning"));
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
    let chat = json!({"uuid": "d1", "created_at": "2026-01-01T00:00:00Z",
    "messages": [
        {"uuid": "m1", "role": "assistant", "created_at": "2026-01-01T00:00:30Z",
         "hidden": {"type":"image","source":{"type":"base64","data":"Yg=="}},
         "content": {"role": "assistant", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AQID"}},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "invalid!!"}}
         ], "attachments": [
            {"id":"doc","type":"document","file_name":"notes.pdf",
             "source":{"type":"base64","media_type":"application/pdf","data":"AQID"}}
         ]}}
    ]});
    let step = run_document(&Design, &serde_json::to_vec(&chat).unwrap()).unwrap();
    assert_eq!(step.output.blobs.len(), 2);
    assert_eq!(step.output.blobs[0].bytes, b"b");
    assert_eq!(step.output.blobs[1].bytes, [1, 2, 3]);
    assert_eq!(step.output.blobs[1].hash, BlobHash::of(&[1, 2, 3]));
    let blocks = &step.output.messages[0].message.blocks;
    assert!(
        matches!(&blocks[0], Block::Image(a) if a.direction == AttachmentDirection::Output
        && a.blob == Some(BlobHash::of(&[1, 2, 3])))
    );
    assert!(matches!(&blocks[1], Block::Image(a)
        if a.failure == Some(polylogue_model::AttachmentFailure::InvalidBase64) && a.blob.is_none()));
    assert!(
        matches!(&blocks[2], Block::File(a) if a.direction == AttachmentDirection::Output
        && a.blob == Some(BlobHash::of(&[1, 2, 3])) && a.source_id.as_deref() == Some("doc")
        && a.name.as_deref() == Some("notes.pdf") && a.media_type.as_deref() == Some("application/pdf"))
    );
}

#[test]
fn claude_media_keeps_hidden_originals_and_skips_rejected_duplicates() {
    use polylogue_model::AttachmentFailure::InvalidBase64;

    let first = json!({
        "extension": {"entries": [
            {"type":"image","source":{"type":"base64","data":"Yg=="}}
        ]},
        "uuid":"a1", "sender":"assistant", "created_at":"2026-01-01T00:00:01Z",
        "content":[
            {"type":"document","title":"évidence","source":{"type":"base64","data":"YQ=="}},
            {"type":"image","source":{"type":"base64","data":"YQ==\n"}},
            {"type":"tool_result","tool_use_id":"t1","content":[
                {"type":"image","source":{"type":"base64","data":"YQ=="}}
            ]},
            {"type":"image","source":{"type":"base64","data":""}},
            {"type":"image","source":{"type":"base64"}},
            {"type":"image","source":{"type":"url","url":"https://example.test/image"}}
        ]
    });
    let mut duplicate = m(
        "a1",
        "assistant",
        "u1",
        "2026-01-01T00:00:02Z",
        json!([
            {"type":"image","source":{"type":"base64","data":"Yw=="}}
        ]),
    );
    duplicate["hidden"] = json!({"type":"document","source":{"type":"base64","data":"ZA=="}});
    duplicate["compaction_summary"] = json!([{"type":"text","text":"Independent summary."}]);
    let step = run(vec![conv(vec![
        m(
            "u1",
            "human",
            ROOT_PARENT,
            "2026-01-01T00:00:00Z",
            json!([{"type":"text","text":"hello"}]),
        ),
        first,
        duplicate,
    ])]);
    let blobs = step.output.blobs;
    let expected: &[&[u8]] = &[b"b", b"a", b""];
    assert_eq!(blobs.len(), expected.len());
    for (blob, &bytes) in blobs.iter().zip(expected) {
        assert_eq!(blob.bytes, bytes);
        assert_eq!(blob.hash, BlobHash::of(bytes));
        assert_eq!(blob.size, bytes.len() as u64);
    }
    assert_eq!(step.counts.used["assistant"], 2);
    assert_eq!(step.output.messages.len(), 3);
    let blocks = &step.output.messages[1].message.blocks;
    assert!(
        matches!(&blocks[0], Block::File(a) if a.name.as_deref() == Some("évidence")
        && a.direction == AttachmentDirection::Output && a.blob == Some(BlobHash::of(b"a"))
        && a.size == Some(1) && a.failure.is_none())
    );
    assert!(
        matches!(&blocks[1], Block::Image(a) if a.failure == Some(InvalidBase64) && a.blob.is_none())
    );
    assert!(matches!(&blocks[2], Block::ToolResult { attachments, .. }
        if attachments.len() == 1 && attachments[0].blob == Some(BlobHash::of(b"a"))
        && attachments[0].direction == AttachmentDirection::Output));
    assert!(matches!(&blocks[3], Block::Image(a)
        if a.blob == Some(BlobHash::of(b"")) && a.size == Some(0) && a.failure.is_none()));
    assert!(
        matches!(&blocks[4], Block::Image(a) if a.failure == Some(InvalidBase64) && a.blob.is_none())
    );
    assert!(matches!(&blocks[5], Block::Image(a)
        if a.url.as_deref() == Some("https://example.test/image") && a.blob.is_none()
        && a.failure.is_none() && a.size.is_none()));
    let summary = &step.output.messages[2].message;
    assert_eq!(summary.text(), "Independent summary.");
    assert_eq!(summary.parent.as_ref().unwrap().native().as_str(), "u1");
    assert_eq!(summary.at.unwrap().unix_ms(), 1_767_225_602_000);
    let event = step
        .output
        .events
        .iter()
        .find(|event| event.event.kind == "compaction")
        .unwrap();
    assert_eq!(event.event.at, summary.at);
    assert_eq!(event.event.after, summary.parent);
    let boundary: polylogue_model::CompactionBoundary =
        serde_json::from_value(event.event.data.clone()).unwrap();
    assert_eq!(boundary.summary, Some(summary.id.clone()));
}

#[test]
fn claude_code_inline_media_keeps_input_output_and_original_multiplicity() {
    let image = json!({"type":"image","source":{"type":"base64","data":"YQ=="}});
    let content = json!([image.clone(), {
        "type":"tool_result","tool_use_id":"t1","content":[image]
    }]);
    let mut blobs = Vec::new();
    let blocks = crate::claude_code::blocks::blocks(&json!({}), &content, &mut blobs);
    let hash = Some(BlobHash::of(b"a"));
    assert!(matches!(&blocks[0], Block::Image(a)
        if a.direction == AttachmentDirection::Input && a.blob == hash));
    assert!(matches!(&blocks[1], Block::ToolResult { attachments, .. }
        if attachments.len() == 1 && attachments[0].direction == AttachmentDirection::Output
        && attachments[0].blob == hash));
    assert_eq!(blobs.len(), 2);
    assert!(
        blobs
            .iter()
            .all(|blob| blob.bytes == b"a" && Some(blob.hash) == hash)
    );
}

#[test]
fn unnamed_claude_media_uses_the_retained_hash_in_its_content_name() {
    let media = json!([{"type":"image","source":{"type":"base64","data":"YQ=="}}]);
    let message = m("", "human", ROOT_PARENT, "2026-01-01T00:00:00Z", media);
    let expected = vec![Block::Image(Attachment {
        direction: AttachmentDirection::Input,
        blob: Some(BlobHash::of(b"a")),
        size: Some(1),
        ..Default::default()
    })];
    for _ in 0..2 {
        let step = run(vec![conv(vec![message.clone(), message.clone()])]);
        assert_eq!(step.output.blobs.len(), 1);
        let rows = step.output.messages;
        let name = crate::content_ids::unnumbered_message_id(
            &rows[0].message.session,
            Role::User,
            &expected,
        )
        .unwrap();
        assert_eq!(rows.len(), 2);
        for (slot, row) in rows.iter().enumerate() {
            assert_eq!(row.id_kind, IdKind::Content);
            assert_eq!(row.message.blocks, expected);
            assert_eq!(row.message.id.native().as_str(), format!("{name}-{slot}"));
        }
    }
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

/// A message whose parent was refused takes the nearest stored message
/// above it, so its parent is a message that exists.
#[test]
fn a_refused_message_is_not_a_parent() {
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
        m(
            "u3",
            "assistant",
            "u2",
            "2026-01-01T00:00:02Z",
            json!([{"type": "text", "text": "answer"}]),
        ),
    ])]);
    assert_eq!(step.counts.unreadable["narrator: unknown role narrator"], 1);
    let answer = &step.output.messages[1].message;
    assert_eq!(answer.id.native().as_str(), "u3");
    assert_eq!(answer.parent.as_ref().unwrap().native().as_str(), "u1");
}

/// Summaries of hidden thinking are kept as summaries: the reasoning itself
/// stays absent, and visible reasoning keeps its summaries beside it.
#[test]
fn thinking_summaries_are_not_the_reasoning() {
    let step = run(vec![conv(vec![m(
        "a1",
        "assistant",
        ROOT_PARENT,
        "2026-01-01T00:00:05Z",
        json!([
            {"type": "thinking", "thinking": "", "summaries": [{"summary": "Planning the search"}],
             "thinking_hidden": true, "signature": "sig"},
            {"type": "thinking", "thinking": "Compare both sources first.",
             "summaries": [{"summary": "Comparing sources"}]}
        ]),
    )])]);
    let blocks = &step.output.messages[0].message.blocks;
    assert_eq!(
        blocks[0],
        Block::Thinking {
            text: None,
            summary: Some("Planning the search".into()),
            signature: Some("sig".into()),
            redacted: true,
        }
    );
    assert_eq!(
        blocks[1],
        Block::Thinking {
            text: Some("Compare both sources first.".into()),
            summary: Some("Comparing sources".into()),
            signature: None,
            redacted: false,
        }
    );
}

/// Content blocks that hold nothing do not hide the message's flat text.
#[test]
fn empty_content_blocks_do_not_hide_the_flat_text() {
    let mut message = m(
        "u1",
        "human",
        ROOT_PARENT,
        "2026-01-01T00:00:00Z",
        json!([{"type": "text", "text": ""}]),
    );
    message["text"] = json!("the prompt as typed");
    let step = run(vec![conv(vec![message])]);
    assert_eq!(
        step.output.messages[0].message.blocks,
        [Block::Text {
            text: "the prompt as typed".into()
        }]
    );
}

/// Fields the reader keeps in the message's content attributes are
/// declared, so field accounting does not report them unread.
#[test]
fn kept_content_block_fields_are_declared() {
    let step = run(vec![conv(vec![m(
        "a1",
        "assistant",
        ROOT_PARENT,
        "2026-01-01T00:00:05Z",
        json!([
            {"type": "text", "text": "partial answer", "cut_off": true, "flags": null},
            {"type": "tool_use", "id": "t1", "name": "web_search", "input": {"query": "q"},
             "display_content": {"type": "json_block", "json_block": "{\"query\": \"q\"}"}}
        ]),
    )])]);
    let unread: Vec<&String> = step.counts.unread_fields.keys().collect();
    assert!(
        !unread.iter().any(|path| path.contains("cut_off")
            || path.contains("flags")
            || path.contains("display_content")),
        "{unread:?}"
    );
    let content = &step.output.messages[0].message.attrs["content"];
    assert_eq!(content[0]["fields"]["cut_off"], json!(true));
}

#[test]
fn string_content_is_the_body_ahead_of_the_flat_text() {
    let mut stale = m(
        "u1",
        "human",
        ROOT_PARENT,
        "2026-01-01T00:00:00Z",
        json!("the actual prompt"),
    );
    stale["text"] = json!("stale flat text");
    let step = run(vec![conv(vec![
        stale,
        m(
            "a1",
            "assistant",
            "u1",
            "2026-01-01T00:00:01Z",
            json!("answer"),
        ),
    ])]);
    let texts: Vec<_> = step
        .output
        .messages
        .iter()
        .map(|row| row.message.text())
        .collect();
    assert_eq!(texts, ["the actual prompt", "answer"]);
}
