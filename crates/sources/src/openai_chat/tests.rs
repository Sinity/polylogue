use super::*;
use polylogue_model::BlobHash;
use serde_json::json;

/// The rule as a file found at a location meets it: its first bytes alone.
fn recognize(path: &std::path::Path, head: &[u8]) -> bool {
    super::recognize(path, &crate::document::Head::new(head))
}

fn parse(doc: Json) -> crate::parse::ParseStep {
    crate::export::fixture::parse(
        &mut open(Path::new("chat.json")).unwrap(),
        &serde_json::to_vec(&doc).unwrap(),
    )
    .unwrap()
}

#[test]
fn an_array_with_a_tool_round_trip() {
    let step = parse(json!([
        {"role": "system", "content": "Be terse."},
        {"role": "user", "content": [{"type": "text", "text": "weather?"},
                                      {"type": "image_url", "image_url": {"url": "https://x/y.png"}}]},
        {"role": "assistant", "content": null, "reasoning_content": "need a tool",
         "tool_calls": [{"id": "c1", "type": "function",
                         "function": {"name": "weather", "arguments": "{\"city\":\"Oslo\"}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "rain"},
        {"role": "assistant", "content": "Rain."}
    ]));
    let msgs: Vec<&Message> = step.output.messages.iter().map(|r| &r.message).collect();
    assert_eq!(msgs.len(), 5);
    assert_eq!(msgs[0].role, Role::System);
    assert!(
        matches!(&msgs[1].blocks[1], Block::Image(a) if a.url.as_deref() == Some("https://x/y.png"))
    );
    assert!(
        matches!(&msgs[2].blocks[0], Block::Thinking { text: Some(text), .. } if text == "need a tool")
    );
    match &msgs[2].blocks[1] {
        Block::ToolCall {
            call_id,
            tool,
            input,
            ..
        } => {
            assert_eq!(call_id.as_deref(), Some("c1"));
            assert_eq!(tool.as_deref(), Some("weather"));
            assert_eq!(input["city"], "Oslo");
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(msgs[3].prompt_kind, Some(PromptKind::Harness));
    assert!(
        matches!(&msgs[3].blocks[0], Block::ToolResult { call_id: Some(id), output: Some(o), .. } if id == "c1" && o == "rain")
    );
    assert_eq!(msgs[4].parent.as_ref(), Some(&msgs[3].id));
    assert!(
        step.output
            .messages
            .iter()
            .all(|row| row.id_kind == polylogue_model::IdKind::Content)
    );
    assert!(
        step.counts.unread_fields.is_empty(),
        "{:?}",
        step.counts.unread_fields
    );
}

#[test]
fn an_object_names_its_own_session() {
    let doc = json!({"messages": [{"role": "user", "content": "hi", "id": "message-1"},
                                  {"role": "assistant", "content": "hello"}],
                     "id": "conv-9", "model": "gpt-4o", "title": "Greeting"});
    let step = parse(doc.clone());
    assert_eq!(step.output.sessions[0].id.native().as_str(), "conv-9");
    assert_eq!(
        step.output.messages[0].message.id.to_string(),
        "openai-chat:message-1"
    );
    assert_eq!(
        step.output.sessions[0].title.as_ref().unwrap().text,
        "Greeting"
    );
    // The model beside the messages is the one that answered.
    let bytes = serde_json::to_vec(&doc).unwrap();
    for (row, (role, model)) in step
        .output
        .messages
        .iter()
        .zip([("user", None), ("assistant", Some("gpt-4o"))])
    {
        assert_eq!(row.message.model.as_deref(), model);
        let raw: Json =
            serde_json::from_slice(&bytes[row.offset as usize..row.end as usize]).unwrap();
        assert_eq!(raw["role"], role);
    }
}

#[test]
fn recognizes_chat_arrays_and_objects() {
    assert!(recognize(Path::new("/x/a.json"), br#"[{"role": "user""#));
    assert!(recognize(Path::new("/x/a.json"), br#"{"messages": ["#));
    assert!(!recognize(Path::new("/x/a.json"), br#"[{"uuid": "x""#));
    assert!(!recognize(Path::new("/x/a.txt"), br#"[{"role": "user""#));
}

#[test]
fn refused_and_empty_messages_do_not_break_parent_links() {
    let step = parse(json!([
        {"role":"user","content":"question"},
        {"role":"future_role","content":"unread"},
        {"role":"assistant","content":""},
        {"role":"assistant","content":"answer"}
    ]));
    assert_eq!(step.output.messages.len(), 2);
    assert_eq!(
        step.output.messages[1].message.parent.as_ref(),
        Some(&step.output.messages[0].message.id)
    );
    assert_eq!(step.counts.records, 5);
    assert_eq!(
        step.counts
            .unreadable
            .get("future_role: unknown role future_role"),
        Some(&1)
    );
    assert_eq!(
        step.counts
            .skipped
            .get("assistant: a message with no content"),
        Some(&1)
    );
}

#[test]
fn invalid_wrappers_refuse_the_input_without_emitting_child_messages() {
    for (doc, reason) in [
        (json!({"messages":false}), "no messages array"),
        (json!(true), "not an array or object"),
    ] {
        let step = parse(doc);
        assert!(step.output.sessions.is_empty());
        assert!(step.output.messages.is_empty());
        assert_eq!(step.counts.records, 1);
        assert_eq!(
            step.counts.unreadable.get(&format!("chat: {reason}")),
            Some(&1)
        );
    }
}

#[test]
fn an_empty_wrapper_id_uses_the_content_address() {
    let doc = json!({"id":"","messages":[{"role":"user","content":"kept"}]});
    let hash = polylogue_model::BlobHash::of(&serde_json::to_vec(&doc).unwrap());
    let step = parse(doc);
    assert_eq!(
        step.output.sessions[0].id.to_string(),
        format!("openai-chat:~{hash}")
    );
    assert!(step.counts.unreadable.is_empty());
}

#[test]
fn repeated_content_has_separate_ids_across_export_items() {
    let step = parse(json!({"messages":[
        {"role":"user","content":"repeat"},
        {"role":"assistant","content":"reply"},
        {"role":"user","content":"repeat"}
    ], "id":"conv"}));
    let rows = step.output.messages;
    let first = rows[0]
        .message
        .id
        .native()
        .as_str()
        .strip_suffix("-0")
        .unwrap();
    assert_eq!(rows[2].message.id.native().as_str(), format!("{first}-1"));
    for pair in rows.windows(2) {
        assert_eq!(pair[1].message.parent.as_ref(), Some(&pair[0].message.id));
    }
}

#[test]
fn a_null_legacy_call_is_no_call() {
    let step = parse(json!([
        {"role": "assistant", "content": null, "function_call": null,
         "tool_calls": [{"id": "c1", "type": "function",
                         "function": {"name": "weather", "arguments": "{}"}}]}
    ]));
    let calls: Vec<_> = step.output.messages[0]
        .message
        .blocks
        .iter()
        .filter(|b| matches!(b, Block::ToolCall { .. }))
        .collect();
    assert_eq!(calls.len(), 1);
}

#[test]
fn inline_images_keep_their_bytes_also_in_tool_results() {
    let png = "data:image/png;base64,aGVsbG8=";
    let step = parse(json!([
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": png}},
                                      {"type": "image_url", "image_url": {"url": "data:image/png;base64,!!"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": [
            {"type": "text", "text": "chart"},
            {"type": "image_url", "image_url": {"url": png}}]}
    ]));
    let user = &step.output.messages[0].message;
    assert!(matches!(&user.blocks[0], Block::Image(a)
        if a.blob == Some(BlobHash::of(b"hello")) && a.size == Some(5)
            && a.media_type.as_deref() == Some("image/png") && a.url.is_none()));
    assert!(matches!(&user.blocks[1], Block::Image(a)
        if a.blob.is_none() && a.failure == Some(polylogue_model::AttachmentFailure::InvalidBase64)));
    let Block::ToolResult {
        output,
        attachments,
        ..
    } = &step.output.messages[1].message.blocks[0]
    else {
        panic!("a tool result")
    };
    assert_eq!(output.as_deref(), Some("chart"));
    assert_eq!(attachments.len(), 1);
    assert_eq!(attachments[0].blob, Some(BlobHash::of(b"hello")));
    assert!(step.output.blobs.iter().all(|b| b.bytes == b"hello"));
}

#[test]
fn hazard_untyped_part_keeps_its_payload() {
    let part = json!({"text":"hello"});
    let result = blocks(&json!({"content":[part]}), Role::User, &mut Vec::new());
    assert!(matches!(result.as_slice(), [Block::Other {data,..}] if data == &part));
}
