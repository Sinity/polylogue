use super::*;
fn parse(bytes: &[u8]) -> crate::ParseStep {
    crate::export::fixture::parse(&mut open(Path::new("room.json")).unwrap(), bytes).unwrap()
}
use serde_json::json;

/// The rule as a file found at a location meets it: its first bytes alone.
fn recognize(path: &std::path::Path, head: &[u8]) -> bool {
    super::recognize(path, &crate::document::Head::new(head))
}

fn room(messages: Json) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "version": "orpg.2.0", "title": "Nix help",
        "characters": {"char-1": {"id": "char-1", "model": "openrouter/horizon-beta",
                                  "description": "d", "samplingParameters": {}}},
        "messages": messages,
        "artifacts": {}, "artifactFiles": {}, "artifactVersions": {}, "artifactFileContents": {}
    }))
    .unwrap()
}

#[test]
fn a_room_becomes_one_session_named_by_its_first_message() {
    let bytes = room(json!({
        "msg-2-bbb": {"id": "msg-2-bbb", "type": "assistant", "characterId": "char-1",
                      "contentType": "text", "context": "main-chat", "parentMessageId": "msg-1-aaa",
                      "citations": [], "files": [], "createdAt": "2025-08-04T20:01:00.000Z",
                      "updatedAt": "2025-08-04T20:01:00.000Z", "isGenerating": false,
                      "isRetrying": false, "isEdited": false, "isCollapsed": false,
                      "content": "Use flakes.",
                      "metadata": {"plugins": [], "generateDuration": 41006, "latencyDuration": 5889,
                                   "tokensCount": 2394, "tokensPerSecond": 58.3,
                                   "variantSlug": "openrouter/horizon-beta", "provider": "Stealth",
                                   "cost": "0.0012"}},
        "msg-1-aaa": {"id": "msg-1-aaa", "type": "user", "characterId": "USER",
                      "contentType": "text", "context": "main-chat",
                      "attachments": [{"type": "text", "content": "my config"}],
                      "createdAt": "2025-08-04T20:00:00.000Z", "updatedAt": "2025-08-04T20:00:00.000Z",
                      "isGenerating": false, "isRetrying": false, "isEdited": false,
                      "isCollapsed": false, "content": "How do I pin nixpkgs?"}
    }));
    let step = parse(&bytes);
    let s = &step.output.sessions[0];
    assert_eq!(s.id.native().as_str(), "msg-1-aaa");
    assert_eq!(s.title.as_ref().unwrap().text, "Nix help");
    let msgs: Vec<&Message> = step.output.messages.iter().map(|r| &r.message).collect();
    assert_eq!(msgs[0].text(), "How do I pin nixpkgs?");
    match &msgs[0].blocks[1] {
        Block::File(a) => {
            assert_eq!(a.name, None);
            assert_eq!(a.media_type.as_deref(), Some("text/plain"));
            assert_eq!(a.size, Some(9));
            assert_eq!(a.blob, Some(BlobHash::of(b"my config")));
        }
        other => panic!("expected a file block, got {other:?}"),
    }
    assert_eq!(step.output.blobs[0].bytes, b"my config");
    let a = msgs[1];
    assert_eq!(a.parent.as_ref().unwrap().native().as_str(), "msg-1-aaa");
    assert_eq!(a.model.as_deref(), Some("openrouter/horizon-beta"));
    assert_eq!(a.usage.output, Some(2394));
    assert_eq!(a.duration_ms, Some(41006));
    assert_eq!(a.production.first_token_ms, Some(5889));
    assert_eq!(a.production.requested_model, None);
    assert_eq!(a.reported_cost_usd.as_ref().unwrap().to_string(), "0.0012");
    let models: Vec<_> = step
        .output
        .events
        .iter()
        .filter(|e| e.event.kind == "room_models")
        .collect();
    assert_eq!(models.len(), 1);
    assert_eq!(
        models[0].event.data,
        json!({"char-1": {"id": "char-1", "model": "openrouter/horizon-beta",
                          "description": "d", "samplingParameters": {}}})
    );
    let expected: std::collections::BTreeMap<String, u64> = [
        "assistant.context",
        "assistant.isCollapsed",
        "assistant.isGenerating",
        "assistant.isRetrying",
        "assistant.metadata.tokensPerSecond",
        "assistant.updatedAt",
        "room.version",
        "user.context",
        "user.isCollapsed",
        "user.isGenerating",
        "user.isRetrying",
        "user.updatedAt",
    ]
    .into_iter()
    .map(|path| (path.to_owned(), 1))
    .collect();
    assert_eq!(step.counts.unread_fields, expected);
}

#[test]
fn reasoning_comes_first_and_a_different_variant_is_the_requested_model() {
    let bytes = room(json!({
        "msg-1-aaa": {"id": "msg-1-aaa", "type": "assistant", "characterId": "char-1",
                      "contentType": "text", "context": "main-chat",
                      "createdAt": "2025-08-04T20:00:00.000Z",
                      "content": "Use flakes.",
                      "metadata": {"reasoning": "pinning needs a lock file",
                                   "variantSlug": "openrouter/other-variant"}}
    }));
    let step = parse(&bytes);
    let message = &step.output.messages[0].message;
    assert!(matches!(
        &message.blocks[0],
        Block::Thinking { text: Some(text), .. } if text == "pinning needs a lock file"
    ));
    assert!(matches!(&message.blocks[1], Block::Text { text } if text == "Use flakes."));
    assert_eq!(
        message.production.requested_model.as_deref(),
        Some("openrouter/other-variant")
    );
    assert_eq!(message.model.as_deref(), Some("openrouter/horizon-beta"));
}

#[test]
fn recognizes_room_exports_by_name_and_first_key() {
    assert!(recognize(
        Path::new("/a/OpenRouter Chat Mon Aug 04 2025 (1).json"),
        br#"{"version": "orpg"#
    ));
    assert!(!recognize(
        Path::new("/a/chat.json"),
        br#"{"version": "orpg"#
    ));
    let named = Path::new("/a/OpenRouter Chat Mon Aug 04 2025 (1).json");
    assert!(!recognize(named, br#"{"title": "x"}"#));
    assert!(!recognize(named, br#"["version"]"#));
}

#[test]
fn integer_time_id_and_object_key_order_matches_optional_tuple_comparison() {
    let times = [
        None,
        Some(-9_999_999),
        Some(-1),
        Some(0),
        Some(1),
        Some(
            polylogue_model::Timestamp::parse_rfc3339("9000-01-01T00:00:00Z")
                .unwrap()
                .unix_ms(),
        ),
    ];
    let ids = [
        None,
        Some("a"),
        Some("a\0"),
        Some("a\0z"),
        Some("z"),
        Some("é"),
    ];
    let mut cases = Vec::new();
    for time in times {
        for id in ids {
            for key in ["a", "a\0", "é"] {
                cases.push((time, id, key));
            }
        }
    }
    for a in &cases {
        for b in &cases {
            let encode = |(time, id, key): &(Option<i64>, Option<&str>, &str)| {
                room_order(
                    time.map(|ms| {
                        polylogue_model::Timestamp::from_unix_ms(ms)
                            .expect("test time is representable")
                    }),
                    *id,
                    key,
                )
            };
            assert_eq!(encode(a).cmp(&encode(b)), a.cmp(b), "{a:?} / {b:?}");
        }
    }
}

#[test]
fn ordering_and_activity_read_last_header_values() {
    let raw=serde_json::value::RawValue::from_string(r#"{"id":"old","createdAt":"2026-01-02T00:00:00Z","id":"new","createdAt":"1969-12-31T23:59:59.999Z","content":{"nested":[1,2,3]}}"#.into()).unwrap();
    // -1 ms is 0xffff_ffff_ffff_ffff with the sign bit flipped.
    let expected = vec![
        1, 0x7f, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 1, b'n', b'e', b'w', 0, 0, b'k', b'e',
        b'y',
    ];
    let (order, _) = message_header(&raw, "key");
    assert_eq!(order.sort, expected);
    assert_eq!(order.newest_at, Some(-1));
}

#[cfg(target_os = "linux")]
#[test]
fn content_parts_become_the_message_text() {
    let bytes = room(json!({
        "msg-1-aaa": {"id": "msg-1-aaa", "type": "user", "characterId": "USER",
                      "contentType": "text", "context": "main-chat",
                      "createdAt": "2025-08-04T20:00:00.000Z",
                      "content": [{"type": "text", "text": "Use"}, {"type": "text", "text": "flakes."}]}
    }));
    let step = parse(&bytes);
    assert_eq!(step.output.messages[0].message.text(), "Use\nflakes.");
}

/// `messages` is an object keyed by message ID, and its declaration says so,
/// so it is no unexpected type.
#[test]
fn the_message_map_is_declared_as_the_object_it_is() {
    let step = parse(&room(json!({
        "m1": {"id": "m1", "type": "user", "content": "hi", "createdAt": "2025-08-04T20:00:00.000Z"}
    })));
    let messages = |field: &polylogue_model::UnexpectedField| field.path == "/messages";
    assert!(!step.counts.unexpected_fields.iter().any(messages));
}

/// A newer room export lists each message's parts as items held in the
/// room's `items` map: their text and reasoning are the message's blocks,
/// in the listed order, and every declared item field is accounted.
#[test]
fn listed_items_are_the_message_text_and_reasoning() {
    let bytes = serde_json::to_vec(&json!({
        "version": "orpg.3.0", "title": "Nix help",
        "characters": {"char-1": {"id": "char-1", "model": "openrouter/horizon-beta"}},
        "messages": {
            "msg-1-aaa": {"id": "msg-1-aaa", "type": "user", "characterId": "USER",
                          "contentType": "text", "context": "main-chat",
                          "createdAt": "2026-11-21T10:00:00.000Z", "updatedAt": "2026-11-21T10:00:00.000Z",
                          "isRetrying": false, "isEdited": false, "isCollapsed": false,
                          "items": [{"id": "item-1", "type": "message"}]},
            "msg-2-bbb": {"id": "msg-2-bbb", "type": "assistant", "characterId": "char-1",
                          "contentType": "text", "context": "main-chat",
                          "createdAt": "2026-11-21T10:01:00.000Z", "updatedAt": "2026-11-21T10:01:00.000Z",
                          "isRetrying": false, "isEdited": false, "isCollapsed": false,
                          "isGenerating": false,
                          "items": [{"id": "item-2", "type": "reasoning"},
                                    {"id": "item-3", "type": "message"}]}
        },
        "items": {
            "item-1": {"id": "item-1", "messageId": "msg-1-aaa",
                       "data": {"type": "message", "role": "user",
                                "content": [{"type": "input_text", "text": "Pin nixpkgs?"}]}},
            "item-2": {"id": "item-2", "messageId": "msg-2-bbb",
                       "data": {"type": "reasoning", "id": "rs_1", "status": "completed", "summary": [],
                                "content": [{"type": "reasoning_text", "text": "a lock file pins it"}]}},
            "item-3": {"id": "item-3", "messageId": "msg-2-bbb",
                       "data": {"type": "message", "role": "assistant", "id": "msg_1", "status": "completed",
                                "content": [{"type": "output_text", "text": "Use flakes.",
                                             "annotations": [], "logprobs": []}]}}
        },
        "artifacts": {}, "artifactFiles": {}, "artifactVersions": {}, "artifactFileContents": {}
    }))
    .unwrap();
    let step = parse(&bytes);
    assert_eq!(step.output.sessions.len(), 1);
    assert_eq!(step.output.sessions[0].id.native().as_str(), "msg-1-aaa");
    let [user, reply] = &step.output.messages[..] else {
        panic!("{:?}", step.output.messages);
    };
    assert_eq!(user.message.text(), "Pin nixpkgs?");
    assert!(matches!(
        &reply.message.blocks[..],
        [Block::Thinking { text: Some(thinking), .. }, Block::Text { text }]
            if thinking == "a lock file pins it" && text == "Use flakes."
    ));
    // Only the fields declared excluded are reported unread under `items`.
    let excluded = [
        "messageId",
        "data.role",
        "data.id",
        "data.status",
        "data.summary",
        "annotations",
        "logprobs",
    ];
    for path in step.counts.unread_fields.keys() {
        assert!(
            !path.contains("items") || excluded.iter().any(|field| path.ends_with(field)),
            "{path} is read but reported unread"
        );
    }
}

#[test]
fn a_message_states_its_creation_time_as_the_newest_time() {
    for (message, expected) in [
        (
            json!({"id": "msg-1-aaa", "type": "user", "createdAt": "2025-08-04T20:01:00.000Z"}),
            Some(1_754_337_660_000),
        ),
        (json!({"id": "msg-2-bbb", "type": "user"}), None),
    ] {
        let bytes = serde_json::to_vec(&json!({"messages": {"entry": message}})).unwrap();
        let mut sink = crate::export::fixture::Counter::default();
        let stats = OpenRouter::default()
            .scan("synthetic", &mut std::io::Cursor::new(bytes), &mut sink)
            .unwrap();
        assert_eq!((stats.elements, sink.newest_at), (1, expected));
    }
}

/// A first message without an ID cannot name the room; the earliest message
/// that has one does, and the later messages stay in that session.
#[test]
fn a_room_whose_first_message_has_no_id_keeps_its_later_messages() {
    let step = parse(&room(json!({
        "k-0": {"type": "user", "characterId": "USER", "content": "no id here",
                "createdAt": "2025-08-04T20:00:00.000Z"},
        "k-1": {"id": "msg-1-aaa", "type": "user", "characterId": "USER", "content": "first with id",
                "createdAt": "2025-08-04T20:01:00.000Z"},
        "k-2": {"id": "msg-2-bbb", "type": "assistant", "characterId": "char-1",
                "parentMessageId": "msg-1-aaa", "content": "reply",
                "createdAt": "2025-08-04T20:02:00.000Z"}
    })));
    assert_eq!(step.output.sessions.len(), 1);
    assert_eq!(step.output.sessions[0].id.native().as_str(), "msg-1-aaa");
    let texts: Vec<String> = step
        .output
        .messages
        .iter()
        .map(|r| r.message.text())
        .collect();
    assert_eq!(texts, ["first with id", "reply"]);
    assert_eq!(step.counts.unreadable["user: no usable id"], 1);
}

/// A repeated message key keeps its last value; the replaced message cannot
/// name the room even when it is the earliest. The characters that name a
/// message's model may follow the messages.
#[test]
fn a_replaced_message_does_not_name_the_room() {
    let bytes = br#"{"version":"orpg.2.0","messages":{
        "k":{"id":"replaced","type":"user","content":"old","createdAt":"2020-01-01T00:00:00Z"},
        "m":{"id":"kept","type":"user","content":"First","createdAt":"2026-01-01T00:00:00Z"},
        "k":{"id":"later","type":"assistant","characterId":"c","parentMessageId":"kept",
             "content":"Second","createdAt":"2026-01-02T00:00:00Z"}},
        "characters":{"c":{"model":"example-model"}}}"#;
    let step = parse(bytes);
    assert_eq!(step.output.sessions[0].id.native().as_str(), "kept");
    let [first, second] = &step.output.messages[..] else {
        panic!("{:?}", step.output.messages);
    };
    assert_eq!(second.message.parent.as_ref(), Some(&first.message.id));
    assert_eq!(second.message.model.as_deref(), Some("example-model"));
    for (row, id) in [(first, "kept"), (second, "later")] {
        let raw: Json =
            serde_json::from_slice(&bytes[row.offset as usize..row.end as usize]).unwrap();
        assert_eq!(raw["id"], id);
    }
    assert_eq!(
        step.output.events[0].event.range,
        Some((0, bytes.len() as u64))
    );
}

#[test]
fn hazard_unspecified_media_type_stays_unknown() {
    let step = parse(&room(
        json!({"m": {"id":"m","type":"user","content":"read","attachments":[{"name":"f","content":"abc"}]}}),
    ));
    assert!(
        matches!(step.output.messages[0].message.blocks.last(), Some(Block::File(a)) if a.media_type.is_none() && a.blob.is_some())
    );
}
