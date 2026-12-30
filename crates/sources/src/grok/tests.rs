use super::*;
use crate::ParseStep;
use serde_json::json;

/// The rule as a file found at a location meets it: its first bytes alone.
fn recognize(path: &std::path::Path, head: &[u8]) -> bool {
    super::recognize(path, &crate::document::Head::new(head))
}

/// The step as its chain's parse names it: content-named messages settled.
fn parse(value: Json) -> ParseStep {
    let mut parser = open(Path::new("renamed.json")).unwrap();
    let step =
        crate::export::fixture::parse(&mut parser, &serde_json::to_vec(&value).unwrap()).unwrap();
    crate::chain_names::tests::settled(&[step]).remove(0)
}

fn conversation() -> Json {
    json!({"conversation":{"title":"Synthetic account chat", "create_time":{"$date":{"$numberLong":"1712000000000"}}}, "responses":[
        {"response":{"sender":"human", "message":"# AGENTS.md\nExplain this synthetic document.", "create_time":{"$date":{"$numberLong":"1712000001000"}}}},
        {"response":{"sender":"assistant", "message":"Synthetic answer λ🙂", "create_time":"2024-04-01T19:33:22Z"}}
    ]})
}

#[test]
fn nested_flat_and_equivalent_declared_time_forms_keep_ids_and_supplied_content() {
    let original = conversation();
    let first = parse(json!({"conversations":[original.clone()]}));
    assert_eq!(first.output.messages.len(), 2);
    assert_eq!(first.output.messages[0].message.role, Role::User);
    assert_eq!(
        first.output.messages[0].message.prompt_kind,
        Some(PromptKind::Prose)
    );
    assert_eq!(
        first.output.messages[0].message.text(),
        "# AGENTS.md\nExplain this synthetic document."
    );
    assert_eq!(
        first.output.messages[0].message.at.unwrap().to_string(),
        "2024-04-01T19:33:21Z"
    );
    // Without a native ID the session is named `~<content hash>-<occurrence>`.
    let native = first.output.sessions[0].id.native().as_str();
    assert!(
        native.starts_with('~') && native.ends_with("-0"),
        "{native}"
    );
    for time in [
        json!(1712000001),
        json!({"$date":1712000001000i64}),
        json!("2024-04-01T21:33:21+02:00"),
    ] {
        let mut flat = original.clone();
        for entry in flat["responses"].as_array_mut().unwrap() {
            *entry = entry["response"].take();
        }
        flat["responses"][0]["create_time"] = time.clone();
        let next = parse(json!({"conversations":[flat]}));
        assert_eq!(next.output.sessions[0].id, first.output.sessions[0].id);
        assert_eq!(next.output.messages.len(), first.output.messages.len());
        for (next, original) in next.output.messages.iter().zip(&first.output.messages) {
            assert_eq!(next.message.id, original.message.id);
            assert_eq!(next.message.at, original.message.at);
            assert_eq!(next.message.blocks, original.message.blocks);
            assert_eq!(next.message.role, original.message.role);
            assert_eq!(
                next.message.at_quality,
                polylogue_model::TimeQuality::Intrinsic
            );
        }
        assert_eq!(
            next.output.messages[0].message.at_precision,
            Some(if time.is_number() || time.is_string() {
                polylogue_model::Precision::Second
            } else {
                polylogue_model::Precision::Instant
            })
        );
    }
}

#[test]
fn same_opening_does_not_merge_different_idless_conversations_and_order_is_not_identity() {
    let first = conversation();
    let mut different = first.clone();
    different["responses"][1]["response"]["message"] =
        json!("Another independently exported answer");
    let parsed = parse(json!({"conversations":[first.clone(), different.clone()]}));
    assert_ne!(parsed.output.sessions[0].id, parsed.output.sessions[1].id);
    let mut reordered = first;
    reordered["responses"].as_array_mut().unwrap().reverse();
    let again = parse(json!({"conversations":[different, reordered]}));
    assert_eq!(again.output.sessions[1].id, parsed.output.sessions[0].id);
    assert_eq!(
        again.output.messages[2].message.id,
        parsed.output.messages[1].message.id
    );
    assert_eq!(
        again.output.messages[2].message.text(),
        "Synthetic answer λ🙂"
    );
}

#[test]
fn idless_responses_are_named_by_their_content_and_numbered_in_order() {
    let mut value = conversation();
    let repeated = value["responses"][1].clone();
    value["responses"].as_array_mut().unwrap().push(repeated);
    let parsed = parse(json!({"conversations":[value]}));
    assert_eq!(parsed.output.messages.len(), 3);
    assert_ne!(
        parsed.output.messages[1].message.id,
        parsed.output.messages[2].message.id
    );
    assert_eq!(
        parsed.output.messages[1].message.text(),
        parsed.output.messages[2].message.text()
    );
    // A message without an ID is named by its session, role and content
    // (`<session>~<role>-<hash>`) and numbered among equal messages in order.
    let session = parsed.output.sessions[0].id.native().as_str().to_owned();
    let first = parsed.output.messages[1].message.id.native().as_str();
    let second = parsed.output.messages[2].message.id.native().as_str();
    let name = first.strip_suffix("-0").expect(first);
    assert!(
        name.starts_with(&format!("{session}~assistant-")),
        "{first}"
    );
    assert_eq!(second, format!("{name}-1"));
    assert!(
        parsed.output.messages[1..]
            .iter()
            .all(|row| row.id_kind == polylogue_model::IdKind::Content)
    );
    assert!(parsed.output.events.is_empty());
}

#[test]
fn native_ids_blank_text_and_only_supplied_models_survive() {
    let value = json!({"conversations":[{"conversation":{"conversationId":"native-chat", "title":"", "model":"not-inherited"}, "responses":[
        {"sender":"user", "responseId":"user-turn", "message":""},
        {"sender":"assistant", "responseId":"model-turn", "parentResponseId":"user-turn", "message":"answer"},
        {"sender":"grok", "responseId":"empty-model", "message":"answer", "model":""}
    ]}]});
    let parsed = parse(value);
    assert_eq!(parsed.output.sessions[0].id.to_string(), "grok:native-chat");
    assert!(
        parsed.output.sessions[0].title.is_none(),
        "empty title does not win the preferred-title selection"
    );
    assert_eq!(parsed.output.messages.len(), 3);
    assert_eq!(
        parsed.output.messages[0].message.id.to_string(),
        "grok:user-turn"
    );
    assert_eq!(
        parsed.output.messages[0].message.blocks,
        vec![Block::Text { text: "".into() }]
    );
    assert_eq!(
        parsed.output.messages[1]
            .message
            .parent
            .as_ref()
            .unwrap()
            .to_string(),
        "grok:user-turn"
    );
    assert!(parsed.output.messages[1].message.model.is_none());
    assert_eq!(parsed.output.messages[2].message.model.as_deref(), Some(""));
    assert!(
        parsed
            .output
            .messages
            .iter()
            .all(|row| row.message.at.is_none())
    );
}

#[test]
fn malformed_and_unknown_fields_are_not_read_and_invent_no_facts() {
    let parsed = parse(json!({"conversations":[
        {"not":"a conversation"},
        {"conversation":{"id":"diagnostics"}, "responses":[
            null, {"sender":"not-a-known-author", "message":"kept in original material"},
            {"sender":"human"}, {"sender":"human", "message":null},
            {"sender":"assistant", "message":"valid", "create_time":1712000001000i64, "model":{}},
            {"sender":"assistant", "message":"valid", "create_time":{"$date":{"$numberLong":"bad"}}}
        ]}
    ]}));
    assert_eq!(parsed.output.sessions.len(), 1);
    assert_eq!(parsed.output.messages.len(), 2);
    assert!(
        parsed
            .output
            .messages
            .iter()
            .all(|row| row.message.at.is_none() && row.message.model.is_none())
    );
    assert_eq!(
        parsed.counts.unreadable,
        std::collections::BTreeMap::from([
            ("conversation: no Grok conversation object".to_owned(), 1),
            ("response: Grok response is not an object".to_owned(), 1),
            (
                "response: Grok message is not a supplied string".to_owned(),
                2
            ),
            ("response: unknown role not-a-known-author".to_owned(), 1),
        ])
    );
    assert_eq!(parsed.counts.skipped.values().sum::<u64>(), 0);
    assert_eq!(
        parsed.output.events[0].event.data["warnings"],
        json!([
            "non-string response model was not inferred",
            "unrecognized Grok creation time; no time was inferred"
        ])
    );
}

/// The rule as an import meets it: the whole document's structure.
fn recognize_whole(path: &str, bytes: &[u8]) -> bool {
    let shape = crate::document::Shape::read(bytes).unwrap();
    super::recognize(
        Path::new(path),
        &crate::document::Head {
            bytes: &bytes[..bytes.len().min(64)],
            shape: Some(&shape),
        },
    )
}

/// Read whole, a renamed export is recognized by its declared structure: a
/// `conversations` array of Grok conversations, after metadata of any length.
/// A `conversations` array of something else under another name is not it.
#[test]
fn a_renamed_export_is_recognized_by_its_structure() {
    let export = serde_json::to_vec(&json!({"conversations":[conversation()]})).unwrap();
    assert!(recognize_whole("prod-grok-backend.json", &export));
    assert!(recognize_whole("grok-export (1).json", &export));
    let long_metadata = serde_json::to_vec(&json!({
        "user": {"note": "x".repeat(32 * 1024 * 1024)},
        "conversations": [conversation()]
    }))
    .unwrap();
    assert!(recognize_whole("renamed.json", &long_metadata));
    let other = serde_json::to_vec(&json!({
        "conversations": [{"id": "c1", "messages": [{"role": "user", "content": "hi"}]}]
    }))
    .unwrap();
    assert!(!recognize_whole("renamed.json", &other));
    let empty = serde_json::to_vec(&json!({"conversations": []})).unwrap();
    assert!(recognize_whole("prod-grok-backend.json", &empty));
    assert!(!recognize_whole("renamed.json", &empty));
}

/// The account export is its one file, `prod-grok-backend.json`
/// (docs/capture.md, Import); read whole, its `conversations` array decides,
/// whatever comes before it. From its first bytes alone another name is not
/// the export.
#[test]
fn the_export_is_its_file_holding_a_conversations_array() {
    let bytes = serde_json::to_vec(&json!({"conversations":[conversation()]})).unwrap();
    let head = &bytes[..bytes.len().min(64)];
    assert!(recognize(Path::new("prod-grok-backend.json"), head));
    assert!(!recognize(Path::new("renamed.json"), head));
    let metadata_first = format!(
        "{{\"account\":\"{}\",\"conversations\":[]}}",
        "metadata before the conversations ".repeat(4)
    );
    let shape = crate::document::Shape::read(metadata_first.as_bytes()).unwrap();
    let whole = crate::document::Head {
        bytes: &metadata_first.as_bytes()[..64],
        shape: Some(&shape),
    };
    assert!(super::recognize(
        Path::new("prod-grok-backend.json"),
        &whole
    ));
    let not_array = crate::document::Shape::read(&br#"{"conversations":{}}"#[..]).unwrap();
    assert!(!super::recognize(
        Path::new("prod-grok-backend.json"),
        &crate::document::Head {
            bytes: br#"{"conversations":{}}"#,
            shape: Some(&not_array),
        }
    ));
    assert!(!recognize(
        Path::new("chat_history.jsonl"),
        br#"{"type":"user","content":"hello"}"#
    ));
}

#[test]
fn an_export_whose_conversations_are_not_an_array_is_unreadable() {
    let bad = parse(json!({"conversations":"not an array"}));
    assert_eq!(
        bad.counts.unreadable,
        std::collections::BTreeMap::from([(
            "export: Grok export has no conversations array".to_owned(),
            1
        )])
    );
    assert!(bad.output.sessions.is_empty());
}

#[test]
fn conflicting_native_ids_and_times_do_not_choose_one() {
    let parsed = parse(json!({"conversations":[
        {"conversation":{"id":"first", "conversationId":"second"}, "responses":[]},
        {"conversation":{"id":"valid"}, "responses":[
            {"sender":"human", "id":"a", "responseId":"b", "message":"unresolved identity"},
            {"sender":"assistant", "message":"unresolved time", "create_time":1712000001,
             "createTime":"2024-04-01T19:33:22Z"}
        ]}
    ]}));
    assert_eq!(parsed.output.sessions.len(), 1);
    assert_eq!(parsed.output.messages.len(), 1);
    assert!(parsed.output.messages[0].message.at.is_none());
    assert!(
        parsed.output.events[0]
            .event
            .data
            .to_string()
            .contains("conflicting Grok creation times")
    );
    assert_eq!(parsed.counts.unreadable.values().sum::<u64>(), 2);
}

#[test]
fn identity_sorts_object_members_but_keeps_unknown_values_and_null_presence() {
    let a: Json = serde_json::from_str(r#"{"conversation":{"title":"same","extension":{"z":1,"a":2}},"responses":[{"sender":"human","message":"question"}]}"#).unwrap();
    let b: Json = serde_json::from_str(r#"{"responses":[{"message":"question","sender":"human"}],"conversation":{"extension":{"a":2,"z":1},"title":"same"}}"#).unwrap();
    let first = parse(json!({"conversations":[a.clone()]}));
    let same = parse(json!({"conversations":[b]}));
    assert_eq!(first.output.sessions[0].id, same.output.sessions[0].id);
    let mut changed = a;
    changed["responses"][0]["create_time"] = Json::Null;
    let different = parse(json!({"conversations":[changed.clone()]}));
    assert_ne!(first.output.sessions[0].id, different.output.sessions[0].id);
    changed["conversation"]["extension"]["z"] = json!(3);
    let other = parse(json!({"conversations":[changed]}));
    assert_ne!(different.output.sessions[0].id, other.output.sessions[0].id);
}

#[test]
fn placeholder_title_does_not_replace_a_preferred_title() {
    let mut value = conversation();
    value["conversation"]["title"] = json!("New chat");
    let parsed = parse(json!({"conversations":[value]}));
    assert!(parsed.output.sessions[0].title.is_none());
}

#[test]
fn unknown_time_object_fields_stay_unread_in_the_identity() {
    let mut first = conversation();
    first["responses"][0]["response"]["create_time"] =
        json!({"$date":1712000001000i64,"unknown":"first"});
    let a = parse(json!({"conversations":[first.clone()]}));
    first["responses"][0]["response"]["create_time"]["unknown"] = json!("second");
    let b = parse(json!({"conversations":[first]}));
    assert_ne!(a.output.sessions[0].id, b.output.sessions[0].id);
    assert!(a.output.messages[0].message.at.is_none());
    assert!(
        a.output.events[0]
            .event
            .data
            .to_string()
            .contains("unrecognized Grok creation time")
    );
}

/// A response whose parent was refused takes the nearest stored response
/// above it, so its parent is a message that exists.
#[test]
fn a_refused_response_is_not_a_parent() {
    let parsed = parse(json!({"conversations":[
        {"conversation":{"id":"lineage"}, "responses":[
            {"response":{"responseId":"r1", "sender":"human", "message":"question"}},
            {"response":{"responseId":"r2", "parentResponseId":"r1", "sender":"critic", "message":"aside"}},
            {"response":{"responseId":"r3", "parentResponseId":"r2", "sender":"assistant", "message":"answer"}}
        ]}
    ]}));
    assert_eq!(parsed.counts.unreadable["response: unknown role critic"], 1);
    let answer = &parsed.output.messages[1].message;
    assert_eq!(answer.id.native().as_str(), "r3");
    assert_eq!(answer.parent.as_ref().unwrap().native().as_str(), "r1");
}
