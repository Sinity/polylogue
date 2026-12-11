use super::*;
use serde_json::json;

#[test]
fn captured_responses_keep_conversation_order_usage_and_row_ranges() {
    let rows = [
        json!({"db":"logs.db", "at_ms":1, "schema":{}}),
        json!({"t":"responses", "k":["r2"], "r":{
            "id":"r2", "conversation_id":"c1", "prompt":"next prompt", "response":"earlier version"
        }}),
        json!({"t":"conversations", "k":["c1"], "r":{"id":"c1", "name":"Recorded title"}}),
        json!({"t":"responses", "k":["r1"], "r":{
            "id":"r1", "conversation_id":"c1", "system":"answer briefly", "prompt":"first prompt",
            "response":"first reply", "model":"requested", "resolved_model":"answered",
            "input_tokens":18, "output_tokens":4, "duration_ms":142,
            "datetime_utc":"2026-01-02T03:04:05.123456+00:00"
        }}),
        json!({"t":"responses", "k":["r2"], "r":{
            "id":"r2", "conversation_id":"c1", "prompt":"next prompt", "response":"next reply"
        }}),
        json!({"t":"attachments", "k":["a1"], "r":{"id":"a1", "content":{"base64":"AA=="}}}),
    ];
    let input: String = rows.iter().map(|row| format!("{row}\n")).collect();
    let path = Path::new("logs.db");
    let origin = crate::origin::by_name(ORIGIN).unwrap();
    assert!(origin.is_row_dump(path));
    let mut parser = (origin.open)(path).unwrap();
    let parsed = crate::export::fixture::parse(&mut parser, input.as_bytes()).unwrap();
    let [session] = parsed.output.sessions.as_slice() else {
        panic!("one session expected");
    };
    assert_eq!(session.id.native().as_str(), "c1");
    assert_eq!(session.title.as_ref().unwrap().text, "Recorded title");
    let messages = parsed.output.messages;
    assert_eq!(
        messages
            .iter()
            .map(|r| r.message.text())
            .collect::<Vec<_>>(),
        [
            "answer briefly",
            "first prompt",
            "first reply",
            "next prompt",
            "next reply"
        ]
    );
    for pair in messages.windows(2) {
        assert_eq!(pair[1].message.parent.as_ref(), Some(&pair[0].message.id));
    }
    assert!(messages.iter().all(|row| row.message.session == session.id));
    assert!(messages[1].message.at.is_none());
    let first_reply = &messages[2];
    assert_eq!(
        first_reply.message.at.unwrap().to_string(),
        "2026-01-02T03:04:05.123456Z"
    );
    assert_eq!(first_reply.message.id.native().as_str(), "response:r1");
    assert_eq!(first_reply.message.model.as_deref(), Some("answered"));
    assert_eq!(
        first_reply.message.production.requested_model.as_deref(),
        Some("requested")
    );
    assert_eq!(first_reply.message.usage.total_input(), Some(18));
    assert_eq!(first_reply.message.usage.output, Some(4));
    assert_eq!(first_reply.message.duration_ms, Some(142));
    let original: Json = serde_json::from_slice(
        &input.as_bytes()[first_reply.offset as usize..first_reply.end as usize],
    )
    .unwrap();
    assert_eq!(original, rows[3]);
}

#[test]
fn row_dump_keeps_responses_on_both_sides_of_a_malformed_line() {
    let first = json!({"t":"responses", "k":["r1"], "r":{
        "id":"r1", "conversation_id":"c1", "prompt":"first prompt"
    }});
    let second = json!({"t":"responses", "k":["r2"], "r":{
        "id":"r2", "conversation_id":"c2", "prompt":"second prompt"
    }});
    let second = second.to_string();
    let raw = format!("{first}\n{{bad json}}\n{second}");
    for (input, unreadable) in [(&raw, 1), (&format!("{raw}\n{{\"t\":"), 2)] {
        let parsed = crate::export::fixture::parse(
            &mut open(Path::new("logs.db")).unwrap(),
            input.as_bytes(),
        )
        .unwrap();
        assert_eq!(parsed.output.sessions.len(), 2);
        assert_eq!(parsed.output.messages.len(), 2);
        let later = &parsed.output.messages[1];
        assert_eq!(parsed.output.messages[0].message.text(), "first prompt");
        assert_eq!(later.message.text(), "second prompt");
        assert_eq!(
            input[later.offset as usize..later.end as usize].trim_end(),
            second
        );
        assert_eq!(parsed.counts.records, 2 + unreadable);
        assert_eq!(parsed.counts.unreadable.values().sum::<u64>(), unreadable);
    }
}
