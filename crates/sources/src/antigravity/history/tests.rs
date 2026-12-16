use super::*;

#[test]
fn each_prompt_is_an_event_on_its_conversation() {
    let bytes = concat!(
        r#"{"display":"explain the parser","timestamp":1767225600000,"workspace":"/w","conversationId":"c-1"}"#,
        "\n",
        r#"{"display":"/help","timestamp":1767225601000,"workspace":"/w","type":"slash_command","conversationId":"c-1"}"#,
        "\n",
        r#"{"display":"before a conversation","timestamp":1767225602000,"workspace":"/w"}"#,
        "\n",
    );
    let path = Path::new("/h/.gemini/antigravity-cli/history.jsonl");
    assert!(recognize(path));
    assert!(!recognize(Path::new("/h/.codex/history.jsonl")));
    let step = crate::export::fixture::parse(&mut open(path).unwrap(), bytes.as_bytes()).unwrap();
    let events: Vec<_> = step.output.events.iter().map(|row| &row.event).collect();
    assert_eq!(events.len(), 2);
    for event in &events {
        assert_eq!(event.kind, "prompt");
        assert_eq!(
            event.session.as_ref().unwrap().to_string(),
            "antigravity:c-1"
        );
        let (start, end) = event.range.unwrap();
        let raw: Json =
            serde_json::from_slice(&bytes.as_bytes()[start as usize..end as usize]).unwrap();
        assert_eq!(raw, event.data);
    }
    assert_eq!(
        events[0].at,
        polylogue_model::Timestamp::parse_rfc3339("2026-01-01T00:00:00Z")
    );
    assert_eq!(
        step.counts.skipped["prompt: prompt without a conversation ID"],
        1
    );
    assert!(step.counts.unread_fields.is_empty());
}
