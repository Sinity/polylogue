use super::*;
use polylogue_model::MessageId;

fn mentions(role: Role, kind: Option<PromptKind>, text: &str) -> Vec<String> {
    let message = Message {
        prompt_kind: kind,
        blocks: vec![Block::Text { text: text.into() }],
        ..Message::new(
            MessageId::parse("codex:m1").unwrap(),
            SessionId::parse("codex:here").unwrap(),
            role,
            None,
        )
    };
    links(&message)
        .into_iter()
        .map(|link| {
            format!(
                "{} {} {}",
                link.reason.unwrap().as_str(),
                link.parent,
                link.child
            )
        })
        .collect()
}

#[test]
fn a_message_mentions_the_sessions_it_names_in_full() {
    let uuid = "0b9d4e6c-0000-4000-8000-000000000001";
    for (text, named) in [
        (format!("see codex:{uuid}."), Some(format!("codex:{uuid}"))),
        (
            "**session:hermes:short@profile-x**".into(),
            Some("hermes:short@profile-x".into()),
        ),
        (
            "[it](https://chatgpt.com/c/c9#top)".into(),
            Some("chatgpt:c9".into()),
        ),
        (
            "https://claude.ai/chat/c9?x=1".into(),
            Some("claude-ai:c9".into()),
        ),
        // An ID of something else, a shortened ID, an origin nobody
        // declares and a page of another host name no session.
        (uuid.into(), None),
        (format!("message:codex:{uuid}"), None),
        ("codex:latest".into(), None),
        ("session:codex:0b9d…".into(), None),
        ("session:latest".into(), None),
        (format!("session:nobody:{uuid}"), None),
        ("https://example.com/c/c9".into(), None),
    ] {
        let expected: Vec<_> = named
            .map(|named| format!("mention codex:here {named}"))
            .into_iter()
            .collect();
        for (role, kind) in [
            (Role::User, Some(PromptKind::Prose)),
            (Role::User, None),
            (Role::Assistant, None),
        ] {
            assert_eq!(mentions(role, kind, &text), expected, "{text}");
        }
        assert!(mentions(Role::User, Some(PromptKind::Harness), &text).is_empty());
    }
}

#[test]
fn several_deliveries_in_one_context_each_state_their_link() {
    let text = "Message from operator (delivery:d1, annotation:a1):\nrebase\n\n\
        Message from agent:claude-code:s1 (delivery:d2, annotation:a2):\ndone\n\n\
        [polylogue takeover: refs in entry map]\nPolylogue takeover of session codex:s2\n\n\
        [polylogue takeover delivery:d3: refs in entry map]\n\
        Polylogue takeover of session codex:s3 (delivery d3)\n";
    assert_eq!(
        mentions(Role::System, Some(PromptKind::InjectedContext), text),
        [
            "send claude-code:s1 codex:here",
            "briefing codex:s3 codex:here"
        ]
    );
}

#[test]
fn a_role_started_by_a_message_is_linked_to_its_sender() {
    let turn = polylogue_model::delivery::first_turn(
        "d1",
        &format!(
            "You run as the role `reviewer` (annotation:a1):\nReview.\n\n{}\nLook at this.\n",
            polylogue_model::delivery::first_turn_message_header("agent:claude-code:s1")
        ),
    );
    assert_eq!(
        mentions(Role::User, None, &turn),
        ["send claude-code:s1 codex:here"]
    );
}
