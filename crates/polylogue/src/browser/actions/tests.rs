use super::*;
use polylogue_model::Author;

fn request(conversation: Option<&str>, submit: bool) -> ChatRequest {
    ChatRequest {
        provider: "chatgpt".into(),
        conversation: conversation.map(str::to_owned),
        project: None,
        text: "summarize this".into(),
        model: Some("X".into()),
        effort: None,
        submit,
    }
}

#[test]
fn a_request_is_checked_and_shaped_into_an_action_row() {
    let new = new_action("k1", &request(None, false), vec![], &Author::Operator).unwrap();
    assert!(new.stage_only && !new.needs_approval);
    assert_eq!(new.request_key, "k1");
    let held = new_action("k2", &request(Some("c1"), true), vec![], &Author::Operator).unwrap();
    assert!(held.needs_approval && !held.stage_only);
    let started = new_action("k3", &request(None, true), vec![], &Author::Operator).unwrap();
    assert!(!started.needs_approval);
    let agent = new_action("k4", &request(None, true), vec![], &Author::Agent(None)).unwrap();
    assert!(agent.needs_approval && !agent.stage_only);

    let mut other = request(None, false);
    other.provider = "grok".into();
    assert_eq!(
        new_action("k", &other, vec![], &Author::Operator).unwrap_err(),
        ChatActionRefusal(polylogue_model::Code::UnsupportedProvider)
    );
    // The page keeps its selected model, but an effort is chosen in the
    // model's menu.
    let mut unnamed = request(None, false);
    unnamed.model = None;
    assert!(new_action("k", &unnamed, vec![], &Author::Operator).is_ok());
    unnamed.effort = Some("Standard".into());
    assert_eq!(
        new_action("k", &unnamed, vec![], &Author::Operator).unwrap_err(),
        ChatActionRefusal(polylogue_model::Code::ModelRequired)
    );

    let file = ChatFile {
        name: "../escape".into(),
        media_type: "text/plain".into(),
        bytes: b"bytes".to_vec(),
    };
    let blob = BlobHash::of(&file.bytes);
    assert_eq!(
        new_action(
            "k",
            &request(None, false),
            vec![attachment("k", 0, &file, blob)],
            &Author::Operator
        )
        .unwrap_err(),
        ChatActionRefusal(polylogue_model::Code::AttachmentNameNotABasename)
    );
    let file = ChatFile {
        name: "notes.txt".into(),
        ..file
    };
    let attached = new_action(
        "k",
        &request(None, false),
        vec![attachment("k", 0, &file, blob)],
        &Author::Operator,
    )
    .unwrap();
    assert_eq!(attached.attachments[0].size, 5);
    // The same request with other files is other content under the same key.
    assert_ne!(
        attached.request_hash,
        new_action("k", &request(None, false), vec![], &Author::Operator)
            .unwrap()
            .request_hash
    );
}

#[test]
fn files_with_equal_bytes_and_another_name_or_media_type_are_another_request() {
    let file = ChatFile {
        name: "notes.txt".into(),
        media_type: "text/plain".into(),
        bytes: b"same bytes".to_vec(),
    };
    let blob = BlobHash::of(&file.bytes);
    let hash = |file: &ChatFile| {
        new_action(
            "same-key",
            &request(None, false),
            vec![attachment("same-key", 0, file, blob)],
            &Author::Operator,
        )
        .unwrap()
        .request_hash
    };
    let renamed = ChatFile {
        name: "other.txt".into(),
        ..file.clone()
    };
    let retyped = ChatFile {
        media_type: "application/octet-stream".into(),
        ..file.clone()
    };
    assert_eq!(hash(&file), hash(&file.clone()));
    assert_ne!(hash(&file), hash(&renamed));
    assert_ne!(hash(&file), hash(&retyped));
}

#[test]
fn a_retried_request_names_the_same_resources_and_another_request_other_ones() {
    let file = ChatFile {
        name: "notes.txt".into(),
        media_type: "text/plain".into(),
        bytes: b"bytes".to_vec(),
    };
    let blob = BlobHash::of(&file.bytes);
    let queue = |key: &str| {
        new_action(
            key,
            &request(None, false),
            vec![
                attachment(key, 0, &file, blob),
                attachment(key, 1, &file, blob),
            ],
            &Author::Operator,
        )
        .unwrap()
    };
    let (first, retry, other) = (queue("k"), queue("k"), queue("k2"));
    assert_eq!(first, retry);
    assert_ne!(first.id, other.id);
    assert_ne!(first.attachments[0].id, first.attachments[1].id);
    assert_ne!(first.attachments[0].id, other.attachments[0].id);
    assert_ne!(first.id, first.attachments[0].id);
}
