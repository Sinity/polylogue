use super::*;
#[test]
fn request_uses_the_supplied_clock_and_machine() {
    let metadata = RequestMetadata::new(
        "synthetic-machine".into(),
        crate::WallClock::fixed("2026-03-08T12:34:56.123456789Z".parse().unwrap()),
    );
    let request = metadata.request(
        "synthetic-request".into(),
        UserWrite::SetSetting {
            key: "browser.actions".into(),
            value: "on".into(),
            machine: None,
        },
        Authorship {
            author: crate::Author::Operator,
            via: crate::authorship::Channel::Cli,
        },
    );
    assert_eq!(request.machine, "synthetic-machine");
    assert_eq!(
        jiff::Timestamp::from(request.at),
        "2026-03-08T12:34:56.123456789Z"
            .parse::<jiff::Timestamp>()
            .unwrap()
    );
}

#[test]
fn write_intent_refuses_caller_supplied_identity() {
    for write in [
        serde_json::json!({"write":"withdraw_annotations", "targets":[], "reason":null, "author":"operator"}),
        serde_json::json!({"write":"set_setting", "key":"browser.actions", "value":"on", "machine":null, "author":"operator"}),
        serde_json::json!({"write":"assert", "annotations":[], "author":"operator"}),
        serde_json::json!({"write":"mark_seen", "marks":[], "author":"operator"}),
    ] {
        let error = serde_json::from_value::<UserWrite>(write.clone())
            .unwrap_err()
            .to_string();
        assert!(error.contains("unknown field `author`"), "{write}: {error}");
        // The same write without the identity is accepted.
        let mut anonymous = write;
        anonymous.as_object_mut().unwrap().remove("author");
        serde_json::from_value::<UserWrite>(anonymous).unwrap();
    }
}

#[test]
fn revision_bases_are_pinned_annotation_references() {
    let write = UserWrite::ReviseAnnotations {
        bases: vec![crate::RevisionReference::exact(
            "family".into(),
            "revision".into(),
        )],
        patch: Default::default(),
        patches: Vec::new(),
        additions: Vec::new(),
    };
    let encoded = serde_json::to_value(&write).unwrap();
    assert_eq!(
        encoded["bases"],
        serde_json::json!(["annotation:family@revision"])
    );
    assert_eq!(
        serde_json::from_value::<UserWrite>(encoded.clone()).unwrap(),
        write
    );
    let exact_base = "an annotation revision base must be an exact annotation reference";
    for (invalid, expected) in [
        (serde_json::json!(["annotation:family"]), exact_base),
        (serde_json::json!(["message:codex:message"]), exact_base),
        (
            serde_json::json!([{"root":"family","revision":"revision"}]),
            "invalid type: map, expected a string",
        ),
    ] {
        let mut invalid_write = encoded.clone();
        invalid_write["bases"] = invalid;
        assert_eq!(
            serde_json::from_value::<UserWrite>(invalid_write)
                .unwrap_err()
                .to_string(),
            expected
        );
    }
}
