use serde_json::json;

#[test]
fn embed_without_yes_previews() {
    let daemon = crate::test_daemon::start("Embedding preview specimen");
    let setting =
        crate::test_daemon::Call::new("set", json!({"key":"embed.provider","value":"local"}))
            .by_operator()
            .answer(&daemon.daemon);
    assert!(setting.value().is_some(), "{setting:?}");
    let answer = crate::test_daemon::call(&daemon.daemon, "embed", json!({}));
    let value = answer
        .value()
        .cloned()
        .unwrap_or_else(|| panic!("{answer:?}"));
    let answer: crate::embeddings::Answer = serde_json::from_value(value).unwrap();
    let crate::embeddings::Answer::Preview(preview) = answer else {
        panic!("{answer:?}")
    };
    assert_eq!(preview.texts, 1);
    assert_eq!(
        preview.characters,
        "Embedding preview specimen".len() as u64
    );
}

#[test]
fn help_topic_pages_units() {
    let daemon = crate::test_daemon::start("Help unit pages");
    let first = crate::test_daemon::call(
        &daemon.daemon,
        "help",
        json!({"topic":"units","page_size":1}),
    );
    let first = first.value().unwrap();
    assert_eq!(first["entries"].as_array().unwrap().len(), 1);
    assert_eq!(first["entries"][0]["name"], "sessions");
    let next = first["next"].as_str().unwrap();
    let second = crate::test_daemon::Call::new("help", json!({"topic":"units","page_size":1}))
        .cursor(Some(next))
        .answer(&daemon.daemon);
    let second = second.value().unwrap();
    assert_eq!(second["entries"].as_array().unwrap().len(), 1);
    assert_eq!(second["entries"][0]["name"], "documents");
    assert_eq!(second["total"], first["total"]);
}

#[test]
fn absent_drive_authorization_is_a_status_note_without_a_pass_fault() {
    let daemon = crate::test_daemon::start("Unsigned Drive status specimen");
    let answer = crate::test_daemon::call(&daemon.daemon, "status", json!({}));
    assert!(answer.value().is_some(), "{answer:?}");
    assert!(
        answer
            .envelope
            .notes
            .iter()
            .any(|note| note.contains("polylogue install drive")),
        "{answer:?}"
    );
    assert!(daemon.daemon.status.get().last_report.errors.is_empty());
}

/// A paid embedding run is the operator's to confirm: another author's
/// `embed --yes` is refused with the preview he would confirm, and with the
/// local provider anyone may run it.
#[test]
fn a_paid_embedding_run_by_another_author_is_refused_with_its_preview() {
    let daemon = crate::test_daemon::start("Paid embedding specimen");
    daemon.set("embed.provider", "voyage");
    daemon.set("embed.calls", "on");
    let refused = crate::test_daemon::call(&daemon.daemon, "embed", json!({"yes": true}));
    let failure = refused.failure().unwrap_or_else(|| panic!("{refused:?}"));
    assert_eq!(failure.code.as_deref(), Some("operator_required"));
    assert!(
        failure.message.contains("polylogue embed --yes"),
        "{}",
        failure.message
    );
    let preview = &failure.reason().unwrap().fields["preview"];
    assert_eq!(preview["texts"], 1, "{preview}");
    daemon.set("embed.provider", "local");
    let local = crate::test_daemon::call(&daemon.daemon, "embed", json!({"yes": true}));
    assert_ne!(
        local.failure().and_then(|failure| failure.code.as_deref()),
        Some("operator_required"),
        "{local:?}"
    );
}
