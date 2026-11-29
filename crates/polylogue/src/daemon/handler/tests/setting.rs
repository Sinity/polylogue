use super::*;

#[test]
fn set_key_reads_declaration_choices_without_changing_write_or_scope_policy() {
    let daemon = crate::test_daemon::start("synthetic setting reader");
    let (_, _, arguments) =
        crate::cli::request_arguments(&["polylogue", "set", "browser.actions"]).unwrap();
    let answer = crate::client::call_ready(
        &daemon.daemon.address(),
        &request("set", Value::Object(arguments), "setting-details-cli"),
    )
    .unwrap();
    let answer = crate::test_answers::ok(answer);
    let details: polylogue_model::settings::Details = serde_json::from_value(answer).unwrap();
    assert_eq!(details.current.key, "browser.actions");
    assert_eq!(details.allowed_values, ["on", "off"]);
    assert_eq!(
        details.current.value,
        Some(polylogue_model::settings::Value::Boolean(false))
    );
    assert!(details.history.is_empty());
    for channel in [Channel::Cli, Channel::Mcp, Channel::Web] {
        let read = policy("set", json!({"key":"browser.actions"}), channel).unwrap();
        assert!(!read.changes_archive);
        let write = policy(
            "set",
            json!({"key":"browser.actions","value":"on"}),
            channel,
        )
        .unwrap();
        assert!(write.changes_archive);
    }
    for arguments in [
        json!({"key":"browser.actions","machine":"other-host"}),
        json!({"key":"not-a-declared-setting"}),
        json!({"key":"signal.interrupts_per_hour","machine":""}),
    ] {
        let answer = crate::test_daemon::Call::new("set", arguments).answer(&daemon.daemon);
        let failure = answer.failure().unwrap();
        assert_eq!(failure.code.as_deref(), Some("bad_value"));
    }
    let listed = crate::test_daemon::Call::new("set", json!({})).answer(&daemon.daemon);
    let catalog: crate::protocol::setting::Answer =
        serde_json::from_value(listed.value().unwrap().clone()).unwrap();
    let crate::protocol::setting::Answer::Catalog(catalog) = catalog else {
        panic!("set without a key lists its catalog");
    };
    let browser = catalog
        .iter()
        .find(|current| current.key == "browser.actions")
        .unwrap();
    assert!(browser.authored.is_none());
}

/// Settings that grant a power or spend are the operator's: another
/// author's write, revision or withdrawal of one is refused with the line
/// the operator runs, and a setting any author may write stays open.
#[test]
fn operator_only_settings_refuse_other_authors_with_the_operators_line() {
    let daemon = crate::test_daemon::start("synthetic operator settings");
    let agent = polylogue_model::authorship::Authorship {
        author: polylogue_model::Author::Agent(Some(
            polylogue_model::SessionId::parse("claude-code:settings-agent").unwrap(),
        )),
        via: polylogue_model::authorship::Channel::Mcp,
    };
    for (key, value) in [("browser.actions", "on"), ("embed.provider", "local")] {
        let refused = crate::test_daemon::Call::new("set", json!({"key":key,"value":value}))
            .authorship(agent.clone())
            .answer(&daemon.daemon);
        let failure = refused.failure().unwrap_or_else(|| panic!("{refused:?}"));
        assert_eq!(failure.code.as_deref(), Some("operator_required"), "{key}");
        assert!(
            failure
                .message
                .contains(&format!("polylogue set {key} VALUE")),
            "{key}: {}",
            failure.message
        );
    }
    crate::test_answers::ok(
        crate::test_daemon::Call::new(
            "set",
            json!({"key":"drive.client_id","value":"synthetic-client"}),
        )
        .authorship(agent.clone())
        .answer(&daemon.daemon),
    );
    // The operator's own value cannot be revised or withdrawn by the agent.
    daemon.set("browser.actions", "on");
    let reader = daemon.daemon.reads.reader().unwrap();
    let current = reader
        .setting_current("browser.actions", &daemon.config.machine)
        .unwrap();
    drop(reader);
    let authored = current
        .authored
        .expect("the operator's setting is authored");
    assert_eq!(authored.author, polylogue_model::Author::Operator);
    let revision = authored.reference.to_string();
    for step in [
        json!({"verb":"edit","text":"{\"value\":false}"}),
        json!({"verb":"withdraw","reason":"agent cleanup"}),
    ] {
        let refused =
            crate::test_daemon::Call::new("rows", json!({"selection": revision, "steps": [step]}))
                .authorship(agent.clone())
                .answer(&daemon.daemon);
        assert!(
            format!("{refused:?}").contains("operator_required"),
            "{refused:?}"
        );
    }
}
