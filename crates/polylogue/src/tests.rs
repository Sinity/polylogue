#[test]
fn the_command_tree_is_well_formed() {
    super::cli::command().debug_assert();
}

#[test]
fn deployment_flags_preserve_daemon_signal_policy() {
    let daemon = super::cli::command()
        .try_get_matches_from([
            "polylogue",
            "--archive",
            "/synthetic/archive",
            "--config",
            "/synthetic/config",
            "daemon",
        ])
        .unwrap();
    assert!(super::keeps_sigpipe_ignored(&daemon));
    let tour = super::cli::command()
        .try_get_matches_from(["polylogue", "demo", "/synthetic/tour"])
        .unwrap();
    assert!(!super::keeps_sigpipe_ignored(&tour));
}

/// Each catalog key, set to a value other than its default, changes what its
/// consumer produces; a key nothing reads does not belong in the catalog.
#[test]
fn every_catalog_key_changes_an_output() {
    use polylogue_model::settings::{CATALOG, SettingMode, SettingValue, Snapshot, Value, current};
    let snapshot = |overrides: &[(&str, &str)]| {
        let mut keys: Vec<&str> = CATALOG
            .iter()
            .map(|declaration| declaration.key)
            .filter(|key| !key.ends_with('*'))
            .collect();
        for (key, _) in overrides {
            if !keys.contains(key) {
                keys.push(key);
            }
        }
        Snapshot::new(keys.into_iter().map(|key| {
            let declaration = polylogue_model::settings::declaration(key).unwrap();
            let stored = overrides
                .iter()
                .find(|(name, _)| *name == key)
                .map(|(_, value)| *value);
            SettingValue {
                key: key.into(),
                kind: declaration.kind,
                default: declaration.default.map(|text| {
                    polylogue_model::settings::parse(key, text, SettingMode::Standalone).unwrap()
                }),
                scope: declaration.scope,
                value: current(key, stored, SettingMode::Standalone).unwrap(),
                authored: None,
                conflicts: vec![],
            }
        }))
    };
    // The output each key's consumer produces from a snapshot, and a value
    // that differs from the default. Local embeddings are on where a case
    // reads the provider's other settings.
    type Output = fn(&Snapshot) -> String;
    /// A key, a non-default value, other settings the consumer needs, and the
    /// consumer's output.
    type Case = (
        &'static str,
        &'static str,
        &'static [(&'static str, &'static str)],
        Output,
    );
    let cases: &[Case] = &[
        ("browser.actions", "on", &[], |s| {
            format!("{:?}", s.browser_actions())
        }),
        ("drive.client_id", "synthetic-client", &[], |settings| {
            let id = match settings.get("drive.client_id") {
                Ok(Some(Value::Text(value))) => value.to_string(),
                _ => String::new(),
            };
            crate::auth::consent_url(
                "https://accounts.example/authorize",
                &id,
                "http://127.0.0.1:1234/",
                "synthetic-state",
                "synthetic-verifier",
            )
            .unwrap()
            .to_string()
        }),
        ("drive.client_secret", "synthetic-secret", &[], |settings| {
            let secret = match settings.get("drive.client_secret") {
                Ok(Some(Value::Text(value))) => Some(value.to_string()),
                _ => None,
            };
            format!(
                "{:?}",
                crate::auth::exchange_form(
                    "synthetic-client",
                    secret.as_deref(),
                    "code",
                    "verifier",
                    "http://127.0.0.1:1234/",
                )
            )
        }),
        ("page.look", "arrange=split", &[], page_output),
        ("reading.alternates", r#"["translation:pl"]"#, &[], |s| {
            format!("{:?}", s.reading_alternates())
        }),
        (
            "signal.quiet_hours",
            r#"{"from":1320,"to":420}"#,
            &[],
            |s| format!("{:?}", s.standalone_attention()),
        ),
        ("notice.interrupts_per_hour", "9", &[], |s| {
            format!("{:?}", s.standalone_attention())
        }),
        ("daemon.resident_memory", "512MiB", &[], |s| {
            format!("{:?}", s.resident_memory())
        }),
        ("embed.provider", "local", &[], provider_output),
        (
            "embed.calls",
            "on",
            &[("embed.provider", "local")],
            provider_output,
        ),
        (
            "embed.endpoint",
            "http://127.0.0.1:9000/v1",
            &[("embed.provider", "local")],
            provider_output,
        ),
        (
            "embed.model",
            "synthetic-model",
            &[("embed.provider", "local")],
            provider_output,
        ),
        (
            "embed.price_per_mtok",
            "0.5",
            &[("embed.provider", "local")],
            provider_output,
        ),
        (
            "embed.monthly_limit_usd",
            "0.5",
            &[("embed.provider", "voyage")],
            provider_output,
        ),
        (
            "embed.free_tokens.voyage-4-large",
            "1000",
            &[("embed.provider", "voyage")],
            provider_output,
        ),
        ("command.classes", r#"{"cargo test":"review"}"#, &[], |s| {
            format!("{:?}", s.get("command.classes"))
        }),
        (
            "plan.claude-code",
            r#"{"name":"max-20x","origin":"claude-code","cycle_anchor_day":1,"price_nusd":200000000000,"budget":null}"#,
            &[],
            |s| format!("{:?}", s.get("plan.claude-code")),
        ),
    ];
    fn provider_output(snapshot: &Snapshot) -> String {
        format!(
            "{:?}",
            crate::embeddings::Provider::from_settings(
                snapshot,
                &crate::embeddings::Credentials::new(None)
            )
        )
    }
    /// A page without statements, as an address that names no look draws it.
    fn page_output(snapshot: &Snapshot) -> String {
        use polylogue_model::read::{HeaderKind, ReadDocument, ReadHeader, ValueState, View};
        let look = snapshot.page_look().unwrap();
        let document = ReadDocument {
            header: ReadHeader {
                target: "page:synthetic".into(),
                view: View::Transcript,
                title: ValueState::known("Synthetic".into()),
                kind: HeaderKind::Record {
                    record_type: "page".into(),
                },
                figures: vec![],
                zone: Some("UTC".into()),
                snapshot: None,
                options: None,
            },
            items: vec![],
            footer: Default::default(),
        };
        let address = polylogue_render::web::page_view::Address {
            page: "synthetic",
            kept: &[],
            look,
            usual: look,
            chosen: false,
            selected: None,
        };
        let commands = crate::commands::declarations();
        polylogue_render::web::page_view::body(&document, &address, commands)
            .unwrap()
            .into_string()
    }
    for declaration in CATALOG {
        let covered = cases.iter().any(|(key, ..)| {
            *key == declaration.key
                || declaration
                    .key
                    .strip_suffix('*')
                    .is_some_and(|prefix| key.starts_with(prefix))
        });
        assert!(covered, "{} has no case", declaration.key);
    }
    for &(key, value, context, output) in cases {
        let before = output(&snapshot(context));
        let mut changed = context.to_vec();
        changed.push((key, value));
        let after = output(&snapshot(&changed));
        assert_ne!(before, after, "{key} changes nothing");
    }
}
