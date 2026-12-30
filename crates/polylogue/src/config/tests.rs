use super::*;

fn process(root: &Path) -> ProcessInputs {
    ProcessInputs {
        environment: EnvSnapshot::from_values([
            ("HOME".into(), root.join("home").into_os_string()),
            (
                "XDG_CONFIG_HOME".into(),
                root.join("config").into_os_string(),
            ),
        ]),
        output: OutputConfig::new(false, false, false, None),
        clock: WallClock::fixed("2026-03-07T18:00:00Z".parse().unwrap()),
        identity: Some(Identity {
            machine: "synthetic-machine".into(),
            host: "synthetic-host".into(),
        }),
        allowance: polylogue_engine::resources::ProcessAllowance { cores: Some(2) },
        cwd: Some(root.into()),
    }
}
/// The daemon's load: the client's configuration extended with the rest.
fn loaded(process: &ProcessInputs, overrides: Overrides) -> Result<Startup, Error> {
    Client::load(process, overrides).and_then(|client| Startup::extend(client, process))
}
fn deployment(root: &Path, text: &str) {
    let config = root.join("config/polylogue");
    std::fs::create_dir_all(&config).unwrap();
    std::fs::write(config.join("polylogue.toml"), text).unwrap();
}

#[test]
fn a_configured_state_home_follows_its_archive_unless_the_caller_selects_a_state_home() {
    let root = tempfile::tempdir().unwrap();
    deployment(
        root.path(),
        "archive = 'main'\nstate_home = 'pending'\n[day]\nzone = 'UTC'\n",
    );
    let process = process(root.path());
    let home = |overrides| loaded(&process, overrides).unwrap().engine.state_dir();
    let configured_state = root.path().join("config/polylogue/pending/polylogue");
    assert_eq!(home(Overrides::default()), configured_state);

    let deployed = root.path().join("config/polylogue/main");
    std::fs::create_dir(&deployed).unwrap();
    let alias = root.path().join("alias");
    std::os::unix::fs::symlink(&deployed, &alias).unwrap();
    assert_eq!(
        home(Overrides {
            archive: Some(alias),
            ..Overrides::default()
        }),
        configured_state
    );

    let alternate = Overrides {
        archive: Some("alternate".into()),
        ..Overrides::default()
    };
    assert_ne!(home(alternate.clone()), configured_state);
    assert_eq!(
        home(Overrides {
            state_home: Some("explicit-state".into()),
            ..alternate
        }),
        root.path().join("explicit-state/polylogue")
    );
}

/// Where another program leaves records of cloud sessions: `polylogue.toml`
/// first, then the variable, then below this archive's state directory. Only
/// a directory a setting names is expected to be there.
#[test]
fn cloud_directories_come_from_the_file_then_the_variable_then_the_state_directory() {
    let root = tempfile::tempdir().unwrap();
    let mut process = process(root.path());
    let sessions = polylogue_sources::cloud_session::ROOT;
    let snapshots = polylogue_sources::cloud_snapshot::ROOT;
    let state = root.path().join("state");
    let found = |process: &ProcessInputs| {
        let client = Client::load(
            process,
            Overrides {
                state_home: Some(state.clone()),
                ..Overrides::default()
            },
        )
        .unwrap();
        let roots = client.roots;
        (roots.root(sessions), roots.root(snapshots), roots.named)
    };
    let default = |name: &str| state.join("polylogue/cloud").join(name);
    let config = root.path().join("config/polylogue");
    assert_eq!(
        found(&process),
        (default("sessions"), default("snapshots"), [].into())
    );

    process.environment = EnvSnapshot::from_values([
        ("HOME".into(), root.path().join("home").into_os_string()),
        (
            "XDG_CONFIG_HOME".into(),
            root.path().join("config").into_os_string(),
        ),
        (
            sessions.env.unwrap().into(),
            root.path().join("variable").into_os_string(),
        ),
    ]);
    let variable = root.path().join("variable");
    assert_eq!(
        found(&process),
        (variable.clone(), default("snapshots"), [variable].into())
    );

    deployment(
        root.path(),
        "[cloud]\nsessions = 'delivered/sessions'\nsnapshots = '/delivered/snapshots'\n",
    );
    let (sessions, snapshots) = (
        config.join("delivered/sessions"),
        PathBuf::from("/delivered/snapshots"),
    );
    assert_eq!(
        found(&process),
        (
            sessions.clone(),
            snapshots.clone(),
            [sessions, snapshots].into()
        )
    );
}

#[test]
fn explicit_configuration_selects_its_auxiliary_files_without_changing_xdg_paths() {
    let root = tempfile::tempdir().unwrap();
    deployment(root.path(), "invalid = [");
    let defaults = root.path().join("config/polylogue");
    std::fs::write(defaults.join("sinex.toml"), "invalid = [").unwrap();
    std::fs::write(defaults.join("notices.toml"), "invalid = [").unwrap();
    let selected = root.path().join("deployment");
    std::fs::create_dir(&selected).unwrap();
    std::fs::write(selected.join("polylogue.toml"), "archive='archive'\n").unwrap();
    std::fs::write(
        selected.join("notices.toml"),
        "[outlets.actions.refresh]\nprogram='/bin/refresh'\narguments=['two words']\n",
    )
    .unwrap();
    let process = process(root.path());
    let options = || Overrides {
        config_file: Some("deployment/polylogue.toml".into()),
        ..Overrides::default()
    };
    let startup = loaded(&process, options()).unwrap();
    assert_eq!(startup.config.archive, selected.join("archive"));
    assert_eq!(startup.config.paths.config, root.path().join("config"));
    assert_eq!(startup.config.paths.home, root.path().join("home"));
    assert!(startup.mode_refusal.is_none());
    let command = &serde_json::to_value(&startup.config.notices).unwrap()["actions"]["refresh"];
    assert_eq!(command["program"], "/bin/refresh");
    assert_eq!(command["arguments"], serde_json::json!(["two words"]));
    let notices = selected.join("notices.toml");
    std::fs::write(&notices, "[outlets]\ndeadline_ms==100").unwrap();
    match loaded(&process, options()) {
        Err(Error::Invalid(message)) => assert_eq!(
            message,
            format!(
                "{}: TOML parse error at line 2, column 13\n  |\n2 | deadline_ms==100\n  |             ^\nextra `=`, expected nothing\n",
                notices.display()
            )
        ),
        Err(error) => panic!("expected invalid notices configuration, got {error:?}"),
        Ok(_) => panic!("accepted an extra equals sign in notices configuration"),
    }
}

/// The day's zone and start when the deployment names no zone, loaded in a
/// process whose host zone is `POLYLOGUE_TEST_HOST_ZONE`.
#[test]
fn standalone_day_host_zone_child() {
    let Some(zone) = std::env::var_os("POLYLOGUE_TEST_HOST_ZONE") else {
        return;
    };
    let root = tempfile::tempdir().unwrap();
    deployment(root.path(), "");
    let startup = loaded(&process(root.path()), Overrides::default()).unwrap();
    let day = startup.config.standalone_day().unwrap();
    assert_eq!(day.zone_name(), zone.to_str().unwrap());
    assert_eq!(day.start(), jiff::civil::Time::constant(4, 0, 0, 0));
    deployment(root.path(), "[day]\nstart='06:00:00'\n");
    let startup = loaded(&process(root.path()), Overrides::default()).unwrap();
    let day = startup.config.standalone_day().unwrap();
    assert_eq!(day.zone_name(), zone.to_str().unwrap());
    assert_eq!(day.start(), jiff::civil::Time::constant(6, 0, 0, 0));
}

#[test]
fn standalone_day_without_a_zone_uses_the_hosts_named_zone() {
    // The host zone is a process setting, so each zone runs in a child
    // process started with it.
    for zone in ["Asia/Tokyo", "Pacific/Auckland"] {
        let test = "config::tests::standalone_day_host_zone_child";
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test, "--nocapture"])
            .env("TZ", zone)
            .env("POLYLOGUE_TEST_HOST_ZONE", zone)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "{zone}: {stdout}{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(stdout.contains("1 passed"), "{zone}: {stdout}");
    }
}

#[test]
fn standalone_day_uses_the_named_zone_across_dst_and_refuses_invalid_zones() {
    let root = tempfile::tempdir().unwrap();
    deployment(
        root.path(),
        "[day]\nzone='America/Los_Angeles'\nstart='06:00:00'\n",
    );
    let startup = loaded(&process(root.path()), Overrides::default()).unwrap();
    let day = startup.config.standalone_day().unwrap();
    assert_eq!(day.zone_name(), "America/Los_Angeles");
    let range = day.day("2026-03-07".parse().unwrap()).unwrap();
    assert_eq!(
        range.start,
        "2026-03-07T14:00:00Z".parse::<jiff::Timestamp>().unwrap()
    );
    assert_eq!(
        range.end,
        "2026-03-08T13:00:00Z".parse::<jiff::Timestamp>().unwrap()
    );
    assert_eq!(
        day.logical_day("2026-03-08T12:59:59Z".parse().unwrap())
            .unwrap(),
        "2026-03-07".parse::<jiff::civil::Date>().unwrap()
    );
    deployment(
        root.path(),
        "[day]\nzone='Invalid/Zone'\nstart='06:00:00'\n",
    );
    assert!(matches!(
        loaded(&process(root.path()), Overrides::default()),
        Err(Error::Invalid(_))
    ));
}
#[test]
fn configuration_precedence_is_file_then_flags_then_meaningful_environment() {
    let root = tempfile::tempdir().unwrap();
    deployment(
        root.path(),
        "archive='file-archive'\n[http]\nlisten='127.0.0.1:8101'\n",
    );
    let mut process = process(root.path());
    process
        .environment
        .values
        .insert("POLYLOGUE_LISTEN".into(), "127.0.0.1:8103".into());
    // There is no archive environment alias.
    process
        .environment
        .values
        .insert("POLYLOGUE_ARCHIVE".into(), "/unrelated".into());
    let startup = loaded(
        &process,
        Overrides {
            archive: Some("flag/../archive".into()),
            listen: Some("127.0.0.1:8102".parse().unwrap()),
            ..Overrides::default()
        },
    )
    .unwrap();
    assert_eq!(startup.config.archive, root.path().join("archive"));
    assert_eq!(
        startup.config.http.listen,
        Some("127.0.0.1:8103".parse().unwrap())
    );
    assert_eq!(startup.engine.machine, "synthetic-machine");
    assert_eq!(startup.config.requests.now(), process.clock.now().into());
}
#[test]
fn listen_off_turns_the_web_reader_off_from_the_file_the_flag_or_the_environment() {
    let root = tempfile::tempdir().unwrap();
    deployment(root.path(), "[http]\nlisten='off'\n");
    let mut process = process(root.path());
    assert_eq!(
        loaded(&process, Overrides::default())
            .unwrap()
            .config
            .http
            .listen,
        None
    );
    deployment(root.path(), "[http]\nlisten='127.0.0.1:8101'\n");
    let flag = || Overrides {
        listen: Some("off".parse().unwrap()),
        ..Overrides::default()
    };
    assert_eq!(loaded(&process, flag()).unwrap().config.http.listen, None);
    // The environment overrides the flag both ways.
    process
        .environment
        .values
        .insert("POLYLOGUE_LISTEN".into(), "127.0.0.1:8103".into());
    assert_eq!(
        loaded(&process, flag()).unwrap().config.http.listen,
        Some("127.0.0.1:8103".parse().unwrap())
    );
    process
        .environment
        .values
        .insert("POLYLOGUE_LISTEN".into(), "off".into());
    assert_eq!(
        loaded(&process, Overrides::default())
            .unwrap()
            .config
            .http
            .listen,
        None
    );
}
/// A certificate and key for `localhost`, written under `root`.
fn tls_pair(root: &Path) -> TlsFiles {
    let key = rcgen::KeyPair::generate().unwrap();
    let cert = rcgen::CertificateParams::new(vec!["localhost".to_owned()])
        .unwrap()
        .self_signed(&key)
        .unwrap();
    let files = TlsFiles {
        cert: root.join("cert.pem"),
        key: root.join("key.pem"),
    };
    std::fs::write(&files.cert, cert.pem()).unwrap();
    std::fs::write(&files.key, key.serialize_pem()).unwrap();
    files
}
#[test]
fn remote_listen_requires_a_loaded_token_and_a_tls_pair() {
    let root = tempfile::tempdir().unwrap();
    let process = process(root.path());
    let overrides = || Overrides {
        listen: Some("0.0.0.0:8765".parse().unwrap()),
        ..Overrides::default()
    };
    let refused = |overrides: Overrides| match loaded(&process, overrides) {
        Err(Error::Invalid(message)) => message,
        Err(error) => panic!("expected an invalid listen address, got {error:?}"),
        Ok(_) => panic!("accepted a non-loopback listen address"),
    };
    assert_eq!(refused(overrides()), OFF_LOOPBACK);
    let token = root.path().join("token");
    std::fs::write(&token, "synthetic-token\n").unwrap();
    let mut options = overrides();
    options.auth_token_file = Some(token.clone());
    // The token alone is not enough off loopback.
    assert_eq!(refused(options.clone()), OFF_LOOPBACK);
    let pair = tls_pair(root.path());
    options.tls_cert = Some(pair.cert.clone());
    options.tls_key = Some(pair.key.clone());
    let startup = loaded(&process, options).unwrap();
    assert_eq!(startup.config.http.tls, Some(pair));
    std::fs::write(token, "changed-token").unwrap();
    assert_eq!(
        startup.config.http.token.as_ref().unwrap().expose(),
        "synthetic-token"
    );
    assert_eq!(
        format!("{:?}", startup.config.http.token.as_ref().unwrap()),
        "BearerToken([redacted])"
    );
}
/// The certificate and key come from the file, the flags and the
/// environment like the token file; one without the other is refused by
/// the key's name, and a pair that does not load is refused at start.
#[test]
fn tls_files_come_as_a_pair_and_must_load() {
    let root = tempfile::tempdir().unwrap();
    let pair = tls_pair(root.path());
    deployment(
        root.path(),
        "archive='file-archive'\n[http]\ntls_cert='/elsewhere/cert.pem'\ntls_key='/elsewhere/key.pem'\n",
    );
    let mut process = process(root.path());
    process
        .environment
        .values
        .insert("POLYLOGUE_TLS_CERT".into(), pair.cert.clone().into());
    let flags = Overrides {
        tls_key: Some(pair.key.clone()),
        ..Overrides::default()
    };
    let startup = loaded(&process, flags.clone()).unwrap();
    assert_eq!(startup.config.http.tls, Some(pair.clone()));
    // Loopback with TLS is accepted too.
    assert!(startup.config.http.listen.unwrap().ip().is_loopback());

    let half = |overrides: Overrides, file: &str| {
        let root = tempfile::tempdir().unwrap();
        deployment(root.path(), file);
        match loaded(&self::process(root.path()), overrides) {
            Err(Error::Invalid(message)) => message,
            Err(error) => panic!("expected a refusal, got {error:?}"),
            Ok(_) => panic!("accepted half a TLS pair"),
        }
    };
    assert!(
        half(
            Overrides::default(),
            "archive='a'\n[http]\ntls_cert='/synthetic/cert.pem'\n"
        )
        .starts_with("tls_cert is set without tls_key"),
    );
    assert!(
        half(
            Overrides {
                tls_key: Some("/synthetic/key.pem".into()),
                ..Overrides::default()
            },
            "archive='a'\n"
        )
        .starts_with("tls_key is set without tls_cert"),
    );
    // A key that belongs to another certificate.
    let other = tempfile::tempdir().unwrap();
    let other = tls_pair(other.path());
    let mismatched = Overrides {
        tls_key: Some(other.key),
        ..Overrides::default()
    };
    match loaded(&process, mismatched) {
        Err(Error::Invalid(message)) => {
            assert!(message.contains("does not serve certificate"), "{message}")
        }
        Err(error) => panic!("expected a refusal, got {error:?}"),
        Ok(_) => panic!("accepted a mismatched TLS pair"),
    }
}
#[test]
fn output_and_grammar_inputs_need_no_deployment_or_machine_identity() {
    let output = OutputConfig::new(true, true, true, None);
    assert!(!output.stdout_color());
    assert!(!output.stderr_color());
    assert!(OutputConfig::new(true, false, false, None).stdout_color());
    let environment = EnvSnapshot::from_values([
        ("CODEX_THREAD_ID".into(), "synthetic-thread".into()),
        ("POLYLOGUE_AUTH_TOKEN_FILE".into(), "/secret-path".into()),
        ("VOYAGE_API_KEY".into(), "synthetic-secret".into()),
    ]);
    assert_eq!(
        environment.text("CODEX_THREAD_ID").unwrap(),
        Some("synthetic-thread")
    );
    assert!(!format!("{environment:?}").contains("synthetic-secret"));
}
#[test]
fn outlets_use_typed_arguments_and_refuse_unsupported_targets() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("notices.toml");
    std::fs::write(
        &path,
        r#"[outlets]
away_command={program='/bin/notify',arguments=['a b','literal;$HOME']}
[outlets.values.answer]
kind='file'
path='/state/answer'
[outlets.actions.refresh]
program='/bin/refresh'
arguments=['--mode','once']
"#,
    )
    .unwrap();
    let config = notices::read(&path).unwrap();
    let away = config.notifications().away_command.unwrap();
    assert_eq!(away.arguments, ["a b", "literal;$HOME"]);
    assert_eq!(away.program, PathBuf::from("/bin/notify"));
    assert!(config.configuration().value_targets.contains("answer"));
    assert!(config.configuration().action_commands.contains("refresh"));
    assert_eq!(
        serde_json::to_value(&config).unwrap()["values"]["answer"]["path"],
        "/state/answer"
    );
    for (text, reason) in [
        ("[outlets]\nroute='command'", "unknown field `route`"),
        ("[outlets]\naway_command={program=' '}", "absolute program"),
        (
            "[outlets.values.answer]\nkind='file'\npath=''",
            "absolute file path",
        ),
        (
            "[outlets.actions.run]\nprogram='bin/run'",
            "absolute program",
        ),
        (
            "[outlets.actions.run]\nprogram='/bin/codex'",
            "starts an agent",
        ),
        (
            "[outlets.values.answer]\nkind='loopback'\nurl='http://127.0.0.1/'",
            "loopback",
        ),
    ] {
        std::fs::write(&path, text).unwrap();
        let Error::Invalid(message) = notices::read(&path).unwrap_err() else {
            panic!("expected invalid deployment")
        };
        assert!(message.contains(reason), "{message}");
    }
}
#[test]
fn unreadable_primary_deployment_stays_blocked_without_local_day() {
    let root = tempfile::tempdir().unwrap();
    deployment(root.path(), "");
    // A directory gives a deterministic read failure even under a privileged test runner.
    std::fs::create_dir_all(root.path().join("home/.local/share/polylogue/sinex.toml")).unwrap();
    let startup = loaded(&process(root.path()), Overrides::default()).unwrap();
    assert!(startup.mode_refusal.is_some());
    assert!(matches!(
        startup.config.standalone_day(),
        Err(Error::SinexDay)
    ));
}

#[test]
fn fixture_configuration_uses_explicit_engine_inputs_and_has_no_external_outlets() {
    let root = tempfile::tempdir().unwrap();
    let engine = polylogue_engine::Config::new(
        polylogue_engine::Roots::new(root.path().join("home")),
        "fixture-machine".into(),
        "fixture-host".into(),
        2,
        WallClock::fixed("2026-03-08T12:34:56Z".parse().unwrap()),
    )
    .unwrap();
    let startup = Startup::for_test(engine.clone(), &root.path().join("archive"));
    assert_eq!(startup.config.identity.machine, "fixture-machine");
    assert_eq!(startup.config.requests.now(), engine.clock.now().into());
    assert_eq!(startup.client.clock.now(), engine.clock.now());
    assert_eq!(startup.config.standalone_day().unwrap().zone_name(), "UTC");
    assert!(startup.config.notification_bus_address.is_none());
    assert!(
        startup
            .config
            .notices
            .configuration()
            .action_commands
            .is_empty()
    );
    assert!(
        startup
            .config
            .notices
            .configuration()
            .value_targets
            .is_empty()
    );
}

#[test]
fn the_client_loads_without_identity_clock_or_daemon_files() {
    let root = tempfile::tempdir().unwrap();
    deployment(
        root.path(),
        "archive='file-archive'\n[http]\nauth_token_file='missing-token'\n[day]\nzone='Invalid/Zone'\nstart='04:00:00'\n",
    );
    let defaults = root.path().join("config/polylogue");
    std::fs::write(defaults.join("notices.toml"), "invalid = [").unwrap();
    std::fs::create_dir_all(root.path().join("config/polylogue/file-archive")).unwrap();
    std::fs::write(
        root.path().join("config/polylogue/file-archive/sinex.toml"),
        "invalid = [",
    )
    .unwrap();
    let mut inputs = process(root.path());
    inputs.identity = None;
    inputs.allowance.cores = None;
    let client = Client::load(&inputs, Overrides::default()).unwrap();
    assert_eq!(
        client.archive,
        root.path().join("config/polylogue/file-archive")
    );
    assert_eq!(client.zone(), jiff::tz::TimeZone::UTC);
    assert_eq!(
        Client::load(
            &inputs,
            Overrides {
                archive: Some("chosen".into()),
                ..Overrides::default()
            }
        )
        .unwrap()
        .archive,
        root.path().join("chosen")
    );
    // The daemon's load reads what the client did not, and refuses it.
    assert!(matches!(
        Startup::extend(client, &process(root.path())),
        Err(Error::File { path, .. }) if path == defaults.join("missing-token")
    ));
}

/// The client's load: the file, then the flag; no environment variable
/// selects the archive.
#[test]
fn client_configuration_precedence_is_file_then_flags() {
    let root = tempfile::tempdir().unwrap();
    let mut inputs = process(root.path());
    inputs
        .environment
        .values
        .insert("POLYLOGUE_ARCHIVE".into(), "/unrelated".into());
    let archive = |overrides: Overrides| Client::load(&inputs, overrides).unwrap().archive;
    assert_eq!(
        archive(Overrides::default()),
        root.path().join("home/.local/share/polylogue")
    );
    deployment(root.path(), "archive='file-archive'\n");
    assert_eq!(
        archive(Overrides::default()),
        root.path().join("config/polylogue/file-archive")
    );
    assert_eq!(
        archive(Overrides {
            archive: Some("flag/../archive".into()),
            ..Overrides::default()
        }),
        root.path().join("archive")
    );
}

#[test]
fn startup_without_working_directory_is_an_io_failure() {
    let root = tempfile::tempdir().unwrap();
    let mut inputs = process(root.path());
    inputs.cwd = None;
    let error = Client::load(&inputs, Overrides::default()).unwrap_err();
    assert!(matches!(error, Error::WorkingDirectory));
    let failure = error.failure();
    assert_eq!(failure.kind.exit_code(), 4);
    assert_eq!(failure.message, "the current directory is unavailable");
}

#[test]
fn synthetic_archive_gets_an_explicit_day_without_operator_outlets() {
    let root = tempfile::tempdir().unwrap();
    let startup = loaded(&process(root.path()), Overrides::default()).unwrap();
    let day = DaySetting::new(
        jiff::tz::TimeZone::UTC,
        jiff::civil::Time::constant(6, 0, 1, 0),
    )
    .unwrap();
    let separate = startup
        .config
        .standalone_for_archive(root.path().join("sample"), day.clone())
        .unwrap();
    assert_eq!(separate.archive, root.path().join("sample"));
    assert_eq!(separate.standalone_day().unwrap(), &day);
    assert!(separate.notification_bus_address.is_none());
    assert!(separate.notices.configuration().action_commands.is_empty());
    match startup
        .config
        .standalone_for_archive("relative".into(), day)
    {
        Err(Error::Invalid(message)) => {
            assert_eq!(message, "the standalone archive path must be absolute")
        }
        Err(error) => panic!("expected an invalid standalone archive path, got {error:?}"),
        Ok(_) => panic!("accepted a relative standalone archive path"),
    }
    assert_ne!(startup.config.archive, separate.archive);
}

#[test]
fn captured_terminal_hints_disable_color_on_both_sinks() {
    let environment = EnvSnapshot::from_values([("TERM".into(), "dumb".into())]);
    let output = OutputConfig::new(
        true,
        true,
        environment.get_os("NO_COLOR").is_some(),
        environment.text("TERM").unwrap(),
    );
    assert!(!output.stdout_color());
    assert!(!output.stderr_color());
    let environment = EnvSnapshot::from_values([
        ("TERM".into(), "xterm".into()),
        ("NO_COLOR".into(), "".into()),
    ]);
    let output = OutputConfig::new(
        true,
        true,
        environment.get_os("NO_COLOR").is_some(),
        environment.text("TERM").unwrap(),
    );
    assert!(!output.stdout_color());
    assert!(!output.stderr_color());
}

#[test]
fn archive_override_selects_its_own_mode_configuration() {
    let root = tempfile::tempdir().unwrap();
    deployment(root.path(), "");
    let first = root.path().join("first");
    let second = root.path().join("second");
    std::fs::create_dir(&first).unwrap();
    std::fs::create_dir(&second).unwrap();
    std::fs::write(first.join("sinex.toml"), "mode='unknown'\n").unwrap();
    std::fs::write(second.join("sinex.toml"), "mode='standalone'\n").unwrap();
    let load = |archive| {
        loaded(
            &process(root.path()),
            Overrides {
                archive: Some(archive),
                ..Default::default()
            },
        )
        .unwrap()
    };
    let broken = load(first.clone());
    let Some(refused) = broken.mode_refusal else {
        panic!("invalid archive configuration was accepted")
    };
    assert_eq!(refused.path, first.join("sinex.toml"));
    assert!(!refused.problem.is_empty());
    assert!(matches!(
        broken.config.standalone_day(),
        Err(Error::SinexDay)
    ));
    assert!(load(second).mode_refusal.is_none());
}

#[test]
fn startup_sizes_the_pipeline_with_fixed_memory_whatever_the_cores() {
    let root = tempfile::tempdir().unwrap();
    // Workers follow the cores while each has a slot of the read pool; the
    // memory sizes are the same on every machine.
    for (cpus, workers) in [(2, 2), (24, 24), (128, 60)] {
        let mut inputs = process(root.path());
        inputs.allowance.cores = Some(cpus);
        let startup = loaded(&inputs, Overrides::default()).unwrap();
        assert_eq!(startup.engine.workers, workers);
        assert_eq!(startup.engine.reader_memory_bytes, 256 << 20);
        let slot = startup.engine.reader_memory_per_connection().unwrap();
        let chains = 2 * workers as u64 * polylogue_store::blobs::CHAIN_CACHE_KIB * 1024;
        assert!(slot >= 3 * 1024);
        assert!(slot * (workers as u64 + 1) + chains <= 256 << 20);
        assert_eq!(startup.engine.bytes_in_flight, 512 << 20);
        assert_eq!(startup.engine.chunk, 16 << 20);
    }
}

#[test]
fn zsh_startup_directory_is_resolved_from_the_captured_environment() {
    let root = tempfile::tempdir().unwrap();
    let mut inputs = process(root.path());
    inputs.environment = EnvSnapshot::from_values([
        ("HOME".into(), root.path().join("home").into_os_string()),
        ("ZDOTDIR".into(), "shell-startup".into()),
    ]);
    let startup = loaded(&inputs, Overrides::default()).unwrap();
    assert_eq!(
        startup.client.zsh_directory,
        root.path().join("shell-startup")
    );
}
#[test]
fn an_empty_xdg_variable_is_unset() {
    let environment = EnvSnapshot::from_values([
        ("HOME".into(), "/home/op".into()),
        ("XDG_CONFIG_HOME".into(), "".into()),
        ("XDG_DATA_HOME".into(), "/data".into()),
    ]);
    let paths = Paths::resolve(&environment).unwrap();
    assert_eq!(paths.config, PathBuf::from("/home/op/.config"));
    assert_eq!(paths.data, PathBuf::from("/data"));
}

/// Codex's database root follows `sqlite_home` in Codex's own config file,
/// so its databases are found where Codex keeps them (docs/capture.md,
/// Roots, locations and the ignored list).
#[test]
fn codex_s_sqlite_home_setting_moves_its_database_root() {
    let root = tempfile::tempdir().unwrap();
    let codex = root.path().join("codex home");
    std::fs::create_dir_all(&codex).unwrap();
    let mut process = process(root.path());
    process
        .environment
        .values
        .insert("CODEX_HOME".into(), codex.clone().into_os_string());
    let database_root = |process: &ProcessInputs| {
        loaded(process, Overrides::default())
            .unwrap()
            .engine
            .root(polylogue_sources::codex::database::ROOT)
    };
    assert_eq!(database_root(&process), codex);
    std::fs::write(
        codex.join("config.toml"),
        "model = \"m\"\nsqlite_home = \"/data/codex-sqlite\"\n",
    )
    .unwrap();
    assert_eq!(database_root(&process), PathBuf::from("/data/codex-sqlite"));
}

#[test]
fn price_overrides_replace_rows_and_a_malformed_file_names_its_line_and_field() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("prices.toml");
    assert_eq!(price_overrides(&path), Ok(None));
    std::fs::write(
        &path,
        "[models.\"claude-opus-4-1\"]\ninput = 1\noutput = 2.5\n",
    )
    .unwrap();
    let catalog = price_overrides(&path).unwrap().unwrap();
    let usage = polylogue_model::Usage {
        input: Some(1_000),
        output: Some(1_000),
        ..Default::default()
    };
    assert_eq!(
        catalog.cost_nusd(Some("claude-opus-4-1"), None, &usage),
        Some(3_500_000)
    );
    std::fs::write(
        &path,
        "[models.\"claude-opus-4-1\"]\ninput = 1\noutput = 2\nsurcharge = 3\n",
    )
    .unwrap();
    let error = price_overrides(&path).unwrap_err();
    assert!(
        error.contains("line 4") && error.contains("surcharge"),
        "{error}"
    );
}
#[cfg(target_os = "macos")]
#[test]
fn native_host_identity_is_stable() {
    let first = super::host_identity().expect("native host identity");
    let second = super::host_identity().expect("native host identity");
    let uuid = uuid::Uuid::parse_str(&first.machine).expect("machine UUID");
    assert!(!uuid.is_nil());
    assert!(!first.host.trim().is_empty());
    assert_eq!(first.machine, second.machine);
    assert_eq!(first.host, second.host);
}

#[cfg(target_os = "macos")]
#[test]
fn the_explicit_runtime_overrides_the_login_temporary_directory() {
    let mut env = EnvSnapshot::from_values([
        ("HOME".into(), "/example/home".into()),
        ("TMPDIR".into(), "/example/tmp".into()),
    ]);
    assert_eq!(
        Paths::resolve(&env).unwrap().runtime,
        Path::new("/example/tmp")
    );
    env.values
        .insert("XDG_RUNTIME_DIR".into(), "/example/runtime".into());
    assert_eq!(
        Paths::resolve(&env).unwrap().runtime,
        Path::new("/example/runtime")
    );
}

#[test]
fn a_named_configuration_that_does_not_exist_is_refused_by_its_path() {
    let root = tempfile::tempdir().unwrap();
    let process = process(root.path());
    let refused = loaded(
        &process,
        Overrides {
            config_file: Some("absent/polylogue.toml".into()),
            ..Overrides::default()
        },
    )
    .err()
    .expect("a named configuration that does not exist is refused");
    assert!(
        matches!(&refused, Error::File { path, source }
            if *path == root.path().join("absent/polylogue.toml")
                && source.kind() == std::io::ErrorKind::NotFound),
        "{refused}"
    );
    // The conventional file stays optional.
    assert!(loaded(&process, Overrides::default()).is_ok());
}
