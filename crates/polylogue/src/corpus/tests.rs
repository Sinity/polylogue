use super::*;
use crate::config::{Client, OutputConfig, Startup};
use polylogue_model::WallClock;

fn process(root: &Path) -> ProcessInputs {
    let text = |name: &str, value: &str| (name.to_owned(), OsString::from(value));
    ProcessInputs {
        environment: EnvSnapshot::from_values([
            ("HOME".to_owned(), root.join("me").into_os_string()),
            (
                "XDG_RUNTIME_DIR".to_owned(),
                root.join("run").into_os_string(),
            ),
            (
                "CLAUDE_CONFIG_DIR".to_owned(),
                root.join("me/claude").into_os_string(),
            ),
            text("PATH", "/usr/bin"),
            text("POLYLOGUE_LISTEN", "0.0.0.0:80"),
            text("POLYLOGUE_AUTH_TOKEN_FILE", "/nonexistent/token"),
            text("VOYAGE_API_KEY", "secret"),
            text("DBUS_SESSION_BUS_ADDRESS", "unix:path=/bus"),
            text("POLYLOGUE_MCP_SOCKET", "/run/personal.sock"),
            text("PAGER", "cat"),
        ]),
        output: OutputConfig::new(false, false, true, None),
        clock: WallClock::new(jiff::Timestamp::now),
        identity: Some(crate::config::Identity {
            machine: "machine".into(),
            host: "host".into(),
        }),
        allowance: polylogue_engine::resources::ProcessAllowance::capture(),
        cwd: Some(root.to_owned()),
    }
}

fn selecting(value: impl Into<OsString>) -> Overrides {
    Overrides {
        corpus: Some(value.into()),
        ..Overrides::default()
    }
}

#[test]
fn a_corpus_takes_nothing_of_the_callers_deployment() {
    let root = tempfile::tempdir().unwrap();
    let process = process(root.path());
    let paths = Paths::resolve(&process.environment).unwrap();
    let (directory, _) = create(OsStr::new("morrow"), None, &paths, root.path()).unwrap();
    // Notices and a personal configuration that would send or fail.
    let settings = directory.join("config/polylogue");
    std::fs::create_dir_all(&settings).unwrap();
    std::fs::write(settings.join("notices.toml"), "not = [valid").unwrap();
    std::fs::create_dir_all(paths.config.join("polylogue")).unwrap();
    std::fs::write(paths.config.join("polylogue/polylogue.toml"), "broken").unwrap();

    let (process, overrides, corpus) = confine(&process, &selecting("morrow")).unwrap().unwrap();
    let mut client = Client::load(&process, overrides).unwrap();
    client.paths.corpus = Some(corpus);
    let startup = Startup::extend(client, &process).unwrap();
    let config = &startup.config;
    assert_eq!(config.archive, directory.join("archive"));
    for path in [
        &config.paths.home,
        &config.paths.config,
        &config.paths.data,
        &config.paths.state,
        &config.paths.cache,
    ] {
        assert!(path.starts_with(&directory), "{}", path.display());
    }
    assert_eq!(config.paths.runtime, root.path().join("run"));
    assert!(config.http.listen.is_none() && config.http.token.is_none());
    assert_eq!(config.notification_bus_address, None);
    assert!(!config.embeds_in_background);
    let client = &startup.client;
    assert!(client.programs.is_empty() && client.mcp_socket.is_none());
    assert_eq!(client.pager, "cat");
    let roots = &client.roots;
    assert_eq!(roots.home, directory.join("home"));
    for (variable, path) in &roots.tool_dirs {
        assert!(
            path.starts_with(&directory),
            "{variable}: {}",
            path.display()
        );
    }
    assert_eq!(
        client.mcp_relaunch.arguments,
        ["--corpus", "morrow"].map(OsString::from)
    );
}

#[test]
fn an_interrupted_creation_leaves_no_corpus() {
    let root = tempfile::tempdir().unwrap();
    let paths = Paths::resolve(&process(root.path()).environment).unwrap();
    let partial = registry(&paths).join(".morrow.1.partial");
    std::fs::create_dir_all(partial.join("home")).unwrap();
    assert!(names(&paths).unwrap().is_empty());
    assert!(select(OsStr::new("morrow"), &paths, root.path()).is_err());
    let (_, created) = create(OsStr::new("morrow"), None, &paths, root.path()).unwrap();
    assert!(created);
    assert_eq!(names(&paths).unwrap(), ["morrow"]);
}

#[test]
fn every_dataset_is_pinned_and_attributed() {
    for dataset in datasets::DATASETS {
        assert!(is_name(dataset.name));
        let hex = |text: &str, length| {
            text.len() == length && text.bytes().all(|byte| byte.is_ascii_hexdigit())
        };
        assert!(hex(dataset.revision, 40), "{}", dataset.name);
        assert!(!dataset.license.is_empty() && !dataset.attribution.is_empty());
        for file in dataset.files {
            assert!(hex(file.sha256, 64) && file.bytes > 0, "{}", file.path);
            assert!(dataset.commands().iter().any(|command| {
                command.starts_with("curl ")
                    && command.contains(dataset.revision)
                    && command.contains(file.path)
            }));
        }
        assert_eq!(
            dataset.files.is_empty(),
            dataset.access == datasets::Access::Gated
        );
        if let Some(origin) = dataset.origin {
            assert!(polylogue_sources::origin::by_name(origin).is_some());
        }
    }
}
