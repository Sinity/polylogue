use super::*;
use polylogue_testkit::{ClaudeHome, claude_user as user};

fn path(home: &ClaudeHome) -> std::path::PathBuf {
    home.root.join("sinex.toml")
}

fn startup(home: &ClaudeHome) -> crate::config::Startup {
    use crate::config::{Client, EnvSnapshot, Identity, Overrides, ProcessInputs, Startup};
    let process = ProcessInputs {
        environment: EnvSnapshot::from_values([
            ("HOME".into(), home.home.clone().into_os_string()),
            (
                "XDG_CONFIG_HOME".into(),
                home.dir.path().join("config").into_os_string(),
            ),
        ]),
        output: crate::config::OutputConfig::new(false, false, true, None),
        clock: polylogue_model::WallClock::fixed("2026-10-07T10:00:00Z".parse().unwrap()),
        identity: Some(Identity {
            machine: "synthetic-machine".into(),
            host: "synthetic-host".into(),
        }),
        allowance: polylogue_engine::resources::ProcessAllowance {
            cores: Some(1),
            memory_bytes: Some(4 << 30),
        },
        cwd: Some(home.dir.path().into()),
    };
    Client::load(
        &process,
        Overrides {
            archive: Some(home.root.clone()),
            listen: Some("127.0.0.1:0".parse().unwrap()),
            ..Default::default()
        },
    )
    .and_then(|client| Startup::extend(client, &process))
    .unwrap()
}

fn loaded(home: &ClaudeHome, text: &str) -> crate::config::Startup {
    let path = path(home);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, text).unwrap();
    startup(home)
}

fn launch(startup: crate::config::Startup) -> std::io::Result<Runtime> {
    start(
        startup.config,
        startup.engine,
        polylogue_engine::Lifetime::UntilStopped,
        startup.client.programs,
        &Default::default(),
    )
}

fn seeded() -> ClaudeHome {
    let w = ClaudeHome::new();
    w.append("s1.jsonl", &user("u1", "s1", "Stored question"));
    let (mut engine, _lock) = w.engine(64 << 20);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    drop(engine);
    drop(_lock);
    w
}

/// The names and bytes of every file under `root`, to show a refused start
/// left the archive as it was.
fn contents(root: &std::path::Path) -> std::collections::BTreeMap<std::path::PathBuf, Vec<u8>> {
    let mut found = std::collections::BTreeMap::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(dir) = pending.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else {
                found.insert(path.clone(), std::fs::read(&path).unwrap());
            }
        }
    }
    found
}

/// `polylogue daemon` with `startup` refuses before it opens the archive,
/// naming `sinex.toml` and `problem` (docs/operations.md, Exits: 78).
fn refused(home: &ClaudeHome, startup: &crate::config::Startup, problem: &str) {
    let before = contents(&home.root);
    let run = crate::daemon::server::DaemonRun {
        captures: false,
        prepared_index: None,
        lifetime: polylogue_engine::Lifetime::UntilIdle,
    };
    let Err(crate::daemon::server::ServeFailure::Start(error)) =
        crate::daemon::server::serve(startup, run).result
    else {
        panic!("the daemon started with a refused sinex.toml");
    };
    let refusal = error
        .get_ref()
        .and_then(|inner| inner.downcast_ref::<crate::daemon::service::ModeRefused>())
        .unwrap_or_else(|| panic!("{error}"));
    assert_eq!(refusal.path, path(home));
    assert!(refusal.problem.contains(problem), "{refusal:?}");
    assert_eq!(contents(&home.root), before);
}

#[test]
fn a_sinex_toml_that_cannot_be_read_refuses_the_start() {
    let w = seeded();
    let startup = loaded(&w, "mode = [");
    assert!(startup.mode_refusal.is_some());
    refused(&w, &startup, "");
}

#[test]
fn a_sinex_toml_asking_for_primary_mode_refuses_the_start() {
    let w = ClaudeHome::new();
    let startup = loaded(&w, "mode = 'primary'\n");
    refused(
        &w,
        &startup,
        "mode = \"primary\", which this version cannot run",
    );
    let w = seeded();
    let startup = loaded(&w, "mode = 'other'\n");
    refused(&w, &startup, "unknown archive mode");
}

#[test]
fn no_sinex_toml_or_a_standalone_one_starts_standalone() {
    let w = seeded();
    let startup = startup(&w);
    assert!(startup.mode_refusal.is_none());
    drop(launch(startup).unwrap());
    let startup = loaded(&w, "mode = 'standalone'\n");
    assert!(startup.mode_refusal.is_none());
    drop(launch(startup).unwrap());
}
