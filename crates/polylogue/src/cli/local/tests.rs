use super::*;
use serde_json::json;

#[test]
fn install_zsh_dry_run_prints_completion_script() {
    let directory = tempfile::tempdir().unwrap();
    let startup = crate::config::Startup::for_test(
        crate::test_daemon::engine_config(directory.path().join("home")),
        &directory.path().join("archive"),
    );
    let (_, parsed) = crate::cli::parse(&[
        "polylogue",
        "install",
        "zsh",
        "--dry-run",
        "--program",
        "archive-view",
    ])
    .unwrap();
    let mut output = Vec::new();
    assert_eq!(
        install_with_output(
            &serde_json::from_value(parsed.request.arguments.clone()).unwrap(),
            &startup.client,
            false,
            &mut output,
        ),
        ExitCode::SUCCESS
    );
    let script = String::from_utf8(output).unwrap();
    assert!(script.contains("#compdef archive-view"), "{script}");
    assert!(
        script.contains("_POLYLOGUE_COMPLETE_PREFIX=\"$PREFIX\" COMPLETE=\"zsh\""),
        "{script}"
    );
    assert!(script.contains("archive-view"), "{script}");
}

/// A package build prints the shell integration where there is no machine
/// identity (`/etc/machine-id`), so the preview loads only the client.
#[test]
fn an_install_preview_loads_no_deployment_and_drive_does() {
    let directory = tempfile::tempdir().unwrap();
    let startup = crate::config::Startup::for_test(
        crate::test_daemon::engine_config(directory.path().join("home")),
        &directory.path().join("archive"),
    );
    // What a package build runs where there is no machine identity.
    let previews = ["zsh", "bash", "fish"]
        .map(|shell| vec!["install", shell, "--dry-run", "--program", "archive-view"])
        .into_iter()
        .chain([vec!["--json", "install", "claude-code", "--dry-run"]]);
    for words in previews {
        let words: Vec<String> = words.into_iter().map(String::from).collect();
        let matches = crate::cli::command()
            .try_get_matches_from(std::iter::once("polylogue".to_owned()).chain(words.clone()))
            .unwrap();
        let exit = crate::cli::run_command(
            &words,
            &matches,
            startup.client.output,
            || Ok(startup.client.clone()),
            || panic!("{words:?} loaded the deployment"),
            || panic!("{words:?} is no hook"),
        );
        assert_eq!(exit, ExitCode::SUCCESS, "{words:?}");
    }
    let run = |words: &[&str]| {
        let words: Vec<String> = words.iter().map(|word| (*word).to_owned()).collect();
        let matches = crate::cli::command()
            .try_get_matches_from(std::iter::once("polylogue".to_owned()).chain(words.clone()))
            .unwrap();
        crate::cli::run_command(
            &words,
            &matches,
            startup.client.output,
            || panic!("{words:?} loaded only the client"),
            || Err(ExitCode::from(42)),
            || panic!("{words:?} is no hook"),
        )
    };
    assert_eq!(run(&["install", "drive", "--dry-run"]), ExitCode::from(42));
}

#[test]
fn a_local_command_decodes_its_arguments_before_it_loads_a_configuration() {
    let directory = tempfile::tempdir().unwrap();
    let startup = crate::config::Startup::for_test(
        crate::test_daemon::engine_config(directory.path().join("home")),
        &directory.path().join("archive"),
    );
    // The schema of `--request` is checked by the command's own decode.
    for command in ["install", "web", "daemon"] {
        let words = [command, "--request", r#"{"unknown":1}"#].map(str::to_owned);
        let matches = crate::cli::command()
            .try_get_matches_from(std::iter::once("polylogue".to_owned()).chain(words.clone()))
            .unwrap();
        let exit = crate::cli::run_command(
            &words,
            &matches,
            startup.client.output,
            || panic!("{command} loaded the client"),
            || panic!("{command} loaded the deployment"),
            || panic!("{command} is no hook"),
        );
        assert_eq!(exit, ExitCode::from(2), "{command}");
    }
}

#[test]
fn install_harness_writes_hooks() {
    let directory = tempfile::tempdir().unwrap();
    let startup = crate::config::Startup::for_test(
        crate::test_daemon::engine_config(directory.path().join("home")),
        &directory.path().join("archive"),
    );
    let settings = directory.path().join("settings.json");
    std::fs::write(&settings, "{\"theme\":\"dark\"}\n").unwrap();
    let (_, parsed) = crate::cli::parse(&[
        "polylogue",
        "install",
        "claude-code",
        "--settings",
        settings.to_str().unwrap(),
    ])
    .unwrap();
    let mut output = Vec::new();
    assert_eq!(
        install_with_output(
            &serde_json::from_value(parsed.request.arguments.clone()).unwrap(),
            &startup.client,
            true,
            &mut output,
        ),
        ExitCode::SUCCESS
    );
    let installed: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&settings).unwrap()).unwrap();
    assert_eq!(installed["theme"], "dark");
    assert_eq!(
        installed["hooks"]["SessionStart"][0]["hooks"][0],
        json!({"type": "command", "command": "polylogue internal hook SessionStart", "timeout": 10})
    );
    for event in [
        "SessionStart",
        "UserPromptSubmit",
        "PreToolUse",
        "PostToolUse",
        "Notification",
        "Stop",
        "SubagentStop",
        "PreCompact",
        "SessionEnd",
    ] {
        assert_eq!(
            installed["hooks"][event][0]["hooks"][0]["command"],
            format!("polylogue internal hook {event}"),
            "{event}"
        );
    }
    let report: serde_json::Value = serde_json::from_slice(&output).unwrap();
    let home = directory.path().join("home");
    assert_eq!(
        report,
        json!({"removed":false,"files":[
            settings,
            home.join(".claude.json"),
            home.join(".claude/skills/polylogue/SKILL.md"),
        ]})
    );
}

fn run_install(startup: &crate::config::Startup, words: &[&str]) -> (ExitCode, Vec<u8>) {
    let mut arguments = vec!["polylogue", "install"];
    arguments.extend_from_slice(words);
    let (_, parsed) = crate::cli::parse(&arguments).unwrap();
    let mut output = Vec::new();
    let exit = install_with_output(
        &serde_json::from_value(parsed.request.arguments.clone()).unwrap(),
        &startup.client,
        true,
        &mut output,
    );
    (exit, output)
}

/// Every file under `root` with its bytes, in path order.
fn tree(root: &std::path::Path) -> Vec<(std::path::PathBuf, Vec<u8>)> {
    let mut files = Vec::new();
    let mut pending = vec![root.to_owned()];
    while let Some(directory) = pending.pop() {
        let Ok(entries) = std::fs::read_dir(&directory) else {
            continue;
        };
        for entry in entries {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else {
                files.push((path.clone(), std::fs::read(&path).unwrap()));
            }
        }
    }
    files.sort();
    files
}

#[test]
fn previews_use_the_target_harness_version_without_an_installed_program() {
    let directory = tempfile::tempdir().unwrap();
    let home = directory.path().join("home");
    let startup = crate::config::Startup::for_test(
        crate::test_daemon::engine_config(home.clone()),
        &directory.path().join("archive"),
    );
    for (harness, before, since, event) in [
        ("codex", "0.178.0", "0.179.0", "Interrupt"),
        ("claude-code", "2.1.354", "2.1.355", "CwdChanged"),
    ] {
        for version in [before, since] {
            let (exit, output) = run_install(
                &startup,
                &[harness, "--harness-version", version, "--dry-run"],
            );
            assert_eq!(exit, ExitCode::SUCCESS);
            let preview: serde_json::Value = serde_json::from_slice(&output).unwrap();
            let settings: serde_json::Value =
                serde_json::from_str(preview["files"][0]["content"].as_str().unwrap()).unwrap();
            assert_eq!(settings["hooks"].get(event).is_some(), version == since);
            assert_eq!(
                settings["hooks"]["SessionStart"].as_array().unwrap().len(),
                1
            );
        }
    }
    assert!(tree(&home).is_empty());
}

#[test]
fn install_harness_dry_run_prints_every_file_and_writes_nothing() {
    let directory = tempfile::tempdir().unwrap();
    let home = directory.path().join("home");
    let startup = crate::config::Startup::for_test(
        crate::test_daemon::engine_config(home.clone()),
        &directory.path().join("archive"),
    );
    // A harness's own settings stay as written; Polylogue's parts join them.
    std::fs::create_dir_all(home.join(".codex")).unwrap();
    std::fs::write(home.join(".codex/config.toml"), "model = \"synthetic\"\n").unwrap();
    std::fs::write(home.join(".claude.json"), "{\"numStartups\": 3}\n").unwrap();
    let before = tree(&home);
    let skill = |content: &str| {
        content.starts_with("---\nname: polylogue\n") && content.ends_with(crate::explain::text())
    };
    for (harness, roles) in [
        ("claude-code", vec!["hooks", "MCP server", "skill"]),
        ("codex", vec!["hooks", "MCP server", "skill"]),
        ("gemini-cli", vec!["hooks and MCP server", "skill"]),
        ("hermes", vec!["hooks and MCP server to merge", "skill"]),
    ] {
        let (exit, output) = run_install(&startup, &[harness, "--dry-run"]);
        assert_eq!(
            exit,
            ExitCode::SUCCESS,
            "{}",
            String::from_utf8_lossy(&output)
        );
        let preview: serde_json::Value = serde_json::from_slice(&output).unwrap();
        let files = preview["files"].as_array().unwrap();
        assert_eq!(
            files
                .iter()
                .map(|file| file["role"].as_str().unwrap())
                .collect::<Vec<_>>(),
            roles,
            "{harness}"
        );
        assert_eq!(tree(&home), before, "{harness} wrote during a dry run");
        for file in files {
            let content = file["content"].as_str().unwrap();
            match file["role"].as_str().unwrap() {
                "skill" => assert!(skill(content), "{harness}: {content}"),
                "hooks and MCP server to merge" => {
                    assert!(
                        content.contains("polylogue internal hook pre_llm_call --harness hermes")
                    );
                    assert!(content.contains("mcp_servers:\n  polylogue:\n    command: \"polylogue\"\n    args: [\"mcp\"]\n"), "{content}");
                }
                "MCP server" if harness == "codex" => assert_eq!(
                    content,
                    "model = \"synthetic\"\n# polylogue\n[mcp_servers.polylogue]\ncommand = \"polylogue\"\nargs = [\"mcp\"]\n# /polylogue\n"
                ),
                "MCP server" => {
                    let value: serde_json::Value = serde_json::from_str(content).unwrap();
                    assert_eq!(value["numStartups"], 3);
                    assert_eq!(
                        value["mcpServers"]["polylogue"],
                        json!({"type": "stdio", "command": "polylogue", "args": ["mcp"]})
                    );
                }
                _ => {
                    let value: serde_json::Value = serde_json::from_str(content).unwrap();
                    assert!(
                        value["hooks"]["SessionStart"][0]["hooks"][0]["command"]
                            .as_str()
                            .unwrap()
                            .starts_with("polylogue internal hook SessionStart")
                    );
                    if harness == "gemini-cli" {
                        assert_eq!(
                            value["mcpServers"]["polylogue"],
                            json!({"command": "polylogue", "args": ["mcp"]})
                        );
                    }
                }
            }
        }
        // The text form names each file on its own line before its bytes.
        let (_, parsed) =
            crate::cli::parse(&["polylogue", "install", harness, "--dry-run"]).unwrap();
        let mut text = Vec::new();
        install_with_output(
            &serde_json::from_value(parsed.request.arguments.clone()).unwrap(),
            &startup.client,
            false,
            &mut text,
        );
        let text = String::from_utf8(text).unwrap();
        for file in files {
            let line = format!(
                "# {} ({})\n",
                file["path"].as_str().unwrap(),
                file["role"].as_str().unwrap()
            );
            assert!(
                text.contains(&format!("{line}{}", file["content"].as_str().unwrap())),
                "{text}"
            );
        }
    }
}

#[test]
fn a_separately_managed_codex_server_does_not_hide_the_hooks_preview() {
    let directory = tempfile::tempdir().unwrap();
    let home = directory.path().join("home");
    let startup = crate::config::Startup::for_test(
        crate::test_daemon::engine_config(home.clone()),
        &directory.path().join("archive"),
    );
    std::fs::create_dir_all(home.join(".codex")).unwrap();
    std::fs::write(
        home.join(".codex/config.toml"),
        "[mcp_servers.polylogue]\ncommand = \"managed\"\n",
    )
    .unwrap();
    let before = tree(&home);
    let (exit, output) = run_install(&startup, &["codex", "--dry-run"]);
    assert_ne!(exit, ExitCode::SUCCESS);
    let preview: serde_json::Value = serde_json::from_slice(&output).unwrap();
    let files = preview["files"].as_array().unwrap();
    let file = |role: &str| files.iter().find(|f| f["role"] == role).unwrap();
    let hooks: serde_json::Value =
        serde_json::from_str(file("hooks")["content"].as_str().unwrap()).unwrap();
    assert!(hooks["hooks"]["SessionStart"].is_array());
    assert!(
        file("MCP server")["error"]
            .as_str()
            .unwrap()
            .contains("outside Polylogue's block")
    );
    assert!(file("MCP server").get("content").is_none());
    assert!(file("skill")["content"].is_string());
    assert_eq!(tree(&home), before);
    assert_ne!(run_install(&startup, &["codex"]).0, ExitCode::SUCCESS);
    assert_eq!(tree(&home), before);
}

#[test]
fn install_harness_writes_what_its_dry_run_printed_once_and_removes_it_exactly() {
    let directory = tempfile::tempdir().unwrap();
    let home = directory.path().join("home");
    let startup = crate::config::Startup::for_test(
        crate::test_daemon::engine_config(home.clone()),
        &directory.path().join("archive"),
    );
    std::fs::create_dir_all(home.join(".codex")).unwrap();
    std::fs::write(home.join(".codex/config.toml"), "model = \"synthetic\"\n").unwrap();
    std::fs::write(home.join(".claude.json"), "{\"numStartups\": 3}\n").unwrap();
    let original = tree(&home);
    for harness in ["claude-code", "codex", "gemini-cli"] {
        let (_, output) = run_install(&startup, &[harness, "--dry-run"]);
        let preview: serde_json::Value = serde_json::from_slice(&output).unwrap();
        let (exit, output) = run_install(&startup, &[harness]);
        assert_eq!(
            exit,
            ExitCode::SUCCESS,
            "{}",
            String::from_utf8_lossy(&output)
        );
        for file in preview["files"].as_array().unwrap() {
            assert_eq!(
                std::fs::read_to_string(file["path"].as_str().unwrap()).unwrap(),
                file["content"].as_str().unwrap(),
                "{harness}"
            );
        }
        let installed = tree(&home);
        let (exit, output) = run_install(&startup, &[harness]);
        assert_eq!(exit, ExitCode::SUCCESS);
        assert_eq!(
            tree(&home),
            installed,
            "{harness}: a second install changed bytes"
        );
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&output).unwrap()["files"],
            json!([])
        );
    }
    for harness in ["claude-code", "codex", "gemini-cli"] {
        let (exit, output) = run_install(&startup, &[harness, "--remove"]);
        assert_eq!(
            exit,
            ExitCode::SUCCESS,
            "{}",
            String::from_utf8_lossy(&output)
        );
    }
    assert_eq!(tree(&home), original);
    // Hermes's configuration is the person's to merge; install refuses.
    let (exit, output) = run_install(&startup, &["hermes"]);
    assert_eq!(
        exit,
        ExitCode::from(2),
        "{}",
        String::from_utf8_lossy(&output)
    );
}

fn chrome_path(startup: &crate::config::Startup) -> std::path::PathBuf {
    host_manifest_dirs(&startup.config.paths.config)[0]
        .join(format!("{}.json", crate::browser::HOST_NAME))
}

fn chrome_install(startup: &crate::config::Startup, options: &[&str]) -> (ExitCode, Vec<u8>) {
    let program = std::env::current_exe().unwrap();
    let mut arguments = vec![
        "polylogue",
        "install",
        "chrome",
        "--program",
        program.to_str().unwrap(),
    ];
    arguments.extend_from_slice(options);
    let (_, parsed) = crate::cli::parse(&arguments).unwrap();
    let mut output = Vec::new();
    let exit = install_with_output(
        &serde_json::from_value(parsed.request.arguments.clone()).unwrap(),
        &startup.client,
        true,
        &mut output,
    );
    (exit, output)
}

#[test]
fn install_chrome_dry_run_changes_nothing() {
    let directory = tempfile::tempdir().unwrap();
    let startup = crate::config::Startup::for_test(
        crate::test_daemon::engine_config(directory.path().join("home")),
        &directory.path().join("archive"),
    );
    let (exit, output) = chrome_install(
        &startup,
        &[
            "--extension-id",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "--dry-run",
        ],
    );
    assert_eq!(exit, ExitCode::SUCCESS);
    // `chrome_install` asks for JSON: the preview carries the manifest.
    let preview: serde_json::Value = serde_json::from_slice(&output).unwrap();
    assert_eq!(preview["dry_run"], true);
    let manifest = preview["files"][0]["content"].as_str().unwrap();
    let manifest: serde_json::Value = serde_json::from_str(manifest).unwrap();
    assert_eq!(manifest["name"], crate::browser::HOST_NAME);
    assert_eq!(
        manifest["allowed_origins"],
        json!(["chrome-extension://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/"])
    );
    assert!(!startup.config.paths.config.exists());
}

#[test]
fn install_chrome_remove_restores_backup_bytes_and_permissions() {
    use std::os::unix::fs::PermissionsExt;
    let directory = tempfile::tempdir().unwrap();
    let startup = crate::config::Startup::for_test(
        crate::test_daemon::engine_config(directory.path().join("home")),
        &directory.path().join("archive"),
    );
    let path = chrome_path(&startup);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let original = [0xff, 0x00, b'\n', b'a'];
    std::fs::write(&path, original).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o640)).unwrap();
    for _ in 0..2 {
        let (exit, _) = chrome_install(
            &startup,
            &["--extension-id", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"],
        );
        assert_eq!(exit, ExitCode::SUCCESS);
        assert_eq!(
            std::fs::read(crate::installation::backup_path(&path)).unwrap(),
            original
        );
    }
    let installed = std::fs::read(&path).unwrap();
    let (exit, _) = chrome_install(&startup, &["--remove", "--dry-run"]);
    assert_eq!(exit, ExitCode::SUCCESS);
    assert_eq!(std::fs::read(&path).unwrap(), installed);
    let earlier_manifest = br#"{
  "name": "com.polylogue.browser_capture",
  "description": "Polylogue browser capture host",
  "path": "/test/bin/polylogue",
  "type": "stdio",
  "allowed_origins": [
    "chrome-extension://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/"
  ]
}"#;
    std::fs::write(&path, earlier_manifest).unwrap();
    for _ in 0..2 {
        let (exit, _) = chrome_install(&startup, &["--remove"]);
        assert_eq!(exit, ExitCode::SUCCESS);
        assert_eq!(std::fs::read(&path).unwrap(), original);
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o640
        );
    }
}

#[test]
fn install_chrome_remove_preserves_changed_manifest_and_backup() {
    let directory = tempfile::tempdir().unwrap();
    let startup = crate::config::Startup::for_test(
        crate::test_daemon::engine_config(directory.path().join("home")),
        &directory.path().join("archive"),
    );
    let path = chrome_path(&startup);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let original = b"original browser configuration";
    std::fs::write(&path, original).unwrap();
    assert_eq!(
        chrome_install(
            &startup,
            &["--extension-id", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"]
        )
        .0,
        ExitCode::SUCCESS
    );
    let changed = b"manually changed browser configuration";
    std::fs::write(&path, changed).unwrap();
    assert_eq!(chrome_install(&startup, &["--remove"]).0, ExitCode::from(4));
    assert_eq!(std::fs::read(&path).unwrap(), changed);
    assert_eq!(
        std::fs::read(crate::installation::backup_path(&path)).unwrap(),
        original
    );
}

#[test]
fn install_chrome_refuses_symlinked_manifest() {
    let directory = tempfile::tempdir().unwrap();
    let startup = crate::config::Startup::for_test(
        crate::test_daemon::engine_config(directory.path().join("home")),
        &directory.path().join("archive"),
    );
    let path = chrome_path(&startup);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let source = directory.path().join("managed.json");
    std::fs::write(&source, b"managed configuration").unwrap();
    std::os::unix::fs::symlink(&source, &path).unwrap();
    assert_eq!(
        chrome_install(
            &startup,
            &["--extension-id", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"]
        )
        .0,
        ExitCode::from(4)
    );
    assert_eq!(chrome_install(&startup, &["--remove"]).0, ExitCode::from(4));
    assert!(path.is_symlink());
    assert_eq!(std::fs::read(source).unwrap(), b"managed configuration");
    assert!(!crate::installation::backup_path(&path).exists());
}

#[test]
fn install_chrome_remove_takes_back_a_new_manifest() {
    let directory = tempfile::tempdir().unwrap();
    let startup = crate::config::Startup::for_test(
        crate::test_daemon::engine_config(directory.path().join("home")),
        &directory.path().join("archive"),
    );
    let path = chrome_path(&startup);
    assert_eq!(
        chrome_install(
            &startup,
            &["--extension-id", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"]
        )
        .0,
        ExitCode::SUCCESS
    );
    assert!(path.is_file());
    for _ in 0..2 {
        assert_eq!(chrome_install(&startup, &["--remove"]).0, ExitCode::SUCCESS);
        assert!(!path.exists());
    }
}

mod daemon_end;
mod drive;

mod instructions;
