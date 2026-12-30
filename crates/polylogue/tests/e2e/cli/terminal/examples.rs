//! Exercise the shell lines in the terminal reference through the actual binary.
//! The line tests check verb effects with the required caller and working directory.
use super::*;
use polylogue_testkit::{Morrow, MorrowSet};
use std::fs;

fn run(env: &crate::Fixture, line: &str) -> String {
    let output = printed_cli(env, line);
    assert!(output.status.success(), "{line}: {output:?}");
    String::from_utf8(output.stdout).unwrap()
}

// The spelling of a verb alone cannot distinguish the two uses of `set`.
#[derive(Clone, Copy, PartialEq)]
enum Topic<'a> {
    Step(&'a str),
    Command(&'a str),
}

fn examples(manual: &str) -> Vec<(Topic<'_>, &str)> {
    let mut topic = None;
    let mut examples = Vec::new();
    for row in manual.lines() {
        if let Some(name) = row.strip_prefix("polylogue ") {
            topic = Some(Topic::Command(name));
        } else if let Some(signature) = row.strip_prefix("- step `") {
            topic = Some(Topic::Step(signature.split_once('(').unwrap().0));
        } else if row == "pick()" {
            topic = Some(Topic::Step("pick"));
        } else if let Some(line) = row
            .strip_prefix("  ")
            .filter(|s| s.starts_with("polylogue "))
        {
            examples.push((topic.expect("example outside its help topic"), line));
        }
    }
    examples
}

fn step(env: &crate::Fixture, verb: &str, line: &str) {
    // The operator's picker is exercised interactively in first_five_minutes_on_morrow.
    if verb == "pick" {
        return;
    }
    let probe = line.replacen("polylogue ", "polylogue --explain --json ", 1);
    let explained = if line.starts_with("polylogue self ") {
        live_acts::printed_cli(env, &probe)
    } else {
        printed_cli(env, &probe)
    };
    assert!(explained.status.success(), "{line}: {explained:?}");
    let answer = json(&explained);
    assert_eq!(answer["kind"], "explained", "{line}: {answer}");
    let steps = answer["reply"]["steps"].as_array().unwrap();
    assert!(steps.iter().any(|s| s["verb"] == verb), "{line}: {answer}");
    if steps.iter().all(|s| s["access"] == "read") {
        let reply = run(env, line);
        assert!(!reply.is_empty(), "{line}");
        if verb == "sheet" {
            assert!(reply.contains("msg_01a20000u17"), "{reply}");
        }
    }
}

#[test]
fn printed_examples_use_the_real_cli_on_morrow() {
    use Topic::{Command, Step};
    let morrow = Morrow::build(MorrowSet::Main);
    let root = morrow.dir.path();
    let env = crate::Fixture::new(&morrow.root, &morrow.home, &root.join("config"));
    let manual = terminal(&env, &["help", "--all"], true);
    let lines = examples(&manual);
    let only = |topic| {
        let mut found = lines.iter().filter(|(t, _)| *t == topic);
        let line = found.next().expect("missing command example").1;
        assert!(
            found.next().is_none(),
            "{line} has more examples to exercise"
        );
        line
    };
    run(&env, only(Command("hold-writes")));
    assert_eq!(only(Command("daemon")), "polylogue daemon");
    let daemon = start_daemon(&env);
    let accept = only(Command("accept-writes"))
        .strip_prefix("polylogue ")
        .unwrap();
    let accepted = env.operator_output(&accept.split_whitespace().collect::<Vec<_>>());
    assert!(accepted.status.success(), "{accepted:?}");
    // The reference groups reads before writes. Use the printed field definitions
    // before asking for the sheet, as the tutorial directs.
    for &(topic, line) in &lines {
        if topic == Step("field") {
            run(&env, line);
        }
    }
    let export = polylogue_testkit::morrow_dir().join("chatgpt/export/conversations.json");
    let bytes = fs::read(&export).unwrap();
    // These must already work on Morrow, before importing any extra files.
    let digest = polylogue_model::BlobHash::of(&bytes).to_string();
    let report = run(&env, only(Command("dev import-status")));
    let status: serde_json::Value = serde_json::from_str(&report).unwrap();
    assert!(report.contains(&digest), "{report}");
    assert_eq!(status["inputs"][0]["stored"]["readable"], true, "{report}");
    run(&env, only(Command("dev input")));
    assert!(fs::read(root.join("original.json")).unwrap() == bytes);
    for &(topic, line) in &lines {
        let name = match topic {
            Command(name) => name,
            Step(verb) => {
                step(&env, verb, line);
                continue;
            }
        };
        // Substitute only the example user's directories. The demo supplies
        // an independent stopped archive.
        let local = line
            .replace("/home/op/restored", "morrow-demo/archive")
            .replace("/home/op/ordinary", "morrow-demo/archive")
            .replace("/home/op/", "./")
            .replace("/home/op", "home");
        match name {
            "help" | "corpus create" | "corpus list" | "corpus datasets" | "dev sql"
            | "dev feed" | "dev schema unread" | "set" | "dev recompute" | "dev reparse"
            | "rebuild-index" => {
                let reply = run(&env, line);
                assert!(!reply.is_empty(), "{line}");
                if name == "dev sql" {
                    assert!(reply.contains("codex:01a20000-0005"), "{reply}");
                }
            }
            "install" => {
                assert!(line.ends_with(" --dry-run"));
                assert!(!run(&env, line).is_empty());
            }
            "embed" => {
                assert!(!line.contains("--yes"));
                let output = printed_cli(&env, line);
                assert!(
                    String::from_utf8_lossy(&output.stderr).contains("embeddings_off"),
                    "{line}: {output:?}"
                );
            }
            "status" if line.contains("--verify") => {
                run(&env, &local);
                assert!(root.join("archive.tsv").metadata().unwrap().len() > 0);
            }
            "dev schema infer" => {
                let reply = run(&env, line);
                assert!(reply.contains("codex"), "{reply}");
                for path in ["before.json", "after.json"] {
                    fs::write(root.join(path), &reply).unwrap();
                }
            }
            "dev schema diff" => {
                let diff: serde_json::Value = serde_json::from_str(&run(&env, &local)).unwrap();
                assert_eq!(diff["comparable"], true, "{diff}");
            }
            "dev discover" => assert!(run(&env, &local).contains("01a20000-0005")),
            "dev pack" | "demo" => {
                run(&env, &local);
            }
            "assistant-event" => {
                let receipt = run(
                    &env,
                    &format!("{line} <<'FRAME'\n{}\nFRAME", assistant::REQUEST),
                );
                assert!(receipt.contains("session:shell-assistant:"), "{receipt}");
            }
            "import"
                if line.starts_with("polylogue import /home/op/")
                    && line.ends_with(" --origin chatgpt") =>
            {
                fs::create_dir(root.join("morrow")).unwrap();
                fs::copy(&export, root.join("morrow/export.json")).unwrap();
                run(&env, &local);
            }
            "dev input" | "dev import-status" => (),
            // Stopped-state commands run separately. Status and picker have
            // interactive checks. Browser, launch and online import must stay
            // offline. Dedicated protocol tests drive MCP.
            "status" | "mcp" | "daemon" | "web" | "start" | "import" | "dev verify"
            | "dev pack-stopped" | "hold-writes" | "accept-writes" => (),
            _ => panic!("choose a safe way to run {line}"),
        }
    }
    for file in ["archive.pack", "unique.pack", "later.pack"] {
        assert!(root.join(file).metadata().unwrap().len() > 0, "{file}");
    }
    drop(daemon);
    for name in ["dev verify", "dev pack-stopped"] {
        let line = only(Command(name))
            .replace("/home/op/restored", "archive")
            .replace("/home/op/ordinary", "morrow-demo/archive")
            .replace("unique.pack", "stopped.pack");
        run(&env, &line);
    }
    for file in ["revisions.tsv", "stopped.pack"] {
        assert!(root.join(file).metadata().unwrap().len() > 0, "{file}");
    }
}
