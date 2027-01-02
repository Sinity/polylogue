//! `--corpus`: archives of external traces beside a personal archive that
//! holds sentinels. Every invocation starts and ends its own daemon.

use crate::Fixture;
use crate::cli::{listing, start_daemon};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{Duration, Instant};

const SESSION: &str = "7f3a2c10-0009-4000-8000-000000000009";
const WAIT: Duration = Duration::from_secs(60);

struct Lab {
    env: Fixture,
    root: tempfile::TempDir,
}

impl Lab {
    /// A personal home with one session, deployment secrets in the
    /// environment, and no corpus yet.
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        let lab = Self {
            env: Fixture::under(root.path()),
            root,
        };
        let project = lab.path("home/.claude/projects/-p");
        std::fs::create_dir_all(&project).unwrap();
        std::fs::write(
            project.join(format!("{SESSION}.jsonl")),
            line("u1", SESSION, "personal-sentinel"),
        )
        .unwrap();
        lab
    }

    fn path(&self, below: &str) -> PathBuf {
        self.root.path().join(below)
    }

    fn command(&self) -> Command {
        let mut command = self.env.native_command();
        command
            .env("VOYAGE_API_KEY", "personal-secret")
            .env("POLYLOGUE_LISTEN", "127.0.0.1:1")
            .env("DBUS_SESSION_BUS_ADDRESS", "unix:path=/nonexistent/bus");
        command
    }

    fn run(&self, args: &[&str]) -> Output {
        self.command().args(args).output().unwrap()
    }

    /// Runs a printed command line as a person's shell would.
    fn shell(&self, line: &str, bin: &Path) -> Output {
        self.shell_command(line, bin).output().unwrap()
    }
    fn shell_command(&self, line: &str, bin: &Path) -> Command {
        let native = self.command();
        let mut shell = Command::new("/bin/sh");
        shell
            .env_clear()
            .envs(
                native
                    .get_envs()
                    .filter_map(|(name, value)| Some((name, value?))),
            )
            .args(["-c", line]);
        shell.current_dir(self.root.path()).env("PATH", bin);
        shell
    }

    fn corpus(&self, name: &str, args: &[&str]) -> Output {
        let mut all = vec!["--corpus", name, "--json"];
        all.extend(args);
        self.run(&all)
    }

    fn create(&self, name: &str) -> PathBuf {
        let made = success(&self.run(&["corpus", "create", name, "--json"]));
        assert_eq!(made["created"], true);
        PathBuf::from(made["path"].as_str().unwrap())
    }

    /// The rows of `query` once the corpus has caught up.
    fn rows(&self, name: &str, query: &str) -> Vec<Value> {
        let until = Instant::now() + WAIT;
        loop {
            let out = self.corpus(name, &[query]);
            let answer = answer(&out);
            match answer["outcome"].as_str() {
                Some("ok" | "empty") => {
                    return listing(answer["value"].clone())["rows"]
                        .as_array()
                        .unwrap()
                        .clone();
                }
                Some("degraded") if Instant::now() < until => {}
                _ => panic!("{out:?}"),
            }
        }
    }

    fn refusal(&self, args: &[&str], code: &str) -> String {
        let out = self.run(args);
        assert!(!out.status.success(), "{args:?}: {out:?}");
        let answer = answer(&out);
        assert_eq!(answer["error"]["code"], code, "{args:?}: {answer}");
        answer["error"]["message"].as_str().unwrap().to_owned()
    }
}

fn answer(out: &Output) -> Value {
    serde_json::from_slice(&out.stdout).unwrap_or_else(|error| panic!("{error}: {out:?}"))
}

fn success(out: &Output) -> Value {
    assert!(out.status.success(), "{out:?}");
    answer(out)
}

fn line(uuid: &str, session: &str, text: &str) -> String {
    let record = json!({
        "type": "user", "uuid": uuid, "sessionId": session,
        "timestamp": "2026-03-01T10:00:00Z",
        "message": {"role": "user", "content": text}
    });
    format!("{record}\n")
}

/// Waits until the daemon of the corpus at `directory` is gone.
fn unused(directory: &Path) {
    let archive = polylogue_store::paths::HomePaths::of(&directory.join("archive"));
    let until = Instant::now() + WAIT;
    while archive.lock_held() {
        assert!(Instant::now() < until, "a daemon outlived its clients");
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Every file below `directory` with its bytes.
fn contents(directory: &Path) -> std::collections::BTreeMap<PathBuf, Vec<u8>> {
    let mut found = std::collections::BTreeMap::new();
    for entry in std::fs::read_dir(directory).into_iter().flatten() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            found.extend(contents(&path));
        } else {
            found.insert(path.clone(), std::fs::read(&path).unwrap());
        }
    }
    found
}

#[test]
fn a_corpus_and_the_personal_archive_hold_the_same_session_id_apart() {
    let lab = Lab::new();
    let personal = start_daemon(&lab.env);
    let directory = lab.create("morrow");
    let export = lab.path("dataset/.claude/projects/-p");
    std::fs::create_dir_all(&export).unwrap();
    std::fs::write(
        export.join(format!("{SESSION}.jsonl")),
        line("u1", SESSION, "dataset-sentinel"),
    )
    .unwrap();
    let dataset = lab.path("dataset");
    let imported = lab.corpus("morrow", &["import", dataset.to_str().unwrap()]);
    success(&imported);

    let found = |rows: Vec<Value>| rows.len();
    assert_eq!(found(lab.rows("morrow", "sessions")), 1);
    assert_eq!(
        found(lab.rows("morrow", "messages where \"dataset-sentinel\"")),
        1
    );
    // Queries are logged in the corpus, so the personal text is not typed here.
    assert_eq!(found(lab.rows("morrow", "messages")), 1);
    // The personal daemon ran all the while and saw nothing of it.
    let own = |query| crate::cli::query_rows(&lab.env, &["--json", query])["count"].clone();
    assert_eq!(own("messages where \"personal-sentinel\""), 1);
    assert_eq!(own("messages where \"dataset-sentinel\""), 0);
    drop(personal);

    // The archive opens again without either the files or a daemon.
    unused(&directory);
    std::fs::remove_dir_all(&dataset).unwrap();
    // The daemon left nothing undone, so the first answer is complete.
    let searched = lab.corpus("morrow", &["messages where \"dataset-sentinel\""]);
    assert_eq!(success(&searched)["outcome"], "ok");
    let text = lab.run(&[
        "--corpus",
        "morrow",
        &format!("session:claude-code:{SESSION}"),
        "read",
    ]);
    assert!(
        String::from_utf8_lossy(&text.stdout).contains("dataset-sentinel"),
        "{text:?}"
    );
    unused(&directory);
    // Nothing the caller's environment held was written into the corpus.
    for (path, bytes) in contents(&directory) {
        let text = String::from_utf8_lossy(&bytes);
        assert!(!text.contains("personal-secret"), "{}", path.display());
        assert!(!text.contains("personal-sentinel"), "{}", path.display());
    }
}

#[test]
fn a_corpus_that_cannot_be_used_opens_no_archive() {
    let lab = Lab::new();
    let known = lab.create("known");
    let before = contents(lab.root.path());

    lab.refusal(&["--corpus", "CHOOSE", "--json", "sessions"], "bad_value");
    let missing = lab.refusal(&["--corpus", "knwon", "--json", "sessions"], "not_found");
    assert!(
        missing.contains("there are known") && missing.contains("corpus create knwon"),
        "{missing}"
    );
    for name in ["", "..", "../known", "Known", "a b"] {
        let out = lab.run(&["--corpus", name, "--json", "sessions"]);
        let code = answer(&out)["error"]["code"].clone();
        assert!(
            code == "bad_value" || code == "not_found",
            "{name}: {out:?}"
        );
    }
    for option in ["--archive", "--config", "--state-home"] {
        lab.refusal(
            &[
                "--corpus",
                "known",
                option,
                "/nonexistent",
                "--json",
                "sessions",
            ],
            "bad_request",
        );
    }
    let personal = lab.path("home");
    lab.refusal(
        &["--corpus", personal.to_str().unwrap(), "--json", "sessions"],
        "invalid",
    );
    assert_eq!(contents(lab.root.path()), before);

    // A part that leads out of the corpus, a foreign layout and a broken marker.
    let archive = known.join("archive");
    std::fs::remove_dir(&archive).unwrap();
    std::os::unix::fs::symlink(lab.path("home"), &archive).unwrap();
    lab.refusal(&["--corpus", "known", "--json", "sessions"], "invalid");
    std::fs::remove_file(&archive).unwrap();
    std::fs::create_dir(&archive).unwrap();
    for marker in ["", "{\"layout\": 2}", "[]"] {
        std::fs::write(known.join("corpus.json"), marker).unwrap();
        lab.refusal(&["--corpus", "known", "--json", "sessions"], "invalid");
    }
    let listed = success(&lab.run(&["corpus", "list", "--json"]));
    assert!(listed[0]["problem"].is_string(), "{listed}");
    assert!(!lab.env.archive().exists());
}

#[test]
fn an_import_reads_only_the_files_it_is_given_and_repeats_without_change() {
    let lab = Lab::new();
    let directory = lab.create("morrow");
    let dataset = lab.path("dataset");
    std::fs::create_dir_all(&dataset).unwrap();
    std::fs::write(dataset.join("good.jsonl"), line("u1", "good", "kept")).unwrap();
    std::fs::write(
        dataset.join("torn.jsonl"),
        format!(
            "{}{{\"type\": \"us\n",
            line("u2", "torn", "before the damage")
        ),
    )
    .unwrap();
    let outside = lab.path("outside.jsonl");
    std::fs::write(&outside, line("u3", "outside", "outside-sentinel")).unwrap();
    std::os::unix::fs::symlink(&outside, dataset.join("link.jsonl")).unwrap();
    std::os::unix::fs::symlink(lab.path("home"), dataset.join("home")).unwrap();
    let ran = lab.path("ran");
    let script = dataset.join("setup.sh");
    std::fs::write(&script, format!("#!/bin/sh\ntouch {}\n", ran.display())).unwrap();
    std::fs::set_permissions(&script, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();

    let import = || {
        lab.corpus(
            "morrow",
            &[
                "import",
                dataset.to_str().unwrap(),
                "--origin",
                "claude-code",
            ],
        )
    };
    let first = import();
    assert!(
        String::from_utf8_lossy(&first.stdout).contains("symbolic link"),
        "{first:?}"
    );
    let ids = || {
        let mut ids: Vec<String> = lab
            .rows("morrow", "sessions")
            .iter()
            .map(|row| row["id"].as_str().unwrap().to_owned())
            .collect();
        ids.sort();
        ids
    };
    let sessions = ids();
    assert!(
        sessions.contains(&"claude-code:good".into()),
        "{sessions:?}"
    );
    assert!(
        sessions.contains(&"claude-code:torn".into()),
        "{sessions:?}"
    );
    assert!(!sessions.contains(&"claude-code:outside".into()));
    assert!(!sessions.contains(&format!("claude-code:{SESSION}")));
    import();
    assert_eq!(ids(), sessions);
    assert!(!ran.exists());
    unused(&directory);
}

#[test]
fn a_printed_command_names_the_corpus_it_came_from() {
    let lab = Lab::new();
    lab.create("morrow");
    let export = lab.path("export.jsonl");
    let lines: String = (0..40)
        .map(|n| line(&format!("u{n}"), SESSION, &"word ".repeat(200)))
        .collect();
    std::fs::write(&export, lines).unwrap();
    success(&lab.corpus(
        "morrow",
        &[
            "import",
            export.to_str().unwrap(),
            "--origin",
            "claude-code",
        ],
    ));
    let session = format!("session:claude-code:{SESSION}");
    let read = lab.run(&["--corpus", "morrow", &session, "read", "--budget", "500"]);
    let text = String::from_utf8_lossy(&read.stderr).into_owned();
    let next = text
        .lines()
        .find_map(|line| line.strip_prefix("continue: "))
        .unwrap_or_else(|| panic!("{read:?}"));
    assert!(next.contains("polylogue --corpus morrow "), "{next}");
    let bin = Path::new(crate::BIN).parent().unwrap();
    let continued = lab.shell(next, bin);
    assert!(continued.status.success(), "{continued:?}");
    assert!(!continued.stdout.is_empty());
    let tagged = lab.run(&["--corpus", "morrow", &session, "tag", "demo-binding"]);
    let text = String::from_utf8_lossy(&tagged.stderr);
    let undo = text
        .lines()
        .find_map(|line| line.strip_prefix("undo: "))
        .unwrap_or_else(|| panic!("{tagged:?}"));
    assert!(undo.starts_with("polylogue --corpus morrow "), "{undo}");
    assert_eq!(
        lab.rows("morrow", "sessions where tag:demo-binding").len(),
        1
    );
    let withdrawn = lab.shell(undo, bin);
    assert!(withdrawn.status.success(), "{withdrawn:?}");
    assert!(
        lab.rows("morrow", "sessions where tag:demo-binding")
            .is_empty()
    );
    let brief = lab.run(&["--corpus", "morrow", &session, "brief"]);
    let text = String::from_utf8_lossy(&brief.stdout).into_owned();
    let pull = text
        .split('`')
        .find(|s| s.starts_with("polylogue --corpus morrow claude-code:") && s.ends_with(" read"))
        .unwrap_or_else(|| panic!("{text}"));
    assert!(lab.shell(pull, bin).status.success());
    let pages = crate::cli::terminal::on_terminal(lab.shell_command(
    "polylogue --corpus morrow --page-size 2 messages 2>&1 && ! polylogue @next 2>&1 && polylogue --corpus morrow @next 2>&1 && polylogue --corpus morrow @prev 2>&1", bin),true);
    assert!(
        pages.contains("--corpus morrow @next")
            && pages.contains("--corpus morrow @prev")
            && pages.contains("no list")
            && !pages.contains("--cursor"),
        "{pages}"
    );
}

#[test]
fn an_import_cut_short_is_finished_by_the_next_one() {
    let lab = Lab::new();
    let directory = lab.create("morrow");
    let dataset = lab.path("dataset/.claude/projects/-p");
    std::fs::create_dir_all(&dataset).unwrap();
    for number in 0..150 {
        let session = format!("s{number}");
        std::fs::write(
            dataset.join(format!("{session}.jsonl")),
            line("u", &session, &"word ".repeat(2000)),
        )
        .unwrap();
    }
    let dataset = lab.path("dataset");
    let mut cut = lab
        .command()
        .args(["--corpus", "morrow", "import", dataset.to_str().unwrap()])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let archive = polylogue_store::paths::HomePaths::of(&directory.join("archive"));
    while !archive.lock_held() && cut.try_wait().unwrap().is_none() {
        std::thread::sleep(Duration::from_millis(5));
    }
    cut.kill().unwrap();
    cut.wait().unwrap();
    unused(&directory);
    success(&lab.corpus("morrow", &["import", dataset.to_str().unwrap()]));
    let counted = lab.rows("morrow", "sessions | count");
    assert_eq!(counted.len(), 1);
    assert!(counted[0].to_string().contains("150"), "{counted:?}");
}

#[test]
fn clients_of_two_corpora_at_once_share_one_daemon_each() {
    let lab = Lab::new();
    let directories = ["first", "second"].map(|name| lab.create(name));
    std::thread::scope(|scope| {
        for name in ["first", "second", "first", "second", "first", "second"] {
            let lab = &lab;
            scope.spawn(move || assert!(lab.rows(name, "sessions").is_empty()));
        }
    });
    for directory in &directories {
        unused(directory);
    }
}

#[test]
fn a_corpus_reaches_no_agent_browser_account_or_paid_service() {
    let lab = Lab::new();
    let directory = lab.create("morrow");
    let export = lab.path("export.jsonl");
    std::fs::write(&export, line("u1", SESSION, "hello")).unwrap();
    success(&lab.corpus(
        "morrow",
        &[
            "import",
            export.to_str().unwrap(),
            "--origin",
            "claude-code",
        ],
    ));
    let session = format!("session:claude-code:{SESSION}");
    for args in [
        &[session.as_str(), "send", "wake up"][..],
        &["embed", "--yes"],
        &["import", "chatgpt"],
        &["install", "zsh", "--dry-run"],
        &["demo", "/nonexistent/tour"],
        &["corpus", "list"],
    ] {
        let mut all = vec!["--corpus", "morrow", "--json"];
        all.extend(args);
        let out = lab.run(&all);
        let answer = answer(&out);
        let code = answer["error"]["code"].clone();
        assert!(
            code == "refused" || (args[0] == "corpus" && code == "bad_request"),
            "{args:?}: {out:?}"
        );
    }
    // Notes stay possible: they are the corpus's own.
    success(&lab.corpus("morrow", &[&session, "note", "read once"]));
    unused(&directory);
}

#[test]
fn creating_a_corpus_again_changes_nothing_and_keeps_its_dataset() {
    let lab = Lab::new();
    let create = |args: &[&str]| {
        let mut all = vec!["corpus", "create"];
        all.extend(args);
        all.push("--json");
        lab.run(&all)
    };
    let first = success(&create(&["public", "--dataset", "trace-commons"]));
    assert_eq!(first["created"], true);
    let again = success(&create(&["public", "--dataset", "trace-commons"]));
    assert_eq!(
        (again["created"].clone(), &again["path"]),
        (json!(false), &first["path"])
    );
    let other = answer(&create(&["public", "--dataset", "tracelab"]));
    assert_eq!(other["error"]["code"], "conflict");
    let unknown = answer(&create(&["public", "--dataset", "nothing"]));
    assert_eq!(unknown["error"]["code"], "not_found");
    let listed = success(&lab.run(&["corpus", "list", "--json"]));
    assert_eq!(listed[0]["dataset"]["license"], "CC-BY-4.0");

    // A path of its own works as a name does, and is not in the list.
    let apart = lab.path("apart");
    let made = success(&create(&[apart.to_str().unwrap()]));
    assert_eq!(made["created"], true);
    assert!(lab.rows(apart.to_str().unwrap(), "sessions").is_empty());
    let listed = success(&lab.run(&["corpus", "list", "--json"]));
    assert_eq!(listed.as_array().unwrap().len(), 1);
}

#[test]
fn a_renamed_export_reopens_with_one_metadata_owner() {
    let lab = Lab::new();
    let dir = lab.create("renamed");
    let file = lab.path("supplied label.jsonl");
    let title =
        serde_json::json!({"type":"ai-title", "sessionId":SESSION, "aiTitle":"Parser lesson"});
    let snapshot =
        serde_json::json!({"type":"file-history-snapshot","messageId":"u1","snapshot":{}});
    std::fs::write(
        &file,
        format!("{snapshot}\n{title}\n{}", line("u1", SESSION, "hello")),
    )
    .unwrap();
    for _ in 0..2 {
        success(&lab.corpus(
            "renamed",
            &["import", file.to_str().unwrap(), "--origin", "claude-code"],
        ));
        unused(&dir);
        let sessions = lab.rows("renamed", "sessions where kind:*");
        assert_eq!(sessions.len(), 1, "{sessions:?}");
        assert!(sessions[0].to_string().contains(SESSION), "{sessions:?}");
        assert_eq!(lab.rows("renamed", "messages").len(), 1);
    }
}

#[test]
fn a_printed_command_keeps_an_explicit_archive_with_spaces() {
    let mut lab = Lab::new();
    let archive = lab.path("reader's archive");
    lab.env = Fixture::new(&archive, &lab.path("home"), &lab.path("config"));
    let lines: String = (0..40)
        .map(|n| line(&format!("u{n}"), SESSION, &"fixture ".repeat(200)))
        .collect();
    std::fs::write(
        lab.path(&format!("home/.claude/projects/-p/{SESSION}.jsonl")),
        lines,
    )
    .unwrap();
    let daemon = start_daemon(&lab.env);
    let read = lab.run(&[
        "--archive",
        archive.to_str().unwrap(),
        &format!("session:claude-code:{SESSION}"),
        "read",
        "--budget",
        "500",
    ]);
    let text = String::from_utf8_lossy(&read.stderr);
    let next = text
        .lines()
        .find_map(|s| s.strip_prefix("continue: "))
        .unwrap_or_else(|| panic!("{read:?}"));
    assert!(next.contains("polylogue --archive "), "{next}");
    let out = lab.shell(next, Path::new(crate::BIN).parent().unwrap());
    assert!(
        out.status.success() && String::from_utf8_lossy(&out.stdout).contains("fixture"),
        "{out:?}"
    );
    let brief = lab.run(&[
        "--archive",
        archive.to_str().unwrap(),
        &format!("session:claude-code:{SESSION}"),
        "brief",
    ]);
    let text = String::from_utf8_lossy(&brief.stdout);
    assert!(!text.contains("reader's archive"), "{text}");
    let pull = text
        .split('`')
        .find(|s| s.starts_with("polylogue --corpus CHOOSE claude-code:") && s.ends_with(" read"))
        .unwrap_or_else(|| panic!("{text}"));
    let bound = pull.replace(
        "--corpus CHOOSE",
        &format!(
            "--archive {}",
            polylogue_render::shell_quote(archive.to_str().unwrap())
        ),
    );
    assert!(
        lab.shell(&bound, Path::new(crate::BIN).parent().unwrap())
            .status
            .success()
    );
    let tag = || {
        success(
            &lab.command()
                .current_dir(lab.path(""))
                .args([
                    "--archive",
                    "./reader's archive",
                    "--json",
                    "--request-id",
                    "undo-here",
                    &format!("session:claude-code:{SESSION}"),
                    "tag",
                    "demo-binding",
                ])
                .output()
                .unwrap(),
        )
    };
    let tagged = tag();
    let undo = &tagged["value"]["reply"]["steps"][0]["outcome"]["undo"][0];
    assert_eq!(
        undo,
        &tag()["value"]["reply"]["steps"][0]["outcome"]["undo"][0]
    );
    let undo = undo.as_str().unwrap_or_else(|| panic!("{tagged}"));
    assert!(
        undo.starts_with("polylogue --archive ") && undo.contains("undo-here"),
        "{undo}"
    );
    let tagged_count = || {
        let out = lab.run(&[
            "--archive",
            archive.to_str().unwrap(),
            "--json",
            "sessions where tag:demo-binding",
        ]);
        let answer = answer(&out);
        assert!(
            matches!(answer["outcome"].as_str(), Some("ok" | "empty")),
            "{out:?}"
        );
        listing(answer["value"].clone())["rows"]
            .as_array()
            .unwrap()
            .len()
    };
    assert_eq!(tagged_count(), 1);
    let withdrawn = lab.shell(undo, Path::new(crate::BIN).parent().unwrap());
    assert!(withdrawn.status.success(), "{withdrawn:?}");
    assert_eq!(tagged_count(), 0);
    drop(daemon);
    assert!(!lab.path("archive").exists());
}
