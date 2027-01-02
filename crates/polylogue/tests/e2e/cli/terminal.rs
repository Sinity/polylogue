use super::*;
use rustix::pty::{OpenptFlags, grantpt, ioctl_tiocgptpeer, openpt, unlockpt};
use serde_json::json;
use std::fs::File;

const HOSTILE: &str = "\x1b]0;title\x07\x1b]2;title\x1b\\\x1b]52;c;YQ==\x07\x1b]8;;https://example.test\x1b\\link\x1b]8;;\x1b\\\x7f\x1b[2J\x1b\u{9b}2J\u{202e}";

fn terminal(env: &crate::Fixture, args: &[&str], no_color: bool) -> String {
    let mut command = env.command();
    command.args(args);
    on_terminal(command, no_color)
}

fn terminal_pair() -> (File, File) {
    let flags = OpenptFlags::RDWR | OpenptFlags::NOCTTY | OpenptFlags::CLOEXEC;
    let master = openpt(flags).unwrap();
    grantpt(&master).unwrap();
    unlockpt(&master).unwrap();
    let slave = File::from(ioctl_tiocgptpeer(&master, flags).unwrap());
    (File::from(master), slave)
}

pub(crate) fn on_terminal(mut command: Command, no_color: bool) -> String {
    let (mut master, slave) = terminal_pair();
    command.env_remove("NO_COLOR");
    if no_color {
        command.env("NO_COLOR", "");
    }
    let child = command
        .stdin(slave.try_clone().unwrap())
        .stdout(slave)
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(command);
    let reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        if let Err(error) = master.read_to_end(&mut bytes) {
            assert_eq!(error.raw_os_error(), Some(5));
        }
        bytes
    });
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success(), "{output:?}");
    let bytes = reader.join().unwrap();
    String::from_utf8(bytes).unwrap().replace("\r\n", "\n")
}

fn safe(text: &str) {
    assert!(
        !text
            .chars()
            .any(|c| (c.is_control() && c != '\n' && c != '\t') || c == '\u{202e}'),
        "{text:?}"
    );
}

#[test]
fn archived_controls_are_data_in_pipes_and_terminals() {
    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::under(dir.path());
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    use polylogue_model::bundle::{self, Record};
    let session = serde_json::from_value(json!({"id":"claude-code:hostile","kind":"main","title":{"text":HOSTILE,"source":"custom"}})).unwrap();
    let message: polylogue_model::Message = serde_json::from_value(json!({"id":"claude-code:hostile/1","session":"claude-code:hostile","role":"user","prompt_kind":"prose","blocks":[{"type":"text","text":HOSTILE}]})).unwrap();
    let manifest = bundle::Manifest {
        format: bundle::FORMAT.into(),
        version: bundle::VERSION,
        selection: bundle::BundleSelection::Query {
            query: polylogue_model::BlobHash([170; 32]),
        },
        execution: None,
        selector: "sessions".into(),
        ran_at: polylogue_model::Timestamp::from_unix_ms(1).unwrap(),
        read_position: polylogue_model::ReadPosition {
            index_instance: "synthetic".into(),
            index: 1,
            inputs: 1,
            authored: 1,
            queries: 1,
        },
        missing: Vec::new(),
        counts: bundle::Counts {
            sessions: 1,
            messages: 1,
            annotations: 1,
            ..Default::default()
        },
        flags: bundle::Flags {
            format: bundle::Format::Jsonl,
            with_blobs: false,
            read: Default::default(),
        },
        enabled_alternates: vec![],
        author: polylogue_model::Author::Operator,
        notes: vec![],
        incomplete: vec![],
        inventory: None,
        coverage: vec![],
    };
    let records = [
        Record::Manifest(Box::new(manifest)),
        Record::Annotation(Box::new(polylogue_model::annotation::AnnotationRecord {
            reference: "annotation:hostile-watch@hostile-watch".into(),
            annotation: polylogue_model::annotation::AnnotationFact {
                id: "hostile-watch".into(),
                root: "hostile-watch".into(),
                kind: polylogue_model::annotation::AnnotationKind::Signal,
                key: Some(HOSTILE.into()),
                value: Some(
                    json!({"name":HOSTILE,"query":"sessions where kind:*","fires":"on_new","deliver":"notice","interrupt":false}),
                ),
                author: polylogue_model::Author::Operator,
                via: polylogue_model::authorship::Channel::Import,
                machine: "synthetic-host".into(),
                created_at: None,
                valid_until: None,
                links: vec![],
            },
        })),
        Record::Session(bundle::SessionRecord {
            copy_sources: Vec::new(),
            reference: "session:claude-code:hostile".into(),
            commit: 1,
            session,
        }),
        Record::Message(Box::new(bundle::MessageRecord {
            reference: format!("message:{}", message.id),
            commit: 1,
            owner: message.session.clone(),
            order: 0,
            source_version: message.content_hash().unwrap(),
            block_count: 1,
            block_ordinals: vec![0],
            injections: vec![],
            bindings: vec![],
            copied_for: Vec::new(),
            message,
        })),
    ];
    let mut original = Vec::new();
    for record in records {
        record.validate().unwrap();
        serde_json::to_writer(&mut original, &record).unwrap();
        original.push(b'\n');
    }
    let source = dir.path().join("seed.jsonl");
    std::fs::write(&source, &original).unwrap();
    let imported = cli(&env, &["import", source.to_str().unwrap()]);
    assert!(imported.status.success(), "{imported:?}");
    wait_status(&env, |status| status["store"]["search_pending"] == 0);
    let status = wait_status(&env, |status| {
        status["notice_rules"]["rules"]
            .as_array()
            .is_some_and(|rules| rules.iter().any(|rule| rule["name"] == HOSTILE))
    });
    assert_eq!(status["notice_rules"]["rules"][0]["name"], HOSTILE);
    for args in [
        vec!["session:claude-code:hostile", "read"],
        vec![
            "session:claude-code:hostile",
            "read",
            "--format",
            "markdown",
        ],
        vec!["session:claude-code:hostile", "read", "--budget", "10"],
        vec!["sessions where kind:*"],
        vec!["\"title\""],
        vec!["status"],
        vec!["status", "--details"],
    ] {
        let output = cli(&env, &args);
        assert!(output.status.success(), "{output:?}");
        let text = std::str::from_utf8(&output.stdout).unwrap();
        assert!(!text.is_empty(), "{args:?} printed nothing");
        safe(text);
        if args == ["status", "--details"] {
            // The rule's name is in the view's RULES section, its controls
            // escaped (docs/operations.md#status).
            assert!(text.contains("\\x1b]0;title\\x07"), "{text:?}");
        }
        safe(&terminal(&env, &args, true));
    }
    let colored = terminal(&env, &["session:claude-code:hostile", "read"], false);
    assert!(colored.contains("\x1b[1m"), "{colored:?}");
    safe(&colored.replace("\x1b[1m", "").replace("\x1b[0m", ""));
    assert!(colored.contains("\\x1b]52;c;YQ==\\x07"));
    let matches = terminal(&env, &["\"title\""], false);
    assert!(matches.contains("\x1b[1mtitle\x1b[0m"), "{matches:?}");
    safe(&matches.replace("\x1b[1m", "").replace("\x1b[0m", ""));
    let text = terminal(
        &env,
        &[
            "--json",
            "session:claude-code:hostile",
            "read",
            "--format",
            "json",
        ],
        false,
    );
    safe(&text);
    let answer: command_surface::Answer<serde_json::Value> = serde_json::from_str(&text).unwrap();
    let page = read_page(answer.value().expect("typed line answer").clone());
    let mut items = Items::default();
    items.extend(&page.document.items);
    assert!(
        page.document.footer.next.is_none(),
        "short source must fit this root"
    );
    assert_eq!(read_text(&items.finish()), HOSTILE);
    assert_eq!(std::fs::read(&source).unwrap(), original);
    let error = cli(&env, &[HOSTILE, "read"]);
    assert!(!error.status.success());
    safe(std::str::from_utf8(&error.stderr).unwrap());
}

#[test]
fn terminal_home_offline_offers_daemon_help_and_keeps_the_failure() {
    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::under(dir.path());
    let (_master, slave) = terminal_pair();
    let output = env
        .command()
        .stdin(slave.try_clone().unwrap())
        .stdout(slave)
        .output()
        .unwrap();
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success() && error.contains("help daemon"),
        "{output:?}"
    );
    assert_eq!(output.status.code(), cli(&env, &["status"]).status.code());
}

#[test]
fn piped_status_keeps_the_whole_archive_path() {
    let dir = tempfile::tempdir().unwrap();
    let padding = "a".repeat(65usize.saturating_sub(dir.path().as_os_str().len()));
    let archive = dir.path().join(padding);
    let env = crate::Fixture::new(
        &archive,
        &dir.path().join("home"),
        &dir.path().join("config"),
    );
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    for args in [vec![], vec!["status"], vec!["status", "--details"]] {
        let output = cli(&env, &args);
        assert_eq!(output.status.code(), Some(0), "{output:?}");
        let text = String::from_utf8(output.stdout).unwrap();
        let line = text
            .lines()
            .find(|line| line.ends_with(archive.to_str().unwrap()))
            .unwrap_or_else(|| panic!("{text}"));
        if args.len() <= 1 {
            assert!(line.chars().count() <= 120, "{line}");
        } else {
            assert!(line.chars().count() > 100, "{line}");
        }
    }
}

#[test]
fn first_five_minutes_on_morrow() {
    let morrow = polylogue_testkit::Morrow::build(polylogue_testkit::MorrowSet::Main);
    let env = crate::Fixture::new(
        &morrow.root,
        &morrow.home,
        &morrow.dir.path().join("config"),
    );
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    let run = |args: &[&str]| terminal(&env, args, true);
    let home = run(&[]);
    safe(&home);
    assert!(
        home.contains("Recent conversations") && home.contains("status --details"),
        "{home}"
    );
    assert!(home.lines().count() <= 20, "{home}");
    assert!(!run(&["status"]).contains("Recent conversations"));
    assert!(json(&cli(&env, &["--json"])).get("headline").is_some());
    let pages = on_terminal(
        printed_command(
            &env,
            "polylogue --page-size 2 'sessions | group by origin | count' 2>&1 && echo PAGE && polylogue @next 2>&1 && echo PAGE && polylogue @prev 2>&1",
        ),
        true,
    );
    let parts: Vec<_> = pages.split("PAGE\n").collect();
    assert_eq!(parts.len(), 3, "{pages}");
    assert!(
        parts[0].contains("@next") && parts[1].contains("@prev"),
        "{pages}"
    );
    assert!(
        !pages.contains("--cursor") && !pages.contains("--why"),
        "{pages}"
    );
    for origin in ["chatgpt", "claude-code", "claude-ai", "codex"] {
        assert_ne!(
            parts[0].contains(origin),
            parts[1].contains(origin),
            "{pages}"
        );
        assert_eq!(
            parts[0].contains(origin),
            parts[2].contains(origin),
            "{pages}"
        );
    }
    let help = run(&["help"]);
    assert!(
        help.contains("read") && help.contains("brief") && help.contains("status"),
        "{help}"
    );
    // Keep the listing and the reference on the same terminal. Both examples
    // must fit on the printed row and work with the archive as supplied.
    let examples = help.lines().find_map(|s| s.strip_prefix("try ")).unwrap();
    let (list, read) = examples.trim().split_once(" · ").unwrap();
    assert!(read.starts_with("polylogue @1 "), "{examples}");
    let script = format!("{list} && {read}");
    let dialogue = on_terminal(printed_command(&env, &script), true);
    assert!(dialogue.contains("session:"), "{dialogue}");
    let status = run(&["help", "status"]);
    let mut vectors = false;
    for line in status
        .lines()
        .filter_map(|line| line.strip_prefix("  polylogue "))
    {
        let args = line.split_whitespace().collect::<Vec<_>>();
        // Verification writes a manifest and schedules background work.
        if args.contains(&"--verify") {
            continue;
        }
        let reply = run(&args);
        assert!(reply.contains("polylogue"), "{reply}");
        vectors |= args.contains(&"--vectors");
    }
    assert!(vectors, "{status}");
    let list = run(&["sessions where origin:codex"]);
    assert!(list.contains("Review parser"), "{list}");
    let topic = run(&["help", "pick"]);
    let examples: Vec<_> = topic
        .lines()
        .filter_map(|line| line.strip_prefix("  polylogue "))
        .collect();
    assert!(!examples.is_empty(), "{topic}");
    for line in examples {
        let args = line.split_whitespace().collect::<Vec<_>>();
        assert!(matches!(args.as_slice(), [_, "pick", "read"]), "{line}");
        let chosen = choose_output(&env, &args, b"\r", true, "Review parser");
        assert!(chosen.status.success(), "{chosen:?}");
        let review = plain_terminal(&chosen.stdout);
        assert!(review.contains("Review src/parse.rs"), "{review}");
    }
}

mod examples;

#[test]
fn help_and_explain_keep_the_same_short_reading_on_pipe_and_tty() {
    let morrow = polylogue_testkit::Morrow::build(polylogue_testkit::MorrowSet::Main);
    let env = crate::Fixture::new(
        &morrow.root,
        &morrow.home,
        &morrow.dir.path().join("config"),
    );
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    for args in [
        ["read", "--help"],
        ["help", "query"],
        ["chrono", "--explain"],
    ] {
        let text = terminal(&env, &args, true);
        let output = cli(&env, &args);
        assert!(output.status.success(), "{output:?}");
        assert_eq!(text, String::from_utf8(output.stdout).unwrap(), "{args:?}");
        assert!(text.lines().all(|line| line.len() <= 80), "{text}");
        if args[0] == "chrono" {
            assert!(
                text.contains("base order:") && !text.contains("default:    default"),
                "{text}"
            );
            assert!(
                text.contains("text relevance")
                    && text.contains("chrono")
                    && text.contains("--json"),
                "{text}"
            );
            assert!(text.len() < 1500 && !text.contains("SELECT "), "{text}");
        }
    }
    let detail = super::json(&cli(&env, &["--json", "chrono", "--explain"]));
    assert!(detail["reply"]["plan"]["explanation"]["program"]["statements"].is_object());
    let invalid = cli(&env, &["--json", "messages where invalid:x", "--explain"]);
    assert_eq!(invalid.status.code(), Some(2));
    assert_eq!(super::json(&invalid)["error"]["kind"], "unknown_field");
}
