use super::*;

fn arguments(words: &[&str]) -> Vec<OsString> {
    words.iter().map(OsString::from).collect()
}

fn scanned(words: &[&str]) -> Invocation {
    scan(&arguments(words), &EnvSnapshot::from_values([]))
}

#[test]
fn hook_detected_after_valued_globals() {
    let invocation = scanned(&[
        "polylogue",
        "--archive",
        "/synthetic/archive",
        "--deadline",
        "100",
        "--request-id=r1",
        "--json",
        "internal",
        "hook",
        "--harness",
        "claude-code",
        "Stop",
    ]);
    assert!(
        matches!(invocation.shape, Shape::Hook),
        "{:?}",
        invocation.shape
    );
    assert_eq!(
        invocation.overrides.archive,
        Some("/synthetic/archive".into())
    );
    assert_eq!(
        invocation.words,
        [
            "--deadline",
            "100",
            "--request-id=r1",
            "--json",
            "internal",
            "hook",
            "--harness",
            "claude-code",
            "Stop"
        ]
    );
    assert!(invocation.json);
    assert_eq!(invocation.problem, None);
    // A selection word is not the hook, wherever `internal hook` follows.
    assert!(matches!(
        scanned(&["polylogue", "sessions", "internal", "hook"]).shape,
        Shape::Line
    ));
}

/// Every option the command tree declares global and valued is one the
/// scan steps over with its value, because both are built from
/// `GLOBAL_OPTIONS`.
#[test]
fn valued_globals_come_from_the_declarations() {
    let tree = crate::cli::command();
    let valued: Vec<&str> = tree
        .get_arguments()
        .filter(|argument| argument.is_global_set() && argument.get_action().takes_values())
        .filter_map(|argument| argument.get_long())
        .collect();
    assert_eq!(
        valued,
        [
            "request",
            "request-id",
            "deadline",
            "cursor",
            "budget",
            "corpus",
            "archive",
            "config",
            "listen",
            "auth-token-file",
            "tls-cert",
            "tls-key",
            "state-home"
        ]
    );
    for name in valued {
        let value = if name == "listen" {
            "127.0.0.1:9"
        } else {
            "mcp"
        };
        for words in [
            vec!["polylogue".to_owned(), format!("--{name}"), value.into()],
            vec!["polylogue".to_owned(), format!("--{name}={value}")],
        ] {
            let mut words = words;
            // A root --request selects a complete envelope. A command
            // consumes its own --request as arguments after its name.
            if name == "request" {
                words.splice(1..1, ["internal".into(), "hook".into()]);
                words.push("Stop".into());
            } else {
                words.extend(["internal".into(), "hook".into(), "Stop".into()]);
            }
            let words: Vec<&str> = words.iter().map(String::as_str).collect();
            let invocation = scanned(&words);
            assert!(
                matches!(invocation.shape, Shape::Hook),
                "{words:?}: {:?}",
                invocation.shape
            );
            assert_eq!(invocation.problem, None, "{words:?}");
        }
    }
}

#[test]
fn deployment_options_leave_the_words_and_select_the_native_host() {
    let origin = "chrome-extension://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/";
    let invocation = scanned(&[
        "polylogue",
        "--archive",
        "/synthetic/archive",
        "--config=/synthetic/config",
        "--listen",
        "127.0.0.1:8102",
        "--auth-token-file",
        "/synthetic/token",
        "--tls-cert",
        "/synthetic/cert.pem",
        "--tls-key=/synthetic/key.pem",
        origin,
    ]);
    assert!(matches!(invocation.shape, Shape::NativeHost));
    assert_eq!(invocation.words, [origin]);
    let overrides = invocation.overrides;
    assert_eq!(overrides.archive, Some("/synthetic/archive".into()));
    assert_eq!(overrides.config_file, Some("/synthetic/config".into()));
    assert_eq!(overrides.listen, Some("127.0.0.1:8102".parse().unwrap()));
    assert_eq!(overrides.auth_token_file, Some("/synthetic/token".into()));
    assert_eq!(overrides.tls_cert, Some("/synthetic/cert.pem".into()));
    assert_eq!(overrides.tls_key, Some("/synthetic/key.pem".into()));
    assert!(matches!(
        scanned(&["polylogue", origin, "extra"]).shape,
        Shape::Line
    ));
}

#[test]
fn shapes_of_commands_help_and_lines() {
    let shape = |words: &[&str]| format!("{:?}", scanned(words).shape);
    assert_eq!(
        shape(&["polylogue", "--json", "mcp"]),
        "Command(Some(\"mcp\"))"
    );
    assert_eq!(
        shape(&["polylogue", "internal", "browser-host"]),
        "Command(Some(\"internal browser-host\"))"
    );
    assert_eq!(shape(&["polylogue", "--version"]), "Command(None)");
    assert_eq!(shape(&["polylogue", "--help"]), "Help");
    assert_eq!(shape(&["polylogue", "help", "read"]), "Help");
    assert_eq!(shape(&["polylogue"]), "Line");
    assert_eq!(shape(&["polylogue", "find", "mcp"]), "Line");
    for literal in [
        &["polylogue", "--", "read", "--help"][..],
        &["polylogue", "latest", "note", "--", "--help"],
        &["polylogue", "latest", "note", "read --help"],
        &["polylogue", "read --help"],
    ] {
        let invocation = scanned(literal);
        assert!(matches!(invocation.shape, Shape::Line));
        assert_eq!(invocation.words, &literal[1..]);
    }
    // `--` makes the next argument a literal selection, even a command's
    // name or a deployment option's.
    assert_eq!(shape(&["polylogue", "--", "mcp"]), "Line");
    let literal = scanned(&["polylogue", "--", "--archive", "read"]);
    assert_eq!(literal.words, ["--", "--archive", "read"]);
    assert_eq!(literal.overrides.archive, None);
}

#[test]
fn an_unusable_deployment_option_is_a_problem() {
    assert_eq!(
        scanned(&["polylogue", "rows", "--archive"])
            .problem
            .as_deref(),
        Some("--archive needs a value")
    );
    assert!(
        scanned(&["polylogue", "--listen", "nowhere", "rows"])
            .problem
            .is_some_and(|problem| problem.starts_with("--listen: "))
    );
}

#[test]
fn completion_keeps_valid_deployment_flags_beside_an_invalid_one() {
    let environment = EnvSnapshot::from_values([
        ("COMPLETE".into(), "zsh".into()),
        ("_CLAP_COMPLETE_INDEX".into(), "2".into()),
    ]);
    let invocation = scan(
        &arguments(&[
            "polylogue",
            "--listen",
            "not-an-address",
            "--archive",
            "/synthetic/archive",
            "--",
            "polylogue",
            "rows",
            "--config",
        ]),
        &environment,
    );
    assert_eq!(
        invocation.overrides.archive,
        Some("/synthetic/archive".into())
    );
    assert_eq!(invocation.overrides.listen, None);
    assert_eq!(invocation.overrides.config_file, None);
    let Shape::Completion(completion) = invocation.shape else {
        panic!("a completion callback")
    };
    assert_eq!(completion.index, 2);
    assert_eq!(
        completion.arguments,
        arguments(&["polylogue", "rows", "--config"])
    );
}

#[test]
fn ready_options_are_root_only_and_keep_os_paths() {
    use std::os::unix::ffi::OsStringExt as _;
    let path = OsString::from_vec(vec![b'/', 0xff]);
    let mut args = arguments(&["polylogue", "--json", "--archive", "/a", "--socket"]);
    args.push(path.clone());
    args.extend(arguments(&["--request=-", "--read-only"]));
    let invocation = scan(&args, &EnvSnapshot::from_values([]));
    assert!(invocation.problem.is_none());
    let Shape::Ready(ready) = invocation.shape else {
        panic!("expected ready")
    };
    assert!(invocation.json && ready.read_only);
    assert_eq!(ready.payload, "-");
    assert_eq!(ready.socket.unwrap().as_os_str(), path.as_os_str());
    assert_eq!(invocation.overrides.archive, Some("/a".into()));
    let row = scanned(&["polylogue", "status", "--request", "{}"]);
    assert!(matches!(row.shape, Shape::Command(Some(command)) if command.name == "status"));
    assert_eq!(row.words, ["status", "--request", "{}"]);
    let literal = scanned(&["polylogue", "--", "--request"]);
    assert!(matches!(literal.shape, Shape::Line));
    assert_eq!(literal.words, ["--", "--request"]);
    let hosted = scanned(&[
        "polylogue",
        "internal",
        "host",
        "gemini-cli",
        "--socket",
        "/a",
    ]);
    assert!(
        matches!(hosted.shape, Shape::Command(Some(command)) if command.name == "internal host")
    );
    assert!(hosted.problem.is_none());
}

#[test]
fn ready_rejects_mixed_or_duplicate_options_before_dispatch() {
    for extra in [
        &["--request=-"][..],
        &["--json", "--json"],
        &["--deadline", "1"],
        &["sessions"],
        &["internal", "hook"],
        &["--request-id", "replacement"],
        &["--read-only", "--read-only"],
        &["--socket=/a"],
        &["--read-only", "--socket=/a", "--socket", "/b"],
    ] {
        let mut words = vec!["polylogue", "--request", "-"];
        words.extend_from_slice(extra);
        let invocation = scanned(&words);
        assert!(invocation.problem.is_some(), "{words:?}");
        assert!(!matches!(invocation.shape, Shape::Hook));
    }
    assert!(scanned(&["polylogue", "--read-only"]).problem.is_some());
}
