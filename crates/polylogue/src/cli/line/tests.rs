use super::*;
use command_surface::Deadline;
fn parsed(words: &[&str]) -> Line {
    parse(
        &words.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        true,
    )
    .unwrap()
}
#[test]
fn first_word_order_matches_design() {
    // A saved name (rule 5) is the daemon's to read: here `recent` is a
    // single word like `chrono`, sent as typed.
    for (words, rule) in [
        (vec![], 1),
        (vec!["-"], 2),
        (vec!["status"], 3),
        (vec!["read"], 4),
        (vec!["sessions"], 6),
        (vec!["latest"], 7),
        (vec!["word:"], 8),
        (vec!["recent"], 9),
        (vec!["chrono"], 9),
    ] {
        let args = words.into_iter().map(str::to_owned).collect::<Vec<_>>();
        assert_eq!(first_word_rule(&parse(&args, true).unwrap().first).0, rule);
    }
    let line = parsed(&["recent", "read"]);
    assert_eq!(line.request.arguments.selection, Some("recent".into()));
    assert!(line.saved_name_shaped());
    assert!(!parsed(&["sessions"]).saved_name_shaped());
}
#[test]
fn chain_parses_fixed_arity_left_to_right() {
    let line = parsed(&["sessions", "note", "read", "tag", "later", "read"]);
    assert_eq!(
        line.request
            .arguments
            .steps
            .iter()
            .map(Step::verb)
            .collect::<Vec<_>>(),
        ["note", "tag", "read"]
    );
    assert_eq!(line.written[0].step["text"], "read");
}
#[test]
fn save_name_optional_before_verb() {
    let line = parsed(&["sessions", "save", "read"]);
    assert_eq!(line.written.len(), 2);
    assert_eq!(line.written[0].step["name"], Value::Null);
    assert_eq!(
        parsed(&["sessions", "save", "later", "read"]).written[0].step["name"],
        "later"
    );
}
#[test]
fn leading_options_accept_the_equals_spelling() {
    let spaced = parsed(&[
        "--deadline",
        "5000",
        "--page-size",
        "10",
        "--fields",
        "id,at",
        "--why",
        "sessions",
    ]);
    let equals = parsed(&[
        "--deadline=5000",
        "--page-size=10",
        "--fields=id,at",
        "--why=true",
        "sessions",
    ]);
    let rows = &equals.request.arguments;
    assert_eq!(equals.request.deadline, Deadline::Milliseconds(5000));
    assert_eq!(rows, &spaced.request.arguments);
    assert_eq!(rows.page_size.map(|size| size.get()), Some(10));
    assert_eq!(rows.fields, ["id", "at"]);
    assert!(rows.why);
    assert!(!parsed(&["--why=false", "sessions"]).request.arguments.why);
    assert_eq!(
        parsed(&["--fields", "id", "--fields", "at", "sessions"])
            .request
            .arguments
            .fields,
        ["id", "at"]
    );
    crate::fuzz::line("\x07,sesi\n--fields\n-,");
}

#[test]
fn options_belong_to_the_verb_before_them() {
    let line = parsed(&[
        "sessions", "read", "--budget", "200", "brief", "--budget", "100", "--json",
    ]);
    assert_eq!(line.written[0].step["budget"], 200);
    assert_eq!(line.written[1].step["budget"], 100);
    assert!(line.json());
}
#[test]
fn read_keeps_its_directory_and_format() {
    let line = parsed(&["sessions", "read", "--to", "out/", "--format", "jsonl"]);
    assert_eq!(line.written[0].to, Some(Destination::Dir("out/".into())));
    let request = line.sent().unwrap();
    let rows: crate::protocol::line::Rows = serde_json::from_value(request.arguments).unwrap();
    let [crate::protocol::verbs::Step::Read(step)] = rows.steps.as_slice() else {
        panic!("one read")
    };
    assert_eq!(step.format.as_deref(), Some("jsonl"));
}

#[test]
fn undeclared_option_refused() {
    let error = parse(
        &[
            "sessions".into(),
            "tag".into(),
            "x".into(),
            "--follow".into(),
        ],
        true,
    )
    .unwrap_err();
    assert_eq!(error.message, "tag: unknown option --follow");
}
#[test]
fn selection_must_be_one_argument_with_corrected_line() {
    let error = parse(
        &["repo:sinex".into(), "since:7d".into(), "read".into()],
        true,
    )
    .unwrap_err();
    assert_eq!(
        error.try_line.as_deref(),
        Some("polylogue 'repo:sinex since:7d' read")
    );
    assert_eq!(error.code, Code::NotAVerb);
}
#[test]
fn literal_selection_keeps_its_marker_in_the_corrected_line() {
    let error = parse(&["--".into(), "foo".into(), "bar".into()], true).unwrap_err();
    assert_eq!(error.try_line.as_deref(), Some("polylogue -- 'foo bar'"));
    assert_eq!(error.code, Code::NotAVerb);
}
#[test]
fn row_numbers_refused_off_terminal() {
    let error = parse(&["@1".into(), "read".into()], false).unwrap_err();
    assert_eq!(error.code, Code::RowNumbersOffTerminal);
}
#[test]
fn stdin_is_read_once() {
    let error = parse(&["-".into(), "note".into(), "-".into()], false).unwrap_err();
    assert_eq!(error.message, "standard input can be read once per line");
}
#[test]
fn literal_verb_words_and_option_words_stay_text() {
    for text in ["read", "--hidden"] {
        let line = parsed(&["sessions", "edit", "--", text, "read"]);
        assert_eq!(line.written[0].step["text"], text);
        assert_eq!(line.request.arguments.steps[1].verb(), "read");
    }
}
#[test]
fn literal_selection_and_stdin_are_distinct() {
    for text in ["status", "read", "-", "--"] {
        let line = parsed(&["--", text, "read"]);
        assert_eq!(line.request.arguments.selection, Some(text.into()));
        assert_eq!(line.first, FirstWord::QueryText);
    }
    let line = parsed(&["-", "note", "--", "-", "read"]);
    assert_eq!(line.written[0].step["text"], "-");
    assert_eq!(line.stdin, Some(Stdin::References));
    let line = parsed(&["sessions", "edit", "--", "--", "read", "--budget", "100"]);
    assert_eq!(line.written[0].step["text"], "--");
    assert_eq!(line.written[1].step["budget"], 100);
}

#[test]
fn stdin_intent_is_consumed_once_and_literal_hyphens_do_not_read_it() {
    let mut line = parsed(&["-", "note", "--", "-"]);
    let mut input = std::io::Cursor::new(b"session:codex:first\nsession:codex:second\n".as_slice());
    super::super::run_line::read_stdin(&mut line, &mut input).unwrap();
    assert_eq!(
        line.request.arguments.references,
        ["session:codex:first", "session:codex:second"]
    );
    assert_eq!(line.written[0].step["text"], "-");
    let position = input.position();
    super::super::run_line::read_stdin(&mut line, &mut input).unwrap();
    assert_eq!(input.position(), position);
    let mut literal = parsed(&["--", "-", "note", "--", "-"]);
    let mut untouched = std::io::Cursor::new(b"untouched".as_slice());
    super::super::run_line::read_stdin(&mut literal, &mut untouched).unwrap();
    assert_eq!(untouched.position(), 0);
    assert_eq!(literal.request.arguments.selection, Some("-".into()));
}

pub(crate) fn shell_arguments(command: &str) -> (Vec<String>, Vec<u8>) {
    let script = format!(
        r#"polylogue() {{ printf '%s\0' "$@"; printf '\0'; cat; }}
{command}"#
    );
    let output = std::process::Command::new("sh")
        .args(["-c", &script])
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap();
    assert!(output.status.success(), "{command}: {output:?}");
    let boundary = output
        .stdout
        .windows(2)
        .position(|bytes| bytes == [0, 0])
        .unwrap();
    let words = if boundary == 0 {
        vec![]
    } else {
        output.stdout[..boundary]
            .split(|byte| *byte == 0)
            .map(|word| String::from_utf8(word.to_vec()).unwrap())
            .collect()
    };
    (words, output.stdout[boundary + 2..].to_vec())
}

fn formatted(request: &command_surface::RunnableRequest) -> command_surface::RunnableRequest {
    let command = crate::commands::declarations()
        .cli_command(request)
        .unwrap();
    round_trip(&command, request)
}

pub(crate) fn round_trip(
    command: &str,
    request: &command_surface::RunnableRequest,
) -> command_surface::RunnableRequest {
    let (words, bytes) = shell_arguments(command);
    let mut line = parse(&words, false).unwrap();
    let mut input = std::io::Cursor::new(bytes.as_slice());
    super::super::run_line::read_stdin(&mut line, &mut input).unwrap();
    let actual = line.sent().unwrap();
    let expected_rows: crate::protocol::line::Rows =
        serde_json::from_value(request.arguments.clone()).unwrap();
    let actual_rows: crate::protocol::line::Rows =
        serde_json::from_value(actual.arguments.clone()).unwrap();
    assert_eq!(actual_rows, expected_rows, "{command}");
    let mut expected = request.clone();
    let mut envelope = actual.clone();
    expected.arguments = Value::Null;
    envelope.arguments = Value::Null;
    assert_eq!(envelope, expected, "{command}");
    actual
}

#[test]
fn declared_line_format_round_trips_options_literals_references_and_deadline_units() {
    use command_surface::TokenBudget;
    for selection in ["status", "read", "mine", "-", "--", "a quoted ' word"] {
        let mut request = command_surface::RunnableRequest::new(
            "rows",
            serde_json::json!({
                "selection":selection,"steps":[{"verb":"edit","text":"--"},{"verb":"read","cursor":"step cursor","budget":137}],"all":true,
            }),
            "quoted ' request",
        );
        request.deadline = Deadline::Milliseconds(500);
        request.budget_tokens = TokenBudget::Tokens(73);
        request.cursor = Some("listing cursor".into());
        request.fresh = true;
        request.format = Format::Json;
        formatted(&request);
    }
    let mut explicit = command_surface::RunnableRequest::new(
        "rows",
        serde_json::json!({
            "references":["session:codex:first","message:codex:second"], "steps":[{"verb":"note","text":"-"}],
        }),
        "explicit-references",
    );
    explicit.deadline = Deadline::None;
    explicit.budget_tokens = TokenBudget::Unlimited;
    formatted(&explicit);
}

#[test]
fn read_budget_null_zero_and_absence_round_trip_the_real_line_boundary() {
    // `--budget N|none` on brief as on read (docs/interfaces.md, Option names).
    let brief = parse(
        &["sessions", "brief", "--budget", "none"].map(str::to_owned),
        false,
    )
    .unwrap();
    assert_eq!(brief.written[0].step["budget"], Value::Null);
    for budget in [
        None,
        Some(Value::Null),
        Some(serde_json::json!(0)),
        Some(serde_json::json!(u64::MAX)),
    ] {
        let mut step = serde_json::json!({"verb":"read", "cursor":"accepted read cursor", "show":["tools:full"]});
        if let Some(budget) = &budget {
            step["budget"] = budget.clone();
        }
        let mut request = command_surface::RunnableRequest::new(
            "rows",
            serde_json::json!({"selection":"session:test:one", "steps":[step], "all":true}),
            "read-budget-round-trip",
        );
        request.deadline = command_surface::Deadline::Milliseconds(500);
        request.budget_tokens = command_surface::TokenBudget::Tokens(333);
        request.format = command_surface::Format::Json;
        let command = crate::commands::declarations()
            .cli_command(&request)
            .unwrap();
        match budget {
            Some(Value::Null) => assert!(command.contains("--budget none"), "{command}"),
            Some(Value::Number(ref n)) => {
                assert!(command.contains(&format!("--budget {n}")), "{command}")
            }
            None => assert_eq!(
                command.matches("--budget").count(),
                1,
                "only the envelope budget: {command}"
            ),
            _ => unreachable!(),
        }
        formatted(&request);
    }
}

#[test]
fn line_formatter_diagnoses_unrepresentable_step_fields() {
    let request = command_surface::RunnableRequest::new(
        "rows",
        serde_json::json!({
            "selection":"sessions", "steps":[{"verb":"read","delivery":"stream"}],
        }),
        "unsupported-line-option",
    );
    let error = crate::commands::declarations()
        .cli_command(&request)
        .unwrap_err();
    assert!(
        error
            .message
            .contains("read has options unavailable on the command line"),
        "{error:?}"
    );
}

#[test]
fn generated_cli_next_and_previous_requests_reach_the_real_reader() {
    let daemon = crate::test_daemon::start(&"Synthetic λ🙂 page. ".repeat(30));
    let first = parsed(&[
        "--budget",
        "333",
        "--all",
        "session:claude-code:s1",
        "read",
        "--budget",
        "1",
        "--deadline",
        "none",
        "--json",
    ]);
    let request = first.sent().unwrap();
    let mut unsupported = request.clone();
    unsupported.fresh = true;
    let refused = crate::client::call_ready(&daemon.daemon.address(), &unsupported).unwrap();
    assert_eq!(refused.exit_code(), 2);
    assert!(
        matches!(refused.outcome, command_surface::Outcome::Error(ref error) if error.message == "polylogue does not take fresh")
    );
    let read = |request: &command_surface::RunnableRequest| {
        let request = formatted(request);
        let answer = crate::client::call_ready(&daemon.daemon.address(), &request).unwrap();
        let line: crate::protocol::line::LineAnswer =
            serde_json::from_value(crate::test_answers::ok(answer)).unwrap();
        let crate::protocol::line::LineAnswer::Steps(mut steps) = line else {
            panic!("expected read steps")
        };
        assert_eq!(steps.steps.len(), 1);
        let crate::protocol::line::StepOutcome::Done {
            reply: crate::protocol::line::StepAnswer::Read(page),
            ..
        } = steps.steps.remove(0).outcome
        else {
            panic!("expected a finished read")
        };
        page
    };
    let first = read(&request);
    let next = first
        .document
        .footer
        .next
        .as_ref()
        .expect("one-token page must continue");
    assert_eq!(
        next.request.budget_tokens,
        command_surface::TokenBudget::Tokens(333)
    );
    assert_eq!(next.request.deadline, command_surface::Deadline::None);
    assert_eq!(next.request.format, command_surface::Format::Json);
    assert_eq!(next.request.fresh, request.fresh);
    assert_eq!(next.request.arguments["all"], true);
    let second = read(&next.request);
    let previous = second
        .document
        .footer
        .previous
        .as_ref()
        .expect("second page has a predecessor");
    assert_eq!(
        previous.request.budget_tokens,
        command_surface::TokenBudget::Tokens(333)
    );
    assert_eq!(previous.request.deadline, command_surface::Deadline::None);
    assert_eq!(previous.request.format, command_surface::Format::Json);
    assert_eq!(previous.request.fresh, request.fresh);
    assert_eq!(previous.request.arguments["all"], true);
    let restored = read(&previous.request);
    assert_eq!(restored.document.items, first.document.items);
    assert_eq!(restored.document.header, first.document.header);
}

#[test]
fn every_docs_example_parses() {
    let docs = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs");
    let mut verbs = std::collections::BTreeSet::new();
    for file in std::fs::read_dir(docs).unwrap() {
        let path = file.unwrap().path();
        if path.extension().and_then(|value| value.to_str()) != Some("md") {
            continue;
        }
        let text = std::fs::read_to_string(&path).unwrap();
        let mut fenced = false;
        let mut executable = false;
        for (line_number, line) in text.lines().enumerate() {
            if let Some(language) = line.strip_prefix("```") {
                if fenced {
                    fenced = false;
                    executable = false;
                } else {
                    fenced = true;
                    executable = matches!(language.trim(), "" | "bash" | "sh" | "shell");
                }
                continue;
            }
            if !executable || !(line == "polylogue" || line.starts_with("polylogue ")) {
                continue;
            }
            let (words, bytes) = shell_arguments(line);
            // The deployment options are read before the line is.
            let given: Vec<std::ffi::OsString> = std::iter::once("polylogue")
                .chain(words.iter().map(String::as_str))
                .map(Into::into)
                .collect();
            let words =
                crate::invocation::scan(&given, &crate::config::EnvSnapshot::from_values([])).words;
            let mut parsed = parse(&words, true).unwrap_or_else(|error| {
                panic!(
                    "{}:{}: {}: {}",
                    path.display(),
                    line_number + 1,
                    line,
                    error.message
                )
            });
            if parsed.first == FirstWord::Command {
                let argv: Vec<_> = std::iter::once("polylogue")
                    .chain(words.iter().map(String::as_str))
                    .collect();
                crate::cli::parse(&argv).unwrap_or_else(|error| {
                    panic!("{}:{}: {error}", path.display(), line_number + 1)
                });
            } else {
                super::super::run_line::read_stdin(&mut parsed, &mut std::io::Cursor::new(bytes))
                    .unwrap();
                parsed.sent().unwrap_or_else(|error| {
                    panic!("{}:{}: {}", path.display(), line_number + 1, error.message)
                });
                verbs.extend(
                    parsed
                        .request
                        .arguments
                        .steps
                        .iter()
                        .map(|step| step.verb().to_owned()),
                );
            }
        }
    }
    assert_eq!(
        verbs,
        crate::protocol::verbs::declarations()
            .verbs()
            .iter()
            .map(|verb| verb.verb().to_owned())
            .collect()
    );
}

fn refused(words: &[&str]) -> Refusal {
    parse(
        &words.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        true,
    )
    .unwrap_err()
}

#[test]
fn a_corrected_line_keeps_options_outside_the_joined_text() {
    let error = refused(&[
        "--deadline",
        "none",
        "repo:sinex",
        "since:7d",
        "--page-size",
        "400",
        "--explain",
        "read",
    ]);
    assert_eq!(
        error.try_line.as_deref(),
        Some("polylogue --deadline none 'repo:sinex since:7d' --page-size 400 --explain read")
    );
    let error = refused(&[
        "session:codex:abc",
        "note",
        "keep",
        "this",
        "--dry-run",
        "--as",
        "decision",
    ]);
    assert_eq!(
        error.try_line.as_deref(),
        Some("polylogue session:codex:abc note 'keep this' --dry-run --as decision")
    );
}

#[test]
fn a_write_without_rows_suggests_no_line() {
    let error = refused(&["note", "list", "session:chatgpt:example", "--explain"]);
    assert_eq!(error.code, Code::NotAVerb);
    assert_eq!(error.try_line, None);
}

#[test]
fn stage_counts_are_refused_with_the_reason() {
    for flag in ["--plan", "--run"] {
        let error = refused(&["sessions", "--explain", flag]);
        assert!(
            error.message.contains("SQLite can merge stages"),
            "{error:?}"
        );
    }
}

#[test]
fn an_unbuilt_unit_name_is_refused_instead_of_searched() {
    assert_eq!(parsed(&["prices"]).first, FirstWord::Unit);
    assert_eq!(parsed(&["attachments"]).first, FirstWord::Unit);
    for unit in ["pastes", "drift"] {
        assert_eq!(parsed(&[unit]).first, FirstWord::Unit);
    }
    let unit = "commits";
    let error = refused(&[unit]);
    assert_eq!(error.code, Code::NotBuilt, "{unit}");
    assert!(error.candidates.iter().any(|name| name == "sessions"));
    assert_eq!(
        error.message,
        polylogue_query::parse(unit).unwrap_err().to_string()
    );
    assert_eq!(error.try_line, Some(format!("polylogue '\"{unit}\"'")));
    assert_eq!(parsed(&["\"pastes\""]).first, FirstWord::QueryText);
}

#[test]
fn an_unknown_leading_option_is_refused_instead_of_searched() {
    let error = refused(&["--bogus"]);
    assert_eq!(error.code, Code::BadRequest);
    assert_eq!(error.message, "unknown option --bogus");
    assert_eq!(error.position, Some(0));
    assert_eq!(error.try_line, None);
    // The stdin word, the literal marker and the help flags are not options.
    assert_eq!(parsed(&["-"]).first, FirstWord::Stdin);
    assert_eq!(parsed(&["--help"]).first, FirstWord::Command);
    assert_eq!(parsed(&["-h"]).first, FirstWord::Command);
    assert_eq!(parsed(&["--", "--bogus"]).first, FirstWord::QueryText);
}

#[test]
fn a_verb_option_written_before_the_selection_is_moved_after_its_verb() {
    let error = refused(&["--format", "json", "runs where outcome:error"]);
    assert_eq!(error.code, Code::BadRequest);
    assert_eq!(
        error.message,
        "--format is an option of read; it goes after that verb"
    );
    assert_eq!(
        error.try_line.as_deref(),
        Some("polylogue 'runs where outcome:error' read --format json")
    );
    let error = refused(&["--format=jsonl", "sessions", "read", "--to", "out"]);
    assert_eq!(
        error.try_line.as_deref(),
        Some("polylogue sessions read --format=jsonl --to out")
    );
}

#[test]
fn a_corrected_line_puts_a_verb_option_after_its_verb() {
    let error = refused(&["repo:sinex", "since:7d", "--format", "json", "read"]);
    assert_eq!(
        error.try_line.as_deref(),
        Some("polylogue 'repo:sinex since:7d' read --format json")
    );
    let error = refused(&["repo:sinex", "since:7d", "--format", "json"]);
    assert_eq!(
        error.try_line.as_deref(),
        Some("polylogue 'repo:sinex since:7d' read --format json")
    );
    // Every suggested line parses.
    for words in [
        vec!["repo:sinex", "since:7d", "--format", "json", "read"],
        vec!["--format", "json", "runs where outcome:error"],
    ] {
        let (line, _) = shell_arguments(&refused(&words).try_line.unwrap());
        parsed(&line.iter().map(String::as_str).collect::<Vec<_>>());
    }
}

#[test]
fn a_deadline_written_as_a_duration_is_refused_with_its_milliseconds() {
    let error = refused(&["--deadline", "40s", "sessions"]);
    assert_eq!(error.code, Code::BadValue);
    assert_eq!(
        error.message,
        "--deadline takes milliseconds or none; 40s is --deadline 40000"
    );
    assert_eq!(
        error.try_line.as_deref(),
        Some("polylogue --deadline 40000 sessions")
    );
    let error = refused(&["sessions", "read", "--deadline=500ms"]);
    assert_eq!(
        error.message,
        "--deadline takes milliseconds or none; 500ms is --deadline 500"
    );
    assert_eq!(
        error.try_line.as_deref(),
        Some("polylogue sessions read --deadline=500")
    );
    let error = refused(&["--deadline", "soon", "sessions"]);
    assert_eq!(
        error.message,
        "--deadline takes milliseconds or none; 40 seconds is --deadline 40000"
    );
    assert_eq!(error.try_line, None);
    assert_eq!(
        parsed(&["--deadline", "none", "sessions"]).request.deadline,
        Deadline::None
    );
    assert_eq!(
        parsed(&["--deadline", "40000", "sessions"])
            .request
            .deadline,
        Deadline::Milliseconds(40000)
    );
}

fn check_topic(name: &str, examples: &[&str]) {
    let page = crate::explain::page(
        crate::protocol::help::Arguments {
            topic: Some(name.into()),
            ..Default::default()
        },
        None,
    )
    .unwrap();
    let topic = crate::explain::print(&page, command_surface::TextStyle::Plain);
    assert!((1..=4).contains(&examples.len()), "{name}");
    for &line in examples {
        assert!(
            topic.lines().any(|shown| shown.trim() == line),
            "{line}: {topic}"
        );
    }
}

#[test]
fn every_listed_command_has_an_example() {
    for row in crate::commands::COMMANDS
        .iter()
        .filter(|row| row.cli == crate::commands::Cli::Subcommand)
    {
        check_topic(row.name, row.examples);
    }
    for verb in crate::protocol::verbs::declarations().verbs() {
        check_topic(verb.verb(), crate::protocol::verbs::examples(verb.verb()));
    }
}

#[test]
fn every_printed_cli_line_parses() {
    // Match whole rendered examples, including shell quoting. The unindented
    // command headings in the reference are signatures, not invocations.
    let mut printed: Vec<_> = crate::explain::text()
        .lines()
        .filter_map(|line| {
            line.strip_prefix("  ")
                .filter(|s| s.starts_with("polylogue "))
        })
        .collect();
    let mut declared: Vec<_> = crate::commands::COMMANDS
        .iter()
        .filter(|row| row.cli == crate::commands::Cli::Subcommand)
        .flat_map(|row| row.examples.iter().copied())
        .collect();
    for verb in crate::protocol::verbs::declarations().verbs() {
        let examples = crate::protocol::verbs::examples(verb.verb());
        declared.extend_from_slice(examples);
    }
    printed.sort_unstable();
    declared.sort_unstable();
    assert_eq!(printed, declared);
    for line in printed {
        let (words, bytes) = shell_arguments(line);
        let mut parsed = parse(&words, true).unwrap_or_else(|e| panic!("{line}: {}", e.message));
        if parsed.first == FirstWord::Command {
            let argv: Vec<_> = std::iter::once("polylogue")
                .chain(words.iter().map(String::as_str))
                .collect();
            let (command, _) =
                crate::cli::parse(&argv).unwrap_or_else(|error| panic!("{line}: {error}"));
            assert!(
                command.examples.contains(&line),
                "{line} runs {}",
                command.name
            );
        } else {
            super::super::run_line::read_stdin(&mut parsed, &mut std::io::Cursor::new(bytes))
                .unwrap();
            parsed
                .sent()
                .unwrap_or_else(|e| panic!("{line}: {}", e.message));
        }
    }
}

#[test]
fn empty_standard_input_is_refused_rather_than_read_as_the_usual_rows() {
    let mut line = parsed(&["-", "note", "--", "-"]);
    super::super::run_line::read_stdin(&mut line, &mut std::io::Cursor::new(b"\n".as_slice()))
        .unwrap();
    let refusal = line.sent().unwrap_err();
    assert_eq!(
        refusal.failure().code.as_deref(),
        Some(Code::BadRequest.as_str())
    );
}

#[test]
fn fill_takes_its_answers_from_standard_input_or_as_lines() {
    let mut line = parsed(&["fill", "-"]);
    let answers = "{\"target\":\"@1\"}\n{\"target\":\"@2\"}";
    crate::cli::run_line::read_stdin(&mut line, &mut answers.as_bytes()).unwrap();
    assert_eq!(line.written[0].step["lines"], answers);
    assert_eq!(parsed(&["fill", answers]).written[0].step["lines"], answers);
}

#[test]
fn annotation_lines_take_targets_from_standard_input() {
    let input = parsed(&["import-lines", "-"]);
    assert!(input.request.arguments.selection.is_none());
    assert_eq!(
        input.stdin,
        Some(Stdin::Field {
            step: 0,
            name: "lines".into()
        })
    );
}

#[test]
fn an_outside_table_is_read_from_standard_input_with_the_hash_of_its_program() {
    let home = tempfile::tempdir().unwrap();
    let program = home.path().join("score.py");
    std::fs::write(&program, "print(1)\n").unwrap();
    let words = [
        "save",
        "scores",
        "--table",
        "-",
        "--program",
        program.to_str().unwrap(),
        "--input",
        "result:orders",
    ]
    .map(str::to_owned);
    let mut line = parse(&words, true).unwrap();
    super::super::run_line::name_programs(&mut line).unwrap();
    let mut input = std::io::Cursor::new(b"{\"score\":1}\n".as_slice());
    super::super::run_line::read_stdin(&mut line, &mut input).unwrap();
    let hash = polylogue_model::BlobHash::of(b"print(1)\n");
    assert_eq!(
        line.written[0].step,
        serde_json::json!({
            "verb": "save", "name": "scores", "table": "{\"score\":1}\n",
            "program": format!("score.py@{hash}"), "input": ["result:orders"],
        })
    );
}

#[test]
fn help_examples_run_on_morrow() {
    use crate::protocol::line::StepAnswer;
    use crate::test_daemon::Call;
    use polylogue_model::authorship::{Authorship, Channel};

    // The operator judges a finding by another author. That author also
    // needs a real working directory for the preview of a native fork.
    let native = "7f3a2c10-0099-4000-8000-000000000099";
    let session = format!("claude-code:{native}");
    let fixture = crate::test_daemon::start_over_morrow(&|home| {
        let mut row: Value = serde_json::from_str(&polylogue_testkit::claude_user(
            "caller",
            native,
            "Review weekdays",
        ))
        .unwrap();
        row["cwd"] = serde_json::json!(home);
        let project = home.join(".claude/projects/-caller");
        std::fs::create_dir_all(&project).unwrap();
        std::fs::write(project.join(format!("{native}.jsonl")), format!("{row}\n")).unwrap();
    });
    let daemon = &fixture.daemon;
    for verb in crate::protocol::verbs::declarations().verbs() {
        for &line in crate::protocol::verbs::examples(verb.verb()) {
            let (words, bytes) = shell_arguments(line);
            let mut parsed =
                parse(&words, true).unwrap_or_else(|e| panic!("{line}: {}", e.message));
            super::super::run_line::read_stdin(&mut parsed, &mut std::io::Cursor::new(bytes))
                .unwrap();
            let rows = &parsed.request.arguments;
            assert!(
                rows.steps.iter().any(|step| step.verb() == verb.verb()),
                "{line}"
            );
            // The picker needs terminal input (first_five_minutes_on_morrow).
            if rows.steps.iter().any(|step| matches!(step, Step::Pick(_))) {
                assert_eq!(verb.verb(), "pick");
                continue;
            }
            if rows.access() == crate::commands::ToolAccess::Act
                || rows
                    .steps
                    .iter()
                    .any(|step| matches!(step, Step::Save(save) if save.watch))
            {
                assert!(rows.dry_run, "unsafe example: {line}");
            }
            let request = parsed.sent().unwrap();
            let call = Call::from_request(&request).cwd(fixture.home.clone());
            let call = if matches!(verb.verb(), "note" | "resume") {
                call.authorship(Authorship {
                    author: polylogue_model::Author::Agent(Some(
                        polylogue_model::SessionId::parse(&session).unwrap(),
                    )),
                    via: Channel::Mcp,
                })
                .calling_session(&session)
            } else {
                call.by_operator()
            };
            let answer = call.answer(daemon);
            assert!(!answer.is_error(), "{line}: {answer:?}");
            if rows.dry_run {
                let reports = answer.value().unwrap()["reply"]["steps"]
                    .as_array()
                    .unwrap();
                assert_eq!(reports.len(), rows.steps.len(), "{line}");
                for report in reports {
                    let outcome = &report["outcome"];
                    assert_eq!(outcome["status"], "would_do", "{line}: {outcome}");
                    assert!(outcome["refusal"].is_null(), "{line}: {outcome}");
                }
            } else {
                match crate::test_answers::step(answer) {
                    StepAnswer::Annotated {
                        accepted, refused, ..
                    } => {
                        assert!(refused.is_empty(), "{line}: {refused:?}");
                        assert_eq!(accepted, [1], "{line}");
                    }
                    StepAnswer::Sheet(sheet) => assert!(
                        sheet
                            .rows
                            .iter()
                            .any(|row| row.target == "message:codex:msg_01a20000u17"),
                        "{line}: {sheet:?}"
                    ),
                    _ => {}
                }
            }
        }
    }
    let notes = crate::test_daemon::Call::new(
        "rows",
        serde_json::json!({"selection":"annotations where kind:decision OR kind:finding"}),
    )
    .answer(daemon);
    assert_eq!(notes.value().unwrap()["reply"]["count"], 2, "{notes:?}");
}
