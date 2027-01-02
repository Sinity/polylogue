use super::*;

fn assert_shell_round_trip(request: &RunnableRequest) {
    let line = crate::protocol::person_line(request);
    assert_eq!(parsed_by_shell_and_cli(&line), *request, "{line}");
}

/// The request the CLI makes of `line` when a shell runs it.
fn parsed_by_shell_and_cli(line: &str) -> RunnableRequest {
    // Let the shell do the quoting and capture exactly the argv the CLI sees.
    let script = format!("polylogue() {{ printf '%s\\000' \"$@\"; }}\n{line}");
    let output = std::process::Command::new("sh")
        .args(["-c", &script])
        .output()
        .unwrap();
    assert!(output.status.success(), "{line}: {output:?}");
    let words = std::str::from_utf8(&output.stdout)
        .unwrap()
        .split_terminator('\0')
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let parsed = crate::cli::line::parse(&words, false).unwrap_or_else(|error| {
        panic!("{line}: {}", error.message);
    });
    parsed.sent().unwrap()
}

#[test]
fn tour_commands_run_again_as_new_requests() {
    for example in walkthrough().unwrap() {
        let request = example.request().unwrap();
        let line = example.command_line();
        let typed = parsed_by_shell_and_cli(&line);
        assert_eq!(typed.operation, request.operation, "{line}");
        assert_eq!(typed.arguments, request.arguments, "{line}");
        assert_ne!(typed.request_id, request.request_id, "{line}");
        assert!(!line.contains("--request-id"), "{line}");
    }
}

#[test]
fn tour_printer_preserves_literal_selection_and_note_words() {
    // A command name can be a literal selection. A dash can be literal note
    // text even though the CLI normally treats it as a request to read stdin.
    for text in [
        "-",
        "Use 'chrono' for date parsing.",
        "it's | polylogue data",
    ] {
        assert_shell_round_trip(&RunnableRequest::new(
            "rows",
            json!({"selection": "status", "steps": [{"verb": "note", "as": "decision", "text": text}]}),
            polylogue_store::user_writes::new_request_id(),
        ));
    }
}
