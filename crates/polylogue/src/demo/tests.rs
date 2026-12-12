use super::*;

fn assert_shell_round_trip(request: &RunnableRequest) {
    let line = crate::protocol::person_line(request);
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
    assert_eq!(
        crate::cli::run_line::request(&parsed).unwrap(),
        *request,
        "{line}"
    );
}

#[test]
fn tour_commands_round_trip_through_the_shell_and_cli() {
    for (_, _, request) in walkthrough() {
        assert_shell_round_trip(&request);
    }
}

#[test]
fn tour_printer_preserves_literal_selection_and_note_words() {
    // A command name can be a literal selection. A dash can be literal note
    // text even though the CLI normally treats it as a request to read stdin.
    for text in ["-", "Use 'chrono' for date parsing."] {
        assert_shell_round_trip(&RunnableRequest::new(
            "rows",
            json!({"selection": "status", "steps": [{"verb": "note", "as": "decision", "text": text}]}),
            polylogue_store::user_writes::new_request_id(),
        ));
    }
}
