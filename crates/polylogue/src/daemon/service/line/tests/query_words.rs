//! What the daemon makes of the words of a line, through the one handler
//! every transport calls (docs/interfaces.md, operation table): command
//! words run their command, near misses of a unit or command and values
//! outside a closed set are refused with what to write instead, and
//! everything else runs as a query.

use super::*;

/// The answer to `text` as a line's selection, or its refusal.
fn answer(d: &TestDaemon, text: &str) -> Result<Value, command_surface::Failure> {
    match Call::new("rows", json!({"selection": text})).answer(&d.daemon) {
        command_surface::Answer {
            outcome: command_surface::Outcome::Error(error),
            ..
        } => Err(error),
        other => Ok(other.value().expect("an answer carries a value").clone()),
    }
}

/// `actual` and `expected` are the same query: equal query identities.
fn same_query(actual: &str, expected: &str) {
    let catalog = polylogue_query::catalog::catalog(&[]);
    let identity = |text: &str| {
        let query = query_language::parse::parse(text, &catalog).unwrap();
        query_language::identity::query_id(&query, &catalog, &Default::default()).unwrap()
    };
    assert_eq!(identity(actual), identity(expected));
}

/// A command word or a near miss of a unit or command at the start of a
/// query, and a value outside a field's closed set, are refused with what
/// to write instead, never answered with an empty search; the same words
/// quoted, a field comparison, a unit, short words and correct values run
/// as queries.
#[test]
fn line_words_run_commands_correct_near_misses_and_refuse_closed_set_values() {
    let d = test_daemon::start("synthetic walrus prompt");
    for text in ["brief yesterday", "status", "statsu"] {
        if let Err(failure) = answer(&d, text) {
            panic!("{text} refused: {failure:?}");
        }
    }
    for (text, expected) in [
        ("messges cargo", "messages where cargo"),
        ("sesions where repo:morrow", "sessions where repo:morrow"),
    ] {
        let failure = answer(&d, text).unwrap_err();
        assert_eq!(failure.kind, command_surface::FailureKind::NotAQuery);
        assert_eq!(failure.position.as_ref().unwrap().offset, 0);
        let Some(command_surface::Suggestion::Query(corrected)) = failure.suggestion() else {
            panic!("missing typed correction: {failure:?}");
        };
        same_query(corrected, expected);
        let found = Call::new("rows", json!({"selection": corrected})).answer(&d.daemon);
        assert_eq!(found.exit_code(), 1, "{corrected}: {found:?}");
        let found = found.value().unwrap();
        assert_eq!(found["kind"], "listing", "{found}");
        assert_eq!(found["reply"]["count"], 0);
    }
    let catalog = polylogue_query::catalog::catalog(&[]);
    for (text, unit, field, rejected) in [
        (
            "sessions where outcome:error",
            "sessions",
            "outcome",
            "error",
        ),
        (
            "tool_calls where outcome:solved",
            "tool_calls",
            "outcome",
            "solved",
        ),
        (
            "messages where role:asistant",
            "messages",
            "role",
            "asistant",
        ),
        ("kind:continuation", "sessions", "kind", "continuation"),
        ("kind:mian", "sessions", "kind", "mian"),
    ] {
        let failure = answer(&d, text).unwrap_err();
        assert_eq!(failure.kind, command_surface::FailureKind::BadValue);
        assert_eq!(
            failure.position.as_ref().unwrap().offset,
            text.rfind(':').unwrap() + 1
        );
        let values = &catalog.field(unit, field).unwrap().values;
        let mut expected = format!("`{field}` on `{unit}` is one of: {}", values.join(", "));
        let elsewhere = catalog.units_accepting(rejected);
        if !elsewhere.is_empty() {
            expected.push_str(&format!(
                "; `{rejected}` is a value of {}",
                elsewhere.join(", ")
            ));
        }
        assert!(
            failure.message.starts_with(&expected),
            "{text}: {failure:?}"
        );
    }
    for text in [
        "\"brief\" yesterday",
        "\"status\"",
        "sessions where messages > 0",
        "sessions | group by origin | count",
        "date parsing",
        "bug fix",
        "test \"output\"",
        "walrus",
        "tool_calls where outcome:unknown",
        "messages where role:assistant",
        "kind:subagent",
        "kind:*",
    ] {
        if let Err(failure) = answer(&d, text) {
            panic!("{text} refused: {failure:?}");
        }
    }
    // A field name is never a search word; quoted, it is one.
    let failure = answer(&d, "test output").unwrap_err();
    assert_eq!(failure.kind, command_surface::FailureKind::InvalidQuery);
    assert_eq!(failure.position.as_ref().unwrap().offset, 5);
}
