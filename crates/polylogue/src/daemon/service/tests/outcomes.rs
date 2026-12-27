//! Each answer's outcome is decided where it is built: a query that matched
//! nothing is empty (exit 1); an incomplete query and a read over an index
//! that has not caught up are degraded (exit 5) and say why in their notes.
use super::*;
use crate::daemon::query::QueryAnswer;
use crate::protocol::query::{Answer, Measure};
use crate::test_answers;
use polylogue_model::missing::{Missing, MissingKind};

fn query(rows: usize, incomplete: &[&str], notes: &[&str]) -> QueryAnswer {
    let listed = |texts: &[&str]| texts.iter().map(|text| (*text).to_owned()).collect();
    QueryAnswer {
        logical_sessions: Vec::new(),
        value: Answer::Rows(Box::new(crate::protocol::query::Rows {
            read_as: "sessions".into(),
            read_position: crate::protocol::query::Position {
                index_instance: "synthetic".into(),
                index: 1,
                inputs: 1,
                authored: 1,
                queries: 1,
                search: None,
                cursor: "synthetic:1:1:1:1".into(),
            },
            unit: "sessions".into(),
            shape: polylogue_query::Shape::Rows,
            columns: vec![],
            rows: vec![Default::default(); rows],
            hits: Default::default(),
            references: None,
            short_references: None,
            count: Some(rows as u64),
            count_exact: None,
            offset: 0,
            previous: None,
            next: None,
            ranked: false,
            notes: listed(notes),
            incomplete: listed(incomplete),
            resolved: resolved(),
            definitions: vec![],
            unknown: Default::default(),
            why: None,
            emptied_by: Vec::new(),
        })),
        measure_notes: Vec::new(),
    }
}

fn measure() -> QueryAnswer {
    let Answer::Rows(rows) = query(0, &[], &[]).value else {
        unreachable!()
    };
    QueryAnswer {
        logical_sessions: Vec::new(),
        value: Answer::Measure(Measure {
            measure: "time".into(),
            data: serde_json::json!({}),
            read_position: rows.read_position,
            resolved: resolved(),
        }),
        measure_notes: Vec::new(),
    }
}

fn resolved() -> crate::protocol::query::ResolvedQuery {
    crate::protocol::query::ResolvedQuery {
        registration: None,
        context: synthetic_context().run_context(),
        times: vec![],
        run: None,
        query: None,
    }
}

fn synthetic_context() -> polylogue_reading::operation::Context {
    polylogue_reading::operation::Context::standalone(
        polylogue_reading::operation::Invocation::new(
            polylogue_model::Timestamp::parse_rfc3339("2026-03-01T12:00:00Z").unwrap(),
            "synthetic-outcomes".into(),
            polylogue_model::authorship::Authorship {
                author: polylogue_model::Author::Operator,
                via: polylogue_model::authorship::Channel::Cli,
            },
        ),
        query_language::time::DaySetting::new(
            jiff::tz::TimeZone::UTC,
            jiff::civil::Time::constant(4, 0, 0, 0),
        )
        .unwrap(),
    )
}

fn current() -> Vec<Missing> {
    Vec::new()
}
fn pending() -> Vec<Missing> {
    vec![Missing::files(MissingKind::FilesNotRead, "codex", 4)]
}

#[test]
fn a_query_that_matched_nothing_is_empty_with_exit_one() {
    let answer = query_outcome(query(0, &[], &[]), &current());
    assert_eq!(answer.exit_code(), 1);
    assert_eq!(answer.http_status(), Some(200));
    test_answers::empty(answer);
}

#[test]
fn a_query_with_rows_or_a_measure_over_a_current_index_is_ok() {
    for found in [query(1, &[], &[]), measure()] {
        let answer = query_outcome(found, &current());
        assert_eq!(answer.exit_code(), 0);
        assert!(
            crate::protocol::notes(&answer)
                .collect::<Vec<_>>()
                .is_empty()
        );
        test_answers::ok(answer);
    }
}

#[test]
fn an_incomplete_query_is_degraded_and_names_the_missing_part_first() {
    let answer = query_outcome(
        query(0, &["semantic vectors unavailable"], &["count deferred"]),
        &current(),
    );
    assert_eq!(answer.exit_code(), 5);
    assert_eq!(answer.http_status(), Some(200));
    let (_, notes) = test_answers::degraded(answer);
    assert_eq!(notes, ["semantic vectors unavailable", "count deferred"]);
}

#[test]
fn a_query_over_an_index_that_is_behind_is_degraded_even_with_rows_or_none() {
    for found in [query(1, &[], &[]), query(0, &[], &[]), measure()] {
        let answer = query_outcome(found, &pending());
        assert_eq!(answer.exit_code(), 5);
        let (_, notes) = test_answers::degraded(answer);
        assert_eq!(notes, [pending()[0].sentence()]);
    }
}

/// A session being written is read as far as the reply's position says.
#[test]
fn new_lines_not_read_yet_are_a_note_and_change_no_exit_code() {
    let growing = [Missing::files(MissingKind::NewLinesNotRead, "codex", 1)];
    for (found, code) in [
        (query(1, &[], &[]), 0),
        (measure(), 0),
        (query(0, &[], &[]), 1),
        (query(1, &["semantic vectors unavailable"], &[]), 5),
    ] {
        let answer = query_outcome(found, &growing);
        assert_eq!(answer.exit_code(), code);
        let notes: Vec<_> = crate::protocol::notes(&answer).cloned().collect();
        assert_eq!(notes.last(), Some(&growing[0].sentence()));
    }
    let filling = [Missing::new(MissingKind::IndexBuilding)];
    assert_eq!(query_outcome(query(0, &[], &[]), &filling).exit_code(), 5);
}

#[test]
fn an_import_with_restored_user_state_is_ok_without_notes() {
    let report = polylogue_engine::ImportReport {
        work: polylogue_engine::Report {
            authored: polylogue_engine::UserStateReport {
                applied: 1,
                present: 2,
            },
            ..Default::default()
        },
        ..Default::default()
    };
    let answer = import_answer(report.clone(), false);
    assert_eq!(answer.exit_code(), 0);
    assert!(
        crate::protocol::notes(&answer)
            .collect::<Vec<_>>()
            .is_empty()
    );
    test_answers::ok(answer);
}

#[test]
fn answer_reports_pending_search_text_and_unread_files_with_counts_and_origins() {
    let missing = vec![
        Missing::files(MissingKind::NewLinesNotRead, "codex", 1),
        Missing::files(MissingKind::FilesNotRead, "claude-code", 12),
        Missing::counted(MissingKind::SearchText, 40, false),
    ];
    let answer = query_outcome(query(1, &[], &[]), &missing);
    assert_eq!(answer.exit_code(), 5);
    let (value, notes) = test_answers::degraded(answer);
    assert_eq!(
        notes,
        [
            "1 codex file has new lines not parsed yet; it is parsed within seconds",
            "12 claude-code files are stored but not parsed yet; they are being parsed now, newest first",
            "40 texts are not in the search index yet, so a search can miss matches in them; search fills newest first",
        ]
    );
    let answer = crate::protocol::read(value.clone(), &missing);
    let (same_value, same_notes) = test_answers::degraded(answer);
    assert_eq!(
        serde_json::to_value(same_value).unwrap(),
        serde_json::to_value(value).unwrap()
    );
    assert_eq!(same_notes, notes);
}
