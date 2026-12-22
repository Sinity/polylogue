//! Snippets look for the query's positive top-level terms, each in its own
//! index, and mark them by character.
use super::*;
use polylogue_model::{Block, Role, Session, SessionId, SessionKind};
use polylogue_store::fixture::writer::{WriterArchive, message_in};

fn fixture() -> WriterArchive {
    let mut fixture = WriterArchive::new();
    let prompts = [
        "alpha omega",
        "alpha beta",
        "we refactored the parser",
        "zażółć gęślą jaźń quartz",
    ]
    .into_iter()
    .enumerate()
    .map(|(n, text)| {
        message_in(
            "claude-code:snippets",
            &format!("claude-code:snippets/{n}"),
            Role::User,
            2000 + n as i64,
            vec![Block::Text { text: text.into() }],
        )
    })
    .collect();
    fixture.write_session(
        Session::new(
            SessionId::parse("claude-code:snippets").unwrap(),
            SessionKind::Main,
        ),
        prompts,
    );
    fixture
}

/// Each row's snippet text and its marked words.
fn snippets(fixture: &WriterArchive, text: &str) -> Vec<(String, Vec<String>)> {
    let program = compile(text, &opts(&[])).unwrap_or_else(|error| panic!("{text}: {error}"));
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut rows = reader
        .query_rows(&program)
        .unwrap_or_else(|error| panic!("{text}: {error}"));
    polylogue_store::query::execute::snippets(&reader, &program, &mut rows).unwrap();
    rows.iter()
        .map(|row| {
            let snippet = &row["snippet"];
            let shown = snippet["text"]
                .as_str()
                .unwrap_or_else(|| panic!("{text}: no snippet in {row}"))
                .to_owned();
            let marks = snippet["marks"]
                .as_array()
                .unwrap()
                .iter()
                .map(|mark| {
                    let (start, end) = (
                        mark[0].as_u64().unwrap() as usize,
                        mark[1].as_u64().unwrap() as usize,
                    );
                    shown.chars().skip(start).take(end - start).collect()
                })
                .collect();
            (shown, marks)
        })
        .collect()
}

#[test]
fn snippet_ignores_negated_terms() {
    let fixture = fixture();
    let got = snippets(&fixture, "messages where alpha NOT omega");
    assert_eq!(got, [("alpha beta".to_owned(), vec!["alpha".to_owned()])]);
}

#[test]
fn snippet_for_or_branch_marks_the_matching_branch() {
    let fixture = fixture();
    let got = snippets(&fixture, "messages where (beta OR zeta)");
    assert_eq!(got, [("alpha beta".to_owned(), vec!["beta".to_owned()])]);
}

#[test]
fn prefix_term_is_highlighted() {
    let fixture = fixture();
    let got = snippets(&fixture, "messages where refactor*");
    assert_eq!(
        got,
        [(
            "we refactored the parser".to_owned(),
            vec!["refactored".to_owned()]
        )]
    );
}

#[test]
fn highlight_offsets_are_characters() {
    let fixture = fixture();
    let program = compile("messages where quartz", &opts(&[])).unwrap();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut rows = reader.query_rows(&program).unwrap();
    polylogue_store::query::execute::snippets(&reader, &program, &mut rows).unwrap();
    let snippet = &rows[0]["snippet"];
    assert_eq!(snippet["text"], "zażółć gęślą jaźń quartz");
    // "zażółć gęślą jaźń " is 18 characters and 26 bytes.
    assert_eq!(snippet["marks"], serde_json::json!([[18, 24]]));
}

#[test]
fn word_search_isolates_why_ctes_and_hydrates_without_search_ctes() {
    let fixture = fixture();
    let program = compile("alpha", &opts(&[])).unwrap();
    let keyed = &program.statements;
    assert!(
        keyed.hydration.is_some(),
        "expected keyed statements for word search"
    );
    let search = keyed.search.as_ref().expect("expected text search plans");
    assert_eq!(
        keyed.selected.matches("_sessions AS MATERIALIZED").count(),
        1,
        "keys SQL leaked why-clause CTE: {}",
        keyed.selected
    );
    assert_eq!(
        search.by_index.matches("_sessions AS MATERIALIZED").count(),
        1,
        "by_index SQL leaked unbounded why-clause CTE: {}",
        search.by_index
    );
    assert!(
        !keyed.hydration.as_deref().unwrap().starts_with("WITH "),
        "hydration SQL must not materialize search CTEs: {}",
        keyed.hydration.as_deref().unwrap()
    );
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let rows = reader.query_rows(&program).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["id"], "claude-code:snippets");
    assert_eq!(reader.query_count(&program).unwrap(), Some((1, 0)));
    // Empty-result explanation query for the clause remains executable.
    let options = opts(&[]);
    let plan = reader
        .prepare_query_plan("alpha nonexistentwordxyz", &options)
        .unwrap();
    let empty = reader.explanations(&plan, &options).unwrap().unwrap();
    let report = polylogue_store::query::execute::why(&reader, &empty).unwrap();
    let alpha = report.iter().find(|e| e.clause == "alpha").unwrap();
    let missing = report
        .iter()
        .find(|e| e.clause == "nonexistentwordxyz")
        .unwrap();
    assert_eq!(alpha.matches, Some(1));
    assert_eq!(missing.matches, Some(0));
    // Counts the request's deadline stops are unknown, not zero, and the
    // explanation still answers.
    let limit = polylogue_store::read::limit::ReadLimit::new(
        std::time::Duration::from_secs(30),
        Default::default(),
    );
    let stopped = limit.scope(|| pool.reader()).unwrap();
    limit.stop_by(std::time::Instant::now());
    let report = polylogue_store::query::execute::why(&stopped, &empty).unwrap();
    assert!(
        report
            .iter()
            .any(|explanation| explanation.clause == "alpha")
    );
    assert!(
        report
            .iter()
            .all(|explanation| explanation.matches.is_none() && explanation.of.is_none()),
        "{report:?}"
    );
}

#[test]
fn session_since_uses_last_active_index_with_period_bound() {
    let fixture = fixture();
    let program = compile("since:1970-01-01T00:00:01Z", &opts(&[])).unwrap();
    let keyed = &program.statements;
    assert!(
        keyed.hydration.is_some(),
        "expected keyed statements for session listing"
    );
    assert!(
        keyed.selected.contains("session_last_active_period"),
        "session since: must bound last_active_at with session_last_active_period: {}",
        keyed.selected
    );
    assert!(
        keyed.selected.contains("s.last_active_at >="),
        "session since: must emit indexable s.last_active_at lower bound: {}",
        keyed.selected
    );
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let rows = reader.query_rows(&program).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["id"], "claude-code:snippets");

    let later = compile("since:1970-01-01T00:00:10Z", &opts(&[])).unwrap();
    let rows = reader.query_rows(&later).unwrap();
    assert!(rows.is_empty());
}

/// An answer already read stands when the deadline passes before the counts
/// that explain it are prepared.
#[test]
fn explanations_the_deadline_stops_are_absent() {
    let fixture = WriterArchive::new();
    let options = opts(&[]);
    let pool = fixture.reads().unwrap();
    let limit = polylogue_store::read::limit::ReadLimit::new(
        std::time::Duration::from_secs(60),
        Default::default(),
    );
    limit.scope(|| {
        let reader = pool.reader().unwrap();
        let plan = reader
            .prepare_query_plan(
                "annotations where kind:method applies:repo:synthetic",
                &options,
            )
            .unwrap();
        assert!(reader.explanations(&plan, &options).unwrap().is_some());
        limit.stop_by(std::time::Instant::now());
        assert!(reader.explanations(&plan, &options).unwrap().is_none());
    });
}
