//! The readers of message and event statements find them by key. A
//! statement is on its message's or event's row or in the table beside it,
//! so a reader that joins to the statements of a set of rows reads both
//! tables by an index and scans neither: checked with `EXPLAIN QUERY PLAN`
//! against the production schema.

use crate::fixture::writer::WriterArchive;

/// The steps of `sql`'s plan.
fn plan(sql: &str) -> Vec<String> {
    let f = WriterArchive::new();
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    reader
        .query(&format!("EXPLAIN QUERY PLAN {sql}"), &[])
        .unwrap()
        .into_iter()
        .map(|row| row["detail"].as_str().unwrap().to_owned())
        .collect()
}

/// The steps of a plan that read every row of one of `tables`.
fn scans(plan: &[String], tables: &[&str]) -> Vec<String> {
    plan.iter()
        .filter(|step| {
            let mut words = step.split_whitespace();
            words.next() == Some("SCAN")
                && words.next().is_some_and(|table| tables.contains(&table))
                && !step.contains("USING")
        })
        .cloned()
        .collect()
}

#[test]
fn the_events_that_state_a_session_are_found_by_the_session() {
    let plan = plan(&crate::writer::session_rows::SESSION_STATED_BY_AN_EVENT.replace("?1", "'s'"));
    assert_eq!(
        scans(&plan, &["e", "s", "event", "event_other_parse"]),
        Vec::<String>::new(),
        "{plan:#?}"
    );
}

#[test]
fn the_sessions_an_input_states_are_found_by_the_inputs_key() {
    let plan = plan(&super::super::import_counts::PENDING_IMPORT_SUMMARIES.replace("?1", "'[]'"));
    assert_eq!(
        scans(&plan, &["e", "event", "event_other_parse"]),
        Vec::<String>::new(),
        "{plan:#?}"
    );
    assert!(
        plan.iter()
            .any(|step| step.contains("SEARCH e USING INDEX event_input (input_pk=?)")),
        "{plan:#?}"
    );
    assert!(
        plan.iter()
            .any(|step| step.contains("SEARCH e USING PRIMARY KEY (input_pk=?)")),
        "{plan:#?}"
    );
}
