//! The readers of message and event statements find them by key. A
//! statement is on its message's or event's row or in the table beside it,
//! so every reader reads both tables by an index and scans neither: checked
//! with `EXPLAIN QUERY PLAN` against the production schema.

use crate::fixture::writer::WriterArchive;

/// The steps of `sql`'s plan.
pub(crate) fn plan(sql: &str) -> Vec<String> {
    explain(&WriterArchive::new(), sql)
}

fn explain(f: &WriterArchive, sql: &str) -> Vec<String> {
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    reader
        .query(&format!("EXPLAIN QUERY PLAN {sql}"), &[])
        .unwrap()
        .into_iter()
        .map(|row| row["detail"].as_str().unwrap().to_owned())
        .collect()
}

/// The tables and aliases the statement readers name the statement tables
/// by.
const STATEMENT_TABLES: &[&str] = &[
    "m",
    "o",
    "e",
    "own",
    "beside",
    "t",
    "message",
    "message_other_parse",
    "event",
    "event_other_parse",
];

/// The steps of a plan that read every row of a statement table.
pub(crate) fn scans(plan: &[String]) -> Vec<String> {
    plan.iter()
        .filter(|step| {
            let mut words = step.split_whitespace();
            words.next() == Some("SCAN")
                && words
                    .next()
                    .is_some_and(|table| STATEMENT_TABLES.contains(&table))
        })
        .cloned()
        .collect()
}

fn searches_only(sql: &str) {
    let plan = plan(sql);
    assert_eq!(scans(&plan), Vec::<String>::new(), "{sql}\n{plan:#?}");
}

#[test]
fn the_events_that_state_a_session_are_found_by_the_session() {
    searches_only(&crate::writer::session_rows::SESSION_STATED_BY_AN_EVENT.replace("?1", "'s'"));
    searches_only(
        &crate::writer::session_rows::SESSION_STATED_WITH_A_TRANSCRIPT.replace("?1", "'s'"),
    );
}

#[test]
fn the_sessions_an_input_states_are_found_by_the_inputs_key() {
    let plan = plan(&super::super::import_counts::pending_import_summaries().replace("?1", "'[]'"));
    assert_eq!(scans(&plan), Vec::<String>::new(), "{plan:#?}");
    for search in [
        "SEARCH t USING INDEX event_input (input_pk=?)",
        "SEARCH t USING PRIMARY KEY (input_pk=?)",
        "SEARCH t USING INDEX message_source (input_pk=?)",
    ] {
        assert!(plan.iter().any(|step| step.contains(search)), "{plan:#?}");
    }
    // The primary key also covers session_id. Either plan must seek
    // on the input prefix, and no arm may walk its chain table.
    let keyed = plan.iter().any(|step| {
        matches!(
            step.as_str(),
            "SEARCH t USING INDEX message_other_parse_source (input_pk=?)"
                | "SEARCH t USING COVERING INDEX sqlite_autoindex_message_other_parse_1 (input_pk=?)"
        )
    });
    assert!(keyed, "{plan:#?}");
}

/// The statements of one message by its stated ID, as the readers of a
/// version's sources, of the sessions that state a message and of its
/// inputs ask for them.
#[test]
fn statements_named_by_a_message_id_are_found_by_it_in_every_arm() {
    for sql in [
        "SELECT * FROM message_parse r WHERE r.message_id='x' AND r.hash=X'00'",
        "SELECT DISTINCT input_pk FROM message_parse WHERE message_id='x'",
        "SELECT * FROM current_message_parse r WHERE r.message_id='x'",
        "SELECT count(*) FROM message_parse s JOIN input_key r ON r.pk = s.input_pk
         WHERE s.message_id = 'x'",
        "SELECT DISTINCT session.id FROM message_parse source
         JOIN session_name stated ON stated.stated_id=source.session_id
         JOIN session ON session.pk=stated.session_pk WHERE source.message_id='x'",
    ] {
        searches_only(sql);
    }
}

/// The statements of one chain by the names that belong to the chain.
#[test]
fn a_chains_statements_are_found_by_its_input_and_chain() {
    for sql in [
        "SELECT message_id FROM message_parse
         WHERE input_pk=1 AND chain=1 AND response_key='k' AND session_id='s'
         ORDER BY source_start LIMIT 1",
        "SELECT count(*) FROM message_parse
         WHERE input_pk=1 AND chain=1 AND content_name='n' AND source_start<9",
        "SELECT message_id FROM message_parse WHERE input_pk=1 AND chain=1 AND session_id='s'
         ORDER BY source_start DESC LIMIT 1",
        "SELECT session_id FROM message_parse WHERE message_id='x' AND input_pk=1 AND chain=1",
    ] {
        searches_only(sql);
    }
}

/// The statements a message is composed from, for one message: the reader
/// of when a message's bytes were first seen.
#[test]
fn the_statements_of_one_shown_message_are_found_by_its_row() {
    searches_only(&format!(
        "SELECT {} FROM message m WHERE m.id='x'",
        crate::query::fields::first_seen_of("m")
    ));
}

/// The writer's own reads of statements: a chain's, a session's, those
/// under a step's stated IDs, and where a chain's messages of a session
/// end. A step appended to a long session reads that end by its key, and
/// nothing reads a chain's or a session's statements by walking a table.
#[test]
fn the_writer_finds_statements_by_chain_session_and_stated_id() {
    let archive = WriterArchive::new();
    let reads = crate::writer::session_rows::message_statement_reads()
        .into_iter()
        .chain(crate::writer::session_rows::event_statement_reads());
    for sql in reads {
        let sql = sql
            .replace("json_each(?1)", "json_each('[1]')")
            .replace("?1", "1")
            .replace("?2", "1")
            .replace("?3", "'s'");
        let plan = explain(&archive, &sql);
        assert!(
            !plan
                .iter()
                .any(|step| step.starts_with("SCAN") && !step.contains("json_each")),
            "{sql}\n{plan:#?}"
        );
    }
    let end = explain(
        &archive,
        "SELECT position FROM chain_session_end WHERE input_pk=1 AND chain=1 AND session_id='s'",
    );
    assert_eq!(
        end,
        ["SEARCH chain_session_end USING PRIMARY KEY (input_pk=? AND chain=? AND session_id=?)"]
    );
}
