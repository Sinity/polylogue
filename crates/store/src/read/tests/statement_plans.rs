//! Reads of particular statements and projections use keys, as checked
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
    "e",
    "claim",
    "fo",
    "source",
    "donor",
    "chosen",
    "t",
    "message",
    "message_parse",
    "event",
    "event_parse",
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
    for table in ["message_parse", "event_parse"] {
        assert!(
            plan.iter().any(|step| step.starts_with("SEARCH t ")
                && step.contains(table)
                && step.contains("(input_pk=?)")),
            "{table}: {plan:#?}"
        );
    }
}

/// The statements of one message by its stated ID, as the readers of a
/// version's sources, of the sessions that state a message and of its
/// inputs ask for them.
#[test]
fn statements_named_by_a_message_id_are_found_by_it() {
    for sql in [
        "SELECT * FROM message_parse WHERE pl_id_key(message_id)=pl_id_key('x')
         AND message_id='x' AND hash=X'00'",
        "SELECT DISTINCT input_pk FROM message_parse
         WHERE pl_id_key(message_id)=pl_id_key('x') AND message_id='x'",
        "SELECT * FROM current_message_parse
         WHERE pl_id_key(message_id)=pl_id_key('x') AND message_id='x'",
        "SELECT count(*) FROM message_parse source JOIN input_key r ON r.pk=source.input_pk
         WHERE pl_id_key(source.message_id)=pl_id_key('x') AND source.message_id='x'",
        crate::query::references::message_sessions("x")
            .0
            .replace("?1", "'x'")
            .as_str(),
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

/// Lookups use the source order index in both directions. SQLite can
/// sort the last component within a tied position.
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
            .replace("?3", "'s'")
            .replace("?4", "9")
            .replace("?5", "0")
            .replace("?6", "'m'")
            .replace("?7", "NULL")
            .replace("?8", "256");
        let plan = explain(&archive, &sql);
        assert!(
            !plan
                .iter()
                .any(|step| step.starts_with("SCAN") && !step.contains("json_each")),
            "{sql}\n{plan:#?}"
        );
    }
    for seek in ["<", ">="] {
        let plan = explain(
            &archive,
            &format!(
                "SELECT order_time FROM message_parse
            WHERE input_pk=1 AND chain=1 AND session_id='s'
            AND (position,record_position,message_id){seek}(9,0,'m')
            ORDER BY position,record_position,message_id LIMIT 1"
            ),
        );
        assert!(
            plan.iter()
                .any(|step| step.contains("message_parse_session") && step.contains("position")),
            "{plan:#?}"
        );
    }
}

/// A session's repository is looked up by its directories: the stored
/// statements of those directories are found through `repository_path`
/// before they are ranked, in the summary and in the repositories facet.
#[test]
fn repository_lookups_seek_the_directories_above_a_path() {
    let summary = plan(&format!(
        "SELECT remote FROM ({}) ORDER BY length(path) DESC LIMIT 1",
        crate::repo_lookup::shown("pl_directories_above('/a/b/c')")
    ));
    assert!(
        summary
            .iter()
            .any(|step| step.contains("USING INDEX repository_path (path=?)")),
        "{summary:#?}"
    );
    assert!(
        !summary.iter().any(|step| step.starts_with("SCAN r")),
        "{summary:#?}"
    );
    let facet = plan(&crate::measure::facets::repositories());
    assert!(
        facet
            .iter()
            .any(|step| step.contains("USING INDEX repository_path (path=?)")),
        "{facet:#?}"
    );
    assert!(
        !facet.iter().any(|step| step.starts_with("SCAN r")),
        "{facet:#?}"
    );
}
