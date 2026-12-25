//! A query's count is the number of rows it selects, computed without
//! the answer's presentation order.

use super::*;
use polylogue_store::selection::values;

#[test]
fn counting_ranked_rows_does_not_sort_the_answer() {
    let w = morrow();
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    let request = ask("messages where parser");
    let opts = crate::daemon::query::execution_options(&reader, &request, 0).unwrap();
    let program = polylogue_store::query::compile(request.text, &opts).unwrap();
    let params = values(&program.params);
    let count_sql = program.statements.count(program.counts_near);
    let (count, without) = reader.query_counts(&count_sql, &params).unwrap();
    assert!(count > 0);
    assert_eq!(without, 0);
    // A row count needs selection, never the answer's presentation order.
    // Inspect SQLite's executable operations rather than timing a tiny fixture.
    let operations = reader
        .query(&format!("EXPLAIN {count_sql}"), &params)
        .unwrap();
    assert!(operations.iter().all(|op| op["opcode"] != "SorterOpen"));
}

#[test]
fn counting_fused_rows_does_not_sort_the_answer() {
    let w = morrow();
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    let text = "messages where parser | union (messages where done) | fuse (messages where cwd:/home/op/morrow) | fields id | sort by id";
    let request = ask(text);
    let opts = crate::daemon::query::execution_options(&reader, &request, 0).unwrap();
    let program = polylogue_store::query::compile(request.text, &opts).unwrap();
    let params = values(&program.params);
    let count_sql = program.statements.count(program.counts_near);
    let (count, without) = reader.query_counts(&count_sql, &params).unwrap();
    let rows = reader.query_rows(&program).unwrap();
    assert!(!rows.is_empty());
    assert_eq!(count, rows.len() as u64);
    assert_eq!(without, 0);
    let operations = reader
        .query(&format!("EXPLAIN {count_sql}"), &params)
        .unwrap();
    assert!(
        operations.iter().all(|op| op["opcode"] != "SorterOpen"),
        "{text}\ncount SQL: {count_sql}\noperations: {operations:#?}"
    );
}

#[test]
fn counts_preserve_selected_rows_across_limits_offsets_and_shapes() {
    let w = morrow();
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    for query in [
        "messages where parser",
        "messages where parser | limit 2",
        "messages where parser | offset 1",
        "messages where parser | sort by id | limit 2 | offset 1",
        "messages | sort by id | limit 2 | where written_by:human",
        "messages where parser | distinct",
        "messages where parser | group by written_by | count",
        "sessions where exists tool_calls(action:shell) | matches | limit 2",
        "messages where parser | union (messages where done)",
        "messages where parser | union (messages where done) | limit 2",
        "messages where parser | union (messages where done | limit 2)",
        "messages where parser | union (messages where done | union (messages where chrono))",
        "messages where parser | union (messages where done) | fuse (messages where cwd:/home/op/morrow)",
        "messages where parser | union (messages where done) | fuse (messages where cwd:/home/op/morrow) | limit 2",
    ] {
        let request = ask(query);
        let opts = crate::daemon::query::execution_options(&reader, &request, 0).unwrap();
        let program = polylogue_store::query::compile(query, &opts).unwrap();
        let params = values(&program.params);
        let rows = reader.query_rows(&program).unwrap();
        let (count, without) = reader
            .query_counts(&program.statements.count(program.counts_near), &params)
            .unwrap();
        assert_eq!(count, rows.len() as u64, "{query}");
        assert_eq!(without, 0, "{query}");
    }
}
